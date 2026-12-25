use super::*;
use nnue_train::superbatch_schedule::SuperbatchSchedule;

pub(super) struct Sampling {
    schedule: SuperbatchSchedule<f32>,
    /// 現在の superbatch の割合。
    ratio: f32,
    seed: u64,
    pub(super) factors: DeviceBuffer<f32>,
    counts: DeviceBuffer<i32>,
    search: DeviceBuffer<u32>,
}

/// `ft_sampling_search` が 1 回の起動で進める二分探索の段数と、起動の回数。
const SEARCH_LEVELS: usize = 7;
pub(crate) const SEARCH_PASSES: u32 = 4;
pub(crate) const SEARCH_STATE_LEN: usize = SEARCH_PASSES as usize * ((1 << SEARCH_LEVELS) + 2);

pub(crate) fn search_config() -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((1 << SEARCH_LEVELS) - 1, 1, 1),
        block_dim: (512, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl GpuTrainer {
    pub(crate) fn configure_ft_sampling(
        &mut self,
        ratio: impl Into<SuperbatchSchedule<f32>>,
        seed: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let schedule = ratio.into();
        self.refresh_auto_interleaved_gather(schedule.at(1));
        self.sampling = if schedule.constant() == Some(1.0) {
            None
        } else {
            Some(Sampling {
                ratio: schedule.at(1),
                schedule,
                seed,
                factors: DeviceBuffer::zeroed(&self.stream, self.ws.len_batch)?,
                counts: DeviceBuffer::zeroed(&self.stream, self.ws.len_batch)?,
                search: DeviceBuffer::zeroed(&self.stream, SEARCH_STATE_LEN)?,
            })
        };
        Ok(())
    }

    /// Switches to the keep ratio that the schedule gives superbatch `sb`.
    pub(super) fn begin_sampling_superbatch(&mut self, sb: usize) {
        let Some(sampling) = &mut self.sampling else {
            return;
        };
        let ratio = sampling.schedule.at(sb);
        if ratio != sampling.ratio {
            sampling.ratio = ratio;
            self.resize_dense_rows(ratio);
            self.refresh_auto_interleaved_gather(ratio);
            println!("[train] FT gradient keep ratio {ratio} from superbatch {sb}");
        }
    }

    pub(super) fn gather_counts(&self) -> &DeviceBuffer<i32> {
        self.sampling
            .as_ref()
            .map_or(&self.ws.nnz_dev, |s| &s.counts)
    }
}

impl Sampling {
    /// Weight of each of the first `b` positions in the FT gradient; dropped positions have zero.
    #[cfg(test)]
    pub(super) fn gather_factors_for_test(
        &self,
        stream: &CudaStream,
        b: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let mut factors = self.factors.to_host_vec(stream)?;
        factors.truncate(b);
        Ok(factors)
    }

    pub(super) fn ratio(&self) -> f32 {
        self.ratio
    }

    pub(super) fn largest_ratio(&self) -> f32 {
        self.schedule.values().fold(0.0, f32::max)
    }

    pub(super) fn draw(
        &self,
        trainer: &GpuTrainer,
        b: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &trainer.ws;
        let config = LaunchConfig {
            grid_dim: (b.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        macro_rules! norm {
            ($a:expr,$b:expr) => {
                // SAFETY: each warp reads one complete row of the selected storage type.
                unsafe {
                    cuda_launch! {
                        kernel: ft_sampling_norm, stream: trainer.stream, module: trainer.module, config: config,
                        args: [slice($a), slice($b), slice(self.factors), b as u32, ws.ft_out as u32, u32::from(trainer.ft_fp16_out)]
                    }
                }?
            };
        }
        if let Some((parts, stride)) = trainer.inline_ft_norm_parts() {
            // SAFETY: the FT activation gradient kernels wrote all parts of the first `b` rows.
            unsafe {
                cuda_launch! {
                    kernel: ft_sampling_norm_finish, stream: trainer.stream, module: trainer.module, config: cfg_1d(b),
                    args: [slice(parts), slice(self.factors), b as u32, stride]
                }
            }?;
        } else if trainer.ft_fp16_out {
            norm!(
                ws.dft_stm_out_h.as_ref().unwrap(),
                ws.dft_nstm_out_h.as_ref().unwrap()
            );
        } else {
            norm!(ws.dft_stm_out, ws.dft_nstm_out);
        }
        self.select(trainer, b)
    }

    /// Replaces the norms in `factors` by the factors of the drawn positions.
    pub(super) fn select(
        &self,
        trainer: &GpuTrainer,
        b: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &trainer.ws;
        for pass in 0..SEARCH_PASSES {
            // SAFETY: each launch reads the records of earlier passes and writes its own record.
            unsafe {
                cuda_launch! {
                    kernel: ft_sampling_search, stream: trainer.stream, module: trainer.module, config: search_config(),
                    args: [slice(self.factors), slice(self.search), b as u32, self.ratio, pass]
                }
            }?;
        }
        // SAFETY: each thread replaces the norm of its own position after the search has read it.
        unsafe {
            cuda_launch! {
                kernel: ft_sampling_draw, stream: trainer.stream, module: trainer.module, config: cfg_1d(b),
                args: [slice(self.factors), slice(ws.nnz_dev), slice(self.counts), slice(self.search), b as u32, self.ratio, self.seed, trainer.step_count, SEARCH_PASSES]
            }
        }?;
        Ok(())
    }

    pub(super) fn gather(
        &self,
        trainer: &GpuTrainer,
        side: usize,
        scale: f32,
        masked: bool,
        window_rows: Option<&DeviceBuffer<u32>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &trainer.ws;
        // The first side decides for each row whether to add to the window's sum, and leaves
        // every row that the other side adds to initialized.
        let add = match (side, window_rows) {
            (0, None) => 0_u32,
            (0, Some(_)) => 2,
            _ => 1,
        };
        // The kernel reads the window's mask only in that case.
        let window_rows = window_rows.unwrap_or(&ws.ft_active_rows);
        let rows = ws.ft_out;
        let base = if trainer.partial_threat() {
            trainer.feature_set.base_ft_in()
        } else {
            ws.ft_in
        };
        let tile = trainer.partial_gather == PartialGather::Tile;
        for (first, count, width) in [
            (0, base, rows),
            (
                base,
                ws.ft_in - base,
                trainer.feature_set.threat_width(rows),
            ),
        ] {
            if count == 0 {
                continue;
            }
            let pair = trainer.ft_fp16_out && rows.is_multiple_of(4) && width.is_multiple_of(4);
            let config = if tile {
                partial_ft_gather_tile_config(count, width, trainer.gather_block)
            } else {
                let span = if pair { 128 } else { 64 };
                LaunchConfig {
                    grid_dim: (u32::try_from(count * width.div_ceil(span))?, 1, 1),
                    block_dim: (64, 1, 1),
                    shared_mem_bytes: 0,
                }
            };
            macro_rules! gather {
                ($gradient:expr,$scale:expr) => {
                    // SAFETY: each grid owns a disjoint packed section and reads positions from the filtered index.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_sampled_gather, stream: trainer.stream, module: trainer.module, config: config,
                            args: [slice($gradient), slice(ws.feat_positions), slice(ws.feat_offsets), slice(trainer.ft_w_grad),
                            slice(ws.ft_active_rows), slice(trainer.gradient_row_factors(self)), slice(window_rows), first as u32, count as u32, rows as u32, width as u32,
                            add, $scale, u32::from(masked), u32::from(trainer.ft_fp16_out), u32::from(tile)]
                        }
                    }?
                };
            }
            if trainer.ft_fp16_out {
                let gradient = if side == 0 {
                    &ws.dft_stm_out_h
                } else {
                    &ws.dft_nstm_out_h
                };
                gather!(gradient.as_ref().unwrap(), scale);
            } else {
                let gradient = if side == 0 {
                    &ws.dft_stm_out
                } else {
                    &ws.dft_nstm_out
                };
                gather!(gradient, 1.0_f32);
            }
        }
        Ok(())
    }
}
