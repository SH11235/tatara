use super::*;

pub(super) struct Sampling {
    ratio: f32,
    seed: u64,
    pub(super) factors: DeviceBuffer<f32>,
    counts: DeviceBuffer<i32>,
}

impl GpuTrainer {
    pub(crate) fn configure_ft_sampling(
        &mut self,
        ratio: f32,
        seed: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.sampling = if ratio == 1.0 {
            None
        } else {
            Some(Sampling {
                ratio,
                seed,
                factors: DeviceBuffer::zeroed(&self.stream, self.ws.len_batch)?,
                counts: DeviceBuffer::zeroed(&self.stream, self.ws.len_batch)?,
            })
        };
        Ok(())
    }

    pub(super) fn gather_counts(&self) -> &DeviceBuffer<i32> {
        self.sampling
            .as_ref()
            .map_or(&self.ws.nnz_dev, |s| &s.counts)
    }
}

impl Sampling {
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
        if trainer.ft_fp16_out {
            norm!(
                ws.dft_stm_out_h.as_ref().unwrap(),
                ws.dft_nstm_out_h.as_ref().unwrap()
            );
        } else {
            norm!(ws.dft_stm_out, ws.dft_nstm_out);
        }
        let config = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: the single block reuses the batch-sized norm buffer after the reduction.
        unsafe {
            cuda_launch! {
                kernel: ft_sampling_draw, stream: trainer.stream, module: trainer.module, config: config,
                args: [slice(self.factors), slice(ws.nnz_dev), slice(self.counts), b as u32, self.ratio, self.seed, trainer.step_count]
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
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &trainer.ws;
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
                partial_ft_gather_tile_config(count, width)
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
                            slice(ws.ft_active_rows), slice(self.factors), first as u32, count as u32, rows as u32, width as u32,
                            side as u32, $scale, u32::from(masked), u32::from(trainer.ft_fp16_out), u32::from(tile)]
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
