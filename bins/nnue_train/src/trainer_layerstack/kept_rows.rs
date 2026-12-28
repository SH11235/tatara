//! Chooses the positions of the FT weight gradient before the FT activation gradient is computed,
//! so that only the kept positions are computed, into consecutive rows.
//!
//! A position's score is the norm of its L1 input gradient `W^T g`, with `g` the gradient of its L1
//! outputs and `W` the L1 weights of its bucket. `sqrt(g^T (W W^T) g)` gives it without a pass over
//! the FT columns. The score leaves out the factors of the FT activation. Dividing by the
//! probability keeps the gradient unbiased for any score.
use super::*;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Index {
    Exact,
    Compact,
}

pub(super) struct KeptRows {
    index: Option<Index>,
    /// `W W^T` of each bucket, and last of the shared weights alone, for rows without a bucket.
    gram: DeviceBuffer<f32>,
    /// Row of each kept position in the FT activation gradients. The gradients have a row for
    /// every position of a batch, so none is ever left out.
    pub(super) slots: DeviceBuffer<u32>,
    pub(super) used: DeviceBuffer<u32>,
    /// Sampling factor of each row in `0..used`.
    pub(super) factors: DeviceBuffer<f32>,
}

impl GpuTrainer {
    pub(super) fn new_kept_rows(&self, enabled: bool) -> Result<Option<KeptRows>> {
        if !enabled {
            return Ok(None);
        }
        speed::reject_unmet(&[
            (
                self.sampling.is_some()
                    && self.ft_fp16_out
                    && l1_input_gradient_fused(self.ws.l1_out),
                &format!(
                    "--ft-grad-keep-from-l1 requires --ft-grad-keep below 1, --ft-fp16-out and at most {FT_POST_FROM_L1_MAX_OUTPUTS} L1 outputs"
                ),
            ),
            (
                self.king_aux_weight == 0.0,
                "--ft-grad-keep-from-l1 conflicts with --king-aux-weight above 0, which needs the FT gradient of every position",
            ),
        ])?;
        let (batch, l1_out) = (self.ws.len_batch, self.ws.l1_out);
        Ok(Some(KeptRows {
            index: None,
            gram: DeviceBuffer::zeroed(&self.stream, (self.num_buckets + 1) * l1_out * l1_out)?,
            slots: DeviceBuffer::zeroed(&self.stream, batch)?,
            used: DeviceBuffer::zeroed(&self.stream, 1)?,
            factors: DeviceBuffer::zeroed(&self.stream, batch)?,
        }))
    }

    pub(super) fn configure_weighted_index(&mut self, mode: &str) -> Result<()> {
        let index = match mode {
            "off" => return Ok(()),
            "exact" => Index::Exact,
            "compact" => Index::Compact,
            _ => return Err("TATARA_FT_INDEX must be off, exact or compact".into()),
        };
        let Some(kept) = self.kept_rows.as_mut() else {
            return Err("TATARA_FT_INDEX requires --ft-grad-keep-from-l1".into());
        };
        if self.int8_gradient.is_some() || self.partial_gather != PartialGather::InterleavedTile {
            return Err("TATARA_FT_INDEX requires TATARA_PARTIAL_GATHER=interleaved-tile and conflicts with --ft-grad-gather-i8".into());
        }
        let batch = self.ws.len_batch;
        if index == Index::Compact && batch > 65536 {
            return Err("TATARA_FT_INDEX=compact requires a batch of at most 65536".into());
        }
        if index == Index::Exact {
            let words = 2 * batch * self.ws.max_active;
            let stm = self
                .stm_index
                .as_mut()
                .ok_or("missing interleaved FT index")?;
            for buffer in [&mut stm.positions, &mut self.ws.feat_positions] {
                if buffer.len() < words {
                    *buffer = DeviceBuffer::zeroed(&self.stream, words)?;
                }
            }
        }
        kept.index = Some(index);
        println!("[train] FT interleaved-tile index: {index:?}");
        Ok(())
    }

    // A keep-ratio schedule may switch the gather to a non-tiled layout.
    pub(super) fn weighted_index(&self) -> Option<Index> {
        let mode = self.kept_rows.as_ref()?.index?;
        let ws = &self.ws;
        let stm = self.stm_index.as_ref()?;
        let words = if mode == Index::Exact { 2 } else { 1 } * ws.len_batch * ws.max_active;
        (self.partial_gather == PartialGather::InterleavedTile
            && self.int8_gradient.is_none()
            && stm.positions.len() >= words
            && ws.feat_positions.len() >= words)
            .then_some(mode)
    }

    /// Draws the kept positions of a batch of `b` and assigns their rows. Requires the L1 output
    /// gradient of this step, and must run before the L1 weights change.
    pub(super) fn draw_kept_rows(&self, b: usize, gradient_scale: f32) -> Result<()> {
        let (Some(kept), Some(sampling)) = (&self.kept_rows, &self.sampling) else {
            return Ok(());
        };
        let ws = &self.ws;
        let padded_b = padded_sort_batch(b, self.num_buckets);
        // SAFETY: the Gram matrices have one slab per bucket and one for the shared weights, one
        // block writes each of their rows, and a block has a thread for each of at most 64
        // columns. The permutation holds each of the `b` positions once, so each thread writes
        // its own score.
        unsafe {
            cuda_launch! {
                kernel: ft_sampling_l1_gram, stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (ws.l1_out as u32, self.num_buckets as u32 + 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.l1_w), slice(self.l1_shared_weight), slice(kept.gram),
                       ws.ft_out as u32, ws.l1_out as u32, self.num_buckets as u32]
            }?;
            cuda_launch! {
                kernel: ft_sampling_norm_from_l1, stream: self.stream, module: self.module,
                config: cfg_1d(padded_b),
                args: [slice(ws.dl1_total_sorted), slice(ws.bucket_perm_dev),
                       slice(ws.bucket_idx_sorted_dev), slice(kept.gram), slice(sampling.factors),
                       padded_b as u32, ws.l1_out as u32, self.num_buckets as u32, gradient_scale]
            }?;
        }
        sampling.select(self, b)?;
        memset_zero(&self.stream, &kept.used)?;
        // SAFETY: the counter hands each kept position its own row below `b`.
        unsafe {
            cuda_launch! {
                kernel: ft_kept_rows_assign, stream: self.stream, module: self.module, config: cfg_1d(b),
                args: [slice(sampling.factors), slice(kept.slots), slice(kept.used),
                       slice(kept.factors), b as u32]
            }
        }?;
        Ok(())
    }

    /// Sampling factor of each row of the FT activation gradients that the index refers to.
    pub(super) fn gradient_row_factors<'a>(
        &'a self,
        sampling: &'a sampling::Sampling,
    ) -> &'a DeviceBuffer<f32> {
        self.kept_rows
            .as_ref()
            .map_or(&sampling.factors, |kept| &kept.factors)
    }

    /// `launch_ft_post_grad_from_l1` for the kept positions of one perspective.
    pub(super) fn launch_ft_post_grad_kept(
        &self,
        args: FtPostGradL1Args,
        config: LaunchConfig,
        bucket_only: bool,
    ) -> Result<()> {
        // SAFETY: as in `launch_ft_post_grad_from_l1_max`; every kept position has its own row.
        unsafe {
            match (self.u8_activation(), bucket_only, self.ws.l1_out) {
                (true, _, ..=16) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max16_u8_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, _, 17..=32) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max32_u8_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, _, 33..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48_u8_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, _, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64_u8_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, false, ..=16) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max16_fp16_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, false, 17..=32) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max32_fp16_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, false, 33..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48_fp16_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, false, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64_fp16_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, true, ..=16) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max16_fp16_bucket_only_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, true, 17..=32) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max32_fp16_bucket_only_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, true, 33..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48_fp16_bucket_only_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (_, true, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64_fp16_bucket_only_kept, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
            }
        }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::speed::tests::*;
    use super::*;
    use nnue_train::experiment::SpeedOptions;
    use std::collections::HashMap;

    /// The gradient of every position, stm rows then nstm rows, `BATCH` rows each.
    fn full_gradient(
        t: &mut GpuTrainer,
        batch: &BatchDataOwned,
        options: SpeedOptions,
    ) -> Result<Vec<u16>> {
        t.configure_speed(SpeedOptions {
            ft_grad_keep_from_l1: false,
            ft_dense_rows: None,
            ..options
        })?;
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
        assert!(t.kept_rows.is_none());
        gradient_bits(t)
    }

    /// Norm of each position's L1 input gradient in the last step.
    fn l1_input_norms(t: &mut GpuTrainer) -> Result<Vec<f64>> {
        let qat = t.qat_active();
        if qat {
            t.qat_prepare()?;
        }
        let weights = t.l1_w.to_host_vec(&t.stream);
        let shared = t.l1_shared_weight.to_host_vec(&t.stream);
        if qat {
            t.qat_swap();
        }
        let (weights, shared) = (weights?, shared?);
        let gradients = t.ws.dl1_total_sorted.to_host_vec(&t.stream)?;
        let permutation = t.ws.bucket_perm_dev.to_host_vec(&t.stream)?;
        let buckets = t.ws.bucket_idx_sorted_dev.to_host_vec(&t.stream)?;
        let (rows, outputs) = (t.ws.ft_out, t.ws.l1_out);
        let mut norms = vec![0.0; BATCH];
        for (j, (&row, &bucket)) in permutation.iter().zip(&buckets).enumerate() {
            if row < 0 {
                continue;
            }
            let bucket = usize::try_from(bucket).ok().filter(|&k| k < t.num_buckets);
            let square: f64 = (0..rows)
                .map(|c| {
                    let sum: f64 = (0..outputs)
                        .map(|o| {
                            let own = bucket.map_or(0.0, |k| weights[(k * outputs + o) * rows + c]);
                            f64::from(gradients[j * outputs + o])
                                * (f64::from(own) + f64::from(shared[c * outputs + o]))
                        })
                        .sum();
                    sum * sum
                })
                .sum();
            norms[row as usize] = square.sqrt();
        }
        Ok(norms)
    }

    fn check_step(
        t: &mut GpuTrainer,
        batch: &BatchDataOwned,
        options: SpeedOptions,
        dense_capacity: Option<usize>,
        mode: &str,
    ) -> Result<()> {
        let (rows, positions) = (t.ws.ft_out, batch.n_pos);
        let full = full_gradient(t, batch, options.clone())?;
        t.configure_speed(options)?;
        t.configure_weighted_index(mode)?;
        assert_eq!(t.weighted_index().is_some(), mode != "off");
        if let (Some(capacity), Some(dense)) = (dense_capacity, &mut t.dense_rows) {
            dense.capacity = capacity;
        }
        let unused = f16::from_bits(0x4700);
        let stream = t.stream.clone();
        for side in [&mut t.ws.dft_stm_out_h, &mut t.ws.dft_nstm_out_h] {
            let side = side.as_mut().unwrap();
            side.copy_from_host(&stream, &vec![unused; side.len()])?;
        }
        t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;

        let kept = t.kept_rows.as_ref().expect("the option is on");
        let used = kept.used.to_host_vec(&stream)?[0] as usize;
        let slots = kept.slots.to_host_vec(&stream)?;
        let row_factors = kept.factors.to_host_vec(&stream)?;
        let sampling = t.sampling.as_ref().unwrap();
        let factors = sampling.gather_factors_for_test(&stream, positions)?;
        let chosen: Vec<usize> = (0..positions).filter(|&p| factors[p] != 0.0).collect();
        assert!(used == chosen.len() && used > 0 && used < positions);
        let mut taken: Vec<u32> = chosen.iter().map(|&p| slots[p]).collect();
        taken.sort_unstable();
        assert!(taken.iter().copied().eq(0..used as u32));
        let compact = gradient_bits(t)?;
        for side in [0, BATCH] {
            for &p in &chosen {
                let slot = slots[p] as usize;
                assert_eq!(row_factors[slot], factors[p]);
                let got = &compact[(side + slot) * rows..][..rows];
                assert!(got == &full[(side + p) * rows..][..rows], "position {p}");
            }
            // The other positions are not written anywhere.
            let rest = &compact[(side + used) * rows..(side + BATCH) * rows];
            assert!(rest.iter().all(|&v| v == unused.to_bits()));
        }

        let norms = l1_input_norms(t)?;
        let scales: Vec<f64> = chosen
            .iter()
            .map(|&p| (1.0 / f64::from(factors[p]), norms[p]))
            .filter(|&(probability, _)| probability > 0.0501 && probability < 0.9999)
            .map(|(probability, norm)| probability / norm)
            .collect();
        assert!(scales.len() > 5);
        for scale in &scales {
            assert!((scale / scales[0] - 1.0).abs() < 1e-4, "{scales:?}");
        }

        let unscale = 1.0 / f64::from(FT_DFT_FP16_BASE_SCALE * positions as f32);
        let gradient = |side: usize, p: usize, c: usize| {
            f64::from(f16::from_bits(full[(side * BATCH + p) * rows + c]) as f32)
        };
        let bias = t.ft_b_grad.to_host_vec(&stream)?;
        for (c, &actual) in bias.iter().enumerate() {
            let mut sum = [0.0; 2];
            for &p in &chosen {
                for side in 0..2 {
                    let term = gradient(side, p, c) * f64::from(factors[p]) * unscale;
                    // FP16 storage rounds values below its normal range by up to 2^-25.
                    let storage = 3e-8 * f64::from(factors[p]) * unscale;
                    sum[0] += term;
                    sum[1] += term.abs() * 5e-4 + storage;
                }
            }
            assert!((f64::from(actual) - sum[0]).abs() <= sum[1], "bias {c}");
        }
        assert!(bias.iter().any(|&b| b != 0.0));

        let spec = t.feature_set;
        let (base, stride) = (spec.base_ft_in(), spec.max_active());
        let mut expected: HashMap<usize, Vec<[f64; 2]>> = HashMap::new();
        for (side, list) in [&batch.stm_indices, &batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            for &p in &chosen {
                for &f in &list[p * stride..][..batch.nnz[p] as usize] {
                    let width = if (f as usize) < base {
                        rows
                    } else {
                        spec.threat_width(rows)
                    };
                    let row = expected
                        .entry(f as usize)
                        .or_insert_with(|| vec![[0.0; 2]; width]);
                    for (c, cell) in row.iter_mut().enumerate() {
                        let column = if c < width / 2 {
                            c
                        } else {
                            c + (rows - width) / 2
                        };
                        let term = gradient(side, p, column) * f64::from(factors[p]) * unscale;
                        cell[0] += term;
                        cell[1] += term.abs() * 5e-4;
                    }
                }
            }
        }
        let actual = t.ft_w_grad.to_host_vec(&stream)?;
        let mut nonzero = 0;
        for (f, row) in &expected {
            let width = row.len();
            let start = if *f < base {
                f * rows
            } else {
                base * rows + (f - base) * width
            };
            for (c, [sum, bound]) in row.iter().enumerate() {
                let got = f64::from(actual[start + c]);
                assert!((got - sum).abs() <= *bound, "row {f} {c}: {got} {sum}");
                nonzero += usize::from(*sum != 0.0);
            }
        }
        assert!(nonzero > 10_000);
        if let Some(dense) = &t.dense_rows {
            let moved = dense.factors[0].to_host_vec(&stream)?;
            assert!(moved.iter().any(|&f| f != 0.0));
        }
        Ok(())
    }

    #[test]
    fn weighted_index_matches_reference_gradient() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        for width in [160, 512] {
            let mut t = integer_trainer(&ctx, shape(512, 16, width))?;
            t.force_gather_for_test(PartialGather::InterleavedTile)?;
            for mode in ["exact", "compact"] {
                for dense in [None, Some(128)] {
                    let options = SpeedOptions {
                        ft_grad_keep_from_l1: true,
                        ft_dense_rows: dense,
                        ..Default::default()
                    };
                    let batch = shortened(uneven_batch(&t), 48);
                    check_step(&mut t, &batch, options, Some(8), mode)?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn kept_rows_match_the_full_gradient() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
        for (shape, gather) in [
            (shape(512, 16, 64), PartialGather::Interleaved),
            (shape(512, 16, 512), PartialGather::Interleaved),
            (shape(512, 16, 512), PartialGather::InterleavedTile),
            (shape(640, 8, 64), PartialGather::Row),
            (shape(512, 32, 64), PartialGather::Tile),
            (shape(1152, 48, 64), PartialGather::Interleaved),
            (shape(512, 64, 64), PartialGather::Row),
            (piece_shape(512, 16), PartialGather::Row),
            (piece_shape(1536, 16), PartialGather::Tile),
            (piece_shape(2304, 16), PartialGather::InterleavedTile),
        ] {
            let mut t = integer_trainer(&ctx, shape)?;
            t.force_gather_for_test(gather)?;
            t.qat_warmup_steps = Some(1);
            let batch = uneven_batch(&t);
            let mut without_bucket = uneven_batch(&t);
            without_bucket.bucket_idx[5] = -1;
            without_bucket.bucket_idx[9] = t.num_buckets as i32;
            let short = shortened(uneven_batch(&t), 48);
            let plain = SpeedOptions {
                ft_grad_keep_from_l1: true,
                ..Default::default()
            };
            let dense = SpeedOptions {
                l1_skip_zero_shared: true,
                ft_dense_rows: Some(128),
                ..plain.clone()
            };
            let bytes = SpeedOptions {
                ft_u8_activation: true,
                fuse_ft_forward_post: true,
                l1_grad_from_levels: true,
                ft_grad_keep_norm_in_post: true,
                ..dense.clone()
            };
            // (step count, dense QAT, batch, options, rows of the matrix product). A small matrix
            // leaves some kept positions to the index.
            for (case, (step, batch, options, capacity)) in [
                (0, &without_bucket, plain.clone(), None),
                (1, &batch, plain, None),
                (2, &short, dense.clone(), None),
                (3, &batch, dense, Some(8)),
                (4, &batch, bytes.clone(), None),
                (5, &short, bytes, Some(8)),
            ]
            .into_iter()
            .enumerate()
            {
                t.step_count = step;
                assert_eq!(t.qat_active(), step > 0);
                check_step(&mut t, batch, options.clone(), capacity, "off")
                    .map_err(|e| format!("{shape:?} {case}: {e}"))?;
                assert_eq!(t.u8_activation(), options.ft_u8_activation);
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_settings_are_rejected() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let options = SpeedOptions {
            ft_grad_keep_from_l1: true,
            ..Default::default()
        };
        let rejected = |t: &mut GpuTrainer, reason: &str| {
            let error = t.configure_speed(options.clone()).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        };
        let mut t = integer_trainer(&ctx, shape(512, 80, 64))?;
        rejected(&mut t, "at most 64 L1 outputs");
        drop(t);
        let mut t = integer_trainer(&ctx, shape(512, 16, 64))?;
        t.configure_speed(options.clone())?;
        t.king_aux_weight = 0.5;
        rejected(&mut t, "--king-aux-weight");
        t.king_aux_weight = 0.0;
        t.sampling = None;
        rejected(&mut t, "--ft-grad-keep below 1");
        Ok(())
    }

    /// Probabilities `clamp(norm * scale, 0.05, 1)` that add up to `target`.
    fn probabilities(norms: &[f64], target: f64) -> Vec<f64> {
        let at = |scale: f64| -> Vec<f64> {
            norms.iter().map(|n| (n * scale).clamp(0.05, 1.0)).collect()
        };
        let (mut low, mut high) = (-100.0_f64, 200.0_f64);
        for _ in 0..200 {
            let middle = (low + high) / 2.0;
            if at(middle.exp2()).iter().sum::<f64>() < target {
                low = middle;
            } else {
                high = middle;
            }
        }
        at(high.exp2())
    }

    /// Over many draws, the mean of the FT bias gradient is the gradient of the whole batch, and
    /// the squared error of the FT gradients is the one that the probabilities predict.
    #[test]
    fn draws_are_unbiased() -> Result<()> {
        const DRAWS: usize = 500;
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let mut t = integer_trainer(&ctx, shape(512, 16, 64))?;
        let batch = uneven_batch(&t);
        let options = SpeedOptions {
            ft_grad_keep_from_l1: true,
            ft_u8_activation: true,
            ..Default::default()
        };
        let full = full_gradient(&mut t, &batch, options.clone())?;
        let expected = t.ft_b_grad.to_host_vec(&t.stream)?;
        let squares: Vec<f64> = (0..BATCH)
            .map(|p| {
                [p, p + BATCH]
                    .iter()
                    .flat_map(|row| &full[row * FT_OUT..][..FT_OUT])
                    .map(|&v| f64::from(f16::from_bits(v) as f32).powi(2))
                    .sum()
            })
            .collect();
        let extra = |probabilities: &[f64]| -> f64 {
            probabilities
                .iter()
                .zip(&squares)
                .map(|(p, square)| (1.0 / p - 1.0) * square)
                .sum()
        };
        t.configure_speed(options)?;
        let mut sums = vec![[0.0_f64; 2]; FT_OUT];
        let mut squared_error = 0.0;
        for draw in 0..DRAWS {
            t.step_count = draw as u64;
            t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
            for (sum, &g) in sums.iter_mut().zip(&t.ft_b_grad.to_host_vec(&t.stream)?) {
                sum[0] += f64::from(g);
                sum[1] += f64::from(g).powi(2);
            }
            let sampling = t.sampling.as_ref().unwrap();
            let factors = sampling.gather_factors_for_test(&t.stream, BATCH)?;
            for (factor, square) in factors.iter().zip(&squares) {
                squared_error += (f64::from(*factor) - 1.0).powi(2) * square / DRAWS as f64;
            }
        }
        let n = DRAWS as f64;
        let mut varying = 0;
        for (c, ([sum, square], &want)) in sums.iter().zip(&expected).enumerate() {
            let mean = sum / n;
            let deviation = (square / n - mean * mean).max(0.0).sqrt();
            let error = (mean - f64::from(want)).abs();
            assert!(
                error <= 6.0 * deviation / n.sqrt() + 1e-6 * f64::from(want).abs() + 1e-9,
                "column {c}: {mean} {want} {deviation}"
            );
            varying += usize::from(deviation > 0.0);
        }
        assert!(varying > FT_OUT / 2);

        let target = BATCH as f64 * 0.5;
        let from_l1 = extra(&probabilities(&l1_input_norms(&mut t)?, target));
        let exact: Vec<f64> = squares.iter().map(|square| square.sqrt()).collect();
        let exact = extra(&probabilities(&exact, target));
        let uniform = extra(&[0.5; BATCH]);
        println!("added squared error: exact {exact:e}, from L1 {from_l1:e}, uniform {uniform:e}");
        assert!(
            (squared_error / from_l1 - 1.0).abs() < 0.1,
            "{squared_error} {from_l1}"
        );
        assert!(exact <= from_l1 * 1.001 && from_l1 < uniform);
        Ok(())
    }
}
