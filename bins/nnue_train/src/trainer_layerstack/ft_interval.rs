//! FT weight updates applied once per window of steps.
//!
//! Inside a window the gradients of the real rows add up in `ft_w_grad`, and every FT weight,
//! including the factorizer rows, stays where it is. A window closes on steps that are a multiple
//! of the interval, which divides `RANGER_K` so that every lookahead falls on such a step, on every
//! step before the variance estimate is usable, and at the end of a superbatch. The FT bias keeps its per-step update.
use super::*;
use nnue_train::superbatch_schedule::SuperbatchSchedule;

/// Kernel parameter; must match `FtUpdateWindow` in `native_kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FtUpdateWindow {
    momentum_keep: f32,
    momentum_gain: f32,
    velocity_keep: f32,
    step_momentum: f32,
    step_gradient: f32,
    rate: f32,
    weight_scale: f32,
}

const _: () = assert!(std::mem::size_of::<FtUpdateWindow>() == 28);

impl FtUpdateWindow {
    /// `rate_sum` and `weight_scale` are the sum of the learning rates and the product of the
    /// weight-decay factors of the window's `steps` steps.
    fn new(steps: u32, beta1: f32, beta2: f32, rate_sum: f32, weight_scale: f32) -> Self {
        let (k, b1, b2) = (f64::from(steps), f64::from(beta1), f64::from(beta2));
        let keep = b1.powi(steps as i32);
        // sum of b1^j for j in 1..=k
        let step_momentum = b1 * (1.0 - keep) / (1.0 - b1);
        Self {
            momentum_keep: keep as f32,
            momentum_gain: ((1.0 - keep) / k) as f32,
            velocity_keep: b2.powi(steps as i32) as f32,
            step_momentum: step_momentum as f32,
            step_gradient: (1.0 - step_momentum / k) as f32,
            rate: (f64::from(rate_sum) / k) as f32,
            weight_scale,
        }
    }
}

pub(super) struct FtInterval {
    interval: u64,
    pub(super) bf16: bool,
    /// Steps whose gradients `ft_w_grad` holds.
    pub(super) steps: u32,
    rate_sums: [f32; 6],
    weight_scales: [f32; 6],
    /// Rows with a gradient from the earlier steps of the open window.
    rows: DeviceBuffer<u32>,
    pub(super) norm_products: DeviceBuffer<f32>,
    /// Scalars of the latest step, reused when a superbatch ends inside a window.
    last_step: Option<(f32, FtFusedStep)>,
}

impl GpuTrainer {
    pub(super) fn new_ft_interval(
        &self,
        schedule: Option<&SuperbatchSchedule<u64>>,
    ) -> Result<Option<FtInterval>, Box<dyn std::error::Error>> {
        let Some(interval) = schedule.and_then(|s| s.values().max()).filter(|&k| k > 1) else {
            return Ok(None);
        };
        let packed_output = self.packed_rows()
            && self.partial_fold == PartialFold::Fused
            && self.partial_ft_w_h.is_some()
            && self.partial_ft_virtual_rows.is_some();
        speed::reject_unmet(&[
            (
                schedule.is_none_or(|s| s.values().all(|k| k > 0 && RANGER_K.is_multiple_of(k))),
                "--ft-update-interval must be 1, 2, 3 or 6",
            ),
            (
                self.optimizer == OptimizerKind::Ranger
                    && packed_output
                    && self.ft_fp16_out
                    && self.sampling.is_some()
                    && self.feature_set.ft_factorize(),
                "--ft-update-interval requires --optimizer ranger, --ft-grad-keep below 1, --ft-fp16, --ft-fp16-out and --ft-factorize; a partial --threat-width must be divisible by 8, and TATARA_PARTIAL_FOLD must be unset or fused",
            ),
            (
                !self.freeze_ft
                    && self.psqt.is_none()
                    && self.precision_diagnostic.is_none()
                    && self.pair_rows.is_none(),
                "--ft-update-interval conflicts with --freeze-ft, --psqt, --precision-steps and --ft-pair-rows",
            ),
            (
                self.ft_weight_clamp_i8_interval
                    .is_none_or(|steps| steps == 0),
                "--ft-update-interval allows FT weight clamping only at superbatch ends (interval 0)",
            ),
        ])?;
        Ok(Some(FtInterval {
            interval,
            bf16: false,
            steps: 0,
            rate_sums: [0.0; 6],
            weight_scales: [1.0; 6],
            rows: DeviceBuffer::zeroed(&self.stream, self.ws.ft_in)?,
            norm_products: DeviceBuffer::zeroed(&self.stream, self.ws.ft_out)?,
            last_step: None,
        }))
    }

    pub(super) fn enable_bf16_window(
        &mut self,
        hot: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        if self.partial_gather != PartialGather::InterleavedTile
            || self.auto_interleaved_l2_bytes.is_some()
            || self.int8_gradient.is_some()
            || !self.sampled_fp16_gradient_supported()
            || !(self.gather_block.threads / self.gather_block.rows).is_multiple_of(32)
            || !rows.is_multiple_of(128)
            || !self.feature_set.threat_width(rows).is_multiple_of(64)
        {
            return Err("BF16 windows require explicit TATARA_PARTIAL_GATHER=interleaved-tile, whole warps per row, FT width divisible by 128, Threat width divisible by 64 and no --ft-grad-gather-i8".into());
        }
        self.ft_interval
            .as_mut()
            .ok_or("BF16 windows require --ft-update-interval above 1")?
            .bf16 = true;
        if hot {
            self.dense_rows
                .as_mut()
                .ok_or("bf16-hot requires --ft-dense-rows")?
                .hot_window = true;
        }
        println!("[train] FT intermediate window storage: BF16");
        Ok(())
    }

    fn expand_bf16_window(
        &self,
        mask: &DeviceBuffer<u32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        let base = self.feature_set.piece_rows();
        let columns = self.fp32_window_rows();
        let dense = columns.unwrap_or(mask);
        for (first, count, width, span) in [
            (0, base, rows, 512),
            (
                base,
                self.feature_set.threat_dims(),
                self.feature_set.threat_width(rows),
                256,
            ),
        ] {
            if count == 0 {
                continue;
            }
            // SAFETY: the same warp-sized regions as in the gather cover the real rows.
            // Only marked non-GEMM rows contain packed values.
            unsafe {
                cuda_launch! {
                    kernel: ft_expand_window_bf16, stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (count as u32, width.div_ceil(span) as u32, 1),
                        block_dim: (128,1,1), shared_mem_bytes: 0,
                    },
                    args: [slice(self.ft_w_grad),slice(mask),slice(dense),first as u32,
                           rows as u32,width as u32,u32::from(columns.is_some())]
                }
            }?;
        }
        Ok(())
    }

    /// Uses `interval` from the next step on. With 1 the trainer takes the path of a run without
    /// update windows.
    pub(super) fn set_ft_interval(&mut self, interval: u64) {
        let window = self
            .ft_interval
            .take()
            .or_else(|| self.idle_ft_interval.take())
            .map(|window| FtInterval { interval, ..window });
        if interval > 1 {
            self.ft_interval = window;
        } else {
            self.idle_ft_interval = window;
        }
    }

    /// Switches to the interval that the schedule gives superbatch `sb`.
    pub(super) fn begin_ft_interval_superbatch(
        &mut self,
        sb: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Some(schedule) = &self.speed.ft_update_interval else {
            return Ok(());
        };
        let interval = schedule.at(sb);
        if interval != self.ft_interval.as_ref().map_or(1, |w| w.interval) {
            self.check_ft_window_closed()?;
            self.set_ft_interval(interval);
            println!("[train] FT update interval {interval} from superbatch {sb}");
        }
        Ok(())
    }

    /// Learning rate of each packed optimizer range, in launch order.
    pub(super) fn ft_range_rates(&self, lr: f32) -> [f32; 6] {
        let (piece, threat) = self.optim_groups.ft_row_learning_rates(lr);
        let (pair, square) = self.optim_groups.threat_virtual_learning_rates(lr);
        let king = lr * self.optim_groups.king_virtual_lr_mult;
        [lr, pair, square, king, piece, threat]
    }

    pub(super) fn ft_window_is_open(&self) -> bool {
        self.ft_interval.as_ref().is_some_and(|w| w.steps != 0)
    }

    /// Whether the optimizer updates the FT weights on step `step`.
    pub(super) fn ft_window_closes(&self, step: u64) -> bool {
        self.ft_interval.as_ref().is_none_or(|w| {
            // Before the variance estimate is usable the update has no denominator, which the
            // window's constants still express, but those steps are few and large.
            let (_, denom, ..) = self.optimizer.kernel_scalars(
                step,
                self.beta1(),
                BETA2,
                N_SMA_THRESHOLD,
                EPS,
                self.adam_bias_correction,
            );
            step.is_multiple_of(w.interval) || denom == 0
        })
    }

    /// Rows whose gradients of the open window this step's gather has to keep. `None` when no
    /// row holds one, so that the gather overwrites.
    pub(super) fn ft_window_rows(&self) -> Option<&DeviceBuffer<u32>> {
        self.ft_interval
            .as_ref()
            .filter(|w| w.steps != 0)
            .map(|w| &w.rows)
    }

    fn merge_rows(
        &self,
        target: &DeviceBuffer<u32>,
        source: &DeviceBuffer<u32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_in;
        // SAFETY: both masks have one entry per real row.
        unsafe {
            cuda_launch! {
                kernel: ft_window_merge_rows, stream: self.stream, module: self.module,
                config: cfg_1d(rows), args: [slice(target), slice(source), rows as u32]
            }
        }?;
        Ok(())
    }

    /// Call once every gradient of this step is in `ft_w_grad`. Makes `ws.ft_active_rows` cover
    /// the whole window if this step closes it, and records the step's rows otherwise. Returns
    /// false when the window stays open and the factorizer reductions can wait.
    pub(super) fn end_window_gradient(&self) -> Result<bool, Box<dyn std::error::Error>> {
        let Some(window) = &self.ft_interval else {
            return Ok(true);
        };
        let first = window.steps == 0;
        if self.ft_window_closes(self.step_count + 1) {
            if !first {
                self.merge_rows(&self.ws.ft_active_rows, &window.rows)?;
            }
            return Ok(true);
        }
        if first {
            memset_zero(&self.stream, &window.rows)?;
        }
        self.merge_rows(&window.rows, &self.ws.ft_active_rows)?;
        Ok(false)
    }

    /// Column norms for this step: the weights only change between windows, so the norms are
    /// computed at a window's first step and its later steps multiply in their own factor.
    pub(super) fn prepare_window_norms(
        &mut self,
        ft_out: usize,
        norm_lr: f32,
        norm_factor: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let first = !self.ft_window_is_open();
        if first {
            self.prepare_ft_fused_norms(ft_out)?;
        }
        if let Some(window) = &self.ft_interval {
            // SAFETY: both buffers hold one value per FT column.
            unsafe {
                cuda_launch! {
                    kernel: ft_window_norm_product, stream: self.stream, module: self.module,
                    config: cfg_1d(ft_out),
                    args: [slice(self.ft_norms), slice(window.norm_products), norm_factor,
                           norm_lr, EPS, ft_out as u32, u32::from(first)]
                }
            }?;
        }
        Ok(())
    }

    /// The master weights lack the updates of an open window, so they must not be read out.
    pub(super) fn check_ft_window_closed(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.ft_window_is_open() {
            return Err(
                "FT weights are inside an update window; close the superbatch before reading them"
                    .into(),
            );
        }
        Ok(())
    }

    /// Runs the FT update of this step, or only records its rates while the window stays open.
    pub(super) fn launch_or_defer_ft_update(
        &mut self,
        ft_out: usize,
        norm_lr: f32,
        step: FtFusedStep,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rates = self.ft_range_rates(step.lr);
        let closes = self.ft_window_closes(self.step_count);
        if let Some(window) = self.ft_interval.as_mut() {
            window.steps += 1;
            for (i, rate) in rates.into_iter().enumerate() {
                let rate = rate * step.step_size;
                window.rate_sums[i] += rate;
                window.weight_scales[i] *= (-step.weight_decay).mul_add(rate, 1.0);
            }
            window.last_step = Some((norm_lr, step));
            if !closes {
                return Ok(());
            }
        }
        self.launch_ft_fused_optimizer(ft_out, norm_lr, step)?;
        self.reset_ft_window();
        Ok(())
    }

    fn reset_ft_window(&mut self) {
        if let Some(window) = self.ft_interval.as_mut() {
            window.steps = 0;
            window.rate_sums = [0.0; 6];
            window.weight_scales = [1.0; 6];
        }
    }

    /// Kernel constants of each packed range for the window being closed.
    pub(super) fn ft_windows(&self, beta1: f32) -> Option<[FtUpdateWindow; 6]> {
        let window = self.ft_interval.as_ref()?;
        let beta2 = self.optimizer.kernel_beta2(BETA2);
        Some(std::array::from_fn(|i| {
            FtUpdateWindow::new(
                window.steps,
                beta1,
                beta2,
                window.rate_sums[i],
                window.weight_scales[i],
            )
        }))
    }

    /// Closes a window left open by a superbatch whose length is not a multiple of the interval.
    pub(super) fn finish_ft_window(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if !self.ft_window_is_open() {
            return Ok(());
        }
        let window = self.ft_interval.as_ref().expect("an open window");
        if window.bf16 {
            self.expand_bf16_window(&window.rows)?;
        }
        let (norm_lr, step) = window.last_step.expect("an open window has a step");
        self.merge_rows(&self.ws.ft_active_rows, &window.rows)?;
        self.reduce_ft_factor_gradients(true)?;
        self.launch_ft_fused_optimizer(
            self.ws.ft_out,
            norm_lr,
            FtFusedStep {
                lookahead: false,
                ..step
            },
        )?;
        self.reset_ft_window();
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use nnue_train::experiment::SpeedOptions;
    use shogi_features::{FeatureSet, ThreatProfile};

    pub(crate) const BATCH: usize = 64;
    pub(crate) const FT_OUT: usize = 128;
    const LR: f32 = 1e-3;
    /// Rate of the checked window. With its decay and norm-loss factors it is large enough for
    /// every part of the update to show in the weights.
    const WINDOW_LR: f32 = 0.3;
    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    /// Without a Threat width the trainer has no Threat rows.
    pub(crate) fn trainer(
        ctx: &std::sync::Arc<CudaContext>,
        interval: Option<u64>,
        gather: PartialGather,
        dense_rows: Option<usize>,
        threat_width: impl Into<Option<usize>>,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let pieces = FeatureSet::HalfKaHmMerged
            .spec()
            .with_packed_rows()
            .with_ft_factorize();
        let spec = match threat_width.into() {
            Some(width) => pieces
                .with_threat_profile(ThreatProfile::StepAttacker)
                .with_threat_width(width)
                .with_threat_square_factorize(),
            None => pieces,
        };
        let mut t = GpuTrainer::new(
            ctx,
            BATCH,
            FT_OUT,
            16,
            64,
            LayerStackHead::DenseConcat,
            4,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                tf32: true,
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ft_state_host: false,
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.02, None, None, None, None, None, None),
            Some(1e-4),
            None,
            &LayerStackInit::default_uniform(),
        )?;
        t.force_gather_for_test(gather)?;
        // A fresh trainer starts its lookahead weights at zero, which would kill the activations.
        let weights = t.ft_w.to_host_vec(&t.stream)?;
        t.ft_w_slow.copy_from_host(&t.stream, &weights)?;
        t.optim_groups.ft_piece_lr_mult = 0.25;
        t.optim_groups.threat_lr_mult = 0.5;
        t.optim_groups.threat_pair_virtual_lr_mult = 0.75;
        t.optim_groups.threat_square_virtual_lr_mult = 3.0;
        t.ft_qa = FtQa::Qa255;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.enable_ft_weight_qat()?;
        t.configure_ft_sampling(0.5_f32, 91)?;
        t.configure_speed(SpeedOptions {
            ft_update_interval: interval.map(Into::into),
            ft_dense_rows: dense_rows,
            ..Default::default()
        })?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// The first Threat row, or a piece row far from row 0 without Threat rows.
    pub(crate) fn second_block(spec: shogi_features::FeatureSetSpec) -> i32 {
        let row = match spec.threat_dims() {
            0 => spec.piece_rows() / 2,
            _ => spec.piece_rows(),
        };
        row as i32
    }

    /// A pair of a piece row and a row of the second block that every position uses before `seed`
    /// 20 and then only at 21, and another pair used again only at 22.
    fn late_rows(spec: shogi_features::FeatureSetSpec) -> [[i32; 2]; 2] {
        let base = second_block(spec);
        [[1, base + 1], [2, base + 2]]
    }

    fn batch(spec: shogi_features::FeatureSetSpec, seed: i32) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(BATCH, spec);
        let rows = spec.ft_in() as i32;
        let late = late_rows(spec);
        for list in [&mut batch.stm_indices, &mut batch.nstm_indices] {
            for index in list.iter_mut() {
                *index = (*index % 5000 * 57 + seed * 57 * 1000).rem_euclid(rows);
                if late.as_flattened().contains(index) {
                    *index += late.len() as i32;
                }
            }
        }
        for (i, pair) in late.into_iter().enumerate() {
            if seed < 20 || seed == 21 + i as i32 {
                for position in batch.stm_indices.chunks_exact_mut(spec.max_active()) {
                    position[2 * i..][..2].copy_from_slice(&pair);
                }
            }
        }
        for (i, score) in batch.score.iter_mut().enumerate() {
            *score = i as f32 * 31.0 - 900.0;
        }
        batch
    }

    fn close(a: &[f32], b: &[f64], relative: f64, floor: f64, name: &str) {
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            let x = f64::from(x);
            assert!(
                (x - y).abs() <= relative * y.abs() + floor,
                "{name} {i}: {x} {y}"
            );
        }
    }

    #[test]
    fn bf16_window_restores_real_rows() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, dense, steps) in [
            (64, None, 3),
            (FT_OUT, Some(128), 3),
            (64, Some(128), 2),
            (FT_OUT, None, 1),
        ] {
            let mut results = Vec::new();
            for packed in [false, true] {
                let mut t = trainer(&ctx, Some(3), PartialGather::InterleavedTile, dense, width)?;
                if packed {
                    t.enable_bf16_window(dense.is_some() && steps == 2)?;
                }
                t.step_count = 9;
                let stale = vec![f32::NAN; t.ft_w_grad.len()];
                t.ft_w_grad.copy_from_host(&t.stream, &stale)?;
                for seed in 20..20 + steps {
                    t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?;
                }
                assert_eq!(t.ft_window_is_open(), steps < 3);
                t.finish_ft_window()?;
                let (_, mut g) = t.ft_forward_state_to_host_for_test()?;
                g.truncate(t.feature_set.ft_weight_len(FT_OUT));
                results.push(g);
            }
            let (mut norm, mut error) = (0.0, 0.0);
            for (&x, &y) in results[0].iter().zip(&results[1]) {
                norm += f64::from(x).powi(2);
                error += (f64::from(x) - f64::from(y)).powi(2);
            }
            assert!(
                norm > 0.0 && (error / norm).sqrt() < 0.015,
                "width {width}, steps {steps}, error {error}, norm {norm}"
            );
        }
        Ok(())
    }

    /// The window's gradient is the sum of the gradients each step would produce alone, and the
    /// FT weights and their forward copy move only on the closing step. The gradient left by an
    /// earlier window must not show up in rows that appear on a later step of the window.
    #[test]
    fn window_sums_gradients_and_updates_once() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let plain = SpeedOptions::default();
        let kept = SpeedOptions {
            ft_grad_keep_from_l1: true,
            ..Default::default()
        };
        let kept_lazy = SpeedOptions {
            ft_lazy_moments: true,
            ..kept.clone()
        };
        let together = SpeedOptions {
            ft_u8_activation: true,
            ft_lazy_moments: true,
            ..kept.clone()
        };
        let int8 = |options: &SpeedOptions| SpeedOptions {
            ft_grad_gather_i8: true,
            ..options.clone()
        };
        let (plain_i8, kept_i8, together_i8) = (int8(&plain), int8(&kept), int8(&together));
        for (gather, dense_rows, threat_width, options) in [
            (PartialGather::Row, None, Some(64), &plain),
            (PartialGather::Row, Some(256), Some(64), &plain),
            (PartialGather::Tile, None, Some(FT_OUT), &plain),
            (PartialGather::Tile, Some(256), Some(64), &plain),
            (PartialGather::Interleaved, None, Some(64), &plain),
            (PartialGather::Interleaved, Some(256), Some(64), &plain),
            (PartialGather::Interleaved, Some(256), Some(FT_OUT), &plain),
            (PartialGather::InterleavedTile, None, Some(FT_OUT), &plain),
            (PartialGather::InterleavedTile, Some(256), Some(64), &plain),
            (
                PartialGather::InterleavedTile,
                Some(256),
                Some(FT_OUT),
                &plain,
            ),
            (PartialGather::Tile, Some(256), Some(64), &kept),
            (PartialGather::Interleaved, None, Some(64), &kept),
            (PartialGather::Interleaved, Some(256), Some(64), &kept),
            (PartialGather::InterleavedTile, None, Some(FT_OUT), &kept),
            (
                PartialGather::InterleavedTile,
                Some(256),
                Some(FT_OUT),
                &kept,
            ),
            (PartialGather::Tile, Some(256), Some(64), &together),
            (PartialGather::Interleaved, None, Some(64), &together),
            (
                PartialGather::InterleavedTile,
                Some(256),
                Some(FT_OUT),
                &together,
            ),
            (PartialGather::Interleaved, None, Some(64), &plain_i8),
            (
                PartialGather::InterleavedTile,
                Some(256),
                Some(64),
                &plain_i8,
            ),
            (PartialGather::Interleaved, Some(256), Some(64), &kept_i8),
            (PartialGather::InterleavedTile, None, Some(FT_OUT), &kept_i8),
            (PartialGather::Interleaved, None, Some(64), &together_i8),
            (
                PartialGather::InterleavedTile,
                Some(256),
                Some(FT_OUT),
                &together_i8,
            ),
            (PartialGather::Row, None, None, &plain),
            (PartialGather::Row, Some(256), None, &plain),
            (PartialGather::Tile, None, None, &plain),
            (PartialGather::Tile, Some(256), None, &plain),
            (PartialGather::Interleaved, Some(256), None, &plain),
            (PartialGather::InterleavedTile, None, None, &plain),
            (PartialGather::Row, Some(256), None, &kept),
            (PartialGather::Tile, None, None, &kept_lazy),
            (PartialGather::InterleavedTile, Some(256), None, &kept_lazy),
        ] {
            let mut t = trainer(&ctx, Some(3), gather, dense_rows, threat_width)?;
            if options.ft_u8_activation {
                t.configure_ft_i8(true)?;
                t.enable_ft_weight_qat()?;
                t.sync_ft_forward_weights()?;
            }
            t.configure_speed(SpeedOptions {
                ft_update_interval: Some(3.into()),
                ft_dense_rows: dense_rows,
                ..options.clone()
            })?;
            for seed in 0..9 {
                t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?;
            }
            assert!(!t.ft_window_is_open());
            t.set_skip_optimizer_for_test(true);
            let real = t.feature_set.ft_weight_len(FT_OUT);
            let mut expected = vec![0.0_f64; t.ft_w_grad.len()];
            let interval = t.ft_interval.take();
            for seed in 20..23 {
                // The draw depends on the step count, which skipped updates do not advance.
                t.step_count += (seed - 20) as u64;
                t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?;
                t.step_count -= (seed - 20) as u64;
                let (_, gradient) = t.ft_forward_state_to_host_for_test()?;
                for (sum, g) in expected.iter_mut().zip(gradient) {
                    *sum += f64::from(g);
                }
            }
            t.ft_interval = interval;
            t.optim_groups.ft.weight_decay = 5.0;
            t.norm_loss_factor = Some(1.0);
            t.set_skip_optimizer_for_test(false);
            let weights = t.ft_w.to_host_vec(&t.stream)?;
            t.store_ft_idle_moments()?;
            let before = FtState::read(&t)?;
            let dense = t.l1_w.to_host_vec(&t.stream)?;
            // Only the FT gradient is of interest: keep the layers after the FT in place so that
            // the three steps see the same network as above.
            let saved: Vec<Vec<f32>> = dense_state(&t)?;
            let stale = vec![f32::NAN; t.ft_w_grad.len()];
            t.ft_w_grad.copy_from_host(&t.stream, &stale)?;
            let late = late_rows(t.feature_set).map(|pair| pair.map(|row| row as usize));
            for seed in 20..22 {
                t.step(&batch(t.feature_set, seed).as_ref(), WINDOW_LR, 0.0, LOSS)?;
                assert!(t.ft_window_is_open());
                assert!(t.weights_for_export().is_err());
                assert_eq!(t.ft_w.to_host_vec(&t.stream)?, weights);
                assert_ne!(t.l1_w.to_host_vec(&t.stream)?, dense);
                restore_dense_state(&mut t, &saved)?;
                let window_rows = t.ft_window_rows().ok_or("a window with gradients")?;
                let window_rows = window_rows.to_host_vec(&t.stream)?;
                let marks = late.map(|pair| pair.map(|row| window_rows[row]));
                assert_eq!(marks, [[seed as u32 - 20; 2], [0; 2]]);
            }
            t.step(&batch(t.feature_set, 22).as_ref(), WINDOW_LR, 0.0, LOSS)?;
            assert!(!t.ft_window_is_open());
            let index = t.stm_index.as_ref().map(|stm| &stm.offsets);
            if let (Some(_), Some(offsets)) = (dense_rows, index) {
                // The piece row has no reference in the index, so only the gather can initialize it.
                let offsets = offsets.to_host_vec(&t.stream)?;
                assert_eq!(offsets[late[1][0]], offsets[late[1][0] + 1]);
            }
            let (forward, gradient) = t.ft_forward_state_to_host_for_test()?;
            check_replayed_update(&t, &before, &gradient)?;
            let scale = expected.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
            assert!(scale > 0.0);
            for &row in late.as_flattened() {
                let (start, width) = t.feature_set.ft_row_layout(row, FT_OUT);
                assert!(expected[start..start + width].iter().any(|&g| g != 0.0));
            }
            close(
                &gradient[..real],
                &expected[..real],
                1e-4,
                1e-5 * scale,
                "real",
            );
            close(
                &gradient[real..],
                &expected[real..],
                1e-4,
                1e-5 * scale,
                "shared",
            );
            t.sync_ft_forward_weights()?;
            // Packed signed bytes read as FP16 can be NaN.
            let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
            let synced = t.ft_forward_state_to_host_for_test()?.0;
            assert!(synced.map(bits) == forward.map(bits));
            t.weights_for_export()?;
            assert_eq!(t.partial_gather, gather);
            assert_eq!(t.u8_activation(), options.ft_u8_activation);
            assert_eq!(t.kept_rows.is_some(), options.ft_grad_keep_from_l1);
            assert_eq!(t.lazy_moments.is_some(), options.ft_lazy_moments);
            assert_eq!(t.int8_gradient.is_some(), options.ft_grad_gather_i8);
        }
        Ok(())
    }

    struct FtState {
        weights: Vec<f32>,
        momentum: Vec<f32>,
        velocity: Vec<f32>,
        slow: Vec<f32>,
    }

    impl FtState {
        fn read(t: &GpuTrainer) -> Result<Self, Box<dyn std::error::Error>> {
            Ok(Self {
                weights: t.ft_w.to_host_vec(&t.stream)?,
                momentum: t.ft_w_m.to_host_f32(&t.stream, FT_OPT_M_SCALE)?,
                velocity: t.ft_w_v.to_host_f32(&t.stream, FT_OPT_V_SCALE)?,
                slow: t.ft_slow().to_host_vec(&t.stream)?,
            })
        }
    }

    /// Replays the three steps of the window that just closed one by one on the host, giving each
    /// a third of the summed gradient, and compares the weights after the lookahead.
    fn check_replayed_update(
        t: &GpuTrainer,
        before: &FtState,
        gradient: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        const STEPS: u64 = 3;
        assert!(t.step_count.is_multiple_of(RANGER_K));
        let lr = f64::from(WINDOW_LR);
        let (b1, b2) = (f64::from(t.beta1()), f64::from(BETA2));
        let width = t.feature_set.threat_width(FT_OUT);
        let real = t.feature_set.ft_weight_len(FT_OUT);
        let piece_virtual_end = real + t.feature_set.piece_inputs() * FT_OUT;
        // (end, row width, learning-rate multiplier) in memory order.
        let ranges = [
            (t.ft_threat_start(), FT_OUT, 0.25),
            (real, width, 0.5),
            (piece_virtual_end, FT_OUT, 1.0),
            (t.threat_square_base(), width, 0.75),
            (t.king_region_base(), width, 0.5 * 3.0),
        ];
        assert_eq!(t.king_region_base(), before.weights.len());
        let mut layout = Vec::with_capacity(before.weights.len());
        for (end, row_width, multiplier) in ranges {
            let begin = layout.len();
            assert!(begin < end || (begin == end && t.feature_set.threat_dims() == 0));
            // The halves of a narrow row belong to the first columns of each perspective half.
            layout.extend((0..end - begin).map(|i| match i % row_width {
                c if c < row_width / 2 => (c, multiplier),
                c => (FT_OUT / 2 + c - row_width / 2, multiplier),
            }));
        }
        let mut norms = [0.0_f64; FT_OUT];
        for (&w, &(column, _)) in before.weights.iter().zip(&layout) {
            norms[column] += f64::from(w).powi(2);
        }
        let norm_scale = norms.map(|sum| {
            let correction = 2.0 * (1.0 - 1.0 / (sum.sqrt() + f64::from(EPS)));
            (1.0 - lr * correction).powi(STEPS as i32)
        });
        let step_sizes: Vec<f64> = (t.step_count - STEPS + 1..=t.step_count)
            .map(|step| {
                let (step_size, denom, ..) = t.optimizer.kernel_scalars(
                    step,
                    t.beta1(),
                    BETA2,
                    N_SMA_THRESHOLD,
                    EPS,
                    t.adam_bias_correction,
                );
                assert_ne!(denom, 0);
                f64::from(step_size)
            })
            .collect();
        // The kernel spreads the rates evenly over the window, too.
        let mean_step_size = step_sizes.iter().sum::<f64>() / STEPS as f64;
        let after = t.ft_w.to_host_vec(&t.stream)?;
        let mut moved = [0.0_f64; 5];
        for (i, &(column, multiplier)) in layout.iter().enumerate() {
            let g = f64::from(gradient[i]);
            let mut m = f64::from(before.momentum[i]);
            let v = b2.powi(STEPS as i32) * f64::from(before.velocity[i]) + (1.0 - b2) * g * g;
            let mut w = f64::from(before.weights[i]) * norm_scale[column];
            for step_size in &step_sizes {
                w *= 1.0 - 5.0 * lr * multiplier * step_size;
            }
            for _ in 0..STEPS {
                m = b1 * m + (1.0 - b1) * g / STEPS as f64;
                w -= lr * multiplier * mean_step_size * m / (v.sqrt() + f64::from(EPS));
            }
            let slow = f64::from(before.slow[i]);
            let expected = slow + f64::from(RANGER_ALPHA) * (w - slow);
            let actual = f64::from(after[i]);
            let change = expected - f64::from(before.weights[i]);
            assert!(
                (actual - expected).abs() <= 1e-3 * change.abs() + 3e-7 * expected.abs() + 1e-7,
                "weight {i}: {actual} {expected}, before {}",
                before.weights[i]
            );
            let range = ranges
                .iter()
                .position(|&(end, ..)| i < end)
                .expect("a range");
            moved[range] = moved[range].max(change.abs());
        }
        let mut begin = 0;
        for (&(end, ..), &moved) in ranges.iter().zip(&moved) {
            assert!(begin == end || moved > 1e-5, "{begin}..{end}: {moved}");
            begin = end;
        }
        Ok(())
    }

    fn dense_buffers(t: &mut GpuTrainer) -> [&mut DeviceBuffer<f32>; 11] {
        [
            &mut t.ft_b,
            &mut t.l1_w,
            &mut t.l1_b,
            &mut t.l1_shared_weight,
            &mut t.l1_shared_bias,
            &mut t.l2_w,
            &mut t.l2_b,
            &mut t.l3_w,
            &mut t.l3_b,
            &mut t.ft_b_m,
            &mut t.l1_w_m,
        ]
    }

    fn dense_state(t: &GpuTrainer) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
        [
            &t.ft_b,
            &t.l1_w,
            &t.l1_b,
            &t.l1_shared_weight,
            &t.l1_shared_bias,
            &t.l2_w,
            &t.l2_b,
            &t.l3_w,
            &t.l3_b,
            &t.ft_b_m,
            &t.l1_w_m,
        ]
        .into_iter()
        .map(|b| Ok(b.to_host_vec(&t.stream)?))
        .collect()
    }

    fn restore_dense_state(
        t: &mut GpuTrainer,
        saved: &[Vec<f32>],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let stream = t.stream.clone();
        for (buffer, values) in dense_buffers(t).into_iter().zip(saved) {
            buffer.copy_from_host(&stream, values)?;
        }
        t.sync_ft_qat_bias()?;
        t.sync_stack_forward_weights()
    }

    #[test]
    fn superbatch_end_closes_a_short_window() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for threat_width in [Some(64), None] {
            let mut t = trainer(&ctx, Some(6), PartialGather::Tile, None, threat_width)?;
            for seed in 0..8 {
                t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?;
            }
            assert!(t.ft_window_is_open());
            let before = t.ft_w.to_host_vec(&t.stream)?;
            t.finish_clamp_superbatch()?;
            assert!(!t.ft_window_is_open());
            let after = t.ft_w.to_host_vec(&t.stream)?;
            assert_ne!(before, after);
            assert!(after.iter().all(|w| w.is_finite()));
            // The next window starts from a clean gradient at a step that is not a multiple of six.
            for seed in 8..13 {
                assert!(
                    t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?
                        .is_finite()
                );
                assert_eq!(t.ft_window_is_open(), !t.step_count.is_multiple_of(6));
            }
        }
        Ok(())
    }

    /// Without int8 forward weights the windows leave the FT weights unbounded.
    #[test]
    fn windows_keep_weights_beyond_i8() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        let mut t = trainer(&ctx, Some(3), PartialGather::Tile, None, None)?;
        let mut weights = t.ft_w.to_host_vec(&t.stream)?;
        weights[..FT_OUT].fill(1.5);
        weights[FT_OUT..2 * FT_OUT].fill(-1.5);
        t.ft_w.copy_from_host(&t.stream, &weights)?;
        t.ft_w_slow.copy_from_host(&t.stream, &weights)?;
        t.sync_ft_forward_weights()?;
        for variant in 0..6 {
            let batch = uniform_batch(t.feature_set, variant % 3, BATCH);
            t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
        }
        let exported = t.weights_for_export()?.ft_w;
        let (forward, _) = t.ft_forward_state_to_host_for_test()?;
        let forward = forward.ok_or("a forward copy")?;
        for column in 0..FT_OUT {
            assert!(exported[column] > 1.4 && forward[column] > 1.4);
            assert!(exported[FT_OUT + column] < -1.4 && forward[FT_OUT + column] < -1.4);
        }
        Ok(())
    }

    /// Positions that are all equal, so that no sum depends on the order of atomic updates. The
    /// features change with `variant`.
    pub(crate) fn uniform_batch(
        spec: shogi_features::FeatureSetSpec,
        variant: i32,
        positions: usize,
    ) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(BATCH, spec);
        batch.score.fill(500.0);
        batch.nnz.fill(4);
        batch.bucket_idx.fill(1);
        let base = second_block(spec);
        for side in [&mut batch.stm_indices, &mut batch.nstm_indices] {
            side.fill(-1);
            for row in side.chunks_exact_mut(spec.max_active()) {
                row[..4].copy_from_slice(&[0, 1 + variant, base, base + 1 + variant]);
            }
            side.truncate(positions * spec.max_active());
        }
        batch.n_pos = positions;
        batch.nnz.truncate(positions);
        batch.bucket_idx.truncate(positions);
        batch.score.truncate(positions);
        batch.wdl.truncate(positions);
        batch
    }

    /// Checkpoint state and forward copy.
    pub(crate) type FullState = (LayerStackRawCheckpointState, Vec<u16>);

    pub(crate) fn full_state(t: &GpuTrainer) -> Result<FullState, Box<dyn std::error::Error>> {
        let forward = t.partial_ft_w_h.as_ref().expect("packed forward weights");
        Ok((
            t.raw_checkpoint_state_to_host()?,
            forward
                .to_host_vec(&t.stream)?
                .into_iter()
                .map(f16::to_bits)
                .collect(),
        ))
    }

    /// A run that writes only the master on lookahead steps gives the same bits as one that
    /// also copies it to the slow weights after each step, across superbatch ends with weight
    /// clamping and a resume, for full and short batches.
    #[test]
    fn lookahead_writes_one_buffer() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (interval, threat_width) in [
            (None, Some(64)),
            (Some(3), Some(64)),
            (Some(3), Some(FT_OUT)),
            (Some(6), Some(FT_OUT)),
            (Some(3), None),
        ] {
            let create = || -> Result<GpuTrainer, Box<dyn std::error::Error>> {
                let mut t = trainer(
                    &ctx,
                    interval,
                    PartialGather::Interleaved,
                    None,
                    threat_width,
                )?;
                t.ft_weight_clamp_i8 = true;
                t.threat_weight_clamp_i8 = threat_width.is_some();
                t.ft_weight_clamp_i8_interval = Some(0);
                // The FP64 norm sums can round differently from run to run.
                t.norm_loss_factor = None;
                let mut weights = t.ft_w.to_host_vec(&t.stream)?;
                let threat = t.ft_threat_start();
                for start in [0, threat] {
                    weights[start..start + 8].fill(1.4);
                }
                t.ft_w.copy_from_host(&t.stream, &weights)?;
                t.ft_w_slow.copy_from_host(&t.stream, &weights)?;
                t.sync_ft_forward_weights()?;
                Ok(t)
            };
            let mut t = create()?;
            let mut copying = create()?;
            let spec = t.feature_set;
            let initial = t.ft_w.cu_deviceptr();
            for step in 1..=12_u64 {
                let positions = if step % 5 == 0 { 48 } else { BATCH };
                let batch = uniform_batch(spec, (step % 3) as i32, positions);
                t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                copying.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                copying.restore_ft_slow()?;
                if matches!(step, 6 | 8 | 12) {
                    t.finish_clamp_superbatch()?;
                    copying.finish_clamp_superbatch()?;
                }
                match step {
                    ..=6 => assert_eq!(t.ft_w.cu_deviceptr(), initial),
                    7 => {}
                    _ => assert_ne!(t.ft_w.cu_deviceptr(), initial),
                }
                if step != 7 {
                    assert_eq!(t.ft_slow_in_master, matches!(step, 6 | 12), "step {step}");
                }
                assert!(!copying.ft_slow_in_master);
                if !t.ft_window_is_open() {
                    assert!(full_state(&t)? == full_state(&copying)?, "step {step}");
                }
            }

            let path = std::env::temp_dir().join(format!(
                "tatara-lookahead-{}-{interval:?}-{threat_width:?}.ckpt",
                std::process::id()
            ));
            assert!(t.ft_slow_in_master);
            t.save_raw_checkpoint(
                &path,
                1,
                &CheckpointProducer::run_id_only("lookahead"),
                None,
            )?;
            // The resumed trainer is itself just past a lookahead when it loads the file.
            copying.ft_slow_in_master = true;
            copying.load_raw_checkpoint(&path, false)?;
            std::fs::remove_file(path)?;
            assert!(!copying.ft_slow_in_master);
            copying.sync_ft_forward_weights()?;
            for step in 0..3 {
                for trainer in [&mut t, &mut copying] {
                    trainer.step(&uniform_batch(spec, step, BATCH).as_ref(), LR, 0.0, LOSS)?;
                }
            }
            for trainer in [&mut t, &mut copying] {
                trainer.finish_clamp_superbatch()?;
                assert!(!trainer.ft_slow_in_master);
            }
            assert!(full_state(&t)?.0 == full_state(&copying)?.0);
        }
        Ok(())
    }

    #[test]
    fn scheduled_interval_changes_at_superbatch_starts() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for threat_width in [Some(64), None] {
            check_interval_schedule(&ctx, threat_width)?;
        }
        Ok(())
    }

    fn check_interval_schedule(
        ctx: &std::sync::Arc<CudaContext>,
        threat_width: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        const STEPS: u64 = 7;
        let mut plain = trainer(ctx, None, PartialGather::Tile, None, threat_width)?;
        let mut scheduled = trainer(ctx, None, PartialGather::Tile, None, threat_width)?;
        // The second round starts at superbatch 3, like a resumed run.
        for (superbatches, starts_plain) in [(1..=5, true), (3..=4, false)] {
            scheduled.configure_speed(SpeedOptions {
                ft_update_interval: Some("1,3@2,6@4,1@5".parse()?),
                ..Default::default()
            })?;
            for sb in superbatches {
                let interval = [1, 3, 3, 6, 1][sb - 1];
                scheduled.begin_ft_qat_superbatch(sb)?;
                assert_eq!(scheduled.ft_interval.is_none(), interval == 1);
                assert_eq!(scheduled.idle_ft_interval.is_some(), interval == 1);
                let mut deferred = 0;
                for seed in 0..STEPS as i32 {
                    let batch = batch(scheduled.feature_set, seed);
                    scheduled.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                    deferred += u64::from(scheduled.ft_window_is_open());
                    // Steps before the variance estimate is usable always update.
                    if !(starts_plain && sb <= 2) {
                        assert_eq!(
                            scheduled.ft_window_is_open(),
                            !scheduled.step_count.is_multiple_of(interval)
                        );
                    }
                    if starts_plain && sb == 1 {
                        plain.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                    }
                }
                assert_eq!(deferred > 0, interval > 1);
                scheduled.finish_clamp_superbatch()?;
                assert!(!scheduled.ft_window_is_open());
                scheduled.weights_for_export()?;
                if starts_plain && sb == 1 {
                    let expected = plain.ft_w.to_host_vec(&plain.stream)?;
                    let actual = scheduled.ft_w.to_host_vec(&scheduled.stream)?;
                    // Two plain runs differ by up to 1e-9: their atomic sums add in any order.
                    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
                        assert!((e - a).abs() <= 1e-7, "weight {i}: {a} {e}");
                    }
                }
            }
        }
        // A switch must not drop the gradients of an open window.
        scheduled.begin_ft_qat_superbatch(4)?;
        while !scheduled.ft_window_is_open() {
            let batch = batch(scheduled.feature_set, 1);
            scheduled.step(&batch.as_ref(), LR, 0.0, LOSS)?;
        }
        assert!(scheduled.begin_ft_qat_superbatch(5).is_err());
        Ok(())
    }
}
