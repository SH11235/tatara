//! FT optimizer moments that are stored only for rows with a gradient.
//!
//! Without a gradient a row's moments only decay. Each real row therefore keeps the step its
//! stored moments belong to, and the FT update decays them by the steps since then when it reads
//! them. The factorizer rows collect the gradients of many real rows and are stored on every update.
use super::*;

/// Kernel parameter; must match `FtIdleMoments` in `native_kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FtIdleMoments {
    row_steps: u64,
    step: u32,
    log2_beta1: f32,
    log2_beta2: f32,
    padding: u32,
}

const _: () = assert!(std::mem::size_of::<FtIdleMoments>() == 24);

pub(super) struct FtLazyMoments {
    /// Step of the stored moments of each real row.
    row_steps: DeviceBuffer<u32>,
}

impl GpuTrainer {
    pub(super) fn new_ft_lazy_moments(
        &self,
        requested: bool,
    ) -> Result<Option<FtLazyMoments>, Box<dyn std::error::Error>> {
        if !requested {
            return Ok(None);
        }
        speed::reject_unmet(&[(
            self.precision_diagnostic.is_none()
                && self.ft_fused_optimizer_applies(self.step_count + 1),
            "--ft-lazy-moments conflicts with --freeze-ft, --psqt and --precision-steps, and a partial --threat-width must be divisible by 8",
        )])?;
        Ok(Some(FtLazyMoments {
            row_steps: DeviceBuffer::zeroed(&self.stream, self.ws.ft_in)?,
        }))
    }

    /// Last step whose FT update has run: the steps of an open update window are still to come.
    fn last_ft_update_step(&self) -> Result<u32, Box<dyn std::error::Error>> {
        let open = self.ft_interval.as_ref().map_or(0, |w| u64::from(w.steps));
        Ok(u32::try_from(self.step_count - open)?)
    }

    fn idle_moments_since(&self, step: u32, beta1: f32) -> Option<FtIdleMoments> {
        let log2 = |beta: f32| f64::from(beta).log2() as f32;
        self.lazy_moments.as_ref().map(|lazy| FtIdleMoments {
            row_steps: lazy.row_steps.cu_deviceptr(),
            step,
            log2_beta1: log2(beta1),
            log2_beta2: log2(self.optimizer.kernel_beta2(BETA2)),
            padding: 0,
        })
    }

    /// Kernel constants of the FT update about to run for the step `step_count`, or for the
    /// window that ends with it.
    pub(super) fn ft_idle_moments(
        &self,
        beta1: f32,
    ) -> Result<Option<FtIdleMoments>, Box<dyn std::error::Error>> {
        if self.lazy_moments.is_none() {
            return Ok(None);
        }
        if !self.ft_grad_active_rows_only {
            return Err("--ft-lazy-moments needs the rows with a gradient to be marked".into());
        }
        let mut step = self.last_ft_update_step()?;
        if self.ft_interval.is_none() {
            step -= 1;
        }
        Ok(self.idle_moments_since(step, beta1))
    }

    /// Records that the stored moments of the rows with a gradient, or of all rows, belong to
    /// the step `step_count`.
    pub(super) fn mark_ft_moment_rows(&self, all: bool) -> Result<(), Box<dyn std::error::Error>> {
        let Some(lazy) = &self.lazy_moments else {
            return Ok(());
        };
        let step = u32::try_from(self.step_count)?;
        // SAFETY: both buffers have one entry per real row.
        unsafe {
            cuda_launch! {
                kernel: ft_idle_moments_mark_rows, stream: self.stream, module: self.module,
                config: cfg_1d(self.ws.ft_in),
                args: [slice(lazy.row_steps), slice(self.ws.ft_active_rows), step, u32::from(all)]
            }
        }?;
        Ok(())
    }

    /// Brings the stored moments of all rows to the current step, for reading them out. The
    /// rounding of this extra store is what a run resumed from the saved values starts from.
    pub(super) fn store_ft_idle_moments(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.lazy_moments.is_none() {
            return Ok(());
        }
        self.check_ft_window_closed()?;
        let idle = self
            .idle_moments_since(self.last_ft_update_step()?, self.beta1())
            .expect("lazy moments are enabled");
        let ft_out = self.ws.ft_out;
        let threat_start = self.ft_threat_start();
        let real_end = self.feature_set.ft_weight_len(ft_out);
        let width = self.feature_set.threat_width(ft_out);
        for (begin, end, width, row_base) in [
            (0, threat_start, ft_out, 0),
            (threat_start, real_end, width, threat_start / ft_out),
        ] {
            if begin == end {
                continue;
            }
            let config = cfg_partial_ft_1d(end - begin);
            let (elements, width, row_base) = ((end - begin) as u64, width as u32, row_base as u32);
            // SAFETY: each thread updates one cell of a real row, and the range covers whole rows
            // from `row_base` on.
            unsafe {
                match (&self.ft_w_m, &self.ft_w_v) {
                    (MomentBuf::F16(m), MomentBuf::F16(v)) => cuda_launch! {
                        kernel: ft_idle_moments_store_fp16, stream: self.stream,
                        module: self.module, config: config,
                        args: [slice(m), slice(v), begin as u64, elements, width, row_base, idle]
                    },
                    (MomentBuf::F32(m), MomentBuf::F32(v)) => cuda_launch! {
                        kernel: ft_idle_moments_store, stream: self.stream,
                        module: self.module, config: config,
                        args: [slice(m), slice(v), begin as u64, elements, width, row_base, idle]
                    },
                    _ => unreachable!("ft_w m and v moment buffers always share precision"),
                }
            }?;
        }
        self.mark_ft_moment_rows(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::ft_interval::tests::{BATCH, FT_OUT, trainer, uniform_batch};
    use super::*;

    const LR: f32 = 1e-3;
    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    fn create(
        ctx: &std::sync::Arc<CudaContext>,
        interval: Option<u64>,
        threat_width: impl Into<Option<usize>>,
        lazy: bool,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let mut t = trainer(
            ctx,
            interval,
            PartialGather::Interleaved,
            None,
            threat_width,
        )?;
        t.norm_loss_factor = None;
        let mut options = t.speed.clone();
        options.ft_lazy_moments = lazy;
        t.configure_speed(options)?;
        Ok(t)
    }

    /// Runs the FT update of the next step on the given gradient.
    fn update(
        t: &mut GpuTrainer,
        active: &[u32],
        gradient: Option<&[f32]>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let stream = t.stream.clone();
        t.ws.ft_active_rows.copy_from_host(&stream, active)?;
        if let Some(gradient) = gradient {
            t.ft_w_grad.copy_from_host(&stream, gradient)?;
        }
        t.ft_grad_active_rows_only = true;
        t.step_count += 1;
        let beta1 = t.beta1();
        let (step_size, denom, eps, _) =
            t.optimizer
                .kernel_scalars(t.step_count, beta1, BETA2, N_SMA_THRESHOLD, EPS, false);
        assert_ne!(denom, 0);
        let step = FtFusedStep {
            lr: LR,
            step_size,
            denom,
            weight_decay: 0.01,
            eps,
            beta1,
            lookahead: t.step_count.is_multiple_of(RANGER_K),
        };
        t.launch_or_defer_ft_update(FT_OUT, LR, step)
    }

    fn moments(t: &GpuTrainer) -> Result<[Vec<f32>; 2], Box<dyn std::error::Error>> {
        Ok([
            t.ft_w_m.to_host_f32(&t.stream, FT_OPT_M_SCALE)?,
            t.ft_w_v.to_host_f32(&t.stream, FT_OPT_V_SCALE)?,
        ])
    }

    fn load_moments(
        t: &mut GpuTrainer,
        [m, v]: &[Vec<f32>; 2],
        fp16: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        t.fp16_opt_state = fp16;
        let stream = t.stream.clone();
        t.ft_w_m
            .copy_from_host_f32(&stream, m, fp16, FT_OPT_M_SCALE)?;
        t.ft_w_v
            .copy_from_host_f32(&stream, v, fp16, FT_OPT_V_SCALE)?;
        t.mark_ft_moment_rows(true)
    }

    /// Values in `[-scale, scale]`.
    fn pattern(len: usize, factor: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * factor % 2003) as f32 / 1001.0 - 1.0) * scale)
            .collect()
    }

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.iter()
            .map(|x| x.to_bits())
            .eq(b.iter().map(|x| x.to_bits()))
    }

    // Both trainers start with zero moments. Only the age of the idle rows
    // differs, so the full update and the expired-moment update must agree.
    #[test]
    fn expired_window_matches_fresh_zero_moments() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        let mut cold = create(&ctx, Some(3), 64, true)?;
        let mut fresh = create(&ctx, Some(3), 64, true)?;
        let len = cold.ft_w.len();
        let weights = pattern(len, 7919, 0.02);
        let slow = pattern(len, 31, 0.01);
        let rows = cold.feature_set.ft_in();
        for t in [&mut cold, &mut fresh] {
            t.ft_w.copy_from_host(&t.stream, &weights)?;
            t.ft_w_slow.copy_from_host(&t.stream, &slow)?;
            t.norm_loss_factor = Some(1e-4);
            t.ft_interval
                .as_mut()
                .unwrap()
                .norm_products
                .copy_from_host(&t.stream, &[0.999_f32; FT_OUT])?;
            t.step_count = 60;
            load_moments(t, &[vec![0.0; len], vec![0.0; len]], true)?;
            t.step_count = 6060;
            assert!(t.beta1().powi(6000) < 2.0_f32.powi(-30));
        }
        fresh.mark_ft_moment_rows(true)?;
        for window in 0..3 {
            let active: Vec<u32> = (0..rows)
                .map(|row| u32::from(window == 2 || row % 3 == 0))
                .collect();
            let mut gradient = pattern(len, 73, 0.0001);
            for (row, &live) in active.iter().enumerate() {
                if live == 0 {
                    let (i, width) = cold.feature_set.ft_row_layout(row, FT_OUT);
                    gradient[i..i + width].fill(f32::NAN);
                }
            }
            for t in [&mut cold, &mut fresh] {
                for step in 0..3 {
                    update(t, &active, (step == 0).then_some(gradient.as_slice()))?;
                }
            }
            let a = cold.ft_w.to_host_vec(&cold.stream)?;
            let b = fresh.ft_w.to_host_vec(&fresh.stream)?;
            assert!(a.iter().all(|v| v.is_finite()) && same_bits(&a, &b));
            assert!(same_bits(
                &cold.ft_slow().to_host_vec(&cold.stream)?,
                &fresh.ft_slow().to_host_vec(&fresh.stream)?
            ));
            assert_eq!(
                cold.ft_forward_state_to_host_for_test()?.0,
                fresh.ft_forward_state_to_host_for_test()?.0
            );
            for (x, y) in moments(&cold)?.iter().zip(moments(&fresh)?) {
                assert!(same_bits(x, &y));
            }
        }
        Ok(())
    }

    /// Idle runs of several lengths give the weights and moments of a run that stores every
    /// row, up to FP32 rounding, and rows with a gradient on every update give the same bits.
    #[test]
    fn idle_rows_match_storing_every_row() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (interval, threat_width) in [
            (None, Some(64)),
            (None, Some(FT_OUT)),
            (Some(3), Some(64)),
            (Some(3), Some(FT_OUT)),
            (None, None),
            (Some(3), None),
        ] {
            let mut lazy = create(&ctx, interval, threat_width, true)?;
            let mut every = create(&ctx, interval, threat_width, false)?;
            let spec = lazy.feature_set;
            let len = lazy.ft_w.len();
            let initial = lazy.ft_w.to_host_vec(&lazy.stream)?;
            let start = [
                pattern(len, 7919, 1e-3),
                pattern(len, 104_729, 1e-5)
                    .into_iter()
                    .map(f32::abs)
                    .collect(),
            ];
            for t in [&mut lazy, &mut every] {
                t.step_count = 60;
                load_moments(t, &start, false)?;
            }
            let rows = spec.ft_in();
            let steps_per_update = interval.unwrap_or(1) as usize;
            for step in 0..14 {
                let n = step / steps_per_update;
                let active: Vec<u32> = (0..rows)
                    .map(|row| u32::from([true, n.is_multiple_of(3), n == 1, false][row % 4]))
                    .collect();
                let mut gradient = pattern(len, 611_953 + 2 * n, 1e-3);
                for (row, _) in active.iter().enumerate().filter(|&(_, &live)| live == 0) {
                    let (begin, width) = spec.ft_row_layout(row, FT_OUT);
                    gradient[begin..begin + width].fill(f32::NAN);
                }
                update(&mut lazy, &active, Some(&gradient))?;
                update(&mut every, &active, Some(&gradient))?;
            }
            for t in [&mut lazy, &mut every] {
                t.finish_ft_window()?;
            }
            let forward = lazy.ft_forward_state_to_host_for_test()?.0;
            lazy.sync_ft_forward_weights()?;
            assert!(forward == lazy.ft_forward_state_to_host_for_test()?.0);

            let stored = moments(&lazy)?;
            let expected = moments(&every)?;
            let (weights, every_weights) = (
                lazy.ft_w.to_host_vec(&lazy.stream)?,
                every.ft_w.to_host_vec(&every.stream)?,
            );
            for row in 0..rows {
                let (begin, width) = spec.ft_row_layout(row, FT_OUT);
                let cells = begin..begin + width;
                let reference = match row % 4 {
                    0 => &expected,
                    3 => &start,
                    _ => continue,
                };
                for (stored, reference) in stored.iter().zip(reference) {
                    assert!(same_bits(&stored[cells.clone()], &reference[cells.clone()]));
                }
                if row % 4 == 0 {
                    assert!(same_bits(&weights[cells.clone()], &every_weights[cells]));
                }
            }
            let real = spec.ft_weight_len(FT_OUT);
            assert!(same_bits(&weights[real..], &every_weights[real..]));

            lazy.store_ft_idle_moments()?;
            let slow = [&lazy, &every].map(|t| t.ft_slow().to_host_vec(&t.stream));
            let [lazy_slow, every_slow] = slow;
            let (lazy_slow, every_slow) = (lazy_slow?, every_slow?);
            for i in 0..len {
                for (a, b) in [
                    (weights[i], every_weights[i]),
                    (lazy_slow[i], every_slow[i]),
                ] {
                    let size = b.abs().max(initial[i].abs());
                    let moved = (b - initial[i]).abs();
                    assert!(
                        (a - b).abs() <= 2e-6 * size + 1e-5 * moved + 1e-10,
                        "{i}: {a} {b}"
                    );
                }
            }
            // Gradients can cancel the initial moments, whose sizes set the rounding error.
            for ((a, b), size) in moments(&lazy)?.iter().zip(&expected).zip([1e-3, 1e-5]) {
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (a - b).abs() <= 4e-6 * b.abs() + 1e-7 * size,
                        "{i}: {a} {b}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Over a long idle run, FP16 moments that are rounded once stay closer to an FP64 decay
    /// than moments rounded on every step, and so do the weights. Moments that have decayed
    /// away are not read any more.
    #[test]
    fn long_idle_rows_follow_fp64() -> Result<(), Box<dyn std::error::Error>> {
        const STEPS: u64 = 2100;
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        let mut lazy = create(&ctx, None, 64, true)?;
        let mut every = create(&ctx, None, 64, false)?;
        let len = lazy.ft_w.len();
        let start = [
            pattern(len, 7919, 2e-4),
            pattern(len, 104_729, 5e-8)
                .into_iter()
                .map(f32::abs)
                .collect(),
        ];
        let idle = vec![0; lazy.feature_set.ft_in()];
        for t in [&mut lazy, &mut every] {
            t.step_count = 60;
            load_moments(t, &start, true)?;
            memset_zero(&t.stream, &t.ft_w_grad)?;
        }
        let start = moments(&lazy)?;
        let initial = lazy.ft_w.to_host_vec(&lazy.stream)?;
        for _ in 0..STEPS {
            update(&mut lazy, &idle, None)?;
            update(&mut every, &idle, None)?;
        }
        assert!(moments(&lazy)?[0][..FT_OUT] == start[0][..FT_OUT]);

        let real = lazy.feature_set.ft_weight_len(FT_OUT);
        let threat = lazy.ft_threat_start();
        let cells: Vec<usize> = (0..2000)
            .flat_map(|i| [i * 101, threat + i * 97])
            .filter(|&i| i < real)
            .collect();
        let (b1, b2) = (f64::from(lazy.beta1()), f64::from(BETA2));
        let rates = [(0.25, 0..threat), (0.5, threat..real)];
        let step_sizes: Vec<f64> = (61..=60 + STEPS)
            .map(|step| {
                let scalars = lazy.optimizer.kernel_scalars(
                    step,
                    lazy.beta1(),
                    BETA2,
                    N_SMA_THRESHOLD,
                    EPS,
                    false,
                );
                f64::from(LR) * f64::from(scalars.0)
            })
            .collect();
        let expected: Vec<f64> = cells
            .iter()
            .map(|&i| {
                let multiplier = rates.iter().find(|(_, r)| r.contains(&i)).unwrap().0;
                let mut w = f64::from(initial[i]);
                let mut slow = w;
                let (mut m, mut v) = (f64::from(start[0][i]), f64::from(start[1][i]));
                for (k, step_size) in step_sizes.iter().enumerate() {
                    let rate = multiplier * step_size;
                    m *= b1;
                    v *= b2;
                    w = w * (1.0 - f64::from(0.01_f32) * rate)
                        - rate * m / (v.sqrt() + f64::from(EPS));
                    if (k as u64 + 61).is_multiple_of(RANGER_K) {
                        w = slow + f64::from(RANGER_ALPHA) * (w - slow);
                        slow = w;
                    }
                }
                w
            })
            .collect();
        let weight_error = |t: &GpuTrainer| -> Result<f64, Box<dyn std::error::Error>> {
            let weights = t.ft_w.to_host_vec(&t.stream)?;
            Ok(cells
                .iter()
                .zip(&expected)
                .map(|(&i, w)| (f64::from(weights[i]) - w).abs())
                .sum::<f64>()
                / cells.len() as f64)
        };
        let errors = (weight_error(&lazy)?, weight_error(&every)?);
        assert!(errors.0 <= errors.1, "{errors:?}");
        assert!(errors.0 <= 1e-6, "{errors:?}");

        assert!(b1.powi(STEPS as i32) < 2.0_f64.powi(-30));
        let mut before = lazy.ft_w.to_host_vec(&lazy.stream)?;
        let nan = vec![f32::NAN; len];
        let stream = lazy.stream.clone();
        // Factorizer rows are always read, so only the real rows are replaced.
        let mut poisoned = moments(&lazy)?;
        for part in &mut poisoned {
            part[..real].copy_from_slice(&nan[..real]);
        }
        let (MomentBuf::F16(m), MomentBuf::F16(v)) = (&mut lazy.ft_w_m, &mut lazy.ft_w_v) else {
            unreachable!("FP16 moments")
        };
        let scales = [FT_OPT_M_SCALE, FT_OPT_V_SCALE];
        for ((buffer, values), scale) in [m, v].into_iter().zip(&poisoned).zip(scales) {
            let bits: Vec<f16> = values.iter().map(|x| (x * scale) as f16).collect();
            buffer.copy_from_host(&stream, &bits)?;
        }
        update(&mut lazy, &idle, None)?;
        let after = lazy.ft_w.to_host_vec(&lazy.stream)?;
        before.truncate(real);
        for (a, b) in after.iter().zip(&before) {
            assert!((a - b).abs() <= 1e-4 * b.abs(), "{a} {b}");
        }

        load_moments(&mut lazy, &start, true)?;
        lazy.step_count += STEPS;
        lazy.store_ft_idle_moments()?;
        let decay = b2.powi(STEPS as i32);
        let stored = [moments(&lazy)?, moments(&every)?];
        let velocity_error = stored.map(|[_, v]| {
            cells
                .iter()
                .map(|&i| (f64::from(v[i]) - decay * f64::from(start[1][i])).abs())
                .sum::<f64>()
        });
        assert!(velocity_error[0] < velocity_error[1], "{velocity_error:?}");
        Ok(())
    }

    /// A run resumed in the middle of idle runs continues with the same bits, whatever the
    /// trainer that loads the checkpoint did before.
    #[test]
    fn resumes_with_the_decayed_moments() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (interval, threat_width) in [(None, Some(64)), (Some(3), Some(FT_OUT)), (Some(3), None)]
        {
            let mut t = create(&ctx, interval, threat_width, true)?;
            let mut resumed = create(&ctx, interval, threat_width, true)?;
            let spec = t.feature_set;
            let train = |t: &mut GpuTrainer, variants: std::ops::Range<i32>| {
                for variant in variants {
                    let positions = if variant % 4 == 3 { 48 } else { BATCH };
                    let batch = uniform_batch(spec, variant, positions);
                    t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                }
                t.finish_clamp_superbatch()?;
                Ok::<_, Box<dyn std::error::Error>>(())
            };
            train(&mut t, 0..8)?;
            train(&mut resumed, 0..20)?;
            let row_steps = |t: &GpuTrainer| {
                let lazy = t.lazy_moments.as_ref().expect("lazy moments");
                lazy.row_steps.to_host_vec(&t.stream)
            };
            let steps = row_steps(&t)?;
            assert_eq!((steps[0], steps[1000]), (8, 0));
            assert!(steps.iter().any(|&s| s > 0 && s < 8));
            let path = std::env::temp_dir().join(format!(
                "tatara-lazy-moments-{}-{threat_width:?}.ckpt",
                std::process::id()
            ));
            t.save_raw_checkpoint(&path, 1, &CheckpointProducer::run_id_only("lazy"), None)?;
            resumed.load_raw_checkpoint(&path, false)?;
            std::fs::remove_file(path)?;
            resumed.sync_ft_forward_weights()?;
            for t in [&t, &resumed] {
                assert!(row_steps(t)?.iter().all(|&s| s == 8));
            }
            for t in [&mut t, &mut resumed] {
                train(t, 5..12)?;
            }
            assert!(t.raw_checkpoint_state_to_host()? == resumed.raw_checkpoint_state_to_host()?);

            t.set_freeze_ft(true);
            let error = t
                .new_ft_lazy_moments(true)
                .err()
                .expect("frozen FT weights");
            assert!(error.to_string().contains("--ft-lazy-moments conflicts"));
        }
        Ok(())
    }
}
