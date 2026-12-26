//! How many FT rows one thread of the fused optimizer updates.
use super::LARGE_L2_BYTES;

/// Row visits per optimizer thread. A thread adds up its part of a column norm in `f32`, so with
/// norm-loss the count changes the rounding of the next step's norms; nothing else depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OptimizerRows(usize);

impl OptimizerRows {
    const VARIABLE: &'static str = "TATARA_FT_OPTIMIZER_ROWS";
    /// Keeps enough blocks in flight for memory parallelism.
    pub(crate) const SHORT: Self = Self(4);
    /// Fewer blocks to launch, for a GPU whose large L2 serves the longer walks.
    pub(crate) const LONG: Self = Self(8);

    fn select(request: &str, l2_bytes: usize) -> Result<Self, String> {
        match request {
            "auto" if l2_bytes >= LARGE_L2_BYTES => Ok(Self::LONG),
            "auto" => Ok(Self::SHORT),
            "2" | "4" | "8" | "16" => Ok(Self(request.parse().expect("a listed number"))),
            _ => Err(format!(
                "{} must be auto, 2, 4, 8 or 16, not {request:?}",
                Self::VARIABLE
            )),
        }
    }

    /// The count for a GPU with this L2 size, or the one that the environment names.
    pub(super) fn at_start(l2_bytes: usize, training: bool) -> Result<Self, String> {
        let request = std::env::var_os(Self::VARIABLE).unwrap_or_else(|| "auto".into());
        let request = request.to_string_lossy();
        let rows = Self::select(&request, l2_bytes)?;
        if training {
            println!(
                "[ft] optimizer rows per thread: {} (request={request}, l2_bytes={l2_bytes})",
                rows.0
            );
        }
        Ok(rows)
    }

    pub(super) fn get(self) -> usize {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::super::ft_interval::tests::{
        BATCH, FT_OUT, FullState, full_state, trainer, uniform_batch,
    };
    use super::super::*;
    use super::*;
    use nnue_train::experiment::SpeedOptions;

    const LR: f32 = 1e-3;
    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    #[test]
    fn rows_follow_the_l2_size_unless_named() {
        for (request, l2_bytes, rows) in [
            ("auto", 0, 4),
            ("auto", 6 << 20, 4),
            ("auto", LARGE_L2_BYTES - 1, 4),
            ("auto", LARGE_L2_BYTES, 8),
            ("auto", 96 << 20, 8),
            ("4", 96 << 20, 4),
            ("8", 6 << 20, 8),
            ("2", 0, 2),
            ("16", 0, 16),
        ] {
            assert_eq!(
                OptimizerRows::select(request, l2_bytes),
                Ok(OptimizerRows(rows))
            );
        }
        for request in ["", "0", "3", "04", "32", "long"] {
            let error = OptimizerRows::select(request, 0).unwrap_err();
            assert!(error.contains("must be auto, 2, 4, 8 or 16"), "{error}");
        }
    }

    /// All four optimizer kernels give the same bits for every row count. Only the column norm
    /// sums, which add `f32` parts, may round differently.
    #[test]
    fn row_counts_give_the_same_bits() -> std::result::Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for (interval, ft_lazy_moments, threat_width) in [
            (None, false, 64),
            (None, false, FT_OUT),
            (Some(3), false, 64),
            (Some(3), false, FT_OUT),
            (None, true, 64),
            (None, true, FT_OUT),
            (Some(3), true, 64),
            (Some(3), true, FT_OUT),
        ] {
            let case = format!("{interval:?} {ft_lazy_moments} {threat_width}");
            let updates = |updates: u64| updates * interval.unwrap_or(1);
            let mut expected: Option<((FullState, _, _), Vec<f64>)> = None;
            let mut blocks = Vec::new();
            for rows in [
                OptimizerRows::SHORT,
                OptimizerRows::LONG,
                OptimizerRows(2),
                OptimizerRows(16),
            ] {
                let gather = PartialGather::Interleaved;
                let mut t = trainer(&ctx, interval, gather, None, threat_width)?;
                t.optimizer_rows = rows;
                t.configure_speed(SpeedOptions {
                    ft_lazy_moments,
                    ..t.speed.clone()
                })?;
                assert_eq!(t.ft_interval.is_some(), interval.is_some());
                assert_eq!(t.lazy_moments.is_some(), ft_lazy_moments);
                assert!(t.ft_fused_optimizer_applies(1));
                let n = t.feature_set.ft_weight_len(FT_OUT) - t.ft_threat_start();
                blocks.push(ft_fused_launch_config(n, threat_width, rows)?.grid_dim.0);

                let initial = full_state(&t)?;
                t.norm_loss_factor = None;
                for step in 0..updates(12) {
                    let positions = if step % 5 == 4 { 48 } else { BATCH };
                    let batch = uniform_batch(t.feature_set, (step % 4) as i32, positions);
                    t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                }
                let plain = full_state(&t)?;
                assert!(plain.0 != initial.0);

                // Norm sums can round differently from run to run, so one update reads given sums.
                // The dense layers have no such input and move only once the gradients are done.
                t.norm_loss_factor = Some(1.0);
                let given: Vec<f64> = (0..FT_OUT).map(|i| 1.5 + i as f64).collect();
                t.ft_norm_sums.copy_from_host(&t.stream, &given)?;
                t.ft_norm_sums_current = true;
                for step in 1..=updates(1) {
                    let lr = if step == updates(1) { LR } else { 0.0 };
                    let batch = uniform_batch(t.feature_set, step as i32, BATCH);
                    t.step(&batch.as_ref(), lr, 0.0, LOSS)?;
                }
                assert!(!t.ft_window_is_open());
                let sums = t.ft_norm_sums.to_host_vec(&t.stream)?;
                assert_ne!(sums, given);
                let ((_, mut groups), forward) = full_state(&t)?;
                let ft = groups.swap_remove(0);
                assert!(ft.1.0 != plain.0.1[0].1.0);
                let states = (plain, ft, forward);
                let Some((expected_states, expected_sums)) = &expected else {
                    expected = Some((states, sums));
                    continue;
                };
                assert!(&states == expected_states, "{case} {rows:?}");
                assert_eq!(sums.len(), expected_sums.len());
                for (a, b) in expected_sums.iter().zip(&sums) {
                    assert!(*a > 0.0 && (a - b).abs() <= 1e-6 * a, "{case}: {a} {b}");
                }
            }
            assert!(
                blocks[2] > blocks[0] && blocks[0] > blocks[1] && blocks[1] > blocks[3],
                "{blocks:?}"
            );
        }
        Ok(())
    }
}
