//! Speed options that promise the same bits must keep them when they run together.
use super::ft_interval::tests::{FullState, full_state, second_block, uniform_batch};
use super::speed::tests::{
    BATCH, FT_OUT, LOSS, Shape, integer_trainer, piece_shape, shape, shortened, uneven_batch,
};
use super::*;
use nnue_train::experiment::SpeedOptions;
use nnue_train::superbatch_schedule::SuperbatchSchedule;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const LR: f32 = 1e-3;

const FULL_THREAT: Shape = shape(FT_OUT, 16, FT_OUT);
const PIECES: Shape = piece_shape(FT_OUT, 16);

/// Rows of one width with the integer FT forward, trained for real.
fn trainer(
    ctx: &std::sync::Arc<CudaContext>,
    shape: Shape,
    gather: PartialGather,
) -> Result<GpuTrainer> {
    let mut t = integer_trainer(ctx, shape)?;
    t.force_gather_for_test(gather)?;
    t.set_skip_optimizer_for_test(false);
    let weights = t.ft_w.to_host_vec(&t.stream)?;
    t.ft_w_slow.copy_from_host(&t.stream, &weights)?;
    Ok(t)
}

fn together() -> SpeedOptions {
    SpeedOptions {
        l1_skip_zero_shared: true,
        l1_grad_from_levels: true,
        fuse_ft_forward_post: true,
        ft_dense_rows: Some(128),
        ft_update_interval: Some(3.into()),
        ft_u8_activation: true,
        ft_grad_keep_from_l1: true,
        ft_lazy_moments: true,
        batch_dense_optimizer: true,
        fuse_layerstack_tail: true,
        ft_grad_keep_norm_in_post: true,
        ..Default::default()
    }
}

/// Positions of a step are all equal, so no sum depends on the order of atomic updates.
fn step(t: &mut GpuTrainer, variant: i32, positions: usize) -> Result<()> {
    let batch = uniform_batch(t.feature_set, variant, positions);
    assert!(t.step(&batch.as_ref(), LR, 0.0, LOSS)?.is_finite());
    assert!(t.u8_activation() && t.fused_ft_post());
    Ok(())
}

fn assert_same_state(a: &FullState, b: &FullState, name: &str) {
    // Comparing with `assert!` keeps a failure from printing the weights.
    assert!(a.0 == b.0, "{name}: checkpoint state");
    assert!(a.1 == b.1, "{name}: forward copy");
}

/// Compare checkpoint and forward bits after both live and idle updates.
#[test]
fn packed_i8_optimizer_matches_generic_window() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
    for shape in [FULL_THREAT, shape(FT_OUT, 16, FT_OUT / 2)] {
        let mut states = Vec::new();
        for specialized in [false, true] {
            let mut t = trainer(&ctx, shape, PartialGather::InterleavedTile)?;
            t.configure_speed(together())?;
            t.packed_i8_launches = specialized.then_some(0);
            for i in 0..18 {
                step(&mut t, i / 6, BATCH)?;
            }
            t.finish_clamp_superbatch()?;
            assert_eq!(t.packed_i8_launches.unwrap_or_default() > 0, specialized);
            states.push(full_state(&t)?);
        }
        assert_same_state(&states[0], &states[1], "packed int8 optimizer");
    }
    Ok(())
}

/// The column-slab gather gives the bits of the plain one with every other option on.
#[test]
fn column_slab_gather_keeps_the_bits_of_a_whole_run() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
    for (shape, ft_dense_rows, ft_grad_gather_i8) in [
        (FULL_THREAT, None, false),
        (FULL_THREAT, Some(128), false),
        (FULL_THREAT, None, true),
        (FULL_THREAT, Some(128), true),
        (PIECES, None, false),
        (PIECES, Some(128), false),
        (PIECES, None, true),
        (PIECES, Some(128), true),
    ] {
        let mut states = Vec::new();
        for gather in [PartialGather::Interleaved, PartialGather::InterleavedTile] {
            let mut t = trainer(&ctx, shape, gather)?;
            t.configure_speed(SpeedOptions {
                ft_dense_rows,
                ft_grad_gather_i8,
                ..together()
            })?;
            let initial = t.ft_w.to_host_vec(&t.stream)?;
            for i in 0..15 {
                step(&mut t, i % 4, if i % 5 == 4 { 48 } else { BATCH })?;
            }
            t.finish_clamp_superbatch()?;
            assert_eq!(t.partial_gather, gather);
            assert!(t.ft_w.to_host_vec(&t.stream)? != initial);
            states.push(full_state(&t)?);
        }
        assert_same_state(&states[0], &states[1], "column slabs");
    }
    Ok(())
}

/// A run that switches the update interval and the keep ratio, and with the ratio the gather,
/// gives the bits of a run set up again with fixed values at every superbatch.
#[test]
fn schedules_keep_the_bits_of_fixed_superbatches() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
    const INTERVALS: [u64; 4] = [3, 6, 1, 3];
    const RATIOS: [f32; 4] = [0.5, 0.2, 0.2, 0.7];
    for (shape, ft_grad_keep_from_l1, ft_grad_gather_i8) in [
        (FULL_THREAT, false, false),
        (FULL_THREAT, true, false),
        (FULL_THREAT, false, true),
        (FULL_THREAT, true, true),
        (PIECES, false, false),
        (PIECES, true, false),
        (PIECES, false, true),
        (PIECES, true, true),
    ] {
        let options = SpeedOptions {
            ft_grad_keep_from_l1,
            ft_grad_gather_i8,
            ..together()
        };
        let mut scheduled = trainer(&ctx, shape, PartialGather::Interleaved)?;
        // An L2 that holds the gradients of a fifth of the batch, and a slab of seven tenths.
        scheduled.auto_interleaved_l2_bytes = Some(BATCH * FT_OUT * 3 / 2);
        scheduled
            .configure_ft_sampling("0.5,0.2@2,0.7@4".parse::<SuperbatchSchedule<f32>>()?, 7)?;
        scheduled.configure_speed(SpeedOptions {
            ft_update_interval: Some("3,6@2,1@3,3@4".parse()?),
            ..options.clone()
        })?;
        let mut fixed = trainer(&ctx, shape, PartialGather::Interleaved)?;
        for (i, (interval, ratio)) in INTERVALS.into_iter().zip(RATIOS).enumerate() {
            fixed.configure_ft_sampling(ratio, 7)?;
            fixed.configure_speed(SpeedOptions {
                ft_update_interval: Some(interval.into()),
                ..options.clone()
            })?;
            let mut open = 0;
            for t in [&mut scheduled, &mut fixed] {
                t.begin_ft_qat_superbatch(i + 1)?;
                for variant in 0..7 {
                    let variant = variant + 3 * i as i32;
                    step(t, variant, if variant % 5 == 4 { 48 } else { BATCH })?;
                    open += usize::from(t.ft_window_is_open());
                }
                t.finish_clamp_superbatch()?;
            }
            assert!(interval == 1 || open > 0);
            assert!(interval > 1 || open == 0);
            let gather = if ratio > 0.4 {
                PartialGather::InterleavedTile
            } else {
                PartialGather::Interleaved
            };
            assert_eq!(scheduled.partial_gather, gather);
            assert_eq!(fixed.partial_gather, PartialGather::Interleaved);
            // Reading the state also stores the decayed moments, which setting the fixed run up
            // again needs.
            assert_same_state(
                &full_state(&scheduled)?,
                &full_state(&fixed)?,
                &format!("superbatch {}", i + 1),
            );
        }
    }
    Ok(())
}

/// Rounding the kept gradients to int8 changes the sum of a three-step window only slightly, with
/// every other option on and a last step of fewer positions.
#[test]
fn int8_gather_stays_close_to_fp16_over_a_window() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
    for (shape, gather) in [
        (FULL_THREAT, PartialGather::Interleaved),
        (FULL_THREAT, PartialGather::InterleavedTile),
        (PIECES, PartialGather::Interleaved),
        (PIECES, PartialGather::InterleavedTile),
    ] {
        let mut gradients = Vec::new();
        for ft_grad_gather_i8 in [false, true] {
            let mut t = trainer(&ctx, shape, gather)?;
            t.configure_speed(together())?;
            for i in 0..9 {
                step(&mut t, i % 4, BATCH)?;
            }
            t.finish_clamp_superbatch()?;
            // Storing the idle moments allows setting the options again.
            full_state(&t)?;
            t.configure_speed(SpeedOptions {
                ft_grad_gather_i8,
                ..together()
            })?;
            // Rows without a gradient keep the mark.
            let unused = vec![f32::NAN; t.ft_w_grad.len()];
            t.ft_w_grad.copy_from_host(&t.stream, &unused)?;
            for positions in [BATCH, BATCH, 48] {
                let batch = shortened(uneven_batch(&t), positions);
                t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
                assert_eq!(t.ft_window_is_open(), positions == BATCH);
            }
            let mut gradient = t.ft_w_grad.to_host_vec(&t.stream)?;
            gradient.truncate(t.feature_set.ft_weight_len(FT_OUT));
            gradients.push(gradient);
        }
        let (mut error, mut norm) = (0.0_f64, 0.0_f64);
        for (&fp16, &int8) in gradients[0].iter().zip(&gradients[1]) {
            assert_eq!(fp16.is_nan(), int8.is_nan());
            if !fp16.is_nan() {
                error += (f64::from(int8) - f64::from(fp16)).powi(2);
                norm += f64::from(fp16).powi(2);
            }
        }
        let relative = (error / norm).sqrt();
        println!("{gather:?}: relative error {relative:.5}");
        assert!((1e-5..0.03).contains(&relative), "{relative}");
    }
    Ok(())
}

/// Leaving idle moments in place changes only the rounding of rows that were idle.
#[test]
fn idle_moments_change_only_the_rounding_of_idle_rows() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(6)?;
    for shape in [FULL_THREAT, PIECES] {
        check_idle_moments(&ctx, shape)?;
    }
    Ok(())
}

fn check_idle_moments(ctx: &std::sync::Arc<CudaContext>, shape: Shape) -> Result<()> {
    let mut runs = Vec::new();
    for ft_lazy_moments in [false, true] {
        let mut t = trainer(ctx, shape, PartialGather::InterleavedTile)?;
        t.configure_speed(SpeedOptions {
            ft_lazy_moments,
            ..together()
        })?;
        assert_eq!(t.lazy_moments.is_some(), ft_lazy_moments);
        // The rows of the first variant have moments and are not used again.
        for i in 0..18 {
            step(&mut t, i32::from(i >= 6), BATCH)?;
        }
        t.finish_clamp_superbatch()?;
        let state = full_state(&t)?;
        runs.push((state, t));
    }
    let [((every, _), t), ((lazy, _), _)] = &runs[..] else {
        unreachable!("two runs")
    };
    let spec = t.feature_set;
    let idle: Vec<_> = [1, second_block(spec) as usize + 1]
        .into_iter()
        .map(|row| {
            let (begin, width) = spec.ft_row_layout(row, FT_OUT);
            begin..begin + width
        })
        .collect();
    let mut differing = 0;
    assert_eq!(every.1.len(), lazy.1.len());
    for (group, ((_, a), (_, b))) in every.1.iter().zip(&lazy.1).enumerate() {
        for (tensor, (a, b)) in [(&a.0, &b.0), (&a.1, &b.1), (&a.2, &b.2), (&a.3, &b.3)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(a.len(), b.len());
            for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
                if a.to_bits() == b.to_bits() {
                    continue;
                }
                let name = format!("group {group} tensor {tensor} cell {i}: {a} {b}");
                assert!(group == 0 && idle.iter().any(|r| r.contains(&i)), "{name}");
                // FP16 moments are rounded once instead of on each of the four updates.
                assert!((a - b).abs() <= 3e-3 * a.abs() + 1e-7, "{name}");
                differing += 1;
            }
        }
    }
    assert!(differing > 0);
    Ok(())
}
