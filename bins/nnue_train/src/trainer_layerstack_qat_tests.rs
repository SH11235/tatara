use super::*;
use crate::qat::QatMode;
use crate::tests::gpu_test_context::{test_cuda_context, test_cuda_context_reserving_gib};
use shogi_features::FeatureSet;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn ft_gradient_tiles_match_scatter_with_duplicates_and_partial_tiles() -> TestResult {
    let ctx = test_cuda_context()?;
    let width = 192;
    let mut t = trainer(&ctx, width, false)?;
    let features = t.ws.ft_in;
    for (batch, duplicates) in [(1_usize, false), (16, false), (17, true), (33, true)] {
        let nnz: Vec<i32> = (0..batch)
            .map(|row| if batch != 16 && row % 7 == 0 { 0 } else { 40 })
            .collect();
        let order: Vec<i32> = (0..batch)
            .rev()
            .chain((0..batch).map(|row| batch + (row + 3) % batch))
            .map(|row| row as i32)
            .collect();
        t.ws.nnz_dev = DeviceBuffer::from_host(&t.stream, &nnz)?;
        t.ws.ft_order = DeviceBuffer::from_host(&t.stream, &order)?;
        t.ws.feat_positions = DeviceBuffer::zeroed(&t.stream, batch * 40)?;
        t.ws.ft_tile_masks = DeviceBuffer::zeroed(&t.stream, batch * 40)?;
        let mut expected = vec![0.0_f64; features * width];
        memset_zero(&t.stream, &t.ft_w_grad)?;
        for perspective in 0..2 {
            let indices: Vec<i32> = (0..batch * 40)
                .map(|i| {
                    if !duplicates {
                        i as i32
                    } else {
                        match i % 40 {
                            0 => -1,
                            1 => features as i32,
                            _ => ((i / 40 + i % 5 + perspective * 7) % 31) as i32,
                        }
                    }
                })
                .collect();
            let gradient: Vec<f32> = (0..batch * width)
                .map(|i| ((i * 13 + perspective * 5) % 97) as f32 / 128.0 - 0.375)
                .collect();
            for row in 0..batch {
                for slot in 0..nnz[row] as usize {
                    let feature = indices[row * 40 + slot];
                    if feature < 0 || feature as usize >= features {
                        continue;
                    }
                    for col in 0..width {
                        expected[feature as usize * width + col] +=
                            f64::from(gradient[row * width + col]);
                    }
                }
            }
            let indices = DeviceBuffer::from_host(&t.stream, &indices)?;
            let gradient = DeviceBuffer::from_host(&t.stream, &gradient)?;
            if perspective == 0 {
                t.ws.stm_idx_dev = indices;
                t.ws.dft_stm_out = gradient;
            } else {
                t.ws.nstm_idx_dev = indices;
                t.ws.dft_nstm_out = gradient;
            }
            t.launch_ft_gradient_tiles(batch, perspective)?;
        }
        for (i, (got, want)) in t
            .ft_w_grad
            .to_host_vec(&t.stream)?
            .into_iter()
            .zip(expected)
            .enumerate()
        {
            assert_eq!(f64::from(got), want, "batch={batch}, cell={i}");
        }
    }
    Ok(())
}

#[test]
fn ft_gradient_tiles_preserve_fallbacks() {
    let features = FeatureSet::HalfKaHmMerged.spec();
    let capacity = features.ft_in() * 16 + 16;
    let masks = if ft_gradient_tiles_eligible(features, capacity, 1536, false) {
        capacity * 40
    } else {
        0
    };
    assert!(!ft_gradient_tiles_dispatch(
        features, 65536, 1536, false, masks
    ));
    assert!(!ft_gradient_tiles_dispatch(
        features,
        65536,
        1536,
        false,
        65536 * 40 - 1
    ));
    assert!(ft_gradient_tiles_dispatch(
        features,
        65536,
        1536,
        false,
        65536 * 40
    ));
    assert!(ft_gradient_tiles_eligible(features, 65536, 1536, false));
    assert!(ft_gradient_tiles_eligible(
        features.with_ft_factorize(),
        65537,
        2304,
        false
    ));
    assert!(!ft_gradient_tiles_eligible(features, 65535, 1536, false));
    assert!(!ft_gradient_tiles_eligible(features, 65536, 128, false));
    assert!(!ft_gradient_tiles_eligible(features, 65536, 1536, true));
    assert!(!ft_gradient_tiles_eligible(
        FeatureSet::HalfKp.spec(),
        65536,
        1536,
        false
    ));
    assert!(!ft_gradient_tiles_eligible(
        features,
        features.ft_in() * 16 + 1,
        1536,
        false
    ));
}

#[test]
fn ft_gradient_tiles_device_selection() {
    const MIB: usize = 1024 * 1024;
    assert!(ft_gradient_tiles_supported(6 * MIB, ""));
    assert!(ft_gradient_tiles_supported(64 * MIB, ""));
    assert!(ft_gradient_tiles_supported(72 * MIB, ""));
    assert!(!ft_gradient_tiles_supported(88 * MIB, ""));
    assert!(!ft_gradient_tiles_supported(96 * MIB, ""));
    assert!(!ft_gradient_tiles_supported(0, " NVIDIA GeForce RTX 5090 "));
    assert!(ft_gradient_tiles_supported(0, "NVIDIA GeForce RTX 3080 Ti"));
    assert!(ft_gradient_tiles_supported(0, "unknown"));
}

#[test]
fn partial_gather_device_selection() {
    use PartialGather::{Interleaved, Row, Tile};
    const MIB: usize = 1024 * 1024;
    let select = |request: &str, l2, batch, rows, width| {
        PartialGather::select(request, l2, batch, rows, width).map(|(mode, _)| mode)
    };
    assert_eq!(select("auto", 6 * MIB, 65536, 1536, 512), Ok(Tile));
    assert_eq!(select("auto", 6 * MIB, 16384, 1536, 512), Ok(Tile));
    assert_eq!(select("auto", 6 * MIB, 8192, 1536, 512), Ok(Row));
    assert_eq!(select("auto", 32 * MIB, 65536, 1536, 512), Ok(Row));
    assert_eq!(
        select("interleaved", 6 * MIB, 65536, 1536, 512),
        Ok(Interleaved)
    );
    assert_eq!(select("row", 96 * MIB, 65536, 1536, 512), Ok(Row));
    for l2 in [0, 80 * MIB, 88 * MIB, 96 * MIB] {
        let expected = if l2 == 0 { Row } else { Interleaved };
        for batch in [16384, 65536, 524288] {
            assert_eq!(select("auto", l2, batch, 1536, 512), Ok(expected));
            assert_eq!(select("auto", l2, batch, 4096, 1020), Ok(expected));
            assert_eq!(select("auto", l2, batch, 4096, 1024), Ok(Tile));
        }
    }
    assert_eq!(select("row", 6 * MIB, 65536, 1536, 512), Ok(Row));
    assert_eq!(select("tile", 96 * MIB, 65536, 1536, 512), Ok(Tile));
    assert!(select("invalid", 0, 65536, 1536, 512).is_err());
}

#[test]
fn qat_dense_launch_rejects_thread_count_overflow() {
    // Wide layers launch one warp per row and group of eight outputs.
    assert_eq!(qat_dense_threads(65536, 1536, 16), Ok(4194304));
    assert_eq!(qat_dense_threads(65536, 1536, 17), Ok(6291456));
    assert_eq!(qat_dense_threads(524288, 32, 256), Ok(134217728));
    assert!(qat_dense_threads(4194304, 256, 256).is_err());
    assert!(qat_dense_threads(usize::MAX, 256, 256).is_err());
}

#[test]
fn qat_dense_lattice_integer_recovery_is_exact() {
    for value in 0..=127 {
        let x = value as f32 / 127.0;
        assert_eq!((f64::from(x) * 127.0).round() as i32, value);
        assert_eq!((x * 127.0).round_ties_even() as i32, value);
    }
    for value in -128..=127 {
        let w = value as f32 / 64.0;
        assert_eq!((f64::from(w) * 64.0).round() as i32, value);
        assert_eq!((w * 64.0).round_ties_even() as i32, value);
    }
}

#[test]
fn ft_weight_qat_positive_bias_updates_zero_master() -> TestResult {
    let ctx = test_cuda_context()?;
    let features = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
    let mut spec = LayerStackInit::default_uniform();
    spec.ft_w = init::LayerInit::zeroed();
    spec.apply_ft_bias_override(init::parse_layer_init_spec("const:0.1")?, None);
    let mut t = GpuTrainer::new(
        &ctx,
        16,
        128,
        16,
        32,
        nnue_format::LayerStackHead::SplitSkip,
        2,
        BucketMode::ProgressKpAbs,
        PrecisionFlags::default(),
        features,
        OptimizerKind::RAdam,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        None,
        None,
        &spec,
    )?;
    t.ft_qa = FtQa::Qa255;
    t.enable_ft_weight_qat()?;
    t.sync_ft_forward_weights()?;
    let mut batch = BatchData::smoke_dummy(16, features);
    batch.score.fill(200.0);
    for _ in 0..3 {
        t.step(&batch.as_ref(), 0.001, 0.0, SMOKE_LOSS_WRM)?;
    }
    let master = t.ft_w.to_host_vec(&t.stream)?;
    assert!(master.iter().all(|x| x.is_finite()));
    assert!(
        master[..features.ft_weight_len(128)]
            .iter()
            .any(|&x| x != 0.0)
    );
    Ok(())
}

#[test]
fn qat_trains_with_fp16_tf32_and_factorizer() -> TestResult {
    let ctx = test_cuda_context()?;
    let features = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
    let mut t = GpuTrainer::new(
        &ctx,
        16,
        128,
        16,
        32,
        nnue_format::LayerStackHead::SplitSkip,
        2,
        BucketMode::ProgressKpAbs,
        PrecisionFlags {
            tf32: true,
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ft_state_host: false,
        },
        features,
        OptimizerKind::RAdam,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        None,
        None,
        &LayerStackInit::default_uniform(),
    )?;
    t.configure_qat(Some(QatMode::Dense))?;
    let mut batch = BatchData::smoke_dummy(16, features);
    batch.score.fill(200.0);
    for _ in 0..2 {
        t.step(&batch.as_ref(), 0.0001, 0.0, SMOKE_LOSS_WRM)?;
    }
    assert!(
        t.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?
            .loss
            .is_finite()
    );
    assert_eq!(t.step_count, 2);
    t.assert_all_weights_finite()?;
    Ok(())
}

/// `qat_activation` が double 演算の定義 `floor(clamp(f64(x) * 127, 0, 127)) as f32 / 127` と
/// bit 単位で同じ値を書くこと。格子点 `k / 127` の前後 1 ulp、範囲外、特殊値を含める。
#[test]
fn qat_activation_matches_double_definition() -> TestResult {
    let ctx = test_cuda_context()?;
    let t = trainer(&ctx, 128, false)?;
    let mut values = vec![
        0.0_f32,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        1.0,
        -1.0,
        1.5,
        1000.0,
        -1000.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for level in -2_i32..=130 {
        let lattice = level as f32 / 127.0;
        values.extend([
            lattice,
            f32::from_bits(lattice.to_bits().wrapping_sub(1)),
            f32::from_bits(lattice.to_bits().wrapping_add(1)),
            f32::from_bits(lattice.to_bits().wrapping_sub(2)),
            f32::from_bits(lattice.to_bits().wrapping_add(2)),
        ]);
    }
    let mut state = 0x2545_f491_u32;
    for _ in 0..4096 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        values.push((state >> 8) as f32 / (1 << 23) as f32 * 1.25 - 0.1);
    }
    let expected: Vec<u32> = values
        .iter()
        .map(|&v| {
            // CUDA `fmax(0.0, x)` は NaN と -0.0 に対して +0.0 を返す。
            let scaled = f64::from(v) * 127.0;
            let clamped = if scaled > 0.0 { scaled.min(127.0) } else { 0.0 };
            (clamped.floor() as f32 / 127.0).to_bits()
        })
        .collect();
    let buffer = DeviceBuffer::from_host(&t.stream, &values)?;
    // SAFETY: `buffer` holds `values.len()` floats and lives until the read below.
    unsafe {
        cuda_launch! {
            kernel: qat_activation, stream: t.stream, module: t.module,
            config: cfg_1d(values.len()),
            args: [slice(buffer), values.len() as u32]
        }
    }?;
    let got = buffer.to_host_vec(&t.stream)?;
    for ((&input, &want), out) in values.iter().zip(&expected).zip(got) {
        assert_eq!(
            out.to_bits(),
            want,
            "input {input:e} ({:#010x})",
            input.to_bits()
        );
    }
    Ok(())
}

#[test]
fn qat_ft_post_sorted_matches_separate_quantization() -> TestResult {
    let ctx = test_cuda_context()?;
    let (batch, width, padded) = (17_usize, 640_usize, 32_usize);
    for half in [false, true] {
        let mut t = GpuTrainer::new_forward_only(
            &ctx,
            batch,
            width,
            16,
            32,
            nnue_format::LayerStackHead::SplitSkip,
            2,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                ft_fp16: half,
                ft_fp16_out: half,
                ..PrecisionFlags::default()
            },
            FeatureSet::HalfKaHmMerged.spec(),
            OptimizerKind::RAdam,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        let mut values: Vec<f32> = (0..batch * width)
            .map(|i| {
                let v = ((i * 37) % 192) as f32 / 127.0 - 0.25;
                match i % 5 {
                    0 => v.next_up(),
                    1 => v.next_down(),
                    _ => v,
                }
            })
            .collect();
        values[0] = f32::NAN;
        let other: Vec<f32> = values.iter().rev().copied().collect();
        let bias: Vec<f32> = (0..width).map(|i| (i % 17) as f32 / 256.0).collect();
        let inverse: Vec<i32> = (0..batch).map(|i| ((i * 7) % batch + 3) as i32).collect();
        t.ft_b = DeviceBuffer::from_host(&t.stream, &bias)?;
        t.ws.bucket_inverse_perm_dev = DeviceBuffer::from_host(&t.stream, &inverse)?;
        t.ws.combined_sorted = DeviceBuffer::zeroed(&t.stream, padded * width)?;
        let reference = DeviceBuffer::<f32>::zeroed(&t.stream, padded * width)?;
        if half {
            let a: Vec<f16> = values.iter().map(|&v| v as f16).collect();
            let b: Vec<f16> = other.iter().map(|&v| v as f16).collect();
            t.ws.ft_stm_out_h = Some(DeviceBuffer::from_host(&t.stream, &a)?);
            t.ws.ft_nstm_out_h = Some(DeviceBuffer::from_host(&t.stream, &b)?);
            // SAFETY: inputs have batch * width elements; inverse maps distinct rows into padded.
            unsafe {
                cuda_launch! {
                    kernel: ft_post_perspective_fwd_fp16_sorted, stream: t.stream, module: t.module,
                    config: cfg_1d(batch * width),
                    args: [slice(t.ws.ft_stm_out_h.as_ref().unwrap()),
                           slice(t.ws.ft_nstm_out_h.as_ref().unwrap()), slice(t.ft_b),
                           slice(t.ws.bucket_inverse_perm_dev), slice(reference),
                           batch as u32, width as u32, FT_POST_SCALE]
                }
            }?;
        } else {
            t.ws.ft_stm_out = DeviceBuffer::from_host(&t.stream, &values)?;
            t.ws.ft_nstm_out = DeviceBuffer::from_host(&t.stream, &other)?;
            // SAFETY: inputs have batch * width elements; inverse maps distinct rows into padded.
            unsafe {
                cuda_launch! {
                    kernel: ft_post_perspective_fwd_sorted, stream: t.stream, module: t.module,
                    config: cfg_1d(batch * width),
                    args: [slice(t.ws.ft_stm_out), slice(t.ws.ft_nstm_out), slice(t.ft_b),
                           slice(t.ws.bucket_inverse_perm_dev), slice(reference),
                           batch as u32, width as u32, FT_POST_SCALE]
                }
            }?;
        }
        // SAFETY: reference has padded * width floats and survives the stream read below.
        unsafe {
            cuda_launch! {
                kernel: qat_activation, stream: t.stream, module: t.module,
                config: cfg_1d(padded * width),
                args: [slice(reference), (padded * width) as u32]
            }
        }?;
        t.qat_prepare()?;
        t.launch_ft_post_qat_sorted(batch, true)?;
        let expected = reference.to_host_vec(&t.stream)?;
        let levels = t.qat_workspace().l1_inputs.to_host_vec(&t.stream)?;
        let actual = t.ws.combined_sorted.to_host_vec(&t.stream)?;
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(levels[i], (b * 127.0).round() as i8);
            assert_eq!(a.to_bits(), b.to_bits(), "half={half}, index={i}");
        }

        t.ft_qa = FtQa::Qa255;
        t.launch_ft_post_qat_sorted(batch, true)?;
        let levels = t.qat_workspace().l1_inputs.to_host_vec(&t.stream)?;
        let actual = t.ws.combined_sorted.to_host_vec(&t.stream)?;
        let factor = |value: f32, bias: f32| {
            let value = if half { (value as f16) as f32 } else { value };
            let sum = value + bias;
            let clamped = if sum.is_nan() {
                0.0
            } else {
                sum.clamp(0.0, 1.0)
            };
            (clamped * 255.0).round() as i32
        };
        for (row, &sorted_row) in inverse.iter().enumerate() {
            for (perspective, values) in [&values, &other].into_iter().enumerate() {
                for pair in 0..width / 2 {
                    let a = factor(values[row * width + pair], bias[pair]);
                    let b = factor(
                        values[row * width + width / 2 + pair],
                        bias[width / 2 + pair],
                    );
                    let index = sorted_row as usize * width + perspective * (width / 2) + pair;
                    let expected = ((a * b) >> 9) as f32 / 127.0;
                    assert_eq!(levels[index], ((a * b) >> 9) as i8);
                    assert_eq!(actual[index].to_bits(), expected.to_bits());
                }
            }
        }
    }
    Ok(())
}

#[test]
fn qat_activation_boundaries_and_main_ste() -> TestResult {
    let ctx = test_cuda_context()?;
    let mut t = trainer(&ctx, 128, false)?;
    let mut net = t.to_layerstack_weights()?;
    net.ft_w.fill(0.0);
    net.ft_b.fill(0.5);
    net.l1_w.fill(0.0);
    net.l1_shared_weight.fill(0.0);
    net.l1_shared_bias.fill(0.0);
    net.l2_w.fill(0.0);
    net.l2_b.fill(0.0);
    net.l3_w.fill(0.0);
    let values = [
        -8192, -4096, -725, -724, -64, 0, 63, 64, 724, 725, 4096, 8127, 8128, 8191, 8192, 0,
    ];
    for (i, b) in net.l1_b.iter_mut().enumerate() {
        *b = values[i % 16] as f32 / 8128.0;
    }
    for i in 0..15 {
        net.l2_w[i * 30 + i] = 1.007;
        net.l3_w[i] = 1.008;
    }
    net.l1_w[15 * 128] = 0.008;
    t.load_layerstack_weights(&net)?;
    t.sync_ft_forward_weights()?;
    t.configure_qat(Some(QatMode::Dense))?;
    let mut batch = BatchData::smoke_dummy(16, FeatureSet::HalfKaHmMerged.spec());
    batch.bucket_idx.fill(0);
    let data = batch.as_ref();
    let mut now = std::time::Instant::now();
    let mut context = StepContext::new(
        &t,
        &data,
        StepOptions {
            lr: 0.0,
            wdl_lambda: WdlBlend::default(),
            loss: SMOKE_LOSS_WRM,
            validate: false,
            forward_output: false,
            profile_step: false,
            prof_t0: &mut now,
        },
    )?;
    t.qat_prepare()?;
    t.forward(&data, &mut context)?;
    let raw = t.qat_workspace().raw[0].to_host_vec(&t.stream)?;
    let act = t.ws.l2_input.to_host_vec(&t.stream)?;
    for i in 0..15 {
        assert_eq!(raw[i], values[i], "raw boundary {i}");
        let z = i64::from(values[i]);
        assert_eq!(act[i], ((z * z) >> 19).clamp(0, 127) as f32 / 127.0);
        assert_eq!(act[15 + i], (z >> 6).clamp(0, 127) as f32 / 127.0);
    }
    t.ws.dy_net_output = DeviceBuffer::from_host(&t.stream, &[1.0; 16])?;
    t.backward(&mut context)?;
    let grad = t.ws.dl1_total.to_host_vec(&t.stream)?;
    assert!(
        (grad[1] + 65.0 / 64.0).abs() < 1e-6,
        "negative square derivative {}",
        grad[1]
    );
    assert!(
        (grad[10] - 65.0 / 64.0).abs() < 1e-6,
        "positive square derivative {}",
        grad[10]
    );
    for i in [0, 5, 14] {
        assert_eq!(grad[i], 0.0, "clipped/zero derivative {i}");
    }
    assert_eq!(grad[15], 1.0);
    let input_grad = t.l1_input_gradient_for_test(16)?;
    assert_eq!(
        input_grad[0],
        1.0 / 64.0,
        "input gradient uses quantized weight"
    );
    t.qat_swap();
    Ok(())
}

fn trainer(
    ctx: &std::sync::Arc<CudaContext>,
    width: usize,
    forward_only: bool,
) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
    trainer_with_features(ctx, width, forward_only, FeatureSet::HalfKaHmMerged.spec())
}

fn trainer_with_features(
    ctx: &std::sync::Arc<CudaContext>,
    width: usize,
    forward_only: bool,
    features: FeatureSetSpec,
) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
    let build = if forward_only {
        GpuTrainer::new_forward_only
    } else {
        GpuTrainer::new
    };
    build(
        ctx,
        16,
        width,
        16,
        32,
        nnue_format::LayerStackHead::SplitSkip,
        2,
        BucketMode::ProgressKpAbs,
        PrecisionFlags {
            tf32: false,
            ft_fp16: false,
            ft_fp16_out: false,
            fp16_opt_state: false,
            ft_state_host: false,
        },
        features,
        OptimizerKind::RAdam,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        None,
        None,
        &LayerStackInit::default_uniform(),
    )
}

fn quant_weight(w: f32) -> i64 {
    (f64::from(w) * 64.0).round().clamp(-128.0, 127.0) as i64
}

#[test]
fn qat_preserves_ft_factorizer_fold_order() -> TestResult {
    let ctx = test_cuda_context()?;
    let features = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
    let mut t = trainer_with_features(&ctx, 128, true, features)?;
    let mut weights = vec![0.0; features.train_ft_in() * 128];
    weights[features.base_ft_in() * 128..].fill(0.25);
    t.ft_w = DeviceBuffer::from_host(&t.stream, &weights)?;
    t.sync_ft_forward_weights()?;
    let folded = t.to_layerstack_weights()?.ft_w;
    let batch = BatchData::smoke_dummy(16, features);
    t.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    let ordinary_ft = t.ws.ft_stm_out.to_host_vec(&t.stream)?;
    t.configure_qat(Some(QatMode::Dense))?;
    t.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
    assert_eq!(t.ws.ft_stm_out.to_host_vec(&t.stream)?, ordinary_ft);
    assert_eq!(t.ft_w.to_host_vec(&t.stream)?, weights);
    assert_eq!(t.to_layerstack_weights()?.ft_w, folded);
    Ok(())
}
fn quant_bias(b: f32) -> i64 {
    (f64::from(b) * 8128.0).round() as i32 as i64
}

#[test]
fn qat_integer_forward_export_and_master_preservation() -> TestResult {
    let ctx = test_cuda_context_reserving_gib(2)?;
    for width in [1536, 3072] {
        let mut t = trainer(&ctx, width, true)?;
        let mut net = t.to_layerstack_weights()?;
        net.ft_w.fill(0.0);
        net.ft_b.fill(0.5);
        net.l1_w.fill(0.49 / 64.0);
        net.l1_shared_weight.fill(0.49 / 64.0);
        let boundaries = [
            -8192, -8128, -724, -64, -1, 0, 1, 63, 64, 724, 725, 8127, 8128, 8191, 8192, -127,
        ];
        for (i, bias) in net.l1_b.iter_mut().enumerate() {
            *bias = boundaries[i % 16] as f32 / 8128.0;
        }
        net.l1_shared_bias.fill(0.5 / 8128.0);
        for (i, w) in net.l2_w.iter_mut().enumerate() {
            *w = ((i % 13) as f32 - 6.5) / 64.0;
        }
        net.l2_w[..8].copy_from_slice(&[
            -3.0,
            -128.5 / 64.0,
            -2.0,
            -0.5 / 64.0,
            0.5 / 64.0,
            127.0 / 64.0,
            127.5 / 64.0,
            3.0,
        ]);
        for (i, w) in net.l3_w.iter_mut().enumerate() {
            *w = ((i % 9) as f32 - 4.5) / 64.0;
        }
        net.l2_b.fill(-0.5 / 8128.0);
        net.l3_b.fill(-123.5 / 8128.0);
        t.load_layerstack_weights(&net)?;
        t.sync_ft_forward_weights()?;
        t.configure_qat(Some(QatMode::Dense))?;
        let batch = BatchData::smoke_dummy(16, FeatureSet::HalfKaHmMerged.spec());
        let actual = t.validate(&batch.as_ref(), 0.0, SMOKE_LOSS_WRM)?;
        let x = t.combined_original_order_for_test(16)?;
        let raw1 = t.qat_workspace().raw[0].to_host_vec(&t.stream)?;
        let linear = t.ws.l1_main.to_host_vec(&t.stream)?;
        let pre = t.ws.l2_pre.to_host_vec(&t.stream)?;
        let raw2 = t.qat_workspace().raw[1].to_host_vec(&t.stream)?;
        for row in 0..16 {
            let bucket = batch.bucket_idx[row] as usize;
            let mut a2 = [0_i64; 30];
            let mut skip = 0;
            for out in 0..16 {
                let mut z = quant_bias(net.l1_b[bucket * 16 + out] + net.l1_shared_bias[out]);
                for input in 0..width {
                    let w = net.l1_w[(bucket * 16 + out) * width + input]
                        + net.l1_shared_weight[input * 16 + out];
                    z += quant_weight(w)
                        * (f64::from(x[row * width + input]) * 127.0).round() as i64;
                }
                assert_eq!(raw1[row * 16 + out] as i64, z);
                if out == 15 {
                    skip = z;
                } else {
                    let value = (z as f64 / 8128.0) as f32;
                    assert_eq!(linear[row * 15 + out].to_bits(), value.to_bits());
                    assert_eq!(pre[row * 30 + 15 + out].to_bits(), value.to_bits());
                    assert_eq!(
                        pre[row * 30 + out].to_bits(),
                        (value * value * L1_SQR_SCALE).to_bits()
                    );
                    a2[out] = ((z * z) >> 19).clamp(0, 127);
                    a2[15 + out] = (z >> 6).clamp(0, 127);
                }
            }
            let mut final_raw = quant_bias(net.l3_b[bucket]) + skip;
            for out in 0..32 {
                let z = quant_bias(net.l2_b[bucket * 32 + out])
                    + a2.iter()
                        .enumerate()
                        .map(|(i, x)| x * quant_weight(net.l2_w[(bucket * 32 + out) * 30 + i]))
                        .sum::<i64>();
                assert_eq!(raw2[row * 32 + out] as i64, z);
                final_raw += (z >> 6).clamp(0, 127) * quant_weight(net.l3_w[bucket * 32 + out]);
            }
            assert_eq!(actual.net_output[row], (final_raw as f64 / 8128.0) as f32);
            assert_eq!((-127_i32) / 14, -9);
        }
        let after = t.to_layerstack_weights()?;
        assert_eq!(after.l1_w, net.l1_w);
        assert_eq!(after.l1_shared_weight, net.l1_shared_weight);
        assert_eq!(after.l2_w, net.l2_w);
        let mut before_export = Vec::new();
        let mut after_export = Vec::new();
        net.save_quantised(&mut before_export, Some(14))?;
        after.save_quantised(&mut after_export, Some(14))?;
        assert_eq!(before_export, after_export);
        let exported = LayerStackWeights::load_quantised(
            &mut std::io::Cursor::new(&before_export),
            FeatureSet::HalfKaHmMerged.spec(),
            width,
            16,
            32,
            2,
        )?;
        t.qat_prepare()?;
        assert_eq!(t.l1_w.to_host_vec(&t.stream)?, exported.l1_w);
        assert_eq!(t.l1_b.to_host_vec(&t.stream)?, exported.l1_b);
        assert_eq!(t.l2_w.to_host_vec(&t.stream)?, exported.l2_w);
        assert_eq!(t.l2_b.to_host_vec(&t.stream)?, exported.l2_b);
        t.qat_swap();
    }
    Ok(())
}

#[test]
fn qat_skip_ste_and_same_raw_branches() -> TestResult {
    let ctx = test_cuda_context()?;
    let mut t = trainer(&ctx, 128, false)?;
    let mut net = t.to_layerstack_weights()?;
    net.ft_w.fill(0.0);
    net.ft_b.fill(0.5);
    net.l3_w.fill(0.0);
    t.load_layerstack_weights(&net)?;
    t.sync_ft_forward_weights()?;
    let mut batch = BatchData::smoke_dummy(16, FeatureSet::HalfKaHmMerged.spec());
    batch.bucket_idx.fill(0);
    batch.score.fill(200.0);
    let path = std::env::temp_dir().join(format!("tatara-qat-{}.ckpt", std::process::id()));
    t.save_raw_checkpoint(
        &path,
        1200,
        &nnue_train::trainer::CheckpointProducer::run_id_only("qat-test"),
        None,
    )?;
    for mode in [QatMode::Off, QatMode::Dense] {
        t.load_raw_checkpoint(&path, false)?;
        t.configure_qat(Some(mode))?;
        if mode == QatMode::Dense {
            let mut now = std::time::Instant::now();
            let data = batch.as_ref();
            let mut context = StepContext::new(
                &t,
                &data,
                StepOptions {
                    lr: 0.0,
                    wdl_lambda: WdlBlend::default(),
                    loss: SMOKE_LOSS_WRM,
                    validate: false,
                    forward_output: false,
                    profile_step: false,
                    prof_t0: &mut now,
                },
            )?;
            t.qat_prepare()?;
            assert!(t.forward(&data, &mut context)?.is_none());
            t.backward(&mut context)?;
            let dy = t.ws.dy_net_output.to_host_vec(&t.stream)?;
            let x = t.combined_original_order_for_test(16)?;
            let dw = t.l1_w_grad.to_host_vec(&t.stream)?;
            let shared = t.l1_shared_weight_grad.to_host_vec(&t.stream)?;
            for i in 0..128 {
                let expected: f32 = (0..16).map(|r| dy[r] * x[r * 128 + i]).sum();
                assert!(
                    (dw[15 * 128 + i] - expected).abs() < 1e-6,
                    "i={i}, dw={}, expected={expected}, dy={:?}",
                    dw[15 * 128 + i],
                    dy
                );
                assert!(
                    (shared[i * 16 + 15] - expected).abs() < 1e-6,
                    "shared={}, expected={expected}",
                    shared[i * 16 + 15]
                );
            }
            t.qat_swap();
            t.optimizer_step(&mut context)?;
        } else {
            t.step(&batch.as_ref(), 0.0, 0.0, SMOKE_LOSS_WRM)?;
        }
        assert_eq!(t.step_count, 1);
    }
    t.save_raw_checkpoint(
        &path,
        1201,
        &nnue_train::trainer::CheckpointProducer::run_id_only("qat-tail"),
        None,
    )?;
    t.configure_qat(Some(QatMode::Off))?;
    t.load_raw_checkpoint(&path, false)?;
    t.configure_qat(None)?;
    assert_eq!(t.qat_mode, QatMode::Dense);
    t.configure_qat(Some(QatMode::Off))?;
    assert_eq!(t.qat_mode, QatMode::Off);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn qat_norm_loss_updates_masters_with_diagnostics_and_lookahead() -> TestResult {
    let ctx = test_cuda_context()?;
    let lr = 0.01;
    let factor = 0.25;
    for mode in [QatMode::Off, QatMode::Dense] {
        for factorize in [false, true] {
            for diagnostic in [false, true] {
                let features = if factorize {
                    FeatureSet::HalfKaHmMerged.spec().with_ft_factorize()
                } else {
                    FeatureSet::HalfKaHmMerged.spec()
                };
                let mut t = trainer_with_features(&ctx, 128, false, features)?;
                t.optimizer = OptimizerKind::Ranger;
                t.step_count = 4;
                t.norm_loss_factor = Some(factor);
                t.norm_scratch = DeviceBuffer::zeroed(&t.stream, 128)?;
                // Off-grid masters and zero data gradients isolate regularization from QAT
                // rounding, weight decay and adaptive updates. Slow weights start at zero.
                t.ft_w = DeviceBuffer::from_host(&t.stream, &vec![0.001; t.ft_w.len()])?;
                for weight in [
                    &mut t.ft_b,
                    &mut t.l1_w,
                    &mut t.l1_b,
                    &mut t.l1_shared_weight,
                    &mut t.l1_shared_bias,
                    &mut t.l2_w,
                    &mut t.l2_b,
                    &mut t.l3_w,
                    &mut t.l3_b,
                ] {
                    *weight = DeviceBuffer::from_host(&t.stream, &vec![0.03; weight.len()])?;
                }
                t.sync_ft_forward_weights()?;
                t.configure_qat(Some(mode))?;
                if diagnostic {
                    t.configure_precision_diagnostic(&ctx, vec![5, 6], 16, 42)?;
                }
                ctx.synchronize()?;
                let batch = BatchData::smoke_dummy(16, features);
                let mut data = batch.as_ref();
                data.per_pos_norm = 0.0;
                let mut expected = [0.03_f32; 9];
                let lengths = [128, 128, 32, 128, 16, 30, 64, 32, 2];
                let mut expected_ft = 0.001_f32;
                let mut previous_records = Vec::new();
                for step in 5..=7 {
                    let before_ft = expected_ft;
                    let regularize = |v: f32, n: usize| {
                        let norm = (n as f64).sqrt() * f64::from(v.abs());
                        (f64::from(v)
                            * (1.0
                                - f64::from(lr)
                                    * 2.0
                                    * f64::from(factor)
                                    * (1.0 - 1.0 / (norm + f64::from(EPS)))))
                            as f32
                    };
                    let norm_ft = regularize(before_ft, features.train_ft_in());
                    let lookahead = if step == 6 { RANGER_ALPHA } else { 1.0 };
                    expected_ft = norm_ft * lookahead;
                    for (v, n) in expected.iter_mut().zip(lengths) {
                        *v = regularize(*v, n) * lookahead;
                    }
                    t.step(&data, lr, 0.0, SMOKE_LOSS_WRM)?;
                    assert!(
                        t.ws.dy_net_output
                            .to_host_vec(&t.stream)?
                            .iter()
                            .all(|v| *v == 0.0)
                    );
                    for ((name, weight), expected) in [
                        ("ft_b", &t.ft_b),
                        ("l1_w", &t.l1_w),
                        ("l1_b", &t.l1_b),
                        ("l1_shared_weight", &t.l1_shared_weight),
                        ("l1_shared_bias", &t.l1_shared_bias),
                        ("l2_w", &t.l2_w),
                        ("l2_b", &t.l2_b),
                        ("l3_w", &t.l3_w),
                        ("l3_b", &t.l3_b),
                    ]
                    .into_iter()
                    .zip(expected)
                    {
                        let actual = weight.to_host_vec(&t.stream)?;
                        assert!(
                            actual.iter().all(|v| (*v - expected).abs() < 1.0e-7),
                            "{mode:?} factorize={factorize} diagnostic={diagnostic} step={step} {name}: {} != {expected}",
                            actual[0]
                        );
                    }
                    if let Some(d) = &t.precision_diagnostic {
                        let records = d.records.to_host_vec(&t.stream)?;
                        if step == 7 {
                            assert_eq!(
                                records, previous_records,
                                "unselected step writes no observation"
                            );
                        } else {
                            for r in records.chunks_exact(13) {
                                assert!(
                                    (r[12] - before_ft).abs() < 1.0e-7,
                                    "snapshot must precede norm loss"
                                );
                                assert!(
                                    (r[6] - norm_ft).abs() < 1.0e-7,
                                    "optimizer must see regularized master"
                                );
                                assert_eq!(
                                    r[6], r[7],
                                    "zero gradient and decay leave optimizer input unchanged"
                                );
                                assert_eq!(r[8], 0.0);
                                assert!(
                                    (r[9] - expected_ft).abs() < 1.0e-7,
                                    "snapshot must follow Lookahead"
                                );
                            }
                        }
                        previous_records = records;
                    }
                    if factorize {
                        let combined = t
                            .ft_w_fold32
                            .as_ref()
                            .expect("factorized FT")
                            .to_host_vec(&t.stream)?;
                        t.sync_ft_forward_weights()?;
                        assert_eq!(
                            combined,
                            t.ft_w_fold32.as_ref().unwrap().to_host_vec(&t.stream)?,
                            "forward fold must include regularization and Lookahead"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// bias の量子化と raw の実数化が、f64 で丸めた値と bit 単位で一致することを、丸めの境界の前後・
/// 飽和・2^24 を超える raw で確かめる。入力を 0 にすると raw は bias の level だけになる。
#[test]
fn qat_dense_bias_and_output_match_double_rounding() -> TestResult {
    let ctx = test_cuda_context()?;
    let t = trainer(&ctx, 128, true)?;
    let mut bias = vec![
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        1_023.999_9,
        -1_023.999_9,
        1024.0,
        -1024.0,
        2064.0,
        2064.5,
        -2064.5,
        300_000.0,
        -300_000.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        264_208.0,
        264_208.25,
        -264_208.0,
        -264_208.25,
    ];
    for k in -4000_i32..4000 {
        // Half-integer products have an exact float only when k + 1/2 is a multiple of 127 / 2.
        for level in [
            k as f64 + 0.5,
            (k * 1031) as f64 + 0.5,
            (127 * k) as f64 + 63.5,
        ] {
            let b = (level / 8128.0) as f32;
            bias.extend([b, b.next_up(), b.next_down()]);
        }
    }
    let batch = bias.len();
    let bucket: Vec<i32> = (0..batch as i32).collect();
    for outputs in [1_usize, 2] {
        let wide: Vec<f32> = bias
            .iter()
            .flat_map(|&b| std::iter::repeat_n(b, outputs))
            .collect();
        let x = DeviceBuffer::<f32>::zeroed(&t.stream, batch * 40)?;
        let w = DeviceBuffer::<f32>::zeroed(&t.stream, batch * outputs * 40)?;
        let bias_dev = DeviceBuffer::from_host(&t.stream, &wide)?;
        let shared = DeviceBuffer::<f32>::zeroed(&t.stream, outputs)?;
        let bucket_dev = DeviceBuffer::from_host(&t.stream, &bucket)?;
        let mut out = DeviceBuffer::<f32>::zeroed(&t.stream, batch * outputs)?;
        let mut raw = DeviceBuffer::<i32>::zeroed(&t.stream, batch * outputs)?;
        // SAFETY: every bucket owns `outputs` biases and rows of 40 weights; buffers cover the batch.
        unsafe {
            cuda_launch! {
                kernel: qat_dense, stream: t.stream, module: t.module,
                config: cfg_1d(qat_dense_threads(batch, 40, outputs)?),
                args: [slice(x), slice(w), slice(bias_dev), slice(shared), slice(bucket_dev),
                    slice_mut(out), slice_mut(raw), batch as u32, 40_u32, outputs as u32, 0_u32]
            }
        }?;
        let (out, raw) = (out.to_host_vec(&t.stream)?, raw.to_host_vec(&t.stream)?);
        for (i, &b) in wide.iter().enumerate() {
            // The kernel's fmax / fmin pair maps NaN to the lower bound.
            let level = if b.is_nan() {
                i32::MIN
            } else {
                (f64::from(b) * 8128.0).round() as i32
            };
            assert_eq!(raw[i], level, "bias={b:e}");
            assert_eq!(
                out[i].to_bits(),
                ((f64::from(level) / 8128.0) as f32).to_bits()
            );
        }
    }
    Ok(())
}

/// `qat_dense_wide` が `qat_dense` と raw / 出力の bit 列まで一致することを、行・bucket・
/// 入出力の位置ごとに異なる格子値と、出力数が 8 の倍数でない寸法・積の極値で確かめる。
#[test]
fn qat_dense_wide_matches_qat_dense() -> TestResult {
    let ctx = test_cuda_context()?;
    let t = trainer(&ctx, 1536, true)?;
    let batch = 5_usize;
    let buckets = 3_usize;
    for (inputs, outputs) in [(256, 1), (257, 7), (1536, 8), (1536, 9), (3072, 17)] {
        let x: Vec<f32> = (0..batch * inputs)
            .map(|i| {
                let k = if i % 11 == 0 { 127 } else { (i * 37 + 5) % 128 };
                k as f32 / 127.0
            })
            .collect();
        let w: Vec<f32> = (0..buckets * outputs * inputs)
            .map(|i| {
                let v = match i % 13 {
                    0 => -128,
                    1 => 127,
                    _ => ((i * 53 + 17) % 256) as i32 - 128,
                };
                v as f32 / 64.0
            })
            .collect();
        let bias: Vec<f32> = (0..buckets * outputs)
            .map(|i| ((i * 977) % 20001) as f32 / 8128.0 - 1.2)
            .collect();
        let shared: Vec<f32> = (0..outputs).map(|i| (i as f32 - 3.5) / 8128.0).collect();
        let bucket: Vec<i32> = (0..batch).map(|r| ((r * 2) % buckets) as i32).collect();
        let x_dev = DeviceBuffer::from_host(&t.stream, &x)?;
        let w_dev = DeviceBuffer::from_host(&t.stream, &w)?;
        let bias_dev = DeviceBuffer::from_host(&t.stream, &bias)?;
        let shared_dev = DeviceBuffer::from_host(&t.stream, &shared)?;
        let bucket_dev = DeviceBuffer::from_host(&t.stream, &bucket)?;
        let mut outs = Vec::new();
        for wide in [false, true] {
            let mut out = DeviceBuffer::<f32>::zeroed(&t.stream, batch * outputs)?;
            let mut raw = DeviceBuffer::<i32>::zeroed(&t.stream, batch * outputs)?;
            let threads = if wide {
                qat_dense_threads(batch, inputs, outputs)?
            } else {
                batch * outputs * 32
            };
            // SAFETY: buffers are sized for `batch` rows of `inputs` / `outputs` and every
            // bucket index is below `buckets`.
            unsafe {
                if wide {
                    cuda_launch! {
                        kernel: qat_dense_wide, stream: t.stream, module: t.module,
                        config: cfg_1d(threads),
                        args: [slice(x_dev), slice(w_dev), slice(bias_dev), slice(shared_dev),
                            slice(bucket_dev), slice_mut(out), slice_mut(raw),
                            batch as u32, inputs as u32, outputs as u32, 1u32]
                    }
                } else {
                    cuda_launch! {
                        kernel: qat_dense, stream: t.stream, module: t.module,
                        config: cfg_1d(threads),
                        args: [slice(x_dev), slice(w_dev), slice(bias_dev), slice(shared_dev),
                            slice(bucket_dev), slice_mut(out), slice_mut(raw),
                            batch as u32, inputs as u32, outputs as u32, 1u32]
                    }
                }
            }?;
            let out: Vec<u32> = out
                .to_host_vec(&t.stream)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            outs.push((raw.to_host_vec(&t.stream)?, out));
        }
        assert_eq!(outs[0], outs[1], "inputs={inputs} outputs={outputs}");
    }
    assert!(qat_dense_threads(1, 131_073, 16).is_err());
    assert!(qat_dense_threads(1, 131_072, 16).is_ok());
    assert!(qat_dense_threads(1 << 24, 30, 256).is_err());
    Ok(())
}

/// `qat_dense_tile` の raw / 出力が `qat_dense` と bit 単位で一致することを、1 block の行数で
/// 割り切れない batch と、4 の倍数でない入力数を含む寸法で確かめる。
#[test]
fn qat_dense_tile_matches_qat_dense() -> TestResult {
    let ctx = test_cuda_context()?;
    let t = trainer(&ctx, 128, true)?;
    let (batch, buckets) = (37_usize, 3_usize);
    for (inputs, outputs) in [(32, 64), (30, 32), (5, 2), (255, 17), (64, 256)] {
        let level = |i: usize| match i % 13 {
            0 => -128,
            1 => 127,
            _ => ((i * 53 + 17) % 256) as i32 - 128,
        };
        let x: Vec<f32> = (0..batch * inputs)
            .map(|i| {
                if i % 11 == 0 {
                    1.0
                } else {
                    ((i * 37 + 5) % 128) as f32 / 127.0
                }
            })
            .collect();
        let count = buckets * outputs * inputs;
        let w: Vec<f32> = (0..count).map(|i| level(i) as f32 / 64.0).collect();
        let bytes: Vec<i8> = (0..count).map(|i| level(i) as i8).collect();
        let bias: Vec<f32> = (0..buckets * outputs)
            .map(|i| ((i * 977) % 20001) as f32 / 8128.0 - 1.2)
            .collect();
        let bucket: Vec<i32> = (0..batch).map(|r| ((r * 2) % buckets) as i32).collect();
        let x = DeviceBuffer::from_host(&t.stream, &x)?;
        let w = DeviceBuffer::from_host(&t.stream, &w)?;
        let bytes = DeviceBuffer::from_host(&t.stream, &bytes)?;
        let bias = DeviceBuffer::from_host(&t.stream, &bias)?;
        let bucket = DeviceBuffer::from_host(&t.stream, &bucket)?;
        let mut results = Vec::new();
        for tile in [false, true] {
            let out = DeviceBuffer::<f32>::zeroed(&t.stream, batch * outputs)?;
            let raw = DeviceBuffer::<i32>::zeroed(&t.stream, batch * outputs)?;
            // SAFETY: buffers cover `batch` rows and every bucket index is below `buckets`.
            unsafe {
                if tile {
                    cuda_launch! {
                        kernel: qat_dense_tile, stream: t.stream, module: t.module,
                        config: cfg_qat_dense_tile(batch, outputs),
                        args: [slice(x), slice(bytes), slice(bias), slice(bucket), slice(out), slice(raw),
                            batch as u32, inputs as u32, outputs as u32]
                    }
                } else {
                    cuda_launch! {
                        kernel: qat_dense, stream: t.stream, module: t.module,
                        config: cfg_1d(qat_dense_threads(batch, inputs, outputs)?),
                        args: [slice(x), slice(w), slice(bias), slice(bias), slice(bucket), slice(out), slice(raw),
                            batch as u32, inputs as u32, outputs as u32, 0_u32]
                    }
                }
            }?;
            let bits: Vec<u32> = out
                .to_host_vec(&t.stream)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            results.push((raw.to_host_vec(&t.stream)?, bits));
        }
        assert_eq!(results[0], results[1], "inputs={inputs} outputs={outputs}");
    }
    Ok(())
}

#[test]
fn qat_l1_bytes_match_merged_weight_rounding() -> TestResult {
    let ctx = test_cuda_context()?;
    let mut t = trainer(&ctx, 128, true)?;
    let weights: Vec<_> = (0..t.l1_w.len())
        .map(|i| ((i % 277) as f32 - 138.5) / 64.0)
        .collect();
    let shared: Vec<_> = (0..t.l1_shared_weight.len())
        .map(|i| ((i % 13) as f32 - 6.0) / 256.0)
        .collect();
    t.l1_w = DeviceBuffer::from_host(&t.stream, &weights)?;
    t.l1_shared_weight = DeviceBuffer::from_host(&t.stream, &shared)?;
    t.qat_prepare()?;
    let bytes = t.qat_workspace().l1_weights.to_host_vec(&t.stream)?;
    let floats = t.l1_w.to_host_vec(&t.stream)?;
    for (i, &w) in weights.iter().enumerate() {
        let expected = quant_weight(w + shared[(i % 128) * 16 + (i / 128) % 16]);
        assert_eq!(bytes[i], expected as i8);
        assert_eq!(floats[i].to_bits(), (expected as f32 / 64.0).to_bits());
    }
    t.qat_swap();
    // The L2 byte copy follows the master on every preparation, including a reused workspace.
    for shift in [0, 5] {
        let master: Vec<_> = (0..t.l2_w.len())
            .map(|i| (((i + shift) % 277) as f32 - 138.5) / 64.0)
            .collect();
        t.l2_w = DeviceBuffer::from_host(&t.stream, &master)?;
        t.qat_prepare()?;
        let bytes = t.qat_workspace().l2_weights.to_host_vec(&t.stream)?;
        for (&byte, &w) in bytes.iter().zip(&master) {
            assert_eq!(byte, quant_weight(w) as i8);
        }
        t.qat_swap();
    }
    Ok(())
}

/// `qat_dense_wide_sorted` の raw / 出力が `qat_dense_wide` と bit 単位で一致すること。行の並べ替え
/// (bucket ごとに 16 行境界から始まり、端を -1 で埋める) は L1 の bucket sort と同じ形を host で作る。
#[test]
fn qat_dense_wide_sorted_matches_qat_dense_wide() -> TestResult {
    let ctx = test_cuda_context()?;
    let t = trainer(&ctx, 128, true)?;
    let batch = 40_usize;
    let buckets = 4_usize;
    for (inputs, outputs) in [
        (127, 1),
        (128, 16),
        (513, 17),
        (640, 17),
        (1536, 33),
        (2304, 16),
    ] {
        let x: Vec<f32> = (0..batch * inputs)
            .map(|i| ((i * 37 + 5 + (i / inputs) * 13) % 128) as f32 / 127.0)
            .collect();
        let w: Vec<f32> = (0..buckets * outputs * inputs)
            .map(|i| (((i * 53 + 17) % 256) as i32 - 128) as f32 / 64.0)
            .collect();
        let bias: Vec<f32> = (0..buckets * outputs)
            .map(|i| ((i * 977) % 20001) as f32 / 8128.0 - 1.2)
            .collect();
        let shared: Vec<f32> = (0..outputs).map(|i| (i as f32 - 3.5) / 8128.0).collect();
        // bucket 1 は 16 行ちょうど、他は端数を持つ。
        let bucket: Vec<i32> = (0..batch)
            .map(|r| if r < 16 { 1 } else { [0, 2, 3, 0, 3][r % 5] })
            .collect();
        let mut permutation = Vec::new();
        let mut bucket_sorted = Vec::new();
        for b in 0..buckets as i32 {
            for (row, _) in bucket.iter().enumerate().filter(|&(_, &v)| v == b) {
                permutation.push(row as i32);
                bucket_sorted.push(b);
            }
            while permutation.len() % 16 != 0 {
                permutation.push(-1);
                bucket_sorted.push(-1);
            }
        }
        permutation.extend([-1; 16]);
        bucket_sorted.extend([-1; 16]);
        let padded = permutation.len();
        let mut x_sorted = vec![0.0_f32; padded * inputs];
        for (sorted_row, &row) in permutation.iter().enumerate() {
            if let Ok(row) = usize::try_from(row) {
                x_sorted[sorted_row * inputs..][..inputs]
                    .copy_from_slice(&x[row * inputs..][..inputs]);
            }
        }
        let upload_f32 = |v: &[f32]| DeviceBuffer::from_host(&t.stream, v);
        let upload_i32 = |v: &[i32]| DeviceBuffer::from_host(&t.stream, v);
        let x_dev = upload_f32(&x)?;
        let w_dev = upload_f32(&w)?;
        let levels: Vec<i8> = x_sorted.iter().map(|x| (x * 127.0).round() as i8).collect();
        let weights: Vec<i8> = w.iter().map(|w| (w * 64.0) as i8).collect();
        let x_sorted_dev = DeviceBuffer::from_host(&t.stream, &levels)?;
        let w_sorted_dev = DeviceBuffer::from_host(&t.stream, &weights)?;
        let (bias_dev, shared_dev) = (upload_f32(&bias)?, upload_f32(&shared)?);
        let (bucket_dev, bucket_sorted_dev, permutation_dev) = (
            upload_i32(&bucket)?,
            upload_i32(&bucket_sorted)?,
            upload_i32(&permutation)?,
        );
        let mut results = Vec::new();
        for sorted in [false, true] {
            let out = DeviceBuffer::<f32>::zeroed(&t.stream, batch * outputs)?;
            let raw = DeviceBuffer::<i32>::zeroed(&t.stream, batch * outputs)?;
            // SAFETY: `x` has `batch` rows and `x_sorted` / the sorted arrays `padded` rows of
            // `inputs`; every bucket index is below `buckets` and every non-padding permutation
            // entry is a row below `batch`.
            unsafe {
                if sorted {
                    cuda_launch! {
                        kernel: qat_dense_wide_sorted, stream: t.stream, module: t.module,
                        config: LaunchConfig {
                            grid_dim: ((padded / 16) as u32, outputs.div_ceil(16) as u32, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        args: [slice(x_sorted_dev), slice(w_sorted_dev), slice(bias_dev), slice(shared_dev),
                            slice(bucket_sorted_dev), slice(permutation_dev), slice(out), slice(raw),
                            inputs as u32, outputs as u32, 1u32]
                    }
                } else {
                    cuda_launch! {
                        kernel: qat_dense_wide, stream: t.stream, module: t.module,
                        config: cfg_1d(batch * outputs.div_ceil(QAT_DENSE_WIDE_GROUP) * 32),
                        args: [slice(x_dev), slice(w_dev), slice(bias_dev), slice(shared_dev),
                            slice(bucket_dev), slice(out), slice(raw),
                            batch as u32, inputs as u32, outputs as u32, 1u32]
                    }
                }
            }?;
            let out: Vec<u32> = out
                .to_host_vec(&t.stream)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            results.push((raw.to_host_vec(&t.stream)?, out));
        }
        // bucket 1 の 16 行 (1 tile) で raw が行ごとに違うこと。
        let tile_rows: std::collections::BTreeSet<&[i32]> =
            results[0].0.chunks(outputs).take(16).collect();
        assert!(
            tile_rows.len() > 8,
            "inputs={inputs}: rows of one tile are not distinct"
        );
        assert_eq!(results[0], results[1], "inputs={inputs} outputs={outputs}");
    }
    Ok(())
}

#[test]
fn adam_bias_correction_matches_reference_with_fused_and_unfused_ft() -> TestResult {
    let ctx = test_cuda_context()?;
    for gradient_scale in [1.0_f32, 0.01] {
        for fused in [false, true] {
            for half_state in [false, true] {
                let features = FeatureSet::HalfKaHmMerged.spec();
                let mut t = GpuTrainer::new(
                    &ctx,
                    16,
                    128,
                    16,
                    32,
                    nnue_format::LayerStackHead::SplitSkip,
                    2,
                    BucketMode::ProgressKpAbs,
                    PrecisionFlags {
                        ft_fp16: true,
                        fp16_opt_state: half_state,
                        ..Default::default()
                    },
                    features,
                    OptimizerKind::AdamW,
                    OptimGroupConfig::resolve(0.2, None, None, None, None, None, None),
                    None,
                    None,
                    &LayerStackInit::default_uniform(),
                )?;
                t.adam_bias_correction = true;
                t.set_ft_fused_optimizer_enabled_for_test(fused);
                t.ft_w = DeviceBuffer::from_host(&t.stream, &vec![0.4; t.ft_w.len()])?;
                t.l1_shared_weight =
                    DeviceBuffer::from_host(&t.stream, &vec![0.4; t.l1_shared_weight.len()])?;
                let batch = BatchData::smoke_dummy(16, features);
                let data = batch.as_ref();
                let (mut expected, mut m, mut v) = (0.4_f64, 0.0_f64, 0.0_f64);
                let (mut expected_ft, mut ft_m, mut ft_v) = (0.4_f64, 0.0_f64, 0.0_f64);
                for step in 1..=3 {
                    if step == 3 {
                        let path = std::env::temp_dir().join(format!(
                            "tatara-adam-resume-{}-{fused}-{half_state}.ckpt",
                            std::process::id()
                        ));
                        t.lr_total_steps = Some(100);
                        t.save_raw_checkpoint(
                            &path,
                            2,
                            &nnue_train::trainer::CheckpointProducer::run_id_only("test"),
                            Some(10),
                        )?;
                        t.step_count = 0;
                        t.lr_total_steps = None;
                        t.load_raw_checkpoint(&path, false)?;
                        assert_eq!(t.step_count, 2);
                        assert_eq!(t.lr_total_steps, Some(100));
                        std::fs::remove_file(path)?;
                    }
                    let g = (if step == 2 { -0.02_f32 } else { 0.01_f32 }) * gradient_scale;
                    t.ft_w_grad = DeviceBuffer::from_host(&t.stream, &vec![g; t.ft_w.len()])?;
                    t.l1_shared_weight_grad =
                        DeviceBuffer::from_host(&t.stream, &vec![g; t.l1_shared_weight.len()])?;
                    let mut now = std::time::Instant::now();
                    let mut context = StepContext::new(
                        &t,
                        &data,
                        StepOptions {
                            lr: 0.01,
                            wdl_lambda: WdlBlend::default(),
                            loss: SMOKE_LOSS_WRM,
                            validate: false,
                            forward_output: false,
                            profile_step: false,
                            prof_t0: &mut now,
                        },
                    )?;
                    t.optimizer_step(&mut context)?;
                    let b1 = f64::from(OptimizerKind::AdamW.default_beta1());
                    let b2 = f64::from(BETA2);
                    m = b1 * m + (1.0 - b1) * f64::from(g);
                    v = b2 * v + (1.0 - b2) * f64::from(g).powi(2);
                    expected = expected * (1.0 - f64::from(0.01_f32) * f64::from(0.2_f32))
                        - f64::from(0.01_f32) * (m / (1.0 - b1.powi(step)))
                            / ((v / (1.0 - b2.powi(step))).sqrt() + f64::from(EPS));
                    ft_m = b1 * ft_m + (1.0 - b1) * f64::from(g);
                    ft_v = b2 * ft_v + (1.0 - b2) * f64::from(g).powi(2);
                    expected_ft = expected_ft * (1.0 - f64::from(0.01_f32) * f64::from(0.2_f32))
                        - f64::from(0.01_f32) * (ft_m / (1.0 - b1.powi(step)))
                            / ((ft_v / (1.0 - b2.powi(step))).sqrt() + f64::from(EPS));
                    if half_state {
                        // The update uses unrounded moments; only the next step sees clamped FP16 state.
                        // At g=0.01 both scaled moments exceed 65504; g=0.0001 avoids saturation.
                        let store = |value: f64, scale: f32| {
                            ((value * f64::from(scale)).clamp(-65504.0, 65504.0) as f16) as f64
                                / f64::from(scale)
                        };
                        ft_m = store(ft_m, FT_OPT_M_SCALE);
                        ft_v = store(ft_v, FT_OPT_V_SCALE);
                    }
                    for (label, weight, tolerance) in [
                        ("ft", &t.ft_w, if half_state { 2e-5 } else { 2e-6 }),
                        ("shared L1", &t.l1_shared_weight, 2e-6),
                    ] {
                        let expected = if label == "ft" { expected_ft } else { expected };
                        for actual in weight.to_host_vec(&t.stream)? {
                            assert!(
                                (f64::from(actual) - expected).abs() < tolerance,
                                "{label}, fused={fused}, half_state={half_state}, step={step}, gradient_scale={gradient_scale}: {actual} vs {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_l1_decay_changes_only_shared_weight_and_default_is_bit_identical() -> TestResult {
    let ctx = test_cuda_context()?;
    let features = FeatureSet::HalfKaHmMerged.spec();
    let mut baseline = trainer(&ctx, 128, false)?;
    let initial = baseline.to_layerstack_weights()?;
    for override_decay in [None, Some(0.4)] {
        let mut t = trainer(&ctx, 128, false)?;
        t.load_layerstack_weights(&initial)?;
        t.optimizer = OptimizerKind::AdamW;
        t.optim_groups = OptimGroupConfig::resolve(0.2, None, None, None, None, None, None)
            .with_l1_lr_mult(Some(0.5))
            .with_l1_shared_weight_decay(override_decay);
        baseline.load_layerstack_weights(&initial)?;
        baseline.optimizer = OptimizerKind::AdamW;
        baseline.optim_groups = OptimGroupConfig::resolve(0.2, None, None, None, None, None, None)
            .with_l1_lr_mult(Some(0.5));
        let batch = BatchData::smoke_dummy(16, features);
        let mut data = batch.as_ref();
        data.per_pos_norm = 0.0;
        baseline.step(&data, 0.02, 0.0, SMOKE_LOSS_WRM)?;
        t.step(&data, 0.02, 0.0, SMOKE_LOSS_WRM)?;
        for (a, b) in [
            (&t.ft_w, &baseline.ft_w),
            (&t.ft_b, &baseline.ft_b),
            (&t.l1_w, &baseline.l1_w),
            (&t.l1_b, &baseline.l1_b),
            (&t.l1_shared_bias, &baseline.l1_shared_bias),
            (&t.l2_w, &baseline.l2_w),
            (&t.l2_b, &baseline.l2_b),
            (&t.l3_w, &baseline.l3_w),
            (&t.l3_b, &baseline.l3_b),
        ] {
            let bits = |w: &DeviceBuffer<f32>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                Ok(w.to_host_vec(&t.stream)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            assert_eq!(bits(a)?, bits(b)?);
        }
        let got = t.l1_shared_weight.to_host_vec(&t.stream)?;
        if let Some(decay) = override_decay {
            for (&actual, &before) in got.iter().zip(&initial.l1_shared_weight) {
                assert!((actual - before * (1.0 - 0.01 * decay)).abs() < 1e-7);
            }
            assert_ne!(got, baseline.l1_shared_weight.to_host_vec(&t.stream)?);
        } else {
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                baseline
                    .l1_shared_weight
                    .to_host_vec(&t.stream)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn qat_warmup_matches_off_dense_and_resume_across_boundary() -> TestResult {
    let ctx = test_cuda_context()?;
    let mut scheduled = trainer(&ctx, 128, false)?;
    let mut reference = trainer(&ctx, 128, false)?;
    let mut resumed = trainer(&ctx, 128, false)?;
    let path = std::env::temp_dir().join(format!("tatara-qat-warmup-{}.ckpt", std::process::id()));
    let producer = nnue_train::trainer::CheckpointProducer::run_id_only("test");
    scheduled.configure_qat(Some(QatMode::Dense))?;
    scheduled.qat_warmup_steps = Some(2);
    reference.configure_qat(Some(QatMode::Off))?;
    let mut batch = BatchData::smoke_dummy(16, FeatureSet::HalfKaHmMerged.spec());
    // Identical rows make atomic bucket ordering and gradient accumulation order irrelevant
    // to bitwise comparisons while retaining nonzero gradients through the full training path.
    let max_active = FeatureSet::HalfKaHmMerged.spec().max_active();
    for indices in [&mut batch.stm_indices, &mut batch.nstm_indices] {
        let row = indices[..max_active].to_vec();
        for target in indices.chunks_exact_mut(max_active) {
            target.copy_from_slice(&row);
        }
    }

    fn assert_state_eq(a: &GpuTrainer, b: &GpuTrainer) -> TestResult {
        let (a_step, a_groups) = a.raw_checkpoint_state_to_host()?;
        let (b_step, b_groups) = b.raw_checkpoint_state_to_host()?;
        assert_eq!(a_step, b_step);
        assert_eq!(a_groups.len(), b_groups.len());
        if a_step > 0 {
            assert!(
                a_groups
                    .iter()
                    .any(|(_, (_, m, _, _))| m.iter().any(|&v| v != 0.0))
            );
        }
        for ((a_name, a), (b_name, b)) in a_groups.into_iter().zip(b_groups) {
            assert_eq!(a_name, b_name);
            for (component, a, b) in [
                ("weight", a.0, b.0),
                ("moment", a.1, b.1),
                ("variance", a.2, b.2),
                ("slow", a.3, b.3),
            ] {
                assert_eq!(a.len(), b.len(), "{a_name}/{component}");
                for (index, (a, b)) in a.into_iter().zip(b).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "completed_steps={a_step} {a_name}/{component}[{index}]: {a} vs {b}"
                    );
                }
            }
        }
        Ok(())
    }

    assert_state_eq(&scheduled, &reference)?;
    for step in 0..4 {
        if step == 2 {
            reference.save_raw_checkpoint(&path, 0, &producer, None)?;
            let mut dense = trainer(&ctx, 128, false)?;
            dense.load_raw_checkpoint(&path, false)?;
            dense.configure_qat(Some(QatMode::Dense))?;
            assert_eq!(dense.qat_warmup_steps, None);
            assert_state_eq(&reference, &dense)?;
            reference = dense;
        }
        assert_eq!(scheduled.qat_active(), step >= 2);
        assert_eq!(reference.qat_active(), step >= 2);
        let expected = reference.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
        let actual = scheduled.validate(&batch.as_ref(), 0.5, SMOKE_LOSS_WRM)?;
        assert_eq!(actual.loss.to_bits(), expected.loss.to_bits());
        assert_eq!(
            actual
                .net_output
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected
                .net_output
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(scheduled.step_count, step);
        scheduled.step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?;
        reference.step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?;
        assert_state_eq(&scheduled, &reference)?;
        if step == 0 {
            scheduled.save_raw_checkpoint(&path, 1, &producer, None)?;
            resumed.load_raw_checkpoint(&path, false)?;
            assert_eq!(resumed.qat_warmup_steps, Some(2));
            assert_eq!(resumed.step_count, 1);
            assert_state_eq(&scheduled, &resumed)?;
        } else {
            resumed.step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?;
            assert_state_eq(&scheduled, &resumed)?;
        }
    }
    std::fs::remove_file(path)?;
    Ok(())
}
