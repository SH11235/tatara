use super::gpu_test_context::test_cuda_context;
#[cfg(feature = "oxide")]
use crate::kernels::*;
use crate::{kernel_module::load_kernel_module_with_fallback, trainer_common::cfg_1d};
use gpu_runtime::{DeviceBuffer, cuda_launch};

#[test]
fn partial_threat_gpu_matches_cpu_forward_backward() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let rows = 1536;
    let indices = [0_i32, 2, 4, -1, 1, 3, 2, 2];
    let nnz = [3_i32, 4];
    let pairs = [0_u32, 1, 3];
    for width in [6, 512] {
        for factor in [false, true] {
            for half in [false, true] {
                let real_n = 2 * rows + 3 * width;
                let n = real_n + if factor { 2 * rows + 2 * width } else { 0 };
                let weight: Vec<f32> = (0..n)
                    .map(|i| ((i * 7 % 101) as f32 - 50.0) / 113.0)
                    .collect();
                let shape = [
                    rows as u32,
                    2,
                    3,
                    width as u32,
                    4,
                    2,
                    factor as u32,
                    half as u32,
                    if factor { 2 } else { 0 },
                ];
                let w = DeviceBuffer::from_host(&stream, &weight)?;
                let idx = DeviceBuffer::from_host(&stream, &indices)?;
                let nnz_dev = DeviceBuffer::from_host(&stream, &nnz)?;
                let pair_dev = DeviceBuffer::from_host(&stream, &pairs)?;
                let shape_dev = DeviceBuffer::from_host(&stream, &shape)?;
                let mut expected = vec![0.0_f32; 2 * rows];
                for b in 0..2 {
                    for &f in &indices[b * 4..b * 4 + nnz[b] as usize] {
                        let f = f as usize;
                        let row_width = if f < 2 { rows } else { width };
                        let start = if f < 2 {
                            f * rows
                        } else {
                            2 * rows + (f - 2) * width
                        };
                        let virtual_start = if f < 2 {
                            real_n + f * rows
                        } else {
                            real_n + 2 * rows + usize::from(f > 2) * width
                        };
                        for c in 0..row_width {
                            let col = if c < row_width / 2 {
                                c
                            } else {
                                rows / 2 + c - row_width / 2
                            };
                            let mut value = weight[start + c];
                            if factor {
                                value += weight[virtual_start + c];
                            }
                            if half {
                                value = (value as f16) as f32;
                            }
                            expected[b * rows + col] += value;
                        }
                    }
                }
                let comb = DeviceBuffer::<f32>::zeroed(&stream, real_n)?;
                // SAFETY: the packed cache covers only real rows; partners are in w's virtual block.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_fold, stream: stream, module: module, config: cfg_1d(real_n),
                        args: [slice(w), slice(pair_dev), slice(shape_dev), slice(comb), 0_u32]
                    }
                }?;
                let out = DeviceBuffer::<f32>::zeroed(&stream, 2 * rows)?;
                let lanes = if cfg!(feature = "native") && width.is_multiple_of(8) {
                    4
                } else {
                    1
                };
                let order = DeviceBuffer::from_host(&stream, &[1_i32, 0])?;
                // SAFETY: all allocations follow the synthetic shape, with one writer per output cell.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_forward, stream: stream, module: module, config: cfg_1d(2 * rows / lanes),
                        args: [slice(comb), slice(idx), slice(nnz_dev), slice(out), slice(shape_dev), 2_u64, slice(order)]
                    }
                }?;
                assert_eq!(out.to_host_vec(&stream)?, expected);
                if half {
                    let out_from_fp32 =
                        DeviceBuffer::from_host(&stream, &vec![f16::NAN; 2 * rows])?;
                    // SAFETY: same shape as the FP32-output launch.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_forward_fp16_out, stream: stream, module: module, config: cfg_1d(2 * rows / lanes),
                            args: [slice(comb), slice(idx), slice(nnz_dev), slice(out_from_fp32), slice(shape_dev), 2_u64, slice(order)]
                        }
                    }?;
                    let expected_half: Vec<f16> = expected.iter().map(|&v| v as f16).collect();
                    assert_eq!(out_from_fp32.to_host_vec(&stream)?, expected_half);
                    #[cfg(feature = "native")]
                    {
                        let comb_h = DeviceBuffer::<f16>::zeroed(&stream, real_n)?;
                        // SAFETY: each real row owns its output and its partner lies in w.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_fold_to_fp16, stream: stream, module: module,
                                config: gpu_runtime::LaunchConfig {
                                    grid_dim: (5, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0,
                                },
                                args: [slice(w), slice(pair_dev), slice(shape_dev), slice(comb_h), 0_u32]
                            }
                        }?;
                        let folded_bits: Vec<u16> = comb
                            .to_host_vec(&stream)?
                            .into_iter()
                            .map(|value| (value as f16).to_bits())
                            .collect();
                        let half_bits: Vec<u16> = comb_h
                            .to_host_vec(&stream)?
                            .into_iter()
                            .map(f16::to_bits)
                            .collect();
                        assert_eq!(folded_bits, half_bits);
                        let out_h = DeviceBuffer::from_host(&stream, &vec![f16::NAN; 2 * rows])?;
                        let out_f = DeviceBuffer::from_host(&stream, &vec![f32::NAN; 2 * rows])?;
                        // SAFETY: both output arrays are sized for all ordered positions.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_forward_fp16_weights_out, stream: stream, module: module,
                                config: cfg_1d(2 * rows / lanes),
                                args: [slice(comb_h), slice(idx), slice(nnz_dev), slice(out_h), slice(shape_dev), 2_u64, slice(order)]
                            }?;
                            cuda_launch! {
                                kernel: partial_ft_forward_fp16_weights, stream: stream, module: module,
                                config: cfg_1d(2 * rows / lanes),
                                args: [slice(comb_h), slice(idx), slice(nnz_dev), slice(out_f), slice(shape_dev), 2_u64, slice(order)]
                            }?;
                        }
                        assert_eq!(out_h.to_host_vec(&stream)?, expected_half);
                        assert_eq!(out_f.to_host_vec(&stream)?, expected);
                    }
                }
                let gradient: Vec<f32> = (0..2 * rows)
                    .map(|i| ((i % 47) as f32 - 23.0) / 64.0)
                    .collect();
                let gout = DeviceBuffer::from_host(&stream, &gradient)?;
                let gout_h = DeviceBuffer::from_host(
                    &stream,
                    &gradient.iter().map(|&v| v as f16).collect::<Vec<_>>(),
                )?;
                let mut positions = Vec::<u32>::new();
                let mut offsets = vec![0_u32];
                for f in 0..5 {
                    for b in 0..2 {
                        for &index in &indices[b * 4..b * 4 + nnz[b] as usize] {
                            if index == f {
                                positions.push(b as u32);
                            }
                        }
                    }
                    offsets.push(positions.len() as u32);
                }
                let positions_dev = DeviceBuffer::from_host(&stream, &positions)?;
                let offsets_dev = DeviceBuffer::from_host(&stream, &offsets)?;
                let mut result = DeviceBuffer::<f32>::zeroed(&stream, n)?;
                for add in 0..2_u32 {
                    if half {
                        // SAFETY: inverse-index lists contain valid batch rows and cover every real parameter.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_gather_fp16, stream: stream, module: module, config: cfg_1d(real_n),
                                args: [slice(gout_h), slice(positions_dev), slice(offsets_dev), slice(result), slice(shape_dev), add, 0.5_f32]
                            }
                        }?;
                    } else {
                        // SAFETY: same bounds as the half-gradient launch.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_gather, stream: stream, module: module, config: cfg_1d(real_n),
                                args: [slice(gout), slice(positions_dev), slice(offsets_dev), slice(result), slice(shape_dev), add, 0.5_f32]
                            }
                        }?;
                    }
                }
                #[cfg(feature = "native")]
                if half && width.is_multiple_of(4) {
                    let paired = DeviceBuffer::<f32>::zeroed(&stream, n)?;
                    let tiles = 2 * rows.div_ceil(128) + 3 * width.div_ceil(128);
                    for add in 0..2_u32 {
                        // SAFETY: each aligned pair stays inside a row half and tiles cover all real rows.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_gather_fp16_pairs, stream: stream, module: module,
                                config: gpu_runtime::LaunchConfig {
                                    grid_dim: (tiles as u32, 1, 1),
                                    block_dim: (64, 1, 1),
                                    shared_mem_bytes: 0,
                                },
                                args: [slice(gout_h), slice(positions_dev), slice(offsets_dev),
                                       slice(paired), slice(shape_dev), add, 0.5_f32]
                            }
                        }?;
                    }
                    let bits = |weights: &DeviceBuffer<f32>| {
                        weights
                            .to_host_vec(&stream)
                            .map(|values| values.into_iter().map(f32::to_bits).collect::<Vec<_>>())
                    };
                    assert_eq!(bits(&paired)?, bits(&result)?);
                }
                let mut expected_grad = vec![0.0; n];
                for f in 0..5 {
                    let row_width = if f < 2 { rows } else { width };
                    let start = if f < 2 {
                        f * rows
                    } else {
                        2 * rows + (f - 2) * width
                    };
                    for c in 0..row_width {
                        let col = if c < row_width / 2 {
                            c
                        } else {
                            rows / 2 + c - row_width / 2
                        };
                        for p in offsets[f]..offsets[f + 1] {
                            expected_grad[start + c] +=
                                gradient[positions[p as usize] as usize * rows + col];
                        }
                    }
                }
                if factor {
                    // SAFETY: virtual writes and real reads occupy disjoint regions of result.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_reduce, stream: stream, module: module, config: cfg_1d(n - real_n),
                            args: [slice_mut(result), slice(pair_dev), slice(shape_dev)]
                        }
                    }?;
                    let real_copy = expected_grad[..real_n].to_vec();
                    expected_grad[real_n..real_n + 2 * rows]
                        .copy_from_slice(&real_copy[..2 * rows]);
                    for f in 0..3 {
                        for c in 0..width {
                            expected_grad[real_n + 2 * rows + usize::from(f > 0) * width + c] +=
                                real_copy[2 * rows + f * width + c];
                        }
                    }
                }
                assert_eq!(result.to_host_vec(&stream)?, expected_grad);
                let mut groups = vec![Vec::<usize>::new(); rows];
                for f in 0..5 {
                    let size = if f < 2 { rows } else { width };
                    let start = if f < 2 {
                        f * rows
                    } else {
                        2 * rows + (f - 2) * width
                    };
                    for c in 0..size {
                        let col = if c < size / 2 {
                            c
                        } else {
                            rows / 2 + c - size / 2
                        };
                        groups[col].push(start + c);
                    }
                }
                if factor {
                    for p in 0..2 {
                        for (c, group) in groups.iter_mut().enumerate() {
                            group.push(real_n + p * rows + c);
                        }
                        for c in 0..width {
                            let col = if c < width / 2 {
                                c
                            } else {
                                rows / 2 + c - width / 2
                            };
                            groups[col].push(real_n + 2 * rows + p * width + c);
                        }
                    }
                }
                let norms = DeviceBuffer::<f32>::zeroed(&stream, rows)?;
                let sums = DeviceBuffer::<f64>::zeroed(&stream, rows * 256)?;
                // SAFETY: norms has one cell per output column and weight follows shape.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_norm, stream: stream, module: module, config: cfg_1d(rows * 256),
                        args: [slice(w), slice(shape_dev), slice(sums)]
                    }
                }?;
                // SAFETY: sums contains 256 partitions per column and norms has rows cells.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_norm_finalize, stream: stream, module: module, config: cfg_1d(rows),
                        args: [slice(sums), slice(norms), rows as u32]
                    }
                }?;
                let actual_norms = norms.to_host_vec(&stream)?;
                let expected_norms: Vec<f32> = groups
                    .iter()
                    .map(|group| {
                        group
                            .iter()
                            .map(|&k| f64::from(weight[k]).powi(2))
                            .sum::<f64>()
                            .sqrt() as f32
                    })
                    .collect();
                for (&a, &b) in actual_norms.iter().zip(&expected_norms) {
                    assert!((a - b).abs() < 1.0e-6);
                }
                // SAFETY: one writer per parameter; each reads a valid FT-column norm.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_norm_apply, stream: stream, module: module, config: cfg_1d(n),
                        args: [slice(w), slice(shape_dev), slice(norms), 0.1_f32, 0.01_f32]
                    }
                }?;
                let updated = w.to_host_vec(&stream)?;
                for (col, group) in groups.iter().enumerate() {
                    let multiplier =
                        1.0 - 0.01 * (0.2 * (1.0 - 1.0 / (expected_norms[col] + 1.0e-8)));
                    for &k in group {
                        assert!((updated[k] - weight[k] * multiplier).abs() < 1.0e-6);
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
const TILE_BLOCK: crate::trainer_layerstack::GatherBlock = crate::trainer_layerstack::GatherBlock {
    threads: 128,
    rows: 2,
};

#[cfg(feature = "native")]
#[test]
fn partial_threat_active_gather_and_reduce_preserve_gradient_bits()
-> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::PartialGather;

    check_partial_threat_active_gather_bits(PartialGather::Row)?;
    check_partial_threat_active_gather_bits(PartialGather::Tile)
}

#[cfg(feature = "native")]
fn check_partial_threat_active_gather_bits(
    variant: crate::trainer_layerstack::PartialGather,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::{
        PartialGather, partial_ft_gather_row_config, partial_ft_gather_tile_config,
    };

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let batch = 11;
    let base = 4;
    let threats = 4;
    let piece = 2;
    let scale = 0.000091_827_f32;
    // Each section includes STM-only, NSTM-only, shared, and unused features.
    let active = [1_u32, 1, 0, 1, 1, 0, 1, 1];
    let mask = DeviceBuffer::from_host(&stream, &active)?;
    let pairs = DeviceBuffer::from_host(&stream, &[0_u32, 2, 4])?;
    let lists: [[&[u32]; 8]; 2] = [
        [
            &[
                3, 9, 0, 5, 3, 1, 2, 9, 10, 7, 2, 3, 8, 4, 6, 1, 10, 2, 9, 5, 0, 4, 2, 8, 10, 1, 6,
                7, 5,
            ],
            &[],
            &[],
            &[8, 1, 4, 3, 8, 0, 2, 7, 6, 4, 1, 3, 5],
            &[10, 1, 7, 2, 4],
            &[],
            &[],
            &[
                2, 4, 5, 1, 7, 8, 4, 0, 3, 1, 9, 2, 10, 3, 6, 5, 1, 8, 2, 3, 1, 7, 8, 2, 5,
            ],
        ],
        [
            &[],
            &[3],
            &[],
            &[5, 5, 3, 0, 10, 7, 0, 8, 1, 9, 10, 2, 5, 3, 4, 7, 8],
            &[],
            &[],
            &[
                9, 1, 8, 6, 5, 4, 1, 3, 7, 0, 10, 4, 8, 3, 6, 7, 2, 10, 5, 9, 0, 2, 1, 8, 6, 10, 4,
                3, 2,
            ],
            &[
                4, 9, 6, 5, 2, 1, 8, 3, 0, 10, 4, 8, 3, 6, 7, 2, 10, 5, 9, 0, 2, 1, 8, 6,
            ],
        ],
    ];
    let stale = f32::from_bits(0x7fc0_0001);
    for (rows, width) in [(321_usize, 193_usize), (1536, 512)] {
        let paired = rows.is_multiple_of(4) && width.is_multiple_of(4);
        if !paired && variant == PartialGather::Tile {
            continue;
        }
        let shape = DeviceBuffer::from_host(
            &stream,
            &[
                rows as u32,
                base as u32,
                threats as u32,
                width as u32,
                0,
                piece as u32,
            ],
        )?;
        let real_len = base * rows + threats * width;
        let virtual_len = piece * rows + 2 * width;
        let reference = DeviceBuffer::from_host(&stream, &vec![stale; real_len + virtual_len])?;
        let actual = DeviceBuffer::from_host(&stream, &vec![stale; real_len + virtual_len])?;
        let scalar_config = cfg_1d(real_len);
        let pairs_config = partial_ft_gather_row_config(base, threats, rows, width)?;
        let mut stm = None;
        for (perspective, lists) in lists.iter().enumerate() {
            let mut offsets = vec![0_u32];
            let mut positions = Vec::new();
            for list in lists {
                positions.extend_from_slice(list);
                offsets.push(positions.len() as u32);
            }
            let offsets = DeviceBuffer::from_host(&stream, &offsets)?;
            let positions = DeviceBuffer::from_host(&stream, &positions)?;
            let hg: Vec<f16> = (0..batch * rows)
                .map(|i| {
                    let sign = ((i + perspective) % 2) as u16;
                    f16::from_bits((sign << 15) | ((i * 277 % 0x7c00) as u16))
                })
                .collect();
            let half = DeviceBuffer::from_host(&stream, &hg)?;
            let add = perspective as u32;
            // SAFETY: all positions are in the batch, the mask covers all features,
            // and both launches cover the same packed real block.
            unsafe {
                if paired {
                    cuda_launch! {
                        kernel: partial_ft_gather_fp16_pairs, stream: stream, module: module, config: pairs_config,
                        args: [slice(half), slice(positions), slice(offsets), slice(reference), slice(shape), add, scale]
                    }?;
                    if variant == PartialGather::Row {
                        cuda_launch! {
                            kernel: partial_ft_gather_fp16_pairs_active_row, stream: stream, module: module, config: pairs_config,
                            args: [slice(half), slice(positions), slice(offsets), slice(actual), slice(shape), add, scale, slice(mask)]
                        }?;
                    } else {
                        for (first, count, packed_width) in
                            [(0, base, rows), (base, threats, width)]
                        {
                            cuda_launch! {
                                kernel: partial_ft_gather_fp16_pairs_active_tile, stream: stream, module: module,
                                config: partial_ft_gather_tile_config(count, packed_width, TILE_BLOCK),
                                args: [slice(half), slice(positions), slice(offsets), slice(actual), slice(mask),
                                       first as u32, count as u32, rows as u32, packed_width as u32, add, scale]
                            }?;
                        }
                    }
                } else {
                    let float = DeviceBuffer::from_host(
                        &stream,
                        &hg.into_iter().map(|value| value as f32).collect::<Vec<_>>(),
                    )?;
                    cuda_launch! {
                        kernel: partial_ft_gather_fp16, stream: stream, module: module, config: scalar_config,
                        args: [slice(half), slice(positions), slice(offsets), slice(reference), slice(shape), add, scale]
                    }?;
                    cuda_launch! {
                        kernel: partial_ft_gather_active, stream: stream, module: module, config: scalar_config,
                        args: [slice(float), slice(positions), slice(offsets), slice(actual), slice(shape), add, scale, slice(mask)]
                    }?;
                    stream.synchronize()?;
                }
            }
            if paired && variant == PartialGather::Row {
                if let Some((stm_grad, sp, so)) = &stm {
                    let combined =
                        DeviceBuffer::from_host(&stream, &vec![stale; real_len + virtual_len])?;
                    // SAFETY: the two indices and the aligned row grid match the row launches.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_gather_fp16_pairs_active_interleaved,
                            stream: stream, module: module, config: pairs_config,
                            args: [slice(stm_grad), slice(sp), slice(so), slice(half), slice(positions),
                                   slice(offsets), slice(combined), slice(shape), scale, slice(mask)]
                        }
                    }?;
                    for (k, (x, y)) in combined
                        .to_host_vec(&stream)?
                        .iter()
                        .zip(actual.to_host_vec(&stream)?)
                        .enumerate()
                    {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "interleaved {rows}/{width}, element {k}"
                        );
                    }
                } else {
                    stm = Some((half, positions, offsets));
                }
            }
            let reference = reference.to_host_vec(&stream)?;
            let actual = actual.to_host_vec(&stream)?;
            let mut start = 0;
            for (feature, live) in active.into_iter().enumerate() {
                let end = start + if feature < base { rows } else { width };
                for k in start..end {
                    let expected = if live == 0 { stale } else { reference[k] };
                    assert_eq!(
                        actual[k].to_bits(),
                        expected.to_bits(),
                        "{variant:?}, {rows}/{width}, pass {add}, feature {feature}, element {k}"
                    );
                }
                start = end;
            }
        }
        // SAFETY: both launches write only the virtual rows after the real block.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_reduce, stream: stream, module: module, config: cfg_1d(virtual_len),
                args: [slice(reference), slice(pairs), slice(shape)]
            }?;
            cuda_launch! {
                kernel: partial_ft_reduce_active, stream: stream, module: module, config: cfg_1d(virtual_len),
                args: [slice(actual), slice(pairs), slice(shape), slice(mask)]
            }?;
        }
        let reference = reference.to_host_vec(&stream)?;
        let actual = actual.to_host_vec(&stream)?;
        for k in real_len..real_len + virtual_len {
            assert_eq!(
                actual[k].to_bits(),
                reference[k].to_bits(),
                "{variant:?}, {rows}/{width}, virtual element {k}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn sampled_piece_grid_covers_every_column() {
    use crate::trainer_layerstack::{GatherBlock, interleaved_fp16_grid};

    for (threads, rows) in [(32, 1), (128, 1), (128, 2), (96, 3), (512, 8)] {
        let block = GatherBlock { threads, rows };
        for width in (2_usize..=4096).step_by(2) {
            for (first, sampled) in [(0, true), (0, false), (5, true)] {
                let cfg = interleaved_fp16_grid(first, 7, width, width, block, sampled);
                let wide = sampled && first == 0 && width.is_multiple_of(4);
                let columns = (threads / rows) * if wide { 4 } else { 2 };
                assert_eq!(cfg.grid_dim.1 as usize, width.div_ceil(columns));
                assert_eq!(cfg.grid_dim.0 as usize, 7_usize.div_ceil(rows));
            }
        }
    }
}

/// The gathers of an update window overwrite the rows that are new in it. The reference clears
/// those rows first and then adds to every row. The gather by column slabs matches the one by
/// rows bit for bit with every block shape.
#[cfg(feature = "native")]
#[test]
fn window_gathers_match_clearing_new_rows() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::{
        GatherBlock, interleaved_fp16_grid, partial_ft_gather_row_config,
        partial_ft_gather_tile_config,
    };

    const BATCH: usize = 61;
    const PIECES: usize = 5;
    const THREATS: usize = 7;
    // (active, already in the window, references of each side)
    const FEATURES: [(u32, u32, [usize; 2]); PIECES + THREATS] = [
        (1, 1, [29, 14]),
        (1, 0, [13, 33]),
        (1, 0, [0, 7]),
        (1, 0, [0, 0]),
        (0, 0, [0, 0]),
        (1, 0, [27, 0]),
        (1, 1, [3, 3]),
        (1, 0, [1, 2]),
        (1, 1, [0, 3]),
        (1, 0, [4, 2]),
        (1, 1, [0, 0]),
        (0, 1, [0, 0]),
    ];
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let active = DeviceBuffer::from_host(&stream, &FEATURES.map(|f| f.0))?;
    let window = DeviceBuffer::from_host(&stream, &FEATURES.map(|f| f.1))?;
    let every_row = DeviceBuffer::from_host(&stream, &[1_u32; PIECES + THREATS])?;
    let factors: Vec<f32> = (0..BATCH).map(|p| 1.0 + (p % 7) as f32 * 0.37).collect();
    let factors = DeviceBuffer::from_host(&stream, &factors)?;
    let index = |side: usize| -> Result<_, Box<dyn std::error::Error>> {
        let (mut positions, mut offsets) = (Vec::new(), vec![0_u32]);
        for (f, feature) in FEATURES.iter().enumerate() {
            positions
                .extend((0..feature.2[side]).map(|i| ((i * 23 + f * 5 + side) % BATCH) as u32));
            offsets.push(positions.len() as u32);
        }
        Ok((
            DeviceBuffer::from_host(&stream, &positions)?,
            DeviceBuffer::from_host(&stream, &offsets)?,
        ))
    };
    let index = [index(0)?, index(1)?];
    for (rows, width) in [
        (1536_usize, 512_usize),
        (1536, 1536),
        (1024, 1024),
        (520, 168),
        (768, 512),
        (1028, 1028),
    ] {
        let gradients = [0, 1].map(|side| {
            let values: Vec<f16> = (0..BATCH * rows)
                .map(|i| (((i * 277 + side * 91) % 4099) as f32 * 0.03 - 61.0) as f16)
                .collect();
            DeviceBuffer::from_host(&stream, &values)
        });
        let [stm, nstm] = gradients;
        let gradients = [stm?, nstm?];
        let shape = [rows, PIECES, THREATS, width].map(|n| n as u32);
        let shape = DeviceBuffer::from_host(&stream, &shape)?;
        let (mut stale, mut cleared) = (Vec::new(), Vec::new());
        for (f, &(live, old, _)) in FEATURES.iter().enumerate() {
            for c in 0..if f < PIECES { rows } else { width } {
                let sum = (f * 31 + c) as f32 * 0.01 - 3.0;
                stale.push(if old == 1 { sum } else { f32::NAN });
                cleared.push(match (live, old) {
                    (_, 1) => sum,
                    (1, _) => 0.0,
                    _ => f32::NAN,
                });
            }
        }
        for layout in ["row", "tile", "interleaved"] {
            let run = |clear_first: bool| -> Result<_, Box<dyn std::error::Error>> {
                let start = if clear_first { &cleared } else { &stale };
                let result = DeviceBuffer::from_host(&stream, start)?;
                let mask = if clear_first { &every_row } else { &window };
                if layout == "interleaved" {
                    let config = partial_ft_gather_row_config(PIECES, THREATS, rows, width)?;
                    // SAFETY: the indices and the grid match the packed shape.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_sampled_gather_interleaved_window,
                            stream: stream, module: module, config: config,
                            args: [slice(gradients[0]), slice(index[0].0), slice(index[0].1),
                                   slice(gradients[1]), slice(index[1].0), slice(index[1].1),
                                   slice(result), slice(shape), 0.013_f32, slice(active),
                                   slice(factors), slice(mask)]
                        }
                    }?;
                    return Ok(result.to_host_vec(&stream)?);
                }
                for side in 0..2 {
                    let add = if side == 0 && !clear_first { 2_u32 } else { 1 };
                    for (first, count, width) in [(0, PIECES, rows), (PIECES, THREATS, width)] {
                        let tile = layout == "tile";
                        let config = if tile {
                            partial_ft_gather_tile_config(count, width, TILE_BLOCK)
                        } else {
                            partial_ft_gather_row_config(0, count, rows, width)?
                        };
                        // SAFETY: each launch covers one section of the packed shape.
                        unsafe {
                            cuda_launch! {
                                kernel: ft_sampled_gather, stream: stream, module: module, config: config,
                                args: [slice(gradients[side]), slice(index[side].0), slice(index[side].1),
                                       slice(result), slice(active), slice(factors), slice(mask),
                                       first as u32, count as u32, rows as u32, width as u32, add,
                                       0.013_f32, 1_u32, 1_u32, u32::from(tile)]
                            }
                        }?;
                    }
                }
                Ok(result.to_host_vec(&stream)?)
            };
            let (actual, expected) = (run(false)?, run(true)?);
            let mut changed = 0;
            for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    a == e || (a.is_nan() && e.is_nan() && stale[i].is_nan()),
                    "{layout} {rows}/{width} element {i}: {a} {e}"
                );
                changed += usize::from(stale[i].is_nan() && a != 0.0 && !a.is_nan());
            }
            assert!(changed > rows, "{layout} {rows}/{width}");
            // Only the unused row outside the window keeps its old value.
            assert_eq!(actual.iter().filter(|a| a.is_nan()).count(), rows);
        }
        // Without the window, the rows keep a value that no sum produces where nothing is written.
        let untouched = vec![f32::from_bits(0x7fc0_0001); stale.len()];
        for (sampled, in_window) in [(false, false), (true, false), (true, true)] {
            let start = if in_window { &stale } else { &untouched };
            let rows_first = DeviceBuffer::from_host(&stream, start)?;
            let config = partial_ft_gather_row_config(PIECES, THREATS, rows, width)?;
            // SAFETY: the indices and the grid match the packed shape.
            unsafe {
                match (sampled, in_window) {
                    (false, _) => cuda_launch! {
                        kernel: partial_ft_gather_fp16_pairs_active_interleaved,
                        stream: stream, module: module, config: config,
                        args: [slice(gradients[0]), slice(index[0].0), slice(index[0].1),
                               slice(gradients[1]), slice(index[1].0), slice(index[1].1),
                               slice(rows_first), slice(shape), 0.013_f32, slice(active)]
                    },
                    (true, false) => cuda_launch! {
                        kernel: ft_sampled_gather_interleaved,
                        stream: stream, module: module, config: config,
                        args: [slice(gradients[0]), slice(index[0].0), slice(index[0].1),
                               slice(gradients[1]), slice(index[1].0), slice(index[1].1),
                               slice(rows_first), slice(shape), 0.013_f32, slice(active),
                               slice(factors)]
                    },
                    (true, true) => cuda_launch! {
                        kernel: ft_sampled_gather_interleaved_window,
                        stream: stream, module: module, config: config,
                        args: [slice(gradients[0]), slice(index[0].0), slice(index[0].1),
                               slice(gradients[1]), slice(index[1].0), slice(index[1].1),
                               slice(rows_first), slice(shape), 0.013_f32, slice(active),
                               slice(factors), slice(window)]
                    },
                }
            }?;
            let bits = |b: &DeviceBuffer<f32>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                Ok(b.to_host_vec(&stream)?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect())
            };
            let expected = bits(&rows_first)?;
            for (threads, block_rows) in [(64, 1), (128, 1), (128, 2), (96, 3), (512, 4), (512, 8)]
            {
                let block = GatherBlock {
                    threads,
                    rows: block_rows,
                };
                let slabs = DeviceBuffer::from_host(&stream, start)?;
                for (first, count, width) in [(0, PIECES, rows), (PIECES, THREATS, width)] {
                    // SAFETY: each launch covers one section of the packed shape.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_gather_interleaved_tile, stream: stream, module: module,
                            config: interleaved_fp16_grid(first, count, rows, width, block, sampled),
                            args: [slice(gradients[0]), slice(index[0].0), slice(index[0].1),
                                   slice(gradients[1]), slice(index[1].0), slice(index[1].1),
                                   slice(slabs), slice(active), slice(factors), slice(window),
                                   first as u32, count as u32, rows as u32, width as u32, 0.013_f32,
                                   u32::from(sampled), u32::from(in_window)]
                        }
                    }?;
                }
                assert!(
                    bits(&slabs)? == expected,
                    "{block:?} {rows}/{width} sampled={sampled} window={in_window}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn partial_threat_expand_indices_and_forward_piece_limits() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let batch = 3_u32;
    let stride = 40_u32;
    let rows = 16_u32;
    let width = 8_u32;
    let base = 2_u32;
    let stm: Vec<i32> = (0..35).map(|i| if i == 34 { 1 } else { 3 }).collect();
    let nstm: Vec<i32> = (0..35).map(|i| if i == 17 { 0 } else { 2 }).collect();
    let pack = |head: &[i32; 3], active: &[i32], tail: &[i32]| {
        DeviceBuffer::from_host(
            &stream,
            &head
                .iter()
                .chain(active)
                .chain(tail)
                .copied()
                .collect::<Vec<_>>(),
        )
    };
    let packed_stm = pack(&[0, 35, 35], &stm, &[0, -1, 2])?;
    let packed_nstm = pack(&[0, 35, 35], &nstm, &[2, 1, 3])?;
    let mut dense_stm = DeviceBuffer::from_host(&stream, &[i32::MIN; 120])?;
    let mut dense_nstm = DeviceBuffer::from_host(&stream, &[i32::MIN; 120])?;
    let mut counts_and_limits = [i32::MIN; 9];
    counts_and_limits[..3].copy_from_slice(&[35, 0, 3]);
    let mut nnz = DeviceBuffer::from_host(&stream, &counts_and_limits)?;
    // SAFETY: each warp expands a row and writes its two piece limits after the count plane.
    unsafe {
        cuda_launch! {
            kernel: ft_expand_indices, stream: stream, module: module, config: cfg_1d((batch * 32) as usize),
            args: [slice(packed_stm), slice(packed_nstm), slice_mut(nnz),
                   slice_mut(dense_stm), slice_mut(dense_nstm), batch, stride, base]
        }
    }?;
    assert_eq!(nnz.to_host_vec(&stream)?, [35, 0, 3, 35, 0, 1, 18, 0, 2]);
    let dense_stm_host = dense_stm.to_host_vec(&stream)?;
    let dense_nstm_host = dense_nstm.to_host_vec(&stream)?;
    assert_eq!(&dense_stm_host[..35], stm);
    assert_eq!(&dense_nstm_host[..35], nstm);
    assert_eq!(&dense_stm_host[80..83], &[0, -1, 2]);
    assert_eq!(&dense_nstm_host[80..83], &[2, 1, 3]);
    for dense in [&dense_stm_host, &dense_nstm_host] {
        assert_eq!(&dense[35..80], &[i32::MIN; 45]);
        assert_eq!(&dense[83..], &[i32::MIN; 37]);
    }

    let mut counts_only = DeviceBuffer::from_host(&stream, &counts_and_limits)?;
    let mut stm_full = DeviceBuffer::from_host(&stream, &[i32::MIN; 120])?;
    let mut nstm_full = DeviceBuffer::from_host(&stream, &[i32::MIN; 120])?;
    // SAFETY: same packed rows, with piece-limit planes disabled.
    unsafe {
        cuda_launch! {
            kernel: ft_expand_indices, stream: stream, module: module, config: cfg_1d((batch * 32) as usize),
            args: [slice(packed_stm), slice(packed_nstm), slice_mut(counts_only),
                   slice_mut(stm_full), slice_mut(nstm_full), batch, stride, 0_u32]
        }
    }?;
    assert_eq!(counts_only.to_host_vec(&stream)?, counts_and_limits);
    assert_eq!(stm_full.to_host_vec(&stream)?, dense_stm_host);
    assert_eq!(nstm_full.to_host_vec(&stream)?, dense_nstm_host);

    let shape = DeviceBuffer::from_host(&stream, &[rows, base, 2, width, stride])?;
    let counts = DeviceBuffer::from_host(&stream, &[35_i32, 0, 3, 0, 0, 0, 0, 0, 0])?;
    let order = DeviceBuffer::from_host(&stream, &[2_i32, 0, 1, 4, 5, 3])?;
    let weights = DeviceBuffer::from_host(
        &stream,
        &(0..base * rows + 2 * width)
            .map(|v| (v as f32 / 3.0 - 5.0) as f16)
            .collect::<Vec<_>>(),
    )?;
    for (perspective, indices) in [&dense_stm, &dense_nstm].into_iter().enumerate() {
        let len = (rows * batch) as usize;
        let expected = DeviceBuffer::from_host(&stream, &vec![f16::INFINITY; len])?;
        let actual = DeviceBuffer::from_host(&stream, &vec![f16::NEG_INFINITY; len])?;
        let batch_order = u64::from(batch) | ((perspective as u64 * u64::from(batch)) << 32);
        let compact_batch_order = batch_order | crate::trainer_layerstack::PARTIAL_FT_PIECE_LIMITS;
        // SAFETY: both buffers hold the count plane, and the compact launch also has two valid limit planes.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_forward_fp16_weights_out, stream: stream, module: module,
                config: cfg_1d((rows * batch / 4) as usize),
                args: [slice(weights), slice(indices), slice(counts), slice(expected),
                       slice(shape), batch_order, slice(order)]
            }?;
            cuda_launch! {
                kernel: partial_ft_forward_fp16_weights_out, stream: stream, module: module,
                config: cfg_1d((rows * batch / 4) as usize),
                args: [slice(weights), slice(indices), slice(nnz), slice(actual),
                       slice(shape), compact_batch_order, slice(order)]
            }?;
        }
        let bits = |out: &DeviceBuffer<f16>| {
            out.to_host_vec(&stream)
                .map(|values| values.into_iter().map(f16::to_bits).collect::<Vec<_>>())
        };
        let actual = bits(&actual)?;
        assert_eq!(actual, bits(&expected)?);
        assert_eq!(&actual[rows as usize..2 * rows as usize], &[0; 16]);
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn partial_ft_forward_wide_matches_narrow_bitwise() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::PARTIAL_FT_PIECE_LIMITS;

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let batch = 3_usize;
    let indices = DeviceBuffer::from_host(
        &stream,
        &[
            [0_i32, 2, -1, 5, 1, 4, -1],
            [-1; 7],
            [4, 1, 3, -1, -1, -1, -1],
        ]
        .concat(),
    )?;
    let counts = DeviceBuffer::from_host(&stream, &[6_i32, 0, 3, 5, 0, 2, 5, 0, 2])?;
    let order = DeviceBuffer::from_host(&stream, &[2_i32, 0, 1, 4, 5, 3])?;
    let (rows, width) = (1536_usize, 512_usize);
    let shape = DeviceBuffer::from_host(&stream, &[rows as u32, 2, 3, width as u32, 7])?;
    let mut weights: Vec<f16> = (0..2 * rows + 3 * width)
        .map(|i| (((i * 7 % 251) as f32 - 125.0) / 113.0) as f16)
        .collect();
    // Cancellation makes the first output column sensitive to FP32 addition order.
    weights[0] = 32768.0_f16;
    weights[rows] = -32768.0_f16;
    weights[2 * rows] = f16::from_bits(1);
    weights[2 * rows + 2 * width] = f16::from_bits(1);
    let weights = DeviceBuffer::from_host(&stream, &weights)?;
    for batch_order in [
        batch as u64 | (u64::from(u32::MAX) << 32),
        batch as u64 | PARTIAL_FT_PIECE_LIMITS,
        batch as u64 | ((batch as u64) << 32) | PARTIAL_FT_PIECE_LIMITS,
    ] {
        let len = batch * rows;
        let expected = DeviceBuffer::from_host(&stream, &vec![f16::INFINITY; len])?;
        let actual = DeviceBuffer::from_host(&stream, &vec![f16::NEG_INFINITY; len])?;
        // SAFETY: both output buffers cover every position and wide accesses stay within each half.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_forward_fp16_weights_out, stream: stream, module: module,
                config: cfg_1d(len / 4),
                args: [slice(weights), slice(indices), slice(counts), slice(expected),
                       slice(shape), batch_order, slice(order)]
            }?;
            cuda_launch! {
                kernel: partial_ft_forward_fp16_weights_out_wide, stream: stream, module: module,
                config: cfg_1d(len / 8),
                args: [slice(weights), slice(indices), slice(counts), slice(actual),
                       slice(shape), batch_order, slice(order)]
            }?;
        }
        let bits = |out: &DeviceBuffer<f16>| {
            out.to_host_vec(&stream)
                .map(|values| values.into_iter().map(f16::to_bits).collect::<Vec<_>>())
        };
        let actual = bits(&actual)?;
        assert!(
            actual == bits(&expected)?,
            "forward bits differ for FT {rows}, Threat {width}, batch_order {batch_order:#x}"
        );
        assert_eq!(actual[0], 1);
        assert!(actual[rows..2 * rows].iter().all(|&bits| bits == 0));
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn partial_ft_optimizer_fold_bitwise() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    for factorized in [false, true] {
        check_partial_ft_optimizer_fold(
            &stream,
            &module,
            (132, 72),
            factorized,
            |x| x as f16,
            f16::to_bits,
            crate::trainer_layerstack::FT_FUSED_HALF_STATE,
        )?;
        check_partial_ft_optimizer_fold(
            &stream,
            &module,
            (132, 72),
            factorized,
            |x| x,
            f32::to_bits,
            0,
        )?;
    }
    Ok(())
}

#[cfg(feature = "native")]
fn check_partial_ft_optimizer_fold<T, Bits>(
    stream: &gpu_runtime::CudaStream,
    module: &gpu_runtime::CudaModule,
    (rows, width): (usize, usize),
    factorized: bool,
    moment: impl Fn(f32) -> T,
    moment_bits: impl Fn(T) -> Bits,
    state_flag: u32,
) -> Result<(), Box<dyn std::error::Error>>
where
    T: cuda_native_runtime::DeviceElement + Default,
    Bits: std::fmt::Debug + PartialEq,
{
    use crate::trainer_layerstack::{
        FT_FUSED_ACCUMULATE_NORMS, FT_FUSED_ACTIVE_ROWS, FT_FUSED_KEEP_SLOW, FT_FUSED_LOOKAHEAD,
        FT_FUSED_NORM_LOSS, FT_FUSED_OUT_COMB_F16, FT_FUSED_OUT_PACKED, OptimizerRows,
        ft_fused_launch_config, partial_ft_virtual_rows,
    };
    use gpu_runtime::LaunchConfig;

    let base = 17;
    let threats = 19;
    let pieces = 7;
    let pairs = [0, 3, 3, 11, threats as u32];
    let base_n = base * rows;
    let real_n = base_n + threats * width;
    let piece_end = real_n + usize::from(factorized) * pieces * rows;
    let train_n = piece_end + usize::from(factorized) * (pairs.len() - 1) * width;
    let shape = DeviceBuffer::from_host(
        stream,
        &[
            rows as u32,
            base as u32,
            threats as u32,
            width as u32,
            4,
            pieces as u32,
            u32::from(factorized),
            1,
            if factorized {
                pairs.len() as u32 - 1
            } else {
                0
            },
        ],
    )?;
    let pair_starts = DeviceBuffer::from_host(stream, &pairs)?;
    let virtual_rows = DeviceBuffer::from_host(
        stream,
        &partial_ft_virtual_rows(base, |row| row % pieces, &pairs),
    )?;
    let initial = |period, scale| {
        (0..train_n)
            .map(|i| (1 + i % period) as f32 * scale)
            .collect::<Vec<_>>()
    };
    // Similar magnitudes make the FP64 sums exact regardless of atomic arrival order.
    let signed_weights = |period, offset: f32| {
        initial(period, 1.0 / 512.0)
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                let magnitude = offset + value;
                if i.is_multiple_of(2) {
                    magnitude
                } else {
                    -magnitude
                }
            })
            .collect::<Vec<f32>>()
    };
    let weights = signed_weights(113, 0.125);
    let slow_weights = signed_weights(73, 0.0625);
    let momentum = initial(37, -1.0 / 1024.0)
        .into_iter()
        .map(&moment)
        .collect::<Vec<_>>();
    let velocity = initial(27, 1.0 / 128.0)
        .into_iter()
        .map(moment)
        .collect::<Vec<_>>();
    struct State<T: cuda_native_runtime::DeviceElement> {
        w: DeviceBuffer<f32>,
        m: DeviceBuffer<T>,
        v: DeviceBuffer<T>,
        slow: DeviceBuffer<f32>,
        grad: DeviceBuffer<f32>,
        comb: DeviceBuffer<f16>,
        norms: DeviceBuffer<f32>,
        sums: DeviceBuffer<f64>,
    }
    let new_state = || {
        Ok::<_, gpu_runtime::Error>(State {
            w: DeviceBuffer::from_host(stream, &weights)?,
            m: DeviceBuffer::from_host(stream, &momentum)?,
            v: DeviceBuffer::from_host(stream, &velocity)?,
            slow: DeviceBuffer::from_host(stream, &slow_weights)?,
            grad: DeviceBuffer::zeroed(stream, train_n)?,
            comb: DeviceBuffer::from_host(stream, &vec![f16::NAN; real_n])?,
            norms: DeviceBuffer::from_host(stream, &vec![0.75_f32; rows])?,
            sums: DeviceBuffer::zeroed(stream, rows)?,
        })
    };
    let (mut separate, mut fused) = (new_state()?, new_state()?);
    // The fused state writes one buffer on a lookahead step and reads the slow weights from it.
    let mut slow_in_master = false;
    for step in 0..8 {
        let lookahead = matches!(step, 2 | 5 | 6);
        let active = (0..base + threats)
            .map(|row| u32::from((row + step) % 3 != 0))
            .collect::<Vec<_>>();
        let active_rows = DeviceBuffer::from_host(stream, &active)?;
        let gradient = initial(41 + step, -1.0 / 2048.0);
        for (fold_fused, state) in [(false, &mut separate), (true, &mut fused)] {
            let State {
                w,
                m,
                v,
                slow,
                grad,
                comb,
                norms,
                sums,
            } = state;
            grad.copy_from_host(stream, &gradient)?;
            sums.copy_from_host(stream, &vec![0.0_f64; rows])?;
            let mut flags = state_flag | FT_FUSED_NORM_LOSS | FT_FUSED_ACCUMULATE_NORMS;
            if lookahead {
                flags |= FT_FUSED_LOOKAHEAD;
                if fold_fused {
                    flags |= FT_FUSED_KEEP_SLOW;
                }
            }
            let shared = fold_fused && slow_in_master;
            // The outdated buffer may only be overwritten.
            if shared {
                slow.copy_from_host(stream, &vec![f32::NAN; train_n])?;
            }
            let slow_input = if shared { &*w } else { &*slow };
            let output = if shared && !lookahead { &*slow } else { &*w };
            for (begin, end, row_width, row_base, partner_base) in [
                (real_n, piece_end, rows, 0, 0),
                (piece_end, train_n, width, 0, 0),
                (0, base_n, rows, 0, real_n),
                (base_n, real_n, width, base as u32, piece_end),
            ] {
                if begin == end {
                    continue;
                }
                let mut launch_flags = flags;
                if begin < real_n {
                    launch_flags |= FT_FUSED_ACTIVE_ROWS;
                    if fold_fused {
                        launch_flags |= FT_FUSED_OUT_PACKED | FT_FUSED_OUT_COMB_F16;
                    }
                }
                // SAFETY: the aligned ranges cover whole packed rows; fold partners are in the
                // virtual ranges already updated on this stream.
                unsafe {
                    cuda_launch! {
                        kernel: ft_fused_optimizer_step, stream: stream, module: module,
                        config: ft_fused_launch_config(end - begin, row_width, OptimizerRows::SHORT)?,
                        args: [slice(*w), slice_mut(*m), slice_mut(*v), slice_mut(*grad),
                               slice(slow_input), slice(output), slice(*norms), slice_mut(*sums), slice(active_rows),
                               row_base, slice_mut(*comb), slice(virtual_rows),
                               slice(virtual_rows), 0_u64, partner_base as u64,
                               row_width as u32, rows as u32, (usize::from(factorized) * pieces) as u32,
                               0_u32, begin as u64,
                               end as u64, 0.012_f32, 0.017_f32, 1.0e-8_f32, 0.003_f32,
                               0.9_f32, i32::from(step > 2), 0.006_f32, 0.9_f32, 0.999_f32,
                               1.0e-8_f32, -f32::MAX, f32::MAX, 8.0_f32, 16.0_f32, 0.5_f32,
                               launch_flags]
                    }
                }?;
            }
            if fold_fused {
                if shared && !lookahead {
                    std::mem::swap(w, slow);
                }
                slow_in_master = lookahead;
            }
            // SAFETY: the fold covers all real rows, and the norm buffers have one slot per column.
            unsafe {
                if !fold_fused {
                    cuda_launch! {
                        kernel: partial_ft_fold_to_fp16, stream: stream, module: module,
                        config: LaunchConfig {
                            grid_dim: ((base + threats) as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        },
                        args: [slice(*w), slice(pair_starts), slice(shape), slice_mut(*comb), 0_u32]
                    }?;
                }
                cuda_launch! {
                    kernel: norm_loss_finalize_f64, stream: stream, module: module, config: cfg_1d(rows),
                    args: [slice(*sums), slice_mut(*norms), rows as u32]
                }?;
            }
        }
        macro_rules! compare {
            ($field:tt, $label:literal, $bits:expr) => {
                for (i, (expected, actual)) in separate.$field.to_host_vec(stream)?.into_iter()
                    .zip(fused.$field.to_host_vec(stream)?).enumerate()
                {
                    assert_eq!(
                        ($bits)(expected), ($bits)(actual),
                        "{}[{i}] at step {step}, FT {rows}, Threat {width}, factorized {factorized}, state flag {state_flag}",
                        $label,
                    );
                }
            };
        }
        compare!(w, "master", f32::to_bits);
        compare!(m, "momentum", &moment_bits);
        compare!(v, "velocity", &moment_bits);
        if !slow_in_master {
            compare!(slow, "slow", f32::to_bits);
        }
        compare!(grad, "gradient", f32::to_bits);
        compare!(comb, "comb", f16::to_bits);
        compare!(norms, "norms", f32::to_bits);
        compare!(sums, "norm sums", f64::to_bits);
    }
    Ok(())
}

/// Train-shaped FT master and the device tables of a spec with Threat square factors.
#[cfg(feature = "native")]
struct ThreatSquareFixture {
    spec: shogi_features::FeatureSetSpec,
    ft_out: usize,
    width: usize,
    master: Vec<f32>,
    shape: Vec<u32>,
    pairs: Vec<u32>,
    partners: Vec<u32>,
    offsets: Vec<u32>,
    members: Vec<u32>,
    square_base: usize,
}

#[cfg(feature = "native")]
impl ThreatSquareFixture {
    fn new(half: bool) -> Self {
        use shogi_features::{FeatureSet, ThreatProfile, threat::ThreatSquareFactors};
        let (ft_out, width) = (16, 8);
        let base = FeatureSet::HalfKaHmMerged.spec();
        #[cfg(feature = "king-features")]
        let spec = base
            .with_threat_profile(ThreatProfile::Full)
            .with_pinned_pieces();
        #[cfg(not(feature = "king-features"))]
        let spec = base.with_threat_profile(ThreatProfile::StepAttacker);
        let spec = spec
            .with_threat_width(width)
            .with_ft_factorize()
            .with_threat_square_factorize();
        let master: Vec<f32> = (0..spec.train_ft_weight_len(ft_out))
            .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
            .collect();
        let pairs: Vec<u32> = spec
            .threat_factorize_pair_starts()
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let factors = ThreatSquareFactors::for_spec(spec).unwrap();
        let (offsets, members) = factors.members();
        let mut partners: Vec<u32> = factors.partners.iter().flatten().copied().collect();
        partners.resize(spec.threat_dims() * 3, u32::MAX);
        let piece_virtual = spec.ft_factorize_virtual_rows() - spec.threat_factorize_pair_count();
        let square_base = spec.ft_weight_len(ft_out)
            + piece_virtual * ft_out
            + spec.threat_factorize_pair_count() * width;
        assert_eq!(
            square_base + spec.threat_square_factor_rows() * width,
            master.len()
        );
        let shape = vec![
            ft_out as u32,
            spec.base_ft_in() as u32,
            spec.threat_dims() as u32,
            width as u32,
            spec.max_active() as u32,
            spec.piece_inputs() as u32,
            1,
            half as u32,
            spec.threat_factorize_pair_count() as u32,
        ];
        Self {
            spec,
            ft_out,
            width,
            master,
            shape,
            pairs,
            partners,
            offsets,
            members,
            square_base,
        }
    }
}

#[cfg(feature = "native")]
#[test]
fn threat_square_norm_loss_matches_cpu() -> Result<(), Box<dyn std::error::Error>> {
    let f = ThreatSquareFixture::new(false);
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let weights = DeviceBuffer::from_host(&stream, &f.master)?;
    let shape = DeviceBuffer::from_host(&stream, &f.shape)?;
    let sums = DeviceBuffer::<f64>::zeroed(&stream, f.ft_out * 256)?;
    let norms = DeviceBuffer::<f32>::zeroed(&stream, f.ft_out)?;
    let ft_out = f.ft_out;
    let real_piece_end = f.spec.base_ft_in() * ft_out;
    let real_end = f.spec.ft_weight_len(ft_out);
    let virtual_piece_end = f.square_base - f.spec.threat_factorize_pair_count() * f.width;
    let column = |index: usize| match index {
        i if i < real_piece_end => i % ft_out,
        i if i < real_end => {
            let packed = (i - real_piece_end) % f.width;
            packed + usize::from(packed >= f.width / 2) * (ft_out - f.width) / 2
        }
        i if i < virtual_piece_end => (i - real_end) % ft_out,
        i => {
            let packed = (i - virtual_piece_end) % f.width;
            packed + usize::from(packed >= f.width / 2) * (ft_out - f.width) / 2
        }
    };
    let mut expected_sums = vec![0.0_f64; ft_out];
    for (index, &weight) in f.master.iter().enumerate() {
        expected_sums[column(index)] += f64::from(weight).powi(2);
    }
    let expected_norms: Vec<f32> = expected_sums.iter().map(|sum| sum.sqrt() as f32).collect();
    let factor = 0.1_f32;
    let lr = 0.01_f32;
    // SAFETY: the buffers follow the packed shape, with 256 partial sums per FT column.
    unsafe {
        cuda_launch! {
            kernel: partial_ft_norm, stream: stream, module: module, config: cfg_1d(ft_out * 256),
            args: [slice(weights), slice(shape), slice(sums)]
        }?;
        cuda_launch! {
            kernel: partial_ft_norm_finalize, stream: stream, module: module, config: cfg_1d(ft_out),
            args: [slice(sums), slice(norms), ft_out as u32]
        }?;
        cuda_launch! {
            kernel: partial_ft_norm_apply, stream: stream, module: module, config: cfg_1d(f.master.len()),
            args: [slice(weights), slice(shape), slice(norms), factor, lr]
        }?;
    }
    for (col, actual) in norms.to_host_vec(&stream)?.into_iter().enumerate() {
        let expected = expected_norms[col];
        assert!(
            (actual - expected).abs() <= expected * 1.0e-6,
            "column {col}: {actual} vs {expected}"
        );
    }
    for (index, actual) in weights.to_host_vec(&stream)?.into_iter().enumerate() {
        let norm = expected_norms[column(index)];
        let expected = f.master[index] * (1.0 - lr * 2.0 * factor * (1.0 - 1.0 / (norm + 1.0e-8)));
        assert!(
            (actual - expected).abs() < 1.0e-6,
            "weight {index}: {actual} vs {expected}"
        );
    }
    Ok(())
}

/// The square-factor fold kernels write exactly the export coalesce, so the exported
/// network evaluates like the training forward pass.
#[cfg(feature = "native")]
#[test]
fn threat_square_fold_matches_export_coalesce_bitwise() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let f = ThreatSquareFixture::new(false);
    let export =
        nnue_format::layerstack_weights::coalesce_ft_factorized(&f.spec, f.ft_out, &f.master);
    let real_n = f.spec.ft_weight_len(f.ft_out);
    assert_eq!(export.len(), real_n);
    let w = DeviceBuffer::from_host(&stream, &f.master)?;
    let pairs = DeviceBuffer::from_host(&stream, &f.pairs)?;
    let shape = DeviceBuffer::from_host(&stream, &f.shape)?;
    let partners = DeviceBuffer::from_host(&stream, &f.partners)?;
    let comb = DeviceBuffer::<f32>::zeroed(&stream, real_n)?;
    // SAFETY: the comb covers the real packed rows and every partner lies in the master.
    unsafe {
        cuda_launch! {
            kernel: partial_ft_fold_squares, stream: stream, module: module, config: cfg_1d(real_n),
            args: [slice(w), slice(pairs), slice(shape), slice(comb), slice(partners),
                   f.square_base as u64, 0_u32]
        }
    }?;
    let got = comb.to_host_vec(&stream)?;
    assert!(
        got.iter()
            .zip(&export)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );

    let half = DeviceBuffer::<f16>::zeroed(&stream, real_n)?;
    let config = gpu_runtime::LaunchConfig {
        grid_dim: (f.spec.ft_in() as u32, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: one block per real row writes that row of the FP16 cache.
    unsafe {
        cuda_launch! {
            kernel: partial_ft_fold_squares_to_fp16, stream: stream, module: module, config: config,
            args: [slice(w), slice(pairs), slice(shape), slice(half), slice(partners),
                   f.square_base as u64, 0_u32]
        }
    }?;
    let got = half.to_host_vec(&stream)?;
    assert!(
        got.iter()
            .zip(&export)
            .all(|(a, b)| a.to_bits() == (*b as f16).to_bits())
    );
    // The virtual rows change the comb only where they are nonzero.
    assert_ne!(export, f.master[..real_n]);
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn threat_square_reduce_sums_member_gradients() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let f = ThreatSquareFixture::new(false);
    let base = f.spec.base_ft_in();
    let base_n = base * f.ft_out;
    let n = f.spec.threat_square_factor_rows() * f.width;
    let active: Vec<u32> = (0..f.spec.ft_in()).map(|i| u32::from(i % 3 != 1)).collect();
    let shape = DeviceBuffer::from_host(&stream, &f.shape)?;
    let offsets = DeviceBuffer::from_host(&stream, &f.offsets)?;
    let members = DeviceBuffer::from_host(&stream, &f.members)?;
    let mask = DeviceBuffer::from_host(&stream, &active)?;
    for (masked, scheduled) in [(false, false), (true, false), (true, true)] {
        let grad = DeviceBuffer::from_host(&stream, &f.master)?;
        if scheduled {
            let table = shogi_features::threat::square_reduction_tasks(&f.offsets, &f.members);
            let tasks = DeviceBuffer::from_host(&stream, table.as_flattened())?;
            assert_eq!((f.width | f.ft_out | f.square_base) % 4, 0);
            // SAFETY: the table names every group once and each vector fits in its row.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares_scheduled, stream: stream, module: module,
                    config: cfg_1d(n / 4),
                    args: [slice_mut(grad), slice(shape), slice(tasks), slice(members),
                           f.square_base as u64, n as u64, slice(mask)]
                }
            }?;
            stream.synchronize()?;
        } else if masked {
            // SAFETY: threads write disjoint square cells and read real Threat cells.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares_active, stream: stream, module: module,
                    config: cfg_1d(n),
                    args: [slice_mut(grad), slice(shape), slice(offsets), slice(members),
                           f.square_base as u64, n as u64, slice(mask)]
                }
            }?;
        } else {
            // SAFETY: as above without the mask.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares, stream: stream, module: module,
                    config: cfg_1d(n),
                    args: [slice_mut(grad), slice(shape), slice(offsets), slice(members),
                           f.square_base as u64, n as u64]
                }
            }?;
        }
        let got = grad.to_host_vec(&stream)?;
        assert_eq!(got[..f.square_base], f.master[..f.square_base]);
        for k in 0..n {
            let (group, column) = (k / f.width, k % f.width);
            let mut sum = 0.0_f32;
            for &row in &f.members[f.offsets[group] as usize..f.offsets[group + 1] as usize] {
                let row = row as usize;
                if !masked || active[base + row] != 0 {
                    sum += f.master[base_n + row * f.width + column];
                }
            }
            assert_eq!(got[f.square_base + k].to_bits(), sum.to_bits(), "cell {k}");
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn four_column_factor_reductions_match_scalar_bits() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let f = ThreatSquareFixture::new(false);
    let real_n = f.spec.ft_weight_len(f.ft_out);
    let pair_cells = f.spec.threat_factorize_pair_count() * f.width;
    let square_n = f.spec.threat_square_factor_rows() * f.width;
    let pair_base = f.square_base - pair_cells;
    let mut master = f.master.clone();
    master[real_n..].fill(f32::NAN);
    let (merged_offsets, merged_members) =
        shogi_features::threat::prepend_pair_groups(&f.pairs, &f.offsets, &f.members);
    let tasks = shogi_features::threat::square_reduction_tasks(&merged_offsets, &merged_members);
    let square_tasks = shogi_features::threat::square_reduction_tasks(&f.offsets, &f.members);
    let shape = DeviceBuffer::from_host(&stream, &f.shape)?;
    let pairs = DeviceBuffer::from_host(&stream, &f.pairs)?;
    let offsets = DeviceBuffer::from_host(&stream, &f.offsets)?;
    let members = DeviceBuffer::from_host(&stream, &f.members)?;
    let merged_members = DeviceBuffer::from_host(&stream, &merged_members)?;
    let tasks = DeviceBuffer::from_host(&stream, tasks.as_flattened())?;
    let square_tasks = DeviceBuffer::from_host(&stream, square_tasks.as_flattened())?;
    for period in [1, 3, 50] {
        let active: Vec<u32> = (0..f.spec.ft_in())
            .map(|i| u32::from(i % period == 0))
            .collect();
        let mask = DeviceBuffer::from_host(&stream, &active)?;
        let expected = DeviceBuffer::from_host(&stream, &master)?;
        // SAFETY: threads write disjoint virtual cells and read only real cells.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_reduce_active, stream: stream, module: module,
                config: cfg_1d(f.square_base - real_n),
                args: [slice_mut(expected), slice(pairs), slice(shape), slice(mask)]
            }?;
            cuda_launch! {
                kernel: partial_ft_reduce_squares_active, stream: stream, module: module,
                config: cfg_1d(square_n),
                args: [slice_mut(expected), slice(shape), slice(offsets), slice(members),
                       f.square_base as u64, square_n as u64, slice(mask)]
            }?;
        }
        let expected = expected.to_host_vec(&stream)?;
        for merged in [false, true] {
            let grad = DeviceBuffer::from_host(&stream, &master)?;
            let first_n = if merged { pair_base } else { f.square_base } - real_n;
            let (start, n, tasks, members) = if merged {
                (pair_base, pair_cells + square_n, &tasks, &merged_members)
            } else {
                (f.square_base, square_n, &square_tasks, &members)
            };
            // SAFETY: as above; every vector stays inside one row.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_active_columns4, stream: stream, module: module,
                    config: cfg_1d(first_n / 4),
                    args: [slice_mut(grad), slice(pairs), slice(shape), slice(mask),
                           first_n as u64]
                }?;
                cuda_launch! {
                    kernel: partial_ft_reduce_squares_scheduled, stream: stream, module: module,
                    config: cfg_1d(n / 4),
                    args: [slice_mut(grad), slice(shape), slice(tasks), slice(members),
                           start as u64, n as u64, slice(mask)]
                }?;
            }
            for (k, (got, want)) in grad.to_host_vec(&stream)?.iter().zip(&expected).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "merged {merged}, period {period}, cell {k}"
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn threat_square_clamp_bounds_the_folded_threat_weights() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let f = ThreatSquareFixture::new(false);
    let piece_elements = f.spec.base_ft_in() * f.ft_out;
    let real_end = f.spec.ft_weight_len(f.ft_out);
    let virtual_base = f.square_base - f.spec.threat_factorize_pair_count() * f.width;
    let bound = 0.75_f32;
    let w = DeviceBuffer::from_host(&stream, &f.master)?;
    let slow = DeviceBuffer::from_host(&stream, &f.master)?;
    let counts = DeviceBuffer::<u64>::zeroed(&stream, 2)?;
    let pairs = DeviceBuffer::from_host(&stream, &f.pairs)?;
    let partners = DeviceBuffer::from_host(&stream, &f.partners)?;
    let threat_elements = real_end - piece_elements;
    // SAFETY: only the real Threat block is written; partners index the virtual Threat rows.
    unsafe {
        cuda_launch! {
            kernel: clamp_threat_ft_weights_squares, stream: stream, module: module,
            config: cfg_1d(threat_elements),
            args: [slice_mut(w), slice_mut(slow), slice_mut(counts), slice(pairs),
                   slice(partners), piece_elements as u64, real_end as u64,
                   virtual_base as u64, f.square_base as u64, f.width as u32, 1_u32, bound]
        }
    }?;
    let counts = counts.to_host_vec(&stream)?;
    assert_eq!(counts[1], 0);
    for clamped in [w.to_host_vec(&stream)?, slow.to_host_vec(&stream)?] {
        assert_eq!(clamped[..piece_elements], f.master[..piece_elements]);
        assert_eq!(clamped[real_end..], f.master[real_end..]);
        let before =
            nnue_format::layerstack_weights::coalesce_ft_factorized(&f.spec, f.ft_out, &f.master);
        let after =
            nnue_format::layerstack_weights::coalesce_ft_factorized(&f.spec, f.ft_out, &clamped);
        let mut moved = 0;
        for i in piece_elements..real_end {
            assert!(after[i].abs() <= bound, "element {i}: {}", after[i]);
            if before[i].abs() <= bound {
                assert_eq!(clamped[i], f.master[i]);
            } else {
                moved += 1;
            }
        }
        assert_eq!(moved as u64, counts[0]);
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn partial_ft_column_tile_matches_wide_bitwise() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::{PARTIAL_FT_PIECE_LIMITS, PartialForward, PartialFp16Forward};

    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let (batch, stride, base) = (35_usize, 80_usize, 1500_usize);
    let order = DeviceBuffer::from_host(
        &stream,
        &(0..2 * batch)
            .map(|i| {
                if i < batch {
                    batch - 1 - i
                } else {
                    batch + (i + 9) % batch
                }
            })
            .map(|i| i as i32)
            .collect::<Vec<_>>(),
    )?;
    let mut counts = vec![0_i32; batch * 3];
    let mut inputs = [vec![-1_i32; batch * stride], vec![-1_i32; batch * stride]];
    for b in 1..batch {
        for (side, input) in inputs.iter_mut().enumerate() {
            let row = &mut input[b * stride..(b + 1) * stride];
            if b >= 19 {
                for (n, f) in row[..40].iter_mut().enumerate() {
                    *f = (b * 40 + n + side) as i32;
                }
                counts[b] = 40;
                counts[(side + 1) * batch + b] = 40;
            } else {
                let t = base as i32;
                row[..9].copy_from_slice(&[0, t, 1, t, -1, t + 4, i32::MAX, 2, 2]);
                let end = 9 + side;
                if side == 1 {
                    row[9] = 3;
                }
                counts[(side + 1) * batch + b] = end as i32;
                counts[b] = if b == 1 { 10 } else { stride as i32 };
                for (n, f) in row[10..counts[b] as usize].iter_mut().enumerate() {
                    *f = t + 1 + ((n + b) % 3) as i32;
                }
            }
        }
    }
    let counts = DeviceBuffer::from_host(&stream, &counts)?;
    for (rows, width) in [(1536_usize, 512_usize), (1536, 130)] {
        let shape = DeviceBuffer::from_host(
            &stream,
            &[rows as u32, base as u32, 4, width as u32, stride as u32],
        )?;
        let mut weights: Vec<f16> = (0..base * rows + 4 * width)
            .map(|i| (((i * 7 % 251) as f32 - 125.0) / 113.0) as f16)
            .collect();
        // Moving the first Threat past the cancelling pair changes the low bit.
        weights[0] = 32768.0_f16;
        weights[rows] = -32768.0_f16;
        weights[2 * rows] = 0.0_f16;
        weights[base * rows] = f16::from_bits(1);
        let weights = DeviceBuffer::from_host(&stream, &weights)?;
        let mode = PartialForward::ColumnTile.for_shape(rows, width);
        let aligned = rows % 16 == 0 && width % 16 == 0;
        assert_eq!(mode == PartialForward::ColumnTile, aligned);
        for (side, input) in inputs.iter().enumerate() {
            let indices = DeviceBuffer::from_host(&stream, input)?;
            for flags in [0, PARTIAL_FT_PIECE_LIMITS] {
                let batch_order = batch as u64 | (((side * batch) as u64) << 32) | flags;
                let expected =
                    DeviceBuffer::from_host(&stream, &vec![f16::INFINITY; batch * rows])?;
                let output =
                    DeviceBuffer::from_host(&stream, &vec![f16::NEG_INFINITY; batch * rows])?;
                // SAFETY: both permutations cover the batch and all feature and limit planes match the shape.
                unsafe {
                    if aligned {
                        cuda_launch! {
                            kernel: partial_ft_forward_fp16_weights_out_wide, stream: stream, module: module,
                            config: cfg_1d(batch * rows / 8),
                            args: [slice(weights), slice(indices), slice(counts), slice(expected),
                                   slice(shape), batch_order, slice(order)]
                        }?;
                    } else {
                        cuda_launch! {
                            kernel: partial_ft_forward_fp16_weights_out, stream: stream, module: module,
                            config: cfg_1d(batch * rows),
                            args: [slice(weights), slice(indices), slice(counts), slice(expected),
                                   slice(shape), batch_order, slice(order)]
                        }?;
                    }
                    PartialFp16Forward {
                        stream: &stream,
                        module: &module,
                        weights: &weights,
                        indices: &indices,
                        counts: &counts,
                        output: &output,
                        shape: &shape,
                        order: &order,
                        batch_order,
                        rows,
                    }
                    .launch(mode, width)?;
                }
                let expected = expected.to_host_vec(&stream)?;
                let actual = output.to_host_vec(&stream)?;
                if side == 0 {
                    assert_eq!(expected[rows].to_bits(), 1);
                }
                for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        e.to_bits(),
                        "{mode:?} FT {rows} side {side} flags {flags} index {i}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_i8_column_tile_matches_f64() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::{PARTIAL_FT_PIECE_LIMITS, PartialForward, PartialFp16Forward};
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let rows = 1536;
    let width = 512;
    let pattern = [127_i8, -127, 126, -126, 1, -1, 0, 53];
    let bytes: Vec<_> = (0..rows + width)
        .map(|i| {
            let v = pattern[i % 8];
            if i >= rows && i % 8 >= 2 { -v } else { v }
        })
        .collect();
    let words: Vec<_> = bytes
        .chunks_exact(2)
        .map(|x| f16::from_bits(u16::from_le_bytes([x[0] as u8, x[1] as u8])))
        .collect();
    let weights = DeviceBuffer::from_host(&stream, &words)?;
    let mut idx = vec![1_i32; 3 * 257];
    idx[..40].fill(0);
    idx[232..257].fill(-1);
    idx[257..514].fill(0);
    let indices = DeviceBuffer::from_host(&stream, &idx)?;
    let counts = DeviceBuffer::from_host(&stream, &[257_i32, 257, 0, 40, 257, 0, 40, 257, 0])?;
    let shape = DeviceBuffer::from_host(&stream, &[rows as u32, 1, 1, width as u32, 257])?;
    let order = DeviceBuffer::from_host(&stream, &[2_i32, 0, 1, 4, 5, 3])?;
    for base in [0_u64, 3] {
        let output = DeviceBuffer::from_host(&stream, &vec![f16::NAN; 3 * rows])?;
        // SAFETY: three complete 257-slot rows and permutations for both perspectives.
        unsafe {
            PartialFp16Forward {
                stream: &stream,
                module: &module,
                weights: &weights,
                indices: &indices,
                counts: &counts,
                output: &output,
                shape: &shape,
                order: &order,
                batch_order: 3 | PARTIAL_FT_PIECE_LIMITS | (base << 32),
                rows,
            }
            .launch(PartialForward::ColumnTileI8, width)?;
        }
        for (i, actual) in output.to_host_vec(&stream)?.into_iter().enumerate() {
            let c = i % rows;
            let half_col = c % (rows / 2);
            let threat = if half_col < width / 2 {
                f64::from(bytes[rows + (c / (rows / 2)) * (width / 2) + half_col])
            } else {
                0.0
            };
            let piece = f64::from(bytes[c]);
            let sum = match i / rows {
                0 => 40.0 * piece + 192.0 * threat,
                1 => 257.0 * piece,
                _ => 0.0,
            };
            assert_eq!(
                actual.to_bits(),
                ((sum / 255.0) as f16).to_bits(),
                "element {i}"
            );
        }
    }
    Ok(())
}

/// 二分探索を木にまとめた起動が、host で 1 段ずつ進めた二分探索と同じ尺度・同じ抽選になること。
/// host の和は kernel と同じ順 (512 本の部分和、warp ごとの木、warp 間の木) で足す。
#[cfg(feature = "native")]
#[test]
fn ft_sampling_search_matches_serial_bisection() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::sampling::{SEARCH_PASSES, SEARCH_STATE_LEN, search_config};
    fn tree(mut x: [f32; 32]) -> f32 {
        for d in [16, 8, 4, 2, 1] {
            for l in 0..d {
                x[l] += x[l + d];
            }
        }
        x[0]
    }
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    for (n, ratio, spread) in [(777_usize, 0.35_f32, 8.0_f32), (16384, 0.75, 20.0)] {
        let norms: Vec<f32> = (0..n)
            .map(|i| {
                let u = (i.wrapping_mul(2_654_435_761) % 65_521) as f32 / 65_521.0;
                if i % 97 == 5 {
                    0.0
                } else {
                    (spread * (u - 0.5)).exp() * 1e-3
                }
            })
            .collect();
        let expected_scale = {
            let (mut lo, mut hi) = (0_u32, 0x7f7f_ffff_u32);
            for _ in 0..28 {
                let mid = lo + (hi - lo) / 2;
                let scale = f32::from_bits(mid);
                let mut warps = [0.0_f32; 32];
                for (w, warp) in warps.iter_mut().take(16).enumerate() {
                    *warp = tree(std::array::from_fn(|l| {
                        norms
                            .iter()
                            .skip(w * 32 + l)
                            .step_by(512)
                            .fold(0.0, |sum, &x| sum + (x * scale).clamp(0.05, 1.0))
                    }));
                }
                if tree(warps) < ratio * n as f32 {
                    lo = mid
                } else {
                    hi = mid
                }
            }
            f32::from_bits(hi)
        };
        let factors = DeviceBuffer::from_host(&stream, &norms)?;
        let counts = DeviceBuffer::from_host(&stream, &vec![3_i32; n])?;
        let selected = DeviceBuffer::<i32>::zeroed(&stream, n)?;
        let search = DeviceBuffer::<u32>::zeroed(&stream, SEARCH_STATE_LEN)?;
        // SAFETY: the norm, count and selection buffers cover `n` positions and the state every pass.
        unsafe {
            for pass in 0..SEARCH_PASSES {
                cuda_launch! {kernel:ft_sampling_search,stream:stream,module:module,config:search_config(),
                args:[slice(factors),slice(search),n as u32,ratio,pass]}?;
            }
            cuda_launch! {kernel:ft_sampling_draw,stream:stream,module:module,config:cfg_1d(n),
            args:[slice(factors),slice(counts),slice(selected),slice(search),n as u32,ratio,7_u64,11_u64,SEARCH_PASSES]}?;
        }
        let state = search.to_host_vec(&stream)?;
        let last = &state[state.len() - state.len() / SEARCH_PASSES as usize..];
        let (mut lo, mut hi, mut node) = (last[0], last[1], 1);
        while node < last.len() - 2 {
            let mid = lo + (hi - lo) / 2;
            let below = f32::from_bits(last[2 + node]) < ratio * n as f32;
            if below {
                lo = mid
            } else {
                hi = mid
            }
            node = 2 * node + usize::from(below);
        }
        assert_eq!(hi, expected_scale.to_bits(), "n={n}");
        let mix = |mut x: u64| {
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let key = mix(7 ^ mix(11));
        let factors = factors.to_host_vec(&stream)?;
        let selected = selected.to_host_vec(&stream)?;
        for (i, &norm) in norms.iter().enumerate() {
            let p = (norm * expected_scale).clamp(0.05, 1.0);
            let threshold = (p * 16_777_216.0).ceil() as u32;
            let bits = mix(key
                .wrapping_add(i as u64)
                .wrapping_add(0x9e37_79b9_7f4a_7c15));
            let keep = ((bits >> 40) as u32) < threshold;
            let factor = if keep {
                16_777_216.0 / threshold as f32
            } else {
                0.0
            };
            assert_eq!(factors[i].to_bits(), factor.to_bits(), "n={n} position={i}");
            assert_eq!(selected[i], if keep { 3 } else { 0 });
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ft_sampling_unbiased_zero_and_replay() -> Result<(), Box<dyn std::error::Error>> {
    use crate::trainer_layerstack::sampling::{SEARCH_PASSES, SEARCH_STATE_LEN, search_config};
    use gpu_runtime::LaunchConfig;
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    const N: usize = 65536;
    let mut stm = vec![0.0_f16; N * 8];
    let mut nstm = stm.clone();
    for i in 0..N {
        if i % 4 == 1 || i % 4 == 3 {
            stm[8 * i] = 33792.0;
        }
        if i % 4 >= 2 {
            nstm[8 * i + 4] = 45056.0;
        }
    }
    let a = DeviceBuffer::from_host(&stream, &stm)?;
    let b = DeviceBuffer::from_host(&stream, &nstm)?;
    let counts = DeviceBuffer::from_host(&stream, &vec![1_i32; N])?;
    let selected = DeviceBuffer::<i32>::zeroed(&stream, N)?;
    let factors = DeviceBuffer::<f32>::zeroed(&stream, N)?;
    let search = DeviceBuffer::<u32>::zeroed(&stream, SEARCH_STATE_LEN)?;
    let draw = |step: u64| -> Result<_, Box<dyn std::error::Error>> {
        let config = LaunchConfig {
            grid_dim: ((N / 8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: both half buffers cover N rows, and the search state holds one record per pass.
        unsafe {
            cuda_launch! {kernel:ft_sampling_norm,stream:stream,module:module,config:config,
            args:[slice(a),slice(b),slice(factors),N as u32,8_u32,1_u32]}?;
            for pass in 0..SEARCH_PASSES {
                cuda_launch! {kernel:ft_sampling_search,stream:stream,module:module,config:search_config(),
                args:[slice(factors),slice(search),N as u32,0.5_f32,pass]}?;
            }
            cuda_launch! {kernel:ft_sampling_draw,stream:stream,module:module,config:cfg_1d(N),
            args:[slice(factors),slice(counts),slice(selected),slice(search),N as u32,0.5_f32,91_u64,step,SEARCH_PASSES]}?;
        }
        Ok(factors.to_host_vec(&stream)?)
    };
    let weights = draw(0)?;
    assert_ne!(weights, draw(1)?);
    assert_eq!(weights, draw(0)?);
    let flags = selected.to_host_vec(&stream)?;
    let mut kept = Vec::new();
    let mut offsets = vec![0_u32];
    let mut expected = [0.0_f64; 16];
    for (group, p) in [0.05_f64, 0.4875, 0.65, 0.8125].into_iter().enumerate() {
        let start = kept.len();
        for i in (group..N).step_by(4) {
            assert_eq!(flags[i], i32::from(weights[i] > 0.0));
            if flags[i] == 1 {
                assert!((weights[i] as f64 * p - 1.0).abs() < 1e-4);
                kept.push(i as u32);
                expected[group * 4] += stm[8 * i] as f64 * weights[i] as f64;
                expected[group * 4 + 2] += nstm[8 * i + 4] as f64 * weights[i] as f64;
            }
        }
        let n = (N / 4) as f64;
        assert!(((kept.len() - start) as f64 - n * p).abs() < 6.0 * (n * p * (1.0 - p)).sqrt());
        offsets.push(kept.len() as u32);
    }
    let positions = DeviceBuffer::from_host(&stream, &kept)?;
    let mut reversed = Vec::new();
    let mut reversed_offsets = vec![0_u32];
    for range in offsets.windows(2).rev() {
        reversed.extend_from_slice(&kept[range[0] as usize..range[1] as usize]);
        reversed_offsets.push(reversed.len() as u32);
    }
    let np = DeviceBuffer::from_host(&stream, &reversed)?;
    let no = DeviceBuffer::from_host(&stream, &reversed_offsets)?;
    let offsets = DeviceBuffer::from_host(&stream, &offsets)?;
    let active = DeviceBuffer::from_host(&stream, &[1_u32; 4])?;
    let mut result = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    for tile in [0_u32, 1] {
        result.copy_from_host(&stream, &[f32::NAN; 16])?;
        let config = if tile == 1 {
            crate::trainer_layerstack::partial_ft_gather_tile_config(4, 4, TILE_BLOCK)
        } else {
            LaunchConfig {
                grid_dim: (4, 1, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        for (side, g) in [&a, &b].into_iter().enumerate() {
            // SAFETY: four disjoint ranges index valid rows with two packed pairs per output.
            unsafe {
                cuda_launch! {kernel:ft_sampled_gather,stream:stream,module:module,config:config,
                args:[slice(g),slice(positions),slice(offsets),slice(result),slice(active),slice(factors),
                slice(active),0_u32,4_u32,8_u32,4_u32,side as u32,1.0_f32,1_u32,1_u32,tile]}?;
            }
        }
        for (j, x) in result.to_host_vec(&stream)?.into_iter().enumerate() {
            let y = expected[j];
            assert!((x as f64 - y).abs() <= 0.001 * y);
            let full = match j % 4 {
                0 => stm[8 * (j / 4)] as f64,
                2 => nstm[8 * (j / 4) + 4] as f64,
                _ => 0.0,
            };
            let p = [0.05_f64, 0.4875, 0.65, 0.8125][j / 4];
            let n = (N / 4) as f64;
            assert!(
                (x as f64 / n - full).abs() <= full * (6.0 * ((1.0 - p) / (p * n)).sqrt() + 0.001)
            );
        }
    }
    let shape = DeviceBuffer::from_host(&stream, &[8_u32, 0, 4, 4])?;
    let row = crate::trainer_layerstack::partial_ft_gather_row_config(0, 4, 8, 4)?;
    let combined = DeviceBuffer::<f32>::zeroed(&stream, 16)?;
    // SAFETY: reversing the four feature ranges preserves position bounds and the packed shape.
    unsafe {
        cuda_launch! {kernel:ft_sampled_gather,stream:stream,module:module,config:row,
        args:[slice(a),slice(positions),slice(offsets),slice(result),slice(active),slice(factors),
        slice(active),0_u32,4_u32,8_u32,4_u32,0_u32,1.0_f32,1_u32,1_u32,0_u32]}?;
        cuda_launch! {kernel:ft_sampled_gather,stream:stream,module:module,config:row,
        args:[slice(b),slice(np),slice(no),slice(result),slice(active),slice(factors),
        slice(active),0_u32,4_u32,8_u32,4_u32,1_u32,1.0_f32,1_u32,1_u32,0_u32]}?;
        cuda_launch! {kernel:ft_sampled_gather_interleaved,stream:stream,module:module,config:row,
        args:[slice(a),slice(positions),slice(offsets),slice(b),slice(np),slice(no),
        slice(combined),slice(shape),1.0_f32,slice(active),slice(factors)]}?;
    }
    for (actual, expected) in combined
        .to_host_vec(&stream)?
        .iter()
        .zip(result.to_host_vec(&stream)?)
    {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
fn ordered_active_reductions_match_scalar_bits() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context()?;
    let stream = gpu_runtime::create_compute_stream(&ctx)?;
    let module = load_kernel_module_with_fallback(&ctx, "nnue_train")?;
    let rows = 1536_usize;
    let offsets = [0_u32, 0, 1, 4, 35, 67, 100, 169];
    let groups = offsets.len() - 1;
    let count = *offsets.last().unwrap() as usize;
    let members: Vec<u32> = (0..count).map(|i| (i * 37 % count) as u32).collect();
    let ranges = DeviceBuffer::from_host(&stream, &offsets)?;
    let ids = DeviceBuffer::from_host(&stream, &members)?;
    let tasks = shogi_features::threat::square_reduction_tasks(&offsets, &members);
    let tasks = DeviceBuffer::from_host(&stream, tasks.as_flattened())?;
    for width in [18, 24, 32, 512, 1024, 1536] {
        let shape = [rows as u32, 1, count as u32, width as u32, 0, 1, 1, 0, 1];
        let shape = DeviceBuffer::from_host(&stream, &shape)?;
        let real = rows + count * width;
        let n = groups * width;
        let square = real + rows + n;
        for period in [0, 1, 3] {
            let active: Vec<u32> = (0..=count)
                .map(|i| u32::from(i == 0 || (period != 0 && i % period == 0)))
                .collect();
            let mask = DeviceBuffer::from_host(&stream, &active)?;
            let mut data = vec![f32::NAN; square + n];
            data[..rows].fill(1.0);
            for f in 0..count {
                if active[f + 1] != 0 {
                    for c in 0..width {
                        data[rows + f * width + c] =
                            [1.0e8, 1.0, -1.0e8, -0.25, 0.125][(f + c) % 5];
                    }
                }
            }
            for scheduled in [false, true] {
                if scheduled && width % 4 != 0 {
                    continue;
                }
                let grad = DeviceBuffer::from_host(&stream, &data)?;
                // SAFETY: one piece row precedes the Threat rows. The two launches write
                // disjoint virtual ranges and all member indices refer to real rows.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_reduce_active, stream: stream, module: module,
                        config: cfg_1d(rows + n),
                        args: [slice(grad), slice(ranges), slice(shape), slice(mask)]
                    }?;
                    if scheduled {
                        cuda_launch! {
                            kernel: partial_ft_reduce_squares_scheduled, stream: stream, module: module,
                            config: cfg_1d(n / 4),
                            args: [slice_mut(grad), slice(shape), slice(tasks), slice(ids),
                                   square as u64, n as u64, slice(mask)]
                        }?;
                    } else {
                        cuda_launch! {
                            kernel: partial_ft_reduce_squares_active, stream: stream, module: module,
                            config: cfg_1d(n),
                            args: [slice_mut(grad), slice(shape), slice(ranges), slice(ids),
                                   square as u64, n as u64, slice(mask)]
                        }?;
                    }
                }
                let got = grad.to_host_vec(&stream)?;
                assert_eq!(got[real..real + rows], data[..rows]);
                for start in [real + rows, square] {
                    for k in 0..n {
                        let g = k / width;
                        let mut sum = 0.0_f32;
                        for i in offsets[g]..offsets[g + 1] {
                            let f = if start == square {
                                members[i as usize]
                            } else {
                                i
                            } as usize;
                            if active[f + 1] != 0 {
                                sum += data[rows + f * width + k % width];
                            }
                        }
                        assert_eq!(
                            got[start + k].to_bits(),
                            sum.to_bits(),
                            "{width}/{period}/{start}/{k}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
