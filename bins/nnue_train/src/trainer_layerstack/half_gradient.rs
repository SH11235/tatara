//! FT weight gradient of the real rows stored in FP16.
//!
//! Each row has its own power-of-two unit. It follows from a bound on the sum of the absolute
//! terms added to a cell of the row since its window of accumulated steps began, so no gradient
//! can leave the FP16 range, whatever the sampling factors and however often a feature occurs.
//! The factorizer rows, few and with the largest sums, stay in FP32.
use super::*;

pub(super) struct HalfGradient {
    pub(super) table: DeviceBuffer<f16>,
    /// Bound on the absolute sum of each row, valid for the rows of the open window.
    bounds: DeviceBuffer<f32>,
    /// Unit of the value that the gather of this step finds in a row of the open window.
    pub(super) previous: DeviceBuffer<f32>,
    /// Unit of each stored row.
    pub(super) scales: DeviceBuffer<f32>,
    /// Bound on one position's weighted contribution to any cell in this step.
    pub(super) peak: DeviceBuffer<f32>,
}

impl HalfGradient {
    /// The stored rows as FP32.
    #[cfg(test)]
    pub(super) fn real_rows_to_host(
        &self,
        t: &GpuTrainer,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let table = self.table.to_host_vec(&t.stream)?;
        let scales = self.scales.to_host_vec(&t.stream)?;
        let mut values = Vec::with_capacity(table.len());
        for (row, scale) in scales.into_iter().enumerate() {
            let (start, width) = t.feature_set.ft_row_layout(row, t.ws.ft_out);
            values.extend(table[start..][..width].iter().map(|&g| g as f32 * scale));
        }
        Ok(values)
    }
}

impl GpuTrainer {
    pub(super) fn check_half_gradient(
        &self,
        enabled: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !enabled {
            return Ok(());
        }
        let rows = self.ws.ft_out;
        speed::reject_unmet(&[
            (
                self.partial_threat()
                    && rows.is_multiple_of(4)
                    && self.feature_set.threat_width(rows).is_multiple_of(8)
                    && self.ft_fp16_out
                    && self.sampling.is_some()
                    && self.feature_set.ft_factorize(),
                "--ft-weight-grad-fp16 requires --ft-grad-keep below 1, --ft-fp16-out, --ft-factorize, and a Threat profile with a partial --threat-width, --ft-i8-clamp or --threat-square-factorize; the Threat width must be divisible by 8",
            ),
            (
                self.partial_gather.is_interleaved() && self.stm_index.is_some(),
                "--ft-weight-grad-fp16 requires a gather that reads both perspectives at once, which this GPU or these widths do not select; set TATARA_PARTIAL_GATHER=interleaved to use it anyway",
            ),
            (
                !self.freeze_ft
                    && self.psqt.is_none()
                    && self.precision_diagnostic.is_none()
                    && self.pair_rows.is_none()
                    && self.king_regions.is_none(),
                "--ft-weight-grad-fp16 conflicts with --freeze-ft, --psqt, --precision-steps, --ft-pair-rows and --king-region-factorize",
            ),
        ])
    }

    /// Moves the real rows of the gradient to an FP16 table, or back.
    pub(super) fn set_half_gradient(
        &mut self,
        enabled: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if enabled == self.half_gradient.is_some() {
            return Ok(());
        }
        let rows = self.ws.ft_out;
        let all = self.feature_set.train_ft_weight_len(rows);
        let real = self.feature_set.ft_weight_len(rows);
        // Release the old table first, so that both never share the GPU memory.
        self.ft_w_grad = DeviceBuffer::zeroed(&self.stream, 0)?;
        self.half_gradient = None;
        if enabled {
            let per_row = || DeviceBuffer::zeroed(&self.stream, self.ws.ft_in);
            self.half_gradient = Some(HalfGradient {
                table: DeviceBuffer::zeroed(&self.stream, real)?,
                bounds: per_row()?,
                previous: per_row()?,
                scales: per_row()?,
                peak: DeviceBuffer::zeroed(&self.stream, 1)?,
            });
        }
        let n = if enabled { all - real } else { all };
        self.ft_w_grad = DeviceBuffer::zeroed(&self.stream, n)?;
        Ok(())
    }

    /// Chooses the units of this step's rows. Call once both indices exist, before the gather.
    /// `unit` is the value of 1 in the FT output gradient.
    pub(super) fn launch_half_gradient_scales(
        &self,
        stm: &StmInverseIndex,
        unit: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Some(half) = &self.half_gradient else {
            return Ok(());
        };
        let ws = &self.ws;
        let window = self.ft_window_rows();
        // The kernel reads the window's mask and the matrix columns only when they exist.
        let dense = self.dense_row_columns();
        let (columns, used) = dense.unwrap_or((&ws.ft_active_rows, &ws.ft_active_rows));
        // SAFETY: both indices have one offset per real row and the end, all other tables one
        // entry per real row, and each thread writes its own row.
        unsafe {
            cuda_launch! {
                kernel: ft_half_gradient_scales, stream: self.stream, module: self.module,
                config: cfg_1d(ws.ft_in),
                args: [slice(stm.offsets), slice(ws.feat_offsets), slice(ws.ft_active_rows),
                       slice(window.unwrap_or(&ws.ft_active_rows)), slice(columns), slice(used),
                       slice(half.peak), slice(half.bounds), slice(half.previous),
                       slice(half.scales), ws.ft_in as u32, unit, u32::from(window.is_some()),
                       u32::from(dense.is_some())]
            }
        }?;
        Ok(())
    }

    /// Fills the FP32 factorizer rows from the active FP16 real rows.
    pub(super) fn reduce_half_factor_gradients(
        &self,
        half: &HalfGradient,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_out = self.ws.ft_out;
        // SAFETY: `ft_w_grad` holds the factorizer rows alone. Threads write disjoint cells of it
        // and only read the real rows, all of which the mask and the scales cover.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_reduce_active_half, stream: self.stream, module: self.module,
                config: cfg_partial_ft_1d(self.ft_w_grad.len()),
                args: [slice(half.table), slice(self.ft_w_grad), slice(self.threat_pair_starts),
                       slice(self.partial_ft_shape), slice(self.ws.ft_active_rows),
                       slice(half.scales)]
            }
        }?;
        if let Some(squares) = &self.threat_squares {
            let n = self.feature_set.threat_square_factor_rows()
                * self.feature_set.threat_width(ft_out);
            let first = self.threat_square_base() - self.feature_set.ft_weight_len(ft_out);
            // SAFETY: as above; the square rows follow the other factorizer rows.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares_active_half, stream: self.stream,
                    module: self.module, config: cfg_partial_ft_1d(n),
                    args: [slice(half.table), slice(self.ft_w_grad), slice(self.partial_ft_shape),
                           slice(squares.offsets), slice(squares.members), first as u64, n as u64,
                           slice(self.ws.ft_active_rows), slice(half.scales)]
                }
            }?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ft_interval::tests::{BATCH, FT_OUT, LOSS, LR, batch, trainer};
    use super::*;
    use nnue_train::experiment::SpeedOptions;

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    /// Layouts with the FP16 table: gather, rows of the matrix product and Threat width.
    const LAYOUTS: [(PartialGather, Option<usize>, usize); 6] = [
        (PartialGather::Interleaved, None, 64),
        (PartialGather::Interleaved, Some(256), 64),
        (PartialGather::Interleaved, Some(256), FT_OUT),
        (PartialGather::InterleavedTile, None, FT_OUT),
        (PartialGather::InterleavedTile, Some(256), 64),
        (PartialGather::InterleavedTile, Some(256), FT_OUT),
    ];

    fn options(interval: Option<u64>, dense_rows: Option<usize>, fp16: bool) -> SpeedOptions {
        SpeedOptions {
            ft_update_interval: interval,
            ft_dense_rows: dense_rows,
            ft_weight_grad_fp16: fp16,
            ..Default::default()
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn upload_indices(t: &mut GpuTrainer, batch: &BatchDataOwned) -> Result<()> {
        let stream = t.stream.clone();
        t.ws.stm_idx_dev
            .copy_from_host(&stream, &batch.stm_indices)?;
        t.ws.nstm_idx_dev
            .copy_from_host(&stream, &batch.nstm_indices)?;
        // Only the forward pass reads the entries after the counts.
        let mut counts = batch.nnz.clone();
        counts.resize(t.ws.nnz_dev.len(), 0);
        t.ws.nnz_dev.copy_from_host(&stream, &counts)?;
        Ok(())
    }

    /// Finishes a step whose gradient is complete. `lr` 0 leaves the weights in place.
    fn advance_window(t: &mut GpuTrainer, lr: f32) -> Result<()> {
        t.step_count += 1;
        let step = FtFusedStep {
            lr,
            step_size: 0.8,
            denom: 1,
            weight_decay: 0.02,
            eps: 1e-7,
            beta1: t.beta1(),
            lookahead: t.step_count.is_multiple_of(RANGER_K),
        };
        if t.ft_interval.is_some() {
            t.prepare_window_norms(FT_OUT, lr, 1e-4)?;
        } else {
            t.prepare_ft_fused_norms(FT_OUT)?;
        }
        t.launch_or_defer_ft_update(FT_OUT, lr, step)
    }

    /// Runs `f` with the FP32 table in place of the FP16 one and returns that table.
    fn with_full_table(
        t: &mut GpuTrainer,
        contents: &[f32],
        f: impl FnOnce(&mut GpuTrainer) -> Result<()>,
    ) -> Result<Vec<f32>> {
        let table = DeviceBuffer::from_host(&t.stream, contents)?;
        let virtual_rows = std::mem::replace(&mut t.ft_w_grad, table);
        let half = t.half_gradient.take();
        let result = f(t).and_then(|()| Ok(t.ft_w_grad.to_host_vec(&t.stream)?));
        t.half_gradient = half;
        t.ft_w_grad = virtual_rows;
        result
    }

    /// The packed products of the matrix product, spread over the real rows.
    fn products(t: &GpuTrainer) -> Result<Vec<Option<f32>>> {
        let mut cells = vec![None; t.feature_set.ft_weight_len(FT_OUT)];
        let (Some(dense), Some((columns, _))) = (&t.dense_rows, t.dense_row_columns()) else {
            return Ok(cells);
        };
        let result = dense.result.to_host_vec(&t.stream)?;
        let mut next = 0;
        // The chosen rows are in ascending order, as are their places in `result`.
        for (row, column) in columns.to_host_vec(&t.stream)?.into_iter().enumerate() {
            if column != u32::MAX {
                let (start, width) = t.feature_set.ft_row_layout(row, FT_OUT);
                for (cell, &value) in cells[start..][..width].iter_mut().zip(&result[next..]) {
                    *cell = Some(value);
                }
                next += width;
            }
        }
        Ok(cells)
    }

    /// Every stored bit follows from the FP32 gather of the same index: the sum with the earlier
    /// steps of the window is rounded once, and once more where the matrix product is added.
    #[test]
    fn stored_rows_are_the_rounded_fp32_sums() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for (gather, dense_rows, threat_width) in LAYOUTS {
            for interval in [None, Some(3)] {
                let options = options(interval, dense_rows, true);
                let mut t = trainer(&ctx, options, gather, threat_width)?;
                for seed in 0..9 {
                    t.step(&batch(t.feature_set, seed).as_ref(), LR, 0.0, LOSS)?;
                }
                let spec = t.feature_set;
                let real = spec.ft_weight_len(FT_OUT);
                assert_eq!(t.ft_w_grad.len(), spec.train_ft_weight_len(FT_OUT) - real);
                assert_eq!(t.partial_gather, gather);
                let nan = f16::from_bits(0x7e00);
                let half = t.half_gradient.as_mut().unwrap();
                half.table.copy_from_host(&t.stream, &vec![nan; real])?;
                let (mut added, mut multiplied, mut rescaled) = (0, 0, 0);
                for (seed, n) in [(20, BATCH), (21, 61), (22, 7)] {
                    let batch = batch(spec, seed);
                    upload_indices(&mut t, &batch)?;
                    let window = t.ft_window_rows().map(|rows| rows.to_host_vec(&t.stream));
                    let window = window.transpose()?;
                    assert_eq!(window.is_some(), interval.is_some() && seed != 20);
                    let half = t.half_gradient.as_ref().unwrap();
                    let before = half.table.to_host_vec(&t.stream)?;
                    let inverse = 1.0 / (FT_DFT_FP16_BASE_SCALE * n as f32);
                    t.gather_ft_gradients(n, inverse, false, &mut std::time::Instant::now())?;

                    let interval_state = t.ft_interval.take();
                    let full = vec![0.0; spec.train_ft_weight_len(FT_OUT)];
                    let sums = with_full_table(&mut t, &full, |t| {
                        let stm = t.stm_index.as_ref().unwrap();
                        t.launch_ft_gather_interleaved(stm, inverse)
                    })?;
                    t.ft_interval = interval_state;
                    let products = products(&t)?;
                    let half = t.half_gradient.as_ref().unwrap();
                    let after = half.table.to_host_vec(&t.stream)?;
                    let previous = half.previous.to_host_vec(&t.stream)?;
                    let scales = half.scales.to_host_vec(&t.stream)?;
                    // On the closing step the mask also covers rows of the earlier steps.
                    let touched = active_rows_of(&t, &batch, n)?;
                    assert!(touched.contains(&true));
                    for (row, &touched) in touched.iter().enumerate() {
                        let (start, width) = spec.ft_row_layout(row, FT_OUT);
                        let adds = window.as_ref().is_some_and(|rows| rows[row] != 0);
                        if touched && adds {
                            assert!(scales[row] >= previous[row]);
                            rescaled += usize::from(scales[row] != previous[row]);
                        }
                        for i in start..start + width {
                            let mut expected = before[i];
                            if touched {
                                let mut sum = sums[i];
                                if adds {
                                    sum += before[i] as f32 * previous[row];
                                    added += usize::from(sums[i] != 0.0);
                                }
                                expected = (sum * (1.0 / scales[row])) as f16;
                                if let Some(product) = products[i] {
                                    let sum = expected as f32 * scales[row] + product;
                                    expected = (sum * (1.0 / scales[row])) as f16;
                                    multiplied += usize::from(product != 0.0);
                                }
                                assert!((expected as f32).abs() <= 32768.0);
                            }
                            assert_eq!(
                                after[i].to_bits(),
                                expected.to_bits(),
                                "{gather:?} {dense_rows:?} seed {seed} row {row} cell {i}"
                            );
                        }
                    }
                    // The last gradient stays for the reductions below.
                    if seed != 22 {
                        advance_window(&mut t, LR)?;
                        assert_eq!(t.ft_window_is_open(), interval.is_some());
                    }
                }
                assert_eq!(added > 0 && rescaled > 0, interval.is_some());
                assert_eq!(multiplied > 0, dense_rows.is_some());

                // The factorizer rows equal the FP32 reductions of the decoded rows.
                let half = t.half_gradient.as_ref().unwrap();
                let mut decoded = half.real_rows_to_host(&t)?;
                decoded.resize(spec.train_ft_weight_len(FT_OUT), f32::NAN);
                let reduced =
                    with_full_table(&mut t, &decoded, |t| t.reduce_ft_factor_gradients(true))?;
                let actual = t.ft_w_grad.to_host_vec(&t.stream)?;
                assert!(actual.iter().any(|&g| g != 0.0));
                assert_eq!(bits(&actual), bits(&reduced[real..]));
            }
        }
        Ok(())
    }

    /// Rows that the kept ones of the first `n` positions of `batch` use.
    fn active_rows_of(t: &GpuTrainer, batch: &BatchDataOwned, n: usize) -> Result<Vec<bool>> {
        let sampling = t.sampling.as_ref().unwrap();
        let factors = sampling.gather_factors_for_test(&t.stream, n)?;
        let stride = t.feature_set.max_active();
        let mut active = vec![false; t.feature_set.ft_in()];
        for list in [&batch.stm_indices, &batch.nstm_indices] {
            for (p, features) in list.chunks_exact(stride).take(n).enumerate() {
                if factors[p] != 0.0 {
                    for &feature in &features[..batch.nnz[p] as usize] {
                        active[feature as usize] = true;
                    }
                }
            }
        }
        Ok(active)
    }

    /// Gradients that both formats hold exactly give the same weights, moments and forward copy.
    #[test]
    fn optimizer_reads_the_stored_rows_exactly() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for (threat_width, interval) in [(64, None), (64, Some(3)), (FT_OUT, Some(3))] {
            let gather = PartialGather::Interleaved;
            let mut full = trainer(&ctx, options(interval, None, false), gather, threat_width)?;
            let mut half = trainer(&ctx, options(interval, None, true), gather, threat_width)?;
            let spec = full.feature_set;
            let real = spec.ft_weight_len(FT_OUT);
            for t in [&mut full, &mut half] {
                t.set_skip_optimizer_for_test(true);
                t.step(&batch(spec, 1).as_ref(), LR, 0.0, LOSS)?;
                t.step_count = 6 * 100;
            }
            let initial = full.ft_w.to_host_vec(&full.stream)?;
            assert_eq!(bits(&initial), bits(&half.ft_w.to_host_vec(&half.stream)?));
            let active: Vec<u32> = (0..spec.ft_in()).map(|f| u32::from(f % 3 != 0)).collect();
            for k in 0..6_usize {
                let scales: Vec<f32> = (0..spec.ft_in())
                    .map(|row| 0.5_f32.powi(((row * 7 + k) % 17 + 22) as i32))
                    .collect();
                let stored: Vec<f16> = (0..real)
                    .map(|i| (((i * 37 + k * 11) % 4001) as f32 - 2000.0) as f16)
                    .collect();
                let virtual_rows: Vec<f32> = (0..half.ft_w_grad.len())
                    .map(|i| ((i * 13 + k) % 1009) as f32 * 1e-7 - 5e-5)
                    .collect();
                let table = half.half_gradient.as_mut().unwrap();
                table.table.copy_from_host(&half.stream, &stored)?;
                table.scales.copy_from_host(&half.stream, &scales)?;
                half.ft_w_grad.copy_from_host(&half.stream, &virtual_rows)?;
                let table = half.half_gradient.as_ref().unwrap();
                let mut decoded = table.real_rows_to_host(&half)?;
                decoded.extend(&virtual_rows);
                full.ft_w_grad.copy_from_host(&full.stream, &decoded)?;
                for t in [&mut full, &mut half] {
                    t.ws.ft_active_rows.copy_from_host(&t.stream, &active)?;
                    advance_window(t, LR)?;
                }
            }
            assert!(!full.ft_window_is_open() && !half.ft_window_is_open());
            let state = |t: &GpuTrainer| -> Result<[Vec<u32>; 4]> {
                let forward = t.partial_ft_w_h.as_ref().unwrap().to_host_vec(&t.stream)?;
                Ok([
                    bits(&t.ft_w.to_host_vec(&t.stream)?),
                    bits(&t.ft_w_m.to_host_f32(&t.stream, FT_OPT_M_SCALE)?),
                    bits(&t.ft_w_v.to_host_f32(&t.stream, FT_OPT_V_SCALE)?),
                    forward.into_iter().map(|w| w.to_bits().into()).collect(),
                ])
            };
            let expected = state(&full)?;
            for (i, (a, b)) in expected.iter().zip(&state(&half)?).enumerate() {
                assert!(a == b, "state {i} at width {threat_width}, {interval:?}");
            }
            let moved = initial
                .iter()
                .zip(&expected[0])
                .filter(|(a, b)| a.to_bits() != **b);
            assert!(moved.count() > initial.len() / 2);
        }
        Ok(())
    }

    /// The largest gradients FP16 can hold, all of one sign, kept with the largest sampling factor
    /// and added up by a row that each position uses many times over a whole window.
    #[test]
    fn extreme_sums_stay_in_range() -> Result<()> {
        const REPEATS: usize = 24;
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for (gather, dense_rows, threat_width) in LAYOUTS {
            let mut t = trainer(
                &ctx,
                options(Some(3), dense_rows, true),
                gather,
                threat_width,
            )?;
            t.configure_ft_sampling(0.05, 5)?;
            let spec = t.feature_set;
            let rows = [7, spec.base_ft_in() + 7];
            let mut batch = batch(spec, 0);
            batch.nnz.fill(2 * REPEATS as i32);
            for list in [&mut batch.stm_indices, &mut batch.nstm_indices] {
                for position in list.chunks_exact_mut(spec.max_active()) {
                    for pair in position[..2 * REPEATS].chunks_exact_mut(2) {
                        pair.copy_from_slice(&rows.map(|row| row as i32));
                    }
                }
            }
            for _ in 0..9 {
                t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
            }
            // Small gradients next to large ones must survive as well.
            let value = |column: usize| {
                if column.is_multiple_of(2) {
                    65504.0
                } else {
                    0.5
                }
            };
            let gradient: Vec<f16> = (0..t.ws.len_batch * FT_OUT)
                .map(|i| value(i % FT_OUT) as f16)
                .collect();
            let unit = 1.0 / (FT_DFT_FP16_BASE_SCALE * BATCH as f32);
            let mut factors = 0.0_f64;
            for step in 0..3 {
                for side in [&mut t.ws.dft_stm_out_h, &mut t.ws.dft_nstm_out_h] {
                    side.as_mut()
                        .unwrap()
                        .copy_from_host(&t.stream, &gradient)?;
                }
                t.gather_ft_gradients(BATCH, unit, false, &mut std::time::Instant::now())?;
                let sampling = t.sampling.as_ref().unwrap();
                let drawn = sampling.gather_factors_for_test(&t.stream, BATCH)?;
                assert!(drawn.iter().all(|&f| f == 0.0 || (f - 20.0).abs() < 1e-3));
                factors += drawn.iter().map(|&f| f64::from(f)).sum::<f64>();
                if step < 2 {
                    advance_window(&mut t, 0.0)?;
                    assert!(t.ft_window_is_open());
                }
            }
            assert!(factors >= 60.0);
            let half = t.half_gradient.as_ref().unwrap();
            let stored = half.table.to_host_vec(&t.stream)?;
            let scales = half.scales.to_host_vec(&t.stream)?;
            for row in rows {
                let (start, width) = spec.ft_row_layout(row, FT_OUT);
                for (column, &g) in stored[start..][..width].iter().enumerate() {
                    let sum = value(column) * factors * (2 * REPEATS) as f64 * f64::from(unit);
                    let actual = f64::from(g as f32) * f64::from(scales[row]);
                    // Up to two roundings per step, of normal or of subnormal stored values.
                    let bound = 6.0
                        * (sum * 0.5_f64.powi(11) + f64::from(scales[row]) * 0.5_f64.powi(25))
                        + 1e-6 * sum;
                    assert!((g as f32).abs() <= 32768.0);
                    assert!(
                        (actual - sum).abs() <= bound,
                        "{gather:?} {dense_rows:?} row {row} column {column}: {actual} {sum}"
                    );
                    // In the unit that holds a single such term, the sum would overflow.
                    assert!(column % 2 != 0 || sum / f64::from(unit) > 65504.0 * 20.0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn unsupported_gathers_are_rejected() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        for gather in [PartialGather::Row, PartialGather::Tile] {
            let error = trainer(&ctx, options(None, None, true), gather, 64)
                .err()
                .ok_or("a configuration without an interleaved gather was accepted")?;
            assert!(
                error.to_string().contains("TATARA_PARTIAL_GATHER"),
                "{error}"
            );
        }
        Ok(())
    }

    /// Switching the option off restores a full FP32 gradient.
    #[test]
    fn option_can_be_switched_off() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
        let gather = PartialGather::Interleaved;
        let mut t = trainer(&ctx, options(None, None, true), gather, 64)?;
        t.configure_speed(SpeedOptions::default())?;
        assert!(t.half_gradient.is_none());
        assert_eq!(t.ft_w_grad.len(), t.ft_w.len());
        let loss = t.step(&batch(t.feature_set, 3).as_ref(), LR, 0.0, LOSS)?;
        assert!(loss.is_finite());
        assert!(
            t.ft_w_grad
                .to_host_vec(&t.stream)?
                .iter()
                .any(|&g| g != 0.0)
        );
        Ok(())
    }
}
