//! Sums the sampled FT output gradient of the most frequent rows by a matrix product over the kept
//! positions instead of the sparse index.
use super::speed::reject_unmet;
use super::*;
use crate::trainer_common::HalfGemm;
use nnue_train::packed_indices::active_rows;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Rows chosen for the matrix product, piece rows first.
struct ChosenRows {
    pieces: usize,
    features: DeviceBuffer<u32>,
    /// Matrix column of each feature, `u32::MAX` for the rows left in the index.
    columns: DeviceBuffer<u32>,
}

pub(super) struct DenseRows {
    count: usize,
    /// Matrix rows. A kept position beyond them stays in the index.
    capacity: usize,
    /// `None` until the first training batch of a superbatch has been counted.
    chosen: Option<ChosenRows>,
    slots: DeviceBuffer<u32>,
    used: DeviceBuffer<u32>,
    factors: [DeviceBuffer<f16>; 2],
    gradients: [DeviceBuffer<f16>; 2],
    /// Active features of each perspective without the references that moved to `factors`.
    pub(super) lists: [DeviceBuffer<i32>; 2],
    pub(super) result: DeviceBuffer<f32>,
}

/// Matrix rows that hold the kept positions of nearly every batch: the expected number plus six
/// times the largest possible standard deviation.
fn matrix_rows(batch: usize, ratio: f32) -> usize {
    let expected = (batch as f64 * f64::from(ratio)).ceil() as usize;
    let margin = (3.0 * (batch as f64).sqrt()).ceil() as usize;
    (expected + margin).min(batch).next_multiple_of(64)
}

/// Row counts of the matrix products are multiples of this: cuBLAS runs its fastest FP16 kernels
/// only on whole tiles of 128.
const PRODUCT_ROWS: usize = 128;

/// About `count` features with the most references, in ascending order, and how many of them are
/// below `base`. Both sides of `base` get a multiple of `PRODUCT_ROWS`, `count` in total.
fn most_frequent(references: &[u32], base: usize, count: usize) -> (Vec<u32>, usize) {
    let mut rows: Vec<u32> = (0..references.len() as u32).collect();
    let key = |&f: &u32| (std::cmp::Reverse(references[f as usize]), f);
    rows.sort_unstable_by_key(key);
    let is_piece = |f: &u32| (*f as usize) < base;
    let pieces = rows[..count].iter().filter(|f| is_piece(f)).count();
    let rounded = (pieces + PRODUCT_ROWS / 2) / PRODUCT_ROWS * PRODUCT_ROWS;
    let pieces = rounded.min(count);
    let (mut chosen, others): (Vec<u32>, Vec<u32>) = rows.into_iter().partition(is_piece);
    chosen.truncate(pieces);
    chosen.extend(&others[..count - pieces]);
    chosen.sort_unstable();
    (chosen, pieces)
}

fn warp_per_position(b: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (b.div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl GpuTrainer {
    /// The FP16 FT output gradients of the side to move and of the other side.
    fn half_output_gradients(&self) -> [&DeviceBuffer<f16>; 2] {
        [&self.ws.dft_stm_out_h, &self.ws.dft_nstm_out_h]
            .map(|side| side.as_ref().expect("FP16 gradients allocated"))
    }

    fn dense_rows_supported(&self) -> bool {
        let rows = self.ws.ft_out;
        self.sampling.is_some()
            && self.ft_fp16_out
            && rows.is_multiple_of(8)
            && self.feature_set.threat_width(rows).is_multiple_of(8)
            && self.precision_diagnostic.is_none()
            && self.ft_fused_optimizer_applies(self.step_count + 1)
    }

    pub(super) fn new_dense_rows(&self, count: usize) -> Result<Option<DenseRows>> {
        if count == 0 {
            return Ok(None);
        }
        reject_unmet(&[
            (
                self.dense_rows_supported(),
                "--ft-dense-rows requires --ft-grad-keep below 1, --ft-fp16-out, and --ft-out and --threat-width divisible by 8, and conflicts with --freeze-ft, --psqt and --precision-steps",
            ),
            // Either side of the split between piece and Threat rows can supply this many rows.
            (
                count <= 4096 && count.is_multiple_of(PRODUCT_ROWS),
                &format!("--ft-dense-rows must be a multiple of {PRODUCT_ROWS} up to 4096"),
            ),
        ])?;
        let sampling = self.sampling.as_ref().expect("sampling is supported");
        let (batch, stream) = (self.ws.len_batch, &self.stream);
        let capacity = matrix_rows(batch, sampling.ratio());
        let slots = batch * self.ws.max_active;
        Ok(Some(DenseRows {
            count,
            capacity,
            chosen: None,
            slots: DeviceBuffer::zeroed(stream, batch)?,
            used: DeviceBuffer::zeroed(stream, 1)?,
            factors: [
                DeviceBuffer::zeroed(stream, capacity * count)?,
                DeviceBuffer::zeroed(stream, capacity * count)?,
            ],
            gradients: [
                DeviceBuffer::zeroed(stream, capacity * self.ws.ft_out)?,
                DeviceBuffer::zeroed(stream, capacity * self.ws.ft_out)?,
            ],
            lists: [
                DeviceBuffer::zeroed(stream, slots)?,
                DeviceBuffer::zeroed(stream, slots)?,
            ],
            result: DeviceBuffer::zeroed(stream, count * self.ws.ft_out)?,
        }))
    }

    /// Forgets the chosen rows, so that the next training batch chooses them again.
    pub(super) fn begin_dense_rows_superbatch(&mut self) {
        if let Some(dense) = &mut self.dense_rows {
            dense.chosen = None;
        }
    }

    /// Chooses the most frequent rows of `batch` if this superbatch has not chosen any yet.
    pub(super) fn choose_dense_rows(&mut self, batch: &BatchData) -> Result<()> {
        let rows = self.ws.ft_in;
        let base = if self.partial_threat() {
            self.feature_set.base_ft_in()
        } else {
            rows
        };
        let Some(dense) = self.dense_rows.as_mut().filter(|d| d.chosen.is_none()) else {
            return Ok(());
        };
        let mut references = vec![0_u32; rows];
        for (side, padded) in [batch.stm_indices, batch.nstm_indices].iter().enumerate() {
            let packed = batch.packed.map(|indices| (indices, side));
            for &feature in active_rows(padded, self.ws.max_active, packed, batch.nnz).flatten() {
                if let Some(n) = references.get_mut(feature as usize) {
                    *n += 1;
                }
            }
        }
        let (features, pieces) = most_frequent(&references, base, dense.count);
        let mut columns = vec![u32::MAX; rows];
        for (column, &feature) in features.iter().enumerate() {
            columns[feature as usize] = column as u32;
        }
        dense.chosen = Some(ChosenRows {
            pieces,
            features: DeviceBuffer::from_host(&self.stream, &features)?,
            columns: DeviceBuffer::from_host(&self.stream, &columns)?,
        });
        Ok(())
    }

    /// Numbers the kept positions and copies their gradients into consecutive rows.
    pub(super) fn begin_dense_rows(&self, b: usize) -> Result<()> {
        let (Some(dense), Some(sampling)) = (&self.dense_rows, &self.sampling) else {
            return Ok(());
        };
        let [stm, nstm] = self.half_output_gradients();
        memset_zero(&self.stream, &dense.used)?;
        // SAFETY: the counter hands each kept position its own slot, slots beyond `capacity`
        // are replaced by the invalid slot, and each warp copies one row to its slot.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_slots, stream: self.stream, module: self.module, config: cfg_1d(b),
                args: [slice(sampling.factors), slice(dense.slots), slice(dense.used), b as u32,
                       dense.capacity as u32]
            }?;
            cuda_launch! {
                kernel: ft_dense_rows_compact, stream: self.stream, module: self.module,
                config: warp_per_position(b),
                args: [slice(stm), slice(nstm), slice(dense.gradients[0]), slice(dense.gradients[1]),
                       slice(dense.slots), b as u32, self.ws.ft_out as u32]
            }?;
        }
        Ok(())
    }

    /// Moves one perspective's references to the chosen rows into the factor matrix, and writes
    /// the remaining features to `lists` and their occurrences to `ws.feat_counts`. `mark` also
    /// adds all its rows to `ws.ft_active_rows`.
    pub(super) fn split_dense_rows(
        &self,
        dense: &DenseRows,
        side: usize,
        indices: &DeviceBuffer<i32>,
        b: usize,
        mark: bool,
    ) -> Result<()> {
        let sampling = self.sampling.as_ref().ok_or("no sampled positions")?;
        let chosen = dense.chosen.as_ref().ok_or("no chosen rows")?;
        memset_zero(&self.stream, &dense.factors[side])?;
        // SAFETY: each thread writes its own slot of `lists`; the matrix has a row for every
        // valid slot and a column for every chosen feature.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_split, stream: self.stream, module: self.module,
                config: cfg_active_features(b, self.ws.max_active),
                args: [slice(indices), slice(self.gather_counts()), slice(chosen.columns),
                       slice(dense.slots), slice(sampling.factors), slice(dense.lists[side]),
                       slice(self.ws.feat_counts), slice(dense.factors[side]),
                       slice(self.ws.ft_active_rows), b as u32, self.ws.max_active as u32,
                       dense.count as u32, self.ws.ft_in as u32, u32::from(mark)]
            }
        }?;
        Ok(())
    }

    /// Matrix column of each feature and the number of positions in the matrix.
    pub(super) fn dense_row_columns(&self) -> Option<(&DeviceBuffer<u32>, &DeviceBuffer<u32>)> {
        let dense = self.dense_rows.as_ref()?;
        Some((&dense.chosen.as_ref()?.columns, &dense.used))
    }

    /// Adds the products of the chosen rows to the gradient left by the sparse gathers.
    pub(super) fn add_dense_rows(&self, scale: f32) -> Result<()> {
        let Some(dense) = &self.dense_rows else {
            return Ok(());
        };
        let chosen = dense.chosen.as_ref().ok_or("no chosen rows")?;
        let rows = self.ws.ft_out;
        let width = self.feature_set.threat_width(rows);
        let (pieces, threats) = (chosen.pieces, dense.count - chosen.pieces);
        let output = dense.result.cu_deviceptr() as *mut f32;
        let threat = output.wrapping_add(pieces * rows);
        // `(first chosen row, rows, first gradient column, columns, output, output stride)`
        let mut parts = vec![(0, pieces, 0, rows, output, rows)];
        if width == rows {
            parts.push((pieces, threats, 0, width, threat, width));
        } else {
            let half = width / 2;
            parts.push((pieces, threats, 0, half, threat, width));
            let right = threat.wrapping_add(half);
            parts.push((pieces, threats, rows / 2, half, right, width));
        }
        for (side, (gradient, factors)) in dense.gradients.iter().zip(&dense.factors).enumerate() {
            let x = factors.cu_deviceptr() as *const f16;
            let y = gradient.cu_deviceptr() as *const f16;
            for &(first, m, column, n, c, c_stride) in parts.iter().filter(|p| p.1 > 0) {
                let gemm = HalfGemm {
                    m,
                    n,
                    k: dense.capacity,
                    x: x.wrapping_add(first),
                    x_stride: dense.count,
                    y: y.wrapping_add(column),
                    y_stride: rows,
                    c,
                    c_stride,
                    scale,
                    add: side == 1,
                };
                // SAFETY: the factor matrix has `count` columns and the gradient `ft_out`, and
                // `result` holds the piece rows followed by the Threat rows at their own widths.
                unsafe { self.cublas.gemm_half_xt_y_rowmajor(&gemm) }?;
            }
        }
        let cells = pieces * rows + threats * width;
        if let Some(half) = &self.half_gradient {
            // SAFETY: as below, with one scale per real row.
            unsafe {
                cuda_launch! {
                    kernel: ft_dense_rows_add_half, stream: self.stream, module: self.module,
                    config: cfg_1d(cells),
                    args: [slice(dense.result), slice(chosen.features), slice(half.table),
                           slice(self.ws.ft_active_rows), slice(half.scales), pieces as u32,
                           self.feature_set.base_ft_in() as u32, rows as u32, width as u32, cells as u64]
                }
            }?;
            return Ok(());
        }
        // SAFETY: the chosen rows are distinct, so each thread updates its own gradient cell.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_add, stream: self.stream, module: self.module,
                config: cfg_1d(cells),
                args: [slice(dense.result), slice(chosen.features), slice(self.ft_w_grad),
                       slice(self.ws.ft_active_rows), pieces as u32,
                       self.feature_set.base_ft_in() as u32, rows as u32, width as u32, cells as u64]
            }
        }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnue_train::experiment::SpeedOptions;
    use shogi_features::{FeatureSet, ThreatProfile};

    const BATCH: usize = 256;
    const FT_OUT: usize = 512;
    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    fn trainer(
        ctx: &std::sync::Arc<CudaContext>,
        threat_width: usize,
        gather: PartialGather,
    ) -> Result<GpuTrainer> {
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::StepAttacker)
            .with_threat_width(threat_width)
            .with_packed_threat()
            .with_ft_factorize()
            .with_threat_square_factorize();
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
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        t.force_gather_for_test(gather)?;
        t.set_skip_optimizer_for_test(true);
        t.configure_ft_sampling(0.5, 7)?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// Skewed features: some rows appear in most positions, and some twice in one position. A
    /// batch with an odd `seed` is shorter, so that the slots after it keep older features.
    fn batch(spec: shogi_features::FeatureSetSpec, seed: usize) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(BATCH - seed % 2 * 16, spec);
        let (base, rows, stride) = (spec.base_ft_in(), spec.ft_in(), spec.max_active());
        for (side, list) in [&mut batch.stm_indices, &mut batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            for (i, index) in list.iter_mut().enumerate() {
                let (position, slot) = (i / stride, i % stride);
                let spread = position * 7919 + slot * 104_729 + side * 31 + seed * 1009;
                *index = match slot {
                    0 => position % 3,
                    1 => position % 2,
                    2 => base + position % 5,
                    3 => base + 11,
                    _ if slot % 2 == 0 => spread % base,
                    _ => base + spread % (rows - base),
                } as i32;
            }
        }
        for (i, nnz) in batch.nnz.iter_mut().enumerate() {
            *nnz = match i {
                9 => 0,
                11 => stride as i32,
                _ if i % 16 == 3 => 30 + (i / 16) as i32,
                _ => (4 + i % 21) as i32,
            };
        }
        for (i, score) in batch.score.iter_mut().enumerate() {
            *score = i as f32 * 31.0 - 3000.0;
        }
        batch
    }

    /// For each cell of the real rows, the exact sum of the last step and an error bound. The
    /// sampling factors may be rounded to FP16.
    fn reference(t: &GpuTrainer, batch: &BatchDataOwned) -> Result<Vec<[f64; 2]>> {
        let spec = t.feature_set;
        let (base, stride) = (spec.base_ft_in(), spec.max_active());
        let width = spec.threat_width(FT_OUT);
        let scale = 1.0 / f64::from(FT_DFT_FP16_BASE_SCALE * batch.n_pos as f32);
        let gradients = t.half_output_gradients();
        let gradients = [
            gradients[0].to_host_vec(&t.stream)?,
            gradients[1].to_host_vec(&t.stream)?,
        ];
        let factors = t
            .sampling
            .as_ref()
            .unwrap()
            .factors
            .to_host_vec(&t.stream)?;
        let mut sums = vec![[0.0; 2]; spec.ft_weight_len(FT_OUT)];
        for (gradient, list) in gradients
            .iter()
            .zip([&batch.stm_indices, &batch.nstm_indices])
        {
            for p in (0..batch.n_pos).filter(|&p| factors[p] != 0.0) {
                let factor = f64::from(factors[p]) * scale;
                for &f in &list[p * stride..][..batch.nnz[p] as usize] {
                    let f = f as usize;
                    let (start, width) = if f < base {
                        (f * FT_OUT, FT_OUT)
                    } else {
                        (base * FT_OUT + (f - base) * width, width)
                    };
                    for c in 0..width {
                        let shift = if c < width / 2 {
                            0
                        } else {
                            (FT_OUT - width) / 2
                        };
                        let g = f64::from(gradient[p * FT_OUT + c + shift] as f32);
                        let cell = &mut sums[start + c];
                        cell[0] += g * factor;
                        cell[1] += g.abs() * 5e-4 * factor;
                    }
                }
            }
        }
        Ok(sums)
    }

    fn check(t: &GpuTrainer, actual: &[f32], expected: &[[f64; 2]], active: &[u32]) {
        let base = t.feature_set.base_ft_in();
        let width = t.feature_set.threat_width(FT_OUT);
        let mut nonzero = 0;
        for (i, (&a, [e, bound])) in actual.iter().zip(expected).enumerate() {
            let row = if i < base * FT_OUT {
                i / FT_OUT
            } else {
                base + (i - base * FT_OUT) / width
            };
            if active[row] == 0 {
                continue;
            }
            nonzero += usize::from(*e != 0.0);
            assert!(
                (f64::from(a) - e).abs() <= *bound,
                "row {row} cell {i}: {a} {e}"
            );
        }
        assert!(nonzero > 10_000);
    }

    /// Compares the indices, the factor matrices and the active rows of the last step with a walk
    /// over the kept positions of `batch`.
    fn check_index(t: &GpuTrainer, batch: &BatchDataOwned) -> Result<()> {
        let stream = &t.stream;
        let (rows, stride) = (t.feature_set.ft_in(), t.feature_set.max_active());
        let factors = t.sampling.as_ref().unwrap().factors.to_host_vec(stream)?;
        let dense = t.dense_rows.as_ref();
        let placed = dense
            .map(|d| -> Result<_> {
                let columns = &d.chosen.as_ref().unwrap().columns;
                Ok((d.slots.to_host_vec(stream)?, columns.to_host_vec(stream)?))
            })
            .transpose()?;
        let mut active = vec![0_u32; rows];
        for (side, list) in [&batch.stm_indices, &batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            let mut index = vec![Vec::new(); rows];
            let mut matrix = vec![0.0_f16; dense.map_or(0, |d| d.factors[side].len())];
            for p in (0..batch.n_pos).filter(|&p| factors[p] != 0.0) {
                for &f in &list[p * stride..][..batch.nnz[p] as usize] {
                    let f = f as usize;
                    active[f] = 1;
                    let cell = placed.as_ref().and_then(|(slots, columns)| {
                        let place = (slots[p] != u32::MAX && columns[f] != u32::MAX).then(|| {
                            slots[p] as usize * dense.unwrap().count + columns[f] as usize
                        });
                        place.filter(|&cell| matrix[cell] == 0.0)
                    });
                    match cell {
                        Some(cell) => matrix[cell] = factors[p] as f16,
                        None => index[f].push(p as u32),
                    }
                }
            }
            if let Some(dense) = dense {
                assert_eq!(dense.factors[side].to_host_vec(stream)?, matrix);
            }
            let (offsets, positions) = match (&t.stm_index, side) {
                (Some(stm), 0) => (&stm.offsets, &stm.positions),
                // The other gathers reuse the index of the first side for the second.
                (None, 0) => continue,
                _ => (&t.ws.feat_offsets, &t.ws.feat_positions),
            };
            let offsets = offsets.to_host_vec(stream)?;
            let positions = positions.to_host_vec(stream)?;
            for (f, expected) in index.iter().enumerate() {
                let mut actual = positions[offsets[f] as usize..offsets[f + 1] as usize].to_vec();
                actual.sort_unstable();
                assert_eq!(&actual, expected, "side {side} row {f}");
            }
        }
        assert_eq!(t.ws.ft_active_rows.to_host_vec(stream)?, active);
        Ok(())
    }

    /// Counting the references must mark the rows by itself.
    #[test]
    fn interleaved_index_marks_active_rows() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, dense_rows) in [(160, None), (160, Some(128)), (FT_OUT, None)] {
            let mut t = trainer(&ctx, width, PartialGather::Interleaved)?;
            t.configure_speed(SpeedOptions {
                ft_dense_rows: dense_rows,
                ..Default::default()
            })?;
            for seed in 0..2 {
                let batch = batch(t.feature_set, seed);
                t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                check_index(&t, &batch)?;
                let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
                // The kernels alone, also for a position count that does not fill their last block.
                for n in [batch.n_pos, batch.n_pos - 19] {
                    memset_zero(&t.stream, &t.ws.ft_active_rows)?;
                    t.mark_ft_active_rows(n)?;
                    let marked = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
                    assert_eq!(marked == active, n == batch.n_pos);
                    let Some(dense) = &t.dense_rows else {
                        continue;
                    };
                    memset_zero(&t.stream, &t.ws.ft_active_rows)?;
                    let lists = [&t.ws.stm_idx_dev, &t.ws.nstm_idx_dev];
                    for (side, list) in lists.into_iter().enumerate() {
                        t.split_dense_rows(dense, side, list, n, true)?;
                    }
                    assert_eq!(t.ws.ft_active_rows.to_host_vec(&t.stream)?, marked);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dense_rows_match_the_reference() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, gather) in [
            (160, PartialGather::Tile),
            (160, PartialGather::Row),
            (FT_OUT, PartialGather::Interleaved),
            (160, PartialGather::InterleavedTile),
            (FT_OUT, PartialGather::InterleavedTile),
        ] {
            let mut t = trainer(&ctx, width, gather)?;
            let base = t.feature_set.base_ft_in() as u32;
            for (count, capacity) in [(128, None), (256, Some(64))] {
                t.configure_speed(SpeedOptions {
                    ft_dense_rows: Some(count),
                    ..Default::default()
                })?;
                if let (Some(rows), Some(dense)) = (capacity, &mut t.dense_rows) {
                    dense.capacity = rows;
                }
                for seed in 0..2 {
                    let batch = batch(t.feature_set, seed);
                    t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                    let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
                    let actual = t.ft_w_grad.to_host_vec(&t.stream)?;
                    check(&t, &actual, &reference(&t, &batch)?, &active);
                    check_index(&t, &batch)?;
                    assert_eq!(t.partial_gather, gather);
                    let dense = t.dense_rows.as_ref().unwrap();
                    let chosen = dense.chosen.as_ref().unwrap();
                    let features = chosen.features.to_host_vec(&t.stream)?;
                    assert_eq!(features.len(), count);
                    assert!(features.contains(&0) || features.contains(&(base + 11)));
                    let used = dense.used.to_host_vec(&t.stream)?[0] as usize;
                    assert_eq!(used > dense.capacity, capacity.is_some());
                    let moved = dense.factors[0].to_host_vec(&t.stream)?;
                    assert!(moved.iter().any(|&f| f != 0.0));
                }
            }
        }
        Ok(())
    }
}
