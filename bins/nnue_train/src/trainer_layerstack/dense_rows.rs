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

/// A copy of the kept positions' gradients in consecutive rows.
pub(super) struct CompactedRows {
    pub(super) slots: DeviceBuffer<u32>,
    used: DeviceBuffer<u32>,
    pub(super) gradients: [DeviceBuffer<f16>; 2],
}

pub(super) struct DenseRows {
    limit: usize,
    min_per_mille: Option<u32>,
    count: usize,
    /// Matrix rows in use, at most as many as allocated. A kept position beyond them stays in the
    /// index.
    pub(super) capacity: usize,
    /// `None` until the first training batch of a superbatch has been counted.
    chosen: Option<ChosenRows>,
    pub(super) factors: [DeviceBuffer<f16>; 2],
    /// `None` when the FT activation gradients already hold the kept positions in consecutive rows.
    pub(super) compacted: Option<CompactedRows>,
    /// Active features of each perspective without the references that moved to `factors`.
    pub(super) lists: [DeviceBuffer<i32>; 2],
    result: DeviceBuffer<f32>,
}

/// Matrix rows that hold the kept positions of nearly every batch: the expected number plus six
/// times the largest possible standard deviation.
fn matrix_rows(batch: usize, ratio: f32) -> usize {
    let expected = (batch as f64 * f64::from(ratio)).ceil() as usize;
    let margin = (3.0 * (batch as f64).sqrt()).ceil() as usize;
    (expected + margin).min(batch).next_multiple_of(64)
}

/// The row count of the matrix product is a multiple of this: cuBLAS runs its fastest FP16 kernels
/// only on whole tiles of 128.
const PRODUCT_ROWS: usize = 128;

/// The `count` features with the most references, in ascending order, and how many of them are
/// below `base`.
fn most_frequent(references: &[u32], base: usize, count: usize) -> (Vec<u32>, usize) {
    let mut rows: Vec<u32> = (0..references.len() as u32).collect();
    let key = |&f: &u32| (std::cmp::Reverse(references[f as usize]), f);
    rows.sort_unstable_by_key(key);
    rows.truncate(count);
    rows.sort_unstable();
    let pieces = rows.partition_point(|&f| (f as usize) < base);
    (rows, pieces)
}

/// Rank rows by the number of FP16 gradient cells removed from the sparse path.
/// The same full-width GEMM runs for both row types. Admit whole tiles by
/// average coverage of both perspectives. Keep one tile for the dense split.
fn adaptive_rows(
    references: &[u32],
    base: usize,
    limit: usize,
    batch: usize,
    widths: (usize, usize),
    min_per_mille: u32,
) -> (Vec<u32>, usize) {
    let (full, threat) = widths;
    let score = |f: u32| {
        u64::from(references[f as usize]) * (if (f as usize) < base { full } else { threat }) as u64
    };
    let mut rows: Vec<u32> = (0..references.len() as u32).collect();
    let key = |&f: &u32| (std::cmp::Reverse(score(f)), f);
    if rows.len() > limit {
        rows.select_nth_unstable_by_key(limit, key);
        rows.truncate(limit);
    }
    rows.sort_unstable_by_key(key);
    let threshold = 2 * batch as u64 * full as u64 * PRODUCT_ROWS as u64 * u64::from(min_per_mille);
    let tiles = rows
        .chunks_exact(PRODUCT_ROWS)
        .take_while(|tile| 1000 * tile.iter().map(|&f| score(f)).sum::<u64>() >= threshold)
        .count();
    rows.truncate(tiles.max(1) * PRODUCT_ROWS);
    rows.sort_unstable();
    let pieces = rows.partition_point(|&f| (f as usize) < base);
    (rows, pieces)
}

#[test]
fn dense_tile_coverage() {
    let mut frequencies = vec![10; 512];
    frequencies[256..].fill(18);
    let choose = |min| adaptive_rows(&frequencies, 256, 384, 100, (1536, 512), min);
    assert_eq!(choose(50), ((0..256).collect(), 256));
    assert_eq!(choose(51).0.len(), 128);
    assert_eq!(choose(30).0.len(), 384);
    assert_eq!(
        adaptive_rows(&frequencies, 256, 256, 100, (1536, 1536), 0),
        most_frequent(&frequencies, 256, 256)
    );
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
    pub(super) fn half_output_gradients(&self) -> [&DeviceBuffer<f16>; 2] {
        [&self.ws.dft_stm_out_h, &self.ws.dft_nstm_out_h]
            .map(|side| side.as_ref().expect("FP16 gradients allocated"))
    }

    /// Whether every step samples FP16 FT output gradients whose rows split into words of eight
    /// bytes, and hands their sums to the fused optimizer.
    pub(super) fn sampled_fp16_gradient_supported(&self) -> bool {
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
                self.sampled_fp16_gradient_supported(),
                "--ft-dense-rows requires --ft-grad-keep below 1, --ft-fp16-out, and --ft-out and --threat-width divisible by 8, and conflicts with --freeze-ft, --psqt and --precision-steps",
            ),
            // Every feature set has at least this many rows.
            (
                count <= 4096 && count.is_multiple_of(PRODUCT_ROWS),
                &format!("--ft-dense-rows must be a multiple of {PRODUCT_ROWS} up to 4096"),
            ),
        ])?;
        let sampling = self.sampling.as_ref().expect("sampling is supported");
        let (batch, stream) = (self.ws.len_batch, &self.stream);
        let allocated = self.dense_matrix_rows(sampling.largest_ratio());
        let slots = batch * self.ws.max_active;
        let min_per_mille = std::env::var_os("TATARA_FT_DENSE_MIN_PER_MILLE")
            .filter(|_| !cfg!(test))
            .map(|s| s.to_string_lossy().parse::<u32>())
            .transpose()?;
        if min_per_mille.is_some_and(|v| v > 1000) {
            return Err("TATARA_FT_DENSE_MIN_PER_MILLE must be in 0..=1000".into());
        }
        Ok(Some(DenseRows {
            limit: count,
            min_per_mille,
            count,
            capacity: self.dense_matrix_rows(sampling.ratio()),
            chosen: None,
            factors: [
                DeviceBuffer::zeroed(stream, allocated * count)?,
                DeviceBuffer::zeroed(stream, allocated * count)?,
            ],
            compacted: if self.kept_rows.is_some() {
                None
            } else {
                let zeroed = || DeviceBuffer::zeroed(stream, allocated * self.ws.ft_out);
                Some(CompactedRows {
                    slots: DeviceBuffer::zeroed(stream, batch)?,
                    used: DeviceBuffer::zeroed(stream, 1)?,
                    gradients: [zeroed()?, zeroed()?],
                })
            },
            lists: [
                DeviceBuffer::zeroed(stream, slots)?,
                DeviceBuffer::zeroed(stream, slots)?,
            ],
            result: DeviceBuffer::zeroed(stream, count * self.ws.ft_out)?,
        }))
    }

    /// Rows of the matrix products for a keep ratio.
    fn dense_matrix_rows(&self, ratio: f32) -> usize {
        let batch = self.ws.len_batch;
        let rows = matrix_rows(batch, ratio);
        if self.kept_rows.is_some() {
            // The FT activation gradients have one row per position of the batch.
            rows.min(batch)
        } else {
            rows
        }
    }

    /// Fits the matrix products to a keep ratio of the schedule that sized the buffers.
    pub(super) fn resize_dense_rows(&mut self, ratio: f32) {
        let rows = self.dense_matrix_rows(ratio);
        if let Some(dense) = &mut self.dense_rows {
            dense.capacity = rows;
        }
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
        let base = if self.packed_rows() {
            self.feature_set.piece_rows()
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
        let (features, pieces) = if let Some(min) = dense.min_per_mille {
            let width = self.ws.ft_out;
            let threat = self.feature_set.threat_width(width);
            let selected = adaptive_rows(
                &references,
                base,
                dense.limit,
                batch.n_pos,
                (width, threat),
                min,
            );
            dense.count = selected.0.len();
            let cells: u64 = selected
                .0
                .iter()
                .map(|&f| {
                    u64::from(references[f as usize])
                        * (if (f as usize) < base { width } else { threat }) as u64
                })
                .sum();
            println!(
                "[train] FT dense rows: {} of {}, {} pieces, {} gradient cells before sampling",
                dense.count, dense.limit, selected.1, cells
            );
            selected
        } else {
            most_frequent(&references, base, dense.limit)
        };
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

    /// Numbers the kept positions and copies their gradients into consecutive rows, unless
    /// `pack_int8_gradient` copies them.
    pub(super) fn begin_dense_rows(&self, b: usize) -> Result<()> {
        let (Some(dense), Some(sampling)) = (&self.dense_rows, &self.sampling) else {
            return Ok(());
        };
        let Some(rows) = &dense.compacted else {
            return Ok(());
        };
        memset_zero(&self.stream, &rows.used)?;
        // SAFETY: the counter hands each kept position its own slot, and slots beyond `capacity`
        // are replaced by the invalid slot.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_slots, stream: self.stream, module: self.module, config: cfg_1d(b),
                args: [slice(sampling.factors), slice(rows.slots), slice(rows.used), b as u32,
                       dense.capacity as u32]
            }
        }?;
        if self.int8_gradient.is_some() {
            return Ok(());
        }
        let [stm, nstm] = self.half_output_gradients();
        // SAFETY: each warp copies one row to its own slot.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_compact, stream: self.stream, module: self.module,
                config: warp_per_position(b),
                args: [slice(stm), slice(nstm), slice(rows.gradients[0]), slice(rows.gradients[1]),
                       slice(rows.slots), b as u32, self.ws.ft_out as u32]
            }
        }?;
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
        let slots = match (&dense.compacted, &self.kept_rows) {
            (Some(rows), _) => &rows.slots,
            (None, Some(kept)) => &kept.slots,
            (None, None) => return Err("the kept positions have no gradient rows".into()),
        };
        memset_zero(&self.stream, &dense.factors[side])?;
        // SAFETY: each thread writes its own slot of `lists`; the matrix has a row for every
        // valid slot and a column for every chosen feature.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_split, stream: self.stream, module: self.module,
                config: cfg_active_features(b, self.ws.max_active),
                args: [slice(indices), slice(self.gather_counts()), slice(chosen.columns),
                       slice(slots), slice(sampling.factors), slice(dense.lists[side]),
                       slice(self.ws.feat_counts), slice(dense.factors[side]),
                       slice(self.ws.ft_active_rows), b as u32, self.ws.max_active as u32,
                       dense.count as u32, self.ws.ft_in as u32,
                       dense.capacity as u32, u32::from(mark)]
            }
        }?;
        Ok(())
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
        // cuBLAS is slow at products with few columns, so partial-width Threat rows also get the
        // columns they do not use.
        let gradients = match &dense.compacted {
            Some(rows) => rows.gradients.each_ref(),
            None => self.half_output_gradients(),
        };
        for (side, (gradient, factors)) in gradients.into_iter().zip(&dense.factors).enumerate() {
            let gemm = HalfGemm {
                m: dense.count,
                n: rows,
                k: dense.capacity,
                x: factors.cu_deviceptr() as *const f16,
                x_stride: dense.count,
                y: gradient.cu_deviceptr() as *const f16,
                y_stride: rows,
                c: dense.result.cu_deviceptr() as *mut f32,
                c_stride: rows,
                scale,
                add: side == 1,
            };
            // SAFETY: the factor matrix has `count` columns, the gradient `ft_out`, and `result`
            // holds `count` rows of `ft_out` columns.
            unsafe { self.cublas.gemm_half_xt_y_rowmajor(&gemm) }?;
        }
        let cells = pieces * rows + threats * width;
        // SAFETY: the chosen rows are distinct, so each thread updates its own gradient cell.
        unsafe {
            cuda_launch! {
                kernel: ft_dense_rows_add, stream: self.stream, module: self.module,
                config: cfg_1d(cells),
                args: [slice(dense.result), slice(chosen.features), slice(self.ft_w_grad),
                       slice(self.ws.ft_active_rows), pieces as u32,
                       self.feature_set.piece_rows() as u32, rows as u32, width as u32, cells as u64]
            }
        }?;
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::trainer_layerstack::ft_interval::tests::second_block;
    use nnue_train::experiment::SpeedOptions;
    use nnue_train::superbatch_schedule::SuperbatchSchedule;
    use shogi_features::{FeatureSet, ThreatProfile};

    pub(in super::super) const BATCH: usize = 256;
    pub(in super::super) const FT_OUT: usize = 512;
    pub(in super::super) const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    /// Without a Threat width the trainer has no Threat rows.
    pub(in super::super) fn trainer(
        ctx: &std::sync::Arc<CudaContext>,
        threat_width: impl Into<Option<usize>>,
        gather: PartialGather,
    ) -> Result<GpuTrainer> {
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
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        t.force_gather_for_test(gather)?;
        t.set_skip_optimizer_for_test(true);
        t.configure_ft_sampling(0.5_f32, 7)?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// Skewed features: some rows appear in most positions, and some twice in one position. After
    /// a batch with fewer `positions`, the slots beyond it keep the features of an older batch.
    pub(in super::super) fn batch(
        spec: shogi_features::FeatureSetSpec,
        seed: usize,
        positions: usize,
    ) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(positions, spec);
        let base = second_block(spec) as usize;
        let (rows, stride) = (spec.ft_in(), spec.max_active());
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
                _ if i % 16 == 3 => (30 + i / 16).min(stride) as i32,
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
    pub(in super::super) fn reference(
        t: &GpuTrainer,
        batch: &BatchDataOwned,
    ) -> Result<Vec<[f64; 2]>> {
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
    pub(in super::super) fn check_index(t: &GpuTrainer, batch: &BatchDataOwned) -> Result<()> {
        let stream = &t.stream;
        let (rows, stride) = (t.feature_set.ft_in(), t.feature_set.max_active());
        let factors = t.sampling.as_ref().unwrap().factors.to_host_vec(stream)?;
        let dense = t.dense_rows.as_ref();
        let placed = dense
            .map(|d| -> Result<_> {
                let columns = &d.chosen.as_ref().unwrap().columns;
                let slots = &d.compacted.as_ref().unwrap().slots;
                Ok((slots.to_host_vec(stream)?, columns.to_host_vec(stream)?))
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
            for (seed, positions) in [(0, BATCH), (1, BATCH - 16)] {
                let batch = batch(t.feature_set, seed, positions);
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
    fn adaptive_dense_split_matches_reference() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for width in [160, FT_OUT] {
            let mut t = trainer(&ctx, Some(width), PartialGather::InterleavedTile)?;
            t.configure_speed(SpeedOptions {
                ft_dense_rows: Some(256),
                ..Default::default()
            })?;
            for (min, count) in [(1000, 128), (0, 256), (1000, 128)] {
                t.begin_dense_rows_superbatch();
                t.dense_rows.as_mut().unwrap().min_per_mille = Some(min);
                let input = batch(t.feature_set, 0, BATCH);
                t.step(&input.as_ref(), 1e-3, 0.0, LOSS)?;
                assert_eq!(t.dense_rows.as_ref().unwrap().count, count);
                let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
                let actual = t.ft_w_grad.to_host_vec(&t.stream)?;
                check(&t, &actual, &reference(&t, &input)?, &active);
                check_index(&t, &input)?;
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
            (256, PartialGather::Interleaved),
            (FT_OUT, PartialGather::Interleaved),
            (160, PartialGather::InterleavedTile),
            (FT_OUT, PartialGather::InterleavedTile),
        ]
        .map(|(width, gather)| (Some(width), gather))
        .into_iter()
        .chain([
            (None, PartialGather::Tile),
            (None, PartialGather::Row),
            (None, PartialGather::Interleaved),
            (None, PartialGather::InterleavedTile),
        ]) {
            let mut t = trainer(&ctx, width, gather)?;
            let base = second_block(t.feature_set) as u32;
            for (count, capacity) in [(128, None), (256, Some(64))] {
                t.configure_speed(SpeedOptions {
                    ft_dense_rows: Some(count),
                    ..Default::default()
                })?;
                if let (Some(rows), Some(dense)) = (capacity, &mut t.dense_rows) {
                    dense.capacity = rows;
                }
                for (seed, positions) in [(0, BATCH), (1, BATCH), (2, 208)] {
                    let batch = batch(t.feature_set, seed, positions);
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
                    assert!(features.contains(&0));
                    let used = dense
                        .compacted
                        .as_ref()
                        .unwrap()
                        .used
                        .to_host_vec(&t.stream)?[0] as usize;
                    assert_eq!(used > dense.capacity, capacity.is_some());
                    let moved = dense.factors[0].to_host_vec(&t.stream)?;
                    assert!(moved.iter().any(|&f| f != 0.0));
                    let threat = features.iter().position(|&f| f == base + 11).unwrap();
                    assert_eq!(threat >= chosen.pieces, width.is_some());
                    // The columns between the two halves of a partial-width row are computed too.
                    if let Some(width) = width.filter(|&width| width < FT_OUT) {
                        let products = dense.result.to_host_vec(&t.stream)?;
                        let row = &products[threat * FT_OUT..][..FT_OUT];
                        assert!(row[width / 2..FT_OUT / 2].iter().any(|&v| v != 0.0));
                    }
                }
            }
        }
        Ok(())
    }

    /// Each superbatch must act like a run whose fixed ratio is the one of the schedule, also when
    /// a resumed run starts in the middle.
    #[test]
    fn scheduled_keep_ratio_matches_fixed_runs() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, gather, ft_grad_keep_from_l1) in [
            (160, PartialGather::Tile, false),
            (FT_OUT, PartialGather::Tile, false),
            (160, PartialGather::Interleaved, true),
            (FT_OUT, PartialGather::InterleavedTile, true),
        ] {
            let options = SpeedOptions {
                ft_dense_rows: Some(128),
                ft_grad_keep_from_l1,
                ..Default::default()
            };
            let mut scheduled = trainer(&ctx, width, gather)?;
            let mut fixed = trainer(&ctx, width, gather)?;
            for (superbatches, first) in [(1..=4, 0.2), (3..=5, 0.2)] {
                scheduled.configure_ft_sampling(
                    "0.2,0.5@2,0.35@4,0.75@5".parse::<SuperbatchSchedule<f32>>()?,
                    7,
                )?;
                scheduled.configure_speed(options.clone())?;
                assert_eq!(scheduled.sampling.as_ref().unwrap().ratio(), first);
                for sb in superbatches {
                    let (ratio, rows) =
                        [(0.2, 128), (0.5, 192), (0.5, 192), (0.35, 192), (0.75, 256)][sb - 1];
                    scheduled.begin_ft_qat_superbatch(sb)?;
                    fixed.configure_ft_sampling(ratio, 7)?;
                    fixed.configure_speed(options.clone())?;
                    fixed.begin_ft_qat_superbatch(sb)?;
                    let dense = scheduled.dense_rows.as_ref().unwrap();
                    assert_eq!(dense.capacity, rows);
                    match &dense.compacted {
                        Some(rows) => assert_eq!(rows.gradients[0].len(), 256 * FT_OUT),
                        None => assert!(ft_grad_keep_from_l1),
                    }
                    assert_eq!(scheduled.sampling.as_ref().unwrap().ratio(), ratio);

                    for positions in [BATCH, 80] {
                        let batch = batch(scheduled.feature_set, sb, positions);
                        let mut runs = Vec::new();
                        for t in [&mut scheduled, &mut fixed] {
                            t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                            let dense = t.dense_rows.as_ref().unwrap();
                            let used = match (&dense.compacted, &t.kept_rows) {
                                (Some(rows), None) => &rows.used,
                                (None, Some(kept)) => &kept.used,
                                _ => panic!("one of them numbers the kept positions"),
                            };
                            assert!(used.to_host_vec(&t.stream)?[0] > 0);
                            runs.push((
                                t.sampling
                                    .as_ref()
                                    .unwrap()
                                    .gather_factors_for_test(&t.stream, batch.n_pos)?,
                                t.ws.ft_active_rows.to_host_vec(&t.stream)?,
                                t.ft_w_grad.to_host_vec(&t.stream)?,
                            ));
                        }
                        assert_eq!(runs[0].0, runs[1].0);
                        assert_eq!(runs[0].1, runs[1].1);
                        let real = scheduled.feature_set.ft_weight_len(FT_OUT);
                        let largest = runs[1].2.iter().fold(0.0_f32, |m, g| m.max(g.abs()));
                        let expected: Vec<_> = runs[1].2[..real]
                            .iter()
                            .map(|&g| [f64::from(g), 1e-5 * f64::from(largest)])
                            .collect();
                        check(&scheduled, &runs[0].2, &expected, &runs[0].1);
                    }
                }
            }
        }
        Ok(())
    }
}
