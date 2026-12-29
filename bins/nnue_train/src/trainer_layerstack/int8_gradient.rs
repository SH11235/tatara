//! Sums the sampled FT output gradient from an int8 copy with one scale per 128 columns of each
//! kept position.
use super::*;
use crate::fast_paths::FastPath;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Columns that share a scale; must match `ft_grad_i8_compact` and `ft_gather_interleaved_i8`.
const SLAB: usize = 128;

pub(super) struct Int8Gradient {
    /// Levels of the side to move and of the other side, in the same rows as the FP16 gradient.
    levels: [DeviceBuffer<i8>; 2],
    /// Sampling factor times the level size, indexed by [column slab][position].
    factors: DeviceBuffer<f32>,
}

impl Int8Gradient {
    pub(super) fn bytes(&self) -> usize {
        self.levels.iter().map(DeviceBuffer::len).sum::<usize>() + self.factors.len() * 4
    }
}

/// One warp per position, with room for both FP16 rows of each.
fn pack_config(b: usize, ft_out: usize) -> LaunchConfig {
    const SHARED_BYTES: usize = 32 << 10;
    let position_bytes = 2 * ft_out * size_of::<f16>();
    let positions = (SHARED_BYTES / position_bytes).clamp(1, 8);
    LaunchConfig {
        grid_dim: (b.div_ceil(positions) as u32, 1, 1),
        block_dim: (32 * positions as u32, 1, 1),
        shared_mem_bytes: (positions * position_bytes) as u32,
    }
}

impl GpuTrainer {
    /// Replaces an automatically chosen gather that reads each perspective separately while the
    /// int8 gather is `requested` and supported, and restores it otherwise.
    pub(super) fn fit_gather_to_int8(&mut self, requested: bool) -> Result<()> {
        let Some(automatic) = self.auto_separate_gather else {
            return Ok(());
        };
        let int8 = requested && self.reject_unmet_path(FastPath::FtGradGatherI8).is_ok();
        let layout = if int8 {
            PartialGather::InterleavedTile
        } else {
            automatic
        };
        if layout != self.partial_gather {
            self.set_gather(layout)?;
        }
        Ok(())
    }

    pub(crate) fn int8_gather_note(&self) -> Option<String> {
        self.int8_gradient.as_ref().map(|int8| {
            // The automatic choice that this gather replaces needs no second index.
            let index = self
                .stm_index
                .as_ref()
                .filter(|_| self.auto_separate_gather.is_some())
                .map_or(0, |index| 4 * (index.offsets.len() + index.positions.len()));
            format!(
                "FT gradient gather: int8, {:?} with {} columns per block, {} MiB of device memory",
                self.partial_gather,
                self.int8_gather_columns(),
                (int8.bytes() + index) >> 20
            )
        })
    }

    pub(super) fn new_int8_gradient(&self, requested: bool) -> Result<Option<Int8Gradient>> {
        if !requested {
            return Ok(None);
        }
        self.reject_unmet_path(FastPath::FtGradGatherI8)?;
        let (batch, stream) = (self.ws.len_batch, &self.stream);
        Ok(Some(Int8Gradient {
            levels: [
                DeviceBuffer::zeroed(stream, batch * self.ws.ft_out)?,
                DeviceBuffer::zeroed(stream, batch * self.ws.ft_out)?,
            ],
            factors: DeviceBuffer::zeroed(stream, batch * self.ws.ft_out.div_ceil(SLAB))?,
        }))
    }

    /// Block of the int8 gather: the threads of the FP16 gather, each with twice the columns.
    fn int8_gather_block(&self) -> GatherBlock {
        match self.partial_gather {
            PartialGather::InterleavedTile => self.gather_block,
            _ => GatherBlock {
                threads: 64,
                rows: 1,
            },
        }
    }

    pub(super) fn int8_gather_columns(&self) -> usize {
        2 * self.int8_gather_block().columns()
    }

    /// Rounds the gradients of the kept positions, and copies them for the matrix product of the
    /// dense rows unless they already are in consecutive rows. Call after `begin_dense_rows` has
    /// numbered the positions. The matrix product keeps reading FP16.
    pub(super) fn pack_int8_gradient(&self, b: usize) -> Result<()> {
        let (Some(int8), Some(sampling)) = (&self.int8_gradient, &self.sampling) else {
            return Ok(());
        };
        let [stm, nstm] = self.half_output_gradients();
        // The kernel uses the copy, its slots and the row count only when they exist.
        let copy = self.dense_rows.as_ref().and_then(|d| d.compacted.as_ref());
        let (rows, slots) = match copy {
            Some(copy) => (copy.gradients.each_ref(), &copy.slots),
            None => ([stm, nstm], &self.ws.ft_active_rows),
        };
        let kept = self.kept_rows.as_ref();
        let used = kept.map_or(&self.ws.ft_active_rows, |kept| &kept.used);
        // SAFETY: each warp reads one row of both perspectives, whose width is a multiple of
        // eight, and writes the levels of that row and the matrix row of its slot. At most `b`
        // rows are in use. Each slab of factors has len_batch slots, including on a short batch.
        unsafe {
            cuda_launch! {
                kernel: ft_grad_i8_compact, stream: self.stream, module: self.module,
                config: pack_config(b, self.ws.ft_out),
                args: [slice(stm), slice(nstm), slice(int8.levels[0]), slice(int8.levels[1]),
                       slice(self.gradient_row_factors(sampling)), slice(int8.factors), slice(rows[0]),
                       slice(rows[1]), slice(slots), slice(used), b as u32, self.ws.ft_out as u32,
                       u32::from(copy.is_some()), u32::from(kept.is_some()), self.ws.len_batch as u32]
            }
        }?;
        Ok(())
    }

    /// Gathers both perspectives into the real block. `stm` is the index of the side to move and
    /// the workspace holds that of the other side.
    pub(super) fn launch_int8_gather(
        &self,
        int8: &Int8Gradient,
        stm: &StmInverseIndex,
        scale: f32,
    ) -> Result<()> {
        let ws = &self.ws;
        let rows = ws.ft_out;
        let window = self.ft_window_rows();
        // The kernel reads the window's mask only when it exists.
        let window_rows = window.unwrap_or(&ws.ft_active_rows);
        let block = self.int8_gather_block();
        let columns = self.int8_gather_columns();
        let tile = self.partial_gather == PartialGather::InterleavedTile;
        let base = self.feature_set.piece_rows();
        for (first, count, width) in [
            (0, base, rows),
            (
                base,
                self.feature_set.threat_dims(),
                self.feature_set.threat_width(rows),
            ),
        ] {
            if count == 0 {
                continue;
            }
            let tiles = width.div_ceil(columns);
            let grid_dim = if tile {
                (count.div_ceil(block.rows) as u32, tiles as u32, 1)
            } else {
                (u32::try_from(count * tiles)?, 1, 1)
            };
            // SAFETY: both indices address gradient rows of kept positions of the same batch, whose
            // levels are written. Each launch owns its section of the packed real block in aligned words of
            // four columns that do not cross the middle of a row, and the masks cover every row.
            unsafe {
                cuda_launch! {
                    kernel: ft_gather_interleaved_i8, stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim,
                        block_dim: ((block.threads / block.rows) as u32, block.rows as u32, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [slice(int8.levels[0]), slice(stm.positions), slice(stm.offsets),
                           slice(int8.levels[1]), slice(ws.feat_positions), slice(ws.feat_offsets),
                           slice(self.ft_w_grad), slice(ws.ft_active_rows), slice(int8.factors),
                           slice(window_rows), first as u32, count as u32, rows as u32,
                           width as u32, scale, u32::from(window.is_some()), u32::from(tile), ws.len_batch as u32]
                }
            }?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::dense_rows::tests::{BATCH, FT_OUT, LOSS, batch, check_index, reference, trainer};
    use super::*;
    use nnue_train::experiment::SpeedOptions;

    fn options(dense_rows: Option<usize>, from_l1: bool, int8: bool) -> SpeedOptions {
        SpeedOptions {
            ft_grad_keep_norm_in_post: true,
            ft_dense_rows: dense_rows,
            ft_grad_keep_from_l1: from_l1,
            ft_grad_gather_i8: int8,
            ..Default::default()
        }
    }

    fn inverse_scale(positions: usize) -> f32 {
        1.0 / (FT_DFT_FP16_BASE_SCALE * positions as f32)
    }

    /// The gradient of the real rows in use, all others zero.
    fn active_gradient(t: &GpuTrainer) -> Result<Vec<f32>> {
        let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
        let mut gradient = t.ft_w_grad.to_host_vec(&t.stream)?;
        gradient.truncate(t.feature_set.ft_weight_len(FT_OUT));
        for (row, _) in active.iter().enumerate().filter(|(_, used)| **used == 0) {
            let (start, width) = t.feature_set.ft_row_layout(row, FT_OUT);
            gradient[start..start + width].fill(0.0);
        }
        Ok(gradient)
    }

    /// Checks the levels and factors of the last `pack_int8_gradient` of `b` positions, and the
    /// matrix copy of the kept ones. Returns the levels, the factors and how many positions were
    /// kept.
    fn check_levels(t: &GpuTrainer, b: usize) -> Result<([Vec<i8>; 2], Vec<f32>, usize)> {
        let stream = &t.stream;
        let int8 = t.int8_gradient.as_ref().unwrap();
        let read = |buffers: [&DeviceBuffer<f16>; 2]| -> Result<[Vec<f16>; 2]> {
            Ok([
                buffers[0].to_host_vec(stream)?,
                buffers[1].to_host_vec(stream)?,
            ])
        };
        let gradients = read(t.half_output_gradients())?;
        let copy = t.dense_rows.as_ref().and_then(|d| d.compacted.as_ref());
        let matrix = copy
            .map(|d| -> Result<_> {
                let rows = read([&d.gradients[0], &d.gradients[1]])?;
                Ok((rows, d.slots.to_host_vec(stream)?))
            })
            .transpose()?;
        let levels = [
            int8.levels[0].to_host_vec(stream)?,
            int8.levels[1].to_host_vec(stream)?,
        ];
        let factors = int8.factors.to_host_vec(stream)?;
        let sampled = t.gradient_row_factors(t.sampling.as_ref().unwrap());
        let sampled = sampled.to_host_vec(stream)?;
        let rows = match &t.kept_rows {
            Some(rows) => rows.used.to_host_vec(stream)?[0] as usize,
            None => b,
        };
        let mut kept = 0;
        for p in (0..rows).filter(|&p| sampled[p] != 0.0) {
            kept += 1;
            let row = p * FT_OUT..(p + 1) * FT_OUT;
            let values = || gradients.iter().flat_map(|g| &g[row.clone()]);
            let finite = values().all(|g| g.is_finite());
            for slab in 0..FT_OUT.div_ceil(SLAB) {
                let range = row.start + slab * SLAB..row.end.min(row.start + (slab + 1) * SLAB);
                let values = || gradients.iter().flat_map(|g| &g[range.clone()]);
                let maximum = values().fold(0.0_f32, |m, &g| m.max((g as f32).abs()));
                let expected = if finite {
                    sampled[p] * (maximum / 127.0)
                } else {
                    f32::NAN
                };
                assert_eq!(factors[slab * BATCH + p].is_nan(), !finite, "row {p}");
                assert!(!finite || (factors[slab * BATCH + p] - expected).abs() <= 1e-6 * expected);
                let packed = levels.iter().flat_map(|side| &side[range.clone()]);
                for (&level, &g) in packed.zip(values()) {
                    let exact = if finite && maximum > 0.0 {
                        f64::from(g as f32) * 127.0 / f64::from(maximum)
                    } else {
                        0.0
                    };
                    assert!(
                        (f64::from(level) - exact).abs() <= 0.5001,
                        "{level} {exact}"
                    );
                }
            }
            if let Some((rows, slots)) = &matrix
                && slots[p] != u32::MAX
            {
                let slot = slots[p] as usize * FT_OUT;
                for (copy, gradient) in rows.iter().zip(&gradients) {
                    let bits = |side: &[f16]| side.iter().map(|g| g.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&copy[slot..slot + FT_OUT]),
                        bits(&gradient[row.clone()])
                    );
                }
            }
        }
        Ok((levels, factors, kept))
    }

    /// The gradient from the levels and the inverse indices, and the sum of the magnitudes.
    fn level_sums(
        t: &GpuTrainer,
        levels: &[Vec<i8>; 2],
        factors: &[f32],
        scale: f32,
    ) -> Result<Vec<[f64; 2]>> {
        let stm = t.stm_index.as_ref().unwrap();
        let mut sums = vec![[0.0; 2]; t.feature_set.ft_weight_len(FT_OUT)];
        for (levels, offsets, positions) in [
            (&levels[0], &stm.offsets, &stm.positions),
            (&levels[1], &t.ws.feat_offsets, &t.ws.feat_positions),
        ] {
            let offsets = offsets.to_host_vec(&t.stream)?;
            let positions = positions.to_host_vec(&t.stream)?;
            for row in 0..t.feature_set.ft_in() {
                let (start, width) = t.feature_set.ft_row_layout(row, FT_OUT);
                for &p in &positions[offsets[row] as usize..offsets[row + 1] as usize] {
                    let p = p as usize;
                    for c in 0..width {
                        let shift = if c < width / 2 {
                            0
                        } else {
                            (FT_OUT - width) / 2
                        };
                        let factor =
                            f64::from(factors[(c + shift) / SLAB * BATCH + p]) * f64::from(scale);
                        let value = f64::from(levels[p * FT_OUT + c + shift]) * factor;
                        let cell = &mut sums[start + c];
                        *cell = [cell[0] + value, cell[1] + value.abs()];
                    }
                }
            }
        }
        Ok(sums)
    }

    fn relative_error(actual: &[f32], expected: &[f32]) -> f64 {
        let square = |x: f64| x * x;
        let (error, norm) = actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0), |(e, n), (&a, &b)| {
                let (a, b) = (f64::from(a), f64::from(b));
                (e + square(a - b), n + square(b))
            });
        (error / norm).sqrt()
    }

    const UNUSED: f16 = f16::from_bits(0x4700);

    /// Limits the matrix to `capacity` rows and fills the copied gradients with `UNUSED`.
    fn shrink_matrix(t: &mut GpuTrainer, capacity: usize) -> Result<()> {
        let dense = t.dense_rows.as_mut().unwrap();
        dense.capacity = capacity;
        for copy in &mut dense.compacted.as_mut().unwrap().gradients {
            assert!(copy.len() > capacity * FT_OUT);
            copy.copy_from_host(&t.stream, &vec![UNUSED; copy.len()])?;
        }
        Ok(())
    }

    /// Checks a step after `shrink_matrix` that kept more positions than the matrix has rows: the
    /// others are not copied, and every reference counts once, in the matrix or in the index.
    fn check_overflow(
        t: &GpuTrainer,
        batch: &BatchDataOwned,
        kept: usize,
        actual: &[f32],
    ) -> Result<()> {
        let dense = t.dense_rows.as_ref().unwrap();
        let copy = dense.compacted.as_ref().unwrap();
        assert!(kept > dense.capacity);
        let mut slots = copy.slots.to_host_vec(&t.stream)?;
        slots.truncate(batch.n_pos);
        slots.retain(|&slot| slot != u32::MAX);
        slots.sort_unstable();
        assert!(slots.into_iter().eq(0..dense.capacity as u32));
        for gradients in &copy.gradients {
            let gradients = gradients.to_host_vec(&t.stream)?;
            let rest = &gradients[dense.capacity * FT_OUT..];
            assert!(rest.iter().all(|g| g.to_bits() == UNUSED.to_bits()));
        }
        check_index(t, batch)?;
        let expected: Vec<f32> = reference(t, batch)?.iter().map(|e| e[0] as f32).collect();
        let error = relative_error(actual, &expected);
        assert!(error < 0.02, "{error}");
        Ok(())
    }

    #[test]
    fn int8_gather_matches_levels_and_stays_close_to_fp16() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, gather) in [
            (160, PartialGather::Interleaved),
            (160, PartialGather::InterleavedTile),
            (FT_OUT, PartialGather::Interleaved),
            (FT_OUT, PartialGather::InterleavedTile),
        ]
        .map(|(width, gather)| (Some(width), gather))
        .into_iter()
        .chain([
            (None, PartialGather::Interleaved),
            (None, PartialGather::InterleavedTile),
        ]) {
            let mut t = trainer(&ctx, width, gather)?;
            let shapes: &[(usize, usize)] = match gather {
                PartialGather::InterleavedTile => &[(128, 1), (64, 2), (32, 1)],
                _ => &[(128, 1)],
            };
            for ((dense_rows, from_l1, capacity), &(threads, rows)) in [
                (None, false, None),
                (Some(256), false, None),
                (Some(256), false, Some(64)),
                (None, true, None),
                (Some(256), true, None),
            ]
            .into_iter()
            .flat_map(|options| shapes.iter().map(move |shape| (options, shape)))
            {
                t.gather_block = GatherBlock { threads, rows };
                t.configure_speed(options(dense_rows, from_l1, true))?;
                if let Some(capacity) = capacity {
                    shrink_matrix(&mut t, capacity)?;
                }
                assert_eq!(t.inline_ft_norm_parts().is_some(), !from_l1);
                assert_eq!(t.kept_rows.is_some(), from_l1);
                assert_eq!(
                    t.int8_gradient.as_ref().unwrap().bytes(),
                    2 * BATCH * FT_OUT + 4 * BATCH * FT_OUT.div_ceil(SLAB)
                );
                for (seed, positions) in [(0, BATCH), (1, BATCH - 16)] {
                    let batch = batch(t.feature_set, seed, positions);
                    t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                    let scale = inverse_scale(batch.n_pos);
                    let (levels, factors, kept) = check_levels(&t, batch.n_pos)?;
                    assert!(kept > BATCH / 4);
                    let actual = active_gradient(&t)?;
                    if capacity.is_some() {
                        check_overflow(&t, &batch, kept, &actual)?;
                    }
                    let stm = t.stm_index.as_ref().unwrap();

                    // The step used the levels: gathering them again gives the same bits.
                    let int8 = t.int8_gradient.as_ref().unwrap();
                    t.launch_int8_gather(int8, stm, scale)?;
                    let sparse = active_gradient(&t)?;
                    t.add_dense_rows(scale)?;
                    assert_eq!(active_gradient(&t)?, actual);
                    let sums = level_sums(&t, &levels, &factors, scale)?;
                    for (i, (&a, [e, magnitude])) in sparse.iter().zip(&sums).enumerate() {
                        let a = f64::from(a);
                        assert!((a - e).abs() <= 1e-5 * magnitude, "cell {i}: {a} {e}");
                    }

                    t.launch_ft_gather_interleaved_tile(stm, scale)?;
                    let sparse_fp16 = active_gradient(&t)?;
                    t.add_dense_rows(scale)?;
                    let error = relative_error(&actual, &active_gradient(&t)?);
                    let sparse_error = relative_error(&sparse, &sparse_fp16);
                    println!(
                        "threat width {width:?}, {gather:?} {threads}x{rows}, dense rows {dense_rows:?}, matrix rows {capacity:?}, from L1 {from_l1}: relative error {error:.5}, without dense rows {sparse_error:.5}"
                    );
                    assert!((1e-4..0.02).contains(&sparse_error), "{sparse_error}");
                    assert!((1e-5..0.02).contains(&error), "{error}");
                }
            }
        }
        Ok(())
    }

    /// Rows with only zeros, with the largest FP16 value, with only subnormal values, with their
    /// maximum in one perspective, and with non-finite values.
    #[test]
    fn int8_levels_of_unusual_rows() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (width, gather, from_l1) in [
            (Some(160), PartialGather::Interleaved, false),
            (Some(160), PartialGather::InterleavedTile, false),
            (Some(160), PartialGather::Interleaved, true),
            (Some(160), PartialGather::InterleavedTile, true),
            (None, PartialGather::InterleavedTile, false),
            (None, PartialGather::Interleaved, true),
        ] {
            let mut t = trainer(&ctx, width, gather)?;
            t.configure_speed(options(None, from_l1, true))?;
            let batch = batch(t.feature_set, 0, BATCH);
            t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
            let sampled = t
                .sampling
                .as_ref()
                .unwrap()
                .factors
                .to_host_vec(&t.stream)?;
            let slots = t
                .kept_rows
                .as_ref()
                .map(|kept| kept.slots.to_host_vec(&t.stream))
                .transpose()?;
            // Gradient rows of kept positions with features.
            let kept: Vec<usize> = (0..batch.n_pos)
                .filter(|&p| sampled[p] != 0.0 && batch.nnz[p] > 0)
                .map(|p| slots.as_ref().map_or(p, |slots| slots[p] as usize))
                .collect();
            let [stm, nstm] = t.half_output_gradients();
            let mut sides = [stm.to_host_vec(&t.stream)?, nstm.to_host_vec(&t.stream)?];
            let mut set = |p: usize, side: usize, values: &dyn Fn(usize) -> f32| {
                for (c, g) in sides[side][p * FT_OUT..][..FT_OUT].iter_mut().enumerate() {
                    *g = values(c) as f16;
                }
            };
            for side in 0..2 {
                set(kept[0], side, &|_| 0.0);
                set(kept[1], side, &|c| [65504.0, -65504.0, 1.0, 0.0][c % 4]);
                set(kept[2], side, &|c| (c % 3) as f32 * 5.9604645e-8);
                set(kept[3], side, &|c| (c % 7) as f32);
            }
            set(kept[3], 1, &|c| if c == FT_OUT - 1 { -900.0 } else { 0.0 });
            let scale = inverse_scale(batch.n_pos);
            for bad in [
                None,
                Some(f32::NAN),
                Some(f32::INFINITY),
                Some(-f32::INFINITY),
            ] {
                let mut sides = sides.clone();
                if let Some(value) = bad {
                    sides[1][kept[4] * FT_OUT + FT_OUT - 2] = value as f16;
                }
                for (buffer, side) in [&mut t.ws.dft_stm_out_h, &mut t.ws.dft_nstm_out_h]
                    .into_iter()
                    .zip(&sides)
                {
                    buffer.as_mut().unwrap().copy_from_host(&t.stream, side)?;
                }
                t.pack_int8_gradient(batch.n_pos)?;
                let (levels, factors, _) = check_levels(&t, batch.n_pos)?;
                assert_eq!(factors[kept[0]], 0.0);
                let int8 = t.int8_gradient.as_ref().unwrap();
                t.launch_int8_gather(int8, t.stm_index.as_ref().unwrap(), scale)?;
                let sums = level_sums(&t, &levels, &factors, scale)?;
                let mut non_finite = 0;
                for (&a, [e, magnitude]) in active_gradient(&t)?.iter().zip(&sums) {
                    assert_eq!(a.is_nan(), e.is_nan());
                    non_finite += usize::from(a.is_nan());
                    assert!(a.is_nan() || (f64::from(a) - e).abs() <= 1e-5 * magnitude);
                }
                assert_eq!(non_finite > 0, bad.is_some());
                assert!(non_finite < sums.len() / 10);

                // Rows that end inside a block leave the rows after them alone.
                let int8 = t.int8_gradient.as_mut().unwrap();
                int8.factors
                    .copy_from_host(&t.stream, &vec![-1.0; BATCH * FT_OUT.div_ceil(SLAB)])?;
                let short = batch.n_pos - 19;
                t.pack_int8_gradient(short)?;
                let (.., kept) = check_levels(&t, short)?;
                let end = if from_l1 { kept } else { short };
                assert!(end < BATCH);
                let int8 = t.int8_gradient.as_ref().unwrap();
                let factors = int8.factors.to_host_vec(&t.stream)?;
                for slab in factors.chunks_exact(BATCH) {
                    assert!(slab[end..].iter().all(|&f| f == -1.0));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn int8_gather_replaces_an_automatic_separate_gather() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for automatic in [PartialGather::Tile, PartialGather::Row] {
            let mut t = trainer(&ctx, 160, automatic)?;
            t.auto_separate_gather = Some(automatic);
            for (int8, expected) in [
                (true, PartialGather::InterleavedTile),
                (false, automatic),
                (true, PartialGather::InterleavedTile),
            ] {
                t.configure_speed(options(None, false, int8))?;
                assert_eq!(t.partial_gather, expected);
                assert_eq!(t.stm_index.is_some(), int8);
                assert_eq!(t.int8_gather_note().is_some(), int8);
                let batch = batch(t.feature_set, 0, BATCH);
                assert!(t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?.is_finite());
            }
            // Without sampling the option is rejected and the gather stays.
            t.configure_speed(options(None, false, false))?;
            t.configure_ft_sampling(1.0, 7)?;
            assert!(t.configure_speed(options(None, false, true)).is_err());
            assert_eq!(t.partial_gather, automatic);
        }
        Ok(())
    }

    #[test]
    fn a_failed_gather_switch_can_be_retried() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        let mut t = trainer(&ctx, 160, PartialGather::Tile)?;
        t.auto_separate_gather = Some(PartialGather::Tile);
        let max_active = std::mem::replace(&mut t.ws.max_active, 1 << 34);
        let error = t.configure_speed(options(None, false, true)).unwrap_err();
        assert!(gpu_runtime::is_out_of_memory(error.as_ref()), "{error}");
        assert_eq!(t.partial_gather, PartialGather::Tile);
        assert!(t.stm_index.is_none() && t.int8_gather_note().is_none());

        t.ws.max_active = max_active;
        t.configure_speed(options(None, false, true))?;
        assert_eq!(t.partial_gather, PartialGather::InterleavedTile);
        assert!(t.stm_index.is_some() && t.int8_gather_note().is_some());
        let batch = batch(t.feature_set, 0, BATCH);
        assert!(t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?.is_finite());
        Ok(())
    }

    #[test]
    fn int8_gather_rejects_unsupported_settings() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        let mut t = trainer(&ctx, 160, PartialGather::Tile)?;
        let error = t.configure_speed(options(None, false, true)).unwrap_err();
        assert!(error.to_string().contains("TATARA_PARTIAL_GATHER"));
        t.configure_speed(options(None, false, false))?;
        t.force_gather_for_test(PartialGather::Interleaved)?;
        t.configure_ft_sampling(1.0, 7)?;
        let int8 = SpeedOptions {
            ft_grad_gather_i8: true,
            ..Default::default()
        };
        let error = t.configure_speed(int8).unwrap_err();
        assert!(error.to_string().contains("--ft-grad-keep below 1"));
        assert!(t.int8_gradient.is_none());
        Ok(())
    }
}
