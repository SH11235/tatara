//! FT weight updates that sum the gradient and apply it one tile of adjacent columns at a time, so
//! that the gradient needs a buffer of one tile instead of the size of the weight table.
//!
//! A step only copies its kept positions into a store. The update then builds one inverse index
//! over the store and runs gather, factorizer reduction and optimizer for each tile in turn. Every
//! one of these passes treats the columns independently.
use super::speed::reject_unmet;
use super::*;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Kernel parameter; must match `FtColumnTile` in `native_kernels.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct FtColumnTile {
    pub(super) begin: u32,
    pub(super) columns: u32,
    pub(super) gradient_row: u32,
}

const _: () = assert!(std::mem::size_of::<FtColumnTile>() == 12);

/// Piece or Threat rows, which have their own packed width. In the tile buffer the shared
/// factorizer rows follow the real rows in the order of their optimizer ranges.
struct Section {
    /// First real row and number of real rows.
    first: usize,
    real: usize,
    width: usize,
    /// Members of each shared row, as real rows of this section.
    offsets: DeviceBuffer<u32>,
    members: DeviceBuffer<u32>,
    /// `(position in the optimizer's list of packed ranges, first row in the tile buffer)`.
    ranges: Vec<(usize, usize)>,
}

impl Section {
    fn shared(&self) -> usize {
        self.offsets.len() - 1
    }
}

/// The kept positions of the steps that the next update covers.
struct Store {
    /// Positions of these steps before sampling, an upper bound of the used store rows.
    positions: usize,
    /// Gradient scale of the first step; `factors` are relative to it.
    scale: f32,
    factors: DeviceBuffer<f32>,
    /// Active features per store row; zero for the unused rows.
    counts: DeviceBuffer<i32>,
    /// Occurrences of each feature per perspective, without the dense rows.
    feature_counts: [DeviceBuffer<u32>; 2],
    /// Positions that found the store full since the last check.
    dropped: DeviceBuffer<u32>,
}

pub(super) struct FtUpdateTiles {
    columns: usize,
    store: Store,
    index_offsets: [DeviceBuffer<u32>; 2],
    index_positions: [DeviceBuffer<u32>; 2],
    pub(super) gradient: DeviceBuffer<f32>,
    sections: Vec<Section>,
    /// Kernel launches of the latest update's tile loop.
    launches: usize,
}

/// One tile of a section, as the optimizer launches see it.
#[derive(Clone, Copy)]
pub(super) struct TileUpdate {
    section: usize,
    begin: usize,
    pub(super) columns: usize,
}

/// Store rows for `steps` steps: the expected number of kept positions plus eight times the
/// largest possible standard deviation. A position is kept with a probability of at least 0.05.
pub(super) fn store_rows(batch: usize, ratio: f32, steps: usize) -> usize {
    let positions = batch * steps;
    let expected = (positions as f64 * f64::from(ratio).max(0.05)).ceil() as usize;
    let margin = (4.0 * (positions as f64).sqrt()).ceil() as usize;
    (expected + margin).min(positions).next_multiple_of(64)
}

fn tiles(width: usize, columns: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..width)
        .step_by(columns)
        .map(move |begin| (begin, columns.min(width - begin)))
}

fn gather_config(rows: usize, columns: usize) -> (LaunchConfig, u32) {
    const THREADS: usize = 128;
    let lanes = (columns / 2).next_power_of_two().min(THREADS);
    let blocks = columns.div_ceil(2 * lanes) * rows.div_ceil(THREADS / lanes);
    let config = LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (THREADS as u32, 1, 1),
        shared_mem_bytes: 0,
    };
    (config, lanes as u32)
}

impl GpuTrainer {
    /// Call after the dense rows are configured. `dense_rows_requested` is also true if their own
    /// conditions were not met.
    pub(super) fn new_ft_update_tiles(
        &self,
        columns: usize,
        dense_rows_requested: bool,
    ) -> Result<Option<FtUpdateTiles>> {
        if columns == 0 {
            return Ok(None);
        }
        let rows = self.ws.ft_out;
        let packed_output = self.partial_threat()
            && self.partial_fold == PartialFold::Fused
            && self.partial_ft_w_h.is_some()
            && self.partial_ft_virtual_rows.is_some();
        reject_unmet(&[
            (
                columns.is_multiple_of(64) && columns <= rows,
                "--ft-update-tile-columns must be a multiple of 64 up to --ft-out",
            ),
            (
                packed_output && dense_rows_requested,
                "--ft-update-tile-columns requires --ft-dense-rows, --ft-fp16, --ft-factorize, and a Threat profile with a partial --threat-width, --ft-i8-clamp or --threat-square-factorize",
            ),
            (
                self.pair_rows.is_none(),
                "--ft-update-tile-columns conflicts with --ft-pair-rows",
            ),
        ])?;
        let Some(dense) = &self.dense_rows else {
            // The unmet conditions of --ft-dense-rows are already reported.
            return Ok(None);
        };
        let (spec, stream) = (self.feature_set, &self.stream);
        let (base, threats) = (spec.base_ft_in(), spec.threat_dims());
        let table = |offsets: Vec<u32>, members: Vec<u32>| -> Result<_> {
            Ok((
                DeviceBuffer::from_host(stream, &offsets)?,
                DeviceBuffer::from_host(stream, &members)?,
            ))
        };
        let append = |offsets: &mut Vec<u32>,
                      members: &mut Vec<u32>,
                      extra: &Option<FtFactorTables>|
         -> Result<()> {
            if let Some(extra) = extra {
                let start = members.len() as u32;
                let more = extra.offsets.to_host_vec(stream)?;
                offsets.extend(more[1..].iter().map(|offset| offset + start));
                members.extend(extra.members.to_host_vec(stream)?);
            }
            Ok(())
        };
        let inputs = spec.piece_inputs();
        let (mut offsets, mut members) = (vec![0], Vec::with_capacity(base));
        for piece in 0..inputs {
            members.extend((piece..base).step_by(inputs).map(|row| row as u32));
            offsets.push(members.len() as u32);
        }
        append(&mut offsets, &mut members, &self.king_regions)?;
        let (offsets, members) = table(offsets, members)?;
        let pieces = Section {
            first: 0,
            real: base,
            width: rows,
            offsets,
            members,
            ranges: vec![(0, base), (3, base + inputs), (4, 0)],
        };
        let mut offsets = self.threat_pair_starts.to_host_vec(stream)?;
        let pairs = offsets.len() - 1;
        let mut members = (0..threats as u32).collect();
        append(&mut offsets, &mut members, &self.threat_squares)?;
        let (offsets, members) = table(offsets, members)?;
        let threat = Section {
            first: base,
            real: threats,
            width: spec.threat_width(rows),
            offsets,
            members,
            ranges: vec![(1, threats), (2, threats + pairs), (5, 0)],
        };
        let sections = vec![pieces, threat];
        let cells = sections
            .iter()
            .map(|s| (s.real + s.shared()) * columns.min(s.width))
            .max();
        let (features, capacity) = (self.ws.ft_in, dense.capacity);
        let index = capacity * self.ws.max_active;
        Ok(Some(FtUpdateTiles {
            columns,
            store: Store {
                positions: 0,
                scale: 0.0,
                factors: DeviceBuffer::zeroed(stream, capacity)?,
                counts: DeviceBuffer::zeroed(stream, capacity)?,
                feature_counts: [
                    DeviceBuffer::zeroed(stream, features)?,
                    DeviceBuffer::zeroed(stream, features)?,
                ],
                dropped: DeviceBuffer::zeroed(stream, 1)?,
            },
            index_offsets: [
                DeviceBuffer::zeroed(stream, features + 1)?,
                DeviceBuffer::zeroed(stream, features + 1)?,
            ],
            index_positions: [
                DeviceBuffer::zeroed(stream, index)?,
                DeviceBuffer::zeroed(stream, index)?,
            ],
            gradient: DeviceBuffer::zeroed(stream, cells.expect("two sections"))?,
            sections,
            launches: 0,
        }))
    }

    /// Startup description of the tiles, their launches and their buffers.
    pub(super) fn ft_update_tiles_note(&self) -> Option<String> {
        let state = self.ft_update_tiles.as_ref()?;
        let dense = self.dense_rows.as_ref()?;
        let counts = |s: &Section| {
            let loops = tiles(s.width, state.columns).count();
            let ranges = s.ranges.iter().filter(|r| self.has_ft_range(r.0)).count();
            (loops, loops * (2 + ranges))
        };
        let (piece, threat) = (counts(&state.sections[0]), counts(&state.sections[1]));
        let store = 2 * dense.capacity * (self.ws.ft_out * 2 + dense.count * 2)
            + dense.capacity * (8 + 4 * 4 * self.ws.max_active);
        let mib = |bytes: usize| bytes as f64 / f64::from(1 << 20);
        Some(format!(
            "FT update in tiles of {} columns: {} piece and {} Threat tiles, {} launches per \
             update; {:.0} MiB tile gradient instead of {:.0} MiB, {:.0} MiB for {} kept positions",
            state.columns,
            piece.0,
            threat.0,
            piece.1 + threat.1,
            mib(state.gradient.len() * 4),
            mib(self.ft_w.len() * 4),
            mib(store),
            dense.capacity,
        ))
    }

    fn has_ft_range(&self, range: usize) -> bool {
        match range {
            2 => self.threat_squares.is_some(),
            3 => self.king_regions.is_some(),
            _ => true,
        }
    }

    /// Adds the kept positions of this step to the store. `scale` turns the FP16 output gradients
    /// into the gradient of the batch mean.
    pub(super) fn store_kept_positions(&mut self, b: usize, scale: f32) -> Result<()> {
        let first = !self.ft_window_is_open();
        let state = self.ft_update_tiles.as_mut().ok_or("no FT update tiles")?;
        if first {
            state.store.positions = 0;
            state.store.scale = scale;
        }
        state.store.positions += b;
        let store = &self
            .ft_update_tiles
            .as_ref()
            .ok_or("no FT update tiles")?
            .store;
        let relative = scale / store.scale;
        let dense = self.dense_rows.as_ref().ok_or("no dense rows")?;
        let sampling = self.sampling.as_ref().ok_or("no sampled positions")?;
        let chosen = dense.chosen.as_ref().ok_or("no chosen rows")?;
        if first {
            memset_zero(&self.stream, &dense.used)?;
            memset_zero(&self.stream, &store.counts)?;
            for side in 0..2 {
                memset_zero(&self.stream, &store.feature_counts[side])?;
                memset_zero(&self.stream, &dense.factors[side])?;
            }
        }
        if let Some(window) = &self.ft_interval {
            if first {
                memset_zero(&self.stream, &window.rows)?;
            }
            self.merge_rows(&window.rows, &self.ws.ft_active_rows)?;
        }
        // SAFETY: the counter hands each kept position its own row below `capacity`, the length of
        // `factors` and `counts`; the other positions get no row.
        unsafe {
            cuda_launch! {
                kernel: ft_kept_rows_slots, stream: self.stream, module: self.module, config: cfg_1d(b),
                args: [slice(sampling.factors), slice(self.gather_counts()), slice(dense.slots),
                       slice(dense.used), slice(store.dropped), slice(store.factors),
                       slice(store.counts), b as u32, dense.capacity as u32, relative]
            }
        }?;
        self.launch_dense_rows_compact(dense, b)?;
        for (side, indices) in [&self.ws.stm_idx_dev, &self.ws.nstm_idx_dev]
            .into_iter()
            .enumerate()
        {
            // SAFETY: each thread writes its own entry of its position's store row; the matrix has
            // a row for every store row and a column for every chosen feature.
            unsafe {
                cuda_launch! {
                    kernel: ft_kept_rows_split, stream: self.stream, module: self.module,
                    config: cfg_1d(b * self.ws.max_active),
                    args: [slice(indices), slice(self.gather_counts()), slice(chosen.columns),
                           slice(dense.slots), slice(sampling.factors), slice(dense.lists[side]),
                           slice(store.feature_counts[side]), slice(dense.factors[side]), b as u32,
                           self.ws.max_active as u32, dense.count as u32, self.ws.ft_in as u32,
                           relative]
                }
            }?;
        }
        Ok(())
    }

    /// Applies the gradient of the stored positions to the FT weights, tile by tile.
    pub(super) fn launch_tiled_ft_update(
        &mut self,
        ft_out: usize,
        norm_lr: f32,
        step: FtFusedStep,
    ) -> Result<()> {
        if let Some(window) = &self.ft_interval {
            self.merge_rows(&self.ws.ft_active_rows, &window.rows)?;
        }
        let state = self.ft_update_tiles.as_ref().ok_or("no FT update tiles")?;
        let dense = self.dense_rows.as_ref().ok_or("no dense rows")?;
        let used = state.store.positions.min(dense.capacity);
        for side in 0..2 {
            let offsets = &state.index_offsets[side];
            self.launch_feature_offsets(&state.store.feature_counts[side], offsets)?;
            memset_zero(&self.stream, &self.ws.feat_write_ctr)?;
            // SAFETY: the offsets count the listed features of the same store rows, and
            // `index_positions` has room for every list entry.
            unsafe {
                cuda_launch! {
                    kernel: scatter_positions, stream: self.stream, module: self.module,
                    config: cfg_1d(used * self.ws.max_active),
                    args: [slice(dense.lists[side]), slice(state.store.counts), slice(offsets),
                           slice(self.ws.feat_write_ctr), slice(state.index_positions[side]),
                           used as u32, self.ws.max_active as u32, self.ws.ft_in as u32]
                }
            }?;
        }
        self.launch_dense_products(dense, state.store.scale, used.next_multiple_of(64))?;
        let columns = state.columns;
        let plan: Vec<TileUpdate> = state
            .sections
            .iter()
            .enumerate()
            .flat_map(|(section, s)| {
                tiles(s.width, columns).map(move |(begin, columns)| TileUpdate {
                    section,
                    begin,
                    columns,
                })
            })
            .collect();
        let mut launches = 0;
        for tile in plan {
            self.launch_tile_gradient(tile)?;
            launches += 2 + self.launch_ft_ranges(ft_out, norm_lr, step, Some(tile))?;
        }
        if let Some(state) = &mut self.ft_update_tiles {
            state.launches = launches;
        }
        Ok(())
    }

    /// Fills the tile buffer with the gradients of the real rows and then of the shared rows.
    fn launch_tile_gradient(&self, tile: TileUpdate) -> Result<()> {
        let state = self.ft_update_tiles.as_ref().ok_or("no FT update tiles")?;
        let dense = self.dense_rows.as_ref().ok_or("no dense rows")?;
        let chosen = dense.chosen.as_ref().ok_or("no chosen rows")?;
        let section = &state.sections[tile.section];
        let (config, lanes) = gather_config(section.real, tile.columns);
        let shape = FtColumnTile {
            begin: tile.begin as u32,
            columns: tile.columns as u32,
            gradient_row: 0,
        };
        // SAFETY: both indices address rows of the compact gradients and factors, each thread
        // owns two columns of one real row, and the buffer holds all rows of the section.
        unsafe {
            cuda_launch! {
                kernel: ft_tile_gather, stream: self.stream, module: self.module, config: config,
                args: [slice(dense.gradients[0]), slice(state.index_positions[0]),
                       slice(state.index_offsets[0]), slice(dense.gradients[1]),
                       slice(state.index_positions[1]), slice(state.index_offsets[1]),
                       slice(state.store.factors), slice(self.ws.ft_active_rows),
                       slice(chosen.columns), slice(dense.result), slice(state.gradient),
                       chosen.pieces as u32, section.first as u32, section.real as u32,
                       self.ws.ft_out as u32, section.width as u32, lanes, state.store.scale, shape]
            }
        }?;
        // SAFETY: each thread writes four columns of one shared row and reads only real rows.
        unsafe {
            cuda_launch! {
                kernel: ft_tile_reduce, stream: self.stream, module: self.module,
                config: cfg_1d(section.shared() * tile.columns / 4),
                args: [slice(state.gradient), slice(section.offsets), slice(section.members),
                       slice(self.ws.ft_active_rows), section.first as u32, section.real as u32,
                       tile.columns as u32]
            }
        }?;
        Ok(())
    }

    /// The kernel's view of `tile` for one packed optimizer range, or `None` if the range
    /// belongs to the other section.
    pub(super) fn tile_of_range(&self, tile: TileUpdate, range: usize) -> Option<FtColumnTile> {
        let section = &self.ft_update_tiles.as_ref()?.sections[tile.section];
        let &(_, row) = section.ranges.iter().find(|r| r.0 == range)?;
        Some(FtColumnTile {
            begin: tile.begin as u32,
            columns: tile.columns as u32,
            gradient_row: row as u32,
        })
    }

    /// Fails if positions were left out of an update because the store was full.
    pub(super) fn check_dropped_positions(&self) -> Result<()> {
        let (Some(state), Some(dense)) = (&self.ft_update_tiles, &self.dense_rows) else {
            return Ok(());
        };
        let dropped = state.store.dropped.to_host_vec(&self.stream)?[0];
        if dropped != 0 {
            return Err(format!(
                "--ft-update-tile-columns: {dropped} kept positions did not fit into the {} rows \
                 reserved for one FT update, so their gradient is missing",
                dense.capacity
            )
            .into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nnue_train::experiment::SpeedOptions;
    use nnue_train::init::LayerInit;
    use shogi_features::{FeatureSet, ThreatProfile};

    const BATCH: usize = 64;
    const LR: f32 = 1e-3;
    const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

    #[derive(Clone, Copy, Debug)]
    struct Case {
        ft_out: usize,
        threat_width: usize,
        king_regions: bool,
        columns: usize,
        interval: u64,
    }

    fn options(case: Case, tiled: bool) -> SpeedOptions {
        SpeedOptions {
            l1_skip_zero_shared: true,
            ft_grad_keep_norm_in_post: true,
            batch_dense_optimizer: true,
            l1_grad_from_levels: true,
            fuse_ft_forward_post: true,
            fuse_layerstack_tail: true,
            ft_dense_rows: Some(128),
            ft_update_interval: (case.interval > 1).then_some(case.interval),
            ft_update_tile_columns: tiled.then_some(case.columns),
        }
    }

    fn unconfigured(ctx: &std::sync::Arc<CudaContext>, case: Case) -> Result<GpuTrainer> {
        let mut spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::StepAttacker)
            .with_threat_width(case.threat_width)
            .with_packed_threat()
            .with_ft_factorize()
            .with_threat_square_factorize();
        if case.king_regions {
            spec = spec.with_king_region_factorize();
        }
        let init = LayerStackInit {
            ft_w: LayerInit::uniform_abs(0.04, 41),
            ft_b: LayerInit::uniform_abs(1.0, 43),
            l1_w: LayerInit::uniform_abs(0.2, 47),
            ..LayerStackInit::default_uniform()
        };
        let mut t = GpuTrainer::new(
            ctx,
            BATCH,
            case.ft_out,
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
            Some(0.1),
            None,
            &init,
        )?;
        for (weights, period) in [(&mut t.l2_w, 19), (&mut t.l3_w, 17)] {
            let values: Vec<f32> = (0..weights.len())
                .map(|i| (i * 7 % period) as f32 * 0.03 - 0.25)
                .collect();
            weights.copy_from_host(&t.stream, &values)?;
        }
        t.initialize_lookahead_from_master()?;
        t.optim_groups.ft_piece_lr_mult = 0.25;
        t.optim_groups.threat_lr_mult = 0.5;
        t.optim_groups.threat_pair_virtual_lr_mult = 0.75;
        t.optim_groups.threat_square_virtual_lr_mult = 3.0;
        t.optim_groups.king_virtual_lr_mult = 1.5;
        t.ft_qa = FtQa::Qa255;
        t.ft_weight_clamp_i8 = true;
        t.threat_weight_clamp_i8 = true;
        t.configure_qat(Some(crate::qat::QatMode::Dense))?;
        t.configure_ft_sampling(0.5, 91)?;
        t.configure_ft_i8(true)?;
        t.enable_l1_shared_from_buckets()?;
        Ok(t)
    }

    fn trainer(ctx: &std::sync::Arc<CudaContext>, case: Case, tiled: bool) -> Result<GpuTrainer> {
        let mut t = unconfigured(ctx, case)?;
        t.configure_speed(options(case, tiled))?;
        t.enable_ft_weight_qat()?;
        t.sync_ft_forward_weights()?;
        Ok(t)
    }

    /// Positions with uneven feature counts, repeated features and a few very frequent rows.
    fn batch(
        spec: shogi_features::FeatureSetSpec,
        positions: usize,
        seed: usize,
    ) -> BatchDataOwned {
        let mut batch = BatchData::smoke_dummy(positions, spec);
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
                    _ if slot % 2 == 0 => spread % 9001 % base,
                    _ => base + spread % 20_011 % (rows - base),
                } as i32;
            }
        }
        for (i, nnz) in batch.nnz.iter_mut().enumerate() {
            *nnz = if i == 9 { 0 } else { (4 + i % 41) as i32 };
        }
        for (i, score) in batch.score.iter_mut().enumerate() {
            *score = i as f32 * 31.0 - 900.0 + seed as f32 * 17.0;
        }
        for (i, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = ((i + seed) % 4) as i32;
        }
        batch
    }

    struct State {
        named: Vec<(&'static str, Vec<f32>)>,
        forward: Vec<i8>,
        norms: Vec<f64>,
    }

    fn state(t: &GpuTrainer) -> Result<State> {
        let packed = t.partial_ft_w_h.as_ref().expect("int8 weights");
        Ok(State {
            named: vec![
                ("weight", t.ft_w.to_host_vec(&t.stream)?),
                ("momentum", t.ft_w_m.to_host_f32(&t.stream, FT_OPT_M_SCALE)?),
                ("velocity", t.ft_w_v.to_host_f32(&t.stream, FT_OPT_V_SCALE)?),
                ("slow", t.ft_w_slow.to_host_vec(&t.stream)?),
            ],
            forward: packed
                .to_host_vec(&t.stream)?
                .into_iter()
                .flat_map(|v| v.to_bits().to_le_bytes().map(|b| b as i8))
                .collect(),
            norms: t.ft_norm_sums.to_host_vec(&t.stream)?,
        })
    }

    /// Continues both runs from the FT weights of `from`.
    fn copy_ft(from: &GpuTrainer, to: &mut GpuTrainer) -> Result<()> {
        let stream = to.stream.clone();
        to.ft_w
            .copy_from_host(&stream, &from.ft_w.to_host_vec(&from.stream)?)?;
        to.ft_w_slow
            .copy_from_host(&stream, &from.ft_w_slow.to_host_vec(&from.stream)?)?;
        for (from_state, to_state) in [
            (&from.ft_w_m, &mut to.ft_w_m),
            (&from.ft_w_v, &mut to.ft_w_v),
        ] {
            let (MomentBuf::F16(from_state), MomentBuf::F16(to_state)) = (from_state, to_state)
            else {
                panic!("FP16 moments");
            };
            to_state.copy_from_host(&stream, &from_state.to_host_vec(&from.stream)?)?;
        }
        let (Some(source), Some(target)) = (&from.partial_ft_w_h, &mut to.partial_ft_w_h) else {
            panic!("int8 weights");
        };
        target.copy_from_host(&stream, &source.to_host_vec(&from.stream)?)?;
        to.ft_norm_sums
            .copy_from_host(&stream, &from.ft_norm_sums.to_host_vec(&from.stream)?)?;
        Ok(())
    }

    /// `floor` is the error allowed in a moment relative to the largest one, for sums whose terms
    /// cancel.
    fn compare(expected: &State, actual: &State, before: &State, floor: f32, name: &str) {
        for ((field, a), (_, b)) in expected.named.iter().zip(&actual.named) {
            let largest = a.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            assert_eq!(a.len(), b.len());
            if *field == "weight" || *field == "slow" {
                let old = &before.named[0].1;
                let moved = a
                    .iter()
                    .zip(old)
                    .fold(0.0_f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(*field == "slow" || moved > 1e-5, "{name}: {moved}");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (x - y).abs() <= 2e-3 * moved + 1e-7,
                        "{name} {field}[{i}]: {x} {y} {moved}"
                    );
                }
            } else {
                let scale = if *field == "momentum" {
                    FT_OPT_M_SCALE
                } else {
                    FT_OPT_V_SCALE
                };
                // Two steps of the smallest FP16 numbers.
                let quantum = 2.0 * 2.0_f32.powi(-24) / scale;
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    let bound = 3e-3 * x.abs() + floor * largest + quantum;
                    assert!((x - y).abs() <= bound, "{name} {field}[{i}]: {x} {y}");
                }
            }
        }
        let mut different = 0;
        for (x, y) in expected.forward.iter().zip(&actual.forward) {
            assert!(
                (i32::from(*x) - i32::from(*y)).abs() <= 1,
                "{name}: {x} {y}"
            );
            different += usize::from(x != y);
        }
        assert!(
            different * 1000 < expected.forward.len(),
            "{name}: {different}"
        );
        assert_ne!(expected.forward, before.forward, "{name}");
        for (x, y) in expected.norms.iter().zip(&actual.norms) {
            assert!(
                *x > 0.0 && (x - y).abs() <= 1e-6 * x,
                "{name} norm: {x} {y}"
            );
        }
    }

    fn tile_launches(case: Case) -> usize {
        case.ft_out.div_ceil(case.columns) * (4 + usize::from(case.king_regions))
            + case.threat_width.div_ceil(case.columns) * 5
    }

    fn check_updates(ctx: &std::sync::Arc<CudaContext>, case: Case) -> Result<()> {
        let mut whole = trainer(ctx, case, false)?;
        let mut tiled = trainer(ctx, case, true)?;
        assert_eq!(tiled.ft_w_grad.len(), 4);
        assert!(tiled.ft_update_tiles_note().is_some() && whole.ft_update_tiles_note().is_none());
        let mut before = state(&whole)?;
        let (mut updates, mut shorter) = (0, false);
        for step in 0..15 {
            // A window mixes full batches with shorter ones, which change the gradient scale.
            let positions = if step % 4 == 2 { 48 } else { BATCH };
            shorter |= positions < BATCH;
            let batch = batch(whole.feature_set, positions, step);
            for t in [&mut whole, &mut tiled] {
                assert!(t.step(&batch.as_ref(), LR, 0.0, LOSS)?.is_finite());
            }
            // Superbatch ends: inside a window for the longer intervals, on its last step for 1.
            if step == 7 || step == 12 {
                assert_eq!(tiled.ft_window_is_open(), case.interval > 1);
                whole.finish_clamp_superbatch()?;
                tiled.finish_clamp_superbatch()?;
            }
            assert_eq!(whole.ft_window_is_open(), tiled.ft_window_is_open());
            let launches = &mut tiled.ft_update_tiles.as_mut().unwrap().launches;
            if tiled.ft_interval.as_ref().is_some_and(|w| w.is_open()) {
                assert_eq!(*launches, 0);
                assert_eq!(state(&tiled)?.named, before.named);
                continue;
            }
            assert_eq!(std::mem::take(launches), tile_launches(case));
            let (expected, actual) = (state(&whole)?, state(&tiled)?);
            // The store keeps factors relative to the first gradient scale of the window, which
            // rounds the FP16 factors of the dense rows again when a shorter batch changes it.
            let mixed = shorter && case.interval > 1;
            let floor = if mixed { 1e-4 } else { 1e-6 };
            let name = format!("{case:?} step {step}");
            compare(&expected, &actual, &before, floor, &name);
            shorter = false;
            copy_ft(&whole, &mut tiled)?;
            before = expected;
            updates += 1;
        }
        assert!(updates >= 5);
        Ok(())
    }

    #[test]
    fn tiled_updates_match_the_whole_gradient() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(5)?;
        for interval in [1, 3, 6] {
            for (ft_out, threat_width, king_regions, columns) in [
                (128, 64, false, 64),
                // Uneven tiles, one of which spans both perspective halves.
                (192, 80, true, 128),
                (192, 192, false, 128),
            ] {
                check_updates(
                    &ctx,
                    Case {
                        ft_out,
                        threat_width,
                        king_regions,
                        columns,
                        interval,
                    },
                )?;
            }
        }
        Ok(())
    }

    const SMALL: Case = Case {
        ft_out: 128,
        threat_width: 64,
        king_regions: false,
        columns: 64,
        interval: 3,
    };

    #[test]
    fn a_full_store_stops_the_run_at_the_superbatch_end() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        let mut t = trainer(&ctx, SMALL, true)?;
        for seed in 0..9 {
            let batch = batch(t.feature_set, BATCH, seed);
            t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
        }
        t.finish_clamp_superbatch()?;
        t.dense_rows.as_mut().unwrap().capacity = BATCH;
        for seed in 9..12 {
            let batch = batch(t.feature_set, BATCH, seed);
            t.step(&batch.as_ref(), LR, 0.0, LOSS)?;
        }
        assert!(!t.ft_window_is_open());
        assert!(state(&t)?.named[0].1.iter().all(|w| w.is_finite()));
        let error = t.finish_clamp_superbatch().unwrap_err().to_string();
        assert!(error.contains("did not fit into the 64 rows"), "{error}");
        Ok(())
    }

    #[test]
    fn unsupported_combinations_are_rejected() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(2)?;
        let mut t = unconfigured(&ctx, SMALL)?;
        for (change, message) in [
            (
                SpeedOptions {
                    ft_dense_rows: None,
                    ..options(SMALL, true)
                },
                "requires --ft-dense-rows",
            ),
            (
                SpeedOptions {
                    ft_update_tile_columns: Some(96),
                    ..options(SMALL, true)
                },
                "multiple of 64",
            ),
            (
                SpeedOptions {
                    ft_update_tile_columns: Some(192),
                    ..options(SMALL, true)
                },
                "up to --ft-out",
            ),
        ] {
            let error = t.configure_speed(change).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
            assert!(t.ft_w_grad.len() > 4);
        }
        t.configure_speed(options(SMALL, true))
    }

    #[test]
    fn the_store_holds_eight_standard_deviations() {
        for (batch, ratio, steps) in [(65536, 0.5, 1), (65536, 0.5, 3), (65536, 0.01, 1)] {
            let n = (batch * steps) as f64;
            let p = f64::from(ratio).max(0.05);
            let rows = store_rows(batch, ratio, steps) as f64;
            assert!(rows >= n * p + 8.0 * (n * p * (1.0 - p)).sqrt());
            assert!(rows < n * p * 1.1 + 64.0 || p < 0.1);
        }
        assert_eq!(store_rows(64, 0.5, 1), 64);
    }
}
