pub(crate) use crate::optim_groups::OptimGroupConfig;
use crate::optim_groups::OptimGroupKind;
use nnue_format::LayerStackHead;
use nnue_format::layerstack_weights::FtQa;
use std::path::Path;

/// 実測で経路の向きが分かれた 6 MiB と 96 MiB の間に置く境目。報告値が公称より小さくても
/// 96 MiB 級の GPU が下に落ちないよう、余裕を持たせる。
#[cfg(feature = "native")]
const LARGE_L2_BYTES: usize = 80 * 1024 * 1024;

#[cfg(feature = "native")]
fn ft_gradient_tiles_supported(l2_bytes: usize, fallback_name: &str) -> bool {
    if l2_bytes == 0 {
        return fallback_name.trim() != "NVIDIA GeForce RTX 5090";
    }
    l2_bytes < LARGE_L2_BYTES
}
#[cfg(feature = "native")]
#[path = "trainer_layerstack_pairs.rs"]
mod pair_rows;
#[path = "trainer_layerstack_qat.rs"]
mod qat_impl;

#[cfg(feature = "native")]
fn ft_gradient_tiles_eligible(
    features: FeatureSetSpec,
    batch: usize,
    width: usize,
    half_gradient: bool,
) -> bool {
    !half_gradient
        && batch >= 65536
        && batch.div_ceil(16) <= features.ft_in()
        && width >= 1536
        && features.feature_set() == shogi_features::FeatureSet::HalfKaHmMerged
        && features.threat_profile().is_none()
        && features.effect_bucket_config().is_none()
        && features.max_active() == 40
}

#[cfg(feature = "native")]
fn ft_gradient_tiles_dispatch(
    features: FeatureSetSpec,
    batch: usize,
    width: usize,
    half_gradient: bool,
    mask_elements: usize,
) -> bool {
    ft_gradient_tiles_eligible(features, batch, width, half_gradient) && batch <= mask_elements / 40
}

// The remaining bits carry the batch size (low word) and order base (high word).
pub(crate) const PARTIAL_FT_PIECE_LIMITS: u64 = 1 << 31;

/// Per-step scalars for the fused FT optimizer kernel.
#[cfg(feature = "native")]
#[derive(Clone, Copy)]
struct FtFusedStep {
    lr: f32,
    step_size: f32,
    denom: i32,
    weight_decay: f32,
    eps: f32,
    beta1: f32,
    lookahead: bool,
}

/// `(FT forward weights, FT gradient)` read back by tests.
#[cfg(all(test, feature = "native"))]
type FtForwardTestState = (Option<Vec<f32>>, Vec<f32>);

/// `(bits of the production path, bits of the reference path, cells the production path
/// changed or set nonzero)` read back by tests.
#[cfg(all(test, feature = "native"))]
type BitsCompareTestState = (Vec<u32>, Vec<u32>, usize);

/// `(position order, ordered activation bits, unordered activation bits)` read back by tests.
#[cfg(all(test, feature = "native"))]
type FtForwardOrderTestState = (Vec<i32>, Vec<u32>, Vec<u32>);

#[cfg(feature = "native")]
pub(super) const FT_FUSED_HALF_STATE: u32 = 1;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_NORM_LOSS: u32 = 1 << 1;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_LOOKAHEAD: u32 = 1 << 2;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_ACTIVE_ROWS: u32 = 1 << 3;
#[cfg(feature = "native")]
const FT_FUSED_OUT_MIRROR_F16: u32 = 1 << 4;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_OUT_COMB_F16: u32 = 2 << 4;
#[cfg(feature = "native")]
const FT_FUSED_OUT_COMB_F32: u32 = 3 << 4;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_ACCUMULATE_NORMS: u32 = 1 << 6;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_OUT_PACKED: u32 = 1 << 7;
#[cfg(feature = "native")]
const FT_FUSED_QAT: u32 = 1 << 8;
#[cfg(feature = "native")]
const FT_FUSED_THREAT: u32 = 1 << 9;
#[cfg(feature = "native")]
const FT_FUSED_QA_255: u32 = 1 << 10;
#[cfg(feature = "native")]
const FT_FUSED_I8_CLAMP: u32 = 1 << 11;
#[cfg(feature = "native")]
pub(super) const FT_FUSED_KEEP_SLOW: u32 = 1 << 12;
// Must match FT_FUSED_BLOCK_THREADS in the CUDA source to respect its launch bound.
#[cfg(feature = "native")]
const FT_FUSED_BLOCK_THREADS: u32 = BLOCK_DIM / 4;

/// Rounding blocks to a multiple of `ft_out / gcd(ft_out, BLOCK_DIM)` makes the stride
/// (blocks × BLOCK_DIM elements) a multiple of `ft_out`, keeping each lane on its column.
#[cfg(feature = "native")]
pub(super) fn ft_fused_launch_config(
    n: usize,
    ft_out: usize,
    rows: OptimizerRows,
) -> Result<LaunchConfig, Box<dyn std::error::Error>> {
    if ft_out == 0 || !ft_out.is_multiple_of(4) || !n.is_multiple_of(4) {
        return Err(
            "fused FT optimizer requires a positive width and range length divisible by 4".into(),
        );
    }
    let block = BLOCK_DIM as usize;
    let (mut a, mut b) = (ft_out, block);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let unit = ft_out / a;
    let blocks = n.div_ceil(block * rows.get()).div_ceil(unit) * unit;
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (FT_FUSED_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

/// Block shape of `ft_post_grad_from_l1*`: each thread walks this many bucket-sorted rows of one
/// column, reloading its L1 weights only when the bucket changes. At most `kFtPostL1MaxRows` in
/// the CUDA source (the rows staged in shared memory).
#[cfg(feature = "native")]
const FT_POST_FROM_L1_ROWS_PER_BLOCK: usize = 64;
#[cfg(feature = "native")]
const FT_POST_FROM_L1_COLUMNS_PER_BLOCK: usize = 128;

/// Kernel parameter; must match `FtPostGradL1Args` in `native_kernels.cu`.
#[cfg(feature = "native")]
#[repr(C)]
#[derive(Clone, Copy)]
struct FtPostGradL1Args {
    l1_output_gradient_sorted: u64,
    permutation: u64,
    bucket_sorted: u64,
    l1_weights: u64,
    shared_weights: u64,
    ft_output: u64,
    bias: u64,
    ft_gradient: u64,
    bias_gradient: u64,
    clamp_counter: u64,
    norm_parts: u64,
    kept_factors: u64,
    kept_slots: u64,
    padded_batch: u32,
    ft_dimension: u32,
    l1_outputs: u32,
    num_buckets: u32,
    combined_offset: u32,
    rows_per_block: u32,
    scale: f32,
    gradient_scale: f32,
    norm_stride: u32,
    norm_offset: u32,
}

#[cfg(feature = "native")]
const _: () = assert!(std::mem::size_of::<FtPostGradL1Args>() == 144);

/// Whether the FT activation backward recomputes the L1 input gradient itself
/// (`ft_post_grad_from_l1*`) instead of reading it from `dcombined_from_l1*`.
pub(crate) fn l1_input_gradient_fused(l1_out: usize) -> bool {
    cfg!(feature = "native") && l1_out <= FT_POST_FROM_L1_MAX_OUTPUTS
}

/// Launch shape for the `gather_and_sum_per_feature*` kernels: block `x` spans columns, block `y`
/// spans features and the grid's `y` walks column slices. Blocks sweep every feature for one
/// column slice before the next, so a slice narrow enough for the gradient rows of the positions
/// in flight to stay in L2 cuts DRAM traffic; on the native backend that slice is 256 bytes of a
/// row, with several features per block so the narrow block still fills the SM. The native f16
/// kernel covers its 128-column slice with 64 threads, 2 columns each (it derives that from the
/// grid). The cuda-oxide kernels index features by `blockIdx.x` alone and keep one feature per
/// 128-column block.
fn ft_gather_launch_config(ft_in: usize, ft_out: usize, half_gradient: bool) -> LaunchConfig {
    let (threads, features, slice) = if cfg!(feature = "native") {
        if half_gradient {
            (64, 2, 128)
        } else {
            (64, 4, 64)
        }
    } else {
        (128, 1, 128)
    };
    debug_assert!(ft_out.is_multiple_of(slice));
    LaunchConfig {
        grid_dim: (ft_in.div_ceil(features) as u32, (ft_out / slice) as u32, 1),
        block_dim: (threads as u32, features as u32, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(feature = "native")]
pub(super) fn partial_ft_forward_wide_eligible(rows: usize, width: usize) -> bool {
    // Each eight-column access must fit on one side of both packed half-width boundaries.
    rows.is_multiple_of(16) && width.is_multiple_of(16)
}

#[cfg(feature = "native")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartialForward {
    Narrow,
    Wide,
    ColumnTile,
    ColumnTileI8,
}

#[cfg(feature = "native")]
fn ft_column_tiles(rows: usize, lanes: usize) -> usize {
    rows.div_ceil(32 * lanes)
}

#[cfg(feature = "native")]
pub(crate) fn ft_column_config(batch: usize, tiles: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (batch.div_ceil(8) as u32, tiles as u32, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

#[cfg(feature = "native")]
impl PartialForward {
    fn at_start(rows: usize, width: usize) -> Result<Self, Box<dyn std::error::Error>> {
        let mode = match std::env::var("TATARA_PARTIAL_FORWARD").as_deref() {
            Err(std::env::VarError::NotPresent) => Self::ColumnTile,
            Ok("wide") => Self::Wide,
            Ok("narrow") => Self::Narrow,
            _ => return Err("TATARA_PARTIAL_FORWARD must be wide or narrow".into()),
        };
        Ok(mode.for_shape(rows, width))
    }

    pub(crate) fn for_shape(self, rows: usize, width: usize) -> Self {
        if !partial_ft_forward_wide_eligible(rows, width) {
            Self::Narrow
        } else if self == Self::ColumnTile && ft_column_tiles(rows, 8) > u16::MAX as usize {
            Self::Wide
        } else {
            self
        }
    }
}

#[cfg(feature = "native")]
pub(crate) struct PartialFp16Forward<'a> {
    pub stream: &'a CudaStream,
    pub module: &'a CudaModule,
    pub weights: &'a DeviceBuffer<f16>,
    pub indices: &'a DeviceBuffer<i32>,
    pub counts: &'a DeviceBuffer<i32>,
    pub output: &'a DeviceBuffer<f16>,
    pub shape: &'a DeviceBuffer<u32>,
    pub order: &'a DeviceBuffer<i32>,
    pub batch_order: u64,
    pub rows: usize,
}

#[cfg(feature = "native")]
impl PartialFp16Forward<'_> {
    /// The buffers, permutation and selected layout must match the packed shape.
    pub(crate) unsafe fn launch(
        &self,
        mode: PartialForward,
        width: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let batch_order = self.batch_order;
        let batch = (batch_order & (PARTIAL_FT_PIECE_LIMITS - 1)) as usize;
        let len = batch * self.rows;
        // SAFETY: the selected vector width divides both packed half-widths.
        unsafe {
            match mode {
                PartialForward::ColumnTileI8 => cuda_launch! {
                    kernel: partial_ft_forward_column_tile_i8, stream: self.stream, module: self.module, config: ft_column_config(batch, ft_column_tiles(self.rows, 8)),
                    args: [slice(self.weights), slice(self.indices), slice(self.counts), slice(self.output),
                           slice(self.shape), batch_order, slice(self.order)]
                },
                PartialForward::ColumnTile => cuda_launch! {
                    kernel: partial_ft_forward_column_tile, stream: self.stream, module: self.module, config: ft_column_config(batch, ft_column_tiles(self.rows, 8)),
                    args: [slice(self.weights), slice(self.indices), slice(self.counts), slice(self.output),
                           slice(self.shape), batch_order, slice(self.order)]
                },
                PartialForward::Wide => cuda_launch! {
                    kernel: partial_ft_forward_fp16_weights_out_wide, stream: self.stream, module: self.module, config: cfg_partial_ft_1d(len / 8),
                    args: [slice(self.weights), slice(self.indices), slice(self.counts), slice(self.output),
                           slice(self.shape), batch_order, slice(self.order)]
                },
                PartialForward::Narrow => cuda_launch! {
                    kernel: partial_ft_forward_fp16_weights_out, stream: self.stream, module: self.module, config: cfg_partial_ft_narrow(batch, self.rows, width),
                    args: [slice(self.weights), slice(self.indices), slice(self.counts), slice(self.output),
                           slice(self.shape), batch_order, slice(self.order)]
                },
            }?;
        }
        Ok(())
    }
}

#[cfg(feature = "native")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PartialGather {
    Row,
    Interleaved,
    Tile,
    /// Both perspectives in one launch like [`Self::Interleaved`], one column slab at a time like
    /// [`Self::Tile`].
    InterleavedTile,
}

/// Block of the gathers that walk column slabs. Its threads split evenly over `rows` feature rows
/// and each handles two columns.
#[cfg(feature = "native")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GatherBlock {
    pub(crate) threads: usize,
    pub(crate) rows: usize,
}

#[cfg(feature = "native")]
impl GatherBlock {
    /// Shape of a block written as `THREADSxROWS`.
    fn parse(shape: &str) -> Option<Self> {
        let (threads, rows) = shape.split_once('x')?;
        let (threads, rows): (usize, usize) = (threads.parse().ok()?, rows.parse().ok()?);
        let valid = (32..=1024).contains(&threads)
            && threads.is_multiple_of(32)
            && rows > 0
            && threads.is_multiple_of(rows);
        valid.then_some(Self { threads, rows })
    }

    const fn columns(self) -> usize {
        2 * self.threads / self.rows
    }
}

#[cfg(feature = "native")]
struct StmInverseIndex {
    offsets: DeviceBuffer<u32>,
    positions: DeviceBuffer<u32>,
}

#[cfg(feature = "native")]
impl PartialGather {
    const TILE_BLOCK: GatherBlock = GatherBlock {
        threads: 128,
        rows: 2,
    };
    const INTERLEAVED_TILE_BLOCK: GatherBlock = GatherBlock {
        threads: 128,
        rows: 1,
    };

    fn default_block(self) -> GatherBlock {
        match self {
            Self::InterleavedTile => Self::INTERLEAVED_TILE_BLOCK,
            _ => Self::TILE_BLOCK,
        }
    }

    /// Whether one launch reads both perspectives and needs an index for each.
    fn is_interleaved(self) -> bool {
        matches!(self, Self::Interleaved | Self::InterleavedTile)
    }

    /// The interleaved gathers skip rows without gradients, which only the fused optimizer allows.
    fn or_row_without_fused_optimizer(self, width: usize, psqt: bool) -> Self {
        if self.is_interleaved() && (!width.is_multiple_of(8) || psqt) {
            Self::Row
        } else {
            self
        }
    }

    fn tile_bytes(batch: usize) -> usize {
        batch.saturating_mul(Self::TILE_BLOCK.columns() * 2)
    }

    /// The interleaved gather for a GPU with a large L2. Going through all rows once per column
    /// slab pays when the FP16 gradients of the `kept` positions exceed L2 but a slab of them fits.
    fn interleaved_for(l2_bytes: usize, kept: usize, rows: usize, width: usize) -> Self {
        let bytes = |columns: usize| kept.saturating_mul(2 * columns * 2);
        let slab = bytes(Self::INTERLEAVED_TILE_BLOCK.columns());
        if width == rows && bytes(rows) > l2_bytes && slab <= l2_bytes {
            Self::InterleavedTile
        } else {
            Self::Interleaved
        }
    }

    fn cache_limited(l2_bytes: usize, batch: usize) -> bool {
        // A column tile competing with other gradients can cause eviction above half of L2.
        (1..LARGE_L2_BYTES).contains(&l2_bytes) && Self::tile_bytes(batch) > l2_bytes / 2
    }

    /// The layout that `request` names, its block, and whether L2 pressure chose it.
    fn select(
        request: &str,
        l2_bytes: usize,
        batch: usize,
        rows: usize,
        threat_width: Option<usize>,
    ) -> Result<(Self, GatherBlock, bool), &'static str> {
        const TILE_MIN_COMBINED_WIDTH: usize = 5120;
        let width = threat_width.unwrap_or(rows);
        let (name, shape) = match request.split_once(':') {
            Some((name, shape)) => (name, Some(shape)),
            None => (request, None),
        };
        let (layout, cache_limited) = match name {
            "row" => (Self::Row, false),
            "interleaved" => (Self::Interleaved, false),
            "tile" => (Self::Tile, false),
            "interleaved-tile" => (Self::InterleavedTile, false),
            "auto" if Self::cache_limited(l2_bytes, batch) => (Self::Tile, true),
            "auto" if rows + threat_width.unwrap_or(0) >= TILE_MIN_COMBINED_WIDTH => {
                (Self::Tile, false)
            }
            "auto" if l2_bytes >= LARGE_L2_BYTES => {
                (Self::interleaved_for(l2_bytes, batch, rows, width), false)
            }
            "auto" => (Self::Row, false),
            _ => {
                return Err(
                    "TATARA_PARTIAL_GATHER must be auto, row, interleaved, tile, or interleaved-tile",
                );
            }
        };
        let block = match shape {
            None => layout.default_block(),
            Some(shape) if matches!(name, "tile" | "interleaved-tile") => {
                GatherBlock::parse(shape).ok_or(
                    "the block of TATARA_PARTIAL_GATHER must be THREADSxROWS, with threads a multiple of 32 up to 1024 that rows divides",
                )?
            }
            Some(_) => {
                return Err("only tile and interleaved-tile take a block in TATARA_PARTIAL_GATHER");
            }
        };
        Ok((layout, block, cache_limited))
    }
}

/// Head of the log line about `part` of the packed row layout.
#[cfg(feature = "native")]
fn packed_log_label(feature_set: FeatureSetSpec, part: &str) -> String {
    if feature_set.threat_profile().is_some() {
        format!("[threat] partial-width {part}")
    } else {
        format!("[ft] packed rows {part}")
    }
}

#[cfg(feature = "native")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PartialFold {
    Fused,
    Separate,
}

/// Device tables for folding real rows and reducing their gradients in reverse (CSR).
#[cfg(feature = "native")]
struct FtFactorTables {
    /// Tasks and members of the scheduled reduction, when every row is a whole number of
    /// four-column vectors.
    scheduled: Option<ScheduledReduction>,
    partners: DeviceBuffer<u32>,
    offsets: DeviceBuffer<u32>,
    members: DeviceBuffer<u32>,
}

/// `square_reduction_tasks` over the pair factors followed by the square factors, whose rows are
/// adjacent. A square group lies inside one pair, so both read the same rows close together.
#[cfg(feature = "native")]
struct ScheduledReduction {
    tasks: DeviceBuffer<u32>,
    members: DeviceBuffer<u32>,
}

#[cfg(feature = "native")]
impl PartialFold {
    fn at_start() -> Result<Self, Box<dyn std::error::Error>> {
        match std::env::var("TATARA_PARTIAL_FOLD").as_deref() {
            Ok("fused") | Err(std::env::VarError::NotPresent) => Ok(Self::Fused),
            Ok("separate") => Ok(Self::Separate),
            _ => Err("TATARA_PARTIAL_FOLD must be fused or separate".into()),
        }
    }
}

#[cfg(feature = "native")]
pub(super) fn partial_ft_virtual_rows(
    piece_rows: usize,
    piece_virtual_row: impl Fn(usize) -> usize,
    pair_starts: &[u32],
) -> Vec<u32> {
    // A row lookup avoids repeating the fold's pair search for each optimizer column tile.
    (0..piece_rows)
        .map(|row| piece_virtual_row(row) as u32)
        .chain(
            pair_starts
                .windows(2)
                .enumerate()
                .flat_map(|(pair, bounds)| {
                    std::iter::repeat_n(pair as u32, (bounds[1] - bounds[0]) as usize)
                }),
        )
        .collect()
}

#[cfg(feature = "native")]
pub(crate) fn partial_ft_gather_row_config(
    base: usize,
    threats: usize,
    rows: usize,
    width: usize,
) -> Result<LaunchConfig, std::num::TryFromIntError> {
    const THREADS: u32 = 64;
    let tile_width = (2 * THREADS) as usize;
    let blocks = base * rows.div_ceil(tile_width) + threats * width.div_ceil(tile_width);
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(blocks)?, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

#[cfg(feature = "native")]
pub(crate) fn partial_ft_gather_tile_config(
    features: usize,
    width: usize,
    block: GatherBlock,
) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (
            features.div_ceil(block.rows) as u32,
            width.div_ceil(block.columns()) as u32,
            1,
        ),
        block_dim: ((block.threads / block.rows) as u32, block.rows as u32, 1),
        shared_mem_bytes: 0,
    }
}

/// The sampled FP16 piece launch of ft_gather_interleaved_tile processes four columns per
/// thread, so it needs half of the grid that the column pairs of the other launches need.
#[cfg(feature = "native")]
pub(crate) fn interleaved_fp16_grid(
    first: usize,
    count: usize,
    rows: usize,
    width: usize,
    block: GatherBlock,
    sampled: bool,
) -> LaunchConfig {
    let mut cfg = partial_ft_gather_tile_config(count, width, block);
    if sampled && first == 0 && width == rows && rows.is_multiple_of(4) {
        cfg.grid_dim.1 = cfg.grid_dim.1.div_ceil(2);
    }
    cfg
}

pub(crate) fn validate_initial_ft_qat(
    qa: FtQa,
    weights: &[f32],
    bias: &[f32],
) -> Result<(), &'static str> {
    let scale = qa.scale() as f32;
    if bias.iter().all(|&x| (x * scale).round_ties_even() <= 0.0)
        && weights
            .iter()
            .all(|&x| (x * scale).round_ties_even() == 0.0)
    {
        return Err(
            "Under --ft-weight-qat, all initial FT weights round to zero and no rounded FT bias is positive, so the FT cannot learn. Omit --init-ft-bias to use the default const:0.1, set another positive bias, or delay rounding with --ft-weight-qat-start-sb N, where N is later than the first superbatch to train.",
        );
    }
    Ok(())
}

#[cfg(feature = "native")]
impl GpuTrainer {
    /// Whether this step updates FT weights with `ft_fused_optimizer_step` instead of the
    /// separate norm-loss / RAdam / lookahead / fold launches. Precision-diagnostic steps keep
    /// the separate path because they record per-element optimizer internals, and the PSQT
    /// shortcut keeps it because its fold shares `launch_ft_fold`. `step` is the post-increment
    /// step count the optimizer runs under.
    fn ft_fused_optimizer_applies(&self, step: u64) -> bool {
        let diagnostic_step = self
            .precision_diagnostic
            .as_ref()
            .is_some_and(|d| d.steps.contains(&step));
        let width = self.feature_set.threat_width(self.ws.ft_out);
        !self.freeze_ft
            && !diagnostic_step
            && (!self.packed_rows()
                || (width.is_multiple_of(8) && self.ws.ft_out.is_multiple_of(4)))
            && self.psqt.is_none()
            && !self.ft_fused_optimizer_disabled
    }

    /// Whether training gathers in tiles because of L2 pressure. Tile gather needs the fused
    /// optimizer, which skips rows without gradients.
    pub(crate) fn gathers_tiles_for_cache(&self) -> bool {
        self.cache_tile && self.ft_fused_optimizer_applies(self.step_count + 1)
    }

    /// Chooses again between the interleaved gathers for the expected number of positions in the
    /// FT gradient. A layout chosen by name or for other reasons stays.
    fn refresh_auto_interleaved_gather(&mut self, keep_ratio: f32) {
        let Some(l2_bytes) = self.auto_interleaved_l2_bytes else {
            return;
        };
        let rows = self.ws.ft_out;
        let kept = (self.ws.len_batch as f64 * f64::from(keep_ratio)).ceil() as usize;
        let width = self.feature_set.threat_width(rows);
        let layout = PartialGather::interleaved_for(l2_bytes, kept, rows, width);
        if layout != self.partial_gather {
            println!(
                "{}: {layout:?} (about {kept} kept positions)",
                packed_log_label(self.feature_set, "gather")
            );
            self.partial_gather = layout;
            self.gather_block = layout.default_block();
        }
    }

    /// Gathers both perspectives into the real block, one column slab at a time. `stm` is the
    /// index of the side to move and the workspace holds that of the other side.
    fn launch_ft_gather_interleaved_tile(
        &self,
        stm: &StmInverseIndex,
        scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &self.ws;
        let rows = ws.ft_out;
        let [stm_grad, nstm_grad] = [&ws.dft_stm_out_h, &ws.dft_nstm_out_h]
            .map(|side| side.as_ref().expect("FP16 gradients allocated"));
        // The kernel reads the factors and the window's mask only when they exist.
        let factors = self
            .sampling
            .as_ref()
            .map_or(&self.ft_w_grad, |s| self.gradient_row_factors(s));
        let window = self.ft_window_rows();
        let window_rows = window.unwrap_or(&ws.ft_active_rows);
        let base = self.feature_set.piece_rows();
        let threats = self.feature_set.threat_dims();
        for (first, count, width) in [
            (0, base, rows),
            (base, threats, self.feature_set.threat_width(rows)),
        ] {
            if count == 0 {
                continue;
            }
            // SAFETY: both indices address the same batch, each launch owns its section of the
            // packed real block in aligned column pairs, and the masks cover every real row.
            unsafe {
                cuda_launch! {
                    kernel: ft_gather_interleaved_tile, stream: self.stream, module: self.module,
                    config: interleaved_fp16_grid(
                        first, count, rows, width, self.gather_block, self.sampling.is_some()
                    ),
                    args: [slice(stm_grad), slice(stm.positions), slice(stm.offsets),
                           slice(nstm_grad), slice(ws.feat_positions), slice(ws.feat_offsets),
                           slice(self.ft_w_grad), slice(ws.ft_active_rows), slice(factors),
                           slice(window_rows), first as u32, count as u32, rows as u32,
                           width as u32, scale, u32::from(self.sampling.is_some()),
                           u32::from(window.is_some())]
                }
            }?;
        }
        Ok(())
    }

    /// Replaces the automatically chosen gather. Call before configuring anything that uses it.
    #[cfg(test)]
    fn force_gather_for_test(
        &mut self,
        layout: PartialGather,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.auto_interleaved_l2_bytes = None;
        self.auto_separate_gather = None;
        self.set_gather(layout)
    }

    /// Switches to `layout` with its default block, and allocates or frees the second index. An
    /// error leaves the gather as it was.
    fn set_gather(&mut self, layout: PartialGather) -> Result<(), Box<dyn std::error::Error>> {
        let stm_index = if layout.is_interleaved() {
            let slots = self.ws.len_batch * self.ws.max_active;
            Some(StmInverseIndex {
                offsets: DeviceBuffer::zeroed(&self.stream, self.ws.ft_in + 1)?,
                positions: DeviceBuffer::zeroed(&self.stream, slots)?,
            })
        } else {
            None
        };
        self.stm_index = stm_index;
        self.partial_gather = layout;
        self.gather_block = layout.default_block();
        Ok(())
    }

    fn partial_fused_output(&self) -> u32 {
        if self.ft_clamp_due() {
            // Clamping changes real rows and refreshes the cache from the clamped master.
            return 0;
        }
        if self.partial_fold == PartialFold::Fused && self.partial_ft_w_h.is_some() {
            FT_FUSED_OUT_PACKED | FT_FUSED_OUT_COMB_F16
        } else if self.partial_fold == PartialFold::Fused && self.partial_ft_virtual_rows.is_some()
        {
            FT_FUSED_OUT_PACKED | FT_FUSED_OUT_COMB_F32
        } else if !self.feature_set.ft_factorize() && self.ft_w_fold32.is_some() {
            FT_FUSED_OUT_COMB_F32
        } else {
            0
        }
    }

    /// Leaves the per-column FT norms for this fused step in `ft_norms` and zeroes
    /// `ft_norm_sums` for the kernel to accumulate into. The norms come from the squared sums of
    /// the previous fused step when they describe the current weights, otherwise from a reduce
    /// pass over `ft_w`.
    fn prepare_ft_fused_norms(&mut self, ft_out: usize) -> Result<(), Box<dyn std::error::Error>> {
        if self.ft_norm_sums_current {
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation (いずれも `ft_out` 要素)。
                cuda_launch! {
                    kernel: norm_loss_finalize_f64,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(ft_out),
                    args: [slice(self.ft_norm_sums), slice_mut(self.ft_norms), ft_out as u32]
                }
            }?;
        } else if self.packed_rows() {
            self.launch_partial_ft_norms(&self.ft_norms)?;
        } else {
            let rows = self.feature_set.train_ft_in();
            memset_zero(&self.stream, &self.ft_norms)?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: norm_loss_reduce,
                    stream: self.stream, module: self.module,
                    config: cfg_norm_loss_reduce(ft_out, rows),
                    args: [slice(self.ft_w), slice(self.ft_norms),
                           ft_out as u32, 1u32, ft_out as u32, rows as u32]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: norm_loss_finalize,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(ft_out),
                    args: [slice_mut(self.ft_norms), ft_out as u32]
                }
            }?;
        }
        memset_zero(&self.stream, &self.ft_norm_sums)?;
        Ok(())
    }

    /// Marks the FT rows either perspective uses in this batch in the zeroed `ws.ft_active_rows`.
    fn mark_ft_active_rows(&self, b: usize) -> Result<(), Box<dyn std::error::Error>> {
        let max_active = self.ws.max_active;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。index 列は
            // `b * max_active` 要素、`ft_active_rows` は `ft_in` 要素で、範囲外 feature は
            // kernel が捨てる。
            cuda_launch! {
                kernel: mark_active_feature_rows,
                stream: self.stream, module: self.module, config: cfg_active_features(b, max_active),
                args: [slice(self.ws.stm_idx_dev), slice(self.ws.nstm_idx_dev),
                       slice(self.gather_counts()), slice(self.ws.ft_active_rows),
                       b as u32, max_active as u32, self.ws.ft_in as u32]
            }
        }?;
        Ok(())
    }

    fn launch_ft_gradient_tiles(
        &self,
        b: usize,
        perspective: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (indices, gradient) = if perspective == 0 {
            (&self.ws.stm_idx_dev, &self.ws.dft_stm_out)
        } else {
            (&self.ws.nstm_idx_dev, &self.ws.dft_nstm_out)
        };
        let order_base = (perspective * b) as u32;
        let tiles = b.div_ceil(16) as u32;
        // SAFETY: each tile emits at most its positions * 40 entries into batch * 40
        // scratch, and ceil(b / 16) <= ft_in bounds counts. ft_order holds both
        // permutations, with nstm positions offset by b.
        unsafe {
            cuda_launch! {
                kernel: ft_gradient_tiles_pack,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (tiles, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(indices), slice(self.ws.nnz_dev), slice(self.ws.ft_order),
                       slice(self.ws.feat_positions), slice(self.ws.ft_tile_masks),
                       slice(self.ws.feat_counts), b as u32, order_base, self.ws.ft_in as u32]
            }
        }?;
        // SAFETY: the pack launch bounds IDs by ft_in and masks by 16 positions;
        // each gradient has b * ft_out elements, and all buffers outlive the stream.
        unsafe {
            cuda_launch! {
                kernel: ft_gradient_tiles_sum,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (tiles, self.ws.ft_out.div_ceil(128) as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(gradient), slice(self.ws.ft_order), slice(self.ws.feat_positions),
                       slice(self.ws.ft_tile_masks), slice(self.ws.feat_counts),
                       slice(self.ft_w_grad), b as u32, self.ws.ft_out as u32, order_base]
            }
        }?;
        Ok(())
    }

    /// Builds `ws.ft_order`: the batch's positions grouped by stm king bucket in `[0, b)` and by
    /// nstm king bucket in `[b, 2b)` (the latter stored as `b + position`). The order within a
    /// bucket depends on atomic ranking, which only changes scheduling of the forward gather,
    /// never its per-position result.
    fn build_ft_forward_order(&self, b: usize) -> Result<(), Box<dyn std::error::Error>> {
        let king_buckets = self.feature_set.king_buckets();
        let king_stride = self.feature_set.piece_inputs()
            * self
                .feature_set
                .effect_bucket_config()
                .map_or(1, |config| config.nb);
        let bins = 2 * king_buckets;
        memset_zero(&self.stream, &self.ws.ft_order_counts)?;
        memset_zero(&self.stream, &self.ws.ft_order_write_ctr)?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。index 列は
            // `b * max_active` 要素、key 列は `2 * b` 要素。
            cuda_launch! {
                kernel: ft_king_group_keys,
                stream: self.stream, module: self.module, config: cfg_1d(2 * b),
                args: [slice(self.ws.stm_idx_dev), slice(self.ws.nstm_idx_dev),
                       slice(self.ws.nnz_dev), slice(self.ws.ft_order_keys),
                       b as u32, self.ws.max_active as u32,
                       king_stride as u32, king_buckets as u32]
            }
        }?;
        unsafe {
            // SAFETY: 同上。key は `[0, 2 * king_buckets)` に収まり、histogram は
            // `2 * king_buckets + 1` 要素 (末尾は範囲外 key 用で常に 0)。
            cuda_launch! {
                kernel: count_buckets,
                stream: self.stream, module: self.module, config: cfg_1d(2 * b),
                args: [slice(self.ws.ft_order_keys), slice(self.ws.ft_order_counts),
                       (2 * b) as u32, bins as u32]
            }
        }?;
        unsafe {
            // SAFETY: 同上 (single-thread scan、offset は histogram と同じ長さ)。
            cuda_launch! {
                kernel: exclusive_scan_aligned,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.ft_order_counts), slice(self.ws.ft_order_offsets),
                       (bins + 1) as u32, 1_u32]
            }
        }?;
        unsafe {
            // SAFETY: 同上。align 1 の offset なので書き込み先は `[0, 2 * b)` に収まる。
            cuda_launch! {
                kernel: scatter_bucket_perm,
                stream: self.stream, module: self.module, config: cfg_1d(2 * b),
                args: [slice(self.ws.ft_order_keys), slice(self.ws.ft_order_offsets),
                       slice(self.ws.ft_order_write_ctr), slice(self.ws.ft_order),
                       slice(self.ws.ft_order_sorted_keys), (2 * b) as u32, bins as u32]
            }
        }?;
        Ok(())
    }

    /// FT forward for both perspectives in the king-grouped order of `ws.ft_order`, writing the
    /// same activations as `sparse_ft_forward*` would.
    fn launch_ft_forward_ordered(&mut self, b: usize) -> Result<(), Box<dyn std::error::Error>> {
        if self.packed_rows() {
            return self.launch_partial_ft_forward(b);
        }
        self.build_ft_forward_order(b)?;
        let ft_out = self.ws.ft_out;
        let (b_u32, ft_out_u32) = (b as u32, ft_out as u32);
        let (ft_in, max_active) = (self.ws.ft_in as u32, self.ws.max_active as u32);
        let wide = self.feature_set.threat_profile().is_some() && ft_out.is_multiple_of(8);
        let tiles = ft_column_tiles(ft_out, 4);
        // A single grid row denotes the linear layout in the ordered kernel.
        let config = if self.ft_fp16_out
            && self.feature_set.feature_set() == shogi_features::FeatureSet::HalfKaHmMerged
            && self.feature_set.threat_profile().is_none()
            && (2..=u16::MAX as usize).contains(&tiles)
        {
            ft_column_config(b, tiles)
        } else {
            cfg_1d(b * ft_out / 4)
        };
        for (perspective, order_base) in [(0, 0_u32), (1, b_u32)] {
            let indices = if perspective == 0 {
                &self.ws.stm_idx_dev
            } else {
                &self.ws.nstm_idx_dev
            };
            if self.ft_fp16_out {
                let ft_w_h = self
                    .ft_w_h
                    .as_ref()
                    .expect("ft_w_h is Some when ft_fp16 is enabled");
                let output = if perspective == 0 {
                    &self.ws.ft_stm_out_h
                } else {
                    &self.ws.ft_nstm_out_h
                }
                .as_ref()
                .expect("FT f16 activations are allocated when ft_fp16_out is enabled");
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。`ft_order` の
                    // `[order_base, order_base + b)` は `order_base + [0, b)` の並べ替え。
                    // The wider launch also needs rows aligned to eight halves.
                    if wide {
                        cuda_launch! {
                            kernel: sparse_ft_forward_fp16_out_ordered_wide,
                            stream: self.stream, module: self.module, config: cfg_1d(b * ft_out / 8),
                            args: [slice(ft_w_h), slice(indices), slice(self.ws.nnz_dev),
                                   slice(self.ws.ft_order), slice(output), order_base,
                                   b_u32, ft_out_u32, ft_in, max_active]
                        }
                    } else {
                        cuda_launch! {
                            kernel: sparse_ft_forward_fp16_out_ordered,
                            stream: self.stream, module: self.module, config: config,
                            args: [slice(ft_w_h), slice(indices), slice(self.ws.nnz_dev),
                                   slice(self.ws.ft_order), slice(output), order_base,
                                   b_u32, ft_out_u32, ft_in, max_active]
                        }
                    }
                }?;
            } else {
                let output = if perspective == 0 {
                    &self.ws.ft_stm_out
                } else {
                    &self.ws.ft_nstm_out
                };
                if self.ft_fp16 {
                    let ft_w_h = self
                        .ft_w_h
                        .as_ref()
                        .expect("ft_w_h is Some when ft_fp16 is enabled");
                    unsafe {
                        // SAFETY: 同上。
                        cuda_launch! {
                            kernel: sparse_ft_forward_fp16_ordered,
                            stream: self.stream, module: self.module, config: config,
                            args: [slice(ft_w_h), slice(indices), slice(self.ws.nnz_dev),
                                   slice(self.ws.ft_order), slice(output), order_base,
                                   b_u32, ft_out_u32, ft_in, max_active]
                        }
                    }?;
                } else {
                    // factorizer 有効時は畳み込み済み comb (`ft_w_fold32`)、無効時は master。
                    let ft_w_fwd = self.ft_w_fold32.as_ref().unwrap_or(&self.ft_w);
                    unsafe {
                        // SAFETY: 同上。
                        cuda_launch! {
                            kernel: sparse_ft_forward_ordered,
                            stream: self.stream, module: self.module, config: config,
                            args: [slice(ft_w_fwd), slice(indices), slice(self.ws.nnz_dev),
                                   slice(self.ws.ft_order), slice(output), order_base,
                                   b_u32, ft_out_u32, ft_in, max_active]
                        }
                    }?;
                }
            }
        }
        Ok(())
    }

    /// FP32 L1 shared-weight input gradient `output[b, ft_out] = dl1_total @ l1_shared_weight`
    /// with `dense_mm_bwd_input_tiled_wide` (`ft_out` is a multiple of 128).
    fn launch_l1_shared_bwd_input_wide(
        &self,
        b: usize,
        output: &DeviceBuffer<f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        debug_assert!(ft_out.is_multiple_of(64) && b.is_multiple_of(16));
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。`output` は
            // `b * ft_out`、`dl1_total` は `b * l1_out`、weight は `ft_out * l1_out` 要素以上。
            cuda_launch! {
                kernel: dense_mm_bwd_input_tiled_wide,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (((b / 16) * (ft_out / 64)) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.dl1_total), slice(self.l1_shared_weight), slice(output),
                       b as u32, ft_out as u32, l1_out as u32]
            }
        }?;
        Ok(())
    }

    /// Runs the wide and the narrow L1 shared input-gradient kernels on the last step's
    /// `dl1_total`, returning both outputs as bit patterns.
    #[cfg(test)]
    pub(crate) fn l1_shared_bwd_input_bits_for_test(
        &self,
        b: usize,
    ) -> Result<(Vec<u32>, Vec<u32>), Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        let wide = DeviceBuffer::<f32>::zeroed(&self.stream, b * ft_out)?;
        let narrow = DeviceBuffer::<f32>::zeroed(&self.stream, b * ft_out)?;
        self.launch_l1_shared_bwd_input_wide(b, &wide)?;
        unsafe {
            // SAFETY: 同上 (`dense_mm_bwd_input_tiled` は 16 入力の tile)。
            cuda_launch! {
                kernel: dense_mm_bwd_input_tiled,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (((b / 16) * (ft_out / 16)) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.dl1_total), slice(self.l1_shared_weight), slice(narrow),
                       b as u32, ft_out as u32, l1_out as u32]
            }
        }?;
        let bits = |buffer: &DeviceBuffer<f32>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
            Ok(buffer
                .to_host_vec(&self.stream)?
                .iter()
                .map(|v| v.to_bits())
                .collect())
        };
        Ok((bits(&wide)?, bits(&narrow)?))
    }

    /// FT activation backward for both perspectives with the L1 input gradient recomputed from
    /// `dl1_total_sorted` and the L1 / L1-shared weights (`ft_post_grad_from_l1*`).
    #[cfg(feature = "native")]
    fn launch_ft_post_grad_from_l1(
        &mut self,
        b: usize,
        dft_scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
        let ft_out = self.ws.ft_out;
        let l1_out = self.ws.l1_out;
        let padded_b = padded_sort_batch(b, self.num_buckets);
        let config = LaunchConfig {
            grid_dim: (
                (ft_out / 2).div_ceil(FT_POST_FROM_L1_COLUMNS_PER_BLOCK) as u32,
                padded_b.div_ceil(FT_POST_FROM_L1_ROWS_PER_BLOCK) as u32,
                1,
            ),
            block_dim: (FT_POST_FROM_L1_COLUMNS_PER_BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_per_block = FT_POST_FROM_L1_ROWS_PER_BLOCK as u32;
        let num_buckets = self.num_buckets as u32;
        let bucket_only = self.skips_zero_shared();
        let norm_parts = self.inline_ft_norm_parts();
        let variant = bucket_only || norm_parts.is_some();
        // The norm of the kernels for exactly 16 outputs needs the last block to be full.
        let short_norm =
            norm_parts.is_some() && !(ft_out / 2).is_multiple_of(FT_POST_FROM_L1_COLUMNS_PER_BLOCK);
        let general = l1_out > 32
            || short_norm
            || (variant && l1_out != 16)
            || self.u8_activation()
            || self.kept_rows.is_some();
        macro_rules! launch_post_grad {
            (fp16, $args:tt) => {{
                if l1_out == 16 {
                    cuda_launch! {
                        kernel: ft_post_grad_from_l1_16_fp16, stream: self.stream, module: self.module, config: config,
                        args: $args
                    }
                } else {
                    cuda_launch! {
                        kernel: ft_post_grad_from_l1_fp16, stream: self.stream, module: self.module, config: config,
                        args: $args
                    }
                }
            }};
            (fp32, $args:tt) => {{
                if l1_out == 16 {
                    cuda_launch! {
                        kernel: ft_post_grad_from_l1_16, stream: self.stream, module: self.module, config: config,
                        args: $args
                    }
                } else {
                    cuda_launch! {
                        kernel: ft_post_grad_from_l1, stream: self.stream, module: self.module, config: config,
                        args: $args
                    }
                }
            }};
        }
        for (perspective, offset) in [(0, 0_u32), (1, (ft_out / 2) as u32)] {
            if general {
                self.launch_ft_post_grad_from_l1_max(b, dft_scale, perspective, bucket_only)?;
                continue;
            }
            if self.ft_fp16_out {
                let (output, gradient) = if perspective == 0 {
                    (&self.ws.ft_stm_out_h, &self.ws.dft_stm_out_h)
                } else {
                    (&self.ws.ft_nstm_out_h, &self.ws.dft_nstm_out_h)
                };
                let output = output.as_ref().expect("f16 FT activations");
                let gradient = gradient.as_ref().expect("f16 FT activation gradients");
                if variant {
                    let (parts, stride) = norm_parts.unwrap_or((&self.ft_b_grad, 0));
                    let norm_offset = perspective * stride / 2;
                    macro_rules! launch_variant {
                        ($args:tt) => {
                            match (bucket_only, norm_parts.is_some()) {
                                (true, true) => cuda_launch! {
                                    kernel: ft_post_grad_from_l1_16_fp16_bucket_only_norm,
                                    stream: self.stream, module: self.module, config: config, args: $args
                                },
                                (true, false) => cuda_launch! {
                                    kernel: ft_post_grad_from_l1_16_fp16_bucket_only,
                                    stream: self.stream, module: self.module, config: config, args: $args
                                },
                                _ => cuda_launch! {
                                    kernel: ft_post_grad_from_l1_16_fp16_norm,
                                    stream: self.stream, module: self.module, config: config, args: $args
                                },
                            }
                        };
                    }
                    // SAFETY: there are 16 L1 outputs here. The permutation holds each of the `b` rows
                    // once, so each block writes its own cells of `parts`; the kernel without a
                    // norm never accesses that argument.
                    unsafe {
                        launch_variant!([
                            slice(self.ws.dl1_total_sorted),
                            slice(self.ws.bucket_perm_dev),
                            slice(self.ws.bucket_idx_sorted_dev),
                            slice(self.l1_w),
                            slice(self.l1_shared_weight),
                            slice(output),
                            slice(ft_bias),
                            slice(gradient),
                            slice(self.ft_b_grad),
                            slice(self.fp16_clamp_counter),
                            slice(parts),
                            padded_b as u32,
                            ft_out as u32,
                            num_buckets,
                            offset,
                            rows_per_block,
                            self.ft_post_scale(),
                            dft_scale,
                            stride,
                            norm_offset
                        ])
                    }?;
                    continue;
                }
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。permutation と
                    // sorted bucket は `padded_b` 要素で、非負の permutation 値は `b` 未満の行。
                    launch_post_grad!(
                        fp16,
                        [
                            slice(self.ws.dl1_total_sorted),
                            slice(self.ws.bucket_perm_dev),
                            slice(self.ws.bucket_idx_sorted_dev),
                            slice(self.l1_w),
                            slice(self.l1_shared_weight),
                            slice(output),
                            slice(ft_bias),
                            slice(gradient),
                            slice(self.ft_b_grad),
                            slice(self.fp16_clamp_counter),
                            padded_b as u32,
                            ft_out as u32,
                            l1_out as u32,
                            num_buckets,
                            offset,
                            rows_per_block,
                            self.ft_post_scale(),
                            dft_scale
                        ]
                    )
                }?;
            } else {
                let (output, gradient) = if perspective == 0 {
                    (&self.ws.ft_stm_out, &self.ws.dft_stm_out)
                } else {
                    (&self.ws.ft_nstm_out, &self.ws.dft_nstm_out)
                };
                unsafe {
                    // SAFETY: 同上。
                    launch_post_grad!(
                        fp32,
                        [
                            slice(self.ws.dl1_total_sorted),
                            slice(self.ws.bucket_perm_dev),
                            slice(self.ws.bucket_idx_sorted_dev),
                            slice(self.l1_w),
                            slice(self.l1_shared_weight),
                            slice(output),
                            slice(ft_bias),
                            slice(gradient),
                            slice(self.ft_b_grad),
                            padded_b as u32,
                            ft_out as u32,
                            l1_out as u32,
                            num_buckets,
                            offset,
                            rows_per_block,
                            self.ft_post_scale()
                        ]
                    )
                }?;
            }
        }
        if self.ft_fp16_out {
            // The number of kept positions stays on the GPU; the ratio is its expected value.
            let positions = match (&self.kept_rows, &self.sampling) {
                (Some(_), Some(sampling)) => (b as f64 * f64::from(sampling.ratio())) as u64,
                _ => b as u64,
            };
            self.fp16_clamp_elems_written = self
                .fp16_clamp_elems_written
                .saturating_add(2 * positions * ft_out as u64);
        }
        Ok(())
    }

    /// `launch_ft_post_grad_from_l1` for one perspective with more than 32 L1 outputs, an inline
    /// norm, byte activations, only the kept positions or without the shared weights. Uses the smallest instance that holds the outputs.
    #[cfg(feature = "native")]
    fn launch_ft_post_grad_from_l1_max(
        &self,
        b: usize,
        dft_scale: f32,
        perspective: u32,
        bucket_only: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &self.ws;
        let half = (ws.ft_out / 2) as u32;
        let padded_b = padded_sort_batch(b, self.num_buckets);
        let (output, gradient) = match (self.ft_fp16_out, perspective) {
            (true, 0) => (address(&ws.ft_stm_out_h), address(&ws.dft_stm_out_h)),
            (true, _) => (address(&ws.ft_nstm_out_h), address(&ws.dft_nstm_out_h)),
            (false, 0) => (ws.ft_stm_out.cu_deviceptr(), ws.dft_stm_out.cu_deviceptr()),
            (false, _) => (
                ws.ft_nstm_out.cu_deviceptr(),
                ws.dft_nstm_out.cu_deviceptr(),
            ),
        };
        fn address(buffer: &Option<DeviceBuffer<f16>>) -> u64 {
            buffer.as_ref().expect("f16 FT buffer").cu_deviceptr()
        }
        let (norm_parts, norm_stride) = self
            .inline_ft_norm_parts()
            .map_or((0, 0), |(parts, stride)| (parts.cu_deviceptr(), stride));
        let (kept_factors, kept_slots) = match (&self.kept_rows, &self.sampling) {
            (Some(kept), Some(sampling)) => {
                (sampling.factors.cu_deviceptr(), kept.slots.cu_deviceptr())
            }
            _ => (0, 0),
        };
        let args = FtPostGradL1Args {
            l1_output_gradient_sorted: ws.dl1_total_sorted.cu_deviceptr(),
            permutation: ws.bucket_perm_dev.cu_deviceptr(),
            bucket_sorted: ws.bucket_idx_sorted_dev.cu_deviceptr(),
            l1_weights: self.l1_w.cu_deviceptr(),
            shared_weights: self.l1_shared_weight.cu_deviceptr(),
            ft_output: output,
            bias: self.ft_b_qat.as_ref().unwrap_or(&self.ft_b).cu_deviceptr(),
            ft_gradient: gradient,
            bias_gradient: self.ft_b_grad.cu_deviceptr(),
            clamp_counter: self.fp16_clamp_counter.cu_deviceptr(),
            norm_parts,
            kept_factors,
            kept_slots,
            padded_batch: padded_b as u32,
            ft_dimension: ws.ft_out as u32,
            l1_outputs: ws.l1_out as u32,
            num_buckets: self.num_buckets as u32,
            combined_offset: perspective * half,
            rows_per_block: FT_POST_FROM_L1_ROWS_PER_BLOCK as u32,
            scale: self.ft_post_scale(),
            gradient_scale: dft_scale,
            norm_stride,
            norm_offset: perspective * norm_stride / 2,
        };
        let config = LaunchConfig {
            grid_dim: (
                half.div_ceil(FT_POST_FROM_L1_COLUMNS_PER_BLOCK as u32),
                padded_b.div_ceil(FT_POST_FROM_L1_ROWS_PER_BLOCK) as u32,
                1,
            ),
            block_dim: (FT_POST_FROM_L1_COLUMNS_PER_BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        debug_assert!(l1_input_gradient_fused(ws.l1_out));
        if self.kept_rows.is_some() {
            return self.launch_ft_post_grad_kept(args, config, bucket_only);
        }
        // SAFETY: the pointers and sizes describe live allocations of the trainer, in FP16 for the
        // `_fp16` kernels. The byte activations of the `_u8` kernels fill half of an FP16
        // allocation, and the forward pass of the same step wrote them. The permutation holds each of the `b` rows once, so each block writes
        // its own cells of the gradient and of `norm_parts`.
        unsafe {
            if self.u8_activation() {
                match ws.l1_out {
                    ..=16 => cuda_launch! {
                        kernel: ft_post_grad_from_l1_max16_u8, stream: self.stream,
                        module: self.module, config: config, args: [args]
                    },
                    17..=32 => cuda_launch! {
                        kernel: ft_post_grad_from_l1_max32_u8, stream: self.stream,
                        module: self.module, config: config, args: [args]
                    },
                    33..=48 => cuda_launch! {
                        kernel: ft_post_grad_from_l1_max48_u8, stream: self.stream,
                        module: self.module, config: config, args: [args]
                    },
                    _ => cuda_launch! {
                        kernel: ft_post_grad_from_l1_max64_u8, stream: self.stream,
                        module: self.module, config: config, args: [args]
                    },
                }?;
                return Ok(());
            }
            match (self.ft_fp16_out, bucket_only, ws.l1_out) {
                (false, _, ..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (false, _, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, false, ..=16) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max16_fp16, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, false, 17..=32) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max32_fp16, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, false, 33..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48_fp16, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, false, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64_fp16, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, true, ..=16) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max16_fp16_bucket_only, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, true, 17..=32) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max32_fp16_bucket_only, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, true, 33..=48) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max48_fp16_bucket_only, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
                (true, true, _) => cuda_launch! {
                    kernel: ft_post_grad_from_l1_max64_fp16_bucket_only, stream: self.stream,
                    module: self.module, config: config, args: [args]
                },
            }
        }?;
        Ok(())
    }

    /// The last backward's L1 (bucket) input gradient in original row order, `b * ft_out` values.
    /// When `ft_post_grad_from_l1*` recomputed it in place, it is materialized here with
    /// `dense_mm_bwd_input_bucket_tiled_sorted_scatter`.
    #[cfg(test)]
    pub(crate) fn l1_input_gradient_for_test(
        &self,
        b: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        if !l1_input_gradient_fused(l1_out) {
            return Ok(self.ws.dcombined_from_l1.to_host_vec(&self.stream)?[..b * ft_out].to_vec());
        }
        let padded_b = padded_sort_batch(b, self.num_buckets);
        let gradient = DeviceBuffer::<f32>::zeroed(&self.stream, b * ft_out)?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: dense_mm_bwd_input_bucket_tiled_sorted_scatter,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: ((ft_out / 16) as u32, (padded_b / 16) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.dl1_total_sorted), slice(self.l1_w),
                       slice(self.ws.bucket_idx_sorted_dev), slice(self.ws.bucket_perm_dev),
                       slice(gradient), padded_b as u32, ft_out as u32, l1_out as u32,
                       self.num_buckets as u32]
            }
        }?;
        Ok(gradient.to_host_vec(&self.stream)?)
    }

    #[cfg(test)]
    fn combined_original_order_for_test(
        &self,
        b: usize,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let sorted = self.ws.combined_sorted.to_host_vec(&self.stream)?;
        let perm = self.ws.bucket_perm_dev.to_host_vec(&self.stream)?;
        let dim = self.ws.ft_out;
        let mut original = vec![0.0; b * dim];
        for (row, &src) in perm
            .iter()
            .take(padded_sort_batch(b, self.num_buckets))
            .enumerate()
        {
            if src >= 0 {
                original[src as usize * dim..][..dim].copy_from_slice(&sorted[row * dim..][..dim]);
            }
        }
        Ok(original)
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn ft_post_sorted_reference_bits_for_test(
        &self,
        b: usize,
    ) -> Result<BitsCompareTestState, Box<dyn std::error::Error>> {
        let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
        let dim = self.ws.ft_out;
        let reference = DeviceBuffer::<f32>::zeroed(&self.stream, b * dim)?;
        // SAFETY: FT activations have b * dim cells in the selected precision; bias has dim
        // cells and reference owns b * dim output cells on the same stream.
        unsafe {
            if self.ft_fp16_out {
                cuda_launch! {
                    kernel: ft_post_perspective_fwd_fp16,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(b * dim),
                    args: [slice(self.ws.ft_stm_out_h.as_ref().unwrap()),
                        slice(self.ws.ft_nstm_out_h.as_ref().unwrap()), slice(ft_bias),
                        slice_mut(reference), b as u32, dim as u32, self.ft_post_scale()]
                }
            } else {
                cuda_launch! {
                    kernel: ft_post_perspective_fwd,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(b * dim),
                    args: [slice(self.ws.ft_stm_out), slice(self.ws.ft_nstm_out), slice(ft_bias),
                        slice_mut(reference), b as u32, dim as u32, self.ft_post_scale()]
                }
            }
        }?;
        let sorted = self.ws.combined_sorted.to_host_vec(&self.stream)?;
        let perm = self.ws.bucket_perm_dev.to_host_vec(&self.stream)?;
        let inverse = self.ws.bucket_inverse_perm_dev.to_host_vec(&self.stream)?;
        let mut seen = vec![false; b];
        let mut padding = 0;
        for (row, &original) in perm
            .iter()
            .take(padded_sort_batch(b, self.num_buckets))
            .enumerate()
        {
            if original < 0 {
                padding += 1;
                assert!(sorted[row * dim..][..dim].iter().all(|&v| v.to_bits() == 0));
            } else {
                let original = original as usize;
                assert!(original < b && !seen[original]);
                seen[original] = true;
                assert_eq!(inverse[original], row as i32);
            }
        }
        assert!(padding > 0 && seen.iter().all(|&v| v));
        let production = self.combined_original_order_for_test(b)?;
        let reference = reference.to_host_vec(&self.stream)?;
        let nonzero = production.iter().filter(|&&v| v != 0.0).count();
        Ok((
            production.iter().map(|v| v.to_bits()).collect(),
            reference.iter().map(|v| v.to_bits()).collect(),
            nonzero,
        ))
    }

    /// The last forward's `l1_total`, and a host recomputation that adds each term in ascending
    /// input order with `f32::mul_add`: `(bias + x . w[bucket]) + ((x . shared_w) + shared bias)`,
    /// with 0 for the bucket term of an invalid bucket. Returned as `(production bits, reference
    /// bits, nonzero production cells)`.
    #[cfg(all(test, feature = "native"))]
    pub(crate) fn l1_total_sequential_reference_bits_for_test(
        &self,
        b: usize,
    ) -> Result<BitsCompareTestState, Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        let x = self.combined_original_order_for_test(b)?;
        let w = self.l1_w.to_host_vec(&self.stream)?;
        let bias = self.l1_b.to_host_vec(&self.stream)?;
        let shared_w = self.l1_shared_weight.to_host_vec(&self.stream)?;
        let shared_bias = self.l1_shared_bias.to_host_vec(&self.stream)?;
        let buckets = self.ws.bucket_idx_dev.to_host_vec(&self.stream)?;
        let production = self.ws.l1_total.to_host_vec(&self.stream)?[..b * l1_out].to_vec();
        let mut reference = Vec::with_capacity(b * l1_out);
        for row in 0..b {
            let x = &x[row * ft_out..(row + 1) * ft_out];
            let bucket = usize::try_from(buckets[row])
                .ok()
                .filter(|&g| g < self.num_buckets);
            for o in 0..l1_out {
                let bucket_term = bucket.map_or(0.0_f32, |g| {
                    let w = &w[(g * l1_out + o) * ft_out..][..ft_out];
                    x.iter()
                        .zip(w)
                        .fold(bias[g * l1_out + o], |acc, (&xi, &wi)| xi.mul_add(wi, acc))
                });
                let shared = x.iter().enumerate().fold(0.0_f32, |acc, (k, &xi)| {
                    xi.mul_add(shared_w[k * l1_out + o], acc)
                });
                reference.push((bucket_term + (shared + shared_bias[o])).to_bits());
            }
        }
        let nonzero = production.iter().filter(|&&v| v != 0.0).count();
        Ok((
            production.iter().map(|v| v.to_bits()).collect(),
            reference,
            nonzero,
        ))
    }

    /// Recomputes the last backward's FT activation gradients with the materialized FP32 L1 input
    /// gradient (`dense_mm_bwd_input_bucket_tiled_sorted_scatter` + `dense_mm_bwd_input_tiled_wide`,
    /// then the per-element `ft_post_perspective_grad_fused{,_fp16}`) into scratch buffers,
    /// returning `(production bits, reference bits, nonzero production cells)` with stm before
    /// nstm. Above 32 L1 outputs the bucket rows use the sum of both weights, as the kernels do.
    #[cfg(all(test, feature = "native"))]
    pub(crate) fn ft_post_grad_materialized_reference_bits_for_test(
        &mut self,
        b: usize,
    ) -> Result<BitsCompareTestState, Box<dyn std::error::Error>> {
        let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        let padded_b = padded_sort_batch(b, self.num_buckets);
        let n = b * ft_out;
        let from_l1 = DeviceBuffer::<f32>::zeroed(&self.stream, n)?;
        let mut from_shared = DeviceBuffer::<f32>::zeroed(&self.stream, n)?;
        self.launch_l1_shared_bwd_input_wide(b, &from_shared)?;
        let mut weights = self.l1_w.to_host_vec(&self.stream)?;
        if l1_out > 32 {
            let shared = self.l1_shared_weight.to_host_vec(&self.stream)?;
            for (i, w) in weights.iter_mut().enumerate() {
                *w += shared[i % ft_out * l1_out + i / ft_out % l1_out];
            }
            let mut values = from_shared.to_host_vec(&self.stream)?;
            let buckets = self.ws.bucket_idx_sorted_dev.to_host_vec(&self.stream)?;
            let rows = self.ws.bucket_perm_dev.to_host_vec(&self.stream)?;
            for (&row, &bucket) in rows[..padded_b].iter().zip(&buckets) {
                if row >= 0 && (0..self.num_buckets as i32).contains(&bucket) {
                    values[row as usize * ft_out..][..ft_out].fill(0.0);
                }
            }
            from_shared.copy_from_host(&self.stream, &values)?;
        }
        let weights = DeviceBuffer::from_host(&self.stream, &weights)?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: dense_mm_bwd_input_bucket_tiled_sorted_scatter,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: ((ft_out / 16) as u32, (padded_b / 16) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.dl1_total_sorted), slice(weights),
                       slice(self.ws.bucket_idx_sorted_dev), slice(self.ws.bucket_perm_dev),
                       slice(from_l1), padded_b as u32, ft_out as u32, l1_out as u32,
                       self.num_buckets as u32]
            }
        }?;
        let bias_grad = DeviceBuffer::<f32>::zeroed(&self.stream, ft_out)?;
        let clamp = DeviceBuffer::<u64>::zeroed(&self.stream, 1)?;
        let dft_scale = FT_DFT_FP16_BASE_SCALE * (b as f32);
        let config = cfg_1d(n / 2);
        let mut production = Vec::with_capacity(2 * n);
        let mut reference = Vec::with_capacity(2 * n);
        for (perspective, offset) in [(0, 0_u32), (1, (ft_out / 2) as u32)] {
            if self.ft_fp16_out {
                let (output, gradient) = if perspective == 0 {
                    (&self.ws.ft_stm_out_h, &self.ws.dft_stm_out_h)
                } else {
                    (&self.ws.ft_nstm_out_h, &self.ws.dft_nstm_out_h)
                };
                let output = output.as_ref().ok_or("f16 FT activations")?;
                let gradient = gradient.as_ref().ok_or("f16 FT activation gradients")?;
                let scratch = DeviceBuffer::<f16>::zeroed(&self.stream, n)?;
                unsafe {
                    // SAFETY: 同上。
                    cuda_launch! {
                        kernel: ft_post_perspective_grad_fused_fp16,
                        stream: self.stream, module: self.module, config: config,
                        args: [slice(from_l1), slice(from_shared), slice(output), slice(ft_bias),
                               slice(scratch), slice(bias_grad), slice(clamp), b as u32,
                               ft_out as u32, offset, ft_out as u32, self.ft_post_scale(), dft_scale]
                    }
                }?;
                let bits =
                    |buffer: &DeviceBuffer<f16>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                        Ok(buffer.to_host_vec(&self.stream)?[..n]
                            .iter()
                            .map(|v| u32::from(v.to_bits()))
                            .collect())
                    };
                production.extend(bits(gradient)?);
                reference.extend(bits(&scratch)?);
            } else {
                let (output, gradient) = if perspective == 0 {
                    (&self.ws.ft_stm_out, &self.ws.dft_stm_out)
                } else {
                    (&self.ws.ft_nstm_out, &self.ws.dft_nstm_out)
                };
                let scratch = DeviceBuffer::<f32>::zeroed(&self.stream, n)?;
                unsafe {
                    // SAFETY: 同上。
                    cuda_launch! {
                        kernel: ft_post_perspective_grad_fused,
                        stream: self.stream, module: self.module, config: config,
                        args: [slice(from_l1), slice(from_shared), slice(output), slice(ft_bias),
                               slice(scratch), slice(bias_grad), b as u32, ft_out as u32, offset,
                               ft_out as u32, self.ft_post_scale()]
                    }
                }?;
                let bits =
                    |buffer: &DeviceBuffer<f32>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                        Ok(buffer.to_host_vec(&self.stream)?[..n]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect())
                    };
                production.extend(bits(gradient)?);
                reference.extend(bits(&scratch)?);
            }
        }
        let changed = production
            .iter()
            .filter(|&&bits| bits & 0x7fff_ffff != 0)
            .count();
        Ok((production, reference, changed))
    }

    /// stm-side overwrite gather that skips rows outside `ws.ft_active_rows`.
    fn launch_ft_stm_gather_active(
        &self,
        config: LaunchConfig,
        dft_inv_scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (ft_in, ft_out) = (self.ws.ft_in as u32, self.ws.ft_out as u32);
        if self.ft_fp16_out {
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: gather_and_sum_per_feature_overwrite_fp16_active,
                    stream: self.stream, module: self.module, config: config,
                    args: [slice(self.ws.dft_stm_out_h.as_ref()
                               .expect("dft_stm_out_h is Some when ft_fp16_out is enabled")),
                           slice(self.ws.feat_positions), slice(self.ws.feat_offsets),
                           slice(self.ft_w_grad), slice(self.ws.ft_active_rows),
                           ft_in, ft_out, dft_inv_scale]
                }
            }?;
        } else {
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: gather_and_sum_per_feature_overwrite_active,
                    stream: self.stream, module: self.module, config: config,
                    args: [slice(self.ws.dft_stm_out), slice(self.ws.feat_positions),
                           slice(self.ws.feat_offsets), slice(self.ft_w_grad),
                           slice(self.ws.ft_active_rows), ft_in, ft_out]
                }
            }?;
        }
        Ok(())
    }

    /// Factorizer virtual-row gradient reduction that reads rows outside `ws.ft_active_rows`
    /// as zero.
    fn launch_ft_reduce_active(&self, ft_out: usize) -> Result<(), Box<dyn std::error::Error>> {
        let (bounds, piece_inputs, fold_mode) =
            ft_factorize_host::fold_kernel_args(&self.feature_set);
        let virtual_rows = self.feature_set.ft_factorize_virtual_rows();
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。勾配は train 形状、
            // `ft_active_rows` は実行数 (`bounds` の上位 32 bit) と同じ長さ。
            cuda_launch! {
                kernel: ft_reduce_virtual_grad_active,
                stream: self.stream, module: self.module, config: cfg_1d(virtual_rows * ft_out),
                args: [slice(self.ft_w_grad), slice(self.ws.ft_active_rows),
                       slice(self.threat_pair_starts), bounds, ft_out as u32, piece_inputs,
                       fold_mode]
            }
        }?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn set_ft_fused_optimizer_enabled_for_test(&mut self, enabled: bool) {
        self.ft_fused_optimizer_disabled = !enabled;
    }

    #[cfg(test)]
    pub(crate) fn set_step_count_for_test(&mut self, step_count: u64) {
        self.step_count = step_count;
    }

    #[cfg(test)]
    pub(crate) fn set_skip_optimizer_for_test(&mut self, skip: bool) {
        self.skip_optimizer_for_test = skip;
    }

    /// FP32 FT activation gradients `(dft_stm, dft_nstm)` the last backward fed to the sparse
    /// gather, `b * ft_out` each.
    #[cfg(test)]
    pub(crate) fn ft_output_grads_to_host_for_test(
        &self,
        b: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Box<dyn std::error::Error>> {
        let n = b * self.ws.ft_out;
        Ok((
            self.ws.dft_stm_out.to_host_vec(&self.stream)?[..n].to_vec(),
            self.ws.dft_nstm_out.to_host_vec(&self.stream)?[..n].to_vec(),
        ))
    }

    /// Runs the king-ordered FT forward and the unordered `sparse_ft_forward*` kernel on the
    /// inputs of the last step, returning `(order, ordered bits, unordered bits)` with the stm
    /// activations followed by the nstm ones.
    #[cfg(test)]
    pub(crate) fn ft_forward_orders_to_host_for_test(
        &mut self,
        b: usize,
    ) -> Result<FtForwardOrderTestState, Box<dyn std::error::Error>> {
        // Rows the ordered launch fails to write would otherwise still hold the last step's
        // activations and compare equal.
        memset_zero(&self.stream, &self.ws.ft_stm_out)?;
        memset_zero(&self.stream, &self.ws.ft_nstm_out)?;
        if let (Some(stm), Some(nstm)) = (&self.ws.ft_stm_out_h, &self.ws.ft_nstm_out_h) {
            memset_zero(&self.stream, stm)?;
            memset_zero(&self.stream, nstm)?;
        }
        if self.packed_rows() {
            self.launch_partial_ft_forward(b)?;
        } else {
            self.launch_ft_forward_ordered(b)?;
        }
        let ft_out = self.ws.ft_out;
        let n = b * ft_out;
        let read_f32 =
            |buffer: &DeviceBuffer<f32>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                Ok(buffer.to_host_vec(&self.stream)?[..n]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect())
            };
        let read_f16 =
            |buffer: &DeviceBuffer<f16>| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
                Ok(buffer.to_host_vec(&self.stream)?[..n]
                    .iter()
                    .map(|v| u32::from(v.to_bits()))
                    .collect())
            };
        let mut ordered = Vec::with_capacity(2 * n);
        let mut unordered = Vec::with_capacity(2 * n);
        let (b_u32, ft_out_u32) = (b as u32, ft_out as u32);
        let (ft_in, max_active) = (self.ws.ft_in as u32, self.ws.max_active as u32);
        for perspective in 0..2 {
            let indices = if perspective == 0 {
                &self.ws.stm_idx_dev
            } else {
                &self.ws.nstm_idx_dev
            };
            if self.ft_fp16_out {
                let output = if perspective == 0 {
                    &self.ws.ft_stm_out_h
                } else {
                    &self.ws.ft_nstm_out_h
                };
                ordered.extend(read_f16(output.as_ref().expect("f16 activations"))?);
                let scratch = DeviceBuffer::<f16>::zeroed(&self.stream, n)?;
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // 直後の読み出し (stream 同期) まで生存する device allocation。
                    cuda_launch! {
                        kernel: sparse_ft_forward_fp16_out,
                        stream: self.stream, module: self.module, config: cfg_1d(n / 4),
                        args: [slice(self.ft_w_h.as_ref().expect("ft_w_h")), slice(indices),
                               slice(self.ws.nnz_dev), slice(scratch),
                               b_u32, ft_out_u32, ft_in, max_active]
                    }
                }?;
                unordered.extend(read_f16(&scratch)?);
            } else {
                let output = if perspective == 0 {
                    &self.ws.ft_stm_out
                } else {
                    &self.ws.ft_nstm_out
                };
                ordered.extend(read_f32(output)?);
                let scratch = DeviceBuffer::<f32>::zeroed(&self.stream, n)?;
                if let Some(ft_w_h) = self.ft_w_h.as_ref().filter(|_| self.ft_fp16) {
                    unsafe {
                        // SAFETY: 同上。
                        cuda_launch! {
                            kernel: sparse_ft_forward_fp16,
                            stream: self.stream, module: self.module, config: cfg_1d(n / 4),
                            args: [slice(ft_w_h), slice(indices), slice(self.ws.nnz_dev),
                                   slice(scratch), b_u32, ft_out_u32, ft_in, max_active]
                        }
                    }?;
                } else {
                    let ft_w_fwd = self.ft_w_fold32.as_ref().unwrap_or(&self.ft_w);
                    unsafe {
                        // SAFETY: 同上。
                        cuda_launch! {
                            kernel: sparse_ft_forward,
                            stream: self.stream, module: self.module, config: cfg_1d(n / 4),
                            args: [slice(ft_w_fwd), slice(indices), slice(self.ws.nnz_dev),
                                   slice(scratch), b_u32, ft_out_u32, ft_in, max_active]
                        }
                    }?;
                }
                unordered.extend(read_f32(&scratch)?);
            }
        }
        let order = self.ws.ft_order.to_host_vec(&self.stream)?[..2 * b].to_vec();
        Ok((order, ordered, unordered))
    }

    /// Per-column FT squared sums the last fused step accumulated for the current weights, or
    /// `None` when the next fused step recomputes them with a reduce pass.
    #[cfg(test)]
    pub(crate) fn ft_fused_norm_sums_to_host_for_test(
        &self,
    ) -> Result<Option<Vec<f64>>, Box<dyn std::error::Error>> {
        if !self.ft_norm_sums_current {
            return Ok(None);
        }
        Ok(Some(self.ft_norm_sums.to_host_vec(&self.stream)?))
    }

    /// Device-side FT forward weights (FP16 mirror or factorizer comb, widened to `f32`) and
    /// the FT gradient buffer, for comparing optimizer paths in tests.
    #[cfg(test)]
    pub(crate) fn ft_forward_state_to_host_for_test(
        &self,
    ) -> Result<FtForwardTestState, Box<dyn std::error::Error>> {
        let forward = if let Some(half) = self.ft_w_h.as_ref().or(self.partial_ft_w_h.as_ref()) {
            Some(
                half.to_host_vec(&self.stream)?
                    .into_iter()
                    .map(|value| value as f32)
                    .collect(),
            )
        } else if let Some(comb) = self.ft_w_fold32.as_ref() {
            Some(comb.to_host_vec(&self.stream)?)
        } else {
            None
        };
        let mut grad = self.ft_w_grad.to_host_vec(&self.stream)?;
        // Rows the last backward skipped hold stale values that the fused step read as zero.
        if self.ft_grad_active_rows_only {
            let active = self.ws.ft_active_rows.to_host_vec(&self.stream)?;
            for (row, _) in active
                .into_iter()
                .enumerate()
                .filter(|&(_, live)| live == 0)
            {
                let (start, width) = self.feature_set.ft_row_layout(row, self.ws.ft_out);
                grad[start..start + width].fill(0.0);
            }
        }
        Ok((forward, grad))
    }

    /// Launches the fused FT update. With the factorizer, virtual rows are updated first and
    /// real rows second, so the comb written by the second launch reads final virtual rows.
    /// `norm_lr` is the scheduled LR the separate `norm_loss_apply` path uses.
    fn launch_ft_fused_optimizer(
        &mut self,
        ft_out: usize,
        norm_lr: f32,
        step: FtFusedStep,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_factorize = self.feature_set.ft_factorize();
        let train_n = self.feature_set.train_ft_weight_len(ft_out);
        let real_n = self.feature_set.ft_weight_len(ft_out);
        if ft_out == 0
            || !ft_out.is_multiple_of(4)
            || !real_n.is_multiple_of(4)
            || !train_n.is_multiple_of(4)
        {
            return Err(
                "fused FT optimizer requires a positive width and row boundaries divisible by 4"
                    .into(),
            );
        }
        let (bounds, piece_inputs, fold_mode) = if ft_factorize {
            ft_factorize_host::fold_kernel_args(&self.feature_set)
        } else {
            (0, 0, 0)
        };
        let mut flags = 0;
        if matches!(self.ft_w_m, MomentBuf::F16(_)) {
            flags |= FT_FUSED_HALF_STATE;
        }
        let norm_factor = self.norm_loss_factor.unwrap_or(0.0);
        if self.norm_loss_factor.is_some() {
            flags |= FT_FUSED_NORM_LOSS | FT_FUSED_ACCUMULATE_NORMS;
        }
        // A lookahead leaves equal master and slow weights, so only the master is written and
        // `ft_slow_in_master` records that the slow buffer is outdated. The next other update
        // then writes its result over that buffer and leaves the slow weights where they are.
        // Host-resident slow weights cannot take the master's place.
        let slow_in_master = self.ft_slow_in_master;
        let move_master = slow_in_master && !step.lookahead;
        let keep_slow = step.lookahead && !self.ft_w_slow.is_mapped();
        if step.lookahead {
            flags |= FT_FUSED_LOOKAHEAD;
        }
        if keep_slow {
            flags |= FT_FUSED_KEEP_SLOW;
        }
        if self.ft_grad_active_rows_only {
            flags |= FT_FUSED_ACTIVE_ROWS;
        }
        let output_flags = if ft_factorize {
            if self.ft_fp16 {
                FT_FUSED_OUT_COMB_F16
            } else {
                FT_FUSED_OUT_COMB_F32
            }
        } else if self.ft_w_h.is_some() {
            FT_FUSED_OUT_MIRROR_F16
        } else if self.ft_b_qat.is_some() && self.ft_w_fold32.is_some() {
            FT_FUSED_OUT_COMB_F32
        } else {
            0
        };
        let width = self.feature_set.threat_width(ft_out);
        let real_piece_end = self.ft_threat_start();
        let piece_rows = real_piece_end / ft_out;
        let virtual_piece_end = if ft_factorize {
            let piece_virtual_rows = self.feature_set.ft_factorize_virtual_rows()
                - self.feature_set.threat_factorize_pair_count();
            real_n + piece_virtual_rows * ft_out
        } else {
            real_n
        };
        let packed_output = self.partial_fused_output();
        let [_, pair_lr, square_lr, king_lr, piece_lr, threat_lr] = self.ft_range_rates(step.lr);
        let windows = self.ft_windows(step.beta1);
        let idle_moments = self.ft_idle_moments(step.beta1)?;
        let pair_end = self.threat_square_base();
        let square_end = self.king_region_base();
        // Each launch uses a uniform packed row width; virtual rows precede the real updates.
        let ranges = if self.packed_rows() {
            [
                (real_n, virtual_piece_end, 0, ft_out, step.lr),
                (virtual_piece_end, pair_end, 0, width, pair_lr),
                (pair_end, square_end, 0, width, square_lr),
                (square_end, train_n, 0, ft_out, king_lr),
                (0, real_piece_end, packed_output, ft_out, piece_lr),
                (real_piece_end, real_n, packed_output, width, threat_lr),
            ]
        } else {
            let split_for_qat = self.ft_b_qat.is_some() && self.feature_set.threat_dims() != 0;
            let split = if !split_for_qat
                && self.optim_groups.ft_piece_lr_mult == self.optim_groups.threat_lr_mult
            {
                real_n
            } else {
                real_piece_end
            };
            // A pair-row multiplier other than 1 splits the virtual block at the pair rows.
            let piece_virtual_end = if pair_lr == step.lr {
                train_n
            } else {
                train_n - self.feature_set.threat_factorize_pair_count() * ft_out
            };
            [
                (real_n, piece_virtual_end, 0, ft_out, step.lr),
                (piece_virtual_end, train_n, 0, ft_out, pair_lr),
                (0, split, output_flags, ft_out, piece_lr),
                (split, real_n, output_flags, ft_out, threat_lr),
                (0, 0, 0, ft_out, step.lr),
                (0, 0, 0, ft_out, step.lr),
            ]
        };
        for (range, (begin, end, out, row_width, row_lr)) in ranges.into_iter().enumerate() {
            if begin == end {
                continue;
            }
            let mut launch_flags = flags | out;
            let starts_at_threat = begin == real_piece_end && begin < real_n;
            if out != 0 && self.ft_b_qat.is_some() {
                launch_flags |= FT_FUSED_QAT;
                if self.partial_forward == PartialForward::ColumnTileI8 {
                    launch_flags |= FT_FUSED_I8_CLAMP;
                }
                if self.ft_qa == FtQa::Qa255 {
                    launch_flags |= FT_FUSED_QA_255;
                }
                if starts_at_threat {
                    launch_flags |= FT_FUSED_THREAT;
                }
            }
            if begin >= real_n {
                launch_flags &= !FT_FUSED_ACTIVE_ROWS;
            }
            let active_row_base = if starts_at_threat {
                piece_rows as u32
            } else {
                0
            };
            let packed_comb = out & FT_FUSED_OUT_PACKED != 0;
            let output_mode = out & !FT_FUSED_OUT_PACKED;
            let fold_rows = if packed_comb && ft_factorize {
                self.partial_ft_virtual_rows
                    .as_ref()
                    .expect("packed FT virtual rows")
            } else {
                &self.threat_pair_starts
            };
            let fold_bounds = if packed_comb && ft_factorize {
                if starts_at_threat {
                    virtual_piece_end as u64
                } else {
                    real_n as u64
                }
            } else {
                bounds
            };
            let (extra_partners, extra_base) = if packed_comb && starts_at_threat {
                self.threat_squares
                    .as_ref()
                    .map(|t| (&t.partners, pair_end as u64))
            } else if packed_comb {
                self.king_regions
                    .as_ref()
                    .map(|t| (&t.partners, square_end as u64))
            } else {
                None
            }
            .unwrap_or((fold_rows, 0));
            let slow = if slow_in_master {
                &self.ft_w
            } else {
                &self.ft_w_slow
            };
            let output = if move_master {
                &self.ft_w_slow
            } else {
                &self.ft_w
            };
            let norms = self
                .ft_interval
                .as_ref()
                .map_or(&self.ft_norms, |window| &window.norm_products);
            let window = windows.map(|windows| windows[range]);
            // Virtual rows always have a gradient.
            let idle = idle_moments.filter(|_| begin < real_n);
            let config = ft_fused_launch_config(end - begin, row_width, self.optimizer_rows)?;
            macro_rules! launch_update {
                ([$($args:tt)*]) => {
                    match (window, idle) {
                        (Some(window), Some(idle)) => cuda_launch! {
                            kernel: ft_window_optimizer_step_idle_moments, stream: self.stream,
                            module: self.module, config: config, args: [$($args)*, window, idle]
                        },
                        (Some(window), None) => cuda_launch! {
                            kernel: ft_window_optimizer_step, stream: self.stream,
                            module: self.module, config: config, args: [$($args)*, window]
                        },
                        (None, Some(idle)) => cuda_launch! {
                            kernel: ft_fused_optimizer_step_idle_moments, stream: self.stream,
                            module: self.module, config: config, args: [$($args)*, idle]
                        },
                        (None, None) => cuda_launch! {
                            kernel: ft_fused_optimizer_step, stream: self.stream,
                            module: self.module, config: config, args: [$($args)*]
                        },
                    }
                };
            }
            // Unused pointer slots (`slow` without lookahead, the norm buffers without norm-loss,
            // the active-row mask without `FT_FUSED_ACTIVE_ROWS`, the forward output when
            // `out == 0`) receive a live buffer the kernel never touches.
            macro_rules! launch {
                ($m:expr, $v:expr, $forward:expr) => {{
                    debug_assert!(self.ft_w.cu_deviceptr().is_multiple_of(16));
                    debug_assert!(self.ft_w_grad.cu_deviceptr().is_multiple_of(16));
                    debug_assert!(self.ft_w_slow.cu_deviceptr().is_multiple_of(16));
                    let state_alignment = if flags & FT_FUSED_HALF_STATE != 0 { 8 } else { 16 };
                    debug_assert!($m.cu_deviceptr().is_multiple_of(state_alignment));
                    debug_assert!($v.cu_deviceptr().is_multiple_of(state_alignment));
                    let output_alignment = if output_mode == FT_FUSED_OUT_COMB_F32 { 16 } else { 8 };
                    debug_assert!($forward.cu_deviceptr().is_multiple_of(output_alignment));
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。`[begin, end)` は
                        // train 形状の `ft_w` / moment / grad / slow / output の範囲内で、output と
                        // slow は `ft_w` と同じ buffer でも各 thread が自分の要素を読んでから書く。forward output は
                        // `out != 0` のとき `end` 要素分の容量を持つ (comb は real 行、mirror は train 行)。
                        // norm 系 buffer は `ft_out` 要素。cudaMalloc base pointers と 4 要素境界で
                        // float4 / 4 x f16 が整列し、ft_out % 4 == 0 で vector は行を跨がない。
                        launch_update!([
                            slice(self.ft_w), slice_mut($m), slice_mut($v),
                            slice(self.ft_w_grad), slice(slow), slice(output),
                            slice(norms), slice_mut(self.ft_norm_sums),
                            slice(self.ws.ft_active_rows), active_row_base,
                            slice_mut($forward),
                            slice(fold_rows), slice(extra_partners), extra_base,
                            fold_bounds, row_width as u32, ft_out as u32,
                            piece_inputs, fold_mode, begin as u64, end as u64,
                            norm_lr, norm_factor, EPS, row_lr, step.step_size, step.denom,
                            step.weight_decay, step.beta1, self.optimizer.kernel_beta2(BETA2), step.eps,
                            W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX, FT_OPT_M_SCALE,
                            FT_OPT_V_SCALE, RANGER_ALPHA, launch_flags
                        ])
                    }?
                }};
            }
            macro_rules! with_forward {
                ($m:expr, $v:expr) => {
                    if packed_comb && self.ft_fp16 {
                        let half = self.partial_ft_w_h.as_mut().expect("packed FP16 FT cache");
                        launch!($m, $v, half)
                    } else {
                        match (output_mode, self.ft_w_h.as_mut(), self.ft_w_fold32.as_mut()) {
                            (FT_FUSED_OUT_COMB_F32, _, Some(comb)) => launch!($m, $v, comb),
                            (FT_FUSED_OUT_MIRROR_F16 | FT_FUSED_OUT_COMB_F16, Some(half), _) => {
                                launch!($m, $v, half)
                            }
                            (0, _, _) => launch!($m, $v, self.ft_w_slow),
                            _ => unreachable!("fused FT output buffer matches the precision flags"),
                        }
                    }
                };
            }
            match (&mut self.ft_w_m, &mut self.ft_w_v) {
                (MomentBuf::F16(m), MomentBuf::F16(v)) => with_forward!(m, v),
                (MomentBuf::F32(m), MomentBuf::F32(v)) => with_forward!(m, v),
                _ => unreachable!("ft_w m and v moment buffers always share precision"),
            }
        }
        if move_master {
            std::mem::swap(&mut self.ft_w, &mut self.ft_w_slow);
        }
        self.ft_slow_in_master = keep_slow;
        self.mark_ft_moment_rows(false)?;
        if self.norm_loss_factor.is_some() {
            self.ft_norm_sums_current = true;
        }
        Ok(())
    }

    /// Writes the slow FT weights back to their own buffer, for code that updates `ft_w` in place.
    fn restore_ft_slow(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.ft_slow_in_master {
            let master = self.ft_w.to_host_vec(&self.stream)?;
            self.ft_w_slow.copy_from_host(&self.stream, &master)?;
            self.ft_slow_in_master = false;
        }
        Ok(())
    }

    pub(crate) fn configure_precision_diagnostic(
        &mut self,
        ctx: &CudaContext,
        steps: Vec<u64>,
        count: usize,
        seed: u64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.packed_rows() {
            return Err("--precision-steps conflicts with a partial --threat-width and with the options that use the packed row layout (--ft-update-interval, --ft-i8-clamp, --ft-grad-gather-i8 and --threat-square-factorize)".into());
        }
        self.precision_diagnostic = Some(crate::precision_diagnostics::Diagnostic::new(
            &self.stream,
            self.ft_w.len(),
            steps,
            count,
            seed,
        )?);
        // Native zeroed allocations use the default stream rather than the compute stream.
        ctx.synchronize()?;
        Ok(())
    }

    fn precision_snapshot(&self, after: bool) -> Result<(), Box<dyn std::error::Error>> {
        let d = self
            .precision_diagnostic
            .as_ref()
            .expect("configured diagnostic");
        let mirror = self.ft_w_h.as_ref().unwrap_or(&d.dummy_mirror);
        // SAFETY: indices are unique and bounded by the training FT allocation. Mirror reads
        // are bounded by base_elements, and records has thirteen floats per sampled element.
        unsafe {
            cuda_launch! {
                kernel: precision_snapshot,
                stream: self.stream, module: self.module, config: cfg_1d(d.indices.len()),
                args: [slice(self.ft_w), slice(mirror), slice(d.device_indices), slice(d.records),
                    d.indices.len() as u32, (self.feature_set.ft_in() * self.ws.ft_out) as u32,
                    i32::from(self.ft_w_h.is_some()), i32::from(after)]
            }
        }?;
        Ok(())
    }

    fn precision_optimizer(
        &self,
        lr: f32,
        step_size: f32,
        denom: i32,
        decay: f32,
        beta1: f32,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let Some(d) = self
            .precision_diagnostic
            .as_ref()
            .filter(|d| d.steps.contains(&self.step_count))
        else {
            return Ok(false);
        };
        let optimizer_eps = self
            .optimizer
            .kernel_scalars(
                self.step_count,
                self.beta1(),
                BETA2,
                N_SMA_THRESHOLD,
                EPS,
                self.adam_bias_correction,
            )
            .2;
        let mirror = self.ft_w_h.as_ref().unwrap_or(&d.dummy_mirror);
        macro_rules! launch_precision {
            ($m:expr, $v:expr) => {{
                // SAFETY: indices are bounded by the FT buffers, and record capacity is
                // thirteen floats per sample. All allocations remain live through readback.
                unsafe {
                    cuda_launch! {
                        kernel: precision_radam_step,
                        stream: self.stream, module: self.module, config: cfg_1d(self.ft_w.len()),
                        args: [slice(self.ft_w), slice($m), slice($v), slice(self.ft_w_grad),
                            slice(mirror), slice(d.device_indices), slice(d.records),
                            lr, step_size, denom, decay, beta1, self.optimizer.kernel_beta2(BETA2), optimizer_eps,
                            W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX, FT_OPT_M_SCALE, FT_OPT_V_SCALE,
                            self.ft_w.len() as u32, d.indices.len() as u32,
                            i32::from(self.fp16_opt_state),
                            i32::from(self.ft_w_h.is_some() && !self.feature_set.ft_factorize()), self.ft_mirror_qat()]
                    }
                }
            }};
        }
        match (&self.ft_w_m, &self.ft_w_v) {
            (MomentBuf::F16(m), MomentBuf::F16(v)) => {
                launch_precision!(m, v)?;
            }
            (MomentBuf::F32(m), MomentBuf::F32(v)) => {
                launch_precision!(m, v)?;
            }
            _ => unreachable!("FT moments share precision"),
        }
        Ok(true)
    }

    fn precision_finish(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.precision_snapshot(true)?;
        let d = self
            .precision_diagnostic
            .as_ref()
            .expect("configured diagnostic");
        let records = d.records.to_host_vec(&self.stream)?;
        let base_elements = (self.feature_set.ft_in() * self.ws.ft_out) as u32;
        let groups = crate::precision_diagnostics::summarize(
            &d.indices,
            &records,
            base_elements,
            self.fp16_opt_state,
            self.ft_w_h.is_some(),
        );
        let report = serde_json::json!({
            "schema_version": 1, "step": self.step_count, "scope": "single_optimizer_step",
            "backend": "native-cuda", "sampling": "uniform_elements_without_replacement_fixed_splitmix64",
            "seed": d.seed, "sample_count": d.indices.len(), "population_elements": self.ft_w.len(),
            "base_elements": base_elements, "ft_out": self.ws.ft_out,
            "moment_storage": if self.fp16_opt_state { "scaled_fp16" } else { "fp32" },
            "m_scale": if self.fp16_opt_state { FT_OPT_M_SCALE } else { 1.0 },
            "v_scale": if self.fp16_opt_state { FT_OPT_V_SCALE } else { 1.0 },
            "forward_fp16_enabled": self.ft_w_h.is_some(), "factorized_forward": self.feature_set.ft_factorize(),
            "norm_loss_factor": self.norm_loss_factor,
            "lookahead_applied": self.optimizer.uses_lookahead() && self.step_count.is_multiple_of(RANGER_K),
            "base": groups[0], "virtual": groups[1],
        });
        println!("[precision] {report}");
        Ok(())
    }
}

use crate::arch::FT_POST_FROM_L1_MAX_OUTPUTS;
use gpu_kernels::pointwise::wdl_jitter::WdlBlend;
use gpu_kernels::sparse::ft_factorize::FT_FACTORIZE_BASE;
use gpu_runtime::{CudaContext, CudaModule, CudaStream, DeviceBuffer, LaunchConfig, cuda_launch};
use nnue_format::ArchKind;
use nnue_format::LayerStackWeights;
use nnue_train::dataloader::BucketMode;
use nnue_train::init::{self, LayerStackInit, WeightShape};
use nnue_train::optimizer::OptimizerKind;
use nnue_train::trainer::{CheckpointProducer, LossKind, TILED_BATCH_ALIGNMENT};
use shogi_features::FeatureSetSpec;

use crate::ft_factorize_host::{self, FoldComb};
use crate::*;
use crate::{arch::*, ckpt::*, kernel_module::*, trainer_common::*};

fn cfg_partial_ft_narrow(batch: usize, rows: usize, width: usize) -> LaunchConfig {
    let lanes = if cfg!(feature = "native") && rows.is_multiple_of(8) && width.is_multiple_of(8) {
        4
    } else {
        1
    };
    cfg_partial_ft_1d(batch * rows / lanes)
}

fn cfg_partial_ft_1d(elements: usize) -> LaunchConfig {
    let mut config = cfg_1d(1);
    config.grid_dim.0 = u32::try_from(elements.max(1).div_ceil(config.block_dim.0 as usize))
        .expect("compact FT requires too many CUDA blocks");
    config
}

fn validate_unfused_ft_optimizer_len(elements: usize) -> Result<(), Box<dyn std::error::Error>> {
    if u32::try_from(elements).is_err() {
        return Err(format!(
            "The unfused FT optimizer supports at most {} weights, but this configuration has \
             {elements}. Reduce --ft-out or --threat-width, or use the native fused FT optimizer.",
            u32::MAX
        )
        .into());
    }
    Ok(())
}

fn ft_moment(
    stream: &CudaStream,
    n: usize,
    fp16: bool,
    host: bool,
) -> Result<MomentBuf, Box<dyn std::error::Error>> {
    if !host {
        return MomentBuf::zeroed(stream, n, fp16);
    }
    #[cfg(feature = "native")]
    return MomentBuf::zeroed_mapped(stream, n, fp16);
    #[cfg(not(feature = "native"))]
    {
        Err("--ft-state-host requires the native backend".into())
    }
}

fn ft_slow(
    stream: &CudaStream,
    n: usize,
    host: bool,
) -> Result<DeviceBuffer<f32>, Box<dyn std::error::Error>> {
    if !host {
        return Ok(DeviceBuffer::<f32>::zeroed(stream, n)?);
    }
    #[cfg(feature = "native")]
    return Ok(DeviceBuffer::<f32>::zeroed_mapped(stream, n)?);
    #[cfg(not(feature = "native"))]
    {
        Err("--ft-state-host requires the native backend".into())
    }
}

struct StepContext<'a> {
    lr: f32,
    wdl_lambda: WdlBlend,
    loss: LossKind,
    validate: bool,
    forward_output: bool,
    profile_step: bool,
    prof_t0: &'a mut std::time::Instant,
    b: usize,
    b_u32: u32,
    ft_out: usize,
    l1_out: usize,
    l1_effective: usize,
    l2_in: usize,
    l2_out: usize,
    n_out_tiles: usize,
    padded_b: usize,
    /// tf32 per-bucket cuBLAS 経路が使う `segs[g] = (sorted 開始行, real row 数)`。
    /// forward / backward で同一値を使うため step 頭で一度だけ算出する
    /// ([`GpuTrainer::l1_bucket_segments`])。non-tf32 経路では参照されない。
    bucket_segments: [(u32, u32); MAX_SUPPORTED_NUM_BUCKETS],
    shared_from_buckets: bool,
    /// The forward pass also computes the loss and all gradients down to `dl1_total`.
    fused_tail: bool,
}

pub(crate) struct StepOptions<'a> {
    lr: f32,
    wdl_lambda: WdlBlend,
    loss: LossKind,
    validate: bool,
    /// true なら loss kernel を launch せず、forward 完了時点で `net_output` を
    /// 読んで early return する ([`GpuTrainer::forward_step`] 用)。
    forward_output: bool,
    profile_step: bool,
    prof_t0: &'a mut std::time::Instant,
}

#[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
pub(crate) type LayerStackRawCheckpointState =
    (u64, Vec<(&'static str, crate::ckpt::RawCkptGroup)>);

#[cfg(all(test, feature = "native"))]
pub(crate) struct DenseWeightGradTestData {
    pub(crate) input: Vec<f32>,
    pub(crate) output_grad: Vec<f32>,
    pub(crate) weight_grad: Vec<f32>,
}

struct SharedDenseLayerState {
    w: DeviceBuffer<f32>,
    w_m: DeviceBuffer<f32>,
    w_v: DeviceBuffer<f32>,
    w_slow: DeviceBuffer<f32>,
    w_grad: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
    b_m: DeviceBuffer<f32>,
    b_v: DeviceBuffer<f32>,
    b_slow: DeviceBuffer<f32>,
    b_grad: DeviceBuffer<f32>,
    folded_w: DeviceBuffer<f32>,
    folded_b: DeviceBuffer<f32>,
}

struct EffectiveL1 {
    w: DeviceBuffer<f32>,
    b: DeviceBuffer<f32>,
}

struct StackSharedDelta {
    l2: SharedDenseLayerState,
    l3: SharedDenseLayerState,
}

impl<'a> StepContext<'a> {
    fn new(
        trainer: &GpuTrainer,
        batch: &BatchData,
        options: StepOptions<'a>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let b = batch.n_pos;
        if !b.is_multiple_of(TILED_BATCH_ALIGNMENT) {
            return Err(format!(
                "tiled dense kernels require a position count divisible by {TILED_BATCH_ALIGNMENT} (got {b})"
            )
            .into());
        }
        // 検証の末尾は workspace 容量未満でも tile が揃っていれば実行できる。
        trainer.ws.check_batch_capacity(b)?;
        // FT 出力次元 (`--ft-out`)。post-FT buffer の幅と FT kernel の launch arg。
        let ft_out = trainer.ws.ft_out;
        // L1 (per-bucket dense) 層の次元 (`--l1` 由来) と派生次元。
        let l1_out = trainer.ws.l1_out;
        let l1_effective = trainer.ws.l1_effective();
        let l2_in = trainer.ws.l2_in();
        // L2 (per-bucket dense) 層の出力次元 (`--l2` 由来)。L2 / L3 kernel の launch arg。
        let l2_out = trainer.ws.l2_out;
        let bucket_segments = if trainer.tf32 {
            trainer.l1_bucket_segments(batch)
        } else {
            [(0, 0); MAX_SUPPORTED_NUM_BUCKETS]
        };
        // Invalid real rows contribute to the shared gradient but have no bucket slab.
        let shared_from_buckets = trainer.l1_effective_params.is_some()
            && if trainer.tf32 {
                bucket_segments[..trainer.num_buckets]
                    .iter()
                    .map(|&(_, n)| n as usize)
                    .sum::<usize>()
                    == b
            } else {
                batch
                    .bucket_idx
                    .iter()
                    .all(|&g| (g as usize) < trainer.num_buckets)
            };
        #[cfg(feature = "native")]
        let fused_tail = trainer.fused_tail_applies(batch, &options);
        #[cfg(not(feature = "native"))]
        let fused_tail = false;
        Ok(Self {
            lr: options.lr,
            wdl_lambda: options.wdl_lambda,
            loss: options.loss,
            validate: options.validate,
            forward_output: options.forward_output,
            profile_step: options.profile_step,
            prof_t0: options.prof_t0,
            b,
            b_u32: b as u32,
            ft_out,
            l1_out,
            l1_effective,
            l2_in,
            l2_out,
            // L1 系 tiled/sorted dense matmul kernel は出力次元を `TILE_OUT = 16` 幅の
            // out-tile に分割して処理する。`n_out_tiles` は out-tile 数で、kernel の grid
            // 次元 (forward / weight backward) や内部 loop 回数を決める。`l1_out <= 16` の
            // とき `n_out_tiles == 1` で out-tile 軸は長さ 1 に縮退する。
            n_out_tiles: l1_out.div_ceil(16),
            padded_b: padded_sort_batch(b, trainer.num_buckets),
            bucket_segments,
            shared_from_buckets,
            fused_tail,
        })
    }

    fn profile_tick(
        &mut self,
        stream: &CudaStream,
        label: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.profile_step {
            stream.synchronize()?;
            let now = std::time::Instant::now();
            eprintln!(
                "[step-profile] {label:<10} {:8.3} ms",
                now.duration_since(*self.prof_t0).as_secs_f64() * 1000.0
            );
            *self.prof_t0 = now;
        }
        Ok(())
    }
}

// ===========================================================================
// GpuTrainer (LayerStack: FT ft_out → L1 l1_out → L2 l2_out)
//
// 10 weight groups × {w, m, v, slow, grad} = 50 device buffers + loss_acc + step_count。
// Forward は 15 kernel launch、backward は ~16 kernel launch、optimizer は 10×{radam+lerp}。
// ===========================================================================

pub(crate) struct GpuTrainer {
    #[cfg(feature = "native")]
    sampling: Option<sampling::Sampling>,
    #[cfg(feature = "native")]
    speed: nnue_train::experiment::SpeedOptions,
    #[cfg(feature = "native")]
    ft_norm_parts: Option<DeviceBuffer<f32>>,
    #[cfg(feature = "native")]
    /// `--batch-dense-optimizer` の作業領域。無効なら `None`。
    dense_optimizer: Option<speed::DenseOptimizerScratch>,
    #[cfg(feature = "native")]
    dense_rows: Option<dense_rows::DenseRows>,
    #[cfg(feature = "native")]
    kept_rows: Option<kept_rows::KeptRows>,
    #[cfg(feature = "native")]
    /// `--ft-grad-gather-i8` の勾配の写し。無効なら `None`。
    int8_gradient: Option<int8_gradient::Int8Gradient>,
    #[cfg(feature = "native")]
    /// `--ft-update-interval` の状態。1 なら `None`。
    ft_interval: Option<ft_interval::FtInterval>,
    #[cfg(feature = "native")]
    /// `--ft-lazy-moments` の作業領域。無効なら `None`。
    lazy_moments: Option<lazy_moments::FtLazyMoments>,
    #[cfg(feature = "native")]
    /// `--ft-update-interval` が 1 の superbatch の間、次に使う `ft_interval` を置く場所。
    idle_ft_interval: Option<ft_interval::FtInterval>,
    #[cfg(feature = "native")]
    ft_gradient_tiles_supported: bool,
    pub(crate) qat_mode: crate::qat::QatMode,
    #[cfg(feature = "native")]
    qat_workspace: Option<qat_impl::QatWorkspace>,
    pub(crate) wdl_ignore_draws: bool,
    king_aux_weight: f32,
    #[cfg(feature = "native")]
    king_aux_errors: Option<DeviceBuffer<f64>>,
    #[cfg(feature = "native")]
    king_aux_sample: Option<DeviceBuffer<f32>>,
    #[cfg(feature = "native")]
    king_aux_ratios: Option<nnue_train::experiment::KingAuxGradientRatios>,
    stream: std::sync::Arc<CudaStream>,
    module: std::sync::Arc<CudaModule>,
    device_occupancy: DeviceOccupancy,

    // FT (single, shared across perspectives)
    ft_w: DeviceBuffer<f32>,
    pub(crate) ft_qa: FtQa,
    pub(crate) ft_weight_clamp_i8: bool,
    pub(crate) threat_weight_clamp_i8: bool,
    pub(crate) ft_weight_clamp_i8_interval: Option<u64>,
    pub(crate) ft_weight_qat_start_sb: Option<u64>,
    #[cfg(feature = "native")]
    ft_weight_clamp_counts: DeviceBuffer<u64>,
    /// 1st/2nd moment。既定 `f32`、`--fp16-opt-state` で `f16` ([`MomentBuf`])。
    ft_w_m: MomentBuf,
    ft_w_v: MomentBuf,
    /// Ranger の slow weight。`ft_slow_in_master` が true の間は古い値なので、読む側は
    /// [`Self::ft_slow`] を使う。
    ft_w_slow: DeviceBuffer<f32>,
    /// lookahead の直後で slow weight が `ft_w` と等しく、`ft_w` だけに書かれている。`ft_w` を
    /// その場で書き換えてよいのは、slow にも同じ変更を加えるときだけ。
    ft_slow_in_master: bool,
    ft_w_grad: DeviceBuffer<f32>,
    /// forward (`sparse_ft_forward_fp16` 系) が読む f16 weight。`ft_fp16` が true の
    /// ときだけ確保される。factorizer 無効時は `ft_w` (FP32 master) の cast mirror
    /// (train 形状、optimizer の mirror 同時更新 variant が毎 step 維持)。factorizer
    /// 有効時は仮想行を実行へ畳み込んだ comb (base 形状、毎 step 末の
    /// `ft_fold_virtual_f16` が master から再生成、optimizer は master のみ更新)。
    ft_w_h: Option<DeviceBuffer<f16>>,
    /// factorizer 有効かつ `ft_fp16` 無効のときの forward 用畳み込み weight (comb、
    /// base 形状の f32)。`ft_w_h` の f16 comb と同役で、FP32 forward が `ft_w` の
    /// 代わりに読む。それ以外の構成では `None` (FP32 forward は `ft_w` を直接読む)。
    ft_w_fold32: Option<DeviceBuffer<f32>>,
    ft_b_qat: Option<DeviceBuffer<f32>>,
    threat_pair_starts: DeviceBuffer<u32>,
    #[cfg(feature = "native")]
    // Integer mode packs two signed bytes per storage word after the QAT transition.
    partial_ft_w_h: Option<DeviceBuffer<f16>>,
    #[cfg(feature = "native")]
    ft_i8_clamp: bool,
    partial_ft_shape: DeviceBuffer<u32>,
    #[cfg(feature = "native")]
    partial_forward: PartialForward,
    #[cfg(feature = "native")]
    partial_gather: PartialGather,
    #[cfg(feature = "native")]
    gather_block: GatherBlock,
    /// L2 size of the GPU if it made the automatic choice an interleaved gather.
    #[cfg(feature = "native")]
    auto_interleaved_l2_bytes: Option<usize>,
    /// The automatic choice if it reads each perspective separately. The int8 gather replaces it.
    #[cfg(feature = "native")]
    auto_separate_gather: Option<PartialGather>,
    #[cfg(feature = "native")]
    optimizer_rows: OptimizerRows,
    #[cfg(feature = "native")]
    cache_tile: bool,
    #[cfg(feature = "native")]
    stm_index: Option<StmInverseIndex>,
    #[cfg(feature = "native")]
    pub(crate) ft_pair_limit: usize,
    /// Continue without pairs when their buffers do not fit in GPU memory.
    #[cfg(feature = "native")]
    pub(crate) ft_pairs_optional: bool,
    #[cfg(feature = "native")]
    pair_rows: Option<pair_rows::PairRows>,
    #[cfg(feature = "native")]
    partial_fold: PartialFold,
    #[cfg(feature = "native")]
    partial_ft_virtual_rows: Option<DeviceBuffer<u32>>,
    #[cfg(feature = "native")]
    threat_squares: Option<FtFactorTables>,
    #[cfg(feature = "native")]
    king_regions: Option<FtFactorTables>,
    partial_norm_sums: DeviceBuffer<f64>,
    empty_threat_pair_starts: DeviceBuffer<u32>,
    ft_b: DeviceBuffer<f32>,
    ft_b_m: DeviceBuffer<f32>,
    ft_b_v: DeviceBuffer<f32>,
    ft_b_slow: DeviceBuffer<f32>,
    ft_b_grad: DeviceBuffer<f32>,

    // L1 per-bucket delta
    l1_w: DeviceBuffer<f32>,
    l1_w_m: DeviceBuffer<f32>,
    l1_w_v: DeviceBuffer<f32>,
    l1_w_slow: DeviceBuffer<f32>,
    l1_w_grad: DeviceBuffer<f32>,
    l1_b: DeviceBuffer<f32>,
    l1_b_m: DeviceBuffer<f32>,
    l1_b_v: DeviceBuffer<f32>,
    l1_b_slow: DeviceBuffer<f32>,
    l1_b_grad: DeviceBuffer<f32>,

    // L1 shared term
    l1_shared_weight: DeviceBuffer<f32>,
    l1_shared_weight_m: DeviceBuffer<f32>,
    l1_shared_weight_v: DeviceBuffer<f32>,
    l1_shared_weight_slow: DeviceBuffer<f32>,
    l1_shared_weight_grad: DeviceBuffer<f32>,
    l1_effective_params: Option<EffectiveL1>,
    l1_shared_bias: DeviceBuffer<f32>,
    l1_shared_bias_m: DeviceBuffer<f32>,
    l1_shared_bias_v: DeviceBuffer<f32>,
    l1_shared_bias_slow: DeviceBuffer<f32>,
    l1_shared_bias_grad: DeviceBuffer<f32>,

    // L2 per-bucket
    l2_w: DeviceBuffer<f32>,
    l2_w_m: DeviceBuffer<f32>,
    l2_w_v: DeviceBuffer<f32>,
    l2_w_slow: DeviceBuffer<f32>,
    l2_w_grad: DeviceBuffer<f32>,
    l2_b: DeviceBuffer<f32>,
    l2_b_m: DeviceBuffer<f32>,
    l2_b_v: DeviceBuffer<f32>,
    l2_b_slow: DeviceBuffer<f32>,
    l2_b_grad: DeviceBuffer<f32>,

    // L3 per-bucket output
    l3_w: DeviceBuffer<f32>,
    l3_w_m: DeviceBuffer<f32>,
    l3_w_v: DeviceBuffer<f32>,
    l3_w_slow: DeviceBuffer<f32>,
    l3_w_grad: DeviceBuffer<f32>,
    l3_b: DeviceBuffer<f32>,
    l3_b_m: DeviceBuffer<f32>,
    l3_b_v: DeviceBuffer<f32>,
    l3_b_slow: DeviceBuffer<f32>,
    l3_b_grad: DeviceBuffer<f32>,

    /// Optional L2/L3 shared terms. L1 always has `l1_shared_weight` and
    /// `l1_shared_bias`; enabling this state applies the same shared-delta
    /// parameterization to every dense layer.
    stack_shared_delta: Option<StackSharedDelta>,

    /// PSQT shortcut の weight + optimizer state。`--psqt` 有効時のみ `Some`、
    /// 既定 `None` で従来 path と bit-identical (forward / backward / optimizer の
    /// PSQT 関連 launch は全て skip される)。
    psqt: Option<PsqtState>,

    // 中間 activation / activation-grad の永続 workspace (batch_size 固定前提で `new`
    // 時に確保。`step_impl` が requires より大きい batch を渡したら拡張)。
    ws: GpuWorkspace,

    // loss + step
    loss_acc: DeviceBuffer<f64>,
    /// extended WRM loss の per-position weight 和 Σw (f64、1 要素)。`wrm_weight_sum`
    /// kernel が atomic add し、`loss_wrm` の extended 経路が `1/Σw` 正規化に読む。
    /// 二乗誤差経路では未使用 (常に 0)。
    weight_sum_acc: DeviceBuffer<f64>,
    /// `--ft-fp16-out` 経路で `ft_post_perspective_grad_fused_fp16` /
    /// `ft_post_perspective_grad_fp16` が `dft_scale * grad` を `±65504` に cap した
    /// 要素数の cumulative atomic counter (len 1)。`--monitor-fp16-clamps` 時に
    /// host が sb 末で D2H read、`[fp16-clamp]` line に出す。
    /// `--ft-fp16-out` 無しでは対象 kernel が launch されないので常に 0。
    fp16_clamp_counter: DeviceBuffer<u64>,
    /// `--ft-fp16-out` 経路で dft FP16 書き込みを行った要素数の host-side cumulative
    /// counter。`[fp16-clamp]` ratio の分母。`fp16_clamp_counter` は dft write の
    /// 1 element に対し 0 or 1 atomic add するので両者を割って clamp 比率 = (clamps /
    /// elems) を出す。`--ft-fp16-out` 無しなら 0 のまま。
    fp16_clamp_elems_written: u64,
    /// step() 末の `loss_acc` 同期読みを async + 1-step lag に置換する pinned host ring。
    /// host が `stream.synchronize` を待たずに次 batch の launch を発行できるようになる。
    loss_ring: AsyncLossRing,
    /// step 先頭の入力 H2D を専用 copy stream で直前 step の compute と overlap させる ring。
    input_ring: InputUploadRing,
    input_step_poisoned: bool,
    /// L1 shared weight backward の `dense_mm_bwd_weight_tiled` を `cublasSgemm_v2` に置換するための
    /// cuBLAS handle。stream は `self.stream` に bind 済 (cuBLAS の launch は same-stream で
    /// in-order に走る)。
    cublas: CublasHandle,
    /// true なら forward の `sparse_ft_forward` を FP16 weight 版に切替える
    /// (`--ft-fp16`)。false で従来の FP32 path と bit-identical。
    ft_fp16: bool,
    /// true なら FT activation (`ft_*_out` forward 出力 / `dft_*_out` backward 勾配) も
    /// FP16 で保持する (`--ft-fp16-out`)。`ft_fp16` が true のときのみ true になりうる。
    ft_fp16_out: bool,
    /// true なら `ft_w` の optimizer moment (`m` / `v`) を `f16` で保持する
    /// (`--fp16-opt-state`)。`ft_w_m` / `ft_w_v` が [`MomentBuf::F16`] になり、optimizer
    /// step は [`radam_step_f16state`] 系を使う。false で従来の `f32` path。
    fp16_opt_state: bool,
    ft_state_host: bool,
    /// true なら L1 forward (per-bucket dense) と L1 shared input backward を手書き tiled
    /// kernel ではなく `self.cublas` の TF32 Sgemm で計算する (`--tf32`)。false では
    /// 手書き kernel の純 FP32 path と bit-identical。`self.cublas` の math mode も同
    /// flag で `CUBLAS_TF32_TENSOR_OP_MATH` / `CUBLAS_DEFAULT_MATH` に決まる
    /// ([`CublasHandle::new`]) ため、cuBLAS 経路選択と math mode は常に一致する。
    tf32: bool,
    /// 入力 feature set spec。FT 入力次元 (`ft_in`) / active feature 数
    /// (`max_active`) / artifact identity の単一の真実源。起動時に
    /// `--feature-set` から一度だけ決まり、以降不変。
    feature_set: FeatureSetSpec,
    /// optimizer の param-group (FT / dense / bias) ごとの weight_decay と
    /// lr 倍率。各 `radam_step` launch に group の `decay` 引数と
    /// `scheduled_lr × lr_mult` の lr を渡す。CLI から起動時に決まり、以降不変。
    /// per-group flag 未指定の group は大域 `--weight-decay` と lr_mult=1.0 に
    /// フォールバックし、その場合 launch 引数は単一 weight_decay 時と bit-identical。
    optim_groups: OptimGroupConfig,
    /// Norm loss (per-weight-group L2-norm 正則化) の強度係数。`Some(factor)` で
    /// 有効 (`--norm-loss` + `--norm-loss-factor`)、`None` で無効。無効時は
    /// optimizer step で norm loss kernel を一切 launch しないため baseline と
    /// bit-identical。`--weight-decay` とは独立に併用可。
    norm_loss_factor: Option<f32>,
    /// norm loss reduce pass の per-group L2 norm 出力 (apply pass が読む作業領域)。
    /// 長さは対象テンソル中の最大 group 数。`norm_loss_factor` が `None` のときは
    /// 1 要素の dummy (launch されないので未使用)。
    norm_scratch: DeviceBuffer<f32>,
    /// LayerStack output bucket count (`--num-buckets`)。per-bucket weight
    /// buffer (`l1_w` / `l1_b` / `l2_w` / `l2_b` / `l3_w` / `l3_b` / `psqt`)
    /// の bucket 軸長と、kernel launch args の `num_buckets` を駆動する。
    /// 起動時に決まり、以降不変。
    num_buckets: usize,
    bucket_mode: BucketMode,
    freeze_ft: bool,
    optimizer: OptimizerKind,
    pub(crate) adam_bias_correction: bool,
    /// `--beta1` の値。`None` なら optimizer 種別の既定値を使う。
    pub(crate) beta1_override: Option<f32>,
    step_count: u64,
    pub(crate) qat_warmup_steps: Option<u64>,
    pub(crate) lr_total_steps: Option<u64>,
    #[cfg(feature = "native")]
    precision_diagnostic: Option<crate::precision_diagnostics::Diagnostic>,
    /// Forces the separate norm-loss / RAdam / lookahead / fold launches for FT weights so
    /// tests can compare them against the fused kernel. Always `false` outside tests.
    #[cfg(feature = "native")]
    ft_fused_optimizer_disabled: bool,
    /// Makes `step` return after the backward pass so tests can read the gradients the
    /// optimizer kernels would consume and clear.
    #[cfg(test)]
    skip_optimizer_for_test: bool,
    /// The last backward wrote FT gradient rows only for features in `ws.ft_active_rows`; the
    /// other real rows hold stale values, so only the fused FT optimizer may consume the step.
    #[cfg(feature = "native")]
    ft_grad_active_rows_only: bool,
    /// Per-column FT norms read by the fused FT optimizer (`ft_out` floats).
    #[cfg(feature = "native")]
    ft_norms: DeviceBuffer<f32>,
    /// Per-column squared sums of the weights the fused FT optimizer wrote (`ft_out` doubles).
    #[cfg(feature = "native")]
    ft_norm_sums: DeviceBuffer<f64>,
    /// `ft_norm_sums` describes the current `ft_w`. Every write to `ft_w` outside the fused
    /// kernel must clear it.
    #[cfg(feature = "native")]
    ft_norm_sums_current: bool,
    /// true なら forward + loss (`validate`) 専用 trainer。optimizer state
    /// (`m` / `v` / `slow`)・全 `*_grad`・backward workspace を 0-byte で確保して
    /// device memory を forward 経路の分だけに抑える。
    /// 学習 (`step`) と resume checkpoint 書き出し (`save_raw_checkpoint`) は
    /// 0-byte buffer を読み書きしてしまうため明示エラーで拒否し、weight load 経路
    /// (`load_layerstack_weights` / `load_raw_checkpoint`) は optimizer state の
    /// 確保・upload を行わない。
    forward_only: bool,
}

/// PSQT shortcut の weight + optimizer state を集約した sub-struct。
/// `Option<PsqtState>` で gated。`w` shape は `(train_ft_in, num_buckets)` row-major
/// (`w[feat * num_buckets + bucket]`)。factorizer 無効時は `train_ft_in == ft_in`。
/// `m` / `v` は f32 固定 (PSQT weight 自体が小さく FP16 化の利得が小さいため)。
/// factorizer 有効時は FT と同じpiece-input 仮想行を持ち、forward は畳み込み済み comb
/// (`w_fold`) を、backward は同じ仮想行に対応する実 grad の縮約で仮想 grad を埋める。
pub(crate) struct PsqtState {
    pub(crate) w: DeviceBuffer<f32>,
    pub(crate) w_m: DeviceBuffer<f32>,
    pub(crate) w_v: DeviceBuffer<f32>,
    pub(crate) w_slow: DeviceBuffer<f32>,
    pub(crate) w_grad: DeviceBuffer<f32>,
    /// forward 用の畳み込み済み weight (base 形状 `ft_in * num_buckets`)。factorizer
    /// 有効時のみ `Some`。FT の `ft_w_fold32` と同役で、psqt forward が `w` の代わりに
    /// これを読む (sparse path を base 次元に保つ)。`launch_ft_fold` が毎 step 再生成。
    pub(crate) w_fold: Option<DeviceBuffer<f32>>,
}

impl PsqtState {
    /// 与えた初期 weight (長さ `train_ft_in * num_buckets`) で確保する。optimizer state
    /// は `m`/`v` = 0、`slow` = 0、`grad` = 0 (forward-only trainer では 0-byte)。
    /// `fold_len` が `Some(base_ft_in * num_buckets)` のとき forward 用 comb
    /// (`w_fold`) を確保する (factorizer 有効時)。
    fn new(
        stream: &CudaStream,
        initial_w: &[f32],
        fold_len: Option<usize>,
        forward_only: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let n = if forward_only { 0 } else { initial_w.len() };
        Ok(Self {
            w: DeviceBuffer::from_host(stream, initial_w)?,
            w_m: DeviceBuffer::<f32>::zeroed(stream, n)?,
            w_v: DeviceBuffer::<f32>::zeroed(stream, n)?,
            w_slow: DeviceBuffer::<f32>::zeroed(stream, n)?,
            w_grad: DeviceBuffer::<f32>::zeroed(stream, n)?,
            w_fold: match fold_len {
                Some(fl) => Some(DeviceBuffer::<f32>::zeroed(stream, fl)?),
                None => None,
            },
        })
    }
}

/// [`GpuTrainer::zero_factorizer_virtual_block_for_test`] が 0 化する仮想 block。
#[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
#[derive(Clone, Copy)]
pub(crate) enum FactorizerVirtualBlock {
    /// threat within-pair 仮想行 (threat profile + factorizer 構成のみ)。
    ThreatPairs,
    /// PSQT (`psqt.w`) 側の仮想 block (PSQT + factorizer 構成のみ)。
    Psqt,
}

impl Drop for GpuTrainer {
    fn drop(&mut self) {
        // 残り queue 済 GPU 操作 (`loss_ring` の async D2H が `loss_acc` を read する、
        // `input_ring` の copy stream H2D が `ws` の input buffer を write する等) を
        // 両 stream で完了させてから field の Drop に進む。さもなければ struct field
        // 宣言順で device memory が先に `cuMemFree` され、in-flight な copy が解放済
        // メモリに触れる race になる。両 sync 後は後続 per-field cleanup が全部 safe。
        // 失敗は無視 (Drop 中の error 報告は実用上困難、stream 破棄で driver が
        // tracking を解除する debug-build 動作と等価)。
        let _ = self.stream.synchronize();
        let _ = self.input_ring.copy_stream.synchronize();
    }
}

/// `GpuTrainer::step_impl` の forward / backward で使う中間 activation と
/// activation-gradient buffer を **1 step ごとに再 alloc せず永続化** するための
/// workspace。
///
/// 各 buffer は `len_batch` 個の position 分のサイズで `GpuTrainer::new` 時に一度だけ
/// 確保する。固定 batch 前提で、`step_impl` は [`GpuWorkspace::check_batch_capacity`]
/// で batch が `len_batch` に収まることを検証する (実 dataloader は `batch_size` 以下の
/// batch しか出さない。step 中の再 alloc は in-flight な compute の device memory を
/// 解放する race になるため行わない)。`len_batch == 0` は「まだ未確保」を表す番兵
/// (実際には `GpuTrainer::new` で `batch_size` 分を確保するので step 時には常に > 0)。
///
/// **メモリ覚書**: forward path は DAG で各 activation は読まれる前に kernel が
/// 全 cell を上書きするため memset 不要。`ws_batch` が現 batch `b` より大きい場合の
/// 末尾 `[b*dim .. ws_batch*dim)` は kernel が触らないが、後続 kernel も `b` で
/// bound するので read されない。例外は `dl1_total`: `slice_scatter_2d` の host
/// 契約 (「dst を 0 初期化」) を守るため `step_impl` で毎 step memset する。
/// grad buffer (`GpuTrainer::*_grad`) と `loss_acc` は atomic accumulate semantics
/// なので `step_impl` で毎 step memset する (元実装の `DeviceBuffer::zeroed` 再 alloc を
/// memset_async 0 に置換、`cudaMalloc`/`cudaFree` の stream stall を回避)。
pub(crate) struct GpuWorkspace {
    /// この workspace が確保している batch (= position) 数。0 = 未確保。
    len_batch: usize,

    /// FT 入力次元 (feature set ごとに異なる base 値、factorizer 非依存)。
    /// inverse-index scratch (`feat_*`) と FT forward/backward kernel の launch
    /// arg に使う。factorizer の仮想行は sparse path に現れない (fold / reduce
    /// kernel が train 形状の weight / grad 側で配線する) ため、ここは常に base。
    ft_in: usize,
    /// 1 perspective あたりの active feature 数 (feature set ごとに異なる base 値、
    /// factorizer 非依存)。入力 index buffer (`stm_idx_dev` 等) の容量と FT kernel
    /// の launch arg。
    max_active: usize,
    /// FT 出力次元 (1 perspective あたり)。`--ft-out` から起動時に決まる。
    /// post-FT activation buffer の幅と FT forward/backward kernel の launch arg。
    /// post-FT の `combined_sorted` buffer もこの幅 (pairwise で半減後に 2 perspective 連結)。
    ft_out: usize,
    /// L1 (per-bucket dense) 層の出力次元。`--l1` から起動時に決まる。L1 系
    /// activation buffer の幅と L1 forward/backward kernel の launch arg。`l1_effective`
    /// / `l2_in` はここから導出する ([`GpuWorkspace::l1_effective`])。
    l1_out: usize,
    pub(super) head: LayerStackHead,
    /// L2 (per-bucket dense) 層の出力次元。`--l2` から起動時に決まる。L2 系
    /// activation buffer の幅と L2 / L3 forward/backward kernel の launch arg。
    l2_out: usize,

    // -- forward activations --
    ft_stm_out: DeviceBuffer<f32>,    // b × ft_out
    ft_nstm_out: DeviceBuffer<f32>,   // b × ft_out
    l1_shared_out: DeviceBuffer<f32>, // padded batch × l1_out
    l1_total: DeviceBuffer<f32>,      // b × l1_out
    l1_main: DeviceBuffer<f32>,       // b × l1_effective
    l1_skip: DeviceBuffer<f32>,       // b × L1_SKIP
    l1_sqr: DeviceBuffer<f32>,        // b × l1_effective
    l2_pre: DeviceBuffer<f32>,        // b × l2_in
    l2_input: DeviceBuffer<f32>,      // b × l2_in
    l2_dense_out: DeviceBuffer<f32>,  // b × l2_out (L2 dense matmul output, pre-CReLU)
    l2_acted: DeviceBuffer<f32>,      // b × l3_in
    l3_out: DeviceBuffer<f32>,        // b
    net_output: DeviceBuffer<f32>,    // b
    dy_net_output: DeviceBuffer<f32>, // b (loss kernel が書き込む dnet)

    // -- backward activation-grads --
    dl2_acted: DeviceBuffer<f32>,                // b × l3_in
    dl2_out: DeviceBuffer<f32>,                  // b × l2_out
    dl2_input: DeviceBuffer<f32>,                // b × l2_in
    dl2_pre: DeviceBuffer<f32>,                  // b × l2_in
    dl1_sqr: DeviceBuffer<f32>,                  // b × l1_effective
    dl1_main_from_concat: DeviceBuffer<f32>,     // b × l1_effective
    dl1_main_from_sqr: DeviceBuffer<f32>,        // b × l1_effective
    dl1_main: DeviceBuffer<f32>,                 // b × l1_effective
    dl1_total: DeviceBuffer<f32>,                // b × l1_out (毎 step memset、slice_scatter 契約)
    dcombined_from_l1_shared: DeviceBuffer<f32>, // b × ft_out
    dcombined_from_l1: DeviceBuffer<f32>,        // b × ft_out
    dft_stm_out: DeviceBuffer<f32>,              // b × ft_out
    dft_nstm_out: DeviceBuffer<f32>,             // b × ft_out

    // FT activation の FP16 版。`ft_fp16_out` (`--ft-fp16-out`) が true のときだけ
    // b × ft_out で確保され、`ft_*_out` / `dft_*_out` (f32) の代わりに使われる
    // (f32 版はそのとき placeholder size でしか確保しない)。false なら全て `None`。
    ft_stm_out_h: Option<DeviceBuffer<f16>>,   // b × ft_out
    ft_nstm_out_h: Option<DeviceBuffer<f16>>,  // b × ft_out
    dft_stm_out_h: Option<DeviceBuffer<f16>>,  // b × ft_out
    dft_nstm_out_h: Option<DeviceBuffer<f16>>, // b × ft_out

    // The scan includes pair rows, but the optimizer mask addresses only real features.
    feat_counts: DeviceBuffer<u32>,
    #[cfg(feature = "native")]
    ft_tile_masks: DeviceBuffer<u32>,
    feat_offsets: DeviceBuffer<u32>,
    feat_block_sums: DeviceBuffer<u32>,
    feat_block_offsets: DeviceBuffer<u32>,
    feat_write_ctr: DeviceBuffer<u32>,
    feat_positions: DeviceBuffer<u32>, // up to batch * max_active, grouped by feature
    #[cfg(feature = "native")]
    ft_active_rows: DeviceBuffer<u32>, // ft_in: 1 when either perspective uses the feature

    // -- king-grouped position order for the FT forward (stm entries, then nstm + batch) --
    #[cfg(feature = "native")]
    ft_order_keys: DeviceBuffer<i32>, // 2 * batch
    #[cfg(feature = "native")]
    ft_order_sorted_keys: DeviceBuffer<i32>, // 2 * batch (scatter output, unused afterwards)
    #[cfg(feature = "native")]
    ft_order: DeviceBuffer<i32>, // 2 * batch
    #[cfg(feature = "native")]
    ft_order_counts: DeviceBuffer<u32>, // 2 * king_buckets + 1
    #[cfg(feature = "native")]
    ft_order_offsets: DeviceBuffer<u32>, // 2 * king_buckets + 1
    #[cfg(feature = "native")]
    ft_order_write_ctr: DeviceBuffer<u32>, // 2 * king_buckets + 1

    // -- pre-allocated input buffers (per-step `from_host` の cudaMalloc/Free を排除) --
    // Double-buffered H2D uploads packed indices into `compact_inputs` in compact mode.
    // Expansion writes a single pair of dense buffers on the compute stream.
    // Compact partial-width Threat appends STM/NSTM piece-limit planes to both count buffers.
    stm_idx_dev: DeviceBuffer<i32>,    // batch * max_active
    nstm_idx_dev: DeviceBuffer<i32>,   // batch * max_active
    nnz_dev: DeviceBuffer<i32>, // batch (including full-width compact), or 3 * batch for compact partial-width Threat
    bucket_idx_dev: DeviceBuffer<i32>, // batch
    score_dev: DeviceBuffer<f32>, // batch
    wdl_dev: DeviceBuffer<f32>, // batch
    compact_inputs: Option<[(DeviceBuffer<i32>, DeviceBuffer<i32>); 2]>, // two H2D slots
    stm_idx_dev_back: DeviceBuffer<i32>, // batch * max_active (empty when compact)
    nstm_idx_dev_back: DeviceBuffer<i32>, // batch * max_active (empty when compact)
    nnz_dev_back: DeviceBuffer<i32>, // same count and piece-limit layout as nnz_dev
    bucket_idx_dev_back: DeviceBuffer<i32>, // batch
    score_dev_back: DeviceBuffer<f32>, // batch
    wdl_dev_back: DeviceBuffer<f32>, // batch

    // -- bucket sort scratch (fwd_L1 用 sorted layout 切換) --
    bucket_counts_dev: DeviceBuffer<u32>, // num_buckets + 1 (histogram + invalid bin)
    bucket_offsets_dev: DeviceBuffer<u32>, // num_buckets + 1 (exclusive scan)
    bucket_write_ctr_dev: DeviceBuffer<u32>, // num_buckets + 1 (scatter ranking counter)
    bucket_perm_dev: DeviceBuffer<i32>, // padded_sort_batch 長、perm[sorted i] = original row index (padding は -1)
    bucket_inverse_perm_dev: DeviceBuffer<i32>, // batch; original row -> sorted row
    bucket_idx_sorted_dev: DeviceBuffer<i32>, // batch (sorted bucket values)
    combined_sorted: DeviceBuffer<f32>, // padded batch × ft_out (post-FT sorted rows)
    l1_total_sorted: DeviceBuffer<f32>, // padded batch × l1_out; TF32 sum before scatter
    l1_bucket_sorted: DeviceBuffer<f32>, // padded batch × l1_out (sorted fwd_L1 出力)
    dl1_total_sorted: DeviceBuffer<f32>, // padded batch × l1_out (dl1_total を perm で gather)
    dcombined_from_l1_sorted: DeviceBuffer<f32>, // batch × ft_out (per-bucket L1 input bwd の sorted dx、tf32 経路のみ使用)
    dl2_out_sorted: DeviceBuffer<f32>, // batch × l2_out (dl2_out を perm で gather、L2 bias 用)
}

impl GpuWorkspace {
    /// `batch` 個の position 分の全 buffer を確保する (`GpuTrainer::new` から呼ぶ)。
    /// `ft_out` は FT 出力次元 (1 perspective あたり、`--ft-out`)、`l1_out` は L1
    /// (per-bucket dense) 層の出力次元 (`--l1`)、`l2_out` は L2 (per-bucket dense)
    /// 層の出力次元 (`--l2`)。
    ///
    /// `ft_fp16_out` が true なら FT activation (`ft_*_out` / `dft_*_out`) を `f16` で
    /// 持つ。その場合 f32 版は使われないので placeholder size (`ft_out` 要素 = 1 行) で
    /// のみ確保し、`*_h` (f16) を `batch * ft_out` で確保する。false なら f32 版を
    /// `batch * ft_out`、`*_h` は `None`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        stream: &CudaStream,
        batch: usize,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        head: LayerStackHead,
        num_buckets: usize,
        ft_fp16_out: bool,
        tf32: bool,
        feature_set: FeatureSetSpec,
        forward_only: bool,
        compact_indices: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert!(
            (1..=MAX_SUPPORTED_NUM_BUCKETS).contains(&num_buckets),
            "GpuWorkspace requires num_buckets in [1, {MAX_SUPPORTED_NUM_BUCKETS}]"
        );
        let ft_in = feature_set.ft_in();
        let max_active = feature_set.max_active();
        // L1 出力のうち skip 1 dim を除いた main 次元と、その平方 + main を連結した
        // L2 入力次元。どちらも `l1_out` から導出する (struct method と同式)。
        let split_skip_l1 = match head {
            LayerStackHead::SplitSkip => l1_out - 1,
            LayerStackHead::DenseConcat => 0,
        };
        let l2_in = head.l2_inputs(l1_out);
        let l3_in = head.output_inputs(l1_out, l2_out);
        let z = |n: usize| -> Result<DeviceBuffer<f32>, Box<dyn std::error::Error>> {
            DeviceBuffer::<f32>::zeroed(stream, n).map_err(Into::into)
        };
        // FT activation の f32 buffer size。ft_fp16_out 時は f16 版を使うので f32 版は
        // placeholder (`ft_out` 要素) のみ。
        let ft_act_f32_n = if ft_fp16_out { ft_out } else { batch * ft_out };
        // forward-only では backward 専用 buffer (activation-grad / inverse-index
        // scratch / sorted-grad) を 0-byte で確保する (tf32 off の
        // `dcombined_from_l1_sorted` と同じ dead-allocation 回避手法)。forward と
        // loss kernel が触る buffer (`dy_net_output` 含む) は実長のまま。
        let bwd_len = |n: usize| if forward_only { 0 } else { n };
        // `ft_post_grad_from_l1*` recomputes the L1 input gradient, so its buffers stay empty.
        let l1_input_grad_len = |n: usize| {
            if forward_only || l1_input_gradient_fused(l1_out) {
                0
            } else {
                n
            }
        };
        let alloc_h = |on: bool| -> Result<Option<DeviceBuffer<f16>>, Box<dyn std::error::Error>> {
            if on {
                Ok(Some(DeviceBuffer::<f16>::zeroed(stream, batch * ft_out)?))
            } else {
                Ok(None)
            }
        };
        let compact_inputs = if compact_indices {
            let allocate = || DeviceBuffer::<i32>::zeroed(stream, batch * (max_active + 1));
            Some([(allocate()?, allocate()?), (allocate()?, allocate()?)])
        } else {
            None
        };
        let dense_back_len = if compact_indices {
            0
        } else {
            batch * max_active
        };
        let nnz_len = if compact_indices && feature_set.packed_rows(ft_out) {
            3 * batch
        } else {
            batch
        };
        Ok(Self {
            len_batch: batch,
            ft_in,
            max_active,
            ft_out,
            l1_out,
            head,
            l2_out,
            ft_stm_out: z(ft_act_f32_n)?,
            ft_nstm_out: z(ft_act_f32_n)?,
            ft_stm_out_h: alloc_h(ft_fp16_out)?,
            ft_nstm_out_h: alloc_h(ft_fp16_out)?,
            dft_stm_out_h: alloc_h(ft_fp16_out && !forward_only)?,
            dft_nstm_out_h: alloc_h(ft_fp16_out && !forward_only)?,
            l1_shared_out: z(padded_sort_batch(batch, num_buckets) * l1_out)?,
            l1_total: z(batch * l1_out)?,
            l1_main: z(batch * split_skip_l1)?,
            l1_skip: z(batch * usize::from(head == LayerStackHead::SplitSkip))?,
            l1_sqr: z(batch * split_skip_l1)?,
            l2_pre: z(batch * 2 * split_skip_l1)?,
            l2_input: z(batch * l2_in)?,
            l2_dense_out: z(batch * l2_out)?,
            l2_acted: z(batch * l3_in)?,
            l3_out: z(batch)?,
            net_output: z(batch)?,
            dy_net_output: z(batch)?,
            dl2_acted: z(bwd_len(batch * l3_in))?,
            dl2_out: z(bwd_len(batch * l2_out))?,
            dl2_input: z(bwd_len(batch * l2_in))?,
            dl2_pre: z(bwd_len(batch * 2 * split_skip_l1))?,
            dl1_sqr: z(bwd_len(batch * split_skip_l1))?,
            dl1_main_from_concat: z(bwd_len(batch * split_skip_l1))?,
            dl1_main_from_sqr: z(bwd_len(batch * split_skip_l1))?,
            dl1_main: z(bwd_len(batch * split_skip_l1))?,
            dl1_total: z(bwd_len(batch * l1_out))?,
            dcombined_from_l1_shared: z(l1_input_grad_len(batch * ft_out))?,
            dcombined_from_l1: z(l1_input_grad_len(batch * ft_out))?,
            dft_stm_out: z(bwd_len(ft_act_f32_n))?,
            dft_nstm_out: z(bwd_len(ft_act_f32_n))?,
            feat_counts: DeviceBuffer::<u32>::zeroed(stream, bwd_len(ft_in))?,
            #[cfg(feature = "native")]
            ft_tile_masks: DeviceBuffer::<u32>::zeroed(
                stream,
                if ft_gradient_tiles_eligible(feature_set, batch, ft_out, ft_fp16_out) {
                    bwd_len(batch * max_active)
                } else {
                    0
                },
            )?,
            feat_offsets: DeviceBuffer::<u32>::zeroed(stream, bwd_len(ft_in + 1))?,
            feat_block_sums: DeviceBuffer::<u32>::zeroed(stream, bwd_len(ft_in.div_ceil(1024)))?,
            feat_block_offsets: DeviceBuffer::<u32>::zeroed(
                stream,
                bwd_len(ft_in.div_ceil(1024) + 1),
            )?,
            feat_write_ctr: DeviceBuffer::<u32>::zeroed(stream, bwd_len(ft_in))?,
            feat_positions: DeviceBuffer::<u32>::zeroed(stream, bwd_len(batch * max_active))?,
            #[cfg(feature = "native")]
            ft_active_rows: DeviceBuffer::<u32>::zeroed(stream, bwd_len(ft_in))?,
            #[cfg(feature = "native")]
            ft_order_keys: DeviceBuffer::<i32>::zeroed(stream, 2 * batch)?,
            #[cfg(feature = "native")]
            ft_order_sorted_keys: DeviceBuffer::<i32>::zeroed(stream, 2 * batch)?,
            #[cfg(feature = "native")]
            ft_order: DeviceBuffer::<i32>::zeroed(stream, 2 * batch)?,
            #[cfg(feature = "native")]
            ft_order_counts: DeviceBuffer::<u32>::zeroed(
                stream,
                2 * feature_set.king_buckets() + 1,
            )?,
            #[cfg(feature = "native")]
            ft_order_offsets: DeviceBuffer::<u32>::zeroed(
                stream,
                2 * feature_set.king_buckets() + 1,
            )?,
            #[cfg(feature = "native")]
            ft_order_write_ctr: DeviceBuffer::<u32>::zeroed(
                stream,
                2 * feature_set.king_buckets() + 1,
            )?,
            stm_idx_dev: DeviceBuffer::<i32>::zeroed(stream, batch * max_active)?,
            nstm_idx_dev: DeviceBuffer::<i32>::zeroed(stream, batch * max_active)?,
            nnz_dev: DeviceBuffer::<i32>::zeroed(stream, nnz_len)?,
            bucket_idx_dev: DeviceBuffer::<i32>::zeroed(stream, batch)?,
            score_dev: DeviceBuffer::<f32>::zeroed(stream, batch)?,
            wdl_dev: DeviceBuffer::<f32>::zeroed(stream, batch)?,
            compact_inputs,
            stm_idx_dev_back: DeviceBuffer::<i32>::zeroed(stream, dense_back_len)?,
            nstm_idx_dev_back: DeviceBuffer::<i32>::zeroed(stream, dense_back_len)?,
            nnz_dev_back: DeviceBuffer::<i32>::zeroed(stream, nnz_len)?,
            bucket_idx_dev_back: DeviceBuffer::<i32>::zeroed(stream, batch)?,
            score_dev_back: DeviceBuffer::<f32>::zeroed(stream, batch)?,
            wdl_dev_back: DeviceBuffer::<f32>::zeroed(stream, batch)?,
            bucket_counts_dev: DeviceBuffer::<u32>::zeroed(stream, num_buckets + 1)?,
            bucket_offsets_dev: DeviceBuffer::<u32>::zeroed(stream, num_buckets + 1)?,
            bucket_write_ctr_dev: DeviceBuffer::<u32>::zeroed(stream, num_buckets + 1)?,
            bucket_perm_dev: DeviceBuffer::<i32>::zeroed(
                stream,
                padded_sort_batch(batch, num_buckets),
            )?,
            bucket_inverse_perm_dev: DeviceBuffer::<i32>::zeroed(stream, batch)?,
            bucket_idx_sorted_dev: DeviceBuffer::<i32>::zeroed(
                stream,
                padded_sort_batch(batch, num_buckets),
            )?,
            combined_sorted: z(padded_sort_batch(batch, num_buckets) * ft_out)?,
            l1_total_sorted: z(if tf32 {
                padded_sort_batch(batch, num_buckets) * l1_out
            } else {
                0
            })?,
            l1_bucket_sorted: z(padded_sort_batch(batch, num_buckets) * l1_out)?,
            dl1_total_sorted: z(bwd_len(padded_sort_batch(batch, num_buckets) * l1_out))?,
            // tf32 の per-bucket L1 input-bwd 経路のみが使う (bs65536/ft1536 で ~400MB)。
            // tf32 off では参照されないため 0-byte で確保し dead allocation を避ける。
            dcombined_from_l1_sorted: if tf32 {
                z(l1_input_grad_len(
                    padded_sort_batch(batch, num_buckets) * ft_out,
                ))?
            } else {
                z(0)?
            },
            dl2_out_sorted: z(bwd_len(padded_sort_batch(batch, num_buckets) * l2_out))?,
        })
    }

    /// `GpuTrainer::new` で確保した `len_batch` 容量に `batch` が収まることを検証する。
    /// 収まらなければ error を返す (caller が step を中断)。
    ///
    /// workspace は固定 batch 前提で `GpuTrainer::new` 時に一度だけ確保する。実 dataloader
    /// は `batch_size` 以下の batch しか出さない (末尾の partial batch は小さい) ので
    /// 通常この検証は通る。step 中は前 step の compute が in-flight でありうるため、
    /// ここで buffer を再 alloc すると使用中の device memory を解放する race になる。
    /// よって grow はせず、容量超過は error として扱う。
    pub(crate) fn check_batch_capacity(
        &self,
        batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if batch > self.len_batch {
            return Err(format!(
                "batch {batch} exceeds workspace capacity {} (the workspace is allocated \
                 once in GpuTrainer::new; increasing --batch-size requires a restart)",
                self.len_batch
            )
            .into());
        }
        Ok(())
    }

    /// L1 出力のうち skip-connection ([`L1_SKIP`]) を除いた main 次元。`l1_total` は
    /// `l1_main` (この幅) と `l1_skip` ([`L1_SKIP`] 幅) に slice される。
    pub(crate) fn l1_effective(&self) -> usize {
        self.head.l1_activated(self.l1_out)
    }

    /// L2 dense 層の入力次元 = `l1_sqr` (`l1_effective` 幅) と `l1_main`
    /// (`l1_effective` 幅) の連結。
    pub(crate) fn l2_in(&self) -> usize {
        self.l1_effective() * 2
    }

    pub(super) fn l3_in(&self) -> usize {
        self.head.output_inputs(self.l1_out, self.l2_out)
    }
}

/// optimizer step の一様 (非 FT) weight group。`radam_step` と
/// `ranger_lookahead_lerp` は group 間で buffer 4〜5 本と要素数・clamp 範囲だけが
/// 異なり、scalar hyperparameter (lr / step_size / decay / beta / alpha 等) と kernel
/// は共通。group を配列に集約して launch を pass ごと 1 loop に畳むことで、kernel ABI
/// 変更時に各 group の引数列を個別に揃える必要を無くす。
///
/// FT weight (`ft_w`) は `--ft-fp16` / `--fp16-opt-state` で kernel variant が分岐する
/// ため本表に含めず、呼び出し側で個別に launch する。clamp は対象テンソルの量子化
/// dtype で決まる ([`W_CLAMP_QUANT_MIN`] / [`W_CLAMP_NONE_MIN`] の定義参照)。
struct UniformOptimGroup<'a> {
    label: &'static str,
    /// この weight group が属する param-group。radam launch の weight_decay / lr を
    /// `OptimGroupConfig` から resolve するのに使う (lerp pass は lr/wd 非依存で不使用)。
    kind: OptimGroupKind,
    weight: &'a mut DeviceBuffer<f32>,
    m: &'a mut DeviceBuffer<f32>,
    v: &'a mut DeviceBuffer<f32>,
    grad: &'a mut DeviceBuffer<f32>,
    slow: &'a mut DeviceBuffer<f32>,
    n: usize,
    clamp_min: f32,
    clamp_max: f32,
}

/// 一様 optimizer group の launch 順・param-group・clamp 設定 (FT を除く)。
/// `(label, kind, clamp_min, clamp_max)` を radam / lerp pass が回す順序で返す。実
/// buffer を束ねる [`UniformOptimGroup`] 配列の組立てはこの表と同順・同 kind・同
/// clamp でなければならず、`step_impl` の `debug_assert` が照合する。
/// dense weight (L1/L1 shared/L2/L3 weight + L1/L1 shared/L2 bias) は i8@QB 量子化由来の対称 clamp、
/// clamp 不要なテンソル (FT bias / L3 bias / PSQT) は sentinel を渡す。
fn uniform_optim_group_layout(psqt_enabled: bool) -> Vec<(&'static str, OptimGroupKind, f32, f32)> {
    use OptimGroupKind::{Bias, Dense, Ft, L1, L1Shared};
    let mut groups = vec![
        ("ft_b", Bias, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX),
        ("l1_w", L1, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        ("l1_b", Bias, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        (
            "l1_shared_weight",
            L1Shared,
            W_CLAMP_QUANT_MIN,
            W_CLAMP_QUANT_MAX,
        ),
        ("l1_shared_bias", Bias, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        ("l2_w", Dense, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        ("l2_b", Bias, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        ("l3_w", Dense, W_CLAMP_QUANT_MIN, W_CLAMP_QUANT_MAX),
        ("l3_b", Bias, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX),
    ];
    if psqt_enabled {
        groups.push(("psqt_w", Ft, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX));
    }
    groups
}

impl GpuTrainer {
    /// optimizer の kernel に渡す beta1 (`--beta1` か種別の既定値)。
    pub(crate) fn beta1(&self) -> f32 {
        self.optimizer.resolve_beta1(self.beta1_override)
    }

    /// CUDA context を作成し、kernel module を load、10 weight groups + optimizer state +
    /// 中間 activation workspace (`batch_size` 分) を確保。
    ///
    /// 数値精度と optimizer state の形式は [`PrecisionFlags`] で指定する。
    ///
    /// forward 用 FT weight (mirror / comb) は構築時に初期重みと同期されるため、
    /// 返った trainer はそのまま `step` / `validate` できる。`--init-from` /
    /// `--resume` で master を後から上書きする経路だけが
    /// [`sync_ft_forward_weights`](Self::sync_ft_forward_weights) の再呼び出しを
    /// 必要とする。
    ///
    /// `ft_out` は FT 出力次元 (1 perspective あたり、`--ft-out`)、`l1_out` は L1
    /// (per-bucket dense) 層の出力次元 (`--l1`)、`l2_out` は L2 (per-bucket dense)
    /// 層の出力次元 (`--l2`)。これらが weight group の要素数と activation workspace
    /// の幅を決める。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &std::sync::Arc<CudaContext>,
        batch_size: usize,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        head: LayerStackHead,
        num_buckets: usize,
        bucket_mode: BucketMode,
        precision: PrecisionFlags,
        feature_set: FeatureSetSpec,
        optimizer: OptimizerKind,
        optim_groups: OptimGroupConfig,
        norm_loss_factor: Option<f32>,
        psqt_init: Option<&[f32]>,
        init_spec: &LayerStackInit,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_options(
            ctx,
            batch_size,
            ft_out,
            l1_out,
            l2_out,
            head,
            num_buckets,
            bucket_mode,
            precision,
            feature_set,
            optimizer,
            optim_groups,
            norm_loss_factor,
            psqt_init,
            init_spec,
            false,
            None,
        )
    }

    /// forward + loss 専用 trainer を構築する ([`Self::new`] の forward-only 版)。
    ///
    /// optimizer state (`m` / `v` / `slow`)・全 `*_grad`・backward 専用 workspace を
    /// 0-byte で確保するため、同一構成の学習 trainer より device memory 使用量が
    /// 大幅に小さい。FT weight 系では `m` / `v` / `slow` / `grad` の companion
    /// buffer 4 本が消える (`--fp16-opt-state` 時の `m` / `v` は f16 なので削減量は
    /// f32 換算 3 本分)。batch 比例の backward activation-grad も `dft_*` /
    /// `dcombined_*` の `batch × ft_out` 級 4 本を筆頭に確保しない。`validate` /
    /// `validate_step` と weight load 経路のみ使用可で、`step` と
    /// `save_raw_checkpoint` は明示エラーになる。held-out 評価 (`--eval-only`) が
    /// 使う。
    #[allow(clippy::too_many_arguments)]
    #[cfg(all(test, any(feature = "native", feature = "oxide-parity")))]
    pub(crate) fn new_forward_only(
        ctx: &std::sync::Arc<CudaContext>,
        batch_size: usize,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        head: LayerStackHead,
        num_buckets: usize,
        bucket_mode: BucketMode,
        precision: PrecisionFlags,
        feature_set: FeatureSetSpec,
        optimizer: OptimizerKind,
        optim_groups: OptimGroupConfig,
        norm_loss_factor: Option<f32>,
        psqt_init: Option<&[f32]>,
        init_spec: &LayerStackInit,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_with_options(
            ctx,
            batch_size,
            ft_out,
            l1_out,
            l2_out,
            head,
            num_buckets,
            bucket_mode,
            precision,
            feature_set,
            optimizer,
            optim_groups,
            norm_loss_factor,
            psqt_init,
            init_spec,
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_options(
        ctx: &std::sync::Arc<CudaContext>,
        batch_size: usize,
        ft_out: usize,
        l1_out: usize,
        l2_out: usize,
        head: LayerStackHead,
        num_buckets: usize,
        bucket_mode: BucketMode,
        precision: PrecisionFlags,
        feature_set: FeatureSetSpec,
        optimizer: OptimizerKind,
        optim_groups: OptimGroupConfig,
        norm_loss_factor: Option<f32>,
        psqt_init: Option<&[f32]>,
        init_spec: &LayerStackInit,
        forward_only: bool,
        initial_ft_qat: Option<FtQa>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        assert!(
            (1..=MAX_SUPPORTED_NUM_BUCKETS).contains(&num_buckets),
            "GpuTrainer requires num_buckets in [1, {MAX_SUPPORTED_NUM_BUCKETS}]"
        );
        // `precision.ft_fp16_out` は `precision.ft_fp16` を必要とする。CLI validation は
        // 無効な組み合わせを拒否するが、smoke/test は constructor を直接呼べるため、ここでも検査する。
        if precision.ft_fp16_out && !precision.ft_fp16 {
            return Err("--ft-fp16-out requires --ft-fp16".into());
        }
        let width = feature_set.threat_width(ft_out);
        if width == 0 || !width.is_multiple_of(2) || width > ft_out {
            return Err("Threat width must be positive, even and <= FT output width".into());
        }
        #[cfg(feature = "native")]
        let packed = feature_set.packed_rows(ft_out);
        #[cfg(feature = "native")]
        let threat_width = feature_set.threat_profile().map(|_| width);
        if feature_set.threat_square_factorize() {
            crate::training::validate_threat_square_trainer(
                feature_set,
                ft_out,
                psqt_init.is_some(),
            )?;
        }
        if feature_set.king_region_factorize() {
            crate::training::validate_king_region_trainer(
                feature_set,
                ft_out,
                psqt_init.is_some(),
                feature_set.king_relative_factorize(),
            )?;
        }
        #[cfg(feature = "native")]
        let partial_forward = if precision.ft_fp16_out && packed {
            let mode = PartialForward::at_start(ft_out, width)?;
            println!("{}: {mode:?}", packed_log_label(feature_set, "forward"));
            mode
        } else {
            PartialForward::Narrow
        };
        #[cfg(feature = "native")]
        let l2_bytes = ctx.l2_cache_bytes().unwrap_or_default();
        #[cfg(feature = "native")]
        let optimizer_rows = OptimizerRows::at_start(l2_bytes, !forward_only)?;
        #[cfg(feature = "native")]
        let (partial_gather, gather_block, cache_tile, automatic) = if !forward_only
            && precision.ft_fp16_out
            && packed
            && ft_out.is_multiple_of(4)
            && width.is_multiple_of(4)
        {
            let request =
                std::env::var_os("TATARA_PARTIAL_GATHER").unwrap_or_else(|| "auto".into());
            let request = request.to_str().unwrap_or_default();
            let (mode, block, cache_tile) =
                PartialGather::select(request, l2_bytes, batch_size, ft_out, threat_width)?;
            let mode = mode.or_row_without_fused_optimizer(width, psqt_init.is_some());
            let shape = match mode {
                PartialGather::Tile | PartialGather::InterleavedTile => {
                    format!(", block={}x{}", block.threads, block.rows)
                }
                PartialGather::Row | PartialGather::Interleaved => String::new(),
            };
            println!(
                "{}: {mode:?} (request={request}, l2_bytes={l2_bytes}, tile_bytes={}, combined_width={}{shape})",
                packed_log_label(feature_set, "gather"),
                PartialGather::tile_bytes(batch_size),
                ft_out + threat_width.unwrap_or(0)
            );
            (mode, block, cache_tile, request == "auto")
        } else {
            if !forward_only && std::env::var_os("TATARA_PARTIAL_GATHER").is_some() {
                println!("[threat] TATARA_PARTIAL_GATHER has no effect with these options");
            }
            (PartialGather::Row, PartialGather::TILE_BLOCK, false, false)
        };
        #[cfg(feature = "native")]
        let partial_fold =
            if !forward_only && packed && (precision.ft_fp16 || feature_set.ft_factorize()) {
                let requested = PartialFold::at_start()?;
                let mode = if width.is_multiple_of(8) && ft_out.is_multiple_of(4) {
                    requested
                } else {
                    PartialFold::Separate
                };
                let name = match mode {
                    PartialFold::Fused => "fused",
                    PartialFold::Separate => "separate",
                };
                println!("{}: {name}", packed_log_label(feature_set, "fold"));
                mode
            } else {
                PartialFold::Separate
            };
        let compact_h2d = cfg!(feature = "native") && feature_set.threat_profile().is_some();
        let ft_w_n = feature_set.train_ft_weight_len(ft_out);
        #[cfg(not(feature = "native"))]
        if !forward_only {
            validate_unfused_ft_optimizer_len(ft_w_n)?;
        }
        let stream = gpu_runtime::create_compute_stream(ctx)?;
        let module = load_kernel_module_with_fallback(ctx, "nnue_train")?;
        let device_occupancy = DeviceOccupancy::query(ctx)?;
        #[cfg(feature = "native")]
        let ft_gradient_tiles_supported = {
            let fallback = if l2_bytes == 0 {
                ctx.device_name()?
            } else {
                String::new()
            };
            let supported = ft_gradient_tiles_supported(l2_bytes, &fallback);
            if !forward_only
                && ft_gradient_tiles_eligible(
                    feature_set,
                    batch_size,
                    ft_out,
                    precision.ft_fp16_out,
                )
            {
                let mode = if supported { "tile" } else { "scatter" };
                println!("[ft] full-width gather: {mode} (l2_bytes={l2_bytes})");
            }
            supported
        };

        // 各 weight group の element 数 (FT 入力次元は feature set 依存、FT 出力次元は
        // `--ft-out`、L1 出力次元は `--l1`、L2 出力次元は `--l2`、bucket 数は
        // `--num-buckets` 依存。`l2_in` は `l1_out` から導出)。
        // ここでの `base_ft_in` は実 FT row 数 = `ft_in()` (threat 連結時は
        // base + threat)。FT weight init と buffer 確保の「実行部の行数」であり、
        // **factorizer の仮想境界ではない**。fold/reduce が虚行を base 実行
        // セルへ畳む境界は launch 側で別途 `feature_set.base_ft_in()` を使う
        // (threat 行を跨がないため両者は別物)。
        let base_ft_in = feature_set.ft_in();
        let train_ft_in = feature_set.train_ft_in();

        head.validate_dimensions(l1_out, l2_out)?;
        let l2_in = head.l2_inputs(l1_out);
        let l3_in = head.output_inputs(l1_out, l2_out);
        let ft_b_n = ft_out;
        let l1_w_n = num_buckets * l1_out * ft_out;
        let l1_b_n = num_buckets * l1_out;
        let l1_shared_weight_n = ft_out * l1_out;
        let l1_shared_bias_n = l1_out;
        let l2_w_n = num_buckets * l2_out * l2_in;
        let l2_b_n = num_buckets * l2_out;
        let l3_w_n = num_buckets * l3_in;
        let l3_b_n = num_buckets;

        // forward-only では optimizer state (`m` / `v` / `slow`) と `*_grad` を
        // 0-byte で確保する (tf32 off の `dcombined_from_l1_sorted` と同じ
        // dead-allocation 回避手法)。学習 trainer では実長。
        let opt_len = |n: usize| if forward_only { 0 } else { n };

        // weight / bias の初期値を `init_spec` から生成する。fan_in は各層の入力次元
        // (FT=ft_in、L1/L1 shared=ft_out、L2=l2_in、L3=l2_out)、bias は対応 weight と同じ
        // fan_in を使う (`Scale::FanIn` の override 時に bias も同じ半値幅にするため)。
        // bucket 付き層 (l1/l2/l3) は bucket-major layout なので `bucketed` で渡し、
        // `per_bucket_repeat` が立つと block_len = n/num_buckets 分を 1 回生成して
        // num_buckets 回 tile する。
        // FT weight は実 block を base 形状・base fan_in で sample し、factorizer の
        // 仮想 block は zero を append する。train 形状で一括 sample すると (a) 仮想行に
        // noise が入り step-0 の forward が OFF 構成と一致しない、(b) fan_in が変わり
        // 実 row の半値幅がずれる、(c) RNG 消費数が変わり実 row の乱数列が OFF と
        // 不一致になる。bias に仮想部は無いが fan_in は同じ理由で base を使う。
        let ft_w_init =
            init::sample_ft(feature_set, ft_out, &init_spec.ft_w, init_spec.threat_seed);
        let ft_b_init = init::sample(WeightShape::flat(ft_b_n, base_ft_in), &init_spec.ft_b);
        if let Some(qa) = initial_ft_qat {
            // sample_ft zeroes every virtual row, so folding leaves the real rows unchanged.
            validate_initial_ft_qat(
                qa,
                &ft_w_init[..feature_set.ft_weight_len(ft_out)],
                &ft_b_init,
            )?;
        }
        let l1_w_init = init::sample(
            WeightShape::bucketed(l1_w_n, num_buckets, ft_out),
            &init_spec.l1_w,
        );
        let l1_b_init = init::sample(
            WeightShape::bucketed(l1_b_n, num_buckets, ft_out),
            &init_spec.l1_b,
        );
        let l1_shared_weight_init = init::sample(
            WeightShape::flat(l1_shared_weight_n, ft_out),
            &init_spec.l1_shared_weight,
        );
        let l1_shared_bias_init = init::sample(
            WeightShape::flat(l1_shared_bias_n, ft_out),
            &init_spec.l1_shared_bias,
        );
        let l2_w_init = init::sample(
            WeightShape::bucketed(l2_w_n, num_buckets, l2_in),
            &init_spec.l2_w,
        );
        let l2_b_init = init::sample(
            WeightShape::bucketed(l2_b_n, num_buckets, l2_in),
            &init_spec.l2_b,
        );
        let l3_w_init = init::sample(
            WeightShape::bucketed(l3_w_n, num_buckets, l3_in),
            &init_spec.l3_w,
        );
        let l3_b_init = init::sample(WeightShape::flat(l3_b_n, l3_in), &init_spec.l3_b);

        assert!(
            psqt_init.is_none() || feature_set.threat_profile().is_none(),
            "GpuTrainer does not support PSQT with threat features"
        );

        // PSQT shortcut の初期 weight (有効時のみ確保)。入力 `psqt_init` は base 形状
        // (`base_ft_in * num_buckets`) を caller が validation 済 (CLI / `run_training`)。
        // factorizer 有効時は FT weight と同じく実 block を base 形状で受けて仮想 block
        // を zero append し、forward 用 comb を確保する (PSQT も同一のpiece-input 仮想行を持つ)。
        let psqt = match psqt_init {
            Some(init) => {
                let base_expected = base_ft_in * num_buckets;
                if init.len() != base_expected {
                    return Err(format!(
                        "psqt_init length {} != expected {base_expected} (= ft_in {base_ft_in} * num_buckets {num_buckets})",
                        init.len()
                    )
                    .into());
                }
                if feature_set.ft_factorize() {
                    let mut w = init.to_vec();
                    w.resize(train_ft_in * num_buckets, 0.0);
                    Some(PsqtState::new(
                        &stream,
                        &w,
                        Some(base_expected),
                        forward_only,
                    )?)
                } else {
                    Some(PsqtState::new(&stream, init, None, forward_only)?)
                }
            }
            None => None,
        };

        // norm loss reduce pass の per-group norm scratch。長さは対象テンソル中の
        // 最大 group 数 (= 1 launch あたりの最大 n_groups)。対象とその group 数は
        // optimizer step の norm loss 配線と一致させる:
        //   FT weight   ft_out        L1 shared weight l1_out
        //   L1 weight   buckets*l1_out L2 weight  buckets*l2_out
        //   L3 weight   buckets        bias 各    1
        let norm_scratch_len = if norm_loss_factor.is_some() {
            ft_out
                .max(l1_out)
                .max(num_buckets * l1_out)
                .max(num_buckets * l2_out)
                .max(num_buckets)
                .max(1)
        } else {
            1
        };
        let mut threat_pair_starts_host: Vec<u32> = feature_set
            .threat_factorize_pair_starts()
            .into_iter()
            .map(|x| x as u32)
            .collect();
        if threat_pair_starts_host.is_empty() {
            threat_pair_starts_host.push(0);
        }

        #[cfg(feature = "native")]
        let partial_ft_virtual_rows =
            if partial_fold == PartialFold::Fused && feature_set.ft_factorize() {
                let rows = partial_ft_virtual_rows(
                    feature_set.piece_rows(),
                    |row| ft_factorize_host::piece_virtual_row(&feature_set, row),
                    &threat_pair_starts_host,
                );
                assert_eq!(rows.len(), feature_set.ft_in());
                Some(DeviceBuffer::from_host(&stream, &rows)?)
            } else {
                None
            };
        #[cfg(feature = "native")]
        let threat_squares =
            match shogi_features::threat::ThreatSquareFactors::for_spec(feature_set) {
                Some(factors) => {
                    let mut partners: Vec<u32> =
                        factors.partners.iter().flatten().copied().collect();
                    // Pin rows have a pair factor, but no from/to-square factors.
                    partners.resize(feature_set.threat_dims() * 3, u32::MAX);
                    let (offsets, members) = factors.members();
                    let scheduled = if ft_out.is_multiple_of(4)
                        && feature_set.threat_width(ft_out).is_multiple_of(4)
                    {
                        let (offsets, members) = shogi_features::threat::prepend_pair_groups(
                            &threat_pair_starts_host,
                            &offsets,
                            &members,
                        );
                        let tasks =
                            shogi_features::threat::square_reduction_tasks(&offsets, &members);
                        Some(ScheduledReduction {
                            tasks: DeviceBuffer::from_host(&stream, tasks.as_flattened())?,
                            members: DeviceBuffer::from_host(&stream, &members)?,
                        })
                    } else {
                        None
                    };
                    Some(FtFactorTables {
                        scheduled,
                        partners: DeviceBuffer::from_host(&stream, &partners)?,
                        offsets: DeviceBuffer::from_host(&stream, &offsets)?,
                        members: DeviceBuffer::from_host(&stream, &members)?,
                    })
                }
                _ => None,
            };

        #[cfg(feature = "native")]
        let king_regions = if feature_set.king_region_factorize() {
            let partners: Vec<u32> = (0..feature_set.base_ft_in())
                .map(|row| {
                    feature_set
                        .king_region_factor_partner(row)
                        .map_or(u32::MAX, |v| v as u32)
                })
                .collect();
            let (offsets, members) = shogi_features::threat::factor_members(
                feature_set.king_region_factor_rows(),
                partners
                    .iter()
                    .map(|&group| (group != u32::MAX).then_some(group)),
            );
            Some(FtFactorTables {
                scheduled: None,
                partners: DeviceBuffer::from_host(&stream, &partners)?,
                offsets: DeviceBuffer::from_host(&stream, &offsets)?,
                members: DeviceBuffer::from_host(&stream, &members)?,
            })
        } else {
            None
        };

        // lookahead slow weight は **0 初期化**。ranger の初回 lerp (`step % k == 0`)
        // で `weights = alpha*weights + (1-alpha)*0 = alpha*weights` となる。
        let mut trainer = Self {
            qat_mode: crate::qat::QatMode::Off,
            #[cfg(feature = "native")]
            qat_workspace: None,
            wdl_ignore_draws: false,
            king_aux_weight: 0.0,
            #[cfg(feature = "native")]
            king_aux_errors: None,
            #[cfg(feature = "native")]
            king_aux_sample: None,
            #[cfg(feature = "native")]
            king_aux_ratios: None,
            stream: stream.clone(),
            module,
            device_occupancy,
            #[cfg(feature = "native")]
            ft_gradient_tiles_supported,
            // FT
            ft_w: DeviceBuffer::from_host(&stream, &ft_w_init)?,
            ft_w_m: ft_moment(
                &stream,
                opt_len(ft_w_n),
                precision.fp16_opt_state,
                precision.ft_state_host,
            )?,
            ft_w_v: ft_moment(
                &stream,
                opt_len(ft_w_n),
                precision.fp16_opt_state,
                precision.ft_state_host,
            )?,
            ft_w_slow: ft_slow(&stream, opt_len(ft_w_n), precision.ft_state_host)?,
            ft_slow_in_master: false,
            ft_w_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(ft_w_n))?,
            // factorizer 有効時の `ft_w_h` / `ft_w_fold32` は forward 用 comb
            // (base 形状)、無効時の `ft_w_h` は master の cast mirror (train 形状
            // = base と同値)。いずれも `sync_ft_forward_weights` が初期同期する。
            ft_w_h: if precision.ft_fp16 && !feature_set.packed_rows(ft_out) {
                let n = if feature_set.ft_factorize() {
                    feature_set.ft_weight_len(ft_out)
                } else {
                    ft_w_n
                };
                Some(DeviceBuffer::<f16>::zeroed(&stream, n)?)
            } else {
                None
            },
            ft_b_qat: None,
            ft_w_fold32: if (feature_set.ft_factorize() && !precision.ft_fp16)
                || (feature_set.packed_rows(ft_out)
                    && !cfg!(feature = "native")
                    && precision.ft_fp16)
            {
                Some(DeviceBuffer::<f32>::zeroed(
                    &stream,
                    feature_set.ft_weight_len(ft_out),
                )?)
            } else {
                None
            },
            #[cfg(feature = "native")]
            partial_ft_w_h: if precision.ft_fp16 && feature_set.packed_rows(ft_out) {
                Some(DeviceBuffer::<f16>::zeroed(
                    &stream,
                    feature_set.ft_weight_len(ft_out),
                )?)
            } else {
                None
            },
            threat_pair_starts: DeviceBuffer::from_host(&stream, &threat_pair_starts_host)?,
            #[cfg(feature = "native")]
            ft_i8_clamp: false,
            #[cfg(feature = "native")]
            partial_forward,
            #[cfg(feature = "native")]
            partial_gather,
            #[cfg(feature = "native")]
            gather_block,
            #[cfg(feature = "native")]
            auto_interleaved_l2_bytes: (automatic && partial_gather.is_interleaved())
                .then_some(l2_bytes),
            #[cfg(feature = "native")]
            auto_separate_gather: (automatic && !partial_gather.is_interleaved())
                .then_some(partial_gather),
            #[cfg(feature = "native")]
            optimizer_rows,
            #[cfg(feature = "native")]
            sampling: None,
            #[cfg(feature = "native")]
            speed: Default::default(),
            #[cfg(feature = "native")]
            dense_optimizer: None,
            #[cfg(feature = "native")]
            dense_rows: None,
            #[cfg(feature = "native")]
            kept_rows: None,
            #[cfg(feature = "native")]
            int8_gradient: None,
            #[cfg(feature = "native")]
            ft_interval: None,
            #[cfg(feature = "native")]
            lazy_moments: None,
            #[cfg(feature = "native")]
            idle_ft_interval: None,
            #[cfg(feature = "native")]
            ft_norm_parts: None,
            #[cfg(feature = "native")]
            cache_tile,
            #[cfg(feature = "native")]
            stm_index: if partial_gather.is_interleaved() {
                Some(StmInverseIndex {
                    offsets: DeviceBuffer::zeroed(&stream, feature_set.ft_in() + 1)?,
                    positions: DeviceBuffer::zeroed(
                        &stream,
                        batch_size.max(1) * feature_set.max_active(),
                    )?,
                })
            } else {
                None
            },
            #[cfg(feature = "native")]
            ft_pair_limit: 0,
            #[cfg(feature = "native")]
            ft_pairs_optional: false,
            #[cfg(feature = "native")]
            pair_rows: None,
            #[cfg(feature = "native")]
            partial_fold,
            #[cfg(feature = "native")]
            partial_ft_virtual_rows,
            #[cfg(feature = "native")]
            threat_squares,
            #[cfg(feature = "native")]
            king_regions,
            partial_ft_shape: DeviceBuffer::from_host(
                &stream,
                &[
                    ft_out as u32,
                    feature_set.piece_rows() as u32,
                    feature_set.threat_dims() as u32,
                    feature_set.threat_width(ft_out) as u32,
                    feature_set.max_active() as u32,
                    feature_set.piece_inputs() as u32,
                    feature_set.ft_factorize() as u32,
                    precision.ft_fp16 as u32,
                    if feature_set.ft_factorize() {
                        feature_set.threat_factorize_pair_count() as u32
                    } else {
                        0
                    },
                    feature_set.king_region_factor_rows() as u32,
                    ft_factorize_host::piece_fold_mode(&feature_set),
                ],
            )?,
            partial_norm_sums: DeviceBuffer::<f64>::zeroed(
                &stream,
                if feature_set.packed_rows(ft_out) {
                    ft_out * 256
                } else {
                    1
                },
            )?,
            empty_threat_pair_starts: DeviceBuffer::from_host(&stream, &[0_u32])?,
            ft_b: DeviceBuffer::from_host(&stream, &ft_b_init)?,
            ft_b_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(ft_b_n))?,
            ft_b_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(ft_b_n))?,
            ft_b_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(ft_b_n))?,
            ft_b_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(ft_b_n))?,
            // L1
            l1_w: DeviceBuffer::from_host(&stream, &l1_w_init)?,
            l1_w_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_w_n))?,
            l1_w_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_w_n))?,
            l1_w_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_w_n))?,
            l1_w_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_w_n))?,
            l1_b: DeviceBuffer::from_host(&stream, &l1_b_init)?,
            l1_b_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_b_n))?,
            l1_b_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_b_n))?,
            l1_b_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_b_n))?,
            l1_b_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_b_n))?,
            // L1 shared
            l1_shared_weight: DeviceBuffer::from_host(&stream, &l1_shared_weight_init)?,
            l1_shared_weight_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_weight_n))?,
            l1_shared_weight_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_weight_n))?,
            l1_shared_weight_slow: DeviceBuffer::<f32>::zeroed(
                &stream,
                opt_len(l1_shared_weight_n),
            )?,
            l1_effective_params: None,
            l1_shared_weight_grad: DeviceBuffer::<f32>::zeroed(
                &stream,
                opt_len(l1_shared_weight_n),
            )?,
            l1_shared_bias: DeviceBuffer::from_host(&stream, &l1_shared_bias_init)?,
            l1_shared_bias_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_bias_n))?,
            l1_shared_bias_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_bias_n))?,
            l1_shared_bias_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_bias_n))?,
            l1_shared_bias_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l1_shared_bias_n))?,
            // L2
            l2_w: DeviceBuffer::from_host(&stream, &l2_w_init)?,
            l2_w_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_w_n))?,
            l2_w_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_w_n))?,
            l2_w_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_w_n))?,
            l2_w_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_w_n))?,
            l2_b: DeviceBuffer::from_host(&stream, &l2_b_init)?,
            l2_b_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_b_n))?,
            l2_b_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_b_n))?,
            l2_b_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_b_n))?,
            l2_b_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l2_b_n))?,
            // L3
            l3_w: DeviceBuffer::from_host(&stream, &l3_w_init)?,
            l3_w_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_w_n))?,
            l3_w_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_w_n))?,
            l3_w_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_w_n))?,
            l3_w_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_w_n))?,
            l3_b: DeviceBuffer::from_host(&stream, &l3_b_init)?,
            l3_b_m: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_b_n))?,
            l3_b_v: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_b_n))?,
            l3_b_slow: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_b_n))?,
            l3_b_grad: DeviceBuffer::<f32>::zeroed(&stream, opt_len(l3_b_n))?,
            stack_shared_delta: None,
            psqt,
            // 中間 activation workspace (`batch_size` 分。最低 1 で確保して
            // `len_batch == 0` (未確保) を作らない — smoke は小さい固定 batch を渡す)。
            // FT activation の f16 buffer 確保は `ft_fp16_out` で決まる。
            ws: GpuWorkspace::new(
                &stream,
                batch_size.max(1),
                ft_out,
                l1_out,
                l2_out,
                head,
                num_buckets,
                precision.ft_fp16_out,
                precision.tf32,
                feature_set,
                forward_only,
                compact_h2d,
            )?,
            // loss + step
            loss_acc: DeviceBuffer::<f64>::zeroed(&stream, 1)?,
            weight_sum_acc: DeviceBuffer::<f64>::zeroed(&stream, 1)?,
            fp16_clamp_counter: DeviceBuffer::<u64>::zeroed(&stream, 1)?,
            fp16_clamp_elems_written: 0,
            loss_ring: AsyncLossRing::new(ctx)?,
            input_ring: InputUploadRing::new(
                ctx,
                batch_size.max(1),
                feature_set.max_active(),
                compact_h2d,
            )?,
            input_step_poisoned: false,
            cublas: CublasHandle::new(&stream, precision.tf32)?,
            ft_fp16: precision.ft_fp16,
            ft_fp16_out: precision.ft_fp16_out,
            fp16_opt_state: precision.fp16_opt_state,
            ft_state_host: precision.ft_state_host,
            tf32: precision.tf32,
            feature_set,
            optim_groups,
            adam_bias_correction: false,
            beta1_override: None,
            norm_loss_factor,
            norm_scratch: DeviceBuffer::<f32>::zeroed(&stream, norm_scratch_len)?,
            num_buckets,
            bucket_mode,
            freeze_ft: false,
            optimizer,
            step_count: 0,
            qat_warmup_steps: None,
            lr_total_steps: None,
            #[cfg(feature = "native")]
            precision_diagnostic: None,
            #[cfg(feature = "native")]
            ft_fused_optimizer_disabled: false,
            #[cfg(test)]
            skip_optimizer_for_test: false,
            #[cfg(feature = "native")]
            ft_grad_active_rows_only: false,
            #[cfg(feature = "native")]
            ft_norms: DeviceBuffer::<f32>::zeroed(&stream, ft_out)?,
            #[cfg(feature = "native")]
            ft_norm_sums: DeviceBuffer::<f64>::zeroed(&stream, ft_out)?,
            #[cfg(feature = "native")]
            ft_norm_sums_current: false,
            ft_qa: FtQa::default(),
            ft_weight_clamp_i8: false,
            threat_weight_clamp_i8: false,
            ft_weight_clamp_i8_interval: None,
            ft_weight_qat_start_sb: None,
            #[cfg(feature = "native")]
            ft_weight_clamp_counts: DeviceBuffer::<u64>::zeroed(&stream, 2)?,
            forward_only,
        };
        // forward 用 FT weight (mirror / comb) を初期重みと同期し、構築直後から
        // step / validate 可能にする (zero のままの buffer を初回 forward が読む
        // 呼び出し順依存を持たない)。master を後から上書きする経路 (--init-from /
        // --resume) は load 後に caller が再同期する。
        trainer.sync_ft_forward_weights()?;
        Ok(trainer)
    }

    pub(crate) fn initialize_lookahead_from_master(
        &mut self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.forward_only || !self.optimizer.uses_lookahead() {
            return Ok(());
        }
        let copy = |master: &DeviceBuffer<f32>,
                    slow: &mut DeviceBuffer<f32>|
         -> Result<(), Box<dyn std::error::Error>> {
            slow.copy_from_host(&self.stream, &master.to_host_vec(&self.stream)?)?;
            Ok(())
        };
        copy(&self.ft_w, &mut self.ft_w_slow)?;
        self.ft_slow_in_master = false;
        copy(&self.ft_b, &mut self.ft_b_slow)?;
        copy(&self.l1_w, &mut self.l1_w_slow)?;
        copy(&self.l1_b, &mut self.l1_b_slow)?;
        copy(&self.l1_shared_weight, &mut self.l1_shared_weight_slow)?;
        copy(&self.l1_shared_bias, &mut self.l1_shared_bias_slow)?;
        copy(&self.l2_w, &mut self.l2_w_slow)?;
        copy(&self.l2_b, &mut self.l2_b_slow)?;
        copy(&self.l3_w, &mut self.l3_w_slow)?;
        copy(&self.l3_b, &mut self.l3_b_slow)?;
        if let Some(shared) = &mut self.stack_shared_delta {
            for layer in [&mut shared.l2, &mut shared.l3] {
                copy(&layer.w, &mut layer.w_slow)?;
                copy(&layer.b, &mut layer.b_slow)?;
            }
        }
        if let Some(psqt) = &mut self.psqt {
            copy(&psqt.w, &mut psqt.w_slow)?;
        }
        Ok(())
    }

    /// Apply the existing L1 shared-delta parameterization to L2 and L3.
    ///
    /// Shared terms start at zero, so enabling this keeps the initial forward
    /// pass identical to the control.
    pub(crate) fn enable_stack_shared_delta(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.stack_shared_delta.is_some() {
            return Ok(());
        }
        let z = |n| DeviceBuffer::<f32>::zeroed(&self.stream, n);
        // forward-only trainer では optimizer state (`m` / `v` / `slow`) と grad を
        // 0-byte で確保する。master (`w` / `b`) と forward が読む folded は実長。
        let opt_len = |n: usize| if self.forward_only { 0 } else { n };
        let layer = |w_n: usize,
                     b_n: usize,
                     bucket_w_n: usize,
                     bucket_b_n: usize|
         -> Result<SharedDenseLayerState, Box<dyn std::error::Error>> {
            Ok(SharedDenseLayerState {
                w: z(w_n)?,
                w_m: z(opt_len(w_n))?,
                w_v: z(opt_len(w_n))?,
                w_slow: z(opt_len(w_n))?,
                w_grad: z(opt_len(w_n))?,
                b: z(b_n)?,
                b_m: z(opt_len(b_n))?,
                b_v: z(opt_len(b_n))?,
                b_slow: z(opt_len(b_n))?,
                b_grad: z(opt_len(b_n))?,
                folded_w: z(bucket_w_n)?,
                folded_b: z(bucket_b_n)?,
            })
        };
        let l2_w_n = self.ws.l2_out * self.ws.l2_in();
        let l2_b_n = self.ws.l2_out;
        let l3_w_n = self.ws.l3_in();
        self.stack_shared_delta = Some(StackSharedDelta {
            l2: layer(
                l2_w_n,
                l2_b_n,
                self.num_buckets * l2_w_n,
                self.num_buckets * l2_b_n,
            )?,
            l3: layer(l3_w_n, 1, self.num_buckets * l3_w_n, self.num_buckets)?,
        });
        self.sync_stack_forward_weights()
    }

    /// FT factorizer の仮想行のうち **指定 block だけ** を 0 化する。base 実行と
    /// dense 層、指定外の仮想 block は変えないため、その block の fold 寄与
    /// (block の仮想行が forward 出力を変えること) だけを分離して検証できる。
    /// 呼び出し後は `sync_ft_forward_weights` で forward 用 comb を再生成する
    /// こと。仮想行の layout は `[実行 | virtual piece rows | virtual
    /// threat-pair rows]` ([`FeatureSetSpec::train_ft_in`] の並び)。
    #[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
    pub(crate) fn zero_factorizer_virtual_block_for_test(
        &mut self,
        block: FactorizerVirtualBlock,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !self.feature_set.ft_factorize() {
            return Err("the trainer has no factorizer virtual rows".into());
        }
        let ft_out = self.ws.ft_out;
        let ft_in = self.feature_set.ft_in();
        let threat_pair_rows = self.feature_set.threat_factorize_pair_count();
        let piece_rows = self.feature_set.ft_factorize_virtual_rows() - threat_pair_rows;
        let (row_start, row_end) = match block {
            FactorizerVirtualBlock::ThreatPairs => {
                if threat_pair_rows == 0 {
                    return Err("the trainer has no threat-pair virtual rows".into());
                }
                (ft_in + piece_rows, ft_in + piece_rows + threat_pair_rows)
            }
            FactorizerVirtualBlock::Psqt => {
                let psqt = self
                    .psqt
                    .as_mut()
                    .ok_or("the trainer has no PSQT virtual block")?;
                let base_len = ft_in * self.num_buckets;
                let mut host = psqt.w.to_host_vec(&self.stream)?;
                for value in &mut host[base_len..] {
                    *value = 0.0;
                }
                psqt.w = DeviceBuffer::from_host(&self.stream, &host)?;
                return Ok(());
            }
        };
        #[cfg(feature = "native")]
        self.restore_ft_slow()?;
        let mut host = self.ft_w.to_host_vec(&self.stream)?;
        for value in &mut host[row_start * ft_out..row_end * ft_out] {
            *value = 0.0;
        }
        self.ft_w = DeviceBuffer::from_host(&self.stream, &host)?;
        #[cfg(feature = "native")]
        {
            self.ft_norm_sums_current = false;
        }
        Ok(())
    }

    #[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
    pub(crate) fn set_stack_shared_delta_for_test(
        &mut self,
        l2_w: &[f32],
        l2_b: &[f32],
        l3_w: &[f32],
        l3_b: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let f = self
            .stack_shared_delta
            .as_mut()
            .ok_or("stack shared delta is disabled")?;
        f.l2.w = DeviceBuffer::from_host(&self.stream, l2_w)?;
        f.l2.b = DeviceBuffer::from_host(&self.stream, l2_b)?;
        f.l3.w = DeviceBuffer::from_host(&self.stream, l3_w)?;
        f.l3.b = DeviceBuffer::from_host(&self.stream, l3_b)?;
        self.sync_stack_forward_weights()
    }

    #[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
    pub(crate) fn reduce_l2_weight_grad_for_test(
        &mut self,
        bucketed_grad: &[f32],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let group_len = self.ws.l2_out * self.ws.l2_in();
        if bucketed_grad.len() != self.num_buckets * group_len {
            return Err("invalid bucketed gradient length".into());
        }
        self.l2_w_grad = DeviceBuffer::from_host(&self.stream, bucketed_grad)?;
        let f = self
            .stack_shared_delta
            .as_mut()
            .ok_or("stack shared delta is disabled")?;
        unsafe {
            cuda_launch! {
                kernel: stack_shared_delta_reduce_grad,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(group_len),
                args: [
                    slice(self.l2_w_grad), slice_mut(f.l2.w_grad),
                    self.num_buckets as u32, group_len as u32
                ]
            }
        }?;
        f.l2.w_grad.to_host_vec(&self.stream).map_err(Into::into)
    }

    fn sync_stack_forward_weights(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let Some(f) = self.stack_shared_delta.as_mut() else {
            return Ok(());
        };
        let fold = |bucketed: &DeviceBuffer<f32>,
                    shared: &DeviceBuffer<f32>,
                    mut folded: &mut DeviceBuffer<f32>,
                    group_len: usize|
         -> Result<(), Box<dyn std::error::Error>> {
            unsafe {
                cuda_launch! {
                    kernel: stack_shared_delta_fold,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(self.num_buckets * group_len),
                    args: [
                        slice(bucketed), slice(shared), slice_mut(folded),
                        self.num_buckets as u32, group_len as u32
                    ]
                }
            }?;
            Ok(())
        };
        fold(
            &self.l2_w,
            &f.l2.w,
            &mut f.l2.folded_w,
            self.ws.l2_out * self.ws.l2_in(),
        )?;
        fold(&self.l2_b, &f.l2.b, &mut f.l2.folded_b, self.ws.l2_out)?;
        fold(&self.l3_w, &f.l3.w, &mut f.l3.folded_w, self.ws.l3_in())?;
        fold(&self.l3_b, &f.l3.b, &mut f.l3.folded_b, 1)?;
        Ok(())
    }

    #[cfg(not(feature = "native"))]
    pub(crate) fn gathers_tiles_for_cache(&self) -> bool {
        false
    }

    pub(crate) fn enable_l1_shared_from_buckets(
        &mut self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let compose = self.tf32 || !l1_input_gradient_fused(self.ws.l1_out);
        self.l1_effective_params = Some(EffectiveL1 {
            w: DeviceBuffer::zeroed(&self.stream, if compose { self.l1_w.len() } else { 0 })?,
            b: DeviceBuffer::zeroed(&self.stream, if compose { self.l1_b.len() } else { 0 })?,
        });
        Ok(())
    }

    pub(crate) fn set_freeze_ft(&mut self, freeze: bool) {
        self.freeze_ft = freeze;
        #[cfg(feature = "native")]
        if freeze {
            self.ft_grad_active_rows_only = false;
        }
    }

    /// Like `load_layerstack_weights`, this leaves the forward FT copies stale; call
    /// `sync_ft_forward_weights` before the next forward pass.
    pub(crate) fn load_ft_weights(
        &mut self,
        source: &LayerStackWeights,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_out = self.ws.ft_out;
        if source.feature_set != self.feature_set
            || source.ft_b.len() != ft_out
            || source.ft_w.len() != self.feature_set.ft_weight_len(ft_out)
        {
            return Err("FT source feature set or packed dimensions do not match trainer".into());
        }
        if self.feature_set.ft_factorize() {
            return Err("FT-only import requires FT factorization to be disabled".into());
        }
        // Without a bucket spec, the source weights carry no routing identity for PSQT.
        if source.psqt_w.is_some()
            && (source.num_buckets != self.num_buckets
                || !matches!(
                    (self.bucket_mode, source.bucket_spec),
                    (BucketMode::Spec(target), Some(source)) if target == source
                ))
        {
            return Err(
                "FT-only import with PSQT requires matching bucket mode, count and spec".into(),
            );
        }
        self.load_feature_transform_weights(source)
    }

    /// `LayerStackWeights` から weight buffer を device に upload (pretrained 注入、`--init-from`)。
    ///
    /// Optimizer state reset:
    /// - `m`, `v`: 0 (fresh start、1st/2nd moment)
    /// - `slow`: **loaded weights と同値** (warm-start anchor。from-scratch path
    ///   (`GpuTrainer::new`) は `slow = 0` だが、`--init-from` は量子化済 NNUE の
    ///   continue-training/fine-tuning で optimizer state を持たない。`slow = 0`
    ///   のままだと初回 lookahead lerp で `new_w = alpha*fast + (1-alpha)*0
    ///   = alpha*fast` となり読み込んだ重みが全て ~alpha 倍に縮む。`slow = w_loaded`
    ///   にすると初回 lerp は `new_w = alpha*fast + (1-alpha)*w_loaded` で、
    ///   fine-tuning は lr が小さく `fast ≈ w_loaded` なので **0 ではなく
    ///   読み込んだ重みの方へ寄せる** anchor になる)
    /// - `grad`: 0
    /// - `step_count`: 0 (1-indexed、次 step は 1)
    ///
    /// forward が読む FT weight の写し (`--ft-fp16` の FP16 mirror など) は更新しない。
    /// forward の前に caller が `sync_ft_forward_weights` を呼ぶ。
    ///
    /// 注: `step_count = 0` 状態で `step()` を呼ぶと `self.step_count += 1` → 1 に
    /// なってから `OptimizerKind::step_size_denom(1, ..)` を呼ぶ。rectified
    /// schedule (`radam_compute_step_size_denom`) は step >= 1 で安全動作
    /// (step=0 では `beta^0 = 1` → `bc1 = 0` で `step_size = 1/0 = inf` になる)。
    /// 本実装は step=0 で呼ばないため OK。
    pub(crate) fn load_layerstack_weights(
        &mut self,
        w: &LayerStackWeights,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if w.head != self.ws.head {
            return Err("input network head does not match --layerstack-head".into());
        }
        // 本経路は companion buffer (`ft_w_m`/`v`/`grad`/`slow`) を base 長で
        // 再確保するため、factorize 有効 trainer (train 長の `ft_w`) には適用
        // できない (spec 等値性でも弾かれるが、長さ不変条件をここで閉じる)。
        if self.feature_set.ft_factorize() {
            return Err(invalid_data(
                "load_layerstack_weights does not support an ft-factorize trainer (a \
                 quantised .bin has no virtual factorizer rows)"
                    .to_string(),
            ));
        }
        // optimizer companion buffer (`ft_w_m`/`v`/`grad`/`slow`) は trainer の
        // feature set で確保済。weight の feature set が異なると `ft_w` だけ別長に
        // なり optimizer step が out-of-bounds になるため、ここで弾く。
        if w.feature_set != self.feature_set {
            return Err(invalid_data(format!(
                "weight feature set '{}' (ft-factorize {}) does not match trainer feature \
                 set '{}' (ft-factorize {})",
                w.feature_set.canonical_name(),
                w.feature_set.ft_factorize(),
                self.feature_set.canonical_name(),
                self.feature_set.ft_factorize()
            )));
        }
        self.load_feature_transform_weights(w)?;
        self.l1_w = DeviceBuffer::from_host(&self.stream, &w.l1_w)?;
        self.l1_b = DeviceBuffer::from_host(&self.stream, &w.l1_b)?;
        self.l1_shared_weight = DeviceBuffer::from_host(&self.stream, &w.l1_shared_weight)?;
        self.l1_shared_bias = DeviceBuffer::from_host(&self.stream, &w.l1_shared_bias)?;
        self.l2_w = DeviceBuffer::from_host(&self.stream, &w.l2_w)?;
        self.l2_b = DeviceBuffer::from_host(&self.stream, &w.l2_b)?;
        self.l3_w = DeviceBuffer::from_host(&self.stream, &w.l3_w)?;
        self.l3_b = DeviceBuffer::from_host(&self.stream, &w.l3_b)?;
        // Optimizer state reset (forward-only trainer は optimizer state を持たない
        // ため skip し、0-byte のまま維持する):
        // - m, v: 0 (fresh start)
        // - slow: loaded weights と同値 (warm-start anchor: 初回 lookahead lerp が
        //   0 でなく読み込んだ重みの方へ寄る。`slow = 0` だと alpha 倍に縮む)
        // - grad: 0
        if !self.forward_only {
            let zeros_f32 = |n: usize| -> Result<DeviceBuffer<f32>, Box<dyn std::error::Error>> {
                DeviceBuffer::<f32>::zeroed(&self.stream, n).map_err(Into::into)
            };
            let ft_out = self.ws.ft_out;
            let l1_out = self.ws.l1_out;
            let l2_out = self.ws.l2_out;
            let l2_in = self.ws.l2_in();
            let l1_w_n = self.num_buckets * l1_out * ft_out;
            let l1_b_n = self.num_buckets * l1_out;
            let l1_shared_weight_n = ft_out * l1_out;
            let l1_shared_bias_n = l1_out;
            let l2_w_n = self.num_buckets * l2_out * l2_in;
            let l2_b_n = self.num_buckets * l2_out;
            let l3_w_n = self.num_buckets * self.ws.l3_in();
            let l3_b_n = self.num_buckets;
            self.l1_w_m = zeros_f32(l1_w_n)?;
            self.l1_w_v = zeros_f32(l1_w_n)?;
            self.l1_w_slow = DeviceBuffer::from_host(&self.stream, &w.l1_w)?;
            self.l1_w_grad = zeros_f32(l1_w_n)?;
            self.l1_b_m = zeros_f32(l1_b_n)?;
            self.l1_b_v = zeros_f32(l1_b_n)?;
            self.l1_b_slow = DeviceBuffer::from_host(&self.stream, &w.l1_b)?;
            self.l1_b_grad = zeros_f32(l1_b_n)?;
            self.l1_shared_weight_m = zeros_f32(l1_shared_weight_n)?;
            self.l1_shared_weight_v = zeros_f32(l1_shared_weight_n)?;
            self.l1_shared_weight_slow =
                DeviceBuffer::from_host(&self.stream, &w.l1_shared_weight)?;
            self.l1_shared_weight_grad = zeros_f32(l1_shared_weight_n)?;
            self.l1_shared_bias_m = zeros_f32(l1_shared_bias_n)?;
            self.l1_shared_bias_v = zeros_f32(l1_shared_bias_n)?;
            self.l1_shared_bias_slow = DeviceBuffer::from_host(&self.stream, &w.l1_shared_bias)?;
            self.l1_shared_bias_grad = zeros_f32(l1_shared_bias_n)?;
            self.l2_w_m = zeros_f32(l2_w_n)?;
            self.l2_w_v = zeros_f32(l2_w_n)?;
            self.l2_w_slow = DeviceBuffer::from_host(&self.stream, &w.l2_w)?;
            self.l2_w_grad = zeros_f32(l2_w_n)?;
            self.l2_b_m = zeros_f32(l2_b_n)?;
            self.l2_b_v = zeros_f32(l2_b_n)?;
            self.l2_b_slow = DeviceBuffer::from_host(&self.stream, &w.l2_b)?;
            self.l2_b_grad = zeros_f32(l2_b_n)?;
            self.l3_w_m = zeros_f32(l3_w_n)?;
            self.l3_w_v = zeros_f32(l3_w_n)?;
            self.l3_w_slow = DeviceBuffer::from_host(&self.stream, &w.l3_w)?;
            self.l3_w_grad = zeros_f32(l3_w_n)?;
            self.l3_b_m = zeros_f32(l3_b_n)?;
            self.l3_b_v = zeros_f32(l3_b_n)?;
            self.l3_b_slow = DeviceBuffer::from_host(&self.stream, &w.l3_b)?;
            self.l3_b_grad = zeros_f32(l3_b_n)?;
        }
        self.step_count = 0;
        #[cfg(feature = "native")]
        self.mark_ft_moment_rows(true)?;
        self.sync_stack_forward_weights()?;
        Ok(())
    }

    fn load_feature_transform_weights(
        &mut self,
        w: &LayerStackWeights,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let psqt_len = self.feature_set.ft_in() * self.num_buckets;
        match (self.psqt.is_some(), w.psqt_w.as_ref()) {
            (true, Some(weights)) if weights.len() != psqt_len => {
                return Err(invalid_data(format!(
                    "weight psqt_w length {} != expected {psqt_len}",
                    weights.len()
                )));
            }
            (true, None) => {
                return Err(invalid_data(
                    "trainer has PSQT enabled but weights have no psqt_w (use a PSQT-trained .bin)"
                        .to_string(),
                ));
            }
            (false, Some(_)) => {
                return Err(invalid_data(
                    "weights carry psqt_w but trainer has PSQT disabled (rerun with --psqt)"
                        .to_string(),
                ));
            }
            _ => {}
        }
        self.ft_w = DeviceBuffer::from_host(&self.stream, &w.ft_w)?;
        self.ft_slow_in_master = false;
        self.ft_b = DeviceBuffer::from_host(&self.stream, &w.ft_b)?;
        #[cfg(feature = "native")]
        {
            self.ft_norm_sums_current = false;
        }
        if !self.forward_only {
            let ft_b_n = self.ws.ft_out;
            let ft_w_n = self.feature_set.ft_weight_len(ft_b_n);
            self.ft_w_m = ft_moment(
                &self.stream,
                ft_w_n,
                self.fp16_opt_state,
                self.ft_state_host,
            )?;
            self.ft_w_v = ft_moment(
                &self.stream,
                ft_w_n,
                self.fp16_opt_state,
                self.ft_state_host,
            )?;
            self.ft_w_slow = if self.ft_state_host {
                let mut slow = ft_slow(&self.stream, w.ft_w.len(), true)?;
                slow.copy_from_host(&self.stream, &w.ft_w)?;
                slow
            } else {
                DeviceBuffer::from_host(&self.stream, &w.ft_w)?
            };
            self.ft_w_grad = DeviceBuffer::zeroed(&self.stream, ft_w_n)?;
            self.ft_b_m = DeviceBuffer::zeroed(&self.stream, ft_b_n)?;
            self.ft_b_v = DeviceBuffer::zeroed(&self.stream, ft_b_n)?;
            self.ft_b_slow = DeviceBuffer::from_host(&self.stream, &w.ft_b)?;
            self.ft_b_grad = DeviceBuffer::zeroed(&self.stream, ft_b_n)?;
        }
        if let Some((psqt, weights)) = self.psqt.as_mut().zip(w.psqt_w.as_ref()) {
            psqt.w = DeviceBuffer::from_host(&self.stream, weights)?;
            if !self.forward_only {
                psqt.w_m = DeviceBuffer::<f32>::zeroed(&self.stream, psqt_len)?;
                psqt.w_v = DeviceBuffer::<f32>::zeroed(&self.stream, psqt_len)?;
                psqt.w_slow = DeviceBuffer::from_host(&self.stream, weights)?;
                psqt.w_grad = DeviceBuffer::<f32>::zeroed(&self.stream, psqt_len)?;
            }
        }
        Ok(())
    }

    /// `l3_b` の 1st moment を host へ download する (optimizer 配線検証テスト用。
    /// 出力 bias は loss 勾配が直接届き、smoke バッチでも underflow しない)。
    #[cfg(test)]
    pub(crate) fn l3_b_m_to_host(&self) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        self.l3_b_m.to_host_vec(&self.stream).map_err(Into::into)
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn l2_l3_weight_grads_to_host_for_test(
        &self,
    ) -> Result<[DenseWeightGradTestData; 2], Box<dyn std::error::Error>> {
        Ok([
            DenseWeightGradTestData {
                input: self.ws.l2_input.to_host_vec(&self.stream)?,
                output_grad: self.ws.dl2_out.to_host_vec(&self.stream)?,
                weight_grad: self.l2_w_grad.to_host_vec(&self.stream)?,
            },
            DenseWeightGradTestData {
                input: self.ws.l2_acted.to_host_vec(&self.stream)?,
                output_grad: self.ws.dy_net_output.to_host_vec(&self.stream)?,
                weight_grad: self.l3_w_grad.to_host_vec(&self.stream)?,
            },
        ])
    }

    /// device buffer を host に download し `LayerStackWeights` を返す (save_quantised 前)。
    pub(crate) fn to_layerstack_weights(
        &self,
    ) -> Result<LayerStackWeights, Box<dyn std::error::Error>> {
        let ft_w = self.ft_w.to_host_vec(&self.stream)?;
        Ok(LayerStackWeights {
            ft_w: export_ft_weights(&self.feature_set, self.ws.ft_out, ft_w),
            ..self.to_layerstack_weights_without_ft()?
        })
    }

    /// [`Self::to_layerstack_weights`] with an empty `ft_w`.
    fn to_layerstack_weights_without_ft(
        &self,
    ) -> Result<LayerStackWeights, Box<dyn std::error::Error>> {
        // factorizer 有効時は psqt_w (train 形状) もpiece-input 仮想行を実行へ畳み込み base
        // 形状で返す (FT と同じ coalesce を「列 = num_buckets」で再利用)。量子化・
        // 飽和検査は畳み込み後の値に掛かる。
        let psqt_w = match self.psqt.as_ref() {
            Some(p) => {
                let w = p.w.to_host_vec(&self.stream)?;
                if self.feature_set.ft_factorize() {
                    Some(nnue_format::layerstack_weights::coalesce_ft_factorized(
                        &self.feature_set,
                        self.num_buckets,
                        &w,
                    ))
                } else {
                    Some(w)
                }
            }
            None => None,
        };
        let weights = LayerStackWeights {
            ft_qa: self.ft_qa,
            head: self.ws.head,
            // factorizer 有効時は ft_w を畳み込んで返すため export spec から
            // factorizer modifier を外す (consumer が train 次元を観測しない不変
            // 条件)。ただし **threat profile は保持する**: threat real 行は coalesce
            // 後も export 形状に残り、`save_quantised` が Threat block / hash /
            // arch_str token に反映する必要がある (factorizer だけ落として base 名に
            // 戻すと threat が silent に drop され次元不整合になる)。
            feature_set: self.feature_set.without_ft_factorize(),
            num_buckets: self.num_buckets,
            bucket_spec: match self.bucket_mode {
                BucketMode::Spec(s) => Some(s),
                _ => None,
            },
            ft_w: Vec::new(),
            ft_b: self.ft_b.to_host_vec(&self.stream)?,
            l1_w: self.l1_w.to_host_vec(&self.stream)?,
            l1_b: self.l1_b.to_host_vec(&self.stream)?,
            l1_shared_weight: self.l1_shared_weight.to_host_vec(&self.stream)?,
            l1_shared_bias: self.l1_shared_bias.to_host_vec(&self.stream)?,
            l2_w: match self.stack_shared_delta.as_ref() {
                Some(f) => f.l2.folded_w.to_host_vec(&self.stream)?,
                None => self.l2_w.to_host_vec(&self.stream)?,
            },
            l2_b: match self.stack_shared_delta.as_ref() {
                Some(f) => f.l2.folded_b.to_host_vec(&self.stream)?,
                None => self.l2_b.to_host_vec(&self.stream)?,
            },
            l3_w: match self.stack_shared_delta.as_ref() {
                Some(f) => f.l3.folded_w.to_host_vec(&self.stream)?,
                None => self.l3_w.to_host_vec(&self.stream)?,
            },
            l3_b: match self.stack_shared_delta.as_ref() {
                Some(f) => f.l3.folded_b.to_host_vec(&self.stream)?,
                None => self.l3_b.to_host_vec(&self.stream)?,
            },
            psqt_w,
        };
        Ok(weights)
    }

    /// Ranger の slow FT weight の現在の値を持つ buffer。
    fn ft_slow(&self) -> &DeviceBuffer<f32> {
        if self.ft_slow_in_master {
            &self.ft_w
        } else {
            &self.ft_w_slow
        }
    }

    /// raw checkpoint format の全 weight group を format の group 順 (= ft_w, ft_b,
    /// l1_w, l1_b, l1_shared_weight, l1_shared_bias, l2_w, l2_b, l3_w, l3_b, PSQT 有効時は末尾に psqt_w)
    /// で返す (save / load / roundtrip 比較で iterate する immutable view)。device から読むときは
    /// 先に `store_ft_idle_moments` で FT の moment を現在の step の値にする。`grad` は
    /// resume に不要なので含めない。
    ///
    /// `ft_w` は `m` / `v` が `--fp16-opt-state` で `f16` ([`MomentBuf`]) になり buffer
    /// 型が他 group と揃わないため [`RawCkptGroupBufs::FtMoment`]、他は全 buffer
    /// `f32` の [`RawCkptGroupBufs::Uniform`]。
    pub(crate) fn raw_ckpt_group_sources(&self) -> Vec<RawCkptGroupSource<'_>> {
        macro_rules! uniform {
            ($name:literal, $len:expr, $w:ident, $m:ident, $v:ident, $slow:ident) => {
                RawCkptGroupSource {
                    name: $name,
                    len: $len,
                    bufs: RawCkptGroupBufs::Uniform {
                        w: &self.$w,
                        m: &self.$m,
                        v: &self.$v,
                        slow: &self.$slow,
                    },
                }
            };
        }
        let ft_out = self.ws.ft_out;
        let l1_out = self.ws.l1_out;
        let l2_out = self.ws.l2_out;
        let l2_in = self.ws.l2_in();
        let ft_w_n = self.feature_set.train_ft_weight_len(ft_out);
        let ft_b_n = ft_out;
        let l1_w_n = self.num_buckets * l1_out * ft_out;
        let l1_b_n = self.num_buckets * l1_out;
        let l1_shared_weight_n = ft_out * l1_out;
        let l1_shared_bias_n = l1_out;
        let l2_w_n = self.num_buckets * l2_out * l2_in;
        let l2_b_n = self.num_buckets * l2_out;
        let l3_in = self.ws.l3_in();
        let l3_w_n = self.num_buckets * l3_in;
        let l3_b_n = self.num_buckets;
        let mut groups = vec![
            RawCkptGroupSource {
                name: "ft_w",
                len: ft_w_n,
                bufs: RawCkptGroupBufs::FtMoment {
                    w: &self.ft_w,
                    m: &self.ft_w_m,
                    v: &self.ft_w_v,
                    slow: self.ft_slow(),
                },
            },
            uniform!("ft_b", ft_b_n, ft_b, ft_b_m, ft_b_v, ft_b_slow),
            uniform!("l1_w", l1_w_n, l1_w, l1_w_m, l1_w_v, l1_w_slow),
            uniform!("l1_b", l1_b_n, l1_b, l1_b_m, l1_b_v, l1_b_slow),
            uniform!(
                "l1_shared_weight",
                l1_shared_weight_n,
                l1_shared_weight,
                l1_shared_weight_m,
                l1_shared_weight_v,
                l1_shared_weight_slow
            ),
            uniform!(
                "l1_shared_bias",
                l1_shared_bias_n,
                l1_shared_bias,
                l1_shared_bias_m,
                l1_shared_bias_v,
                l1_shared_bias_slow
            ),
            uniform!("l2_w", l2_w_n, l2_w, l2_w_m, l2_w_v, l2_w_slow),
            uniform!("l2_b", l2_b_n, l2_b, l2_b_m, l2_b_v, l2_b_slow),
            uniform!("l3_w", l3_w_n, l3_w, l3_w_m, l3_w_v, l3_w_slow),
            uniform!("l3_b", l3_b_n, l3_b, l3_b_m, l3_b_v, l3_b_slow),
        ];
        if let Some(f) = self.stack_shared_delta.as_ref() {
            macro_rules! shared {
                ($name:literal, $len:expr, $layer:ident, $w:ident, $m:ident, $v:ident, $slow:ident) => {
                    RawCkptGroupSource {
                        name: $name,
                        len: $len,
                        bufs: RawCkptGroupBufs::Uniform {
                            w: &f.$layer.$w,
                            m: &f.$layer.$m,
                            v: &f.$layer.$v,
                            slow: &f.$layer.$slow,
                        },
                    }
                };
            }
            groups.extend([
                shared!("l2_shared_weight", l2_out * l2_in, l2, w, w_m, w_v, w_slow),
                shared!("l2_shared_bias", l2_out, l2, b, b_m, b_v, b_slow),
                shared!("l3_shared_weight", l3_in, l3, w, w_m, w_v, w_slow),
                shared!("l3_shared_bias", 1, l3, b, b_m, b_v, b_slow),
            ]);
        }
        if let Some(psqt) = self.psqt.as_ref() {
            groups.push(RawCkptGroupSource {
                name: "psqt_w",
                len: self.feature_set.train_ft_in() * self.num_buckets,
                bufs: RawCkptGroupBufs::Uniform {
                    w: &psqt.w,
                    m: &psqt.w_m,
                    v: &psqt.w_v,
                    slow: &psqt.w_slow,
                },
            });
        }
        groups
    }

    /// 直近 forward の sorted-order per-bucket L1 出力 (`padded × l1_out`) と、対応する sorted
    /// bucket index (padding 行は `-1`) を host へ download する。TF32 経路は有効 bucket segment
    /// だけを cuBLAS で上書きするため、padding 行の 0 初期化が無いと prior step の残差が残る。
    /// その 0 初期化を直接固定する test に使う。
    #[cfg(all(test, feature = "oxide-parity"))]
    pub(crate) fn l1_bucket_sorted_and_index_to_host_for_test(
        &self,
    ) -> Result<(Vec<f32>, Vec<i32>), Box<dyn std::error::Error>> {
        Ok((
            self.ws.l1_bucket_sorted.to_host_vec(&self.stream)?,
            self.ws.bucket_idx_sorted_dev.to_host_vec(&self.stream)?,
        ))
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn ft_state_mapped(&self) -> bool {
        self.ft_w_m.is_mapped() && self.ft_w_v.is_mapped() && self.ft_w_slow.is_mapped()
    }

    #[cfg(all(test, any(feature = "oxide-parity", feature = "native")))]
    pub(crate) fn raw_checkpoint_state_to_host(
        &self,
    ) -> Result<LayerStackRawCheckpointState, Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        self.store_ft_idle_moments()?;
        let groups = self
            .raw_ckpt_group_sources()
            .iter()
            .map(|source| Ok((source.name, source.to_host(&self.stream)?)))
            .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
        Ok((self.step_count, groups))
    }

    fn checkpoint_topology(&self) -> Vec<u64> {
        let (ft, l1, l2, buckets) = (
            self.ws.ft_out,
            self.ws.l1_out,
            self.ws.l2_out,
            self.num_buckets,
        );
        let mut topology = if self.psqt.is_some() {
            layerstack_topology_with_psqt(ft, l1, l2, buckets).to_vec()
        } else {
            layerstack_topology(ft, l1, l2, buckets).to_vec()
        };
        if self.ws.head == LayerStackHead::DenseConcat {
            if self.psqt.is_none() {
                topology.push(0);
            }
            topology.push(nnue_train::raw_checkpoint::DENSE_CONCAT_TOPOLOGY_TAG);
        }
        topology
    }

    /// `--resume` 用 **raw f32 checkpoint** を atomic に書き出す。
    ///
    /// 量子化 `.bin` ([`GpuTrainer::save_checkpoint`]/`to_layerstack_weights` → `save_quantised`)
    /// は推論用 final artifact として別 method で保存される。本 method はそれとは別の
    /// `*.ckpt` file に、全 weight group の **raw f32** `{w, m, v, slow}`
    /// (1st/2nd moment + lookahead slow weight、`grad` は resume に不要なので含めない) +
    /// `step_count` (optimizer step counter) + 完了 `superbatch` 番号を書き出す。
    ///
    /// file layout と atomic 書き出しは [`save_raw_checkpoint_file`] が担い、本 method
    /// は arch identity と group 列 ([`Self::raw_ckpt_group_sources`]、PSQT 無し 10 /
    /// 有り 11 group) を組んで渡すだけ。
    pub(crate) fn save_raw_checkpoint(
        &self,
        path: &Path,
        superbatch: usize,
        producer: &CheckpointProducer,
        lr_horizon: Option<usize>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.with_raw_checkpoint_header(superbatch, producer, lr_horizon, |arch, meta| {
            save_raw_checkpoint_file(
                path,
                &self.stream,
                arch,
                meta,
                &self.raw_ckpt_group_sources(),
            )
        })
    }

    /// Copies the state that [`Self::weights_for_export`] and [`Self::save_raw_checkpoint`] read.
    fn snapshot_checkpoint_files(
        &self,
        superbatch: usize,
        producer: &CheckpointProducer,
        lr_horizon: Option<usize>,
    ) -> Result<CheckpointSnapshot, Box<dyn std::error::Error>> {
        let raw =
            self.with_raw_checkpoint_header(superbatch, producer, lr_horizon, |arch, meta| {
                RawCkptSnapshot::new(&self.stream, arch, meta, &self.raw_ckpt_group_sources())
            })?;
        Ok(CheckpointSnapshot {
            raw,
            train_feature_set: self.feature_set,
            weights_without_ft: self.to_layerstack_weights_without_ft()?,
            bounds: self.export_bounds(),
        })
    }

    fn with_raw_checkpoint_header<T>(
        &self,
        superbatch: usize,
        producer: &CheckpointProducer,
        lr_horizon: Option<usize>,
        save: impl FnOnce(&RawCkptArch, &RawCkptMeta) -> Result<T, Box<dyn std::error::Error>>,
    ) -> Result<T, Box<dyn std::error::Error>> {
        // forward-only trainer の optimizer state は 0-byte のため、resume 可能な
        // checkpoint を構成できない (D2H が group 長と食い違う)。
        if self.forward_only {
            return Err(
                "save_raw_checkpoint is not available on a forward-only trainer (it has no \
                 optimizer state to save)"
                    .into(),
            );
        }
        #[cfg(feature = "native")]
        self.check_ft_window_closed()?;
        #[cfg(feature = "native")]
        self.store_ft_idle_moments()?;
        let ft_out = self.ws.ft_out;
        // PSQT 有り ckpt は `[..., num_buckets, num_buckets]` (5 dims) で PSQT 無し
        // (4 dims) と弁別する。PSQT 無し ckpt を PSQT 有り設定で `--resume` すると
        // `topo_count` 不一致で reject される (PSQT bootstrap path は `--init-from`)。
        let topology = self.checkpoint_topology();
        save(
            &RawCkptArch {
                ft_qa: self.ft_qa,
                feature_set: self.feature_set,
                arch_kind: ArchKind::LayerStack,
                bucket_mode: Some(&self.bucket_mode.identity()),
                ft_out: ft_out as u64,
                topology: &topology,
            },
            &RawCkptMeta {
                optimizer: self.optimizer,
                qat_dense: self.qat_mode == crate::qat::QatMode::Dense,
                run_id: producer.run_id,
                net_id: producer.net_id,
                recipe_fingerprint: producer.recipe_fingerprint,
                superbatch,
                step_count: self.step_count,
                lr_horizon,
                qat_warmup_steps: self.qat_warmup_steps,
                lr_total_steps: self.lr_total_steps,
                adam_bias_correction: self.adam_bias_correction,
                fv_scale: None,
                king_virtual_lr_mult: self.optim_groups.king_virtual_lr_mult,
            },
        )
    }

    /// raw checkpoint を読み戻す (`--resume` 用)。返り値は `(完了 superbatch 番号,
    /// producer run id, LR-schedule horizon)` — superbatch は caller が通常その +1
    /// から resume する。producer run id は version 3+ の checkpoint なら `Some`
    /// (resume run の `lineage.parent_id` に使う)、version 1/2 や run id 未記録なら
    /// `None`。LR-schedule horizon は version 5+ かつ horizon を持つ schedule で
    /// 保存されていれば `Some` (caller が `--superbatches` より優先して curve に使う)。
    ///
    /// magic 不一致、未対応 version、arch kind / bucket mode / topology が LayerStack と
    /// 不一致、group 数
    /// や各 group の len が LayerStack arch と不一致、または `u64 → usize` overflow
    /// (32-bit / 破損 file) は `InvalidData` で reject。
    ///
    /// header / group 本体の読み出しと照合は [`load_raw_checkpoint_file`] が担当する
    /// (version 互換規則は [`read_raw_ckpt_header`] を参照)。本 method は読み込んだ
    /// raw f32 を host → device upload し、`self.step_count` を復元する。`grad`
    /// buffer は触らない (step ごとに memset される)。
    pub(crate) fn load_raw_checkpoint(
        &mut self,
        path: &Path,
        transfer_radam_momentum: bool,
    ) -> Result<RawCkptResumeState, Box<dyn std::error::Error>> {
        let ft_out = self.ws.ft_out;
        let topology = self.checkpoint_topology();
        let expected_groups: Vec<(&'static str, usize)> = self
            .raw_ckpt_group_sources()
            .iter()
            .map(|g| (g.name, g.len))
            .collect();
        let (mut header, mut loaded) = load_raw_checkpoint_file(
            path,
            &RawCkptArch {
                ft_qa: self.ft_qa,
                feature_set: self.feature_set,
                arch_kind: ArchKind::LayerStack,
                bucket_mode: Some(&self.bucket_mode.identity()),
                ft_out: ft_out as u64,
                topology: &topology,
            },
            &expected_groups,
        )?;

        let requested_king_lr = self.optim_groups.king_virtual_lr_mult;
        if !self.forward_only && header.king_virtual_lr_mult != requested_king_lr {
            return Err(format!(
                "king virtual learning-rate multiplier differs from the checkpoint (requested {requested_king_lr}, saved {})",
                header.king_virtual_lr_mult
            ).into());
        }
        if !transfer_radam_momentum && !self.forward_only {
            header.validate_adam_bias_correction(self.adam_bias_correction)?;
        }

        let forward_only = self.forward_only;
        if !forward_only {
            header.prepare_optimizer_state(
                path,
                &mut loaded,
                self.optimizer,
                transfer_radam_momentum,
            )?;
        }

        self.qat_mode = if header.qat_dense {
            crate::qat::QatMode::Dense
        } else {
            crate::qat::QatMode::Off
        };

        // host → device upload (`loaded` の順序は `raw_ckpt_group_sources` = format の
        // group 順)。ft_w の m / v は当該 run の精度 (`fp16_opt_state`) へ量子化して
        // 載せ直す (checkpoint は真値 f32、mode 非依存)。forward-only trainer は
        // optimizer state (`m` / `v` / `slow`) を持たないため weight のみ載せ、
        // state は 0-byte のまま維持する (file 側は全 group を読了・検証済み)。
        let (ftw_w, ftw_m, ftw_v, ftw_slow) = &loaded[0];
        upload_into(&self.stream, &mut self.ft_w, ftw_w)?;
        self.ft_slow_in_master = false;
        #[cfg(feature = "native")]
        {
            self.ft_norm_sums_current = false;
        }
        if !forward_only {
            self.ft_w_m.copy_from_host_f32(
                &self.stream,
                ftw_m,
                self.fp16_opt_state,
                FT_OPT_M_SCALE,
            )?;
            self.ft_w_v.copy_from_host_f32(
                &self.stream,
                ftw_v,
                self.fp16_opt_state,
                FT_OPT_V_SCALE,
            )?;
            upload_into(&self.stream, &mut self.ft_w_slow, ftw_slow)?;
        }

        macro_rules! up {
            ($idx:expr, $w:ident, $m:ident, $v:ident, $slow:ident) => {{
                let (w, m, v, s) = &loaded[$idx];
                upload_into(&self.stream, &mut self.$w, w)?;
                if !forward_only {
                    upload_into(&self.stream, &mut self.$m, m)?;
                    upload_into(&self.stream, &mut self.$v, v)?;
                    upload_into(&self.stream, &mut self.$slow, s)?;
                }
            }};
        }
        up!(1, ft_b, ft_b_m, ft_b_v, ft_b_slow);
        up!(2, l1_w, l1_w_m, l1_w_v, l1_w_slow);
        up!(3, l1_b, l1_b_m, l1_b_v, l1_b_slow);
        up!(
            4,
            l1_shared_weight,
            l1_shared_weight_m,
            l1_shared_weight_v,
            l1_shared_weight_slow
        );
        up!(
            5,
            l1_shared_bias,
            l1_shared_bias_m,
            l1_shared_bias_v,
            l1_shared_bias_slow
        );
        up!(6, l2_w, l2_w_m, l2_w_v, l2_w_slow);
        up!(7, l2_b, l2_b_m, l2_b_v, l2_b_slow);
        up!(8, l3_w, l3_w_m, l3_w_v, l3_w_slow);
        up!(9, l3_b, l3_b_m, l3_b_v, l3_b_slow);

        let psqt_idx = if let Some(f) = self.stack_shared_delta.as_mut() {
            macro_rules! up_shared {
                ($idx:expr, $layer:ident, $w:ident, $m:ident, $v:ident, $slow:ident) => {{
                    let (w, m, v, s) = &loaded[$idx];
                    upload_into(&self.stream, &mut f.$layer.$w, w)?;
                    if !forward_only {
                        upload_into(&self.stream, &mut f.$layer.$m, m)?;
                        upload_into(&self.stream, &mut f.$layer.$v, v)?;
                        upload_into(&self.stream, &mut f.$layer.$slow, s)?;
                    }
                }};
            }
            up_shared!(10, l2, w, w_m, w_v, w_slow);
            up_shared!(11, l2, b, b_m, b_v, b_slow);
            up_shared!(12, l3, w, w_m, w_v, w_slow);
            up_shared!(13, l3, b, b_m, b_v, b_slow);
            14
        } else {
            10
        };
        // PSQT (任意): 末尾 group (save 側と対称)。
        if let Some(psqt) = self.psqt.as_mut() {
            let (w_host, m_host, v_host, slow_host) = &loaded[psqt_idx];
            upload_into(&self.stream, &mut psqt.w, w_host)?;
            if !forward_only {
                upload_into(&self.stream, &mut psqt.w_m, m_host)?;
                upload_into(&self.stream, &mut psqt.w_v, v_host)?;
                upload_into(&self.stream, &mut psqt.w_slow, slow_host)?;
            }
        }

        self.step_count = header.step_count;
        #[cfg(feature = "native")]
        self.mark_ft_moment_rows(true)?;
        self.qat_warmup_steps = header.qat_warmup_steps;
        self.lr_total_steps = header.lr_total_steps;
        self.sync_stack_forward_weights()?;
        Ok((header.superbatch, header.producer(), header.lr_horizon))
    }

    /// 全 weight buffer を host に読み出して NaN/Inf がないことを assert する smoke 用 helper。
    pub(crate) fn assert_all_weights_finite(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mut groups: Vec<(&DeviceBuffer<f32>, &str)> = vec![
            (&self.ft_w, "ft_w"),
            (&self.ft_b, "ft_b"),
            (&self.l1_w, "l1_w"),
            (&self.l1_b, "l1_b"),
            (&self.l1_shared_weight, "l1_shared_weight"),
            (&self.l1_shared_bias, "l1_shared_bias"),
            (&self.l2_w, "l2_w"),
            (&self.l2_b, "l2_b"),
            (&self.l3_w, "l3_w"),
            (&self.l3_b, "l3_b"),
        ];
        if let Some(f) = self.stack_shared_delta.as_ref() {
            groups.extend([
                (&f.l2.w, "l2_shared_weight"),
                (&f.l2.b, "l2_shared_bias"),
                (&f.l3.w, "l3_shared_weight"),
                (&f.l3.b, "l3_shared_bias"),
            ]);
        }
        for (buf, name) in groups {
            let v = buf.to_host_vec(&self.stream)?;
            for (i, &x) in v.iter().enumerate() {
                if !x.is_finite() {
                    return Err(format!(
                        "{name}[{i}] = {x} is not finite (NaN or Inf)、smoke fail"
                    )
                    .into());
                }
            }
        }
        if let Some(psqt) = self.psqt.as_ref() {
            let v = psqt.w.to_host_vec(&self.stream)?;
            for (i, &x) in v.iter().enumerate() {
                if !x.is_finite() {
                    return Err(format!(
                        "psqt_w[{i}] = {x} is not finite (NaN or Inf)、smoke fail"
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    /// forward が読む FT weight buffer (`ft_w_h` mirror / factorizer の comb) を
    /// 現在の `ft_w` (FP32 master) から再生成する。
    ///
    /// 構築時 (`GpuTrainer::new` 末尾) の初期同期と、master を後から上書きする
    /// 経路 (`--init-from` / `--resume` の load 後) の再同期が役目。学習中は
    /// factorizer 無効 +
    /// `--ft-fp16` の mirror を optimizer (`radam_step_fp16_mirror` /
    /// `ranger_lookahead_lerp_fp16_mirror`) が `ft_w` 更新と同時に書き、
    /// factorizer 有効時の comb は毎 step 末の
    /// [`launch_ft_fold`](Self::launch_ft_fold) が維持する。どちらにも該当しない
    /// 構成 (FP32 + factorizer 無効) は forward が master を直接読むため no-op。
    fn packed_rows(&self) -> bool {
        self.feature_set.packed_rows(self.ws.ft_out)
    }

    /// Flag of `batch_order` telling the packed FT forward that the counts carry piece limits.
    fn ft_piece_limits(&self, batch: usize) -> u64 {
        debug_assert!((batch as u64) < PARTIAL_FT_PIECE_LIMITS);
        if self.ws.compact_inputs.is_some() {
            PARTIAL_FT_PIECE_LIMITS
        } else {
            0
        }
    }

    fn launch_partial_ft_forward(&self, batch: usize) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        let forward = self.ft_w_fold32.as_ref().unwrap_or(&self.ft_w);
        #[cfg(feature = "native")]
        self.build_ft_forward_order(batch)?;
        #[cfg(feature = "native")]
        if self.fused_ft_post() {
            // The post step needs the bucket sort, which runs after this call.
            return Ok(());
        }
        let width = self.feature_set.threat_width(rows);
        let piece_limits = self.ft_piece_limits(batch);
        for perspective in 0..2 {
            let indices = if perspective == 0 {
                &self.ws.stm_idx_dev
            } else {
                &self.ws.nstm_idx_dev
            };
            #[cfg(feature = "native")]
            let (order, order_base) = (&self.ws.ft_order, (perspective * batch) as u32);
            #[cfg(not(feature = "native"))]
            let (order, order_base) = (indices, u32::MAX);
            let batch_order = batch as u64 | ((order_base as u64) << 32) | piece_limits;

            // SAFETY: weights use the packed FT layout; order maps each position
            // exactly once and the output buffer covers all batch columns.
            if self.ft_fp16_out {
                let output = if perspective == 0 {
                    self.ws.ft_stm_out_h.as_ref()
                } else {
                    self.ws.ft_nstm_out_h.as_ref()
                }
                .expect("FP16 output allocated");
                #[cfg(feature = "native")]
                if self.u8_activation() {
                    let weights = self.partial_ft_w_h.as_ref().expect("FT weight levels");
                    let bias = self.ft_b_qat.as_ref().expect("quantized FT bias");
                    // SAFETY: as below, and byte activations fill half of the FP16 output.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_forward_column_tile_i8_u8, stream: self.stream, module: self.module,
                            config: ft_column_config(batch, ft_column_tiles(rows, 8)),
                            args: [slice(weights), slice(indices), slice(self.ws.nnz_dev), slice(output),
                                   slice(self.partial_ft_shape), batch_order, slice(order), slice(bias)]
                        }
                    }?;
                    continue;
                }
                #[cfg(feature = "native")]
                if let Some(half) = &self.partial_ft_w_h {
                    // SAFETY: the layout is selected from the packed widths and order covers this batch.
                    unsafe {
                        PartialFp16Forward {
                            stream: &self.stream,
                            module: &self.module,
                            weights: half,
                            indices,
                            counts: &self.ws.nnz_dev,
                            output,
                            shape: &self.partial_ft_shape,
                            order,
                            batch_order,
                            rows,
                        }
                        .launch(self.partial_forward, width)?;
                    }
                    continue;
                }
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_forward_fp16_out, stream: self.stream, module: self.module, config: cfg_partial_ft_narrow(batch, rows, width),
                        args: [slice(forward), slice(indices), slice(self.ws.nnz_dev), slice(output),
                               slice(self.partial_ft_shape), batch_order, slice(order)]
                    }
                }?;
            } else {
                let output = if perspective == 0 {
                    &self.ws.ft_stm_out
                } else {
                    &self.ws.ft_nstm_out
                };
                #[cfg(feature = "native")]
                if let Some(half) = &self.partial_ft_w_h {
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_forward_fp16_weights, stream: self.stream, module: self.module, config: cfg_partial_ft_narrow(batch, rows, width),
                            args: [slice(half), slice(indices), slice(self.ws.nnz_dev), slice(output),
                                   slice(self.partial_ft_shape), batch_order, slice(order)]
                        }
                    }?;
                    continue;
                }
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_forward, stream: self.stream, module: self.module, config: cfg_partial_ft_narrow(batch, rows, width),
                        args: [slice(forward), slice(indices), slice(self.ws.nnz_dev), slice(output),
                               slice(self.partial_ft_shape), batch_order, slice(order)]
                    }
                }?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    fn threat_square_base(&self) -> usize {
        let ft_out = self.ws.ft_out;
        self.king_region_base()
            - self.feature_set.threat_square_factor_rows() * self.feature_set.threat_width(ft_out)
    }

    #[cfg(feature = "native")]
    fn king_region_base(&self) -> usize {
        let ft_out = self.ws.ft_out;
        self.feature_set.train_ft_weight_len(ft_out)
            - self.feature_set.king_region_factor_rows() * ft_out
    }

    fn launch_partial_ft_fold(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.launch_partial_ft_base_fold()?;
        #[cfg(feature = "native")]
        if let Some(regions) = &self.king_regions {
            let config = cfg_partial_ft_1d(self.ft_threat_start());
            let base = self.king_region_base() as u64;
            let real_end = self.feature_set.ft_weight_len(self.ws.ft_out) as u64;
            let qat = self.ft_weight_qat_mode();
            macro_rules! fold_regions {
                ($comb:expr, $half:expr) => {{
                    // SAFETY: the table covers the real piece block, and its non-sentinel
                    // entries index full-width rows within the appended region block.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_fold_king_regions, stream: self.stream, module: self.module,
                            config: config,
                            args: [slice(self.ft_w), slice($comb), slice(regions.partners),
                                   real_end, base, self.ws.ft_out as u32,
                                   self.feature_set.piece_inputs() as u32, qat, $half]
                        }
                    }?;
                }};
            }
            if let Some(comb) = &self.partial_ft_w_h {
                fold_regions!(comb, 1_u32);
            } else if let Some(comb) = &self.ft_w_fold32 {
                fold_regions!(comb, 0_u32);
            }
        }
        self.launch_psqt_fold()
    }

    fn launch_partial_ft_base_fold(&self) -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        if let Some(squares) = &self.threat_squares {
            return self.launch_partial_ft_fold_squares(squares);
        }
        #[cfg(feature = "native")]
        if let Some(comb) = &self.partial_ft_w_h {
            // SAFETY: one block writes each real row; virtual partners are in the master.
            return unsafe {
                cuda_launch! {
                    kernel: partial_ft_fold_to_fp16, stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (self.ws.ft_in as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [slice(self.ft_w), slice(self.threat_pair_starts),
                           slice(self.partial_ft_shape), slice(comb), self.ft_weight_qat_mode()]
                }
            }
            .map_err(Into::into);
        }
        if let Some(comb) = self.ft_w_fold32.as_ref() {
            // SAFETY: the cache has the real packed length; virtual partners lie in the master.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_fold, stream: self.stream, module: self.module,
                    config: cfg_partial_ft_1d(comb.len()),
                    args: [slice(self.ft_w), slice(self.threat_pair_starts),
                           slice(self.partial_ft_shape), slice(comb), self.ft_weight_qat_mode()]
                }
            }?;
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    fn launch_partial_ft_fold_squares(
        &self,
        squares: &FtFactorTables,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let square_base = self.threat_square_base() as u64;
        if let Some(comb) = &self.partial_ft_w_h {
            // SAFETY: one block writes each real row; virtual partners are in the master and the
            // partner table has three entries per Threat row.
            return unsafe {
                cuda_launch! {
                    kernel: partial_ft_fold_squares_to_fp16, stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (self.ws.ft_in as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [slice(self.ft_w), slice(self.threat_pair_starts),
                           slice(self.partial_ft_shape), slice(comb), slice(squares.partners),
                           square_base, self.ft_weight_qat_mode()]
                }
            }
            .map_err(Into::into);
        }
        if let Some(comb) = self.ft_w_fold32.as_ref() {
            // SAFETY: the cache has the real packed length; virtual partners lie in the master.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_fold_squares, stream: self.stream, module: self.module,
                    config: cfg_partial_ft_1d(comb.len()),
                    args: [slice(self.ft_w), slice(self.threat_pair_starts),
                           slice(self.partial_ft_shape), slice(comb), slice(squares.partners),
                           square_base, self.ft_weight_qat_mode()]
                }
            }?;
        }
        Ok(())
    }

    #[cfg(feature = "native")]
    fn launch_partial_ft_reduce_squares(
        &self,
        squares: &FtFactorTables,
        active_rows_only: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let square_base = self.threat_square_base() as u64;
        let n = self.feature_set.threat_square_factor_rows()
            * self.feature_set.threat_width(self.ws.ft_out);
        if active_rows_only {
            if let Some(scheduled) = &squares.scheduled {
                let pair_cells = self.feature_set.threat_factorize_pair_count()
                    * self.feature_set.threat_width(self.ws.ft_out);
                let (first, n) = (square_base - pair_cells as u64, n + pair_cells);
                // SAFETY: tasks permute the factor groups, so threads write disjoint cells. Both
                // row strides are multiples of four, so are the row starts, and vectors stay in
                // one row. The pair rows directly precede the square rows.
                unsafe {
                    cuda_launch! {
                        kernel: partial_ft_reduce_squares_scheduled, stream: self.stream, module: self.module,
                        config: cfg_partial_ft_1d(n / 4),
                        args: [slice_mut(self.ft_w_grad), slice(self.partial_ft_shape),
                               slice(scheduled.tasks), slice(scheduled.members), first, n as u64,
                               slice(self.ws.ft_active_rows)]
                    }
                }?;
                return Ok(());
            }
            // SAFETY: threads write disjoint square-factor cells and read only real Threat cells;
            // the mask covers all real features.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares_active, stream: self.stream, module: self.module,
                    config: cfg_partial_ft_1d(n),
                    args: [slice_mut(self.ft_w_grad), slice(self.partial_ft_shape),
                           slice(squares.offsets), slice(squares.members), square_base, n as u64,
                           slice(self.ws.ft_active_rows)]
                }
            }?;
        } else {
            // SAFETY: as above, without the activity mask.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_reduce_squares, stream: self.stream, module: self.module,
                    config: cfg_partial_ft_1d(n),
                    args: [slice_mut(self.ft_w_grad), slice(self.partial_ft_shape),
                           slice(squares.offsets), slice(squares.members), square_base, n as u64]
                }
            }?;
        }
        Ok(())
    }

    fn launch_partial_ft_norms(
        &self,
        norms: &DeviceBuffer<f32>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = self.ws.ft_out;
        // SAFETY: 256 disjoint partial sums per column cover all packed real and virtual rows.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_norm, stream: self.stream, module: self.module,
                config: cfg_partial_ft_1d(rows * 256),
                args: [slice(self.ft_w), slice(self.partial_ft_shape), slice(self.partial_norm_sums)]
            }
        }?;
        // SAFETY: the reduction reads all partitions and writes one norm per FT column.
        unsafe {
            cuda_launch! {
                kernel: partial_ft_norm_finalize, stream: self.stream, module: self.module,
                config: cfg_1d(rows),
                args: [slice(self.partial_norm_sums), slice(norms), rows as u32]
            }
        }?;
        Ok(())
    }

    fn launch_partial_ft_gather(
        &self,
        perspective: usize,
        scale: f32,
        active_rows_only: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(not(feature = "native"))]
        let _ = active_rows_only;
        let spec = self.feature_set;
        let rows = self.ws.ft_out;
        let config = cfg_partial_ft_1d(spec.ft_weight_len(rows));
        if self.ft_fp16_out {
            let gradient = if perspective == 0 {
                self.ws.dft_stm_out_h.as_ref()
            } else {
                self.ws.dft_nstm_out_h.as_ref()
            }
            .expect("FP16 gradients allocated");
            #[cfg(feature = "native")]
            if rows.is_multiple_of(4) && spec.threat_width(rows).is_multiple_of(4) {
                let base = spec.piece_rows();
                let threats = spec.threat_dims();
                let width = spec.threat_width(rows);
                if active_rows_only && self.partial_gather == PartialGather::Tile {
                    // Separate the widths so the grid needs no empty Threat column tiles.
                    for (first, count, packed_width) in [(0, base, rows), (base, threats, width)] {
                        if count == 0 {
                            continue;
                        }
                        // SAFETY: each launch owns its section of the packed real block.
                        // Both half-boundaries are even and the mask covers both sections.
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_gather_fp16_pairs_active_tile, stream: self.stream, module: self.module,
                                config: partial_ft_gather_tile_config(count, packed_width, self.gather_block),
                                args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets),
                                       slice(self.ft_w_grad), slice(self.ws.ft_active_rows), first as u32,
                                       count as u32, rows as u32, packed_width as u32, perspective as u32, scale]
                            }
                        }?;
                    }
                    return Ok(());
                }
                let config = partial_ft_gather_row_config(base, threats, rows, width)?;
                // SAFETY: both half-boundaries are even, so each aligned pair stays in
                // one half of a row. The grid and active mask cover the packed real block.
                return unsafe {
                    if active_rows_only {
                        cuda_launch! {
                            kernel: partial_ft_gather_fp16_pairs_active_row, stream: self.stream, module: self.module,
                            config: config,
                            args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets),
                                   slice(self.ft_w_grad), slice(self.partial_ft_shape), perspective as u32, scale,
                                   slice(self.ws.ft_active_rows)]
                        }
                    } else {
                        cuda_launch! {
                            kernel: partial_ft_gather_fp16_pairs, stream: self.stream, module: self.module,
                            config: config,
                            args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets),
                                   slice(self.ft_w_grad), slice(self.partial_ft_shape), perspective as u32, scale]
                        }
                    }
                }
                .map_err(Into::into);
            }
            // SAFETY: inverse-index offsets address valid batch rows; one thread owns each compact parameter.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_gather_fp16, stream: self.stream, module: self.module, config: config,
                    args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets), slice(self.ft_w_grad),
                           slice(self.partial_ft_shape), perspective as u32, scale]
                }
            }?;
        } else {
            let gradient = if perspective == 0 {
                &self.ws.dft_stm_out
            } else {
                &self.ws.dft_nstm_out
            };
            #[cfg(feature = "native")]
            if active_rows_only {
                // SAFETY: the mask covers every real feature addressed by the inverse index.
                return unsafe {
                    cuda_launch! {
                        kernel: partial_ft_gather_active, stream: self.stream, module: self.module, config: config,
                        args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets),
                               slice(self.ft_w_grad), slice(self.partial_ft_shape), perspective as u32, 1.0_f32,
                               slice(self.ws.ft_active_rows)]
                    }
                }
                .map_err(Into::into);
            }
            // SAFETY: same bounds and ownership as the FP16-gradient variant.
            unsafe {
                cuda_launch! {
                    kernel: partial_ft_gather, stream: self.stream, module: self.module, config: config,
                    args: [slice(gradient), slice(self.ws.feat_positions), slice(self.ws.feat_offsets), slice(self.ft_w_grad),
                           slice(self.partial_ft_shape), perspective as u32, 1.0_f32]
                }
            }?;
        }
        Ok(())
    }

    fn ft_clamp_due(&self) -> bool {
        self.ft_weight_clamp_i8_interval
            .is_some_and(|interval| interval != 0 && self.step_count.is_multiple_of(interval))
    }

    fn clamp_ft_weights_i8(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(not(feature = "native"))]
        return Err("FT weight clamping requires the native CUDA backend".into());

        #[cfg(feature = "native")]
        {
            let ft_out = self.ws.ft_out;
            let piece_rows = self.feature_set.piece_rows();
            let piece_elements = piece_rows * ft_out;
            let real_end = self.feature_set.ft_weight_len(ft_out);
            // Slow weights that share the master's buffer are clamped with it.
            let clamp_slow =
                self.optimizer.uses_lookahead() && !self.forward_only && !self.ft_slow_in_master;
            let bound = self.ft_qa.i8_bound();
            if self.ft_weight_clamp_i8 {
                let (_, piece_inputs, fold_mode) = if self.feature_set.ft_factorize() {
                    ft_factorize_host::fold_kernel_args(&self.feature_set)
                } else {
                    (0, 0, 0)
                };
                let (region_partners, region_base) = self
                    .king_regions
                    .as_ref()
                    .map_or((&self.threat_pair_starts, 0), |regions| {
                        (&regions.partners, self.king_region_base() as u64)
                    });
                memset_zero(&self.stream, &self.ft_weight_clamp_counts)?;
                // SAFETY: piece rows are contiguous and precede the virtual block in both
                // buffers. Only Ranger training has its slow buffer read and written.
                unsafe {
                    cuda_launch! {
                        kernel: clamp_piece_ft_weights,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_partial_ft_1d(piece_elements),
                        args: [slice_mut(self.ft_w), slice_mut(self.ft_w_slow),
                               slice_mut(self.ft_weight_clamp_counts),
                               piece_elements as u64, real_end as u64, ft_out as u32,
                               piece_inputs, fold_mode, u32::from(clamp_slow), bound,
                               slice(region_partners), region_base]
                    }
                }?;
                self.read_ft_clamp_counts("piece FT", piece_elements)?;
            }
            if self.threat_weight_clamp_i8 {
                let width = self.feature_set.threat_width(ft_out);
                let threat_elements = real_end - piece_elements;
                let pair_rows = self.threat_pair_starts.len() - 1;
                let virtual_base = self.threat_square_base() - pair_rows * width;
                memset_zero(&self.stream, &self.ft_weight_clamp_counts)?;
                if let Some(squares) = &self.threat_squares {
                    let square_base = self.threat_square_base() as u64;
                    // SAFETY: only the real Threat block is writable; the pair and square tables
                    // index the virtual Threat rows after it. The slow buffer shares the layout.
                    unsafe {
                        cuda_launch! {
                            kernel: clamp_threat_ft_weights_squares,
                            stream: self.stream,
                            module: self.module,
                            config: cfg_partial_ft_1d(threat_elements),
                            args: [slice_mut(self.ft_w), slice_mut(self.ft_w_slow),
                                   slice_mut(self.ft_weight_clamp_counts),
                                   slice(self.threat_pair_starts), slice(squares.partners),
                                   piece_elements as u64, real_end as u64, virtual_base as u64,
                                   square_base, width as u32, u32::from(clamp_slow), bound]
                        }
                    }?;
                    self.read_ft_clamp_counts("Threat FT", threat_elements)?;
                    return self.sync_ft_forward_weight_copy();
                }
                // SAFETY: only the real Threat block is writable. The pair table indexes
                // the trailing virtual Threat rows. The slow buffer has the same layout
                // when Ranger training enables its access.
                unsafe {
                    cuda_launch! {
                        kernel: clamp_threat_ft_weights,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_partial_ft_1d(threat_elements),
                        args: [slice_mut(self.ft_w), slice_mut(self.ft_w_slow),
                               slice_mut(self.ft_weight_clamp_counts), slice(self.threat_pair_starts),
                               piece_elements as u64, real_end as u64, virtual_base as u64,
                               width as u32, u32::from(clamp_slow), bound]
                    }
                }?;
                self.read_ft_clamp_counts("Threat FT", threat_elements)?;
            }
            self.sync_ft_forward_weight_copy()
        }
    }

    #[cfg(feature = "native")]
    fn read_ft_clamp_counts(
        &mut self,
        name: &str,
        elements: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let counts = self.ft_weight_clamp_counts.to_host_vec(&self.stream)?;
        if counts[1] != 0 {
            return Err(format!(
                "{name} clamp encountered non-finite weights at {} elements",
                counts[1]
            )
            .into());
        }
        if counts[0] != 0 {
            self.ft_norm_sums_current = false;
        }
        let fraction = counts[0] as f64 / elements as f64;
        println!(
            "[train] {name} clamp step={} moved={}/{} ({:.6}%)",
            self.step_count,
            counts[0],
            elements,
            100.0 * fraction,
        );
        Ok(())
    }

    pub(crate) fn configure_king_aux(
        &mut self,
        weight: f32,
        stats: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.king_aux_weight = weight;
        #[cfg(feature = "native")]
        {
            if weight > 0.0 {
                self.king_aux_errors = Some(DeviceBuffer::zeroed(&self.stream, 4)?);
            }
            if stats {
                self.king_aux_sample =
                    Some(DeviceBuffer::zeroed(&self.stream, self.ws.len_batch * 12)?);
            }
        }
        #[cfg(not(feature = "native"))]
        let _ = stats;
        Ok(())
    }

    fn take_king_aux_metrics(
        &mut self,
    ) -> Result<Option<nnue_train::experiment::KingAuxMetrics>, Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        if let Some(errors) = &self.king_aux_errors {
            let sums = errors.to_host_vec(&self.stream)?;
            memset_zero(&self.stream, errors)?;
            let gradient = self.king_aux_ratios.take();
            if sums[3] > 0.0 {
                let [
                    attacked_squares_mse,
                    escape_squares_mse,
                    declaration_points_mse,
                ] = std::array::from_fn(|j| sums[j] / sums[3]);
                return Ok(Some(nnue_train::experiment::KingAuxMetrics {
                    attacked_squares_mse,
                    escape_squares_mse,
                    declaration_points_mse,
                    mse: (attacked_squares_mse + escape_squares_mse + declaration_points_mse) / 3.0,
                    gradient,
                }));
            }
        }
        Ok(None)
    }

    #[cfg(feature = "native")]
    fn measure_king_aux_ratios(
        &self,
        b: usize,
        main_bias: &[f32],
        sample: &DeviceBuffer<f32>,
    ) -> Result<nnue_train::experiment::KingAuxGradientRatios, Box<dyn std::error::Error>> {
        use shogi_features::threat::ThreatSquareFactors;

        let spec = self.feature_set;
        let counts = self.ws.nnz_dev.to_host_vec(&self.stream)?;
        let samples = sample.to_host_vec(&self.stream)?;
        let base = spec.base_ft_in();
        let real = spec.ft_in();
        let piece_rows = spec.piece_inputs();
        let pair_starts = spec.threat_factorize_pair_starts();
        let squares = ThreatSquareFactors::for_spec(spec);
        let square_start = real + spec.ft_factorize_virtual_rows();
        let region_start = square_start + spec.threat_square_factor_rows();
        let half_width = spec.threat_width(self.ws.ft_out) / 2;
        let rear_start = self.ws.ft_out / 2;
        // Packed Threat rows store the first half_width columns of each FT half.
        let threat_columns: [bool; 3] = std::array::from_fn(|col| {
            col < half_width || (rear_start..rear_start + half_width).contains(&col)
        });
        let mut weights = vec![[0.0_f64; 6]; region_start + spec.king_region_factor_rows()];
        let mut aux_bias = [0.0_f64; 3];

        for (perspective, indices) in [&self.ws.stm_idx_dev, &self.ws.nstm_idx_dev]
            .into_iter()
            .enumerate()
        {
            let indices = indices.to_host_vec(&self.stream)?;
            for (position, &count) in counts[..b].iter().enumerate() {
                let sample_offset = (perspective * b + position) * 6;
                let sample = &samples[sample_offset..sample_offset + 6];
                for (j, sum) in aux_bias.iter_mut().enumerate() {
                    *sum += f64::from(sample[2 * j + 1]);
                }
                let offset = position * self.ws.max_active;
                for &index in &indices[offset..offset + count as usize] {
                    let row = index as usize;
                    let columns = if row < base {
                        [true; 3]
                    } else {
                        threat_columns
                    };
                    let mut add = |row: usize| {
                        for (j, include) in columns.into_iter().enumerate() {
                            if include {
                                weights[row][2 * j] += f64::from(sample[2 * j]);
                                weights[row][2 * j + 1] += f64::from(sample[2 * j + 1]);
                            }
                        }
                    };
                    add(row);
                    if row < base {
                        if spec.ft_factorize() {
                            add(real + row % piece_rows);
                        }
                        if let Some(partner) = spec.king_region_factor_partner(row) {
                            add(region_start + partner);
                        }
                    } else {
                        let threat = row - base;
                        if pair_starts.len() > 1 {
                            let pair = pair_starts.partition_point(|&start| start <= threat) - 1;
                            add(real + piece_rows + pair);
                        }
                        if let Some(partners) = squares
                            .as_ref()
                            .and_then(|table| table.partners.get(threat))
                        {
                            for &partner in partners.iter().filter(|&&id| id != u32::MAX) {
                                add(square_start + partner as usize);
                            }
                        }
                    }
                }
            }
        }

        let square = |value: f64| value * value;
        let [main_weight_sq, aux_weight_sq] =
            weights.iter().fold([0.0, 0.0], |[main, aux], row| {
                (0..3).fold([main, aux], |[main, aux], j| {
                    [main + square(row[2 * j]), aux + square(row[2 * j + 1])]
                })
            });
        let main_bias_sq = main_bias[..3].iter().map(|&v| square(f64::from(v))).sum();
        let aux_bias_sq = aux_bias.into_iter().map(square).sum();
        let ratio = |aux: f64, main: f64| {
            let result = (aux / main).sqrt();
            result.is_finite().then_some(result)
        };
        Ok(nnue_train::experiment::KingAuxGradientRatios {
            ft_weight_ratio: ratio(aux_weight_sq, main_weight_sq),
            ft_bias_ratio: ratio(aux_bias_sq, main_bias_sq),
        })
    }

    #[cfg(feature = "native")]
    pub(crate) fn configure_ft_i8(
        &mut self,
        clamp: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if clamp {
            if self.partial_forward != PartialForward::ColumnTile
                || self.partial_ft_w_h.is_none()
                || self.ft_qa != FtQa::Qa255
                || self.feature_set.max_active() > 257
            {
                return Err("--ft-i8-clamp requires scale 255, --ft-fp16, --ft-fp16-out, column tiles and at most 257 active features".into());
            }
            self.ft_i8_clamp = true;
        }
        Ok(())
    }

    /// Turns on FT weight QAT at the configured superbatch; resuming at or past it turns it on before the first step.
    fn begin_ft_qat_superbatch(&mut self, sb: usize) -> std::io::Result<()> {
        #[cfg(feature = "native")]
        {
            self.begin_dense_rows_superbatch();
            self.begin_sampling_superbatch(sb);
            self.begin_ft_interval_superbatch(sb)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
        }
        let Some(start) = self.ft_weight_qat_start_sb else {
            return Ok(());
        };
        if self.ft_b_qat.is_some() || (sb as u64) < start {
            return Ok(());
        }
        self.enable_ft_weight_qat()
            .and_then(|()| self.sync_ft_forward_weights())
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        println!("[train] FT weight QAT on from superbatch {sb}");
        Ok(())
    }

    fn finish_clamp_superbatch(&mut self) -> std::io::Result<()> {
        #[cfg(feature = "native")]
        self.finish_ft_window()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        if self.ft_weight_clamp_i8_interval == Some(0) {
            self.clamp_ft_weights_i8()
                .map_err(|e| std::io::Error::other(e.to_string()))?;
        }
        Ok(())
    }

    fn weights_for_export(&self) -> Result<LayerStackWeights, Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        self.check_ft_window_closed()?;
        let mut weights = self.to_layerstack_weights()?;
        self.export_bounds().apply(&mut weights)?;
        Ok(weights)
    }

    fn export_bounds(&self) -> ExportBounds {
        #[cfg(feature = "native")]
        let clamp_copy = self.partial_forward == PartialForward::ColumnTileI8;
        #[cfg(not(feature = "native"))]
        let clamp_copy = false;
        ExportBounds {
            clamp_piece: self.ft_weight_clamp_i8 || clamp_copy,
            clamp_threat: self.threat_weight_clamp_i8
                || (clamp_copy && self.feature_set.threat_dims() != 0),
            round_ft: self.ft_b_qat.is_some(),
        }
    }

    pub(crate) fn enable_ft_weight_qat(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if !self.ft_fp16 && self.ft_w_fold32.is_none() {
            self.ft_w_fold32 = Some(DeviceBuffer::zeroed(&self.stream, self.ft_w.len())?);
        }
        #[cfg(feature = "native")]
        if self.ft_i8_clamp && self.partial_forward != PartialForward::ColumnTileI8 {
            self.partial_ft_w_h.take();
            self.partial_ft_w_h = Some(DeviceBuffer::zeroed(
                &self.stream,
                self.feature_set.ft_weight_len(self.ws.ft_out) / 2,
            )?);
            self.partial_forward = PartialForward::ColumnTileI8;
            println!(
                "[train] FT forward clamps merged weights to ±127 at scale 255 and sums in integer precision"
            );
        }
        self.ft_b_qat = Some(DeviceBuffer::zeroed(&self.stream, self.ft_b.len())?);
        Ok(())
    }

    pub(crate) fn rescore_qat_state(&self) -> crate::rescore_driver::QatForwardState {
        crate::rescore_driver::QatForwardState {
            mode: self.qat_mode,
            dense_active: self.qat_active(),
            completed_updates: self.step_count,
            warmup_steps: self.qat_warmup_steps,
            ft_weight_qat_active: self.ft_b_qat.is_some(),
            ft_qa: self.ft_qa,
        }
    }

    fn ft_threat_start(&self) -> usize {
        self.feature_set.piece_rows() * self.ws.ft_out
    }

    fn ft_post_scale(&self) -> f32 {
        match self.ft_qa {
            FtQa::Qa127 => FT_POST_SCALE,
            FtQa::Qa255 => (255.0 * 255.0) / (512.0 * 127.0),
        }
    }

    fn ft_weight_qat_mode(&self) -> u32 {
        #[cfg(feature = "native")]
        if self.partial_forward == PartialForward::ColumnTileI8 {
            return 3;
        }
        if self.ft_b_qat.is_none() {
            0
        } else if self.ft_qa == FtQa::Qa255 {
            2
        } else {
            1
        }
    }

    fn ft_mirror_qat(&self) -> u32 {
        if self.ft_b_qat.is_some() {
            let boundary = u32::try_from(self.ft_threat_start())
                .expect("FT QAT mirror requires the Threat boundary to fit in u32");
            // LayerStack FT has an even width, leaving the low bit available for the scale.
            assert_eq!(
                boundary & 1,
                0,
                "FT QAT mirror requires an even Threat boundary"
            );
            boundary | u32::from(self.ft_qa == FtQa::Qa255)
        } else {
            0
        }
    }

    fn sync_ft_qat_bias(&self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(bias) = &self.ft_b_qat {
            copy_ft_qat(
                &self.stream,
                &self.module,
                &self.ft_b,
                bias,
                bias.len(),
                self.ft_qa,
            )?;
        }
        Ok(())
    }

    pub(crate) fn sync_ft_forward_weights(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.sync_ft_qat_bias()?;
        self.sync_ft_forward_weight_copy()
    }

    fn sync_ft_forward_weight_copy(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.packed_rows() {
            return self.launch_partial_ft_fold();
        }
        if self.feature_set.ft_factorize() {
            return self.launch_ft_fold();
        }
        let mirror_qat = self.ft_mirror_qat();
        if let Some(mut ft_w_h) = self.ft_w_h.as_mut() {
            let ft_w_n = self.feature_set.train_ft_weight_len(self.ws.ft_out);
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: cast_f32_to_f16,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(ft_w_n),
                    args: [slice(self.ft_w), slice_mut(ft_w_h), ft_w_n as u32, mirror_qat]
                }
            }?;
        } else if let Some(comb) = &self.ft_w_fold32 {
            copy_ft_qat(
                &self.stream,
                &self.module,
                &self.ft_w,
                comb,
                self.ft_threat_start(),
                self.ft_qa,
            )?;
        }
        Ok(())
    }

    /// factorizer の forward 用畳み込み weight (comb = 実 block + 仮想行 broadcast、
    /// base 形状) を `ft_w` (train 形状の FP32 master) から再生成する。
    /// `--ft-fp16` 系列では f16 comb (`ft_w_h`)、FP32 では f32 comb (`ft_w_fold32`)。
    /// optimizer / lookahead / norm loss が master を書き換えた後、次の forward が
    /// 読む前に毎 step 1 回呼ぶ。caller が factorizer 有効を保証する
    /// (constructor が「factorize ⇒ comb buffer がちょうど 1 つ」を確立済みで、
    /// buffer 欠落は配線バグなので silent skip せず fail-fast にする)。
    fn launch_ft_fold(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.packed_rows() {
            return self.launch_partial_ft_fold();
        }
        // release でも検査する: 非 factorize で誤呼び出しされると ft_fp16 構成
        // では train 形状 mirror へ base 想定の fold が走り OOB read になるため、
        // 入口で止める (呼び出し 2 箇所はどちらも factorize を gate 済み)。
        assert!(self.feature_set.ft_factorize());
        // FT comb の再生成は LayerStack / Simple 共通の [`ft_factorize_host::launch_ft_fold`]
        // に委ねる (base 行に piece-input 仮想行、threat 行に pair 仮想行を畳み base 形状の
        // comb を上書き)。`--ft-fp16` 系列は f16 comb、既定 FP32 経路は f32 comb。
        let qat_mode = self.ft_weight_qat_mode();
        let comb = if self.ft_fp16 {
            FoldComb::F16(
                self.ft_w_h
                    .as_mut()
                    .expect("ft_w_h (f16 comb) is Some when ft_factorize and ft_fp16 are enabled"),
            )
        } else {
            FoldComb::F32(
                self.ft_w_fold32
                    .as_mut()
                    .expect("ft_w_fold32 is Some when ft_factorize is enabled without ft_fp16"),
            )
        };
        ft_factorize_host::launch_ft_fold(
            (&self.stream, &self.module),
            &self.feature_set,
            self.ws.ft_out,
            &self.ft_w,
            comb,
            &self.threat_pair_starts,
            qat_mode,
        )?;
        self.launch_psqt_fold()
    }

    /// PSQT shortcut も factorizer 有効時は同じ piece-input 仮想行を持つ。FT と同じ
    /// `ft_fold_virtual` を「列 = num_buckets」で psqt_w (train) → w_fold (base) に適用する。
    /// PSQT は threat / effect bucket と排他なので、fold 範囲と仮想行の先頭は base_ft_in に等しい。
    fn launch_psqt_fold(&self) -> Result<(), Box<dyn std::error::Error>> {
        let Some(psqt) = self
            .psqt
            .as_ref()
            .filter(|_| self.feature_set.ft_factorize())
        else {
            return Ok(());
        };
        let base_ft_in = self.feature_set.base_ft_in();
        let comb = psqt
            .w_fold
            .as_ref()
            .expect("psqt.w_fold is Some when ft_factorize and psqt are enabled");
        // SAFETY: the comb has `base_ft_in` rows, and the virtual rows they fold follow them in
        // the master.
        unsafe {
            cuda_launch! {
                kernel: ft_fold_virtual,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(base_ft_in * self.num_buckets),
                args: [slice(psqt.w), slice(comb), slice(self.empty_threat_pair_starts),
                       ft_factorize_host::ft_bounds(base_ft_in, base_ft_in),
                       self.num_buckets as u32, self.feature_set.piece_inputs() as u32,
                       ft_factorize_host::kernel_pack(1, FT_FACTORIZE_BASE)]
            }
        }?;
        Ok(())
    }

    /// 1 batch 分の forward → loss kernel → backward → optimizer step を実行。
    /// 戻り値: batch 全体の loss (f64、loss_acc から読み出し)。
    ///
    /// 実体は [`GpuTrainer::step_impl`]。本 method は `NNUE_TRAIN_STEP_PROFILE`
    /// プロファイル時の前後 sync と **teardown tick** だけを担う。`step_impl` が
    /// return すると per-step device buffer の `Drop` (= `cuMemFree`) がそこで走るので、
    /// 最後の `prof_tick!` を `step_impl` の **外** で打つことで free 時間も breakdown に
    /// 含める。中間 activation / grad buffer は `GpuTrainer` 上の workspace に永続化
    /// しているので、`step_impl` で drop されるのは入力 H2D buffer (`stm_idx_dev` 等、
    /// position 数に比例した小さい buffer) だけになり、teardown tick は ~0 に落ちる。
    pub(crate) fn step(
        &mut self,
        batch: &BatchData,
        lr: f32,
        wdl_lambda: impl Into<WdlBlend>,
        loss: LossKind,
    ) -> Result<f64, Box<dyn std::error::Error>> {
        // forward-only trainer は optimizer state と backward workspace を 0-byte で
        // 確保しているため、backward / optimizer kernel の launch は out-of-bounds に
        // なる。学習経路への直入りをここで閉じる。
        if self.forward_only {
            return Err(
                "step is not available on a forward-only trainer (it has no optimizer state); \
                 construct the trainer with GpuTrainer::new to train"
                    .into(),
            );
        }
        // 環境変数 `NNUE_TRAIN_STEP_PROFILE` がセットされていれば各 phase の境界で
        // `synchronize()` + 経過時間を stderr に出す (粗い h2d / forward / backward /
        // optimizer / teardown breakdown 用)。未設定なら追加の sync ゼロ。
        // WSL2 では ncu の GPU perf counter が使えず nsys も GPU-side kernel trace を
        // 取れないため、この粗い event timing が代替手段。
        let profile_step = std::env::var_os("NNUE_TRAIN_STEP_PROFILE").is_some();
        let mut prof_t0 = std::time::Instant::now();
        let result = self.step_impl(
            batch,
            StepOptions {
                lr,
                wdl_lambda: wdl_lambda.into(),
                loss,
                validate: false,
                forward_output: false,
                profile_step,
                prof_t0: &mut prof_t0,
            },
        )?;
        // step_impl の per-step device buffer はここまでに全部 drop 済 (cuMemFree)。
        if profile_step {
            self.stream.synchronize()?;
            eprintln!(
                "[step-profile] {:<10} {:8.3} ms",
                "teardown",
                prof_t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(result.loss)
    }

    #[cfg(feature = "native")]
    fn launch_ft_post_qat_sorted(
        &self,
        b: usize,
        write_combined: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
        let (b_u32, ft_out) = (b as u32, self.ws.ft_out);
        if self.ft_fp16_out {
            let stm = self.ws.ft_stm_out_h.as_ref().expect("FP16 FT output");
            let nstm = self.ws.ft_nstm_out_h.as_ref().expect("FP16 FT output");
            if self.u8_activation() {
                // SAFETY: as below, and byte activations fit in the FP16 allocations. FT widths
                // are multiples of 16, so four columns stay on one side of each half.
                unsafe {
                    cuda_launch! {
                        kernel: ft_post_perspective_fwd_u8_sorted, stream: self.stream, module: self.module,
                        config: cfg_1d(b * ft_out / 4),
                        args: [slice(stm), slice(nstm), slice(self.ws.bucket_inverse_perm_dev),
                            slice(self.ws.combined_sorted), slice(self.qat_workspace().l1_inputs),
                            b_u32, ft_out as u32, u32::from(write_combined)]
                    }
                }?;
                return Ok(());
            }
            if !write_combined {
                macro_rules! launch_levels {
                    ($args:tt) => {
                        match self.ft_qa {
                            FtQa::Qa127 => cuda_launch! {
                                kernel: ft_post_perspective_fwd_fp16_qat_levels_sorted, stream: self.stream, module: self.module,
                                config: cfg_1d(b * ft_out), args: $args
                            },
                            FtQa::Qa255 => cuda_launch! {
                                kernel: ft_post_perspective_fwd_fp16_qat_qa255_levels_sorted, stream: self.stream, module: self.module,
                                config: cfg_1d(b * ft_out), args: $args
                            },
                        }
                    };
                }
                // SAFETY: as below.
                unsafe {
                    launch_levels!([
                        slice(stm),
                        slice(nstm),
                        slice(ft_bias),
                        slice(self.ws.bucket_inverse_perm_dev),
                        slice(self.qat_workspace().l1_inputs),
                        b_u32,
                        ft_out as u32,
                        FT_POST_SCALE
                    ])
                }?;
                return Ok(());
            }
            match self.ft_qa {
                FtQa::Qa127 => {
                    // SAFETY: both FT buffers cover the batch and the inverse permutation
                    // maps each row to a unique destination in the sorted workspace.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_post_perspective_fwd_fp16_qat_sorted, stream: self.stream, module: self.module,
                            config: cfg_1d(b * ft_out),
                            args: [slice(stm), slice(nstm), slice(ft_bias),
                                slice(self.ws.bucket_inverse_perm_dev), slice_mut(self.ws.combined_sorted),
                                slice_mut(self.qat_workspace().l1_inputs), b_u32, ft_out as u32, FT_POST_SCALE]
                        }
                    }?;
                }
                FtQa::Qa255 => {
                    // SAFETY: both FT buffers cover the batch and the inverse permutation
                    // maps each row to a unique destination in the sorted workspace.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_post_perspective_fwd_fp16_qat_qa255_sorted, stream: self.stream, module: self.module,
                            config: cfg_1d(b * ft_out),
                            args: [slice(stm), slice(nstm), slice(ft_bias),
                                slice(self.ws.bucket_inverse_perm_dev), slice_mut(self.ws.combined_sorted),
                                slice_mut(self.qat_workspace().l1_inputs), b_u32, ft_out as u32, FT_POST_SCALE]
                        }
                    }?;
                }
            }
        } else {
            let stm = &self.ws.ft_stm_out;
            let nstm = &self.ws.ft_nstm_out;
            match self.ft_qa {
                FtQa::Qa127 => {
                    // SAFETY: both FT buffers cover the batch and the inverse permutation
                    // maps each row to a unique destination in the sorted workspace.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_post_perspective_fwd_qat_sorted, stream: self.stream, module: self.module,
                            config: cfg_1d(b * ft_out),
                            args: [slice(stm), slice(nstm), slice(ft_bias),
                                slice(self.ws.bucket_inverse_perm_dev), slice_mut(self.ws.combined_sorted),
                                slice_mut(self.qat_workspace().l1_inputs), b_u32, ft_out as u32, FT_POST_SCALE]
                        }
                    }?;
                }
                FtQa::Qa255 => {
                    // SAFETY: both FT buffers cover the batch and the inverse permutation
                    // maps each row to a unique destination in the sorted workspace.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_post_perspective_fwd_qat_qa255_sorted, stream: self.stream, module: self.module,
                            config: cfg_1d(b * ft_out),
                            args: [slice(stm), slice(nstm), slice(ft_bias),
                                slice(self.ws.bucket_inverse_perm_dev), slice_mut(self.ws.combined_sorted),
                                slice_mut(self.qat_workspace().l1_inputs), b_u32, ft_out as u32, FT_POST_SCALE]
                        }
                    }?;
                }
            }
        }

        Ok(())
    }

    /// FP32 L1 forward of the per-bucket and shared layers into `l1_total` (original row order),
    /// reading the bucket-sorted `combined_sorted` and permutation built by the same forward.
    fn launch_l1_fwd_with_shared_sorted(
        &self,
        padded_b: usize,
        n_out_tiles: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (ft_out, l1_out) = (self.ws.ft_out, self.ws.l1_out);
        debug_assert!(padded_b.is_multiple_of(16) && ft_out.is_multiple_of(16));
        // SAFETY: `combined_sorted` holds `padded_b * ft_out` floats and the sorted bucket /
        // permutation arrays `padded_b` entries; every non-padding permutation entry is a row
        // below the real batch, which `l1_total` (`batch * l1_out`) covers. The weights match
        // `l1_w` `[num_buckets, l1_out, ft_out]` and `l1_shared_weight` `[ft_out, l1_out]`.
        unsafe {
            cuda_launch! {
                kernel: dense_mm_fwd_l1_with_shared_sorted,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: ((padded_b / 16) as u32, n_out_tiles as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [slice(self.ws.combined_sorted), slice(self.l1_w), slice(self.l1_b),
                       slice(self.l1_shared_weight), slice(self.l1_shared_bias),
                       slice(self.ws.bucket_idx_sorted_dev), slice(self.ws.bucket_perm_dev),
                       slice(self.ws.l1_total), padded_b as u32, ft_out as u32,
                       l1_out as u32, self.num_buckets as u32]
            }
        }?;
        Ok(())
    }

    fn bucket_weight_grad_chunks(&self, batch: u32, padded_batch: usize, block: u32) -> (u32, u32) {
        // Round the chunk size down so power-of-two alignment preserves the target parallelism.
        let row_shift = batch
            .div_ceil(self.device_occupancy.fill_blocks(block))
            .max(16)
            .ilog2();
        // The end offset is bounded by padded_batch, including alignment gaps.
        let chunks = ((padded_batch as u32) >> row_shift) + self.num_buckets as u32;
        (chunks, row_shift)
    }

    /// tf32 per-bucket cuBLAS 経路が使う、各 bucket の sorted 開始行と real row 数を host
    /// で求める。device の `count_buckets` + `exclusive_scan_aligned` (align 16) と同一手順で
    /// `batch.bucket_idx` (original order、有効値 `[0, num_buckets)`) を走査するため、結果は
    /// `bucket_offsets_dev` と bit 一致し、GPU 同期を必要としない。返り値 `segs[g] = (row0, count)`
    /// で `combined_sorted` / `dl1_total_sorted` 上の bucket g の real row は `[row0, row0+count)`。
    /// `count == 0` の bucket は空 (呼び出し側で skip)。
    fn l1_bucket_segments(&self, batch: &BatchData) -> [(u32, u32); MAX_SUPPORTED_NUM_BUCKETS] {
        let nb = self.num_buckets;
        let mut segs = [(0_u32, 0_u32); MAX_SUPPORTED_NUM_BUCKETS];
        for &bk in batch.bucket_idx.iter() {
            if bk >= 0 && (bk as usize) < nb {
                segs[bk as usize].1 += 1;
            }
        }
        let mut acc: u32 = 0;
        for (start, count) in &mut segs[..nb] {
            let rem = acc % 16;
            if rem != 0 {
                acc += 16 - rem;
            }
            *start = acc;
            acc += *count;
        }
        segs
    }

    /// held-out validation の 1 batch を実行する。[`GpuTrainer::step_impl`] を
    /// `validate = true` で呼び、forward + loss kernel のみ走らせる (backward /
    /// optimizer step は無く、weight も optimizer state も一切更新しない)。
    ///
    /// 戻り値 [`StepOutput`] は batch 全体の `Σ err²` (`loss`) と position ごとの
    /// net 出力スカラ (`net_output`)。caller (`TrainerBackend::validate_step`) が
    /// 前者から平均 loss、後者から sign-agreement accuracy を出す。
    ///
    /// 冒頭で `stream.synchronize` し直前の training step (optimizer まで) の完了を
    /// 待ってから検証 forward を始める。検証は superbatch あたり 1 回・~1 batch 分
    /// なので同期コストは無視できる。
    pub(crate) fn validate(
        &mut self,
        batch: &BatchData,
        wdl_lambda: f32,
        loss: LossKind,
    ) -> Result<StepOutput, Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        self.check_ft_window_closed()?;
        let profile_step = std::env::var_os("NNUE_TRAIN_STEP_PROFILE").is_some();
        let mut prof_t0 = std::time::Instant::now();
        // lr は validate モードでは optimizer を呼ばないため未使用 (0.0 を渡す)。
        self.step_impl(
            batch,
            StepOptions {
                lr: 0.0,
                wdl_lambda: wdl_lambda.into(),
                loss,
                validate: true,
                forward_output: false,
                profile_step,
                prof_t0: &mut prof_t0,
            },
        )
    }

    /// forward だけを実行して per-position の net 出力を返す (loss kernel を
    /// launch しない)。weight / optimizer state は一切更新しないため forward-only
    /// trainer でも使える。リスコア driver が i16 score sidecar のラベル値を
    /// 作るための入口で、forward 部の数値は [`GpuTrainer::validate`] と同一
    /// (同じ kernel 列の loss 手前まで)。
    pub(crate) fn forward_step(
        &mut self,
        batch: &nnue_train::dataloader::Batch,
        bucket_idx: &[i32],
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        if batch.feature_set != self.feature_set {
            return Err(format!(
                "batch feature set '{}' does not match trainer feature set '{}'",
                batch.feature_set.canonical_name(),
                self.feature_set.canonical_name(),
            )
            .into());
        }
        let data = BatchData::from_batch_ref(batch, bucket_idx);
        let profile_step = std::env::var_os("NNUE_TRAIN_STEP_PROFILE").is_some();
        let mut prof_t0 = std::time::Instant::now();
        let out = self.step_impl(
            &data,
            StepOptions {
                lr: 0.0,
                wdl_lambda: WdlBlend::default(),
                // forward_output 経路は loss kernel を launch しないため未使用。
                loss: LossKind::Sigmoid { scale: 1.0 },
                validate: true,
                forward_output: true,
                profile_step,
                prof_t0: &mut prof_t0,
            },
        )?;
        Ok(out.net_output)
    }

    /// `step` の実体。`loss` が [`LossKind::Sigmoid`] なら `loss_wdl` (plain sigmoid-MSE)、
    /// [`LossKind::Wrm`] なら `loss_wrm` (win-rate-model loss) を起動する。
    ///
    /// Forward path (15 step) は本 file の `#[kernel]` 群で実装する。中間
    /// activation は `GpuTrainer` 上の永続 workspace
    /// (`self.ws.*`) を使い回す — forward の各 activation は読まれる前に kernel が
    /// 全 cell を上書きするので memset 不要 (`combined_sorted` の padding 行だけは毎 step 0 に戻す)。
    /// Backward path (~16 step): forward 逆順、`*_grad`
    /// buffer は本 method 冒頭で `memset_async(0)` で reset してから kernel が書き込む
    /// (per-bucket weight grad は sorted + split-K kernel の atomicAdd、FT / L1 shared / bias の
    /// grad も atomic accumulate なので reset 必須。`dl1_total` も `slice_scatter_2d` の
    /// host 契約を守るため reset)。`loss_acc` も同様に毎 step memset。
    /// 入力 H2D buffer (`stm_idx_dev` 等) は workspace 上の pre-allocated buffer に
    /// async memcpy する。Optimizer: 10 weight groups × `radam_step` (+ 周期
    /// `ranger_lookahead_lerp`)。
    ///
    /// `profile_step` / `prof_t0` は呼び出し元 ([`GpuTrainer::step`]) が管理し、本 method
    /// 内の `prof_tick!` が各 phase 境界で `*prof_t0` を更新する (戻った後に呼び出し元が
    /// teardown tick で読む)。
    ///
    /// `validate == true` のときは **forward + loss kernel のみ**を実行し、loss kernel
    /// 直後に `loss_acc` と `net_output` を同期読み出しして early return する
    /// (backward / optimizer step は走らず weight は不変、held-out validation 用)。
    /// `validate == false` の通常 training path はこの分岐に入らないため、訓練の
    /// 数値挙動は本フラグ追加前と完全に同一。
    pub(crate) fn step_impl(
        &mut self,
        batch: &BatchData,
        options: StepOptions<'_>,
    ) -> Result<StepOutput, Box<dyn std::error::Error>> {
        if self.input_step_poisoned {
            return Err(
                "a previous step failed after switching input buffers; recreate the trainer".into(),
            );
        }
        if options.validate || options.profile_step {
            self.stream.synchronize()?;
            *options.prof_t0 = std::time::Instant::now();
        }
        let b = batch.n_pos;
        if b == 0 {
            return Ok(StepOutput {
                loss: 0.0,
                net_output: Vec::new(),
            });
        }
        let mut context = StepContext::new(self, batch, options)?;
        #[cfg(feature = "native")]
        if !context.validate && !context.forward_output {
            self.choose_dense_rows(batch)?;
        }
        if self.qat_active() {
            self.configure_qat(None)?;
        }
        #[cfg(feature = "native")]
        if self.qat_active() {
            self.input_ring.count_late_step_before_upload()?;
            self.qat_prepare()?;
        }
        let result: Result<Option<StepOutput>, Box<dyn std::error::Error>> = (|| {
            if let Some(output) = self.forward(batch, &mut context)? {
                return Ok(Some(output));
            }
            self.backward(&mut context)?;
            Ok(None)
        })();
        #[cfg(feature = "native")]
        if self.qat_active() {
            self.qat_swap();
        }
        if let Some(output) = result? {
            self.complete_input_step()?;
            return Ok(output);
        }
        #[cfg(test)]
        if self.skip_optimizer_for_test {
            self.complete_input_step()?;
            return Ok(StepOutput {
                loss: 0.0,
                net_output: Vec::new(),
            });
        }
        self.optimizer_step(&mut context)
    }

    /// Page-locked buffers the workers fill for [`InputUploadRing::upload`], when the device
    /// side expects packed indices.
    #[cfg(feature = "native")]
    fn packed_index_allocator(
        &self,
    ) -> Option<std::sync::Arc<dyn nnue_train::packed_indices::IndexAllocator>> {
        self.ws.compact_inputs.as_ref()?;
        Some(std::sync::Arc::new(
            crate::pinned_indices::PinnedIndexAllocator::new(
                &self.input_ring.copy_stream,
                self.input_ring.waits_block(),
            ),
        ))
    }

    fn complete_input_step(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.input_ring.mark_step_done(&self.stream)?;
        self.input_step_poisoned = false;
        Ok(())
    }

    fn dense_concat_activations(
        &mut self,
        batch: usize,
        include_l2: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let l2_out = if include_l2 { self.ws.l2_out } else { 0 };
        #[cfg(feature = "native")]
        if self.qat_active() {
            let output = if include_l2 {
                &self.ws.l2_acted
            } else {
                &self.ws.l2_input
            };
            return self.dense_concat_qat_activations(batch, l2_out, output);
        }
        let output = if include_l2 {
            &mut self.ws.l2_acted
        } else {
            &mut self.ws.l2_input
        };
        // SAFETY: both input rows cover the batch, and output matches the requested concatenation.
        unsafe {
            cuda_launch! {
                kernel: dense_concat_activations, stream: self.stream, module: self.module,
                config: cfg_1d(batch * 2 * (self.ws.l1_out + l2_out)),
                args: [
                    slice(self.ws.l1_total), slice(self.ws.l2_dense_out), slice_mut(*output),
                    batch as u32, self.ws.l1_out as u32, l2_out as u32, L1_SQR_SCALE
                ]
            }
        }?;
        Ok(())
    }

    fn dense_concat_output(&mut self, batch: usize) -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(feature = "native")]
        if self.qat_active() {
            return self.dense_concat_qat_output(batch);
        }
        // SAFETY: the L1 buffer has two or more values per row and each output row is unique.
        unsafe {
            cuda_launch! {
                kernel: dense_concat_output, stream: self.stream, module: self.module,
                config: cfg_1d(batch),
                args: [
                    slice(self.ws.l1_total), slice(self.ws.l3_out), slice_mut(self.ws.net_output),
                    batch as u32, self.ws.l1_out as u32
                ]
            }
        }?;
        Ok(())
    }

    fn forward(
        &mut self,
        batch: &BatchData,
        context: &mut StepContext<'_>,
    ) -> Result<Option<StepOutput>, Box<dyn std::error::Error>> {
        let StepContext {
            wdl_lambda,
            loss,
            validate,
            forward_output,
            profile_step,
            b,
            b_u32,
            ft_out,
            l1_out,
            l1_effective,
            l2_in,
            l2_out,
            n_out_tiles,
            padded_b: _,
            bucket_segments,
            shared_from_buckets,
            ..
        } = *context;
        let prof_t0 = &mut *context.prof_t0;

        macro_rules! prof_tick {
            ($label:expr) => {
                if profile_step {
                    self.stream.synchronize()?;
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[step-profile] {:<10} {:8.3} ms",
                        $label,
                        now.duration_since(*prof_t0).as_secs_f64() * 1000.0
                    );
                    *prof_t0 = now;
                }
            };
        }

        // 入力 5 buffer を host → device。active / back buffer を `mem::swap` してから
        // back 側 (= 直前 step が読んでいない物理 buffer) へ専用 copy stream で先行 H2D
        // する。H2D は直前 step の compute と並走し、compute stream は H2D 完了 event を
        // 待ってから forward に進む ([`InputUploadRing`])。pageable な dataloader `Vec`
        // は ring 内の pinned host buffer 経由で copy engine の DMA に載る。
        // A failed swap/upload sequence leaves the physical slots out of sync with the ring.
        self.input_step_poisoned = true;
        let (upload_stm, upload_nstm) = if let Some(slots) = &mut self.ws.compact_inputs {
            slots.swap(0, 1);
            (&slots[0].0, &slots[0].1)
        } else {
            std::mem::swap(&mut self.ws.stm_idx_dev, &mut self.ws.stm_idx_dev_back);
            std::mem::swap(&mut self.ws.nstm_idx_dev, &mut self.ws.nstm_idx_dev_back);
            (&self.ws.stm_idx_dev, &self.ws.nstm_idx_dev)
        };
        std::mem::swap(&mut self.ws.nnz_dev, &mut self.ws.nnz_dev_back);
        std::mem::swap(
            &mut self.ws.bucket_idx_dev,
            &mut self.ws.bucket_idx_dev_back,
        );
        std::mem::swap(&mut self.ws.score_dev, &mut self.ws.score_dev_back);
        std::mem::swap(&mut self.ws.wdl_dev, &mut self.ws.wdl_dev_back);
        self.input_ring.upload(
            &self.stream,
            upload_stm,
            batch.stm_indices,
            upload_nstm,
            batch.nstm_indices,
            &self.ws.nnz_dev,
            batch.nnz,
            &self.ws.bucket_idx_dev,
            batch.bucket_idx,
            &self.ws.score_dev,
            batch.score,
            &self.ws.wdl_dev,
            batch.wdl,
            batch.packed,
            self.feature_set.packed_rows(ft_out),
        )?;
        #[cfg(feature = "native")]
        if let Some([(packed_stm, packed_nstm), _]) = &self.ws.compact_inputs {
            // SAFETY: both sources of the packed form take at most max_active entries per row, so
            // count <= stride. Each offset + count ends within the appended values uploaded after
            // the offset table. The compute stream waits for H2D before expansion and dense reads.
            unsafe {
                cuda_launch! {
                    kernel: ft_expand_indices, stream: self.stream, module: self.module,
                    config: cfg_1d(b * 32),
                    args: [slice(packed_stm), slice(packed_nstm), slice_mut(self.ws.nnz_dev),
                           slice_mut(self.ws.stm_idx_dev), slice_mut(self.ws.nstm_idx_dev),
                           b_u32, self.ws.max_active as u32,
                           if self.packed_rows() { self.feature_set.base_ft_in() as u32 } else { 0 }]
                }
            }?;
        }
        // per_pos_norm は scalar (1/n_pos) として直接 kernel arg に渡す。

        // loss_acc / weight_sum_acc reset (accumulate semantics、再 alloc せず memset)
        memset_zero(&self.stream, &self.loss_acc)?;
        memset_zero(&self.stream, &self.weight_sum_acc)?;
        prof_tick!("h2d+reset");

        // -- Forward step 1-2: sparse_ft_forward × 2 (stm, nstm) --
        // 中間 activation は workspace (`self.ws.*`) を使い回す (再 alloc 無し)。
        // forward の各 activation は読まれる前に kernel が全 cell を上書きするので memset 不要。
        // ft_out は `--ft-out` 検証で 128 の倍数を保証済。
        // forward kernel は 3 通り:
        //  - `ft_fp16_out`: `sparse_ft_forward_fp16_out` — f16 weight read + f16 出力
        //    (`ft_*_out_h`)。書き出し DRAM 帯域も半減。
        //  - `ft_fp16` のみ: `sparse_ft_forward_fp16` — f16 weight read + f32 出力。
        //  - どちらも無し: `sparse_ft_forward` — FP32 path、bit-identical。
        // 累算は f32。全幅の forward は通常 1 thread で 4 出力列を処理する (grid は b * ft_out / 4)。
        // native の全幅 Threat の wide FP16-out は 1 thread で 8 出力列を処理する (grid は b * ft_out / 8)。
        // factorizer 有効時は weight 入力が畳み込み済み comb (`ft_w_h` / `ft_w_fold32`、
        // base 形状) になるだけで、kernel・launch 次元 (`ws.ft_in` / `ws.max_active`
        // は base 値) とも無効時と同一。
        // native backend は同じ 3 通りを玉 bucket 順に並べた `*_ordered` で起動する。
        debug_assert!(ft_out.is_multiple_of(4));
        #[cfg(feature = "native")]
        self.launch_ft_forward_ordered(b)?;
        #[cfg(not(feature = "native"))]
        if self.packed_rows() {
            self.launch_partial_ft_forward(b)?;
        } else if self.ft_fp16_out {
            let ft_w_h = self
                .ft_w_h
                .as_ref()
                .expect("ft_w_h is Some when ft_fp16 is enabled");
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward_fp16_out,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_h),
                        slice(self.ws.stm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_stm_out_h.as_mut()
                            .expect("ft_stm_out_h is Some when ft_fp16_out is enabled")),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward_fp16_out,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_h),
                        slice(self.ws.nstm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_nstm_out_h.as_mut()
                            .expect("ft_nstm_out_h is Some when ft_fp16_out is enabled")),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
        } else if self.ft_fp16 {
            let ft_w_h = self
                .ft_w_h
                .as_ref()
                .expect("ft_w_h is Some when ft_fp16 is enabled");
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward_fp16,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_h),
                        slice(self.ws.stm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_stm_out),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward_fp16,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_h),
                        slice(self.ws.nstm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_nstm_out),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
        } else {
            // factorizer 有効時は畳み込み済み comb (`ft_w_fold32`)、無効時は master。
            let ft_w_fwd = self.ft_w_fold32.as_ref().unwrap_or(&self.ft_w);
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_fwd),
                        slice(self.ws.stm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_stm_out),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: sparse_ft_forward,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 4),
                    args: [
                        slice(ft_w_fwd),
                        slice(self.ws.nstm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice_mut(self.ws.ft_nstm_out),
                        b_u32, ft_out as u32, self.ws.ft_in as u32, self.ws.max_active as u32
                    ]
                }
            }?;
        }
        prof_tick!("fwd_ft");

        // Forward L1 (per-bucket dense)。bucket sort で row を bucket_idx 昇順に並べ替え、
        // 各 bucket の sorted 開始 offset を TILE_B=16 境界に align する。FP32 は
        // `dense_mm_fwd_l1_with_shared_sorted` を 1-bucket-per-block で走らせ、L1 shared 層と
        // 合わせた `l1_total` を元の行順へ直接書く。出力次元 `l1_out` は 16 幅の out-tile
        // (grid_y = n_out_tiles) で消化するため任意の値に対応する。
        // 数値同等性: per-row independent (k 加算順保持) のため sort stability に依らない。
        let padded_b = padded_sort_batch(b, self.num_buckets);
        debug_assert!(
            ft_out.is_multiple_of(16)
                && self.num_buckets <= MAX_SUPPORTED_NUM_BUCKETS
                && b.is_multiple_of(16)
        );

        // histogram + 16-aligned scan + scatter。aligned offset で各 bucket が 16-row
        // 境界に整列し、bucket 末端 / 次 bucket 開始間に padding 行ができる。padding 行は
        // bucket=-1 で initialise (sorted kernel 側で skip)、perm も -1 sentinel (inverse
        // permute が skip)。L2/L3 の weight backward は同じ stream 上で perm と
        // offset を再利用し、count で各 bucket の実データ行だけを読む。
        memset_zero(&self.stream, &self.ws.bucket_counts_dev)?;
        memset_zero(&self.stream, &self.ws.bucket_write_ctr_dev)?;
        memset_minus_one_i32(&self.stream, &self.ws.bucket_perm_dev)?;
        memset_minus_one_i32(&self.stream, &self.ws.bucket_idx_sorted_dev)?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: count_buckets,
                stream: self.stream, module: self.module,
                config: cfg_1d(b),
                args: [
                    slice(self.ws.bucket_idx_dev),
                    slice(self.ws.bucket_counts_dev),
                    b_u32, self.num_buckets as u32
                ]
            }
        }?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: exclusive_scan_aligned,
                stream: self.stream, module: self.module,
                config: LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [
                    slice(self.ws.bucket_counts_dev),
                    slice(self.ws.bucket_offsets_dev),
                    (self.num_buckets + 1) as u32,
                    16_u32
                ]
            }
        }?;
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: scatter_bucket_perm_inverse,
                stream: self.stream, module: self.module,
                config: cfg_1d(b),
                args: [
                    slice(self.ws.bucket_idx_dev),
                    slice(self.ws.bucket_offsets_dev),
                    slice(self.ws.bucket_write_ctr_dev),
                    slice(self.ws.bucket_perm_dev),
                    slice(self.ws.bucket_idx_sorted_dev),
                    slice_mut(self.ws.bucket_inverse_perm_dev),
                    b_u32
                ]
            }
        }?;

        #[cfg(feature = "native")]
        let write_combined = !self.l1_grad_from_levels(shared_from_buckets);
        #[cfg(not(feature = "native"))]
        let write_combined = true;
        // Shared weight-gradient GEMM reads padding too; zero gradients must multiply finite inputs.
        // Clear only padding because real rows are fully overwritten by FT post.
        if write_combined {
            unsafe {
                // SAFETY: one block owns each sorted row; perm and output span padded_b rows.
                cuda_launch! {
                    kernel: clear_padding_rows_f32,
                    stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (padded_b as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [slice(self.ws.bucket_perm_dev), slice_mut(self.ws.combined_sorted), ft_out as u32]
                }
            }?;
        }

        let dense_qat = cfg!(feature = "native") && self.qat_active();
        #[cfg(feature = "native")]
        if self.fused_ft_post() {
            self.launch_ft_forward_post(b, write_combined)?;
        } else if dense_qat {
            self.launch_ft_post_qat_sorted(b, write_combined)?;
        }
        if !dense_qat {
            let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
            if self.ft_fp16_out {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ft_post_perspective_fwd_fp16_sorted,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(b * ft_out),
                        args: [
                            slice(self.ws.ft_stm_out_h.as_ref()
                                .expect("ft_stm_out_h is Some when ft_fp16_out is enabled")),
                            slice(self.ws.ft_nstm_out_h.as_ref()
                                .expect("ft_nstm_out_h is Some when ft_fp16_out is enabled")),
                            slice(ft_bias),
                            slice(self.ws.bucket_inverse_perm_dev),
                            slice_mut(self.ws.combined_sorted),
                            b_u32, ft_out as u32, self.ft_post_scale()
                        ]
                    }
                }?;
            } else {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ft_post_perspective_fwd_sorted,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(b * ft_out),
                        args: [
                            slice(self.ws.ft_stm_out),
                            slice(self.ws.ft_nstm_out),
                            slice(ft_bias),
                            slice(self.ws.bucket_inverse_perm_dev),
                            slice_mut(self.ws.combined_sorted),
                            b_u32, ft_out as u32, self.ft_post_scale()
                        ]
                    }
                }?;
            }
        }
        prof_tick!("fwd_ftpost");

        // FP32 without the integer QAT L1 computes the per-bucket and shared L1 products and their
        // sum in one kernel from `combined_sorted`, writing `l1_total` in the original row order.
        // Backward reads only `l1_total`, so `l1_bucket_sorted` / `l1_shared_out` are not materialized.
        // TF32 keeps the per-bucket cuBLAS path: even at L1 width 16 the tensor-core GEMMs were
        // faster (RTX 3080 Ti) or equal (RTX 5090) to this FP32-FMA kernel despite its fewer launches.
        let fused_l1 = !dense_qat && !self.tf32;
        let compose = shared_from_buckets
            && !dense_qat
            && (self.tf32 || (!validate && !self.freeze_ft && !l1_input_gradient_fused(l1_out)));
        if compose {
            let effective = self.l1_effective_params.as_mut().unwrap();
            // SAFETY: outputs match the bucket slabs, and shared weights are input-major.
            unsafe {
                cuda_launch! {
                    kernel: l1_compose_buckets, stream: self.stream, module: self.module,
                    config: cfg_1d(self.l1_w.len()),
                    args: [slice(self.l1_w), slice(self.l1_b), slice(self.l1_shared_weight),
                        slice(self.l1_shared_bias), slice_mut(effective.w), slice_mut(effective.b),
                        ft_out as u32, l1_out as u32, self.num_buckets as u32]
                }
            }?;
        }
        if fused_l1 {
            self.launch_l1_fwd_with_shared_sorted(padded_b, n_out_tiles)?;
            prof_tick!("fwd_L1");
        } else if !dense_qat {
            // cuBLAS only overwrites valid bucket segments; invalid buckets need a zero bucket term.
            let (w, bias, mut sorted) = if shared_from_buckets {
                let effective = self.l1_effective_params.as_ref().unwrap();
                (&effective.w, &effective.b, &mut self.ws.l1_total_sorted)
            } else {
                memset_zero(&self.stream, &self.ws.l1_bucket_sorted)?;
                (&self.l1_w, &self.l1_b, &mut self.ws.l1_bucket_sorted)
            };
            // bucket g の real row `[row0, row0 + count)` は 16-align 済で combined_sorted 上に
            // 連続する (segment は host で device と同一手順に算出、GPU 同期なし)。
            let segs = bucket_segments;
            let combined_base = self.ws.combined_sorted.cu_deviceptr() as *const f32;
            let l1w_base = w.cu_deviceptr() as *const f32;
            let out_base = sorted.cu_deviceptr() as *mut f32;
            for (g, &(row0, m)) in segs.iter().enumerate().take(self.num_buckets) {
                if m == 0 {
                    continue;
                }
                let row0 = row0 as usize;
                // C[m, l1_out] = combined_sorted[row0.., ft_out] @ l1_w[g][l1_out, ft_out]^T
                // (reduce 軸 ft_out)。w[g] は `[l1_out, ft_out]` row-major で offset
                // `g * l1_out * ft_out`。beta=0 overwrite。
                // SAFETY: 全 pointer は cudaMalloc 由来の base + element offset で、offset は
                // real row / weight slab の範囲内 (row0 + m <= padded_b、g < num_buckets)。
                // `self.cublas` は `self.stream` に bind 済で同 stream 内 in-order 実行。
                unsafe {
                    self.cublas.sgemm_x_yt_rowmajor(
                        m as i32,      // rows in bucket g
                        l1_out as i32, // n = out_dim
                        ft_out as i32, // k = in_dim (reduce)
                        combined_base.add(row0 * ft_out),
                        l1w_base.add(g * l1_out * ft_out),
                        out_base.add(row0 * l1_out),
                    )?;
                }
            }

            // Invalid buckets retain a zero bucket term; shared terms still apply.
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: bias_add_per_bucket_row,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(padded_b * l1_out),
                    args: [
                        slice(bias),
                        slice(self.ws.bucket_idx_sorted_dev),
                        slice_mut(sorted),
                        padded_b as u32, l1_out as u32, self.num_buckets as u32
                    ]
                }
            }?;

            prof_tick!("fwd_L1");

            if !shared_from_buckets {
                // SAFETY: sorted activations/output span padded_b rows; weights have ft_out * l1_out
                // cells. cuBLAS is bound to the same stream as the producers and consumers.
                unsafe {
                    self.cublas.sgemm_fwd_rowmajor(
                        padded_b as i32, // m = sorted batch
                        l1_out as i32,   // n = out_dim
                        ft_out as i32,   // k = in_dim
                        self.ws.combined_sorted.cu_deviceptr() as *const f32,
                        self.l1_shared_weight.cu_deviceptr() as *const f32,
                        self.ws.l1_shared_out.cu_deviceptr() as *mut f32,
                    )?;
                }
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: bias_add_per_row,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(padded_b * l1_out),
                        args: [
                            slice(self.l1_shared_bias),
                            slice_mut(self.ws.l1_shared_out),
                            padded_b as u32, l1_out as u32
                        ]
                    }
                }?;

                prof_tick!("fwd_l1_shared");

                // Preserve (bucket product + bucket bias) + (shared product + shared bias).
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: elementwise_add,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(padded_b * l1_out),
                        args: [
                            slice(self.ws.l1_bucket_sorted),
                            slice(self.ws.l1_shared_out),
                            slice_mut(self.ws.l1_total_sorted),
                            (padded_b * l1_out) as u32
                        ]
                    }
                }?;
            }
            // Only real rows scatter the completed sum back to original order.
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: inverse_permute_rows_f32,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(padded_b * l1_out),
                    args: [
                        slice(self.ws.l1_total_sorted),
                        slice(self.ws.bucket_perm_dev),
                        slice_mut(self.ws.l1_total),
                        padded_b as u32, l1_out as u32
                    ]
                }
            }?;
        }

        #[cfg(feature = "native")]
        if dense_qat {
            self.qat_dense_forward(1, b)?;
        }
        #[cfg(feature = "native")]
        if context.fused_tail {
            self.launch_fused_tail(context, batch.per_pos_norm)?;
            context.profile_tick(&self.stream, "fused_tail")?;
            return Ok(None);
        }
        if self.ws.head == LayerStackHead::DenseConcat {
            self.dense_concat_activations(b, false)?;
        } else if dense_qat {
            #[cfg(feature = "native")]
            self.qat_activations(1, b)?;
        } else {
            // -- Forward step 7: slice l1_total → l1_main (B × l1_effective) + l1_skip (B × L1_SKIP) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: slice_extract_2d,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.l1_total),
                        slice_mut(self.ws.l1_main),
                        b_u32, l1_out as u32, 0_u32, l1_effective as u32
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: slice_extract_2d,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * L1_SKIP),
                    args: [
                        slice(self.ws.l1_total),
                        slice_mut(self.ws.l1_skip),
                        b_u32, l1_out as u32, l1_effective as u32, L1_SKIP as u32
                    ]
                }
            }?;

            // -- Forward step 8: l1_sqr = l1_main^2 * scale (B × l1_effective) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: abs_pow2_scale_fwd,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.l1_main),
                        slice_mut(self.ws.l1_sqr),
                        L1_SQR_SCALE,
                        (b * l1_effective) as u32
                    ]
                }
            }?;

            // -- Forward step 9: l2_pre = concat(l1_sqr, l1_main) (B × l2_in) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: concat_l1sqr_main_fwd,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_in),
                    args: [
                        slice(self.ws.l1_sqr),
                        slice(self.ws.l1_main),
                        slice_mut(self.ws.l2_pre),
                        b_u32, l1_effective as u32, l1_effective as u32
                    ]
                }
            }?;

            // -- Forward step 10: l2_input = CReLU(l2_pre) (B × l2_in) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: crelu_fwd,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_in),
                    args: [
                        slice(self.ws.l2_pre),
                        slice_mut(self.ws.l2_input),
                        (b * l2_in) as u32
                    ]
                }
            }?;
        }
        prof_tick!("fwd_L1tail");

        if !dense_qat {
            // -- Forward step 11: L2 per-bucket dense → l2_dense_out (B × l2_out) --
            let (l2_forward_w, l2_forward_b) = self
                .stack_shared_delta
                .as_ref()
                .map_or((&self.l2_w, &self.l2_b), |f| {
                    (&f.l2.folded_w, &f.l2.folded_b)
                });
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: dense_mm_fwd_bucket,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_out),
                    args: [
                        slice(self.ws.l2_input),
                        slice(l2_forward_w),
                        slice(l2_forward_b),
                        slice(self.ws.bucket_idx_dev),
                        slice_mut(self.ws.l2_dense_out),
                        b_u32, l2_in as u32, l2_out as u32, self.num_buckets as u32
                    ]
                }
            }?;
        }
        #[cfg(feature = "native")]
        if dense_qat {
            self.qat_dense_forward(2, b)?;
        }
        if self.ws.head == LayerStackHead::DenseConcat {
            self.dense_concat_activations(b, true)?;
        } else if dense_qat {
            #[cfg(feature = "native")]
            self.qat_activations(2, b)?;
        } else {
            // -- Forward step 12: l2_acted = CReLU(l2_dense_out) (B × l2_out) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: crelu_fwd,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_out),
                    args: [
                        slice(self.ws.l2_dense_out),
                        slice_mut(self.ws.l2_acted),
                        (b * l2_out) as u32
                    ]
                }
            }?;
        }

        prof_tick!("fwd_L2");

        if !dense_qat {
            // -- Forward step 13: L3 per-bucket dense → l3_out (B × 1) --
            let (l3_forward_w, l3_forward_b) = self
                .stack_shared_delta
                .as_ref()
                .map_or((&self.l3_w, &self.l3_b), |f| {
                    (&f.l3.folded_w, &f.l3.folded_b)
                });
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: dense_mm_fwd_bucket,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b),
                    args: [
                        slice(self.ws.l2_acted),
                        slice(l3_forward_w),
                        slice(l3_forward_b),
                        slice(self.ws.bucket_idx_dev),
                        slice_mut(self.ws.l3_out),
                        b_u32, self.ws.l3_in() as u32, 1_u32, self.num_buckets as u32
                    ]
                }
            }?;
        }
        #[cfg(feature = "native")]
        if dense_qat {
            self.qat_dense_forward(3, b)?;
        }
        if self.ws.head == LayerStackHead::DenseConcat {
            self.dense_concat_output(b)?;
        } else if dense_qat {
            #[cfg(feature = "native")]
            self.qat_activations(3, b)?;
        } else {
            // -- Forward step 14: net_output = l3_out + l1_skip (B × 1) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: elementwise_add,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b),
                    args: [
                        slice(self.ws.l3_out),
                        slice(self.ws.l1_skip),
                        slice_mut(self.ws.net_output),
                        b_u32
                    ]
                }
            }?;
        }

        // -- Forward step 14.5 (optional): PSQT shortcut を net_output に in-place 加算 --
        // 各 thread が 1 batch の delta を計算して `net_output[b] += 0.5*(stm-nstm)`。
        // factorizer 有効時は畳み込み済み comb (`psqt.w_fold`、base 形状) を読む
        // (sparse path は base 次元、`ws.ft_in` / `ws.max_active` は base のまま)。
        if let Some(psqt) = self.psqt.as_ref() {
            let psqt_fwd = psqt.w_fold.as_ref().unwrap_or(&psqt.w);
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: psqt_diff_sparse_fwd_inplace,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b),
                    args: [
                        slice(psqt_fwd),
                        slice(self.ws.stm_idx_dev),
                        slice(self.ws.nstm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice(self.ws.bucket_idx_dev),
                        slice_mut(self.ws.net_output),
                        b_u32, self.ws.max_active as u32, self.num_buckets as u32, self.ws.ft_in as u32
                    ]
                }
            }?;
        }

        // rescore の forward_step: loss kernel を launch せず `net_output` だけを
        // 同期読み出しして early return する (score / wdl 入力は損失計算にしか
        // 使われないため、リスコアでは読まれない)。
        if forward_output {
            let mut net_output = self.ws.net_output.to_host_vec(&self.stream)?;
            net_output.truncate(b);
            prof_tick!("forward_output_io");
            return Ok(Some(StepOutput {
                loss: 0.0,
                net_output,
            }));
        }

        // -- Forward step 15: loss kernel → dy_net_output + loss_acc --
        // `LossKind::Sigmoid` → `loss_wdl` (plain sigmoid-MSE)、`LossKind::Wrm` →
        // `loss_wrm` (win-rate-model loss)。
        match loss {
            LossKind::Sigmoid { scale } => {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: loss_wdl,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(b),
                        args: [
                            slice(self.ws.net_output),
                            slice(self.ws.score_dev),
                            slice(self.ws.wdl_dev),
                            batch.per_pos_norm,
                            slice_mut(self.ws.dy_net_output),
                            slice(self.loss_acc),
                            wdl_lambda.lambda, wdl_lambda.sample_std,
                            wdl_lambda.sample_key, wdl_lambda.clamp as u32, scale, self.wdl_ignore_draws as u32, b_u32
                        ]
                    }
                }?;
            }
            LossKind::Wrm {
                nnue2score,
                in_scaling,
                in_offset,
                target_offset,
                target_scaling,
                pow_exp,
                qp_asymmetry,
                weight_boost_w1,
                weight_boost_w2,
            } => {
                // extended (nnue-pytorch 一般化) loss は Σw 正規化を要するので、先に
                // wrm_weight_sum で Σw を確定させる。既定の拡張パラメータでは二乗誤差に
                // 帰着し weight_sum を launch せず bit-identical 経路を通す。
                let extended = loss.wrm_extended();
                if extended {
                    self.launch_wrm_weight_sum(loss, b)?;
                }
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: loss_wrm,
                        stream: self.stream,
                        module: self.module,
                        config: cfg_1d(b),
                        args: [
                            slice(self.ws.net_output),
                            slice(self.ws.score_dev),
                            slice(self.ws.wdl_dev),
                            batch.per_pos_norm,
                            slice_mut(self.ws.dy_net_output),
                            slice(self.loss_acc),
                            wdl_lambda.lambda, wdl_lambda.sample_std,
                            wdl_lambda.sample_key, wdl_lambda.clamp as u32, nnue2score, in_scaling, in_offset,
                            target_offset, target_scaling,
                            pow_exp, qp_asymmetry, weight_boost_w1, weight_boost_w2,
                            slice(self.weight_sum_acc),
                            if extended { 1_u32 } else { 0_u32 },
                            self.wdl_ignore_draws as u32,
                            b_u32
                        ]
                    }
                }?;
            }
        }
        prof_tick!("forward");

        // held-out validation: backward / optimizer をスキップし、loss kernel が
        // 書いた `loss_acc` (batch の Σ err²) と `net_output` (position ごとの net
        // 出力) を同期読み出しして early return する。weight も optimizer state も
        // 更新しない。`net_output` workspace は固定 batch 容量で確保されているため
        // 有効 position 数 `b` で truncate する。`to_host_vec` は内部で
        // `stream.synchronize` するので forward kernel 完了後の値が読める。
        if validate {
            let loss = self.loss_acc.to_host_vec(&self.stream)?[0];
            let mut net_output = self.ws.net_output.to_host_vec(&self.stream)?;
            net_output.truncate(b);
            prof_tick!("validate_io");
            return Ok(Some(StepOutput { loss, net_output }));
        }

        Ok(None)
    }

    /// Σw of a WRM loss with a weight boost, asymmetry or exponent. The loss kernels divide by it.
    fn launch_wrm_weight_sum(
        &self,
        loss: LossKind,
        batch: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let LossKind::Wrm {
            target_offset,
            target_scaling,
            weight_boost_w1,
            weight_boost_w2,
            ..
        } = loss
        else {
            return Ok(());
        };
        unsafe {
            // SAFETY: the scores cover `batch` rows, and the sum was cleared for this step.
            cuda_launch! {
                kernel: wrm_weight_sum,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(batch),
                args: [
                    slice(self.ws.score_dev),
                    slice(self.weight_sum_acc),
                    weight_boost_w1, weight_boost_w2,
                    target_offset, target_scaling, batch as u32
                ]
            }
        }?;
        Ok(())
    }

    fn backward(
        &mut self,
        context: &mut StepContext<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let StepContext {
            b,
            b_u32,
            shared_from_buckets,
            fused_tail,
            ..
        } = *context;

        // ===== BACKWARD =====
        // 全 *_grad buffer を 0 で reset (atomic accumulate semantic に従う kernel が
        // 多い、また overwrite kernel も in-place 安全のため統一)。再 alloc せず
        // `memset_async(0)` で既存 buffer を reset (`ft_w_grad` だけで ~450MB の
        // `cudaMalloc`/`cudaFree` を毎 step 走らせるのを避けるため)。
        // `dl1_total` も `slice_scatter_2d` の host 契約 (「dst を 0 初期化」) を守るため reset。
        // ft_w_grad の memset_zero は意図的に省略している: phase D iter 0 (stm) の
        // `gather_and_sum_per_feature_overwrite` が実 block の全 (feature, ri) cell
        // を sum (off_start==off_end の時も sum=0) で書き切り、factorizer の仮想
        // block も `ft_reduce_virtual_grad` が overwrite で書き切るため、ここで
        // 450MB を reset するのは無意味 (毎 step の no-op を排除する論理整理)。
        // fused FT optimizer が消費する step では batch に出る行だけを書き、残りの行は
        // fused kernel が勾配 0 として扱う (`ft_active_rows`)。
        memset_zero(&self.stream, &self.ft_b_grad)?;
        memset_zero(&self.stream, &self.l1_w_grad)?;
        memset_zero(&self.stream, &self.l1_b_grad)?;
        if !shared_from_buckets {
            memset_zero(&self.stream, &self.l1_shared_weight_grad)?;
            memset_zero(&self.stream, &self.l1_shared_bias_grad)?;
        }
        if !fused_tail {
            memset_zero(&self.stream, &self.l2_w_grad)?;
            memset_zero(&self.stream, &self.l2_b_grad)?;
            memset_zero(&self.stream, &self.l3_w_grad)?;
            memset_zero(&self.stream, &self.l3_b_grad)?;
            memset_zero(&self.stream, &self.ws.dl1_total)?;
        }
        if let Some(psqt) = self.psqt.as_ref().filter(|_| !self.freeze_ft) {
            memset_zero(&self.stream, &psqt.w_grad)?;
        }
        context.profile_tick(&self.stream, "bwd_reset")?;

        // -- Backward 14.5 reverse (optional): PSQT shortcut --
        // forward の `net_output += psqt_delta` は加算なので、`dpsqt_delta = dnet`。
        // 1 thread = (b, ni) で psqt_w_grad に atomic add する (memset 済の前提)。
        // 同 dnet を後続 bwd_L3 もそのまま読むので、本 kernel は dnet を destructive
        // に変更しない (read-only access)。
        if let Some(psqt) = self.psqt.as_ref().filter(|_| !self.freeze_ft) {
            let max_active = self.ws.max_active;
            let ft_in_u = self.ws.ft_in as u32;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: psqt_diff_sparse_bwd,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * max_active),
                    args: [
                        slice(self.ws.dy_net_output),
                        slice(self.ws.stm_idx_dev),
                        slice(self.ws.nstm_idx_dev),
                        slice(self.ws.nnz_dev),
                        slice(self.ws.bucket_idx_dev),
                        slice(psqt.w_grad),
                        b_u32, max_active as u32, self.num_buckets as u32, ft_in_u
                    ]
                }
            }?;
            // factorizer 有効時: psqt_diff_sparse_bwd は実 block (base 行) のみ atomic
            // add した。仮想行の grad を同 piece-input ordinal の実行 grad 和で埋める (FT と
            // 同じ `ft_reduce_virtual_grad` を「列 = num_buckets」で再利用、overwrite)。
            if self.feature_set.ft_factorize() {
                let pi = self.feature_set.piece_inputs();
                // PSQT は threat と排他なので psqt_w に threat 行は無く、縮約
                // 範囲 = 仮想 offset = base_ft_in (= ft_in_u と一致)。
                let base_ft_in = self.feature_set.base_ft_in();
                let ft_bounds = ft_factorize_host::ft_bounds(base_ft_in, base_ft_in);
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ft_reduce_virtual_grad,
                        stream: self.stream, module: self.module,
                        config: cfg_1d(pi * self.num_buckets),
                        args: [
                            slice(psqt.w_grad),
                            slice(self.empty_threat_pair_starts),
                            ft_bounds, self.num_buckets as u32, pi as u32,
                            ft_factorize_host::kernel_pack(1, FT_FACTORIZE_BASE)
                        ]
                    }
                }?;
            }
            context.profile_tick(&self.stream, "bwd_psqt")?;
        }

        if !fused_tail {
            self.backward_tail(context)?;
        }
        self.backward_from_l1(context)
    }

    /// Gradients of L3 and L2, and `dl1_total` from the output gradient.
    fn backward_tail(
        &mut self,
        context: &mut StepContext<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let StepContext {
            b,
            b_u32,
            l1_out,
            l1_effective,
            l2_in,
            l2_out,
            padded_b,
            ..
        } = *context;

        // -- Backward 14 reverse: dy_net_output が dl3_out と dl1_skip 両方の grad --
        // (elementwise_add 逆: dl3_out = dy, dl1_skip = dy、両者同じ buffer を直接渡せばよい)

        // -- Backward 13 reverse: L3 per-bucket dense grad --
        let l3_backward_w = self
            .stack_shared_delta
            .as_ref()
            .map_or(&self.l3_w, |f| &f.l3.folded_w);
        let l3_in = self.ws.l3_in();
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: dense_mm_bwd_input_bucket,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(b * l3_in),
                args: [
                    slice(self.ws.dy_net_output),
                    slice(l3_backward_w),
                    slice(self.ws.bucket_idx_dev),
                    slice_mut(self.ws.dl2_acted),
                    b_u32, l3_in as u32, 1_u32, self.num_buckets as u32
                ]
            }
        }?;
        if l3_in > 256 {
            let (chunks, row_shift) = self.bucket_weight_grad_chunks(b_u32, padded_b, 256);
            // SAFETY: the forward sort initializes the real rows and the gradient grid covers L3.
            unsafe {
                cuda_launch! {
                    kernel: dense_mm_bwd_weight_bucket_grid_l2,
                    stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (l3_in.div_ceil(256) as u32, chunks, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.l2_acted), slice(self.ws.dy_net_output),
                        slice(self.ws.bucket_perm_dev), slice(self.ws.bucket_offsets_dev),
                        slice(self.ws.bucket_counts_dev), slice_mut(self.l3_w_grad),
                        row_shift, l3_in as u32, 1_u32, self.num_buckets as u32
                    ]
                }
            }?;
        } else {
            // Each column uses a power of two row lanes for the shared-memory reduction.
            let mut l3_lanes = 1_usize;
            while l3_lanes * 2 * l3_in <= 256 {
                l3_lanes *= 2;
            }
            let l3_block = (l3_lanes * l3_in) as u32;
            let (chunks, row_shift) = self.bucket_weight_grad_chunks(b_u32, padded_b, l3_block);
            unsafe {
                // SAFETY: The forward sort initialized all permutation entries within each
                // real segment. The input and gradient buffers stay live on this stream.
                cuda_launch! {
                    kernel: dense_mm_bwd_weight_bucket_grid_l3,
                    stream: self.stream,
                    module: self.module,
                    config: LaunchConfig {
                        grid_dim: (chunks, 1, 1),
                        block_dim: (l3_block, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.l2_acted),
                        slice(self.ws.dy_net_output),
                        slice(self.ws.bucket_perm_dev),
                        slice(self.ws.bucket_offsets_dev),
                        slice(self.ws.bucket_counts_dev),
                        slice(self.l3_w_grad),
                        row_shift, l3_in as u32, self.num_buckets as u32
                    ]
                }
            }?;
        }
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: bias_grad_bucket,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(b),
                args: [
                    slice(self.ws.dy_net_output),
                    slice(self.ws.bucket_idx_dev),
                    slice(self.l3_b_grad),
                    b_u32, 1_u32, self.num_buckets as u32
                ]
            }
        }?;

        if let Some(f) = self.stack_shared_delta.as_mut() {
            unsafe {
                cuda_launch! {
                    kernel: stack_shared_delta_reduce_grad,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(l3_in),
                    args: [
                        slice(self.l3_w_grad), slice_mut(f.l3.w_grad),
                        self.num_buckets as u32, l3_in as u32
                    ]
                }
            }?;
            unsafe {
                cuda_launch! {
                    kernel: stack_shared_delta_reduce_grad,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(1),
                    args: [
                        slice(self.l3_b_grad), slice_mut(f.l3.b_grad),
                        self.num_buckets as u32, 1_u32
                    ]
                }
            }?;
        }

        context.profile_tick(&self.stream, "bwd_L3")?;

        if self.ws.head == LayerStackHead::DenseConcat {
            // SAFETY: each thread writes one L2 gradient from its own row of the L3 input gradient.
            unsafe {
                cuda_launch! {
                    kernel: dense_concat_l2_grad, stream: self.stream, module: self.module,
                    config: cfg_1d(b * l2_out),
                    args: [
                        slice(self.ws.l2_dense_out), slice(self.ws.dl2_acted),
                        slice_mut(self.ws.dl2_out), b_u32, l1_out as u32, l2_out as u32, L1_SQR_SCALE
                    ]
                }
            }?;
        } else {
            // -- Backward 12 reverse: crelu_grad on l2_dense_out --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: crelu_grad,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_out),
                    args: [
                        slice(self.ws.l2_dense_out),
                        slice(self.ws.dl2_acted),
                        slice_mut(self.ws.dl2_out),
                        (b * l2_out) as u32
                    ]
                }
            }?;
        }

        // -- Backward 11 reverse: L2 per-bucket dense grad --
        let l2_backward_w = self
            .stack_shared_delta
            .as_ref()
            .map_or(&self.l2_w, |f| &f.l2.folded_w);
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: dense_mm_bwd_input_bucket,
                stream: self.stream,
                module: self.module,
                config: cfg_1d(b * l2_in),
                args: [
                    slice(self.ws.dl2_out),
                    slice(l2_backward_w),
                    slice(self.ws.bucket_idx_dev),
                    slice_mut(self.ws.dl2_input),
                    b_u32, l2_in as u32, l2_out as u32, self.num_buckets as u32
                ]
            }
        }?;
        let (chunks, row_shift) = self.bucket_weight_grad_chunks(b_u32, padded_b, 256);
        unsafe {
            // SAFETY: The forward sort initialized all permutation entries within each
            // real segment. The input and gradient buffers stay live on this stream.
            cuda_launch! {
                kernel: dense_mm_bwd_weight_bucket_grid_l2,
                stream: self.stream,
                module: self.module,
                config: LaunchConfig {
                    grid_dim: (
                        (l2_out * l2_in).div_ceil(256) as u32,
                        chunks,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [
                    slice(self.ws.l2_input),
                    slice(self.ws.dl2_out),
                    slice(self.ws.bucket_perm_dev),
                    slice(self.ws.bucket_offsets_dev),
                    slice(self.ws.bucket_counts_dev),
                    slice(self.l2_w_grad),
                    row_shift, l2_in as u32, l2_out as u32, self.num_buckets as u32
                ]
            }
        }?;
        // L2 bias backward (sorted): dl2_out を bucket_perm_dev で gather → dl2_out_sorted、
        // 1 block = sorted batch の連続 16 行の per-block shared-mem reduce で global atomic を
        // 削減する。fwd_L1 で構築済の bucket_perm_dev / bucket_idx_sorted_dev を再利用。
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: permute_rows_f32,
                stream: self.stream, module: self.module,
                config: cfg_1d(padded_b * l2_out),
                args: [
                    slice(self.ws.dl2_out),
                    slice(self.ws.bucket_perm_dev),
                    slice_mut(self.ws.dl2_out_sorted),
                    padded_b as u32, l2_out as u32
                ]
            }
        }?;
        // bias_grad_bucket_shared_sorted は 1 thread = 1 output 列で block_dim.x 未満の
        // output 列しか処理しない。block_dim.x (256) >= output_dimension を保証する。
        debug_assert!(
            l2_out <= 256,
            "bias_grad_bucket_shared_sorted requires block_dim.x >= output_dimension"
        );
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: bias_grad_bucket_shared_sorted,
                stream: self.stream,
                module: self.module,
                config: LaunchConfig {
                    grid_dim: ((padded_b / 16) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [
                    slice(self.ws.dl2_out_sorted),
                    slice(self.ws.bucket_idx_sorted_dev),
                    slice(self.l2_b_grad),
                    padded_b as u32, l2_out as u32, self.num_buckets as u32
                ]
            }
        }?;

        if let Some(f) = self.stack_shared_delta.as_mut() {
            let l2_group_len = l2_out * l2_in;
            unsafe {
                cuda_launch! {
                    kernel: stack_shared_delta_reduce_grad,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(l2_group_len),
                    args: [
                        slice(self.l2_w_grad), slice_mut(f.l2.w_grad),
                        self.num_buckets as u32, l2_group_len as u32
                    ]
                }
            }?;
            unsafe {
                cuda_launch! {
                    kernel: stack_shared_delta_reduce_grad,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(l2_out),
                    args: [
                        slice(self.l2_b_grad), slice_mut(f.l2.b_grad),
                        self.num_buckets as u32, l2_out as u32
                    ]
                }
            }?;
        }

        context.profile_tick(&self.stream, "bwd_L2")?;

        if self.ws.head == LayerStackHead::DenseConcat {
            // SAFETY: both activation gradient rows and the skip gradient cover this batch.
            unsafe {
                cuda_launch! {
                    kernel: dense_concat_l1_grad, stream: self.stream, module: self.module,
                    config: cfg_1d(b * l1_out),
                    args: [
                        slice(self.ws.l1_total), slice(self.ws.dl2_input),
                        slice(self.ws.dl2_acted), slice(self.ws.dy_net_output),
                        slice_mut(self.ws.dl1_total), b_u32, l1_out as u32,
                        self.ws.l3_in() as u32, L1_SQR_SCALE
                    ]
                }
            }?;
        } else {
            // -- Backward 10 reverse: crelu_grad on l2_pre --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: crelu_grad,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l2_in),
                    args: [
                        slice(self.ws.l2_pre),
                        slice(self.ws.dl2_input),
                        slice_mut(self.ws.dl2_pre),
                        (b * l2_in) as u32
                    ]
                }
            }?;

            // -- Backward 9 reverse: split dl2_pre → dl1_sqr + dl1_main_from_concat (各 l1_effective) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: concat_l1sqr_main_grad,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.dl2_pre),
                        slice_mut(self.ws.dl1_sqr),
                        slice_mut(self.ws.dl1_main_from_concat),
                        b_u32, l1_effective as u32
                    ]
                }
            }?;

            // -- Backward 8 reverse: abs_pow2_scale_grad (l1_sqr 経由の grad) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: abs_pow2_scale_grad,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.l1_main),
                        slice(self.ws.dl1_sqr),
                        slice_mut(self.ws.dl1_main_from_sqr),
                        L1_SQR_SCALE,
                        (b * l1_effective) as u32
                    ]
                }
            }?;

            // -- Combine dl1_main = dl1_main_from_concat + dl1_main_from_sqr --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: elementwise_add,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.dl1_main_from_concat),
                        slice(self.ws.dl1_main_from_sqr),
                        slice_mut(self.ws.dl1_main),
                        (b * l1_effective) as u32
                    ]
                }
            }?;

            // -- Backward 7 reverse: assemble dl1_total from dl1_main (offset 0) +
            //    dl1_skip = dy_net_output (offset l1_effective) --
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: slice_scatter_2d,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_effective),
                    args: [
                        slice(self.ws.dl1_main),
                        slice_mut(self.ws.dl1_total),
                        b_u32, l1_effective as u32, l1_out as u32, 0_u32
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: slice_scatter_2d,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * L1_SKIP),
                    args: [
                        slice(self.ws.dy_net_output),
                        slice_mut(self.ws.dl1_total),
                        b_u32, L1_SKIP as u32, l1_out as u32, l1_effective as u32
                    ]
                }
            }?;
        }
        Ok(())
    }

    /// Gradients of L1 and the feature transformer from `dl1_total`.
    fn backward_from_l1(
        &mut self,
        context: &mut StepContext<'_>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
        let StepContext {
            loss: _,
            profile_step,
            b,
            b_u32,
            ft_out,
            l1_out,
            n_out_tiles,
            padded_b,
            bucket_segments,
            shared_from_buckets,
            ..
        } = *context;
        let prof_t0 = &mut *context.prof_t0;

        macro_rules! prof_tick {
            ($label:expr) => {
                if profile_step {
                    self.stream.synchronize()?;
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[step-profile] {:<10} {:8.3} ms",
                        $label,
                        now.duration_since(*prof_t0).as_secs_f64() * 1000.0
                    );
                    *prof_t0 = now;
                }
            };
        }

        // -- Backward 6 reverse: dl1_total を bucket 層と L1 shared 層の両方の grad にそのまま流す --

        prof_tick!("bwd_L1eff");

        // -- Backward 5 reverse: L1 shared dense grad --
        // L1 shared input bwd: `dcombined[b][i] = sum_o dl1_total[b][o] * l1_shared_weight[i][o]`
        // (in_dim=ft_out, out_dim=l1_out)。`self.tf32` で cuBLAS Sgemm (X @ Y^T、beta=0
        // overwrite) と手書き tiled kernel を分岐する。手書き kernel の block は 256 thread で、
        // native は 16 batch × 64 in_dim の tile (`dense_mm_bwd_input_tiled_wide`、1 thread 4 cell、
        // grid=batch/16 × in_dim/64)、cuda-oxide / oxide-parity は 16 batch × 16 in_dim の tile
        // (`dense_mm_bwd_input_tiled`、grid=batch/16 × in_dim/16)。out_dim は reduction 軸で
        // kernel 内のループで消化するため grid に現れない。
        debug_assert!(b.is_multiple_of(16) && ft_out.is_multiple_of(16));
        if self.freeze_ft || l1_input_gradient_fused(self.ws.l1_out) {
            // `ft_post_grad_from_l1*` recomputes this product per FT column.
        } else if shared_from_buckets {
            // FT activation kernels add both buffers, even after a batch with invalid buckets.
            memset_zero(&self.stream, &self.ws.dcombined_from_l1_shared)?;
        } else if self.tf32 {
            // C[b, ft_out] = dl1_total[b, l1_out] @ l1_shared_weight[ft_out, l1_out]^T (reduce 軸 l1_out)。
            // SAFETY: dl1_total / l1_shared_weight / dcombined_from_l1_shared は cudaMalloc 由来、長さは arch
            // 上 invariant (`dl1_total.len() == b*l1_out`、`l1_shared_weight.len() == ft_out*l1_out`、
            // `dcombined_from_l1_shared.len() == b*ft_out`)、`self.cublas` は `self.stream` に bind
            // 済で同 stream 内 in-order 実行。beta=0 overwrite は手書き kernel の write
            // semantics (`*dx = acc`) と一致。
            unsafe {
                self.cublas.sgemm_x_yt_rowmajor(
                    b_u32 as i32,  // m = batch
                    ft_out as i32, // n = in_dim
                    l1_out as i32, // k = out_dim (reduce)
                    self.ws.dl1_total.cu_deviceptr() as *const f32,
                    self.l1_shared_weight.cu_deviceptr() as *const f32,
                    self.ws.dcombined_from_l1_shared.cu_deviceptr() as *mut f32,
                )?;
            }
        } else {
            #[cfg(feature = "native")]
            self.launch_l1_shared_bwd_input_wide(b, &self.ws.dcombined_from_l1_shared)?;
            #[cfg(not(feature = "native"))]
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: dense_mm_bwd_input_tiled,
                    stream: self.stream,
                    module: self.module,
                    config: LaunchConfig {
                        grid_dim: (((b / 16) * (ft_out / 16)) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.dl1_total),
                        slice(self.l1_shared_weight),
                        slice_mut(self.ws.dcombined_from_l1_shared),
                        b_u32, ft_out as u32, l1_out as u32
                    ]
                }
            }?;
        }
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: permute_rows_f32,
                stream: self.stream, module: self.module,
                config: cfg_1d(padded_b * l1_out),
                args: [
                    slice(self.ws.dl1_total),
                    slice(self.ws.bucket_perm_dev),
                    slice_mut(self.ws.dl1_total_sorted),
                    padded_b as u32, l1_out as u32
                ]
            }
        }?;
        if !shared_from_buckets {
            // SAFETY: sorted inputs and gradients span padded_b rows; padding inputs are finite and
            // padding gradients are zero. cuBLAS uses the same stream as their producers.
            unsafe {
                self.cublas.sgemm_xt_y_rowmajor(
                    ft_out as i32,   // m = in_dim
                    l1_out as i32,   // n = out_dim
                    padded_b as i32, // k = sorted batch
                    self.ws.combined_sorted.cu_deviceptr() as *const f32,
                    self.ws.dl1_total_sorted.cu_deviceptr() as *const f32,
                    self.l1_shared_weight_grad.cu_deviceptr() as *mut f32,
                )?;
            }
            // L1 shared bias backward。cuda-oxide 版は 256 要素固定 shared array + 先頭 out_dim thread の
            // 初期化 / flush で block_dim.x (256) >= out_dim (= l1_out) を前提にする。native CUDA C++
            // 版は batch * out_dim を 1D launch し `i % out_dim` へ直接 global atomicAdd するため
            // block 幅には依存しない。共有 launch site なので厳しい方 (cuda-oxide の shared array 容量)
            // に合わせて l1_out <= 256 を検査する。起動時 CLI も l1_out <= 256 を保証する。
            debug_assert!(
                l1_out <= 256,
                "bias_grad_l1_shared requires block_dim.x >= output_dimension"
            );
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: bias_grad_l1_shared,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * l1_out),
                    args: [
                        slice(self.ws.dl1_total),
                        slice(self.l1_shared_bias_grad),
                        b_u32, l1_out as u32
                    ]
                }
            }?;
        }
        prof_tick!("bwd_l1_shared");

        // -- Backward 4 reverse: L1 per-bucket dense grad (weight → input、sorted layout)。
        //    combined_sorted / bucket_offsets_dev / bucket_idx_sorted_dev は fwd_L1 で構築済。
        debug_assert!(
            ft_out.is_multiple_of(16)
                && self.num_buckets <= MAX_SUPPORTED_NUM_BUCKETS
                && b.is_multiple_of(16)
        );
        // L1 weight backward: `grad_w[g][o][i] = Σ_{b∈g} dl1_total_sorted[b][o] * combined_sorted[b][i]`。
        // `self.tf32` で per-bucket cuBLAS Sgemm (X^T @ Y) と手書き tiled kernel を分岐する。
        // 手書き kernel は split-K atomic accumulate なので l1_w_grad の事前 0 化 (step 頭の
        // memset) が前提。cuBLAS は beta=0 で slab を overwrite するため空 bucket の slab は
        // 事前 0 のまま残る (skip される)。
        #[cfg(feature = "native")]
        let from_levels = self.l1_grad_from_levels(shared_from_buckets);
        #[cfg(not(feature = "native"))]
        let from_levels = false;
        if from_levels {
            #[cfg(feature = "native")]
            self.launch_l1_weight_grad_from_levels(padded_b)?;
        } else if self.tf32 {
            let segs = bucket_segments;
            let dl1_base = self.ws.dl1_total_sorted.cu_deviceptr() as *const f32;
            let combined_base = self.ws.combined_sorted.cu_deviceptr() as *const f32;
            let grad_base = self.l1_w_grad.cu_deviceptr() as *mut f32;
            for (g, &(row0, m)) in segs.iter().enumerate().take(self.num_buckets) {
                if m == 0 {
                    continue;
                }
                let row0 = row0 as usize;
                // C[l1_out, ft_out] = dl1_total_sorted[row0.., l1_out]^T @ combined_sorted[row0.., ft_out]
                // (reduce 軸 = bucket g の row 数)。grad_w[g] は `[l1_out, ft_out]` row-major で
                // offset `g * l1_out * ft_out`。beta=0 overwrite。
                // SAFETY: 全 pointer は cudaMalloc 由来の base + element offset で、offset は
                // real row / grad slab の範囲内 (row0 + m <= padded_b、g < num_buckets)。
                // `self.cublas` は `self.stream` に bind 済で同 stream 内 in-order 実行。
                unsafe {
                    self.cublas.sgemm_xt_y_rowmajor(
                        l1_out as i32, // m = out_dim
                        ft_out as i32, // n = in_dim
                        m as i32,      // k = rows in bucket g (reduce)
                        dl1_base.add(row0 * l1_out),
                        combined_base.add(row0 * ft_out),
                        grad_base.add(g * l1_out * ft_out),
                    )?;
                }
            }
        } else {
            // 各 block は uniform-by-construction で 1 bucket の slice のみ accumulate。grid_x は
            // in-tile (`ft_out/16`) と out-tile (`n_out_tiles`) を畳んだ 1 軸、grid_y は split-K、
            // grid_z は bucket。
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: dense_mm_bwd_weight_bucket_tiled_l1_sorted,
                    stream: self.stream,
                    module: self.module,
                    config: LaunchConfig {
                        grid_dim: (((ft_out / 16) * n_out_tiles) as u32, 8, self.num_buckets as u32),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.combined_sorted),
                        slice(self.ws.dl1_total_sorted),
                        slice(self.ws.bucket_offsets_dev),
                        slice(self.l1_w_grad),
                        padded_b as u32, ft_out as u32, l1_out as u32, self.num_buckets as u32
                    ]
                }
            }?;
        }
        prof_tick!("bwd_L1_wB");
        // Dense QAT already folds the shared weights into the temporary bucket slabs.
        let input_weights = if shared_from_buckets
            && !self.qat_active()
            && !l1_input_gradient_fused(l1_out)
            && !self.freeze_ft
        {
            &self.l1_effective_params.as_ref().unwrap().w
        } else {
            &self.l1_w
        };
        // L1 input backward: `dx[b][i] = Σ_o dl1_total_sorted[b][o] * w[bucket][o][i]`。
        // `self.tf32` で per-bucket cuBLAS Sgemm (matmul のみ、beta=0) と手書き tiled kernel を
        // 分岐する。手書き kernel は sorted dx を別 buffer に出さず bucket_perm で original order
        // へ直接 scatter する融合版。cuBLAS 経路は sorted dx を dcombined_from_l1_sorted に出す。
        // cuBLAS の sorted dx は inverse_permute で original order へ戻してから ft_post が読む。
        // padding 行 (perm=-1) はどちらも読まれず、real row は perm の単射ですべて covered。
        if self.freeze_ft || l1_input_gradient_fused(self.ws.l1_out) {
            // `ft_post_grad_from_l1*` recomputes this product per FT column.
        } else if self.tf32 {
            if self.l1_effective_params.is_some() && !shared_from_buckets {
                // Invalid rows have inverse-permutation destinations but no GEMM to overwrite stale dx.
                memset_zero(&self.stream, &self.ws.dcombined_from_l1_sorted)?;
            }
            let segs = bucket_segments;
            let dl1_base = self.ws.dl1_total_sorted.cu_deviceptr() as *const f32;
            let l1w_base = input_weights.cu_deviceptr() as *const f32;
            let dx_base = self.ws.dcombined_from_l1_sorted.cu_deviceptr() as *mut f32;
            for (g, &(row0, m)) in segs.iter().enumerate().take(self.num_buckets) {
                if m == 0 {
                    continue;
                }
                let row0 = row0 as usize;
                // C[m, ft_out] = dl1_total_sorted[row0.., l1_out] @ l1_w[g][l1_out, ft_out]
                // (reduce 軸 l1_out)。w[g] は `[l1_out, ft_out]` row-major で offset
                // `g * l1_out * ft_out`。beta=0 overwrite (real row のみ書き、padding 行は未書き)。
                // SAFETY: 全 pointer は cudaMalloc 由来の base + element offset で、offset は
                // real row / weight slab の範囲内 (row0 + m <= padded_b、g < num_buckets)。
                // `self.cublas` は `self.stream` に bind 済で同 stream 内 in-order 実行。
                unsafe {
                    self.cublas.sgemm_fwd_rowmajor(
                        m as i32,      // rows in bucket g
                        ft_out as i32, // n = in_dim
                        l1_out as i32, // k = out_dim (reduce)
                        dl1_base.add(row0 * l1_out),
                        l1w_base.add(g * l1_out * ft_out),
                        dx_base.add(row0 * ft_out),
                    )?;
                }
            }
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: inverse_permute_rows_f32,
                    stream: self.stream, module: self.module,
                    config: cfg_1d(padded_b * ft_out),
                    args: [
                        slice(self.ws.dcombined_from_l1_sorted),
                        slice(self.ws.bucket_perm_dev),
                        slice_mut(self.ws.dcombined_from_l1),
                        padded_b as u32, ft_out as u32
                    ]
                }
            }?;
        } else {
            // 手書き融合 kernel: 16-row tile あたり w[bucket] を 1 回 shared load して L2 trip を
            // 削減、dx を bucket_perm で original order へ直接 scatter。grid = (in-tile = ft_out/16,
            // batch-tile = padded_b/16)。
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: dense_mm_bwd_input_bucket_tiled_sorted_scatter,
                    stream: self.stream,
                    module: self.module,
                    config: LaunchConfig {
                        grid_dim: ((ft_out / 16) as u32, (padded_b / 16) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.dl1_total_sorted),
                        slice(input_weights),
                        slice(self.ws.bucket_idx_sorted_dev),
                        slice(self.ws.bucket_perm_dev),
                        slice_mut(self.ws.dcombined_from_l1),
                        padded_b as u32, ft_out as u32, l1_out as u32, self.num_buckets as u32
                    ]
                }
            }?;
        }
        prof_tick!("bwd_L1_inB");
        // L1 bias backward (sorted): 1 block = sorted batch の連続 16 行の per-block
        // shared-mem reduce で global atomic 数を削減する。dl1_total_sorted /
        // bucket_idx_sorted_dev は同 step 内で構築済 (fwd_L1 と L1 shared の wgrad 前の permute)。
        // 1 thread = 1 output 列なので block_dim.x (256) >= output_dimension を保証する。
        debug_assert!(
            l1_out <= 256,
            "bias_grad_bucket_shared_sorted requires block_dim.x >= output_dimension"
        );
        unsafe {
            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
            // stream の完了を待つ同期点まで生存する device allocation。
            cuda_launch! {
                kernel: bias_grad_bucket_shared_sorted,
                stream: self.stream,
                module: self.module,
                config: LaunchConfig {
                    grid_dim: ((padded_b / 16) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                },
                args: [
                    slice(self.ws.dl1_total_sorted),
                    slice(self.ws.bucket_idx_sorted_dev),
                    slice(self.l1_b_grad),
                    padded_b as u32, l1_out as u32, self.num_buckets as u32
                ]
            }
        }?;

        if shared_from_buckets {
            // SAFETY: one thread per input-major shared weight reads the corresponding
            // output-major cell in every slab. The first l1_out threads also own the biases.
            unsafe {
                cuda_launch! {
                    kernel: l1_reduce_bucket_grads, stream: self.stream, module: self.module,
                    config: cfg_1d(ft_out * l1_out),
                    args: [slice(self.l1_w_grad), slice(self.l1_b_grad),
                        slice_mut(self.l1_shared_weight_grad), slice_mut(self.l1_shared_bias_grad),
                        ft_out as u32, l1_out as u32, self.num_buckets as u32]
                }
            }?;
        }
        prof_tick!("bwd_L1");
        if self.freeze_ft {
            return Ok(());
        }

        // dft (FT activation gradient) FP16 化の loss scaling 係数。dft ∝ 1/batch なので
        // batch 比例にして batch 非依存に f16 域へ載せる ([`FT_DFT_FP16_BASE_SCALE`])。
        // grad kernel が `* dft_scale` で書き、gather kernel が `* dft_inv_scale` で戻す。
        let dft_scale = FT_DFT_FP16_BASE_SCALE * (b as f32);
        let dft_inv_scale = 1.0_f32 / dft_scale;

        // -- Backward 3 reverse: ft_post_perspective_grad fused × 2 (stm, nstm) --
        // `dy = dcombined_from_l1 + dcombined_from_l1_shared` を fused kernel が in-register
        // で計算、合算済 buffer の materialize と read-back の DRAM roundtrip を避ける。
        // `ft_fp16_out` 時は forward activation `ft_*_out` を f16 で読み、dft 出力も f16
        // で書く版 (`ft_post_perspective_grad_fused_fp16`)。`d_combined_*` / `ft_b` /
        // `ft_b_grad` は両 path とも f32。stm: d_combined_offset = 0、nstm: = ft_out/2。
        // native backend (L1 出力 64 以下) は L1 入力勾配を buffer に置かず、勾配 kernel が
        // `dl1_total_sorted` と L1 重みからその場で計算する。
        #[cfg(feature = "native")]
        let u8_activation = self.u8_activation();
        #[cfg(not(feature = "native"))]
        let u8_activation = false;
        if l1_input_gradient_fused(self.ws.l1_out) {
            #[cfg(feature = "native")]
            {
                self.draw_kept_rows(b, dft_scale)?;
                self.launch_ft_post_grad_from_l1(b, dft_scale)?;
            }
        } else if u8_activation {
            #[cfg(feature = "native")]
            self.launch_ft_post_grad_u8(b, dft_scale)?;
        } else if self.ft_fp16_out {
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: ft_post_perspective_grad_fused_fp16,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 2),
                    args: [
                        slice(self.ws.dcombined_from_l1),
                        slice(self.ws.dcombined_from_l1_shared),
                        slice(self.ws.ft_stm_out_h.as_ref()
                            .expect("ft_stm_out_h is Some when ft_fp16_out is enabled")),
                        slice(ft_bias),
                        slice_mut(self.ws.dft_stm_out_h.as_mut()
                            .expect("dft_stm_out_h is Some when ft_fp16_out is enabled")),
                        slice(self.ft_b_grad),
                        slice(self.fp16_clamp_counter),
                        b_u32, ft_out as u32, 0_u32, ft_out as u32, self.ft_post_scale(),
                        dft_scale
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: ft_post_perspective_grad_fused_fp16,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 2),
                    args: [
                        slice(self.ws.dcombined_from_l1),
                        slice(self.ws.dcombined_from_l1_shared),
                        slice(self.ws.ft_nstm_out_h.as_ref()
                            .expect("ft_nstm_out_h is Some when ft_fp16_out is enabled")),
                        slice(ft_bias),
                        slice_mut(self.ws.dft_nstm_out_h.as_mut()
                            .expect("dft_nstm_out_h is Some when ft_fp16_out is enabled")),
                        slice(self.ft_b_grad),
                        slice(self.fp16_clamp_counter),
                        b_u32, ft_out as u32, (ft_out / 2) as u32, ft_out as u32, self.ft_post_scale(),
                        dft_scale
                    ]
                }
            }?;
            // dft FP16 書き込みを行った要素数。stm + nstm の 2 launch × `b * ft_out / 2`
            // thread × 2 element/thread (pair_a + pair_b) = `2 * b * ft_out` 要素/step。
            self.fp16_clamp_elems_written = self
                .fp16_clamp_elems_written
                .saturating_add(2_u64 * b as u64 * ft_out as u64);
        } else {
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: ft_post_perspective_grad_fused,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 2),
                    args: [
                        slice(self.ws.dcombined_from_l1),
                        slice(self.ws.dcombined_from_l1_shared),
                        slice(self.ws.ft_stm_out),
                        slice(ft_bias),
                        slice_mut(self.ws.dft_stm_out),
                        slice(self.ft_b_grad),
                        b_u32, ft_out as u32, 0_u32, ft_out as u32, self.ft_post_scale()
                    ]
                }
            }?;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: ft_post_perspective_grad_fused,
                    stream: self.stream,
                    module: self.module,
                    config: cfg_1d(b * ft_out / 2),
                    args: [
                        slice(self.ws.dcombined_from_l1),
                        slice(self.ws.dcombined_from_l1_shared),
                        slice(self.ws.ft_nstm_out),
                        slice(ft_bias),
                        slice_mut(self.ws.dft_nstm_out),
                        slice(self.ft_b_grad),
                        b_u32, ft_out as u32, (ft_out / 2) as u32, ft_out as u32, self.ft_post_scale()
                    ]
                }
            }?;
        }

        #[cfg(feature = "native")]
        if self.king_aux_weight > 0.0 {
            let ft_bias = self.ft_b_qat.as_ref().unwrap_or(&self.ft_b);
            let sample = self
                .king_aux_sample
                .as_ref()
                .filter(|_| self.king_aux_ratios.is_none());
            let main_bias = sample
                .map(|_| self.ft_b_grad.to_host_vec(&self.stream))
                .transpose()?;
            let errors = self
                .king_aux_errors
                .as_ref()
                .map_or(0, DeviceBuffer::cu_deviceptr);
            macro_rules! add_king_gradient {
                ($indices:expr, $output:expr, $gradient:expr, $scale:expr, $offset:expr) => {
                    // SAFETY: both output buffers have b rows of ft_out columns.
                    // The scale selects their validated storage type.
                    unsafe {
                        cuda_launch! {
                            kernel: ft_king_aux_gradient, stream: self.stream, module: self.module,
                            config: cfg_1d(b),
                            args: [slice($indices), slice(self.ws.nnz_dev), slice($output), slice(ft_bias),
                                   slice_mut($gradient), slice(self.ft_b_grad), slice(self.fp16_clamp_counter),
                                   b_u32, self.ws.max_active as u32, ft_out as u32, self.king_aux_weight, $scale,
                                   errors, sample.map_or(0, |buffer| buffer.cu_deviceptr() + $offset)]
                        }
                    }?
                };
            }
            if self.ft_fp16_out {
                add_king_gradient!(
                    self.ws.stm_idx_dev,
                    self.ws.ft_stm_out_h.as_ref().expect("FP16 FT outputs"),
                    self.ws.dft_stm_out_h.as_mut().expect("FP16 FT gradients"),
                    dft_scale,
                    0
                );
                add_king_gradient!(
                    self.ws.nstm_idx_dev,
                    self.ws.ft_nstm_out_h.as_ref().expect("FP16 FT outputs"),
                    self.ws.dft_nstm_out_h.as_mut().expect("FP16 FT gradients"),
                    dft_scale,
                    (b * 6 * std::mem::size_of::<f32>()) as u64
                );
                self.fp16_clamp_elems_written =
                    self.fp16_clamp_elems_written.saturating_add(6 * b as u64);
            } else {
                add_king_gradient!(
                    self.ws.stm_idx_dev,
                    self.ws.ft_stm_out,
                    self.ws.dft_stm_out,
                    0.0_f32,
                    0
                );
                add_king_gradient!(
                    self.ws.nstm_idx_dev,
                    self.ws.ft_nstm_out,
                    self.ws.dft_nstm_out,
                    0.0_f32,
                    (b * 6 * std::mem::size_of::<f32>()) as u64
                );
            }
            if let (Some(sample), Some(main_bias)) = (sample, main_bias) {
                self.king_aux_ratios = Some(self.measure_king_aux_ratios(b, &main_bias, sample)?);
            }
        }
        prof_tick!("bwd_ftpost");

        self.gather_ft_gradients(b, dft_inv_scale, profile_step, prof_t0)?;
        prof_tick!("bwd_ftbwd");

        #[cfg(feature = "native")]
        if self
            .precision_diagnostic
            .as_ref()
            .is_some_and(|d| d.steps.contains(&(self.step_count + 1)))
        {
            self.precision_snapshot(false)?;
        }

        Ok(())
    }

    fn gather_ft_gradients(
        &mut self,
        b: usize,
        dft_inv_scale: f32,
        profile_step: bool,
        prof_t0: &mut std::time::Instant,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let b_u32 = b as u32;
        let ft_out = self.ws.ft_out;
        macro_rules! prof_tick {
            ($label:expr) => {
                if profile_step {
                    self.stream.synchronize()?;
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[step-profile] {:<10} {:8.3} ms",
                        $label,
                        now.duration_since(*prof_t0).as_secs_f64() * 1000.0
                    );
                    *prof_t0 = now;
                }
            };
        }

        // -- Backward 1+2 reverse: sparse_ft_backward × 2 を inverse-index pipeline で実装。
        // 各 (b, ri) thread が直接 38 atomic add する素朴版は atomic contention で memory
        // bandwidth が飽和するため、phase A (count) → B (prefix sum) → C (scatter) →
        // D (per-feature gather+sum) の inverse-index 構成にして atomic を D だけに局所化する。
        // STM gather は利用する各行を初期化し、NSTM gather は同じ行に加算する。
        // dense gather 経路では未使用行も STM が 0 で埋める。
        // `gout` (dft) は phase D でのみ使うため loop は idx_dev のみで回し、phase D で
        // iter_idx に対応する dft buffer を選ぶ (`ft_fp16_out` 時は f16 版)。
        // feature set 依存の次元を loop 前に読み出す (per-iter の field 借用を避ける)。
        // factorizer 有効時も本 pipeline は実 block (base `ft_in`) のみを扱い、仮想
        // block は loop 後の `ft_reduce_virtual_grad` が実 block の縮約で埋める。
        let ft_in = self.ws.ft_in;
        let max_active = self.ws.max_active;
        // When the fused FT optimizer consumes this gradient, rows no position uses are neither
        // written here nor read there (they take a zero gradient); every other consumer needs
        // the full overwrite.
        #[cfg(feature = "native")]
        if let Some(sampling) = self.sampling.as_ref().filter(|_| self.kept_rows.is_none()) {
            sampling.draw(self, b)?;
            self.begin_dense_rows(b)?;
        }
        #[cfg(feature = "native")]
        self.pack_int8_gradient(b)?;
        #[cfg(feature = "native")]
        let active_rows_only = self.ft_fused_optimizer_applies(self.step_count + 1);
        #[cfg(not(feature = "native"))]
        let active_rows_only = false;
        #[cfg(feature = "native")]
        {
            self.ft_grad_active_rows_only = active_rows_only;
            if active_rows_only {
                memset_zero(&self.stream, &self.ws.ft_active_rows)?;
            }
        }
        #[cfg(feature = "native")]
        let interleaved = self.stm_index.as_ref().filter(|_| active_rows_only);
        // The interleaved gather runs once both indices exist, so counting their references can
        // mark the rows. The other gathers need the rows of both sides before the second index.
        #[cfg(feature = "native")]
        let mark_while_counting = interleaved.is_some();
        #[cfg(feature = "native")]
        if active_rows_only && !mark_while_counting {
            self.mark_ft_active_rows(b)?;
        }
        #[cfg(feature = "native")]
        let tiled = self.sampling.is_none()
            && self.ft_gradient_tiles_supported
            && ft_gradient_tiles_dispatch(
                self.feature_set,
                b,
                ft_out,
                self.ft_fp16_out,
                self.ws.ft_tile_masks.len(),
            );
        #[cfg(feature = "native")]
        if tiled {
            memset_zero(&self.stream, &self.ft_w_grad)?;
        }
        for (iter_idx, idx_dev) in [&self.ws.stm_idx_dev, &self.ws.nstm_idx_dev]
            .into_iter()
            .enumerate()
        {
            #[cfg(feature = "native")]
            if tiled {
                self.launch_ft_gradient_tiles(b, iter_idx)?;
                continue;
            }
            let (offsets, positions) = (&self.ws.feat_offsets, &self.ws.feat_positions);
            #[cfg(feature = "native")]
            let (offsets, positions) = match (interleaved, iter_idx) {
                (Some(stm), 0) => (&stm.offsets, &stm.positions),
                _ => (offsets, positions),
            };
            // A: feat_counts ← 0
            memset_zero(&self.stream, &self.ws.feat_counts)?;
            memset_zero(&self.stream, &self.ws.feat_write_ctr)?;
            #[cfg(feature = "native")]
            let counts = self.gather_counts();
            #[cfg(not(feature = "native"))]
            let counts = &self.ws.nnz_dev;
            prof_tick!("phA_reset");
            #[cfg(feature = "native")]
            let paired = self.pair_rows.as_ref();
            #[cfg(feature = "native")]
            let idx_dev = if let Some(plan) = paired {
                plan.count(
                    &self.stream,
                    &self.module,
                    idx_dev,
                    counts,
                    &self.ws.feat_counts,
                    b,
                )?;
                &plan.indices
            } else if let Some(dense) = &self.dense_rows {
                self.split_dense_rows(dense, iter_idx, idx_dev, b, mark_while_counting)?;
                &dense.lists[iter_idx]
            } else if mark_while_counting {
                // SAFETY: the mask and the counts have one entry per real row.
                unsafe {
                    cuda_launch! {
                        kernel: count_and_mark_features, stream: self.stream, module: self.module,
                        config: cfg_active_features(b, max_active),
                        args: [slice(idx_dev), slice(counts), slice(self.ws.feat_counts),
                               slice(self.ws.ft_active_rows), b_u32, max_active as u32, ft_in as u32]
                    }
                }?;
                idx_dev
            } else {
                idx_dev
            };
            let index_rows = self.ws.feat_counts.len();
            #[cfg(feature = "native")]
            let counted = self.dense_rows.is_some() || mark_while_counting;
            #[cfg(not(feature = "native"))]
            let counted = false;
            if index_rows == ft_in && !counted {
                // A: build_feature_counts
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: build_feature_counts,
                        stream: self.stream, module: self.module,
                        config: cfg_active_features(b, max_active),
                        args: [
                            slice(idx_dev),
                            slice(counts),
                            slice(self.ws.feat_counts),
                            b_u32, max_active as u32, ft_in as u32
                        ]
                    }
                }?;
            }
            prof_tick!("phA_count");
            // B: feat_counts の exclusive prefix sum (multi-block scan で全 SM を使う)。
            // 単一 block scan は 1 SM 律速 (ft_in ≈ 73K-138K で大半 idle) のため 3 段に分割。
            let prefix_blocks = index_rows.div_ceil(1024) as u32;
            // level 1: 各 block が連続 1024 要素を block-local scan、block 総和を emit。
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: prefix_sum_block_local,
                    stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (prefix_blocks, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.feat_counts),
                        slice(offsets),
                        slice(self.ws.feat_block_sums),
                        index_rows as u32
                    ]
                }
            }?;
            // level 2: block 総和列 (prefix_blocks ≲ 135 要素) を単一 block で scan。
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: exclusive_prefix_sum_small,
                    stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(self.ws.feat_block_sums),
                        slice(self.ws.feat_block_offsets),
                        prefix_blocks
                    ]
                }
            }?;
            // level 3: block-local offsets へ block offset を加算 + offsets[n]=total。
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: prefix_sum_add_block_offset,
                    stream: self.stream, module: self.module,
                    config: LaunchConfig {
                        grid_dim: (prefix_blocks, 1, 1),
                        block_dim: (1024, 1, 1),
                        shared_mem_bytes: 0,
                    },
                    args: [
                        slice(offsets),
                        slice(self.ws.feat_block_offsets),
                        index_rows as u32,
                        prefix_blocks
                    ]
                }
            }?;
            prof_tick!("phB_psum");
            // C: scatter_positions
            #[cfg(feature = "native")]
            let slots = self.kept_rows.as_ref().map(|kept| &kept.slots);
            #[cfg(feature = "native")]
            if let Some(slots) = slots {
                // SAFETY: the filtered counts leave only kept positions, which have a slot.
                unsafe {
                    cuda_launch! {
                        kernel: scatter_slots,
                        stream: self.stream, module: self.module,
                        config: cfg_active_features(b, max_active),
                        args: [slice(idx_dev), slice(counts), slice(offsets),
                               slice(self.ws.feat_write_ctr), slice(positions), slice(slots),
                               b_u32, max_active as u32, index_rows as u32]
                    }
                }?;
            }
            #[cfg(feature = "native")]
            let scattered = slots.is_some();
            #[cfg(not(feature = "native"))]
            let scattered = false;
            if !scattered {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: scatter_positions,
                        stream: self.stream, module: self.module,
                        config: cfg_active_features(b, max_active),
                        args: [
                            slice(idx_dev),
                            slice(counts),
                            slice(offsets),
                            slice(self.ws.feat_write_ctr),
                            slice(positions),
                            b_u32, max_active as u32, index_rows as u32
                        ]
                    }
                }?;
            }
            prof_tick!("phC_scat");
            #[cfg(feature = "native")]
            if let Some(stm) = interleaved {
                if let (1, Some(int8)) = (iter_idx, &self.int8_gradient) {
                    self.launch_int8_gather(int8, stm, dft_inv_scale)?;
                    prof_tick!("phD_interleaved");
                } else if iter_idx == 1 && self.partial_gather == PartialGather::InterleavedTile {
                    self.launch_ft_gather_interleaved_tile(stm, dft_inv_scale)?;
                    prof_tick!("phD_interleaved");
                } else if iter_idx == 1 {
                    let config = partial_ft_gather_row_config(
                        self.feature_set.piece_rows(),
                        self.feature_set.threat_dims(),
                        ft_out,
                        self.feature_set.threat_width(ft_out),
                    )?;
                    let stm_grad = self
                        .ws
                        .dft_stm_out_h
                        .as_ref()
                        .expect("FP16 gradients allocated");
                    let nstm_grad = self
                        .ws
                        .dft_nstm_out_h
                        .as_ref()
                        .expect("FP16 gradients allocated");
                    // SAFETY: both indices address the same batch. The row grid owns aligned
                    // column pairs in the real block and the mask covers both perspectives.
                    if let Some(sampling) = &self.sampling {
                        unsafe {
                            if let Some(window_rows) = self.ft_window_rows() {
                                cuda_launch! {
                                    kernel: ft_sampled_gather_interleaved_window,
                                    stream: self.stream, module: self.module, config: config,
                                    args: [slice(stm_grad), slice(stm.positions), slice(stm.offsets),
                                           slice(nstm_grad), slice(positions), slice(offsets),
                                           slice(self.ft_w_grad), slice(self.partial_ft_shape), dft_inv_scale,
                                           slice(self.ws.ft_active_rows), slice(self.gradient_row_factors(sampling)),
                                           slice(window_rows)]
                                }
                            } else {
                                cuda_launch! {
                                    kernel: ft_sampled_gather_interleaved,
                                    stream: self.stream, module: self.module, config: config,
                                    args: [slice(stm_grad), slice(stm.positions), slice(stm.offsets),
                                           slice(nstm_grad), slice(positions), slice(offsets),
                                           slice(self.ft_w_grad), slice(self.partial_ft_shape), dft_inv_scale,
                                           slice(self.ws.ft_active_rows), slice(self.gradient_row_factors(sampling))]
                                }
                            }
                        }?;
                    } else {
                        unsafe {
                            cuda_launch! {
                                kernel: partial_ft_gather_fp16_pairs_active_interleaved,
                                stream: self.stream, module: self.module, config: config,
                                args: [slice(stm_grad), slice(stm.positions), slice(stm.offsets),
                                       slice(nstm_grad), slice(positions), slice(offsets),
                                       slice(self.ft_w_grad), slice(self.partial_ft_shape), dft_inv_scale,
                                       slice(self.ws.ft_active_rows)]
                            }
                        }?;
                    }
                    prof_tick!("phD_interleaved");
                }
                continue;
            }
            // D: gather_and_sum_per_feature。1 thread = 1 feature の 1 列 (native の f16 は
            // 隣接 2 列、`ft_gather_launch_config`)。
            // 1 回目 (stm) は overwrite、2 回目 (nstm) は stm の結果に加算。
            // overwrite kernel が全 cell (`active_rows_only` 時は active 行の全 cell) を
            // 書き切るため grad_w の host 事前 memset は不要。nstm 側が足す行は必ず active。
            #[cfg(feature = "native")]
            if let Some(sampling) = &self.sampling {
                sampling.gather(
                    self,
                    iter_idx,
                    dft_inv_scale,
                    active_rows_only,
                    self.ft_window_rows(),
                )?;
                if iter_idx == 0 {
                    prof_tick!("phD_stm");
                } else {
                    prof_tick!("phD_nstm");
                }
                continue;
            }
            let d_config = ft_gather_launch_config(ft_in, ft_out, self.ft_fp16_out);
            // iter 0 = stm (dft_stm_out / overwrite)、iter 1 = nstm (dft_nstm_out / add)。
            // `ft_fp16_out` 時は dft が f16 なので f16 入力版の gather kernel を使う。
            if self.packed_rows() {
                self.launch_partial_ft_gather(iter_idx, dft_inv_scale, active_rows_only)?;
                #[cfg(feature = "native")]
                if let Some(plan) = paired {
                    let gradient = if iter_idx == 0 {
                        &self.ws.dft_stm_out_h
                    } else {
                        &self.ws.dft_nstm_out_h
                    };
                    plan.gather(
                        &self.stream,
                        &self.module,
                        gradient.as_ref().expect("FP16 gradients allocated"),
                        (&self.ws.feat_positions, &self.ws.feat_offsets),
                        &self.ft_w_grad,
                        dft_inv_scale,
                    )?;
                }
            } else if iter_idx == 0 {
                if active_rows_only {
                    #[cfg(feature = "native")]
                    self.launch_ft_stm_gather_active(d_config, dft_inv_scale)?;
                } else if self.ft_fp16_out {
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                            kernel: gather_and_sum_per_feature_overwrite_fp16,
                            stream: self.stream, module: self.module,
                            config: d_config,
                            args: [
                                slice(self.ws.dft_stm_out_h.as_ref()
                                    .expect("dft_stm_out_h is Some when ft_fp16_out is enabled")),
                                slice(self.ws.feat_positions),
                                slice(self.ws.feat_offsets),
                                slice(self.ft_w_grad),
                                ft_in as u32, ft_out as u32, dft_inv_scale
                            ]
                        }
                    }?;
                } else {
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                            kernel: gather_and_sum_per_feature_overwrite,
                            stream: self.stream, module: self.module,
                            config: d_config,
                            args: [
                                slice(self.ws.dft_stm_out),
                                slice(self.ws.feat_positions),
                                slice(self.ws.feat_offsets),
                                slice(self.ft_w_grad),
                                ft_in as u32, ft_out as u32
                            ]
                        }
                    }?;
                }
                // P-obs: phD iter 0 (stm overwrite) を独立計測する。`prof_tick!` は
                // stream.synchronize を打つので、これが無いと前 iter の compute が次
                // tick (phA_reset iter 1) に流れ込んで観測上 phA_reset が肥大化する。
                prof_tick!("phD_stm");
            } else {
                if self.ft_fp16_out {
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                            kernel: gather_and_sum_per_feature_add_fp16,
                            stream: self.stream, module: self.module,
                            config: d_config,
                            args: [
                                slice(self.ws.dft_nstm_out_h.as_ref()
                                    .expect("dft_nstm_out_h is Some when ft_fp16_out is enabled")),
                                slice(self.ws.feat_positions),
                                slice(self.ws.feat_offsets),
                                slice(self.ft_w_grad),
                                ft_in as u32, ft_out as u32, dft_inv_scale
                            ]
                        }
                    }?;
                } else {
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                            kernel: gather_and_sum_per_feature_add,
                            stream: self.stream, module: self.module,
                            config: d_config,
                            args: [
                                slice(self.ws.dft_nstm_out),
                                slice(self.ws.feat_positions),
                                slice(self.ws.feat_offsets),
                                slice(self.ft_w_grad),
                                ft_in as u32, ft_out as u32
                            ]
                        }
                    }?;
                }
                prof_tick!("phD_nstm");
            }
        }
        #[cfg(feature = "native")]
        self.add_dense_rows(dft_inv_scale)?;
        #[cfg(feature = "native")]
        if !self.end_window_gradient()? {
            return Ok(());
        }
        self.reduce_ft_factor_gradients(active_rows_only)
    }

    /// factorizer: piece-input 仮想行は base 実行の勾配和、threat-pair 仮想行は
    /// 同じ pair に属する threat 実行の勾配和で埋める。stm / nstm 両方の gather が
    /// 実 block を確定させた後に 1 launch で仮想 block を埋める。
    fn reduce_ft_factor_gradients(
        &mut self,
        active_rows_only: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ft_out = self.ws.ft_out;
        if self.feature_set.ft_factorize() {
            if self.packed_rows() && self.feature_set.threat_dims() != 0 {
                let n = self.feature_set.train_ft_weight_len(ft_out)
                    - self.feature_set.ft_weight_len(ft_out);
                #[cfg(feature = "native")]
                let columns4 = ft_out.is_multiple_of(4)
                    && self.feature_set.threat_width(ft_out).is_multiple_of(4);
                #[cfg(feature = "native")]
                if active_rows_only && columns4 {
                    // The scheduled reduction also sums the pair rows.
                    let pairs_scheduled = self
                        .threat_squares
                        .as_ref()
                        .is_some_and(|squares| squares.scheduled.is_some());
                    let pairs = self.feature_set.threat_factorize_pair_count();
                    let piece_rows = self.feature_set.ft_factorize_virtual_rows() - pairs;
                    let n = piece_rows * ft_out
                        + if pairs_scheduled {
                            0
                        } else {
                            pairs * self.feature_set.threat_width(ft_out)
                        };
                    // SAFETY: threads write disjoint virtual cells and the mask covers all real
                    // features. Both row strides are multiples of four, so vectors stay in one row.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_reduce_active_columns4, stream: self.stream, module: self.module,
                            config: cfg_partial_ft_1d(n / 4),
                            args: [slice_mut(self.ft_w_grad), slice(self.threat_pair_starts),
                                   slice(self.partial_ft_shape), slice(self.ws.ft_active_rows), n as u64]
                        }
                    }?;
                }
                #[cfg(feature = "native")]
                if active_rows_only && !columns4 {
                    // SAFETY: threads write disjoint virtual cells and the mask covers all real features.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_reduce_active, stream: self.stream, module: self.module,
                            config: cfg_partial_ft_1d(n),
                            args: [slice_mut(self.ft_w_grad), slice(self.threat_pair_starts),
                                   slice(self.partial_ft_shape), slice(self.ws.ft_active_rows)]
                        }
                    }?;
                }
                if !active_rows_only {
                    // SAFETY: threads write disjoint virtual cells and read only real gradient cells.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_reduce, stream: self.stream, module: self.module,
                            config: cfg_partial_ft_1d(n),
                            args: [slice_mut(self.ft_w_grad), slice(self.threat_pair_starts),
                                   slice(self.partial_ft_shape)]
                        }
                    }?;
                }
                #[cfg(feature = "native")]
                if let Some(squares) = &self.threat_squares {
                    self.launch_partial_ft_reduce_squares(squares, active_rows_only)?;
                }
                #[cfg(feature = "native")]
                if let Some(regions) = &self.king_regions {
                    let n = self.feature_set.king_region_factor_rows() * ft_out;
                    // SAFETY: CSR members index only real piece rows. Each thread writes
                    // one cell of the disjoint region-gradient block.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_reduce_king_regions, stream: self.stream, module: self.module,
                            config: cfg_partial_ft_1d(n),
                            args: [slice_mut(self.ft_w_grad), slice(regions.offsets), slice(regions.members),
                                   self.king_region_base() as u64, n as u64, ft_out as u32,
                                   slice(self.ws.ft_active_rows), u32::from(active_rows_only)]
                        }
                    }?;
                }
            } else if active_rows_only {
                #[cfg(feature = "native")]
                self.launch_ft_reduce_active(ft_out)?;
            } else {
                ft_factorize_host::launch_ft_reduce(
                    &self.stream,
                    &self.module,
                    &self.feature_set,
                    ft_out,
                    &self.ft_w_grad,
                    &self.threat_pair_starts,
                )?;
            }
        }
        Ok(())
    }

    fn optimizer_step(
        &mut self,
        context: &mut StepContext<'_>,
    ) -> Result<StepOutput, Box<dyn std::error::Error>> {
        let StepContext {
            lr,
            profile_step,
            ft_out,
            l1_out,
            l2_in,
            l2_out,
            ..
        } = *context;
        let prof_t0 = &mut *context.prof_t0;
        let ft_w_n = self.feature_set.train_ft_weight_len(ft_out);
        let ft_b_n = ft_out;
        let l1_w_n = self.num_buckets * l1_out * ft_out;
        let l1_b_n = self.num_buckets * l1_out;
        let l1_shared_weight_n = ft_out * l1_out;
        let l1_shared_bias_n = l1_out;
        let l2_w_n = self.num_buckets * l2_out * l2_in;
        let l2_b_n = self.num_buckets * l2_out;
        let l3_in = self.ws.l3_in();
        let l3_w_n = self.num_buckets * l3_in;
        let l3_b_n = self.num_buckets;

        macro_rules! prof_tick {
            ($label:expr) => {
                if profile_step {
                    self.stream.synchronize()?;
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[step-profile] {:<10} {:8.3} ms",
                        $label,
                        now.duration_since(*prof_t0).as_secs_f64() * 1000.0
                    );
                    *prof_t0 = now;
                }
            };
        }

        // Precision diagnostics are keyed by the step count after the increment.
        #[cfg(feature = "native")]
        let ft_fused = self.ft_fused_optimizer_applies(self.step_count + 1);
        #[cfg(not(feature = "native"))]
        let ft_fused = false;
        // The batched update applies norm-loss, RAdam and lookahead of the nine groups that every
        // network has at once below. PSQT and the shared L2 / L3 parts keep their own launches.
        #[cfg(feature = "native")]
        let batch_dense = self.dense_optimizer.is_some();
        #[cfg(not(feature = "native"))]
        let batch_dense = false;
        let (ft_wd, ft_lr) = self.optim_groups.effective(OptimGroupKind::Ft, lr);
        let ft_lr = if !self.freeze_ft && !ft_fused {
            let mult = self
                .optim_groups
                .uniform_ft_lr_mult(self.feature_set)
                .ok_or("different FT row learning rates require the fused FT optimizer")?;
            ft_lr * mult
        } else {
            ft_lr
        };
        #[cfg(feature = "native")]
        if !self.freeze_ft && !ft_fused {
            validate_unfused_ft_optimizer_len(ft_w_n)?;
            self.restore_ft_slow()?;
            self.ft_norm_sums_current = false;
        }
        // Only the unfused updates write the mirror, and they cap the FT at a 32-bit length.
        let mirror_qat = if self.freeze_ft || ft_fused {
            0
        } else {
            self.ft_mirror_qat()
        };
        self.step_count += 1;
        #[cfg(feature = "native")]
        if self.ft_grad_active_rows_only && !ft_fused {
            return Err(
                "FT gradient covers only the batch's active rows, but this step does \
                        not use the fused FT optimizer"
                    .into(),
            );
        }

        // QAT restores FP32 masters before entering this method; regularization must
        // update those masters, after the pre-norm-loss diagnostic snapshot.
        // ===== NORM LOSS (per-weight-group L2-norm 正則化、opt-in) =====
        // radam step の **前** に適用する。理由: (1) radam の per-layer clamp が最後の
        // 演算になり clamp 不変条件を保つ、(2) forward 用 FT weight (`ft_w_h` mirror /
        // factorizer の comb) は後続の radam / lookahead (mirror 同時更新) または
        // step 末の fold が master から再同期するので norm loss 側で触る必要がない。
        // 各テンソルで reduce (per-group L2 norm) → apply (補正乗算)
        // の 2 launch。`norm_scratch` は per-group norm の作業領域で、stream 順序に
        // より次テンソルの reduce 前に当該 apply が norm を読み終える。group の
        // (n_groups, group_pitch, elem_stride, group_len) は weight のレイアウトで
        // 決まる (`norm_loss_reduce` doc 参照): dense weight は per-output-neuron
        // (row / strided column)、bias は per-tensor scalar (`n_groups=1`)。PSQT も
        // 同じく per-output-neuron で対象に含める (intended 仕様の全 weight 一様適用)。
        if let Some(nl_factor) = self.norm_loss_factor {
            // FT weight の norm group 行数は train 値 (factorizer 有効時は仮想行込み)。
            let ft_w_rows = self.feature_set.train_ft_in();
            macro_rules! norm_loss_group {
                ($w:expr, $ng:expr, $pitch:expr, $stride:expr, $len:expr) => {{
                    // norm_scratch を sumsq accumulator として使い回すため group ごとに 0 fill
                    // → 2D reduce で atomicAdd → finalize で sqrt → apply。
                    memset_zero(&self.stream, &self.norm_scratch)?;
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                        kernel: norm_loss_reduce,
                        stream: self.stream, module: self.module,
                        config: cfg_norm_loss_reduce($ng, $len),
                        args: [slice($w), slice(self.norm_scratch),
                               ($ng) as u32, ($pitch) as u32, ($stride) as u32, ($len) as u32]
                    }
                    }?;
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                        kernel: norm_loss_finalize,
                        stream: self.stream, module: self.module,
                        config: cfg_1d($ng),
                        args: [slice_mut(self.norm_scratch), ($ng) as u32]
                    }
                    }?;
                    unsafe {
                        // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                        // stream の完了を待つ同期点まで生存する device allocation。
                        cuda_launch! {
                        kernel: norm_loss_apply,
                        stream: self.stream, module: self.module,
                        config: cfg_1d(($ng) * ($len)),
                        args: [slice_mut($w), slice(self.norm_scratch),
                               nl_factor, lr, EPS,
                               ($ng) as u32, ($pitch) as u32, ($stride) as u32, ($len) as u32]
                    }
                    }?;
                }};
            }
            // dense weight: per-output-neuron。FT / L1 shared は [in, out] strided column
            // (pitch=1, stride=out)、L1 / L2 / L3 は [bucket*out, in] contiguous row
            // (pitch=in, stride=1)。FT の group 行数は train 値 — factorizer の
            // 仮想行も同じ正則化 group に含める (king 非依存成分が仮想行へ寄る
            // prior と整合する方向の intended 仕様)。
            if !self.freeze_ft && !ft_fused {
                if self.packed_rows() {
                    self.launch_partial_ft_norms(&self.norm_scratch)?;
                    // SAFETY: each thread updates one parameter using its mapped FT-column norm.
                    unsafe {
                        cuda_launch! {
                            kernel: partial_ft_norm_apply, stream: self.stream, module: self.module, config: cfg_partial_ft_1d(ft_w_n),
                            args: [slice(self.ft_w), slice(self.partial_ft_shape), slice(self.norm_scratch), nl_factor, lr]
                        }
                    }?;
                } else {
                    norm_loss_group!(self.ft_w, ft_out, 1, ft_out, ft_w_rows);
                }
            }
            if !batch_dense {
                norm_loss_group!(self.l1_shared_weight, l1_out, 1, l1_out, ft_out);
                norm_loss_group!(self.l1_w, self.num_buckets * l1_out, ft_out, 1, ft_out);
                norm_loss_group!(self.l2_w, self.num_buckets * l2_out, l2_in, 1, l2_in);
                norm_loss_group!(self.l3_w, self.num_buckets, l3_in, 1, l3_in);
            }
            // PSQT shortcut weight (任意): psqt_w[feat*num_buckets + bucket] を
            // bucket 列ごと (= per-output-neuron) に正規化する (pitch=1 /
            // elem_stride=num_buckets)。行数は FT と同じ train 値 (`ft_w_rows`) —
            // factorizer 有効時はpiece-input 仮想行も同じ group に含める。
            let psqt_num_buckets = self.num_buckets;
            if let Some(psqt) = self.psqt.as_mut().filter(|_| !self.freeze_ft) {
                norm_loss_group!(psqt.w, psqt_num_buckets, 1, psqt_num_buckets, ft_w_rows);
            }
            // bias: per-tensor scalar (テンソル全体で 1 norm、bucket 軸も畳む)。
            if !batch_dense {
                if !self.freeze_ft {
                    norm_loss_group!(self.ft_b, 1, 0, 1, ft_b_n);
                }
                norm_loss_group!(self.l1_b, 1, 0, 1, l1_b_n);
                norm_loss_group!(self.l1_shared_bias, 1, 0, 1, l1_shared_bias_n);
                norm_loss_group!(self.l2_b, 1, 0, 1, l2_b_n);
                norm_loss_group!(self.l3_b, 1, 0, 1, l3_b_n);
            }
            // fused FT path: only the column norms are prepared here; the fused kernel applies
            // the correction element-wise before its RAdam step.
            #[cfg(feature = "native")]
            if ft_fused {
                self.prepare_window_norms(ft_out, lr, nl_factor)?;
            }
            prof_tick!("norm_loss");
        }

        // ===== OPTIMIZER STEP =====
        let lookahead_now =
            self.optimizer.uses_lookahead() && self.step_count.is_multiple_of(RANGER_K);
        let beta1 = self.beta1();
        let (step_size, denom, optimizer_eps, decay_mult) = self.optimizer.kernel_scalars(
            self.step_count,
            beta1,
            BETA2,
            N_SMA_THRESHOLD,
            EPS,
            self.adam_bias_correction,
        );
        let beta2 = self.optimizer.kernel_beta2(BETA2);
        // param-group config を copy で取り出す (`Copy`)。後段の uniform_groups は
        // `&mut self.*` を保持するので、loop 内で `self.optim_groups` を参照すると
        // borrow が衝突する。先に局所へ退避して resolve に使う。
        let optim_groups = self.optim_groups;
        let optimizer = self.optimizer;

        // 10 weight groups × radam_step。FT weight (`ft_w`) の radam は 2 つの opt-in
        // flag で 4 通りに分岐する:
        //  - `--ft-fp16`: FP16 mirror (`ft_w_h`) 同時更新 variant を使い、forward 用
        //    mirror を別 cast kernel 無しで同期する (master FP32 が既に register 上に
        //    あるので half 書き出しのみ追加)。
        //  - `--fp16-opt-state`: m / v を `f16` で読み書きする `*_f16state` variant
        //    (DRAM traffic 半減、scale 付き格納)。
        // 他 9 group は moment が小さく `f16` 化の意味が無いので常に `radam_step`。
        // FT (`ft_w`) は ft param-group の weight_decay と lr (= scheduled_lr ×
        // ft lr_mult) を使う。psqt_w / dense / bias は uniform loop 側で resolve する。
        // factorizer 有効時は mirror 同時更新 variant を使わない: `ft_w_h` は base
        // 形状の comb で train 形状の elementwise step からは書けないため、master
        // のみ更新し step 末の fold が comb を再生成する (`launch_ft_fold`)。
        let ft_factorize = self.feature_set.ft_factorize();
        let ft_wd = optimizer.kernel_weight_decay(ft_wd, beta1) * decay_mult;
        #[cfg(feature = "native")]
        let diagnosed =
            !self.freeze_ft && self.precision_optimizer(ft_lr, step_size, denom, ft_wd, beta1)?;
        #[cfg(not(feature = "native"))]
        let diagnosed = false;
        if ft_fused {
            #[cfg(feature = "native")]
            self.launch_or_defer_ft_update(
                ft_out,
                lr,
                FtFusedStep {
                    lr: ft_lr,
                    step_size,
                    denom,
                    weight_decay: ft_wd,
                    eps: optimizer_eps,
                    beta1,
                    lookahead: lookahead_now,
                },
            )?;
        } else if !self.freeze_ft && !diagnosed {
            match (&mut self.ft_w_m, &mut self.ft_w_v) {
                (MomentBuf::F16(ft_w_m), MomentBuf::F16(ft_w_v)) => {
                    let (mut ft_w_m, mut ft_w_v) = (ft_w_m, ft_w_v);
                    if let Some(mut ft_w_h) = self.ft_w_h.as_mut().filter(|_| !ft_factorize) {
                        unsafe {
                            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                            // stream の完了を待つ同期点まで生存する device allocation。
                            cuda_launch! {
                                kernel: radam_step_f16state_mirror,
                                stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                                args: [slice_mut(self.ft_w), slice_mut(ft_w_m), slice_mut(ft_w_v),
                                       slice_mut(self.ft_w_grad), slice_mut(ft_w_h), ft_lr, step_size, denom,
                                       ft_wd, beta1, beta2, optimizer_eps, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX,
                                       FT_OPT_M_SCALE, FT_OPT_V_SCALE, ft_w_n as u32, mirror_qat]
                            }
                        }?;
                    } else {
                        unsafe {
                            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                            // stream の完了を待つ同期点まで生存する device allocation。
                            cuda_launch! {
                                kernel: radam_step_f16state,
                                stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                                args: [slice_mut(self.ft_w), slice_mut(ft_w_m), slice_mut(ft_w_v),
                                       slice_mut(self.ft_w_grad), ft_lr, step_size, denom,
                                       ft_wd, beta1, beta2, optimizer_eps, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX,
                                       FT_OPT_M_SCALE, FT_OPT_V_SCALE, ft_w_n as u32]
                            }
                        }?;
                    }
                }
                (MomentBuf::F32(ft_w_m), MomentBuf::F32(ft_w_v)) => {
                    let (mut ft_w_m, mut ft_w_v) = (ft_w_m, ft_w_v);
                    if let Some(mut ft_w_h) = self.ft_w_h.as_mut().filter(|_| !ft_factorize) {
                        unsafe {
                            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                            // stream の完了を待つ同期点まで生存する device allocation。
                            cuda_launch! {
                                kernel: radam_step_fp16_mirror,
                                stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                                args: [slice_mut(self.ft_w), slice_mut(ft_w_m), slice_mut(ft_w_v),
                                       slice_mut(self.ft_w_grad), slice_mut(ft_w_h), ft_lr, step_size, denom,
                                       ft_wd, beta1, beta2, optimizer_eps, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX, ft_w_n as u32, mirror_qat]
                            }
                        }?;
                    } else {
                        unsafe {
                            // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                            // stream の完了を待つ同期点まで生存する device allocation。
                            cuda_launch! {
                                kernel: radam_step,
                                stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                                args: [slice_mut(self.ft_w), slice_mut(ft_w_m), slice_mut(ft_w_v),
                                       slice_mut(self.ft_w_grad), ft_lr, step_size, denom, ft_wd, beta1, beta2,
                                       optimizer_eps, W_CLAMP_NONE_MIN, W_CLAMP_NONE_MAX, ft_w_n as u32]
                            }
                        }?;
                    }
                }
                // m / v は同じ flag で `MomentBuf::zeroed` され、load/init でも同期するので
                // 精度が食い違うことはない。
                _ => unreachable!("ft_w m and v moment buffers always share precision"),
            }
        }
        // 一様 (非 FT) weight group を 1 配列に集約し、radam pass / lerp pass をそれぞれ
        // loop 1 本に畳む。各 group は buffer と要素数・clamp だけが異なり、scalar
        // hyperparameter と kernel は共通。FT (`ft_w`) は fp16 / fp16-opt-state で kernel
        // variant が分岐するため上で個別に launch する。always-on の 9 group は stack 上の
        // 固定長 array、任意の psqt は Option で chain し、per-step のヒープ確保を避ける。
        let psqt_enabled = self.psqt.is_some();
        let psqt_n = self.feature_set.train_ft_in() * self.num_buckets;
        let mut uniform_groups: [UniformOptimGroup<'_>; 9] = [
            UniformOptimGroup {
                label: "ft_b",
                kind: OptimGroupKind::Bias,
                weight: &mut self.ft_b,
                m: &mut self.ft_b_m,
                v: &mut self.ft_b_v,
                grad: &mut self.ft_b_grad,
                slow: &mut self.ft_b_slow,
                n: ft_b_n,
                clamp_min: W_CLAMP_NONE_MIN,
                clamp_max: W_CLAMP_NONE_MAX,
            },
            UniformOptimGroup {
                label: "l1_w",
                kind: OptimGroupKind::L1,
                weight: &mut self.l1_w,
                m: &mut self.l1_w_m,
                v: &mut self.l1_w_v,
                grad: &mut self.l1_w_grad,
                slow: &mut self.l1_w_slow,
                n: l1_w_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l1_b",
                kind: OptimGroupKind::Bias,
                weight: &mut self.l1_b,
                m: &mut self.l1_b_m,
                v: &mut self.l1_b_v,
                grad: &mut self.l1_b_grad,
                slow: &mut self.l1_b_slow,
                n: l1_b_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l1_shared_weight",
                kind: OptimGroupKind::L1Shared,
                weight: &mut self.l1_shared_weight,
                m: &mut self.l1_shared_weight_m,
                v: &mut self.l1_shared_weight_v,
                grad: &mut self.l1_shared_weight_grad,
                slow: &mut self.l1_shared_weight_slow,
                n: l1_shared_weight_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l1_shared_bias",
                kind: OptimGroupKind::Bias,
                weight: &mut self.l1_shared_bias,
                m: &mut self.l1_shared_bias_m,
                v: &mut self.l1_shared_bias_v,
                grad: &mut self.l1_shared_bias_grad,
                slow: &mut self.l1_shared_bias_slow,
                n: l1_shared_bias_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l2_w",
                kind: OptimGroupKind::Dense,
                weight: &mut self.l2_w,
                m: &mut self.l2_w_m,
                v: &mut self.l2_w_v,
                grad: &mut self.l2_w_grad,
                slow: &mut self.l2_w_slow,
                n: l2_w_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l2_b",
                kind: OptimGroupKind::Bias,
                weight: &mut self.l2_b,
                m: &mut self.l2_b_m,
                v: &mut self.l2_b_v,
                grad: &mut self.l2_b_grad,
                slow: &mut self.l2_b_slow,
                n: l2_b_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l3_w",
                kind: OptimGroupKind::Dense,
                weight: &mut self.l3_w,
                m: &mut self.l3_w_m,
                v: &mut self.l3_w_v,
                grad: &mut self.l3_w_grad,
                slow: &mut self.l3_w_slow,
                n: l3_w_n,
                clamp_min: W_CLAMP_QUANT_MIN,
                clamp_max: W_CLAMP_QUANT_MAX,
            },
            UniformOptimGroup {
                label: "l3_b",
                kind: OptimGroupKind::Bias,
                weight: &mut self.l3_b,
                m: &mut self.l3_b_m,
                v: &mut self.l3_b_v,
                grad: &mut self.l3_b_grad,
                slow: &mut self.l3_b_slow,
                n: l3_b_n,
                clamp_min: W_CLAMP_NONE_MIN,
                clamp_max: W_CLAMP_NONE_MAX,
            },
        ];
        // PSQT (任意): `m`/`v` は f32 固定 (FP16 mirror なし)、clamp 無し。
        let mut psqt_group: Option<UniformOptimGroup<'_>> = match self.psqt.as_mut() {
            Some(psqt) => Some(UniformOptimGroup {
                label: "psqt_w",
                kind: OptimGroupKind::Ft,
                weight: &mut psqt.w,
                m: &mut psqt.w_m,
                v: &mut psqt.w_v,
                grad: &mut psqt.w_grad,
                slow: &mut psqt.w_slow,
                n: psqt_n,
                clamp_min: W_CLAMP_NONE_MIN,
                clamp_max: W_CLAMP_NONE_MAX,
            }),
            None => None,
        };
        // launch 順 / param-group / clamp が layout 表と一致することを保証。
        debug_assert!(
            uniform_groups
                .iter()
                .chain(psqt_group.iter())
                .map(|g| (g.label, g.kind, g.clamp_min, g.clamp_max))
                .eq(uniform_optim_group_layout(psqt_enabled)),
            "uniform optim group が uniform_optim_group_layout と不一致 (順序 / kind / clamp のドリフト)"
        );
        #[cfg(feature = "native")]
        if let Some(scratch) = self.dense_optimizer.as_mut() {
            let shape = |label: &str, n: usize| {
                let (groups, pitch, stride) = match label {
                    "l1_shared_weight" => (l1_out, 1, l1_out),
                    "l1_w" => (self.num_buckets * l1_out, ft_out, 1),
                    "l2_w" => (self.num_buckets * l2_out, l2_in, 1),
                    "l3_w" => (self.num_buckets, l3_in, 1),
                    _ => (1, 0, 1),
                };
                speed::NormShape {
                    groups,
                    pitch,
                    stride,
                    length: n / groups,
                }
            };
            let tensors = std::array::from_fn(|i| {
                let g = &uniform_groups[i];
                if self.freeze_ft && g.label == "ft_b" {
                    return Default::default();
                }
                let (wd, lr_g) = optim_groups.effective(g.kind, lr);
                let wd = optimizer.kernel_weight_decay(wd, beta1) * decay_mult;
                speed::DenseOptimizerTensor::new(g, shape(g.label, g.n), lr_g, wd)
            });
            scratch.launch(
                &self.stream,
                &self.module,
                tensors,
                speed::DenseOptimizerStep {
                    norm_factor: self.norm_loss_factor,
                    norm_learning_rate: lr,
                    step_size,
                    denom,
                    beta1,
                    beta2,
                    eps: optimizer_eps,
                    lookahead: lookahead_now,
                },
            )?;
        }
        for g in uniform_groups
            .iter_mut()
            .filter(|_| !batch_dense)
            .chain(psqt_group.iter_mut())
            .filter(|g| !self.freeze_ft || !matches!(g.label, "ft_b" | "psqt_w"))
        {
            // group の param-group から weight_decay と lr (= scheduled_lr × lr_mult)
            // を resolve する。全 group 既定 (override 無し) なら decay = 大域値・
            // lr = scheduled_lr で単一 weight_decay 経路と bit-identical。
            let (wd, lr_g) = optim_groups.effective(g.kind, lr);
            let wd = optimizer.kernel_weight_decay(wd, beta1) * decay_mult;
            unsafe {
                // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                // stream の完了を待つ同期点まで生存する device allocation。
                cuda_launch! {
                    kernel: radam_step,
                    stream: self.stream, module: self.module, config: cfg_1d(g.n),
                    args: [slice_mut(*g.weight), slice_mut(*g.m), slice_mut(*g.v),
                           slice_mut(*g.grad), lr_g, step_size, denom, wd,
                           beta1, beta2, optimizer_eps, g.clamp_min, g.clamp_max, g.n as u32]
                }
            }?;
        }
        if let Some(f) = self.stack_shared_delta.as_mut() {
            let (dense_wd, dense_lr) = optim_groups.effective(OptimGroupKind::Dense, lr);
            let (bias_wd, bias_lr) = optim_groups.effective(OptimGroupKind::Bias, lr);
            macro_rules! update_shared {
                ($layer:ident, $field:ident, $m:ident, $v:ident, $grad:ident, $n:expr,
                 $lr:expr, $wd:expr, $min:expr, $max:expr) => {{
                    let layer = &mut f.$layer;
                    unsafe {
                        cuda_launch! {
                            kernel: radam_step,
                            stream: self.stream, module: self.module, config: cfg_1d($n),
                            args: [
                                slice_mut(layer.$field), slice_mut(layer.$m), slice_mut(layer.$v),
                                slice_mut(layer.$grad), $lr, step_size, denom, optimizer.kernel_weight_decay($wd, beta1) * decay_mult,
                                beta1, beta2, optimizer_eps, $min, $max, ($n) as u32
                            ]
                        }
                    }?;
                }};
            }
            update_shared!(
                l2,
                w,
                w_m,
                w_v,
                w_grad,
                l2_out * l2_in,
                dense_lr,
                dense_wd,
                W_CLAMP_QUANT_MIN,
                W_CLAMP_QUANT_MAX
            );
            update_shared!(
                l2,
                b,
                b_m,
                b_v,
                b_grad,
                l2_out,
                bias_lr,
                bias_wd,
                W_CLAMP_QUANT_MIN,
                W_CLAMP_QUANT_MAX
            );
            update_shared!(
                l3,
                w,
                w_m,
                w_v,
                w_grad,
                l3_in,
                dense_lr,
                dense_wd,
                W_CLAMP_QUANT_MIN,
                W_CLAMP_QUANT_MAX
            );
            update_shared!(
                l3,
                b,
                b_m,
                b_v,
                b_grad,
                1,
                bias_lr,
                bias_wd,
                W_CLAMP_NONE_MIN,
                W_CLAMP_NONE_MAX
            );
        }

        // Lookahead lerp every K steps (ranger のみ)。lerp は radam の後に FT weight を
        // 再度書き換えるので、`--ft-fp16` 時は FT weight の lerp も FP16 mirror 同時更新
        // variant を使い、forward 用 `ft_w_h` を lerp 後の最終値で同期し直す (factorizer
        // 有効時は radam と同じ理由で mirror variant を使わず、step 末の fold に委ねる)。
        if lookahead_now {
            // The fused FT kernel has already applied the lookahead to `ft_w`.
            if self.freeze_ft || ft_fused {
            } else if let Some(mut ft_w_h) = self.ft_w_h.as_mut().filter(|_| !ft_factorize) {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ranger_lookahead_lerp_fp16_mirror,
                        stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                        args: [slice_mut(self.ft_w), slice_mut(self.ft_w_slow), slice_mut(ft_w_h),
                               RANGER_ALPHA, ft_w_n as u32, mirror_qat]
                    }
                }?;
            } else {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ranger_lookahead_lerp,
                        stream: self.stream, module: self.module, config: cfg_1d(ft_w_n),
                        args: [slice_mut(self.ft_w), slice_mut(self.ft_w_slow), RANGER_ALPHA, ft_w_n as u32]
                    }
                }?;
            }
            // 一様 group の lerp も radam と同じ group 集合を回す (FT は上で個別に launch)。
            for g in uniform_groups
                .iter_mut()
                .filter(|_| !batch_dense)
                .chain(psqt_group.iter_mut())
                .filter(|g| !self.freeze_ft || !matches!(g.label, "ft_b" | "psqt_w"))
            {
                unsafe {
                    // SAFETY: kernel signature と args の個数・順序・型は一致し、渡す buffer は
                    // stream の完了を待つ同期点まで生存する device allocation。
                    cuda_launch! {
                        kernel: ranger_lookahead_lerp,
                        stream: self.stream, module: self.module, config: cfg_1d(g.n),
                        args: [slice_mut(*g.weight), slice_mut(*g.slow), RANGER_ALPHA, g.n as u32]
                    }
                }?;
            }
            if let Some(f) = self.stack_shared_delta.as_mut() {
                macro_rules! lerp_shared {
                    ($layer:ident, $weight:ident, $slow:ident, $n:expr) => {{
                        let layer = &mut f.$layer;
                        unsafe {
                            cuda_launch! {
                                kernel: ranger_lookahead_lerp,
                                stream: self.stream, module: self.module, config: cfg_1d($n),
                                args: [
                                    slice_mut(layer.$weight), slice_mut(layer.$slow),
                                    RANGER_ALPHA, ($n) as u32
                                ]
                            }
                        }?;
                    }};
                }
                lerp_shared!(l2, w, w_slow, l2_out * l2_in);
                lerp_shared!(l2, b, b_slow, l2_out);
                lerp_shared!(l3, w, w_slow, l3_in);
                lerp_shared!(l3, b, b_slow, 1);
            }
        }
        // factorizer: master (`ft_w`) の本 step の全更新 (norm loss / radam /
        // lookahead) が確定した後、次 step の forward が読む comb を再生成する。
        if self.ft_clamp_due() {
            self.clamp_ft_weights_i8()?;
        } else if !self.freeze_ft {
            if self.packed_rows() {
                #[cfg(feature = "native")]
                let fold_written = ft_fused && self.partial_fused_output() != 0;
                #[cfg(not(feature = "native"))]
                let fold_written = false;
                if !fold_written {
                    self.launch_partial_ft_fold()?;
                }
            } else if !ft_fused && (ft_factorize || self.ft_w_fold32.is_some()) {
                self.sync_ft_forward_weight_copy()?;
            }
        }
        if !self.freeze_ft {
            self.sync_ft_qat_bias()?;
        }
        self.sync_stack_forward_weights()?;
        #[cfg(feature = "native")]
        if diagnosed {
            self.precision_finish()?;
        }
        prof_tick!("optimizer");

        // 本 step の compute (input buffer の read を含む) 完了を copy stream 用の
        // event に記録する。同じ物理 input buffer を使う step+2 の H2D がこれを待ち、
        // in-flight compute が読む buffer を H2D が上書きする race を防ぐ。
        self.complete_input_step()?;

        // `loss_acc` の host への取り出しを `AsyncLossRing` 経由で async 化。
        // pinned host cell に `memcpy_dtoh_async` + event record、前 step の event を
        // sync して 1 step lag で loss を返す (step 0 は warmup として 0.0、sb 末で
        // [`TrainerBackend::flush_pending_loss`] が最終 step 分を drain する)。host は
        // 次 batch の launch 発行で `stream.synchronize` 相当の block 待ちが消える。
        let loss = self
            .loss_ring
            .read_and_queue_next(&self.stream, &self.loss_acc)?;
        Ok(StepOutput {
            loss,
            net_output: Vec::new(),
        })
    }
}

/// Changes made to the exported FT weights so that they match what training used.
struct ExportBounds {
    clamp_piece: bool,
    clamp_threat: bool,
    round_ft: bool,
}

impl ExportBounds {
    fn apply(&self, weights: &mut LayerStackWeights) -> std::io::Result<()> {
        if self.clamp_piece {
            let moved = weights.clamp_piece_ft_i8()?;
            println!("[train] piece FT export clamp moved={moved}");
            weights.verify_piece_ft_i8_range()?;
        }
        if self.clamp_threat {
            let moved = weights.clamp_threat_ft_i8()?;
            println!("[train] Threat FT export clamp moved={moved}");
            weights.verify_threat_ft_i8_range()?;
        }
        if self.round_ft {
            round_ft_for_export(&mut weights.ft_w, &mut weights.ft_b, weights.ft_qa);
        }
        Ok(())
    }
}

/// factorizer 有効時は piece-input 仮想行を実行へ畳み込み、base 形状で返す
/// (`save_quantised` の飽和検査・量子化は畳み込み後の値に掛かる)。
fn export_ft_weights(feature_set: &FeatureSetSpec, ft_out: usize, ft_w: Vec<f32>) -> Vec<f32> {
    if feature_set.ft_factorize() {
        nnue_format::layerstack_weights::coalesce_ft_factorized(feature_set, ft_out, &ft_w)
    } else {
        ft_w
    }
}

/// Host copy of the state that one save writes. The exported FT weights are derived from the raw
/// ones, so the FT weight table is held only once.
struct CheckpointSnapshot {
    raw: RawCkptSnapshot,
    train_feature_set: FeatureSetSpec,
    weights_without_ft: LayerStackWeights,
    bounds: ExportBounds,
}

impl nnue_train::checkpoint_writer::CheckpointSource for CheckpointSnapshot {
    fn save_checkpoint(
        &mut self,
        path: &Path,
        fv_scale: Option<i32>,
        output_format: nnue_train::trainer::OutputFormat,
    ) -> std::io::Result<()> {
        let mut weights = self.weights_without_ft.clone();
        weights.ft_w = nnue_format::layerstack_weights::coalesce_ft_factorized(
            &self.train_feature_set,
            weights.ft_b.len(),
            self.raw.ft_weights(),
        );
        self.bounds.apply(&mut weights)?;
        nnue_train::artifact::write_atomic_keeping_read_only(path, |writer| {
            weights
                .save_quantised_export(writer, fv_scale, output_format)
                .map_err(|error| nnue_train::artifact::path_error(path, error))
        })
    }

    fn save_resume_checkpoint(&mut self, path: &Path) -> std::io::Result<()> {
        self.raw.write(path)
    }
}

// step() / step_impl() 実装は別 impl block (file 分割回避のため同 file 内)。

// ===========================================================================
// TrainerBackend impl — `nnue-train::trainer::run` から 1 batch ずつ呼ばれる
// ===========================================================================

trainer_backend_impl! {
    trainer: GpuTrainer,
    feature_set: feature_set,
    batch: bucketed,
    weights: weights_for_export,
    snapshot: snapshot_checkpoint_files,
    index_allocator: packed_index_allocator,
    prepare_pairs: select_ft_pairs,
    begin_superbatch: begin_ft_qat_superbatch,
    finish_superbatch: finish_clamp_superbatch,
    king_aux_metrics: take_king_aux_metrics,
    step_error: "GpuTrainer::step failed: {}",
    validate_error: "GpuTrainer::validate failed: {}",
    flush_error: "GpuTrainer::loss_ring.flush_pending_loss failed: {}",
    weights_error: "GpuTrainer::to_layerstack_weights failed: {}",
    resume_error: "GpuTrainer::save_raw_checkpoint failed: {}",
}

#[cfg(all(test, feature = "native"))]
mod tests {
    use super::*;

    #[test]
    fn gather_selection_follows_l2_and_width() -> Result<(), &'static str> {
        const BATCH: usize = 65536;
        const LARGE: usize = 96 << 20;
        let auto = |l2, width| PartialGather::select("auto", l2, BATCH, 1536, Some(width));
        let block = |threads, rows| GatherBlock { threads, rows };
        let (tile, slabs) = (PartialGather::Tile, PartialGather::InterleavedTile);
        assert_eq!(auto(6 << 20, 1536)?, (tile, block(128, 2), true));
        assert_eq!(auto(LARGE, 1536)?, (slabs, block(128, 1), false));
        assert_eq!(auto(LARGE, 512)?.0, PartialGather::Interleaved);
        // Without Threat rows only the piece width counts.
        for (rows, expected) in [(3072, slabs), (5120, tile)] {
            let chosen = PartialGather::select("auto", LARGE, BATCH, rows, None)?;
            assert_eq!(chosen.0, expected, "{rows}");
        }
        // Without L2 pressure from the kept gradients, or when not even a slab fits, the slabs
        // cannot save memory traffic.
        for (kept, expected) in [
            (BATCH / 2, slabs),
            (BATCH / 8, PartialGather::Interleaved),
            (BATCH * 4, PartialGather::Interleaved),
        ] {
            let layout = PartialGather::interleaved_for(LARGE, kept, 1536, 1536);
            assert_eq!(layout, expected, "{kept}");
        }
        let select = |request| PartialGather::select(request, LARGE, BATCH, 1536, Some(512));
        assert_eq!(select("interleaved")?.0, PartialGather::Interleaved);
        assert_eq!(select("interleaved-tile")?, (slabs, block(128, 1), false));
        assert_eq!(select("interleaved-tile:512x4")?.1, block(512, 4));
        assert_eq!(select("tile:512x8")?, (tile, block(512, 8), false));
        for request in ["auto", "interleaved", "interleaved-tile"] {
            for (width, psqt, falls_back) in
                [(512, false, false), (500, false, true), (512, true, true)]
            {
                let chosen = PartialGather::select(request, LARGE, BATCH, 1536, Some(width))?.0;
                assert!(chosen.is_interleaved());
                let expected = if falls_back {
                    PartialGather::Row
                } else {
                    chosen
                };
                let runs = chosen.or_row_without_fused_optimizer(width, psqt);
                assert_eq!(runs, expected, "{request} {width} {psqt}");
            }
        }
        for request in [
            "row:64x1",
            "auto:64x1",
            "tile:",
            "tile:100x2",
            "tile:128x3",
            "tile:128x0",
            "slab",
        ] {
            assert!(select(request).is_err(), "{request}");
        }
        Ok(())
    }

    #[test]
    fn ft_sampling_identity_mask_and_bias() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let mut trainer = shared_l1_trainer(&ctx, false, 16)?;
        trainer.set_skip_optimizer_for_test(true);
        let mut batch = BatchData::smoke_dummy(64, trainer.feature_set);
        batch.score.fill(300.0);
        batch.nnz.fill(1);
        for i in 0..64 {
            batch.stm_indices[i * trainer.ws.max_active] = i as i32;
            batch.nstm_indices[i * trainer.ws.max_active] = i as i32 + 64;
        }
        let loss = LossKind::Sigmoid { scale: 1.0 / 600.0 };
        let run = |trainer: &mut GpuTrainer| -> Result<_, Box<dyn std::error::Error>> {
            trainer.step(&batch.as_ref(), 0.01, 0.0, loss)?;
            Ok(trainer.ft_w_grad.to_host_vec(&trainer.stream)?[..128 * 128].to_vec())
        };
        let full = run(&mut trainer)?;
        assert!(full.iter().any(|&x| x != 0.0));
        trainer.configure_ft_sampling(1.0_f32, 7)?;
        assert!(trainer.sampling.is_none());
        assert_eq!(
            full.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            run(&mut trainer)?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>()
        );
        trainer.configure_ft_sampling(0.5_f32, 7)?;
        let sampled = run(&mut trainer)?;
        let active = trainer.ws.ft_active_rows.to_host_vec(&trainer.stream)?;
        let counts = trainer.gather_counts().to_host_vec(&trainer.stream)?;
        let (a, b) = trainer.ft_output_grads_to_host_for_test(64)?;
        let bias = trainer.ft_b_grad.to_host_vec(&trainer.stream)?;
        let positions = trainer.ws.feat_positions.to_host_vec(&trainer.stream)?;
        let offsets = trainer.ws.feat_offsets.to_host_vec(&trainer.stream)?;
        let factors = trainer
            .sampling
            .as_ref()
            .unwrap()
            .factors
            .to_host_vec(&trainer.stream)?;
        assert!(counts.contains(&0) && counts.contains(&1));
        assert!(factors.iter().any(|&f| f > 1.0));
        for i in 0..64 {
            assert_eq!(active[i], counts[i] as u32);
            assert_eq!(active[i + 64], active[i]);
            assert_eq!(offsets[i + 65] - offsets[i + 64], active[i]);
            if active[i] != 0 {
                assert_eq!(positions[offsets[i + 64] as usize], i as u32);
                for j in [i, i + 64] {
                    for k in j * 128..(j + 1) * 128 {
                        let expected = full[k] * factors[i];
                        assert!((sampled[k] - expected).abs() <= expected.abs() * 1e-5);
                    }
                }
            }
        }
        for c in 0..128 {
            let expected = (0..64)
                .map(|i| (a[i * 128 + c] + b[i * 128 + c]) as f64)
                .sum::<f64>();
            assert!((bias[c] as f64 - expected).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn l1_shared_from_buckets_matches_separate_products() -> Result<(), Box<dyn std::error::Error>>
    {
        check_l1_shared_from_buckets(false, false, 16)?;
        check_l1_shared_from_buckets(true, false, 64)?;
        check_l1_shared_from_buckets(true, true, 16)
    }

    #[test]
    fn l1_shared_from_buckets_clears_gradients_of_invalid_buckets()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let mut trainer = shared_l1_trainer(&ctx, true, 80)?;
        trainer.enable_l1_shared_from_buckets()?;
        let mut batch =
            BatchData::smoke_dummy(64, shogi_features::FeatureSet::HalfKaHmMerged.spec());
        batch.score.fill(300.0);
        let loss = LossKind::Sigmoid { scale: 1.0 / 600.0 };
        let tail = 48 * trainer.ws.ft_out..64 * trainer.ws.ft_out;
        for invalid in [false, true, false] {
            batch.bucket_idx.fill(0);
            if invalid {
                batch.bucket_idx[48..56].fill(-1);
                batch.bucket_idx[56..].fill(4);
            }
            trainer.step(&batch.as_ref(), 0.01, 0.0, loss)?;
            let sorted = trainer
                .ws
                .dcombined_from_l1_sorted
                .to_host_vec(&trainer.stream)?;
            let dx = trainer.ws.dcombined_from_l1.to_host_vec(&trainer.stream)?;
            let shared = trainer
                .ws
                .dcombined_from_l1_shared
                .to_host_vec(&trainer.stream)?;
            for values in [&sorted, &dx] {
                for row in values[tail.clone()].chunks_exact(trainer.ws.ft_out) {
                    assert!(row.iter().all(|x| x.is_finite()));
                    assert_eq!(row.iter().all(|&x| x == 0.0), invalid);
                }
            }
            assert_eq!(
                shared[..48 * trainer.ws.ft_out].iter().any(|&x| x != 0.0),
                invalid
            );
        }
        Ok(())
    }

    fn shared_l1_trainer(
        ctx: &std::sync::Arc<CudaContext>,
        tf32: bool,
        outputs: usize,
    ) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
        let init = LayerStackInit {
            ft_b: init::LayerInit::uniform_abs(0.45, 13),
            l1_b: init::LayerInit::uniform_abs(0.15, 17),
            l1_shared_bias: init::LayerInit::uniform_abs(0.05, 19),
            l2_b: init::LayerInit::uniform_abs(0.1, 23),
            ..LayerStackInit::default_uniform()
        };

        GpuTrainer::new(
            ctx,
            64,
            128,
            outputs,
            32,
            LayerStackHead::SplitSkip,
            4,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                tf32,
                ..PrecisionFlags::default()
            },
            shogi_features::FeatureSet::HalfKaHmMerged.spec(),
            OptimizerKind::RAdam,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &init,
        )
    }

    fn check_l1_shared_from_buckets(
        tf32: bool,
        qat: bool,
        outputs: usize,
    ) -> Result<(), Box<dyn std::error::Error>> {
        use shogi_features::FeatureSet;
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let spec = FeatureSet::HalfKaHmMerged.spec();
        let inputs = 128;
        let mut batch = BatchData::smoke_dummy(64, spec);
        batch.score.fill(300.0);
        let make = || shared_l1_trainer(&ctx, tf32, outputs);
        let mut reference = make()?;
        let mut reduced = make()?;
        reduced.enable_l1_shared_from_buckets()?;
        if qat {
            for t in [&mut reference, &mut reduced] {
                t.configure_qat(Some(crate::qat::QatMode::Dense))?;
            }
        }
        let loss = LossKind::Sigmoid { scale: 1.0 / 600.0 };
        if !qat {
            batch.bucket_idx[0] = 4;
            batch.bucket_idx[1] = -1;
            reference.validate(&batch.as_ref(), 0.0, loss)?;
            reduced.validate(&batch.as_ref(), 0.0, loss)?;
            let expected = reference.ws.l1_total.to_host_vec(&reference.stream)?;
            let actual = reduced.ws.l1_total.to_host_vec(&reduced.stream)?;
            assert_eq!(&expected[..2 * outputs], &actual[..2 * outputs]);
        }
        for step in 0..3 {
            for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
                *bucket = ((row % 3 + step) % 4) as i32;
            }
            for t in [&mut reference, &mut reduced] {
                t.skip_optimizer_for_test = true;
                t.step(&batch.as_ref(), 0.01, 0.0, loss)?;
                t.skip_optimizer_for_test = false;
            }
            let compare = |name: &str,
                           a: Vec<f32>,
                           b: Vec<f32>,
                           relative: f32,
                           absolute: f32|
             -> Result<(), Box<dyn std::error::Error>> {
                assert_eq!(a.len(), b.len());
                let peak = a.iter().map(|x| x.abs()).fold(0.0_f32, f32::max);
                assert!(peak > 0.0, "{name} is zero");
                for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                    assert!(
                        (x - y).abs() <= absolute + relative * peak,
                        "{name}[{i}] width={outputs} step={step}: {x} vs {y}, peak={peak}"
                    );
                }
                Ok(())
            };
            // TF32 rounds the composed weight once, whereas separate products round both operands independently.
            let tol = if tf32 { 0.003 } else { 1e-5 };
            compare(
                "total",
                reference.ws.l1_total.to_host_vec(&reference.stream)?,
                reduced.ws.l1_total.to_host_vec(&reduced.stream)?,
                tol,
                1e-7,
            )?;
            compare(
                "dw",
                reference
                    .l1_shared_weight_grad
                    .to_host_vec(&reference.stream)?,
                reduced.l1_shared_weight_grad.to_host_vec(&reduced.stream)?,
                tol,
                1e-10,
            )?;
            compare(
                "db",
                reference
                    .l1_shared_bias_grad
                    .to_host_vec(&reference.stream)?,
                reduced.l1_shared_bias_grad.to_host_vec(&reduced.stream)?,
                tol,
                1e-10,
            )?;
            if !l1_input_gradient_fused(outputs) {
                let total_input_grad =
                    |t: &GpuTrainer| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
                        let mut dx = t.ws.dcombined_from_l1.to_host_vec(&t.stream)?;
                        for (x, shared) in dx
                            .iter_mut()
                            .zip(t.ws.dcombined_from_l1_shared.to_host_vec(&t.stream)?)
                        {
                            *x += shared;
                        }
                        Ok(dx)
                    };
                compare(
                    "dx",
                    total_input_grad(&reference)?,
                    total_input_grad(&reduced)?,
                    tol,
                    1e-10,
                )?;
            }
            let dw = reduced.l1_w_grad.to_host_vec(&reduced.stream)?;
            let db = reduced.l1_b_grad.to_host_vec(&reduced.stream)?;
            let shared_w = reduced.l1_shared_weight_grad.to_host_vec(&reduced.stream)?;
            let shared_b = reduced.l1_shared_bias_grad.to_host_vec(&reduced.stream)?;
            for o in 0..outputs {
                assert_eq!(
                    shared_b[o],
                    (0..4).map(|g| db[g * outputs + o]).sum::<f32>()
                );
                for i in 0..inputs {
                    assert_eq!(
                        shared_w[i * outputs + o],
                        (0..4)
                            .map(|g| dw[(g * outputs + o) * inputs + i])
                            .sum::<f32>()
                    );
                }
            }
            for t in [&mut reference, &mut reduced] {
                t.step(&batch.as_ref(), 0.01, 0.0, loss)?;
            }
            for (name, a, b) in [
                ("bucket weight", &reference.l1_w, &reduced.l1_w),
                ("bucket bias", &reference.l1_b, &reduced.l1_b),
                (
                    "shared weight",
                    &reference.l1_shared_weight,
                    &reduced.l1_shared_weight,
                ),
                (
                    "shared bias",
                    &reference.l1_shared_bias,
                    &reduced.l1_shared_bias,
                ),
                ("FT bias", &reference.ft_b, &reduced.ft_b),
                ("L2 weight", &reference.l2_w, &reduced.l2_w),
                ("L3 weight", &reference.l3_w, &reduced.l3_w),
            ] {
                compare(
                    name,
                    a.to_host_vec(&reference.stream)?,
                    b.to_host_vec(&reduced.stream)?,
                    1e-5,
                    1e-7,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn lookahead_init_controls_first_sync() -> Result<(), Box<dyn std::error::Error>> {
        use nnue_train::trainer::TrainerBackend;
        use shogi_features::FeatureSet;

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let spec = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
        let batch = BatchData::smoke_dummy(16, spec);
        let bias = init::LayerInit::uniform_abs(0.01, 42);
        let init = LayerStackInit {
            ft_b: bias,
            l1_b: bias,
            l1_shared_bias: bias,
            l2_b: bias,
            l3_b: bias,
            ..LayerStackInit::default_uniform()
        };
        let psqt = vec![0.001; spec.ft_in() * 2];
        for fast in [false, true] {
            let mut trainer = GpuTrainer::new(
                &ctx,
                16,
                128,
                16,
                32,
                LayerStackHead::SplitSkip,
                2,
                BucketMode::ProgressKpAbs,
                PrecisionFlags::default(),
                spec,
                OptimizerKind::Ranger,
                OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                None,
                Some(&psqt),
                &init,
            )?;
            trainer.enable_stack_shared_delta()?;
            if fast {
                trainer.initialize_lookahead_from_master()?;
            }
            for group in trainer.raw_ckpt_group_sources() {
                let (w, _, _, slow) = group.to_host(&trainer.stream)?;
                if fast {
                    assert!(slow == w, "{}", group.name);
                } else {
                    assert!(slow.iter().all(|&v| v == 0.0), "{}", group.name);
                }
            }
            let initial = trainer.ft_w.to_host_vec(&trainer.stream)?;
            assert!(initial.iter().any(|&v| v != 0.0));
            for _ in 0..RANGER_K {
                trainer.step(&batch.as_ref(), 0.0, 0.0, LossKind::Sigmoid { scale: 1.0 })?;
            }
            let actual = trainer.ft_w.to_host_vec(&trainer.stream)?;
            let scale = if fast { 1.0 } else { RANGER_ALPHA };
            assert!(
                actual
                    .iter()
                    .zip(initial)
                    .all(|(&w, start)| w == scale * start),
                "fast={fast}"
            );
        }
        Ok(())
    }

    #[test]
    fn king_aux_gradient_reaches_packed_ft_optimizer() -> Result<(), Box<dyn std::error::Error>> {
        use nnue_train::dataloader::Batch;
        use shogi_features::{FeatureSet, ThreatProfile};
        use shogi_format::{
            ShogiBoard,
            types::{Color, Piece, PieceType, Square},
        };

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::Full)
            .with_threat_width(32)
            .with_ft_factorize()
            .with_threat_square_factorize()
            .with_king_relative_factorize();
        #[cfg(feature = "king-features")]
        let spec = spec.with_pinned_pieces();
        let mut board = ShogiBoard {
            black_king_sq: Square::new(4, 8),
            white_king_sq: Square::new(6, 0),
            ..ShogiBoard::default()
        };
        board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
        board.board[Square::new(6, 4).index()] = Piece::new(Color::Black, PieceType::Rook);
        board.board[Square::new(6, 3).index()] = Piece::new(Color::White, PieceType::Gold);
        board.black_hand.set_rook(1);
        let positions = 16;
        let mut batch = Batch::with_capacity(positions, spec);
        for _ in 0..positions {
            assert!(batch.push_decoded(&board)?);
        }
        let buckets = [0; 16];
        let batch = BatchData::from_batch_ref(&batch, &buckets);
        #[cfg(feature = "king-features")]
        assert!(
            batch
                .nstm_indices
                .iter()
                .any(|&row| { row >= (spec.ft_in() - 162) as i32 })
        );

        let width = 128;
        let mut trainer = GpuTrainer::new(
            &ctx,
            positions,
            width,
            16,
            64,
            LayerStackHead::DenseConcat,
            2,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                tf32: true,
                ..PrecisionFlags::default()
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None)
                .with_king_virtual_lr_mult(Some(0.0)),
            Some(0.0001),
            None,
            &LayerStackInit::default_uniform(),
        )?;
        trainer.configure_king_aux(0.001, true)?;
        trainer.ft_qa = FtQa::Qa255;
        memset_zero(&trainer.stream, &trainer.ft_w)?;
        memset_zero(&trainer.stream, &trainer.ft_b)?;
        trainer.enable_ft_weight_qat()?;
        trainer.sync_ft_forward_weights()?;
        assert!(trainer.ws.compact_inputs.is_some());
        assert!(trainer.ft_fused_optimizer_applies(1));

        trainer.step(&batch, 0.01, 0.0, LossKind::Sigmoid { scale: 1.0 / 600.0 })?;

        let metrics = trainer
            .take_king_aux_metrics()?
            .expect("king auxiliary MSE");
        assert_eq!(metrics.attacked_squares_mse, 0.0);
        assert_eq!(metrics.escape_squares_mse, (5.0_f64 / 8.0).powi(2));
        let declaration = f64::from(5.0_f32 / 54.0).powi(2) / 2.0;
        assert!((metrics.declaration_points_mse - declaration).abs() < 1e-10);
        let combined = (metrics.escape_squares_mse + declaration) / 3.0;
        assert!((metrics.mse - combined).abs() < 1e-10);
        let ratios = metrics.gradient.expect("gradient sample");
        assert_eq!(ratios.ft_weight_ratio, None);
        assert_eq!(ratios.ft_bias_ratio, None);
        assert!(trainer.take_king_aux_metrics()?.is_none());

        // Zero FT activations block the main gradient at the pairwise activation.
        // The kings each have five exits and only Black holds a five-point rook.
        let bias_momentum = trainer.ft_b_m.to_host_vec(&trainer.stream)?;
        let weight_gradient = trainer.ft_w_grad.to_host_vec(&trainer.stream)?;
        let weights = trainer.ft_w.to_host_vec(&trainer.stream)?;
        let derivative = |target: f32| -target * 0.001 / 3.0;
        let bias_reference = [0.0, 2.0 * derivative(5.0 / 8.0), derivative(5.0 / 54.0)];
        // The bias optimizer clears the gradient after recording the first moment.
        for (momentum, expected) in bias_momentum.iter().zip(bias_reference) {
            let actual = momentum / (1.0 - trainer.beta1());
            assert!((actual - expected).abs() < 1.0e-8, "{actual} != {expected}");
        }
        let scale = FT_DFT_FP16_BASE_SCALE;
        for &(indices, points) in &[(batch.stm_indices, 5.0), (batch.nstm_indices, 0.0)] {
            let offset = indices[0] as usize * width;
            for (column, target) in [0.0, 5.0 / 8.0, points / 54.0].into_iter().enumerate() {
                let expected = ((derivative(target) * scale) as f16) as f32 / scale;
                let actual = weight_gradient[offset + column];
                assert!((actual - expected).abs() < 1.0e-8, "{actual} != {expected}");
                if expected < 0.0 {
                    assert!(weights[offset + column] > 0.0);
                }
            }
        }
        let base = spec.base_ft_in();
        let threat_width = spec.threat_width(width);
        let stm_threats: Vec<_> = batch.stm_indices[..batch.nnz[0] as usize]
            .iter()
            .filter_map(|&row| (row as usize).checked_sub(base))
            .collect();
        let tables = shogi_features::threat::ThreatSquareFactors::for_spec(spec).unwrap();
        let threat = stm_threats
            .iter()
            .copied()
            .find(|&row| row < tables.partners.len())
            .expect("rook attack on the pinned gold");
        let delta = ((derivative(5.0 / 54.0) * scale) as f16) as f32 / scale;
        let packed_offset = base * width + threat * threat_width + 2;
        assert!((weight_gradient[packed_offset] - delta).abs() < 1.0e-8);
        assert!(weights[packed_offset] > 0.0);

        let square = tables.partners[threat][0];
        let contributors = stm_threats
            .iter()
            .filter(|&&row| {
                tables
                    .partners
                    .get(row)
                    .is_some_and(|p| p.contains(&square))
            })
            .count();
        let square_offset = trainer.threat_square_base() + square as usize * threat_width + 2;
        assert!((weight_gradient[square_offset] - contributors as f32 * delta).abs() < 1.0e-8);
        assert!(weights[square_offset] > 0.0);

        let pair_starts = spec.threat_factorize_pair_starts();
        let pair = pair_starts.partition_point(|&start| start <= threat) - 1;
        let contributors = stm_threats
            .iter()
            .filter(|&&row| (pair_starts[pair]..pair_starts[pair + 1]).contains(&row))
            .count();
        let pair_base =
            trainer.threat_square_base() - spec.threat_factorize_pair_count() * threat_width;
        let pair_offset = pair_base + pair * threat_width + 2;
        assert!((weight_gradient[pair_offset] - contributors as f32 * delta).abs() < 1.0e-8);
        assert!(weights[pair_offset] > 0.0);

        let rows = &batch.stm_indices[..batch.nnz[0] as usize];
        let partner = rows
            .iter()
            .find_map(|&row| spec.king_region_factor_partner(row as usize))
            .expect("board piece with a relative row");
        let contributors = rows
            .iter()
            .filter(|&&row| spec.king_region_factor_partner(row as usize) == Some(partner))
            .count();
        let offset = trainer.king_region_base() + partner * width + 2;
        assert!((weight_gradient[offset] - contributors as f32 * delta).abs() < 1.0e-8);
        assert_eq!(weights[offset], 0.0);
        Ok(())
    }

    #[test]
    fn ft_i8_dense_qat_resume() -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        let pieces = shogi_features::FeatureSet::HalfKaHmMerged
            .spec()
            .with_packed_rows()
            .with_ft_factorize();
        let threat = pieces
            .with_threat_profile(shogi_features::ThreatProfile::StepAttacker)
            .with_threat_width(128)
            .with_threat_square_factorize();
        for spec in [threat, pieces] {
            check_ft_i8_resume(&ctx, spec)?;
        }
        Ok(())
    }

    fn check_ft_i8_resume(
        ctx: &std::sync::Arc<CudaContext>,
        spec: FeatureSetSpec,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let create = || -> Result<GpuTrainer, Box<dyn std::error::Error>> {
            let mut t = GpuTrainer::new(
                ctx,
                64,
                128,
                16,
                64,
                LayerStackHead::DenseConcat,
                16,
                BucketMode::Spec("ownking:2/3/7+oppking:2/3/7".parse().unwrap()),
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
                Some(1e-4),
                None,
                &LayerStackInit::default_uniform(),
            )?;
            t.ft_qa = FtQa::Qa255;
            // A step that clamps refreshes the forward copy itself; these rely on the fused write.
            t.ft_weight_clamp_i8_interval = Some(100);
            t.configure_qat(Some(crate::qat::QatMode::Dense))?;
            t.ft_weight_clamp_i8 = true;
            t.threat_weight_clamp_i8 = spec.threat_dims() != 0;
            t.configure_ft_i8(true)?;
            t.ft_weight_qat_start_sb = Some(2);
            Ok(t)
        };
        let mut batch = BatchData::smoke_dummy(64, spec);
        batch.score.fill(500.0);
        batch.nnz.fill(4);
        let base = ft_interval::tests::second_block(spec);
        for side in [&mut batch.stm_indices, &mut batch.nstm_indices] {
            side.fill(-1);
            for row in side.chunks_exact_mut(spec.max_active()) {
                row[..4].copy_from_slice(&[0, 1, base, base + 1]);
            }
        }
        let run = |t: &mut GpuTrainer| -> Result<(), Box<dyn std::error::Error>> {
            assert!(
                t.step(
                    &batch.as_ref(),
                    1e-3,
                    0.0,
                    LossKind::Sigmoid { scale: 1.0 / 600.0 }
                )?
                .is_finite()
            );
            Ok(())
        };
        let mut trainer = create()?;
        trainer.sync_ft_forward_weights()?;
        trainer.begin_ft_qat_superbatch(1)?;
        assert_eq!(trainer.partial_forward, PartialForward::ColumnTile);
        trainer.begin_ft_qat_superbatch(2)?;
        assert_eq!(trainer.partial_forward, PartialForward::ColumnTileI8);
        run(&mut trainer)?;
        let validate = |t: &mut GpuTrainer| -> Result<_, Box<dyn std::error::Error>> {
            let out = t.validate(
                &batch.as_ref(),
                0.0,
                LossKind::Sigmoid { scale: 1.0 / 600.0 },
            )?;
            assert!(out.loss.is_finite());
            Ok(out
                .net_output
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>())
        };
        let expected = validate(&mut trainer)?;
        assert_eq!(expected.len(), 64);
        let path = std::env::temp_dir().join(format!("tatara-ft-i8-{}.ckpt", std::process::id()));
        trainer.save_raw_checkpoint(
            &path,
            2,
            &nnue_train::trainer::CheckpointProducer::run_id_only("ft-i8"),
            None,
        )?;
        run(&mut trainer)?;
        let (step, groups) = trainer.raw_checkpoint_state_to_host()?;
        drop(trainer);
        let mut resumed = create()?;
        resumed.load_raw_checkpoint(&path, false)?;
        std::fs::remove_file(path)?;
        resumed.sync_ft_forward_weights()?;
        resumed.begin_ft_qat_superbatch(3)?;
        assert_eq!(resumed.partial_forward, PartialForward::ColumnTileI8);
        assert_eq!(resumed.step_count, 1);
        assert_eq!(validate(&mut resumed)?, expected);
        run(&mut resumed)?;
        let (actual_step, actual) = resumed.raw_checkpoint_state_to_host()?;
        assert_eq!(step, actual_step);
        assert_eq!(groups.len(), actual.len());
        for ((name, (w, m, v, slow)), (other, (a, b, c, d))) in groups.into_iter().zip(actual) {
            assert_eq!(name, other);
            for (expected, got) in [(w, a), (m, b), (v, c), (slow, d)] {
                assert!(
                    expected
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(got.iter().map(|x| x.to_bits())),
                    "{name}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ft_i8_refresh_and_export() -> Result<(), Box<dyn std::error::Error>> {
        use shogi_features::{FeatureSet, ThreatProfile};

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let pieces = FeatureSet::HalfKaHmMerged
            .spec()
            .with_packed_rows()
            .with_ft_factorize();
        let threat = pieces
            .with_threat_profile(ThreatProfile::CrossSide)
            .with_threat_width(32)
            .with_threat_square_factorize();
        for spec in [threat, pieces] {
            check_ft_i8_export(&ctx, spec)?;
        }
        Ok(())
    }

    fn check_ft_i8_export(
        ctx: &std::sync::Arc<CudaContext>,
        spec: FeatureSetSpec,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let width = 128;
        let mut trainer = GpuTrainer::new(
            ctx,
            1,
            width,
            16,
            32,
            LayerStackHead::SplitSkip,
            8,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                tf32: true,
                ..PrecisionFlags::default()
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        assert!(trainer.ft_fused_optimizer_applies(1));
        assert_ne!(trainer.partial_fused_output(), 0);

        trainer.ft_qa = FtQa::Qa255;
        trainer.configure_ft_i8(true)?;
        trainer.ft_weight_qat_start_sb = Some(10);
        let mut data = vec![0.0_f32; spec.train_ft_weight_len(width)];
        // Another piece row without Threat rows.
        let boundary = match spec.threat_dims() {
            0 => 2 * width,
            _ => trainer.ft_threat_start(),
        };
        data[0] = 1.0;
        data[1] = -0.5;
        data[2] = 0.5 / 255.0;
        data[3] = 1.5 / 255.0;
        data[boundary] = -2.0;
        data[boundary + 1] = 127.0 / 255.0;
        data[spec.ft_weight_len(width) + 4] = 0.25;
        trainer.ft_w.copy_from_host(&trainer.stream, &data)?;
        trainer.begin_ft_qat_superbatch(9)?;
        trainer.sync_ft_forward_weights()?;
        assert_eq!(trainer.partial_forward, PartialForward::ColumnTile);
        trainer.begin_ft_qat_superbatch(10)?;
        assert_eq!(trainer.partial_forward, PartialForward::ColumnTileI8);
        let read = |t: &GpuTrainer| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            Ok(t.partial_ft_w_h
                .as_ref()
                .unwrap()
                .to_host_vec(&t.stream)?
                .into_iter()
                .flat_map(|w| w.to_bits().to_le_bytes())
                .collect())
        };
        let bytes = read(&trainer)?;
        assert_eq!(bytes.len(), spec.ft_weight_len(width));
        assert_eq!(&bytes[..5], &[127, 129, 0, 2, 64]);
        assert_eq!(&bytes[boundary..boundary + 2], &[129, 127]);
        let exported = trainer.weights_for_export()?;
        let mut net = Vec::new();
        exported.save_quantised(&mut net, None)?;
        let saved = LayerStackWeights::load_quantised(
            &mut net.as_slice(),
            spec.without_ft_factorize(),
            width,
            16,
            32,
            8,
        )?;
        assert_eq!(saved.ft_qa, FtQa::Qa255);
        assert_eq!(saved.ft_w.len(), bytes.len());
        for (&w, &byte) in saved.ft_w.iter().zip(&bytes) {
            assert_eq!(w, f32::from(byte as i8) / 255.0);
        }
        assert_eq!(trainer.ft_w.to_host_vec(&trainer.stream)?, data);
        data.fill(0.0);
        data[1] = -12.0;
        data[boundary + 2] = 4.0;
        trainer.ft_w_grad.copy_from_host(&trainer.stream, &data)?;
        trainer.launch_ft_fused_optimizer(
            width,
            0.03,
            FtFusedStep {
                lr: 0.03,
                step_size: 1.0,
                denom: 0,
                weight_decay: 0.0,
                eps: EPS,
                beta1: 0.0,
                lookahead: false,
            },
        )?;
        let fused = read(&trainer)?;
        assert_ne!(fused[1], bytes[1]);
        assert_ne!(fused[boundary + 2], bytes[boundary + 2]);
        trainer.sync_ft_forward_weights()?;
        assert_eq!(fused, read(&trainer)?);
        trainer.ft_weight_clamp_i8 = true;
        trainer.threat_weight_clamp_i8 = spec.threat_dims() != 0;
        memset_zero(&trainer.stream, trainer.partial_ft_w_h.as_ref().unwrap())?;
        trainer.clamp_ft_weights_i8()?;
        assert_eq!(fused, read(&trainer)?);
        Ok(())
    }

    /// The packed layout folds the PSQT factorizer rows after every update.
    #[test]
    fn ft_i8_trains_with_psqt() -> Result<(), Box<dyn std::error::Error>> {
        const BATCH: usize = 64;
        let loss = LossKind::Sigmoid { scale: 1.0 / 600.0 };
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let spec = shogi_features::FeatureSet::HalfKaHmMerged
            .spec()
            .with_packed_rows()
            .with_ft_factorize();
        let psqt: Vec<f32> = (0..spec.ft_in() * 4)
            .map(|i| (i % 13) as f32 * 0.01)
            .collect();
        let mut t = GpuTrainer::new(
            &ctx,
            BATCH,
            128,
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
            Some(&psqt),
            &LayerStackInit::default_uniform(),
        )?;
        t.ft_qa = FtQa::Qa255;
        t.configure_ft_i8(true)?;
        t.enable_ft_weight_qat()?;
        t.sync_ft_forward_weights()?;
        let mut batch = BatchData::smoke_dummy(BATCH, spec);
        batch.score.fill(500.0);
        for _ in 0..7 {
            assert!(t.step(&batch.as_ref(), 1e-3, 0.0, loss)?.is_finite());
        }
        assert_eq!(t.partial_forward, PartialForward::ColumnTileI8);
        let state = t.psqt.as_ref().ok_or("a PSQT")?;
        let master = state.w.to_host_vec(&t.stream)?;
        let fold = state.w_fold.as_ref().ok_or("a folded PSQT")?;
        let fold = fold.to_host_vec(&t.stream)?;
        let (real, shared) = master.split_at(psqt.len());
        assert!(real != psqt && shared.iter().any(|&w| w != 0.0));
        for (i, (&got, &w)) in fold.iter().zip(real).enumerate() {
            assert_eq!(got.to_bits(), (w + shared[i % shared.len()]).to_bits());
        }
        Ok(())
    }

    #[test]
    fn partial_multi_factor_optimizer_fold_bitwise() -> Result<(), Box<dyn std::error::Error>> {
        use shogi_features::{EffectBucketConfig, FeatureSet, FtFactorizeMode, ThreatProfile};

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let base = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::CrossSide)
            .with_threat_width(32)
            .with_ft_factorize();
        let squares = base.with_threat_square_factorize();
        let width = 128;
        let full = squares.with_threat_width(width).with_packed_rows();
        let pieces = FeatureSet::HalfKaHmMerged.spec().with_packed_rows();
        let buckets = pieces
            .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
            .with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket);
        for spec in [
            base.with_king_region_factorize(),
            squares.with_king_relative_factorize(),
            full,
            full.with_king_region_factorize(),
            base.with_threat_width(width)
                .with_packed_rows()
                .with_king_relative_factorize(),
            pieces.with_ft_factorize(),
            buckets,
        ] {
            for half in [false, true] {
                let mut trainer = GpuTrainer::new(
                    &ctx,
                    1,
                    width,
                    16,
                    32,
                    LayerStackHead::SplitSkip,
                    8,
                    BucketMode::ProgressKpAbs,
                    PrecisionFlags {
                        ft_fp16: half,
                        ft_fp16_out: half,
                        fp16_opt_state: half,
                        tf32: half,
                        ..PrecisionFlags::default()
                    },
                    spec,
                    OptimizerKind::Ranger,
                    OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                    None,
                    None,
                    &LayerStackInit::default_uniform(),
                )?;
                assert!(trainer.ft_fused_optimizer_applies(1));
                assert_ne!(trainer.partial_fused_output(), 0);
                let mut data: Vec<_> = (0..spec.train_ft_weight_len(width))
                    .map(|i| ((i * 7919 % 65537) as f32 - 32768.0) * 0.0000031)
                    .collect();
                trainer.ft_w.copy_from_host(&trainer.stream, &data)?;
                trainer.ft_w_slow.copy_from_host(&trainer.stream, &data)?;
                data.reverse();
                for qat in [false, true] {
                    if qat {
                        trainer.enable_ft_weight_qat()?;
                    }
                    trainer.ft_w_grad.copy_from_host(&trainer.stream, &data)?;
                    trainer.launch_ft_fused_optimizer(
                        width,
                        0.03,
                        FtFusedStep {
                            lr: 0.03,
                            step_size: 1.0,
                            denom: 0,
                            weight_decay: 0.0,
                            eps: EPS,
                            beta1: 0.0,
                            lookahead: qat,
                        },
                    )?;
                    macro_rules! compare_cache {
                        ($cache:expr) => {{
                            let cache = $cache.as_ref().unwrap();
                            let fused = cache.to_host_vec(&trainer.stream)?;
                            trainer.launch_partial_ft_fold()?;
                            let separate = cache.to_host_vec(&trainer.stream)?;
                            for (i, (a, b)) in fused.iter().zip(separate).enumerate() {
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "index {i}, half={half}, qat={qat}"
                                );
                            }
                        }};
                    }
                    if half {
                        compare_cache!(trainer.partial_ft_w_h);
                    } else {
                        compare_cache!(trainer.ft_w_fold32);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ft_weight_qat_forward_copies_match_export_and_keep_fp32_updates()
    -> Result<(), Box<dyn std::error::Error>> {
        use shogi_features::{FeatureSet, ThreatProfile};

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let base = FeatureSet::HalfKaHmMerged.spec();
        let threat = base.with_threat_profile(ThreatProfile::CrossSide);
        let partial = threat.with_threat_width(32);
        for (spec, half, ft_qa) in [
            (base, true, FtQa::Qa127),
            (threat.with_ft_factorize(), false, FtQa::Qa255),
            (partial.with_ft_factorize(), true, FtQa::Qa255),
            (partial, false, FtQa::Qa127),
        ] {
            let width = 128;
            let mut trainer = GpuTrainer::new(
                &ctx,
                1,
                width,
                16,
                32,
                LayerStackHead::SplitSkip,
                2,
                BucketMode::ProgressKpAbs,
                PrecisionFlags {
                    ft_fp16: half,
                    ..PrecisionFlags::default()
                },
                spec,
                OptimizerKind::Ranger,
                OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                None,
                None,
                &LayerStackInit::default_uniform(),
            )?;
            if ft_qa == FtQa::Qa255 {
                trainer.ft_qa = ft_qa;
            }
            let real = spec.ft_weight_len(width);
            let threat_start = spec.base_ft_in() * width;
            let mut master = vec![0.0; spec.train_ft_weight_len(width)];
            // Multiplying half-integers by either FT scale exercises ties-to-even.
            master[..6].copy_from_slice(&[0.5, 1.5, -0.5, -1.5, 300.0, -300.0]);
            let mut cols = vec![0, 1, 2, 3, 4, 5];
            let merged = [0.125, -0.125, 0.25, -0.25];
            if spec.ft_factorize() {
                master[real..real + 4].copy_from_slice(&merged);
            }
            if spec.threat_dims() != 0 {
                master[threat_start..threat_start + 6]
                    .copy_from_slice(&[0.5, -0.5, 0.017, -0.017, 1.75, -1.75]);
                cols.extend(threat_start..threat_start + 6);
                if spec.ft_factorize() {
                    let virtual_threat = real + spec.piece_inputs() * width;
                    master[virtual_threat..virtual_threat + 4].copy_from_slice(&merged);
                    master[threat_start + 4..threat_start + 6].copy_from_slice(&[0.875, -0.875]);
                    master[virtual_threat + 4..virtual_threat + 6]
                        .copy_from_slice(&[0.875, -0.875]);
                }
            }
            let mut bias = vec![0.013; width];
            bias[..4].copy_from_slice(&[1.5, -1.5, 300.0, -300.0]);
            trainer.ft_w.copy_from_host(&trainer.stream, &master)?;
            trainer.ft_w_slow.copy_from_host(&trainer.stream, &master)?;
            trainer.ft_b.copy_from_host(&trainer.stream, &bias)?;
            if half {
                // The superbatch hook must give the same forward copies as enabling before the first step.
                trainer.ft_weight_qat_start_sb = Some(2);
                trainer.begin_ft_qat_superbatch(1)?;
                assert!(trainer.ft_b_qat.is_none());
                trainer.begin_ft_qat_superbatch(2)?;
                assert!(trainer.ft_b_qat.is_some());
            } else {
                trainer.enable_ft_weight_qat()?;
                trainer.sync_ft_forward_weights()?;
            }
            let scale_flag = u32::from(ft_qa == FtQa::Qa255);
            assert_eq!(trainer.ft_mirror_qat(), threat_start as u32 | scale_flag);

            let forward_value = |v: f32| if half { (v as f16) as f32 } else { v };
            let check_copy = |trainer: &GpuTrainer| -> Result<(), Box<dyn std::error::Error>> {
                let (forward, _) = trainer.ft_forward_state_to_host_for_test()?;
                let forward = forward.unwrap();
                let export = trainer.weights_for_export()?;
                let mut bytes = Vec::new();
                export.save_quantised(&mut bytes, None)?;
                let loaded = LayerStackWeights::load_quantised(
                    &mut &bytes[..],
                    export.feature_set,
                    width,
                    16,
                    32,
                    2,
                )?;
                assert_eq!(forward.len(), loaded.ft_w.len());
                for (i, (&actual, &exported)) in forward.iter().zip(&loaded.ft_w).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        forward_value(exported).to_bits(),
                        "FT index {i}"
                    );
                }
                assert_eq!(
                    trainer
                        .ft_b_qat
                        .as_ref()
                        .unwrap()
                        .to_host_vec(&trainer.stream)?,
                    loaded.ft_b,
                );
                let qa = ft_qa.scale() as f32;
                let rounded = match ft_qa {
                    FtQa::Qa127 => 190.0,
                    FtQa::Qa255 => 382.0,
                };
                assert_eq!(
                    &loaded.ft_b[..4],
                    &[rounded / qa, -rounded / qa, 32767.0 / qa, -32768.0 / qa]
                );
                if spec.threat_dims() != 0 {
                    assert_eq!(
                        &loaded.ft_w[threat_start + 4..threat_start + 6],
                        &[ft_qa.i8_bound(), -ft_qa.i8_bound()]
                    );
                }
                Ok(())
            };
            check_copy(&trainer)?;
            assert_eq!(trainer.ft_w.to_host_vec(&trainer.stream)?, master);

            // Feed a fixed gradient so the optimizer comparison isolates the STE write path.
            let mut grad = vec![0.0; master.len()];
            for &i in &cols {
                grad[i] = 0.1;
            }
            if spec.ft_factorize() {
                grad[real] = -0.1;
            }
            trainer.ft_w_grad.copy_from_host(&trainer.stream, &grad)?;
            let step = FtFusedStep {
                lr: 0.03,
                step_size: 1.0,
                denom: 0,
                weight_decay: 0.0,
                eps: EPS,
                beta1: 0.0,
                lookahead: true,
            };
            trainer.launch_ft_fused_optimizer(width, 0.03, step)?;
            if trainer.packed_rows() && trainer.partial_fused_output() == 0 {
                trainer.launch_partial_ft_fold()?;
            }
            check_copy(&trainer)?;
            let updated = trainer.ft_w.to_host_vec(&trainer.stream)?;
            for i in cols
                .iter()
                .copied()
                .chain(spec.ft_factorize().then_some(real))
            {
                let fast = (-0.03_f32).mul_add(grad[i], master[i]);
                let expected = RANGER_ALPHA * fast + (1.0 - RANGER_ALPHA) * master[i];
                // The kernel may contract the lookahead blend into an FMA, so allow a few ULPs.
                let ulps = (updated[i].to_bits() as i64 - expected.to_bits() as i64).abs();
                assert!(ulps <= 2, "master index {i}: {} != {expected}", updated[i]);
            }
        }
        Ok(())
    }

    #[test]
    fn ft_weight_clamps_preserve_virtual_rows_and_sync_forward()
    -> Result<(), Box<dyn std::error::Error>> {
        use nnue_train::trainer::TrainerBackend;
        use shogi_features::{EffectBucketConfig, FeatureSet, FtFactorizeMode, ThreatProfile};

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let base = FeatureSet::HalfKaHmMerged.spec();
        let effect = base.with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2);
        let threat = base.with_threat_profile(ThreatProfile::CrossSide);
        let compact = threat.with_threat_width(32);
        for (spec, half, host, clamp_threat) in [
            (
                effect.with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets),
                false,
                false,
                false,
            ),
            (
                effect.with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket),
                true,
                true,
                false,
            ),
            (
                compact
                    .with_ft_factorize()
                    .with_threat_square_factorize()
                    .with_king_region_factorize(),
                true,
                false,
                false,
            ),
            (threat.with_ft_factorize(), false, false, true),
            (compact.with_ft_factorize(), true, true, true),
            (
                effect
                    .with_packed_rows()
                    .with_ft_factorize_mode(FtFactorizeMode::PoolEffectBuckets),
                false,
                false,
                false,
            ),
            (
                effect
                    .with_packed_rows()
                    .with_ft_factorize_mode(FtFactorizeMode::PerEffectBucket),
                true,
                false,
                false,
            ),
        ] {
            let width = 128;
            let mut trainer = GpuTrainer::new(
                &ctx,
                16,
                width,
                16,
                32,
                LayerStackHead::SplitSkip,
                2,
                BucketMode::ProgressKpAbs,
                PrecisionFlags {
                    ft_fp16: half,
                    ft_state_host: host,
                    ..PrecisionFlags::default()
                },
                spec,
                OptimizerKind::Ranger,
                OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                None,
                None,
                &LayerStackInit::default_uniform(),
            )?;
            let piece_elements = spec.piece_rows() * width;
            let virtual_base = spec.ft_weight_len(width);
            let mut master = vec![0.0; spec.train_ft_weight_len(width)];
            master[..6].copy_from_slice(&[1.25, -1.25, 0.25, -0.0, 0.9, -0.9]);
            let threat_width = spec.threat_width(width);
            let pair_starts = spec.threat_factorize_pair_starts();
            let region_base = trainer.king_region_base();
            if spec.king_region_factorize() {
                master[region_base..region_base + 2].copy_from_slice(&[0.75, -0.75]);
            }
            if spec.threat_dims() != 0 {
                master[piece_elements..piece_elements + 4]
                    .copy_from_slice(&[2.0, -2.0, -0.0, 0.25]);
                master[virtual_base - 1] = -1.25;
            }
            if spec.ft_factorize() {
                master[virtual_base..virtual_base + 6]
                    .copy_from_slice(&[0.04, -0.04, -0.25, -0.0, 0.25, -0.25]);
                let (feature, partner) = match spec.effect_bucket_config() {
                    Some(config) => {
                        let feature = config.nb + 1;
                        let partner =
                            if spec.ft_factorize_mode() == FtFactorizeMode::PerEffectBucket {
                                feature
                            } else {
                                1
                            };
                        (feature, partner)
                    }
                    None => (spec.piece_inputs() + 1, 1),
                };
                master[feature * width] = 0.9;
                master[virtual_base + partner * width] = 0.375;
            }
            if !pair_starts.is_empty() {
                let virtual_threat_base =
                    trainer.threat_square_base() - (pair_starts.len() - 1) * threat_width;
                for pair in [0, pair_starts.len() / 2, pair_starts.len() - 2] {
                    let end = piece_elements + pair_starts[pair + 1] * threat_width;
                    let shared = virtual_threat_base + pair * threat_width;
                    master[end - 2..end].copy_from_slice(&[0.875, -0.875]);
                    master[shared + threat_width - 2..shared + threat_width]
                        .copy_from_slice(&[0.375, -0.375]);
                }
            }
            let mut slow = master.clone();
            slow[..2].copy_from_slice(&[-2.0, 2.0]);
            if spec.ft_factorize() {
                slow[virtual_base..virtual_base + 2].copy_from_slice(&[0.375, -0.625]);
            }
            if spec.threat_dims() != 0 {
                slow[piece_elements..piece_elements + 2].copy_from_slice(&[-2.0, 2.0]);
                if !pair_starts.is_empty() {
                    let virtual_threat_base =
                        trainer.threat_square_base() - (pair_starts.len() - 1) * threat_width;
                    slow[virtual_threat_base..virtual_threat_base + 2]
                        .copy_from_slice(&[0.375, -0.625]);
                }
            }
            let merged_before =
                nnue_format::layerstack_weights::coalesce_ft_factorized(&spec, width, &master);
            let merged_slow_before =
                nnue_format::layerstack_weights::coalesce_ft_factorized(&spec, width, &slow);
            trainer.ft_w.copy_from_host(&trainer.stream, &master)?;
            trainer.ft_w_slow.copy_from_host(&trainer.stream, &slow)?;
            assert!(
                trainer
                    .to_layerstack_weights()?
                    .verify_piece_ft_i8_range()
                    .is_err()
            );

            trainer.ft_weight_clamp_i8 = !clamp_threat;
            trainer.threat_weight_clamp_i8 = clamp_threat;
            trainer.ft_weight_clamp_i8_interval = Some(0);
            if clamp_threat {
                assert!(
                    trainer
                        .to_layerstack_weights()?
                        .verify_threat_ft_i8_range()
                        .is_err()
                );
                let exported = trainer.weights_for_export()?;
                exported.verify_threat_ft_i8_range()?;
                assert!(exported.verify_piece_ft_i8_range().is_err());
            }
            trainer.finish_superbatch()?;
            let exported = trainer.to_layerstack_weights()?;
            let clamped_range = if clamp_threat {
                exported.verify_threat_ft_i8_range()?;
                piece_elements..virtual_base
            } else {
                exported.verify_piece_ft_i8_range()?;
                0..piece_elements
            };
            let clamped = trainer.ft_w.to_host_vec(&trainer.stream)?;
            let clamped_slow = trainer.ft_w_slow.to_host_vec(&trainer.stream)?;
            let merged_slow = nnue_format::layerstack_weights::coalesce_ft_factorized(
                &spec,
                width,
                &clamped_slow,
            );
            for i in 0..master.len() {
                let selected = clamped_range.contains(&i);
                if selected {
                    assert!((-1.0..=1.0).contains(&exported.ft_w[i]), "FT element {i}");
                    assert!(
                        (-1.0..=1.0).contains(&merged_slow[i]),
                        "slow FT element {i}"
                    );
                }
                if !selected || (-1.0..=1.0).contains(&merged_before[i]) {
                    assert_eq!(clamped[i].to_bits(), master[i].to_bits());
                }
                if !selected || (-1.0..=1.0).contains(&merged_slow_before[i]) {
                    assert_eq!(clamped_slow[i].to_bits(), slow[i].to_bits());
                }
            }
            if half {
                let mirror = trainer
                    .partial_ft_w_h
                    .as_ref()
                    .or(trainer.ft_w_h.as_ref())
                    .unwrap();
                let mirror = mirror.to_host_vec(&trainer.stream)?;
                for (&actual, &expected) in mirror.iter().zip(&exported.ft_w) {
                    assert_eq!(actual.to_bits(), (expected as f16).to_bits());
                }
                assert_eq!(mirror.len(), exported.ft_w.len());
            } else {
                assert_eq!(
                    trainer
                        .ft_w_fold32
                        .as_ref()
                        .unwrap_or(&trainer.ft_w)
                        .to_host_vec(&trainer.stream)?,
                    exported.ft_w
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ft_weight_clamp_i8_saves_leave_live_weights_untouched()
    -> Result<(), Box<dyn std::error::Error>> {
        use nnue_train::trainer::{OutputFormat, TrainerBackend};
        use shogi_features::{FeatureSet, ThreatProfile};

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::CrossSide)
            .with_threat_width(32)
            .with_ft_factorize();
        let width = 128;
        let threat_start = spec.base_ft_in() * width;
        let mut trainer = GpuTrainer::new(
            &ctx,
            16,
            width,
            16,
            32,
            LayerStackHead::SplitSkip,
            2,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                ft_fp16: true,
                ..PrecisionFlags::default()
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        trainer.ft_weight_clamp_i8 = true;
        trainer.threat_weight_clamp_i8 = true;
        trainer.ft_weight_clamp_i8_interval = Some(2);
        trainer.step(
            &BatchData::smoke_dummy(16, spec).as_ref(),
            0.0,
            0.0,
            LossKind::Sigmoid { scale: 1.0 },
        )?;

        let mut master = vec![0.0; spec.train_ft_weight_len(width)];
        master[..3].copy_from_slice(&[0.875, -1.25, -0.0]);
        master[spec.ft_weight_len(width)] = 0.375;
        master[threat_start..threat_start + 2].copy_from_slice(&[-1.25, 1.5]);
        let mut slow = master.clone();
        slow[0] = -2.0;
        trainer.ft_w.copy_from_host(&trainer.stream, &master)?;
        trainer.ft_w_slow.copy_from_host(&trainer.stream, &slow)?;
        trainer.sync_ft_forward_weights()?;

        let read_forward_bits =
            |trainer: &GpuTrainer| -> Result<Vec<u16>, Box<dyn std::error::Error>> {
                Ok(trainer
                    .partial_ft_w_h
                    .as_ref()
                    .unwrap()
                    .to_host_vec(&trainer.stream)?
                    .into_iter()
                    .map(f16::to_bits)
                    .collect())
            };
        let forward = read_forward_bits(&trainer)?;
        let assert_live_weights = |trainer: &GpuTrainer| -> Result<(), Box<dyn std::error::Error>> {
            for (buffer, expected) in [(&trainer.ft_w, &master), (&trainer.ft_w_slow, &slow)] {
                let actual = buffer.to_host_vec(&trainer.stream)?;
                assert!(
                    actual
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected.iter().map(|v| v.to_bits()))
                );
            }
            assert_eq!(read_forward_bits(trainer)?, forward);
            Ok(())
        };

        let path = std::env::temp_dir().join(format!("tatara-ft-clamp-{}.bin", std::process::id()));
        trainer.save_checkpoint(&path, None, OutputFormat::Tatara)?;
        assert_live_weights(&trainer)?;
        let saved = LayerStackWeights::load_quantised(
            &mut std::fs::File::open(&path)?,
            spec.without_ft_factorize(),
            width,
            16,
            32,
            2,
        )?;
        std::fs::remove_file(&path)?;
        saved.verify_piece_ft_i8_range()?;
        saved.verify_threat_ft_i8_range()?;
        assert_eq!(saved.ft_w[..2], [1.0, -1.0]);
        assert_eq!(saved.ft_w[threat_start..threat_start + 2], [-1.0, 1.0]);

        let path = path.with_extension("ckpt");
        trainer.save_raw_checkpoint(
            &path,
            1,
            &CheckpointProducer::run_id_only("ft-clamp"),
            None,
        )?;
        assert_live_weights(&trainer)?;
        let zeros = vec![0.0; master.len()];
        trainer.ft_w.copy_from_host(&trainer.stream, &zeros)?;
        trainer.ft_w_slow.copy_from_host(&trainer.stream, &zeros)?;
        trainer.sync_ft_forward_weights()?;
        trainer.load_raw_checkpoint(&path, false)?;
        trainer.sync_ft_forward_weights()?;
        std::fs::remove_file(path)?;
        assert_eq!(trainer.step_count, 1);
        assert_live_weights(&trainer)?;

        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            master[threat_start] = value;
            trainer.ft_w.copy_from_host(&trainer.stream, &master)?;
            assert!(
                trainer
                    .weights_for_export()
                    .unwrap_err()
                    .to_string()
                    .contains("non-finite")
            );
        }
        Ok(())
    }

    #[test]
    fn dense_concat_gpu_forward_and_backward_match_cpu() -> Result<(), Box<dyn std::error::Error>> {
        use nnue_format::dense_concat;
        use shogi_features::FeatureSet;

        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let (batch_size, ft, l1, l2, buckets) = (16, 128, 16, 64, 2);
        let spec = FeatureSet::HalfKp.spec();
        let loss = LossKind::Sigmoid { scale: 1.0 };
        let mut trainer = GpuTrainer::new(
            &ctx,
            batch_size,
            ft,
            l1,
            l2,
            LayerStackHead::DenseConcat,
            buckets,
            BucketMode::ProgressKpAbs,
            PrecisionFlags::default(),
            spec,
            OptimizerKind::RAdam,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        trainer.freeze_ft = true;
        let mut weights = trainer.to_layerstack_weights()?;
        weights.ft_b.fill(0.5);
        for (i, value) in weights.l1_b.iter_mut().enumerate() {
            *value = (2 * (i as i32 % 8) - 7) as f32 / 12.0;
        }
        for (i, value) in weights.l2_b.iter_mut().enumerate() {
            *value = (2 * (i as i32 % 8) - 7) as f32 / 10.0;
        }
        for (i, value) in weights.l3_w.iter_mut().enumerate() {
            *value = (i as i32 % 13 - 6) as f32 / 64.0;
        }
        weights.l3_b.fill(0.33);
        trainer.load_layerstack_weights(&weights)?;
        trainer.sync_ft_forward_weights()?;
        let mut batch = BatchData::smoke_dummy(batch_size, spec);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % buckets) as i32;
        }
        let forward = trainer.validate(&batch.as_ref(), 0.0, loss)?;
        let combined = trainer.combined_original_order_for_test(batch_size)?;
        for (row, (input, &got)) in combined
            .chunks_exact(ft)
            .zip(&forward.net_output)
            .enumerate()
        {
            let want = dense_concat::forward(&weights, batch.bucket_idx[row] as usize, input);
            assert!((got - want).abs() < 2e-5, "row {row}: {got} vs {want}");
        }

        trainer.skip_optimizer_for_test = true;
        trainer.step(&batch.as_ref(), 0.01, 0.0, loss)?;
        let doutput = trainer.ws.dy_net_output.to_host_vec(&trainer.stream)?;
        let dl1 = trainer.ws.dl1_total.to_host_vec(&trainer.stream)?;
        let dl2 = trainer.ws.dl2_out.to_host_vec(&trainer.stream)?;
        let l2_in = 2 * l1;
        let l3_in = l2_in + 2 * l2;
        let mut l2_weight_grad = vec![0.0; weights.l2_w.len()];
        let mut l3_weight_grad = vec![0.0; weights.l3_w.len()];
        let activate = |values: &[f32]| {
            let mut activated: Vec<_> = values
                .iter()
                .map(|&x| (x * x * L1_SQR_SCALE).clamp(0.0, 1.0))
                .collect();
            activated.extend(values.iter().map(|&x| x.clamp(0.0, 1.0)));
            activated
        };
        for (row, input) in combined.chunks_exact(ft).enumerate() {
            let bucket = batch.bucket_idx[row] as usize;
            let first: Vec<_> = (0..l1)
                .map(|col| {
                    let index = bucket * l1 + col;
                    let bias = weights.l1_b[index] + weights.l1_shared_bias[col];
                    input.iter().enumerate().fold(bias, |sum, (i, &x)| {
                        sum + x
                            * (weights.l1_w[index * ft + i]
                                + weights.l1_shared_weight[i * l1 + col])
                    })
                })
                .collect();
            let second_input = activate(&first);
            let second: Vec<_> = (0..l2)
                .map(|col| {
                    let index = bucket * l2 + col;
                    second_input
                        .iter()
                        .enumerate()
                        .fold(weights.l2_b[index], |sum, (i, &x)| {
                            sum + x * weights.l2_w[index * l2_in + i]
                        })
                })
                .collect();
            let output_weights = &mut l3_weight_grad[bucket * l3_in..][..l3_in];
            for (grad, x) in output_weights
                .iter_mut()
                .zip(second_input.iter().copied().chain(activate(&second)))
            {
                *grad += doutput[row] * x;
            }
            for (layer, grads, dim) in [(1, &dl1, l1), (2, &dl2, l2)] {
                for col in 0..dim {
                    let index = bucket * dim + col;
                    fn bias(w: &mut LayerStackWeights, layer: usize) -> &mut [f32] {
                        if layer == 1 { &mut w.l1_b } else { &mut w.l2_b }
                    }
                    let delta = 0.001;
                    let original = bias(&mut weights, layer)[index];
                    bias(&mut weights, layer)[index] = original + delta;
                    let plus = dense_concat::forward(&weights, bucket, input);
                    bias(&mut weights, layer)[index] = original - delta;
                    let minus = dense_concat::forward(&weights, bucket, input);
                    bias(&mut weights, layer)[index] = original;
                    let want = (plus - minus) / (2.0 * delta) * doutput[row];
                    if layer == 2 {
                        let weight_row = &mut l2_weight_grad[index * l2_in..][..l2_in];
                        for (grad, &x) in weight_row.iter_mut().zip(&second_input) {
                            *grad += want * x;
                        }
                    }
                    let got = grads[row * dim + col];
                    assert!(
                        (got - want).abs() < 2e-6,
                        "row {row}, L{layer}[{col}]: {got} vs {want}"
                    );
                }
            }
        }
        for (layer, device, expected, tolerance) in [
            (2, &trainer.l2_w_grad, l2_weight_grad, 2e-5),
            (3, &trainer.l3_w_grad, l3_weight_grad, 2e-6),
        ] {
            let actual = device.to_host_vec(&trainer.stream)?;
            assert_eq!(actual.len(), expected.len());
            for (index, (got, want)) in actual.into_iter().zip(expected).enumerate() {
                assert!(
                    (got - want).abs() < tolerance,
                    "L{layer} weight {index}: {got} vs {want}"
                );
            }
        }

        {
            use nnue_format::layerstack_weights::{QA, QB};
            let mut bytes = Vec::new();
            weights.save_quantised(&mut bytes, None)?;
            let (exported, biases) = LayerStackWeights::load_quantised_for_integer_eval(
                &mut bytes.as_slice(),
                spec,
                ft,
                l1,
                l2,
                buckets,
                false,
            )?;
            trainer.configure_qat(Some(crate::qat::QatMode::Dense))?;
            let forward = trainer.validate(&batch.as_ref(), 0.0, loss)?;
            let combined = trainer.combined_original_order_for_test(batch_size)?;
            for (row, (input, &got)) in combined
                .chunks_exact(ft)
                .zip(&forward.net_output)
                .enumerate()
            {
                let integer: Vec<_> = input
                    .iter()
                    .map(|&x| (x * QA as f32).round() as u8)
                    .collect();
                let raw = dense_concat::forward_quantised(
                    &exported,
                    &biases,
                    batch.bucket_idx[row] as usize,
                    &integer,
                );
                let want = (f64::from(raw) / f64::from(QA * QB)) as f32;
                assert_eq!(got, want, "row {row}");
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native"))]
mod checkpoint_snapshot_tests;
#[cfg(feature = "native")]
mod dense_rows;
#[cfg(feature = "native")]
mod ft_interval;
#[cfg(feature = "native")]
mod int8_gradient;
#[cfg(feature = "native")]
mod kept_rows;
#[cfg(feature = "native")]
mod lazy_moments;
#[cfg(feature = "native")]
mod optimizer_rows;
#[cfg(all(test, feature = "native"))]
mod option_combination_tests;
#[cfg(feature = "native")]
pub(crate) use optimizer_rows::OptimizerRows;
#[cfg(all(test, feature = "native"))]
mod packed_input_tests;
#[cfg(feature = "native")]
pub(crate) mod sampling;
#[cfg(feature = "native")]
mod speed;
