//! Launches the sparse FT gather over a list of the rows it writes instead of over every row.
use super::*;

/// Fewest list entries a grid covers, so that a short list of an earlier step still leaves enough
/// blocks for the whole GPU.
const MIN_ENTRIES: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GatherRows {
    All,
    /// The grid covers the given number of list entries, or an estimate from an earlier step.
    Listed(Option<usize>),
}

impl GatherRows {
    /// `applies` tells whether the run gathers column pairs of packed rows, as the lists require.
    pub(super) fn at_start(
        applies: bool,
        forward_only: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let request = std::env::var_os("TATARA_GATHER_ROWS").unwrap_or_else(|| "all".into());
        let rows = Self::parse(request.to_str().unwrap_or_default())?;
        let Self::Listed(entries) = rows else {
            return Ok(rows);
        };
        if applies {
            let grid = match entries {
                Some(n) => format!("{n} entries"),
                None => "the length of an earlier step's list".into(),
            };
            println!("[threat] gather grid: listed rows only, sized by {grid}");
            return Ok(rows);
        }
        if !forward_only {
            println!("[threat] TATARA_GATHER_ROWS has no effect with these options");
        }
        Ok(Self::All)
    }

    fn parse(request: &str) -> Result<Self, &'static str> {
        let entries = |n: &str| n.parse().ok().filter(|&n: &usize| n > 0);
        match request.split_once(':') {
            None if request == "all" => Ok(Self::All),
            None if request == "list" => Ok(Self::Listed(None)),
            Some(("list", n)) if entries(n).is_some() => Ok(Self::Listed(entries(n))),
            _ => Err(
                "TATARA_GATHER_ROWS must be all, list, or list:N with a positive number of list entries per launch",
            ),
        }
    }
}

pub(super) struct GatherRowList {
    /// List entries per launch; `None` follows the lists of earlier steps.
    entries: Option<usize>,
    rows: DeviceBuffer<u32>,
    /// Entries of the piece and the Threat section.
    counts: DeviceBuffer<u32>,
    /// Host-mapped copy of `counts` for each of the two gathers of a step.
    reported: DeviceBuffer<u32>,
}

/// List entries that the grid covers in a section of `rows` rows whose latest known list had
/// `reported` entries. Longer lists wrap around in the grid, so an outdated number costs only time.
fn grid_entries(fixed: Option<usize>, reported: usize, rows: usize) -> usize {
    let entries = match (fixed, reported) {
        (Some(entries), _) => entries,
        (None, 0) => rows,
        (None, n) => (n + n / 16).max(MIN_ENTRIES),
    };
    entries.min(rows)
}

impl GatherRowList {
    pub(super) fn new(
        stream: &CudaStream,
        real_rows: usize,
        entries: Option<usize>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Ok(Self {
            entries,
            rows: DeviceBuffer::zeroed(stream, real_rows)?,
            counts: DeviceBuffer::zeroed(stream, 2)?,
            reported: DeviceBuffer::zeroed_mapped(stream, 4)?,
        })
    }

    /// Gathers the side to move from `stm` and the other side from the workspace's index.
    pub(super) fn gather_both(
        &self,
        trainer: &GpuTrainer,
        stm: &StmInverseIndex,
        scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.gather(trainer, Some(stm), 0, scale)
    }

    /// Gathers one side from the workspace's index. The first side also initializes the rows that
    /// only the second one adds to.
    pub(super) fn gather_side(
        &self,
        trainer: &GpuTrainer,
        side: usize,
        scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.gather(trainer, None, side, scale)
    }

    fn gather(
        &self,
        trainer: &GpuTrainer,
        stm: Option<&StmInverseIndex>,
        side: usize,
        scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ws = &trainer.ws;
        let (stream, module) = (&trainer.stream, &trainer.module);
        let window_rows = trainer.ft_window_rows();
        let add = match (side, window_rows) {
            (0, None) => 0_u32,
            (0, Some(_)) => 2,
            _ => 1,
        };
        // The kernels read the window's mask and the factors only when they exist.
        let window_rows = window_rows.unwrap_or(&ws.ft_active_rows);
        let sampled = trainer.sampling.is_some();
        let factors = trainer
            .sampling
            .as_ref()
            .map_or(&trainer.ft_w_grad, |s| &s.factors);
        let first_offsets = stm.map_or(&ws.feat_offsets, |stm| &stm.offsets);
        let spec = trainer.feature_set;
        let (base, threats) = (spec.base_ft_in(), spec.threat_dims());
        const LIST_BLOCK: usize = 1024;
        let blocks = base.div_ceil(LIST_BLOCK) + threats.div_ceil(LIST_BLOCK);
        let config = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (LIST_BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        memset_zero(stream, &self.counts)?;
        // SAFETY: the masks and the list have one entry per real row and the offsets one more.
        // The grid covers both sections, and each block writes the places it reserved.
        unsafe {
            cuda_launch! {
                kernel: ft_gather_row_list, stream: stream, module: module, config: config,
                args: [slice(first_offsets), slice(ws.feat_offsets), slice(ws.ft_active_rows),
                       slice(window_rows), slice(self.rows), slice(self.counts), base as u32,
                       threats as u32, add]
            }
        }?;
        let rows = ws.ft_out;
        let [stm_gradient, nstm_gradient] = [&ws.dft_stm_out_h, &ws.dft_nstm_out_h]
            .map(|side| side.as_ref().expect("FP16 gradients allocated"));
        let by_row = matches!(
            trainer.partial_gather,
            PartialGather::Row | PartialGather::Interleaved
        );
        for (section, (first, count, width)) in
            [(0, base, rows), (base, threats, spec.threat_width(rows))]
                .into_iter()
                .enumerate()
        {
            if count == 0 {
                continue;
            }
            let slot = 2 * side + section;
            let reported = self.reported.peek_mapped(slot).unwrap_or_default() as usize;
            let entries = grid_entries(self.entries, reported, count);
            let config = if by_row {
                partial_ft_gather_row_config(0, entries, rows, width)?
            } else {
                partial_ft_gather_tile_config(entries, width, trainer.gather_block)
            };
            if let Some(stm) = stm {
                // SAFETY: both indices address the same batch, the list names every row of the
                // section at most once and each thread owns aligned column pairs of its entries.
                unsafe {
                    cuda_launch! {
                        kernel: ft_gather_listed_interleaved, stream: stream, module: module, config: config,
                        args: [slice(stm_gradient), slice(stm.positions), slice(stm.offsets),
                               slice(nstm_gradient), slice(ws.feat_positions), slice(ws.feat_offsets),
                               slice(trainer.ft_w_grad), slice(factors), slice(window_rows),
                               slice(self.rows), slice(self.counts), slice(self.reported),
                               first as u32, section as u32, slot as u32, rows as u32, width as u32,
                               add, scale, u32::from(sampled), u32::from(by_row)]
                    }
                }?;
            } else {
                let gradient = [stm_gradient, nstm_gradient][side];
                // SAFETY: as above, with the index of one side.
                unsafe {
                    cuda_launch! {
                        kernel: ft_gather_listed_side, stream: stream, module: module, config: config,
                        args: [slice(gradient), slice(ws.feat_positions), slice(ws.feat_offsets),
                               slice(trainer.ft_w_grad), slice(factors), slice(window_rows),
                               slice(self.rows), slice(self.counts), slice(self.reported),
                               first as u32, section as u32, slot as u32, rows as u32, width as u32,
                               add, scale, u32::from(sampled), u32::from(by_row)]
                    }
                }?;
            }
        }
        Ok(())
    }

    /// Lengths of the piece and the Threat list of each gather of the latest step.
    #[cfg(test)]
    pub(super) fn reported_for_test(
        &self,
        stream: &CudaStream,
    ) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        stream.synchronize()?;
        (0..4)
            .map(|slot| {
                self.reported
                    .peek_mapped(slot)
                    .ok_or_else(|| "mapped".into())
            })
            .collect()
    }
}

#[cfg(test)]
impl GpuTrainer {
    /// Uses the full grid for `None` and otherwise a list with the given entries per launch.
    pub(super) fn list_gather_rows_for_test(
        &mut self,
        list: Option<Option<usize>>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.gather_row_list = list
            .map(|entries| GatherRowList::new(&self.stream, self.ws.ft_in, entries))
            .transpose()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trainer_layerstack::dense_rows::tests::{FT_OUT, LOSS, batch, trainer};
    use nnue_train::experiment::SpeedOptions;

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    #[test]
    fn request_and_grid_size() {
        assert_eq!(GatherRows::parse("all"), Ok(GatherRows::All));
        assert_eq!(GatherRows::parse("list"), Ok(GatherRows::Listed(None)));
        assert_eq!(GatherRows::parse("list:7"), Ok(GatherRows::Listed(Some(7))));
        for request in ["", "list:", "list:0", "all:3", "rows"] {
            assert!(GatherRows::parse(request).is_err(), "{request}");
        }
        assert_eq!(grid_entries(None, 0, 5000), 5000);
        assert_eq!(grid_entries(None, 3, 5000), MIN_ENTRIES);
        assert_eq!(grid_entries(None, 3, 500), 500);
        assert_eq!(grid_entries(None, 3200, 5000), 3400);
        assert_eq!(grid_entries(None, 4900, 5000), 5000);
        assert_eq!(grid_entries(Some(1), 4900, 5000), 1);
    }

    /// The gather of the latest step over again, starting from a value that no sum produces.
    /// Without the index of the side to move, both sides read the index that is left.
    fn regather(
        t: &mut GpuTrainer,
        list: Option<Option<usize>>,
        start: &[f32],
    ) -> Result<Vec<u32>> {
        t.list_gather_rows_for_test(list)?;
        t.ft_w_grad.copy_from_host(&t.stream, start)?;
        const SCALE: f32 = 0.013;
        if let Some(stm) = &t.stm_index {
            t.launch_ft_gather_interleaved(stm, SCALE)?;
        } else {
            for side in 0..2 {
                match &t.sampling {
                    Some(s) => s.gather(t, side, SCALE, true, t.ft_window_rows())?,
                    None => t.launch_partial_ft_gather(side, SCALE, true)?,
                }
            }
        }
        let real = t.feature_set.ft_weight_len(FT_OUT);
        let mut bits = t.ft_w_grad.to_host_vec(&t.stream)?;
        bits.truncate(real);
        Ok(bits.into_iter().map(f32::to_bits).collect())
    }

    /// Rows that a gather over all rows changes: those with a reference and those it zeroes.
    fn expected_counts(t: &GpuTrainer, side: usize) -> Result<[u32; 2]> {
        let active = t.ws.ft_active_rows.to_host_vec(&t.stream)?;
        let window = t
            .ft_window_rows()
            .map(|w| w.to_host_vec(&t.stream))
            .transpose()?;
        let mut offsets = vec![t.ws.feat_offsets.to_host_vec(&t.stream)?];
        if let Some(stm) = &t.stm_index {
            offsets.push(stm.offsets.to_host_vec(&t.stream)?);
        }
        let mut counts = [0; 2];
        for (f, &live) in active.iter().enumerate() {
            let adds = side == 1 || window.as_ref().is_some_and(|w| w[f] != 0);
            let used = offsets.iter().any(|o| o[f] != o[f + 1]);
            let section = usize::from(f >= t.feature_set.base_ft_in());
            counts[section] += u32::from(used || (live != 0 && !adds));
        }
        Ok(counts)
    }

    /// Bit-identical to the gather over all rows for every layout, whatever the grid covers.
    #[test]
    fn listed_gathers_match_the_full_grid() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for (gather, width, keep, dense_rows, window) in [
            (PartialGather::Interleaved, 160, 1.0, None, false),
            (PartialGather::Interleaved, FT_OUT, 0.5, None, false),
            (PartialGather::Interleaved, 160, 0.5, Some(128), true),
            (PartialGather::InterleavedTile, FT_OUT, 1.0, None, false),
            (PartialGather::InterleavedTile, 160, 0.5, None, true),
            (PartialGather::InterleavedTile, FT_OUT, 0.5, Some(128), true),
            (PartialGather::Tile, 160, 1.0, None, false),
            (PartialGather::Tile, FT_OUT, 0.5, Some(128), false),
            (PartialGather::Tile, 160, 0.5, Some(128), true),
            (PartialGather::Row, 160, 1.0, None, false),
            (PartialGather::Row, FT_OUT, 0.5, Some(128), true),
        ] {
            let name = format!("{gather:?} {width} {keep} {dense_rows:?} window={window}");
            let mut t = trainer(&ctx, width, gather)?;
            t.configure_ft_sampling(keep, 7)?;
            t.configure_speed(SpeedOptions {
                ft_dense_rows: dense_rows,
                ft_update_interval: window.then_some(3),
                ..Default::default()
            })?;
            let real_rows = t.feature_set.ft_in();
            // An odd seed gives a shorter batch.
            for seed in 0..2 {
                let batch = batch(t.feature_set, seed);
                t.list_gather_rows_for_test(Some(None))?;
                t.step(&batch.as_ref(), 1e-3, 0.0, LOSS)?;
                let last = usize::from(t.stm_index.is_none());
                let list = t.gather_row_list.as_ref().unwrap();
                let stepped = list.reported_for_test(&t.stream)?;
                if !window {
                    assert_eq!(
                        stepped[2 * last..][..2],
                        expected_counts(&t, last)?,
                        "{name}"
                    );
                }
                if window {
                    // Active rows with and without a gradient of the window, and unused ones.
                    let rows: Vec<u32> = (0..real_rows as u32).map(|f| f % 3 % 2).collect();
                    t.open_ft_window_for_test(&rows)?;
                }
                let start = vec![f32::from_bits(0x3f12_3457); t.ft_w_grad.len()];
                let expected = regather(&mut t, None, &start)?;
                let written = expected.iter().filter(|&&b| b != 0x3f12_3457).count();
                assert!(written > 10_000, "{name}");
                let counts = expected_counts(&t, 0)?;
                assert!(counts.iter().all(|&n| n > 100), "{name} {counts:?}");
                for entries in [Some(1), Some(97), Some(counts[1] as usize), None] {
                    let actual = regather(&mut t, Some(entries), &start)?;
                    assert!(actual == expected, "{name} seed={seed} {entries:?}");
                    let list = t.gather_row_list.as_ref().unwrap();
                    assert_eq!(list.reported_for_test(&t.stream)?[..2], counts, "{name}");
                }
            }
        }
        Ok(())
    }

    /// The grid follows an earlier step, so the first long list after a short one exceeds it.
    #[test]
    fn a_grid_for_a_short_list_covers_a_long_one() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(4)?;
        for gather in [PartialGather::InterleavedTile, PartialGather::Interleaved] {
            let mut t = trainer(&ctx, 160, gather)?;
            t.configure_ft_sampling(1.0, 7)?;
            t.list_gather_rows_for_test(Some(None))?;
            let long = batch(t.feature_set, 0);
            let mut short = batch(t.feature_set, 0);
            for nnz in &mut short.nnz[16..] {
                *nnz = 0;
            }
            t.step(&short.as_ref(), 1e-3, 0.0, LOSS)?;
            let list = t.gather_row_list.as_ref().unwrap();
            let threats = list.reported_for_test(&t.stream)?[1] as usize;
            assert!(threats > 0 && threats < MIN_ENTRIES, "{threats}");
            t.step(&long.as_ref(), 1e-3, 0.0, LOSS)?;
            let list = t.gather_row_list.as_ref().unwrap();
            let threats = list.reported_for_test(&t.stream)?[1] as usize;
            assert!(threats > MIN_ENTRIES, "{threats}");
            let stepped = t.ft_w_grad.to_host_vec(&t.stream)?;
            // The same scale as in the step, on the index that the step left.
            t.list_gather_rows_for_test(None)?;
            let scale = 1.0 / (FT_DFT_FP16_BASE_SCALE * long.n_pos as f32);
            t.launch_ft_gather_interleaved(t.stm_index.as_ref().unwrap(), scale)?;
            let real = t.feature_set.ft_weight_len(FT_OUT);
            let expected = t.ft_w_grad.to_host_vec(&t.stream)?;
            assert!(
                stepped[..real]
                    .iter()
                    .zip(&expected[..real])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        Ok(())
    }
}
