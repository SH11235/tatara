use super::{
    CudaModule, CudaStream, DeviceBuffer, LaunchConfig, cuda_launch, partial_ft_gather_row_config,
};

use nnue_train::dataloader::Batch;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn pick(batch: &Batch, rows: usize, limit: usize) -> Vec<[usize; 2]> {
    const FLOOR: usize = 8;
    let spec = batch.feature_set;
    let features = spec.ft_in();
    let base = spec.base_ft_in();
    let positions = || {
        [&batch.stm_indices, &batch.nstm_indices]
            .into_iter()
            .flat_map(|side| {
                side.chunks_exact(batch.max_active)
                    .zip(&batch.nnz[..batch.n_positions])
                    .map(|(row, &n)| &row[..n as usize])
            })
    };
    let mut freq = vec![0usize; features];
    for &f in positions().flatten() {
        if let Some(n) = freq.get_mut(f as usize) {
            *n += 1;
        }
    }
    // Index sorted suffixes so each worker stores one row of the co-occurrence matrix.
    let mut suffixes: Vec<_> = freq
        .iter()
        .map(|&n| Vec::with_capacity(if n >= FLOOR { n } else { 0 }))
        .collect();
    let mut ids = Vec::new();
    for row in positions() {
        let start = ids.len();
        ids.extend(
            row.iter()
                .copied()
                .filter(|&f| freq.get(f as usize).is_some_and(|&n| n >= FLOOR)),
        );
        ids[start..].sort_unstable();
        let split = start + ids[start..].partition_point(|&f| (f as usize) < base);
        for (lo, hi) in [(start, split), (split, ids.len())] {
            for i in lo..hi {
                if i + 1 < hi {
                    suffixes[ids[i] as usize].push((i + 1)..hi);
                }
            }
        }
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get().min(6))
        .min(batch.n_positions.div_ceil(4096).max(1));
    let score = |worker| {
        // Tag counts by the first feature to avoid clearing sparse rows.
        let mut counts = vec![(usize::MAX, 0usize); features];
        let mut qualified = Vec::new();
        let mut candidates = Vec::new();
        for (a, ranges) in suffixes.iter().enumerate().skip(worker).step_by(workers) {
            for range in ranges {
                for &b in &ids[range.clone()] {
                    let b = b as usize;
                    if counts[b].0 != a {
                        counts[b] = (a, 0);
                    }
                    counts[b].1 += 1;
                    if counts[b].1 == FLOOR {
                        qualified.push(b);
                    }
                }
            }
            let width = if a < base {
                rows
            } else {
                spec.threat_width(rows)
            };
            for b in qualified.drain(..) {
                let n = counts[b].1;
                if a != b {
                    candidates.push((std::cmp::Reverse(n * width), [a, b]));
                }
            }
        }
        candidates
    };
    let mut candidates = if workers == 1 {
        score(0)
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|worker| scope.spawn(move || score(worker)))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        })
    };
    candidates.sort_unstable();
    let mut used = vec![false; features];
    candidates
        .into_iter()
        .filter_map(|(_, [a, b])| {
            if used[a] || used[b] {
                return None;
            }
            used[a] = true;
            used[b] = true;
            Some([a, b])
        })
        .take(limit)
        .collect()
}

fn skip_if_out_of_memory<T>(result: Result<T>, optional: bool) -> Result<Option<T>> {
    match result {
        Err(error) if optional && gpu_runtime::is_out_of_memory(error.as_ref()) => {
            println!("[ft] training without pairs: not enough GPU memory ({error})");
            Ok(None)
        }
        result => result.map(Some),
    }
}

impl super::GpuTrainer {
    pub(super) fn select_ft_pairs(&mut self, batch: &Batch) -> Result<usize> {
        if self.ft_pair_limit == 0 {
            return Ok(0);
        }
        let spec = self.feature_set;
        if batch.feature_set != spec {
            return Err("FT pairing requires matching training features".into());
        }
        let rows = self.ws.ft_out;
        let start = std::time::Instant::now();
        let pairs = pick(batch, rows, self.ft_pair_limit);
        let count = pairs.len();
        println!(
            "[ft] selected {count} disjoint pairs in {:.3}s",
            start.elapsed().as_secs_f64()
        );
        if count == 0 {
            return Ok(0);
        }
        let stream = &self.stream;
        let n = spec.ft_in() + count;
        let batch_size = self.ws.len_batch;
        let allocate = || -> Result<_> {
            let plan = PairRows::new(
                stream,
                pairs,
                [
                    spec.base_ft_in(),
                    spec.ft_in(),
                    rows,
                    spec.threat_width(rows),
                ],
                batch_size,
                spec.max_active(),
            )?;
            let index = [n, n + 1, n.div_ceil(1024), n.div_ceil(1024) + 1, n]
                .map(|len| DeviceBuffer::zeroed(stream, len));
            Ok((plan, index))
        };
        let install = allocate().and_then(|(plan, [counts, offsets, sums, starts, next])| {
            Ok((plan, counts?, offsets?, sums?, starts?, next?))
        });
        let Some((plan, counts, offsets, sums, starts, next)) =
            skip_if_out_of_memory(install, self.ft_pairs_optional)?
        else {
            return Ok(0);
        };
        self.ws.feat_counts = counts;
        self.ws.feat_offsets = offsets;
        self.ws.feat_block_sums = sums;
        self.ws.feat_block_offsets = starts;
        self.ws.feat_write_ctr = next;
        // Pair sums are added after the per-perspective gathers, so both use the shared index.
        self.stm_index = None;
        self.pair_rows = Some(plan);
        Ok(count)
    }
}

pub(super) struct PairRows {
    lookup: DeviceBuffer<i32>,
    endpoints: DeviceBuffer<u32>,
    pub(super) indices: DeviceBuffer<i32>,
    pieces: u32,
    config: LaunchConfig,
    features: usize,
    base: usize,
    rows: usize,
    width: usize,
    stride: usize,
}

impl PairRows {
    fn new(
        stream: &CudaStream,
        mut pairs: Vec<[usize; 2]>,
        [base, features, rows, width]: [usize; 4],
        batch: usize,
        stride: usize,
    ) -> Result<Self> {
        if features + pairs.len() > 1024 * 1024 {
            return Err("FT pair table exceeds prefix scan capacity".into());
        }
        pairs.sort_by_key(|p| p[0] >= base);
        let pieces = pairs.partition_point(|p| p[0] < base);
        let config = partial_ft_gather_row_config(pieces, pairs.len() - pieces, rows, width)?;
        let mut lookup = vec![0; features];
        for (i, &[a, b]) in pairs.iter().enumerate() {
            let id = (i + 1) as i32;
            lookup[a] = id;
            lookup[b] = -id;
        }
        let endpoints: Vec<_> = pairs.into_iter().flatten().map(|f| f as u32).collect();
        Ok(Self {
            lookup: DeviceBuffer::from_host(stream, &lookup)?,
            endpoints: DeviceBuffer::from_host(stream, &endpoints)?,
            indices: DeviceBuffer::zeroed(stream, batch * stride)?,
            pieces: pieces as u32,
            config,
            features,
            base,
            rows,
            width,
            stride,
        })
    }

    pub(super) fn count(
        &self,
        stream: &CudaStream,
        module: &CudaModule,
        indices: &DeviceBuffer<i32>,
        nnz: &DeviceBuffer<i32>,
        counts: &DeviceBuffer<u32>,
        batch: usize,
    ) -> Result<()> {
        let config = LaunchConfig {
            grid_dim: (batch as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block owns each position, and signed lookup IDs map into the appended count range.
        unsafe {
            cuda_launch! {
                kernel: count_ft_disjoint_rows, stream: stream, module: module, config: config,
                args: [slice(indices), slice(nnz), slice(self.lookup), slice(self.indices),
                       slice(counts), self.features as u32, self.stride as u32]
            }
        }?;
        Ok(())
    }

    pub(super) fn gather(
        &self,
        stream: &CudaStream,
        module: &CudaModule,
        gradient: &DeviceBuffer<f16>,
        index: (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        result: &DeviceBuffer<f32>,
        scale: f32,
    ) -> Result<()> {
        let (positions, offsets) = index;
        // SAFETY: disjoint endpoints index initialized real rows and the scan includes every pair.
        unsafe {
            cuda_launch! {
                kernel: gather_ft_shared_rows, stream: stream, module: module, config: self.config,
                args: [slice(gradient), slice(positions), slice(offsets), slice(result),
                       slice(self.endpoints), self.features as u32, self.base as u32,
                       self.rows as u32, self.width as u32, self.pieces, scale]
            }
        }?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{Batch, Result, pick, skip_if_out_of_memory};
    use clap::Parser;
    use nnue_train::trainer::TrainerBackend;
    use shogi_features::{FeatureSet, ThreatProfile, threat::ThreatSquareFactors};

    fn example() -> Batch {
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::CrossSide)
            .with_threat_width(64)
            .with_ft_factorize()
            .with_threat_square_factorize();
        let mut batch = Batch::with_capacity(17, spec);
        batch.n_positions = 16;
        let t = spec.base_ft_in() as i32;
        for p in 0..16 {
            let i = p * batch.max_active;
            batch.nnz[p] = 5;
            batch.stm_indices[i..i + 6].copy_from_slice(&[
                0,
                if p < 8 { 1 } else { 2 },
                t,
                t + 1,
                -1,
                3,
            ]);
            batch.nstm_indices[i..i + 6].copy_from_slice(&[
                t + 1,
                t,
                if p < 4 { 0 } else { -1 },
                -1,
                -1,
                3,
            ]);
        }
        batch
    }

    #[test]
    fn ft_pair_rows_selection() {
        let batch = example();
        let t = batch.feature_set.base_ft_in();
        assert_eq!(pick(&batch, 128, 1), [[t, t + 1]]);
        assert_eq!(pick(&batch, 384, 2), [[0, 1], [t, t + 1]]);
        assert_eq!(pick(&batch, 256, 10), [[0, 1], [t, t + 1]]);
    }

    #[test]
    fn ft_pair_rows_deterministic() {
        let mut batch = example();
        let expected = pick(&batch, 256, 10);
        assert_eq!(pick(&batch, 256, 10), expected);
        let mut padded = Batch::with_capacity(4097, batch.feature_set);
        padded.n_positions = padded.batch_size;
        let n = batch.n_positions;
        let len = n * batch.max_active;
        padded.nnz[..n].copy_from_slice(&batch.nnz[..n]);
        padded.stm_indices[..len].copy_from_slice(&batch.stm_indices[..len]);
        padded.nstm_indices[..len].copy_from_slice(&batch.nstm_indices[..len]);
        assert_eq!(pick(&padded, 256, 10), expected);
        std::mem::swap(&mut batch.stm_indices, &mut batch.nstm_indices);
        assert_eq!(pick(&batch, 256, 10), expected);
    }

    fn options(args: &[&str]) -> crate::cli::LayerstackArgs {
        let cli = crate::cli::Cli::try_parse_from(
            [
                "nnue-train",
                "layerstack",
                "--layerstack-head",
                "dense-concat",
            ]
            .into_iter()
            .chain(args.iter().copied()),
        )
        .unwrap();
        let crate::cli::ArchCommand::LayerStack(options) = cli.arch else {
            unreachable!()
        };
        options
    }

    #[test]
    fn ft_pair_rows_cli() {
        use crate::cli::FtPairRows::{Auto, Limit};
        assert_eq!(options(&[]).ft_pair_rows, Auto);
        assert_eq!(options(&["--ft-pair-rows", "auto"]).ft_pair_rows, Auto);
        assert_eq!(options(&["--ft-pair-rows", "0"]).ft_pair_rows, Limit(0));
        assert_eq!(
            options(&["--ft-pair-rows", "1000"]).ft_pair_rows,
            Limit(1000)
        );
    }

    #[test]
    fn ft_pair_rows_auto() {
        use crate::cli::FtPairRows::{Auto, Limit};
        for (request, mib, rows, width, expected) in [
            ("auto", 6, 1536, 512, 1000),
            ("auto", 32, 1536, 512, 0),
            ("auto", 64, 1536, 512, 0),
            ("auto", 96, 1536, 512, 0),
            ("auto", 0, 1536, 512, 0),
            ("auto", 96, 4096, 1024, 0),
            ("auto", 6, 4096, 1024, 1000),
            ("row", 6, 1536, 512, 0),
            ("interleaved", 6, 1536, 512, 0),
            ("tile", 6, 1536, 512, 0),
        ] {
            for batch in [16384, 65536] {
                let (_, cache_tile) =
                    PartialGather::select(request, mib << 20, batch, rows, width).unwrap();
                assert_eq!(
                    Auto.resolve(true, false, cache_tile).0,
                    expected,
                    "{request} {mib} {batch}"
                );
                assert_eq!(Auto.resolve(false, false, cache_tile).0, 0);
                assert_eq!(Auto.resolve(true, true, cache_tile).0, 0);
                for n in [0, 1000, 5000] {
                    assert_eq!(Limit(n).resolve(true, false, cache_tile).0, n);
                }
            }
        }
    }

    #[test]
    fn ft_pair_rows_dispatch_matches_f64() -> Result<()> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let mut batch = example();
        let spec = batch.feature_set;
        let base = spec.base_ft_in();
        let rows = 256;
        let width = spec.threat_width(rows);
        let n = batch.n_positions;
        let stride = batch.max_active;
        batch.stm_indices[4] = 1;
        batch.nstm_indices[3] = 0;
        batch.nstm_indices[4] = 1;
        batch.stm_indices.swap(1, stride - 1);
        batch.nnz[0] = stride as i32;
        let mut t = GpuTrainer::new(
            &ctx,
            n,
            rows,
            16,
            64,
            LayerStackHead::DenseConcat,
            16,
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
        t.ws.stm_idx_dev
            .copy_from_host(&t.stream, &batch.stm_indices[..n * stride])?;
        t.ws.nstm_idx_dev
            .copy_from_host(&t.stream, &batch.nstm_indices[..n * stride])?;
        let mut nnz = vec![0; t.ws.nnz_dev.len()];
        nnz[..n].copy_from_slice(&batch.nnz[..n]);
        t.ws.nnz_dev.copy_from_host(&t.stream, &nnz)?;
        let real = spec.ft_weight_len(rows);
        let virtual_threat = real + spec.piece_inputs() * rows;
        let starts = spec.threat_factorize_pair_starts();
        let square = virtual_threat + (starts.len() - 1) * width;
        let factors = ThreatSquareFactors::for_spec(spec).unwrap();
        let mut expected = vec![0.0_f64; spec.train_ft_weight_len(rows)];
        for (side, indices) in [&batch.stm_indices, &batch.nstm_indices]
            .into_iter()
            .enumerate()
        {
            // Dyadic inputs make addition exact regardless of the atomic scatter order.
            let grad: Vec<f16> = (0..n * rows)
                .map(|i| (((i * 71 + side * 17) % 251) as f32 / 128.0 - 0.75) as f16)
                .collect();
            let dst = if side == 0 {
                &mut t.ws.dft_stm_out_h
            } else {
                &mut t.ws.dft_nstm_out_h
            };
            dst.as_mut().unwrap().copy_from_host(&t.stream, &grad)?;
            for p in 0..n {
                for &f in &indices[p * stride..p * stride + batch.nnz[p] as usize] {
                    if f < 0 {
                        continue;
                    }
                    let f = f as usize;
                    let len = if f < base { rows } else { width };
                    for c in 0..len {
                        let col = c % (len / 2) + (c / (len / 2)) * (rows / 2);
                        let g = grad[p * rows + col] as f64;
                        if f < base {
                            expected[f * rows + c] += g;
                            expected[real + (f % spec.piece_inputs()) * rows + c] += g;
                        } else {
                            let j = f - base;
                            expected[base * rows + j * width + c] += g;
                            let pair = starts.partition_point(|&start| start <= j) - 1;
                            expected[virtual_threat + pair * width + c] += g;
                            for &partner in &factors.partners[j] {
                                if partner != u32::MAX {
                                    expected[square + partner as usize * width + c] += g;
                                }
                            }
                        }
                    }
                }
            }
        }
        let oversized = || -> Result<_> { Ok(DeviceBuffer::<u32>::zeroed(&t.stream, 1 << 40)?) };
        assert!(skip_if_out_of_memory(oversized(), true)?.is_none());
        assert!(skip_if_out_of_memory(oversized(), false).is_err());
        assert!(skip_if_out_of_memory::<()>(Err("upload failed".into()), true).is_err());
        assert_eq!(skip_if_out_of_memory(Ok(1), true)?, Some(1));
        t.cache_tile = true;
        assert!(t.gathers_tiles_for_cache());
        t.set_freeze_ft(true);
        assert!(!t.gathers_tiles_for_cache());
        t.set_freeze_ft(false);
        t.cache_tile = false;
        assert!(!t.gathers_tiles_for_cache());
        for (args, cache_tile, count) in [
            (&[][..], false, 0),
            (&["--ft-pair-rows", "0"], true, 0),
            (&["--ft-pair-rows", "1000"], false, 2),
            (&[][..], true, 2),
        ] {
            t.ft_pair_limit = options(args)
                .ft_pair_rows
                .resolve(true, false, cache_tile)
                .0;
            assert_eq!(t.prepare_ft_pairs(&batch)?, Some(count));
            assert_eq!(t.ws.feat_counts.len(), spec.ft_in() + count);
            for layout in [PartialGather::Row, PartialGather::Tile] {
                t.partial_gather = layout;
                memset_zero(&t.stream, &t.ft_w_grad)?;
                t.gather_ft_gradients(n, 1.0, false, &mut std::time::Instant::now())?;
                assert!(t.ft_grad_active_rows_only);
                if count > 0 {
                    let counts = t.ws.feat_counts.to_host_vec(&t.stream)?;
                    assert_eq!(&counts[spec.ft_in()..], &[1, n as u32]);
                }
                let actual = t.ft_w_grad.to_host_vec(&t.stream)?;
                assert_eq!(actual.len(), expected.len());
                for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        (e as f32).to_bits(),
                        "{args:?} {layout:?} element {i}"
                    );
                }
            }
        }
        Ok(())
    }
}
