use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use nnue_train::dataloader::{
    Batch, BucketMode, BucketedLoaderOptions, BucketedPrefetchedLoader, LabelOptions, MixSource,
    PsvFileLoader, TeacherPosition,
};

use nnue_train::packed_indices::{IndexAllocator, IndexBuffer, PageableIndices};
use nnue_train::sampling::Sampling;
use shogi_features::{FeatureSet, FeatureSetSpec, ThreatProfile};

const SAMPLE: &[u8] = include_bytes!("../../shogi-format/tests/data/sample.psv");

/// Fills new buffers with a value that must never reach the used part of a batch.
#[derive(Default)]
struct CountingAllocator(AtomicUsize);

impl IndexAllocator for CountingAllocator {
    fn allocate(&self, len: usize) -> std::io::Result<Box<dyn IndexBuffer>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        let mut buffer = PageableIndices.allocate(len)?;
        buffer.writable()?.fill(i32::MIN);
        Ok(buffer)
    }
}

fn packed_from_padded(batch: &Batch) -> [Vec<i32>; 2] {
    [&batch.stm_indices, &batch.nstm_indices].map(|padded| {
        let mut offsets = Vec::new();
        let mut values = Vec::new();
        for (row, &active) in padded.chunks_exact(batch.max_active).zip(&batch.nnz) {
            offsets.push(values.len() as i32);
            values.extend_from_slice(&row[..active as usize]);
        }
        offsets.extend(values);
        offsets
    })
}

struct Reader<'a> {
    path: &'a Path,
    spec: FeatureSetSpec,
    batch_size: usize,
    workers: usize,
    mixes: &'a [MixSource],
    window_mib: usize,
    filtered: bool,
}

impl Reader<'_> {
    fn open(
        &self,
        resume: Option<&TeacherPosition>,
        packed: Option<Arc<dyn IndexAllocator>>,
    ) -> BucketedPrefetchedLoader {
        let options = BucketedLoaderOptions {
            sampling: Sampling {
                bucket_keep_rates: self.filtered.then(|| vec![0.6; 9]),
                skip_seed: 5,
                ..Default::default()
            },
            batch_size: self.batch_size,
            score_drop_abs: None,
            score_clamp_abs: None,
            num_workers: self.workers,
            bucket_mode: BucketMode::KingRank9,
            feature_set: self.spec,
            compute_bucket: true,
            num_buckets: 9,
            train_end_offset: SAMPLE.len() as u64,
            monitor_active: false,
            skip_mask: None,
            labels: LabelOptions::default(),
            teacher_shuffle_buffer_mib: self.window_mib,
            teacher_shuffle: self.window_mib != 0,
            teacher_shuffle_seed: 7,
        };
        let paths = [self.path];
        match packed {
            Some(packed) => BucketedPrefetchedLoader::spawn_packed_resumable(
                &paths, options, self.mixes, 3, resume, packed,
            ),
            None => BucketedPrefetchedLoader::spawn_mixed_resumable(
                &paths, options, self.mixes, 3, resume,
            ),
        }
        .unwrap()
    }
}

#[test]
fn packed_batches_equal_packing_the_padded_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("teacher.psv");
    fs::write(&path, SAMPLE).unwrap();
    let extra = dir.path().join("extra.psv");
    fs::write(&extra, &SAMPLE[..40 * 37]).unwrap();
    let mixed = [MixSource::new(extra, 0.3)];
    let plain = FeatureSet::HalfKaHmMerged.spec();
    let threat = plain
        .with_threat_profile(ThreatProfile::Full)
        .with_threat_width(64);

    for spec in [plain, threat] {
        for (mixes, window_mib, filtered) in [
            (&[][..], 0, false),
            (&mixed[..], 0, false),
            (&[][..], 1, false),
            (&mixed[..], 1, false),
            (&[][..], 0, true),
            (&mixed[..], 1, true),
        ] {
            for (batch_size, workers) in [(2, 1), (16, 4)] {
                let reader = Reader {
                    path: &path,
                    spec,
                    batch_size,
                    workers,
                    mixes,
                    window_mib,
                    filtered,
                };
                let allocator = Arc::new(CountingAllocator::default());
                let mut padded = reader.open(None, None);
                let mut packed = reader.open(None, Some(allocator.clone()));
                for step in 0..40 {
                    let expected = padded.next_batch().unwrap().unwrap();
                    let actual = packed.next_batch().unwrap().unwrap();
                    let indices = actual.0.packed.as_ref().expect("packed indices");
                    assert!(actual.0.stm_indices.is_empty() && actual.0.nstm_indices.is_empty());
                    assert_eq!(indices.used(), packed_from_padded(&expected.0));
                    assert_eq!(actual.0.n_positions, batch_size);
                    assert_eq!(actual.0.nnz, expected.0.nnz);
                    assert_eq!(actual.0.score, expected.0.score);
                    assert_eq!(actual.0.wdl, expected.0.wdl);
                    assert_eq!(actual.0.teacher_counts, expected.0.teacher_counts);
                    assert_eq!(actual.1, expected.1);
                    for (rows, expected) in actual
                        .0
                        .active_rows()
                        .into_iter()
                        .zip(expected.0.active_rows())
                    {
                        assert!(rows.eq(expected));
                    }
                    assert_eq!(packed.position(), padded.position());
                    padded.recycle(expected);
                    packed.recycle(actual);
                    if step == 21 {
                        let position = packed.position().clone();
                        drop(packed);
                        packed = reader.open(Some(&position), Some(allocator.clone()));
                    }
                }
                assert!(allocator.0.load(Ordering::Relaxed) > 0);
            }
        }
    }
}

#[test]
fn packed_buffers_grow_without_losing_rows() {
    let spec = FeatureSet::HalfKaHmMerged.spec();
    let allocator = Arc::new(CountingAllocator::default());
    let rows = 16;
    let mut packed = Batch::with_packed_indices(rows, spec, allocator.clone()).unwrap();
    let mut padded = Batch::with_capacity(rows, spec);
    let initial = allocator.0.load(Ordering::Relaxed);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../shogi-format/tests/data/sample.psv");
    let fill = |batch: &mut Batch| {
        let mut records = PsvFileLoader::new(&path).unwrap();
        records.fill_batch(batch).unwrap();
        assert_eq!(batch.n_positions, rows);
    };
    fill(&mut packed);
    fill(&mut padded);
    // Without Threat features almost every one of the `max_active` slots is used.
    assert!(allocator.0.load(Ordering::Relaxed) > initial);
    let expected = packed_from_padded(&padded);
    assert_eq!(packed.packed.as_ref().unwrap().used(), expected);
    assert_eq!(
        packed.clone().packed.as_ref().unwrap().used(),
        expected,
        "clone"
    );
}
