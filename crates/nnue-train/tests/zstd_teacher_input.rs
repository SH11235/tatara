//! A compressed PSV (`.psv.zst`) must feed training exactly like the uncompressed PSV it was
//! made from: same batches, order, sampling, score sources, mixing and resume positions.

use std::fs;
use std::path::{Path, PathBuf};

use nnue_train::dataloader::{
    BucketMode, BucketedLoaderOptions, BucketedPrefetchedLoader, DualLabelMode, LabelOptions,
    MixSource, PsvFileLoader, ScoreSource, TeacherPosition, teacher_data_bytes,
};
use nnue_train::sampling::Sampling;
use nnue_train::validation::HeldoutSet;
use nnue_train::zstd_psv::{CompressOptions, compress_psv};
use shogi_features::FeatureSet;

const SAMPLE: &[u8] = include_bytes!("../../shogi-format/tests/data/sample.psv");
const RECORDS: u64 = SAMPLE.len() as u64 / 40;

/// Writes `bytes` as `<name>.psv` and its compressed copy `<name>.psv.zst` with frames of 7
/// records, so record ranges start and end inside frames.
fn teacher_pair(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, PathBuf) {
    let plain = dir.join(format!("{name}.psv"));
    let compressed = dir.join(format!("{name}.psv.zst"));
    fs::write(&plain, bytes).unwrap();
    compress_psv(
        &plain,
        &compressed,
        &CompressOptions {
            level: 1,
            records_per_frame: 7,
            threads: 2,
        },
    )
    .unwrap();
    (plain, compressed)
}

/// Gives every record a distinct score so order and wrap-around are visible in batches.
fn numbered_sample() -> Vec<u8> {
    let mut bytes = SAMPLE.to_vec();
    for (index, record) in bytes.chunks_exact_mut(40).enumerate() {
        record[32..34].copy_from_slice(&(index as i16 * 7 - 300).to_le_bytes());
    }
    bytes
}

type Row = (Vec<i32>, Vec<i32>, u32, u32, u32, i32);

struct Setup<'a> {
    data: Vec<&'a Path>,
    mixes: Vec<MixSource>,
    score_source: Option<ScoreSource<&'a Path>>,
    window_mib: usize,
    workers: usize,
    train_end_offset: u64,
}

fn setup<'a>(
    data: Vec<&'a Path>,
    mixes: Vec<MixSource>,
    score_source: Option<ScoreSource<&'a Path>>,
    window_mib: usize,
    workers: usize,
    train_end_offset: u64,
) -> Setup<'a> {
    Setup {
        data,
        mixes,
        score_source,
        window_mib,
        workers,
        train_end_offset,
    }
}

fn open(setup: &Setup<'_>, resume: Option<&TeacherPosition>) -> BucketedPrefetchedLoader {
    BucketedPrefetchedLoader::spawn_mixed_resumable(
        &setup.data,
        BucketedLoaderOptions {
            sampling: Sampling {
                keep_rate: 0.8,
                skip_seed: 99,
                ..Default::default()
            },
            batch_size: 9,
            score_drop_abs: Some(250),
            score_clamp_abs: Some(200),
            num_workers: setup.workers,
            bucket_mode: BucketMode::KingRank9,
            feature_set: FeatureSet::HalfKaHmMerged.spec(),
            compute_bucket: true,
            num_buckets: 9,
            train_end_offset: setup.train_end_offset,
            monitor_active: false,
            skip_mask: None,
            labels: LabelOptions {
                score_source: setup.score_source,
                tree_sample_eval_only: false,
            },
            teacher_shuffle_buffer_mib: setup.window_mib,
            teacher_shuffle: setup.window_mib > 0,
            teacher_shuffle_seed: 5,
        },
        &setup.mixes,
        17,
        resume,
    )
    .unwrap()
}

fn collect(loader: &mut BucketedPrefetchedLoader, batches: usize) -> Vec<Vec<Row>> {
    (0..batches)
        .map(|_| {
            let slot = loader.next_batch().unwrap().unwrap();
            let batch = &slot.0;
            let rows = (0..batch.n_positions)
                .map(|i| {
                    let start = i * batch.max_active;
                    let end = start + batch.nnz[i] as usize;
                    (
                        batch.stm_indices[start..end].to_vec(),
                        batch.nstm_indices[start..end].to_vec(),
                        batch.score[i].to_bits(),
                        batch.wdl[i].to_bits(),
                        batch.per_pos_norm[i].to_bits(),
                        slot.1[i],
                    )
                })
                .collect();
            loader.recycle(slot);
            rows
        })
        .collect()
}

/// Batches of the compressed setup equal the uncompressed ones, and resuming the compressed
/// loader from a mid-stream position continues the same sequence.
fn assert_equivalent(plain: &Setup<'_>, compressed: &Setup<'_>) {
    const BATCHES: usize = 40;
    let expected = collect(&mut open(plain, None), BATCHES);
    assert_eq!(collect(&mut open(compressed, None), BATCHES), expected);

    let mut first = open(compressed, None);
    let mut resumed = collect(&mut first, 13);
    let position = first.position().clone();
    drop(first);
    resumed.extend(collect(
        &mut open(compressed, Some(&position)),
        BATCHES - 13,
    ));
    assert_eq!(resumed, expected);
}

#[test]
fn compressed_teacher_reads_like_uncompressed_across_loader_modes() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = numbered_sample();
    let (plain, compressed) = teacher_pair(dir.path(), "main", &bytes);
    let (mix_plain, mix_compressed) = teacher_pair(dir.path(), "mix", &bytes[..1_600]);
    let scores_path = dir.path().join("main.scores.i16");
    let scores: Vec<u8> = (0..RECORDS)
        .flat_map(|i| (i as i16 * 3 - 120).to_le_bytes())
        .collect();
    fs::write(&scores_path, scores).unwrap();
    assert_eq!(
        teacher_data_bytes(&[&compressed]).unwrap(),
        SAMPLE.len() as u64
    );

    let sidecar = ScoreSource::Sidecar {
        scores: scores_path.as_path(),
        mask: None,
    };
    for window_mib in [0, 1] {
        for workers in [1, 3] {
            for (score_source, mixed, train_end_offset) in [
                (None, false, SAMPLE.len() as u64),
                (None, true, SAMPLE.len() as u64 - 400),
                (Some(sidecar), false, SAMPLE.len() as u64 - 280),
            ] {
                let mixes = |mix: &Path| {
                    if mixed {
                        vec![MixSource::new(mix.to_path_buf(), 0.3)]
                    } else {
                        Vec::new()
                    }
                };
                assert_equivalent(
                    &setup(
                        vec![&plain],
                        mixes(&mix_plain),
                        score_source,
                        window_mib,
                        workers,
                        train_end_offset,
                    ),
                    &setup(
                        vec![&compressed],
                        mixes(&mix_compressed),
                        score_source,
                        window_mib,
                        workers,
                        train_end_offset,
                    ),
                );
            }
        }
    }
}

#[test]
fn compressed_and_uncompressed_files_concatenate_as_one_teacher() {
    let dir = tempfile::tempdir().unwrap();
    let bytes = numbered_sample();
    let (head_plain, head_compressed) = teacher_pair(dir.path(), "head", &bytes[..2_440]);
    let tail = dir.path().join("tail.psv");
    fs::write(&tail, &bytes[2_440..]).unwrap();
    let whole = dir.path().join("whole.psv");
    fs::write(&whole, &bytes).unwrap();
    for window_mib in [0, 1] {
        let joined = |data| setup(data, Vec::new(), None, window_mib, 2, SAMPLE.len() as u64);
        assert_equivalent(
            &joined(vec![&whole]),
            &joined(vec![&head_compressed, &tail]),
        );
        assert_equivalent(
            &joined(vec![&head_plain, &tail]),
            &joined(vec![&head_compressed, &tail]),
        );
    }
}

#[test]
fn compressed_dual_label_heldout_and_ranges_match_uncompressed() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = numbered_sample();
    for (index, record) in bytes.chunks_exact_mut(40).enumerate() {
        record[34..36].copy_from_slice(&(500 - index as i16).to_le_bytes());
        record[39] = u8::from(index % 3 == 0);
    }
    let (plain, compressed) = teacher_pair(dir.path(), "dual", &bytes);
    let dual = Some(ScoreSource::DualLabel(DualLabelMode::Gated));
    assert_equivalent(
        &setup(vec![&plain], Vec::new(), dual, 1, 2, SAMPLE.len() as u64),
        &setup(
            vec![&compressed],
            Vec::new(),
            dual,
            1,
            2,
            SAMPLE.len() as u64,
        ),
    );

    let heldout = |path: &Path| {
        HeldoutSet::load_from_range_with_score_sources(
            &[path],
            40 * 61,
            SAMPLE.len() as u64,
            16,
            None,
            None,
            Some(100),
            &BucketMode::KingRank9,
            FeatureSet::HalfKaHmMerged.spec(),
            9,
            dual,
        )
        .unwrap()
    };
    let (a, b) = (heldout(&plain), heldout(&compressed));
    assert_eq!(a.n_positions(), 32);
    assert_eq!(format!("{a:?}"), format!("{b:?}"));

    for (start, end) in [(0, 100), (6, 8), (7, 14), (13, 99)] {
        let read = |path: &Path| {
            let mut loader = PsvFileLoader::new_range(path, start * 40, end * 40).unwrap();
            std::iter::from_fn(|| loader.next_psv().unwrap())
                .map(|psv| psv.as_bytes().to_vec())
                .collect::<Vec<_>>()
        };
        assert_eq!(read(&compressed), read(&plain), "records [{start}, {end})");
    }
    assert!(PsvFileLoader::new_range(&compressed, 0, 40 * 101).is_err());
    assert!(PsvFileLoader::new_range(&compressed, 20, 40).is_err());
}

#[test]
fn compressed_hcpe_and_unconverted_zstd_are_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let hcpe = dir.path().join("teacher.hcpe.zst");
    fs::write(&hcpe, b"irrelevant").unwrap();
    let message = teacher_data_bytes(&[&hcpe]).unwrap_err().to_string();
    assert!(message.contains("compressed HCPE"), "{message}");

    let stream = dir.path().join("stream.psv.zst");
    fs::write(&stream, zstd::bulk::compress(SAMPLE, 1).unwrap()).unwrap();
    let message = teacher_data_bytes(&[&stream]).unwrap_err().to_string();
    assert!(message.contains("no seek table"), "{message}");
}
