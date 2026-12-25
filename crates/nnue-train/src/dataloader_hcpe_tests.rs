//! `sample.hcpe` は `sample.psv` と同じ 100 局面を同じ順序で HCPE にしたもの。
use super::*;
use shogi_features::FeatureSet;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("shogi-format/tests/data")
        .join(name)
}

fn temp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("nnue-train-hcpe-{}-{name}", std::process::id()))
}

/// score, wdl, stm indices, nstm indices, bucket。
type PositionRow = (f32, f32, Vec<i32>, Vec<i32>, i32);

/// 1 worker・shuffle なしで `batches` 個の batch を読み、局面ごとの内容を平らに並べる。
fn loader_contents(
    path: &Path,
    batch_size: usize,
    batches: usize,
    end_offset: u64,
    score_source: Option<ScoreSource<&Path>>,
) -> Vec<PositionRow> {
    let mut loader = BucketedPrefetchedLoader::spawn_with_score_sources(
        &[path],
        batch_size,
        None,
        None,
        1,
        BucketMode::KingRank9,
        FeatureSet::HalfKaHmMerged.spec(),
        true,
        9,
        end_offset,
        false,
        score_source,
        0,
        false,
        0,
        Default::default(),
    )
    .unwrap();
    let mut out = Vec::new();
    for _ in 0..batches {
        let (batch, buckets) = loader.next_batch().unwrap().unwrap();
        for (i, &bucket) in buckets.iter().enumerate().take(batch.n_positions) {
            let row = i * batch.max_active;
            let nnz = batch.nnz[i] as usize;
            out.push((
                batch.score[i],
                batch.wdl[i],
                batch.stm_indices[row..row + nnz].to_vec(),
                batch.nstm_indices[row..row + nnz].to_vec(),
                bucket,
            ));
        }
        loader.recycle((batch, buckets));
    }
    out
}

#[test]
fn hcpe_training_stream_matches_psv_of_the_same_positions() {
    // 100 局面を 25 局面 × 6 batch で読み、epoch の折り返しも含めて比較する。
    let psv = loader_contents(&fixture("sample.psv"), 25, 6, 100 * PSV_RECORD_BYTES, None);
    let hcpe = loader_contents(&fixture("sample.hcpe"), 25, 6, 100 * 38, None);
    assert_eq!(psv.len(), 150);
    assert_eq!(psv, hcpe);
}

#[test]
fn hcpe_score_sidecar_is_aligned_by_record_count() {
    let scores = temp_path("sidecar.scores");
    let replacement: Vec<u8> = (0..100_i16).flat_map(|i| (i * 7).to_le_bytes()).collect();
    std::fs::write(&scores, &replacement).unwrap();
    let source = Some(ScoreSource::Sidecar {
        scores: scores.as_path(),
        mask: None,
    });
    let psv = loader_contents(
        &fixture("sample.psv"),
        25,
        4,
        100 * PSV_RECORD_BYTES,
        source,
    );
    let hcpe = loader_contents(&fixture("sample.hcpe"), 25, 4, 100 * 38, source);
    let _ = std::fs::remove_file(&scores);
    assert_eq!(psv, hcpe);
    let expected: Vec<f32> = (0..100_i16).map(|i| f32::from(i * 7)).collect();
    let got: Vec<f32> = hcpe.iter().map(|row| row.0).collect();
    assert_eq!(got, expected);
}

#[test]
fn corrupt_middle_hcpe_record_wakes_ordered_multi_worker_delivery() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt-middle.hcpe");
    let mut bytes = std::fs::read(fixture("sample.hcpe")).unwrap();
    bytes[30 * 38..30 * 38 + 32].fill(0xff);
    std::fs::write(&path, &bytes).unwrap();
    for (bucket_keep_rates, keep_bucket) in [
        (None, None),
        (Some(vec![0.5; 9]), None),
        (
            Some(vec![0.0; 3]),
            Some(crate::sampling::KeepBucket::Spec {
                spec: "handmajor3".into(),
            }),
        ),
    ] {
        let path = path.clone();
        let bytes = bytes.clone();
        let (tx, rx) = mpsc::channel();
        let task = thread::spawn(move || {
            let mut loader = BucketedPrefetchedLoader::spawn_with_score_sources(
                &[&path],
                10,
                None,
                None,
                4,
                BucketMode::KingRank9,
                FeatureSet::HalfKaHmMerged.spec(),
                true,
                9,
                bytes.len() as u64,
                false,
                None,
                0,
                false,
                0,
                crate::sampling::Sampling {
                    bucket_keep_rates,
                    keep_bucket,
                    ..Default::default()
                },
            )
            .unwrap();
            let error = loop {
                match loader.next_batch() {
                    Ok(Some(slot)) => loader.recycle(slot),
                    Err(error) => break error,
                    Ok(None) => panic!("corrupt stream must fail"),
                }
            };
            drop(loader);
            tx.send(error).unwrap();
        });
        let error = rx
            .recv_timeout(Duration::from_secs(10))
            .expect("missing sequence must not leave ordered delivery blocked");
        task.join().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        // The file repeats every 10 chunks, and a later pass can report its failure first.
        let message = error.to_string();
        let chunk = message
            .strip_prefix("decode chunk ")
            .and_then(|rest| rest.split_once(':'))
            .and_then(|(chunk, _)| chunk.parse::<u64>().ok());
        assert!(chunk.is_some_and(|chunk| chunk % 10 == 3), "{message}");
    }
}
