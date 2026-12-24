use super::*;
use crate::sampling::Sampling;
use shogi_features::FeatureSet;

#[test]
#[ignore = "reader throughput benchmark"]
fn benchmark_skip_in_check_reader() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reader-benchmark.psv");
    let fixture_bytes = std::fs::read(fixture("sample.psv")).unwrap();
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    for _ in 0..20_000 {
        file.write_all(&fixture_bytes).unwrap();
    }
    file.flush().unwrap();
    drop(file);
    let bytes = teacher_data_bytes(&[&path]).unwrap();
    for (keep_rate, skip_in_check, decode_only) in [
        (1.0, false, false),
        (1.0, true, false),
        (0.25, false, false),
        (0.25, true, false),
        (1.0, false, true),
    ]
    .into_iter()
    .cycle()
    .take(10)
    {
        let mut source = PsvEpochReader::new_range(&[&path], 0, bytes, None, None, None).unwrap();
        source.configure_sampling(
            Sampling {
                skip_in_check,
                keep_rate,
                ..Default::default()
            },
            None,
        );
        let started = std::time::Instant::now();
        let mut kept = 0;
        while let Some(record) = source.next_in_epoch().unwrap() {
            if decode_only {
                std::hint::black_box(record.decode().unwrap());
            }
            std::hint::black_box(record);
            kept += 1;
        }
        let elapsed = started.elapsed().as_secs_f64();
        eprintln!(
            "keep_rate={keep_rate} skip_in_check={skip_in_check} decode_only={decode_only} read={} kept={kept} skipped={} seconds={elapsed:.3} rows_per_second={:.0}",
            bytes / 40,
            source
                .sampling_counts
                .skipped_in_check
                .load(Ordering::Relaxed),
            bytes as f64 / 40.0 / elapsed
        );
    }
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .join("shogi-format/tests/data")
        .join(name)
}

fn reader(sampling: Sampling) -> PsvEpochReader {
    let path = fixture("sample.psv");
    let mut reader = PsvEpochReader::new_range(&[&path], 0, 4000, None, None, None).unwrap();
    reader.sampling = sampling;
    reader
}

fn epoch_scores(reader: &mut PsvEpochReader) -> Vec<i16> {
    let mut scores = Vec::new();
    while let Some(record) = reader.next_in_epoch().unwrap() {
        scores.push(record.score());
    }
    scores
}

#[test]
fn skip_in_check_filters_psv_hcpe_and_all_mixed_pools() {
    for name in ["sample.psv", "sample.hcpe"] {
        let path = fixture(name);
        let bytes = teacher_data_bytes(&[&path]).unwrap();
        let mut physical = TeacherFileLoader::new_range(&[&path], 0, bytes).unwrap();
        let mut expected = Vec::new();
        let mut all = Vec::new();
        while let Some(record) = physical.next_record().unwrap() {
            all.push(record.score());
            if !shogi_features::threat::is_in_check(&record.decode().unwrap()) {
                expected.push(record.score());
            }
        }
        assert!(!expected.is_empty());
        assert!(
            expected.len() < all.len(),
            "fixture must contain checks: {name}"
        );
        for skip_in_check in [false, true] {
            for keep_rate in [None, Some(1.0)] {
                let mut main =
                    PsvEpochReader::new_range(&[&path], 0, bytes, None, None, None).unwrap();
                main.configure_sampling(
                    Sampling {
                        skip_in_check,
                        ..Default::default()
                    },
                    None,
                );
                let mut mix = MixSource::new(path.clone(), 0.5);
                mix.keep_rate = keep_rate;
                let mut mixed = MixedTeacherReader::new(main, &[mix], 0).unwrap();
                for source in &mut mixed.sources {
                    let scores = epoch_scores(source);
                    assert_eq!(scores, if skip_in_check { &expected } else { &all }.clone());
                    assert_eq!(
                        source
                            .sampling_counts
                            .skipped_in_check
                            .load(Ordering::Relaxed),
                        if skip_in_check {
                            (all.len() - expected.len()) as u64
                        } else {
                            0
                        }
                    );
                }
            }
        }
        let heldout = crate::validation::HeldoutSet::load(
            &path,
            16,
            None,
            None,
            Some(96),
            &BucketMode::KingRank9,
            FeatureSet::HalfKaHmMerged.spec(),
            9,
        )
        .unwrap();
        assert_eq!(heldout.n_positions(), 96);
    }
}

#[test]
fn skip_in_check_also_filters_accepted_tree_samples() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tree.psv");
    let mut bytes = std::fs::read(fixture("sample.psv")).unwrap();
    for record in bytes.chunks_exact_mut(40) {
        record[39] = 2;
    }
    std::fs::write(&path, &bytes).unwrap();
    let mut source = PsvEpochReader::new_range(
        &[&path],
        0,
        bytes.len() as u64,
        None,
        None,
        LabelOptions {
            tree_sample_eval_only: true,
            score_source: None,
        },
    )
    .unwrap();
    source.configure_sampling(
        Sampling {
            skip_in_check: true,
            keep_rate: 0.0,
            ..Default::default()
        },
        None,
    );
    let scores = epoch_scores(&mut source);
    assert!(!scores.is_empty());
    let skipped = source
        .sampling_counts
        .skipped_in_check
        .load(Ordering::Relaxed);
    assert!(skipped > 0);
    assert_eq!(scores.len() as u64 + skipped, 100);
}

#[test]
fn skip_in_check_counts_only_rows_passing_reader_sampling() {
    let sampling = Sampling {
        keep_rate: 0.25,
        skip_seed: 42,
        skip_in_check: true,
        ..Default::default()
    };
    let mut baseline = reader(Sampling {
        skip_in_check: false,
        ..sampling.clone()
    });
    let mut expected = Vec::new();
    let mut skipped = 0;
    while let Some(record) = baseline.next_in_epoch().unwrap() {
        if shogi_features::threat::is_in_check(&record.decode().unwrap()) {
            skipped += 1;
        } else {
            expected.push(record.record_index);
        }
    }
    assert!(skipped > 0);
    let mut filtered = reader(sampling);
    let mut actual = Vec::new();
    while let Some(record) = filtered.next_in_epoch().unwrap() {
        actual.push(record.record_index);
    }
    assert_eq!(actual, expected);
    assert_eq!(
        filtered
            .sampling_counts
            .skipped_in_check
            .load(Ordering::Relaxed),
        skipped
    );
}

#[test]
fn skip_mask_follows_physical_rows_across_files_ranges_epochs_and_restore() {
    let dir = tempfile::tempdir().unwrap();
    for name in ["sample.psv", "sample.hcpe"] {
        let fixture = fixture(name);
        let format = teacher_format(&[&fixture]).unwrap();
        let record_bytes = format.record_bytes();
        let data = std::fs::read(&fixture).unwrap();
        let records = data.len() / record_bytes as usize;
        let mut parts = [dir.path().join("first"), dir.path().join("second")];
        parts.iter_mut().for_each(|path| {
            path.set_extension(fixture.extension().unwrap());
        });
        let split = 11 * record_bytes as usize;
        std::fs::write(&parts[0], &data[..split]).unwrap();
        std::fs::write(&parts[1], &data[split..]).unwrap();

        let masked = |index| matches!(index % 16, 0 | 5 | 7 | 8 | 11);
        let path = dir.path().join("skip.bin");
        let mut bits = vec![0; records.div_ceil(8)];
        for index in 0..records {
            if masked(index) {
                bits[index / 8] |= 1 << (index % 8);
            }
        }
        std::fs::write(&path, bits).unwrap();

        let make_reader = || {
            let mut reader = PsvEpochReader::new_range(
                &parts,
                5 * record_bytes,
                91 * record_bytes,
                None,
                None,
                None,
            )
            .unwrap();
            reader.sampling.keep_rate = 0.65;
            reader
        };
        let mut baseline = make_reader();
        let mut filtered = make_reader();
        filtered.set_skip_mask(&path).unwrap();
        for reader in [&mut baseline, &mut filtered] {
            reader
                .restore(&TeacherPosition {
                    next_record: 19,
                    epoch: 3,
                    ..Default::default()
                })
                .unwrap();
        }
        let mut skipped = 0;
        for _ in 0..3 {
            let mut expected = Vec::new();
            while let Some(record) = baseline.next_in_epoch().unwrap() {
                if masked(record.record_index as usize) {
                    skipped += 1;
                } else {
                    expected.push((record.record_index, record.score()));
                }
            }
            let mut actual = Vec::new();
            while let Some(record) = filtered.next_in_epoch().unwrap() {
                actual.push((record.record_index, record.score()));
            }
            assert!(!expected.is_empty());
            assert_eq!(actual, expected, "{name}");
        }
        assert!(skipped > 0);
        assert_eq!(
            filtered
                .sampling_counts
                .skipped_by_mask
                .load(Ordering::Relaxed),
            skipped
        );
    }
}

#[test]
fn skip_mask_rejects_wrong_length_and_padding_before_reading_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("skip.bin");
    let mut source = reader(Sampling::default());
    for (bits, message) in [
        (vec![0; 12], "expected 13 bytes"),
        (vec![0; 14], "expected 13 bytes"),
        ([&[0; 12][..], &[0x10]].concat(), "non-zero unused bits"),
    ] {
        std::fs::write(&path, bits).unwrap();
        let error = source.set_skip_mask(&path).unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
    }
}

#[test]
fn skip_mask_counts_after_reader_sampling_before_check_and_leaves_mix_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("teacher.psv");
    let fixture = std::fs::read(fixture("sample.psv")).unwrap();
    let mut raw = reader(Sampling::default());
    let mut checked = None;
    let mut quiet = None;
    while let Some(record) = raw.next_in_epoch().unwrap() {
        let offset = record.record_index as usize * 40;
        let bytes = &fixture[offset..offset + 40];
        if shogi_features::threat::is_in_check(&record.decode().unwrap()) {
            checked = Some(bytes);
        } else {
            quiet = Some(bytes);
        }
    }
    let mut checked = checked.unwrap().to_vec();
    let mut quiet = quiet.unwrap().to_vec();
    checked[32..34].copy_from_slice(&1_i16.to_le_bytes());
    quiet[32..34].copy_from_slice(&2_i16.to_le_bytes());
    let mut high_score = quiet.clone();
    high_score[32..34].copy_from_slice(&300_i16.to_le_bytes());
    let data = [
        &checked,
        &checked,
        &high_score,
        &quiet,
        &quiet,
        &quiet,
        &quiet,
        &quiet,
    ]
    .into_iter()
    .flat_map(|record| record.iter().copied())
    .collect::<Vec<_>>()
    .repeat(16);
    std::fs::write(&path, &data).unwrap();

    let mask = dir.path().join("skip.bin");
    std::fs::write(&mask, [0x55; 16]).unwrap();
    let sampling = Sampling {
        keep_rate: 0.75,
        skip_seed: 42,
        ..Default::default()
    };
    let make_reader = || {
        let mut source =
            PsvEpochReader::new_range(&[&path], 0, data.len() as u64, Some(300), None, None)
                .unwrap();
        source.configure_sampling(sampling.clone(), None);
        source
    };
    let mut baseline = make_reader();
    let mut expected_main = Vec::new();
    let mut skipped_by_mask = 0;
    let mut skipped_in_check = 0;
    let mut overlap = 0;
    while let Some(record) = baseline.next_in_epoch().unwrap() {
        let checked = shogi_features::threat::is_in_check(&record.decode().unwrap());
        if record.record_index.is_multiple_of(2) {
            skipped_by_mask += 1;
            overlap += u64::from(checked);
        } else if checked {
            skipped_in_check += 1;
        } else {
            expected_main.push(record.score());
        }
    }
    assert!(overlap > 0 && skipped_in_check > 0);
    assert!(skipped_by_mask < 48 && !expected_main.is_empty());

    let mut main = make_reader();
    main.set_skip_mask(&mask).unwrap();
    main.sampling.skip_in_check = true;
    main.check_pool = Some(Arc::new(Mutex::new(
        CheckPool::new(2, Arc::clone(&main.stop)).unwrap(),
    )));
    let mix = MixSource::new(path.clone(), 0.5);
    let mut mixed = MixedTeacherReader::new(main, std::slice::from_ref(&mix), 0).unwrap();
    let mut unmasked = make_reader();
    unmasked.sampling.skip_in_check = true;
    let mut baseline = MixedTeacherReader::new(unmasked, &[mix], 0).unwrap();

    let [main, mix] = mixed.sources.as_mut_slice() else {
        panic!("expected primary and mixed teachers");
    };
    assert_eq!(epoch_scores(main), expected_main);
    assert_eq!(epoch_scores(mix), epoch_scores(&mut baseline.sources[1]));
    assert_eq!(
        main.sampling_counts.skipped_by_mask.load(Ordering::Relaxed),
        skipped_by_mask
    );
    assert_eq!(
        main.sampling_counts
            .skipped_in_check
            .load(Ordering::Relaxed),
        skipped_in_check
    );
    assert_eq!(
        mix.sampling_counts.skipped_by_mask.load(Ordering::Relaxed),
        0
    );
}

#[test]
fn skip_mask_combines_with_score_sidecar_and_dual_label_tree_samples() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("tree.psv");
    let mut bytes = std::fs::read(fixture("sample.psv")).unwrap();
    bytes.truncate(9 * 40);
    for record in bytes.chunks_exact_mut(40) {
        record[34..36].copy_from_slice(&22_i16.to_le_bytes());
        record[39] = 2;
    }
    std::fs::write(&data, &bytes).unwrap();
    let scores = dir.path().join("scores.bin");
    std::fs::write(&scores, 33_i16.to_le_bytes().repeat(9)).unwrap();
    let preserve = dir.path().join("preserve.bin");
    std::fs::write(&preserve, [0b0000_1001, 0]).unwrap();
    let mask = dir.path().join("skip.bin");
    std::fs::write(&mask, [0b0000_0101, 1]).unwrap();

    for source in [
        ScoreSource::Sidecar {
            scores: scores.as_path(),
            mask: Some(preserve.as_path()),
        },
        ScoreSource::DualLabel(DualLabelMode::All),
    ] {
        let mut reader = PsvEpochReader::new_range(
            &[&data],
            0,
            bytes.len() as u64,
            None,
            None,
            LabelOptions {
                tree_sample_eval_only: true,
                score_source: Some(source),
            },
        )
        .unwrap();
        reader.set_skip_mask(&mask).unwrap();
        reader.sampling.keep_rate = 0.0;
        let mut indices = Vec::new();
        while let Some(row) = reader.next_in_epoch().unwrap() {
            assert!(row.tree_sample);
            match source {
                ScoreSource::DualLabel(_) => assert_eq!(row.score(), 22),
                ScoreSource::Sidecar { .. } if row.record_index == 3 => {
                    assert_eq!(
                        row.score(),
                        i16::from_le_bytes([bytes[3 * 40 + 32], bytes[3 * 40 + 33]])
                    );
                }
                ScoreSource::Sidecar { .. } => assert_eq!(row.score(), 33),
            }
            indices.push(row.record_index);
        }
        assert_eq!(indices, [1, 3, 4, 5, 6, 7]);
    }
}

#[test]
fn sampling_default_preserves_physical_stream_and_epoch_wrap() {
    let path = fixture("sample.psv");
    let mut physical = TeacherFileLoader::new_range(&[path], 0, 4000).unwrap();
    let mut expected = Vec::new();
    while let Some(record) = physical.next_record().unwrap() {
        expected.push(record.score());
    }
    let mut reader = reader(Sampling::default());
    assert_eq!(epoch_scores(&mut reader), expected);
    assert_eq!(epoch_scores(&mut reader), expected);
    assert_eq!(reader.epoch, 2);
    assert_eq!(reader.sampling_counts.read.load(Ordering::Relaxed), 200);
    assert_eq!(reader.sampling_counts.kept.load(Ordering::Relaxed), 200);
}

#[test]
fn sampling_matches_record_identity_and_can_replay_from_mid_epoch() {
    let sampling = Sampling {
        keep_rate: 0.5,
        ply_keep_curve: vec![(0.0, 0.5)],
        skip_seed: 42,
        ..Default::default()
    };
    let mut original = reader(sampling.clone());
    let path = fixture("sample.psv");
    let mut physical = TeacherFileLoader::new_range(&[&path], 0, 4000).unwrap();
    let mut expected = Vec::new();
    let mut index = 0;
    while let Some(record) = physical.next_record().unwrap() {
        if sampling.accepts(0, 0, index, 0.25) {
            expected.push(record.score());
        }
        index += 1;
    }
    assert_eq!(epoch_scores(&mut original), expected);
    let mut resumed = PsvEpochReader::new_range(&[&path], 2000, 4000, None, None, None).unwrap();
    resumed.sampling = sampling.clone();
    resumed.epoch = 3;
    let mut full = reader(sampling);
    full.epoch = 3;
    full.loader = TeacherFileLoader::new_range(&[&path], 2000, 4000).unwrap();
    full.record_index = 50;
    assert_eq!(epoch_scores(&mut resumed), epoch_scores(&mut full));
}

fn bucket_loader(sampling: Sampling, workers: usize, shuffle: bool) -> BucketedPrefetchedLoader {
    let mut source = reader(sampling.clone());
    let keep_bucket = sampling
        .prepare_keep_bucket()
        .unwrap()
        .map(|bucket| Arc::new(bucket.evaluator));
    source.configure_sampling(sampling, keep_bucket);
    let counts = Arc::clone(&source.sampling_counts);
    let input = if shuffle {
        TrainingPsvReader::Windowed(WindowedPsvReader::spawn(source, 17, true, 123))
    } else {
        TrainingPsvReader::Direct(Box::new(source))
    };
    let mut loader = BucketedPrefetchedLoader::spawn_with_reader(
        8,
        workers,
        BucketMode::KingRank9,
        FeatureSet::HalfKaHmMerged.spec(),
        true,
        9,
        false,
        input,
        &fixture("sample.psv"),
        None,
    )
    .unwrap();
    loader.sampling_counts = vec![counts];
    loader
}

#[test]
fn sampling_bucket_and_ply_filters_reach_barren_guard() {
    let mut reader = reader(Sampling {
        min_ply: Some(u16::MAX),
        ..Default::default()
    });
    assert!(
        reader
            .next()
            .err()
            .unwrap()
            .to_string()
            .contains("5 full passes")
    );
    assert_eq!(reader.sampling_counts.read.load(Ordering::Relaxed), 500);
    for workers in [1, 4] {
        for shuffle in [false, true] {
            let mut loader = bucket_loader(
                Sampling {
                    bucket_keep_rates: Some(vec![0.0; 9]),
                    ..Default::default()
                },
                workers,
                shuffle,
            );
            assert!(
                loader
                    .next_batch()
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("5 full passes")
            );
            assert_eq!(loader.sampling_counts().1, 0);
            let counts = loader.sampling_bucket_counts().unwrap();
            assert!(counts.iter().map(|c| c.0).sum::<u64>() >= 500);
            assert!(counts.iter().all(|c| c.1 == 0));

            let mut independent = bucket_loader(
                Sampling {
                    bucket_keep_rates: Some(vec![0.0; 3]),
                    keep_bucket: Some(crate::sampling::KeepBucket::Spec {
                        spec: "handmajor3".into(),
                    }),
                    ..Default::default()
                },
                workers,
                shuffle,
            );
            assert!(
                independent
                    .next_batch()
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("5 full passes")
            );
            assert_eq!(independent.sampling_counts().1, 0);
        }
    }
}

#[test]
fn sampling_bucket_rates_follow_record_identity_across_workers_and_shuffle() {
    for independent in [false, true] {
        for skip_in_check in [false, true] {
            let sampling = Sampling {
                skip_in_check,
                keep_rate: 0.8,
                ply_keep_curve: vec![(0.0, 0.9)],
                bucket_keep_rates: Some(if independent {
                    vec![0.3, 0.6, 0.9]
                } else {
                    vec![0.0, 0.25, 0.5, 0.75, 1.0, 0.2, 0.4, 0.6, 0.8]
                }),
                keep_bucket: independent.then(|| crate::sampling::KeepBucket::Spec {
                    spec: "handmajor3".into(),
                }),
                skip_seed: 42,
                ..Default::default()
            };
            let keep_bucket = sampling.prepare_keep_bucket().unwrap();
            let mut physical = reader(Sampling::default());
            let mut expected = Vec::new();
            let mut excluded = Vec::new();
            for epoch in 0..2 {
                while let Some(record) = physical.next_in_epoch().unwrap() {
                    assert_eq!(record.epoch, epoch);
                    let board = record.decode().unwrap();
                    if shogi_features::threat::is_in_check(&board) {
                        excluded.push((epoch, record.record_index));
                    }
                    let bucket = usize::from(keep_bucket.as_ref().map_or_else(
                        || BucketMode::KingRank9.bucket_board(&board, 9),
                        |bucket| bucket.evaluator.bucket(&board),
                    ));
                    if sampling.accepts(
                        0,
                        epoch,
                        record.record_index,
                        0.8 * 0.9 * sampling.bucket_keep_rates.as_ref().unwrap()[bucket],
                    ) {
                        expected.push((epoch, record.record_index));
                    }
                }
            }
            assert!(expected.iter().any(|&(epoch, _)| epoch == 0));
            assert!(expected.iter().any(|&(epoch, _)| epoch == 1));
            assert!(expected.len() < 200);
            if skip_in_check {
                let before = expected.len();
                expected.retain(|id| !excluded.contains(id));
                assert!(expected.len() < before);
            }
            for workers in [1, 4] {
                for shuffle in [false, true] {
                    let mut loader = bucket_loader(sampling.clone(), workers, shuffle);
                    let state = loader.bucket_samplings[0].as_ref().unwrap().clone();
                    let mut completed = false;
                    for _ in 0..1000 {
                        let (batch, buckets) = loader.next_batch().unwrap().unwrap();
                        assert_eq!(batch.n_positions, 8);
                        assert_eq!(buckets.len(), 8);
                        loader.recycle((batch, buckets));
                        if state
                            .progress
                            .lock()
                            .unwrap()
                            .epochs
                            .first_key_value()
                            .is_some_and(|(&epoch, _)| epoch > 1)
                        {
                            completed = true;
                            break;
                        }
                    }
                    assert!(completed, "two epochs did not complete");
                    let mut actual: Vec<_> = state
                        .accepted
                        .lock()
                        .unwrap()
                        .iter()
                        .copied()
                        .filter(|&(epoch, _)| epoch < 2)
                        .collect();
                    actual.sort_unstable();
                    assert_eq!(actual, expected, "workers={workers} shuffle={shuffle}");
                }
            }
        }
    }
}

#[test]
fn sampling_barren_guard_waits_for_out_of_order_completions() {
    let mut progress = BucketProgress::default();
    for epoch in 0..5 {
        progress.epochs.insert(
            epoch,
            EpochSampling {
                pending: u64::from(epoch == 0),
                kept: 0,
                closed: true,
                full_pass: true,
            },
        );
    }
    progress.check().unwrap();
    assert_eq!(progress.barren, 0);
    let first = progress.epochs.get_mut(&0).unwrap();
    first.pending = 0;
    first.kept = 1;
    progress.check().unwrap();
    assert_eq!(progress.barren, 4);
    progress.epochs.insert(
        5,
        EpochSampling {
            pending: 0,
            kept: 0,
            closed: true,
            full_pass: true,
        },
    );
    assert!(progress.check().is_err());
}

#[test]
fn shuffled_resume_skips_psv_decoding_for_draws_above_all_bucket_rates() {
    let sampling = Sampling {
        bucket_keep_rates: Some(vec![0.0, 0.1, 0.2]),
        keep_bucket: Some(crate::sampling::KeepBucket::Spec {
            spec: "handmajor3".into(),
        }),
        ..Default::default()
    };
    let mut source = reader(Sampling::default());
    let keep_bucket = sampling.prepare_keep_bucket().unwrap().unwrap();
    source.configure_sampling(sampling.clone(), Some(Arc::new(keep_bucket.evaluator)));
    let mut windowed = WindowedPsvReader::spawn(source, 17, true, 123);
    windowed
        .restore_window(&TeacherPosition {
            window_index: Some(0),
            window_offset: 16,
            ..Default::default()
        })
        .unwrap();
    let window = windowed.current.as_ref().unwrap();
    let expected: Vec<_> = window.records[..window.next]
        .iter()
        .filter(|record| sampling.draw(0, record.epoch, record.record_index) < 0.2)
        .map(|record| record.record_index)
        .collect();
    assert!(!expected.is_empty() && expected.len() < window.next);
    let decoded = std::cell::RefCell::new(Vec::new());
    windowed
        .replay_sampling(BucketMode::KingRank9, 9, |record| {
            decoded.borrow_mut().push(record.record.record_index);
            record.record.decode()
        })
        .unwrap();
    assert_eq!(decoded.into_inner(), expected);
}

#[test]
fn sampling_loader_rejects_hcpe_ply_options_before_starting_workers() {
    let path = fixture("sample.hcpe");
    for sampling in [
        Sampling {
            min_ply: Some(18),
            ..Default::default()
        },
        Sampling {
            ply_keep_curve: vec![(0.0, 1.0)],
            ..Default::default()
        },
    ] {
        let result = BucketedPrefetchedLoader::spawn_with_score_sources(
            &[&path],
            8,
            None,
            None,
            2,
            BucketMode::KingRank9,
            FeatureSet::HalfKaHmMerged.spec(),
            true,
            9,
            3800,
            false,
            None,
            0,
            false,
            0,
            sampling,
        );
        assert!(result.err().unwrap().to_string().contains("HCPE"));
    }
}

#[test]
fn bucket_assembly_preserves_sparse_rows_and_replays_partial_chunks() {
    let path = fixture("sample.psv");
    let spec = FeatureSet::HalfKaHmMerged.spec();
    let row = |batch: &Batch, buckets: &[i32], i: usize| {
        let start = i * batch.max_active;
        let end = start + batch.nnz[i] as usize;
        (
            batch.stm_indices[start..end].to_vec(),
            batch.nstm_indices[start..end].to_vec(),
            batch.score[i].to_bits(),
            batch.wdl[i].to_bits(),
            batch.per_pos_norm[i].to_bits(),
            buckets[i],
        )
    };
    for rate in [0.5, 1.0] {
        let sampling = Sampling {
            bucket_keep_rates: Some(vec![rate; 9]),
            skip_seed: 42,
            ..Default::default()
        };
        let mut physical = reader(Sampling::default());
        let mut expected = Vec::new();
        while expected.len() < 140 {
            let record = physical.next().unwrap();
            let board = record.decode().unwrap();
            let bucket = BucketMode::KingRank9.bucket_board(&board, 9);
            if sampling.accepts(0, record.epoch, record.record_index, rate) {
                let mut batch = Batch::with_capacity(1, spec);
                batch.push_decoded(&board).unwrap();
                expected.push(row(&batch, &[i32::from(bucket)], 0));
            }
        }
        for workers in [1, 4] {
            let open = |position: Option<&TeacherPosition>| {
                BucketedPrefetchedLoader::spawn_mixed_resumable(
                    &[&path],
                    BucketedLoaderOptions {
                        sampling: sampling.clone(),
                        batch_size: 7,
                        score_drop_abs: None,
                        score_clamp_abs: None,
                        num_workers: workers,
                        bucket_mode: BucketMode::KingRank9,
                        feature_set: spec,
                        compute_bucket: true,
                        num_buckets: 9,
                        train_end_offset: 4000,
                        monitor_active: false,
                        skip_mask: None,
                        labels: LabelOptions::default(),
                        teacher_shuffle_buffer_mib: 0,
                        teacher_shuffle: false,
                        teacher_shuffle_seed: 0,
                    },
                    &[],
                    0,
                    position,
                )
                .unwrap()
            };
            let mut loader = open(None);
            let mut partial = false;
            let mut actual = Vec::new();
            for _ in 0..20 {
                let slot = loader.next_batch().unwrap().unwrap();
                assert_eq!(slot.0.len(), 7);
                for i in 0..7 {
                    actual.push(row(&slot.0, &slot.1, i));
                }
                loader.recycle(slot);
                let position = loader.position().clone();
                partial |= position.bucket_skip != 0;
                drop(loader);
                loader = open(Some(&position));
            }
            assert_eq!(actual, expected, "rate={rate} workers={workers}");
            assert_eq!(partial, rate != 1.0);
        }
    }
}

#[test]
fn bucket_assembly_orders_pending_chunks_reuses_buffers_and_surfaces_missing_chunk_errors() {
    let spec = FeatureSet::HalfKaHmMerged.spec();
    let make = || {
        let (tx, rx) = mpsc::sync_channel(4);
        let (pool_tx, pool_rx) = mpsc::sync_channel(4);
        let loader = BucketedPrefetchedLoader {
            result_rx: Some(rx),
            pending: BTreeMap::new(),
            assembly: Some(BucketAssembly {
                chunk: None,
                offset: 0,
                resume_skip: 0,
                outputs: Mutex::new(Vec::new()),
                batch_size: 4,
                feature_set: spec,
                teacher_count: 2,
                packed: None,
            }),
            next_sequence: 0,
            ordered: true,
            position: TeacherPosition::default(),
            sampling_counts: Vec::new(),
            bucket_samplings: Vec::new(),
            pool_tx: Some(pool_tx),
            active_hist: None,
            handles: Vec::new(),
            stop: Arc::new(AtomicBool::new(false)),
            after_stop: None,
        };
        (loader, tx, pool_rx)
    };
    let chunk = |sequence, scores: &[i16]| {
        let mut batch = Batch::with_capacity(4, spec);
        for &score in scores {
            let mut board = reader(Sampling::default())
                .next()
                .unwrap()
                .decode()
                .unwrap();
            board.score = score;
            batch.push_decoded(&board).unwrap();
        }
        DecodedChunk {
            before: TeacherPosition {
                next_record: sequence * 4,
                ..Default::default()
            },
            after: TeacherPosition {
                next_record: (sequence + 1) * 4,
                ..Default::default()
            },
            sources: scores.iter().map(|s| *s as usize % 2).collect(),
            slot: (batch, scores.iter().map(|s| i32::from(*s) % 9).collect()),
        }
    };
    let (mut loader, tx, pool_rx) = make();
    for (sequence, scores) in [(2, &[4, 5, 6][..]), (1, &[]), (0, &[1, 2, 3]), (3, &[7, 8])] {
        tx.send(Ok((sequence, chunk(sequence, scores)))).unwrap();
    }
    drop(tx);
    let first = loader.next_batch().unwrap().unwrap();
    assert_eq!(first.0.score, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(first.1, [1, 2, 3, 4]);
    assert_eq!(first.0.teacher_counts, [2, 2]);
    assert_eq!(loader.position().next_record, 8);
    assert_eq!(loader.position().bucket_skip, 1);
    let buffer = first.0.stm_indices.as_ptr();
    loader.recycle(first);
    let second = loader.next_batch().unwrap().unwrap();
    assert_eq!(second.0.stm_indices.as_ptr(), buffer);
    assert_eq!(second.0.score, [5.0, 6.0, 7.0, 8.0]);
    assert_eq!(second.0.teacher_counts, [2, 2]);
    assert_eq!(loader.position().next_record, 16);
    assert_eq!(loader.position().bucket_skip, 0);
    loader.recycle(second);
    assert!(loader.next_batch().unwrap().is_none());
    assert_eq!(pool_rx.try_iter().count(), 4);

    let (mut loader, tx, _pool_rx) = make();
    tx.send(Ok((1, chunk(1, &[5, 6, 7, 8])))).unwrap();
    tx.send(Err(io::Error::other("decode chunk 0: failed")))
        .unwrap();
    let error = loader.next_batch().unwrap_err();
    assert!(error.to_string().contains("decode chunk 0: failed"));
    assert_eq!(loader.position(), &TeacherPosition::default());
}

#[test]
#[ignore = "CPU loader throughput: cargo test -p nnue-train --release benchmark_skip_in_check_loader -- --ignored --nocapture"]
fn benchmark_skip_in_check_loader() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("loader-benchmark.psv");
    let fixture_bytes = std::fs::read(fixture("sample.psv")).unwrap();
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    for _ in 0..20_000 {
        file.write_all(&fixture_bytes).unwrap();
    }
    file.flush().unwrap();
    drop(file);
    let window = 128;
    let threads = 16;
    for (skip_in_check, keep_rate, runs) in [(false, 1.0, 2), (true, 1.0, 2), (true, 0.25, 1)] {
        for run in 1..=runs {
            let started = std::time::Instant::now();
            let mut loader = BucketedPrefetchedLoader::spawn_mixed_resumable(
                &[&path],
                BucketedLoaderOptions {
                    sampling: Sampling {
                        skip_in_check,
                        keep_rate,
                        ..Default::default()
                    },
                    batch_size: 16384,
                    score_drop_abs: None,
                    score_clamp_abs: None,
                    num_workers: threads,
                    bucket_mode: BucketMode::KingRank9,
                    feature_set: FeatureSet::HalfKaHmMerged.spec(),
                    compute_bucket: true,
                    num_buckets: 9,
                    train_end_offset: 80_000_000,
                    monitor_active: false,
                    skip_mask: None,
                    labels: Default::default(),
                    teacher_shuffle_buffer_mib: window,
                    teacher_shuffle: true,
                    teacher_shuffle_seed: 42,
                },
                &[],
                0,
                None,
            )
            .unwrap();
            // Include startup and window fill; consume enough batches to cross epochs.
            let mut positions = 0;
            for _ in 0..512 {
                let slot = loader.next_batch().unwrap().unwrap();
                positions += slot.0.n_positions;
                std::hint::black_box(&slot);
                loader.recycle(slot);
            }
            let elapsed = started.elapsed().as_secs_f64();
            eprintln!(
                "window_mib={window} threads={threads} skip_in_check={skip_in_check} keep_rate={keep_rate} run={run} positions={positions} seconds={elapsed:.3} positions_per_second={:.0}",
                positions as f64 / elapsed
            );
        }
    }
}

#[test]
fn parallel_check_read_ahead_preserves_sampling_and_restore() {
    for name in ["sample.psv", "sample.hcpe"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, std::fs::read(fixture(name)).unwrap().repeat(200)).unwrap();
        let end = teacher_data_bytes(&[&path]).unwrap();
        for threads in [1, 4, 16] {
            let open = |parallel| {
                let mut source =
                    PsvEpochReader::new_range(&[&path], 0, end, None, None, None).unwrap();
                source.configure_sampling(
                    Sampling {
                        skip_in_check: true,
                        keep_rate: 0.7,
                        skip_seed: 38,
                        ..Default::default()
                    },
                    None,
                );
                if parallel {
                    source.check_pool = Some(Arc::new(Mutex::new(
                        CheckPool::new(threads, Arc::clone(&source.stop)).unwrap(),
                    )));
                }
                source
            };
            let mut serial = open(false);
            let mut parallel = open(true);
            for step in 0..20_250 {
                let expected = serial.next().unwrap();
                let actual = parallel.next().unwrap();
                assert_eq!(
                    (actual.epoch, actual.record_index, actual.score()),
                    (expected.epoch, expected.record_index, expected.score())
                );
                assert_eq!(
                    parallel
                        .sampling_counts
                        .skipped_in_check
                        .load(Ordering::Relaxed),
                    serial
                        .sampling_counts
                        .skipped_in_check
                        .load(Ordering::Relaxed)
                );
                if step == 37 {
                    let position = TeacherPosition {
                        epoch: parallel.epoch,
                        next_record: parallel.record_index,
                        ..Default::default()
                    };
                    parallel.restore(&position).unwrap();
                }
            }
        }
    }
}

#[test]
fn parallel_checks_preserve_full_batches_across_resume_and_workers() {
    let path = fixture("sample.psv");
    for window in [0, 1] {
        for mixed in [false, true] {
            let mixes = if mixed {
                vec![MixSource::new(path.clone(), 0.3)]
            } else {
                vec![]
            };
            let open = |threads, position: Option<&TeacherPosition>| {
                BucketedPrefetchedLoader::spawn_mixed_resumable(
                    &[&path],
                    BucketedLoaderOptions {
                        sampling: Sampling {
                            skip_in_check: true,
                            ..Default::default()
                        },
                        batch_size: 16,
                        score_drop_abs: None,
                        score_clamp_abs: None,
                        num_workers: threads,
                        bucket_mode: BucketMode::KingRank9,
                        feature_set: FeatureSet::HalfKaHmMerged.spec(),
                        compute_bucket: true,
                        num_buckets: 9,
                        train_end_offset: 4000,
                        monitor_active: false,
                        skip_mask: None,
                        labels: Default::default(),
                        teacher_shuffle_buffer_mib: window,
                        teacher_shuffle: true,
                        teacher_shuffle_seed: 42,
                    },
                    &mixes,
                    23,
                    position,
                )
                .unwrap()
            };
            let collect = |loader: &mut BucketedPrefetchedLoader, count| {
                let mut positions = Vec::new();
                for _ in 0..count {
                    let slot = loader.next_batch().unwrap().unwrap();
                    let batch = &slot.0;
                    for i in 0..batch.n_positions {
                        let start = i * batch.max_active;
                        let end = start + batch.nnz[i] as usize;
                        positions.push((
                            batch.score[i],
                            batch.wdl[i],
                            slot.1[i],
                            batch.stm_indices[start..end].to_vec(),
                            batch.nstm_indices[start..end].to_vec(),
                        ));
                    }
                    loader.recycle(slot);
                }
                positions
            };
            let expected = collect(&mut open(1, None), 24);
            for threads in [1, 4, 16] {
                for _ in 0..2 {
                    let mut loader = open(threads, None);
                    let mut actual = collect(&mut loader, 7);
                    let position = loader.position().clone();
                    drop(loader);
                    actual.extend(collect(&mut open(threads, Some(&position)), 17));
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

#[test]
fn parallel_checks_reject_all_check_epochs() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("all-check.psv");
    let mut physical = PsvFileLoader::new(fixture("sample.psv")).unwrap();
    let checked = loop {
        let record = physical.next_psv().unwrap().unwrap();
        if shogi_features::threat::is_in_check(&record.decode()) {
            break record;
        }
    };
    std::fs::write(&path, checked.as_bytes()).unwrap();
    let mut source = PsvEpochReader::new_range(&[&path], 0, 40, None, None, None).unwrap();
    source.sampling.skip_in_check = true;
    source.check_pool = Some(Arc::new(Mutex::new(
        CheckPool::new(4, Arc::clone(&source.stop)).unwrap(),
    )));
    assert!(
        source
            .next()
            .err()
            .unwrap()
            .to_string()
            .contains("no usable positions")
    );
    assert_eq!(
        source
            .sampling_counts
            .skipped_in_check
            .load(Ordering::Relaxed),
        u64::from(MAX_BARREN_PASSES)
    );
}

#[test]
fn failed_check_pool_never_reads_another_teacher() {
    for fail_on_receive in [false, true] {
        let stop = Arc::new(AtomicBool::new(false));
        let mut pool = CheckPool::new(3, stop).unwrap();
        let worker = &mut pool.workers[1];
        worker.input.take();
        worker.handle.take().unwrap().join().unwrap();
        let (input, jobs) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        worker.input = Some(input);
        worker.handle = Some(thread::spawn(move || {
            if fail_on_receive {
                ready_tx.send(()).unwrap();
                let _ = jobs.recv();
            } else {
                drop(jobs);
                ready_tx.send(()).unwrap();
            }
            panic!("injected check worker failure");
        }));
        ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("first.psv");
        std::fs::write(
            &path,
            std::fs::read(fixture("sample.psv")).unwrap().repeat(30),
        )
        .unwrap();
        let mut first = TeacherFileLoader::new_range(&[&path], 0, 120_000).unwrap();
        let error = loop {
            match pool.read(&mut first) {
                Ok(records) => assert!(!records.is_empty()),
                Err(error) => break error,
            }
        };
        assert!(
            error.to_string().contains("injected check worker failure"),
            "{error}"
        );
        let mut second = TeacherFileLoader::new_range(&[&path], 0, 120_000).unwrap();
        second.after_physical_record =
            Some(Box::new(|| panic!("failed pool read another teacher")));
        assert_eq!(
            pool.read(&mut second).err().unwrap().to_string(),
            error.to_string()
        );
    }
}

#[test]
fn parallel_decode_panic_reports_file_and_record() {
    // The broken record's score is -1, so a drop threshold of 1 filters it out before the
    // in-check decision; the decode failure must still be reported.
    for score_drop_abs in [None, Some(1)] {
        parallel_decode_panic_reports_file_and_record_with(score_drop_abs);
    }
}

fn parallel_decode_panic_reports_file_and_record_with(score_drop_abs: Option<i32>) {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.psv");
    let broken = dir.path().join("broken.psv");
    std::fs::write(&first, std::fs::read(fixture("sample.psv")).unwrap()).unwrap();
    std::fs::write(&broken, [255_u8; 40]).unwrap();
    let mut source =
        PsvEpochReader::new_range(&[&first, &broken], 0, 4040, None, None, None).unwrap();
    source.sampling.skip_in_check = true;
    source.score_drop_abs = score_drop_abs;
    source.check_pool = Some(Arc::new(Mutex::new(
        CheckPool::with_checker(4, Arc::clone(&source.stop), |record| {
            assert_ne!(record.score(), -1, "injected decode panic");
            record
                .decode()
                .map(|board| shogi_features::threat::is_in_check(&board))
        })
        .unwrap(),
    )));
    let error = (0..101)
        .find_map(|_| source.next().err())
        .expect("corrupt record must fail within one epoch");
    let message = error.to_string();
    assert!(
        message.contains("broken.psv: record 0 (line 1)"),
        "{message}"
    );
    assert!(message.contains("check worker panicked:"), "{message}");
    assert!(!message.ends_with("panicked: "));
    drop(source);
}

#[test]
fn cancelled_pool_does_not_open_the_next_file() {
    let dir = tempfile::tempdir().unwrap();
    let first = dir.path().join("first.psv");
    let second = dir.path().join("second.psv");
    let bytes = std::fs::read(fixture("sample.psv")).unwrap();
    std::fs::write(&first, &bytes).unwrap();
    std::fs::write(&second, &bytes).unwrap();
    let mut loader = TeacherFileLoader::new_range(&[&first, &second], 0, 8000).unwrap();
    std::fs::remove_file(&second).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let trigger = Arc::clone(&stop);
    let reads = Arc::new(AtomicU64::new(0));
    let observed = Arc::clone(&reads);
    loader.after_physical_record = Some(Box::new(move || {
        if observed.fetch_add(1, Ordering::Relaxed) == 99 {
            trigger.store(true, Ordering::Relaxed);
        }
    }));
    let mut pool = CheckPool::new(16, stop).unwrap();
    assert_eq!(
        pool.read(&mut loader).err().unwrap().kind(),
        io::ErrorKind::Interrupted
    );
    assert_eq!(reads.load(Ordering::Relaxed), 100);
    assert_eq!(loader.rest.len(), 1);
}

#[test]
fn cancellation_interrupts_result_wait_and_remaining_worker_records() {
    let path = fixture("sample.psv");
    let stop = Arc::new(AtomicBool::new(false));
    let checked = Arc::new(AtomicU64::new(0));
    let observed = Arc::clone(&checked);
    let (ready_tx, ready_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let mut pool = CheckPool::with_checker(1, Arc::clone(&stop), move |_| {
        observed.fetch_add(1, Ordering::Relaxed);
        ready_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        Ok(false)
    })
    .unwrap();
    let mut loader = TeacherFileLoader::new_range(&[&path], 0, 4000).unwrap();
    let (read_tx, read_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let task = thread::spawn(move || {
        read_tx
            .send(pool.read(&mut loader).err().unwrap().kind())
            .unwrap();
        drop(pool);
        done_tx.send(()).unwrap();
    });
    ready_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    stop.store(true, Ordering::Relaxed);
    assert_eq!(
        read_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        io::ErrorKind::Interrupted
    );
    assert!(
        done_rx.try_recv().is_err(),
        "Drop must wait for the running worker"
    );
    release_tx.send(()).unwrap();
    done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
    task.join().unwrap();
    assert_eq!(checked.load(Ordering::Relaxed), 1);
}

#[test]
fn checked_blocks_preserve_bytes_and_defer_partial_read_errors() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("positions.psv");
    let sample = std::fs::read(fixture("sample.psv")).unwrap();
    let mut full_hand = [0u8; 40];
    full_hand[1] = 80;
    let mut bit = 15 + 79;
    for (count, code, width) in [
        (18, 0, 3),
        (4, 1, 5),
        (4, 5, 5),
        (4, 3, 5),
        (4, 7, 5),
        (2, 15, 7),
        (2, 31, 7),
    ] {
        for _ in 0..count {
            for shift in 0..width {
                full_hand[bit / 8] |= ((code >> shift) & 1) << (bit % 8);
                bit += 1;
            }
        }
    }
    assert_eq!(bit, 256);
    let mut bytes = Vec::new();
    let mut seed = 37u32;
    for i in 0..5127 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let start = (seed as usize % (sample.len() / 40)) * 40;
        match i {
            1023 => bytes.extend_from_slice(&full_hand),
            1024 => bytes.extend_from_slice(&[255; 40]),
            _ => bytes.extend_from_slice(&sample[start..start + 40]),
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    let mut reader = TeacherFileLoader::new_range(&[&path], 0, bytes.len() as u64).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(bytes.len() as u64 - 1)
        .unwrap();
    let mut pool = CheckPool::new(3, Arc::new(AtomicBool::new(false))).unwrap();
    for raw in bytes.chunks_exact(40).take(5126) {
        if reader.checked_records.is_empty() {
            reader.checked_records = pool.read(&mut reader).unwrap();
            assert!(reader.pending_checks.len() < 3);
        }
        let (TeacherRecord::Psv(record), checked) = reader.checked_records.pop_front().unwrap()
        else {
            panic!()
        };
        assert_eq!(record.as_bytes(), raw);
        assert_eq!(
            checked.unwrap(),
            shogi_features::threat::is_in_check(&record.decode())
        );
    }
    assert!(reader.checked_records.is_empty());
    assert_eq!(
        pool.read(&mut reader).err().unwrap().kind(),
        io::ErrorKind::UnexpectedEof
    );
}

#[test]
fn checked_hcpe_error_precedes_score_drop_across_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.hcpe");
    let mut bytes = std::fs::read(fixture("sample.hcpe")).unwrap().repeat(32);
    bytes[3072 * 38..3073 * 38].fill(255);
    std::fs::write(&path, &bytes).unwrap();
    let mut source =
        PsvEpochReader::new_range(&[&path], 0, bytes.len() as u64, Some(1), None, None).unwrap();
    source.sampling.skip_in_check = true;
    source.check_pool = Some(Arc::new(Mutex::new(
        CheckPool::new(3, Arc::clone(&source.stop)).unwrap(),
    )));
    let error = (0..3073).find_map(|_| source.next().err()).unwrap();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(
        error.to_string().contains("bad.hcpe: record 3072"),
        "{error}"
    );
    assert_eq!(source.sampling_counts.read.load(Ordering::Relaxed), 3073);
}
