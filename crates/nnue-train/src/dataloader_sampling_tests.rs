use super::*;
use crate::sampling::Sampling;
use shogi_features::FeatureSet;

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
    reader.filter_mut().sampling = sampling;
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
            reader.filter_mut().sampling.keep_rate = 0.65;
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
    main.filter_mut().sampling.skip_in_check = true;
    main.filter_pool = Some(Arc::new(
        FilterPool::new(2, Arc::clone(&main.stop)).unwrap(),
    ));
    let mix = MixSource::new(path.clone(), 0.5);
    let mut mixed = MixedTeacherReader::new(main, std::slice::from_ref(&mix), 0).unwrap();
    let mut unmasked = make_reader();
    unmasked.filter_mut().sampling.skip_in_check = true;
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
                        in_check_mask: None,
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

/// 並列の読み出しと 1 件ずつの読み出しが、同じ列・件数・再開位置を返す。
#[test]
fn parallel_blocks_match_the_serial_reader() {
    let dir = tempfile::tempdir().unwrap();
    let options = crate::zstd_psv::CompressOptions {
        records_per_frame: 1000,
        ..Default::default()
    };
    for name in ["sample.psv", "sample.psv.zst", "sample.hcpe"] {
        let psv = !name.ends_with("hcpe");
        let record_bytes = if psv { 40 } else { 38 };
        let sample = fixture(if psv { "sample.psv" } else { name });
        let mut data = std::fs::read(sample).unwrap().repeat(130);
        if psv {
            for (i, record) in data.chunks_exact_mut(40).enumerate() {
                record[34..36].copy_from_slice(&(i as i16).wrapping_mul(37).to_le_bytes());
                record[39] = (i % 4) as u8;
            }
        }
        // block の境目が byte の境目とも file の境目とも揃わない分け方。
        let parts: Vec<PathBuf> = [0..4099, 4099..4100, 4100..13000]
            .into_iter()
            .enumerate()
            .map(|(i, range)| {
                let bytes = &data[range.start * record_bytes..range.end * record_bytes];
                let path = dir.path().join(format!("{i}-{name}"));
                if name.ends_with("zst") {
                    let plain = dir.path().join(format!("{i}-plain.psv"));
                    std::fs::write(&plain, bytes).unwrap();
                    crate::zstd_psv::compress_psv(&plain, &path, &options).unwrap();
                } else {
                    std::fs::write(&path, bytes).unwrap();
                }
                path
            })
            .collect();
        let records = 13000_usize;
        let bits = |file: &str, step: usize| {
            let mut bits = vec![0_u8; records.div_ceil(8)];
            for index in (0..records).step_by(step) {
                bits[index / 8] |= 1 << (index % 8);
            }
            let path = dir.path().join(file);
            std::fs::write(&path, bits).unwrap();
            path
        };
        let (skip, preserve) = (bits("skip.bits", 7), bits("preserve.bits", 3));
        let scores = dir.path().join("scores.i16");
        let values: Vec<i16> = (0..records).map(|i| (i % 1500) as i16 - 700).collect();
        std::fs::write(
            &scores,
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let checks = dir.path().join("check.bits");
        crate::in_check_mask::write(&parts, &checks, 2, |_, _| {}).unwrap();
        for (sidecar, masked) in [(true, false), (false, true)] {
            let open = |parallel| {
                let score_source = if sidecar || !psv {
                    ScoreSource::Sidecar {
                        scores: scores.as_path(),
                        mask: Some(preserve.as_path()),
                    }
                } else {
                    ScoreSource::DualLabel(DualLabelMode::Gated)
                };
                let mut source = PsvEpochReader::new_range(
                    &parts,
                    13 * record_bytes as u64,
                    12_990 * record_bytes as u64,
                    Some(600),
                    Some(500),
                    LabelOptions {
                        score_source: Some(score_source),
                        tree_sample_eval_only: psv,
                    },
                )
                .unwrap();
                source.set_skip_mask(&skip).unwrap();
                if masked {
                    source.set_in_check_mask(&checks).unwrap();
                }
                source.configure_sampling(
                    Sampling {
                        skip_in_check: true,
                        keep_rate: 0.7,
                        tree_sample_accept: 0.9,
                        decided_score: Some(300),
                        decided_accept: Some(0.5),
                        min_ply: psv.then_some(20),
                        skip_seed: 38,
                        ..Default::default()
                    },
                    None,
                );
                if parallel {
                    source.filter_pool = Some(Arc::new(
                        FilterPool::new(4, Arc::clone(&source.stop)).unwrap(),
                    ));
                    // 待たされて増えるのを当てにせず、複数の block を必ず同時に流す。
                    source.blocks.depth = 4;
                }
                source
            };
            let mut serial = open(false);
            let mut parallel = open(true);
            let mut in_flight = 0;
            for epoch in 0..3 {
                let mut survivors = 0;
                loop {
                    let expected = serial.next_in_epoch().unwrap();
                    let actual = parallel.next_in_epoch().unwrap();
                    in_flight = in_flight.max(parallel.blocks.pending.len());
                    let row = |record: Option<IdentifiedRecord>| {
                        record.map(|r| {
                            let board = r.record.decode().unwrap();
                            let label = (board.score, board.result, r.tree_sample);
                            (r.epoch, r.record_index, label)
                        })
                    };
                    assert_eq!(row(actual), row(expected), "{name}");
                    assert_eq!(parallel.position(), serial.position());
                    if expected.is_none() {
                        break;
                    }
                    survivors += 1;
                    if epoch == 1 && survivors % 700 == 5 {
                        let position = parallel.position();
                        parallel.restore(&position).unwrap();
                    }
                }
                assert!(survivors > 2000, "{name}: {survivors}");
                if epoch == 0 {
                    let counts = |reader: &PsvEpochReader| {
                        let counts = &reader.sampling_counts;
                        [
                            &counts.read,
                            &counts.kept,
                            &counts.decided_kept,
                            &counts.decided_skipped,
                            &counts.skipped_in_check,
                            &counts.skipped_by_mask,
                        ]
                        .map(|count| count.load(Ordering::Relaxed))
                    };
                    assert_eq!(counts(&parallel), counts(&serial));
                    assert!(counts(&serial).iter().all(|&count| count > 0));
                    assert!(in_flight > 1, "blocks were filtered one at a time");
                }
            }
        }
    }
}

#[test]
fn waiting_for_a_block_doubles_the_read_ahead() {
    let path = fixture("sample.psv");
    let end = teacher_data_bytes(&[&path]).unwrap();
    let mut source = PsvEpochReader::new_range(&[&path], 0, end, None, None, None).unwrap();
    for expected in [2, 4, 8, 16, 32, 64, 64] {
        // 結果を送らずに閉じた block は、取り出した時点で必ず届いていない。
        source.blocks.pending.push_back(mpsc::channel().1);
        assert!(source.receive_block().is_err());
        assert_eq!(source.blocks.depth, expected);
    }
}

#[test]
fn in_check_masks_replace_the_decoded_checks() {
    for name in ["sample.psv", "sample.hcpe"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, std::fs::read(fixture(name)).unwrap().repeat(3)).unwrap();
        let end = teacher_data_bytes(&[&path]).unwrap();
        let mask = dir.path().join("check.bits");
        crate::in_check_mask::write(&[&path], &mask, 2, |_, _| {}).unwrap();
        let open = |mask: Option<&Path>| {
            let mut source = PsvEpochReader::new_range(&[&path], 0, end, None, None, None).unwrap();
            source.configure_sampling(
                Sampling {
                    skip_in_check: true,
                    keep_rate: 0.7,
                    skip_seed: 38,
                    ..Default::default()
                },
                None,
            );
            if let Some(mask) = mask {
                source.set_in_check_mask(mask).unwrap();
            }
            source
        };
        let mut decoded = open(None);
        let mut masked = open(Some(&mask));
        for step in 0..700 {
            let expected = decoded.next().unwrap();
            let actual = masked.next().unwrap();
            assert_eq!(
                (actual.epoch, actual.record_index),
                (expected.epoch, expected.record_index)
            );
            assert_eq!(
                masked
                    .sampling_counts
                    .skipped_in_check
                    .load(Ordering::Relaxed),
                decoded
                    .sampling_counts
                    .skipped_in_check
                    .load(Ordering::Relaxed)
            );
            if step == 37 {
                let position = masked.position();
                masked.restore(&position).unwrap();
            }
        }

        // 照合の後で bit を全て立てると全行が除かれる。復号した結果は使わない。
        let mut masked = open(Some(&mask));
        std::fs::write(
            &mask,
            vec![0xff; std::fs::metadata(&mask).unwrap().len() as usize],
        )
        .unwrap();
        assert!(masked.next_in_epoch().unwrap().is_none());

        // 行数が同じでも内容の違う bitmap は開けない。
        let mut wrong = open(None);
        std::fs::write(
            &mask,
            vec![0; std::fs::metadata(&mask).unwrap().len() as usize],
        )
        .unwrap();
        let error = wrong.set_in_check_mask(&mask).unwrap_err();
        assert!(
            error.to_string().contains("does not match teacher"),
            "{error}"
        );
        std::fs::write(&mask, [0]).unwrap();
        let error = wrong.set_in_check_mask(&mask).unwrap_err();
        assert!(error.to_string().contains("has size 1 bytes"), "{error}");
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
            let open_masked = |threads,
                               position: Option<&TeacherPosition>,
                               main_mask: Option<&Path>,
                               mix_mask: Option<&Path>| {
                let mut mixes = mixes.clone();
                for mix in &mut mixes {
                    mix.in_check_mask = mix_mask.map(Path::to_path_buf);
                }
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
                        in_check_mask: main_mask,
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
            let open = |threads, position: Option<&TeacherPosition>| {
                open_masked(threads, position, None, None)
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
            let mut loader = open(4, None);
            let mut actual = collect(&mut loader, 7);
            let position = loader.position().clone();
            drop(loader);
            actual.extend(collect(&mut open(4, Some(&position)), 17));
            assert_eq!(actual, expected);

            let dir = tempfile::tempdir().unwrap();
            let mask = dir.path().join("check.bits");
            crate::in_check_mask::write(&[&path], &mask, 1, |_, _| {}).unwrap();
            for (main, mix) in [
                (Some(&*mask), None),
                (None, Some(&*mask)),
                (Some(&*mask), Some(&*mask)),
            ] {
                let mut loader = open_masked(4, None, main, mix);
                let mut actual = collect(&mut loader, 7);
                let position = loader.position().clone();
                drop(loader);
                actual.extend(collect(&mut open_masked(4, Some(&position), main, mix), 17));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn in_check_masks_require_the_filter() {
    let mask = Path::new("check.bits");
    validate_in_check_masks(true, &[None, Some(mask)]).unwrap();
    validate_in_check_masks(false, &[None, None]).unwrap();
    assert!(validate_in_check_masks(false, &[None, Some(mask)]).is_err());
}

#[test]
fn a_panicking_filter_worker_fails_the_stream_for_every_later_read() {
    let path = fixture("sample.psv");
    let source = reader(Sampling {
        skip_in_check: true,
        ..Default::default()
    });
    let pool = FilterPool::with_checker(3, Arc::clone(&source.stop), |_| {
        panic!("injected check failure")
    });
    let pool = Arc::new(pool.unwrap());
    let mut mixed = MixedTeacherReader::new(source, &[MixSource::new(path, 0.5)], 0).unwrap();
    for source in &mut mixed.sources {
        source.filter_pool = Some(Arc::clone(&pool));
    }
    for _ in 0..3 {
        let error = mixed.next().err().unwrap();
        assert!(
            error.to_string().contains("injected check failure"),
            "{error}"
        );
    }
}

#[test]
fn cancellation_interrupts_the_block_wait_and_remaining_worker_records() {
    let mut source = reader(Sampling {
        skip_in_check: true,
        ..Default::default()
    });
    let stop = Arc::clone(&source.stop);
    let checked = Arc::new(AtomicU64::new(0));
    let observed = Arc::clone(&checked);
    let (ready_tx, ready_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let pool = FilterPool::with_checker(1, Arc::clone(&stop), move |_| {
        observed.fetch_add(1, Ordering::Relaxed);
        ready_tx.send(()).unwrap();
        release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        Ok(false)
    });
    source.filter_pool = Some(Arc::new(pool.unwrap()));
    let (read_tx, read_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let task = thread::spawn(move || {
        read_tx.send(source.next().err().unwrap().kind()).unwrap();
        drop(source);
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
fn blocks_preserve_bytes_and_defer_partial_read_errors() {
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
            4095 => bytes.extend_from_slice(&full_hand),
            4096 => bytes.extend_from_slice(&[255; 40]),
            _ => bytes.extend_from_slice(&sample[start..start + 40]),
        }
    }
    std::fs::write(&path, &bytes).unwrap();
    let mut sources = [false, true].map(|skip_in_check| {
        let mut source =
            PsvEpochReader::new_range(&[&path], 0, bytes.len() as u64, None, None, None).unwrap();
        source.filter_mut().sampling.skip_in_check = skip_in_check;
        source.filter_pool = Some(Arc::new(
            FilterPool::new(3, Arc::clone(&source.stop)).unwrap(),
        ));
        source
    });
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(bytes.len() as u64 - 1)
        .unwrap();
    let mut in_check = 0;
    for (index, raw) in bytes.chunks_exact(40).take(5126).enumerate() {
        let mut expected = PackedSfenValue::default();
        expected.as_bytes_mut().copy_from_slice(raw);
        let checked = shogi_features::threat::is_in_check(&expected.decode());
        in_check += usize::from(checked);
        for source in &mut sources {
            if checked && source.filter.sampling.skip_in_check {
                continue;
            }
            let record = source.next().unwrap();
            let TeacherRecord::Psv(psv) = record.record else {
                panic!()
            };
            assert_eq!(record.record_index, index as u64);
            assert_eq!(psv.as_bytes(), raw);
        }
    }
    assert!(in_check > 0);
    for mut source in sources {
        for _ in 0..2 {
            let error = source.next().err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        }
    }
}

#[test]
fn checked_hcpe_error_precedes_score_drop_across_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.hcpe");
    let mut bytes = std::fs::read(fixture("sample.hcpe")).unwrap().repeat(64);
    bytes[5000 * 38..5001 * 38].fill(255);
    std::fs::write(&path, &bytes).unwrap();
    let mut source =
        PsvEpochReader::new_range(&[&path], 0, bytes.len() as u64, Some(1), None, None).unwrap();
    source.filter_mut().sampling.skip_in_check = true;
    source.filter_pool = Some(Arc::new(
        FilterPool::new(3, Arc::clone(&source.stop)).unwrap(),
    ));
    let error = (0..5001).find_map(|_| source.next().err()).unwrap();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(
        error.to_string().contains("bad.hcpe: record 5000"),
        "{error}"
    );
    assert_eq!(source.sampling_counts.read.load(Ordering::Relaxed), 5001);
}
