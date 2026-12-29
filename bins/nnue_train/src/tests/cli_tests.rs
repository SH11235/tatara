//! CLI 構成テスト (clap、GPU 不要)。

use clap::Parser;

use crate::cli::*;
use crate::training::validate_bucket_mode;

/// `nnue-train <global flags...> simple` を parse して `Cli` を返す helper。
fn simple_cli(argv: &[&str]) -> Cli {
    let mut full = vec!["nnue-train"];
    full.extend_from_slice(argv);
    full.push("simple");
    Cli::try_parse_from(full).expect("simple cli should parse")
}

#[cfg(unix)]
#[test]
fn rescore_input_resolution_rejects_hcpe_behind_a_psv_alias() {
    let dir = std::env::temp_dir().join(format!("tatara-rescore-input-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    let hcpe = dir.join("teacher.HCPE");
    let psv = dir.join("teacher.psv");
    // The HCPE record size permits an input whose length is also divisible by 40.
    std::fs::write(&hcpe, vec![0_u8; 20 * 38]).unwrap();
    std::fs::write(&psv, vec![0_u8; 40]).unwrap();
    let hcpe_alias = dir.join("pool.psv");
    let psv_alias = dir.join("valid-pool.psv");
    std::os::unix::fs::symlink(&hcpe, &hcpe_alias).unwrap();
    std::os::unix::fs::symlink(&psv, &psv_alias).unwrap();
    let error = crate::training::canonicalize_rescore_input(&hcpe_alias).unwrap_err();
    assert!(error.to_string().contains("requires PSV, not HCPE"));
    assert_eq!(
        crate::training::canonicalize_rescore_input(&psv_alias).unwrap(),
        psv.canonicalize().unwrap()
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn resumed_horizon_overrides_superbatches_default_for_decay_and_one_cycle() {
    use nnue_train::schedule::LrSchedulerEnum;

    // cosine: --lr-final-superbatch 省略 + --superbatches 400 でも、resume した
    // 保存 horizon 100 が default を上書きして curve を pin する。
    let cosine = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "cosine",
        "--superbatches",
        "400",
        "layerstack",
    ])
    .expect("cosine parse");
    match crate::training::build_lr_scheduler(&cosine, Some(100)).expect("build cosine") {
        LrSchedulerEnum::CosineDecay(c) => assert_eq!(c.final_superbatch, 100),
        other => panic!("expected CosineDecay, got {other}"),
    }

    // one-cycle: 専用 horizon flag が無いので、保存 horizon が --superbatches を
    // 上書きして total を pin する。
    let one_cycle = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--superbatches",
        "400",
        "layerstack",
    ])
    .expect("one-cycle parse");
    match crate::training::build_lr_scheduler(&one_cycle, Some(100)).expect("build one-cycle") {
        LrSchedulerEnum::OneCycle(oc) => assert_eq!(oc.total_superbatch, 100),
        other => panic!("expected OneCycle, got {other}"),
    }
}

#[test]
fn data_split_around_subcommand_is_rejected() {
    let check = |argv: &[&str]| {
        let cli = Cli::try_parse_from(argv).unwrap();
        let argv: Vec<String> = argv.iter().map(|arg| arg.to_string()).collect();
        cli.validate_data_args(&argv)
    };
    assert!(
        check(&[
            "nnue-train",
            "--data",
            "a.psv",
            "--data=b.psv",
            "layerstack"
        ])
        .is_ok()
    );
    assert!(
        check(&[
            "nnue-train",
            "layerstack",
            "--data",
            "a.psv",
            "--data",
            "b.psv"
        ])
        .is_ok()
    );
    assert!(
        check(&[
            "nnue-train",
            "--data",
            "a.psv",
            "layerstack",
            "--data",
            "b.psv"
        ])
        .is_err()
    );
}

#[test]
fn mixing_cli_pairs_teacher_overrides_in_order() {
    let parse = |tail: &[&str]| {
        let mut args = vec![
            "nnue-train",
            "--data",
            "main.psv",
            "layerstack",
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.03",
            "--mix-data",
            "other.psv",
            "--mix-rate",
            "0.2",
        ];
        args.extend_from_slice(tail);
        Cli::try_parse_from(args)
    };
    let cli = parse(&[
        "--mix-score-clamp-abs",
        "100",
        "--mix-score-drop-abs",
        "1000",
        "--mix-score-drop-abs",
        "2000",
        "--mix-score-clamp-abs",
        "200",
        "--mix-keep-rate",
        "0",
        "--mix-keep-rate",
        "0.35",
    ])
    .unwrap();
    cli.validate_score_sources().unwrap();
    let sources = cli.mix_sources();
    assert_eq!(
        (sources[0].score_drop_abs, sources[0].score_clamp_abs),
        (Some(1000), Some(100))
    );
    assert_eq!(
        (sources[1].score_drop_abs, sources[1].score_clamp_abs),
        (Some(2000), Some(200))
    );
    assert_eq!(sources[0].keep_rate, Some(0.0));
    assert_eq!(sources[1].keep_rate, Some(0.35));
    let mixed = parse(&[
        "--mix-score-drop-abs",
        "inherit",
        "--mix-score-drop-abs",
        "2000",
        "--mix-score-clamp-abs",
        "100",
        "--mix-score-clamp-abs",
        "inherit",
        "--mix-keep-rate=inherit",
        "--mix-keep-rate",
        "1",
    ])
    .unwrap();
    mixed.validate_score_sources().unwrap();
    let sources = mixed.mix_sources();
    assert_eq!(
        (
            sources[0].score_drop_abs,
            sources[0].score_clamp_abs,
            sources[0].keep_rate
        ),
        (None, Some(100), None)
    );
    assert_eq!(
        (
            sources[1].score_drop_abs,
            sources[1].score_clamp_abs,
            sources[1].keep_rate
        ),
        (Some(2000), None, Some(1.0))
    );
    assert!(
        parse(&[])
            .unwrap()
            .mix_sources()
            .iter()
            .all(|source| source.keep_rate.is_none())
    );
}

#[test]
fn mixing_cli_rejects_flags_split_across_subcommand() {
    for (flag, values, other, other_value) in [
        (
            "--mix-data",
            ["tree.psv", "other.psv"],
            "--mix-rate",
            "0.03",
        ),
        ("--mix-rate", ["0.03", "0.2"], "--mix-data", "tree.psv"),
        (
            "--mix-dual-label-psv",
            ["all", "none"],
            "--mix-data",
            "tree.psv",
        ),
        (
            "--mix-score-drop-abs",
            ["1000", "inherit"],
            "--mix-data",
            "tree.psv",
        ),
        (
            "--mix-score-clamp-abs",
            ["inherit", "200"],
            "--mix-data",
            "tree.psv",
        ),
        (
            "--mix-keep-rate",
            ["0.5", "inherit"],
            "--mix-data",
            "tree.psv",
        ),
    ] {
        let argv: Vec<String> = [
            "nnue-train",
            "--data",
            "main.psv",
            other,
            other_value,
            flag,
            values[0],
            "layerstack",
            flag,
            values[1],
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let cli = Cli::try_parse_from(&argv).unwrap();
        assert!(cli.validate_data_args(&argv).is_err());
    }
}

#[test]
fn bucket_spec_eval_inherits_bin_metadata() {
    let path = std::env::temp_dir().join(format!("tatara-bucket-spec-{}.bin", std::process::id()));
    let mut weights = nnue_format::LayerStackWeights::zeroed(
        shogi_features::FeatureSet::HalfKp.spec(),
        4,
        4,
        4,
        64,
    );
    let spec = "handmajor4+ownking:2/3/7+oppking:2/3/7";
    weights.bucket_spec = Some(spec.parse().unwrap());
    weights
        .save_quantised(&mut std::fs::File::create(&path).unwrap(), None)
        .unwrap();
    let mut cli = Cli::try_parse_from([
        "nnue-train",
        "--eval-only",
        "--init-from",
        path.to_str().unwrap(),
        "layerstack",
    ])
    .unwrap();
    assert_eq!(
        cli.resolve_layerstack_head().unwrap(),
        Some(nnue_format::LayerStackHead::SplitSkip)
    );
    cli.resolve_bucket_metadata().unwrap();
    let ArchCommand::LayerStack(args) = &cli.arch else {
        panic!()
    };
    assert_eq!(args.num_buckets(), 64);
    assert_eq!(args.bucket_spec.unwrap().to_string(), spec);
    assert!(matches!(
        validate_bucket_mode(args).unwrap(),
        nnue_train::dataloader::BucketMode::Spec(_)
    ));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn lr_total_steps_preserves_saved_horizon() {
    use crate::training::{build_lr_scheduler, build_resumed_lr_scheduler};
    use nnue_train::schedule::LrScheduler;
    let parse = |args: &[&str]| {
        Cli::try_parse_from(
            ["nnue-train"]
                .into_iter()
                .chain(args.iter().copied())
                .chain(["layerstack"]),
        )
        .unwrap()
    };
    let cli = parse(&["--lr-schedule", "one-cycle", "--lr-total-steps", "20"]);
    let fresh = build_lr_scheduler(&cli, None).unwrap();
    let same = build_resumed_lr_scheduler(&cli, None, Some(20)).unwrap();
    assert!(build_resumed_lr_scheduler(&cli, None, Some(21)).is_err());
    let inherited = build_resumed_lr_scheduler(
        &parse(&["--lr-schedule", "one-cycle", "--superbatches", "999"]),
        None,
        Some(20),
    )
    .unwrap();
    for step in [0, 3, 4, 10, 19, 20, 30] {
        assert_eq!(fresh.lr_at_step(0, 1, step), same.lr_at_step(4, 9, step));
        assert_eq!(
            fresh.lr_at_step(0, 1, step),
            inherited.lr_at_step(4, 9, step)
        );
    }
    assert!(build_resumed_lr_scheduler(&parse(&[]), None, Some(20)).is_err());
    assert!(
        build_resumed_lr_scheduler(
            &parse(&[
                "--resume",
                "old.ckpt",
                "--lr-schedule",
                "one-cycle",
                "--lr-total-steps",
                "20"
            ]),
            Some(20),
            None
        )
        .is_err()
    );
}

#[test]
fn mixing_cli_pairs_dual_label_modes_in_order() {
    use nnue_train::dataloader::DualLabelMode;
    let ordered = simple_cli(&[
        "--data",
        "main.psv",
        "--mix-data",
        "first.psv",
        "--mix-data",
        "second.psv",
        "--mix-rate",
        "0.2",
        "--mix-rate",
        "0.3",
        "--mix-dual-label-psv",
        "gated",
        "--mix-dual-label-psv",
        "all",
    ]);
    ordered.validate_score_sources().unwrap();
    assert_eq!(
        ordered
            .mix_sources()
            .iter()
            .map(|s| s.dual_label_psv)
            .collect::<Vec<_>>(),
        [Some(DualLabelMode::Gated), Some(DualLabelMode::All)]
    );

    for (value, expected) in [
        ("all", Some(DualLabelMode::All)),
        ("gated", Some(DualLabelMode::Gated)),
        ("none", None),
        ("inherit", Some(DualLabelMode::Gated)),
    ] {
        let cli = simple_cli(&[
            "--data",
            "main.psv",
            "--mix-data",
            "extra.psv",
            "--mix-rate",
            "0.2",
            "--dual-label-psv",
            "gated",
            "--mix-dual-label-psv",
            value,
        ]);
        cli.validate_score_sources().unwrap();
        assert_eq!(cli.mix_sources()[0].dual_label_psv, expected);
    }
}

#[test]
fn wsd_resume_keeps_or_retargets_the_saved_horizon() {
    use crate::training::{build_lr_scheduler, build_resumed_lr_scheduler, validate_wsd_branch};
    use nnue_train::schedule::LrScheduler;
    let parse = |args: &[&str]| {
        Cli::try_parse_from(
            [
                "nnue-train",
                "--lr-schedule",
                "wsd",
                "--lr-warmup-pct",
                "0.05",
                "--lr-decay-pct",
                "0.45",
            ]
            .into_iter()
            .chain(args.iter().copied())
            .chain(["layerstack"]),
        )
        .unwrap()
    };
    let fresh = build_lr_scheduler(&parse(&["--lr-total-steps", "600"]), None).unwrap();
    let resumed_cli = parse(&["--resume", "trunk.ckpt", "--superbatches", "77"]);
    let resumed = build_resumed_lr_scheduler(&resumed_cli, None, Some(600)).unwrap();
    for step in 0..700 {
        assert_eq!(
            fresh.lr_at_step(0, 1, step).to_bits(),
            resumed.lr_at_step(3, 9, step).to_bits()
        );
    }
    validate_wsd_branch(&resumed_cli, &resumed, None, Some(600), 9, 100).unwrap();

    let branch_cli = parse(&["--resume", "trunk.ckpt", "--lr-total-steps", "200"]);
    let branch = build_resumed_lr_scheduler(&branch_cli, None, Some(600)).unwrap();
    assert_eq!(branch.total_steps(), Some(200));
    for step in 100..=110 {
        assert_eq!(
            fresh.lr_at_step(0, 1, step).to_bits(),
            branch.lr_at_step(0, 1, step).to_bits()
        );
    }
    assert!(branch.lr_at_step(0, 1, 150) < fresh.lr_at_step(0, 1, 150));
    for (position, ok) in [(29, false), (30, true), (110, true), (111, false)] {
        assert_eq!(
            validate_wsd_branch(&branch_cli, &branch, None, Some(600), 1, position).is_ok(),
            ok,
            "position {position}"
        );
    }
    let transfer_cli = parse(&[
        "--resume",
        "trunk.ckpt",
        "--transfer-radam-momentum",
        "--lr",
        "1e-3",
        "--data",
        "train.psv",
        "--lr-total-steps",
        "200",
    ]);
    assert!(validate_wsd_branch(&transfer_cli, &branch, None, Some(600), 1, 150).is_ok());
    let fresh_cli = parse(&["--lr-total-steps", "200"]);
    assert!(validate_wsd_branch(&fresh_cli, &branch, None, Some(600), 1, 150).is_ok());
    // A longer branch from a short trunk is rejected once the trunk has started decaying.
    let longer_cli = parse(&["--resume", "short.ckpt", "--lr-total-steps", "600"]);
    let longer = build_resumed_lr_scheduler(&longer_cli, None, Some(200)).unwrap();
    assert!(validate_wsd_branch(&longer_cli, &longer, None, Some(200), 1, 100).is_ok());
    assert!(validate_wsd_branch(&longer_cli, &longer, None, Some(200), 1, 111).is_err());

    let sb_cli = parse(&["--resume", "trunk.ckpt", "--lr-final-superbatch", "200"]);
    let sb_branch = build_resumed_lr_scheduler(&sb_cli, Some(600), None).unwrap();
    assert_eq!(sb_branch.horizon(), Some(200));
    assert!(validate_wsd_branch(&sb_cli, &sb_branch, Some(600), None, 111, 0).is_ok());
    assert!(validate_wsd_branch(&sb_cli, &sb_branch, Some(600), None, 112, 0).is_err());
    let sb_resume = parse(&["--resume", "trunk.ckpt", "--superbatches", "200"]);
    let kept = build_resumed_lr_scheduler(&sb_resume, Some(600), None).unwrap();
    assert_eq!(kept.horizon(), Some(600));

    let one_cycle = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--lr-total-steps",
        "200",
        "layerstack",
    ])
    .unwrap();
    assert!(build_resumed_lr_scheduler(&one_cycle, None, Some(600)).is_err());
}

#[test]
fn rescore_rejects_reduced_precision_and_qat() {
    let validate = |flags: &[&str]| {
        let base = [
            "nnue-train",
            "--rescore-input",
            "input.psv",
            "--rescore-output",
            "scores",
            "--rescore-score-scale",
            "1200",
            "layerstack",
            "--resume",
            "net.ckpt",
        ];
        let cli = Cli::try_parse_from(base.iter().chain(flags)).unwrap();
        let ArchCommand::LayerStack(args) = &cli.arch else {
            unreachable!();
        };
        crate::training::validate_rescore_cli(&cli, args)?;
        crate::training::validate_rescore_qat_mode(&cli, args.qat.unwrap_or_default())
    };
    validate(&[]).unwrap();
    for flags in [
        &["--tf32"][..],
        &["--ft-fp16"],
        &["--ft-fp16", "--ft-fp16-out"],
        &["--fp16-opt-state"],
        &["--all-optim"],
        &["--ft-weight-qat"],
        &["--qat", "dense"],
    ] {
        assert!(validate(flags).is_err(), "{flags:?}");
    }
}

#[cfg(feature = "native")]
#[test]
fn only_options_that_need_packed_rows_select_them() {
    let pieces = shogi_features::FeatureSet::HalfKaHmMerged.spec();
    let threat = pieces.with_threat_profile(shogi_features::ThreatProfile::CrossSide);
    let training: &[&str] = &["--data", "train.psv"];
    let sampling: &[&str] = &["--data", "train.psv", "--all-optim", "--ft-grad-keep=0.5"];
    let cases: &[(&[&str], &[&str], bool)] = &[
        (training, &[], false),
        (training, &["--ft-update-interval", "3"], true),
        (training, &["--ft-update-interval", "1,3@2"], true),
        (training, &["--ft-update-interval", "1"], false),
        (
            training,
            &["--ft-dense-rows", "1024", "--ft-lazy-moments"],
            false,
        ),
        (training, &["--ft-grad-gather-i8"], true),
        (training, &["--gpu-fast-paths"], false),
        (sampling, &["--gpu-fast-paths"], true),
        (sampling, &["--ft-dense-rows", "512"], false),
        (
            &["--eval-only", "--all-optim"],
            &["--gpu-fast-paths"],
            false,
        ),
        (&["--eval-only"], &["--ft-update-interval", "3"], false),
        (&["--eval-only"], &["--ft-grad-gather-i8"], false),
        (&["--data", "train.psv", "--ft-i8-clamp"], &[], true),
        (&["--eval-only", "--ft-i8-clamp"], &[], true),
    ];
    for &(global, layerstack, packed) in cases {
        let argv = [&["nnue-train"], global, &["layerstack"], layerstack].concat();
        let cli = Cli::try_parse_from(argv).expect("layerstack parse");
        let ArchCommand::LayerStack(args) = &cli.arch else {
            unreachable!("the layerstack subcommand was parsed");
        };
        for spec in [pieces, threat] {
            let needed = crate::training::needs_packed_rows(&cli, args, spec);
            assert_eq!(needed, packed, "{global:?} {layerstack:?}");
        }
    }
    // A checkpoint of such a run has to load for evaluation without any speed option.
    for mode in [&["--data", "train.psv"][..], &["--eval-only"]] {
        for factor in [
            "--threat-square-factorize",
            "--king-region-factorize",
            "--king-relative-factorize",
        ] {
            let argv = [&["nnue-train"], mode, &[factor, "layerstack"]].concat();
            let cli = Cli::try_parse_from(argv).expect("layerstack parse");
            let ArchCommand::LayerStack(args) = &cli.arch else {
                unreachable!("the layerstack subcommand was parsed");
            };
            assert!(crate::training::needs_packed_rows(&cli, args, threat));
            assert!(!crate::training::needs_packed_rows(&cli, args, pieces));
        }
    }
}

#[test]
fn gpu_fast_paths_is_off_by_default_and_selects_no_option_by_itself() {
    let parse = |argv: &[&str]| Cli::try_parse_from([&["nnue-train"], argv].concat());
    let speed = |argv: &[&str]| match parse(&[&["layerstack"], argv].concat()).unwrap().arch {
        ArchCommand::LayerStack(args) => args.speed,
        _ => unreachable!("the layerstack subcommand was parsed"),
    };
    let default = speed(&[]);
    assert!(!default.gpu_fast_paths && !default.any());
    assert_eq!(default.options(), Default::default());
    let bundle = speed(&["--gpu-fast-paths"]);
    assert!(bundle.any());
    assert_eq!(bundle.options(), default.options());
    let both = speed(&["--gpu-fast-paths", "--batch-dense-optimizer"]);
    assert!(both.options().batch_dense_optimizer);
    let no_dense_rows = speed(&["--gpu-fast-paths", "--ft-dense-rows", "0"]);
    assert_eq!(no_dense_rows.options(), default.options());
    #[cfg(feature = "native")]
    {
        use crate::fast_paths::FastPath;
        assert_eq!(no_dense_rows.turned_off(), [FastPath::FtDenseRows]);
        assert!(bundle.turned_off().is_empty());
    }
    assert!(parse(&["simple", "--gpu-fast-paths"]).is_err());
    assert!(parse(&["--all-optim", "layerstack", "--gpu-fast-paths"]).is_ok());
}

#[cfg(feature = "native")]
#[test]
fn forward_only_runs_note_that_gpu_fast_paths_has_no_effect() {
    for (argv, noted) in [
        (&["--eval-only", "layerstack", "--gpu-fast-paths"][..], true),
        (&["--eval-only", "layerstack"], false),
        (&["layerstack", "--gpu-fast-paths"], false),
        (
            &["--rescore-input", "x.psv", "layerstack", "--gpu-fast-paths"],
            true,
        ),
    ] {
        let cli = Cli::try_parse_from([&["nnue-train"], argv].concat()).unwrap();
        let ArchCommand::LayerStack(args) = &cli.arch else {
            unreachable!("the layerstack subcommand was parsed");
        };
        let note = crate::training::forward_only_speed_note(&cli, &args.speed);
        assert_eq!(note.is_some(), noted, "{argv:?}");
    }
}
