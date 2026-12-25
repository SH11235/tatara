//! CLI 構成テスト (clap、GPU 不要)。

use std::path::PathBuf;

use clap::Parser;

#[test]
fn fanin_per_feature_is_accepted_only_for_the_ft() {
    let parse = |args: &[&str]| {
        Cli::try_parse_from(std::iter::once("nnue-train").chain(args.iter().copied())).unwrap()
    };
    let simple = parse(&["simple", "--init-ft-bias", "const:0.1"]);
    assert!(simple.validate_init_specs().is_err());
    let cli = parse(&["layerstack", "--init-ft", "uniform:fanin-per-feature"]);
    assert_eq!(cli.validate_init_specs(), Ok(()));
    for flag in [
        "--init-ft-bias",
        "--init-l1",
        "--init-l1-shared",
        "--init-l2",
        "--init-l3",
    ] {
        let cli = parse(&["layerstack", flag, "uniform:fanin-per-feature"]);
        assert_eq!(
            cli.validate_init_specs().unwrap_err(),
            format!("{flag}: 'fanin-per-feature' applies only to --init-ft")
        );
        let cli = parse(&["layerstack", flag, "uniform:fanin"]);
        assert_eq!(cli.validate_init_specs(), Ok(()));
    }
}

#[test]
fn ft_qa_accepts_only_layerstack_scales() {
    use nnue_format::layerstack_weights::FtQa;

    let parse = |args: &[&str]| {
        Cli::try_parse_from(std::iter::once("nnue-train").chain(args.iter().copied()))
    };
    for (args, expected) in [
        (&["layerstack"][..], FtQa::Qa127),
        (&["layerstack", "--ft-qa", "127"], FtQa::Qa127),
        (&["layerstack", "--ft-qa", "255"], FtQa::Qa255),
        (&["--ft-qa", "127", "layerstack"], FtQa::Qa127),
        (&["--ft-qa", "255", "layerstack"], FtQa::Qa255),
    ] {
        let cli = parse(args).unwrap();
        assert_eq!(cli.validate_ft_qa(), Ok(()));
        assert_eq!(cli.ft_qa(), expected);
    }
    for arch in ["simple", "loader-digest"] {
        for scale in ["127", "255"] {
            for args in [[arch, "--ft-qa", scale], ["--ft-qa", scale, arch]] {
                let mut args = args.to_vec();
                if arch == "loader-digest" {
                    args.extend(["--batches", "1"]);
                }
                let cli = parse(&args).unwrap();
                assert_eq!(
                    cli.validate_ft_qa().unwrap_err(),
                    "--ft-qa requires the layerstack subcommand"
                );
            }
        }
    }
    for value in ["0", "126", "128", "254", "256", "0255"] {
        assert!(parse(&["layerstack", "--ft-qa", value]).is_err());
        assert!(parse(&["--ft-qa", value, "layerstack"]).is_err());
    }
}

#[test]
fn ft_weight_qat_parses_after_layerstack() {
    let cli = Cli::try_parse_from(["nnue-train", "layerstack", "--ft-weight-qat"]).unwrap();
    assert!(cli.ft_weight_qat);
}

#[test]
fn ft_weight_qat_start_sb_parses_a_positive_superbatch() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "layerstack",
        "--ft-weight-qat",
        "--ft-weight-qat-start-sb",
        "10",
    ])
    .unwrap();
    assert_eq!(cli.ft_weight_qat_start_sb, Some(10));
    assert!(
        Cli::try_parse_from([
            "nnue-train",
            "layerstack",
            "--ft-weight-qat",
            "--ft-weight-qat-start-sb",
            "0",
        ])
        .is_err()
    );
}

#[test]
fn skip_in_check_is_opt_in_and_global() {
    let cli = Cli::try_parse_from(["nnue-train", "layerstack"]).unwrap();
    assert!(!cli.sampling().skip_in_check);
    for args in [
        ["nnue-train", "--skip-in-check", "layerstack"],
        ["nnue-train", "layerstack", "--skip-in-check"],
    ] {
        assert!(Cli::try_parse_from(args).unwrap().sampling().skip_in_check);
    }
}

#[test]
fn skip_mask_is_opt_in_and_global() {
    let cli = Cli::try_parse_from(["nnue-train", "layerstack"]).unwrap();
    assert!(cli.skip_mask.is_none());
    for args in [
        ["nnue-train", "--skip-mask", "skip.bin", "layerstack"],
        ["nnue-train", "simple", "--skip-mask", "skip.bin"],
    ] {
        assert_eq!(
            Cli::try_parse_from(args).unwrap().skip_mask,
            Some(PathBuf::from("skip.bin"))
        );
    }
    assert!(Cli::try_parse_from(["nnue-train", "simple", "--skip-mask"]).is_err());
    let help = Cli::try_parse_from(["nnue-train", "simple", "--help"])
        .unwrap_err()
        .to_string();
    assert!(help.contains("--skip-mask <PATH>"));
    assert!(help.contains("skipped_by_mask before --skip-in-check"));
}

#[test]
fn new_layerstack_training_requires_an_explicit_head() {
    use nnue_format::LayerStackHead::{DenseConcat, SplitSkip};

    let argv = ["nnue-train", "--data", "input.psv", "layerstack"];
    let error = Cli::try_parse_from(argv)
        .unwrap()
        .resolve_layerstack_head()
        .unwrap_err();
    assert!(error.contains("--layerstack-head split-skip"));
    assert!(error.contains("--layerstack-head dense-concat"));
    for (value, head) in [("split-skip", SplitSkip), ("dense-concat", DenseConcat)] {
        let cli =
            Cli::try_parse_from(argv.into_iter().chain(["--layerstack-head", value])).unwrap();
        assert_eq!(cli.resolve_layerstack_head().unwrap(), Some(head));
    }
}

#[test]
fn precision_cli_scope_and_bounds() {
    let default = Cli::try_parse_from([
        "nnue-train",
        "layerstack",
        "--layerstack-head",
        "split-skip",
    ])
    .unwrap();
    assert!(default.precision_steps.is_empty());
    assert!(default.validate_score_sources().is_ok());
    for tail in [
        vec!["--precision-steps", "0"],
        vec!["--precision-steps", "1", "--precision-samples", "0"],
        vec!["--precision-steps", "1", "--precision-samples", "65537"],
        vec!["--precision-steps", "1", "--eval-only"],
        vec!["--precision-steps", "1", "--threat-norm-dump"],
    ] {
        let mut args = vec![
            "nnue-train",
            "--data",
            "input.psv",
            "layerstack",
            "--layerstack-head",
            "split-skip",
        ];
        args.extend(tail);
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(cli.validate_score_sources().is_err());
    }
    for args in [
        vec!["nnue-train", "--precision-steps", "1", "layerstack"],
        vec![
            "nnue-train",
            "--data",
            "input.psv",
            "--precision-steps",
            "1",
            "simple",
        ],
    ] {
        assert!(
            Cli::try_parse_from(args)
                .unwrap()
                .validate_score_sources()
                .is_err()
        );
    }
    for option in ["--precision-samples", "--precision-seed"] {
        assert!(Cli::try_parse_from(["nnue-train", option, "1", "layerstack"]).is_err());
    }
    for args in [
        vec![
            "nnue-train",
            "--data",
            "input.psv",
            "--precision-steps",
            "1,6",
            "layerstack",
        ],
        vec![
            "nnue-train",
            "--data",
            "input.psv",
            "layerstack",
            "--precision-steps",
            "1,6",
        ],
    ] {
        let cli = Cli::try_parse_from(args).unwrap();
        assert_eq!(cli.precision_steps, vec![1, 6]);
        assert_eq!(
            cli.validate_score_sources().is_ok(),
            cfg!(feature = "native")
        );
    }
}
#[test]
fn precision_steps_conflict_with_freeze_ft() {
    for args in [
        [
            "nnue-train",
            "layerstack",
            "--precision-steps",
            "1",
            "--freeze-ft",
        ],
        [
            "nnue-train",
            "--freeze-ft",
            "layerstack",
            "--precision-steps",
            "1",
        ],
        [
            "nnue-train",
            "--precision-steps",
            "1",
            "layerstack",
            "--freeze-ft",
        ],
    ] {
        let cli = Cli::try_parse_from(args).unwrap();
        let err = cli.validate_score_sources().unwrap_err();
        assert_eq!(err, "--freeze-ft cannot be combined with --precision-steps");
    }
}

use nnue_format::{ArchKind, SimpleActivation};

use crate::cli::*;
use crate::training::{
    per_group_optim_flags, reject_simple_unsupported_flags, require_simple_win_rate_model,
    simple_fv_scale_warning, validate_bucket_mode, validate_output_format,
};

use clap::CommandFactory;

/// `nnue-train <global flags...> simple` を parse して `Cli` を返す helper。
fn simple_cli(argv: &[&str]) -> Cli {
    let mut full = vec!["nnue-train"];
    full.extend_from_slice(argv);
    full.push("simple");
    Cli::try_parse_from(full).expect("simple cli should parse")
}

#[test]
fn control_file_defaults_and_override_parse() {
    assert_eq!(simple_cli(&[]).control_file, None);
    assert_eq!(
        simple_cli(&["--control-file", "live.json"]).control_file,
        Some(std::path::PathBuf::from("live.json"))
    );
}

#[test]
fn cli_definition_is_valid() {
    // clap derive の構成 (global 引数 + 必須サブコマンド) が破綻していないこと。
    Cli::command().debug_assert();
}

#[test]
fn teacher_shuffle_window_defaults_and_overrides_parse() {
    let defaults = simple_cli(&[]);
    assert_eq!(
        defaults.teacher_shuffle_buffer_mib,
        TeacherShuffleBufferMib::Explicit(0)
    );
    assert!(!defaults.no_teacher_shuffle);
    assert_eq!(defaults.teacher_shuffle_seed, 0);

    let auto = simple_cli(&["--teacher-shuffle-buffer-mib", "auto"]);
    assert_eq!(
        auto.teacher_shuffle_buffer_mib,
        TeacherShuffleBufferMib::Auto
    );

    let configured = simple_cli(&[
        "--teacher-shuffle-buffer-mib",
        "512",
        "--no-teacher-shuffle",
        "--teacher-shuffle-seed",
        "42",
    ]);
    assert_eq!(
        configured.teacher_shuffle_buffer_mib,
        TeacherShuffleBufferMib::Explicit(512)
    );
    assert!(configured.no_teacher_shuffle);
    assert_eq!(configured.teacher_shuffle_seed, 42);
}

#[test]
fn teacher_shuffle_auto_uses_one_sixteenth_capped() {
    const GIB: u64 = 1024 * 1024 * 1024;

    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(1), 0);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(GIB / 2), 32);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(2 * GIB), 128);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(4 * GIB), 256);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(8 * GIB), 512);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(16 * GIB), 1024);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(32 * GIB), 2048);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(64 * GIB), 4096);
    assert_eq!(auto_teacher_shuffle_buffer_mib_for_bytes(128 * GIB), 4096);
}

#[test]
fn cgroup_v2_self_dir_resolves_mountpoint_and_mount_root() {
    let mountinfo = "\
23 20 0:21 / /proc rw - proc proc rw\n\
36 20 0:30 / /run/cgroup2 rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        cgroup_v2_self_dir(mountinfo, "0::/tenant/job\n"),
        Some((
            PathBuf::from("/run/cgroup2"),
            PathBuf::from("/run/cgroup2/tenant/job")
        ))
    );

    let bind_rooted = "36 20 0:30 /tenant /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        cgroup_v2_self_dir(bind_rooted, "0::/tenant/job\n"),
        Some((
            PathBuf::from("/sys/fs/cgroup"),
            PathBuf::from("/sys/fs/cgroup/job")
        ))
    );

    // 自 cgroup を包含しない mount (/other, component 境界違いの /ten) は skip し、
    // 包含する mount のうち root が最浅のものを選ぶ。
    let multi = "\
35 20 0:30 /other /run/other rw - cgroup2 cgroup2 rw\n\
36 20 0:30 /ten /run/ten rw - cgroup2 cgroup2 rw\n\
37 20 0:30 /tenant /run/scoped rw - cgroup2 cgroup2 rw\n\
38 20 0:30 / /run/full rw - cgroup2 cgroup2 rw\n";
    assert_eq!(
        cgroup_v2_self_dir(multi, "0::/tenant/job\n"),
        Some((
            PathBuf::from("/run/full"),
            PathBuf::from("/run/full/tenant/job")
        ))
    );
    let non_containing = "35 20 0:30 /other /run/other rw - cgroup2 cgroup2 rw\n";
    assert_eq!(cgroup_v2_self_dir(non_containing, "0::/tenant/job\n"), None);

    assert_eq!(cgroup_v2_self_dir(mountinfo, "4:memory:/foo\n"), None);
    assert_eq!(
        cgroup_v2_self_dir("23 20 0:21 / /proc rw - proc proc rw\n", "0::/a\n"),
        None
    );
}

#[test]
fn cgroup_v2_nested_memory_max_takes_tightest_ancestor() {
    let root = std::env::temp_dir().join(format!("cgroup-v2-test-{}", std::process::id()));
    let nested = root.join("user.slice/app.scope");
    std::fs::create_dir_all(&nested).unwrap();
    let write = |dir: &std::path::Path, value: &str| {
        std::fs::write(dir.join("memory.max"), value).unwrap();
    };

    write(&root, "max\n");
    write(&nested, "max\n");
    assert_eq!(cgroup_v2_nested_memory_max(&root, &nested), None);
    write(&root.join("user.slice"), "1073741824\n");
    assert_eq!(
        cgroup_v2_nested_memory_max(&root, &nested),
        Some(1_073_741_824)
    );
    write(&nested, "536870912\n");
    assert_eq!(
        cgroup_v2_nested_memory_max(&root, &nested),
        Some(536_870_912)
    );

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn score_override_flags_require_training_data_and_sidecar() {
    let parsed = Cli::try_parse_from([
        "nnue-train",
        "--data",
        "base.psv",
        "--score-override",
        "scores.bin",
        "--score-override-mask",
        "preserve.mask",
        "simple",
    ])
    .unwrap();
    assert_eq!(parsed.score_override, Some(PathBuf::from("scores.bin")));
    assert_eq!(
        parsed.score_override_mask,
        Some(PathBuf::from("preserve.mask"))
    );
    let Some(nnue_train::dataloader::ScoreSource::Sidecar { scores, mask }) = parsed.score_source()
    else {
        panic!("expected sidecar score source");
    };
    assert_eq!(scores, std::path::Path::new("scores.bin"));
    assert_eq!(mask, Some(std::path::Path::new("preserve.mask")));
    assert!(
        Cli::try_parse_from(["nnue-train", "--score-override", "scores.bin", "simple"]).is_err()
    );
    assert!(
        Cli::try_parse_from([
            "nnue-train",
            "--data",
            "base.psv",
            "--score-override-mask",
            "preserve.mask",
            "simple"
        ])
        .is_err()
    );
}

#[test]
fn dual_label_psv_requires_data_and_conflicts_with_sidecars() {
    let parsed = Cli::try_parse_from([
        "nnue-train",
        "--data",
        "dual.psv",
        "--dual-label-psv",
        "gated",
        "simple",
    ])
    .unwrap();
    assert_eq!(parsed.dual_label_psv, Some(DualLabelPsvArg::Gated));
    assert_eq!(
        parsed.score_source(),
        Some(nnue_train::dataloader::ScoreSource::DualLabel(
            nnue_train::dataloader::DualLabelMode::Gated
        ))
    );

    assert!(Cli::try_parse_from(["nnue-train", "--dual-label-psv", "all", "simple"]).is_err());
    for sidecar_args in [
        vec!["--score-override", "scores.bin"],
        vec![
            "--score-override",
            "scores.bin",
            "--score-override-mask",
            "entered.bits",
        ],
    ] {
        let mut args = vec![
            "nnue-train",
            "--data",
            "dual.psv",
            "--dual-label-psv",
            "gated",
        ];
        args.extend(sidecar_args);
        args.push("simple");
        assert!(Cli::try_parse_from(args).is_err());
    }
}

#[test]
fn hcpe_data_accepts_a_score_sidecar_but_not_dual_label() {
    let parse = |extra: &[&str]| {
        let mut argv = vec!["nnue-train", "--data", "teacher.HCPE"];
        argv.extend_from_slice(extra);
        argv.push("simple");
        Cli::try_parse_from(argv).unwrap()
    };
    assert!(parse(&[]).validate_score_sources().is_ok());
    assert!(
        parse(&["--score-override", "scores.bin"])
            .validate_score_sources()
            .is_ok()
    );
    let error = parse(&["--dual-label-psv", "all"])
        .validate_score_sources()
        .unwrap_err();
    assert!(error.contains("--dual-label-psv requires PSV"), "{error}");
}

#[test]
fn loader_digest_uses_global_loader_arguments() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "loader-digest",
        "--data",
        "teacher.psv",
        "--batch-size",
        "32",
        "--batches",
        "3",
        "--dual-label-psv",
        "all",
    ])
    .unwrap();
    assert_eq!(cli.batch_size, 32);
    assert_eq!(cli.dual_label_psv, Some(DualLabelPsvArg::All));
    let ArchCommand::LoaderDigest(args) = cli.arch else {
        panic!("expected loader-digest");
    };
    assert_eq!(args.batches, 3);
}

#[test]
fn loader_digest_rejects_heldout_sources() {
    for (flag, value) in [
        ("--test-tail-positions", "16"),
        ("--test-data", "heldout.psv"),
    ] {
        let cli = Cli::try_parse_from([
            "nnue-train",
            "loader-digest",
            "--data",
            "teacher.psv",
            flag,
            value,
            "--batches",
            "1",
        ])
        .unwrap();
        let ArchCommand::LoaderDigest(args) = &cli.arch else {
            panic!("expected loader-digest");
        };
        let err = crate::loader_digest::run(&cli, args)
            .expect_err("loader-digest must reject held-out source flags");
        assert!(err.to_string().contains(flag), "got: {err}");
    }
}

#[cfg(not(feature = "gpu"))]
#[test]
fn gpu_free_dispatch_runs_loader_digest() {
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let cli = Cli::try_parse_from([
        "nnue-train".into(),
        "loader-digest".into(),
        "--data".into(),
        data.into_os_string(),
        "--batch-size".into(),
        "8".into(),
        "--batches".into(),
        "1".into(),
    ])
    .expect("loader-digest CLI should parse without GPU features");
    crate::dispatch(&cli, None).expect("loader-digest should run without GPU features");
}

#[cfg(not(feature = "gpu"))]
#[test]
fn gpu_free_dispatch_rejects_training_commands() {
    const EXPECTED: &str = "nnue-train training commands require the default `gpu` feature";

    for args in [
        ["bench-pos"].as_slice(),
        &["layerstack", "--layerstack-head", "split-skip"],
    ] {
        let cli = Cli::try_parse_from(std::iter::once("nnue-train").chain(args.iter().copied()))
            .expect("training command CLI should parse without GPU features");
        let err = crate::dispatch(&cli, cli.resolve_layerstack_head().unwrap())
            .expect_err("training command must be rejected without GPU features");
        assert!(err.to_string().contains(EXPECTED), "{args:?}: got: {err}");
    }
}

/// `--ft-factorize` / `--no-ft-factorize` は global flag。任意 subcommand の後ろに
/// 付けても global 引数として parse される (層は `simple` でも `layerstack` でも同じ)。
fn cli_with_factorize(argv: &[&str]) -> Cli {
    let mut full = vec!["nnue-train", "simple"];
    full.extend_from_slice(argv);
    Cli::try_parse_from(full).expect("cli should parse")
}

/// simple が reject すべき layerstack 専用 per-group optimizer フラグの期待セット。
/// production テーブル ([`per_group_optim_flags`]) から独立に固定し、テーブル側の
/// 追加・脱落を検出する。
const SIMPLE_REJECTED_PER_GROUP: [&str; 7] = [
    "--l1-shared-weight-decay",
    "--ft-weight-decay",
    "--dense-weight-decay",
    "--bias-weight-decay",
    "--ft-lr-mult",
    "--dense-lr-mult",
    "--bias-lr-mult",
];

#[test]
fn simple_rejects_layerstack_only_global_flags() {
    // eval / threat 系は layerstack の eval・threat 経路専用 → simple では reject。
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--eval-only"])).is_err());
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--rescore-input", "x.psv"])).is_err());
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--threat-ablate", "all"])).is_err());
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--threat-norm-dump"])).is_err());
    // per-group optimizer override をすべて reject (独立の期待リストで固定)。
    for name in SIMPLE_REJECTED_PER_GROUP {
        assert!(
            reject_simple_unsupported_flags(&simple_cli(&[name, "0.1"])).is_err(),
            "{name} must be rejected on the simple subcommand"
        );
    }
    // production テーブルが期待リストと完全一致することも固定する (テーブルからの
    // 脱落・順序変更・追加を検出)。
    let table: Vec<&str> = per_group_optim_flags(&simple_cli(&[]))
        .iter()
        .map(|(name, _)| *name)
        .collect();
    assert_eq!(
        table, SIMPLE_REJECTED_PER_GROUP,
        "per_group_optim_flags table drifted from the rejected set"
    );
}

#[test]
fn simple_rejects_ft_row_learning_rate_multipliers() {
    for name in ["--ft-piece-lr-mult", "--threat-lr-mult"] {
        let error = reject_simple_unsupported_flags(&simple_cli(&[name, "1"]))
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!(
            "{name} is only supported with the layerstack subcommand"
        )));
    }
}

#[test]
fn simple_accepts_consumed_global_flags() {
    // 既定 simple run は reject されない。
    assert!(reject_simple_unsupported_flags(&simple_cli(&[])).is_ok());
    // --norm-loss / precision 系は simple が消費するので reject されない。
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--norm-loss"])).is_ok());
    assert!(
        reject_simple_unsupported_flags(&simple_cli(&[
            "--norm-loss",
            "--norm-loss-factor",
            "1e-4"
        ]))
        .is_ok()
    );
    assert!(reject_simple_unsupported_flags(&simple_cli(&["--ft-fp16", "--all-optim"])).is_ok());
}

#[test]
fn simple_accepts_l1_learning_rate_multiplier() {
    let shared = simple_cli(&["--l1-shared-weight-decay", "0.1"]);
    assert!(
        reject_simple_unsupported_flags(&shared)
            .unwrap_err()
            .to_string()
            .contains("--l1-shared-weight-decay")
    );
    let cli = simple_cli(&["--l1-lr-mult", "0.25"]);
    assert_eq!(cli.l1_lr_mult, Some(0.25));
    assert!(reject_simple_unsupported_flags(&cli).is_ok());
}

#[test]
fn simple_rejects_loss_wdl_requires_win_rate_model() {
    // --win-rate-model 無し = loss_wdl 経路。dense int8 clamp と非整合なので reject。
    let err = require_simple_win_rate_model(&simple_cli(&[]))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains(
            "when --fv-scale is omitted, --scale must equal --wrm-nnue2score even with \
             --init-from or --resume"
        ),
        "{err}"
    );
    assert!(
        err.contains("--init-from and v9+ resume checkpoints retain their loaded values"),
        "{err}"
    );
    assert!(
        err.contains("Setting --fv-scale explicitly waives the equality requirement"),
        "{err}"
    );
    // WRM の出力 scale と export の scale が不一致なら reject。
    let err = require_simple_win_rate_model(&simple_cli(&["--win-rate-model"]))
        .unwrap_err()
        .to_string();
    assert!(err.contains("--scale (290) must equal --wrm-nnue2score (600)"));
    assert!(err.contains("when --fv-scale is omitted"), "{err}");
    assert!(
        err.contains("set --fv-scale explicitly to waive this equality requirement"),
        "{err}"
    );
    // 一致する WRM は accept (identity 退化の設定でも受理される)。
    assert!(
        require_simple_win_rate_model(&simple_cli(&["--win-rate-model", "--scale", "600"])).is_ok()
    );
    assert!(
        require_simple_win_rate_model(&simple_cli(&[
            "--win-rate-model",
            "--scale",
            "600",
            "--wrm-in-offset",
            "0",
            "--wrm-target-offset",
            "0",
            "--wrm-in-scaling",
            "600",
            "--wrm-target-scaling",
            "600",
            "--wrm-nnue2score",
            "600",
        ]))
        .is_ok()
    );

    // 明示 fv_scale が export scale を決める場合、未使用の --scale は WRM と不一致でもよい。
    let with_override = Cli::try_parse_from([
        "nnue-train",
        "simple",
        "--win-rate-model",
        "--scale",
        "290",
        "--fv-scale",
        "14",
    ])
    .expect("simple cli with fv_scale should parse");
    assert!(require_simple_win_rate_model(&with_override).is_ok());

    // --init-from は fv_scale を引き継ぐが、override 無しの等値要件は維持する。
    assert!(
        require_simple_win_rate_model(&simple_cli(&[
            "--win-rate-model",
            "--init-from",
            "input.bin",
        ]))
        .is_err()
    );
}

#[test]
fn simple_fv_scale_override_still_requires_positive_finite_scale() {
    for invalid in ["0", "-1", "NaN", "inf"] {
        let scale_arg = format!("--scale={invalid}");
        let cli = Cli::try_parse_from([
            "nnue-train",
            "simple",
            "--win-rate-model",
            &scale_arg,
            "--fv-scale",
            "14",
        ])
        .expect("simple cli with fv_scale should parse");
        let err = require_simple_win_rate_model(&cli)
            .expect_err("invalid --scale must be rejected even with --fv-scale")
            .to_string();
        assert!(err.contains("--scale must be finite and > 0"), "{err}");
    }
}

#[test]
fn simple_fv_scale_warning_accepts_equal_offset_magnitudes() {
    let mut parameters = simple_cli(&[
        "--win-rate-model",
        "--scale",
        "600",
        "--wrm-in-scaling",
        "600",
        "--wrm-target-scaling",
        "600",
    ]);
    assert_eq!(parameters.wrm_in_offset, 270.0);
    assert_eq!(parameters.wrm_target_offset, 270.0);
    assert_eq!(simple_fv_scale_warning(&parameters, true), None);

    parameters.wrm_target_offset = -270.0;
    assert_eq!(simple_fv_scale_warning(&parameters, true), None);
}

#[test]
fn simple_fv_scale_warning_rejects_scaling_or_offset_magnitude_mismatch() {
    let mut parameters = simple_cli(&[
        "--win-rate-model",
        "--scale",
        "600",
        "--wrm-in-scaling",
        "600",
        "--wrm-target-scaling",
        "600",
    ]);

    parameters.wrm_in_scaling = 500.0;
    assert!(simple_fv_scale_warning(&parameters, true).is_some());
    parameters.wrm_in_scaling = 600.0;

    parameters.wrm_target_offset = 269.0;
    assert!(simple_fv_scale_warning(&parameters, true).is_some());
}

#[test]
fn simple_fv_scale_warning_rejects_nonzero_wdl_lambda() {
    let exact_wrm = [
        "--win-rate-model",
        "--scale",
        "600",
        "--wrm-in-scaling",
        "600",
        "--wrm-target-scaling",
        "600",
    ];

    let mut constant_wdl = exact_wrm.to_vec();
    constant_wdl.extend(["--wdl", "0.3333333"]);
    assert!(simple_fv_scale_warning(&simple_cli(&constant_wdl), true).is_some());

    let mut nonzero_taper = exact_wrm.to_vec();
    nonzero_taper.extend(["--start-wdl", "0.0", "--end-wdl", "0.5"]);
    assert!(simple_fv_scale_warning(&simple_cli(&nonzero_taper), true).is_some());

    let mut taper_to_zero = exact_wrm.to_vec();
    taper_to_zero.extend(["--start-wdl", "0.5", "--end-wdl", "0.0"]);
    assert!(simple_fv_scale_warning(&simple_cli(&taper_to_zero), true).is_some());

    let mut zero_taper = exact_wrm.to_vec();
    zero_taper.extend(["--start-wdl", "0.0", "--end-wdl", "0.0"]);
    assert_eq!(
        simple_fv_scale_warning(&simple_cli(&zero_taper), true),
        None
    );
}

#[test]
fn simple_fv_scale_warning_only_emits_for_derived_effective_value() {
    let approximate = ["--win-rate-model", "--scale", "600"];
    let warning = simple_fv_scale_warning(&simple_cli(&approximate), true).expect("warning");
    assert!(warning.contains("label-scale approximation"));
    assert!(warning.contains("--fv-scale"));

    let with_init = simple_cli(&[
        "--win-rate-model",
        "--scale",
        "600",
        "--init-from",
        "input.bin",
    ]);
    assert_eq!(simple_fv_scale_warning(&with_init, false), None);

    let with_resume = simple_cli(&[
        "--win-rate-model",
        "--scale",
        "600",
        "--resume",
        "state.ckpt",
    ]);
    assert!(simple_fv_scale_warning(&with_resume, true).is_some());
    assert_eq!(simple_fv_scale_warning(&with_resume, false), None);

    let all_mismatched = simple_cli(&[
        "--win-rate-model",
        "--scale",
        "600",
        "--wrm-in-scaling",
        "500",
        "--wrm-target-scaling",
        "600",
        "--wrm-in-offset",
        "1",
        "--wrm-target-offset",
        "2",
        "--wdl",
        "0.3333333",
    ]);
    assert_eq!(simple_fv_scale_warning(&all_mismatched, false), None);
}

#[test]
fn simple_fv_scale_help_describes_init_and_resume_behavior() {
    let help = Cli::command()
        .find_subcommand_mut("simple")
        .expect("simple subcommand")
        .render_long_help()
        .to_string();
    assert!(help.contains("--init-from"), "{help}");
    assert!(
        help.contains("v9+ raw checkpoints retain their saved value"),
        "{help}"
    );
    assert!(help.contains("v8 or earlier checkpoint"), "{help}");

    let root_help = Cli::command().render_long_help().to_string();
    assert!(
        root_help.contains(
            "derive the exported `fv_scale` when `simple --fv-scale` is omitted and neither"
        ),
        "{root_help}"
    );
    assert!(
        root_help.contains("must equal `--wrm-nnue2score` whether or not weights are loaded"),
        "{root_help}"
    );
}

#[test]
fn rescore_input_resolution_validates_canonical_paths() {
    struct FixtureDir(PathBuf);
    impl Drop for FixtureDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "tatara-rescore-input-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&path).unwrap();
    let dir = FixtureDir(path);
    let hcpe = dir.0.join("teacher.HCPE");
    let psv = dir.0.join("teacher.psv");
    // The HCPE record size permits an input whose length is also divisible by 40.
    std::fs::write(&hcpe, vec![0_u8; 20 * 38]).unwrap();
    std::fs::write(&psv, vec![0_u8; 40]).unwrap();
    let error = crate::training::canonicalize_rescore_input(&hcpe)
        .expect_err("canonical HCPE must be rejected before sidecar completion handling");
    assert!(error.to_string().contains("requires PSV, not HCPE"));
    assert!(
        error
            .to_string()
            .contains(hcpe.canonicalize().unwrap().to_str().unwrap())
    );
    assert_eq!(
        crate::training::canonicalize_rescore_input(&psv).unwrap(),
        psv.canonicalize().unwrap()
    );
    let missing = dir.0.join("missing.psv");
    let error = crate::training::canonicalize_rescore_input(&missing).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("failed to canonicalize --rescore-input")
    );

    #[cfg(unix)]
    {
        let hcpe_alias = dir.0.join("pool.psv");
        let psv_alias = dir.0.join("valid-pool.psv");
        std::os::unix::fs::symlink(&hcpe, &hcpe_alias).unwrap();
        std::os::unix::fs::symlink(&psv, &psv_alias).unwrap();
        let error = crate::training::canonicalize_rescore_input(&hcpe_alias).unwrap_err();
        assert!(error.to_string().contains("requires PSV, not HCPE"));
        assert!(
            error
                .to_string()
                .contains(hcpe.canonicalize().unwrap().to_str().unwrap())
        );
        assert_eq!(
            crate::training::canonicalize_rescore_input(&psv_alias).unwrap(),
            psv.canonicalize().unwrap()
        );
    }
}

/// `validate_rescore_cli` の reject 行列を GPU 非依存で固定する (直接呼び出し)。
/// non-GPU ビルド (GitHub CI の `--no-default-features`) でも検証ロジック自体は
/// compile されるため、ここで消費とカバレッジを兼ねる。run 経路 (GPU context
/// 越し) の配線は下の `rescore_cli_validation_rejects_bad_combinations` が担う。
#[test]
fn validate_rescore_cli_covers_the_reject_matrix() {
    let parse_and_check = |argv: &[&str]| -> Result<(), String> {
        let mut full = vec!["nnue-train"];
        full.extend_from_slice(argv);
        let cli = Cli::try_parse_from(full).expect("cli should parse");
        let ArchCommand::LayerStack(ref layerstack) = cli.arch else {
            unreachable!("layerstack subcommand was requested");
        };
        crate::training::validate_rescore_cli(&cli, layerstack).map_err(|e| e.to_string())
    };
    let reject = |argv: &[&str], needle: &str| {
        let err = parse_and_check(argv).expect_err("combination must be rejected");
        assert!(err.contains(needle), "expected '{needle}' in: {err}");
    };

    // 完全指定は通る。
    parse_and_check(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "--rescore-score-scale",
        "1200",
        "--batch-size",
        "16",
        "layerstack",
        "--init-from",
        "net.bin",
    ])
    .expect("a fully specified rescore invocation must validate");

    for input in ["teacher.hcpe", "teacher.HCPE"] {
        reject(
            &[
                "--rescore-input",
                input,
                "--rescore-output",
                "out",
                "--rescore-score-scale",
                "1200",
                "--batch-size",
                "16",
                "layerstack",
                "--init-from",
                "net.bin",
            ],
            "requires PSV, not HCPE",
        );
    }

    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--eval-only",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "mutually exclusive",
    );
    reject(&["--rescore-input", "x.psv", "layerstack"], "--init-from");
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "--rescore-output",
    );
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "o",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "--rescore-score-scale",
    );
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "o",
            "--rescore-score-scale",
            "1200",
            "--data",
            "d.psv",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "cannot be combined",
    );
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "o",
            "--rescore-score-scale",
            "1200",
            "--score-drop-abs",
            "3000",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "--score-drop-abs",
    );
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "o",
            "--rescore-score-scale",
            "1200",
            "--threat-ablate",
            "all",
            "layerstack",
            "--init-from",
            "n.bin",
        ],
        "--threat-ablate",
    );
    reject(
        &[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "o",
            "--rescore-score-scale",
            "1200",
            "layerstack",
            "--init-from",
            "n.bin",
            "--tf32",
        ],
        "FP32",
    );
    for bad_batch in ["0", "8"] {
        reject(
            &[
                "--rescore-input",
                "x.psv",
                "--rescore-output",
                "o",
                "--rescore-score-scale",
                "1200",
                "--batch-size",
                bad_batch,
                "layerstack",
                "--init-from",
                "n.bin",
            ],
            "--batch-size >= 16",
        );
    }
    reject(
        &["--rescore-score-scale", "1200", "layerstack"],
        "only used with --rescore-input",
    );
}

#[test]
fn rescore_qat_forward_cli_validation() {
    use crate::qat::QatMode;
    use crate::training::{
        validate_ft_weight_qat_start, validate_rescore_cli, validate_rescore_qat_forward,
        validate_rescore_qat_mode,
    };

    let parse = |extra: &[&str]| {
        Cli::try_parse_from(
            [
                "nnue-train",
                "--rescore-input",
                "input.psv",
                "--rescore-output",
                "scores",
                "--rescore-score-scale",
                "1200",
                "layerstack",
            ]
            .into_iter()
            .chain(extra.iter().copied()),
        )
        .unwrap()
    };
    let validate = |cli: &Cli| {
        validate_rescore_qat_forward(cli)?;
        let ArchCommand::LayerStack(args) = &cli.arch else {
            unreachable!();
        };
        validate_ft_weight_qat_start(cli)?;
        validate_rescore_cli(cli, args).map_err(|e| e.to_string())?;
        validate_rescore_qat_mode(cli, args.qat.unwrap_or_default()).map_err(|e| e.to_string())
    };

    for qa in ["127", "255"] {
        let cli = parse(&[
            "--resume",
            "net.ckpt",
            "--rescore-qat-forward",
            "--qat",
            "dense",
            "--ft-weight-qat",
            "--ft-weight-qat-start-sb",
            "20",
            "--superbatches",
            "10",
            "--ft-qa",
            qa,
        ]);
        validate(&cli).unwrap();
    }
    let missing_input =
        Cli::try_parse_from(["nnue-train", "layerstack", "--rescore-qat-forward"]).unwrap();
    assert_eq!(
        validate(&missing_input).unwrap_err(),
        "--rescore-qat-forward is only used with --rescore-input"
    );
    assert_eq!(
        validate(&parse(&["--rescore-qat-forward", "--init-from", "net.bin"])).unwrap_err(),
        "--rescore-qat-forward requires --resume with a raw checkpoint (.ckpt)"
    );
    for flag in [
        "--tf32",
        "--ft-fp16",
        "--ft-fp16-out",
        "--fp16-opt-state",
        "--all-optim",
    ] {
        let cli = parse(&["--resume", "net.ckpt", "--rescore-qat-forward", flag]);
        assert!(
            validate(&cli)
                .unwrap_err()
                .starts_with("--rescore-qat-forward cannot be combined")
        );
    }
    let strict = parse(&["--resume", "net.ckpt", "--qat", "dense"]);
    assert_eq!(
        validate(&strict).unwrap_err(),
        "--rescore-input does not support dense QAT; use --qat off"
    );
    assert!(validate_rescore_qat_mode(&strict, QatMode::Off).is_ok());
    let strict = parse(&["--resume", "net.ckpt", "--ft-weight-qat"]);
    assert_eq!(
        validate(&strict).unwrap_err(),
        concat!(
            "--rescore-input cannot be combined with --tf32 / --ft-fp16 / --ft-fp16-out / ",
            "--fp16-opt-state / --all-optim / --ft-weight-qat; rescore labels are produced with the strict ",
            "FP32 forward path"
        )
    );
}

#[test]
fn rescore_qat_forward_conflicts_with_radam_momentum_transfer() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--resume",
        "net.ckpt",
        "--lr",
        "0.001",
        "--data",
        "input.psv",
        "--transfer-radam-momentum",
        "layerstack",
        "--rescore-input",
        "input.psv",
        "--rescore-output",
        "scores",
        "--rescore-score-scale",
        "1200",
        "--rescore-qat-forward",
    ])
    .unwrap();
    assert_eq!(
        crate::training::validate_rescore_qat_forward(&cli).unwrap_err(),
        "--rescore-qat-forward cannot be combined with --transfer-radam-momentum"
    );
}

/// `--rescore-input` の flag 整合検証は GPU context を作る前に走る。誤指定が
/// clean な `Err` で返り、必須 flag の欠落・併用不可の組合せが素通りしないことを
/// 実経路 (`run_training`) で固定する。
#[cfg(feature = "gpu")]
#[test]
fn rescore_cli_validation_rejects_bad_combinations() {
    let run = |argv: &[&str]| {
        let mut full = vec!["nnue-train"];
        full.extend_from_slice(argv);
        let cli = Cli::try_parse_from(full).expect("cli should parse");
        crate::training::run_training(&cli, Some(nnue_format::LayerStackHead::SplitSkip))
            .expect_err("invalid rescore flags must return a clean Err")
            .to_string()
    };

    let err = run(&["--rescore-input", "x.psv", "layerstack"]);
    assert!(err.contains("--init-from"), "{err}");

    let err = run(&[
        "--rescore-input",
        "x.psv",
        "layerstack",
        "--init-from",
        "net.bin",
    ]);
    assert!(err.contains("--rescore-output"), "{err}");

    let err = run(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "layerstack",
        "--init-from",
        "net.bin",
    ]);
    assert!(err.contains("--rescore-score-scale"), "{err}");

    let err = run(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "--rescore-score-scale",
        "1200",
        "--data",
        "d.psv",
        "layerstack",
        "--init-from",
        "net.bin",
    ]);
    assert!(err.contains("cannot be combined"), "{err}");

    let err = run(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "--rescore-score-scale",
        "1200",
        "layerstack",
        "--init-from",
        "net.bin",
        "--tf32",
    ]);
    assert!(err.contains("FP32"), "{err}");

    let err = run(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "--rescore-score-scale",
        "1200",
        "--eval-only",
        "layerstack",
        "--init-from",
        "net.bin",
    ]);
    assert!(err.contains("mutually exclusive"), "{err}");

    // progresskpabs は係数必須 (学習側の「全 bucket 4」縮退を rescore に持ち込まない)。
    let err = run(&[
        "--rescore-input",
        "x.psv",
        "--rescore-output",
        "out",
        "--rescore-score-scale",
        "1200",
        "layerstack",
        "--init-from",
        "net.bin",
    ]);
    assert!(err.contains("--progress-coeff"), "{err}");

    // rescore 専用 flag の単独指定 (rescore-input 無し) も明示 reject。
    let err = run(&["--rescore-score-scale", "1200", "layerstack"]);
    assert!(err.contains("only used with --rescore-input"), "{err}");

    // batch サイズの下限 (loader の 16 行 padding 前提)。0 は %16 検査を素通り
    // するため専用の floor が要る。
    for bad_batch in ["0", "8"] {
        let err = run(&[
            "--rescore-input",
            "x.psv",
            "--rescore-output",
            "out",
            "--rescore-score-scale",
            "1200",
            "--batch-size",
            bad_batch,
            "layerstack",
            "--init-from",
            "net.bin",
        ]);
        assert!(
            err.contains("--batch-size >= 16"),
            "batch {bad_batch}: {err}"
        );
    }
}

/// `--rescore-score-clip` は 1 以上のみ受理 (0 / 負は全ラベルが定数化する)。
#[test]
fn rescore_score_clip_rejects_non_positive_values() {
    for bad in ["0", "-1"] {
        assert!(
            Cli::try_parse_from(["nnue-train", "--rescore-score-clip", bad, "layerstack"]).is_err(),
            "--rescore-score-clip {bad} must be a parse error"
        );
    }
    assert!(Cli::try_parse_from(["nnue-train", "--rescore-score-clip", "1", "layerstack"]).is_ok());
}

#[test]
fn forward_only_covers_eval_only_and_rescore() {
    use crate::training::is_forward_only;
    let plain = Cli::try_parse_from(["nnue-train", "layerstack"]).unwrap();
    assert!(!is_forward_only(&plain));
    let eval = Cli::try_parse_from(["nnue-train", "--eval-only", "layerstack"]).unwrap();
    assert!(is_forward_only(&eval));
    let rescore =
        Cli::try_parse_from(["nnue-train", "--rescore-input", "x.psv", "layerstack"]).unwrap();
    assert!(is_forward_only(&rescore));
}

#[test]
fn ft_update_interval_accepts_divisors_of_the_lookahead_period() {
    let interval = |args: &[&str]| {
        let cli = Cli::try_parse_from([&["nnue-train", "layerstack"], args].concat()).ok()?;
        let ArchCommand::LayerStack(layerstack) = cli.arch else {
            unreachable!()
        };
        Some(layerstack.speed.ft_update_interval)
    };
    assert_eq!(interval(&[]), Some(1));
    for value in ["0", "1", "2", "3", "4", "5", "6", "12"] {
        let accepted = ["1", "2", "3", "6"].contains(&value);
        let expected = accepted.then(|| value.parse().unwrap());
        assert_eq!(interval(&["--ft-update-interval", value]), expected);
    }
}

#[cfg(feature = "native")]
#[test]
fn forward_only_runs_report_ignored_speed_options() {
    let noted = |global: &[&str], speed: &[&str]| {
        let args = [&["nnue-train"], global, &["layerstack"], speed].concat();
        let cli = Cli::try_parse_from(args).unwrap();
        let ArchCommand::LayerStack(layerstack) = &cli.arch else {
            unreachable!()
        };
        crate::training::forward_only_speed_note(&cli, &layerstack.speed).is_some()
    };
    for speed in [&["--fuse-ft-forward-post"][..], &["--ft-dense-rows", "100"]] {
        assert!(!noted(&[], speed));
        assert!(noted(&["--eval-only"], speed));
        assert!(noted(&["--rescore-input", "x.psv"], speed));
    }
    assert!(!noted(&["--eval-only"], &[]));
}

/// main は `--eval-only` 等の診断フラグでは `--data` 不在でも `run_training` へ dispatch
/// する。reject が `data.expect` より前に走らないと clean error が panic に化けるため、
/// 実経路 (`run_training` → `run_simple_training`) で clean な `Err` になることを固定する。
#[cfg(feature = "gpu")]
#[test]
fn simple_eval_only_without_data_errors_cleanly() {
    let cli = Cli::try_parse_from(["nnue-train", "--eval-only", "simple"])
        .expect("--eval-only simple should parse");
    assert!(
        crate::training::run_training(&cli, None).is_err(),
        "--eval-only on simple without --data must return a clean Err, not panic"
    );
}

#[test]
fn ft_factorize_defaults_on_and_no_flag_disables() {
    // default は ON (flag 無し)。`--ft-factorize` は back-compat の明示 ON。
    assert!(cli_with_factorize(&[]).ft_factorize_enabled());
    assert!(cli_with_factorize(&["--ft-factorize"]).ft_factorize_enabled());
    // `--no-ft-factorize` で OFF。
    assert!(!cli_with_factorize(&["--no-ft-factorize"]).ft_factorize_enabled());
    // overrides_with: command-line 後勝ち。
    assert!(!cli_with_factorize(&["--ft-factorize", "--no-ft-factorize"]).ft_factorize_enabled());
    assert!(cli_with_factorize(&["--no-ft-factorize", "--ft-factorize"]).ft_factorize_enabled());
    // layerstack subcommand の後ろに置いても global flag として parse される (back-compat)。
    assert!(
        !Cli::try_parse_from(["nnue-train", "layerstack", "--no-ft-factorize"])
            .expect("layerstack --no-ft-factorize should parse")
            .ft_factorize_enabled()
    );
    // `--psqt` と factorizer は併用可 (PSQT 行も同じ fold を通る)。clap で衝突せず
    // parse できることだけ確認する (auto-suppress するのは `--init-from` のみ)。
    assert!(
        Cli::try_parse_from(["nnue-train", "layerstack", "--psqt"]).is_ok(),
        "--psqt coexists with the factorizer"
    );
}

#[test]
fn layerstack_subcommand_parses() {
    let cli = Cli::try_parse_from(["nnue-train", "layerstack"]).expect("layerstack subcommand");
    assert_eq!(cli.arch.kind(), ArchKind::LayerStack);
    assert_eq!(cli.output_format, OutputFormatArg::Tatara);
}

#[test]
fn shared_delta_and_l1_shared_names_parse() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--init-l1-shared",
        "zero",
        "layerstack",
        "--stack-shared-delta",
    ])
    .expect("renamed shared-delta arguments should parse");
    assert!(cli.init_l1_shared.is_some());
    let ArchCommand::LayerStack(args) = cli.arch else {
        panic!("expected layerstack subcommand");
    };
    assert!(args.stack_shared_delta);

    assert!(Cli::try_parse_from(["nnue-train", "--init-l1f", "zero", "layerstack",]).is_err());
    assert!(Cli::try_parse_from(["nnue-train", "layerstack", "--stack-factorize-all"]).is_err());
}

#[test]
fn bench_pos_subcommand_uses_tracked_and_local_defaults() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "bench-pos",
        "--case",
        "layerstack-fp32",
        "--case",
        "simple-halfkp-fp32",
    ])
    .expect("bench-pos subcommand should parse");
    let ArchCommand::BenchPos(args) = cli.arch else {
        panic!("expected bench-pos subcommand");
    };
    assert_eq!(args.profile, PathBuf::from("bench-pos.toml"));
    assert_eq!(args.local_config, PathBuf::from("bench-pos.local.toml"));
    assert_eq!(args.cases, ["layerstack-fp32", "simple-halfkp-fp32"]);
    assert!(!args.allow_dirty);
}

#[test]
#[cfg(any(feature = "oxide-parity", feature = "native"))]
fn native_bench_subcommand_has_fixed_v1_defaults() {
    let cli = Cli::try_parse_from(["nnue-train", "native-bench"])
        .expect("native-bench subcommand should parse");
    let ArchCommand::NativeBench(args) = cli.arch else {
        panic!("expected native-bench subcommand");
    };
    assert_eq!(args.profile, NativeBenchProfileArg::V1);
    assert_eq!(args.architecture, NativeBenchArchitectureArg::All);
    assert_eq!(args.precision, NativeBenchPrecisionArg::All);
    assert_eq!(args.mode, NativeBenchModeArg::NativeOnly);
    assert_eq!(cli.batch_size, 16_384);
    assert_eq!(args.warmup_steps, 3);
    assert_eq!(args.steps, 100);
    assert_eq!(args.runs, 3);
    assert_eq!(args.device, 0);
    assert!(!args.allow_dirty);
}

#[test]
fn yaneuraou_output_format_parses_and_simple_rejects_it() {
    let cli = Cli::try_parse_from(["nnue-train", "--output-format", "yaneuraou", "layerstack"])
        .expect("YaneuraOu LayerStack output should parse");
    assert_eq!(cli.output_format, OutputFormatArg::Yaneuraou);

    let simple = simple_cli(&["--output-format", "yaneuraou"]);
    let error = reject_simple_unsupported_flags(&simple).unwrap_err();
    assert!(error.to_string().contains("only with the layerstack"));

    validate_output_format(
        OutputFormatArg::Yaneuraou,
        nnue_train::dataloader::BucketMode::KingRank9,
    )
    .expect("KingRank9 should support YaneuraOu output");
    let error = validate_output_format(
        OutputFormatArg::Yaneuraou,
        nnue_train::dataloader::BucketMode::ProgressKpAbs,
    )
    .unwrap_err();
    assert!(error.to_string().contains("--bucket-mode kingrank9"));
}

#[test]
fn lookahead_init_is_optional_and_validated() {
    assert_eq!(layerstack_args(&[]).lookahead_init, None);
    for mode in ["zero", "fast"] {
        assert_eq!(
            layerstack_args(&["--lookahead-init", mode])
                .lookahead_init
                .as_deref(),
            Some(mode)
        );
    }
    assert!(
        Cli::try_parse_from(["nnue-train", "layerstack", "--lookahead-init", "invalid"]).is_err()
    );
}

fn layerstack_args(argv: &[&str]) -> LayerstackArgs {
    let mut full = vec![
        "nnue-train",
        "layerstack",
        "--layerstack-head",
        "split-skip",
    ];
    full.extend_from_slice(argv);
    match Cli::try_parse_from(full)
        .expect("layerstack CLI should parse")
        .arch
    {
        ArchCommand::LayerStack(args) => *args,
        ArchCommand::Simple(_) => unreachable!("layerstack subcommand was requested"),
        ArchCommand::BenchPos(_) => unreachable!("layerstack subcommand was requested"),
        ArchCommand::BuildInfo | ArchCommand::LoaderDigest(_) => {
            unreachable!("layerstack subcommand was requested")
        }
        #[cfg(any(feature = "oxide-parity", feature = "native"))]
        ArchCommand::NativeBench(_) => unreachable!("layerstack subcommand was requested"),
    }
}

#[test]
fn kingrank9_bucket_mode_validation() {
    let valid = layerstack_args(&["--bucket-mode", "kingrank9", "--num-buckets", "9"]);
    assert!(validate_bucket_mode(&valid).is_ok());

    let wrong_count = layerstack_args(&["--bucket-mode", "kingrank9", "--num-buckets", "8"]);
    let err = validate_bucket_mode(&wrong_count).unwrap_err().to_string();
    assert!(err.contains("must be 9"), "{err}");

    let implicit = layerstack_args(&["--bucket-mode", "kingrank9"]);
    assert_eq!(implicit.num_buckets(), 9);
    assert!(validate_bucket_mode(&implicit).is_ok());

    let progress_coeff = layerstack_args(&[
        "--bucket-mode",
        "kingrank9",
        "--progress-coeff",
        "progress.bin",
    ]);
    let err = validate_bucket_mode(&progress_coeff)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not used"), "{err}");

    let unknown = layerstack_args(&["--bucket-mode", "unknown"]);
    let err = validate_bucket_mode(&unknown).unwrap_err().to_string();
    assert!(err.contains("unknown"), "{err}");
    assert!(err.contains("progresskpabs"), "{err}");
    assert!(err.contains("kingrank9"), "{err}");
}

#[test]
fn num_buckets_defaults_to_eight_for_progress_modes_and_honours_explicit_value() {
    assert_eq!(layerstack_args(&[]).num_buckets(), 8);
    for mode in ["progresskpabs", "progresskpabsq16"] {
        let args = layerstack_args(&["--bucket-mode", mode]);
        assert_eq!(args.num_buckets(), 8, "{mode}");
        assert!(validate_bucket_mode(&args).is_ok(), "{mode}");
        let single = layerstack_args(&["--bucket-mode", mode, "--num-buckets", "1"]);
        assert_eq!(single.num_buckets(), 1, "{mode}");
        assert!(validate_bucket_mode(&single).is_ok(), "{mode}");
    }
    let nine = layerstack_args(&["--num-buckets", "9"]);
    assert_eq!(nine.num_buckets(), 9);
    assert!(validate_bucket_mode(&nine).is_ok());
}

#[test]
fn progresskpabs_bucket_mode_accepts_canonical_and_legacy_alias() {
    let canonical = layerstack_args(&["--bucket-mode", "progresskpabs"]);
    assert!(matches!(
        validate_bucket_mode(&canonical),
        Ok(nnue_train::dataloader::BucketMode::ProgressKpAbs)
    ));

    // 非推奨 alias も同じ mode として受理される (警告は stderr のみ)。
    let legacy = layerstack_args(&[
        "--bucket-mode",
        nnue_train::dataloader::BucketMode::LEGACY_PROGRESS_KPABS_NAME,
    ]);
    assert!(matches!(
        validate_bucket_mode(&legacy),
        Ok(nnue_train::dataloader::BucketMode::ProgressKpAbs)
    ));
}

#[test]
fn progresskpabsq16_bucket_mode_shares_progress_bucket_range() {
    let valid = layerstack_args(&["--bucket-mode", "progresskpabsq16", "--num-buckets", "8"]);
    assert!(matches!(
        validate_bucket_mode(&valid),
        Ok(nnue_train::dataloader::BucketMode::ProgressKpAbsQ16)
    ));

    let too_few = layerstack_args(&["--bucket-mode", "progresskpabsq16", "--num-buckets", "0"]);
    let err = validate_bucket_mode(&too_few).unwrap_err().to_string();
    assert!(err.contains("for progresskpabsq16"), "{err}");
}

#[test]
fn simple_subcommand_parses() {
    let cli = Cli::try_parse_from(["nnue-train", "simple"]).expect("simple subcommand");
    assert_eq!(cli.arch.kind(), ArchKind::Simple);
}

#[test]
fn all_optim_meta_flag_parses_for_both_subcommands() {
    // `--all-optim` は global、`simple` / `layerstack` どちらの subcommand でも accept。
    // 個別 4 flag (`--ft-fp16` / `--fp16-opt-state` / `--ft-fp16-out` / `--tf32`) を
    // 一括 ON にする shortcut (dispatch 経路で OR 結合)。
    let cli_simple = Cli::try_parse_from(["nnue-train", "--all-optim", "simple"])
        .expect("simple should accept --all-optim");
    assert!(cli_simple.all_optim);
    assert!(matches!(cli_simple.arch, ArchCommand::Simple(_)));

    let cli_layerstack = Cli::try_parse_from(["nnue-train", "--all-optim", "layerstack"])
        .expect("layerstack should accept --all-optim");
    assert!(cli_layerstack.all_optim);
    assert!(matches!(cli_layerstack.arch, ArchCommand::LayerStack(_)));

    // global なので subcommand 後置も accept (clap の global=true 標準動作)。
    // 両 subcommand 後置 case を確認 (`global = true` の対称性保証)。
    let cli_postfix_simple = Cli::try_parse_from(["nnue-train", "simple", "--all-optim"])
        .expect("--all-optim should be accepted after `simple` (global)");
    assert!(cli_postfix_simple.all_optim);

    let cli_postfix_layerstack = Cli::try_parse_from(["nnue-train", "layerstack", "--all-optim"])
        .expect("--all-optim should be accepted after `layerstack` (global)");
    assert!(cli_postfix_layerstack.all_optim);
}

#[test]
fn ft_fp16_out_requires_ft_fp16_uses_effective_values() {
    // `--ft-fp16-out` が `--ft-fp16` を要求する制約は実効値 (`--all-optim` 含意込み)
    // で判定する。`ft_fp16_out_missing_ft_fp16(ft_fp16_out, ft_fp16, all_optim)` が
    // `true` を返すと制約違反 = error。
    //
    // arg 順: (ft_fp16_out_raw, ft_fp16_raw, all_optim)。

    // --ft-fp16-out 単独 (--ft-fp16 / --all-optim なし) → 制約違反 (error)。
    assert!(ft_fp16_out_missing_ft_fp16(true, false, false));
    // --ft-fp16-out --ft-fp16 → OK。
    assert!(!ft_fp16_out_missing_ft_fp16(true, true, false));
    // --all-optim 単独 (raw flag は両方 false) → OK (--all-optim が両方含意)。
    assert!(!ft_fp16_out_missing_ft_fp16(false, false, true));
    // --all-optim --ft-fp16-out (冗長指定) → OK。all_optim=true なら ft_fp16 も実効
    // ON のため制約は充足、helper は常に false を返す。
    assert!(!ft_fp16_out_missing_ft_fp16(true, false, true));
    // flag なし → OK (ft_fp16_out が OFF なら制約は無関係)。
    assert!(!ft_fp16_out_missing_ft_fp16(false, false, false));
    // --ft-fp16 単独 (ft_fp16_out OFF) → OK。
    assert!(!ft_fp16_out_missing_ft_fp16(false, true, false));
}

#[test]
fn subcommand_is_required() {
    // サブコマンド未指定はエラー (clap サブコマンド必須化により CLI 文字列互換は破壊)。
    assert!(Cli::try_parse_from(["nnue-train"]).is_err());
}

#[test]
fn shared_args_are_global_around_subcommand() {
    // 共有 (global) 引数は値付き / フラグ いずれもサブコマンドの後ろに置ける。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "layerstack",
        "--ft-fp16",
        "--data",
        "x.psv",
        "--batch-size",
        "4096",
    ])
    .expect("global args after subcommand");
    assert!(cli.ft_fp16);
    assert_eq!(cli.data, [std::path::PathBuf::from("x.psv")]);
    assert_eq!(cli.batch_size, 4096);
}

#[test]
fn monitor_fp16_clamps_flag_defaults_off_and_parses_global() {
    // default は false (新規 opt-in flag、`--ft-fp16-out` 経路の cap 監視 log を gate)。
    let cli =
        Cli::try_parse_from(["nnue-train", "simple"]).expect("simple subcommand should parse");
    assert!(!cli.monitor_fp16_clamps);
    // 指定すれば true、`global = true` なので subcommand 前後どちらでも accept。
    let cli_pre = Cli::try_parse_from(["nnue-train", "--monitor-fp16-clamps", "simple"])
        .expect("--monitor-fp16-clamps before subcommand");
    assert!(cli_pre.monitor_fp16_clamps);
    let cli_post = Cli::try_parse_from(["nnue-train", "layerstack", "--monitor-fp16-clamps"])
        .expect("--monitor-fp16-clamps after subcommand");
    assert!(cli_post.monitor_fp16_clamps);
}

#[test]
fn monitor_active_features_flag_defaults_off_and_parses_global() {
    // default は false (新規 opt-in flag、実 active feature 数 histogram の log を gate)。
    let cli =
        Cli::try_parse_from(["nnue-train", "simple"]).expect("simple subcommand should parse");
    assert!(!cli.monitor_active_features);
    // 指定すれば true、`global = true` なので subcommand 前後どちらでも accept。
    let cli_pre = Cli::try_parse_from(["nnue-train", "--monitor-active-features", "simple"])
        .expect("--monitor-active-features before subcommand");
    assert!(cli_pre.monitor_active_features);
    let cli_post = Cli::try_parse_from(["nnue-train", "layerstack", "--monitor-active-features"])
        .expect("--monitor-active-features after subcommand");
    assert!(cli_post.monitor_active_features);
}

#[test]
fn simple_accepts_tf32_flag() {
    // `--tf32` は LayerStack / Simple 両 subcommand で受理される (両方 cuBLAS handle
    // に同 flag を渡す opt-in)。default OFF / 渡せば ON で TF32 TC 有効化。
    let cli = Cli::try_parse_from(["nnue-train", "simple", "--tf32"])
        .expect("simple should accept --tf32");
    match cli.arch {
        ArchCommand::Simple(args) => assert!(args.tf32),
        ArchCommand::LayerStack(_) => panic!("expected Simple subcommand"),
        ArchCommand::BenchPos(_) => panic!("expected Simple subcommand"),
        ArchCommand::BuildInfo | ArchCommand::LoaderDigest(_) => {
            panic!("expected Simple subcommand")
        }
        #[cfg(any(feature = "oxide-parity", feature = "native"))]
        ArchCommand::NativeBench(_) => panic!("expected Simple subcommand"),
    }
}

#[test]
fn layerstack_specific_arg_rejected_before_subcommand() {
    // layerstack 固有引数 (--progress-coeff) は global ではないので、
    // サブコマンドより前には置けずエラーになる。
    assert!(
        Cli::try_parse_from(["nnue-train", "--progress-coeff", "p.bin", "layerstack"]).is_err()
    );
}

#[test]
fn lr_schedule_defaults_to_step_bit_identical() {
    use nnue_train::schedule::{LrScheduler, LrSchedulerEnum, StepLR};

    // `--lr-schedule` 省略時は従来の StepLR と一致する (default step、bit-identical)。
    let cli = Cli::try_parse_from(["nnue-train", "layerstack"]).expect("layerstack");
    assert_eq!(cli.lr_schedule, LrScheduleArg::Step);
    let sched = crate::training::build_lr_scheduler(&cli, None).expect("build step scheduler");
    assert!(matches!(sched, LrSchedulerEnum::Step(_)));

    let reference = StepLR {
        start: cli.lr,
        gamma: cli.lr_gamma,
        step: cli.lr_step.max(1),
    };
    for (batch, sb) in [(0, 1), (0, 2), (3, 5), (0, 50)] {
        assert_eq!(sched.lr(batch, sb), reference.lr(batch, sb));
    }
}

#[test]
fn lr_schedule_one_cycle_builds_and_records_warmup_boundary() {
    use nnue_train::schedule::LrSchedulerEnum;

    // one-cycle は --superbatches を total として warmup 境界を解決する
    // (warmup_pct 0.2 × 10 = 2)。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--superbatches",
        "10",
        "--lr",
        "1e-3",
        "layerstack",
    ])
    .expect("one-cycle parse");
    let sched = crate::training::build_lr_scheduler(&cli, None).expect("build one-cycle");
    match sched {
        LrSchedulerEnum::OneCycle(oc) => {
            assert_eq!(oc.total_superbatch, 10);
            assert_eq!(oc.warmup_superbatch, 2);
            assert_eq!(oc.max_lr, 1e-3);
        }
        other => panic!("expected OneCycle, got {other}"),
    }
}

#[test]
fn lr_schedule_cosine_defaults_final_superbatch_to_superbatches() {
    use nnue_train::schedule::LrSchedulerEnum;

    // --lr-final-superbatch 省略時は --superbatches に解決される。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "cosine",
        "--superbatches",
        "400",
        "--lr-final",
        "1e-6",
        "layerstack",
    ])
    .expect("cosine parse");
    match crate::training::build_lr_scheduler(&cli, None).expect("build cosine") {
        LrSchedulerEnum::CosineDecay(c) => {
            assert_eq!(c.final_superbatch, 400);
            assert_eq!(c.final_lr, 1e-6);
        }
        other => panic!("expected CosineDecay, got {other}"),
    }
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
fn explicit_final_superbatch_flag_wins_over_resumed_horizon() {
    use nnue_train::schedule::LrSchedulerEnum;

    // 明示した --lr-final-superbatch は resume した保存 horizon より優先される。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "linear",
        "--superbatches",
        "400",
        "--lr-final-superbatch",
        "250",
        "layerstack",
    ])
    .expect("linear parse");
    match crate::training::build_lr_scheduler(&cli, Some(100)).expect("build linear") {
        LrSchedulerEnum::LinearDecay(l) => assert_eq!(l.final_superbatch, 250),
        other => panic!("expected LinearDecay, got {other}"),
    }
}

#[test]
fn resumed_horizon_does_not_affect_step_schedule() {
    use nnue_train::schedule::{LrScheduler, LrSchedulerEnum};

    // step は horizon を持たないので、resume した保存 horizon を渡しても curve は
    // 不変 (--lr-step / --lr-gamma のみで決まる)。
    let cli = Cli::try_parse_from(["nnue-train", "--lr-schedule", "step", "layerstack"])
        .expect("step parse");
    let with_horizon =
        crate::training::build_lr_scheduler(&cli, Some(100)).expect("build step (resumed)");
    let without = crate::training::build_lr_scheduler(&cli, None).expect("build step (fresh)");
    assert!(matches!(with_horizon, LrSchedulerEnum::Step(_)));
    for (batch, sb) in [(0, 1), (0, 5), (3, 50), (0, 400)] {
        assert_eq!(with_horizon.lr(batch, sb), without.lr(batch, sb));
    }
}

#[test]
fn lr_schedule_drop_and_linear_build_expected_variants() {
    use nnue_train::schedule::LrSchedulerEnum;

    let drop = Cli::try_parse_from(["nnue-train", "--lr-schedule", "drop", "layerstack"])
        .expect("drop parse");
    assert!(matches!(
        crate::training::build_lr_scheduler(&drop, None).expect("build drop"),
        LrSchedulerEnum::Drop(_)
    ));

    let linear = Cli::try_parse_from(["nnue-train", "--lr-schedule", "linear", "layerstack"])
        .expect("linear parse");
    assert!(matches!(
        crate::training::build_lr_scheduler(&linear, None).expect("build linear"),
        LrSchedulerEnum::LinearDecay(_)
    ));
}

#[test]
fn lr_warmup_steps_wraps_in_warmup() {
    use nnue_train::schedule::LrSchedulerEnum;

    let cli = Cli::try_parse_from(["nnue-train", "--lr-warmup-steps", "200", "layerstack"])
        .expect("warmup-steps parse");
    assert!(matches!(
        crate::training::build_lr_scheduler(&cli, None).expect("build warmup"),
        LrSchedulerEnum::Warmup(_)
    ));
}

#[test]
fn lr_warmup_steps_rejected_with_one_cycle() {
    // one-cycle は自前の warmup を持つので --lr-warmup-steps との併用は reject。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--lr-warmup-steps",
        "200",
        "layerstack",
    ])
    .expect("parse ok");
    assert!(crate::training::build_lr_scheduler(&cli, None).is_err());
}

#[test]
fn lr_schedule_exponential_rejects_zero_final() {
    // exponential は (final/initial)^lambda の幾何補間のため final > 0 を要求。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "exponential",
        "--lr-final",
        "0",
        "layerstack",
    ])
    .expect("parse ok");
    assert!(crate::training::build_lr_scheduler(&cli, None).is_err());
}

#[test]
fn lr_schedule_one_cycle_rejects_div_factor_below_one() {
    // div_factor < 1 だと initial_lr = max_lr / div_factor が peak --lr を超え、
    // warmup が下りになるので reject。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--lr-div-factor",
        "0.5",
        "layerstack",
    ])
    .expect("parse ok");
    assert!(crate::training::build_lr_scheduler(&cli, None).is_err());
}

#[test]
fn lr_schedule_one_cycle_rejects_out_of_range_warmup_pct() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--lr-schedule",
        "one-cycle",
        "--lr-warmup-pct",
        "1.5",
        "layerstack",
    ])
    .expect("parse ok");
    assert!(crate::training::build_lr_scheduler(&cli, None).is_err());
}

#[test]
fn simple_activation_arg_parses_and_maps() {
    // `--activation` は crelu / screlu / pairwise を受理し、それぞれ
    // `SimpleActivation` variant へ写る (未知値は run_simple_training が reject)。
    for (name, want) in [
        ("crelu", SimpleActivation::CReLU),
        ("screlu", SimpleActivation::SCReLU),
        ("pairwise", SimpleActivation::Pairwise),
    ] {
        let cli = Cli::try_parse_from(["nnue-train", "simple", "--activation", name])
            .expect("simple should accept --activation");
        let act = match cli.arch {
            ArchCommand::Simple(args) => args.activation,
            ArchCommand::LayerStack(_) => panic!("expected Simple subcommand"),
            ArchCommand::BenchPos(_) => panic!("expected Simple subcommand"),
            ArchCommand::BuildInfo | ArchCommand::LoaderDigest(_) => {
                panic!("expected Simple subcommand")
            }
            #[cfg(any(feature = "oxide-parity", feature = "native"))]
            ArchCommand::NativeBench(_) => panic!("expected Simple subcommand"),
        };
        assert_eq!(SimpleActivation::from_canonical_name(&act), Some(want));
    }
}

#[test]
fn wdl_taper_flags_parse_global_and_conflict_with_wdl() {
    use nnue_train::schedule::WdlSchedulerEnum;

    use crate::training::build_wdl_scheduler;

    // 未指定なら `--wdl` の constant lambda (default 0.0)。
    let cli = Cli::try_parse_from(["nnue-train", "layerstack"]).expect("defaults parse");
    assert!(cli.start_wdl.is_none() && cli.end_wdl.is_none());
    match build_wdl_scheduler(&cli).expect("constant scheduler") {
        WdlSchedulerEnum::Constant(c) => assert_eq!(c.value, 0.0),
        WdlSchedulerEnum::Linear(_) => panic!("expected constant WDL"),
        WdlSchedulerEnum::Cycle(_) => panic!("expected constant WDL"),
    }

    // 両指定で linear taper。`global = true` なので subcommand 後置でも accept。
    // 端点 0.0 / 1.0 (`[0.0, 1.0]` の境界) はいずれも valid。
    let cli = Cli::try_parse_from([
        "nnue-train",
        "simple",
        "--start-wdl",
        "1.0",
        "--end-wdl",
        "0.0",
    ])
    .expect("linear taper flags parse");
    match build_wdl_scheduler(&cli).expect("linear scheduler") {
        WdlSchedulerEnum::Linear(l) => {
            assert_eq!(l.start, 1.0);
            assert_eq!(l.end, 0.0);
        }
        WdlSchedulerEnum::Constant(_) => panic!("expected linear WDL"),
        WdlSchedulerEnum::Cycle(_) => panic!("expected linear WDL"),
    }

    // `--wdl` と `--start-wdl` / `--end-wdl` の同時指定は parse 時に reject。
    assert!(
        Cli::try_parse_from(["nnue-train", "simple", "--wdl", "0.5", "--start-wdl", "0.0"])
            .is_err()
    );
    assert!(
        Cli::try_parse_from(["nnue-train", "simple", "--wdl", "0.5", "--end-wdl", "0.5"]).is_err()
    );
}

#[test]
fn build_wdl_scheduler_rejects_partial_and_out_of_range() {
    use crate::training::build_wdl_scheduler;

    // 片方だけの指定は error (両指定で linear、未指定で constant の二択)。
    let only_start =
        Cli::try_parse_from(["nnue-train", "simple", "--start-wdl", "0.0"]).expect("parses");
    assert!(build_wdl_scheduler(&only_start).is_err());
    let only_end =
        Cli::try_parse_from(["nnue-train", "simple", "--end-wdl", "0.5"]).expect("parses");
    assert!(build_wdl_scheduler(&only_end).is_err());

    // 範囲外 (`[0.0, 1.0]` 外) は error。
    let out_of_range = Cli::try_parse_from([
        "nnue-train",
        "simple",
        "--start-wdl",
        "0.0",
        "--end-wdl",
        "1.5",
    ])
    .expect("parses");
    assert!(build_wdl_scheduler(&out_of_range).is_err());

    // 非有限値 (NaN) も error (kernel に NaN lambda を流さない)。
    let nan = Cli::try_parse_from([
        "nnue-train",
        "simple",
        "--start-wdl",
        "nan",
        "--end-wdl",
        "0.5",
    ])
    .expect("parses");
    assert!(build_wdl_scheduler(&nan).is_err());
}

#[test]
fn cycle_wdl_flags_parse_and_build() {
    use crate::training::build_wdl_scheduler;
    use nnue_train::schedule::WdlSchedulerEnum;

    let cli = Cli::try_parse_from([
        "nnue-train",
        "--wdl",
        "0.2",
        "--wdl-cycle-delta",
        "0.3",
        "--wdl-cycle-warmup-pct",
        "0.5",
        "--wdl-schedule-superbatch",
        "8",
        "simple",
    ])
    .expect("cycle flags parse globally after subcommand-independent options");
    match build_wdl_scheduler(&cli).expect("cycle scheduler") {
        WdlSchedulerEnum::Cycle(cycle) => {
            assert_eq!(cycle.base, 0.2);
            assert_eq!(cycle.delta, 0.3);
            assert_eq!(cycle.warmup_pct, 0.5);
            assert_eq!(cycle.horizon, Some(8));
        }
        _ => panic!("expected cycle scheduler"),
    }
    let post_subcommand = Cli::try_parse_from([
        "nnue-trainer",
        "simple",
        "--wdl",
        "0.2",
        "--wdl-cycle-delta",
        "0.3",
    ])
    .expect("cycle flags parse after subcommand");
    assert!(matches!(
        build_wdl_scheduler(&post_subcommand).expect("cycle scheduler"),
        WdlSchedulerEnum::Cycle(_)
    ));
    assert!(
        Cli::try_parse_from([
            "nnue-train",
            "--wdl-cycle-delta",
            "0.3",
            "--start-wdl",
            "0",
            "simple"
        ])
        .is_err()
    );
    assert!(
        Cli::try_parse_from(["nnue-train", "--wdl-cycle-warmup-pct", "0.5", "simple"]).is_err()
    );
    assert!(
        Cli::try_parse_from(["nnue-train", "--wdl-schedule-superbatch", "1", "simple"]).is_err()
    );

    let invalid = simple_cli(&["--wdl-cycle-delta", "0.3", "--wdl-cycle-warmup-pct", "1.5"]);
    assert!(build_wdl_scheduler(&invalid).is_err());
    let invalid = simple_cli(&["--wdl-cycle-delta", "0.3", "--wdl-schedule-superbatch", "0"]);
    assert!(build_wdl_scheduler(&invalid).is_err());
    let invalid = simple_cli(&["--wdl", "0.9", "--wdl-cycle-delta", "0.2"]);
    assert!(build_wdl_scheduler(&invalid).is_err());
    let negative = simple_cli(&["--wdl", "0.5", "--wdl-cycle-delta", "-0.3"]);
    assert!(build_wdl_scheduler(&negative).is_ok());
    let invalid = simple_cli(&["--wdl", "0.2", "--wdl-cycle-delta", "-0.3"]);
    assert!(build_wdl_scheduler(&invalid).is_err());
    let invalid = simple_cli(&["--validation-wdl", "1.5"]);
    assert!(build_wdl_scheduler(&invalid).is_err());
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
fn sampling_cli_parses_defaults_curve_and_bucket_rates() {
    assert_eq!(
        simple_cli(&[]).sampling(),
        nnue_train::sampling::Sampling::default()
    );
    for args in [vec!["--keep-rate", "1"], vec!["--skip-seed", "0"]] {
        let sampling = simple_cli(&args).sampling();
        assert!(sampling.log_enabled);
        assert!(sampling.is_default());
    }
    let cli = simple_cli(&[
        "--keep-rate",
        "0.25",
        "--min-ply",
        "18",
        "--ply-keep-curve",
        "0:0.025,22:0.05,25.5:0.2,29.5:0.8,32:1",
        "--bucket-keep-rates",
        "0,0.5,1",
        "--skip-seed",
        "42",
    ]);
    let sampling = cli.sampling();
    assert_eq!(sampling.keep_rate, 0.25);
    assert_eq!(sampling.min_ply, Some(18));
    assert_eq!(sampling.ply_keep_curve.len(), 5);
    assert_eq!(sampling.bucket_keep_rates, Some(vec![0.0, 0.5, 1.0]));
    assert_eq!(sampling.skip_seed, 42);
    assert!(sampling.validate(true, false, 3).is_err());
    assert!(
        Cli::try_parse_from(["nnue-train", "--ply-keep-curve", "22:1,0:0", "layerstack"]).is_err()
    );
}

#[test]
fn mixing_cli_pairs_and_rates_are_validated() {
    let parse = |tail: &[&str]| {
        let mut args = vec!["nnue-train", "--data", "main.psv", "layerstack"];
        args.extend_from_slice(tail);
        Cli::try_parse_from(args)
    };
    let cli = parse(&[
        "--mix-data",
        "tree.psv",
        "--mix-rate",
        "0.03",
        "--mix-data",
        "other.psv",
        "--mix-rate",
        "0.2",
        "--mix-seed",
        "42",
    ])
    .unwrap();
    cli.validate_score_sources().unwrap();
    assert_eq!(cli.mix_sources().len(), 2);
    assert_eq!(cli.mix_sources()[0].rate, 0.03);
    assert_eq!(cli.mix_sources()[1].path, PathBuf::from("other.psv"));
    assert_eq!(cli.mix_seed, 42);
    for rate in ["0", "-0.1", "1", "NaN", "inf"] {
        let args = ["--mix-data", "tree.psv", "--mix-rate", rate];
        assert!(parse(&args).map_or(true, |cli| cli.validate_score_sources().is_err()));
    }
    for tail in [
        vec!["--mix-data", "tree.psv"],
        vec!["--mix-rate", "0.03"],
        vec![
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.7",
            "--mix-data",
            "other.psv",
            "--mix-rate",
            "0.3",
        ],
        vec![
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.1",
            "--mix-data",
            "other.psv",
        ],
        vec!["--mix-data", "tree.hcpe", "--mix-rate", "0.03"],
    ] {
        assert!(
            parse(&tail).map_or(true, |cli| cli.validate_score_sources().is_err()),
            "{tail:?}"
        );
    }
    for score_source in [
        ["--score-override", "scores.i16"],
        ["--dual-label-psv", "all"],
    ] {
        let mut args = vec![
            "nnue-train",
            "--data",
            "main.psv",
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.03",
        ];
        args.extend(score_source);
        args.push("layerstack");
        Cli::try_parse_from(args)
            .unwrap()
            .validate_score_sources()
            .unwrap();
    }
    assert!(
        parse(&[
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.03",
            "--eval-only"
        ])
        .is_err()
    );
    assert!(
        Cli::try_parse_from([
            "nnue-train",
            "--mix-data",
            "tree.psv",
            "--mix-rate",
            "0.03",
            "layerstack"
        ])
        .unwrap()
        .validate_score_sources()
        .is_err()
    );
    let argv: Vec<String> = ["nnue-train", "--mix-seed", "42", "layerstack"]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
    assert!(
        Cli::try_parse_from(&argv)
            .unwrap()
            .validate_data_args(&argv)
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
    for flag in [
        "--mix-score-drop-abs",
        "--mix-score-clamp-abs",
        "--mix-keep-rate",
    ] {
        for tail in [
            vec![flag, "inherit"],
            vec![flag, "inherit", flag, "inherit", flag, "inherit"],
        ] {
            let error = parse(&tail).unwrap().validate_score_sources().unwrap_err();
            assert!(error.contains(&format!("{flag} must be given once per --mix-data file")));
        }
        let orphan = Cli::try_parse_from([
            "nnue-train",
            "--data",
            "main.psv",
            flag,
            "inherit",
            "layerstack",
        ])
        .unwrap();
        assert!(orphan.validate_score_sources().unwrap_err().contains(flag));
        if flag != "--mix-keep-rate" {
            assert!(parse(&[flag, "0"]).is_err());
        }
    }
    assert!(parse(&["--mix-score-drop-abs", "2147483648"]).is_err());
    assert!(parse(&["--mix-score-clamp-abs", "32768"]).is_err());
    for invalid in ["-0.01", "1.01", "NaN", "inf"] {
        let error = parse(&[
            &format!("--mix-keep-rate={invalid}"),
            "--mix-keep-rate",
            "inherit",
        ])
        .unwrap()
        .validate_score_sources()
        .unwrap_err();
        assert!(error.contains("--mix-keep-rate must be finite and in [0, 1]"));
    }
}

#[test]
fn sampling_cli_rejects_hcpe_ply_and_wrong_bucket_counts() {
    for option in [vec!["--min-ply", "18"], vec!["--ply-keep-curve", "0:0.5"]] {
        let mut args = vec!["nnue-train", "--data", "teacher.hcpe"];
        args.extend(option);
        args.push("layerstack");
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(cli.validate_score_sources().unwrap_err().contains("HCPE"));
    }
    let simple = simple_cli(&["--bucket-keep-rates", "1"]);
    assert!(
        simple
            .validate_score_sources()
            .unwrap_err()
            .contains("LayerStack")
    );
    let cli = Cli::try_parse_from([
        "nnue-train",
        "--bucket-keep-rates",
        "1,1",
        "layerstack",
        "--bucket-mode",
        "kingrank9",
    ])
    .unwrap();
    assert!(cli.validate_score_sources().is_err());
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
fn resume_input_defaults_to_restore_and_requires_resume() {
    let restore = simple_cli(&["--resume", "net-3.ckpt"]);
    assert_eq!(restore.resume_input, ResumeInputArg::Restore);
    let restart = simple_cli(&["--resume", "net-3.ckpt", "--resume-input", "restart"]);
    assert_eq!(restart.resume_input, ResumeInputArg::Restart);
    assert!(
        Cli::try_parse_from(["nnue-train", "--resume-input", "restart", "layerstack"]).is_err()
    );
}

#[test]
fn tree_sample_eval_only_requires_psv_data() {
    assert!(Cli::try_parse_from(["nnue-train", "--tree-sample-eval-only", "simple"]).is_err());
    let cli = simple_cli(&["--data", "samples.psv", "--tree-sample-eval-only"]);
    assert!(cli.tree_sample_eval_only);
    assert!(cli.validate_score_sources().is_ok());
    let mixed = simple_cli(&[
        "--data",
        "main.psv",
        "--mix-data",
        "tree.psv",
        "--mix-rate",
        "0.03",
        "--tree-sample-eval-only",
    ]);
    assert!(mixed.tree_sample_eval_only);
    assert!(mixed.validate_score_sources().is_ok());
    assert!(
        simple_cli(&["--data", "samples.hcpe", "--tree-sample-eval-only"])
            .validate_score_sources()
            .is_err()
    );
}

#[test]
fn tree_sample_accept_cli_requires_eval_only_and_validates_probability() {
    let error = Cli::try_parse_from([
        "nnue-train",
        "--data",
        "samples.psv",
        "simple",
        "--tree-sample-accept",
        "1",
    ])
    .err()
    .unwrap();
    assert_eq!(
        error.kind(),
        clap::error::ErrorKind::MissingRequiredArgument
    );
    assert!(error.to_string().contains("--tree-sample-eval-only"));

    let default = simple_cli(&["--data", "samples.psv", "--tree-sample-eval-only"]);
    assert_eq!(default.sampling().tree_sample_accept, 1.0);
    for (rate, valid) in [
        ("0", true),
        ("1", true),
        ("0.25", true),
        ("NaN", false),
        ("inf", false),
        ("1.01", false),
    ] {
        let cli = simple_cli(&[
            "--data",
            "samples.psv",
            "--tree-sample-eval-only",
            "--tree-sample-accept",
            rate,
        ]);
        assert_eq!(cli.validate_score_sources().is_ok(), valid);
        if valid {
            assert_eq!(
                cli.sampling().tree_sample_accept,
                rate.parse::<f64>().unwrap()
            );
        }
    }
}

#[test]
fn bucket_spec_cli_validation() {
    for (spec, count) in [
        ("handmajor3+ownking:2/3", 9),
        ("handmajor4", 4),
        ("ownking:2/3+oppking:2/3", 9),
        ("ownking:2/3/7+oppking:2/3/7", 16),
        ("handmajor4+ownking:2/3/4/5/6/7/8", 32),
        ("handmajor4+ownking:2/3/7+oppking:2/3/7", 64),
    ] {
        let cli = Cli::try_parse_from([
            "nnue-train",
            "layerstack",
            "--bucket-mode",
            "spec",
            "--bucket-spec",
            spec,
        ])
        .unwrap();
        let ArchCommand::LayerStack(args) = cli.arch else {
            panic!()
        };
        assert_eq!(args.num_buckets(), count);
        assert!(matches!(
            validate_bucket_mode(&args).unwrap(),
            nnue_train::dataloader::BucketMode::Spec(_)
        ));
    }
    for extra in [
        vec!["--num-buckets", "8"],
        vec!["--progress-coeff", "progress.bin"],
    ] {
        let mut argv = vec![
            "nnue-train",
            "layerstack",
            "--bucket-mode",
            "spec",
            "--bucket-spec",
            "handmajor3+ownking:2/3",
        ];
        argv.extend(extra);
        let cli = Cli::try_parse_from(argv).unwrap();
        let ArchCommand::LayerStack(args) = cli.arch else {
            panic!()
        };
        assert!(validate_bucket_mode(&args).is_err());
    }
    assert!(Cli::try_parse_from(["nnue-train", "layerstack", "--bucket-mode", "spec"]).is_err());
    let too_many = Cli::try_parse_from([
        "nnue-train",
        "layerstack",
        "--bucket-mode",
        "spec",
        "--bucket-spec",
        "handmajor4+ownking:2/3/7+oppking:2/3/4/7",
    ])
    .expect_err("80 buckets exceed the spec limit")
    .to_string();
    assert!(
        too_many.contains("bucket spec needs 80 buckets; maximum is 64"),
        "{too_many}"
    );
    for mode in ["progresskpabs", "progresskpabsq16"] {
        let args = layerstack_args(&["--bucket-mode", mode, "--num-buckets", "64"]);
        assert!(validate_bucket_mode(&args).is_ok());
    }
    for (options, range) in [
        (vec!["--num-buckets", "65"], "[1, 64]"),
        (
            vec![
                "--bucket-mode",
                "spec",
                "--bucket-spec",
                "ownking:2/3/7+oppking:2/3/7",
                "--num-buckets",
                "65",
            ],
            "[2, 64]",
        ),
    ] {
        let err = validate_bucket_mode(&layerstack_args(&options))
            .unwrap_err()
            .to_string();
        assert!(err.contains(&format!("must be in {range}")), "{err}");
        assert!(err.contains("got 65"), "{err}");
    }
    assert!(Cli::try_parse_from(["nnue-train", "--init-ft-only", "layerstack"]).is_err());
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
fn bucket_spec_embedded_identity_is_not_a_cli_mode() {
    let cli = Cli::try_parse_from([
        "nnue-train",
        "layerstack",
        "--bucket-mode",
        "spec:handmajor3",
    ])
    .unwrap();
    let ArchCommand::LayerStack(args) = cli.arch else {
        panic!()
    };
    assert!(validate_bucket_mode(&args).is_err());
}

#[test]
fn wdl_jitter_cli_validates_ranges_and_dependencies() {
    let defaults = Cli::try_parse_from(["nnue-train", "simple"]).unwrap();
    assert_eq!(defaults.wdl_jitter_sample, 0.0);
    assert_eq!(defaults.wdl_jitter_batch, 0.0);
    assert_eq!(defaults.wdl_jitter_batch_decay, 0.0);
    assert_eq!(defaults.wdl_jitter().seed, 0);
    assert!(!defaults.wdl_jitter_cycle);
    defaults.validate_wdl_jitter().unwrap();

    for arg in [
        "--wdl-jitter-sample=-0.1",
        "--wdl-jitter-sample=NaN",
        "--wdl-jitter-batch=inf",
        "--wdl-jitter-batch=-0.1",
        "--wdl-jitter-batch-decay=-0.1",
        "--wdl-jitter-batch-decay=1",
        "--wdl-jitter-batch-decay=NaN",
        "--wdl-jitter-batch-decay=0.5",
    ] {
        let cli = Cli::try_parse_from(["nnue-train", "simple", arg]).unwrap();
        let error = cli.validate_wdl_jitter().unwrap_err();
        assert!(
            error.contains(arg.split_once('=').unwrap().0),
            "{arg}: {error}"
        );
    }
    let error = Cli::try_parse_from(["nnue-train", "simple", "--wdl-jitter-cycle"]).unwrap_err();
    assert!(error.to_string().contains("--wdl-cycle-delta"));

    for (args, flag) in [
        (&["--wdl-jitter-seed=0"][..], "--wdl-jitter-seed"),
        (&["--wdl-jitter-seed=42"][..], "--wdl-jitter-seed"),
        (
            &["--wdl-cycle-delta=0.2", "--wdl-jitter-cycle"][..],
            "--wdl-jitter-cycle",
        ),
    ] {
        let error = simple_cli(args).validate_wdl_jitter().unwrap_err();
        assert!(error.starts_with(flag), "{error}");
    }
    for std in ["--wdl-jitter-sample=0.1", "--wdl-jitter-batch=0.1"] {
        simple_cli(&[
            std,
            "--wdl-jitter-seed=0",
            "--wdl-cycle-delta=0.2",
            "--wdl-jitter-cycle",
        ])
        .validate_wdl_jitter()
        .unwrap();
    }

    let cli = Cli::try_parse_from([
        "nnue-train",
        "--wdl-jitter-sample",
        "0.1",
        "simple",
        "--wdl-jitter-batch",
        "0.15",
        "--wdl-jitter-batch-decay",
        "0.9999999999",
        "--wdl-cycle-delta",
        "0.2",
        "--wdl-jitter-cycle",
        "--wdl-jitter-seed",
        "4294967297",
    ])
    .unwrap();
    cli.validate_wdl_jitter().unwrap();
    assert!(cli.wdl_jitter_cycle);
    assert_eq!(cli.wdl_jitter().seed, 4_294_967_297);
}

#[test]
fn independent_keep_bucket_cli_validates_definition_and_rate_count() {
    let parse = |flags: &[&str]| {
        let mut argv = vec!["nnue-train", "simple"];
        argv.extend_from_slice(flags);
        Cli::try_parse_from(argv)
    };
    assert!(
        parse(&[
            "--keep-bucket-spec",
            "unknown",
            "--bucket-keep-rates",
            "1,1,1",
        ])
        .is_err()
    );
    for flags in [
        &["--keep-bucket-spec", "handmajor3"][..],
        &["--keep-progress-coeff", "progress.bin"],
        &["--monitor-keep-buckets"],
        &["--keep-num-buckets", "4", "--bucket-keep-rates", "1,1,1,1"],
        &[
            "--keep-bucket-spec",
            "handmajor3",
            "--keep-progress-coeff",
            "progress.bin",
            "--bucket-keep-rates",
            "1,1,1",
        ],
        &[
            "--keep-bucket-spec",
            "handmajor3",
            "--bucket-keep-rates",
            "1,1",
        ],
        &[
            "--keep-progress-coeff",
            "progress.bin",
            "--keep-num-buckets",
            "65",
            "--bucket-keep-rates",
            "1",
        ],
    ] {
        assert!(
            parse(flags).unwrap().validate_score_sources().is_err(),
            "{flags:?}"
        );
    }
    for flags in [
        &[
            "--keep-bucket-spec",
            "handmajor3",
            "--bucket-keep-rates",
            "1,0.2,0.3",
        ][..],
        &[
            "--keep-progress-coeff",
            "progress.bin",
            "--keep-num-buckets",
            "2",
            "--bucket-keep-rates",
            "1,0.5",
        ],
    ] {
        assert!(
            parse(flags).unwrap().validate_score_sources().is_ok(),
            "{flags:?}"
        );
    }
    let monitored = parse(&[
        "--keep-bucket-spec",
        "handmajor3",
        "--bucket-keep-rates",
        "1,0.2,0.3",
        "--monitor-keep-buckets",
    ])
    .unwrap();
    assert!(monitored.sampling().monitor_keep_buckets);
}

#[test]
fn independent_progress_bucket_cli_accepts_split_count_and_coefficient() {
    let coeff_and_rates = [
        "--keep-progress-coeff",
        "progress.bin",
        "--bucket-keep-rates",
        "1,0.5",
    ];
    let count = ["--keep-num-buckets", "2"];
    for (before, after) in [
        (coeff_and_rates.as_slice(), count.as_slice()),
        (count.as_slice(), coeff_and_rates.as_slice()),
    ] {
        let cli = Cli::try_parse_from(
            ["nnue-train"]
                .into_iter()
                .chain(before.iter().copied())
                .chain(["loader-digest", "--batches", "2"])
                .chain(after.iter().copied()),
        )
        .unwrap();
        cli.validate_score_sources().unwrap();
        assert_eq!(
            cli.sampling().keep_bucket,
            Some(nnue_train::sampling::KeepBucket::ProgressKpAbs {
                progress_coeff: "progress.bin".into(),
                num_buckets: 2,
            })
        );
    }
}

#[test]
fn independent_keep_bucket_cli_rejects_split_conflicting_definitions() {
    let spec = ["--keep-bucket-spec", "handmajor3"];
    let coeff = ["--keep-progress-coeff", "/nonexistent/progress.bin"];
    for (before, after) in [(spec, coeff), (coeff, spec)] {
        let cli = Cli::try_parse_from(
            ["nnue-train", "--bucket-keep-rates", "1,0.5,1"]
                .into_iter()
                .chain(before)
                .chain(["loader-digest", "--batches", "1"])
                .chain(after),
        )
        .unwrap();
        assert_eq!(
            cli.validate_score_sources().unwrap_err(),
            "--keep-bucket-spec conflicts with --keep-progress-coeff"
        );
    }
}

#[test]
fn lr_total_steps_validates_and_preserves_saved_horizon() {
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
    for schedule in [
        "step",
        "constant",
        "drop",
        "linear",
        "cosine",
        "exponential",
    ] {
        assert!(
            build_lr_scheduler(
                &parse(&["--lr-schedule", schedule, "--lr-total-steps", "10"]),
                None
            )
            .is_err()
        );
    }
    assert!(
        build_lr_scheduler(
            &parse(&["--lr-schedule", "one-cycle", "--lr-total-steps", "0"]),
            None
        )
        .is_err()
    );
    let cli = parse(&["--lr-schedule", "one-cycle", "--lr-total-steps", "20"]);
    let fresh = build_lr_scheduler(&cli, None).unwrap();
    assert!(fresh.to_string().contains("20 optimizer updates"));
    assert_eq!(fresh.horizon(), None);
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
fn mixing_cli_dual_label_modes_and_validation() {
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
    let cli = simple_cli(&[
        "--data",
        "main.psv",
        "--mix-data",
        "extra.psv",
        "--mix-rate",
        "0.2",
    ]);
    assert_eq!(cli.mix_sources()[0].dual_label_psv, None);
    let cli = simple_cli(&[
        "--data",
        "main.psv",
        "--mix-data",
        "extra.psv",
        "--mix-rate",
        "0.2",
        "--mix-dual-label-psv",
        "inherit",
    ]);
    assert!(
        cli.validate_score_sources()
            .unwrap_err()
            .contains("inherit requires --dual-label-psv")
    );
    let cli = simple_cli(&[
        "--data",
        "main.psv",
        "--mix-data",
        "extra.psv",
        "--mix-rate",
        "0.2",
        "--mix-data",
        "other.psv",
        "--mix-rate",
        "0.3",
        "--mix-dual-label-psv",
        "all",
    ]);
    assert!(
        cli.validate_score_sources()
            .unwrap_err()
            .contains("once per --mix-data")
    );
    let cli = simple_cli(&[
        "--data",
        "main.hcpe",
        "--mix-data",
        "extra.hcpe",
        "--mix-rate",
        "0.2",
        "--mix-dual-label-psv",
        "all",
    ]);
    assert!(
        cli.validate_score_sources()
            .unwrap_err()
            .contains("requires PSV")
    );
}

#[test]
fn wsd_builds_update_and_superbatch_schedules() {
    use crate::training::build_lr_scheduler;
    use nnue_train::schedule::{LrScheduler, LrSchedulerEnum, WsdPhases};
    let parse = |args: &[&str]| {
        Cli::try_parse_from(
            ["nnue-train", "--lr-schedule", "wsd", "--lr", "1e-3"]
                .into_iter()
                .chain(args.iter().copied())
                .chain(["layerstack"]),
        )
        .unwrap()
    };
    let recipe = [
        "--lr-warmup-pct",
        "0.05",
        "--lr-decay-pct",
        "0.45",
        "--lr-final-div-factor",
        "1e3",
    ];
    let with = |extra: &[&str]| {
        let args: Vec<&str> = recipe.iter().chain(extra).copied().collect();
        build_lr_scheduler(&parse(&args), None).unwrap()
    };
    match with(&["--lr-total-steps", "1220800"]) {
        LrSchedulerEnum::Wsd(s) => {
            assert!(s.per_update);
            assert_eq!(s.phases, WsdPhases::new(1_220_800, 0.05, 0.45));
            assert_eq!((s.phases.warmup, s.phases.decay_start), (61_040, 671_440));
            assert_eq!(s.at(61_040), 1e-3);
            assert!((s.at(1_220_799) - 1e-3 / 25e3).abs() < 1e-14);
        }
        other => panic!("expected Wsd, got {other}"),
    }
    let by_sb = with(&["--superbatches", "200"]);
    assert_eq!(by_sb.horizon(), Some(200));
    assert_eq!(by_sb.total_steps(), None);
    assert_eq!(by_sb.lr(0, 11), 1e-3);
    assert!(by_sb.to_string().contains("cosine decay from 110 to"));
    let explicit = with(&["--superbatches", "999", "--lr-final-superbatch", "600"]);
    assert_eq!(explicit.horizon(), Some(600));
    // An f32 0.45 widened to f64 is below 0.45; the boundary uses the decimal value.
    match build_lr_scheduler(
        &parse(&["--superbatches", "200", "--lr-warmup-pct", "0.45"]),
        None,
    )
    .unwrap()
    {
        LrSchedulerEnum::Wsd(s) => assert_eq!(s.phases.warmup, 90),
        other => panic!("expected Wsd, got {other}"),
    }
    for bad in [
        &["--lr-decay-pct", "1.5"][..],
        &["--lr-decay-pct=-0.1"],
        &["--lr-warmup-pct", "2"],
        &["--lr-warmup-pct", "1"],
        &["--lr-div-factor", "0.5"],
        &["--lr-final-div-factor", "0"],
        &["--lr-warmup-steps", "10"],
        &["--lr-total-steps", "0"],
    ] {
        assert!(build_lr_scheduler(&parse(bad), None).is_err(), "{bad:?}");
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
