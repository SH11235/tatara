use std::{path::Path, process::Command};

#[test]
fn decided_loader_digest_records_settings_and_preserves_disabled_stream() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let run = |before: &[&str], after: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_nnue-train"))
            .args(before)
            .args([
                "loader-digest",
                "--batch-size",
                "16",
                "--batches",
                "8",
                "--data",
            ])
            .arg(&data)
            .args(after)
            .output()
            .unwrap()
    };
    for (options, missing_or_invalid) in [
        (&["--decided-score", "1000"][..], "--decided-accept"),
        (&["--decided-accept", "0.3"][..], "--decided-score"),
        (
            &["--decided-score=-1", "--decided-accept", "0.3"][..],
            "--decided-score",
        ),
        (
            &["--decided-score", "0", "--decided-accept", "0.3"][..],
            "--decided-score",
        ),
        (
            &["--decided-score", "32769", "--decided-accept", "0.3"][..],
            "--decided-score",
        ),
        (
            &["--decided-score", "1000", "--decided-accept", "NaN"][..],
            "--decided-accept",
        ),
        (
            &["--decided-score", "1000", "--decided-accept", "1.1"][..],
            "--decided-accept",
        ),
    ] {
        let output = run(&[], options);
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(missing_or_invalid), "{stderr}");
    }
    let digest = |before: &[&str], after: &[&str], settings: Option<&str>| {
        let output = run(before, after);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert_eq!(
            stdout
                .lines()
                .find(|line| line.starts_with("[digest] decided_score=")),
            settings,
        );
        stdout
            .lines()
            .find(|line| line.starts_with("digest="))
            .unwrap()
            .to_owned()
    };
    let original = digest(&[], &[], None);
    assert_eq!(
        original,
        "digest=f6477a322d081471f06e5c18ee5764aabad339bb7edb0918964b3a1d7224904f batches=8 positions=128"
    );
    for (score, accept) in [("32768", "0"), ("1000", "1")] {
        assert_eq!(
            digest(
                &[],
                &["--decided-score", score, "--decided-accept", accept],
                Some(&format!(
                    "[digest] decided_score={score} decided_accept={accept}"
                ))
            ),
            original
        );
    }
    let score = ["--decided-score", "1000"];
    let accept = ["--decided-accept", "0.3", "--skip-seed", "42"];
    let settings = Some("[digest] decided_score=1000 decided_accept=0.3");
    let first = digest(&[], &[score.as_slice(), &accept].concat(), settings);
    assert_eq!(first, digest(&score, &accept, settings));
    assert_eq!(first, digest(&accept, &score, settings));
    assert_ne!(first, original);
}

#[test]
fn wld_loader_digest_validates_and_records_sampling_without_changing_the_default() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let run = |data: Option<&Path>, before: &[&str], after: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_nnue-train"));
        command
            .args(before)
            .args(["loader-digest", "--batch-size", "16", "--batches", "8"]);
        if let Some(data) = data {
            command.arg("--data").arg(data);
        }
        command.args(after).output().unwrap()
    };
    for (input, options, expected) in [
        (None, &[][..], "--data"),
        (Some(Path::new("sample.hcpe")), &[][..], "requires PSV"),
        (
            Some(data.as_path()),
            &["--wrm-target-offset=NaN"][..],
            "--wrm-target-offset",
        ),
        (
            Some(data.as_path()),
            &["--wrm-target-scaling=0"][..],
            "--wrm-target-scaling",
        ),
        (
            Some(data.as_path()),
            &["--wrm-target-scaling=inf"][..],
            "--wrm-target-scaling",
        ),
    ] {
        let output = run(input, &["--wld-skip"], options);
        assert!(!output.status.success());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(stderr.contains(expected), "{stderr}");
    }

    let digest_output = |before: &[&str], after: &[&str]| {
        let output = run(Some(&data), before, after);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        if before.contains(&"--wld-skip") || after.contains(&"--wld-skip") {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("wld_kept=") && stderr.contains("wld_skipped="),
                "{stderr}"
            );
        }
        String::from_utf8(output.stdout).unwrap()
    };
    let original = digest_output(&[], &[]);
    assert_eq!(
        original.lines().last().unwrap(),
        "digest=f6477a322d081471f06e5c18ee5764aabad339bb7edb0918964b3a1d7224904f batches=8 positions=128"
    );
    assert!(!original.contains("wld_skip"));
    assert_eq!(
        original,
        digest_output(
            &[],
            &["--wrm-target-offset=190", "--wrm-target-scaling=260"]
        )
    );

    let tuning = [
        "--wrm-target-offset=190",
        "--wrm-target-scaling=260",
        "--skip-seed=42",
    ];
    let filtered = digest_output(&["--wld-skip"], &tuning);
    assert!(
        filtered.contains("[digest] wld_skip=true wrm_target_offset=190 wrm_target_scaling=260")
    );
    assert_ne!(original.lines().last(), filtered.lines().last());
    assert_eq!(filtered, digest_output(&tuning, &["--wld-skip"]));
}

#[test]
fn split_keep_bucket_options_preserve_loader_digest_and_monitoring() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let run = |before: &[&str], after: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-train"))
            .args(before)
            .args([
                "loader-digest",
                "--batches",
                "2",
                "--batch-size",
                "16",
                "--data",
            ])
            .arg(&data)
            .args(after)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        output
    };
    let rates = ["--bucket-keep-rates", "1,1,1"];
    let spec_and_monitor = ["--keep-bucket-spec", "handmajor3", "--monitor-keep-buckets"];
    let together = run(&[], &[rates.as_slice(), &spec_and_monitor].concat());
    for (before, after) in [
        (rates.as_slice(), spec_and_monitor.as_slice()),
        (spec_and_monitor.as_slice(), rates.as_slice()),
    ] {
        let split = run(before, after);
        assert_eq!(split.stdout, together.stdout);
        assert_eq!(split.stderr, together.stderr);
    }
}

#[test]
fn mixed_loader_digest_distinguishes_inherited_bucket_rates_from_overrides() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let digest = |rates, clamp, override_args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-train"))
            .args(["loader-digest", "--data"])
            .arg(&data)
            .arg("--mix-data")
            .arg(&data)
            .args([
                "--batch-size",
                "16",
                "--batches",
                "8",
                "--keep-bucket-spec",
                "handmajor3",
                "--bucket-keep-rates",
                rates,
                "--mix-rate",
                "0.2",
                "--mix-score-drop-abs",
                "32000",
                "--mix-score-clamp-abs",
                clamp,
            ])
            .args(override_args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find(|line| line.starts_with("digest="))
            .expect("digest line")
            .to_owned()
    };

    let inherited = digest("0.5,0.5,0.5", "5", &[]);
    assert_eq!(
        inherited,
        digest("0.5,0.5,0.5", "5", &["--mix-keep-rate", "inherit"])
    );
    assert_eq!(
        inherited,
        digest("0.5,0.5,0.5", "5", &["--mix-dual-label-psv", "none"])
    );
    assert_ne!(
        inherited,
        digest("0.5,0.5,0.5", "5", &["--mix-keep-rate", "1"])
    );
    assert_ne!(inherited, digest("0.5,0.5,0.5", "1", &[]));
    assert_eq!(
        digest("1,1,1", "5", &[]),
        digest("1,1,1", "5", &["--mix-keep-rate", "1"])
    );
}
