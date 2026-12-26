use std::{path::Path, process::Command};

#[test]
fn loader_digest_matches_known_stream_and_changes_only_with_an_active_filter() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let digest = |options: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_nnue-train"))
            .args(["loader-digest", "--batch-size", "16", "--batches", "8"])
            .arg("--data")
            .arg(&data)
            .args(options)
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
            .unwrap()
            .to_owned()
    };
    let original = digest(&[]);
    assert_eq!(
        original,
        "digest=f6477a322d081471f06e5c18ee5764aabad339bb7edb0918964b3a1d7224904f batches=8 positions=128"
    );
    assert_eq!(
        digest(&["--decided-score", "1000", "--decided-accept", "1"]),
        original
    );
    assert_ne!(
        digest(&[
            "--decided-score",
            "1000",
            "--decided-accept",
            "0.3",
            "--skip-seed",
            "42",
        ]),
        original
    );
}

#[test]
fn in_check_masks_written_by_the_subcommand_keep_the_stream() {
    let data = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let mask = Path::new(env!("CARGO_TARGET_TMPDIR")).join("sample.check.bits");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_nnue-train"))
            .arg("--data")
            .arg(&data)
            .args(args)
            .output()
            .unwrap()
    };
    let mask = mask.to_str().unwrap();
    let written = run(&["in-check-mask", "--mask-output", mask]);
    assert!(
        written.status.success(),
        "{}",
        String::from_utf8_lossy(&written.stderr)
    );
    let mix = [
        "--mix-data",
        data.to_str().unwrap(),
        "--mix-rate",
        "0.4",
        "--batch-size",
        "16",
    ];
    let digest = |options: &[&str]| {
        let args = [&mix, options, &["loader-digest", "--batches", "8"]].concat();
        let output = run(&args);
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        let digest = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find(|line| line.starts_with("digest="))
            .map(str::to_owned);
        digest.ok_or(stderr)
    };
    let decoded = digest(&["--skip-in-check"]).unwrap();
    assert_ne!(decoded, digest(&[]).unwrap());
    for mix_mask in ["none", mask] {
        let options = [
            "--skip-in-check",
            "--in-check-mask",
            mask,
            "--mix-in-check-mask",
            mix_mask,
        ];
        assert_eq!(digest(&options).unwrap(), decoded);
    }
    let error = digest(&["--in-check-mask", mask]).unwrap_err();
    assert!(error.contains("require --skip-in-check"), "{error}");
}
