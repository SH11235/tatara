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
