//! host helper の単体テスト (GPU 非依存)。
//!
//! host loop の純粋ロジック (Batch builder / PSV reader / GameIterator /
//! progress.bin I/O) のみを検証する。
//!
//! ## 使う test fixture
//!
//! - `crates/shogi-format/tests/data/sample.psv` (100 records、PSV smoke 用に
//!   vendor した先頭 4000 bytes)

use std::path::PathBuf;

use progress_kpabs_train::host::MAX_INDS_PER_POS;
use progress_kpabs_train::host::batch::Batch;
use progress_kpabs_train::host::games::{GameIterator, PackCursor};
use progress_kpabs_train::host::progress_bin::{read_progress_bin, write_progress_bin};
use shogi_features::SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS;

fn sample_psv_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv")
}

#[test]
fn game_iterator_splits_on_equal_ply_boundary() {
    // `cur_ply <= prev` を境界とするため、ply が等しい場合も新ゲーム先頭に
    // なる (例: 1 局を 50 手目で打ち切って次局も 50 手目から始まるような edge
    // ケース)。本テストは sample.psv の先頭 1 record と重複した PSV を合成
    // して、ply == prev の境界が正しく分割されることを確認する。
    let path = sample_psv_path();
    let mut cursor = PackCursor::open(&path).expect("open");
    let r0 = cursor.next_psv().expect("read").expect("Some");
    let r1 = cursor.next_psv().expect("read").expect("Some");

    // 一時 PSV ファイルを作って [r0, r0_dup_with_same_ply] を流し込む。
    // r0_dup は r0 そのまま (game_ply は同じ) — つまり境界の == 条件をテスト。
    let dir = tempdir();
    let synthetic = dir.join("synthetic_equal_ply.psv");
    let mut bytes = Vec::with_capacity(80);
    bytes.extend_from_slice(r0.as_bytes());
    bytes.extend_from_slice(r1.as_bytes()); // ply は r0 より大きいはず → 同ゲーム
    bytes.extend_from_slice(r0.as_bytes()); // ply == r0 だが r1 直後 → 新ゲーム想定
    std::fs::write(&synthetic, &bytes).expect("write");

    let cursor = PackCursor::open(&synthetic).expect("open synthetic");
    let mut gi = GameIterator::new(cursor);
    let first = gi.next_game().expect("next").expect("first");
    let second = gi.next_game().expect("next").expect("second");
    assert_eq!(first.len(), 2, "前ゲームは r0+r1 の 2 records");
    assert_eq!(
        second.len(),
        1,
        "後ゲームは ply == r0_ply で先頭の 1 record"
    );
    assert_eq!(
        second[0].game_ply(),
        r0.game_ply(),
        "境界 ply は r0 と等しい"
    );
}

#[test]
fn batch_targets_and_norm_are_per_game() {
    let cursor = PackCursor::open(&sample_psv_path()).expect("open");
    let mut gi = GameIterator::new(cursor);
    let game = gi.next_game().expect("next").expect("first");
    let mut batch = Batch::new();
    let mut scratch = Vec::new();
    batch.push_game(&game[..5], &mut scratch);
    batch.push_game(&game[..3], &mut scratch);
    batch.finalize();

    assert_eq!(
        batch.targets,
        [0.0_f32, 0.25, 0.5, 0.75, 1.0, 0.0, 0.5, 1.0]
    );
    assert_eq!(batch.indices.len(), 8 * MAX_INDS_PER_POS);
    for (i, &norm) in batch.per_pos_norm.iter().enumerate() {
        let expected = if i < 5 { 1.0 / 10.0 } else { 1.0 / 6.0 };
        assert!((norm - expected).abs() < 1e-7, "per_pos_norm[{i}] = {norm}");
    }
}

#[test]
fn progress_bin_round_trips_and_rejects_truncation() {
    let dir = tempdir();
    let path = dir.join("progress.bin");

    let mut weights = vec![0.0_f32; SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS];
    weights[0] = 1.5;
    weights[100] = -2.25;
    weights[SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS - 1] = 3.125;
    write_progress_bin(&path, &weights).expect("write");
    let bytes = std::fs::read(&path).expect("read bytes");
    assert_eq!(bytes.len(), 1_003_104);
    assert_eq!(bytes[..8], 1.5_f64.to_le_bytes());
    assert_eq!(read_progress_bin(&path).expect("read"), weights);

    std::fs::write(&path, &bytes[..bytes.len() - 8]).expect("truncate");
    let err = read_progress_bin(&path).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

/// 一時ディレクトリ helper (tempfile crate の dep を避けるため最小実装)。
fn tempdir() -> PathBuf {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("tatara-host-smoke-{pid}-{nanos}"));
    std::fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}
