//! board phase SIMD path 共通の precomputed table。

use shogi_format::bona_piece::PIECE_BASE;

/// `PIECE_BASE[pt][is_friend]` を `[i32; 30]` に flatten。gather lookup の
/// base ptr 用 (`pt * 2 + is_friend` を index に取る)。
pub(crate) const PIECE_BASE_FLAT: [i32; 30] = {
    let mut t = [0i32; 30];
    let mut pt = 0;
    while pt < 15 {
        t[pt * 2] = PIECE_BASE[pt][0] as i32;
        t[pt * 2 + 1] = PIECE_BASE[pt][1] as i32;
        pt += 1;
    }
    t
};

/// `sq → file-mirror した sq` の lookup (1筋 ↔ 9筋、段は不変)。
pub(crate) const MIRRORED_SQ: [i32; 81] = {
    let mut t = [0i32; 81];
    let mut i = 0;
    while i < 81 {
        let file = i / 9;
        let rank = i % 9;
        let mirrored_file = 8 - file;
        t[i] = (mirrored_file * 9 + rank) as i32;
        i += 1;
    }
    t
};
