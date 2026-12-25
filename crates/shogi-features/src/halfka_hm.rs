//! HalfKA_hm (Half-Mirror) 特徴量。
//!
//! NNUE 1536-16-32 trainer の入力特徴量で、PackedSfenValue から
//! `(stm_idx, nstm_idx)` の sparse index ペア (1 局面あたり最大 40 個) を抽出する。
//!
//! ## 仕様
//!
//! - キングバケット: 45 (Half-Mirror、5 筋 × 9 段)
//! - 駒入力数: 1629 (盤上駒 + 手駒、敵王を先手王平面に畳んだ後の上限)
//! - 総入力次元: `45 * 1629 = 73_305`
//! - 最大 active 特徴数: 40 (盤上駒 + 手駒 = 合法局面の駒総数固定 40)
//! - nnue-pytorch 互換 hash: `FEATURE_HASH_HM_V2 = 0x7f134cb8` (HalfKA_hm_v2)

use shogi_format::bona_piece::{E_KING, F_KING, FE_HAND_END};
use shogi_format::types::{BOARD_PIECE_TYPES, Color, HAND_PIECE_TYPES, Piece, Square};
use shogi_format::{BonaPiece, PackedSfenValue, ShogiBoard};

// =============================================================================
// 定数
// =============================================================================

/// nnue-pytorch 互換の特徴量 hash 値 (HalfKA_hm_v2)。
pub const FEATURE_HASH_HM_V2: u32 = 0x7f134cb8;

/// キングバケット数 (Half-Mirror: 5 筋 × 9 段)。
pub const NUM_KING_BUCKETS: usize = 45;

/// 駒入力数 (BonaPiece の最大値、敵王を先手王平面に畳んだ後)。
pub const PIECE_INPUTS: usize = 1629;

/// HalfKA_hm の総入力次元 (`NUM_KING_BUCKETS * PIECE_INPUTS = 73_305`)。
pub const HALFKA_HM_DIMENSIONS: usize = NUM_KING_BUCKETS * PIECE_INPUTS;

/// 最大 active 特徴数 (盤上駒 + 手駒 = 40、合法局面で固定)。
pub const MAX_ACTIVE_FEATURES: usize = 40;

/// `HALFKA_HM_DIMENSIONS` の長い名前 alias (`shogi-features` lib top-level
/// re-export 経由で参照する callsite 用)。
pub const SHOGI_HALFKA_HM_NUM_FEATURES: usize = HALFKA_HM_DIMENSIONS;

/// `MAX_ACTIVE_FEATURES` の長い名前 alias。
pub const SHOGI_HALFKA_HM_NUM_ACTIVE_INDICES: usize = MAX_ACTIVE_FEATURES;

// =============================================================================
// ShogiHalfKA_hm 特徴量型
// =============================================================================

/// ShogiHalfKA_hm 特徴量。
///
/// King × Piece の half-mirror encoding (`HALFKA_HM_DIMENSIONS = 73_305`)。
/// coalesce 済みモデル専用 (Factorization の重みは Base 側に畳み込み済み)。
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ShogiHalfKA_hm;

impl ShogiHalfKA_hm {
    /// 特徴量の総次元数 (`HALFKA_HM_DIMENSIONS = 73_305`)。
    pub const fn num_inputs(&self) -> usize {
        HALFKA_HM_DIMENSIONS
    }

    /// 同時に active になる最大特徴数 (盤上駒 + 手駒 = 40)。
    pub const fn max_active(&self) -> usize {
        MAX_ACTIVE_FEATURES
    }

    /// 特徴量インデックスを callback 形式で列挙。
    ///
    /// 各駒について `(stm_idx, nstm_idx)` の 2 視点を `f` に渡す。
    /// 片玉 / 詰将棋データ (玉位置が `Square::NONE`) は何も emit しない。
    pub fn map_features<F: FnMut(usize, usize)>(&self, pos: &PackedSfenValue, f: F) {
        let board = pos.decode();
        map_halfka_features(&board, f);
    }

    /// `map_features` の **decode 済み `ShogiBoard` を直接受ける** 版。
    ///
    /// dataloader が 1 局面につき `PackedSfenValue::decode()` を 1 回だけ呼んで
    /// その `ShogiBoard` を HalfKA_hm 特徴抽出と progresskpabs bucket 計算の
    /// 両方で使い回すための入口 (`pos.decode()` を呼ぶ `map_features` と完全に
    /// 同じインデックスを emit する)。
    pub fn map_features_board<F: FnMut(usize, usize)>(&self, board: &ShogiBoard, f: F) {
        map_halfka_features(board, f);
    }

    /// 特徴量インデックスを `Vec<(stm_idx, nstm_idx)>` として収集。
    ///
    /// dataloader / smoke test 用の便利 API (`map_features` の Vec 化)。
    /// 容量は `MAX_ACTIVE_FEATURES` で事前確保する。
    pub fn collect_active_indices(&self, pos: &PackedSfenValue) -> Vec<(usize, usize)> {
        let mut out = Vec::with_capacity(MAX_ACTIVE_FEATURES);
        self.map_features(pos, |stm, nstm| out.push((stm, nstm)));
        out
    }

    /// 短縮名 (nnue-pytorch 互換)。
    pub fn shorthand() -> &'static str {
        "shogi-73305x45hm"
    }

    /// 説明文。
    pub fn description() -> &'static str {
        "Shogi HalfKA_hm: 45 king buckets (half-mirrored), 1629 piece inputs"
    }
}

// =============================================================================
// HalfKA_hm 特徴量計算
// =============================================================================

/// HalfKA_hm 特徴量インデックスを列挙。
///
/// stm (side-to-move) 視点と nstm (not-side-to-move) 視点の両方を返す。
/// 片玉 / 詰将棋データ (玉位置が `Square::NONE`) の場合は何もしない。
fn map_halfka_features<F: FnMut(usize, usize)>(board: &ShogiBoard, mut f: F) {
    let stm = board.side_to_move;
    let nstm = stm.opponent();

    // 玉位置の妥当性チェック (Square::NONE = 81 は「玉なし」)。
    let stm_king_sq = board.king_square(stm);
    let nstm_king_sq = board.king_square(nstm);
    if !stm_king_sq.is_valid() || !nstm_king_sq.is_valid() {
        return;
    }

    // STM 視点での king bucket / half-mirror flag。
    let stm_kb = king_bucket(stm_king_sq, stm);
    let stm_hm = is_hm_mirror(stm_king_sq, stm);

    // NSTM 視点での king bucket / half-mirror flag。
    let nstm_kb = king_bucket(nstm_king_sq, nstm);
    let nstm_hm = is_hm_mirror(nstm_king_sq, nstm);

    // 盤上の駒 (玉以外)。
    for &pt in &BOARD_PIECE_TYPES {
        for color in [Color::Black, Color::White] {
            for sq in board.pieces(color, pt) {
                let piece = Piece::new(color, pt);
                let stm_bp = BonaPiece::from_piece_square(piece, sq, stm);
                let stm_packed = pack_bonapiece(stm_bp, stm_hm);
                let stm_idx = halfka_index(stm_kb, stm_packed);

                let nstm_bp = BonaPiece::from_piece_square(piece, sq, nstm);
                let nstm_packed = pack_bonapiece(nstm_bp, nstm_hm);
                let nstm_idx = halfka_index(nstm_kb, nstm_packed);

                f(stm_idx, nstm_idx);
            }
        }
    }

    // 両方の玉の特徴量 (自玉 / 敵玉 を STM / NSTM 両視点で)。
    {
        let stm_king_sq_idx = if stm == Color::Black {
            stm_king_sq.index()
        } else {
            stm_king_sq.inverse().index()
        };
        let stm_friend_king_bp = king_bonapiece(stm_king_sq_idx, true);
        let stm_friend_packed = pack_bonapiece(stm_friend_king_bp, stm_hm);
        let stm_friend_idx = halfka_index(stm_kb, stm_friend_packed);

        let nstm_king_sq_for_stm = if stm == Color::Black {
            nstm_king_sq.index()
        } else {
            nstm_king_sq.inverse().index()
        };
        let stm_enemy_king_bp = king_bonapiece(nstm_king_sq_for_stm, false);
        let stm_enemy_packed = pack_bonapiece(stm_enemy_king_bp, stm_hm);
        let stm_enemy_idx = halfka_index(stm_kb, stm_enemy_packed);

        let nstm_king_sq_idx = if nstm == Color::Black {
            nstm_king_sq.index()
        } else {
            nstm_king_sq.inverse().index()
        };
        let nstm_friend_king_bp = king_bonapiece(nstm_king_sq_idx, true);
        let nstm_friend_packed = pack_bonapiece(nstm_friend_king_bp, nstm_hm);
        let nstm_friend_idx = halfka_index(nstm_kb, nstm_friend_packed);

        let stm_king_sq_for_nstm = if nstm == Color::Black {
            stm_king_sq.index()
        } else {
            stm_king_sq.inverse().index()
        };
        let nstm_enemy_king_bp = king_bonapiece(stm_king_sq_for_nstm, false);
        let nstm_enemy_packed = pack_bonapiece(nstm_enemy_king_bp, nstm_hm);
        let nstm_enemy_idx = halfka_index(nstm_kb, nstm_enemy_packed);

        f(stm_friend_idx, nstm_friend_idx);
        f(stm_enemy_idx, nstm_enemy_idx);
    }

    // 手駒の特徴量。
    for owner in [Color::Black, Color::White] {
        for &pt in &HAND_PIECE_TYPES {
            let count = board.hand(owner).count(pt);
            if count == 0 {
                continue;
            }

            for i in 1..=count {
                let stm_bp = BonaPiece::from_hand_piece(stm, owner, pt, i);
                if stm_bp != BonaPiece::ZERO {
                    let stm_packed = pack_bonapiece(stm_bp, stm_hm);
                    let stm_idx = halfka_index(stm_kb, stm_packed);

                    let nstm_bp = BonaPiece::from_hand_piece(nstm, owner, pt, i);
                    let nstm_packed = pack_bonapiece(nstm_bp, nstm_hm);
                    let nstm_idx = halfka_index(nstm_kb, nstm_packed);

                    f(stm_idx, nstm_idx);
                }
            }
        }
    }
}

// =============================================================================
// キングバケット計算
// =============================================================================

/// キングバケットを計算 (Half-Mirror)。
///
/// 玉位置を 45 バケット (5 筋 × 9 段) に圧縮。
/// 6 筋以降 (file >= 5) は左右反転して 1-5 筋にマッピング。
///
/// 計算式: `bucket = file_m * NUM_RANKS + rank` (file-major)。
#[inline]
pub(crate) fn king_bucket(ksq: Square, perspective: Color) -> usize {
    // 視点に応じてマスを変換 (後手視点では盤面を 180 度回転)。
    let sq = if perspective == Color::Black {
        ksq
    } else {
        ksq.inverse()
    };

    let file = sq.file() as usize;
    let rank = sq.rank() as usize;

    // Half-mirror: 6 筋以降は反転 (5,6,7,8 → 3,2,1,0)。
    let file_m = if file >= 5 { 8 - file } else { file };

    file_m * 9 + rank
}

/// Half-Mirror が必要かどうかを判定 (玉ファイルが 5 以上)。
#[inline]
pub(crate) fn is_hm_mirror(ksq: Square, perspective: Color) -> bool {
    let sq = if perspective == Color::Black {
        ksq
    } else {
        ksq.inverse()
    };
    sq.file() as usize >= 5
}

// =============================================================================
// BonaPiece パッキング
// =============================================================================

/// BonaPiece を HalfKA_hm 用にパック。
///
/// 1. 手駒 (`< FE_HAND_END`): そのまま
/// 2. 盤上駒 (`>= FE_HAND_END`): `hm_mirror` のときマス目を file-mirror
/// 3. 敵王 (`>= E_KING`): -81 して f_king 平面に揃える
#[inline]
pub(crate) fn pack_bonapiece(bp: BonaPiece, hm_mirror: bool) -> usize {
    let mut pp = bp.value() as usize;

    if hm_mirror && pp >= FE_HAND_END {
        // 盤上駒の layout: `FE_HAND_END + piece_index * 81 + sq`。
        let rel = pp - FE_HAND_END;
        let piece_index = rel / 81;
        let sq = rel % 81;

        // file のみミラー (1 筋 ↔ 9 筋)、rank はそのまま。
        let file = sq / 9;
        let rank = sq % 9;
        let mirrored_file = 8 - file;
        let mirrored_sq = mirrored_file * 9 + rank;

        pp = FE_HAND_END + piece_index * 81 + mirrored_sq;
    }

    // 敵王を先手王平面にパック。
    if pp >= E_KING as usize {
        pp -= 81;
    }

    pp
}

/// 玉の BonaPiece を生成 (HalfKA_hm では両玉を特徴量に含める)。
#[inline]
pub(crate) fn king_bonapiece(sq_index: usize, is_friend: bool) -> BonaPiece {
    let base = if is_friend { F_KING } else { E_KING };
    BonaPiece::new((base as usize + sq_index) as u16)
}

/// HalfKA_hm の特徴インデックスを計算 (`kb * PIECE_INPUTS + packed_bp`)。
#[inline]
pub(crate) fn halfka_index(kb: usize, packed_bp: usize) -> usize {
    kb * PIECE_INPUTS + packed_bp
}
