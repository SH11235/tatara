//! 対称 threat pair の静的分類器。
//!
//! Threat 特徴量は各 directed edge `attacker → target` を 1 feature として emit
//! する。ある edge の逆向き edge (`target → attacker`) が「この edge が active な
//! 全局面で必ず active」なら、片側は情報を捨てずに落とせる (mutual-implication
//! による削減)。本 module はその判定を占有非依存の純関数として与える:
//!
//! - [`is_necessarily_mutual`]: 逆向き edge が常に共 active か。
//! - [`is_canonical_dead`]: mutual pair のうち視点非依存の canonical 規則で
//!   「落とす側」か。
//!
//! [`for_each_active_threat_edge`] は 1 局面の active directed edge を raw (視点
//! 非依存) な [`RawThreatEdge`] として列挙する ([`crate::threat::ThreatIndexer`]
//! の index 列挙と同じ駒ループ・利き列挙を使うが、index / profile 除外・HM
//! 正規化は挟まない)。

use shogi_format::ShogiBoard;
use shogi_format::types::{Color, Square};

use crate::ThreatProfile;
use crate::threat::{Occupied, ThreatClass, empty_board_attacks, for_each_attack};

/// 1 つの active threat edge を raw (視点非依存) 座標・色で表す。
///
/// index 空間の正規化 (perspective swap / HM mirror) を掛ける前の生データ。
/// canonical 分類が両視点で一致するために、判定はこの raw 表現の上で行う。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawThreatEdge {
    /// 攻め手の class。
    pub attacker_class: ThreatClass,
    /// 攻め手の実際の色 (盤上の所有者)。
    pub attacker_color: Color,
    /// 攻め手のマス (raw)。
    pub from_sq: Square,
    /// 攻められている駒の class。
    pub attacked_class: ThreatClass,
    /// 攻められている駒の実際の色 (盤上の所有者)。
    pub target_color: Color,
    /// 攻められている駒のマス (raw)。
    pub to_sq: Square,
}

/// この edge の逆向き edge (`target → attacker`) が、この edge が active な全局面で
/// 必ず active か。
///
/// active な edge は from→to の直線区間が空であることを含意する (slider の
/// attacker は最初の遮蔽駒 = `to_sq` で止まり、step 駒は隣接する)。逆向き edge は
/// `attacked_class` の駒が `to_sq` から `from_sq` を攻撃するもので、同じ区間が空
/// なので「実盤面で届く」⇔「空盤面で届く」(slider は `from_sq` を最初の遮蔽駒と
/// して掴み、step 駒の到達は占有非依存)。方向性駒 (歩・香・桂・銀・GoldLike) は
/// 色で利き向きが変わるため、逆向き ray の向きは target 自身の色で決める。攻め手
/// 側の class / 色 / マスは判定に不要 (逆向きの到達可否のみで決まる)。
pub fn is_necessarily_mutual(edge: &RawThreatEdge) -> bool {
    empty_board_attacks(
        edge.attacked_class,
        edge.target_color,
        edge.to_sq,
        edge.from_sq,
    )
}

/// `full-symdedup` では異なる class の相互利きだけを対象にする。
pub fn is_canonical_dead(edge: &RawThreatEdge) -> bool {
    ThreatProfile::FullSymDedup.drops_edge(edge)
}

/// 筋、段の順に中央からの距離を比較する。左右反転と180度回転で値が変わらない。
fn center_key(sq: Square) -> (u8, u8) {
    (sq.file().abs_diff(4), sq.rank().abs_diff(4))
}

impl ThreatProfile {
    /// 対称重複除去で落とす active edge か。class の小さい側を落とし、
    /// 中央距離を使う profile は同 class でも中央距離の小さい側を落とす。
    /// 同順位なら両方向を残す。pair 自体の除外は `is_excluded` で扱う。
    #[inline]
    pub fn drops_edge(self, edge: &RawThreatEdge) -> bool {
        if !self.drops_canonical_dead() {
            return false;
        }
        let drop_direction = (edge.attacker_class as u8) < (edge.attacked_class as u8)
            || (matches!(
                self,
                Self::CenterSymDedup | Self::CompactSymDedup | Self::CompactDirect
            ) && edge.attacker_class == edge.attacked_class
                && center_key(edge.from_sq) < center_key(edge.to_sq));
        drop_direction && is_necessarily_mutual(edge)
    }
}

/// 1 局面の active directed threat edge を raw 表現で 1 つずつ `f` へ渡す。
///
/// King / None を端点に持つ edge は threat に含めない ([`ThreatClass::from_piece_type`]
/// が None を返す)。index 列挙と違い profile 除外・HM 正規化・玉位置の妥当性検査は
/// 挟まない (edge の active 判定自体は玉位置に依らないため)。slider は [`Occupied`]
/// で遮蔽され、遮蔽マス自体は攻撃対象として emit される。
pub fn for_each_active_threat_edge<F: FnMut(&RawThreatEdge)>(board: &ShogiBoard, mut f: F) {
    let occ = Occupied::from_board(board);
    for sq_raw in 0..81u8 {
        let from_sq = Square(sq_raw);
        let attacker = board.piece_on(from_sq);
        if attacker.is_none() {
            continue;
        }
        let Some(attacker_class) = ThreatClass::from_piece_type(attacker.piece_type) else {
            continue;
        };
        let attacker_color = attacker.color;
        for_each_attack(
            attacker.piece_type,
            attacker_color,
            from_sq,
            &occ,
            |to_sq| {
                let target = board.piece_on(to_sq);
                if target.is_none() {
                    return;
                }
                let Some(attacked_class) = ThreatClass::from_piece_type(target.piece_type) else {
                    return;
                };
                f(&RawThreatEdge {
                    attacker_class,
                    attacker_color,
                    from_sq,
                    attacked_class,
                    target_color: target.color,
                    to_sq,
                });
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_format::types::{Piece, PieceType};

    /// 玉だけ置いた空盤面 (edge 列挙は玉位置に依らないので分類の単体検証に十分)。
    fn bare_board() -> ShogiBoard {
        let mut board = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(4, 8),
            white_king_sq: Square::new(4, 0),
            ..Default::default()
        };
        board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
        board
    }

    fn put(board: &mut ShogiBoard, file: u8, rank: u8, color: Color, pt: PieceType) -> Square {
        let sq = Square::new(file, rank);
        board.board[sq.index()] = Piece::new(color, pt);
        sq
    }

    #[test]
    fn center_symdedup_keeps_outer_gold_under_mirror_and_rotation() {
        let profile = ThreatProfile::CenterSymDedup;
        for (outer, inner, color) in [
            (Square::new(2, 1), Square::new(3, 1), Color::Black),
            (Square::new(6, 1), Square::new(5, 1), Color::Black),
            (Square::new(6, 7), Square::new(5, 7), Color::White),
            (Square::new(2, 1), Square::new(2, 2), Color::Black),
        ] {
            let mut board = bare_board();
            for sq in [outer, inner] {
                put(&mut board, sq.file(), sq.rank(), color, PieceType::Gold);
            }
            let mut kept = Vec::new();
            for_each_active_threat_edge(&board, |edge| {
                assert!(!is_canonical_dead(edge));
                if !profile.drops_edge(edge) {
                    kept.push((edge.from_sq, edge.to_sq));
                }
            });
            assert_eq!(kept, [(outer, inner)]);
        }
    }

    #[test]
    fn center_symdedup_preserves_ties_and_one_way_edges() {
        let profile = ThreatProfile::CenterSymDedup;
        let mut board = bare_board();
        put(&mut board, 3, 4, Color::Black, PieceType::Rook);
        put(&mut board, 5, 4, Color::White, PieceType::Rook);
        put(&mut board, 1, 2, Color::Black, PieceType::Pawn);
        put(&mut board, 1, 1, Color::Black, PieceType::Pawn);
        let mut count = 0;
        for_each_active_threat_edge(&board, |edge| {
            assert!(!profile.drops_edge(edge));
            count += 1;
        });
        assert_eq!(count, 3);
    }

    #[test]
    fn dead_edges_have_an_active_surviving_reverse_of_another_class() {
        let mut diagonal = bare_board();
        // 角と馬は常に相互、角と竜は隣接した斜めだけが相互。
        for (file, rank, color, pt) in [
            (2, 4, Color::Black, PieceType::Bishop),
            (5, 7, Color::White, PieceType::Horse),
            (6, 1, Color::Black, PieceType::Bishop),
            (7, 2, Color::White, PieceType::Dragon),
            (1, 0, Color::Black, PieceType::Bishop),
            (3, 2, Color::White, PieceType::Dragon),
        ] {
            put(&mut diagonal, file, rank, color, pt);
        }
        let samples = include_bytes!("../../shogi-format/tests/data/sample.psv")
            .chunks_exact(40)
            .map(|bytes| {
                let mut record = shogi_format::PackedSfenValue::default();
                record.as_bytes_mut().copy_from_slice(bytes);
                record.decode()
            });
        for (i, board) in std::iter::once(diagonal).chain(samples).enumerate() {
            let mut edges = std::collections::HashMap::new();
            for_each_active_threat_edge(&board, |e| {
                let dead = is_canonical_dead(e);
                assert!(!dead || e.attacker_class != e.attacked_class);
                edges.insert((e.from_sq.0, e.to_sq.0), dead);
            });
            for (&(from, to), &dead) in &edges {
                if dead {
                    assert_eq!(edges.get(&(to, from)), Some(&false), "{from}->{to}");
                }
            }
            if i == 0 {
                assert_eq!(edges.values().filter(|&&dead| dead).count(), 2);
            }
        }
    }
}
