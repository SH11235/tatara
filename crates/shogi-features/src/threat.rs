//! Threat sparse 特徴量の index 算出。
//!
//! Threat 特徴量は「ある駒が別の駒に利いている」関係を
//! `attacker_class × attacked_class × 盤上関係` で表す sparse 特徴量。両視点の同時列挙では、
//! 座標 ray-walk の順序と遮蔽時の飛び先を空盤面から事前計算する。
//!
//! index の構成:
//!
//! ```text
//! threat_index =
//!     pair_base[attacker_side][attacker_class][attacked_side][attacked_class]
//!   + from_offset[attack_pattern][from_sq_n]
//!   + attack_order[attack_pattern][from_sq_n][to_sq_n]
//! ```
//!
//! `from_offset` / `attack_order` は空盤面利きから事前計算する index 算出用の
//! table であり movegen ではない。`pair_base` は [`ThreatProfile`] ごとに除外
//! pair を sentinel skip + prefix-sum で詰め直して構築する。マス座標は
//! 視点変換後に compact-direct 以外で HM mirror を適用し、両視点で別 index を
//! 出す。index の式と、full・same-class・same-class-major-pawn・cross-side の
//! 除外規則は bullet-shogi からの移植。

use std::sync::LazyLock;

use shogi_format::ShogiBoard;
use shogi_format::types::{Color, Piece, PieceType, Square};

use crate::halfka_hm::is_hm_mirror;
pub use crate::threat_exclusion::ThreatProfile;
use crate::threat_symmetric::RawThreatEdge;

/// ThreatClass の数 (King 除外、9 family)。
pub const NUM_THREAT_CLASSES: usize = 9;

/// 1 局面あたりの Threat 特徴量に確保する容量。
/// 特徴量が入力行の容量を超えると、データローダーはエラーを返す。
pub const THREAT_MAX_ACTIVE: usize = 192;

/// profile から threat 次元数を返す。`ThreatIndexer::new(profile)` の
/// `threat_dimensions()` と同値だが pair_base table を組まずに済む const fn で、
/// `FeatureSetSpec::ft_in` 等の hot path から軽く呼べる。値は
/// `dimensions_match_indexer` test が indexer の計算結果と一致を固定する。
pub const fn threat_dimensions_of(profile: ThreatProfile) -> usize {
    match profile {
        ThreatProfile::Full => 216_720,
        ThreatProfile::SameClass => 192_640,
        ThreatProfile::SameClassMajorPawn => 173_568,
        ThreatProfile::StepAttacker => 33_408,
        // FullSymDedup は emit の対称重複除去のみで index 空間は Full と同一。
        ThreatProfile::FullSymDedup | ThreatProfile::CenterSymDedup => 216_720,
        ThreatProfile::CompactSymDedup | ThreatProfile::CompactDirect => 198_288,
        ThreatProfile::CrossSide => 96_320,
    }
}

// =============================================================================
// ThreatClass
// =============================================================================

/// Threat 駒種分類 (King 除外、9 family)。
///
/// discriminant 0-8 は index 算出に直接使うため固定する。Gold / 成駒 (と・成香・
/// 成桂・成銀) は利きが金と同じため [`ThreatClass::GoldLike`] に集約する。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ThreatClass {
    Pawn = 0,
    Lance = 1,
    Knight = 2,
    Silver = 3,
    GoldLike = 4,
    Bishop = 5,
    Rook = 6,
    Horse = 7,
    Dragon = 8,
}

impl ThreatClass {
    /// PieceType から ThreatClass への変換。King / None は threat に含まないので None。
    #[inline]
    pub fn from_piece_type(pt: PieceType) -> Option<Self> {
        match pt {
            PieceType::Pawn => Some(Self::Pawn),
            PieceType::Lance => Some(Self::Lance),
            PieceType::Knight => Some(Self::Knight),
            PieceType::Silver => Some(Self::Silver),
            PieceType::Gold
            | PieceType::ProPawn
            | PieceType::ProLance
            | PieceType::ProKnight
            | PieceType::ProSilver => Some(Self::GoldLike),
            PieceType::Bishop => Some(Self::Bishop),
            PieceType::Rook => Some(Self::Rook),
            PieceType::Horse => Some(Self::Horse),
            PieceType::Dragon => Some(Self::Dragon),
            PieceType::King | PieceType::None => None,
        }
    }
}

/// 各 class の空盤面利き総数 (per color、全 81 マス合計)。`pair_base` の各 pair
/// が占める index 幅 = `ATTACKS_PER_COLOR[attacker_class]`。値は
/// `attacks_empty_board` の総和に一致する (test で検証)。
const ATTACKS_PER_COLOR: [usize; NUM_THREAT_CLASSES] = [
    72,   // Pawn
    324,  // Lance
    112,  // Knight
    328,  // Silver
    416,  // GoldLike
    816,  // Bishop
    1296, // Rook
    1104, // Horse
    1552, // Dragon
];

// =============================================================================
// pair_base テーブル
// =============================================================================

/// pair 軸の総数 = 2 (attacker side) × 9 (class) × 2 (attacked side) × 9 (class)。
const NUM_PAIRS: usize = 2 * NUM_THREAT_CLASSES * 2 * NUM_THREAT_CLASSES;

/// 除外された pair の sentinel 値。
const EXCLUDED_PAIR_BASE: usize = usize::MAX;

/// pair 軸を 1 次元 index に畳む。layout は
/// `attacker_side(2) × attacker_class(9) × attacked_side(2) × attacked_class(9)`
/// の row-major (attacker_side が最上位)。
#[inline]
const fn pair_index(attacker_side: usize, ac: usize, attacked_side: usize, dc: usize) -> usize {
    attacker_side * (NUM_THREAT_CLASSES * 2 * NUM_THREAT_CLASSES)
        + ac * (2 * NUM_THREAT_CLASSES)
        + attacked_side * NUM_THREAT_CLASSES
        + dc
}

/// 指定 profile の `pair_base` table と threat dims を構築する。除外 pair は
/// sentinel を入れて prefix-sum から飛ばすので、残った pair が `[0, dims)` を
/// 隙間なく埋める。
fn build_pair_base(profile: ThreatProfile) -> ([usize; NUM_PAIRS], usize) {
    let mut table = [EXCLUDED_PAIR_BASE; NUM_PAIRS];
    let mut cumulative = 0usize;
    for attacker_side in 0..2 {
        for (ac, &attacks) in ATTACKS_PER_COLOR.iter().enumerate() {
            for attacked_side in 0..2 {
                for dc in 0..NUM_THREAT_CLASSES {
                    let idx = pair_index(attacker_side, ac, attacked_side, dc);
                    if profile.is_excluded(attacker_side, ac, attacked_side, dc) {
                        table[idx] = EXCLUDED_PAIR_BASE;
                    } else {
                        table[idx] = cumulative;
                        cumulative += attacks;
                    }
                }
            }
        }
    }
    (table, cumulative)
}

/// `pair_base` から base index を引く。除外 pair は None。
#[inline]
fn lookup_pair_base(
    pair_base: &[usize; NUM_PAIRS],
    attacker_side: usize,
    ac: ThreatClass,
    attacked_side: usize,
    dc: ThreatClass,
) -> Option<usize> {
    let base = pair_base[pair_index(attacker_side, ac as usize, attacked_side, dc as usize)];
    if base == EXCLUDED_PAIR_BASE {
        None
    } else {
        Some(base)
    }
}

/// profile に残る pair ごとに `(attacker_side, attacker_class, attacked_side,
/// attacked_class, base, width)` を呼ぶ。`base` は threat block 内の先頭 feature
/// index、`width` はその pair が占める feature 数 (`ATTACKS_PER_COLOR[attacker_class]`)。
/// 除外 pair は飛ばす。
///
/// 盤面依存の [`ThreatIndexer::for_each_active_threat_index`] と異なり index 空間の
/// 静的構造だけを返すので、threat FT row を pair-class 単位で操作する外部処理 (重み
/// ablation 診断 / pair 別ノルム分解) が index→pair の逆引きなしに使える。
pub fn for_each_threat_pair_range<F>(profile: ThreatProfile, mut f: F)
where
    F: FnMut(usize, ThreatClass, usize, ThreatClass, usize, usize),
{
    let (table, _dims) = build_pair_base(profile);
    for attacker_side in 0..2 {
        for &ac in &ALL_CLASSES {
            for attacked_side in 0..2 {
                for &dc in &ALL_CLASSES {
                    if let Some(base) =
                        lookup_pair_base(&table, attacker_side, ac, attacked_side, dc)
                    {
                        f(
                            attacker_side,
                            ac,
                            attacked_side,
                            dc,
                            base,
                            ATTACKS_PER_COLOR[ac as usize],
                        );
                    }
                }
            }
        }
    }
}

// =============================================================================
// attack pattern / 空盤面利き
// =============================================================================

/// attack pattern の総数 = 9 (Black 全 class) + 5 (White 方向性駒)。非方向性駒は
/// 色で利きが変わらないので Black の pattern を再利用する。
pub const NUM_ATTACK_PATTERNS: usize = 14;

/// 利きが向きに依存する駒か (歩・香・桂・銀・GoldLike)。これらは White 用に別
/// pattern を持つ。
#[inline]
pub fn is_directional(class: ThreatClass) -> bool {
    matches!(
        class,
        ThreatClass::Pawn
            | ThreatClass::Lance
            | ThreatClass::Knight
            | ThreatClass::Silver
            | ThreatClass::GoldLike
    )
}

/// attack pattern id を返す。方向性駒の White は `9..=13`、それ以外は class
/// discriminant `0..=8`。
#[inline]
pub fn attack_pattern_id(class: ThreatClass, oriented_color: Color) -> usize {
    if oriented_color == Color::White && is_directional(class) {
        NUM_THREAT_CLASSES + class as usize
    } else {
        class as usize
    }
}

/// 全 class の配列 (table 構築 / test 用)。
const ALL_CLASSES: [ThreatClass; NUM_THREAT_CLASSES] = [
    ThreatClass::Pawn,
    ThreatClass::Lance,
    ThreatClass::Knight,
    ThreatClass::Silver,
    ThreatClass::GoldLike,
    ThreatClass::Bishop,
    ThreatClass::Rook,
    ThreatClass::Horse,
    ThreatClass::Dragon,
];

/// 空盤面上で `from` の駒の攻撃先マスを raw 値昇順で返す。返り値は
/// `(マス配列, マス数)`。配列の上限 36 は単一駒の最大利き数 (龍/馬) を十分に
/// 上回る。
///
/// 空盤面なので slider は盤端まで伸び、遮蔽は無い。これは index table 用の
/// 事前計算であって実盤面の利きではない (実盤面は [`for_each_attack`] が
/// [`Occupied`] で遮蔽する)。
fn attacks_empty_board(class: ThreatClass, color: Color, from: Square) -> ([u8; 36], usize) {
    let mut targets = [0u8; 36];
    let mut count = 0;
    let mut push = |sq: Square| {
        targets[count] = sq.0;
        count += 1;
    };
    let pt = piece_type_for_walk(class);
    walk_attacks::<false, _, _>(pt, color, from, &mut push, |_| false);

    // raw 値昇順で挿入ソート (count は最大 ~20)。attack_order は raw 昇順 0-index。
    for i in 1..count {
        let key = targets[i];
        let mut j = i;
        while j > 0 && targets[j - 1] > key {
            targets[j] = targets[j - 1];
            j -= 1;
        }
        targets[j] = key;
    }

    (targets, count)
}

/// ThreatClass を ray-walk 用の代表 PieceType に戻す。GoldLike は Gold で代表する
/// (成金 5 種は同じ利き)。
#[inline]
fn piece_type_for_walk(class: ThreatClass) -> PieceType {
    match class {
        ThreatClass::Pawn => PieceType::Pawn,
        ThreatClass::Lance => PieceType::Lance,
        ThreatClass::Knight => PieceType::Knight,
        ThreatClass::Silver => PieceType::Silver,
        ThreatClass::GoldLike => PieceType::Gold,
        ThreatClass::Bishop => PieceType::Bishop,
        ThreatClass::Rook => PieceType::Rook,
        ThreatClass::Horse => PieceType::Horse,
        ThreatClass::Dragon => PieceType::Dragon,
    }
}

// =============================================================================
// 占有 bitset と ray-walk
// =============================================================================

/// 81 マスの占有 bitset。slider 遮蔽判定に使う。
pub struct Occupied {
    /// `bits[0]`: sq 0..=63、`bits[1]`: sq 64..=80。
    bits: [u64; 2],
}

impl Occupied {
    /// 盤面から占有 bitset を作る。
    pub fn from_board(board: &ShogiBoard) -> Self {
        let mut bits = [0u64; 2];
        for sq in 0..81u8 {
            if board.board[sq as usize].is_some() {
                if sq < 64 {
                    bits[0] |= 1u64 << sq;
                } else {
                    bits[1] |= 1u64 << (sq - 64);
                }
            }
        }
        Self { bits }
    }

    /// マス `sq` が占有されているか。
    #[inline]
    pub fn is_occupied(&self, sq: u8) -> bool {
        if sq < 64 {
            (self.bits[0] >> sq) & 1 != 0
        } else {
            (self.bits[1] >> (sq - 64)) & 1 != 0
        }
    }
}

/// `pt` の駒の攻撃先を座標 ray-walk で列挙し `emit` へ渡す。slider は各マスを
/// emit した後 `blocked(sq)` が true なら break する (遮蔽はマス自体を含む =
/// 占有駒も攻撃対象)。
fn walk_attacks<const INCLUDE_KING: bool, E: FnMut(Square), B: Fn(Square) -> bool>(
    pt: PieceType,
    color: Color,
    from: Square,
    emit: &mut E,
    blocked: B,
) {
    let file = from.file() as i8;
    let rank = from.rank() as i8;

    // slider: 各方向に占有駒で止まるまで伸ばす。
    let ray = |df: i8, dr: i8, emit: &mut E| {
        let mut f = file + df;
        let mut r = rank + dr;
        while (0..9).contains(&f) && (0..9).contains(&r) {
            let sq = Square::new(f as u8, r as u8);
            emit(sq);
            if blocked(sq) {
                break;
            }
            f += df;
            r += dr;
        }
    };
    // 単発: 盤内なら 1 マスだけ emit。
    let step = |df: i8, dr: i8, emit: &mut E| {
        let f = file + df;
        let r = rank + dr;
        if (0..9).contains(&f) && (0..9).contains(&r) {
            emit(Square::new(f as u8, r as u8));
        }
    };

    // 先手は前方 = rank 減少。後手は前方 = rank 増加。
    let forward: i8 = if color == Color::Black { -1 } else { 1 };

    match pt {
        PieceType::Pawn => step(0, forward, emit),
        PieceType::Lance => ray(0, forward, emit),
        PieceType::Knight => {
            step(-1, 2 * forward, emit);
            step(1, 2 * forward, emit);
        }
        PieceType::Silver => {
            for (df, dr) in [
                (-1, forward),
                (0, forward),
                (1, forward),
                (-1, -forward),
                (1, -forward),
            ] {
                step(df, dr, emit);
            }
        }
        PieceType::Gold
        | PieceType::ProPawn
        | PieceType::ProLance
        | PieceType::ProKnight
        | PieceType::ProSilver => {
            for (df, dr) in [
                (-1, forward),
                (0, forward),
                (1, forward),
                (-1, 0),
                (1, 0),
                (0, -forward),
            ] {
                step(df, dr, emit);
            }
        }
        PieceType::Bishop => {
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                ray(df, dr, emit);
            }
        }
        PieceType::Rook => {
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                ray(df, dr, emit);
            }
        }
        PieceType::Horse => {
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                ray(df, dr, emit);
            }
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                step(df, dr, emit);
            }
        }
        PieceType::Dragon => {
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                ray(df, dr, emit);
            }
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                step(df, dr, emit);
            }
        }
        PieceType::King if INCLUDE_KING => {
            for (df, dr) in [
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ] {
                step(df, dr, emit);
            }
        }
        PieceType::King | PieceType::None => {}
    }
}

/// 実盤面上の攻撃先マスを列挙し `callback` を呼ぶ。slider は [`Occupied`] で
/// 遮蔽されるが、遮蔽マス自体は攻撃対象 (駒を取れる) なので emit してから break
/// する。
pub fn for_each_attack<F: FnMut(Square)>(
    pt: PieceType,
    color: Color,
    from: Square,
    occ: &Occupied,
    mut callback: F,
) {
    walk_attacks::<false, _, _>(pt, color, from, &mut callback, |sq| occ.is_occupied(sq.0));
}

/// Whether the side-to-move king is attacked. A missing king is not in check.
pub fn is_in_check(board: &ShogiBoard) -> bool {
    use PieceType::*;
    let king = match board.side_to_move {
        Color::Black => board.black_king_sq,
        Color::White => board.white_king_sq,
    };
    if !king.is_valid() {
        return false;
    }
    let enemy = board.side_to_move.opponent();
    let forward = if enemy == Color::Black { -1 } else { 1 };
    let at = |df: i8, dr: i8| {
        let file = king.file() as i8 + df;
        let rank = king.rank() as i8 + dr;
        if (0..9).contains(&file) && (0..9).contains(&rank) {
            Some(board.board[Square::new(file as u8, rank as u8).index()])
        } else {
            Option::None
        }
    };
    const DIRECTIONS: [(i8, i8); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];
    for (df, dr) in DIRECTIONS {
        if let Some(piece) = at(df, dr)
            && piece.color == enemy
        {
            let attacks = match piece.piece_type {
                Pawn => df == 0 && dr == -forward,
                Silver => dr == -forward || (df != 0 && dr == forward),
                Gold | ProPawn | ProLance | ProKnight | ProSilver => {
                    dr == -forward || df == 0 || dr == 0
                }
                Horse | Dragon | King => true,
                _ => false,
            };
            if attacks {
                return true;
            }
        }
    }
    for df in [-1, 1] {
        if let Some(piece) = at(df, -2 * forward)
            && piece.color == enemy
            && piece.piece_type == Knight
        {
            return true;
        }
    }
    for (df, dr) in DIRECTIONS {
        let mut distance = 1;
        while let Some(piece) = at(df * distance, dr * distance) {
            if !piece.is_none() {
                if piece.color == enemy {
                    let orthogonal = df == 0 || dr == 0;
                    if match piece.piece_type {
                        Rook | Dragon => orthogonal,
                        Bishop | Horse => !orthogonal,
                        Lance => df == 0 && dr == -forward,
                        _ => false,
                    } {
                        return true;
                    }
                }
                break;
            }
            distance += 1;
        }
    }
    false
}

#[cfg(test)]
fn is_in_check_reference(board: &ShogiBoard) -> bool {
    let Some(king) = board
        .board
        .iter()
        .position(|piece| piece.color == board.side_to_move && piece.piece_type == PieceType::King)
    else {
        return false;
    };
    let occupied = Occupied::from_board(board);
    board.board.iter().enumerate().any(|(from, piece)| {
        if piece.is_none() || piece.color == board.side_to_move {
            return false;
        }
        // Threat edges exclude kings, but check detection must include their attacks.
        if piece.piece_type == PieceType::King {
            let from = Square(from as u8);
            let king = Square(king as u8);
            return from.file().abs_diff(king.file()) <= 1
                && from.rank().abs_diff(king.rank()) <= 1;
        }
        let mut attacked = false;
        for_each_attack(
            piece.piece_type,
            piece.color,
            Square(from as u8),
            &occupied,
            |to| {
                attacked |= to.index() == king;
            },
        );
        attacked
    })
}

// =============================================================================
// from_offset / attack_order table
// =============================================================================

/// `from_offset[attack_pattern][from_sq]` = その pattern で `from_sq` より前
/// (raw 昇順) の全マスの利き数の累積和。pair_base に加算する from ごとの offset。
pub struct FromOffsetTable {
    data: [[usize; 81]; NUM_ATTACK_PATTERNS],
}

impl FromOffsetTable {
    fn new() -> Self {
        let mut data = [[0usize; 81]; NUM_ATTACK_PATTERNS];
        for &class in &ALL_CLASSES {
            Self::fill(&mut data[class as usize], class, Color::Black);
            if is_directional(class) {
                Self::fill(
                    &mut data[NUM_THREAT_CLASSES + class as usize],
                    class,
                    Color::White,
                );
            }
        }
        Self { data }
    }

    fn fill(slots: &mut [usize; 81], class: ThreatClass, color: Color) {
        let mut cumulative = 0usize;
        for sq_raw in 0..81u8 {
            slots[sq_raw as usize] = cumulative;
            let (_, cnt) = attacks_empty_board(class, color, Square(sq_raw));
            cumulative += cnt;
        }
    }

    #[inline]
    fn get(&self, pattern: usize, from: Square) -> usize {
        self.data[pattern][from.index()]
    }
}

/// `attack_order[attack_pattern][from][to]` = 空盤面上で `from` の駒が `to` を
/// 攻撃する際の raw 昇順 0-index。攻撃しない (from, to) は [`Self::INVALID`]。
pub struct AttackOrderTable {
    data: Box<[[[u8; 81]; 81]; NUM_ATTACK_PATTERNS]>,
}

impl AttackOrderTable {
    /// 攻撃しない (from, to) を表す sentinel。
    pub const INVALID: u8 = u8::MAX;

    fn new() -> Self {
        let mut data = vec![[[Self::INVALID; 81]; 81]; NUM_ATTACK_PATTERNS];
        for &class in &ALL_CLASSES {
            Self::fill(&mut data[class as usize], class, Color::Black);
            if is_directional(class) {
                Self::fill(
                    &mut data[NUM_THREAT_CLASSES + class as usize],
                    class,
                    Color::White,
                );
            }
        }
        // box の内容は NUM_ATTACK_PATTERNS 個の固定長配列なので必ず変換できる。
        let data: Box<[[[u8; 81]; 81]; NUM_ATTACK_PATTERNS]> =
            data.into_boxed_slice().try_into().unwrap();
        Self { data }
    }

    fn fill(table: &mut [[u8; 81]; 81], class: ThreatClass, color: Color) {
        for from_raw in 0..81u8 {
            let (targets, count) = attacks_empty_board(class, color, Square(from_raw));
            for (order, &to_raw) in targets.iter().take(count).enumerate() {
                table[from_raw as usize][to_raw as usize] = order as u8;
            }
        }
    }

    #[inline]
    fn get(&self, pattern: usize, from: Square, to: Square) -> u8 {
        self.data[pattern][from.index()][to.index()]
    }
}

static FROM_OFFSET_TABLE: LazyLock<FromOffsetTable> = LazyLock::new(FromOffsetTable::new);
static ATTACK_ORDER_TABLE: LazyLock<AttackOrderTable> = LazyLock::new(AttackOrderTable::new);

/// 空盤面で `class`/`color` の駒が `from` から `to` を攻撃するか (raw 座標)。
/// index 算出用 [`AttackOrderTable`] の逆引き (O(1)、alloc なし) で、対称重複除去
/// 分類器 ([`crate::threat_symmetric`]) の necessarily-mutual 判定に使う。
#[inline]
pub(crate) fn empty_board_attacks(
    class: ThreatClass,
    color: Color,
    from: Square,
    to: Square,
) -> bool {
    let pattern = attack_pattern_id(class, color);
    ATTACK_ORDER_TABLE.get(pattern, from, to) != AttackOrderTable::INVALID
}

static SHARED_FULL: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::Full));
static SHARED_SAME_CLASS: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::SameClass));
static SHARED_SAME_CLASS_MAJOR_PAWN: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::SameClassMajorPawn));
static SHARED_STEP_ATTACKER: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::StepAttacker));
static SHARED_FULL_SYM_DEDUP: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::FullSymDedup));
static SHARED_CENTER_SYM_DEDUP: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::CenterSymDedup));
static SHARED_COMPACT_SYM_DEDUP: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::CompactSymDedup));
static SHARED_COMPACT_DIRECT: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::CompactDirect));
static SHARED_CROSS_SIDE: LazyLock<ThreatIndexer> =
    LazyLock::new(|| ThreatIndexer::new(ThreatProfile::CrossSide));

// =============================================================================
// マス正規化と index 計算
// =============================================================================

/// マスを perspective 基準 + HM mirror で正規化する。Black 視点はそのまま、White
/// 視点は 180 度回転 (`inverse`)、その後 `hm_mirror` が立っていれば file を反転
/// する。from / to に同一適用する。
#[inline]
pub fn normalize_sq(sq: Square, perspective: Color, hm_mirror: bool) -> Square {
    let sq_n = if perspective == Color::Black {
        sq
    } else {
        sq.inverse()
    };
    if hm_mirror { sq_n.mirror_file() } else { sq_n }
}

struct AttackTarget {
    to: Square,
    // 逆向きの利きは相手の色込みの移動パターンで決まる。無方向の4種は両色で共有。
    drop_mask: u16,
    offsets: [[u16; 2]; 2],
}

/// 走る駒の 1 方向の利き。最初の遮蔽駒だけが利きの相手になる。単発の利きは長さ 1 の列とみなす。
struct AttackRay {
    /// 列のマス。番号の減る方向の列は、番号を [`REVERSED_SQUARE`] で反転した座標で 2 番目に
    /// 持つ。どちらの向きでも最初の遮蔽駒が最下位の bit になる。使わない側は 0。
    masks: [u128; 2],
    /// 上の座標での `from`。
    origin: u8,
    /// `targets` 内の先頭。以降は `from` に近い順に並ぶ。
    first_target: u16,
    /// 隣のマスとの番号の差の逆数 (`RAY_STEP_SHIFT` bit の固定小数)。
    step_reciprocal: u16,
}

const REVERSED_SQUARE: u8 = 127;

const RAY_STEP_SHIFT: u32 = 12;

#[derive(Clone, Copy)]
struct AttackSpan {
    /// [`is_slider`] の駒なら `rays`、他の駒なら `targets` の先頭。
    start: u16,
    /// [`is_slider`] の駒は先頭の要素に `rays` の本数を持つ。他の駒の利き先は最大 6 マスで、
    /// 余りの 127 は [`attack_board`] の駒番号が常に 0 の位置を指す。
    destinations: [u8; 6],
}

struct AttackLists {
    /// 駒の番号 ([`piece_code`]) とマスから利きの範囲を引く。玉と空マスは空の範囲。
    ranges: Box<[[AttackSpan; 81]]>,
    rays: Vec<AttackRay>,
    targets: Vec<AttackTarget>,
}

/// `PieceType` の discriminant と色を合わせた番号の総数。
const NUM_PIECE_CODES: usize = 30;

/// 遮蔽の影響を受ける利きを持つ駒か。
#[inline]
fn is_slider(code: usize) -> bool {
    const SLIDERS: u32 = {
        use PieceType::*;
        let mut bits = 0;
        let kinds = [Lance, Bishop, Rook, Horse, Dragon];
        let mut i = 0;
        while i < kinds.len() {
            bits |= 0b11 << (kinds[i] as u32 * 2);
            i += 1;
        }
        bits
    };
    SLIDERS >> code & 1 != 0
}

fn piece_of_code(code: usize) -> Piece {
    let color = if code & 1 == 0 {
        Color::Black
    } else {
        Color::White
    };
    Piece::new(color, PieceType::from_u8((code / 2) as u8))
}

#[inline]
fn piece_code(piece: Piece) -> usize {
    piece.piece_type as usize * 2 + piece.color as usize
}

/// 駒の番号 ([`piece_code`])、占有マスク、攻め駒の候補を同じ走査で作る。81 以降の駒番号は 0。
/// 候補は、利き先に駒がある玉以外の駒を必ず含む。利き先に駒の無い駒も混ざる。
#[inline(always)]
fn attack_board(board: &ShogiBoard) -> ([u8; 128], u128, u128) {
    let mut codes = [0u8; 128];
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        const {
            assert!(size_of::<Piece>() == 2);
            assert!(std::mem::offset_of!(Piece, piece_type) == 0);
            assert!(std::mem::offset_of!(Piece, color) == 1);
        }
        let mut occupied = 0u128;
        let mut black = 0u128;
        let mut white = 0u128;
        let mut kings = 0u128;
        // SAFETY: x86_64 の SSE2。16 マスずつ先頭 80 マスだけを読み書きする。
        // 各 16 bit の上位 byte に 2 * 駒種 + 色を作り、16 マスをまとめて詰める。
        unsafe {
            let load = |i| {
                let raw = _mm_loadu_si128(board.board.as_ptr().add(i).cast());
                _mm_srli_epi16::<8>(_mm_mullo_epi16(raw, _mm_set1_epi16(0x201)))
            };
            for i in (0..80).step_by(16) {
                let packed = _mm_packus_epi16(load(i), load(i + 8));
                _mm_storeu_si128(codes.as_mut_ptr().add(i).cast(), packed);
                let active = _mm_cmpgt_epi8(packed, _mm_set1_epi8(1));
                occupied |= (_mm_movemask_epi8(active) as u128) << i;
                let at = |code: u8| {
                    (_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_set1_epi8(code as i8))) as u128)
                        << i
                };
                black |= at(PieceType::Pawn as u8 * 2);
                white |= at(PieceType::Pawn as u8 * 2 + 1);
                let kind = _mm_and_si128(packed, _mm_set1_epi8(-2));
                kings |= (_mm_movemask_epi8(_mm_cmpeq_epi8(
                    kind,
                    _mm_set1_epi8(PieceType::King as i8 * 2),
                )) as u128)
                    << i;
            }
        }
        codes[80] = piece_code(board.board[80]) as u8;
        occupied |= u128::from(board.board[80].is_some()) << 80;
        black |= u128::from(codes[80] == PieceType::Pawn as u8 * 2) << 80;
        white |= u128::from(codes[80] == PieceType::Pawn as u8 * 2 + 1) << 80;
        kings |= u128::from(board.board[80].piece_type == PieceType::King) << 80;
        // 玉は遮蔽物に残す。歩は前に駒があるものだけを攻め駒の走査に回す。
        const TOP: u128 = ((1u128 << 81) - 1) / 511;
        let attacks = (occupied & !(black | white | kings))
            | (black & (occupied << 1) & !TOP)
            | (white & (occupied >> 1) & !(TOP << 8));
        (codes, occupied, attacks)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (code, &piece) in codes.iter_mut().zip(&board.board) {
            *code = piece_code(piece) as u8;
        }
        let occupied = board.occupied_squares();
        (codes, occupied, occupied)
    }
}

static ATTACK_LISTS: LazyLock<AttackLists> = LazyLock::new(|| {
    let mut targets = Vec::new();
    let mut rays: Vec<AttackRay> = Vec::new();
    let pattern_ranges: [[[u16; 2]; 81]; NUM_ATTACK_PATTERNS] = std::array::from_fn(|pattern| {
        let class = ALL_CLASSES[pattern % NUM_THREAT_CLASSES];
        let color = if pattern < NUM_THREAT_CLASSES {
            Color::Black
        } else {
            Color::White
        };
        let pt = piece_type_for_walk(class);
        std::array::from_fn(|sq| {
            let from = Square(sq as u8);
            let slider = is_slider(piece_code(Piece::new(color, pt)));
            let start = if slider { rays.len() } else { targets.len() };
            // 遮蔽を常に真にすると、各方向の先頭だけが残る。単発の利きも長さ 1 の列になる。
            let mut first = 0u128;
            walk_attacks::<false, _, _>(pt, color, from, &mut |to| first |= 1 << to.0, |_| true);
            walk_attacks::<false, _, _>(
                pt,
                color,
                from,
                &mut |to| {
                    let offsets = [Color::Black, Color::White].map(|side| {
                        let oriented = if side == Color::Black {
                            color
                        } else {
                            color.opponent()
                        };
                        let id = attack_pattern_id(class, oriented);
                        [false, true].map(|hm| {
                            let a = normalize_sq(from, side, hm);
                            let b = normalize_sq(to, side, hm);
                            let offset = FROM_OFFSET_TABLE.get(id, a)
                                + ATTACK_ORDER_TABLE.get(id, a, b) as usize;
                            u16::try_from(offset).unwrap()
                        })
                    });
                    let mut drop_mask = 0u16;
                    for dc in ALL_CLASSES {
                        for target_color in [Color::Black, Color::White] {
                            if ThreatProfile::CenterSymDedup.drops_edge(&RawThreatEdge {
                                attacker_class: class,
                                attacker_color: color,
                                from_sq: from,
                                attacked_class: dc,
                                target_color,
                                to_sq: to,
                            }) {
                                drop_mask |= 1 << attack_pattern_id(dc, target_color);
                            }
                        }
                    }
                    if slider && first & (1 << to.0) != 0 {
                        let step = u16::from(to.0.abs_diff(from.0));
                        let reversed = to.0 < from.0;
                        rays.push(AttackRay {
                            masks: [0; 2],
                            origin: from.0 ^ if reversed { REVERSED_SQUARE } else { 0 },
                            first_target: u16::try_from(targets.len()).unwrap(),
                            step_reciprocal: (1u16 << RAY_STEP_SHIFT).div_ceil(step),
                        });
                    }
                    if slider {
                        let ray = rays.last_mut().unwrap();
                        let reversed = to.0 < from.0;
                        let bit = to.0 ^ if reversed { REVERSED_SQUARE } else { 0 };
                        ray.masks[usize::from(reversed)] |= 1 << bit;
                    }
                    targets.push(AttackTarget {
                        drop_mask,
                        to,
                        offsets,
                    });
                },
                |_| false,
            );
            let end = if slider { rays.len() } else { targets.len() };
            [start, end].map(|at| u16::try_from(at).unwrap())
        })
    });
    let ranges = (0..NUM_PIECE_CODES)
        .map(|code| {
            let piece = piece_of_code(code);
            let range = ThreatClass::from_piece_type(piece.piece_type)
                .map_or([[0; 2]; 81], |class| {
                    pattern_ranges[attack_pattern_id(class, piece.color)]
                });
            range.map(|[start, end]| {
                let mut destinations = [127; 6];
                if is_slider(code) {
                    destinations[0] = u8::try_from(end - start).unwrap();
                } else {
                    for (i, entry) in targets[start as usize..end as usize].iter().enumerate() {
                        destinations[i] = entry.to.0;
                    }
                }
                AttackSpan {
                    start,
                    destinations,
                }
            })
        })
        .collect();
    AttackLists {
        ranges,
        rays,
        targets,
    }
});

/// 単一 threat edge の index 計算パラメータ (正規化済みマスを渡す)。
struct ThreatParams {
    attacker_side: usize,
    attacker_class: ThreatClass,
    oriented_color: Color,
    attacked_side: usize,
    attacked_class: ThreatClass,
    from_sq_n: Square,
    to_sq_n: Square,
}

/// threat index を計算する。除外 pair は None。
#[inline]
fn threat_index(params: &ThreatParams, pair_base: &[usize; NUM_PAIRS]) -> Option<usize> {
    let base = lookup_pair_base(
        pair_base,
        params.attacker_side,
        params.attacker_class,
        params.attacked_side,
        params.attacked_class,
    )?;
    let pattern = attack_pattern_id(params.attacker_class, params.oriented_color);
    let from_off = FROM_OFFSET_TABLE.get(pattern, params.from_sq_n);
    let attack_ord = ATTACK_ORDER_TABLE.get(pattern, params.from_sq_n, params.to_sq_n);
    debug_assert_ne!(
        attack_ord,
        AttackOrderTable::INVALID,
        "to_sq {} not attacked by pattern {pattern} from {}",
        params.to_sq_n.0,
        params.from_sq_n.0,
    );
    Some(base + from_off + attack_ord as usize)
}

// =============================================================================
// ThreatProfile -> dims / 公開 API
// =============================================================================

/// 攻め手と相手の駒の組ごとの index の先頭と、対称重複除去で落とす条件。
#[derive(Clone, Copy, Debug)]
struct PiecePair {
    /// 先手視点と後手視点の `pair_base`。除外する組と玉を含む組は [`EXCLUDED_PIECE_PAIR`]。
    base: [u32; 2],
    /// [`AttackTarget::drop_mask`] と重なれば落とす。
    drop: u16,
}

const EXCLUDED_PIECE_PAIR: u32 = u32::MAX;

/// 構築済みの threat indexer。`pair_base` table と dims を 1 度だけ計算して保持
/// する (`pair_base` は 324 entry × usize で軽量、box せず保持する)。
#[derive(Clone, Debug)]
pub struct ThreatIndexer {
    profile: ThreatProfile,
    piece_pairs: Box<[[PiecePair; NUM_PIECE_CODES]; NUM_PIECE_CODES]>,
    pair_base: [usize; NUM_PAIRS],
    threat_dims: usize,
}

impl ThreatIndexer {
    /// ベース FT の玉座標モードとは独立に Threat の左右反転を判定する。
    #[inline]
    fn mirror(&self, king: Square, side: Color) -> bool {
        self.profile != ThreatProfile::CompactDirect && is_hm_mirror(king, side)
    }

    /// 指定 profile で構築する。
    pub fn new(profile: ThreatProfile) -> Self {
        let (pair_base, threat_dims) = build_pair_base(profile);
        // FullSymDedup では同種の相互利きを残す。両色のビットを外しておく。
        const { assert!(NUM_ATTACK_PATTERNS <= u16::BITS as usize) }
        let drop_patterns = ALL_CLASSES.map(|ac| match profile {
            ThreatProfile::FullSymDedup => {
                let same = (1u16 << attack_pattern_id(ac, Color::Black))
                    | (1u16 << attack_pattern_id(ac, Color::White));
                !same
            }
            _ if profile.drops_canonical_dead() => u16::MAX,
            _ => 0,
        });
        let piece_pairs = Box::new(std::array::from_fn(|attacker| {
            let attacker = piece_of_code(attacker);
            std::array::from_fn(|target| {
                let target = piece_of_code(target);
                let (Some(ac), Some(dc)) = (
                    ThreatClass::from_piece_type(attacker.piece_type),
                    ThreatClass::from_piece_type(target.piece_type),
                ) else {
                    return PiecePair {
                        base: [EXCLUDED_PIECE_PAIR; 2],
                        drop: 0,
                    };
                };
                PiecePair {
                    base: [Color::Black, Color::White].map(|side| {
                        lookup_pair_base(
                            &pair_base,
                            usize::from(attacker.color != side),
                            ac,
                            usize::from(target.color != side),
                            dc,
                        )
                        .map_or(EXCLUDED_PIECE_PAIR, |base| u32::try_from(base).unwrap())
                    }),
                    drop: drop_patterns[ac as usize] & (1 << attack_pattern_id(dc, target.color)),
                }
            })
        }));
        Self {
            profile,
            piece_pairs,
            pair_base,
            threat_dims,
        }
    }

    /// profile ごとに 1 度だけ構築した共有 indexer を返す。`pair_base` table を
    /// position ごとに組み直すのを避けるため、dataloader hot path はこれを使う。
    pub fn shared(profile: ThreatProfile) -> &'static ThreatIndexer {
        match profile {
            ThreatProfile::Full => &SHARED_FULL,
            ThreatProfile::SameClass => &SHARED_SAME_CLASS,
            ThreatProfile::SameClassMajorPawn => &SHARED_SAME_CLASS_MAJOR_PAWN,
            ThreatProfile::StepAttacker => &SHARED_STEP_ATTACKER,
            ThreatProfile::FullSymDedup => &SHARED_FULL_SYM_DEDUP,
            ThreatProfile::CenterSymDedup => &SHARED_CENTER_SYM_DEDUP,
            ThreatProfile::CompactSymDedup => &SHARED_COMPACT_SYM_DEDUP,
            ThreatProfile::CompactDirect => &SHARED_COMPACT_DIRECT,
            ThreatProfile::CrossSide => &SHARED_CROSS_SIDE,
        }
    }

    /// profile を返す。
    pub fn profile(&self) -> ThreatProfile {
        self.profile
    }

    /// threat 特徴量の次元数。
    pub fn threat_dimensions(&self) -> usize {
        self.threat_dims
    }

    /// `perspective` 視点の active threat index を 1 つずつ `f` へ渡す。index は
    /// `[0, threat_dimensions())` の threat 空間内 (base feature の offset は
    /// caller が加える)。除外 pair の edge は呼ばない。玉位置が不正な局面は何も
    /// emit しない。
    pub fn for_each_active_threat_index<F: FnMut(usize)>(
        &self,
        board: &ShogiBoard,
        perspective: Color,
        mut f: F,
    ) {
        let friend = perspective;
        let king_sq = board.king_square(friend);
        let enemy_king_sq = board.king_square(friend.opponent());
        if !king_sq.is_valid() || !enemy_king_sq.is_valid() {
            return;
        }
        let hm = self.mirror(king_sq, perspective);

        let occ = Occupied::from_board(board);

        for sq_raw in 0..81u8 {
            let from_sq = Square(sq_raw);
            let attacker = board.piece_on(from_sq);
            if attacker.is_none() {
                continue;
            }
            let attacker_color = attacker.color;
            let Some(attacker_class) = ThreatClass::from_piece_type(attacker.piece_type) else {
                continue; // King / None
            };

            let attacker_side = usize::from(attacker_color != friend);
            let from_n = normalize_sq(from_sq, perspective, hm);
            let oriented_color = if perspective == Color::Black {
                attacker_color
            } else {
                attacker_color.opponent()
            };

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
                    let Some(attacked_class) = ThreatClass::from_piece_type(target.piece_type)
                    else {
                        return; // King / None
                    };
                    if self.profile.drops_edge(&RawThreatEdge {
                        attacker_class,
                        attacker_color,
                        from_sq,
                        attacked_class,
                        target_color: target.color,
                        to_sq,
                    }) {
                        return;
                    }
                    let attacked_side = usize::from(target.color != friend);
                    let to_n = normalize_sq(to_sq, perspective, hm);

                    let idx = threat_index(
                        &ThreatParams {
                            attacker_side,
                            attacker_class,
                            oriented_color,
                            attacked_side,
                            attacked_class,
                            from_sq_n: from_n,
                            to_sq_n: to_n,
                        },
                        &self.pair_base,
                    );
                    let Some(idx) = idx else {
                        return; // excluded pair
                    };
                    debug_assert!(
                        idx < self.threat_dims,
                        "threat index {idx} out of range {}",
                        self.threat_dims
                    );
                    f(idx);
                },
            );
        }
    }

    /// `perspective` 視点の active threat index を `Vec` で返す (test / 検証用)。
    pub fn active_threat_indices(&self, board: &ShogiBoard, perspective: Color) -> Vec<usize> {
        let mut out = Vec::new();
        self.for_each_active_threat_index(board, perspective, |idx| out.push(idx));
        out
    }

    /// 1 つの threat edge につき `(stm 視点 index, nstm 視点 index)` を pair で
    /// 渡す。base feature の 2 視点 emit と同じ列に詰めるための入口。pair の除外
    /// 判定 (`is_excluded`) は side / class 関係に依り perspective 反転で不変なので、
    /// edge は両視点で同時に active / 同時に excluded になる (片側だけ Some になる
    /// ことはない)。index は threat 空間 `[0, threat_dimensions())` (base offset は
    /// caller 加算)。玉位置が不正な局面は何も emit しない。
    pub fn for_each_active_threat_index_pair<F: FnMut(usize, usize)>(
        &self,
        board: &ShogiBoard,
        stm: Color,
        nstm: Color,
        mut f: F,
    ) {
        self.for_each_candidate_pair::<false, _>(board, stm, nstm, |active, s, n| {
            if active {
                f(s, n);
            }
        });
    }

    #[cfg(feature = "king-features")]
    pub(crate) fn for_each_pinned_pair(
        &self,
        board: &ShogiBoard,
        stm: Color,
        nstm: Color,
        mut f: impl FnMut(usize, usize),
    ) {
        let kings = [board.king_square(stm), board.king_square(nstm)];
        if kings.iter().any(|s| !s.is_valid()) {
            return;
        }
        let hm = [is_hm_mirror(kings[0], stm), is_hm_mirror(kings[1], nstm)];
        let base = self.threat_dimensions();
        for (side, color) in [stm, nstm].into_iter().enumerate() {
            let k = kings[side];
            for (df, dr) in [
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
            ] {
                let mut x = k.file() as i8 + df;
                let mut y = k.rank() as i8 + dr;
                let mut blocker = None;
                while (0..9).contains(&x) && (0..9).contains(&y) {
                    let sq = Square::new(x as u8, y as u8);
                    let piece = board.piece_on(sq);
                    if piece.is_some() {
                        if piece.color == color {
                            if blocker.is_some() {
                                break;
                            }
                            blocker = Some(sq);
                        } else {
                            let pins = match piece.piece_type {
                                PieceType::Bishop | PieceType::Horse => df != 0 && dr != 0,
                                PieceType::Rook | PieceType::Dragon => df == 0 || dr == 0,
                                PieceType::Lance => {
                                    df == 0 && dr == if color == Color::Black { -1 } else { 1 }
                                }
                                _ => false,
                            };
                            if pins && let Some(b) = blocker {
                                f(
                                    base + side * 81 + normalize_sq(b, stm, hm[0]).index(),
                                    base + (1 - side) * 81 + normalize_sq(b, nstm, hm[1]).index(),
                                );
                            }
                            break;
                        }
                    }
                    x += df;
                    y += dr;
                }
            }
        }
        self.for_each_active_threat_index_pair(board, stm, nstm, f);
    }

    /// 利きの相手がいる組を全て `f(特徴か, stm 視点 index, nstm 視点 index)` へ渡す。profile が
    /// 除く組と玉への利きは `false` で、index に意味はない。順序は
    /// [`Self::for_each_active_threat_index_pair`] と同じ。
    #[inline(always)]
    pub(crate) fn for_each_candidate_pair<const DEFENDED: bool, F: FnMut(bool, usize, usize)>(
        &self,
        board: &ShogiBoard,
        stm: Color,
        nstm: Color,
        f: F,
    ) {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("popcnt")
        {
            // SAFETY: 上で必要な命令セットを確認済み。
            return unsafe { self.vector_pairs::<DEFENDED, F>(board, stm, nstm, f) };
        }
        // SAFETY: SIMD の分岐を含まない。
        unsafe { self.candidate_pairs::<DEFENDED, false, F>(board, stm, nstm, f) }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512vbmi,avx512vl,avx512bw,popcnt")]
    fn vector_pairs<const DEFENDED: bool, F: FnMut(bool, usize, usize)>(
        &self,
        board: &ShogiBoard,
        stm: Color,
        nstm: Color,
        f: F,
    ) {
        // SAFETY: この関数の target_feature が SIMD の前提を満たす。
        unsafe { self.candidate_pairs::<DEFENDED, true, F>(board, stm, nstm, f) }
    }

    /// SAFETY: VECTOR のときは vector_pairs の命令セットが必要。
    #[inline(always)]
    unsafe fn candidate_pairs<
        const DEFENDED: bool,
        const VECTOR: bool,
        F: FnMut(bool, usize, usize),
    >(
        &self,
        board: &ShogiBoard,
        stm: Color,
        nstm: Color,
        mut f: F,
    ) {
        let stm_king = board.king_square(stm);
        let nstm_king = board.king_square(nstm);
        if !stm_king.is_valid() || !nstm_king.is_valid() {
            return;
        }
        let stm_hm = self.mirror(stm_king, stm);
        let nstm_hm = self.mirror(nstm_king, nstm);

        let mut attacks = [0u128; 2];
        if DEFENDED {
            let occ = Occupied::from_board(board);
            for (sq, piece) in board.board.iter().enumerate().filter(|(_, p)| p.is_some()) {
                walk_attacks::<true, _, _>(
                    piece.piece_type,
                    piece.color,
                    Square(sq as u8),
                    &mut |to| attacks[piece.color as usize] |= 1u128 << to.0,
                    |to| occ.is_occupied(to.0),
                );
            }
        }

        let (codes, occupied, candidates) = attack_board(board);
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::*;
        #[cfg(target_arch = "x86_64")]
        let tables = VECTOR.then(|| {
            // SAFETY: codes の前半と後半を 64 byte ずつ読む。
            unsafe {
                (
                    _mm512_loadu_si512(codes.as_ptr().cast()),
                    _mm512_loadu_si512(codes.as_ptr().add(64).cast()),
                )
            }
        });
        let occupied = [occupied, occupied.reverse_bits()];
        let code_at = |sq: usize| usize::from(codes[sq & 127]);
        let lists = &*ATTACK_LISTS;
        let (rays, targets) = (&*lists.rays, &*lists.targets);
        // 1 マスにつき利きは最大 8 方向。
        let mut edges = [std::mem::MaybeUninit::<[u16; 2]>::uninit(); 81 * 8 + 1];
        let mut count = 0;
        for (mut attackers, offset) in [(candidates as u64, 0), ((candidates >> 64) as u64, 64)] {
            while attackers != 0 {
                let from = offset + attackers.trailing_zeros() as usize;
                attackers &= attackers - 1;
                let code = code_at(from);
                let AttackSpan {
                    start,
                    destinations,
                } = lists.ranges[code][from];
                // 相手のいない方向は次の書き込みで上書きし、分岐を避ける。
                if !is_slider(code) {
                    #[cfg(target_arch = "x86_64")]
                    if let Some((lo, hi)) = tables {
                        // 駒番号表から 6 方向を同時に引き、駒のある方向を元の順で詰める。
                        // SAFETY: VECTOR の命令セットを確認済み。8 組の領域を確保し、
                        // 未使用分は次の駒で上書きする。x86 の下位 16 bit が駒番号。
                        let dest = &mut edges[count..count + 8];
                        unsafe {
                            let [a, b, c, d, e, f] = destinations;
                            let idx =
                                _mm_cvtsi64_si128(i64::from_le_bytes([a, b, c, d, e, f, 0, 0]));
                            let pieces =
                                _mm512_permutex2var_epi8(lo, _mm512_castsi128_si512(idx), hi);
                            let mask = (_mm_cmpgt_epi8_mask(
                                _mm512_castsi512_si128(pieces),
                                _mm_setzero_si128(),
                            ) & 63) as u8;
                            let base = _mm256_set1_epi32((i32::from(start) << 16) | code as i32);
                            let indices = _mm256_add_epi32(
                                base,
                                _mm256_setr_epi32(
                                    0,
                                    1 << 16,
                                    2 << 16,
                                    3 << 16,
                                    4 << 16,
                                    5 << 16,
                                    0,
                                    0,
                                ),
                            );
                            _mm256_storeu_si256(
                                dest.as_mut_ptr().cast(),
                                _mm256_maskz_compress_epi32(mask, indices),
                            );
                            count += mask.count_ones() as usize;
                        }
                        continue;
                    }
                    for (i, to) in destinations.into_iter().enumerate() {
                        edges[count].write([code as u16, start + i as u16]);
                        count += usize::from(code_at(usize::from(to)) != 0);
                    }
                    continue;
                }
                let end = start + u16::from(destinations[0]);
                for ray in &rays[start as usize..end as usize] {
                    let hits = (ray.masks[0] & occupied[0]) | (ray.masks[1] & occupied[1]);
                    let distance = (hits.trailing_zeros().wrapping_sub(u32::from(ray.origin)))
                        .wrapping_mul(u32::from(ray.step_reciprocal))
                        >> RAY_STEP_SHIFT;
                    let target = u32::from(ray.first_target).wrapping_add(distance.wrapping_sub(1));
                    edges[count].write([code as u16, target as u16]);
                    count += usize::from(hits != 0);
                }
            }
        }
        let (stm_side, nstm_side) = (stm as usize, nstm as usize);
        let (stm_hm, nstm_hm) = (usize::from(stm_hm), usize::from(nstm_hm));
        for edge in &edges[..count] {
            // SAFETY: the first `count` entries were written above.
            let [code, target] = unsafe { edge.assume_init() };
            let entry = &targets[target as usize];
            let to = entry.to.index();
            let pair = &self.piece_pairs[code as usize][code_at(to)];
            let offset = if DEFENDED && attacks[board.board[to].color as usize] & (1u128 << to) != 0
            {
                self.threat_dims
            } else {
                0
            };
            let index = |side: usize, hm: usize| {
                pair.base[side] as usize + usize::from(entry.offsets[side][hm]) + offset
            };
            // 玉も射線を遮るが、特徴量の対象には含めない。
            let active = (pair.base[0] != EXCLUDED_PIECE_PAIR) & (entry.drop_mask & pair.drop == 0);
            f(active, index(stm_side, stm_hm), index(nstm_side, nstm_hm));
        }
    }
}

// =============================================================================
// Threat square factors
// =============================================================================

/// Shared training-only rows for each Threat row: one per (pair, from square),
/// one per (pair, to square) and one per (pair, relative offset).
///
/// Group ids index a single block laid out as `[from | to | relative]`, so
/// `partners[row]` holds three ids into that block for Threat row `row`
/// (relative to the start of the Threat block). Squares are the normalized
/// index-space squares, so both perspectives and the half-mirror share groups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThreatSquareFactors {
    pub partners: Vec<[u32; 3]>,
    pub from_rows: usize,
    pub to_rows: usize,
    pub relative_rows: usize,
}

fn intern<K: std::hash::Hash + Eq>(ids: &mut std::collections::HashMap<K, u32>, key: K) -> u32 {
    let id = ids.len() as u32;
    *ids.entry(key).or_insert(id)
}

impl ThreatSquareFactors {
    pub fn new(profile: ThreatProfile) -> Self {
        Self::from_spec(
            crate::FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(profile),
        )
    }

    fn from_spec(spec: crate::FeatureSetSpec) -> Self {
        use std::collections::HashMap;
        let mut partners = vec![[u32::MAX; 3]; spec.threat_dims()];
        let mut from_ids: HashMap<(usize, u8), u32> = HashMap::new();
        let mut to_ids: HashMap<(usize, u8), u32> = HashMap::new();
        let mut relative_ids: HashMap<(usize, i8, i8), u32> = HashMap::new();
        let mut pair = 0usize;
        spec.for_each_threat_pair_range(|attacker_side, class, _, _, base, width| {
            let oriented = if attacker_side == 0 {
                Color::Black
            } else {
                Color::White
            };
            let mut offset = 0;
            for from_raw in 0..81u8 {
                let from = Square(from_raw);
                let (targets, count) = attacks_empty_board(class, oriented, from);
                for &to_raw in &targets[..count] {
                    let to = Square(to_raw);
                    let relative = (
                        to.file() as i8 - from.file() as i8,
                        to.rank() as i8 - from.rank() as i8,
                    );
                    partners[base + offset] = [
                        intern(&mut from_ids, (pair, from_raw)),
                        intern(&mut to_ids, (pair, to_raw)),
                        intern(&mut relative_ids, (pair, relative.0, relative.1)),
                    ];
                    offset += 1;
                }
            }
            assert_eq!(
                offset, width,
                "Threat pair width matches its empty-board attacks"
            );
            pair += 1;
        });
        let (from_rows, to_rows) = (from_ids.len(), to_ids.len());
        for row in &mut partners {
            assert!(row[0] != u32::MAX, "every Threat row belongs to a pair");
            row[1] += from_rows as u32;
            row[2] += (from_rows + to_rows) as u32;
        }
        Self {
            partners,
            from_rows,
            to_rows,
            relative_rows: relative_ids.len(),
        }
    }

    /// Table for `profile`, built once per process.
    pub fn shared(profile: ThreatProfile) -> &'static ThreatSquareFactors {
        use std::sync::OnceLock;
        static TABLES: [OnceLock<ThreatSquareFactors>; 6] = [const { OnceLock::new() }; 6];
        let slot = match profile {
            ThreatProfile::Full | ThreatProfile::FullSymDedup | ThreatProfile::CenterSymDedup => 0,
            ThreatProfile::SameClass => 1,
            ThreatProfile::SameClassMajorPawn => 2,
            ThreatProfile::StepAttacker => 3,
            ThreatProfile::CrossSide => 4,
            ThreatProfile::CompactSymDedup | ThreatProfile::CompactDirect => 5,
        };
        TABLES[slot].get_or_init(|| Self::new(profile))
    }

    pub fn for_spec(spec: crate::FeatureSetSpec) -> Option<&'static Self> {
        let profile = spec
            .threat_profile()
            .filter(|_| spec.threat_square_factorize())?;
        if spec.threat_defended() {
            static DEFENDED: std::sync::OnceLock<ThreatSquareFactors> = std::sync::OnceLock::new();
            Some(DEFENDED.get_or_init(|| Self::from_spec(spec)))
        } else {
            Some(Self::shared(profile))
        }
    }

    pub fn rows(&self) -> usize {
        self.from_rows + self.to_rows + self.relative_rows
    }

    /// Members of each shared row as CSR `(offsets, threat rows)`, rows ascending.
    pub fn members(&self) -> (Vec<u32>, Vec<u32>) {
        factor_members(
            self.rows(),
            self.partners.iter().map(|groups| groups.iter().copied()),
        )
    }
}

/// CSR groups of the pair factors (contiguous Threat rows from `pair_starts`) followed by the
/// square factors in `offsets` and `members`, over one member array.
pub fn prepend_pair_groups(
    pair_starts: &[u32],
    offsets: &[u32],
    members: &[u32],
) -> (Vec<u32>, Vec<u32>) {
    let rows = *pair_starts.last().expect("pair_starts has an end");
    assert_eq!((pair_starts[0], offsets[0]), (0, 0));
    let merged_offsets = pair_starts
        .iter()
        .copied()
        .chain(offsets[1..].iter().map(|&end| rows + end))
        .collect();
    let merged_members = (0..rows).chain(members.iter().copied()).collect();
    (merged_offsets, merged_members)
}

/// Build `[group, begin, end]` descriptors for a Threat factor CSR table, ordered by the first
/// member. Each real row belongs to several groups, and this order reads it again while it is
/// still in the GPU cache. The members of a group keep their order.
pub fn square_reduction_tasks(offsets: &[u32], members: &[u32]) -> Vec<[u32; 3]> {
    let mut tasks: Vec<_> = offsets
        .windows(2)
        .enumerate()
        .map(|(g, range)| [g as u32, range[0], range[1]])
        .collect();
    tasks.sort_unstable_by_key(|&[group, begin, end]| {
        let first = if begin < end {
            members[begin as usize]
        } else {
            u32::MAX
        };
        (first, group)
    });
    tasks
}

/// Invert a per-feature factor table into CSR, with real rows in ascending order.
pub fn factor_members<I, G>(groups: usize, partners: I) -> (Vec<u32>, Vec<u32>)
where
    I: Iterator<Item = G> + Clone,
    G: IntoIterator<Item = u32>,
{
    let mut offsets = vec![0u32; groups + 1];
    for group in partners.clone().flatten() {
        offsets[group as usize + 1] += 1;
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    let mut cursor = offsets.clone();
    let mut members = vec![0u32; offsets[groups] as usize];
    for (row, groups) in partners.enumerate() {
        for group in groups {
            members[cursor[group as usize] as usize] = row as u32;
            cursor[group as usize] += 1;
        }
    }
    (offsets, members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_format::types::Piece;

    fn random_boards() -> impl Iterator<Item = ShogiBoard> {
        let mut seed = 0x8d13_fa42_79b5_c601_u64;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        std::iter::from_fn(move || {
            let mut board = ShogiBoard::default();
            for piece in &mut board.board {
                let value = random();
                let pt = PieceType::from_u8((value % 15) as u8);
                if value % 4 != 0 && pt != PieceType::King {
                    *piece = Piece::new(
                        if value & 16 == 0 {
                            Color::Black
                        } else {
                            Color::White
                        },
                        pt,
                    );
                }
            }
            board.black_king_sq = Square((random() % 81) as u8);
            board.white_king_sq =
                Square(((u64::from(board.black_king_sq.0) + 1 + random() % 80) % 81) as u8);
            board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
            board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
            Some(board)
        })
    }

    #[test]
    fn attack_board_matches_piece_codes() {
        for board in random_boards().take(1000) {
            let (codes, mask, candidates) = attack_board(&board);
            for (i, p) in board.board.iter().enumerate() {
                if !p.is_none() && (candidates >> i) & 1 == 0 {
                    let mut hit = false;
                    walk_attacks::<false, _, _>(
                        p.piece_type,
                        p.color,
                        Square(i as u8),
                        &mut |to| hit |= board.board[to.index()].is_some(),
                        |_| false,
                    );
                    assert!(!hit);
                }
            }
            assert_eq!(mask, board.occupied_squares());
            for (&piece, &code) in board.board.iter().zip(&codes) {
                assert_eq!(piece_code(piece), usize::from(code));
            }
            assert_eq!(codes[127], 0);
        }
    }

    #[test]
    fn check_detection_matches_reference_on_random_boards() {
        for (sample, mut board) in random_boards().take(4_000).enumerate() {
            for side in [Color::Black, Color::White] {
                board.side_to_move = side;
                assert_eq!(
                    is_in_check(&board),
                    is_in_check_reference(&board),
                    "sample={sample} side={side:?}"
                );
            }
        }
        for square in [81, 255] {
            let board = ShogiBoard {
                black_king_sq: Square(square),
                ..Default::default()
            };
            assert!(!is_in_check(&board));
        }
    }

    #[test]
    fn check_detection_covers_piece_moves_for_both_sides() {
        use PieceType::*;
        let cases = [
            (Pawn, (0, -1), (0, 1)),
            (Knight, (1, -2), (1, 2)),
            (Lance, (0, -3), (0, 3)),
            (Bishop, (3, -3), (0, -2)),
            (Rook, (0, -3), (2, -2)),
            (Horse, (0, -1), (0, -2)),
            (Horse, (3, -3), (2, -1)),
            (Dragon, (1, -1), (2, -2)),
            (Dragon, (0, -3), (1, -2)),
            (Silver, (1, 1), (0, 1)),
            (Gold, (0, 1), (1, 1)),
            (ProPawn, (0, 1), (1, 1)),
            (ProLance, (0, 1), (1, 1)),
            (ProKnight, (0, 1), (1, 1)),
            (ProSilver, (0, 1), (1, 1)),
            (King, (1, 1), (2, 2)),
        ];
        for color in [Color::Black, Color::White] {
            for (piece_type, hit, miss) in cases {
                for (offset, expected) in [(hit, true), (miss, false)] {
                    let direction = if color == Color::Black { 1 } else { -1 };
                    let king = Square::new(
                        (4 + offset.0 * direction) as u8,
                        (4 + offset.1 * direction) as u8,
                    );
                    let mut board = ShogiBoard {
                        side_to_move: color.opponent(),
                        ..Default::default()
                    };
                    board.board[Square::new(4, 4).index()] = Piece::new(color, piece_type);
                    board.board[king.index()] = Piece::new(color.opponent(), King);
                    match color.opponent() {
                        Color::Black => board.black_king_sq = king,
                        Color::White => board.white_king_sq = king,
                    }
                    assert_eq!(
                        is_in_check(&board),
                        expected,
                        "{color:?} {piece_type:?} {offset:?}"
                    );
                    board.side_to_move = color;
                    if piece_type != King {
                        assert!(!is_in_check(&board), "missing side-to-move king");
                    }
                }
            }
        }
    }

    // -- table / dims --------------------------------------------------------

    #[test]
    fn profile_dimensions_match_canonical() {
        for (profile, dims) in [
            (ThreatProfile::Full, 216_720),
            (ThreatProfile::SameClass, 192_640),
            (ThreatProfile::SameClassMajorPawn, 173_568),
            (ThreatProfile::StepAttacker, 33_408),
            (ThreatProfile::FullSymDedup, 216_720),
            (ThreatProfile::CenterSymDedup, 216_720),
            (ThreatProfile::CompactSymDedup, 198_288),
            (ThreatProfile::CompactDirect, 198_288),
            (ThreatProfile::CrossSide, 96_320),
        ] {
            assert_eq!(ThreatIndexer::new(profile).threat_dimensions(), dims);
            assert_eq!(threat_dimensions_of(profile), dims, "{profile}");
        }
    }

    /// 全色・全 class・全升を走査し、中央距離方式で一度も残らない組と除外表が一致するかを確認。
    #[test]
    fn compact_excludes_exactly_the_empty_center_blocks() {
        for_each_threat_pair_range(ThreatProfile::Full, |a, ac, d, dc, _, _| {
            let attacker_color = [Color::Black, Color::White][a];
            let target_color = [Color::Black, Color::White][d];
            let mut empty = true;
            for from in 0..81 {
                let from_sq = Square(from);
                let (targets, n) = attacks_empty_board(ac, attacker_color, from_sq);
                for &to in &targets[..n] {
                    let edge = RawThreatEdge {
                        attacker_class: ac,
                        attacker_color,
                        from_sq,
                        attacked_class: dc,
                        target_color,
                        to_sq: Square(to),
                    };
                    let dead = ThreatProfile::CenterSymDedup.drops_edge(&edge);
                    assert_eq!(dead, ThreatProfile::CompactSymDedup.drops_edge(&edge));
                    empty &= dead;
                }
            }
            assert_eq!(
                ThreatProfile::CompactSymDedup.is_excluded(a, ac as usize, d, dc as usize),
                empty,
                "{a}:{ac:?} -> {d}:{dc:?}"
            );
        });
    }

    /// startpos を手動構築する (両玉 5筋 = HM mirror 無し)。
    fn startpos_board() -> ShogiBoard {
        let mut board = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(4, 8),
            white_king_sq: Square::new(4, 0),
            ..Default::default()
        };
        board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);

        for file in 0..9u8 {
            board.board[Square::new(file, 6).index()] = Piece::new(Color::Black, PieceType::Pawn);
            board.board[Square::new(file, 2).index()] = Piece::new(Color::White, PieceType::Pawn);
        }
        board.board[Square::new(7, 7).index()] = Piece::new(Color::Black, PieceType::Bishop);
        board.board[Square::new(1, 7).index()] = Piece::new(Color::Black, PieceType::Rook);
        board.board[Square::new(1, 1).index()] = Piece::new(Color::White, PieceType::Bishop);
        board.board[Square::new(7, 1).index()] = Piece::new(Color::White, PieceType::Rook);
        board.board[Square::new(0, 8).index()] = Piece::new(Color::Black, PieceType::Lance);
        board.board[Square::new(8, 8).index()] = Piece::new(Color::Black, PieceType::Lance);
        board.board[Square::new(0, 0).index()] = Piece::new(Color::White, PieceType::Lance);
        board.board[Square::new(8, 0).index()] = Piece::new(Color::White, PieceType::Lance);
        board.board[Square::new(1, 8).index()] = Piece::new(Color::Black, PieceType::Knight);
        board.board[Square::new(7, 8).index()] = Piece::new(Color::Black, PieceType::Knight);
        board.board[Square::new(1, 0).index()] = Piece::new(Color::White, PieceType::Knight);
        board.board[Square::new(7, 0).index()] = Piece::new(Color::White, PieceType::Knight);
        board.board[Square::new(2, 8).index()] = Piece::new(Color::Black, PieceType::Silver);
        board.board[Square::new(6, 8).index()] = Piece::new(Color::Black, PieceType::Silver);
        board.board[Square::new(2, 0).index()] = Piece::new(Color::White, PieceType::Silver);
        board.board[Square::new(6, 0).index()] = Piece::new(Color::White, PieceType::Silver);
        board.board[Square::new(3, 8).index()] = Piece::new(Color::Black, PieceType::Gold);
        board.board[Square::new(5, 8).index()] = Piece::new(Color::Black, PieceType::Gold);
        board.board[Square::new(3, 0).index()] = Piece::new(Color::White, PieceType::Gold);
        board.board[Square::new(5, 0).index()] = Piece::new(Color::White, PieceType::Gold);
        board
    }

    /// 玉が file >= 5 で HM mirror が効く局面 (両玉 9筋 = file 8)。
    fn mirrored_king_board() -> ShogiBoard {
        let mut board = ShogiBoard {
            side_to_move: Color::Black,
            black_king_sq: Square::new(8, 8), // 9九
            white_king_sq: Square::new(8, 0), // 9一
            ..Default::default()
        };
        board.board[board.black_king_sq.index()] = Piece::new(Color::Black, PieceType::King);
        board.board[board.white_king_sq.index()] = Piece::new(Color::White, PieceType::King);
        // 成駒・slider・near-king edge を混ぜて class 網羅を上げる。
        board.board[Square::new(7, 7).index()] = Piece::new(Color::Black, PieceType::Dragon);
        board.board[Square::new(7, 6).index()] = Piece::new(Color::White, PieceType::ProPawn);
        board.board[Square::new(6, 7).index()] = Piece::new(Color::Black, PieceType::Horse);
        board.board[Square::new(6, 6).index()] = Piece::new(Color::White, PieceType::Silver);
        board.board[Square::new(8, 6).index()] = Piece::new(Color::Black, PieceType::Lance);
        board.board[Square::new(8, 4).index()] = Piece::new(Color::White, PieceType::Pawn);
        board
    }

    #[test]
    fn compact_direct_keeps_rotation_without_king_dependent_mirroring() {
        let direct = ThreatIndexer::shared(ThreatProfile::CompactDirect);
        let hm = ThreatIndexer::shared(ThreatProfile::CompactSymDedup);
        for (black, white, expected_hm) in [(4, 4, (13475, 115764)), (5, 0, (13671, 115568))] {
            let mut board = ShogiBoard {
                black_king_sq: Square::new(black, 8),
                white_king_sq: Square::new(white, 0),
                ..Default::default()
            };
            for c in [Color::Black, Color::White] {
                let sq = board.king_square(c);
                board.board[sq.index()] = Piece::new(c, PieceType::King);
            }
            for file in [2, 3] {
                board.board[Square::new(file, 1).index()] =
                    Piece::new(Color::Black, PieceType::Gold);
            }
            for (indexer, expected) in [(direct, (13475, 115764)), (hm, expected_hm)] {
                assert_eq!(
                    indexer.active_threat_indices(&board, Color::Black),
                    [expected.0]
                );
                assert_eq!(
                    indexer.active_threat_indices(&board, Color::White),
                    [expected.1]
                );
                let mut pairs = Vec::new();
                indexer.for_each_active_threat_index_pair(
                    &board,
                    Color::Black,
                    Color::White,
                    |b, w| pairs.push((b, w)),
                );
                assert_eq!(pairs, [expected]);
            }
        }
    }

    #[test]
    fn attack_masks_match_raw_edges_for_all_profiles() {
        let lists = &*ATTACK_LISTS;
        for profile in ThreatProfile::ALL {
            let indexer = ThreatIndexer::shared(profile);
            for ac in ALL_CLASSES {
                for attacker_color in [Color::Black, Color::White] {
                    let attacker = piece_code(Piece::new(attacker_color, piece_type_for_walk(ac)));
                    for (sq, range) in lists.ranges[attacker].iter().enumerate() {
                        let start = usize::from(range.start);
                        let n = if is_slider(attacker) {
                            usize::from(range.destinations[0])
                        } else {
                            let mut expected = [127; 6];
                            let mut count = 0;
                            walk_attacks::<false, _, _>(
                                piece_type_for_walk(ac),
                                attacker_color,
                                Square(sq as u8),
                                &mut |to| {
                                    expected[count] = to.0;
                                    count += 1;
                                },
                                |_| false,
                            );
                            assert_eq!(range.destinations, expected);
                            count
                        };
                        let range = start..start + n;
                        let targets: Vec<_> = if is_slider(attacker) {
                            let rays = lists.rays[range].iter();
                            rays.flat_map(|ray| {
                                let first = ray.first_target as usize;
                                &lists.targets[first
                                    ..first + (ray.masks[0] | ray.masks[1]).count_ones() as usize]
                            })
                            .collect()
                        } else {
                            lists.targets[range].iter().collect()
                        };
                        for entry in targets {
                            for dc in ALL_CLASSES {
                                for target_color in [Color::Black, Color::White] {
                                    let edge = RawThreatEdge {
                                        attacker_class: ac,
                                        attacker_color,
                                        from_sq: Square(sq as u8),
                                        attacked_class: dc,
                                        target_color,
                                        to_sq: entry.to,
                                    };
                                    let target = Piece::new(target_color, piece_type_for_walk(dc));
                                    let pair = &indexer.piece_pairs[attacker][piece_code(target)];
                                    assert_eq!(
                                        entry.drop_mask & pair.drop != 0,
                                        profile.drops_edge(&edge),
                                        "{profile:?} {edge:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn assert_pair_order(board: &ShogiBoard) {
        for profile in ThreatProfile::ALL {
            let indexer = ThreatIndexer::shared(profile);
            let black = indexer.active_threat_indices(board, Color::Black);
            let white = indexer.active_threat_indices(board, Color::White);
            assert_eq!(black.len(), white.len());
            for stm in [Color::Black, Color::White] {
                let mut actual = Vec::new();
                indexer.for_each_active_threat_index_pair(board, stm, stm.opponent(), |s, n| {
                    actual.push(if stm == Color::Black { (s, n) } else { (n, s) });
                });
                assert!(
                    actual
                        .iter()
                        .copied()
                        .eq(black.iter().copied().zip(white.iter().copied())),
                    "{profile:?} {stm:?}"
                );
            }
        }
    }

    #[test]
    fn candidate_order_matches_scalar_including_inactive_edges() {
        fn compare<const DEFENDED: bool>(indexer: &ThreatIndexer, board: &ShogiBoard) {
            let stm = board.side_to_move;
            let mut expected = Vec::new();
            let mut actual = Vec::new();
            // SAFETY: VECTOR=false では拡張命令を使わない。
            unsafe {
                indexer.candidate_pairs::<DEFENDED, false, _>(
                    board,
                    stm,
                    stm.opponent(),
                    |active, s, n| expected.push((active, s, n)),
                );
            }
            indexer.for_each_candidate_pair::<DEFENDED, _>(
                board,
                stm,
                stm.opponent(),
                |active, s, n| actual.push((active, s, n)),
            );
            assert_eq!(actual, expected);
        }
        let indexer = ThreatIndexer::shared(ThreatProfile::CenterSymDedup);
        for board in random_boards().take(4096) {
            compare::<false>(indexer, &board);
            compare::<true>(indexer, &board);
        }
    }

    #[test]
    fn pair_order_matches_single_perspective_walks() {
        for bytes in include_bytes!("../../shogi-format/tests/data/sample.psv").chunks_exact(40) {
            let mut record = shogi_format::PackedSfenValue::default();
            record.as_bytes_mut().copy_from_slice(bytes);
            assert_pair_order(&record.decode());
        }
        for board in random_boards().take(128) {
            assert_pair_order(&board);
        }
        let mut board = mirrored_king_board();
        board.black_hand.counts = [18, 4, 4, 4, 4, 2, 2];
        assert_pair_order(&board);
        for square in [81, 255] {
            board.white_king_sq = Square(square);
            assert_pair_order(&board);
        }
    }

    // -- golden --------------------------------------------------------------

    /// bullet-shogi 正準ベクタ移植。startpos (full profile) の sorted threat index
    /// が 34 値と一致し、対称局面ゆえ Black / White 両視点で同一であること。
    #[test]
    fn canonical_startpos_threat_indices() {
        let board = startpos_board();
        let indexer = ThreatIndexer::new(ThreatProfile::Full);

        #[rustfmt::skip]
        let expected: Vec<usize> = vec![
            1330, 1618, 7147, 7148, 7231, 7232, 11047, 11213,
            16475, 16578, 23268, 23270, 24087, 25717, 37487, 40080,
            43974, 112573, 112861, 116503, 116504, 116587, 116588,
            122160, 122650, 128533, 128636, 138321, 138323, 139136,
            140770, 158280, 160871, 164753,
        ];

        let mut black = indexer.active_threat_indices(&board, Color::Black);
        black.sort_unstable();
        assert_eq!(black, expected, "Black perspective canonical mismatch");

        let mut white = indexer.active_threat_indices(&board, Color::White);
        white.sort_unstable();
        assert_eq!(
            white, expected,
            "White perspective canonical mismatch (symmetric pos)"
        );
    }

    /// FullSymDedup の startpos active index (両視点一致、対称局面)。canonical
    /// startpos (full) から canonical-dead 2 edge (11047 / 122160) を落とした 32 値。
    /// rshogi engine の同 profile 実装と index 集合が一致することの cross-repo
    /// アンカー (同一の期待値を両 repo の golden test に持たせる)。
    #[test]
    fn canonical_startpos_symdedup_indices() {
        let board = startpos_board();
        let indexer = ThreatIndexer::new(ThreatProfile::FullSymDedup);

        #[rustfmt::skip]
        let expected: Vec<usize> = vec![
            1330, 1618, 7147, 7148, 7231, 7232, 11213, 16475, 16578, 23268,
            23270, 24087, 25717, 37487, 40080, 43974, 112573, 112861, 116503,
            116504, 116587, 116588, 122650, 128533, 128636, 138321, 138323,
            139136, 140770, 158280, 160871, 164753,
        ];

        let mut black = indexer.active_threat_indices(&board, Color::Black);
        black.sort_unstable();
        assert_eq!(black, expected, "Black symdedup startpos mismatch");

        let mut white = indexer.active_threat_indices(&board, Color::White);
        white.sort_unstable();
        assert_eq!(
            white, expected,
            "White symdedup startpos mismatch (symmetric pos)"
        );
    }
}

#[cfg(test)]
mod square_factor_tests {
    use super::*;
    use crate::FeatureSet;
    use std::collections::HashMap;

    #[test]
    fn reduction_tasks_preserve_every_square_range() {
        for profile in [
            ThreatProfile::Full,
            ThreatProfile::SameClass,
            ThreatProfile::SameClassMajorPawn,
            ThreatProfile::StepAttacker,
            ThreatProfile::CompactDirect,
            ThreatProfile::CrossSide,
        ] {
            let (offsets, members) = ThreatSquareFactors::shared(profile).members();
            let mut tasks = square_reduction_tasks(&offsets, &members);
            assert!(
                tasks
                    .windows(2)
                    .all(|w| members[w[0][1] as usize] <= members[w[1][1] as usize])
            );
            tasks.sort_unstable();
            assert_eq!(tasks.len() + 1, offsets.len());
            for (g, [group, begin, end]) in tasks.into_iter().enumerate() {
                assert_eq!(group as usize, g);
                assert_eq!([begin, end], offsets[g..g + 2]);
            }
        }
    }

    #[test]
    fn prepended_pair_groups_contain_their_square_groups() {
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::Full)
            .with_ft_factorize()
            .with_threat_square_factorize();
        let starts: Vec<u32> = spec
            .threat_factorize_pair_starts()
            .into_iter()
            .map(|x| x as u32)
            .collect();
        let pairs = starts.len() - 1;
        let (offsets, members) = ThreatSquareFactors::for_spec(spec).unwrap().members();
        let (merged_offsets, merged) = prepend_pair_groups(&starts, &offsets, &members);
        assert_eq!(merged_offsets.len(), pairs + offsets.len());
        let group = |g: usize| &merged[merged_offsets[g] as usize..merged_offsets[g + 1] as usize];
        for p in 0..pairs {
            assert!(group(p).iter().copied().eq(starts[p]..starts[p + 1]));
        }
        for g in 0..offsets.len() - 1 {
            let square = group(pairs + g);
            assert_eq!(
                square,
                &members[offsets[g] as usize..offsets[g + 1] as usize]
            );
            if let (Some(first), Some(last)) = (square.first(), square.last()) {
                let pair = starts.partition_point(|start| start <= first) - 1;
                assert!(*last < starts[pair + 1]);
            }
        }
    }

    #[test]
    fn square_factor_rows_match_the_feature_set_constants() {
        for profile in [
            ThreatProfile::Full,
            ThreatProfile::StepAttacker,
            ThreatProfile::CompactDirect,
            ThreatProfile::CrossSide,
        ] {
            let factors = ThreatSquareFactors::shared(profile);
            let spec = FeatureSet::HalfKaHmMerged
                .spec()
                .with_threat_profile(profile)
                .with_ft_factorize()
                .with_threat_square_factorize();
            assert_eq!(
                spec.threat_square_factor_rows(),
                factors.rows(),
                "{profile:?}"
            );
            assert_eq!(factors.partners.len(), threat_dimensions_of(profile));
            assert_eq!(factors.from_rows, factors.to_rows);
        }
    }

    /// Each group id stands for exactly one (pair, square) or (pair, offset), recomputed
    /// here from the index formula rather than from the enumeration order.
    #[test]
    fn square_factor_groups_follow_the_threat_index() {
        let profile = ThreatProfile::Full;
        let factors = ThreatSquareFactors::shared(profile);
        let (pair_base, _) = build_pair_base(profile);
        let mut owner: HashMap<u32, (usize, i32, i32)> = HashMap::new();
        let mut seen = 0usize;
        for attacker_side in 0..2 {
            for &ac in &ALL_CLASSES {
                for attacked_side in 0..2 {
                    for &dc in &ALL_CLASSES {
                        let pair =
                            pair_index(attacker_side, ac as usize, attacked_side, dc as usize);
                        let oriented = if attacker_side == 0 {
                            Color::Black
                        } else {
                            Color::White
                        };
                        for from_raw in 0..81u8 {
                            for to_raw in 0..81u8 {
                                let (from, to) = (Square(from_raw), Square(to_raw));
                                if !empty_board_attacks(ac, oriented, from, to) {
                                    continue;
                                }
                                let index = threat_index(
                                    &ThreatParams {
                                        attacker_side,
                                        attacker_class: ac,
                                        oriented_color: oriented,
                                        attacked_side,
                                        attacked_class: dc,
                                        from_sq_n: from,
                                        to_sq_n: to,
                                    },
                                    &pair_base,
                                )
                                .unwrap();
                                let [f, t, r] = factors.partners[index];
                                let keys = [
                                    (f, (pair, from_raw as i32, 1000)),
                                    (t, (pair, 1000, to_raw as i32)),
                                    (
                                        r,
                                        (
                                            pair,
                                            to.file() as i32 - from.file() as i32,
                                            to.rank() as i32 - from.rank() as i32 + 100,
                                        ),
                                    ),
                                ];
                                for (group, key) in keys {
                                    assert_eq!(*owner.entry(group).or_insert(key), key);
                                }
                                seen += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(seen, threat_dimensions_of(profile));
        assert_eq!(owner.len(), factors.rows());
        let from_end = factors.from_rows as u32;
        let to_end = from_end + factors.to_rows as u32;
        for row in &factors.partners {
            assert!(row[0] < from_end && (from_end..to_end).contains(&row[1]) && row[2] >= to_end);
        }
    }

    #[test]
    fn square_factor_members_invert_the_partners() {
        let factors = ThreatSquareFactors::shared(ThreatProfile::StepAttacker);
        let (offsets, members) = factors.members();
        assert_eq!(offsets.len(), factors.rows() + 1);
        assert_eq!(members.len(), 3 * factors.partners.len());
        for group in 0..factors.rows() {
            let rows = &members[offsets[group] as usize..offsets[group + 1] as usize];
            assert!(!rows.is_empty() && rows.windows(2).all(|w| w[0] < w[1]));
            for &row in rows {
                assert!(factors.partners[row as usize].contains(&(group as u32)));
            }
        }
    }
}
