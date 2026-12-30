//! PackedSfen / PackedSfenValue デコーダ
//!
//! 40-byte 圧縮局面 + score / move / WDL の教師データ形式を読み込むための
//! モジュール。PackedSfenValue (40 bytes) から局面を復元し、特徴量計算に
//! 使用する。

use super::types::{BOARD_PIECE_TYPES, Color, Hand, Piece, PieceType, Square};

// =============================================================================
// Huffman 符号テーブル
// =============================================================================

/// Huffman 符号テーブル (PackedSfen の駒種 encoding に対応)
///
/// インデックス: 0=NO_PIECE, 1=PAWN, 2=LANCE, 3=KNIGHT, 4=SILVER, 5=BISHOP, 6=ROOK, 7=GOLD
const HUFFMAN_TABLE: [(u32, u8); 8] = [
    (0x00, 1), // NO_PIECE: 0
    (0x01, 2), // PAWN:     01
    (0x03, 4), // LANCE:    0011
    (0x0b, 4), // KNIGHT:   1011
    (0x07, 4), // SILVER:   0111
    (0x1f, 6), // BISHOP:   011111
    (0x3f, 6), // ROOK:     111111
    (0x0f, 5), // GOLD:     01111
];

const HUFFMAN_PAWN: u8 = 1;
const HUFFMAN_LANCE: u8 = 2;
const HUFFMAN_KNIGHT: u8 = 3;
const HUFFMAN_SILVER: u8 = 4;
const HUFFMAN_BISHOP: u8 = 5;
const HUFFMAN_ROOK: u8 = 6;
const HUFFMAN_GOLD: u8 = 7;

#[derive(Clone, Copy)]
struct Entry {
    piece: Piece,
    bits: u8,
    piecebox: bool,
}

const fn build_lut<const N: usize>(hand: bool) -> [Entry; N] {
    let mut table = [Entry {
        piece: Piece::NONE,
        bits: 1,
        piecebox: false,
    }; N];
    let mut v = 0;
    while v < N {
        // 手駒は空マスがないため、盤上符号の先頭の 1 が省略される。
        let code = if hand { (v as u32) * 2 + 1 } else { v as u32 };
        let mut i = 0;
        while i < HUFFMAN_TABLE.len() {
            let (pattern, len) = HUFFMAN_TABLE[i];
            if code & ((1 << len) - 1) == pattern {
                if i != 0 {
                    let has_flag = i as u8 != HUFFMAN_GOLD;
                    let flag = has_flag && code & (1 << len) != 0;
                    let color_bit = len + has_flag as u8;
                    let color = if code & (1 << color_bit) != 0 {
                        Color::White
                    } else {
                        Color::Black
                    };
                    let pt = huffman_index_to_piece_type(i as u8);
                    table[v] = Entry {
                        piece: Piece::new(color, if flag && !hand { pt.promote() } else { pt }),
                        bits: color_bit + 1 - hand as u8,
                        piecebox: flag && hand,
                    };
                }
                break;
            }
            i += 1;
        }
        assert!(i < HUFFMAN_TABLE.len());
        v += 1;
    }
    table
}

static BOARD: [Entry; 256] = build_lut(false);
const HAND: [Entry; 128] = build_lut(true);

const RUN_BITS: u32 = 10;
const RUN_SQUARES: usize = 4;

/// `RUN_BITS` bit に収まる連続したマス。次の読み位置が駒の読み込みを待たずに決まるよう、
/// 長さを駒と別の表に置く。`lengths` は上位 4 bit がマス数、下位 4 bit が符号の bit 数。
struct Runs {
    pieces: [[Piece; RUN_SQUARES]; 1 << RUN_BITS],
    lengths: [u8; 1 << RUN_BITS],
}

static BOARD_RUNS: Runs = {
    assert!(RUN_BITS < 16 && RUN_SQUARES < 16);
    let mut table = Runs {
        pieces: [[Piece::NONE; RUN_SQUARES]; 1 << RUN_BITS],
        lengths: [0; 1 << RUN_BITS],
    };
    let mut v = 0;
    while v < table.lengths.len() {
        let mut bits = 0u8;
        let mut count = 0;
        while count < RUN_SQUARES {
            let entry = BOARD[(v >> bits) & 255];
            // 符号の途中で切れたマスは次の参照で読む。
            if (bits + entry.bits) as u32 > RUN_BITS {
                break;
            }
            table.pieces[v][count] = entry.piece;
            count += 1;
            bits += entry.bits;
        }
        table.lengths[v] = (count as u8) << 4 | bits;
        v += 1;
    }
    table
};

// 駒種と色の組の順位。玉は最後に置いて数から除く。
const GROUPS: usize = BOARD_PIECE_TYPES.len() * 2;
const _: () = assert!(GROUPS + 2 <= 32);
const GROUP: [[u8; 2]; 16] = {
    let mut table = [[GROUPS as u8; 2]; 16];
    let mut i = 0;
    while i < BOARD_PIECE_TYPES.len() {
        table[BOARD_PIECE_TYPES[i] as usize] = [i as u8 * 2, i as u8 * 2 + 1];
        i += 1;
    }
    table
};

// 先頭位置は「自分より前の組の駒の数」。1 駒の寄与はそれ以降の
// 全ての組に +1。各 byte の合計は最大 81 で隣へ桁上がりしない。
const fn contribution(piece: Piece) -> [u64; 4] {
    let group = GROUP[piece.piece_type as usize][piece.color as usize] as usize;
    let mut result = [0; 4];
    let mut i = group + 1;
    while i <= GROUPS {
        result[i / 8] |= 1u64 << (8 * (i % 8));
        i += 1;
    }
    result
}

#[inline(always)]
const fn add_offsets(dst: &mut [u64; 4], src: &[u64; 4]) {
    let mut i = 0;
    while i < 4 {
        dst[i] = dst[i].wrapping_add(src[i]);
        i += 1;
    }
}

// 10 bit ごとの表を 32 KiB に収める。玉は PSV で別に符号化され、
// 盤の復号後に挿入しても他の駒の相対順は変わらない。
static RUN_OFFSETS: [[u64; 4]; 1 << RUN_BITS] = {
    let mut offsets = [[0; 4]; 1 << RUN_BITS];
    let mut i = 0;
    while i < offsets.len() {
        let mut j = 0;
        while j < (BOARD_RUNS.lengths[i] >> 4) as usize {
            add_offsets(&mut offsets[i], &contribution(BOARD_RUNS.pieces[i][j]));
            j += 1;
        }
        i += 1;
    }
    offsets
};

static LAST_OFFSETS: [[u64; 4]; 256] = {
    let mut table = [[0; 4]; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = contribution(BOARD[i].piece);
        i += 1;
    }
    table
};

/// 復号した盤と、その盤だけに有効な特徴順の先頭位置。
pub struct IndexedBoard {
    board: ShogiBoard,
    offsets: [u8; 32],
}

/// 特徴を列挙する間は盤を変更できない。
#[derive(Clone, Copy)]
pub struct FeatureBoard<'a> {
    board: &'a ShogiBoard,
    offsets: Option<&'a [u8; 32]>,
}

impl IndexedBoard {
    pub fn features(&self) -> FeatureBoard<'_> {
        FeatureBoard {
            board: &self.board,
            offsets: Some(&self.offsets),
        }
    }
}

impl<'a> FeatureBoard<'a> {
    pub fn board(self) -> &'a ShogiBoard {
        self.board
    }
}

/// 手駒の符号。`slot` は 色 × 7 + 駒種で、駒箱の駒は `count` が 0。
#[derive(Clone, Copy)]
struct HandEntry {
    slot: u8,
    count: u8,
    bits: u8,
}

static HAND_COUNTS: [HandEntry; 128] = {
    let mut table = [HandEntry {
        slot: 0,
        count: 0,
        bits: 0,
    }; 128];
    let mut v = 0;
    while v < table.len() {
        let entry = HAND[v];
        let index = Hand::piece_index(entry.piece.piece_type).unwrap();
        table[v] = HandEntry {
            slot: (entry.piece.color as usize * 7 + index) as u8,
            count: !entry.piecebox as u8,
            bits: entry.bits,
        };
        v += 1;
    }
    table
};

/// 局面データを、末尾を越えた bit を 0 として読む。
struct PackedBits {
    data: [u8; 64],
    cursor: usize,
}

impl PackedBits {
    /// 1 回の `window` で得られる bit 数の下限。
    const WINDOW: u32 = 57;

    fn new(sfen: &PackedSfen, cursor: usize) -> Self {
        let mut data = [0; 64];
        data[..32].copy_from_slice(&sfen.data);
        Self { data, cursor }
    }

    #[inline(always)]
    fn window(&self) -> u64 {
        let at = self.cursor / 8;
        let word = u64::from_le_bytes(self.data[at..at + 8].try_into().unwrap());
        word >> (self.cursor % 8)
    }
}

/// LSB-first ビットストリーム
pub struct BitStream<'a> {
    data: &'a [u8],
    bit_cursor: usize,
    /// ビット単位の上限（これ以上は読み出し不可）
    bit_limit: usize,
}

impl<'a> BitStream<'a> {
    /// 新しいビットストリームを作成
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_cursor: 0,
            bit_limit: data.len() * 8,
        }
    }

    /// 現在のカーソル位置（ビット単位）
    #[inline]
    pub fn cursor(&self) -> usize {
        self.bit_cursor
    }

    /// 読み出し可能かどうか
    #[inline]
    pub fn can_read(&self) -> bool {
        self.bit_cursor < self.bit_limit
    }

    /// 1ビット読み出し（境界チェック付き）
    ///
    /// 境界を超えた場合は false を返す（安全なデフォルト）
    #[inline]
    pub fn read_bit(&mut self) -> bool {
        if self.bit_cursor >= self.bit_limit {
            return false;
        }
        let byte_pos = self.bit_cursor / 8;
        let bit_pos = self.bit_cursor % 8;
        let bit = (self.data[byte_pos] >> bit_pos) & 1;
        self.bit_cursor += 1;
        bit != 0
    }

    /// nビット読み出し（最大32ビット）
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> u32 {
        let mut result = 0u32;
        for i in 0..n {
            if self.read_bit() {
                result |= 1 << i;
            }
        }
        result
    }

    /// カーソルを進めずに n bit を先読みする (LSB-first, n ≤ 25)。
    ///
    /// 末尾を越えた bit は 0 とする。
    #[inline]
    pub fn peek_bits(&self, n: u8) -> u32 {
        debug_assert!(n <= 25, "peek_bits supports up to 25 bits (32 - 7 = 25)");
        let bit_off = (self.bit_cursor % 8) as u32;
        // bit_cursor が bit_limit を越え (advance で進めた後等)、(bit_cursor / 8)
        // が data.len() を越えても panic しないよう clamp する。clamp 後の
        // [start..start+copy_len] は常に `data` の有効 sub-slice。
        let start = (self.bit_cursor / 8).min(self.data.len());

        let mut buf = [0u8; 4];
        let copy_len = (self.data.len() - start).min(buf.len());
        buf[..copy_len].copy_from_slice(&self.data[start..start + copy_len]);
        let word = u32::from_le_bytes(buf);

        let mask: u32 = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        (word >> bit_off) & mask
    }

    /// カーソルを n bit 進める。`peek_bits` で取り出した bit の消費に使う。
    ///
    /// `read_bit` と違い OOB clamp はしない (bit_cursor は bit_limit を越え得る)。
    /// 越えた後の `read_bit` は false を返すので decode loop 側で問題ない。
    #[inline]
    pub fn advance(&mut self, n: usize) {
        self.bit_cursor += n;
    }
}

// =============================================================================
// PackedSfen (32バイト)
// =============================================================================

/// Huffman符号化された局面データ (32バイト)
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PackedSfen {
    pub data: [u8; 32],
}

impl PackedSfen {
    /// バイト配列への参照を取得
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.data
    }

    /// バイト配列への可変参照を取得
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 32] {
        &mut self.data
    }
}

// =============================================================================
// PackedSfenValue (40バイト)
// =============================================================================

/// 教師データ 1 局面 (40 バイト固定、PackedSfen + score/move/ply/WDL)。
///
/// これが `SparseInputType::RequiredDataType` として使用される。
///
/// メモリレイアウト:
/// - bytes 0-31:  PackedSfen (32 bytes)
/// - bytes 32-33: score (i16, little-endian)
/// - bytes 34-35: move16 (u16, little-endian)
/// - bytes 36-37: game_ply (u16, little-endian)
/// - byte 38:     game_result (i8)
/// - byte 39:     padding (u8)
///
/// dual-label PSV variant (`nnue-train` の `--dual-label-psv`) は bytes 34-35 を
/// DL score (i16 LE)、byte 39 bit0 を entered gate bit として転用する。形式を
/// 区別する field は無いため、dual-label file に対して `move16()` を指し手として
/// 解釈してはならない。
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSfenValue {
    data: [u8; 40],
}

impl Default for PackedSfenValue {
    fn default() -> Self {
        Self { data: [0u8; 40] }
    }
}

// SAFETY: `PackedSfenValue` は `[u8; 40]` 1 個だけを持つ POD (内部可変性・生ポインタ無し)
// なので thread 間で安全に送受信・共有できる。
unsafe impl Send for PackedSfenValue {}
unsafe impl Sync for PackedSfenValue {}

impl PackedSfenValue {
    /// PackedSfen 部分 (先頭 32 bytes) への参照を取得。
    pub fn sfen(&self) -> &PackedSfen {
        // SAFETY:
        // - `PackedSfen` は `#[repr(C)]` で唯一の field が `[u8; 32]` → サイズ 32 bytes、
        //   align = 1。`PackedSfenValue` (`#[repr(C)]`、field は `[u8; 40]`) の先頭 32 bytes が
        //   ちょうど `PackedSfen` の中身に対応する (PSV wire 形式の bytes 0-31)。
        // - `self.data.as_ptr()` は offset 0 を指し、`PackedSfen` の align=1 を満たす。
        // - `[u8; N]` には不正ビットパターンが無いので、任意のバイト列が valid な `PackedSfen`。
        // - 返す参照のライフタイムは `&self` に縛られる (data は `self` が所有)。
        unsafe { &*(self.data.as_ptr() as *const PackedSfen) }
    }

    /// 評価値を取得（手番側視点）
    pub fn score(&self) -> i16 {
        i16::from_le_bytes([self.data[32], self.data[33]])
    }

    /// 評価値を上書きする（手番側視点、wire 形式 bytes 32-33、little-endian）
    pub fn set_score(&mut self, score: i16) {
        self.data[32..34].copy_from_slice(&score.to_le_bytes());
    }

    /// 指し手を取得
    pub fn move16(&self) -> u16 {
        u16::from_le_bytes([self.data[34], self.data[35]])
    }

    /// 手数を取得
    pub fn game_ply(&self) -> u16 {
        u16::from_le_bytes([self.data[36], self.data[37]])
    }

    /// 勝敗結果を取得
    /// 1=手番側の勝ち, 0=引き分け, -1=手番側の負け
    pub fn game_result(&self) -> i8 {
        self.data[38] as i8
    }

    /// バイトスライスへの参照を取得
    pub fn as_bytes(&self) -> &[u8; 40] {
        &self.data
    }

    /// バイトスライスへの可変参照を取得
    pub fn as_bytes_mut(&mut self) -> &mut [u8; 40] {
        &mut self.data
    }

    /// 局面をデコードして ShogiBoard を返す
    pub fn decode(&self) -> ShogiBoard {
        ShogiBoard::from_packed_sfen(self)
    }

    /// 盤駒の特徴を並べるための先頭位置も復号と同時に求める。
    pub fn decode_indexed(&self) -> IndexedBoard {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: 実行 CPU が AVX2 をサポートすることを確認した。
            return unsafe { self.decode_indexed_avx2() };
        }
        self.decode_indexed_inner()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn decode_indexed_avx2(&self) -> IndexedBoard {
        self.decode_indexed_inner()
    }

    #[inline(always)]
    fn decode_indexed_inner(&self) -> IndexedBoard {
        let mut offsets = [0; 32];
        let board = ShogiBoard::unpack::<true, true>(self, &mut offsets);
        IndexedBoard { board, offsets }
    }

    /// 手駒を空のままにして、盤面・玉・手番などだけをデコードする
    pub fn decode_without_hands(&self) -> ShogiBoard {
        ShogiBoard::unpack::<false, false>(self, &mut [0; 32])
    }
}

// =============================================================================
// ShogiBoard - デコード済み局面
// =============================================================================

/// デコード済みの将棋局面
///
/// PackedSfenValue からデコードした結果を保持。
/// `map_features` で使用する。
#[derive(Clone)]
pub struct ShogiBoard {
    /// 盤面 (81マス)
    pub board: [Piece; 81],
    /// 先手の持ち駒
    pub black_hand: Hand,
    /// 後手の持ち駒
    pub white_hand: Hand,
    /// 手番
    pub side_to_move: Color,
    /// 先手玉の位置
    pub black_king_sq: Square,
    /// 後手玉の位置
    pub white_king_sq: Square,
    /// 評価値
    pub score: i16,
    /// 勝敗結果
    pub result: i8,
    /// 手数
    pub ply: u16,
}

impl Default for ShogiBoard {
    fn default() -> Self {
        Self {
            board: [Piece::NONE; 81],
            black_hand: Hand::EMPTY,
            white_hand: Hand::EMPTY,
            side_to_move: Color::Black,
            black_king_sq: Square::NONE,
            white_king_sq: Square::NONE,
            score: 0,
            result: 0,
            ply: 0,
        }
    }
}

impl ShogiBoard {
    /// PackedSfenValue からデコード
    pub fn from_packed_sfen(psv: &PackedSfenValue) -> Self {
        Self::unpack::<true, false>(psv, &mut [0; 32])
    }

    #[inline(always)]
    fn unpack<const HANDS: bool, const INDEX: bool>(
        psv: &PackedSfenValue,
        offsets: &mut [u8; 32],
    ) -> Self {
        let mut board = ShogiBoard {
            score: psv.score(),
            result: psv.game_result(),
            ply: psv.game_ply(),
            ..Default::default()
        };

        let data = &psv.sfen().data;
        board.side_to_move = if data[0] & 1 != 0 {
            Color::White
        } else {
            Color::Black
        };
        let black_king_idx = data[0] >> 1;
        let white_king_idx = data[1] & 127;
        board.black_king_sq = Square(black_king_idx);
        board.white_king_sq = Square(white_king_idx);

        // 記録は玉のマスを飛ばして詰めてある。盤の末尾に寄せて展開し、玉より前のマスを戻す。
        let first_king = usize::from(black_king_idx.min(white_king_idx)).min(81);
        let last_king = usize::from(black_king_idx.max(white_king_idx)).min(81);
        let kings =
            usize::from(first_king < 81) + usize::from(last_king < 81 && last_king != first_king);
        let mut bits = PackedBits::new(psv.sfen(), 15);
        let mut sq = kings;
        let mut totals = [0u64; 4];
        const RUNS_PER_WINDOW: usize = (PackedBits::WINDOW / RUN_BITS) as usize;
        while sq + RUNS_PER_WINDOW * RUN_SQUARES <= 81 {
            let mut window = bits.window();
            for _ in 0..RUNS_PER_WINDOW {
                let index = (window as usize) & ((1 << RUN_BITS) - 1);
                let lengths = BOARD_RUNS.lengths[index];
                if INDEX {
                    add_offsets(&mut totals, &RUN_OFFSETS[index]);
                }
                board.board[sq..sq + RUN_SQUARES].copy_from_slice(&BOARD_RUNS.pieces[index]);
                window >>= lengths & 15;
                bits.cursor += usize::from(lengths & 15);
                sq += usize::from(lengths >> 4);
            }
        }
        while sq + RUN_SQUARES <= 81 {
            let index = (bits.window() as usize) & ((1 << RUN_BITS) - 1);
            let lengths = BOARD_RUNS.lengths[index];
            if INDEX {
                add_offsets(&mut totals, &RUN_OFFSETS[index]);
            }
            board.board[sq..sq + RUN_SQUARES].copy_from_slice(&BOARD_RUNS.pieces[index]);
            bits.cursor += usize::from(lengths & 15);
            sq += usize::from(lengths >> 4);
        }
        // 続く手駒の符号を盤のマスとして読まないよう、残りは 1 マスずつ読む。
        while sq < 81 {
            let index = (bits.window() as usize) & 255;
            let entry = &BOARD[index];
            board.board[sq] = entry.piece;
            if INDEX {
                add_offsets(&mut totals, &LAST_OFFSETS[index]);
            }
            bits.cursor += usize::from(entry.bits);
            sq += 1;
        }
        // 各 byte の合計は 81 以下なので隣の組への桁上がりはない。
        if INDEX {
            for (out, word) in offsets.as_chunks_mut::<8>().0.iter_mut().zip(totals) {
                *out = word.to_le_bytes();
            }
        }
        if kings > 0 {
            board.board.copy_within(kings..first_king + kings, 0);
        }
        if kings == 2 {
            board
                .board
                .copy_within(first_king + 2..last_king + 1, first_king + 1);
        }
        if black_king_idx < 81 {
            board.board[black_king_idx as usize] = Piece::new(Color::Black, PieceType::King);
        }
        if white_king_idx < 81 {
            board.board[white_king_idx as usize] = Piece::new(Color::White, PieceType::King);
        }

        if HANDS {
            let mut counts = [0u8; 16];
            while bits.cursor < 256 {
                let mut window = bits.window();
                for _ in 0..PackedBits::WINDOW / 7 {
                    if bits.cursor >= 256 {
                        break;
                    }
                    let entry = &HAND_COUNTS[(window & 127) as usize];
                    counts[usize::from(entry.slot & 15)] += entry.count;
                    window >>= entry.bits;
                    bits.cursor += usize::from(entry.bits);
                }
            }
            board.black_hand.counts.copy_from_slice(&counts[..7]);
            board.white_hand.counts.copy_from_slice(&counts[7..14]);
        }

        board
    }

    /// 指定マスの駒を取得
    #[inline]
    pub fn piece_on(&self, sq: Square) -> Piece {
        self.board[sq.index()]
    }

    /// 指定色の玉位置を取得
    #[inline]
    pub fn king_square(&self, color: Color) -> Square {
        match color {
            Color::Black => self.black_king_sq,
            Color::White => self.white_king_sq,
        }
    }

    /// 指定色の持ち駒を取得
    #[inline]
    pub fn hand(&self, color: Color) -> &Hand {
        match color {
            Color::Black => &self.black_hand,
            Color::White => &self.white_hand,
        }
    }

    /// 盤上の指定色・駒種の駒を列挙
    pub fn pieces(&self, color: Color, pt: PieceType) -> impl Iterator<Item = Square> + '_ {
        self.board
            .iter()
            .enumerate()
            .filter(move |(_, p)| p.color == color && p.piece_type == pt)
            .map(|(i, _)| Square(i as u8))
    }

    /// 駒 (玉を含む) のあるマスの bit。
    #[inline]
    pub fn occupied_squares(&self) -> u128 {
        #[cfg(target_arch = "x86_64")]
        {
            // SSE2 は x86_64 で必ず使える。
            use core::arch::x86_64::{
                __m128i, _mm_and_si128, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8,
                _mm_packs_epi16, _mm_set1_epi16, _mm_setzero_si128,
            };
            const { assert!(size_of::<Piece>() == 2 && std::mem::offset_of!(Piece, piece_type) == 0) }
            let mut empty = 0u128;
            // SAFETY: 80 マスまでの 16 マスずつを読むので、`board` の 81 マスを越えない。
            // `Piece` は隙間のない 2 byte で、下位の byte が駒種。
            unsafe {
                let board = self.board.as_ptr();
                let piece_type = _mm_set1_epi16(0xff);
                let zero = _mm_setzero_si128();
                let empty_squares = |at: usize| {
                    let pieces = _mm_loadu_si128(board.add(at).cast::<__m128i>());
                    _mm_cmpeq_epi16(_mm_and_si128(pieces, piece_type), zero)
                };
                for at in (0..80).step_by(16) {
                    let squares = _mm_packs_epi16(empty_squares(at), empty_squares(at + 8));
                    empty |= (_mm_movemask_epi8(squares) as u32 as u128) << at;
                }
            }
            empty |= u128::from(self.board[80].is_none()) << 80;
            !empty & ((1 << 81) - 1)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut occupied = 0;
            for (sq, piece) in self.board.iter().enumerate() {
                occupied |= u128::from(piece.is_some()) << sq;
            }
            occupied
        }
    }

    /// 盤上の駒 (玉以外) を `BOARD_PIECE_TYPES` の順 × 先手・後手 × マスの昇順で
    /// `f(何番目か, 駒, マス)` へ渡し、駒の数を返す。`f` の呼び出しはマスの昇順で、
    /// 並びは「何番目か」が表す。
    #[inline(always)]
    pub fn place_board_pieces<F: FnMut(usize, Piece, Square)>(&self, f: F) -> usize {
        self.feature_board().place_board_pieces(f)
    }

    pub fn feature_board(&self) -> FeatureBoard<'_> {
        FeatureBoard {
            board: self,
            offsets: None,
        }
    }
}

impl FeatureBoard<'_> {
    /// 盤面の復号時に先頭位置を求めたときは、駒の数を調べる走査を省く。
    #[inline(always)]
    pub fn place_board_pieces(self, mut f: impl FnMut(usize, Piece, Square)) -> usize {
        let board = self.board;
        let group =
            |piece: Piece| usize::from(GROUP[piece.piece_type as usize & 15][piece.color as usize]);
        let occupied = board.occupied_squares();
        let mut starts = if let Some(offsets) = self.offsets {
            *offsets
        } else {
            let mut starts = [0u8; 32];
            for_each_bit(occupied, |sq| starts[group(board.board[sq]) + 1] += 1);
            // 各 byte の累積和は最大 81。桁上がりがないので、下位から
            // 8 組ずつ同時に足し、最後の byte だけを次の組へ繰り越せる。
            let mut carry = 0u64;
            for group in starts.as_chunks_mut::<8>().0 {
                let counts = u64::from_le_bytes(*group);
                let prefix = (counts + carry).wrapping_mul(0x0101_0101_0101_0101);
                *group = prefix.to_le_bytes();
                carry = prefix >> 56;
            }
            starts
        };
        let pieces = usize::from(starts[GROUPS]);
        for_each_bit(occupied, |sq| {
            let piece = board.board[sq];
            let group = group(piece);
            if group < GROUPS {
                f(usize::from(starts[group]), piece, Square(sq as u8));
            }
            starts[group] += 1;
        });
        pieces
    }
}

impl ShogiBoard {
    /// 盤上の駒 (玉以外) を `BOARD_PIECE_TYPES` の順 × 先手・後手 × マスの昇順で
    /// `f(駒, マス)` へ渡す。`pieces(color, pt)` を同じ順に 26 回呼ぶのと同じ列になる。
    #[inline]
    pub fn for_each_board_piece<F: FnMut(Piece, Square)>(&self, mut f: F) {
        let mut sorted = [(Piece::NONE, Square::NONE); 81];
        let pieces = self.place_board_pieces(|at, piece, sq| sorted[at] = (piece, sq));
        for &(piece, sq) in &sorted[..pieces] {
            f(piece, sq);
        }
    }
}

/// 立っている bit の番号を昇順に渡す。
#[inline(always)]
fn for_each_bit(bits: u128, mut f: impl FnMut(usize)) {
    for (word, offset) in [(bits as u64, 0), ((bits >> 64) as u64, 64)] {
        let mut word = word;
        while word != 0 {
            f(offset + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

// =============================================================================
// Huffman デコード
// =============================================================================

/// Huffman 符号インデックスから PieceType に変換
const fn huffman_index_to_piece_type(idx: u8) -> PieceType {
    match idx {
        HUFFMAN_PAWN => PieceType::Pawn,
        HUFFMAN_LANCE => PieceType::Lance,
        HUFFMAN_KNIGHT => PieceType::Knight,
        HUFFMAN_SILVER => PieceType::Silver,
        HUFFMAN_BISHOP => PieceType::Bishop,
        HUFFMAN_ROOK => PieceType::Rook,
        HUFFMAN_GOLD => PieceType::Gold,
        _ => PieceType::None,
    }
}

// =============================================================================
// 対局結果 (inherent GameResult アクセサ)
// =============================================================================

impl PackedSfenValue {
    /// 対局結果 (raw i8 game_result から GameResult enum へ)。
    pub fn result(&self) -> crate::GameResult {
        match self.game_result() {
            r if r > 0 => crate::GameResult::Win,
            r if r < 0 => crate::GameResult::Loss,
            _ => crate::GameResult::Draw,
        }
    }
}

// =============================================================================
// テスト
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ---------------------------------------------------------------------
    // LUT 経由の decode と照合する reference 実装。`legacy_decode_*` は
    // HUFFMAN_TABLE を 1-bit ループ + 全 entry 線形 scan で復号する (LUT-free)。
    // ---------------------------------------------------------------------

    fn legacy_decode_board_piece(stream: &mut BitStream) -> Piece {
        let mut code = 0u32;
        let mut bits = 0u8;
        loop {
            code |= (stream.read_bit() as u32) << bits;
            bits += 1;
            for (idx, &(pattern, len)) in HUFFMAN_TABLE.iter().enumerate() {
                if bits == len && code == pattern {
                    if idx == 0 {
                        return Piece::NONE;
                    }
                    let base_pt = huffman_index_to_piece_type(idx as u8);
                    let promoted = if idx as u8 != HUFFMAN_GOLD {
                        stream.read_bit()
                    } else {
                        false
                    };
                    let color = if stream.read_bit() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    let pt = if promoted { base_pt.promote() } else { base_pt };
                    return Piece::new(color, pt);
                }
            }
            if bits > 6 {
                return Piece::NONE;
            }
        }
    }

    fn legacy_decode_hand_piece(stream: &mut BitStream) -> (Piece, bool) {
        let mut code = 0u32;
        let mut bits = 0u8;
        loop {
            code |= (stream.read_bit() as u32) << bits;
            bits += 1;
            for (idx, &(pattern, len)) in HUFFMAN_TABLE.iter().enumerate() {
                if idx == 0 {
                    continue;
                }
                let hand_pattern = pattern >> 1;
                let hand_len = len - 1;
                if bits == hand_len && code == hand_pattern {
                    let base_pt = huffman_index_to_piece_type(idx as u8);
                    let is_piecebox = if idx as u8 != HUFFMAN_GOLD {
                        stream.read_bit()
                    } else {
                        false
                    };
                    let color = if stream.read_bit() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    return (Piece::new(color, base_pt), is_piecebox);
                }
            }
            if bits > 5 {
                return (Piece::NONE, false);
            }
        }
    }

    fn assert_decode_matches_reference(psv: &PackedSfenValue) {
        let fast = psv.decode();
        let decoded = psv.decode_indexed();
        let portable = psv.decode_indexed_inner();
        assert_eq!(decoded.offsets, portable.offsets);
        assert_eq!(decoded.board.board, portable.board.board);
        let prepared = decoded.features();
        assert_eq!(fast.board, prepared.board().board);
        assert_eq!(fast.black_hand.counts, prepared.board().black_hand.counts);
        assert_eq!(fast.white_hand.counts, prepared.board().white_hand.counts);
        let mut a = Vec::new();
        let mut b = Vec::new();
        let n = fast.place_board_pieces(|i, p, s| a.push((i, p, s)));
        assert_eq!(n, prepared.place_board_pieces(|i, p, s| b.push((i, p, s))));
        assert_eq!(a, b);
        let slow = legacy_from_packed_sfen(psv);
        assert_eq!(fast.board, slow.board);
        assert_eq!(fast.black_hand.counts, slow.black_hand.counts);
        assert_eq!(fast.white_hand.counts, slow.white_hand.counts);
        assert_eq!(fast.side_to_move, slow.side_to_move);
        assert_eq!(fast.black_king_sq, slow.black_king_sq);
        assert_eq!(fast.white_king_sq, slow.white_king_sq);
        assert_eq!(
            (fast.score, fast.result, fast.ply),
            (slow.score, slow.result, slow.ply)
        );

        let board_only = psv.decode_without_hands();
        assert_eq!(board_only.board, slow.board);
        assert_eq!(board_only.black_hand.counts, [0; 7]);
        assert_eq!(board_only.white_hand.counts, [0; 7]);
        assert_eq!(board_only.side_to_move, slow.side_to_move);
        assert_eq!(board_only.black_king_sq, slow.black_king_sq);
        assert_eq!(board_only.white_king_sq, slow.white_king_sq);
    }

    #[test]
    fn every_run_at_every_bit_offset_matches_reference() {
        // 盤の両端・隣どうし・同じマス・盤外。
        const KINGS: [(u8, u8); 10] = [
            (0, 80),
            (80, 0),
            (0, 1),
            (80, 79),
            (40, 41),
            (44, 44),
            (0, 0),
            (80, 80),
            (127, 30),
            (81, 127),
        ];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut case = 0;
        for run in 0..1u64 << RUN_BITS {
            for offset in 0..8 {
                let mut psv = PackedSfenValue::default();
                for word in psv.data.chunks_exact_mut(8) {
                    // 半分は 0 の bit を増やし、空マスの多い盤にする。
                    let bits = random() & if case % 2 == 0 { u64::MAX } else { random() };
                    word.copy_from_slice(&bits.to_le_bytes());
                }
                let (black, white) = KINGS[case % KINGS.len()];
                psv.data[0] = black << 1 | case as u8 & 1;
                psv.data[1] = white | psv.data[1] & 128;
                let at = 15 + offset + (random() % 200) as usize / 8 * 8;
                for bit in 0..RUN_BITS as usize {
                    let (byte, mask) = ((at + bit) / 8, 1 << ((at + bit) % 8));
                    psv.data[byte] &= !mask;
                    psv.data[byte] |= if run >> bit & 1 != 0 { mask } else { 0 };
                }
                assert_decode_matches_reference(&psv);
                case += 1;
            }
        }
    }

    #[test]
    fn board_pieces_are_ordered_by_kind_color_and_square() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for density in [0, 20, 128, 256] {
            for _ in 0..200 {
                let mut board = ShogiBoard::default();
                for piece in &mut board.board {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    if (seed >> 32) % 256 < density {
                        let kind = PieceType::from_u8(((seed >> 40) % 15) as u8);
                        let color = [Color::Black, Color::White][(seed >> 60) as usize & 1];
                        *piece = Piece::new(color, kind);
                    }
                }
                let mut expected = Vec::new();
                for pt in BOARD_PIECE_TYPES {
                    for color in [Color::Black, Color::White] {
                        let squares = board.pieces(color, pt);
                        expected.extend(squares.map(|sq| (Piece::new(color, pt), sq)));
                    }
                }
                let mut actual = Vec::new();
                board.for_each_board_piece(|piece, sq| actual.push((piece, sq)));
                assert_eq!(actual, expected);
                let occupied = (0..81).filter(|&sq| board.board[sq].is_some());
                assert_eq!(
                    board.occupied_squares(),
                    occupied.fold(0, |bits, sq| bits | 1 << sq)
                );
            }
        }
    }

    #[test]
    fn arbitrary_packed_sfen_matches_reference() {
        let mut seed = 0x68b9_2c17_fa32_803du64;
        let mut psv = PackedSfenValue::default();
        for _ in 0..8192 {
            for word in psv.data.chunks_exact_mut(8) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                word.copy_from_slice(&seed.to_le_bytes());
            }
            assert_decode_matches_reference(&psv);
        }
        for byte in 0..=255 {
            psv.data.fill(byte);
            assert_decode_matches_reference(&psv);
        }
    }

    #[test]
    fn all_non_king_pieces_in_hand_match_reference() {
        let mut psv = PackedSfenValue::default();
        psv.data[0] = (44 << 1) | 1;
        psv.data[1] = 36;
        let mut cursor = 15 + 79;
        for (idx, count) in [0, 18, 4, 4, 4, 2, 2, 4].into_iter().enumerate() {
            let (code, len) = HUFFMAN_TABLE[idx];
            for _ in 0..count {
                for bit in 1..len {
                    psv.data[cursor / 8] |= (((code >> bit) & 1) as u8) << (cursor % 8);
                    cursor += 1;
                }
                cursor += if idx == HUFFMAN_GOLD as usize { 1 } else { 2 };
            }
        }
        assert_eq!(cursor, 256);
        assert_decode_matches_reference(&psv);
        assert_eq!(psv.decode().black_hand.pawn(), 18);
    }

    fn legacy_from_packed_sfen(psv: &PackedSfenValue) -> ShogiBoard {
        let mut board = ShogiBoard {
            score: psv.score(),
            result: psv.game_result(),
            ply: psv.game_ply(),
            ..Default::default()
        };
        let mut stream = BitStream::new(&psv.sfen().data);

        board.side_to_move = if stream.read_bit() {
            Color::White
        } else {
            Color::Black
        };
        let black_king_idx = stream.read_bits(7) as u8;
        let white_king_idx = stream.read_bits(7) as u8;
        board.black_king_sq = Square(black_king_idx);
        board.white_king_sq = Square(white_king_idx);
        if black_king_idx < 81 {
            board.board[black_king_idx as usize] = Piece::new(Color::Black, PieceType::King);
        }
        if white_king_idx < 81 {
            board.board[white_king_idx as usize] = Piece::new(Color::White, PieceType::King);
        }
        for sq_idx in 0..81u8 {
            if sq_idx == black_king_idx || sq_idx == white_king_idx {
                continue;
            }
            board.board[sq_idx as usize] = legacy_decode_board_piece(&mut stream);
        }
        while stream.cursor() < 256 {
            let (piece, is_piecebox) = legacy_decode_hand_piece(&mut stream);
            if is_piecebox {
                continue;
            }
            let pt = piece.piece_type;
            match piece.color {
                Color::Black => board.black_hand.add(pt, 1),
                Color::White => board.white_hand.add(pt, 1),
            }
        }
        board
    }
}
