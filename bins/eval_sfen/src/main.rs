use std::path::{Path, PathBuf};

use clap::Parser;
use nnue_format::dense_concat::QuantisedBiases;
use nnue_format::layerstack_weights::{
    DEFAULT_L1_OUT, DEFAULT_L2_OUT, FV_SCALE, LEGACY_IMPLICIT_NUM_BUCKETS,
    LEGACY_NNUE_VERSION_BUCKETS9, NNUE_VERSION, QA, QB, feature_spec_from_arch,
};
use nnue_format::{LayerStackHead, LayerStackWeights};
use nnue_train::dataloader::BucketMode;
use shogi_features::{FeatureSet, FeatureSetSpec, KINGRANK9_NUM_BUCKETS, ShogiProgressKPAbs};
use shogi_format::ShogiBoard;
use shogi_format::types::{Color, Hand, Piece, PieceType, Square};

const L1_SKIP: usize = 1;
const STARTPOS_SFEN: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

#[derive(Parser)]
struct Args {
    /// Quantised LayerStack net (supports base / Threat= / EffectBucket= arch tokens).
    #[arg(long)]
    nnue_file: PathBuf,

    /// Bucket assignment used when the net was trained: progresskpabs,
    /// progresskpabsq16 or kingrank9. The deprecated spelling progress8kpabs is
    /// accepted as an alias of progresskpabs. Nets with ls_bucket metadata use it automatically.
    #[arg(long, default_value = "progresskpabs")]
    bucket_mode: String,

    /// Progress coefficient file. Required in progresskpabs / progresskpabsq16 mode and unused in kingrank9 mode.
    #[arg(long)]
    progress_coeff: Option<PathBuf>,

    /// Quantised LayerStack output scale used to convert raw NNUE output to centipawns.
    #[arg(long, default_value_t = FV_SCALE)]
    fv_scale: i32,

    #[arg(long)]
    sfen: Vec<String>,

    #[arg(long)]
    debug: bool,
}

/// bucket mode と関連引数・net 格納値の整合を検証し、progress 系 mode なら coefficient
/// file の path を返す。
///
/// - progresskpabs / progresskpabsq16: `--progress-coeff` 必須 (指定 path を `Some` で返す)。
/// - kingrank9: net の格納 bucket 数は 9 のみ、`--progress-coeff` は不可。
fn validate_mode_args(
    mode: BucketMode,
    progress_coeff: Option<&Path>,
    stored_num_buckets: usize,
) -> Result<Option<&Path>, String> {
    match mode {
        BucketMode::ProgressKpAbs | BucketMode::ProgressKpAbsQ16 => progress_coeff
            .ok_or_else(|| {
                format!(
                    "--progress-coeff is required with --bucket-mode {}",
                    mode.canonical_name()
                )
            })
            .map(Some),
        BucketMode::Spec(spec) => {
            if spec.num_buckets() != stored_num_buckets {
                return Err("bucket spec does not match stored bucket count".into());
            }
            if progress_coeff.is_some() {
                return Err("--progress-coeff is not used with spec routing".into());
            }
            Ok(None)
        }
        BucketMode::KingRank9 => {
            if stored_num_buckets != KINGRANK9_NUM_BUCKETS {
                return Err(format!(
                    "--bucket-mode kingrank9 requires a 9-bucket net (file has {stored_num_buckets})"
                ));
            }
            if progress_coeff.is_some() {
                return Err(
                    "--progress-coeff is not used with --bucket-mode kingrank9; remove it".into(),
                );
            }
            Ok(None)
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let (weights, spec, biases) = load_layerstack(&std::fs::read(&args.nnue_file)?)?;
    let (mode, warning) = if let Some(spec) = weights.bucket_spec {
        if !matches!(args.bucket_mode.as_str(), "progresskpabs" | "spec") {
            return Err("--bucket-mode conflicts with net ls_bucket metadata".into());
        }
        (BucketMode::Spec(spec), None)
    } else {
        BucketMode::parse_cli(&args.bucket_mode)?
    };
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    if let Some(path) =
        validate_mode_args(mode, args.progress_coeff.as_deref(), weights.num_buckets)?
    {
        ShogiProgressKPAbs::load_from_bin(path)
            .map_err(|e| format!("failed to load progress coeff: {e}"))?;
    }
    let positions = if args.sfen.is_empty() {
        vec!["startpos".to_string()]
    } else {
        args.sfen
    };

    for pos in positions {
        let board = parse_position(&pos)?;
        let bucket = usize::from(mode.bucket_board(&board, weights.num_buckets));
        let raw = forward_one_raw(&weights, spec, &biases, &board, bucket)?;
        let cp = raw / i64::from(args.fv_scale);
        if args.debug {
            eprintln!("{pos}\tbucket={bucket}\traw={raw}\tcp={cp}");
        }
        println!("{cp}");
    }
    Ok(())
}

fn load_layerstack(
    mut bytes: &[u8],
) -> Result<(LayerStackWeights, FeatureSetSpec, QuantisedBiases), Box<dyn std::error::Error>> {
    let meta = read_arch_meta(bytes)?;
    let spec = feature_spec_from_arch(FeatureSet::HalfKaHmMerged, meta.arch, meta.ft_out)?;
    let with_psqt = LayerStackHead::from_arch(meta.arch)? == LayerStackHead::DenseConcat
        && meta.arch.split(',').any(|token| token.starts_with("PSQT="));
    let (weights, biases) = LayerStackWeights::load_quantised_for_integer_eval(
        &mut bytes,
        spec,
        meta.ft_out,
        meta.l1_out,
        meta.l2_out,
        meta.num_buckets,
        with_psqt,
    )?;
    Ok((weights, spec, biases))
}

struct ArchMeta<'a> {
    arch: &'a str,
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
}

fn read_arch_meta(bytes: &[u8]) -> Result<ArchMeta<'_>, Box<dyn std::error::Error>> {
    if bytes.len() < 16 {
        return Err("NNUE file is too short".into());
    }
    let version = u32::from_le_bytes(bytes[0..4].try_into().expect("slice has 4 bytes"));
    if version != NNUE_VERSION && version != LEGACY_NNUE_VERSION_BUCKETS9 {
        return Err(format!("unsupported NNUE version: {version:#x}").into());
    }
    let arch_len = u32::from_le_bytes(bytes[8..12].try_into().expect("slice has 4 bytes")) as usize;
    let arch_start = 12;
    let arch_end = arch_start + arch_len;
    if arch_end > bytes.len() {
        return Err("NNUE arch string extends past end of file".into());
    }
    let arch = std::str::from_utf8(&bytes[arch_start..arch_end])?;
    let num_buckets = if version == LEGACY_NNUE_VERSION_BUCKETS9 {
        LEGACY_IMPLICIT_NUM_BUCKETS
    } else {
        if arch_end + 4 > bytes.len() {
            return Err("NNUE num_buckets field extends past end of file".into());
        }
        u32::from_le_bytes(
            bytes[arch_end..arch_end + 4]
                .try_into()
                .expect("slice has 4 bytes"),
        ) as usize
    };
    if num_buckets == 0 {
        return Err("NNUE num_buckets field is 0".into());
    }
    let affine_outs = parse_affine_outs(arch);
    Ok(ArchMeta {
        arch,
        ft_out: parse_between(arch, "->", "x2]")?,
        l1_out: affine_outs.last().copied().unwrap_or(DEFAULT_L1_OUT),
        l2_out: affine_outs.get(1).copied().unwrap_or(DEFAULT_L2_OUT),
        num_buckets,
    })
}

fn parse_affine_outs(arch: &str) -> Vec<usize> {
    let needle = "AffineTransform[";
    let mut start = 0usize;
    let mut vals = Vec::new();
    while let Some(pos) = arch[start..].find(needle) {
        let absolute = start + pos + needle.len();
        if let Some(end) = arch[absolute..].find("<-")
            && let Ok(v) = arch[absolute..absolute + end].parse()
        {
            vals.push(v);
        }
        start = absolute;
    }
    vals
}

fn parse_between(
    s: &str,
    start_pat: &str,
    end_pat: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    let start = s
        .find(start_pat)
        .ok_or_else(|| format!("missing `{start_pat}` in arch string"))?
        + start_pat.len();
    let end = s[start..]
        .find(end_pat)
        .ok_or_else(|| format!("missing `{end_pat}` in arch string"))?
        + start;
    Ok(s[start..end].parse()?)
}

fn forward_one_raw(
    weights: &LayerStackWeights,
    spec: FeatureSetSpec,
    biases: &QuantisedBiases,
    board: &ShogiBoard,
    bucket: usize,
) -> Result<i64, Box<dyn std::error::Error>> {
    let ft_out = weights.ft_b.len();
    let mut stm_idx = vec![-1_i32; spec.max_active()];
    let mut nstm_idx = vec![-1_i32; spec.max_active()];
    let active = spec.extract_active_features(board, &mut stm_idx, &mut nstm_idx);
    if active > stm_idx.len() {
        return Err(format!(
            "active feature count {active} exceeds buffer capacity {}",
            stm_idx.len()
        )
        .into());
    }

    let mut stm_ft = vec![0i32; ft_out];
    let mut nstm_ft = vec![0i32; ft_out];
    sparse_ft_forward_raw(
        weights,
        &stm_idx[..active],
        &mut stm_ft,
        ft_out,
        spec.ft_in(),
    );
    sparse_ft_forward_raw(
        weights,
        &nstm_idx[..active],
        &mut nstm_ft,
        ft_out,
        spec.ft_in(),
    );
    for (raw, bias) in stm_ft.iter_mut().zip(&weights.ft_b) {
        *raw += quant_i32(*bias, weights.ft_qa.scale());
    }
    for (raw, bias) in nstm_ft.iter_mut().zip(&weights.ft_b) {
        *raw += quant_i32(*bias, weights.ft_qa.scale());
    }

    let mut transformed = vec![0u8; ft_out];
    pairwise_crelu_to_u8(&stm_ft, &mut transformed[..ft_out / 2], weights.ft_qa);
    pairwise_crelu_to_u8(&nstm_ft, &mut transformed[ft_out / 2..], weights.ft_qa);

    if weights.head == LayerStackHead::DenseConcat {
        let raw =
            nnue_format::dense_concat::forward_quantised(weights, biases, bucket, &transformed);
        let psqt = if let Some(psqt) = &weights.psqt_w {
            let sum = |indices: &[i32]| -> i64 {
                indices
                    .iter()
                    .filter_map(|&index| usize::try_from(index).ok())
                    .map(|index| {
                        i64::from(quant_i32(
                            psqt[index * weights.num_buckets + bucket],
                            QA * QB,
                        ))
                    })
                    .sum()
            };
            (sum(&stm_idx[..active]) - sum(&nstm_idx[..active])) / 2
        } else {
            0
        };
        return Ok(i64::from(raw) + psqt);
    }

    let l1_out = weights.l1_b.len() / weights.num_buckets;
    let l2_out = weights.l2_b.len() / weights.num_buckets;
    let l1_effective = l1_out
        .checked_sub(L1_SKIP)
        .ok_or("l1_out must be larger than L1_SKIP")?;
    let l2_in = l1_effective * 2;

    let mut l1_total = vec![0i32; l1_out];
    affine_u8_i8(
        &transformed,
        &weights.l1_w[bucket * l1_out * ft_out..(bucket + 1) * l1_out * ft_out],
        &weights.l1_b[bucket * l1_out..(bucket + 1) * l1_out],
        &mut l1_total,
        ft_out,
        l1_out,
    );

    let mut l2_input = vec![0u8; l2_in];
    l1_sqr_clipped_relu(&l1_total[..l1_effective], &mut l2_input);

    let mut l2_dense_out = vec![0i32; l2_out];
    affine_u8_i8(
        &l2_input,
        &weights.l2_w[bucket * l2_out * l2_in..(bucket + 1) * l2_out * l2_in],
        &weights.l2_b[bucket * l2_out..(bucket + 1) * l2_out],
        &mut l2_dense_out,
        l2_in,
        l2_out,
    );
    let l2_act: Vec<u8> = l2_dense_out.iter().map(|&v| crelu_i32_to_u8(v)).collect();

    let mut out = [0i32; 1];
    affine_u8_i8(
        &l2_act,
        &weights.l3_w[bucket * l2_out..(bucket + 1) * l2_out],
        &weights.l3_b[bucket..bucket + 1],
        &mut out,
        l2_out,
        1,
    );

    Ok(i64::from(out[0] + l1_total[l1_effective]))
}

fn sparse_ft_forward_raw(
    weights: &LayerStackWeights,
    indices: &[i32],
    out: &mut [i32],
    ft_out: usize,
    ft_in: usize,
) {
    for &idx in indices {
        if idx < 0 || idx as usize >= ft_in {
            continue;
        }
        let (base, width) = weights.feature_set.ft_row_layout(idx as usize, ft_out);
        for col in 0..width {
            let row = if col < width / 2 {
                col
            } else {
                ft_out / 2 + col - width / 2
            };
            out[row] += quant_i32(weights.ft_w[base + col], weights.ft_qa.scale());
        }
    }
}

fn pairwise_crelu_to_u8(
    input: &[i32],
    output: &mut [u8],
    ft_qa: nnue_format::layerstack_weights::FtQa,
) {
    let half = input.len() / 2;
    debug_assert_eq!(output.len(), half);
    let scale = ft_qa.scale();
    let shift = ft_qa.product_shift();
    for i in 0..half {
        let a = input[i].clamp(0, scale);
        let b = input[half + i].clamp(0, scale);
        output[i] = ((a * b) >> shift) as u8;
    }
}

fn l1_sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    let main_dim = input.len();
    debug_assert_eq!(output.len(), main_dim * 2);
    for (i, &val) in input.iter().enumerate() {
        let v64 = val as i64;
        output[i] = ((v64 * v64) >> 19).clamp(0, 127) as u8;
        output[main_dim + i] = crelu_i32_to_u8(val);
    }
}

fn crelu_i32_to_u8(val: i32) -> u8 {
    (val >> 6).clamp(0, 127) as u8
}

fn affine_u8_i8(
    input: &[u8],
    weights: &[f32],
    bias: &[f32],
    output: &mut [i32],
    in_dim: usize,
    out_dim: usize,
) {
    debug_assert_eq!(input.len(), in_dim);
    debug_assert_eq!(output.len(), out_dim);
    for out_idx in 0..out_dim {
        let mut sum = quant_i32(bias[out_idx], QA * QB);
        let row = &weights[out_idx * in_dim..(out_idx + 1) * in_dim];
        for (&x, &w) in input.iter().zip(row) {
            sum += x as i32 * quant_i32(w, QB);
        }
        output[out_idx] = sum;
    }
}

fn quant_i32(value: f32, scale: i32) -> i32 {
    (value * scale as f32).round() as i32
}

fn parse_position(input: &str) -> Result<ShogiBoard, String> {
    let mut tokens: Vec<&str> = input.split_whitespace().collect();
    if tokens.first() == Some(&"position") {
        tokens.remove(0);
    }
    if tokens.is_empty() || tokens[0] == "startpos" {
        let mut board = parse_sfen(STARTPOS_SFEN)?;
        if let Some(moves_idx) = tokens.iter().position(|&t| t == "moves") {
            apply_moves(&mut board, &tokens[moves_idx + 1..])?;
        }
        return Ok(board);
    }
    if tokens[0] != "sfen" {
        return parse_sfen(input);
    }
    if tokens.len() < 5 {
        return Err("sfen position must contain board, side, hand, and ply".to_string());
    }
    let mut board = parse_sfen(&tokens[1..5].join(" "))?;
    if let Some(moves_idx) = tokens.iter().position(|&t| t == "moves") {
        apply_moves(&mut board, &tokens[moves_idx + 1..])?;
    }
    Ok(board)
}

fn apply_moves(board: &mut ShogiBoard, moves: &[&str]) -> Result<(), String> {
    for mv in moves {
        apply_move(board, mv)?;
    }
    Ok(())
}

fn apply_move(board: &mut ShogiBoard, mv: &str) -> Result<(), String> {
    let side = board.side_to_move;
    if mv.len() < 4 {
        return Err(format!("invalid move: {mv}"));
    }
    let bytes = mv.as_bytes();
    let to = parse_square(&mv[2..4])?;
    let moving = if bytes[1] == b'*' {
        let pt = piece_type_from_sfen(bytes[0] as char)?;
        remove_hand(board, side, pt)?;
        Piece::new(side, pt)
    } else {
        let from = parse_square(&mv[0..2])?;
        let mut piece = board.piece_on(from);
        if piece.is_none() {
            return Err(format!("move source is empty: {mv}"));
        }
        board.board[from.index()] = Piece::NONE;
        if mv.ends_with('+') {
            piece.piece_type = piece.piece_type.promote();
        }
        piece
    };

    let captured = board.piece_on(to);
    if captured.is_some() {
        hand_mut(board, side).add(captured.piece_type.unpromote(), 1);
    }
    board.board[to.index()] = moving;
    if moving.piece_type == PieceType::King {
        match moving.color {
            Color::Black => board.black_king_sq = to,
            Color::White => board.white_king_sq = to,
        }
    }
    board.side_to_move = side.opponent();
    board.ply = board.ply.saturating_add(1);
    Ok(())
}

fn parse_sfen(sfen: &str) -> Result<ShogiBoard, String> {
    let mut parts = sfen.split_whitespace();
    let board_part = parts.next().ok_or("missing board")?;
    let side_part = parts.next().ok_or("missing side-to-move")?;
    let hand_part = parts.next().ok_or("missing hand")?;
    let ply_part = parts.next().ok_or("missing ply")?;

    let mut board = ShogiBoard {
        side_to_move: parse_side(side_part)?,
        ply: ply_part
            .parse::<u16>()
            .map_err(|_| format!("invalid ply: {ply_part}"))?,
        ..Default::default()
    };

    parse_board(board_part, &mut board)?;
    parse_hand(hand_part, &mut board)?;
    Ok(board)
}

fn parse_side(s: &str) -> Result<Color, String> {
    match s {
        "b" => Ok(Color::Black),
        "w" => Ok(Color::White),
        _ => Err(format!("invalid side-to-move: {s}")),
    }
}

fn parse_board(board_part: &str, board: &mut ShogiBoard) -> Result<(), String> {
    let ranks: Vec<&str> = board_part.split('/').collect();
    if ranks.len() != 9 {
        return Err(format!("board must have 9 ranks: {board_part}"));
    }
    for (rank, row) in ranks.iter().enumerate() {
        let mut file_from_left = 0usize;
        let mut promoted = false;
        for ch in row.chars() {
            if ch == '+' {
                if promoted {
                    return Err(format!("duplicate promotion marker in rank: {row}"));
                }
                promoted = true;
                continue;
            }
            if let Some(skip) = ch.to_digit(10) {
                if promoted {
                    return Err(format!(
                        "promotion marker before empty squares in rank: {row}"
                    ));
                }
                file_from_left += skip as usize;
                continue;
            }
            if file_from_left >= 9 {
                return Err(format!("too many files in rank: {row}"));
            }
            let color = if ch.is_ascii_uppercase() {
                Color::Black
            } else {
                Color::White
            };
            let mut pt = piece_type_from_sfen(ch)?;
            if promoted {
                pt = pt.promote();
                promoted = false;
            }
            let sq = Square::new((8 - file_from_left) as u8, rank as u8);
            let piece = Piece::new(color, pt);
            board.board[sq.index()] = piece;
            if pt == PieceType::King {
                match color {
                    Color::Black => board.black_king_sq = sq,
                    Color::White => board.white_king_sq = sq,
                }
            }
            file_from_left += 1;
        }
        if promoted {
            return Err(format!("dangling promotion marker in rank: {row}"));
        }
        if file_from_left != 9 {
            return Err(format!("rank does not contain 9 files: {row}"));
        }
    }
    Ok(())
}

fn parse_hand(hand_part: &str, board: &mut ShogiBoard) -> Result<(), String> {
    if hand_part == "-" {
        return Ok(());
    }
    let mut count = 0u8;
    for ch in hand_part.chars() {
        if let Some(digit) = ch.to_digit(10) {
            count = count
                .saturating_mul(10)
                .saturating_add(u8::try_from(digit).expect("single digit fits u8"));
            continue;
        }
        let n = if count == 0 { 1 } else { count };
        count = 0;
        let color = if ch.is_ascii_uppercase() {
            Color::Black
        } else {
            Color::White
        };
        let pt = piece_type_from_sfen(ch)?;
        if !pt.can_be_in_hand() {
            return Err(format!("piece cannot be in hand: {ch}"));
        }
        hand_mut(board, color).add(pt, n);
    }
    if count != 0 {
        return Err(format!("dangling hand count in: {hand_part}"));
    }
    Ok(())
}

fn parse_square(s: &str) -> Result<Square, String> {
    let bytes = s.as_bytes();
    if bytes.len() != 2 || !(b'1'..=b'9').contains(&bytes[0]) {
        return Err(format!("invalid square: {s}"));
    }
    let file = bytes[0] - b'1';
    let rank = match bytes[1] {
        b'a'..=b'i' => bytes[1] - b'a',
        _ => return Err(format!("invalid square: {s}")),
    };
    Ok(Square::new(file, rank))
}

fn piece_type_from_sfen(ch: char) -> Result<PieceType, String> {
    match ch.to_ascii_uppercase() {
        'P' => Ok(PieceType::Pawn),
        'L' => Ok(PieceType::Lance),
        'N' => Ok(PieceType::Knight),
        'S' => Ok(PieceType::Silver),
        'G' => Ok(PieceType::Gold),
        'B' => Ok(PieceType::Bishop),
        'R' => Ok(PieceType::Rook),
        'K' => Ok(PieceType::King),
        _ => Err(format!("invalid piece char: {ch}")),
    }
}

fn hand_mut(board: &mut ShogiBoard, color: Color) -> &mut Hand {
    match color {
        Color::Black => &mut board.black_hand,
        Color::White => &mut board.white_hand,
    }
}

fn remove_hand(board: &mut ShogiBoard, color: Color, pt: PieceType) -> Result<(), String> {
    let hand = hand_mut(board, color);
    let count = hand.count(pt);
    if count == 0 {
        return Err(format!("drop piece is not in hand: {pt:?}"));
    }
    hand.set(pt, count - 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_features::ThreatProfile;

    #[test]
    fn check_detection_on_game_sfens() {
        let cases = [
            (
                "dense opening",
                "lnsgkgsnl/1r5b1/p1ppppppp/1p7/9/2P4P1/PP1PPPP1P/1B5R1/LNSGKGSNL w - 4",
                false,
            ),
            (
                "horse diagonal",
                "lnsgk1snl/1r4g2/p1pppp1pp/6p2/1p5P1/2P6/PP+bPPPP1P/1S5R1/LN1GKGSNL b b 11",
                true,
            ),
            (
                "promoted knight",
                "ln2k1BSl/4g4/1S1pppg1p/p1r3p2/5P3/3P2P2/PPN+nP3P/1pGK2S2/L4G2L b NPrbs3p 59",
                true,
            ),
            (
                "white king checked by promoted knight",
                "ln2k3l/4+N1+S+B1/1S2ppg1p/p5ps1/3p1P3/3P2P2/PP+rNP3P/1p4S2/LbPK1G2L w RGPgn2p 80",
                true,
            ),
            (
                "rook rank",
                "ln6l/2R1k1+S+B1/1S2ppg1p/p5ps1/3p1P3/3P2P2/PP+rNP3P/1p4S2/LbPK1G2L w GPg2n2p 82",
                true,
            ),
        ];
        for (name, sfen, expected) in cases {
            assert_eq!(
                shogi_features::threat::is_in_check(&parse_sfen(sfen).unwrap()),
                expected,
                "{name}: {sfen}"
            );
        }
    }

    #[test]
    fn check_detection_on_discovered_rook_check() {
        // A silver interposed on 6b blocks the rook on 7b until it moves to 7a.
        let sfen = "ln6l/2RSk1+S+B1/4ppg1p/p5ps1/3p1P3/3P2P2/PP+rNP3P/1p4S2/LbPK1G2L w GPg2n2p 82";
        let mut board = parse_sfen(sfen).unwrap();
        assert!(!shogi_features::threat::is_in_check(&board));
        board.side_to_move = Color::Black;
        apply_move(&mut board, "6b7a").unwrap();
        assert!(shogi_features::threat::is_in_check(&board));
        assert_eq!(
            board.board[Square::new(6, 0).index()].piece_type,
            PieceType::Silver
        );
        board.board[Square::new(6, 1).index()] = Piece::NONE;
        assert!(!shogi_features::threat::is_in_check(&board));
    }

    #[test]
    fn exported_wide_spec_nets_evaluate_the_highest_bucket() {
        let feature_set = FeatureSet::HalfKaHmMerged.spec();
        for (routing, count) in [
            ("ownking:2/3/7+oppking:2/3/7", 16),
            ("handmajor4+ownking:2/3/4/5/6/7/8", 32),
            ("handmajor4+ownking:2/3/7+oppking:2/3/7", 64),
        ] {
            let mut weights = LayerStackWeights::zeroed(feature_set, 4, 4, 4, count);
            weights.bucket_spec = Some(routing.parse().unwrap());
            weights.l3_b[count - 1] = 0.25;

            let mut bytes = Vec::new();
            weights.save_quantised(&mut bytes, None).unwrap();
            let (weights, features, biases) = load_layerstack(&bytes).unwrap();
            let mode = BucketMode::Spec(weights.bucket_spec.unwrap());
            assert_eq!(
                validate_mode_args(mode, None, weights.num_buckets),
                Ok(None)
            );
            let board = parse_position("sfen 9/4K4/9/9/9/9/9/4k4/9 b Rr 1").unwrap();
            let bucket = usize::from(mode.bucket_board(&board, weights.num_buckets));
            assert_eq!(bucket, count - 1);
            assert_eq!(
                forward_one_raw(&weights, features, &biases, &board, bucket).unwrap(),
                i64::from(QA * QB / 4)
            );
        }
    }

    #[test]
    fn psqt_load_is_supported_only_for_dense_concat() {
        let spec = FeatureSet::HalfKaHmMerged.spec();
        for head in [LayerStackHead::SplitSkip, LayerStackHead::DenseConcat] {
            let mut weights = LayerStackWeights::zeroed_with_head(spec, 4, 16, 32, 1, head);
            weights.psqt_w = Some(vec![0.0; spec.ft_in()]);
            let mut bytes = Vec::new();
            weights.save_quantised(&mut bytes, None).unwrap();
            match head {
                LayerStackHead::SplitSkip => assert!(
                    load_layerstack(&bytes)
                        .err()
                        .expect("SplitSkip PSQT net must be rejected")
                        .to_string()
                        .contains("PSQT not requested")
                ),
                LayerStackHead::DenseConcat => {
                    let (loaded, _, _) = load_layerstack(&bytes).unwrap();
                    assert!(loaded.psqt_w.is_some());
                }
            }
        }
    }

    #[test]
    fn bucket_mode_arg_shares_trainer_parse() {
        // canonical / 非推奨 alias / 未知名の判定は trainer と同じ
        // `BucketMode::parse_cli` に委譲する (エラー文・警告文も共通)。
        let (mode, warning) = BucketMode::parse_cli("progresskpabs").unwrap();
        assert!(matches!(mode, BucketMode::ProgressKpAbs));
        assert!(warning.is_none());

        let (mode, warning) =
            BucketMode::parse_cli(BucketMode::LEGACY_PROGRESS_KPABS_NAME).unwrap();
        assert!(matches!(mode, BucketMode::ProgressKpAbs));
        assert!(
            warning
                .expect("alias must warn")
                .starts_with("[deprecated]")
        );

        let err = BucketMode::parse_cli("unknown").unwrap_err();
        assert!(err.contains("progresskpabs"), "{err}");
        assert!(err.contains("kingrank9"), "{err}");
    }

    #[test]
    fn validate_mode_args_checks_coeff_and_stored_bucket_count() {
        let coeff = Path::new("progress.bin");

        // progresskpabs: coeff 必須、指定 path を素通しで返す。
        let path = validate_mode_args(BucketMode::ProgressKpAbs, Some(coeff), 9)
            .expect("coeff supplied")
            .expect("progresskpabs returns the coeff path");
        assert_eq!(path, coeff);
        let err = validate_mode_args(BucketMode::ProgressKpAbs, None, 9).unwrap_err();
        assert!(err.contains("--progress-coeff is required"), "{err}");
        let path = validate_mode_args(BucketMode::ProgressKpAbsQ16, Some(coeff), 8)
            .expect("coeff supplied")
            .expect("progresskpabsq16 returns the coeff path");
        assert_eq!(path, coeff);
        let err = validate_mode_args(BucketMode::ProgressKpAbsQ16, None, 8).unwrap_err();
        assert!(err.contains("progresskpabsq16"), "{err}");

        // kingrank9: 格納 9 bucket のみ、coeff 不可。
        assert!(matches!(
            validate_mode_args(BucketMode::KingRank9, None, 9),
            Ok(None)
        ));
        let err = validate_mode_args(BucketMode::KingRank9, None, 8).unwrap_err();
        assert!(err.contains("requires a 9-bucket net"), "{err}");
        let err = validate_mode_args(BucketMode::KingRank9, Some(coeff), 9).unwrap_err();
        assert!(err.contains("not used"), "{err}");
    }
    #[test]
    fn ft_qa_255_integer_evaluation_matches_float_forward() {
        use nnue_format::layerstack_weights::FtQa;

        let spec = FeatureSet::HalfKaHmMerged.spec();
        let mut net =
            LayerStackWeights::zeroed_with_head(spec, 4, 16, 32, 1, LayerStackHead::DenseConcat);
        net.ft_qa = FtQa::Qa255;
        net.ft_b
            .copy_from_slice(&[280, 160, 280, 200].map(|q| q as f32 / 255.0));
        net.l1_w[(16 - 2) * 4..(16 - 1) * 4].copy_from_slice(&[1.0, 0.5, 0.0, 0.0]);
        let board =
            parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        let mut stm = vec![-1; spec.max_active()];
        let mut nstm = vec![-1; spec.max_active()];
        spec.extract_active_features(&board, &mut stm, &mut nstm);
        let (first, _) = spec.ft_row_layout(stm[0] as usize, 4);
        net.ft_w[first + 1] = 12.0 / 255.0;

        let mut bytes = Vec::new();
        net.save_quantised(&mut bytes, None).unwrap();
        let (loaded, spec, biases) = load_layerstack(&bytes).unwrap();
        let raw = forward_one_raw(&loaded, spec, &biases, &board, 0).unwrap();
        let mut float_input = Vec::new();
        for indices in [&stm, &nstm] {
            let mut accum = net.ft_b.clone();
            for &index in indices.iter().filter(|&&i| i >= 0) {
                let offset = index as usize * 4;
                for (sum, weight) in accum.iter_mut().zip(&net.ft_w[offset..offset + 4]) {
                    *sum += weight;
                }
            }
            for i in 0..2 {
                let pair = accum[i].clamp(0.0, 1.0) * accum[2 + i].clamp(0.0, 1.0);
                float_input.push(pair * (255.0 * 255.0) / (512.0 * 127.0));
            }
        }
        assert_eq!(raw, 127 * 64 + ((172 * 200) >> 9) * 32);
        let integer = raw as f32 / (QA * QB) as f32;
        let float = nnue_format::dense_concat::forward(&net, 0, &float_input);
        assert!((integer - float).abs() <= 1.5 / 127.0);

        let mut max_pair = [0];
        pairwise_crelu_to_u8(&[300, 300], &mut max_pair, FtQa::Qa255);
        assert_eq!(max_pair, [127]);
    }

    #[test]
    fn compact_threat_accumulates_into_pairwise_bands() {
        let spec = FeatureSet::HalfKp
            .spec()
            .with_threat_profile(ThreatProfile::CrossSide)
            .with_threat_width(4);
        let mut net = LayerStackWeights::zeroed(spec, 8, 2, 2, 2);
        let base = spec.base_ft_in() * 8;
        net.ft_w[base..base + 4].copy_from_slice(&[
            1.0 / 127.0,
            2.0 / 127.0,
            -3.0 / 127.0,
            4.0 / 127.0,
        ]);
        let mut output = [0; 8];
        sparse_ft_forward_raw(
            &net,
            &[spec.base_ft_in() as i32, spec.base_ft_in() as i32],
            &mut output,
            8,
            spec.ft_in(),
        );
        assert_eq!(output, [2, 4, 0, 0, -6, 8, 0, 0]);
    }
}
