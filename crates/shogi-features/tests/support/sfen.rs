use shogi_format::ShogiBoard;
use shogi_format::types::{Color, Hand, Piece, PieceType, Square};

pub fn parse_sfen(sfen: &str) -> Result<ShogiBoard, String> {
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
            let file = 8 - file_from_left;
            let sq = Square::new(file as u8, rank as u8);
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

fn hand_mut(board: &mut ShogiBoard, color: Color) -> &mut Hand {
    match color {
        Color::Black => &mut board.black_hand,
        Color::White => &mut board.white_hand,
    }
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
