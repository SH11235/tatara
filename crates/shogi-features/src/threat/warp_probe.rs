//! Feed the stand-alone probe through a pipe. No converted teacher on disk.
use super::*;
use shogi_format::PackedSfenValue;
use std::io::{BufWriter, Read, Write};
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires a locally built probe and a raw PSV sample"]
fn compare_full_threat_warp() {
    let mut bytes = Vec::new();
    std::fs::File::open(std::env::var_os("THREAT_PSV").expect("THREAT_PSV"))
        .unwrap()
        .take(65536 * 40)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(40));
    let probe = std::env::var_os("THREAT_PROBE").expect("THREAT_PROBE");
    let mut child = Command::new(probe).stdin(Stdio::piped()).spawn().unwrap();
    let mut out = BufWriter::new(child.stdin.take().unwrap());
    let indexer = ThreatIndexer::shared(ThreatProfile::Full);
    let lists = &*ATTACK_LISTS;
    let mut word = |n: u32| out.write_all(&n.to_le_bytes()).unwrap();
    word((bytes.len() / 40) as u32);
    word(lists.targets.len() as u32);
    for row in indexer.piece_pairs.iter() {
        for pair in row {
            assert_eq!(pair.drop, 0);
            word(pair.base[0]);
            word(pair.base[1]);
        }
    }
    for (code, row) in lists.ranges.iter().enumerate() {
        for span in row {
            for i in 0..8 {
                let (start, len) = if is_slider(code) {
                    if i < usize::from(span.destinations[0]) {
                        let ray = &lists.rays[usize::from(span.start) + i];
                        (
                            ray.first_target,
                            ray.masks.iter().map(|m| m.count_ones()).sum::<u32>(),
                        )
                    } else {
                        (0, 0)
                    }
                } else if i < 6 && span.destinations[i] != 127 {
                    (span.start + i as u16, 1)
                } else {
                    (0, 0)
                };
                assert!(len <= 8 && usize::from(start) + len as usize <= lists.targets.len());
                word(u32::from(start) | (len << 16));
            }
        }
    }
    for t in &lists.targets {
        word(t.to.0.into());
        for side in t.offsets {
            word(u32::from(side[0]) | (u32::from(side[1]) << 16));
        }
    }
    for r in bytes.as_chunks::<40>().0 {
        let mut p = PackedSfenValue::default();
        *p.as_bytes_mut() = *r;
        let board = p.decode();
        assert!(board.black_king_sq.is_valid() && board.white_king_sq.is_valid());
        let stm = board.side_to_move;
        let mut data = [0u8; 84];
        for (x, piece) in data.iter_mut().zip(board.board) {
            *x = piece_code(piece) as u8;
        }
        data[81] = stm as u8;
        for side in [Color::Black, Color::White] {
            data[82 + side as usize] = u8::from(indexer.mirror(board.king_square(side), side));
        }
        for chunk in data.as_chunks::<4>().0 {
            word(u32::from_le_bytes(*chunk));
        }
        let mut pairs = vec![];
        indexer.for_each_active_threat_index_pair(&board, stm, stm.opponent(), |s, n| {
            pairs.push((s, n))
        });
        assert!(pairs.len() <= THREAT_MAX_ACTIVE);
        word(pairs.len() as u32);
        for (s, n) in pairs {
            word(s as u32);
            word(n as u32);
        }
    }
    drop(out);
    assert!(child.wait().unwrap().success());
}
