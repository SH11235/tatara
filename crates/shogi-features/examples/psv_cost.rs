//! Compare work on the same ordered PSV records, without training or file I/O in the timer.
//! cargo run --release -p shogi-features --example psv_cost -- teacher.psv [records]
//! The differences include feature stores. They do not measure the complete loader.
use shogi_features::{FeatureSet, ThreatProfile};
use shogi_format::PackedSfenValue;
use std::{hint::black_box, io::Read, time::Instant};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("plain PSV path");
    let limit = args
        .next()
        .map(|s| s.parse::<usize>().expect("record limit"))
        .unwrap_or(262144);
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .unwrap()
        .take((limit as u64).checked_mul(40).unwrap())
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(40));
    let rows: Vec<_> = bytes
        .as_chunks::<40>()
        .0
        .iter()
        .map(|r| {
            let mut p = PackedSfenValue::default();
            *p.as_bytes_mut() = *r;
            p
        })
        .collect();
    let base = FeatureSet::HalfKaHmMerged.spec();
    let full = base.with_threat_profile(ThreatProfile::Full);
    let mut a = vec![0; full.max_active()];
    let mut b = a.clone();
    let mut counts = [0usize; 2];
    for p in &rows {
        let board = p.decode_indexed();
        for (i, spec) in [base, full].iter().enumerate() {
            let n = spec.extract_feature_board(board.features(), &mut a, &mut b);
            assert!(n <= a.len());
            counts[i] += n;
        }
    }
    let avg = |n: usize| n as f64 / rows.len() as f64;
    println!(
        "records={} base_features={:.3} threat_features={:.3}",
        rows.len(),
        avg(counts[0]),
        avg(counts[1] - counts[0])
    );
    let rows = rows.repeat(131072_usize.div_ceil(rows.len()));
    let mut codes = vec![[0u8; 84]; 4096];
    let mut results = Vec::new();
    for round in 0..12 {
        let mut elapsed = [0.0; 4];
        {
            for chunk in rows.chunks(4096) {
                for k in 0..4 {
                    let mode = (round + k) % 4;
                    let start = Instant::now();
                    if mode == 0 {
                        for p in chunk {
                            let board = black_box(p).decode_indexed();
                            black_box(&board);
                        }
                    } else {
                        let spec = if mode == 2 { &full } else { &base };
                        for (i, p) in chunk.iter().enumerate() {
                            let board = black_box(p).decode_indexed();
                            let n = spec.extract_feature_board(board.features(), &mut a, &mut b);
                            black_box((&a[..n], &b[..n]));
                            if mode == 3 {
                                let b = board.features().board();
                                let out = &mut codes[i];
                                for (byte, piece) in out.iter_mut().zip(&b.board) {
                                    *byte = piece.piece_type as u8 * 2 + piece.color as u8;
                                }
                                out[81] = b.side_to_move as u8;
                                out[82] = u8::from(b.black_king_sq.file() >= 5);
                                out[83] = u8::from(b.white_king_sq.inverse().file() >= 5);
                            }
                        }
                    }
                    if mode == 3 {
                        black_box(&codes[..chunk.len()]);
                    }
                    elapsed[mode] += start.elapsed().as_secs_f64() * 1e9;
                }
            }
        }
        let [d, p, f, g] = elapsed.map(|t| t / rows.len() as f64);
        println!(
            "round={round} decode_ns={d:.2} through_base_ns={p:.2} through_full_ns={f:.2} base_plus_codes_ns={g:.2} threat_pct={:.2}",
            100.0 * (f - p) / f
        );
        results.push([d, p - d, f - p, f, 100.0 * (f - p) / f, 100.0 * (f - g) / f]);
    }
    for (i, key) in [
        "decode_ns",
        "base_ns",
        "threat_ns",
        "full_ns",
        "threat_pct",
        "host_saved_pct",
    ]
    .iter()
    .enumerate()
    {
        println!(
            "median_{key}={:.2}",
            median(results.iter().map(|r| r[i]).collect())
        );
    }
}
