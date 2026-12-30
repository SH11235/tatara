//! CPU-only PSV decode and feature extraction; pass a raw PSV file for a larger sample.
use shogi_features::{FeatureSet, ThreatProfile};
use shogi_format::PackedSfenValue;
use std::{hint::black_box, io::Read, time::Instant};

fn main() {
    let data = if let Some(path) = std::env::args().nth(1) {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .unwrap()
            .take(40 * 262144)
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    } else {
        include_bytes!("../../shogi-format/tests/data/sample.psv").to_vec()
    };
    assert!(!data.is_empty() && data.len().is_multiple_of(40));
    let records: Vec<_> = data
        .chunks_exact(40)
        .map(|row| {
            let mut record = PackedSfenValue::default();
            record.as_bytes_mut().copy_from_slice(row);
            record
        })
        .collect();
    let spec = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::Full);
    let mut a = vec![0; spec.max_active()];
    let mut b = a.clone();
    let mut hash = 0_u64;
    for p in &records {
        let n = spec.extract_feature_board(p.decode_indexed().features(), &mut a, &mut b);
        for &x in a[..n].iter().chain(&b[..n]) {
            hash = hash.wrapping_mul(31).wrapping_add(x as u64);
        }
    }
    let repeats = 200000_usize.div_ceil(records.len());
    println!("records={} hash={hash:016x}", records.len());
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..repeats {
            for p in &records {
                let board = black_box(p).decode_indexed();
                let n = spec.extract_feature_board(board.features(), &mut a, &mut b);
                black_box((&a[..n], &b[..n]));
            }
        }
        println!(
            "{:.2}",
            start.elapsed().as_nanos() as f64 / (repeats * records.len()) as f64
        );
    }
}
