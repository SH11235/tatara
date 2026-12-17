#[path = "support/sfen.rs"]
mod sfen;

use shogi_features::{FeatureSet, ThreatProfile};
use shogi_format::types::Color;

#[test]
fn defended_indices_match_reference_in_both_loader_paths() {
    let sfens = include_str!("fixtures/threat_defended.sfen");
    let reference = include_str!("fixtures/threat_defended.indices");
    assert_eq!(sfens.lines().count(), reference.lines().count());

    let plain = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide);
    let defended = plain.with_threat_defended();
    let base = defended.base_ft_in();
    let offset = plain.threat_dims();
    assert_eq!(offset, 96_320);
    assert_eq!(defended.threat_dims(), 2 * offset);
    assert_eq!(defended.max_active(), plain.max_active());
    assert_ne!(defended.feature_hash(), plain.feature_hash());

    for (sfen, expected) in sfens.lines().zip(reference.lines()) {
        let board = sfen::parse_sfen(sfen).unwrap();
        let mut pairs = Vec::new();
        let mut unmarked = Vec::new();
        defended.map_features_board(&board, |s, n| pairs.push((s, n)));
        plain.map_features_board(&board, |s, n| unmarked.push((s, n)));
        assert_eq!(pairs.len(), unmarked.len(), "{sfen}");
        let mut stm = vec![-1; defended.max_active()];
        let mut nstm = stm.clone();
        let count = defended.extract_active_features(&board, &mut stm, &mut nstm);
        assert_eq!(count, pairs.len(), "{sfen}");
        let (mut black, mut white) = (Vec::new(), Vec::new());
        for ((s, n), ((p, q), (&a, &b))) in pairs
            .into_iter()
            .zip(unmarked.into_iter().zip(stm.iter().zip(&nstm)))
        {
            assert_eq!((s, n), (a as usize, b as usize), "{sfen}");
            if p < base {
                assert_eq!((s, n), (p, q), "{sfen}");
                continue;
            }
            assert!(
                [(p, q), (p + offset, q + offset)].contains(&(s, n)),
                "{sfen}"
            );
            match board.side_to_move {
                Color::Black => (black.push(s - base), white.push(n - base)),
                Color::White => (white.push(s - base), black.push(n - base)),
            };
        }
        black.sort_unstable();
        white.sort_unstable();
        let (black_ref, white_ref) = expected.split_once(" | ").unwrap();
        let ids = |line: &str| {
            line.split_whitespace()
                .skip(1)
                .map(|s| s.parse::<usize>().unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(black, ids(black_ref), "{sfen}");
        assert_eq!(white, ids(white_ref), "{sfen}");
    }
}
