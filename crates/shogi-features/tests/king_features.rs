#![cfg(feature = "king-features")]
#[path = "support/sfen.rs"]
mod sfen;
use shogi_features::{FeatureSet, ThreatProfile};
use shogi_format::types::Color;
#[test]
fn king_feature_rows() {
    let plain = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::Full);
    let path = std::env::var("KING_SFENS").ok();
    let data = path.map(std::fs::read_to_string).transpose().unwrap();
    for s in data
        .as_deref()
        .unwrap_or(include_str!("fixtures/threat_defended.sfen"))
        .lines()
    {
        let b = sfen::parse_sfen(s).unwrap();
        let mut baseline = Vec::new();
        plain.map_features_board(&b, |x, y| baseline.push((x, y)));
        {
            let spec = plain.with_pinned_pieces();
            assert_ne!(spec.feature_hash(), plain.feature_hash());
            assert_eq!(
                spec.with_ft_factorize()
                    .with_threat_square_factorize()
                    .threat_factorize_pair_starts()
                    .last(),
                Some(&spec.threat_dims())
            );
            let mut a = vec![-1; spec.max_active()];
            let mut z = a.clone();
            let n = spec.extract_active_features(&b, &mut a, &mut z);
            let mut pairs = Vec::new();
            spec.map_features_board(&b, |x, y| pairs.push((x, y)));
            assert_eq!(pairs.len(), n);
            let mut ids = [Vec::new(), Vec::new()];
            let mut base = Vec::new();
            for (i, (x, y)) in pairs.into_iter().enumerate() {
                assert_eq!((a[i], z[i]), (x as i32, y as i32));
                if x < plain.ft_in() {
                    base.push((x, y));
                    continue;
                }
                let side = usize::from(b.side_to_move == Color::White);
                ids[side].push(x - plain.ft_in());
                ids[1 - side].push(y - plain.ft_in());
            }
            assert_eq!(base, baseline);
            for v in &mut ids {
                v.sort_unstable();
            }
            if std::env::var_os("KING_SFENS").is_some() {
                println!("KING {:?} {:?}", ids[0], ids[1]);
            }
        }
    }
}
