//! Threat pair の除外 profile (runtime 選択)。
//!
//! Threat 特徴量は 2 駒の利き関係を `(attacker_side, attacker_class,
//! attacked_side, attacked_class)` の 4 軸 pair で表す。profile はこの pair の
//! 部分集合を選んで次元を間引く。`is_excluded` が true の pair は index 空間から
//! 詰めて除外される (該当 edge は active feature として出力されない)。
//!
//! id 3〜7 の規則は tatara と rshogi で共有する。id 4 と 5 は利きの列挙時に
//! 重複を除去する。id 6 は id 5 の発火条件を保ったまま、発火しない組を
//! 重み行列からも取り除く。モデルを読み込む際は次元数と id の両方を照合する。
//!
//! | id | CLI 値 | 除外規則 |
//! |----|--------|---------|
//! | 0  | `full`                  | なし |
//! | 1  | `same-class`            | `ac == dc` |
//! | 2  | `same-class-major-pawn` | `ac == dc \|\| (ac >= 5 && dc == 0)` |
//! | 3  | `step-attacker`         | `ac == 1 \|\| ac >= 5` (slider attacker 全除外) |
//! | 4  | `full-symdedup`         | pair 除外なし + canonical-dead edge を emit で drop |
//! | 5  | `center-symdedup`       | id 4 に加えて同 class の相互利きを中央距離で間引く |
//! | 6  | `compact-symdedup`      | id 5 で全行が除去される pair を index 空間から除外 |
//! | 7  | `compact-direct`        | id 6 と同じ除外規則。Threat の左右反転なし、後手視点の180度回転あり |
//! | 10 | `cross-side`            | `as == ds \|\| ac == dc` |

/// Threat pair 除外 profile。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreatProfile {
    /// 全 pair (除外なし)。
    Full,
    /// 同種 class pair を全除外。
    SameClass,
    /// 同種 + 大駒 (class >= Bishop) → 歩 を除外。
    SameClassMajorPawn,
    /// 占有依存 slider (香・角・飛・馬・竜) を attacker から除外し、単発利き駒
    /// (歩・桂・銀・GoldLike) のみ attacker に残す。
    StepAttacker,
    /// pair 除外はせず (index 空間は `Full` と同一)、逆向き edge が全局面で共
    /// active な canonical-dead edge を emit 時に落とす対称重複除去。
    FullSymDedup,
    /// 同 class の相互利きも中央距離で区別できる場合は片側を落とす。
    CenterSymDedup,
    /// CenterSymDedup で一度も発火しない pair の行を詰める。
    CompactSymDedup,
    /// CompactSymDedup と同じ行構成で、Threat の左右反転だけを無効化する。
    CompactDirect,
    /// 同 side (味方→味方 / 敵→敵) と同種 class を除外し、cross-side 異種のみ残す。
    CrossSide,
}

impl ThreatProfile {
    pub const ALL: [Self; 9] = [
        Self::Full,
        Self::SameClass,
        Self::SameClassMajorPawn,
        Self::StepAttacker,
        Self::FullSymDedup,
        Self::CenterSymDedup,
        Self::CompactSymDedup,
        Self::CompactDirect,
        Self::CrossSide,
    ];

    /// CLI 文字列から変換。未知の文字列は None。
    pub fn from_cli(s: &str) -> Option<Self> {
        match s {
            "full" => Some(Self::Full),
            "same-class" => Some(Self::SameClass),
            "same-class-major-pawn" => Some(Self::SameClassMajorPawn),
            "step-attacker" => Some(Self::StepAttacker),
            "full-symdedup" => Some(Self::FullSymDedup),
            "center-symdedup" => Some(Self::CenterSymDedup),
            "compact-symdedup" => Some(Self::CompactSymDedup),
            "compact-direct" => Some(Self::CompactDirect),
            "cross-side" => Some(Self::CrossSide),
            _ => None,
        }
    }

    /// 直列化契約で使う profile ID。
    pub fn profile_id(self) -> u32 {
        match self {
            Self::Full => 0,
            Self::SameClass => 1,
            Self::SameClassMajorPawn => 2,
            Self::StepAttacker => 3,
            Self::FullSymDedup => 4,
            Self::CenterSymDedup => 5,
            Self::CompactSymDedup => 6,
            Self::CompactDirect => 7,
            Self::CrossSide => 10,
        }
    }

    /// canonical-dead edge を emit で落とす profile か。
    /// 逆向き edge が全局面で共 active な edge のみ active から間引く
    /// ([`Self::drops_edge`] で判定)。他 profile は false。
    #[inline]
    pub fn drops_canonical_dead(self) -> bool {
        matches!(
            self,
            Self::FullSymDedup | Self::CenterSymDedup | Self::CompactSymDedup | Self::CompactDirect
        )
    }

    /// pair を除外すべきか判定する。
    ///
    /// `as_` / `ds` は side (0=味方, 1=敵)、`ac` / `dc` は class index (0..=8)。
    /// `SameClassMajorPawn` の `ac >= 5` は `ThreatClass::Bishop` 以降 (大駒)、
    /// `dc == 0` は `ThreatClass::Pawn` を指す。`StepAttacker` の `ac == 1 || ac >= 5`
    /// は占有依存 slider (Lance=1 + Bishop/Rook/Horse/Dragon=5..8) を attacker から外す。
    /// 本 trainer では該当 pair を index 空間から除く (active feature として emit されない)
    /// だけで、利き ray 列挙自体は他 profile と同様に行う。engine 側は同 profile で slider
    /// attacker を early-prune し ray 列挙を省いて NPS を削れる (本 crate の責務外)。
    #[inline]
    pub fn is_excluded(self, as_: usize, ac: usize, ds: usize, dc: usize) -> bool {
        match self {
            // FullSymDedup は pair 除外をしない (index 空間 = Full)。active edge の
            // 間引きは emit 側の canonical-dead drop が担う (drops_canonical_dead)。
            Self::Full | Self::FullSymDedup | Self::CenterSymDedup => false,
            // 全ての利きで逆向きも成立し、かつ ac < dc の組だけを詰める。
            // 歩に対する香・銀の逆向きは敵味方の向きに依存する。
            Self::CompactSymDedup | Self::CompactDirect => {
                matches!(
                    (ac, dc),
                    (0, 4 | 6..=8) | (1, 6 | 8) | (3 | 4, 7 | 8) | (5, 7) | (6, 8)
                ) || (as_ != ds && matches!((ac, dc), (0, 1 | 3)))
            }
            Self::SameClass => ac == dc,
            Self::SameClassMajorPawn => ac == dc || (ac >= 5 && dc == 0),
            Self::StepAttacker => ac == 1 || ac >= 5,
            Self::CrossSide => as_ == ds || ac == dc,
        }
    }

    /// 利用可能な profile 名の一覧 (ヘルプ表示用)。
    pub fn available() -> &'static str {
        "full, same-class, same-class-major-pawn, step-attacker, full-symdedup, center-symdedup, compact-symdedup, compact-direct, cross-side"
    }
}

impl std::fmt::Display for ThreatProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Full => "full",
            Self::SameClass => "same-class",
            Self::SameClassMajorPawn => "same-class-major-pawn",
            Self::StepAttacker => "step-attacker",
            Self::FullSymDedup => "full-symdedup",
            Self::CenterSymDedup => "center-symdedup",
            Self::CompactSymDedup => "compact-symdedup",
            Self::CompactDirect => "compact-direct",
            Self::CrossSide => "cross-side",
        };
        f.write_str(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_cli_roundtrips_with_display() {
        for p in [
            ThreatProfile::Full,
            ThreatProfile::SameClass,
            ThreatProfile::SameClassMajorPawn,
            ThreatProfile::StepAttacker,
            ThreatProfile::FullSymDedup,
            ThreatProfile::CenterSymDedup,
            ThreatProfile::CompactSymDedup,
            ThreatProfile::CompactDirect,
            ThreatProfile::CrossSide,
        ] {
            assert_eq!(ThreatProfile::from_cli(&p.to_string()), Some(p));
        }
        assert_eq!(ThreatProfile::from_cli("nonexistent"), None);
    }

    #[test]
    fn profile_ids_match_canonical() {
        assert_eq!(ThreatProfile::Full.profile_id(), 0);
        assert_eq!(ThreatProfile::SameClass.profile_id(), 1);
        assert_eq!(ThreatProfile::SameClassMajorPawn.profile_id(), 2);
        assert_eq!(ThreatProfile::StepAttacker.profile_id(), 3);
        assert_eq!(ThreatProfile::FullSymDedup.profile_id(), 4);
        assert_eq!(ThreatProfile::CenterSymDedup.profile_id(), 5);
        assert_eq!(ThreatProfile::CompactSymDedup.profile_id(), 6);
        assert_eq!(ThreatProfile::CompactDirect.profile_id(), 7);
        assert_eq!(ThreatProfile::CrossSide.profile_id(), 10);
    }

    #[test]
    fn full_symdedup_excludes_no_pair_but_drops_dead() {
        // index 空間は Full と同一 (pair 除外なし)。active 間引きは emit 側の担当。
        for as_ in 0..2 {
            for ac in 0..9 {
                for ds in 0..2 {
                    for dc in 0..9 {
                        assert!(!ThreatProfile::FullSymDedup.is_excluded(as_, ac, ds, dc));
                        assert!(!ThreatProfile::CenterSymDedup.is_excluded(as_, ac, ds, dc));
                    }
                }
            }
        }
        assert!(ThreatProfile::FullSymDedup.drops_canonical_dead());
        assert!(ThreatProfile::CenterSymDedup.drops_canonical_dead());
        assert!(ThreatProfile::CompactSymDedup.drops_canonical_dead());
        assert!(ThreatProfile::CompactDirect.drops_canonical_dead());
        for p in [
            ThreatProfile::Full,
            ThreatProfile::SameClass,
            ThreatProfile::SameClassMajorPawn,
            ThreatProfile::StepAttacker,
            ThreatProfile::CrossSide,
        ] {
            assert!(
                !p.drops_canonical_dead(),
                "{p} must not drop canonical-dead"
            );
        }
    }

    #[test]
    fn full_excludes_nothing() {
        for as_ in 0..2 {
            for ac in 0..9 {
                for ds in 0..2 {
                    for dc in 0..9 {
                        assert!(!ThreatProfile::Full.is_excluded(as_, ac, ds, dc));
                    }
                }
            }
        }
    }

    #[test]
    fn cross_side_keeps_only_cross_side_distinct_class() {
        // 残るのは side が違い (as != ds) かつ class が違う (ac != dc) pair のみ。
        assert!(!ThreatProfile::CrossSide.is_excluded(0, 5, 1, 0));
        assert!(ThreatProfile::CrossSide.is_excluded(0, 5, 0, 0));
        assert!(ThreatProfile::CrossSide.is_excluded(0, 3, 1, 3));
    }

    #[test]
    fn step_attacker_keeps_only_step_piece_attackers() {
        // 残るのは attacker class が単発利き駒 (Pawn=0/Knight=2/Silver=3/GoldLike=4)。
        for ac in [0usize, 2, 3, 4] {
            assert!(!ThreatProfile::StepAttacker.is_excluded(0, ac, 1, 0));
        }
        // slider attacker (Lance=1/Bishop=5/Rook=6/Horse=7/Dragon=8) は除外。
        for ac in [1usize, 5, 6, 7, 8] {
            assert!(ThreatProfile::StepAttacker.is_excluded(0, ac, 1, 0));
        }
        // attacked class には依存しない。
        assert!(!ThreatProfile::StepAttacker.is_excluded(0, 0, 0, 6));
    }
}
