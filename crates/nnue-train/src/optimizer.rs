//! optimizer のハイパーパラメータと host 側事前計算 helper。
//!
//! [`OptimizerKind`] / [`RangerParams`] と、GPU `radam_step` kernel の計算に
//! 一致する [`radam_compute_step_size_denom`] を提供する。

pub use gpu_kernels::pointwise::radam_step::radam_compute_step_size_denom;

// =============================================================================
// optimizer 種別
// =============================================================================

/// optimizer 種別。
///
/// 3 種とも element 更新は同一の GPU `radam_step` kernel を共用し、host 側で
/// 渡す per-step scalar (`step_size`, `denom`)・`beta1`・lookahead lerp の有無
/// だけが異なる (beta1 は種別ごとの既定値で、`--beta1` で全種別とも上書きできる):
///
/// | kind   | (step_size, denom)                  | 既定 beta1 | lookahead |
/// |--------|-------------------------------------|-------|-----------|
/// | ranger | RAdam rectified schedule            | 0.99  | あり      |
/// | radam  | RAdam rectified schedule            | 0.9   | なし      |
/// | adamw  | 常に (1, 1) = bias correction なし  | 0.9   | なし      |
/// | sgd    | classical momentum, no variance scaling | 0.9 | なし |
///
/// `adamw` は bullet (`trainer/src/optimiser/adam.rs`) の AdamW と同じく
/// 既定では bias correction を持たない `p -= lr * m / (sqrt(v) + eps)` 形。beta1 の
/// 既定値も bullet の各 optimiser default (Ranger 0.99 / RAdam・AdamW 0.9)
/// に合わせている。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerKind {
    /// RAdam + Lookahead。
    Ranger,
    /// rectified Adam (Liu et al. 2019)。lookahead なし。
    RAdam,
    /// Decoupled weight decay and weight clamp, with optional bias correction.
    AdamW,
    /// SGD with classical momentum.
    Sgd,
}

impl OptimizerKind {
    /// CLI 文字列 (case-insensitive) から解決する。未知の名前は `None`。
    pub fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("ranger") {
            Some(Self::Ranger)
        } else if s.eq_ignore_ascii_case("radam") {
            Some(Self::RAdam)
        } else if s.eq_ignore_ascii_case("adamw") {
            Some(Self::AdamW)
        } else if s.eq_ignore_ascii_case("sgd") {
            Some(Self::Sgd)
        } else {
            None
        }
    }

    /// 正規化名 (CLI / experiment.json 記録用の小文字表記)。
    pub fn name(self) -> &'static str {
        match self {
            Self::Ranger => "ranger",
            Self::RAdam => "radam",
            Self::AdamW => "adamw",
            Self::Sgd => "sgd",
        }
    }

    /// 種別ごとの既定の 1st moment EMA decay。
    pub fn default_beta1(self) -> f32 {
        match self {
            Self::Ranger => RangerParams::DEFAULT.beta1,
            Self::RAdam | Self::AdamW | Self::Sgd => 0.9,
        }
    }

    /// 上書き値があればそれを、無ければ種別の既定値を返す。
    pub fn resolve_beta1(self, beta1_override: Option<f32>) -> f32 {
        beta1_override.unwrap_or(self.default_beta1())
    }

    /// Keep the unused second moment at zero for SGD.
    pub fn kernel_beta2(self, beta2: f32) -> f32 {
        match self {
            Self::Sgd => 1.0,
            _ => beta2,
        }
    }

    /// The kernel applies decay at the scaled step rate, so undo SGD's gradient scaling.
    pub fn kernel_weight_decay(self, decay: f32, beta1: f32) -> f32 {
        match self {
            Self::Sgd => decay * (1.0 - beta1),
            _ => decay,
        }
    }

    /// Returns kernel step size, denominator mode, epsilon and decay multiplier.
    /// Corrected AdamW rescales epsilon with sqrt(1-beta2^t); inverse step scaling
    /// keeps decoupled decay at the group learning rate rather than the corrected rate.
    pub fn kernel_scalars(
        self,
        step: u64,
        beta1: f32,
        beta2: f32,
        threshold: f32,
        eps: f32,
        bias_correction: bool,
    ) -> (f32, i32, f32, f32) {
        if bias_correction {
            assert_eq!(self, Self::AdamW);
            assert!(step > 0);
            let bc1 = 1.0 - (beta1 as f64).powf(step as f64);
            let sqrt_bc2 = (1.0 - (beta2 as f64).powf(step as f64)).sqrt();
            let scale = (sqrt_bc2 / bc1) as f32;
            (scale, 1, eps * sqrt_bc2 as f32, scale.recip())
        } else {
            let (scale, denom) = self.step_size_denom(step, beta1, beta2, threshold);
            (scale, denom, eps, 1.0)
        }
    }

    /// Ranger の slow-weight lookahead lerp を行うか。
    pub fn uses_lookahead(self) -> bool {
        matches!(self, Self::Ranger)
    }

    /// `radam_step` kernel に渡す per-step scalar `(step_size, denom)`。
    ///
    /// ranger / radam は RAdam の rectified schedule
    /// ([`radam_compute_step_size_denom`]、`step >= 1` 前提)。adamw は
    /// bias correction を行わないため step によらず `(1.0, 1)` で、kernel の
    /// 更新式は `p -= lr * m / (sqrt(v) + eps)` に退化する。
    pub fn step_size_denom(
        self,
        step: u64,
        beta1: f32,
        beta2: f32,
        n_sma_threshold: f32,
    ) -> (f32, i32) {
        match self {
            Self::Ranger | Self::RAdam => {
                radam_compute_step_size_denom(step, beta1, beta2, n_sma_threshold)
            }
            Self::AdamW => (1.0, 1),
            // The stored mean is (1 - beta1) times the classical momentum buffer.
            Self::Sgd => ((1.0 - beta1).recip(), 0),
        }
    }
}

/// `--beta1` の値を検査する。SGD の step 倍率 `1 / (1 - beta1)` と RAdam の
/// bias correction `1 - beta1^t` が有限で正になる範囲 `[0, 1)` だけを受け付ける。
pub fn validate_beta1(beta1: f32) -> Result<(), String> {
    if beta1.is_finite() && (0.0..1.0).contains(&beta1) {
        Ok(())
    } else {
        Err(format!("--beta1 must be in [0, 1) (got {beta1})"))
    }
}

// =============================================================================
// パラメータ
// =============================================================================

/// Ranger optimizer のハイパパラメータ。
///
/// default (decay=0.01, beta1=0.99, beta2=0.999, alpha=0.5, k=6) は本 trainer の
/// 標準設定。`radam_step` kernel が要求する eps + n_sma_threshold を field 化して
/// いる。weight clip 範囲は layer (テンソル) ごとに量子化定数から導出する別概念
/// なので本 struct には持たせない (kernel launch 時に per-group で渡す)。
#[derive(Clone, Copy, Debug)]
pub struct RangerParams {
    /// weight decay 係数 (AdamW-style decoupled decay)。
    pub decay: f32,
    /// 1st moment EMA decay。
    pub beta1: f32,
    /// 2nd moment EMA decay。
    pub beta2: f32,
    /// 数値安定化用 epsilon (`1/sqrt(v)+eps`)。
    pub eps: f32,
    /// Lookahead lerp 係数 (`weights = alpha * weights + (1-alpha) * slow`)。
    pub alpha: f32,
    /// Lookahead lerp 周期 (`step % k == 0` で lerp 起動)。
    pub k: usize,
    /// RAdam variance 補正の閾値 (n_sma > threshold で `1/sqrt(v)` 経路を on)。
    pub n_sma_threshold: f32,
}

impl RangerParams {
    /// `Default::default()` と同値の `const` 定数。`const` 文脈で field を直接
    /// 参照したい呼び出し側 (kernel launch 引数) はこれを single source of
    /// truth として使うことで const 値の二重定義を防ぐ。
    pub const DEFAULT: Self = Self {
        decay: 0.01,
        beta1: 0.99,
        beta2: 0.999,
        eps: 1e-8,
        alpha: 0.5,
        k: 6,
        n_sma_threshold: 5.0,
    };
}

impl Default for RangerParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrected_adamw_matches_unbiased_moments_over_multiple_steps() {
        for beta1 in [OptimizerKind::AdamW.default_beta1(), 0.5] {
            corrected_adamw_matches_unbiased_moments(beta1);
        }
    }

    fn corrected_adamw_matches_unbiased_moments(beta1: f32) {
        use gpu_kernels::pointwise::radam_step::radam_step_cpu;
        let kind = OptimizerKind::AdamW;
        let (beta2, eps, lr, wd) = (0.999_f32, 1e-4_f32, 0.03_f32, 0.2_f32);
        let (mut w, mut m, mut v) = ([0.4_f32], [0.0_f32], [0.0_f32]);
        let (mut expected, mut mean, mut variance) = (0.4_f64, 0.0_f64, 0.0_f64);
        for step in 1..=32 {
            let gradient = if step % 3 == 0 {
                -0.0002_f32
            } else {
                0.0001_f32
            };
            let (scale, denom, epsilon, decay_mult) =
                kind.kernel_scalars(step, beta1, beta2, 5.0, eps, true);
            radam_step_cpu(
                &mut w,
                &mut m,
                &mut v,
                &mut [gradient],
                lr,
                scale,
                denom,
                wd * decay_mult,
                beta1,
                beta2,
                epsilon,
                -10.0,
                10.0,
                1,
            );
            let (b1, b2, g) = (f64::from(beta1), f64::from(beta2), f64::from(gradient));
            mean = b1 * mean + (1.0 - b1) * g;
            variance = b2 * variance + (1.0 - b2) * g * g;
            let m_hat = mean / (1.0 - b1.powf(step as f64));
            let v_hat = variance / (1.0 - b2.powf(step as f64));
            expected = expected * (1.0 - f64::from(lr) * f64::from(wd))
                - f64::from(lr) * m_hat / (v_hat.sqrt() + f64::from(eps));
            assert!(
                (f64::from(w[0]) - expected).abs() < 2e-6,
                "beta1 {beta1} step {step}"
            );
        }
    }

    #[test]
    fn disabled_bias_correction_keeps_kernel_arguments() {
        for kind in [
            OptimizerKind::Ranger,
            OptimizerKind::RAdam,
            OptimizerKind::AdamW,
            OptimizerKind::Sgd,
        ] {
            for step in [1, 6, 1000] {
                let beta1 = kind.default_beta1();
                let (scale, denom, eps, decay_mult) =
                    kind.kernel_scalars(step, beta1, 0.999, 5.0, 1e-8, false);
                assert_eq!(
                    (scale, denom),
                    kind.step_size_denom(step, beta1, 0.999, 5.0)
                );
                assert_eq!(eps.to_bits(), 1e-8_f32.to_bits());
                assert_eq!(decay_mult, 1.0);
            }
        }
    }

    #[test]
    fn ranger_params_default_values() {
        let p = RangerParams::default();
        // 標準 default: decay=0.01, beta1=0.99, beta2=0.999, alpha=0.5, k=6,
        // eps=1e-8, n_sma_threshold=5.0。weight clip 範囲は per-layer で別途渡す
        // ので本 struct には含まない。
        assert_eq!(p.decay, 0.01);
        assert_eq!(p.beta1, 0.99);
        assert_eq!(p.beta2, 0.999);
        assert_eq!(p.alpha, 0.5);
        assert_eq!(p.k, 6);
        assert_eq!(p.eps, 1e-8);
        assert_eq!(p.n_sma_threshold, 5.0);
    }

    #[test]
    fn optimizer_kind_parse_accepts_known_names_case_insensitive() {
        assert_eq!(OptimizerKind::parse("ranger"), Some(OptimizerKind::Ranger));
        assert_eq!(OptimizerKind::parse("Ranger"), Some(OptimizerKind::Ranger));
        assert_eq!(OptimizerKind::parse("radam"), Some(OptimizerKind::RAdam));
        assert_eq!(OptimizerKind::parse("RAdam"), Some(OptimizerKind::RAdam));
        assert_eq!(OptimizerKind::parse("adamw"), Some(OptimizerKind::AdamW));
        assert_eq!(OptimizerKind::parse("AdamW"), Some(OptimizerKind::AdamW));
        assert_eq!(OptimizerKind::parse("SGD"), Some(OptimizerKind::Sgd));
        assert_eq!(OptimizerKind::parse(""), None);
    }

    #[test]
    fn optimizer_kind_beta1_and_lookahead() {
        assert_eq!(OptimizerKind::Ranger.default_beta1(), 0.99);
        assert_eq!(OptimizerKind::RAdam.default_beta1(), 0.9);
        assert_eq!(OptimizerKind::AdamW.default_beta1(), 0.9);
        assert_eq!(OptimizerKind::Sgd.default_beta1(), 0.9);
        assert!(OptimizerKind::Ranger.uses_lookahead());
        assert!(!OptimizerKind::RAdam.uses_lookahead());
        assert!(!OptimizerKind::AdamW.uses_lookahead());
    }

    /// adamw は step によらず `(1.0, 1)` (bias correction なし)。
    #[test]
    fn adamw_step_size_denom_is_constant() {
        for step in [1_u64, 2, 6, 1000] {
            assert_eq!(
                OptimizerKind::AdamW.step_size_denom(step, 0.9, 0.999, 5.0),
                (1.0, 1)
            );
        }
    }

    /// adamw の per-step scalar `(1.0, 1)` を `radam_step` の CPU reference に
    /// 渡すと、bias correction なしの AdamW 更新式
    /// `p = (p * (1 - decay*lr)) - lr * m / (sqrt(v) + eps)` (+ clamp) に
    /// 一致する。独立に書き下した式と 1 step 突き合わせて固定する。
    #[test]
    fn adamw_scalars_reduce_radam_step_to_plain_adamw() {
        use gpu_kernels::pointwise::radam_step::radam_step_cpu;

        let (beta1, beta2, eps, lr, decay) = (
            OptimizerKind::AdamW.default_beta1(),
            0.999_f32,
            1e-8_f32,
            0.001_f32,
            0.01_f32,
        );
        let (min_w, max_w) = (-1.98_f32, 1.98_f32);
        let (w0, m0, v0, g) = (0.5_f32, 0.02_f32, 3e-4_f32, 0.1_f32);

        let mut weights = vec![w0];
        let mut m = vec![m0];
        let mut v = vec![v0];
        let mut grad = vec![g];
        let (step_size, denom) = OptimizerKind::AdamW.step_size_denom(1, beta1, beta2, 5.0);
        radam_step_cpu(
            &mut weights,
            &mut m,
            &mut v,
            &mut grad,
            lr,
            step_size,
            denom,
            decay,
            beta1,
            beta2,
            eps,
            min_w,
            max_w,
            1,
        );

        let m1 = beta1 * m0 + (1.0 - beta1) * g;
        let v1 = beta2 * v0 + (1.0 - beta2) * g * g;
        let expected =
            ((w0 * (1.0 - decay * lr)) - lr * m1 / (v1.sqrt() + eps)).clamp(min_w, max_w);
        assert_eq!(m[0], m1);
        assert_eq!(v[0], v1);
        assert!(
            (weights[0] - expected).abs() < 1e-7,
            "got {} exp {expected}",
            weights[0]
        );
    }

    #[test]
    fn sgd_kernel_scalars_match_classical_momentum_from_a_radam_mean() {
        for momentum in [OptimizerKind::Sgd.default_beta1(), 0.5] {
            sgd_matches_classical_momentum(momentum);
        }
    }

    fn sgd_matches_classical_momentum(momentum: f32) {
        use gpu_kernels::pointwise::radam_step::radam_step_cpu;

        let sgd = OptimizerKind::Sgd;
        let lr = 0.02;
        let decay = 0.03;
        let mut w = [0.5];
        let mut m = [0.03];
        let mut v = [0.0];
        let mut expected_weight = w[0];
        let mut expected_buffer = m[0] / (1.0 - momentum);
        for (step, gradient) in [0.12, -0.2, 0.0, 0.08].into_iter().enumerate() {
            let (step_size, denom) = sgd.step_size_denom(step as u64 + 1, momentum, 0.999, 5.0);
            radam_step_cpu(
                &mut w,
                &mut m,
                &mut v,
                &mut [gradient],
                lr,
                step_size,
                denom,
                sgd.kernel_weight_decay(decay, momentum),
                momentum,
                sgd.kernel_beta2(0.999),
                1e-8,
                -1.0,
                1.0,
                1,
            );
            expected_buffer = momentum * expected_buffer + gradient;
            expected_weight = expected_weight * (1.0 - lr * decay) - lr * expected_buffer;
            assert!((w[0] - expected_weight).abs() < 1e-7);
            assert!((m[0] / (1.0 - momentum) - expected_buffer).abs() < 1e-6);
            assert_eq!(v, [0.0]);
        }
    }

    /// ranger / radam は各自の beta1 で rectified schedule を計算する。
    /// beta1 は `step_size` の bias correction 項 `1 - beta1^t` にのみ影響し、
    /// `denom` は beta2 のみで決まる。
    #[test]
    fn ranger_and_radam_step_size_follow_rectified_schedule() {
        for step in [1_u64, 10, 1000] {
            let ranger = OptimizerKind::Ranger.step_size_denom(step, 0.99, 0.999, 5.0);
            let radam = OptimizerKind::RAdam.step_size_denom(step, 0.9, 0.999, 5.0);
            assert_eq!(
                ranger,
                radam_compute_step_size_denom(step, 0.99, 0.999, 5.0)
            );
            assert_eq!(radam, radam_compute_step_size_denom(step, 0.9, 0.999, 5.0));
            assert_eq!(ranger.1, radam.1);
        }
    }

    #[test]
    fn beta1_override_replaces_the_default_for_every_kind() {
        for kind in [
            OptimizerKind::Ranger,
            OptimizerKind::RAdam,
            OptimizerKind::AdamW,
            OptimizerKind::Sgd,
        ] {
            assert_eq!(kind.resolve_beta1(None), kind.default_beta1());
            assert_eq!(kind.resolve_beta1(Some(0.95)), 0.95);
        }
        assert_eq!(
            OptimizerKind::Ranger.step_size_denom(10, 0.9, 0.999, 5.0),
            OptimizerKind::RAdam.step_size_denom(10, 0.9, 0.999, 5.0)
        );
        assert_eq!(
            OptimizerKind::Sgd.step_size_denom(1, 0.5, 0.999, 5.0),
            (2.0, 0)
        );
    }

    #[test]
    fn validate_beta1_accepts_only_zero_to_below_one() {
        for ok in [0.0_f32, 0.5, 0.9, 0.99, 0.999_999] {
            assert!(validate_beta1(ok).is_ok(), "{ok}");
        }
        for bad in [-0.1_f32, 1.0, 1.5, f32::NAN, f32::INFINITY] {
            let err = validate_beta1(bad).unwrap_err();
            assert!(err.contains("--beta1 must be in [0, 1)"), "{bad}: {err}");
        }
    }
}
