//! Win-rate-model (WRM) loss kernel の reference CPU 実装。
//!
//! GPU 側 `#[kernel] fn loss_wrm` は呼び出し元 bin entry に inline 定義する
//! (cuda-oxide rustc-codegen-cuda backend の bin-entry 制約)。本 module は
//! GPU↔CPU 数値同等性テストの reference 用。
//!
//! ## アルゴリズム
//!
//! 教師 score と net 出力の双方を win-rate に変換し、その誤差を loss とする
//! (default は二乗誤差、extended は nnue-pytorch 一般化 loss、[`loss_wrm_cpu`] の doc
//! を参照)。target / prediction 双方で sigmoid 対称差を取る:
//!
//! ```text
//! per position i:
//!     # --- target (offset/scaling は caller 指定、既定 270 / 380) ---
//!     pt   = (score[i]  - target_offset) / target_scaling
//!     pmt  = (-score[i] - target_offset) / target_scaling
//!     target_wrm = 0.5 * (1 + sigmoid(pt) - sigmoid(pmt))
//!     lam  = ((ignore_draws && wdl[i] == 0.5) || wdl[i] < 0) ? 0 : lambda
//!     target = lam * wdl[i] + (1 - lam) * target_wrm
//!     # --- prediction (scorenet = out * nnue2score) ---
//!     scorenet = out[i] * nnue2score
//!     q   = sigmoid((scorenet  - in_offset) / in_scaling)
//!     qm  = sigmoid((-scorenet - in_offset) / in_scaling)
//!     qf  = 0.5 * (1 + q - qm)
//!     err = qf - target
//!     loss_acc += err^2                          # un-normalized sum
//!     # chain rule: dq/dout = q(1-q) * nnue2score/in_scaling,
//!     #             dqm/dout = -qm(1-qm) * nnue2score/in_scaling
//!     #             dqf/dout = 0.5 * (nnue2score/in_scaling) * (q(1-q) + qm(1-qm))
//!     #             dL/dout  = 2*err * dqf/dout  → 2 と 0.5 が打ち消し合う
//!     dl_dout[i] = err * (nnue2score / in_scaling) * (q(1-q) + qm(1-qm)) * per_pos_norm[i]
//! ```
//!
//! ## `loss_wdl` (sigmoid-MSE) との違い / なぜ WRM が要るか
//!
//! [`super::loss_wdl::loss_wdl_cpu`] は `p = sigmoid(out * scale)` で net_output に
//! `scale = 1/scale_param` を掛けるため net_output は **cp 単位** (`out ≈ cp`) で
//! 収束する。一方 WRM loss は `scorenet = out * nnue2score` (= `out * 600`) を
//! cp 単位とみなすため、net_output は **`out ≈ cp / nnue2score` (O(1))** で収束する。
//! 量子化 net の `fv_scale` は `QA * QB / (net 出力 1 単位が表す cp)` で決まる。
//! WRM では、この分母の cp/output 比を主に `nnue2score` が定める。その量子化
//! フォーマット向けの net を学習するには WRM loss を使う (sigmoid-MSE で学習した net
//! は byte レイアウトは互換だが数値スケールが大きくずれて量子化後に破綻する)。
//!
//! ## 定数
//!
//! - target 側 `target_offset` / `target_scaling` は caller 指定 (CLI
//!   `--wrm-target-offset` / `--wrm-target-scaling`、既定 270 / 380)。既定 270/380 は
//!   chess の評価値分布向けの値で、score 分布が異なるドメインでは再調整する
//! - prediction 側 `in_offset` / `in_scaling` は CLI `--wrm-in-offset` (既定 270、
//!   prediction sigmoid の中心) / `--wrm-in-scaling` (既定 340)、いずれも target 側と
//!   独立に指定する
//! - `lambda` (WDL blend) は典型的には 0.0 (target = target_wrm のみ) だが、
//!   WdlScheduler 互換のため引数として残す (`lambda = 1.0` で純 WDL)
//!
//! ## 実装メモ
//!
//! WRM target + WDL blend を kernel 内に畳み込み、`score` (raw cp) と `wdl`
//! ({-1 = score only, 0, 0.5, 1}) を 2 buffer で渡す (`loss_wdl` と同じ trade-off)。
//!
//! ## NaN / Inf 挙動
//!
//! - `out[i] = NaN` / `score[i] = NaN` → sigmoid 経由で NaN 伝搬 (`loss_wdl` と同じ、
//!   学習中の NaN を loss 経路で気付ける)
//! - `|score|` が非常に大きい場合 (例: ±32000 の mate-stamp) `(score -
//!   target_offset)/target_scaling` が既定 380 で ±84 程度になり sigmoid が 0/1 に
//!   飽和する。`exp(±84)` は f32 範囲内 (`exp(88.7) ≈ 3.4e38`) なので overflow せず、
//!   target_wrm は 0 か 1 に張り付くだけで NaN にならない。`q*(1-q)` も飽和時は 0 に
//!   なり grad が消える

use super::wdl_jitter::WdlBlend;

/// Reference CPU 実装。`extended == false` で二乗誤差 (GPU `loss_wrm` の `extended==0`
/// 経路)、`true` で nnue-pytorch `calculate_sf_loss` 一般化 loss (`extended==1` 経路)。
///
/// In-place 出力:
/// - `dl_dout[i]`: per-position grad (`per_pos_norm` または extended の `1/Σw` 込み)
/// - `loss_acc`: per-position loss 寄与の host 単一-thread 累積 (atomic 不要)。default
///   は `err^2`、extended は `L_i * w_i * n / Σw` (GPU と同単位、§ extended を参照)
///
/// 入力前提:
/// - `out.len() == score.len() == wdl.len() == per_pos_norm.len() == dl_dout.len() == n`
/// - `nnue2score > 0` / `in_scaling > 0` / `target_scaling > 0` (CLI
///   `--wrm-nnue2score` / `--wrm-in-scaling` / `--wrm-target-scaling` は正値、
///   host 側で保証)、`in_offset` / `target_offset` は任意の有限値
/// - jitter 無効時の `lambda ∈ [0, 1]` (1.0 で純 WDL ターゲット、0.0 で純 WRM ターゲット)
/// - `wdl[i] ∈ {-1.0, 0.0, 0.5, 1.0}` (-1 = score only) (loss / draw / win)
/// - extended では `pow_exp` / `weight_boost_w2` は weight base ≥ 0 への powf として
///   評価する (base = `(pf-0.5)^2 * pf*(1-pf)` は pf∈[0,1] で常に ≥ 0)
///
/// # extended の Σw 正規化
///
/// nnue-pytorch は `loss = (loss*weights).sum() / weights.sum()`。Σw は全 position の
/// reduction なので GPU では `wrm_weight_sum` kernel が `loss_wrm` の前に確定させる。
/// 本 CPU 実装は同値に、1 周目で `Σw` を f32 weight の f64 和として求め、2 周目で
/// grad を `w_i / Σw`、loss 寄与を `L_i * w_i * n / Σw` とする。
///
/// 引数 19 個は host invariant を漏れなく渡すため。`clippy::too_many_arguments`
/// を allow する。
#[allow(clippy::too_many_arguments)]
pub fn loss_wrm_cpu(
    out: &[f32],
    score: &[f32],
    wdl: &[f32],
    per_pos_norm: &[f32],
    dl_dout: &mut [f32],
    loss_acc: &mut f64,
    lambda: impl Into<WdlBlend>,
    nnue2score: f32,
    in_scaling: f32,
    in_offset: f32,
    target_offset: f32,
    target_scaling: f32,
    pow_exp: f32,
    qp_asymmetry: f32,
    weight_boost_w1: f32,
    weight_boost_w2: f32,
    extended: bool,
    ignore_draws: bool,
    n: usize,
) {
    // extended のときだけ先に Σw を確定させる (GPU の wrm_weight_sum 相当)。
    let inv_sum_w = if extended {
        let mut sum_w = 0.0_f64;
        for &s in score.iter().take(n) {
            sum_w += wrm_weight(
                s,
                target_offset,
                target_scaling,
                weight_boost_w1,
                weight_boost_w2,
            ) as f64;
        }
        (1.0_f64 / sum_w) as f32
    } else {
        0.0_f32
    };

    let lambda = lambda.into();
    for i in 0..n {
        // target: WRM applied to raw cp score
        let target_wrm = target_win_rate(score[i], target_offset, target_scaling);
        let lam = lambda.row_lambda(wdl[i], ignore_draws, i as u32);
        let target = lam * wdl[i] + (1.0_f32 - lam) * target_wrm;

        // prediction: WRM applied to net output (scorenet = out * nnue2score)
        let scorenet = out[i] * nnue2score;
        let q = sigmoid_f32((scorenet - in_offset) / in_scaling);
        let qm = sigmoid_f32((-scorenet - in_offset) / in_scaling);
        let qf = 0.5_f32 * (1.0_f32 + q - qm);

        let err = qf - target;

        if !extended {
            let norm = per_pos_norm[i];
            *loss_acc += (err as f64) * (err as f64);
            dl_dout[i] =
                err * (nnue2score / in_scaling) * (q * (1.0_f32 - q) + qm * (1.0_f32 - qm)) * norm;
            continue;
        }

        let pf = target_wrm;
        let wb_base = (pf - 0.5_f32) * (pf - 0.5_f32) * pf * (1.0_f32 - pf);
        let weight =
            1.0_f32 + (2.0_f32.powf(weight_boost_w1) - 1.0_f32) * wb_base.powf(weight_boost_w2);
        let asym = if qf > target {
            1.0_f32 + qp_asymmetry
        } else {
            1.0_f32
        };
        let abs_err = err.abs();
        let pow_abs = abs_err.powf(pow_exp - 1.0_f32);
        let signed_pow = if err < 0.0_f32 { -pow_abs } else { pow_abs };
        let dqf_dout =
            0.5_f32 * (nnue2score / in_scaling) * (q * (1.0_f32 - q) + qm * (1.0_f32 - qm));
        dl_dout[i] = (weight * inv_sum_w) * (asym * pow_exp * signed_pow) * dqf_dout;
        let loss_i = asym * abs_err.powf(pow_exp) * weight * (n as f32) * inv_sum_w;
        *loss_acc += loss_i as f64;
    }
}

/// extended WRM loss の per-position weight `w = 1 + (2^w1 - 1) * ((pf-0.5)^2 *
/// pf*(1-pf))^w2`。`pf` は score 由来の WRM 変換 (target side)。GPU `loss_wrm` /
/// `wrm_weight_sum` と同式 (f32 算術)。
fn wrm_weight(
    score: f32,
    target_offset: f32,
    target_scaling: f32,
    weight_boost_w1: f32,
    weight_boost_w2: f32,
) -> f32 {
    let pf = target_win_rate(score, target_offset, target_scaling);
    let wb_base = (pf - 0.5_f32) * (pf - 0.5_f32) * pf * (1.0_f32 - pf);
    1.0_f32 + (2.0_f32.powf(weight_boost_w1) - 1.0_f32) * wb_base.powf(weight_boost_w2)
}

/// Convert a side-to-move teacher score to its WRM target before blending the game result.
#[inline]
pub fn target_win_rate(score: f32, target_offset: f32, target_scaling: f32) -> f32 {
    let pt = (score - target_offset) / target_scaling;
    let pmt = (-score - target_offset) / target_scaling;
    0.5_f32 * (1.0_f32 + sigmoid_f32(pt) - sigmoid_f32(pmt))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq_f64(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// default (二乗誤差) 経路の薄い wrapper。extended 拡張引数を既定値 (pow_exp=2 /
    /// qp_asymmetry=0 / w1=0 / w2=0.5 / extended=false) で埋め、二乗誤差経路だけを検証
    /// する既存テストの呼び出しを短く保つ。
    #[allow(clippy::too_many_arguments)]
    fn wrm_sq(
        out: &[f32],
        score: &[f32],
        wdl: &[f32],
        per_pos_norm: &[f32],
        dl_dout: &mut [f32],
        loss_acc: &mut f64,
        lambda: f32,
        nnue2score: f32,
        in_scaling: f32,
        in_offset: f32,
        target_offset: f32,
        target_scaling: f32,
        n: usize,
    ) {
        super::loss_wrm_cpu(
            out,
            score,
            wdl,
            per_pos_norm,
            dl_dout,
            loss_acc,
            lambda,
            nnue2score,
            in_scaling,
            in_offset,
            target_offset,
            target_scaling,
            2.0,
            0.0,
            0.0,
            0.5,
            false,
            false,
            n,
        );
    }

    /// 解析勾配が数値微分 (中心差分) と一致することを確認する。`per_pos_norm = 1`
    /// なので `dl_dout[i] = dL_i/dout[i]` (L_i = err_i^2)。
    #[test]
    fn analytic_grad_matches_finite_difference() {
        let outs = [0.2_f32, -1.3, 0.75, 3.1, -0.4];
        let score_v = [400.0_f32, -50.0, 1800.0, -3000.0, 12.0];
        let nnue2score = 600.0_f32;
        let in_scaling = 340.0_f32;
        let lambda = 0.0_f32;

        let loss_only = |o: f32, s: f32| -> f64 {
            let mut dl = [0.0_f32];
            let mut acc = 0.0_f64;
            wrm_sq(
                &[o],
                &[s],
                &[1.0],
                &[1.0],
                &mut dl,
                &mut acc,
                lambda,
                nnue2score,
                in_scaling,
                270.0,
                270.0,
                380.0,
                1,
            );
            acc
        };

        for (&o, &s) in outs.iter().zip(score_v.iter()) {
            let mut dl = [0.0_f32];
            let mut acc = 0.0_f64;
            wrm_sq(
                &[o],
                &[s],
                &[1.0],
                &[1.0],
                &mut dl,
                &mut acc,
                lambda,
                nnue2score,
                in_scaling,
                270.0,
                270.0,
                380.0,
                1,
            );
            // 中心差分は f64 で評価して打ち切り誤差を抑える
            let h = 1.0e-3_f64;
            let lp = loss_only((o as f64 + h) as f32, s);
            let lm = loss_only((o as f64 - h) as f32, s);
            let num_grad = (lp - lm) / (2.0 * h);
            let diff = ((dl[0] as f64) - num_grad).abs();
            let scale = num_grad.abs().max(1e-6);
            // f32 で評価した loss の中心差分なので tol は緩め (符号 / 係数 (×2 / ÷0.5)
            // のミスを捕まえるのが目的)。
            assert!(
                diff / scale < 1e-2,
                "out={o} score={s}: analytic {} numeric {num_grad} rel-diff {}",
                dl[0],
                diff / scale
            );
        }
    }

    /// extended の既定拡張パラメータ (pow_exp=2 / qp=0 / w1=0) は二乗誤差経路に帰着する。
    /// w1=0 で全 weight=1 → Σw=n → 正規化 1/n、`|err|^2 ≈ err^2` で grad / loss が
    /// default 経路と一致する (powf / 1÷Σw 経由のため bit-identical ではなく許容差で照合)。
    #[test]
    fn extended_default_params_reduce_to_squared_error() {
        let out = vec![0.4_f32, -1.1, 0.05, 2.0];
        let score = vec![300.0_f32, -700.0, 50.0, -2500.0];
        let wdl = vec![1.0_f32, 0.0, 0.5, 0.0];
        let per_pos_norm = vec![0.25_f32; 4]; // = 1/n
        let n = 4;

        let mut dl_def = vec![0.0_f32; n];
        let mut acc_def = 0.0_f64;
        wrm_sq(
            &out,
            &score,
            &wdl,
            &per_pos_norm,
            &mut dl_def,
            &mut acc_def,
            0.0,
            600.0,
            340.0,
            270.0,
            270.0,
            380.0,
            n,
        );

        let mut dl_ext = vec![0.0_f32; n];
        let mut acc_ext = 0.0_f64;
        loss_wrm_cpu(
            &out,
            &score,
            &wdl,
            &per_pos_norm,
            &mut dl_ext,
            &mut acc_ext,
            0.0,
            600.0,
            340.0,
            270.0,
            270.0,
            380.0,
            2.0, // pow_exp
            0.0, // qp_asymmetry
            0.0, // w1 → weights ≡ 1
            0.5, // w2 (w1=0 なので無関係)
            true,
            false,
            n,
        );

        // default は Σ err^2、extended は n × (Σ err^2 / Σw) で Σw=n のため同単位。
        assert!(
            approx_eq_f64(acc_def, acc_ext, 1e-6 * acc_def.abs().max(1.0)),
            "loss default={acc_def} extended={acc_ext}"
        );
        for i in 0..n {
            let diff = ((dl_def[i] as f64) - (dl_ext[i] as f64)).abs();
            assert!(
                diff <= 1e-6 * (dl_def[i].abs() as f64).max(1e-6),
                "i={i}: default grad {} extended grad {}",
                dl_def[i],
                dl_ext[i]
            );
        }
    }

    /// extended の解析勾配が数値微分と一致する (weight boost / asymmetry on、n≥2 で
    /// Σw 正規化も検証)。`dl_dout[k] = d(loss_acc/n)/dout_k` (loss_acc は n×平均 loss、
    /// grad は平均 loss の勾配。Σw は score のみ依存で out 摂動に不変)。
    #[test]
    fn extended_analytic_grad_matches_finite_difference() {
        let out = [0.6_f32, -1.4, 0.2];
        let score = [350.0_f32, -90.0, 2200.0];
        let wdl = [1.0_f32, 0.0, 0.5];
        let per_pos_norm = [1.0_f32; 3];
        let n = 3;
        let pow_exp = 2.5_f32;
        let qp = 0.4_f32;
        let w1 = 1.5_f32;
        let w2 = 0.5_f32;

        let mut dl = vec![0.0_f32; n];
        let mut acc = 0.0_f64;
        loss_wrm_cpu(
            &out,
            &score,
            &wdl,
            &per_pos_norm,
            &mut dl,
            &mut acc,
            0.0,
            600.0,
            340.0,
            270.0,
            270.0,
            380.0,
            pow_exp,
            qp,
            w1,
            w2,
            true,
            false,
            n,
        );

        let loss_acc_at = |k: usize, ok: f32| -> f64 {
            let mut o = out;
            o[k] = ok;
            let mut d = vec![0.0_f32; n];
            let mut a = 0.0_f64;
            loss_wrm_cpu(
                &o,
                &score,
                &wdl,
                &per_pos_norm,
                &mut d,
                &mut a,
                0.0,
                600.0,
                340.0,
                270.0,
                270.0,
                380.0,
                pow_exp,
                qp,
                w1,
                w2,
                true,
                false,
                n,
            );
            a
        };

        let h = 1.0e-3_f64;
        for k in 0..n {
            let lp = loss_acc_at(k, (out[k] as f64 + h) as f32);
            let lm = loss_acc_at(k, (out[k] as f64 - h) as f32);
            // d loss_acc/dout_k = n × dl_dout[k] (loss_acc は平均 loss の n 倍)。
            let num_grad = (lp - lm) / (2.0 * h) / (n as f64);
            let diff = ((dl[k] as f64) - num_grad).abs();
            let scale = num_grad.abs().max(1e-6);
            assert!(
                diff / scale < 2e-2,
                "k={k}: analytic {} numeric {num_grad} rel-diff {}",
                dl[k],
                diff / scale
            );
        }
    }
    #[test]
    fn eval_only_rows_ignore_lambda() {
        for extended in [false, true] {
            let out = [0.4_f32, -0.7, 0.2];
            let score = [200.0_f32, -300.0, 100.0];
            let wdl = [super::super::EVAL_ONLY_WDL, 0.0, 1.0];
            let run = |i: usize, lambda: f32, ignore_draws: bool| {
                let mut grad = [0.0_f32];
                let mut loss = 0.0_f64;
                loss_wrm_cpu(
                    &out[i..=i],
                    &score[i..=i],
                    &wdl[i..=i],
                    &[1.0],
                    &mut grad,
                    &mut loss,
                    lambda,
                    600.0,
                    340.0,
                    270.0,
                    270.0,
                    380.0,
                    2.0,
                    0.0,
                    0.0,
                    0.5,
                    extended,
                    ignore_draws,
                    1,
                );
                (loss, grad[0])
            };
            for lambda in [0.0, 0.3, 0.8, 1.0] {
                for ignore_draws in [false, true] {
                    assert_eq!(run(0, lambda, ignore_draws), run(0, 0.0, false));
                }
            }
            assert_eq!(run(1, 0.8, true), run(1, 0.8, false));
            assert_eq!(run(2, 0.8, true), run(2, 0.8, false));
        }
    }
}
