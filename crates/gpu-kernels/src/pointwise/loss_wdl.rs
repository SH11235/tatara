//! Sigmoid + WDL blend + scale loss kernel の reference CPU 実装。
//!
//! GPU 側 `#[kernel] fn loss_wdl` は呼び出し元 bin entry に inline 定義する
//! (cuda-oxide rustc-codegen-cuda backend の bin-entry 制約)。本 module は
//! GPU↔CPU 数値同等性テストの reference 用。
//!
//! ## アルゴリズム
//!
//! NNUE training の `MSE-on-sigmoid + WDL blend` を 1 fused kernel にまとめる:
//!
//! ```text
//! per position i:
//!     p   = sigmoid(out[i] * scale)            # NNUE eval を確率に
//!     ys  = sigmoid(score[i] * scale)          # 教師 cp score を確率に
//!     lam = ((ignore_draws && wdl[i] == 0.5) || wdl[i] < 0) ? 0 : lambda   # result 欠損行は score のみ
//!     y   = lam * wdl[i] + (1 - lam) * ys      # WDL blend
//!     err = p - y
//!     loss_acc += err^2                        # un-normalized sum
//!     dl_dout[i] = 2 * err * p * (1 - p) * scale * per_pos_norm[i]
//! ```
//!
//! - `out`, `score` は同じ cp scale を共有する前提 (`scale = 1/scale_param`)
//! - `lambda = 1.0` で純 WDL ターゲット、`lambda = 0.0` で純 score sigmoid
//!   (WdlScheduler が batch / superbatch 単位で動的に決める想定)
//! - `wdl[i] ∈ {-1.0, 0.0, 0.5, 1.0}` (-1 = score only) (loss=0, draw=0.5, win=1)
//! - `per_pos_norm[i]` は `1 / (n_games * game_len)`、loss_acc 側には乗らず
//!   grad だけに乗る convention
//!
//! ## 実装メモ
//!
//! - WDL blend を kernel 内に畳み込み、`score` (raw cp) と `wdl` ({-1 = score only, 0, 0.5, 1})
//!   を 2 buffer で渡す。batch 1 度しか転送しないため pre-compute する場合と
//!   比較して total memory traffic は同等以下
//! - chain rule で sigmoid(out * scale) の `out` 微分には `* scale` が乗る
//!   (`d/du sigmoid(u) = p (1-p)`、`u = out * scale`)
//!
//! ## NaN / Inf 挙動
//!
//! - `out[i] = NaN` → `p = sigmoid(NaN) = NaN`、`err = NaN`、`loss = NaN`、
//!   `dl_dout = NaN` (NaN を伝搬)
//! - `score[i] = NaN` も同様に NaN 伝搬
//! - 負の `wdl[i]` は score-only として扱う。正の範囲外値や NaN は clamp しない。
//! - SCReLU と異なり本 kernel は NaN を握り潰さず伝搬するため、学習中の NaN は
//!   loss 経路で気付ける

use super::wdl_jitter::WdlBlend;

/// Reference CPU 実装。
///
/// In-place 出力:
/// - `dl_dout[i]`: per-position grad (`per_pos_norm` 込み)
/// - `loss_acc`: per-position `err^2` の host 単一-thread 累積 (atomic 不要)
///
/// 入力前提:
/// - `out.len() == score.len() == wdl.len() == per_pos_norm.len() == dl_dout.len() == n`
/// - `scale > 0`。負の scale は sigmoid を反転させ chain rule で grad の符号も
///   反転するため別 loss になる (NNUE の `1/scale_param` 用法では常に正、host
///   側で保証する前提)
/// - jitter 無効時の `lambda ∈ [0, 1]` (1.0 で純 WDL ターゲット、0.0 で純 score sigmoid)
/// - `wdl[i] ∈ {-1.0, 0.0, 0.5, 1.0}` (-1 = score only) (loss / draw / win)
///
/// 引数 10 個は host invariant を漏れなく渡すため。`clippy::too_many_arguments`
/// を allow する。
#[allow(clippy::too_many_arguments)]
pub fn loss_wdl_cpu(
    out: &[f32],
    score: &[f32],
    wdl: &[f32],
    per_pos_norm: &[f32],
    dl_dout: &mut [f32],
    loss_acc: &mut f64,
    lambda: impl Into<WdlBlend>,
    scale: f32,
    ignore_draws: bool,
    n: usize,
) {
    let lambda = lambda.into();
    for i in 0..n {
        let p = sigmoid_f32(out[i] * scale);
        let ys = sigmoid_f32(score[i] * scale);
        let lam = lambda.row_lambda(wdl[i], ignore_draws, i as u32);
        let y = lam * wdl[i] + (1.0_f32 - lam) * ys;
        let err = p - y;
        let norm = per_pos_norm[i];
        *loss_acc += (err as f64) * (err as f64);
        dl_dout[i] = 2.0_f32 * err * p * (1.0_f32 - p) * scale * norm;
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}
