//! SCReLU (squared clipped ReLU) activation forward kernel の reference CPU 実装。
//!
//! GPU 側 `#[kernel] fn screlu_fwd` は呼び出し元 bin entry (`bins/nnue_train/src/
//! main.rs`) に inline 定義する (cuda-oxide rustc-codegen-cuda backend の
//! bin-entry 制約)。本 module は GPU↔CPU 数値同等性テストの reference 用。
//! `screlu_grad` (gradient) と対になる forward。
//!
//! ## アルゴリズム
//!
//! ```text
//! a    = clip(x[i], 0, 1)
//! y[i] = a * a
//! ```
//!
//! - clip 境界は `[0, 1]`。`screlu_grad` が前提とする `forward = clip(x, 0, 1)^2`
//!   と整合する。
//! - GPU `#[kernel]` 側は `f32::clamp` を lower できないため `if-else` ladder
//!   (`x < 0 ? 0 : x > 1 ? 1 : x`) で clip を展開する。reference も同じ if-else で
//!   書き、kernel と bit-完全一致させる (数値同等性テストの tolerance は 0)。
//! - NaN: `NaN < 0` も `NaN > 1` も false なので `a = NaN`、`y = NaN * NaN = NaN`。
//!   reference / kernel とも NaN をそのまま伝搬する。

/// SCReLU forward reference — `y[i] = clip(x[i], 0, 1)²`。
///
/// `x.len() == y.len() == n` を host invariant として要求する
/// (`n > x.len()` は panic)。
#[allow(clippy::manual_clamp)] // kernel の if-else 展開と bit-完全一致させるため。
pub fn screlu_fwd_cpu(x: &[f32], y: &mut [f32], n: usize) {
    for i in 0..n {
        let xi = x[i];
        let a = if xi < 0.0_f32 {
            0.0_f32
        } else if xi > 1.0_f32 {
            1.0_f32
        } else {
            xi
        };
        y[i] = a * a;
    }
}
