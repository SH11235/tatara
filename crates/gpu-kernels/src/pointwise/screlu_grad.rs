//! SCReLU activation gradient (fused) の reference CPU 実装。
//!
//! GPU 側 `#[kernel] fn screlu_grad` は呼び出し元 bin entry に inline 定義する
//! (cuda-oxide rustc-codegen-cuda backend の bin-entry 制約)。本 module は
//! GPU↔CPU 数値同等性テストの reference 用。
//!
//! ## アルゴリズム
//!
//! SCReLU の forward / backward は次の通り:
//!
//! ```text
//! SCReLU.forward(x)  = clamp(x, 0, 1)^2
//! SCReLU.backward(y) = 2 * sqrt(y) * IsPositive(1 - sqrt(y))
//!                    = 2 * a * (a > 0 && a < 1)        (a = clamp(x, 0, 1))
//! ```
//!
//! 入力 `x` を直接受け取る fused 形式に書き直すと 1 thread = 1 element で:
//!
//! ```text
//! a    = clamp(x, 0, 1)
//! dydx = if a > 0 && a < 1 { 2 * a } else { 0 }
//! dL_dx = dL_dy * dydx
//! ```
//!
//! 端点 `x = 0` (a = 0) と `x = 1` (a = 1) では derivative は 0 (劣微分 0)。
//!
//! ## 入力 x を受け取る理由 (出力 y を受け取る形との対比)
//!
//! - 出力 y からの再構成 `2 * sqrt(y) * IsPositive(1 - sqrt(y))` (y = a^2) は
//!   `sqrt(a*a)` の中間丸めが入る。x から `clamp` 1 回で再計算した方が float
//!   round-off が小さく、`sqrt` intrinsic call も避けられる
//! - 結果は数学的に同値 (`2 * a * (a > 0 && a < 1)`)
//!
//! ## cuda-oxide 制限
//!
//! - GPU `#[kernel]` 側は `f32::clamp` / `f32::max` / `f32::min` を lower でき
//!   ないため `if-else` ladder で展開する (`x < 0 ? 0 : x > 1 ? 1 : x`)
//! - `IsPositive` (a > 0 && a < 1) も bool → f32 cast を介さず `if-else` で書く
//! - host CPU reference では `f32::clamp` を使う (host 実行では問題なく動く)

/// Reference CPU 実装。
///
/// In-place 出力 (`dl_dx`) を 1 element ずつ埋める。`x.len() / dl_dy.len() /
/// dl_dx.len() == n` を host 側 invariant として要求する。
///
/// 計算式:
///
/// ```text
/// a    = clamp(x[i], 0.0, 1.0)
/// dydx = if 0.0 < a && a < 1.0 { 2.0 * a } else { 0.0 }
/// dl_dx[i] = dl_dy[i] * dydx
/// ```
///
/// ## NaN / Inf 挙動
///
/// - `x[i] = NaN`: `clamp(NaN, 0, 1)` は `NaN`、続く `0 < a` / `a < 1` 比較は
///   IEEE 754 で両方 false に倒れるため `dydx = 0`、`dl_dx = 0`
///   (ただし `dl_dy[i] = NaN` なら `0 * NaN = NaN` で伝搬)
/// - `x[i] = +Inf`: clamp で `a = 1.0`、`a < 1` false → `dydx = 0`
/// - `x[i] = -Inf`: clamp で `a = 0.0`、`0 < a` false → `dydx = 0`
///
/// NaN を 0 grad に握り潰すため学習中の NaN 検出はできないが、SCReLU.backward に
/// NaN が渡る時点で forward が病態なので forward / loss 経路で気付く前提。
pub fn screlu_grad_cpu(x: &[f32], dl_dy: &[f32], dl_dx: &mut [f32], n: usize) {
    for i in 0..n {
        let a = x[i].clamp(0.0_f32, 1.0_f32);
        let dydx = if a > 0.0_f32 && a < 1.0_f32 {
            2.0_f32 * a
        } else {
            0.0_f32
        };
        dl_dx[i] = dl_dy[i] * dydx;
    }
}
