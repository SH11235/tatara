//! `abs_pow(2) * scale` forward / gradient kernel の reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn abs_pow2_scale_fwd` / `_grad`) は `bins/nnue_train/src/
//! main.rs` に inline 定義 (cuda-oxide bin-entry 制約)。`l1_sqr = l1_main^2 *
//! (127/128)` (= `L1_SQR_SCALE`) の計算に使う。
//!
//! ## アルゴリズム
//!
//! ```text
//! forward:  y[i]  = x[i] * x[i] * scale       # |x|^2 == x^2 なので abs 不要
//! gradient: dx[i] = 2 * x[i] * scale * dy[i]  # d(x^2*scale)/dx = 2 x scale
//! ```
//!
//! - `|x|^2 = x^2` なので abs 演算は不要 (kernel は `x * x` を直書き)。
//! - scale は `127.0/128.0` (= `L1_SQR_SCALE`)、qa=127 量子化由来。
//! - NaN は伝搬する (`NaN * NaN * scale = NaN`、`2 * NaN * ... = NaN`)。

/// `abs_pow(2) * scale` forward reference — `y[i] = x[i] * x[i] * scale`。
///
/// `x.len() == y.len() == n` 前提。
pub fn abs_pow2_scale_fwd_cpu(x: &[f32], y: &mut [f32], scale: f32, n: usize) {
    for i in 0..n {
        let xi = x[i];
        y[i] = xi * xi * scale;
    }
}

/// `abs_pow(2) * scale` gradient reference — `dx[i] = 2 * x[i] * scale * dy[i]`。
///
/// `x.len() == dy.len() == dx.len() == n` 前提。
pub fn abs_pow2_scale_grad_cpu(x: &[f32], dy: &[f32], dx: &mut [f32], scale: f32, n: usize) {
    for i in 0..n {
        let xi = x[i];
        dx[i] = 2.0_f32 * xi * scale * dy[i];
    }
}
