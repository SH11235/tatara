//! Elementwise add kernel の reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn elementwise_add`) は `bins/nnue_train/src/kernels/` に
//! 定義 (cuda-oxide bin-entry 制約)。forward の `l1_total_sorted =
//! l1_bucket_sorted + l1_shared_out`、`net_output = l3_out + l1_skip` と、backward の
//! gradient-combine (`dl1_main = dl1_main_from_concat + dl1_main_from_sqr`、
//! `dcombined = dcombined_from_l1 + dcombined_from_l1_shared`) に使われる。
//!
//! ## アルゴリズム
//!
//! ```text
//! c[i] = a[i] + b[i]
//! ```
//!
//! - NaN / Inf は IEEE 754 のまま伝搬。

/// Elementwise add reference — `c[i] = a[i] + b[i]`。
///
/// `a.len() == b.len() == c.len() == n` 前提。
pub fn elementwise_add_cpu(a: &[f32], b: &[f32], c: &mut [f32], n: usize) {
    for i in 0..n {
        c[i] = a[i] + b[i];
    }
}
