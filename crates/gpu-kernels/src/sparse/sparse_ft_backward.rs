//! Sparse feature transform backward kernel (HalfKA_hm 用、atomic scatter) の
//! reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn sparse_ft_backward`) は `bins/nnue_train/src/kernels/` に
//! 定義されている (cuda-oxide rustc-codegen-cuda backend は bin entry
//! 経由で到達可能な kernel しか PTX 化しないため)。本 module の
//! `sparse_ft_backward_cpu` は GPU と同じロジックを host に書き写したもので、
//! GPU↔CPU 数値同等性テストの reference に使う。
//!
//! ## アルゴリズム
//!
//! sparse forward の対 backward。column-major weight layout
//! (`grad_weight[idx * rows + ri]`) は forward と同型。複数 (bi, ni) が同じ
//! (idx, ri) cell に書き込むため **atomic scatter** で実装する (GPU 側のみ、
//! CPU reference は host single-thread で sequential add)。
//!
//! ```text
//! per (batch_index bi, row_index ri):
//!     g = grad_out[bi * rows + ri]
//!     for ni in 0..nnz:
//!         idx = indices[bi * nnz + ni]
//!         if idx >= 0 && (idx as usize) < cols:
//!             grad_weight[idx * rows + ri] += g       # GPU: atomicAdd, CPU: 累積
//! ```
//!
//! - **`grad_weight` の初期化**: 本 fn は **accumulate** semantics で既存値に
//!   add する。host が呼び出し前に `device.memset(0)` (or `vec![0.0; ...]`) で
//!   zero clear する責務
//! - layout: column-major weight (forward と同 `weight[idx * rows + ri]`)
//! - thread 配置: **flat 1D `tid = bi * rows + ri`** で batch 軸も込み (forward
//!   と同型 idiom、atomic scatter で衝突を吸収)
//!
//! ## cuda-oxide 制限
//!
//! GPU kernel は `+` / `*` / i32 比較 + `DeviceAtomicF32::fetch_add` で cuda-oxide
//! 制限非該当。`f32::clamp` / `sqrt` 等は使わない。

/// Reference CPU 実装。
///
/// In-place accumulate: `grad_weight` に既存値を add する (host が呼び出し前に
/// 0 で初期化する責務)。
///
/// 入力前提:
/// - `grad_out.len() == batch * rows`
/// - `indices.len() == batch * nnz` (`-1` padding 許容、`>= cols` も silent skip)
/// - `grad_weight.len() == rows * cols` (column-major、`grad_weight[col * rows + row]`)
///
/// 引数数 (7) は入出力 + sparse 形状を漏れなく渡すため
/// `clippy::too_many_arguments` を allow する。
#[allow(clippy::too_many_arguments)]
pub fn sparse_ft_backward_cpu(
    grad_out: &[f32],
    indices: &[i32],
    grad_weight: &mut [f32],
    batch: usize,
    rows: usize,
    cols: usize,
    nnz: usize,
) {
    for bi in 0..batch {
        for ri in 0..rows {
            let g = grad_out[bi * rows + ri];
            for ni in 0..nnz {
                let idx = indices[bi * nnz + ni];
                if idx >= 0 && (idx as usize) < cols {
                    grad_weight[(idx as usize) * rows + ri] += g;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// shape (batch=2, rows=3, cols=3, nnz=4) で期待値 [3,5,7,3,5,7,6,8,10] を
    /// 再現する基準テスト (column-major layout + `-1` padding + duplicate idx +
    /// accumulate semantics を 1 ケースで cover)。
    #[test]
    fn matches_reference_evaluate_bwd_test() {
        let grad_out = vec![0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let indices = vec![0_i32, 1, -1, -1, 2, 2, 1, 0];
        let mut grad_weight = vec![0.0_f32; 9]; // rows * cols = 3*3
        sparse_ft_backward_cpu(&grad_out, &indices, &mut grad_weight, 2, 3, 3, 4);
        assert_eq!(
            grad_weight,
            vec![3.0_f32, 5.0, 7.0, 3.0, 5.0, 7.0, 6.0, 8.0, 10.0]
        );
    }
}
