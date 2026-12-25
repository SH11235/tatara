//! PSQT shortcut kernel (HalfKA 入力層 per-feature × per-bucket スカラー prior) の
//! reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn psqt_diff_sparse_fwd_inplace` /
//! `#[kernel] fn psqt_diff_sparse_bwd`) は `bins/nnue_train/src/kernels/
//! layerstack.rs` に inline 定義されている。本 module の `*_cpu` は GPU と同じ
//! ロジックを host に書き写したもので、GPU↔CPU 数値同等性テストの reference に
//! 使う。
//!
//! ## アルゴリズム
//!
//! dual-perspective psqt の per-bucket スカラー prior。layout は row-major
//! `psqt_w[feat * num_buckets + bucket]` (.bin save format と同じ feature-major
//! order)。
//!
//! ```text
//! forward (in-place add):
//!   bucket = bucket_idx[b]
//!   if 0 <= bucket < num_buckets:
//!     sum_stm  = Σ_ni psqt_w[stm_indices[b, ni],  bucket] (idx>=0 かつ <ft_in)
//!     sum_nstm = Σ_ni psqt_w[nstm_indices[b, ni], bucket]
//!     net_output[b] += 0.5 * (sum_stm - sum_nstm)
//!
//! backward (accumulate semantics, host 0 初期化):
//!   for (b, ni < nnz_arr[b]):
//!     bucket = bucket_idx[b]; if invalid: skip
//!     g = 0.5 * dnet[b]
//!     psqt_w_grad[stm_indices[b, ni],  bucket] += +g
//!     psqt_w_grad[nstm_indices[b, ni], bucket] += -g
//! ```

/// forward (in-place add)。
///
/// `net_output[b]` に `0.5 * (sum_stm - sum_nstm)` を加算する。caller は `net_output`
/// を事前に `l3_out + l1_skip` 等で初期化済の前提。`bucket_idx[b] < 0` または
/// `>= num_buckets` は skip。`indices` の `-1` padding / `idx >= ft_in` も skip。
#[allow(clippy::too_many_arguments)]
pub fn psqt_diff_sparse_fwd_inplace_cpu(
    psqt_w: &[f32],
    stm_indices: &[i32],
    nstm_indices: &[i32],
    nnz_arr: &[i32],
    bucket_idx: &[i32],
    net_output: &mut [f32],
    batch: usize,
    max_active: usize,
    num_buckets: usize,
    ft_in: usize,
) {
    for b in 0..batch {
        let bucket = bucket_idx[b];
        if bucket < 0 || (bucket as usize) >= num_buckets {
            continue;
        }
        let bucket_u = bucket as usize;
        let base = b * max_active;
        let mut sum_stm = 0.0_f32;
        let mut sum_nstm = 0.0_f32;
        for ni in 0..nnz_arr[b] as usize {
            let idx_s = stm_indices[base + ni];
            if idx_s >= 0 && (idx_s as usize) < ft_in {
                sum_stm += psqt_w[(idx_s as usize) * num_buckets + bucket_u];
            }
            let idx_n = nstm_indices[base + ni];
            if idx_n >= 0 && (idx_n as usize) < ft_in {
                sum_nstm += psqt_w[(idx_n as usize) * num_buckets + bucket_u];
            }
        }
        net_output[b] += 0.5_f32 * (sum_stm - sum_nstm);
    }
}

/// backward (accumulate semantics)。
///
/// `psqt_w_grad` は呼出前に 0 初期化されている前提 (GPU は `memset_async(0)`)。stm
/// 側に `+0.5*dnet[b]`、nstm 側に `-0.5*dnet[b]` を、対応 `(feat, bucket)` cell に
/// add する。重複 index は累積 (atomic sum)。`nnz_arr[b]` は position b の実 active
/// 数で、`ni >= nnz_arr[b]` の padding slot は走査しない (GPU kernel の early-out と
/// 同契約。`nnz` は index の row stride、`0 <= nnz_arr[b] <= nnz`)。
#[allow(clippy::too_many_arguments)]
pub fn psqt_diff_sparse_bwd_cpu(
    dnet: &[f32],
    stm_indices: &[i32],
    nstm_indices: &[i32],
    nnz_arr: &[i32],
    bucket_idx: &[i32],
    psqt_w_grad: &mut [f32],
    batch: usize,
    nnz: usize,
    num_buckets: usize,
    ft_in: usize,
) {
    for b in 0..batch {
        let bucket = bucket_idx[b];
        if bucket < 0 || (bucket as usize) >= num_buckets {
            continue;
        }
        let bucket_u = bucket as usize;
        let half_g = 0.5_f32 * dnet[b];
        for ni in 0..nnz_arr[b] as usize {
            let idx_s = stm_indices[b * nnz + ni];
            if idx_s >= 0 && (idx_s as usize) < ft_in {
                psqt_w_grad[(idx_s as usize) * num_buckets + bucket_u] += half_g;
            }
            let idx_n = nstm_indices[b * nnz + ni];
            if idx_n >= 0 && (idx_n as usize) < ft_in {
                psqt_w_grad[(idx_n as usize) * num_buckets + bucket_u] -= half_g;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// forward/backward 一貫性: forward の delta を grad として backward に流すと、
    /// 既存 weight 上に矛盾なく蓄積される (sanity check)。
    #[test]
    fn fwd_bwd_consistency() {
        let psqt_w = vec![1.0_f32, -2.0, 3.0, 4.0]; // ft_in=2, num_buckets=2
        let stm = vec![0_i32];
        let nstm = vec![1_i32];
        let bucket = vec![1_i32];
        let mut out = vec![0.0_f32];
        psqt_diff_sparse_fwd_inplace_cpu(&psqt_w, &stm, &nstm, &[1], &bucket, &mut out, 1, 1, 2, 2);
        // delta = 0.5 * (psqt_w[0,1] - psqt_w[1,1]) = 0.5 * (-2 - 4) = -3
        assert_eq!(out[0], -3.0);
        // backward に dnet=delta を入れると stm 側 += 0.5*-3 = -1.5、nstm 側 += +1.5。
        let mut grad = vec![0.0_f32; 4];
        psqt_diff_sparse_bwd_cpu(
            &[-3.0_f32],
            &stm,
            &nstm,
            &[1],
            &bucket,
            &mut grad,
            1,
            1,
            2,
            2,
        );
        assert_eq!(grad[1], -1.5); // feat=0, bucket=1 → 0*2 + 1
        assert_eq!(grad[3], 1.5); // feat=1, bucket=1 → 1*2 + 1
    }
}
