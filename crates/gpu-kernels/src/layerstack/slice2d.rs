//! 2D row-slice extract / scatter kernel の reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn slice_extract_2d` / `slice_scatter_2d`) は
//! `bins/nnue_train/src/kernels/` に定義 (cuda-oxide bin-entry 制約)。
//! `l1_total (B×16)` から `l1_main (B×15)` (offset 0) と `l1_skip (B×1)`
//! (offset 15) を切り出す forward と、その backward で `dl1_main` /
//! `dl1_skip` を `dl1_total (B×16)` に書き戻すのに使う。
//!
//! ## アルゴリズム
//!
//! ```text
//! extract (per batch bi, out col oi in 0..out_dim):
//!     dst[bi * out_dim + oi] = src[bi * src_stride + src_offset + oi]
//!
//! scatter (per batch bi, in col ii in 0..in_dim):
//!     dst[bi * dst_stride + dst_offset + ii] = src[bi * in_dim + ii]
//! ```
//!
//! - `src`/`dst` の "stride" は **その方向の 1 行の幅** (`l1_total` は 16)。
//!   slice する側 (`dst` of extract / `src` of scatter) は packed (= `out_dim` /
//!   `in_dim` 幅) を仮定する。
//! - scatter は `dst` を呼出側が事前に 0 (or 適切値) で初期化する責務 (kernel と
//!   同じ accumulate ではなく overwrite だが、書かれない範囲は呼出側責任)。
//!   reference は `dst` を渡された状態のまま、書く範囲だけ上書きする。
//! - 値はそのままコピー (NaN/Inf 透過)。

/// 2D row slice extract reference — `dst[bi][oi] = src[bi*src_stride + src_offset + oi]`。
///
/// `dst.len() == batch * out_dim`、`src.len() >= batch * src_stride` かつ
/// `src_offset + out_dim <= src_stride` 前提。
pub fn slice_extract_2d_cpu(
    src: &[f32],
    dst: &mut [f32],
    batch: usize,
    src_stride: usize,
    src_offset: usize,
    out_dim: usize,
) {
    for bi in 0..batch {
        for oi in 0..out_dim {
            dst[bi * out_dim + oi] = src[bi * src_stride + src_offset + oi];
        }
    }
}

/// 2D row slice scatter reference — `dst[bi*dst_stride + dst_offset + ii] = src[bi][ii]`。
///
/// `src.len() == batch * in_dim`、`dst.len() >= batch * dst_stride` かつ
/// `dst_offset + in_dim <= dst_stride` 前提。`dst` の書かれない範囲は呼出側責任
/// (kernel の host 契約「dst を事前 0 初期化」と同じ)。
pub fn slice_scatter_2d_cpu(
    src: &[f32],
    dst: &mut [f32],
    batch: usize,
    in_dim: usize,
    dst_stride: usize,
    dst_offset: usize,
) {
    for bi in 0..batch {
        for ii in 0..in_dim {
            dst[bi * dst_stride + dst_offset + ii] = src[bi * in_dim + ii];
        }
    }
}
