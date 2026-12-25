//! `concat(l1_sqr, l1_main)` forward / gradient kernel の reference CPU 実装。
//!
//! GPU 側 (`#[kernel] fn concat_l1sqr_main_fwd` / `_grad`) は `bins/nnue_train/
//! src/kernels/` に定義 (cuda-oxide bin-entry 制約)。`l2_input` を作る
//! 前段の `l1_sqr.concat(l1_main)`。`a_dim == b_dim == l1_effective` (=
//! `l1_out - 1`)、`out_dim = l2_in`。
//!
//! ## アルゴリズム
//!
//! ```text
//! forward (per batch bi):
//!     out[bi][0 .. a_dim]            = a[bi][..]          # l1_sqr
//!     out[bi][a_dim .. a_dim+b_dim]  = b[bi][..]          # l1_main
//!
//! gradient (precondition: a_dim == b_dim == dim):
//!     da[bi][..] = dout[bi][0 .. dim]
//!     db[bi][..] = dout[bi][dim .. 2*dim]
//! ```
//!
//! - layout は **row-major** (`a` は `batch × a_dim`、`b` は `batch × b_dim`、
//!   `out` は `batch × (a_dim+b_dim)`)。前半が `a`、後半が `b`。
//! - backward kernel は `a_dim == b_dim` を前提に 1 thread = 1 (batch, dim_index)
//!   で `da[tid]` と `db[tid]` の両方を書く。reference もそれに合わせる。
//! - 値はそのままコピー (NaN/Inf も透過)。

/// `concat(a, b)` forward reference — row-major、前半 `a`・後半 `b`。
///
/// `a.len() == batch * a_dim`、`b.len() == batch * b_dim`、
/// `out.len() == batch * (a_dim + b_dim)` 前提。
pub fn concat_l1sqr_main_fwd_cpu(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    batch: usize,
    a_dim: usize,
    b_dim: usize,
) {
    let out_dim = a_dim + b_dim;
    for bi in 0..batch {
        for oi in 0..out_dim {
            out[bi * out_dim + oi] = if oi < a_dim {
                a[bi * a_dim + oi]
            } else {
                b[bi * b_dim + (oi - a_dim)]
            };
        }
    }
}

/// `concat(a, b)` gradient reference — `da = dout[..dim]`、`db = dout[dim..2*dim]`。
///
/// **Precondition: `a_dim == b_dim == dim`** (両方 `l1_effective`)。
/// `dout.len() == batch * 2 * dim`、`da.len() == db.len() == batch * dim` 前提。
pub fn concat_l1sqr_main_grad_cpu(
    dout: &[f32],
    da: &mut [f32],
    db: &mut [f32],
    batch: usize,
    dim: usize,
) {
    let out_dim = 2 * dim;
    for bi in 0..batch {
        for ii in 0..dim {
            da[bi * dim + ii] = dout[bi * out_dim + ii];
            db[bi * dim + ii] = dout[bi * out_dim + dim + ii];
        }
    }
}
