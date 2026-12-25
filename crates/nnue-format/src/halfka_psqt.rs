//! HalfKA_hm + PSQT NNUE binary の `save_quantised` / `load`。
//!
//! `NnueHeader` (22 bytes) に続いて、FT (sparse `73_305 → 1536`) + L1 (出力
//! 直前 linear) + PSQT (feature ごとの cp) を量子化 (i8 / i16 / i32 LE) して
//! 書き出す minimal layout。本 module は single-bucket PSQT を扱う最小形で、
//! 9-bucket LayerStack 形式は `layerstack_weights` を参照。
//!
//! ## binary layout (header 22 bytes 後)
//!
//! | order | field         | type     | count                       | LE bytes |
//! |-------|---------------|----------|------------------------------|----------|
//! | 1     | `ft_weights`  | `i16`    | `NUM_FEATURES * FT_OUT_DIM` | 2 each   |
//! | 2     | `ft_bias`     | `i16`    | `FT_OUT_DIM`                | 2 each   |
//! | 3     | `l1_weights`  | `i8`     | `FT_OUT_DIM*2 * L1_OUT_DIM` | 1 each   |
//! | 4     | `l1_bias`     | `i32`    | `L1_OUT_DIM`                | 4 each   |
//! | 5     | `psqt`        | `i32`    | `NUM_FEATURES` (single bucket) | 4 each |
//!
//! 量子化は header の `qa` / `qb` を multiplier として使う:
//! - `ft_weights` / `ft_bias`: i16 量子化、multiplier = `qa`
//! - `l1_weights`: i8 量子化、multiplier = `qb`
//! - `l1_bias`: i32 量子化、multiplier = `qa * qb`
//! - `psqt`: i32 量子化、multiplier = `qa * qb`

use std::io::{self, Read, Write};

use crate::header::NnueHeader;

/// FT (sparse) の出力次元 (NNUE 1536-16-32 の FT 部分)。
pub const FT_OUT_DIM: usize = 1536;

/// L1 (出力直前 linear) の出力次元 (single-bucket minimum: 1)。
pub const L1_OUT_DIM: usize = 1;

/// HalfKA_hm 入力次元 (`shogi_features::halfka_hm::HALFKA_HM_DIMENSIONS` と
/// 同値、本 crate を CPU-only minimal dependency に保つため独立に宣言)。
pub const NUM_FEATURES: usize = 73_305;

// =============================================================================
// QuantTarget
// =============================================================================

/// 量子化目標型 (i8/i16/i32 + multiplier)。
///
/// `quantise(round, &[f32])` で f32 → 量子化後の byte 列を返す。
#[derive(Clone, Copy, Debug)]
pub enum QuantTarget {
    /// `i16` 量子化、multiplier は通常 `qa`。
    I16(i16),
    /// `i8` 量子化、multiplier は通常 `qb`。
    I8(i16),
    /// `i32` 量子化、multiplier は通常 `qa * qb` (bias) or `qa` (psqt)。
    I32(i32),
}

impl QuantTarget {
    /// `buf` を量子化して LE bytes として書き出す。`round` true なら nearest 丸め、
    /// false なら truncate。量子化結果が target 型範囲を超えた場合は
    /// `InvalidData` を返す (silent overflow 防止)。
    pub fn quantise(self, round: bool, buf: &[f32]) -> io::Result<Vec<u8>> {
        let mut out = Vec::with_capacity(buf.len() * self.elem_bytes());

        for &float in buf {
            let elem_err = || {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed quantisation from f32 to {self:?} for {float}"),
                )
            };

            match self {
                Self::I16(q) => {
                    let qf = round_or_trunc(f64::from(q) * f64::from(float), round);
                    let x = qf as i16;
                    if qf != f64::from(x) {
                        return Err(elem_err());
                    }
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Self::I8(q) => {
                    let qf = round_or_trunc(f64::from(q) * f64::from(float), round);
                    let x = qf as i8;
                    if qf != f64::from(x) {
                        return Err(elem_err());
                    }
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Self::I32(q) => {
                    let qf = round_or_trunc(f64::from(q) * f64::from(float), round);
                    let x = qf as i32;
                    if qf != f64::from(x) {
                        return Err(elem_err());
                    }
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }

        Ok(out)
    }

    /// `bytes` を量子化前の f32 列にデコード。LE 読み出し → 多項倍除算。
    pub fn dequantise(self, bytes: &[u8]) -> io::Result<Vec<f32>> {
        let elem = self.elem_bytes();
        if !bytes.len().is_multiple_of(elem) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "dequantise: bytes len {} not multiple of {}",
                    bytes.len(),
                    elem
                ),
            ));
        }

        let n = bytes.len() / elem;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let off = i * elem;
            match self {
                Self::I16(q) => {
                    let x = i16::from_le_bytes([bytes[off], bytes[off + 1]]);
                    out.push(f32::from(x) / f32::from(q));
                }
                Self::I8(q) => {
                    let x = i8::from_le_bytes([bytes[off]]);
                    out.push(f32::from(x) / f32::from(q));
                }
                Self::I32(q) => {
                    let x = i32::from_le_bytes([
                        bytes[off],
                        bytes[off + 1],
                        bytes[off + 2],
                        bytes[off + 3],
                    ]);
                    out.push(x as f32 / q as f32);
                }
            }
        }

        Ok(out)
    }

    /// 1 要素あたりの byte 数 (i8=1, i16=2, i32=4)。
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::I8(_) => 1,
            Self::I16(_) => 2,
            Self::I32(_) => 4,
        }
    }
}

#[inline]
fn round_or_trunc(x: f64, round: bool) -> f64 {
    if round { x.round() } else { x.trunc() }
}

// =============================================================================
// HalfKAPsqtNet — minimum scope (FT + L1 + PSQT)
// =============================================================================

/// HalfKA_hm + PSQT NNUE 構造体 (single-bucket minimum scope)。
///
/// dimensional info は runtime field として `ft_out_dim` / `l1_out_dim` /
/// `num_features` で保持し、Vec の長さがこれと整合することを `validate()` で
/// 確認する。
#[derive(Clone, Debug, PartialEq)]
pub struct HalfKAPsqtNet {
    /// 入力特徴次元 (typical `NUM_FEATURES = 73_305`)。
    pub num_features: usize,
    /// FT 出力次元 (typical `FT_OUT_DIM = 1536`)。
    pub ft_out_dim: usize,
    /// L1 出力次元 (single-bucket minimum: `L1_OUT_DIM = 1`)。
    pub l1_out_dim: usize,
    /// FT weights、shape `[num_features, ft_out_dim]` を row-major で flatten。
    pub ft_weights: Vec<f32>,
    /// FT bias、長さ `ft_out_dim`。
    pub ft_bias: Vec<f32>,
    /// L1 weights、shape `[ft_out_dim * 2, l1_out_dim]` を row-major flatten
    /// (stm/nstm concat 後の linear)。
    pub l1_weights: Vec<f32>,
    /// L1 bias、長さ `l1_out_dim`。
    pub l1_bias: Vec<f32>,
    /// PSQT、長さ `num_features` (feature ごとの cp 値)。
    pub psqt: Vec<f32>,
}

impl HalfKAPsqtNet {
    /// 与えた dimension で全 weight/bias = 0 の Net を構築 (test / init 用)。
    pub fn zeros(num_features: usize, ft_out_dim: usize, l1_out_dim: usize) -> Self {
        Self {
            num_features,
            ft_out_dim,
            l1_out_dim,
            ft_weights: vec![0.0; num_features * ft_out_dim],
            ft_bias: vec![0.0; ft_out_dim],
            l1_weights: vec![0.0; ft_out_dim * 2 * l1_out_dim],
            l1_bias: vec![0.0; l1_out_dim],
            psqt: vec![0.0; num_features],
        }
    }

    /// 全 Vec の長さが宣言 dim と整合するか検証。
    pub fn validate(&self) -> io::Result<()> {
        let expected = [
            (
                "ft_weights",
                self.ft_weights.len(),
                self.num_features * self.ft_out_dim,
            ),
            ("ft_bias", self.ft_bias.len(), self.ft_out_dim),
            (
                "l1_weights",
                self.l1_weights.len(),
                self.ft_out_dim * 2 * self.l1_out_dim,
            ),
            ("l1_bias", self.l1_bias.len(), self.l1_out_dim),
            ("psqt", self.psqt.len(), self.num_features),
        ];
        for (name, got, want) in expected {
            if got != want {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: expected {want} elements, got {got}"),
                ));
            }
        }
        Ok(())
    }

    /// `NnueHeader` (22 bytes) + 量子化 weight を `w` に書き込む。
    ///
    /// 量子化 multiplier は `header.qa` / `header.qb` を使う。`round` true で
    /// nearest 丸め。
    pub fn save_quantised<W: Write>(
        &self,
        w: &mut W,
        header: &NnueHeader,
        round: bool,
    ) -> io::Result<()> {
        self.validate()?;
        header.write_to(w)?;

        let qa = header.qa;
        let qb = header.qb;
        let qa_qb = i32::from(qa) * i32::from(qb);

        let bytes = QuantTarget::I16(qa).quantise(round, &self.ft_weights)?;
        w.write_all(&bytes)?;
        let bytes = QuantTarget::I16(qa).quantise(round, &self.ft_bias)?;
        w.write_all(&bytes)?;
        let bytes = QuantTarget::I8(qb).quantise(round, &self.l1_weights)?;
        w.write_all(&bytes)?;
        let bytes = QuantTarget::I32(qa_qb).quantise(round, &self.l1_bias)?;
        w.write_all(&bytes)?;
        let bytes = QuantTarget::I32(qa_qb).quantise(round, &self.psqt)?;
        w.write_all(&bytes)?;

        Ok(())
    }

    /// header → quantised weight の順で `r` から読み、dequantise して
    /// `HalfKAPsqtNet` を再構築。`num_features` / `ft_out_dim` / `l1_out_dim` は
    /// 呼び出し側が指定 (header に含まれないため)。
    pub fn load<R: Read>(
        r: &mut R,
        num_features: usize,
        ft_out_dim: usize,
        l1_out_dim: usize,
    ) -> io::Result<(NnueHeader, Self)> {
        let header = NnueHeader::read_from(r)?;
        let qa = header.qa;
        let qb = header.qb;
        let qa_qb = i32::from(qa) * i32::from(qb);

        let ft_weights = read_dequant_block(r, num_features * ft_out_dim, QuantTarget::I16(qa))?;
        let ft_bias = read_dequant_block(r, ft_out_dim, QuantTarget::I16(qa))?;
        let l1_weights = read_dequant_block(r, ft_out_dim * 2 * l1_out_dim, QuantTarget::I8(qb))?;
        let l1_bias = read_dequant_block(r, l1_out_dim, QuantTarget::I32(qa_qb))?;
        // PSQT multiplier `qa * qb` (save_quantised 側と対称)。
        let psqt = read_dequant_block(r, num_features, QuantTarget::I32(qa_qb))?;

        Ok((
            header,
            Self {
                num_features,
                ft_out_dim,
                l1_out_dim,
                ft_weights,
                ft_bias,
                l1_weights,
                l1_bias,
                psqt,
            },
        ))
    }
}

fn read_dequant_block<R: Read>(
    r: &mut R,
    n_elements: usize,
    target: QuantTarget,
) -> io::Result<Vec<f32>> {
    let n_bytes = n_elements * target.elem_bytes();
    let mut bytes = vec![0u8; n_bytes];
    r.read_exact(&mut bytes)?;
    target.dequantise(&bytes)
}
