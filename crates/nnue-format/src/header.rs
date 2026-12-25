//! NNUE binary header の (de)serialise。
//!
//! output binary 先頭に置く固定長 22 bytes metadata。`halfka_psqt` の
//! save/load で weight 本体の前に書かれ、将棋エンジン側 loader が読む。
//!
//! ## binary layout (固定長 22 bytes、little-endian)
//!
//! | offset | size | field      | encoding                                 |
//! |--------|------|------------|------------------------------------------|
//! | 0      | 16   | `net_id`   | UTF-8 bytes、`\0` padding、null-terminated |
//! | 16     | 2    | `fv_scale` | `i16` LE                                 |
//! | 18     | 2    | `qa`       | `i16` LE                                 |
//! | 20     | 2    | `qb`       | `i16` LE                                 |
//!
//! `net_id` は **最長 15 bytes UTF-8 + 末尾 `\0`** (= 計 16 bytes)。`String`
//! 中の UTF-8 bytes が 15 を超える場合は `write_to` が `InvalidInput` を返す
//! (silent truncate しない、weight 損失防止のため)。
//!
//! ## 既定値
//!
//! - `net_id`: 空文字列
//! - `fv_scale = 16` — centipawn 単位への scale
//! - `qa = 64`、`qb = 64` — input / output quantisation multiplier (典型値、
//!   actual quant value は trainer 側で上書きする)

use std::io::{self, Read, Write};

/// Header の固定 byte 長 (16 + 2 + 2 + 2 = 22)。
pub const HEADER_BYTES: usize = 22;

/// `net_id` 領域の長さ (UTF-8 bytes、`\0` padding 込み)。
///
/// 実 string は最大 `NET_ID_LEN - 1 = 15` bytes、末尾 `\0` 必須。
pub const NET_ID_LEN: usize = 16;

/// `fv_scale` 既定値 (centipawn スケール、典型値)。
pub const DEFAULT_FV_SCALE: i16 = 16;

/// `qa` 既定値 (input 量子化、trainer 側で実値に上書き)。
pub const DEFAULT_QA: i16 = 64;

/// `qb` 既定値 (output 量子化、trainer 側で実値に上書き)。
pub const DEFAULT_QB: i16 = 64;

/// NNUE binary 先頭 22 bytes の固定長 header。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnueHeader {
    /// network identifier (最大 15 bytes UTF-8 + 末尾 `\0` の 16 bytes 領域に格納)。
    pub net_id: String,
    /// centipawn スケール (典型 16)。
    pub fv_scale: i16,
    /// input quantisation multiplier (trainer 側で実値に更新)。
    pub qa: i16,
    /// output quantisation multiplier (trainer 側で実値に更新)。
    pub qb: i16,
}

impl Default for NnueHeader {
    fn default() -> Self {
        Self {
            net_id: String::new(),
            fv_scale: DEFAULT_FV_SCALE,
            qa: DEFAULT_QA,
            qb: DEFAULT_QB,
        }
    }
}

impl NnueHeader {
    /// 22 bytes を `w` に書き込む。`net_id` が 15 bytes (UTF-8) を超える場合は
    /// `io::ErrorKind::InvalidInput` を返す (silent truncate しない)。
    pub fn write_to<W: Write>(&self, w: &mut W) -> io::Result<()> {
        let id_bytes = self.net_id.as_bytes();
        if id_bytes.len() >= NET_ID_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "net_id is {} bytes; must be <= {} bytes (15 UTF-8 + 1 NUL terminator)",
                    id_bytes.len(),
                    NET_ID_LEN - 1
                ),
            ));
        }

        let mut buf = [0u8; HEADER_BYTES];
        buf[..id_bytes.len()].copy_from_slice(id_bytes);
        // [id_bytes.len()..NET_ID_LEN] は zero padding (含む末尾 \0)。
        buf[NET_ID_LEN..NET_ID_LEN + 2].copy_from_slice(&self.fv_scale.to_le_bytes());
        buf[NET_ID_LEN + 2..NET_ID_LEN + 4].copy_from_slice(&self.qa.to_le_bytes());
        buf[NET_ID_LEN + 4..NET_ID_LEN + 6].copy_from_slice(&self.qb.to_le_bytes());

        w.write_all(&buf)
    }

    /// 22 bytes を `r` から読んで `NnueHeader` を返す。
    pub fn read_from<R: Read>(r: &mut R) -> io::Result<Self> {
        let mut buf = [0u8; HEADER_BYTES];
        r.read_exact(&mut buf)?;

        // net_id: \0 終端まで (含まず) を UTF-8 として decode。
        let id_end = buf[..NET_ID_LEN]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(NET_ID_LEN);
        let net_id = std::str::from_utf8(&buf[..id_end])
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_string();

        let fv_scale = i16::from_le_bytes([buf[NET_ID_LEN], buf[NET_ID_LEN + 1]]);
        let qa = i16::from_le_bytes([buf[NET_ID_LEN + 2], buf[NET_ID_LEN + 3]]);
        let qb = i16::from_le_bytes([buf[NET_ID_LEN + 4], buf[NET_ID_LEN + 5]]);

        Ok(Self {
            net_id,
            fv_scale,
            qa,
            qb,
        })
    }
}
