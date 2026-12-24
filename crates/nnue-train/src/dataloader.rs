//! PSV / HCPE file → feature-set sparse batch dataloader (+ prefetch wrapper)。
//!
//! trainer の data 供給路。教師 record (`PackedSfenValue` または
//! `HuffmanCodedPosAndEval`) を [`FeatureSetSpec`] の indexer で
//! sparse index 化し、`Batch` (`stm_indices` / `nstm_indices` / `nnz` / `score` /
//! `wdl` / `per_pos_norm`) にまとめる。superbatch loop driver が GPU buffer 転送前に
//! 本 dataloader から `Batch` を pull する。どの feature set を使うかは生成時に
//! 渡す `FeatureSetSpec` で決まる (runtime 選択)。
//!
//! ## 設計のポイント
//!
//! - **WDL blend は GPU 側 (`loss_wdl` / `loss_wrm` kernel) で fuse する**ため、
//!   本 dataloader は `score` (raw cp) と `wdl` (game result `{-1 = score only, 0, 0.5, 1}`) を
//!   別 buffer に保持する (data-layer での blend pre-compute は行わない)
//! - sparse index は feature set の最大 active 数 (`FeatureSetSpec::max_active`)
//!   で固定容量を持つ。有効 slot は position ごとの `nnz` で決まり、下流 kernel は
//!   `nnz` までしか走査しない。実長超の slot の内容は未規定 (`Batch` reuse で前 batch
//!   の残骸が残りうる) — `-1` / 範囲外 index の防御 skip は残すが、正しさは `nnz`
//!   打ち切りが担保する
//! - 並列 prefetch は `std::thread::spawn` + `std::sync::mpsc::sync_channel` の
//!   minimal wrapper として [`PrefetchedLoader`] (single-thread worker) と
//!   [`BucketedPrefetchedLoader`] (multi-worker + ring-buffer pool + bucket
//!   同時計算) を提供する

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use crate::packed_indices::{IndexAllocator, PackedIndices, PageableIndices, active_rows};
use shogi_features::progress_kpabs::ShogiProgressKPAbs;
use shogi_features::{FeatureSetSpec, kingrank9_bucket_board};
use shogi_format::{HCPE_RECORD_BYTES, HuffmanCodedPosAndEval, PackedSfenValue, ShogiBoard};

/// PSV record size in bytes (`shogi_format::PackedSfenValue` is a fixed
/// 40-byte struct). Used everywhere we compute byte offsets, validate range
/// alignment, or convert between record counts and file sizes.
pub const PSV_RECORD_BYTES: u64 = 40;

/// 拡張子が `.hcpe` (大文字小文字不問) の教師ファイルか判定する。PSV と HCPE は
/// 形式を区別する header を持たず、40 と 38 の公倍数のサイズでは長さからも判別できない
/// ため、形式の判定は拡張子だけで行う。CLI 層と loader 層で判定を一致させるための共有述語。
pub fn is_hcpe_path(path: &Path) -> bool {
    path.extension().is_some_and(|ext| {
        ext.to_str()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("hcpe"))
    })
}

/// 教師ファイルの record 形式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TeacherFormat {
    /// `PackedSfenValue` (40 bytes)。
    Psv,
    /// `HuffmanCodedPosAndEval` (38 bytes)。
    Hcpe,
}

impl TeacherFormat {
    /// 拡張子から形式を決める ([`is_hcpe_path`] が真なら HCPE、それ以外は PSV)。
    /// symlink は渡された名前と実体の名前の両方で判定し、食い違えば誤読を避けるため
    /// error にする。実体を解決できない (file が無い等) ときは渡された名前で判定し、
    /// file の不在は open 時の error に任せる。
    pub fn for_path(path: &Path) -> io::Result<Self> {
        let named = is_hcpe_path(path);
        let compressed = crate::zstd_psv::is_zstd_path(path);
        if compressed
            && path
                .file_stem()
                .is_some_and(|stem| is_hcpe_path(Path::new(stem)))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "compressed HCPE is not supported (only *.psv.zst): {}",
                    path.display()
                ),
            ));
        }
        if let Ok(target) = path.canonicalize()
            && (is_hcpe_path(&target) != named
                || crate::zstd_psv::is_zstd_path(&target) != compressed)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "teacher file {} resolves to {}; the two names imply different formats \
                     (PSV, compressed PSV or HCPE), so the format is ambiguous",
                    path.display(),
                    target.display()
                ),
            ));
        }
        Ok(if named { Self::Hcpe } else { Self::Psv })
    }

    pub const fn record_bytes(self) -> u64 {
        match self {
            Self::Psv => PSV_RECORD_BYTES,
            Self::Hcpe => HCPE_RECORD_BYTES as u64,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Psv => "PSV",
            Self::Hcpe => "HCPE",
        }
    }
}

/// An independently wrapping teacher and its expected fraction of training positions.
#[derive(Clone, Debug)]
pub struct MixSource {
    pub path: PathBuf,
    pub rate: f64,
    pub score_drop_abs: Option<i32>,
    pub score_clamp_abs: Option<i16>,
    pub keep_rate: Option<f64>,
    pub dual_label_psv: Option<DualLabelMode>,
    pub score_override: Option<PathBuf>,
}

impl MixSource {
    pub fn new(path: PathBuf, rate: f64) -> Self {
        Self {
            path,
            rate,
            score_drop_abs: None,
            score_clamp_abs: None,
            keep_rate: None,
            dual_label_psv: None,
            score_override: None,
        }
    }

    fn score_source(&self) -> Option<ScoreSource<&Path>> {
        if let Some(scores) = self.score_override.as_deref() {
            Some(ScoreSource::Sidecar { scores, mask: None })
        } else {
            self.dual_label_psv.map(ScoreSource::DualLabel)
        }
    }
}

pub fn validate_mix_sources(sources: &[MixSource]) -> io::Result<()> {
    let mut total = 0.0;
    for source in sources {
        if source.dual_label_psv.is_some() && source.score_override.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "mixed teacher {} cannot combine dual labels and a score override",
                    source.path.display()
                ),
            ));
        }
        LabelOptions::from(source.score_source())
            .validate_format(TeacherFormat::for_path(&source.path)?, &source.path)?;
        if !source.rate.is_finite() || source.rate <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--mix-rate must be finite and greater than zero",
            ));
        }
        if source
            .keep_rate
            .is_some_and(|rate| !crate::sampling::valid_rate(rate))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--mix-keep-rate must be finite and in [0, 1]",
            ));
        }
        total += source.rate;
    }
    if total >= 1.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the sum of --mix-rate values must be less than one",
        ));
    }
    Ok(())
}

pub(crate) fn validate_score_limits(
    score_drop_abs: Option<i32>,
    score_clamp_abs: Option<i16>,
) -> io::Result<()> {
    if let Some(t) = score_drop_abs
        && t < 1
    {
        return Err(io::Error::other(format!(
            "score_drop_abs must be >= 1 (got {t}); a non-positive threshold would drop every position"
        )));
    }
    if let Some(c) = score_clamp_abs
        && c < 1
    {
        return Err(io::Error::other(format!(
            "score_clamp_abs must be >= 1 (got {c}); a non-positive bound would saturate \
             every score to it"
        )));
    }
    if let (Some(t), Some(c)) = (score_drop_abs, score_clamp_abs)
        && i64::from(c) >= i64::from(t)
    {
        return Err(io::Error::other(format!(
            "score_clamp_abs ({c}) must be < score_drop_abs ({t}); every position surviving \
             the drop filter already has |score| < {t}, so the clamp would never fire"
        )));
    }
    Ok(())
}

/// 学習 stream を流れる 1 局面分の教師 record。どちらの形式も手番側視点の score を
/// bytes 32-33 に持つため、score の上書き・drop・clamp は形式によらず同じ意味になる。
#[derive(Clone, Copy)]
pub(crate) enum TeacherRecord {
    Psv(PackedSfenValue),
    Hcpe(HuffmanCodedPosAndEval),
}

impl TeacherRecord {
    fn sampling_probability(&self, sampling: &crate::sampling::Sampling) -> f64 {
        sampling.keep_rate
            * match self {
                Self::Psv(psv) => sampling.ply_rate(psv.game_ply()),
                Self::Hcpe(_) => 1.0,
            }
    }

    pub(crate) fn score(&self) -> i16 {
        match self {
            Self::Psv(psv) => psv.score(),
            Self::Hcpe(hcpe) => hcpe.score(),
        }
    }

    pub(crate) fn set_score(&mut self, score: i16) {
        match self {
            Self::Psv(psv) => psv.set_score(score),
            Self::Hcpe(hcpe) => hcpe.set_score(score),
        }
    }

    /// HCPE は Huffman 符号と駒数の検査に失敗すると `InvalidData` を返す。
    pub(crate) fn decode(&self) -> io::Result<ShogiBoard> {
        match self {
            Self::Psv(psv) => Ok(psv.decode()),
            Self::Hcpe(hcpe) => hcpe.decode(),
        }
    }
}

/// 40-byte PSV record 内の二つの score label から学習用 score を選ぶ方式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualLabelMode {
    /// 全 record で offset 34..36 の DL score を使う。
    All,
    /// padding bit 0 が立つ record では offset 32..34 の base score を温存する。
    Gated,
}

/// PSV の base score を差し替える入力源。
///
/// sidecar の score と任意 mask は一つの variant に束ね、dual-label PSV とは
/// variant を分けることで、同時指定や mask 単独の状態を表現できないようにする。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreSource<P> {
    Sidecar { scores: P, mask: Option<P> },
    DualLabel(DualLabelMode),
}

impl<P: AsRef<Path>> ScoreSource<P> {
    pub fn as_deref(&self) -> ScoreSource<&Path> {
        match self {
            Self::Sidecar { scores, mask } => ScoreSource::Sidecar {
                scores: scores.as_ref(),
                mask: mask.as_ref().map(AsRef::as_ref),
            },
            Self::DualLabel(mode) => ScoreSource::DualLabel(*mode),
        }
    }
}

impl ScoreSource<&Path> {
    pub fn to_path_buf(self) -> ScoreSource<PathBuf> {
        match self {
            Self::Sidecar { scores, mask } => ScoreSource::Sidecar {
                scores: scores.to_path_buf(),
                mask: mask.map(Path::to_path_buf),
            },
            Self::DualLabel(mode) => ScoreSource::DualLabel(mode),
        }
    }
}

/// Label interpretation shared by training and held-out readers.
#[derive(Clone, Copy, Debug, Default)]
pub struct LabelOptions<'a> {
    pub score_source: Option<ScoreSource<&'a Path>>,
    pub tree_sample_eval_only: bool,
}

impl<'a> From<Option<ScoreSource<&'a Path>>> for LabelOptions<'a> {
    fn from(score_source: Option<ScoreSource<&'a Path>>) -> Self {
        Self {
            score_source,
            tree_sample_eval_only: false,
        }
    }
}

pub const EVAL_ONLY_GAME_RESULT: i8 = i8::MIN;
pub use gpu_kernels::pointwise::EVAL_ONLY_WDL;
const TREE_SAMPLE_PADDING_BIT: u8 = 2;

impl LabelOptions<'_> {
    pub(crate) fn validate_format(self, format: TeacherFormat, path: &Path) -> io::Result<()> {
        if format == TeacherFormat::Hcpe {
            if self.tree_sample_eval_only {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "--tree-sample-eval-only requires PSV input; HCPE has no padding mark: {}",
                        path.display()
                    ),
                ));
            }
            if matches!(self.score_source, Some(ScoreSource::DualLabel(_))) {
                return Err(dual_label_requires_psv(path));
            }
        }
        Ok(())
    }

    pub(crate) fn apply_tree_sample(
        self,
        psv: &mut PackedSfenValue,
        record_index: u64,
        path: &Path,
        heldout: bool,
    ) -> io::Result<bool> {
        if !self.tree_sample_eval_only {
            return Ok(false);
        }
        let padding = psv.as_bytes_mut()[39];
        if padding & !3 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "PSV record {record_index} in {} has non-zero reserved padding bits: 0x{padding:02x}",
                    path.display()
                ),
            ));
        }
        let marked = padding & TREE_SAMPLE_PADDING_BIT != 0;
        if marked {
            if heldout {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "held-out PSV record {record_index} in {} is marked as a tree sample and has no WDL label",
                        path.display()
                    ),
                ));
            }
            psv.as_bytes_mut()[38] = EVAL_ONLY_GAME_RESULT as u8;
        }
        Ok(marked)
    }
}

impl DualLabelMode {
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Gated => "gated",
        }
    }

    /// dual-label PSV の予約 bit を検査し、選択した score を record に反映する。
    pub fn apply(
        self,
        psv: &mut PackedSfenValue,
        record_index: u64,
        path: &Path,
    ) -> io::Result<()> {
        self.apply_with_tree_samples(psv, record_index, path, false)
    }

    fn apply_with_tree_samples(
        self,
        psv: &mut PackedSfenValue,
        record_index: u64,
        path: &Path,
        tree_sample_eval_only: bool,
    ) -> io::Result<()> {
        let (dl_score, gate) = {
            let bytes = psv.as_bytes_mut();
            (i16::from_le_bytes([bytes[34], bytes[35]]), bytes[39])
        };
        if gate & !(if tree_sample_eval_only { 3 } else { 1 }) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "dual-label PSV record {record_index} in {} has non-zero reserved padding bits: 0x{gate:02x}",
                    path.display()
                ),
            ));
        }
        if self == Self::All || gate & 1 == 0 {
            psv.set_score(dl_score);
        }
        Ok(())
    }
}

#[derive(Debug)]
struct BitmapReader {
    path: PathBuf,
    kind: &'static str,
    bytes: BufReader<File>,
    byte_index: u64,
    byte: u8,
}

impl BitmapReader {
    fn new(
        path: &Path,
        kind: &'static str,
        data: &Path,
        records: u64,
        start_record: u64,
    ) -> io::Result<Self> {
        let mut file = File::open(path).map_err(|err| {
            io::Error::new(
                err.kind(),
                format!("failed opening {kind} {}: {err}", path.display()),
            )
        })?;
        let expected = records.div_ceil(8);
        let actual = file.metadata()?.len();
        if actual != expected {
            return Err(io::Error::other(format!(
                "{kind} {} has size {actual} bytes, expected {expected} bytes for {records} records of {}",
                path.display(),
                data.display()
            )));
        }
        if !records.is_multiple_of(8) {
            file.seek(SeekFrom::Start(expected - 1))?;
            let mut final_byte = [0];
            file.read_exact(&mut final_byte)?;
            if final_byte[0] >> (records % 8) != 0 {
                return Err(io::Error::other(format!(
                    "{kind} {} has non-zero unused bits in its final byte",
                    path.display()
                )));
            }
        }
        file.seek(SeekFrom::Start(start_record / 8))?;
        Ok(Self {
            path: path.to_path_buf(),
            kind,
            bytes: BufReader::with_capacity(MIB_BYTES, file),
            byte_index: u64::MAX,
            byte: 0,
        })
    }

    fn seek_to(&mut self, record_index: u64) -> io::Result<()> {
        self.bytes.seek(SeekFrom::Start(record_index / 8))?;
        self.byte_index = u64::MAX;
        Ok(())
    }

    // Call for each consecutive physical record after opening or seeking.
    fn bit(&mut self, record_index: u64) -> io::Result<bool> {
        let byte_index = record_index / 8;
        if self.byte_index != byte_index {
            self.bytes
                .read_exact(std::slice::from_mut(&mut self.byte))
                .map_err(|err| {
                    io::Error::new(
                        err.kind(),
                        format!(
                            "failed reading {} {}: {err}",
                            self.kind,
                            self.path.display()
                        ),
                    )
                })?;
            self.byte_index = byte_index;
        }
        Ok(self.byte & (1 << (record_index % 8)) != 0)
    }
}

/// Streaming reader for a score sidecar aligned to PSV or HCPE records.
/// A set bit in the optional LSB-first bitmap preserves the teacher score.
#[derive(Debug)]
pub(crate) struct ScoreOverrideReader {
    score_path: PathBuf,
    scores: BufReader<File>,
    mask: Option<BitmapReader>,
    record_index: u64,
}

impl ScoreOverrideReader {
    pub(crate) fn new(
        data_paths: &[impl AsRef<Path>],
        score_path: &Path,
        mask_path: Option<&Path>,
        start_offset: u64,
    ) -> io::Result<Self> {
        let data_path = &teacher_data_label(data_paths);
        let format = teacher_format(data_paths)?;
        let record_bytes = format.record_bytes();
        let data_size = teacher_data_bytes(data_paths)?;
        if !data_size.is_multiple_of(record_bytes) {
            return Err(io::Error::other(format!(
                "data file {} size {data_size} is not a multiple of {} record size ({record_bytes} bytes)",
                data_path.display(),
                format.name(),
            )));
        }
        if !start_offset.is_multiple_of(record_bytes) || start_offset > data_size {
            return Err(io::Error::other(format!(
                "score override start offset {start_offset} is not an aligned offset in data file {}",
                data_path.display()
            )));
        }
        let records = data_size / record_bytes;
        let expected_score_size = records
            .checked_mul(2)
            .ok_or_else(|| io::Error::other("score override size calculation overflowed u64"))?;
        let actual_score_size = std::fs::metadata(score_path)?.len();
        if actual_score_size != expected_score_size {
            return Err(io::Error::other(format!(
                "score override file {} size {actual_score_size} does not match data file {}: expected {expected_score_size} bytes for {records} records",
                score_path.display(),
                data_path.display()
            )));
        }
        let mut reader = Self {
            score_path: score_path.to_path_buf(),
            scores: BufReader::with_capacity(MIB_BYTES, File::open(score_path)?),
            mask: mask_path
                .map(|path| {
                    BitmapReader::new(
                        path,
                        "score override mask",
                        data_path,
                        records,
                        start_offset / record_bytes,
                    )
                })
                .transpose()?,
            record_index: start_offset / record_bytes,
        };
        reader
            .scores
            .seek(SeekFrom::Start(reader.record_index * 2))?;
        Ok(reader)
    }

    pub(crate) fn seek_to(&mut self, record_index: u64) -> io::Result<()> {
        self.scores.seek(SeekFrom::Start(record_index * 2))?;
        if let Some(mask) = &mut self.mask {
            mask.seek_to(record_index)?;
        }
        self.record_index = record_index;
        Ok(())
    }

    pub(crate) fn apply(&mut self, record: &mut TeacherRecord) -> io::Result<()> {
        if let Some(score) = self.next_score()? {
            record.set_score(score);
        }
        Ok(())
    }

    /// 次の record の置き換え score を読む。mask bit が立っていれば `None`
    /// (元の score を温存)。
    fn next_score(&mut self) -> io::Result<Option<i16>> {
        let mut score = [0_u8; 2];
        self.scores.read_exact(&mut score).map_err(|err| {
            io::Error::new(
                err.kind(),
                format!(
                    "failed reading score override {}: {err}",
                    self.score_path.display()
                ),
            )
        })?;
        let preserve = match &mut self.mask {
            Some(mask) => mask.bit(self.record_index)?,
            None => false,
        };
        self.record_index += 1;
        Ok((!preserve).then(|| i16::from_le_bytes(score)))
    }
}

/// Sequential reader for 38-byte Apery / dlshogi HCPE records.
///
/// 読み出し範囲は file 全体 ([`HcpeFileLoader::new`]) または byte range
/// ([`HcpeFileLoader::new_range`]) で指定する。range の両端は 38 bytes の倍数で
/// なければならない。
pub struct HcpeFileLoader {
    reader: BufReader<io::Take<File>>,
    remaining_records: u64,
}

impl HcpeFileLoader {
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        let record_bytes = HCPE_RECORD_BYTES as u64;
        if !file_size.is_multiple_of(record_bytes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "HCPE file size {file_size} is not a multiple of {HCPE_RECORD_BYTES} bytes for {}",
                    path.display()
                ),
            ));
        }
        Self::open_range(path, file, file_size, 0, file_size)
    }

    /// `path` の HCPE file を `[start, end)` の byte range で open する。両端は
    /// 38 bytes の倍数、`start <= end <= file_size` でなければならない。
    pub fn new_range<P: AsRef<Path>>(path: P, start: u64, end: u64) -> io::Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let file_size = file.metadata()?.len();
        Self::open_range(path, file, file_size, start, end)
    }

    fn open_range(
        path: &Path,
        mut file: File,
        file_size: u64,
        start: u64,
        end: u64,
    ) -> io::Result<Self> {
        let record_bytes = HCPE_RECORD_BYTES as u64;
        if start > end || end > file_size {
            return Err(io::Error::other(format!(
                "HCPE range [{start}, {end}) is outside file size {file_size} for {}",
                path.display()
            )));
        }
        if !start.is_multiple_of(record_bytes) || !end.is_multiple_of(record_bytes) {
            return Err(io::Error::other(format!(
                "HCPE range [{start}, {end}) is not aligned to HCPE record size ({HCPE_RECORD_BYTES} bytes) for {}",
                path.display()
            )));
        }
        if start > 0 {
            file.seek(SeekFrom::Start(start))?;
        }
        Ok(Self {
            reader: BufReader::with_capacity(1024 * 1024, file.take(end - start)),
            remaining_records: (end - start) / record_bytes,
        })
    }

    /// 1 record を復号せずに読む。range 末尾で `Ok(None)`。
    pub fn next_record(&mut self) -> io::Result<Option<HuffmanCodedPosAndEval>> {
        if self.remaining_records == 0 {
            return Ok(None);
        }
        let mut record = HuffmanCodedPosAndEval::default();
        self.reader.read_exact(record.as_bytes_mut())?;
        self.remaining_records -= 1;
        Ok(Some(record))
    }

    pub fn next_board(&mut self) -> io::Result<Option<ShogiBoard>> {
        self.next_record()?
            .map(|record| record.decode())
            .transpose()
    }
}

/// 拡張子で選んだ形式 ([`TeacherFormat`]) の教師 file を byte range で逐次読む。
pub(crate) struct TeacherFileLoader {
    current: TeacherFileRange,
    checked_records: CheckedRecords,
    pending_checks: std::collections::VecDeque<(usize, mpsc::Receiver<CheckedRecords>)>,
    check_read_error: Option<io::Error>,
    rest: std::vec::IntoIter<(PathBuf, u64, u64)>,
    #[cfg(test)]
    after_physical_record: Option<Box<dyn FnMut() + Send>>,
}

enum TeacherFileRange {
    Psv(PsvFileLoader),
    Hcpe(HcpeFileLoader),
}

impl TeacherFileRange {
    fn open((path, start, end): (PathBuf, u64, u64)) -> io::Result<Self> {
        Ok(match TeacherFormat::for_path(&path)? {
            TeacherFormat::Psv => Self::Psv(PsvFileLoader::new_range(&path, start, end)?),
            TeacherFormat::Hcpe => Self::Hcpe(HcpeFileLoader::new_range(&path, start, end)?),
        })
    }
}

impl TeacherFileLoader {
    pub(crate) fn new_range(paths: &[impl AsRef<Path>], start: u64, end: u64) -> io::Result<Self> {
        let ranges = if let [path] = paths {
            vec![(path.as_ref().to_path_buf(), start, end)]
        } else {
            let sizes = teacher_file_sizes(paths)?;
            let total: u64 = sizes.iter().sum();
            if start > end || end > total {
                return Err(io::Error::other(format!(
                    "teacher range [{start}, {end}) is outside the {total} bytes of {}",
                    teacher_data_label(paths).display()
                )));
            }
            let mut ranges = Vec::with_capacity(paths.len());
            let mut offset = 0;
            for (path, size) in paths.iter().zip(sizes) {
                let local = |at: u64| at.clamp(offset, offset + size) - offset;
                ranges.push((path.as_ref().to_path_buf(), local(start), local(end)));
                offset += size;
            }
            ranges
        };
        let mut rest = ranges.into_iter();
        let first = rest
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no teacher file given"))?;
        Ok(Self {
            current: TeacherFileRange::open(first)?,
            checked_records: Default::default(),
            pending_checks: Default::default(),
            check_read_error: None,
            rest,
            #[cfg(test)]
            after_physical_record: None,
        })
    }

    pub(crate) fn next_record(&mut self) -> io::Result<Option<TeacherRecord>> {
        self.next_record_cancellable(None)
    }

    #[inline(always)]
    fn next_record_cancellable(
        &mut self,
        stop: Option<&AtomicBool>,
    ) -> io::Result<Option<TeacherRecord>> {
        loop {
            check_input_cancelled(stop)?;
            let record = match &mut self.current {
                TeacherFileRange::Psv(loader) => loader.next_psv()?.map(TeacherRecord::Psv),
                TeacherFileRange::Hcpe(loader) => loader.next_record()?.map(TeacherRecord::Hcpe),
            };
            if record.is_some() {
                #[cfg(test)]
                if let Some(after_record) = &mut self.after_physical_record {
                    after_record();
                }
                return Ok(record);
            }
            check_input_cancelled(stop)?;
            let Some(next) = self.rest.next() else {
                return Ok(None);
            };
            self.current = TeacherFileRange::open(next)?;
        }
    }
}

pub fn teacher_format(paths: &[impl AsRef<Path>]) -> io::Result<TeacherFormat> {
    let mut seen = None;
    for path in paths {
        let format = TeacherFormat::for_path(path.as_ref())?;
        if seen.is_some_and(|seen| seen != format) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "teacher files mix PSV and HCPE: {}",
                    teacher_data_label(paths).display()
                ),
            ));
        }
        seen = Some(format);
    }
    seen.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "no teacher file given"))
}

fn teacher_file_sizes(paths: &[impl AsRef<Path>]) -> io::Result<Vec<u64>> {
    let record_bytes = teacher_format(paths)?.record_bytes();
    let mut sizes = Vec::with_capacity(paths.len());
    for path in paths {
        let size = teacher_file_bytes(path.as_ref())?;
        if paths.len() > 1 && !size.is_multiple_of(record_bytes) {
            return Err(io::Error::other(format!(
                "teacher file {} size {size} is not a multiple of the record size \
                 ({record_bytes} bytes), so it cannot be joined with other teacher files",
                path.as_ref().display()
            )));
        }
        sizes.push(size);
    }
    Ok(sizes)
}

/// Uncompressed size of one teacher file: the file size, or for a compressed PSV
/// (`*.psv.zst`) the size of the PSV it decompresses to (read from its seek table).
pub fn teacher_file_bytes(path: &Path) -> io::Result<u64> {
    if crate::zstd_psv::is_zstd_path(path) {
        crate::zstd_psv::psv_bytes(path)
    } else {
        Ok(std::fs::metadata(path)?.len())
    }
}

/// Uncompressed size of the concatenated teacher files (see [`teacher_file_bytes`]).
pub fn teacher_data_bytes(paths: &[impl AsRef<Path>]) -> io::Result<u64> {
    Ok(teacher_file_sizes(paths)?.iter().sum())
}

pub fn teacher_data_label(paths: &[impl AsRef<Path>]) -> PathBuf {
    match paths {
        [path] => path.as_ref().to_path_buf(),
        _ => PathBuf::from(
            paths
                .iter()
                .map(|path| path.as_ref().display().to_string())
                .collect::<Vec<_>>()
                .join(" + "),
        ),
    }
}

/// LayerStack の position bucket 算出方式。
#[derive(Clone, Copy, Debug, Default)]
pub enum BucketMode {
    /// KP-absolute progress 推定値を `num_buckets` 等分する。
    #[default]
    ProgressKpAbs,
    /// [`Self::ProgressKpAbs`] と同じ係数・同じ等分を、Q16 整数の logit 和と整数閾値で
    /// 判定する。境界のごく近くの局面だけ f32 版と bucket が変わる。
    ProgressKpAbsQ16,
    /// 双方の玉段を手番視点に正規化した固定 9 bucket を使う。
    KingRank9,
    Spec(shogi_features::BucketSpec),
}

impl BucketMode {
    /// `progresskpabs` として受理する非推奨 alias 綴り。checkpoint header にも
    /// CLI 入力にも現れうる。綴り中の「8」は bucket 数を意味しない (bucket 数は
    /// `--num-buckets` と format の格納値が持つ)。
    pub const LEGACY_PROGRESS_KPABS_NAME: &'static str = "progress8kpabs";

    /// checkpoint / experiment metadata に記録する canonical 名。
    /// 推論エンジン rshogi の `LayerStackBucketMode::as_str()` と同じ綴り。
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::ProgressKpAbs => "progresskpabs",
            Self::ProgressKpAbsQ16 => "progresskpabsq16",
            Self::KingRank9 => "kingrank9",
            Self::Spec(_) => "spec",
        }
    }

    /// progress 係数ファイル (`--progress-coeff`) で bucket を決める mode か。
    pub const fn uses_progress_coeff(self) -> bool {
        matches!(self, Self::ProgressKpAbs | Self::ProgressKpAbsQ16)
    }

    /// bucket mode 名をパースする。canonical 名 (`progresskpabs` / `progresskpabsq16` / `kingrank9`)
    /// に加え、[`Self::LEGACY_PROGRESS_KPABS_NAME`] も受理する。返り値の bool は
    /// legacy alias 経由で一致したかで、CLI 入力の呼び出し元が非推奨警告を出す
    /// 判断に使う (checkpoint header の読み戻しでは警告不要なので無視する)。
    pub fn parse(name: &str) -> Option<(Self, bool)> {
        match name {
            "progresskpabs" => Some((Self::ProgressKpAbs, false)),
            "progresskpabsq16" => Some((Self::ProgressKpAbsQ16, false)),
            Self::LEGACY_PROGRESS_KPABS_NAME => Some((Self::ProgressKpAbs, true)),
            "kingrank9" => Some((Self::KingRank9, false)),
            _ => name
                .strip_prefix("spec:")
                .and_then(|s| s.parse().ok())
                .map(|s| (Self::Spec(s), false)),
        }
    }

    pub fn identity(self) -> String {
        match self {
            Self::Spec(spec) => format!("spec:{spec}"),
            _ => self.canonical_name().to_string(),
        }
    }

    /// `--bucket-mode` CLI 入力向けのパース。全 CLI (trainer / eval_sfen 等) が
    /// 同一のエラー文・非推奨警告文を出すための単一パース点。alias 綴りのときは
    /// 呼び出し元がそのまま表示する警告文を `Some` で返す。
    pub fn parse_cli(name: &str) -> Result<(Self, Option<String>), String> {
        if name.starts_with("spec:") {
            return Err("use --bucket-mode spec with --bucket-spec <spec>".into());
        }
        match Self::parse(name) {
            Some((mode, true)) => {
                let warning = format!(
                    "[deprecated] --bucket-mode {} is renamed to {}; the old spelling will \
                     stop being accepted in a future release",
                    Self::LEGACY_PROGRESS_KPABS_NAME,
                    mode.canonical_name(),
                );
                Ok((mode, Some(warning)))
            }
            Some((mode, false)) => Ok((mode, None)),
            None => Err(format!(
                "--bucket-mode '{name}' is unknown (expected 'progresskpabs', 'progresskpabsq16' or 'kingrank9')"
            )),
        }
    }

    /// decode 済み局面の bucket index を返す。
    #[inline]
    pub fn bucket_board(self, board: &ShogiBoard, num_buckets: usize) -> u8 {
        match self {
            Self::ProgressKpAbs => ShogiProgressKPAbs.bucket_board(board, num_buckets),
            Self::ProgressKpAbsQ16 => ShogiProgressKPAbs.bucket_q16_board(board, num_buckets),
            Self::KingRank9 => kingrank9_bucket_board(board),
            Self::Spec(spec) => spec.bucket_board(board),
        }
    }
}

impl From<ShogiProgressKPAbs> for BucketMode {
    fn from(_: ShogiProgressKPAbs) -> Self {
        Self::ProgressKpAbs
    }
}

// =============================================================================
// Batch 構造体 (loss / sparse_ft_forward kernel 入力と整合)
// =============================================================================

/// 1 batch 分の feature-set sparse + score/wdl/norm。
///
/// - `stm_indices` / `nstm_indices`: shape `[batch_size, max_active]` を flatten
///   (row-major、`bi * max_active + j` で参照)。有効 slot は各行の先頭 `nnz[bi]` 個で、
///   実長超の slot の内容は未規定 (`reset` は clear せず、下流 kernel は `nnz` 打ち切りで
///   読まない)。`with_capacity` は初期値として `-1` を入れるが依存してはならない
/// - `score`: raw cp (`PackedSfenValue::score` の i16 を f32 cast)
/// - `wdl`: game result を `{-1.0 = score only, 0.0, 0.5, 1.0}` に正規化 (Loss → 0.0, Draw → 0.5,
///   Win → 1.0)
/// - `per_pos_norm`: batch averaging 用 weight (default 1.0、trainer 側で
///   override 可能)
/// - `n_positions`: 実際に詰めた数。下流はどの buffer も `n_positions` (index は
///   `n_positions * max_active`) までしか読まないため、`[n_positions, batch_size)` の
///   末尾行の内容は未規定
#[derive(Clone, Debug)]
pub struct Batch {
    pub batch_size: usize,
    /// この batch を埋めた feature set。`push_decoded` の特徴抽出と
    /// `max_active` / `ft_in` の決定はすべてこの spec が単一の真実源。
    pub feature_set: FeatureSetSpec,
    /// `feature_set.max_active()` のキャッシュ (sparse index の row stride)。
    pub max_active: usize,
    pub stm_indices: Vec<i32>,
    pub nstm_indices: Vec<i32>,
    /// `Some` なら index はここにだけあり、`stm_indices` / `nstm_indices` は空。
    pub packed: Option<PackedIndices>,
    /// position ごとの実 active feature 数。stm / nstm は対称に emit されるため共通。
    pub nnz: Vec<i32>,
    pub score: Vec<f32>,
    pub wdl: Vec<f32>,
    pub per_pos_norm: Vec<f32>,
    pub n_positions: usize,
    /// Counts of delivered positions from the main teacher followed by each mixed teacher.
    /// Empty when teacher mixing is disabled.
    pub teacher_counts: Vec<u64>,
}

impl Batch {
    /// `batch_size` × `feature_set.max_active()` の sparse 容量を持つ空
    /// `Batch` を確保。全 index は `-1` (padding)、score/wdl/norm は `0.0`。
    pub fn with_capacity(batch_size: usize, feature_set: FeatureSetSpec) -> Self {
        let max_active = feature_set.max_active();
        Self {
            batch_size,
            feature_set,
            max_active,
            stm_indices: vec![-1; batch_size * max_active],
            nstm_indices: vec![-1; batch_size * max_active],
            packed: None,
            nnz: vec![0; batch_size],
            score: vec![0.0; batch_size],
            wdl: vec![0.0; batch_size],
            per_pos_norm: vec![1.0; batch_size],
            n_positions: 0,
            teacher_counts: Vec::new(),
        }
    }

    /// index を padding 無しの [`PackedIndices`] に持つ空 `Batch` を確保する。
    pub fn with_packed_indices(
        batch_size: usize,
        feature_set: FeatureSetSpec,
        allocator: Arc<dyn IndexAllocator>,
    ) -> io::Result<Self> {
        let max_active = feature_set.max_active();
        Ok(Self {
            batch_size,
            feature_set,
            max_active,
            stm_indices: Vec::new(),
            nstm_indices: Vec::new(),
            packed: Some(PackedIndices::new(batch_size, max_active, allocator)?),
            nnz: vec![0; batch_size],
            score: vec![0.0; batch_size],
            wdl: vec![0.0; batch_size],
            per_pos_norm: vec![1.0; batch_size],
            n_positions: 0,
            teacher_counts: Vec::new(),
        })
    }

    /// `packed` に確保元があれば [`Self::with_packed_indices`]、無ければ [`Self::with_capacity`]。
    fn for_loader(
        batch_size: usize,
        feature_set: FeatureSetSpec,
        packed: Option<&Arc<dyn IndexAllocator>>,
    ) -> io::Result<Self> {
        match packed {
            Some(allocator) => {
                Self::with_packed_indices(batch_size, feature_set, Arc::clone(allocator))
            }
            None => Ok(Self::with_capacity(batch_size, feature_set)),
        }
    }

    /// 各局面の active index を手番側・相手側の順に返す。index の持ち方によらない。
    pub fn active_rows(&self) -> [impl Iterator<Item = &[i32]>; 2] {
        let nnz = &self.nnz[..self.n_positions];
        [(&self.stm_indices, 0), (&self.nstm_indices, 1)].map(|(padded, side)| {
            let packed = self.packed.as_ref().map(|indices| (indices, side));
            active_rows(padded, self.max_active, packed, nnz)
        })
    }

    /// `other` の `source` の局面を末尾へ写す。index の持ち方は両者で同じであること。
    fn append(&mut self, other: &Self, source: std::ops::Range<usize>) -> io::Result<()> {
        let start = self.n_positions;
        let target = start..start + source.len();
        let stride = self.max_active;
        match (&mut self.packed, &other.packed) {
            (Some(to), Some(from)) => {
                to.append(start, from, source.clone(), &other.nnz[source.clone()])?;
            }
            (None, None) => {
                let (to, from) = (
                    target.start * stride..target.end * stride,
                    source.start * stride..source.end * stride,
                );
                self.stm_indices[to.clone()].copy_from_slice(&other.stm_indices[from.clone()]);
                self.nstm_indices[to].copy_from_slice(&other.nstm_indices[from]);
            }
            _ => unreachable!("one loader uses a single index form"),
        }
        self.nnz[target.clone()].copy_from_slice(&other.nnz[source.clone()]);
        self.score[target.clone()].copy_from_slice(&other.score[source.clone()]);
        self.wdl[target.clone()].copy_from_slice(&other.wdl[source.clone()]);
        self.per_pos_norm[target.clone()].copy_from_slice(&other.per_pos_norm[source]);
        self.n_positions = target.end;
        Ok(())
    }

    /// 既存 `Batch` を再利用し、局面数と教師ごとの件数を 0 に戻す。
    /// `PsvFileLoader::fill_batch` と [`BucketedPrefetchedLoader`] の ring-buffer return
    /// path (消費済み `Batch` を pool channel 経由で worker に返して `reset()` で再利用)
    /// の両方で使われる。
    ///
    /// index / score / wdl / norm buffer は clear しない。次の fill で `push_decoded`
    /// が position `bi < n_positions` の slot `[0, nnz[bi])` と `score[bi]` / `wdl[bi]` /
    /// `nnz[bi]` を上書きし、下流はどの buffer も `n_positions` (index は `n_positions *
    /// max_active`) までしか読まない (`BatchData::from_batch_inner` の slice、kernel の
    /// `b = n_positions` launch、per-slot kernel の `nnz` early-out)。実長超の slot や
    /// `[n_positions, batch_size)` の行に前 batch の残骸が残るが、上流にも下流にも
    /// 観測されない。`per_pos_norm` Vec は下流が scalar `1/n_pos` を再計算するため未使用。
    pub fn reset(&mut self) {
        self.n_positions = 0;
        if let Some(packed) = &mut self.packed {
            packed.clear();
        }
        self.teacher_counts.fill(0);
    }

    /// 1 position を batch に追加。`Ok(true)` 成功、`Ok(false)` は batch 満杯、
    /// `Err` は active feature 数が `max_active` を超過 (下記参照)。`feature_set`
    /// の indexer が実 active index を行の先頭 `nnz[bi]` slot に書き、`nnz[bi]` を
    /// 記録する (実長超の slot は書かない — 下流は `nnz` までしか読まない契約)。
    ///
    /// 内部で `pos.decode()` を 1 回呼ぶ。同じ局面で別途 position bucket も
    /// 要る場合は [`Batch::push_decoded`] を使い、`PackedSfenValue::decode()` を
    /// 1 回だけ呼んで `ShogiBoard` を使い回すこと (decode-once 経路)。
    pub fn push(&mut self, pos: &PackedSfenValue) -> io::Result<bool> {
        self.push_decoded(&pos.decode())
    }

    /// [`Batch::push`] の **decode 済み `ShogiBoard` を直接受ける** 版。
    ///
    /// prefetch worker が 1 局面につき `PackedSfenValue::decode()` を 1 回だけ
    /// 呼び、その `ShogiBoard` を feature 抽出 (本メソッド) と bucket 計算の両方で
    /// 使い回すための
    /// 入口 (decode-once)。`push(&pos)` は `push_decoded(&pos.decode())` と等価。
    ///
    /// active feature 数が `max_active` を超えると `Err(io::Error)` を返す。base
    /// 特徴は合法局面で必ず cap 内だが threat 連結時は `THREAT_MAX_ACTIVE` の
    /// 見積りを edge 数が超え得る。超過を silent skip すると欠落 edge が loss だけ
    /// 見ても気付けないため、利用者に「profile / 実 active 数 / max_active」を含む
    /// 明示エラーを返して学習を止める (`THREAT_MAX_ACTIVE` 不足なら定数を上げて再ビルド)。
    pub fn push_decoded(&mut self, board: &ShogiBoard) -> io::Result<bool> {
        self.push_decoded_counting(board, None)
    }

    /// [`Batch::push_decoded`] と同一だが、成功 push 時に実 active feature 数
    /// `written` を `active_hist` (長さ `max_active + 1` の呼び出し側 histogram)
    /// の bin `written` に 1 加算する。`--monitor-active-features` の計装点。
    ///
    /// `active_hist` が `None` のときは histogram を一切触らない (計装 off 時の
    /// ホットパス no-op)。`Some` のときの `active_hist` は `feature_set.max_active()
    /// + 1` 以上の長さでなければならない (overflow は下の hard-error で弾かれるため
    /// `written <= max_active` が index の不変条件)。batch 満杯 (`Ok(false)`) や
    /// overflow (`Err`) では加算しない。
    pub fn push_decoded_counting(
        &mut self,
        board: &ShogiBoard,
        active_hist: Option<&mut [u64]>,
    ) -> io::Result<bool> {
        if self.n_positions >= self.batch_size {
            return Ok(false);
        }

        let bi = self.n_positions;
        let [stm_indices, nstm_indices] = match &mut self.packed {
            Some(packed) => packed.next_row()?,
            None => {
                let row = bi * self.max_active..(bi + 1) * self.max_active;
                [
                    &mut self.stm_indices[row.clone()],
                    &mut self.nstm_indices[row],
                ]
            }
        };
        let written = BatchRow {
            stm_indices,
            nstm_indices,
            nnz: &mut self.nnz[bi],
            score: &mut self.score[bi],
            wdl: &mut self.wdl[bi],
        }
        .write(self.feature_set, board)?;
        if let Some(packed) = &mut self.packed {
            packed.commit_row(bi, written)?;
        }
        // overflow は `write` がエラーにするので `written <= max_active`、bin index は必ず範囲内。
        if let Some(hist) = active_hist {
            hist[written] += 1;
        }
        // per_pos_norm はデフォルト 1.0 (with_capacity 時に初期化済)。

        self.n_positions += 1;
        Ok(true)
    }

    /// batch を空にして `n` 局面を `threads` 本で並列に詰める。`fill(i, row)` が `i` 番目の
    /// 局面を書くので、中身は `threads` によらない。`n <= batch_size` が前提。
    pub(crate) fn fill_parallel(
        &mut self,
        n: usize,
        threads: usize,
        fill: impl Fn(usize, BatchRow<'_>) -> io::Result<()> + Sync,
    ) -> io::Result<()> {
        assert!(n <= self.batch_size);
        assert!(self.packed.is_none(), "parallel fill needs padded rows");
        self.reset();
        let max_active = self.max_active;
        let chunk = n.div_ceil(threads.max(1)).max(1);
        let fill = &fill;
        std::thread::scope(|scope| {
            let workers: Vec<_> = self.stm_indices[..n * max_active]
                .chunks_mut(chunk * max_active)
                .zip(self.nstm_indices[..n * max_active].chunks_mut(chunk * max_active))
                .zip(self.nnz[..n].chunks_mut(chunk))
                .zip(self.score[..n].chunks_mut(chunk))
                .zip(self.wdl[..n].chunks_mut(chunk))
                .enumerate()
                .map(|(c, ((((stm, nstm), nnz), score), wdl))| {
                    scope.spawn(move || {
                        let indices = stm
                            .chunks_exact_mut(max_active)
                            .zip(nstm.chunks_exact_mut(max_active));
                        let labels = nnz.iter_mut().zip(score).zip(wdl);
                        for (i, ((stm_indices, nstm_indices), ((nnz, score), wdl))) in
                            indices.zip(labels).enumerate()
                        {
                            let row = BatchRow {
                                stm_indices,
                                nstm_indices,
                                nnz,
                                score,
                                wdl,
                            };
                            fill(c * chunk + i, row)?;
                        }
                        Ok::<(), io::Error>(())
                    })
                })
                .collect();
            workers.into_iter().try_for_each(|worker| {
                worker
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
        })?;
        self.n_positions = n;
        Ok(())
    }

    /// 詰めた position 数を返す (`n_positions` と同値)。
    pub fn len(&self) -> usize {
        self.n_positions
    }

    /// `n_positions == 0` 判定。
    pub fn is_empty(&self) -> bool {
        self.n_positions == 0
    }
}

/// [`Batch`] の 1 局面分の書き込み先。
pub(crate) struct BatchRow<'a> {
    stm_indices: &'a mut [i32],
    nstm_indices: &'a mut [i32],
    nnz: &'a mut i32,
    score: &'a mut f32,
    wdl: &'a mut f32,
}

impl BatchRow<'_> {
    /// 特徴・score・wdl を書き、実 active 数を返す。`max_active` を超えたら `Err`。
    #[inline(always)]
    pub(crate) fn write(self, spec: FeatureSetSpec, board: &ShogiBoard) -> io::Result<usize> {
        let max_active = self.stm_indices.len();
        // `extract_active_features` は **実 active 数** を返す (cap 越えは書き込み
        // しないが戻り値には反映)。
        let written = spec.extract_active_features(board, self.stm_indices, self.nstm_indices);
        if written > max_active {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "active feature count {written} exceeds max_active {max_active} \
                     (feature set {}); raise THREAT_MAX_ACTIVE and rebuild — silent \
                     truncation is not allowed",
                    spec.canonical_name(),
                ),
            ));
        }
        *self.nnz = written as i32;
        *self.score = f32::from(board.score);
        // `ShogiBoard::result` は raw i8 (`{-1=Loss, 0=Draw, +1=Win}`、PSV wire
        // 形式 = `PackedSfenValue::game_result()` と同じ値)。これを WDL 軸の
        // `{0.0, 0.5, 1.0}` (Loss / Draw / Win) に sign-aware に map する
        // (`>0 → 1.0`, `<0 → 0.0`, `==0 → 0.5`)。`as u8 / 2.0` で直訳すると
        // Win=1 が誤って 0.5 に潰れるので必ず本 match を使うこと。
        *self.wdl = match board.result {
            EVAL_ONLY_GAME_RESULT => EVAL_ONLY_WDL,
            r if r > 0 => 1.0,
            r if r < 0 => 0.0,
            _ => 0.5,
        };
        Ok(written)
    }
}

// =============================================================================
// PsvFileLoader (single-threaded、逐次読み)
// =============================================================================

/// PSV file (PackedSfenValue × N、各 40 bytes 固定) を 1 record ずつ stream 読み。
///
/// 読み出し範囲は file 全体 ([`PsvFileLoader::new`]) または
/// `[start_offset, end_offset)` ([`PsvFileLoader::new_range`]) の byte range で
/// 指定する。range の両端は [`PSV_RECORD_BYTES`] の倍数でなければならず、`end`
/// が file size を超えても error。range 外まで読み進めず、`remaining_bytes`
/// が 1 record 分に満たなくなった時点で EOF として `Ok(None)` を返す。
pub struct PsvFileLoader {
    /// `Take` が raw read 自体を range 長で打ち切るため、BufReader の先読みが
    /// `end_offset` を越えて file を読むことはない。圧縮 PSV は range 内の frame だけを
    /// 展開する。
    reader: BufReader<PsvBytes>,
    eof: bool,
    path: PathBuf,
    /// 残りどれだけ読めるか (byte)。range 末尾に達したら 1 record 分を切らず
    /// EOF 扱いにするための gate。`new()` 経路では file_size と一致。
    remaining_bytes: u64,
}

/// Byte source of [`PsvFileLoader`]: an uncompressed PSV range, or the decompressed bytes of
/// a compressed PSV range.
enum PsvBytes {
    Plain(io::Take<File>),
    Zstd(crate::zstd_psv::ZstdPsvReader),
}

impl Read for PsvBytes {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Plain(reader) => reader.read(buf),
            Self::Zstd(reader) => reader.read(buf),
        }
    }
}

impl PsvFileLoader {
    /// `path` の PSV file 全体を open。`new_range(path, 0, file_size)` と等価。
    /// `*.psv.zst` は圧縮 PSV として読み、size は展開後の PSV の byte 数で数える。
    pub fn new<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        Self::open_range(path.as_ref(), 0, None)
    }

    /// `path` の PSV file を `[start, end)` の byte range で open。range は
    /// [`PSV_RECORD_BYTES`] の倍数でなければならず、`end > file_size` /
    /// `start > end` も error。`start == end` (空 range) は許可し即 EOF。
    /// 圧縮 PSV の range は展開後の PSV の byte offset で指定する。
    pub fn new_range<P: AsRef<Path>>(path: P, start: u64, end: u64) -> io::Result<Self> {
        Self::open_range(path.as_ref(), start, Some(end))
    }

    /// `end = None` は file の末尾まで。
    fn open_range(path: &Path, start: u64, end: Option<u64>) -> io::Result<Self> {
        let table = if crate::zstd_psv::is_zstd_path(path) {
            Some(Arc::new(crate::zstd_psv::SeekTable::open(path)?))
        } else {
            None
        };
        let file_size = match &table {
            Some(table) => table.psv_bytes(),
            None => std::fs::metadata(path)?.len(),
        };
        let end = end.unwrap_or(file_size);
        if is_hcpe_path(path) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PSV input required; HCPE is not supported here: {}",
                    path.display()
                ),
            ));
        }
        if start > end {
            return Err(io::Error::other(format!(
                "PsvFileLoader range start ({start}) > end ({end}) for {}",
                path.display()
            )));
        }
        if end > file_size {
            return Err(io::Error::other(format!(
                "PsvFileLoader range end ({end}) > file size ({file_size}) for {}",
                path.display()
            )));
        }
        if !start.is_multiple_of(PSV_RECORD_BYTES) || !end.is_multiple_of(PSV_RECORD_BYTES) {
            return Err(io::Error::other(format!(
                "PsvFileLoader range [{start}, {end}) is not aligned to PSV record size ({PSV_RECORD_BYTES} bytes) for {}",
                path.display()
            )));
        }
        let bytes = if let Some(table) = table {
            PsvBytes::Zstd(crate::zstd_psv::ZstdPsvReader::with_table(
                path,
                table,
                start / PSV_RECORD_BYTES,
                end / PSV_RECORD_BYTES,
            )?)
        } else {
            let mut file = File::open(path)?;
            if start > 0 {
                file.seek(SeekFrom::Start(start))?;
            }
            PsvBytes::Plain(file.take(end - start))
        };
        Ok(Self {
            reader: BufReader::with_capacity(1024 * 1024, bytes),
            eof: false,
            path: path.to_path_buf(),
            remaining_bytes: end - start,
        })
    }

    /// 元 path への参照 (debug 用)。
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 1 PSV record を読む。EOF なら `Ok(None)`、partial read は
    /// `UnexpectedEof` で panic 相当の io::Error を返す。range 末尾
    /// (`remaining_bytes < PSV_RECORD_BYTES`) も EOF 扱い (`Ok(None)`)。
    #[inline(always)]
    pub fn next_psv(&mut self) -> io::Result<Option<PackedSfenValue>> {
        if self.eof || self.remaining_bytes < PSV_RECORD_BYTES {
            self.eof = true;
            return Ok(None);
        }
        // record の byte 列を直接 `PackedSfenValue` のバッキングへ read する
        // (中間 stack buffer + copy を経由しない)。`as_bytes_mut` は丁度
        // `PSV_RECORD_BYTES` 長の `[u8; 40]`。
        let mut psv = PackedSfenValue::default();
        let buf = psv.as_bytes_mut();
        match self.reader.read(buf)? {
            0 => {
                self.eof = true;
                Ok(None)
            }
            n if n == PSV_RECORD_BYTES as usize => {
                self.remaining_bytes -= PSV_RECORD_BYTES;
                Ok(Some(psv))
            }
            n => {
                // partial read — 残りを fill するまで blocking read。
                let mut total = n;
                while total < PSV_RECORD_BYTES as usize {
                    let got = self.reader.read(&mut buf[total..])?;
                    if got == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("partial PSV record: got {total} of {PSV_RECORD_BYTES} bytes"),
                        ));
                    }
                    total += got;
                }
                self.remaining_bytes -= PSV_RECORD_BYTES;
                Ok(Some(psv))
            }
        }
    }

    /// `batch` を batch_size まで PSV で埋める。詰めた件数を返す (EOF で
    /// 0 → end-of-stream)。
    pub fn fill_batch(&mut self, batch: &mut Batch) -> io::Result<usize> {
        batch.reset();
        loop {
            if batch.n_positions >= batch.batch_size {
                break;
            }
            match self.next_psv()? {
                Some(psv) => {
                    let ok = batch.push(&psv)?;
                    debug_assert!(ok, "batch.push should not refuse below batch_size");
                }
                None => break,
            }
        }
        Ok(batch.n_positions)
    }
}

// =============================================================================
// PrefetchedLoader (multi-thread prefetch、minimum wrapper)
// =============================================================================

/// `PsvFileLoader` を別 thread で先読み、main thread が `next_batch()` で
/// 取得する形の wrapper。`prefetch_depth` で channel 容量を制御。
///
/// 本 loader は単一 worker + 毎 iteration `Batch::with_capacity` を新規 alloc
/// する単純な実装。`Batch` を pool で回す ring-buffer / bucket 同時計算が
/// 必要なら [`BucketedPrefetchedLoader`] を使うこと。
pub struct PrefetchedLoader {
    rx: mpsc::Receiver<io::Result<Batch>>,
    _handle: thread::JoinHandle<()>,
}

impl PrefetchedLoader {
    /// 指定 path から PSV を読み、`feature_set` の sparse batch として生成。
    /// `prefetch_depth` は背景 thread が main thread を先読みする深さ
    /// (`sync_channel(prefetch_depth)` の bound)。
    pub fn spawn<P: AsRef<Path>>(
        path: P,
        batch_size: usize,
        feature_set: FeatureSetSpec,
        prefetch_depth: usize,
    ) -> io::Result<Self> {
        let loader = PsvFileLoader::new(path)?;
        let (tx, rx) = mpsc::sync_channel::<io::Result<Batch>>(prefetch_depth.max(1));

        let handle = thread::spawn(move || {
            let mut loader = loader;
            loop {
                // 毎ループ新規 alloc: `mpsc::sync_channel` が所有権を main
                // thread に移すため、background 側で `Batch::reset()` 再利用は
                // 不可。ring-buffer return path を持つ実装は
                // [`BucketedPrefetchedLoader`] を参照。
                let mut batch = Batch::with_capacity(batch_size, feature_set);
                match loader.fill_batch(&mut batch) {
                    Ok(0) => break, // EOF
                    Ok(_) => {
                        if tx.send(Ok(batch)).is_err() {
                            break; // receiver dropped
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
            // tx は drop で channel close → receiver 側 None。
        });

        Ok(Self {
            rx,
            _handle: handle,
        })
    }

    /// 次の `Batch` を取得。返り値:
    /// - `Ok(Some(batch))`: 正常 batch
    /// - `Ok(None)`: end-of-stream (EOF or thread 終了)
    /// - `Err(e)`: background thread が io::Error を伝搬
    pub fn next_batch(&mut self) -> io::Result<Option<Batch>> {
        match self.rx.recv() {
            Ok(Ok(batch)) => Ok(Some(batch)),
            Ok(Err(e)) => Err(e),
            Err(_) => Ok(None), // channel closed
        }
    }
}

// =============================================================================
// PsvEpochReader — 逐次 PSV 読み + score-drop skip + EOF wrap (= 次 epoch) +
//                  barren-pass ガード
// =============================================================================

/// 連続 barren pass (= file を 1 周しても 1 件も使える position が無い) が
/// これに達したら無限ループせず error を返す。
pub const MAX_BARREN_PASSES: u32 = 5;

#[derive(Default)]
struct SamplingCounts {
    read: AtomicU64,
    kept: AtomicU64,
    decided_kept: AtomicU64,
    decided_skipped: AtomicU64,
    wld_kept: AtomicU64,
    wld_skipped: AtomicU64,
    skipped_in_check: AtomicU64,
    skipped_by_mask: AtomicU64,
}

#[derive(Clone, Copy)]
struct IdentifiedRecord {
    record: TeacherRecord,
    teacher: u16,
    tree_sample: bool,
    epoch: u64,
    record_index: u64,
}

impl std::ops::Deref for IdentifiedRecord {
    type Target = TeacherRecord;
    fn deref(&self) -> &Self::Target {
        &self.record
    }
}

#[derive(Default)]
struct EpochSampling {
    pending: u64,
    kept: u64,
    closed: bool,
    full_pass: bool,
}

#[derive(Default)]
struct BucketProgress {
    epochs: BTreeMap<u64, EpochSampling>,
    barren: u32,
    failed: bool,
}

impl BucketProgress {
    fn check(&mut self) -> io::Result<()> {
        // 完了順は worker に依存するため、全候補の判定が済んだ epoch を順に確定する。
        while self
            .epochs
            .first_key_value()
            .is_some_and(|(_, e)| e.closed && e.pending == 0)
        {
            let (_, epoch) = self.epochs.pop_first().unwrap();
            self.barren = if epoch.full_pass && epoch.kept == 0 {
                self.barren + 1
            } else {
                0
            };
            if self.barren >= MAX_BARREN_PASSES {
                self.failed = true;
                break;
            }
        }
        if self.failed {
            Err(io::Error::other(format!(
                "training filters yielded no usable positions over {MAX_BARREN_PASSES} full passes"
            )))
        } else {
            Ok(())
        }
    }
}

struct BucketSampling {
    keep_bucket: Option<Arc<crate::sampling::KeepBucketEvaluator>>,
    rate_bounds: (f64, f64),
    sampling: crate::sampling::Sampling,
    counts: Arc<SamplingCounts>,
    buckets: Vec<SamplingCounts>,
    progress: Mutex<BucketProgress>,
    #[cfg(test)]
    accepted: Mutex<Vec<(u64, u64)>>,
}

impl BucketSampling {
    fn finish_candidate(
        samplings: &[Option<Arc<Self>>],
        record: &SourcedRecord,
        bucket: u8,
    ) -> io::Result<bool> {
        let bucket = usize::from(bucket);
        if let Some(sampling) = &samplings[record.source()] {
            return sampling.finish(&record.record, bucket);
        }
        // The bucket log aggregates all teachers, including those without bucket filters.
        if let Some(main) = &samplings[0] {
            let counts = &main.buckets[bucket];
            counts.read.fetch_add(1, Ordering::Relaxed);
            counts.kept.fetch_add(1, Ordering::Relaxed);
        }
        Ok(true)
    }

    fn sample_independent_and_decode(
        samplings: &[Option<Arc<Self>>],
        record: &SourcedRecord,
        decode: impl Fn() -> io::Result<ShogiBoard>,
    ) -> io::Result<Option<ShogiBoard>> {
        let Some(sampling) = &samplings[record.source()] else {
            return decode().map(Some);
        };
        // HCPE decoding validates the record even when bucket sampling rejects it.
        let mut board = if matches!(record.record.record, TeacherRecord::Hcpe(_)) {
            Some(decode()?)
        } else {
            None
        };
        let (kept, bucket) = sampling.independent_decision(&record.record, |definition| {
            if board.is_none() {
                board = Some(decode()?);
            }
            Ok(definition.bucket(board.as_ref().unwrap()))
        })?;
        if !sampling.finish_decision(&record.record, kept, bucket)? {
            return Ok(None);
        }
        board.map_or_else(decode, Ok).map(Some)
    }

    fn register(&self, epoch: u64) {
        self.progress
            .lock()
            .expect("sampling mutex poisoned")
            .epochs
            .entry(epoch)
            .or_default()
            .pending += 1;
    }
    fn close(&self, epoch: u64, full_pass: bool) -> io::Result<()> {
        let mut progress = self.progress.lock().expect("sampling mutex poisoned");
        let entry = progress.epochs.entry(epoch).or_default();
        entry.closed = true;
        entry.full_pass = full_pass;
        progress.check()
    }
    fn independent_decision(
        &self,
        record: &IdentifiedRecord,
        independent_bucket: impl FnOnce(&crate::sampling::KeepBucketEvaluator) -> io::Result<u8>,
    ) -> io::Result<(bool, Option<usize>)> {
        let rates = self.sampling.bucket_keep_rates.as_ref().unwrap();
        let probability = record.record.sampling_probability(&self.sampling);
        let teacher = u64::from(record.teacher);
        let definition = self.keep_bucket.as_ref().expect("independent keep bucket");
        if !self.sampling.monitor_keep_buckets {
            let (min_rate, max_rate) = self.rate_bounds;
            if record.tree_sample || probability * min_rate >= 1.0 {
                return Ok((true, None));
            }
            // The stateless draw is the same one used by the reader.
            let draw = self
                .sampling
                .draw(teacher, record.epoch, record.record_index);
            if draw < probability * min_rate {
                return Ok((true, None));
            }
            if draw >= probability * max_rate {
                return Ok((false, None));
            }
            let bucket = usize::from(independent_bucket(definition)?);
            return Ok((draw < probability * rates[bucket], None));
        }

        let bucket = usize::from(independent_bucket(definition)?);
        let kept = record.tree_sample
            || self.sampling.accepts(
                teacher,
                record.epoch,
                record.record_index,
                probability * rates[bucket],
            );
        Ok((kept, Some(bucket)))
    }

    fn finish(&self, record: &IdentifiedRecord, bucket: usize) -> io::Result<bool> {
        // Reuse the reader's draw for the combined probability.
        let kept = record.tree_sample
            || self.sampling.accepts(
                u64::from(record.teacher),
                record.epoch,
                record.record_index,
                record.record.sampling_probability(&self.sampling)
                    * self.sampling.bucket_keep_rates.as_ref().unwrap()[bucket],
            );
        self.finish_decision(record, kept, Some(bucket))
    }

    fn finish_decision(
        &self,
        record: &IdentifiedRecord,
        kept: bool,
        bucket: Option<usize>,
    ) -> io::Result<bool> {
        if let Some(bucket) = bucket {
            self.buckets[bucket].read.fetch_add(1, Ordering::Relaxed);
            if kept {
                self.buckets[bucket].kept.fetch_add(1, Ordering::Relaxed);
            }
        }
        if kept {
            #[cfg(test)]
            self.accepted
                .lock()
                .unwrap()
                .push((record.epoch, record.record_index));
            self.counts.kept.fetch_add(1, Ordering::Relaxed);
        }
        let mut progress = self.progress.lock().expect("sampling mutex poisoned");
        let epoch = progress
            .epochs
            .get_mut(&record.epoch)
            .expect("registered epoch");
        epoch.pending -= 1;
        epoch.kept += u64::from(kept);
        progress.check()?;
        Ok(kept)
    }
}

/// Next input position in one concatenated teacher stream. A shuffled window is
/// reconstructed from its first physical record before skipping `window_offset` outputs.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TeacherPosition {
    pub epoch: u64,
    pub next_record: u64,
    pub window_index: Option<u64>,
    pub window_offset: usize,
    pub mixes: Vec<TeacherPosition>,
    pub ordinal: u64,
    /// Accepted positions already delivered from the raw chunk starting at this cursor.
    pub bucket_skip: usize,
}

type CheckedRecords = std::collections::VecDeque<(TeacherRecord, io::Result<bool>)>;

fn check_input_cancelled(stop: Option<&AtomicBool>) -> io::Result<()> {
    if stop.is_some_and(|stop| stop.load(Ordering::Relaxed)) {
        Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "teacher input cancelled",
        ))
    } else {
        Ok(())
    }
}

fn check_panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else {
        "non-string panic payload".to_owned()
    }
}

struct CheckJob {
    records: CheckedRecords,
    results: mpsc::Sender<CheckedRecords>,
}

struct CheckWorker {
    input: Option<mpsc::Sender<CheckJob>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CheckWorker {
    fn stopped_error(&mut self) -> io::Error {
        self.input.take();
        let message = match self.handle.take().map(|handle| handle.join()) {
            Some(Err(payload)) => {
                format!("check worker panicked: {}", check_panic_message(payload))
            }
            _ => "check worker stopped".to_owned(),
        };
        io::Error::other(message)
    }
}

struct CheckPool {
    workers: Vec<CheckWorker>,
    next_worker: usize,
    stop: Arc<AtomicBool>,
    failure: Option<(io::ErrorKind, String)>,
}

impl Drop for CheckPool {
    fn drop(&mut self) {
        for worker in &mut self.workers {
            worker.input.take();
        }
        for worker in &mut self.workers {
            if let Some(handle) = worker.handle.take() {
                let _ = handle.join();
            }
        }
    }
}

impl CheckPool {
    fn new(threads: usize, stop: Arc<AtomicBool>) -> io::Result<Self> {
        Self::with_checker(threads, stop, |record| {
            record
                .decode()
                .map(|board| shogi_features::threat::is_in_check(&board))
        })
    }

    fn with_checker(
        threads: usize,
        stop: Arc<AtomicBool>,
        checker: impl Fn(&TeacherRecord) -> io::Result<bool>
        + Send
        + Sync
        + std::panic::RefUnwindSafe
        + 'static,
    ) -> io::Result<Self> {
        let checker = Arc::new(checker);
        let mut pool = Self {
            workers: Vec::new(),
            next_worker: 0,
            stop,
            failure: None,
        };
        for _ in 0..threads.max(1) {
            let (input, jobs) = mpsc::channel::<CheckJob>();
            let stop = Arc::clone(&pool.stop);
            let checker = Arc::clone(&checker);
            let handle = thread::Builder::new()
                .name("teacher-check".into())
                .spawn(move || {
                    while let Ok(CheckJob {
                        mut records,
                        results,
                    }) = jobs.recv()
                    {
                        for (record, checked) in &mut records {
                            if stop.load(Ordering::Relaxed) {
                                return;
                            }
                            let result = std::panic::catch_unwind(|| checker(record))
                                .unwrap_or_else(|payload| {
                                    Err(io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        format!(
                                            "check worker panicked: {}",
                                            check_panic_message(payload)
                                        ),
                                    ))
                                });
                            *checked = result;
                        }
                        // A seek can discard pending blocks while other teachers still use the pool.
                        let _ = results.send(records);
                    }
                })?;
            pool.workers.push(CheckWorker {
                input: Some(input),
                handle: Some(handle),
            });
        }
        Ok(pool)
    }

    fn read(&mut self, loader: &mut TeacherFileLoader) -> io::Result<CheckedRecords> {
        if let Some((kind, message)) = &self.failure {
            return Err(io::Error::new(*kind, message.clone()));
        }
        match self.read_inner(loader) {
            Ok(records) => {
                if records.is_empty()
                    && let Some(error) = loader.check_read_error.take()
                {
                    return Err(error);
                }
                Ok(records)
            }
            Err(error) => {
                self.failure = Some((error.kind(), error.to_string()));
                Err(error)
            }
        }
    }

    fn read_inner(&mut self, loader: &mut TeacherFileLoader) -> io::Result<CheckedRecords> {
        check_input_cancelled(Some(&self.stop))?;
        // Limit each teacher to workers.len() blocks including the one being consumed.
        while loader.pending_checks.len() < self.workers.len() && loader.check_read_error.is_none()
        {
            let mut records = std::mem::take(&mut loader.checked_records);
            records.reserve(1024);
            for _ in 0..1024 {
                match loader.next_record_cancellable(Some(&self.stop)) {
                    Ok(Some(record)) => records.push_back((record, Ok(false))),
                    Ok(None) => break,
                    Err(error) => {
                        loader.check_read_error = Some(error);
                        break;
                    }
                }
            }
            check_input_cancelled(Some(&self.stop))?;
            if records.is_empty() {
                break;
            }
            let index = self.next_worker;
            self.next_worker = (index + 1) % self.workers.len();
            let worker = &mut self.workers[index];
            let (results, output) = mpsc::channel();
            if worker
                .input
                .as_ref()
                .expect("live check worker")
                .send(CheckJob { records, results })
                .is_err()
            {
                check_input_cancelled(Some(&self.stop))?;
                return Err(worker.stopped_error());
            }
            loader.pending_checks.push_back((index, output));
        }
        let Some((index, output)) = loader.pending_checks.pop_front() else {
            return Ok(CheckedRecords::new());
        };
        loop {
            check_input_cancelled(Some(&self.stop))?;
            match output.recv_timeout(Duration::from_millis(10)) {
                Ok(records) => {
                    check_input_cancelled(Some(&self.stop))?;
                    return Ok(records);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    check_input_cancelled(Some(&self.stop))?;
                    return Err(self.workers[index].stopped_error());
                }
            }
        }
    }
}

/// 教師 file (PSV / HCPE) を逐次読み、EOF で同 file を開き直して次 epoch とする stream
/// reader。`--score-drop-abs` の近似 skip (`|score| >= t` を捨てる) と空 file の
/// 無限ループ防止 (`MAX_BARREN_PASSES`) を内包する。bucket 計算は **行わない**
/// (decode-once 経路: bucket は呼び出し側 prefetch worker が `decode()` した
/// `ShogiBoard` から選択された [`BucketMode`] で求める)。
///
/// `next()` は常に「使える record」を返すか barren-error を返す (epoch は無限に
/// wrap するので「終わり」は無い)。
/// keep-rate / ply の間引きは王手判定結果の適用前に行い、bucket 判定用の識別情報は
/// shuffle を通して worker へ渡す。bucket の採否は返却後に worker が判定し、
/// bucket による全 drop も worker の完了時に検出する。
struct PsvEpochReader {
    check_pool: Option<Arc<Mutex<CheckPool>>>,
    path: PathBuf,
    paths: Vec<PathBuf>,
    record_bytes: u64,
    /// 1 epoch の byte range `[start_offset, end_offset)`。wrap 時に
    /// `TeacherFileLoader::new_range(path, start, end)` で再 open する。`new()`
    /// 経路では `(0, file_size)` で全体に等しい。
    start_offset: u64,
    end_offset: u64,
    loader: TeacherFileLoader,
    score_override: Option<ScoreOverrideReader>,
    skip_mask: Option<BitmapReader>,
    dual_label_psv: Option<DualLabelMode>,
    tree_sample_eval_only: bool,
    record_index: u64,
    epoch: u64,
    teacher: u16,
    sampling: crate::sampling::Sampling,
    bucket_sampling: Option<Arc<BucketSampling>>,
    sampling_counts: Arc<SamplingCounts>,
    score_drop_abs: Option<i32>,
    score_clamp_abs: Option<i16>,
    /// 直近の reopen 以降に実際に返した (= drop されなかった) position 数。
    pushed_this_epoch: u64,
    partial_epoch: bool,
    /// 1 epoch 丸ごと 0 push だった連続回数。
    barren_passes: u32,
    stop: Arc<AtomicBool>,
    /// テスト用: physical record 読み出し後の境界に制御した取消を注入する。
    #[cfg(test)]
    after_record: Option<Box<dyn FnMut() + Send>>,
    /// テスト用: EOF を観測してから次 epoch を開くまでの境界を制御する。
    #[cfg(test)]
    after_eof: Option<Box<dyn FnMut() + Send>>,
}

impl PsvEpochReader {
    /// `path` を `[start_offset, end_offset)` 範囲で epoch wrap させる reader。
    /// wrap 時の再 open も同 range で行う。範囲・alignment 検証はここでは行わず、
    /// `TeacherFileLoader::new_range` 内で検証する。dual-label は PSV の予約 field を
    /// 使うため HCPE とは組み合わせられない。
    fn new_range<'a>(
        paths: &[impl AsRef<Path>],
        start_offset: u64,
        end_offset: u64,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        options: impl Into<LabelOptions<'a>>,
    ) -> io::Result<Self> {
        let path = teacher_data_label(paths);
        let format = teacher_format(paths)?;
        let options = options.into();
        options.validate_format(format, &path)?;
        let score_source = options.score_source;
        let loader = TeacherFileLoader::new_range(paths, start_offset, end_offset)?;
        let (score_override, dual_label_psv) = match score_source {
            Some(ScoreSource::Sidecar { scores, mask }) => (
                Some(ScoreOverrideReader::new(paths, scores, mask, start_offset)?),
                None,
            ),
            Some(ScoreSource::DualLabel(mode)) => (None, Some(mode)),
            None => (None, None),
        };
        let record_bytes = format.record_bytes();
        Ok(Self {
            check_pool: None,
            path,
            paths: paths
                .iter()
                .map(|path| path.as_ref().to_path_buf())
                .collect(),
            record_bytes,
            start_offset,
            end_offset,
            loader,
            score_override,
            skip_mask: None,
            dual_label_psv,
            tree_sample_eval_only: options.tree_sample_eval_only,
            record_index: start_offset / record_bytes,
            epoch: 0,
            teacher: 0,
            sampling: Default::default(),
            bucket_sampling: None,
            sampling_counts: Arc::new(SamplingCounts::default()),
            score_drop_abs,
            score_clamp_abs,
            pushed_this_epoch: 0,
            partial_epoch: false,
            barren_passes: 0,
            stop: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            after_record: None,
            #[cfg(test)]
            after_eof: None,
        })
    }

    fn set_skip_mask(&mut self, path: &Path) -> io::Result<()> {
        self.skip_mask = Some(BitmapReader::new(
            path,
            "skip mask",
            &teacher_data_label(&self.paths),
            teacher_data_bytes(&self.paths)? / self.record_bytes,
            self.record_index,
        )?);
        Ok(())
    }

    fn seek_sidecars(&mut self) -> io::Result<()> {
        if let Some(scores) = &mut self.score_override {
            scores.seek_to(self.record_index)?;
        }
        if let Some(mask) = &mut self.skip_mask {
            mask.seek_to(self.record_index)?;
        }
        Ok(())
    }

    fn restore(&mut self, position: &TeacherPosition) -> io::Result<()> {
        let offset = position
            .next_record
            .checked_mul(self.record_bytes)
            .filter(|offset| *offset >= self.start_offset && *offset <= self.end_offset)
            .ok_or_else(|| io::Error::other("loader position exceeds training range"))?;
        self.loader = TeacherFileLoader::new_range(&self.paths, offset, self.end_offset)?;
        self.record_index = position.next_record;
        self.epoch = position.epoch;
        // A resumed suffix can be empty even when the full pass contained survivors.
        self.partial_epoch = (self.sampling.wld_skip.is_some()
            || self.sampling.decided_enabled()
            || self.skip_mask.is_some())
            && offset > self.start_offset;
        self.seek_sidecars()
    }

    fn configure_sampling(
        &mut self,
        sampling: crate::sampling::Sampling,
        keep_bucket: Option<Arc<crate::sampling::KeepBucketEvaluator>>,
    ) {
        self.bucket_sampling = sampling.bucket_keep_rates.as_ref().map(|rates| {
            Arc::new(BucketSampling {
                rate_bounds: rates
                    .iter()
                    .copied()
                    .fold((1.0_f64, 0.0_f64), |(lo, hi), rate| {
                        (lo.min(rate), hi.max(rate))
                    }),
                buckets: if keep_bucket.is_none() || sampling.monitor_keep_buckets {
                    (0..rates.len())
                        .map(|_| SamplingCounts::default())
                        .collect()
                } else {
                    Vec::new()
                },
                keep_bucket,
                sampling: sampling.clone(),
                counts: Arc::clone(&self.sampling_counts),
                progress: Mutex::new(BucketProgress::default()),
                #[cfg(test)]
                accepted: Mutex::new(Vec::new()),
            })
        });
        self.sampling = sampling;
    }

    /// 現在の epoch にある次の使える record を返す。physical EOF では reader を次
    /// epoch の先頭へ戻して `None` を返す。これにより window shuffle 側は epoch
    /// 境界を跨がず、末尾の partial window も独立して shuffle できる。
    fn next_in_epoch(&mut self) -> io::Result<Option<IdentifiedRecord>> {
        loop {
            self.check_cancelled()?;
            let (next, in_check) = if let Some(pool) = &self.check_pool {
                if self.loader.checked_records.is_empty() {
                    self.loader.checked_records = pool
                        .lock()
                        .expect("check pool mutex poisoned")
                        .read(&mut self.loader)?;
                }
                match self.loader.checked_records.pop_front() {
                    Some((record, checked)) => (Some(record), Some(checked)),
                    None => (None, None),
                }
            } else {
                (self.loader.next_record()?, None)
            };
            match next {
                Some(mut record) => {
                    let record_index = self.record_index;
                    self.record_index += 1;
                    let skip_by_mask = match &mut self.skip_mask {
                        Some(mask) => mask.bit(record_index)?,
                        None => false,
                    };
                    self.sampling_counts.read.fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    if let Some(after_record) = &mut self.after_record {
                        after_record();
                    }
                    // Check workers decode every read-ahead record, so a decode failure must
                    // surface even when the filters below would drop the record.
                    let in_check = in_check
                        .map(|result| {
                            result.map_err(|error| self.record_error(error, record_index))
                        })
                        .transpose()?;
                    // Sidecar indices are based on the complete data file. Applying the
                    // replacement before filtering matches a materialized variant.
                    if let Some(score_override) = &mut self.score_override {
                        score_override.apply(&mut record)?;
                    }
                    let tree_sample = if let TeacherRecord::Psv(psv) = &mut record {
                        LabelOptions {
                            score_source: None,
                            tree_sample_eval_only: self.tree_sample_eval_only,
                        }
                        .apply_tree_sample(
                            psv,
                            record_index,
                            &self.path,
                            false,
                        )?
                    } else {
                        false
                    };
                    if let Some(mode) = self.dual_label_psv {
                        let TeacherRecord::Psv(psv) = &mut record else {
                            return Err(dual_label_requires_psv(&self.path));
                        };
                        // Mixed dual-label teachers reject bit 1 even under --tree-sample-eval-only, which applies to all teachers.
                        mode.apply_with_tree_samples(
                            psv,
                            record_index,
                            &self.path,
                            self.tree_sample_eval_only && self.teacher == 0,
                        )?;
                    }
                    // `--score-drop-abs t` 指定時: `|score| >= t` を skip。
                    // i64 cast で `i16::MIN` の abs overflow を避ける。
                    if let Some(t) = self.score_drop_abs
                        && i64::from(record.score()).abs() >= i64::from(t)
                    {
                        continue;
                    }
                    if let Some(probability) = self
                        .sampling
                        .decided_probability(record.score(), tree_sample)
                    {
                        if matches!(record, TeacherRecord::Psv(psv) if self.sampling.min_ply.is_some_and(|min| psv.game_ply() <= min))
                            || !self.sampling.accepts(
                                u64::from(self.teacher),
                                self.epoch,
                                record_index,
                                self.sampling.keep_rate,
                            )
                        {
                            continue;
                        }
                        if !self
                            .sampling
                            .accepts_decided(self.epoch, record_index, probability)
                        {
                            self.sampling_counts
                                .decided_skipped
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        self.sampling_counts
                            .decided_kept
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    // `--score-clamp-abs c` 指定時: 生き残った position の score を
                    // `[-c, c]` に飽和させる。drop 判定の後に適用する (先に clamp
                    // すると `|score| >= drop` の詰み stamp が clamp されて drop を
                    // すり抜ける)。c >= 1 は TrainingConfig::validate が保証する
                    // ため `-c` は overflow しない。
                    if let Some(c) = self.score_clamp_abs {
                        record.set_score(record.score().clamp(-c, c));
                    }
                    let probability = if tree_sample {
                        self.sampling.tree_sample_accept
                    } else {
                        record.sampling_probability(&self.sampling)
                    };
                    if !self.sampling.accepts(
                        u64::from(self.teacher),
                        self.epoch,
                        record_index,
                        probability,
                    ) {
                        continue;
                    }
                    if let Some(wld_skip) = self.sampling.wld_skip
                        && let TeacherRecord::Psv(psv) = &record
                        && let Some(probability) = wld_skip.keep_probability(
                            psv.score(),
                            psv.game_result(),
                            psv.as_bytes()[39] & TREE_SAMPLE_PADDING_BIT != 0,
                        )
                    {
                        if !self
                            .sampling
                            .accepts_wld(self.epoch, record_index, probability)
                        {
                            self.sampling_counts
                                .wld_skipped
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        self.sampling_counts
                            .wld_kept
                            .fetch_add(1, Ordering::Relaxed);
                    }
                    if skip_by_mask {
                        self.sampling_counts
                            .skipped_by_mask
                            .fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if self.sampling.skip_in_check
                        && match in_check {
                            Some(result) => result,
                            None => shogi_features::threat::is_in_check(&record.decode()?),
                        }
                    {
                        self.sampling_counts
                            .skipped_in_check
                            .fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if let Some(sampling) = &self.bucket_sampling {
                        sampling.register(self.epoch);
                    } else {
                        self.sampling_counts.kept.fetch_add(1, Ordering::Relaxed);
                    }
                    self.pushed_this_epoch += 1;
                    return Ok(Some(IdentifiedRecord {
                        record,
                        teacher: self.teacher,
                        tree_sample,
                        epoch: self.epoch,
                        record_index,
                    }));
                }
                None => {
                    #[cfg(test)]
                    if let Some(after_eof) = &mut self.after_eof {
                        after_eof();
                    }
                    self.check_cancelled()?;
                    let full_pass = !self.partial_epoch;
                    if let Some(sampling) = &self.bucket_sampling {
                        sampling.close(self.epoch, full_pass)?;
                    }
                    if full_pass && self.pushed_this_epoch == 0 {
                        self.barren_passes += 1;
                        if self.barren_passes >= MAX_BARREN_PASSES {
                            return Err(io::Error::other(format!(
                                "data file {} range [{}, {}) yielded no usable positions over {} \
                                 full passes (empty range, or all positions filtered out by \
                                 training filters)",
                                self.path.display(),
                                self.start_offset,
                                self.end_offset,
                                self.barren_passes
                            )));
                        }
                    } else {
                        self.barren_passes = 0;
                    }
                    self.pushed_this_epoch = 0;
                    self.partial_epoch = false;
                    self.loader = TeacherFileLoader::new_range(
                        &self.paths,
                        self.start_offset,
                        self.end_offset,
                    )?;
                    self.epoch = self.epoch.wrapping_add(1);
                    self.record_index = self.start_offset / self.record_bytes;
                    self.seek_sidecars()?;
                    return Ok(None);
                }
            }
        }
    }

    fn record_error(&self, error: io::Error, mut index: u64) -> io::Error {
        for path in &self.paths {
            if let Ok(bytes) = teacher_file_bytes(path) {
                let records = bytes / self.record_bytes;
                if index < records {
                    return io::Error::new(
                        error.kind(),
                        format!(
                            "{}: record {} (line {}): {error}",
                            path.display(),
                            index,
                            index + 1
                        ),
                    );
                }
                index -= records;
            }
        }
        io::Error::new(error.kind(), format!("{}: {error}", self.path.display()))
    }

    fn check_cancelled(&self) -> io::Result<()> {
        if self.stop.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                format!("teacher input cancelled: {}", self.path.display()),
            ));
        }
        Ok(())
    }

    /// 次の使える record を返す。EOF なら file を開き直す (= 次 epoch)。空 file /
    /// 全 drop で `MAX_BARREN_PASSES` 周しても 0 件なら `io::Error` を返す。
    fn next(&mut self) -> io::Result<IdentifiedRecord> {
        loop {
            if let Some(record) = self.next_in_epoch()? {
                return Ok(record);
            }
        }
    }
}

pub(crate) fn dual_label_requires_psv(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "--dual-label-psv requires PSV input; HCPE has no second score label: {}",
            path.display()
        ),
    )
}

const MIB_BYTES: usize = 1024 * 1024;

pub(crate) fn shuffle_window_records(
    buffer_mib: usize,
    batch_size: usize,
) -> io::Result<Option<usize>> {
    if buffer_mib == 0 {
        return Ok(None);
    }
    let bytes = buffer_mib
        .checked_mul(MIB_BYTES)
        .ok_or_else(|| io::Error::other("teacher shuffle buffer size overflow"))?;
    let records = bytes / std::mem::size_of::<SourcedRecord>();
    let aligned = records / batch_size * batch_size;
    if aligned == 0 {
        return Err(io::Error::other(format!(
            "teacher shuffle buffer ({buffer_mib} MiB) is smaller than one raw batch ({} bytes)",
            batch_size * std::mem::size_of::<SourcedRecord>()
        )));
    }
    Ok(Some(aligned))
}

/// Small deterministic PRNG used for Fisher-Yates indices and teacher selection. Keeping this local avoids
/// coupling training-data order to the version or algorithm of an external RNG crate.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn shuffle_window<T>(values: &mut [T], seed: u64, epoch: u64, window: u64) {
    let mut rng = SplitMix64(
        seed ^ epoch.wrapping_mul(0xd6e8_feb8_6659_fd93)
            ^ window.wrapping_mul(0xa5a3_56e4_e27f_886d),
    );
    for i in (1..values.len()).rev() {
        values.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
}

trait EpochSource: Send + 'static {
    type Record: Copy + Send;
    fn next_in_epoch(&mut self) -> io::Result<Option<Self::Record>>;
    fn position(&self) -> TeacherPosition;
    fn shuffle_epoch(&self) -> u64 {
        self.position().epoch
    }
    fn stop_flag(&self) -> Arc<AtomicBool>;
    fn bucket_samplings(&self) -> Vec<Option<Arc<BucketSampling>>>;
}

impl EpochSource for PsvEpochReader {
    fn position(&self) -> TeacherPosition {
        TeacherPosition {
            epoch: self.epoch,
            next_record: self.record_index,
            ..Default::default()
        }
    }
    type Record = IdentifiedRecord;

    fn next_in_epoch(&mut self) -> io::Result<Option<Self::Record>> {
        PsvEpochReader::next_in_epoch(self)
    }

    fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    fn bucket_samplings(&self) -> Vec<Option<Arc<BucketSampling>>> {
        vec![self.bucket_sampling.clone()]
    }
}

#[derive(Clone, Copy)]
struct SourcedRecord {
    record: IdentifiedRecord,
}

impl SourcedRecord {
    fn source(&self) -> usize {
        usize::from(self.record.teacher)
    }
}

impl From<IdentifiedRecord> for SourcedRecord {
    fn from(record: IdentifiedRecord) -> Self {
        Self { record }
    }
}

struct MixedTeacherReader {
    sources: Vec<PsvEpochReader>,
    cumulative_rates: Vec<f64>,
    seed: u64,
    /// Next position in the combined stream, independent of each teacher's physical cursor.
    ordinal: u64,
}

impl MixedTeacherReader {
    fn new(main: PsvEpochReader, mixes: &[MixSource], seed: u64) -> io::Result<Self> {
        validate_mix_sources(mixes)?;
        let format = teacher_format(&main.paths)?;
        let mut sources = vec![main];
        let mut cumulative_rates = Vec::with_capacity(mixes.len());
        let mut total = 0.0;
        for mix in mixes {
            if TeacherFormat::for_path(&mix.path)? != format {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "mixed teacher {} must use the main teacher's {} format",
                        mix.path.display(),
                        format.name()
                    ),
                ));
            }
            let main = &sources[0];
            let score_drop_abs = mix.score_drop_abs.or(main.score_drop_abs);
            let score_clamp_abs = mix.score_clamp_abs.or(main.score_clamp_abs);
            if mix.score_drop_abs.is_some() || mix.score_clamp_abs.is_some() {
                validate_score_limits(score_drop_abs, score_clamp_abs).map_err(|error| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("mixed teacher {}: {error}", mix.path.display()),
                    )
                })?;
            }
            let mut reader = PsvEpochReader::new_range(
                &[&mix.path],
                0,
                teacher_data_bytes(&[&mix.path])?,
                score_drop_abs,
                score_clamp_abs,
                LabelOptions {
                    score_source: mix.score_source(),
                    tree_sample_eval_only: main.tree_sample_eval_only,
                },
            )?;
            reader.check_pool = main.check_pool.clone();
            reader.stop = Arc::clone(&main.stop);
            reader.teacher = u16::try_from(sources.len())
                .map_err(|_| io::Error::other("too many mixed teachers (maximum 65535)"))?;
            let sampling = match mix.keep_rate {
                Some(keep_rate) => crate::sampling::Sampling {
                    skip_in_check: main.sampling.skip_in_check,
                    keep_rate,
                    skip_seed: main.sampling.skip_seed,
                    tree_sample_accept: main.sampling.tree_sample_accept,
                    log_enabled: main.sampling.log_enabled,
                    ..Default::default()
                },
                None => crate::sampling::Sampling {
                    decided_score: None,
                    decided_accept: None,
                    wld_skip: None,
                    ..main.sampling.clone()
                },
            };
            let keep_bucket = main
                .bucket_sampling
                .as_ref()
                .and_then(|sampling| sampling.keep_bucket.clone());
            reader.configure_sampling(sampling, keep_bucket);
            sources.push(reader);
            total += mix.rate;
            cumulative_rates.push(total);
        }
        Ok(Self {
            sources,
            cumulative_rates,
            seed,
            ordinal: 0,
        })
    }

    fn next(&mut self) -> io::Result<SourcedRecord> {
        // A domain-separated counter hash makes selection reproducible without RNG state.
        let hash = SplitMix64(
            self.seed ^ 0x6d69_782d_7465_6163 ^ self.ordinal.wrapping_mul(0x9e37_79b9_7f4a_7c15),
        )
        .next();
        let draw = (hash >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        let source = self
            .cumulative_rates
            .iter()
            .position(|&rate| draw < rate)
            .map_or(0, |i| i + 1);
        let record = self.sources[source].next()?;
        self.ordinal = self.ordinal.wrapping_add(1);
        Ok(SourcedRecord { record })
    }
}

impl EpochSource for MixedTeacherReader {
    fn shuffle_epoch(&self) -> u64 {
        0
    }
    fn position(&self) -> TeacherPosition {
        TeacherPosition {
            mixes: self.sources[1..]
                .iter()
                .map(EpochSource::position)
                .collect(),
            ordinal: self.ordinal,
            ..self.sources[0].position()
        }
    }
    type Record = SourcedRecord;

    fn next_in_epoch(&mut self) -> io::Result<Option<Self::Record>> {
        self.next().map(Some)
    }

    fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.sources[0].stop)
    }

    fn bucket_samplings(&self) -> Vec<Option<Arc<BucketSampling>>> {
        self.sources
            .iter()
            .map(|s| s.bucket_sampling.clone())
            .collect()
    }
}

struct PsvWindow<R> {
    position: TeacherPosition,
    records: Vec<R>,
    next: usize,
}

/// Two-window producer/consumer reader. The producer fills the next window of raw teacher
/// records while the decode workers consume the current one. `window_records` is per window, so
/// resident capacity is approximately `2 * window_records * size_of::<R>()` bytes.
struct WindowedPsvReader<R = IdentifiedRecord> {
    ready_rx: mpsc::Receiver<io::Result<PsvWindow<R>>>,
    empty_tx: Option<mpsc::Sender<Vec<R>>>,
    current: Option<PsvWindow<R>>,
    replay_pending: bool,
    stop: Arc<AtomicBool>,
    producer: Option<thread::JoinHandle<()>>,
    bucket_samplings: Vec<Option<Arc<BucketSampling>>>,
    /// 後続 caller にも producer の詳細な失敗理由を返す。
    failure: Option<String>,
}

impl<R: Copy + Send + Into<SourcedRecord> + 'static> WindowedPsvReader<R> {
    #[cfg(test)]
    fn spawn(
        source: impl EpochSource<Record = R>,
        window_records: usize,
        shuffle: bool,
        seed: u64,
    ) -> Self {
        Self::spawn_at(source, window_records, shuffle, seed, 0)
    }

    fn spawn_at(
        mut source: impl EpochSource<Record = R>,
        window_records: usize,
        shuffle: bool,
        seed: u64,
        first_window: u64,
    ) -> Self {
        let (ready_tx, ready_rx) = mpsc::channel();
        let (empty_tx, empty_rx) = mpsc::channel::<Vec<R>>();
        let bucket_samplings = source.bucket_samplings();
        let stop = source.stop_flag();
        let producer_stop = Arc::clone(&stop);
        let producer = thread::spawn(move || {
            let mut allocated = 0usize;
            let mut spare = None;
            let mut epoch = source.shuffle_epoch();
            let mut window = first_window;
            loop {
                if producer_stop.load(Ordering::Relaxed) {
                    break;
                }
                let mut records = if let Some(records) = spare.take() {
                    records
                } else if allocated < 2 {
                    allocated += 1;
                    let mut records = Vec::new();
                    if let Err(e) = records.try_reserve_exact(window_records) {
                        let _ = ready_tx.send(Err(io::Error::other(format!(
                            "failed to allocate teacher shuffle window for {window_records} records: {e}"
                        ))));
                        return;
                    }
                    records
                } else {
                    loop {
                        match empty_rx.recv_timeout(Duration::from_millis(100)) {
                            Ok(records) => break records,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if producer_stop.load(Ordering::Relaxed) {
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
                };
                records.clear();
                let position = TeacherPosition {
                    window_index: Some(window),
                    window_offset: 0,
                    ..source.position()
                };
                let mut reached_epoch_end = false;
                while records.len() < window_records {
                    if producer_stop.load(Ordering::Relaxed) {
                        return;
                    }
                    match source.next_in_epoch() {
                        Ok(Some(record)) => records.push(record),
                        Ok(None) => {
                            reached_epoch_end = true;
                            break;
                        }
                        Err(e) => {
                            if !producer_stop.load(Ordering::Relaxed) {
                                let _ = ready_tx.send(Err(e));
                            }
                            return;
                        }
                    }
                }
                if records.is_empty() {
                    if reached_epoch_end {
                        epoch = epoch.wrapping_add(1);
                        window = 0;
                    }
                    spare = Some(records);
                    continue;
                }
                if shuffle {
                    shuffle_window(&mut records, seed, epoch, window);
                }
                if ready_tx
                    .send(Ok(PsvWindow {
                        position,
                        records,
                        next: 0,
                    }))
                    .is_err()
                {
                    return;
                }
                window = window.wrapping_add(1);
                if reached_epoch_end {
                    epoch = epoch.wrapping_add(1);
                    window = 0;
                }
            }
        });
        Self {
            ready_rx,
            bucket_samplings,
            empty_tx: Some(empty_tx),
            current: None,
            replay_pending: false,
            stop,
            producer: Some(producer),
            failure: None,
        }
    }

    fn position(&self) -> TeacherPosition {
        self.current
            .as_ref()
            .map(|w| TeacherPosition {
                window_offset: w.next,
                ..w.position.clone()
            })
            .unwrap_or_default()
    }

    fn restore_window(&mut self, position: &TeacherPosition) -> io::Result<()> {
        let mut window = self
            .ready_rx
            .recv()
            .map_err(|_| io::Error::other("teacher window producer stopped during resume"))??;
        if window.position
            != (TeacherPosition {
                window_offset: 0,
                bucket_skip: 0,
                ..position.clone()
            })
            || position.window_offset > window.records.len()
        {
            return Err(io::Error::other("invalid teacher window position"));
        }
        window.next = position.window_offset;
        self.current = Some(window);
        self.replay_pending = true;
        Ok(())
    }

    fn replay_sampling(
        &mut self,
        bucket_mode: BucketMode,
        num_buckets: usize,
        decode: impl Fn(&SourcedRecord) -> io::Result<ShogiBoard>,
    ) -> io::Result<()> {
        if !self.replay_pending {
            return Ok(());
        }
        self.replay_pending = false;
        let Some(main) = &self.bucket_samplings[0] else {
            return Ok(());
        };
        let window = self.current.as_ref().expect("restored window");
        // Regenerated prefix candidates must leave the epoch's pending count before new reads.
        for record in &window.records[..window.next] {
            let record: SourcedRecord = (*record).into();
            if main.keep_bucket.is_some() {
                BucketSampling::sample_independent_and_decode(
                    &self.bucket_samplings,
                    &record,
                    || decode(&record),
                )?;
            } else {
                let board = decode(&record)?;
                BucketSampling::finish_candidate(
                    &self.bucket_samplings,
                    &record,
                    bucket_mode.bucket_board(&board, num_buckets),
                )?;
            }
        }
        Ok(())
    }

    fn next(&mut self) -> io::Result<R> {
        if let Some(msg) = &self.failure {
            return Err(io::Error::other(msg.clone()));
        }
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "PSV input cancelled",
                ));
            }
            if let Some(window) = &mut self.current
                && window.next < window.records.len()
            {
                let value = window.records[window.next];
                window.next += 1;
                return Ok(value);
            }
            if let Some(old) = self.current.take()
                && self
                    .empty_tx
                    .as_ref()
                    .is_some_and(|tx| tx.send(old.records).is_err())
            {
                // producer 終了済み。queue 済みの詳細エラーを下の recv で表面化させる。
                self.empty_tx = None;
            }
            match self.ready_rx.recv() {
                Ok(Ok(window)) => self.current = Some(window),
                Ok(Err(e)) => {
                    self.failure = Some(e.to_string());
                    return Err(e);
                }
                Err(_) => {
                    let msg = "PSV window producer stopped".to_string();
                    self.failure = Some(msg.clone());
                    return Err(io::Error::other(msg));
                }
            }
        }
    }
}

impl<R> Drop for WindowedPsvReader<R> {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.empty_tx.take();
        if let Some(producer) = self.producer.take() {
            let _ = producer.join();
        }
    }
}

enum TrainingPsvReader {
    Direct(Box<PsvEpochReader>),
    Windowed(WindowedPsvReader),
    Mixed(Box<MixedTeacherReader>),
    MixedWindowed(WindowedPsvReader<SourcedRecord>, usize),
}

impl TrainingPsvReader {
    fn replay_sampling(&mut self, bucket_mode: BucketMode, num_buckets: usize) -> io::Result<()> {
        let decode = |record: &SourcedRecord| record.record.decode();
        match self {
            Self::Windowed(reader) => reader.replay_sampling(bucket_mode, num_buckets, decode),
            Self::MixedWindowed(reader, _) => {
                reader.replay_sampling(bucket_mode, num_buckets, decode)
            }
            _ => Ok(()),
        }
    }

    fn bucket_samplings(&self) -> Vec<Option<Arc<BucketSampling>>> {
        match self {
            Self::Direct(reader) => reader.bucket_samplings(),
            Self::Windowed(reader) => reader.bucket_samplings.clone(),
            Self::Mixed(reader) => reader.bucket_samplings(),
            Self::MixedWindowed(reader, _) => reader.bucket_samplings.clone(),
        }
    }

    fn next(&mut self) -> io::Result<SourcedRecord> {
        match self {
            Self::Direct(reader) => reader.next().map(|record| SourcedRecord { record }),
            Self::Windowed(reader) => reader.next().map(|record| SourcedRecord { record }),
            Self::Mixed(reader) => reader.next(),
            Self::MixedWindowed(reader, _) => reader.next(),
        }
    }

    fn teacher_count(&self) -> usize {
        match self {
            Self::Direct(_) | Self::Windowed(_) => 0,
            Self::Mixed(reader) => reader.sources.len(),
            Self::MixedWindowed(_, count) => *count,
        }
    }

    fn position(&self) -> TeacherPosition {
        match self {
            Self::Direct(r) => TeacherPosition {
                epoch: r.epoch,
                next_record: r.record_index,
                ..TeacherPosition::default()
            },
            Self::Mixed(r) => r.position(),
            Self::MixedWindowed(r, _) => r.position(),
            Self::Windowed(r) => r
                .current
                .as_ref()
                .map(|w| TeacherPosition {
                    window_offset: w.next,
                    ..w.position.clone()
                })
                .unwrap_or_default(),
        }
    }

    /// reader の Mutex を取らずに、Drop から direct / windowed 入力を止める flag。
    fn stop_flag(&self) -> Arc<AtomicBool> {
        match self {
            Self::Direct(reader) => Arc::clone(&reader.stop),
            Self::Windowed(reader) => Arc::clone(&reader.stop),
            Self::Mixed(reader) => reader.stop_flag(),
            Self::MixedWindowed(reader, _) => Arc::clone(&reader.stop),
        }
    }
}

// =============================================================================
// BucketedPrefetchedLoader — bucket-aware / 並列パース / decode-once /
//                            ring-buffer return path
// =============================================================================

/// 完成 batch のチャネル容量 (worker が main をどれだけ先読みするか) を
/// `--threads` から決める係数 + 下限。
fn prefetch_depth_for(num_workers: usize) -> usize {
    (2 * num_workers).max(2)
}

/// 1 個の prefetch worker が消費 / 生成する単位。`(buffers, buckets)` を ring で
/// 回す。`buffers` は `reset()` 再利用、`buckets` は `clear()` 再利用。
type BatchSlot = (Batch, Vec<i32>);

struct DecodedChunk {
    before: TeacherPosition,
    after: TeacherPosition,
    sources: Vec<usize>,
    slot: BatchSlot,
}

struct BucketAssembly {
    chunk: Option<DecodedChunk>,
    offset: usize,
    resume_skip: usize,
    outputs: Mutex<Vec<BatchSlot>>,
    batch_size: usize,
    feature_set: FeatureSetSpec,
    teacher_count: usize,
    packed: Option<Arc<dyn IndexAllocator>>,
}

/// 共有 reader (`PsvEpochReader`) を `--threads` 本の worker で読み、各 worker が
/// 「PSV パース + feature sparse 抽出 + position bucket 計算」を
/// `decode()` **1 回** で済ませて main thread に `(Batch, buckets)` を渡す
/// prefetch loader。
///
/// ## 設計
///
/// - **decode-once**: worker は `psv.decode()` した `ShogiBoard` を
///   `Batch::push_decoded` (feature 抽出) と [`BucketMode::bucket_board`] の両方に
///   渡す。王手除外が有効な場合は判定用 pool でも別途 decode する。
/// - **並列パース**: worker は短い critical section (共有 reader を lock して
///   `batch_size` 件の生 record を自前 scratch `Vec` に詰める) の
///   外で decode + 特徴抽出を並列に行う。windowed reader では窓境界で lock 保持の
///   まま次窓完成を待ち得る (`Drop` は共通 stop flag で先に入力を止める)。`FeatureSetSpec` は
///   `Copy` の値型で、bucket mode も read-only なので thread 間共有できる。
/// - **buffer reuse**: worker の塊は `prefetch_depth + num_workers + 1` 個の
///   pool から借り、消費後に返す。bucket 間引き時は組み立て用 batch を別の pool で
///   再利用し、[`BucketedPrefetchedLoader::recycle`] は消費済み出力をそこへ返す。
/// - **読み位置**: bucket 間引き時は生 record の塊を番号順に詰め直し、
///   一部だけ使った塊の開始位置と既使用の採用局面数から再開する。
/// - **error 伝搬**: reader・decode・特徴抽出の失敗は result channel で通知し、
///   未着の batch 番号を待っている main もエラーで停止する。
/// - **終了**: main が `BucketedPrefetchedLoader` を drop すると [`Drop`] impl が
///   まず result/pool 両 channel endpoint を落として全 worker を unblock させ、
///   その後 worker thread を join する (close-then-join、詳細は `Drop` の doc)。
pub struct BucketedPrefetchedLoader {
    /// decode 済みの塊と再開位置を worker → main で渡す。
    /// `Drop` で `.take()` して先に落とすため `Option`。
    result_rx: Option<mpsc::Receiver<io::Result<(u64, DecodedChunk)>>>,
    pending: BTreeMap<u64, DecodedChunk>,
    assembly: Option<BucketAssembly>,
    next_sequence: u64,
    ordered: bool,
    position: TeacherPosition,
    sampling_counts: Vec<Arc<SamplingCounts>>,
    bucket_samplings: Vec<Option<Arc<BucketSampling>>>,
    /// 消費済みの塊の buffer を main → worker で返す。
    /// `Drop` で `.take()` して先に落とすため `Option`。
    pool_tx: Option<mpsc::SyncSender<BatchSlot>>,
    /// `--monitor-active-features` 時のみ `Some`。全 worker が共有する実 active
    /// feature 数の histogram (長さ `feature_set.max_active() + 1`、bin `k` =
    /// 実 active 数がちょうど `k` だった position 数の累積)。worker は自身の
    /// batch-local histogram を batch 単位でここに flush する (1 position ごとの
    /// lock を避ける)。`None` なら計装なし。
    active_hist: Option<Arc<Mutex<Vec<u64>>>>,
    /// worker thread handle (`Drop` で join する)。
    handles: Vec<thread::JoinHandle<()>>,
    /// Drop が reader lock を取らずに、filtered scan と epoch reopen を止める flag。
    stop: Arc<AtomicBool>,
    /// テスト用: Drop の stop 設定と scan の再開を channel で同期する。
    #[cfg(test)]
    after_stop: Option<Box<dyn FnMut() + Send>>,
}

/// Input and decode settings for a bucketed training loader.
pub struct BucketedLoaderOptions<'a> {
    pub sampling: crate::sampling::Sampling,
    pub batch_size: usize,
    pub score_drop_abs: Option<i32>,
    pub score_clamp_abs: Option<i16>,
    pub num_workers: usize,
    pub bucket_mode: BucketMode,
    pub feature_set: FeatureSetSpec,
    pub compute_bucket: bool,
    pub num_buckets: usize,
    pub train_end_offset: u64,
    pub monitor_active: bool,
    pub labels: LabelOptions<'a>,
    pub skip_mask: Option<&'a Path>,
    pub teacher_shuffle_buffer_mib: usize,
    pub teacher_shuffle: bool,
    pub teacher_shuffle_seed: u64,
}

impl BucketedPrefetchedLoader {
    /// `path` の PSV を `num_workers` 本の worker で読み込む。各 batch は
    /// `batch_size` 件の有効 position を持つ (epoch wrap するので末尾 partial は
    /// 出ない)。`score_drop_abs` が `Some(t)` なら `|score| >= t` を skip。
    /// `score_clamp_abs` が `Some(c)` なら drop を生き残った position の score を
    /// `[-c, c]` に飽和させる (`--score-clamp-abs`)。
    /// `bucket_mode` は output bucket の算出方式。`ProgressKpAbs` / `ProgressKpAbsQ16` の重みは
    /// process-global なので呼び出し前に `ShogiProgressKPAbs::load_from_bin` 済で
    /// あること、未ロードなら全 bucket 4。`KingRank9` は外部重みを参照しない。
    /// `feature_set` は sparse index 化に使う feature set spec で、全 worker が共有する。
    /// `num_buckets` は progress mode の bucket 数。`compute_bucket = false` (Simple アーキ) では bucket
    /// 計算自体が skip されるが、worker 側 assertion (`num_buckets >= 1`) は常に
    /// 評価する。
    /// `train_end_offset` は training stream の上限 byte offset (`[0, train_end_offset)`
    /// が training に使われる)。file 全体を使うときは file size をそのまま渡す。
    /// 同 file 内に held-out tail を残す経路 (`--test-tail-positions`) で
    /// `file_size - N * record_bytes` を渡し、training が tail に踏み込まない
    /// ようにするのが主用途。`train_end_offset` は入力形式の record 長
    /// ([`TeacherFormat::record_bytes`]) の倍数でなければならず、違反は loader の
    /// open 時に error になる。
    /// `monitor_active` が `true` のとき、各 position の実 active feature 数を
    /// histogram (`feature_set.max_active() + 1` bins) に集計し [`Self::active_histogram_snapshot`]
    /// で参照できるようにする (`--monitor-active-features`)。`false` では histogram
    /// を確保せず worker のホットパスに計装コードを一切通さない。
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        path: &Path,
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        num_workers: usize,
        bucket_mode: impl Into<BucketMode>,
        feature_set: FeatureSetSpec,
        compute_bucket: bool,
        num_buckets: usize,
        train_end_offset: u64,
        monitor_active: bool,
    ) -> io::Result<Self> {
        Self::spawn_with_score_sources(
            &[path],
            batch_size,
            score_drop_abs,
            score_clamp_abs,
            num_workers,
            bucket_mode,
            feature_set,
            compute_bucket,
            num_buckets,
            train_end_offset,
            monitor_active,
            None,
            0,
            false,
            0,
            Default::default(),
        )
    }

    /// Spawns a loader with explicit score sources and stateless training sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_score_sources<'a>(
        paths: &[impl AsRef<Path>],
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        num_workers: usize,
        bucket_mode: impl Into<BucketMode>,
        feature_set: FeatureSetSpec,
        compute_bucket: bool,
        num_buckets: usize,
        train_end_offset: u64,
        monitor_active: bool,
        options: impl Into<LabelOptions<'a>>,
        teacher_shuffle_buffer_mib: usize,
        teacher_shuffle: bool,
        teacher_shuffle_seed: u64,
        sampling: crate::sampling::Sampling,
    ) -> io::Result<Self> {
        Self::spawn_with_mixing(
            paths,
            BucketedLoaderOptions {
                sampling,
                batch_size,
                score_drop_abs,
                score_clamp_abs,
                num_workers,
                bucket_mode: bucket_mode.into(),
                feature_set,
                compute_bucket,
                num_buckets,
                train_end_offset,
                monitor_active,
                labels: options.into(),
                skip_mask: None,
                teacher_shuffle_buffer_mib,
                teacher_shuffle,
                teacher_shuffle_seed,
            },
            &[],
            0,
        )
    }

    /// Spawns a loader that mixes independent teachers before optional window shuffling.
    pub fn spawn_with_mixing(
        paths: &[impl AsRef<Path>],
        options: BucketedLoaderOptions<'_>,
        mixes: &[MixSource],
        mix_seed: u64,
    ) -> io::Result<Self> {
        let mut loader = Self::spawn_mixed_resumable(paths, options, mixes, mix_seed, None)?;
        loader.ordered = loader.assembly.is_some();
        Ok(loader)
    }

    pub fn spawn_mixed_resumable(
        paths: &[impl AsRef<Path>],
        options: BucketedLoaderOptions<'_>,
        mixes: &[MixSource],
        mix_seed: u64,
        resume: Option<&TeacherPosition>,
    ) -> io::Result<Self> {
        let keep_bucket = options
            .sampling
            .prepare_keep_bucket()?
            .map(|prepared| prepared.evaluator);
        Self::spawn_with_prepared_sampling(
            paths,
            options,
            mixes,
            mix_seed,
            resume,
            keep_bucket,
            None,
        )
    }

    /// Like [`Self::spawn_mixed_resumable`], but workers write the feature indices of each batch
    /// in packed form into buffers from `packed`.
    pub fn spawn_packed_resumable(
        paths: &[impl AsRef<Path>],
        options: BucketedLoaderOptions<'_>,
        mixes: &[MixSource],
        mix_seed: u64,
        resume: Option<&TeacherPosition>,
        packed: Arc<dyn IndexAllocator>,
    ) -> io::Result<Self> {
        let keep_bucket = options
            .sampling
            .prepare_keep_bucket()?
            .map(|prepared| prepared.evaluator);
        Self::spawn_with_prepared_sampling(
            paths,
            options,
            mixes,
            mix_seed,
            resume,
            keep_bucket,
            Some(packed),
        )
    }

    pub(crate) fn spawn_with_prepared_sampling(
        paths: &[impl AsRef<Path>],
        options: BucketedLoaderOptions<'_>,
        mixes: &[MixSource],
        mix_seed: u64,
        resume: Option<&TeacherPosition>,
        keep_bucket: Option<crate::sampling::KeepBucketEvaluator>,
        packed: Option<Arc<dyn IndexAllocator>>,
    ) -> io::Result<Self> {
        let BucketedLoaderOptions {
            sampling,
            batch_size,
            score_drop_abs,
            score_clamp_abs,
            num_workers,
            bucket_mode,
            feature_set,
            compute_bucket,
            num_buckets,
            train_end_offset,
            monitor_active,
            labels,
            skip_mask,
            teacher_shuffle_buffer_mib,
            teacher_shuffle,
            teacher_shuffle_seed,
        } = options;
        assert!(
            num_buckets >= 1,
            "BucketedPrefetchedLoader requires num_buckets >= 1"
        );
        assert!(batch_size >= 1, "batch_size must be >= 1");
        sampling.validate(
            teacher_format(paths)? == TeacherFormat::Psv,
            compute_bucket,
            num_buckets,
        )?;
        let mut source = PsvEpochReader::new_range(
            paths,
            0,
            train_end_offset,
            score_drop_abs,
            score_clamp_abs,
            labels,
        )?;
        if let Some(path) = skip_mask {
            source.set_skip_mask(path)?;
        }
        if sampling.skip_in_check {
            source.check_pool = Some(Arc::new(Mutex::new(CheckPool::new(
                num_workers,
                Arc::clone(&source.stop),
            )?)));
        }
        source.configure_sampling(sampling, keep_bucket.map(Arc::new));
        if let Some(position) = resume {
            if position.mixes.len() != mixes.len() {
                return Err(io::Error::other("loader mixed teacher count differs"));
            }
            if teacher_shuffle_buffer_mib == 0
                && (position.window_index.is_some() || position.window_offset != 0)
            {
                return Err(io::Error::other(
                    "window position cannot resume a direct input stream",
                ));
            }
            source.restore(position)?;
        }
        let mut counts = vec![Arc::clone(&source.sampling_counts)];
        let window_records = shuffle_window_records(teacher_shuffle_buffer_mib, batch_size)?;
        let mut reader = if mixes.is_empty() {
            match window_records {
                Some(window_records) => TrainingPsvReader::Windowed(WindowedPsvReader::spawn_at(
                    source,
                    window_records,
                    teacher_shuffle,
                    teacher_shuffle_seed,
                    resume.and_then(|p| p.window_index).unwrap_or(0),
                )),
                None => TrainingPsvReader::Direct(Box::new(source)),
            }
        } else {
            let mut mixed = MixedTeacherReader::new(source, mixes, mix_seed)?;
            if let Some(position) = resume {
                mixed.ordinal = position.ordinal;
                for (reader, cursor) in mixed.sources[1..].iter_mut().zip(&position.mixes) {
                    reader.restore(cursor)?;
                }
            }
            counts = mixed
                .sources
                .iter()
                .map(|s| Arc::clone(&s.sampling_counts))
                .collect();
            match window_records {
                Some(window_records) => TrainingPsvReader::MixedWindowed(
                    WindowedPsvReader::spawn_at(
                        mixed,
                        window_records,
                        teacher_shuffle,
                        teacher_shuffle_seed,
                        resume.and_then(|p| p.window_index).unwrap_or(0),
                    ),
                    mixes.len() + 1,
                ),
                None => TrainingPsvReader::Mixed(Box::new(mixed)),
            }
        };
        if let Some(position) = resume {
            match &mut reader {
                TrainingPsvReader::Windowed(r) => r.restore_window(position)?,
                TrainingPsvReader::MixedWindowed(r, _) => r.restore_window(position)?,
                _ => {}
            }
        }
        let mut loader = Self::spawn_with_reader(
            batch_size,
            num_workers,
            bucket_mode,
            feature_set,
            compute_bucket,
            num_buckets,
            monitor_active,
            reader,
            &teacher_data_label(paths),
            packed,
        )?;
        loader.sampling_counts = counts;
        loader.position = resume.cloned().unwrap_or_default();
        if let Some(assembly) = &mut loader.assembly {
            assembly.resume_skip = resume.map_or(0, |p| p.bucket_skip);
        }
        Ok(loader)
    }

    /// Start decode workers for an already configured reader. `data_path` is used only in
    /// error messages.
    #[allow(clippy::too_many_arguments)]
    fn spawn_with_reader(
        batch_size: usize,
        num_workers: usize,
        bucket_mode: BucketMode,
        feature_set: FeatureSetSpec,
        compute_bucket: bool,
        num_buckets: usize,
        monitor_active: bool,
        reader: TrainingPsvReader,
        data_path: &Path,
        packed: Option<Arc<dyn IndexAllocator>>,
    ) -> io::Result<Self> {
        let num_workers = num_workers.max(1);
        let data_path: Arc<Path> = Arc::from(data_path);
        let prefetch_depth = prefetch_depth_for(num_workers);
        // pool は「同時に out できる最大数」を満たす容量にして recycle が絶対に
        // block しないようにする: result channel に最大 prefetch_depth、各 worker
        // が最大 1、main が最大 1。
        let n_slots = prefetch_depth + num_workers + 1;
        let bucket_samplings = reader.bucket_samplings();
        let bucket_filter = bucket_samplings.iter().any(Option::is_some);
        let independent_sampling = bucket_samplings[0]
            .as_ref()
            .is_some_and(|sampling| sampling.keep_bucket.is_some());
        let stop = reader.stop_flag();
        let teacher_count = reader.teacher_count();
        let reader = Arc::new(Mutex::new((reader, 0u64)));
        let active_hist: Option<Arc<Mutex<Vec<u64>>>> = if monitor_active {
            Some(Arc::new(Mutex::new(vec![
                0u64;
                feature_set.max_active() + 1
            ])))
        } else {
            None
        };

        let (result_tx, result_rx) =
            mpsc::sync_channel::<io::Result<(u64, DecodedChunk)>>(prefetch_depth);
        let (pool_tx, pool_rx) = mpsc::sync_channel::<BatchSlot>(n_slots);
        // With a bucket filter the chunks are only regrouped on the host, so the allocator's
        // memory is kept for the regrouped batches.
        let chunk_indices: Option<Arc<dyn IndexAllocator>> = match &packed {
            Some(_) if bucket_filter => Some(Arc::new(PageableIndices)),
            other => other.clone(),
        };
        for _ in 0..n_slots {
            let slot = (
                Batch::for_loader(batch_size, feature_set, chunk_indices.as_ref())?,
                Vec::with_capacity(batch_size),
            );
            pool_tx
                .send(slot)
                .expect("pool channel has capacity for the initial slots");
        }
        let pool_rx = Arc::new(Mutex::new(pool_rx));

        let mut handles = Vec::with_capacity(num_workers);
        for _ in 0..num_workers {
            let reader = Arc::clone(&reader);
            let pool_rx = Arc::clone(&pool_rx);
            let result_tx = result_tx.clone();
            let active_hist = active_hist.clone();
            let bucket_samplings = bucket_samplings.clone();
            let worker_stop = Arc::clone(&stop);
            let data_path = Arc::clone(&data_path);
            let handle = thread::spawn(move || {
                // 各 worker 専有の生 record scratch (iteration をまたいで reuse)。
                let mut scratch: Vec<SourcedRecord> = Vec::with_capacity(batch_size);
                // batch-local な active-feature histogram (計装 on のときだけ確保)。
                // batch 末に共有 `active_hist` へ一括加算 → 1 position ごとの lock を
                // 避ける。
                let mut local_hist: Option<Vec<u64>> = active_hist
                    .as_ref()
                    .map(|_| vec![0u64; feature_set.max_active() + 1]);
                loop {
                    // 空の batch slot を pool から借りる。
                    let (mut batch, mut buckets) = {
                        let rx = pool_rx.lock().expect("pool_rx mutex poisoned");
                        match rx.recv() {
                            Ok(slot) => slot,
                            Err(_) => break, // main が pool_tx を全て drop → 終了
                        }
                    };
                    batch.reset();
                    batch.teacher_counts.resize(teacher_count, 0);
                    buckets.clear();

                    // 短い critical section: 共有 reader から batch_size 件を
                    // scratch に詰める。王手判定は専用 pool の結果を入力順に消費する。
                    let (sequence, mut before, position);
                    {
                        let mut guard = reader.lock().expect("reader mutex poisoned");
                        let (rdr, counter) = &mut *guard;
                        sequence = *counter;
                        *counter += 1;
                        scratch.clear();
                        before = if bucket_filter {
                            rdr.position()
                        } else {
                            TeacherPosition::default()
                        };
                        let mut failed = rdr.replay_sampling(bucket_mode, num_buckets).err();
                        for _ in 0..batch_size {
                            if failed.is_some() {
                                break;
                            }
                            match rdr.next() {
                                Ok(record) => {
                                    if bucket_filter
                                        && scratch.is_empty()
                                        && before.window_index.is_none()
                                    {
                                        // The first window exposes its physical cursor after its first read.
                                        let current = rdr.position();
                                        if current.window_index.is_some() {
                                            before = TeacherPosition {
                                                window_offset: current.window_offset - 1,
                                                ..current
                                            };
                                        }
                                    }
                                    scratch.push(record);
                                }
                                Err(e) => {
                                    failed = Some(e);
                                    break;
                                }
                            }
                        }
                        position = rdr.position();
                        drop(guard);
                        if let Some(e) = failed {
                            if worker_stop.load(Ordering::Relaxed) {
                                return;
                            }
                            let _ = result_tx.send(Err(io::Error::new(
                                e.kind(),
                                format!("decode chunk {sequence}: {e}"),
                            )));
                            return;
                        }
                    }

                    // decode-once: ShogiBoard を feature 抽出 + (compute_bucket=true
                    // のとき) position bucket の両方に使う。`compute_bucket=false`
                    // (Simple アーキ) では bucket mode ごとの per-position 計算を skip し worker CPU を
                    // 軽くする。Simple backend は `bucket_idx` を参照しない契約。
                    let mut failure: Option<io::Error> = None;
                    let mut sources = Vec::new();
                    for record in scratch.iter().copied() {
                        if worker_stop.load(Ordering::Relaxed) {
                            return;
                        }
                        let decode = || {
                            record.record.decode().map_err(|e| {
                                io::Error::new(
                                    e.kind(),
                                    format!("corrupt record in {}: {e}", data_path.display()),
                                )
                            })
                        };
                        let board = if independent_sampling {
                            match BucketSampling::sample_independent_and_decode(
                                &bucket_samplings,
                                &record,
                                decode,
                            ) {
                                Ok(Some(board)) => board,
                                Ok(None) => continue,
                                Err(e) => {
                                    failure = Some(e);
                                    break;
                                }
                            }
                        } else {
                            match decode() {
                                Ok(board) => board,
                                Err(e) => {
                                    failure = Some(e);
                                    break;
                                }
                            }
                        };
                        let bucket =
                            compute_bucket.then(|| bucket_mode.bucket_board(&board, num_buckets));
                        if bucket_filter && !independent_sampling {
                            match BucketSampling::finish_candidate(
                                &bucket_samplings,
                                &record,
                                bucket.expect("bucket sampling requires buckets"),
                            ) {
                                Ok(true) => {}
                                Ok(false) => continue,
                                Err(e) => {
                                    failure = Some(e);
                                    break;
                                }
                            }
                        }
                        match batch.push_decoded_counting(&board, local_hist.as_deref_mut()) {
                            Ok(pushed) => {
                                debug_assert!(
                                    pushed,
                                    "Batch::push_decoded refused below batch_size"
                                );
                            }
                            Err(e) => {
                                failure = Some(e);
                                break;
                            }
                        }
                        if teacher_count != 0 {
                            batch.teacher_counts[record.source()] += 1;
                            if bucket_filter {
                                sources.push(record.source());
                            }
                        }
                        if let Some(bucket) = bucket {
                            buckets.push(i32::from(bucket));
                        }
                    }
                    if let Some(e) = failure {
                        let _ = result_tx.send(Err(io::Error::new(
                            e.kind(),
                            format!("decode chunk {sequence}: {e}"),
                        )));
                        return;
                    }
                    debug_assert!(bucket_filter || batch.n_positions == batch_size);
                    debug_assert!(!compute_bucket || buckets.len() == batch.n_positions);

                    // batch-local histogram を共有 accumulator に flush して 0 に戻す
                    // (batch 単位の lock)。`active_hist` / `local_hist` は同時に
                    // `Some` / `None`。
                    if let (Some(shared), Some(local)) = (active_hist.as_ref(), local_hist.as_mut())
                    {
                        let mut g = shared.lock().expect("active_hist mutex poisoned");
                        for (dst, src) in g.iter_mut().zip(local.iter()) {
                            *dst += *src;
                        }
                        for v in local.iter_mut() {
                            *v = 0;
                        }
                    }

                    // main へ。受信側が落ちていたら (loader drop) 終了。
                    if result_tx
                        .send(Ok((
                            sequence,
                            DecodedChunk {
                                before,
                                after: position,
                                sources,
                                slot: (batch, buckets),
                            },
                        )))
                        .is_err()
                    {
                        break;
                    }
                }
            });
            handles.push(handle);
        }
        // spawn ループ内の clone のみ worker が持つ。元の `result_tx` / `pool_tx`
        // は loader struct が `pool_tx` を保持 (recycle 用)、`result_tx` は drop。
        drop(result_tx);

        Ok(Self {
            result_rx: Some(result_rx),
            pending: BTreeMap::new(),
            assembly: bucket_filter.then(|| BucketAssembly {
                chunk: None,
                offset: 0,
                resume_skip: 0,
                outputs: Mutex::new(Vec::new()),
                batch_size,
                feature_set,
                teacher_count,
                packed,
            }),
            next_sequence: 0,
            ordered: true,
            position: TeacherPosition::default(),
            sampling_counts: Vec::new(),
            bucket_samplings,
            pool_tx: Some(pool_tx),
            active_hist,
            handles,
            stop,
            #[cfg(test)]
            after_stop: None,
        })
    }

    /// Cumulative physical reads and survivors, including prefetched records.
    pub fn sampling_counts(&self) -> (u64, u64) {
        self.sampling_teacher_counts()
            .into_iter()
            .fold((0, 0), |(r, k), (read, kept)| (r + read, k + kept))
    }

    /// Cumulative physical reads and survivors for each teacher in argument order.
    pub fn sampling_teacher_counts(&self) -> Vec<(u64, u64)> {
        self.sampling_counts
            .iter()
            .map(|counts| {
                (
                    counts.read.load(Ordering::Relaxed),
                    counts.kept.load(Ordering::Relaxed),
                )
            })
            .collect()
    }

    /// Primary teacher's cumulative decided-filter survivors and skips, including prefetch.
    pub(crate) fn decided_sampling_counts(&self) -> (u64, u64) {
        self.sampling_counts.first().map_or((0, 0), |counts| {
            (
                counts.decided_kept.load(Ordering::Relaxed),
                counts.decided_skipped.load(Ordering::Relaxed),
            )
        })
    }

    /// Primary teacher's cumulative WLD filter decisions, excluding exempt rows.
    pub fn wld_sampling_counts(&self) -> (u64, u64) {
        self.sampling_counts.first().map_or((0, 0), |counts| {
            (
                counts.wld_kept.load(Ordering::Relaxed),
                counts.wld_skipped.load(Ordering::Relaxed),
            )
        })
    }

    /// In-check exclusions after reader sampling per teacher, including prefetch and epoch rereads.
    pub fn skipped_in_check_counts(&self) -> Vec<u64> {
        self.sampling_counts
            .iter()
            .map(|counts| counts.skipped_in_check.load(Ordering::Relaxed))
            .collect()
    }

    /// Mask exclusions after reader sampling per teacher, including prefetch and epoch rereads.
    pub fn skipped_by_mask_counts(&self) -> Vec<u64> {
        self.sampling_counts
            .iter()
            .map(|counts| counts.skipped_by_mask.load(Ordering::Relaxed))
            .collect()
    }

    /// Bucket reads count decoded candidates after reader filters; counts include prefetch.
    pub fn sampling_bucket_counts(&self) -> Option<Vec<(u64, u64)>> {
        let first = self.bucket_samplings.first()?.as_ref()?;
        if first.buckets.is_empty() {
            return None;
        }
        let mut counts = vec![(0, 0); first.buckets.len()];
        for sampling in self.bucket_samplings.iter().flatten() {
            for (total, bucket) in counts.iter_mut().zip(&sampling.buckets) {
                total.0 += bucket.read.load(Ordering::Relaxed);
                total.1 += bucket.kept.load(Ordering::Relaxed);
            }
        }
        Some(counts)
    }

    /// `--monitor-active-features` の histogram の現時点 snapshot を返す
    /// (`spawn` で `monitor_active = false` なら `None`)。返す `Vec<u64>` は
    /// 長さ `feature_set.max_active() + 1` で、bin `k` = 実 active 数がちょうど
    /// `k` だった position 数の累積 (全 worker 合算)。lock 中に clone するので
    /// 呼び出しは superbatch 末など低頻度に留めること。
    pub fn active_histogram_snapshot(&self) -> Option<Vec<u64>> {
        self.active_hist
            .as_ref()
            .map(|h| h.lock().expect("active_hist mutex poisoned").clone())
    }

    fn next_chunk(&mut self) -> io::Result<Option<DecodedChunk>> {
        loop {
            if let Some(chunk) = self.pending.remove(&self.next_sequence) {
                self.next_sequence += 1;
                return Ok(Some(chunk));
            }
            match self
                .result_rx
                .as_ref()
                .expect("result_rx present until Drop")
                .recv()
            {
                Ok(Ok((sequence, chunk))) => {
                    if !self.ordered {
                        return Ok(Some(chunk));
                    }
                    self.pending.insert(sequence, chunk);
                }
                Ok(Err(e)) => return Err(e),
                Err(_) if !self.pending.is_empty() => {
                    return Err(io::Error::other(format!(
                        "decode workers stopped before chunk {}",
                        self.next_sequence
                    )));
                }
                Err(_) => return Ok(None),
            }
        }
    }

    /// 次の `(Batch, per-position bucket)` を取得。返り値:
    /// - `Ok(Some((batch, buckets)))`: 正常 batch (`batch.n_positions == batch_size`)
    /// - `Err(e)`: worker が reader から io::Error (barren-exhaustion 等) を受けた
    /// - `Ok(None)`: 全 worker が error 無しで終了 (通常は起きない; loader を
    ///   drop した後など)
    ///
    /// 消費後は [`Self::recycle`] で `(batch, buckets)` を返すこと (ring buffer)。
    pub fn next_batch(&mut self) -> io::Result<Option<BatchSlot>> {
        let Some(mut assembly) = self.assembly.take() else {
            return self.next_chunk().map(|chunk| {
                chunk.map(|chunk| {
                    self.position = chunk.after;
                    chunk.slot
                })
            });
        };
        let result = self.assemble_batch(&mut assembly);
        self.assembly = Some(assembly);
        result
    }

    fn assemble_batch(&mut self, assembly: &mut BucketAssembly) -> io::Result<Option<BatchSlot>> {
        let recycled = assembly.outputs.lock().expect("output pool poisoned").pop();
        let mut output = match recycled {
            Some(output) => output,
            None => (
                Batch::for_loader(
                    assembly.batch_size,
                    assembly.feature_set,
                    assembly.packed.as_ref(),
                )?,
                Vec::with_capacity(assembly.batch_size),
            ),
        };
        output.0.reset();
        output.0.teacher_counts.resize(assembly.teacher_count, 0);
        output.1.clear();
        let mut position = self.position.clone();
        while output.0.n_positions < assembly.batch_size {
            if assembly.chunk.is_none() {
                let Some(chunk) = self.next_chunk()? else {
                    return Ok(None);
                };
                // A saved skip counts accepted records, which can span several smaller
                // decode chunks when resuming with a smaller batch size.
                if assembly.resume_skip >= chunk.slot.0.n_positions && assembly.resume_skip > 0 {
                    assembly.resume_skip -= chunk.slot.0.n_positions;
                    position = chunk.after;
                    if let Some(tx) = &self.pool_tx {
                        let _ = tx.send(chunk.slot);
                    }
                    continue;
                }
                assembly.offset = assembly.resume_skip;
                assembly.resume_skip = 0;
                assembly.chunk = Some(chunk);
            }
            let chunk = assembly.chunk.as_ref().expect("assembly chunk");
            let start = assembly.offset;
            let count =
                (chunk.slot.0.n_positions - start).min(assembly.batch_size - output.0.n_positions);
            let src = &chunk.slot.0;
            output.0.append(src, start..start + count)?;
            if !chunk.slot.1.is_empty() {
                output
                    .1
                    .extend_from_slice(&chunk.slot.1[start..start + count]);
            }
            if assembly.teacher_count != 0 {
                for &source in &chunk.sources[start..start + count] {
                    output.0.teacher_counts[source] += 1;
                }
            }
            assembly.offset += count;
            if assembly.offset == src.n_positions {
                let chunk = assembly.chunk.take().expect("exhausted chunk");
                position = chunk.after;
                if let Some(tx) = &self.pool_tx {
                    let _ = tx.send(chunk.slot);
                }
            } else {
                position = TeacherPosition {
                    bucket_skip: assembly.offset,
                    ..chunk.before.clone()
                };
            }
        }
        self.position = position;
        Ok(Some(output))
    }

    /// Position after the last batch delivered to the training loop, excluding prefetch.
    pub fn position(&self) -> &TeacherPosition {
        &self.position
    }

    /// 消費済み `(Batch, buckets)` を pool に返す (worker が再利用する)。
    /// pool channel は ring の全 slot 容量を持つので block しない。worker が
    /// 既に全員終了していたら send は失敗するが無視してよい (loader drop 経路)。
    pub fn recycle(&self, slot: BatchSlot) {
        if let Some(assembly) = &self.assembly {
            assembly
                .outputs
                .lock()
                .expect("output pool poisoned")
                .push(slot);
            return;
        }
        if let Some(tx) = self.pool_tx.as_ref() {
            let _ = tx.send(slot);
        }
    }
}

impl Drop for BucketedPrefetchedLoader {
    /// **close-then-join**: 先に loader 側の channel endpoint を落としてから
    /// worker thread を join する。
    ///
    /// 1. 共通 stop flag を set → direct / windowed の filtered scan と epoch reopen
    ///    を record 境界で止め、次 window 待ちの worker も unblock する。
    /// 2. `result_rx` (result channel の **受信側**) を drop → worker の
    ///    `result_tx.send(...)` が `Err` を返し、worker が `break`。
    /// 3. `pool_tx` (pool channel の **送信側**、`recycle` 用) を drop → worker の
    ///    `pool_rx.recv()` が `Err` を返し、pool 借用待ちの worker も `break`。
    /// 4. 各 worker thread を `join` する。手順 1..=3 で全 worker は次の channel
    ///    操作または record 境界で抜ける。OS 内で block している read の取消はしない。
    ///
    /// この順序を守らないと (= channel を閉じる前に join すると) worker が
    /// `result_tx.send` / `pool_rx.recv` で永久に block して deadlock する。
    /// `spawn` 内の thread spawn が途中で失敗するケースは無い (`thread::spawn` は
    /// 失敗時 panic する) ので `handles` は常に完全だが、`drain(..)` で空でも安全。
    fn drop(&mut self) {
        // 1: reader を止める (worker unblock の前提)。
        self.stop.store(true, Ordering::Relaxed);
        #[cfg(test)]
        if let Some(after_stop) = &mut self.after_stop {
            after_stop();
        }
        // 2 & 3: channel endpoint を先に落として worker を unblock。
        self.result_rx = None;
        self.pool_tx = None;
        // 4: record 処理と channel 操作から抜けた全 worker を join。
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
#[path = "dataloader_cancellation_tests.rs"]
mod cancellation_tests;

#[cfg(test)]
#[path = "dataloader_hcpe_tests.rs"]
mod hcpe_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use shogi_features::FeatureSet;
    use std::path::PathBuf;

    /// テストで使う feature set spec (現 production の halfka-hm-merged)。
    fn test_spec() -> FeatureSetSpec {
        FeatureSet::HalfKaHmMerged.spec()
    }

    #[test]
    fn bucket_mode_parse_accepts_canonical_names_and_legacy_alias() {
        assert!(matches!(
            BucketMode::parse("progresskpabs"),
            Some((BucketMode::ProgressKpAbs, false))
        ));
        assert!(matches!(
            BucketMode::parse("kingrank9"),
            Some((BucketMode::KingRank9, false))
        ));
        assert!(matches!(
            BucketMode::parse("progresskpabsq16"),
            Some((BucketMode::ProgressKpAbsQ16, false))
        ));
        // 非推奨 alias は legacy flag 付きで受理。
        assert!(matches!(
            BucketMode::parse(BucketMode::LEGACY_PROGRESS_KPABS_NAME),
            Some((BucketMode::ProgressKpAbs, true))
        ));
        assert!(BucketMode::parse("progress9kpabs").is_none());
        assert!(BucketMode::parse("").is_none());
        // canonical 名は parse と round-trip する。
        for mode in [
            BucketMode::ProgressKpAbs,
            BucketMode::ProgressKpAbsQ16,
            BucketMode::KingRank9,
        ] {
            let (parsed, legacy) = BucketMode::parse(mode.canonical_name()).unwrap();
            assert_eq!(parsed.canonical_name(), mode.canonical_name());
            assert!(!legacy);
        }
    }

    #[test]
    fn bucket_mode_parse_cli_emits_deprecation_warning_only_for_alias() {
        // canonical 名は警告なしで通る。
        for mode in [
            BucketMode::ProgressKpAbs,
            BucketMode::ProgressKpAbsQ16,
            BucketMode::KingRank9,
        ] {
            let (parsed, warning) = BucketMode::parse_cli(mode.canonical_name()).unwrap();
            assert_eq!(parsed.canonical_name(), mode.canonical_name());
            assert!(warning.is_none(), "canonical name must not warn");
        }

        // alias 綴りは受理しつつ、両綴りを含む [deprecated] 警告文を返す。
        let (parsed, warning) =
            BucketMode::parse_cli(BucketMode::LEGACY_PROGRESS_KPABS_NAME).unwrap();
        assert!(matches!(parsed, BucketMode::ProgressKpAbs));
        let warning = warning.expect("alias input must carry a warning");
        assert!(warning.starts_with("[deprecated]"), "{warning}");
        assert!(
            warning.contains(BucketMode::LEGACY_PROGRESS_KPABS_NAME),
            "{warning}"
        );
        assert!(
            warning.contains(BucketMode::ProgressKpAbs.canonical_name()),
            "{warning}"
        );

        // 未知名は canonical 名を列挙するエラー文。
        let err = BucketMode::parse_cli("progress9kpabs").unwrap_err();
        assert!(err.contains("unknown"), "{err}");
        assert!(err.contains("'progresskpabs'"), "{err}");
        assert!(err.contains("progresskpabsq16"), "{err}");
        assert!(err.contains("kingrank9"), "{err}");
    }

    /// shogi-format crate test fixture (100 records × 40 bytes = 4000 bytes)。
    fn sample_psv_path() -> PathBuf {
        let dir = env!("CARGO_MANIFEST_DIR");
        // crates/nnue-train/Cargo.toml から相対で shogi-format/tests/data/sample.psv を参照。
        PathBuf::from(dir)
            .parent()
            .unwrap()
            .join("shogi-format/tests/data/sample.psv")
    }

    #[test]
    fn teacher_files_are_read_as_one_range_in_the_given_order() {
        let bytes = std::fs::read(sample_psv_path()).unwrap();
        let dir =
            std::env::temp_dir().join(format!("nnue-train-multi-data-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let paths: Vec<PathBuf> = [&bytes[..1480], &bytes[1480..1480], &bytes[1480..]]
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let path = dir.join(format!("{i}.psv"));
                std::fs::write(&path, part).unwrap();
                path
            })
            .collect();
        let read_all = |mut loader: TeacherFileLoader| {
            let mut records = Vec::new();
            while let Some(TeacherRecord::Psv(psv)) = loader.next_record().unwrap() {
                records.push(*psv.as_bytes());
            }
            records
        };
        assert_eq!(teacher_data_bytes(&paths).unwrap(), 4000);
        for (start, end) in [(0, 4000), (400, 3600), (1440, 1520), (2000, 2000)] {
            assert_eq!(
                read_all(TeacherFileLoader::new_range(&paths, start, end).unwrap()),
                read_all(TeacherFileLoader::new_range(&[sample_psv_path()], start, end).unwrap()),
                "range [{start}, {end})"
            );
        }
        assert!(TeacherFileLoader::new_range(&paths, 0, 4040).is_err());
        assert!(TeacherFileLoader::new_range(&paths, 20, 4000).is_err());
        let hcpe = dir.join("3.hcpe");
        std::fs::write(&hcpe, []).unwrap();
        assert!(teacher_format(&[&paths[2], &hcpe]).is_err());
        std::fs::write(&paths[0], &bytes[..1490]).unwrap();
        assert!(teacher_data_bytes(&paths).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn synthetic_override_files(
        name: &str,
        base_scores: &[i16],
        override_scores: &[i16],
        mask: Option<&[u8]>,
    ) -> (PathBuf, PathBuf, Option<PathBuf>) {
        assert_eq!(base_scores.len(), override_scores.len());
        let prefix = std::env::temp_dir().join(format!(
            "nnue-train-score-override-{name}-{}",
            std::process::id()
        ));
        let data = prefix.with_extension("psv");
        let scores = prefix.with_extension("scores");
        let mask_path = mask.map(|_| prefix.with_extension("mask"));
        let mut data_bytes = Vec::with_capacity(base_scores.len() * PSV_RECORD_BYTES as usize);
        let mut score_bytes = Vec::with_capacity(override_scores.len() * 2);
        for (&base, &replacement) in base_scores.iter().zip(override_scores) {
            let mut record = [0_u8; PSV_RECORD_BYTES as usize];
            record[32..34].copy_from_slice(&base.to_le_bytes());
            data_bytes.extend_from_slice(&record);
            score_bytes.extend_from_slice(&replacement.to_le_bytes());
        }
        std::fs::write(&data, data_bytes).unwrap();
        std::fs::write(&scores, score_bytes).unwrap();
        if let (Some(path), Some(bytes)) = (&mask_path, mask) {
            std::fs::write(path, bytes).unwrap();
        }
        (data, scores, mask_path)
    }

    fn remove_override_files(data: &Path, scores: &Path, mask: Option<&Path>) {
        let _ = std::fs::remove_file(data);
        let _ = std::fs::remove_file(scores);
        if let Some(path) = mask {
            let _ = std::fs::remove_file(path);
        }
    }

    fn windowed_score_reader(
        data: &Path,
        records: usize,
        window_records: usize,
        shuffle: bool,
        seed: u64,
        score_override: Option<&Path>,
    ) -> WindowedPsvReader {
        let source = PsvEpochReader::new_range(
            &[data],
            0,
            records as u64 * PSV_RECORD_BYTES,
            None,
            None,
            score_override.map(|scores| ScoreSource::Sidecar { scores, mask: None }),
        )
        .unwrap();
        WindowedPsvReader::spawn(source, window_records, shuffle, seed)
    }

    #[test]
    fn shuffle_window_size_is_per_window_and_batch_aligned() {
        assert_eq!(shuffle_window_records(0, 65_536).unwrap(), None);
        let records = shuffle_window_records(4096, 65_536).unwrap().unwrap();
        assert_eq!(records % 65_536, 0);
        assert!(records * std::mem::size_of::<SourcedRecord>() <= 4096 * MIB_BYTES);
        assert!((records + 65_536) * std::mem::size_of::<SourcedRecord>() > 4096 * MIB_BYTES);
        assert!(shuffle_window_records(1, 65_536).is_err());
    }

    #[test]
    fn window_shuffle_is_reproducible_and_epoch_specific() {
        let base = [0, 1, 2, 3, 4, 5];
        let (data, scores, _) = synthetic_override_files("window-epochs", &base, &base, None);
        let read_two_epochs = || {
            let mut reader = windowed_score_reader(&data, base.len(), 3, true, 1234, None);
            (0..base.len() * 2)
                .map(|_| reader.next().unwrap().score())
                .collect::<Vec<_>>()
        };
        let first = read_two_epochs();
        let second = read_two_epochs();
        remove_override_files(&data, &scores, None);

        assert_eq!(first, second);
        for epoch in first.chunks_exact(base.len()) {
            let mut values = epoch.to_vec();
            values.sort_unstable();
            assert_eq!(values, base);
        }
        assert_ne!(&first[..base.len()], &first[base.len()..]);
        // A window never mixes records from either side of its physical boundary.
        for window in first.chunks_exact(3) {
            assert!(window.iter().all(|v| *v < 3) || window.iter().all(|v| *v >= 3));
        }
    }

    #[test]
    fn window_shuffle_applies_score_sidecar_before_reordering() {
        let base = [1, 2, 3, 4, 5];
        let replacement = [101, 102, 103, 104, 105];
        let (data, scores, _) =
            synthetic_override_files("window-sidecar", &base, &replacement, None);
        let mut reader =
            windowed_score_reader(&data, base.len(), base.len(), true, 9, Some(&scores));
        let mut got = (0..base.len())
            .map(|_| reader.next().unwrap().score())
            .collect::<Vec<_>>();
        drop(reader);
        remove_override_files(&data, &scores, None);
        got.sort_unstable();
        assert_eq!(got, replacement);
    }

    #[test]
    fn window_shuffle_applies_dual_label_before_reordering() {
        let base = [1, 2, 3, 4, 5];
        let dl = [101, 102, 103, 104, 105];
        let path = synthetic_dual_file("window", &base, &dl, &[0; 5]);
        let source = PsvEpochReader::new_range(
            &[&path],
            0,
            base.len() as u64 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
        )
        .unwrap();
        let mut reader = WindowedPsvReader::spawn(source, base.len(), true, 9);
        let mut got = (0..base.len())
            .map(|_| reader.next().unwrap().score())
            .collect::<Vec<_>>();
        drop(reader);
        let _ = std::fs::remove_file(path);
        got.sort_unstable();
        assert_eq!(got, dl);
    }

    #[test]
    fn dropping_partially_consumed_window_stops_producer() {
        let base = [1, 2, 3, 4, 5];
        let (data, scores, _) = synthetic_override_files("window-drop", &base, &base, None);
        let mut reader = windowed_score_reader(&data, base.len(), 1_000_000, true, 0, None);
        let _ = reader.next().unwrap();
        drop(reader);
        remove_override_files(&data, &scores, None);
    }

    fn synthetic_dual_file(
        name: &str,
        base_scores: &[i16],
        dl_scores: &[i16],
        gates: &[u8],
    ) -> PathBuf {
        assert_eq!(base_scores.len(), dl_scores.len());
        assert_eq!(base_scores.len(), gates.len());
        let path = std::env::temp_dir().join(format!(
            "nnue-train-dual-label-{name}-{}.psv",
            std::process::id()
        ));
        let mut bytes = Vec::with_capacity(base_scores.len() * PSV_RECORD_BYTES as usize);
        for ((&base, &dl), &gate) in base_scores.iter().zip(dl_scores).zip(gates) {
            let mut record = [0_u8; PSV_RECORD_BYTES as usize];
            record[32..34].copy_from_slice(&base.to_le_bytes());
            record[34..36].copy_from_slice(&dl.to_le_bytes());
            record[39] = gate;
            bytes.extend_from_slice(&record);
        }
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn tree_sample_batches_preserve_unmarked_labels_and_select_independent_bits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("samples.psv");
        let sample = std::fs::read(sample_psv_path()).unwrap();
        for marked in [false, true] {
            let mut bytes = sample[..4 * PSV_RECORD_BYTES as usize].to_vec();
            for (i, record) in bytes.chunks_exact_mut(40).enumerate() {
                record[32..34].copy_from_slice(&(100 + i as i16).to_le_bytes());
                record[34..36].copy_from_slice(&(200 + i as i16).to_le_bytes());
                record[38] = match i {
                    0 => (-1_i8) as u8,
                    1 => 1,
                    _ => 0,
                };
                record[39] = (i % 2) as u8 | if marked && i >= 2 { 2 } else { 0 };
            }
            std::fs::write(&path, bytes).unwrap();
            let read = |enabled: bool, dual: bool| {
                let mut loader = BucketedPrefetchedLoader::spawn_with_score_sources(
                    &[&path],
                    4,
                    None,
                    None,
                    1,
                    BucketMode::KingRank9,
                    test_spec(),
                    true,
                    9,
                    160,
                    false,
                    LabelOptions {
                        score_source: dual.then_some(ScoreSource::DualLabel(DualLabelMode::Gated)),
                        tree_sample_eval_only: enabled,
                    },
                    1,
                    false,
                    0,
                    Default::default(),
                )
                .unwrap();
                loader.next_batch().unwrap().unwrap().0
            };
            let plain = read(false, false);
            let enabled = read(true, false);
            assert_eq!(
                plain.score.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                enabled
                    .score
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            for i in 0..4 {
                assert_eq!(plain.wdl[i], [0.0, 1.0, 0.5, 0.5][i]);
                assert_eq!(
                    enabled.wdl[i].to_bits(),
                    if marked && i >= 2 {
                        EVAL_ONLY_WDL
                    } else {
                        plain.wdl[i]
                    }
                    .to_bits()
                );
            }
            let dual = read(true, true);
            assert_eq!(dual.score, [200.0, 101.0, 202.0, 103.0]);
            assert_eq!(dual.wdl, enabled.wdl);
            if !marked {
                let disabled = read(false, true);
                assert_eq!(disabled.score, dual.score);
                assert_eq!(disabled.wdl, dual.wdl);
            }
        }
    }

    #[test]
    fn tree_sample_rejects_reserved_bits_and_hcpe() {
        let path = synthetic_dual_file("tree-reserved", &[1, 2], &[11, 12], &[0, 4]);
        let options = LabelOptions {
            score_source: None,
            tree_sample_eval_only: true,
        };
        let mut reader = PsvEpochReader::new_range(&[&path], 0, 80, None, None, options).unwrap();
        reader.next().unwrap();
        let err = reader.next().err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("record 1"));
        assert!(err.to_string().contains(&path.display().to_string()));
        std::fs::remove_file(path).unwrap();
        let err =
            PsvEpochReader::new_range(&[Path::new("samples.hcpe")], 0, 38, None, None, options)
                .err()
                .unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string()
                .contains("--tree-sample-eval-only requires PSV")
        );
    }

    #[test]
    fn dual_label_all_replaces_every_score_and_wraps() {
        let base = [1, 2, 3];
        let dl = [101, -202, 303];
        let path = synthetic_dual_file("all-wrap", &base, &dl, &[1, 0, 1]);
        let mut reader = PsvEpochReader::new_range(
            &[&path],
            0,
            3 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
        )
        .unwrap();
        let got: Vec<i16> = (0..6).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        let _ = std::fs::remove_file(&path);
        assert_eq!(got, [101, -202, 303, 101, -202, 303]);
    }

    #[test]
    fn dual_label_gated_preserves_boundary_records() {
        let base: Vec<i16> = (0..17).map(|i| i as i16).collect();
        let dl: Vec<i16> = (0..17).map(|i| 1000 + i as i16).collect();
        let gates: Vec<u8> = (0..17)
            .map(|i| u8::from([0, 7, 8, 16].contains(&i)))
            .collect();
        let path = synthetic_dual_file("gated-boundaries", &base, &dl, &gates);
        let mut reader = PsvEpochReader::new_range(
            &[&path],
            0,
            17 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::DualLabel(DualLabelMode::Gated)),
        )
        .unwrap();
        let got: Vec<i16> = (0..17).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        let _ = std::fs::remove_file(&path);
        for i in 0..17 {
            let expected = if [0, 7, 8, 16].contains(&i) {
                base[i]
            } else {
                dl[i]
            };
            assert_eq!(got[i], expected, "record {i}");
        }
    }

    #[test]
    fn dual_label_rejects_reserved_padding_bits_with_index_and_path() {
        let path = synthetic_dual_file("reserved-bits", &[1, 2, 3], &[11, 12, 13], &[0, 2, 0]);
        let mut reader = PsvEpochReader::new_range(
            &[&path],
            0,
            3 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
        )
        .unwrap();
        assert_eq!(reader.next().unwrap().score(), 11);
        let err = match reader.next() {
            Ok(_) => panic!("reserved padding bits must be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(message.contains("record 1"), "got: {message}");
        assert!(
            message.contains(&path.display().to_string()),
            "got: {message}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dual_label_range_uses_absolute_record_indices_and_wraps() {
        let base = [0, 1, 2, 3, 4];
        let dl = [100, 101, 102, 103, 104];
        let path = synthetic_dual_file("range", &base, &dl, &[0; 5]);
        let mut reader = PsvEpochReader::new_range(
            &[&path],
            2 * PSV_RECORD_BYTES,
            5 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
        )
        .unwrap();
        let got: Vec<i16> = (0..4).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        let _ = std::fs::remove_file(&path);
        assert_eq!(got, [102, 103, 104, 102]);
    }

    #[test]
    fn dual_label_selection_precedes_score_drop_and_clamp() {
        let path =
            synthetic_dual_file("drop-clamp-order", &[10, 20, 30], &[500, 50, -250], &[0; 3]);
        let mut reader = PsvEpochReader::new_range(
            &[&path],
            0,
            3 * PSV_RECORD_BYTES,
            Some(400),
            Some(100),
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
        )
        .unwrap();
        let got: Vec<i16> = (0..4).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        let _ = std::fs::remove_file(&path);
        assert_eq!(got, [50, -100, 50, -100]);
    }

    #[test]
    fn score_override_replaces_all_scores_and_wraps() {
        let base = [1, 2, 3];
        let replacement = [101, -202, 303];
        let (data, scores, _) = synthetic_override_files("all-wrap", &base, &replacement, None);
        let mut reader = PsvEpochReader::new_range(
            &[&data],
            0,
            3 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: None,
            }),
        )
        .unwrap();
        let got: Vec<i16> = (0..6).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        remove_override_files(&data, &scores, None);
        assert_eq!(got, [101, -202, 303, 101, -202, 303]);
    }

    #[test]
    fn score_override_mask_preserves_lsb_first_boundary_records() {
        let base: Vec<i16> = (0..17).map(|i| i as i16).collect();
        let replacement: Vec<i16> = (0..17).map(|i| 1000 + i as i16).collect();
        // Preserve indices 0, 7, 8, and 16, covering both sides of byte boundaries
        // and the final partial bitmap byte. Unused bits remain zero.
        let mask = [0b1000_0001, 0b0000_0001, 0b0000_0001];
        let (data, scores, mask_path) =
            synthetic_override_files("mask-boundary", &base, &replacement, Some(&mask));
        let mut reader = PsvEpochReader::new_range(
            &[&data],
            0,
            17 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: mask_path.as_deref(),
            }),
        )
        .unwrap();
        let got: Vec<i16> = (0..17).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        remove_override_files(&data, &scores, mask_path.as_deref());
        for i in 0..17 {
            let expected = if [0, 7, 8, 16].contains(&i) {
                base[i]
            } else {
                replacement[i]
            };
            assert_eq!(got[i], expected, "record {i}");
        }
    }

    #[test]
    fn score_override_range_uses_full_file_record_indices() {
        let base = [0, 1, 2, 3, 4];
        let replacement = [100, 101, 102, 103, 104];
        let (data, scores, _) = synthetic_override_files("range", &base, &replacement, None);
        let mut reader = PsvEpochReader::new_range(
            &[&data],
            2 * PSV_RECORD_BYTES,
            5 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: None,
            }),
        )
        .unwrap();
        let got: Vec<i16> = (0..4).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        remove_override_files(&data, &scores, None);
        assert_eq!(got, [102, 103, 104, 102]);
    }

    #[test]
    fn score_override_mask_range_wraps_from_non_byte_aligned_record() {
        let base: Vec<i16> = (0..12).map(|i| i as i16).collect();
        let replacement: Vec<i16> = (0..12).map(|i| 100 + i as i16).collect();
        let mask = [0b1000_1000, 0b0000_0101];
        let (data, scores, mask_path) =
            synthetic_override_files("mask-range-wrap", &base, &replacement, Some(&mask));
        let mut reader = PsvEpochReader::new_range(
            &[&data],
            3 * PSV_RECORD_BYTES,
            11 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: mask_path.as_deref(),
            }),
        )
        .unwrap();

        let got: Vec<i16> = (0..10).map(|_| reader.next().unwrap().score()).collect();
        drop(reader);
        remove_override_files(&data, &scores, mask_path.as_deref());
        assert_eq!(got, [3, 104, 105, 106, 7, 8, 109, 10, 3, 104]);
    }

    #[test]
    fn score_override_matches_materialized_psv_and_precedes_drop_clamp() {
        let base = [10, 20, 30];
        let replacement = [500, 50, -250];
        let (data, scores, _) = synthetic_override_files("equivalence", &base, &replacement, None);
        let materialized = data.with_extension("materialized.psv");
        let mut bytes = std::fs::read(&data).unwrap();
        for (record, score) in bytes
            .chunks_exact_mut(PSV_RECORD_BYTES as usize)
            .zip(replacement)
        {
            record[32..34].copy_from_slice(&score.to_le_bytes());
        }
        std::fs::write(&materialized, bytes).unwrap();
        let mut overridden = PsvEpochReader::new_range(
            &[&data],
            0,
            3 * PSV_RECORD_BYTES,
            Some(400),
            Some(100),
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: None,
            }),
        )
        .unwrap();
        let mut concrete = PsvEpochReader::new_range(
            &[&materialized],
            0,
            3 * PSV_RECORD_BYTES,
            Some(400),
            Some(100),
            None,
        )
        .unwrap();
        let override_scores: Vec<i16> =
            (0..4).map(|_| overridden.next().unwrap().score()).collect();
        let concrete_scores: Vec<i16> = (0..4).map(|_| concrete.next().unwrap().score()).collect();
        drop(overridden);
        drop(concrete);
        let _ = std::fs::remove_file(&materialized);
        remove_override_files(&data, &scores, None);
        assert_eq!(override_scores, concrete_scores);
        assert_eq!(override_scores, [50, -100, 50, -100]);
    }

    #[test]
    fn score_override_rejects_sidecar_and_mask_size_mismatches() {
        let base = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let replacement = [0; 9];
        let (data, scores, mask) =
            synthetic_override_files("bad-size", &base, &replacement, Some(&[0_u8; 2]));
        for delta in [-2_i64, 2] {
            let bad = scores.with_extension(format!("scores-{delta}"));
            let size = (replacement.len() as i64 * 2 + delta) as usize;
            std::fs::write(&bad, vec![0_u8; size]).unwrap();
            let err = ScoreOverrideReader::new(&[&data], &bad, None, 0).unwrap_err();
            let _ = std::fs::remove_file(&bad);
            assert!(err.to_string().contains("expected 18 bytes"));
        }
        for delta in [-1_i64, 1] {
            let bad = scores.with_extension(format!("mask-{delta}"));
            let size = (2_i64 + delta) as usize;
            std::fs::write(&bad, vec![0_u8; size]).unwrap();
            let err = ScoreOverrideReader::new(&[&data], &scores, Some(&bad), 0).unwrap_err();
            let _ = std::fs::remove_file(&bad);
            assert!(err.to_string().contains("expected 2 bytes"));
        }
        remove_override_files(&data, &scores, mask.as_deref());
        assert!(mask.is_some());
    }

    #[test]
    fn score_override_rejects_nonzero_unused_mask_bits() {
        let base = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let replacement = [0; 9];
        let mask = [0_u8, 0b0000_0010];
        let (data, scores, mask_path) =
            synthetic_override_files("unused-mask-bits", &base, &replacement, Some(&mask));

        let err = match PsvEpochReader::new_range(
            &[&data],
            0,
            9 * PSV_RECORD_BYTES,
            None,
            None,
            Some(ScoreSource::Sidecar {
                scores: scores.as_path(),
                mask: mask_path.as_deref(),
            }),
        ) {
            Ok(_) => panic!("non-zero unused mask bits must be rejected"),
            Err(err) => err,
        };
        remove_override_files(&data, &scores, mask_path.as_deref());
        assert!(
            err.to_string().contains("non-zero unused bits"),
            "got: {err}"
        );
    }

    #[test]
    #[ignore = "requires matching external HCPE and PSV files"]
    fn hcpe_matches_psv_crosscheck() {
        let hcpe_path = std::env::var_os("TATARA_HCPE_CROSSCHECK")
            .map(PathBuf::from)
            .expect("set TATARA_HCPE_CROSSCHECK");
        let psv_path = std::env::var_os("TATARA_PSV_CROSSCHECK")
            .map(PathBuf::from)
            .expect("set TATARA_PSV_CROSSCHECK");
        let mut hcpe = HcpeFileLoader::new(hcpe_path).expect("open HCPE");
        let mut psv = PsvFileLoader::new(psv_path).expect("open PSV");
        let mut positions = 0_u64;

        loop {
            let hcpe_board = hcpe.next_board().expect("decode HCPE");
            let psv_board = psv.next_psv().expect("decode PSV").map(|p| p.decode());
            match (hcpe_board, psv_board) {
                (Some(h), Some(p)) => {
                    assert_eq!(h.board, p.board, "board mismatch at record {positions}");
                    assert_eq!(
                        h.black_hand.counts, p.black_hand.counts,
                        "black hand mismatch at record {positions}"
                    );
                    assert_eq!(
                        h.white_hand.counts, p.white_hand.counts,
                        "white hand mismatch at record {positions}"
                    );
                    assert_eq!(
                        h.side_to_move, p.side_to_move,
                        "side-to-move mismatch at record {positions}"
                    );
                    assert_eq!(
                        h.black_king_sq, p.black_king_sq,
                        "black king mismatch at record {positions}"
                    );
                    assert_eq!(
                        h.white_king_sq, p.white_king_sq,
                        "white king mismatch at record {positions}"
                    );
                    assert_eq!(h.score, p.score, "score mismatch at record {positions}");
                    assert_eq!(h.result, p.result, "result mismatch at record {positions}");
                    positions += 1;
                }
                (None, None) => break,
                _ => panic!("record count mismatch after {positions} positions"),
            }
        }
        assert!(positions > 0, "cross-check files are empty");
        eprintln!("cross-checked {positions} HCPE/PSV positions");
    }

    #[test]
    fn batch_with_capacity_initializes_padding_and_defaults() {
        let spec = test_spec();
        let batch = Batch::with_capacity(4, spec);
        assert_eq!(batch.batch_size, 4);
        assert_eq!(batch.max_active, spec.max_active());
        assert_eq!(batch.stm_indices.len(), 4 * spec.max_active());
        assert!(batch.stm_indices.iter().all(|&i| i == -1));
        assert!(batch.nstm_indices.iter().all(|&i| i == -1));
        assert!(batch.score.iter().all(|&s| s == 0.0));
        assert!(batch.wdl.iter().all(|&w| w == 0.0));
        assert!(batch.per_pos_norm.iter().all(|&n| n == 1.0));
        assert_eq!(batch.n_positions, 0);
        assert!(batch.is_empty());
    }

    #[test]
    fn psv_file_loader_reads_first_record() {
        let mut loader = PsvFileLoader::new(sample_psv_path()).expect("open sample.psv");
        let psv = loader.next_psv().unwrap().expect("at least 1 record");
        assert_eq!(psv.as_bytes().len(), 40);
    }

    #[test]
    fn psv_file_loader_streams_until_eof() {
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut n = 0;
        while loader.next_psv().unwrap().is_some() {
            n += 1;
        }
        // sample.psv は 4000 bytes / 40 = 100 records。
        assert_eq!(n, 100);
    }

    #[test]
    fn psv_file_loader_new_range_reads_only_specified_range() {
        // sample.psv = 4000 bytes (100 records)。
        // 範囲 [40, 80) は 1 record。
        let mut one = PsvFileLoader::new_range(sample_psv_path(), 40, 80).unwrap();
        assert!(one.next_psv().unwrap().is_some(), "1 record 読める");
        assert!(one.next_psv().unwrap().is_none(), "次は range 末尾で None");

        // 範囲 [0, 4000) は全 100 records。
        let mut full = PsvFileLoader::new_range(sample_psv_path(), 0, 4000).unwrap();
        let mut n = 0;
        while full.next_psv().unwrap().is_some() {
            n += 1;
        }
        assert_eq!(n, 100);

        // 範囲 [4000, 4000) は空 range、即 None。
        let mut empty = PsvFileLoader::new_range(sample_psv_path(), 4000, 4000).unwrap();
        assert!(empty.next_psv().unwrap().is_none());
    }

    #[test]
    fn psv_file_loader_new_range_skips_records_before_start() {
        // 末尾 30 records (offset 2800..4000) を取って、次に full range [0, 4000)
        // で同じ末尾 30 records を取ったときと bit-equal になることを確認
        // (Seek が record 境界に揃っている = 内容が一致する)。
        let mut tail = PsvFileLoader::new_range(sample_psv_path(), 2800, 4000).unwrap();
        let mut tail_records: Vec<PackedSfenValue> = Vec::new();
        while let Some(psv) = tail.next_psv().unwrap() {
            tail_records.push(psv);
        }
        assert_eq!(tail_records.len(), 30);

        let mut full = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut all_records: Vec<PackedSfenValue> = Vec::new();
        while let Some(psv) = full.next_psv().unwrap() {
            all_records.push(psv);
        }
        assert_eq!(all_records.len(), 100);
        for i in 0..30 {
            assert_eq!(
                tail_records[i].as_bytes(),
                all_records[70 + i].as_bytes(),
                "tail[{i}] should equal full[{}]",
                70 + i
            );
        }
    }

    #[test]
    fn psv_file_loader_new_range_rejects_out_of_bounds_end() {
        let err = PsvFileLoader::new_range(sample_psv_path(), 0, 4040)
            .err()
            .expect("end > file_size should error");
        assert!(err.to_string().contains("> file size"), "got: {err}");
    }

    #[test]
    fn psv_file_loader_new_range_rejects_misaligned() {
        let err = PsvFileLoader::new_range(sample_psv_path(), 1, 80)
            .err()
            .expect("misaligned start should error");
        assert!(err.to_string().contains("aligned"), "got: {err}");
    }

    #[test]
    fn psv_file_loader_new_range_rejects_inverted() {
        let err = PsvFileLoader::new_range(sample_psv_path(), 80, 40)
            .err()
            .expect("start > end should error");
        assert!(err.to_string().contains("start"), "got: {err}");
    }

    #[test]
    fn fill_batch_indices_within_halfka_dim_or_padding() {
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut batch = Batch::with_capacity(8, test_spec());
        let n = loader.fill_batch(&mut batch).unwrap();
        assert_eq!(n, 8);
        assert_eq!(batch.n_positions, 8);
        for (i, &idx) in batch.stm_indices.iter().enumerate() {
            assert!(
                idx == -1 || (0..test_spec().ft_in() as i32).contains(&idx),
                "stm_indices[{i}] = {idx} は -1 padding か [0, ft_in) の範囲"
            );
        }
        for (i, &idx) in batch.nstm_indices.iter().enumerate() {
            assert!(
                idx == -1 || (0..test_spec().ft_in() as i32).contains(&idx),
                "nstm_indices[{i}] = {idx}"
            );
        }
        // 少なくとも 1 position は両玉ありで active features > 0 のはず。
        let total_active = batch.stm_indices.iter().filter(|&&i| i >= 0).count();
        assert!(total_active > 0, "全 padding は異常 (sample.psv は実局面)");
    }

    #[test]
    fn fill_batch_wdl_is_in_valid_range() {
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut batch = Batch::with_capacity(4, test_spec());
        loader.fill_batch(&mut batch).unwrap();
        for (i, &w) in batch.wdl.iter().enumerate() {
            assert!(
                w == 0.0 || w == 0.5 || w == 1.0,
                "wdl[{i}] = {w} は {{0.0, 0.5, 1.0}} のいずれか"
            );
        }
    }

    #[test]
    fn fill_batch_wdl_covers_loss_and_win_with_correct_values() {
        // sample.psv は Loss=50 / Win=50 (Draw を含まない) という偏った fixture。
        // raw `game_result()` を直訳して `as u8 / 2.0` する経路だと Win → 0.5 に
        // 潰れるので、`wdl == 1.0` が少なくとも 1 件存在することを確認
        // (sign-aware な i8 → `{0.0, 0.5, 1.0}` map 経路の回帰検出)。
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut batch = Batch::with_capacity(100, test_spec());
        loader.fill_batch(&mut batch).unwrap();
        let win_count = batch.wdl.iter().filter(|&&w| w == 1.0).count();
        let loss_count = batch.wdl.iter().filter(|&&w| w == 0.0).count();
        assert!(
            win_count > 0,
            "sample.psv は Win 局面を含むはず (raw game_result 直訳の bug 回帰検出)"
        );
        assert!(loss_count > 0, "sample.psv は Loss 局面も含むはず");
        // Loss + Win + Draw = 100、合計 wdl sum = win_count * 1.0 + draw_count * 0.5
        assert_eq!(
            win_count + loss_count,
            100,
            "sample.psv 100 records は Draw なし"
        );
    }

    #[test]
    fn batch_push_maps_draw_result_to_wdl_half() {
        // sample.psv は Loss=50 / Win=50 で Draw 行を持たないため、`result == 0
        // → wdl == 0.5` のマッピングがそのままではカバーされない。実 PSV
        // record を 1 件読んで game_result バイト (offset 38) を 0 に
        // パッチした「Draw 局面」で push_decoded が wdl == 0.5 を出すことを確認。
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut psv = loader.next_psv().unwrap().expect("at least 1 record");
        psv.as_bytes_mut()[38] = 0; // game_result = 0 (Draw)
        assert_eq!(psv.game_result(), 0);

        let mut batch = Batch::with_capacity(1, test_spec());
        assert!(batch.push(&psv).unwrap());
        assert_eq!(batch.wdl[0], 0.5, "Draw (result == 0) → wdl == 0.5");

        // Win / Loss も合わせて回帰確認 (同 record をパッチ)。
        psv.as_bytes_mut()[38] = 1i8 as u8;
        let mut b_win = Batch::with_capacity(1, test_spec());
        assert!(b_win.push(&psv).unwrap());
        assert_eq!(b_win.wdl[0], 1.0, "Win (result > 0) → wdl == 1.0");

        psv.as_bytes_mut()[38] = (-1i8) as u8;
        let mut b_loss = Batch::with_capacity(1, test_spec());
        assert!(b_loss.push(&psv).unwrap());
        assert_eq!(b_loss.wdl[0], 0.0, "Loss (result < 0) → wdl == 0.0");
    }

    #[test]
    fn fill_batch_consumes_stream_partial_at_eof() {
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut batch = Batch::with_capacity(150, test_spec());
        let n = loader.fill_batch(&mut batch).unwrap();
        // sample.psv の 100 records しかない → 100 で打ち切り。
        assert_eq!(n, 100);
        assert_eq!(batch.n_positions, 100);
        // 末尾 50 行は fill が touch しない。fresh batch なので `with_capacity` の初期値
        // (-1 / 0.0) のまま (`reset` は buffer を clear しないが、初回 fill では
        // with_capacity 初期化がそのまま残る)。下流はこの領域を読まない。
        for j in 100 * test_spec().max_active()..150 * test_spec().max_active() {
            assert_eq!(batch.stm_indices[j], -1);
        }
        for j in 100..150 {
            assert_eq!(batch.score[j], 0.0);
            assert_eq!(batch.wdl[j], 0.0);
        }
    }

    #[test]
    fn batch_push_returns_false_when_full() {
        let mut batch = Batch::with_capacity(2, test_spec());
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let psv1 = loader.next_psv().unwrap().unwrap();
        let psv2 = loader.next_psv().unwrap().unwrap();
        let psv3 = loader.next_psv().unwrap().unwrap();
        assert!(batch.push(&psv1).unwrap());
        assert!(batch.push(&psv2).unwrap());
        assert!(
            !batch.push(&psv3).unwrap(),
            "3 件目は batch_size=2 で reject"
        );
        assert_eq!(batch.n_positions, 2);
    }

    #[test]
    fn push_decoded_counting_aggregates_active_counts() {
        let spec = test_spec();
        let mut loader = PsvFileLoader::new(sample_psv_path()).unwrap();
        let mut batch = Batch::with_capacity(8, spec);
        let mut hist = vec![0u64; spec.max_active() + 1];

        let mut pushed = 0u64;
        for _ in 0..8 {
            let psv = loader.next_psv().unwrap().expect("record");
            let board = psv.decode();
            let bi = batch.n_positions;
            assert!(
                batch
                    .push_decoded_counting(&board, Some(&mut hist))
                    .unwrap()
            );
            let row = &batch.stm_indices[bi * spec.max_active()..(bi + 1) * spec.max_active()];
            let written = row.iter().take_while(|&&idx| idx >= 0).count();
            assert_eq!(batch.nnz[bi], written as i32);
            pushed += 1;
        }
        // histogram の総和は push した position 数と一致する。
        assert_eq!(hist.iter().sum::<u64>(), pushed);
        // すべての実 active 数は `max_active` の bin 域に収まる (padding index には
        // 入らない): non-zero の最大 bin が max_active 以下であることで確認。
        let max_bin = hist.iter().rposition(|&c| c > 0).expect("some active");
        assert!(max_bin <= spec.max_active());

        // batch 満杯後の push (`Ok(false)`) は histogram を増やさない。
        let extra = loader.next_psv().unwrap().expect("record").decode();
        assert!(
            !batch
                .push_decoded_counting(&extra, Some(&mut hist))
                .unwrap()
        );
        assert_eq!(
            hist.iter().sum::<u64>(),
            pushed,
            "batch 満杯時の push は histogram に加算しない"
        );
    }

    #[test]
    fn bucketed_loader_active_histogram_gated_by_flag() {
        let progress = ShogiProgressKPAbs;
        let path = sample_psv_path();
        let end = full_range_end(&path);

        // 計装 off: snapshot は None (histogram を確保しない = 集計しない)。
        let mut off = BucketedPrefetchedLoader::spawn(
            &path,
            8,
            None,
            None,
            1,
            progress,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .unwrap();
        let (batch, buckets) = off.next_batch().unwrap().expect("a batch");
        off.recycle((batch, buckets));
        assert!(
            off.active_histogram_snapshot().is_none(),
            "flag off では histogram を確保・集計しない"
        );
        drop(off);

        // 計装 on: snapshot は Some、長さ = max_active + 1、総和は消費した
        // position 数以上 (worker が先読みで余分に埋め得るため厳密一致は保証
        // しない)。全 active 数は max_active bin 域に収まる。
        let mut on = BucketedPrefetchedLoader::spawn(
            &path,
            8,
            None,
            None,
            1,
            progress,
            test_spec(),
            true,
            9,
            end,
            true,
        )
        .unwrap();
        let mut consumed = 0u64;
        for _ in 0..5 {
            let (batch, buckets) = on.next_batch().unwrap().expect("a batch");
            consumed += batch.n_positions as u64;
            on.recycle((batch, buckets));
        }
        let hist = on.active_histogram_snapshot().expect("histogram present");
        assert_eq!(hist.len(), test_spec().max_active() + 1);
        let total: u64 = hist.iter().sum();
        assert!(
            total >= consumed,
            "histogram total {total} は消費 position 数 {consumed} 以上"
        );
        assert!(total > 0, "on では position が集計される");
    }

    /// `reset` は `n_positions` を 0 に戻すだけの O(1) 操作で、index / score buffer を
    /// clear しない。再 fill 後、`nnz` 打ち切りで読む有効領域は前 batch の残骸に汚染
    /// されない (下流 kernel の per-slot early-out と同じ不変条件を host 側で検証する)。
    #[test]
    fn reset_is_o1_and_refill_ignores_stale_residue() {
        let spec = test_spec();
        let max_active = spec.max_active();
        // batch_size > sample.psv の record 数 (100) にして、`[n_positions, batch_size)`
        // の残骸 row が必ず存在する状態を作る (実長超 slot の有無に依存しない)。
        let cap = 150;
        let mut batch = Batch::with_capacity(cap, spec);

        // 1 回目の fill (100 record で打ち切り)。各 row の有効 index を記録しておく。
        PsvFileLoader::new(sample_psv_path())
            .unwrap()
            .fill_batch(&mut batch)
            .unwrap();
        let n_pos = batch.n_positions;
        assert_eq!(n_pos, 100);
        let valid_snapshot: Vec<Vec<i32>> = (0..n_pos)
            .map(|bi| {
                let base = bi * max_active;
                batch.stm_indices[base..base + batch.nnz[bi] as usize].to_vec()
            })
            .collect();

        // 「前 batch の残骸」を模した範囲内 index を実長超 slot (row 内 tail) と
        // `[n_pos, cap)` の未使用 row に書き込む (`idx >= 0` 防御 skip を素通りする値)。
        for bi in 0..n_pos {
            for ni in batch.nnz[bi] as usize..max_active {
                batch.stm_indices[bi * max_active + ni] = 7;
                batch.nstm_indices[bi * max_active + ni] = 7;
            }
        }
        for j in n_pos * max_active..cap * max_active {
            batch.stm_indices[j] = 7;
        }
        batch.score[cap - 1] = 12_345.0;

        // reset は index / score を clear しない (残骸が残ることで O(1) 化を確認)。
        batch.reset();
        assert_eq!(batch.n_positions, 0);
        assert_eq!(
            batch.stm_indices[n_pos * max_active],
            7,
            "reset は index buffer を clear しない (残骸 row が残る)"
        );
        assert_eq!(
            batch.score[cap - 1],
            12_345.0,
            "reset は score buffer を clear しない"
        );

        // 2 回目の fill。同一ファイル先頭からなので各 row は同じ局面で埋まる。
        PsvFileLoader::new(sample_psv_path())
            .unwrap()
            .fill_batch(&mut batch)
            .unwrap();
        assert_eq!(batch.n_positions, n_pos);

        // 下流が読む領域 (`nnz` 打ち切り / `n_pos` 行) は 1 回目と bit 一致し、
        // 残骸 (7) を含まない。tail / `[n_pos, cap)` の 7 は下流に観測されない。
        for (bi, expected) in valid_snapshot.iter().enumerate() {
            let base = bi * max_active;
            let n = batch.nnz[bi] as usize;
            assert_eq!(
                &batch.stm_indices[base..base + n],
                expected.as_slice(),
                "position {bi} の有効 slot は新データのみ (残骸は nnz 打ち切りで除外)"
            );
            assert!(
                batch.stm_indices[base..base + n].iter().all(|&i| i >= 0),
                "position {bi} の有効 slot に padding/残骸が混入していない"
            );
        }
    }

    #[test]
    fn prefetched_loader_streams_sample_psv() {
        let mut loader = PrefetchedLoader::spawn(sample_psv_path(), 8, test_spec(), 2).unwrap();
        let mut total = 0;
        while let Some(batch) = loader.next_batch().unwrap() {
            total += batch.n_positions;
        }
        // sample.psv 100 records / batch_size=8 → 12 full batch + 1 partial (4)
        // = 13 batch、合計 100 positions。
        assert_eq!(total, 100);
    }

    #[test]
    fn prefetched_loader_handles_small_prefetch_depth() {
        // prefetch_depth=0 は内部で .max(1) で 1 に正規化。
        let mut loader = PrefetchedLoader::spawn(sample_psv_path(), 4, test_spec(), 0).unwrap();
        let first = loader.next_batch().unwrap().expect("at least 1 batch");
        assert_eq!(first.n_positions, 4);
    }

    // --- BucketedPrefetchedLoader ---

    /// テスト fixture: file 全体を training に使う場合の `train_end_offset`
    /// (= file size)。`std::fs::metadata` で取れる値そのもの。
    fn full_range_end(path: &Path) -> u64 {
        std::fs::metadata(path).expect("stat sample.psv").len()
    }

    fn assert_inline_matches_sidecar(mode: DualLabelMode, preserve: &[usize]) {
        let base_path = sample_psv_path();
        let base_bytes = std::fs::read(&base_path).expect("read sample PSV");
        let records = base_bytes.len() / PSV_RECORD_BYTES as usize;
        let suffix = mode.canonical_name();
        let prefix = std::env::temp_dir().join(format!(
            "nnue-train-dual-label-stream-{suffix}-{}",
            std::process::id()
        ));
        let dual_path = prefix.with_extension("psv");
        let score_path = prefix.with_extension("i16");
        let mask_path = prefix.with_extension("bits");
        let mut dual_bytes = base_bytes.clone();
        let mut score_bytes = Vec::with_capacity(records * 2);
        let mut mask = vec![0_u8; records.div_ceil(8)];
        for (index, record) in dual_bytes
            .chunks_exact_mut(PSV_RECORD_BYTES as usize)
            .enumerate()
        {
            let score = (index as i16).wrapping_mul(37).wrapping_sub(1400);
            score_bytes.extend_from_slice(&score.to_le_bytes());
            record[34..36].copy_from_slice(&score.to_le_bytes());
            let is_preserved = preserve.contains(&index);
            record[39] = u8::from(is_preserved);
            if is_preserved {
                mask[index / 8] |= 1 << (index % 8);
            }
        }
        std::fs::write(&dual_path, dual_bytes).unwrap();
        std::fs::write(&score_path, score_bytes).unwrap();
        if mode == DualLabelMode::Gated {
            std::fs::write(&mask_path, &mask).unwrap();
        }

        let end = base_bytes.len() as u64;
        let mut sidecar = BucketedPrefetchedLoader::spawn_with_score_sources(
            &[&base_path],
            16,
            None,
            None,
            1,
            BucketMode::ProgressKpAbs,
            test_spec(),
            false,
            1,
            end,
            false,
            Some(ScoreSource::Sidecar {
                scores: score_path.as_path(),
                mask: (mode == DualLabelMode::Gated).then_some(mask_path.as_path()),
            }),
            0,
            false,
            0,
            Default::default(),
        )
        .unwrap();
        let mut inline = BucketedPrefetchedLoader::spawn_with_score_sources(
            &[&dual_path],
            16,
            None,
            None,
            1,
            BucketMode::ProgressKpAbs,
            test_spec(),
            false,
            1,
            end,
            false,
            Some(ScoreSource::DualLabel(mode)),
            0,
            false,
            0,
            Default::default(),
        )
        .unwrap();

        // 13 × 16 = 208 positions, so the 100-record fixture wraps twice.
        for batch_index in 0..13 {
            let sidecar_slot = sidecar.next_batch().unwrap().expect("sidecar batch");
            let inline_slot = inline.next_batch().unwrap().expect("inline batch");
            let (sidecar_batch, sidecar_buckets) = &sidecar_slot;
            let (inline_batch, inline_buckets) = &inline_slot;
            assert_eq!(sidecar_batch.n_positions, inline_batch.n_positions);
            assert_eq!(sidecar_buckets, inline_buckets);
            let n = sidecar_batch.n_positions;
            assert_eq!(
                &sidecar_batch.score[..n],
                &inline_batch.score[..n],
                "score batch {batch_index}"
            );
            assert_eq!(&sidecar_batch.wdl[..n], &inline_batch.wdl[..n]);
            assert_eq!(&sidecar_batch.nnz[..n], &inline_batch.nnz[..n]);
            for position in 0..n {
                let nnz = sidecar_batch.nnz[position] as usize;
                let start = position * sidecar_batch.max_active;
                assert_eq!(
                    &sidecar_batch.stm_indices[start..start + nnz],
                    &inline_batch.stm_indices[start..start + nnz]
                );
                assert_eq!(
                    &sidecar_batch.nstm_indices[start..start + nnz],
                    &inline_batch.nstm_indices[start..start + nnz]
                );
            }
            sidecar.recycle(sidecar_slot);
            inline.recycle(inline_slot);
        }
        drop(sidecar);
        drop(inline);
        let _ = std::fs::remove_file(&dual_path);
        let _ = std::fs::remove_file(&score_path);
        let _ = std::fs::remove_file(&mask_path);
    }

    #[test]
    fn bucketed_stream_gated_dual_label_is_bit_identical_to_masked_sidecar() {
        assert_inline_matches_sidecar(DualLabelMode::Gated, &[0, 7, 8, 16, 63, 64, 99]);
    }

    #[test]
    fn bucketed_stream_all_dual_label_is_bit_identical_to_unmasked_sidecar() {
        assert_inline_matches_sidecar(DualLabelMode::All, &[]);
    }

    fn run_bucketed_smoke(num_workers: usize) {
        // sample.psv は 100 records (Loss=50 / Win=50、Draw なし)。
        let progress = ShogiProgressKPAbs; // zero weights → 全 bucket 4
        let path = sample_psv_path();
        let end = full_range_end(&path);
        let mut loader = BucketedPrefetchedLoader::spawn(
            &path,
            16,
            None,
            None,
            num_workers,
            progress,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .unwrap();
        // epoch wrap するので何 batch でも取れる。30 batch ぶん検査して recycle で
        // 回す。
        for _ in 0..30 {
            let (batch, buckets) = loader
                .next_batch()
                .unwrap()
                .expect("epoch wraps, should never be None");
            assert_eq!(batch.n_positions, 16, "epoch wrap → 常に満タン");
            assert_eq!(buckets.len(), 16);
            assert!(
                buckets.iter().all(|&b| b == 4),
                "zero-weight progress → bucket 4"
            );
            // wdl は {0.0, 1.0} のいずれか (sample.psv は Draw なし)。Win/Loss 両方が
            // どこかに出ること自体は 16 件 batch では保証できないので membership だけ。
            for &w in &batch.wdl[..16] {
                assert!(w == 0.0 || w == 1.0, "wdl 値 = {w}");
            }
            // sparse index は [0, ft_in) か -1 padding。
            for &idx in &batch.stm_indices[..16 * test_spec().max_active()] {
                assert!(idx == -1 || (0..test_spec().ft_in() as i32).contains(&idx));
            }
            let active = batch.stm_indices.iter().filter(|&&i| i >= 0).count();
            assert!(active > 0, "実局面なので active features > 0");
            loader.recycle((batch, buckets));
        }
        drop(loader); // worker は channel close で抜ける (hang しない)。
    }

    #[test]
    fn bucketed_loader_dispatches_kingrank9_without_progress_weights() {
        let path = sample_psv_path();
        let end = full_range_end(&path);
        let mut expected_reader = PsvFileLoader::new(&path).expect("open sample PSV");
        let mut expected = Vec::new();
        for _ in 0..16 {
            let board = expected_reader
                .next_psv()
                .expect("read sample PSV")
                .expect("sample record")
                .decode();
            expected.push(i32::from(kingrank9_bucket_board(&board)));
        }

        let mut loader = BucketedPrefetchedLoader::spawn(
            &path,
            16,
            None,
            None,
            1,
            BucketMode::KingRank9,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .expect("spawn KingRank9 loader");
        let (batch, buckets) = loader
            .next_batch()
            .expect("load batch")
            .expect("full batch");
        assert_eq!(batch.n_positions, 16);
        assert_eq!(buckets, expected);
        assert!(buckets.iter().all(|&bucket| (0..9).contains(&bucket)));
        loader.recycle((batch, buckets));
    }

    #[test]
    fn bucketed_loader_single_worker() {
        run_bucketed_smoke(1);
    }

    #[test]
    fn bucketed_loader_multi_worker() {
        run_bucketed_smoke(4);
    }

    #[test]
    fn bucketed_multi_worker_surfaces_dual_label_reserved_bit_errors() {
        let path = std::env::temp_dir().join(format!(
            "nnue-train-dual-label-worker-error-{}.psv",
            std::process::id()
        ));
        let mut bytes = std::fs::read(sample_psv_path()).expect("read sample PSV");
        for (index, record) in bytes
            .chunks_exact_mut(PSV_RECORD_BYTES as usize)
            .enumerate()
        {
            let dl = 1000 + index as i16;
            record[34..36].copy_from_slice(&dl.to_le_bytes());
            record[39] = 0;
        }
        bytes[31 * PSV_RECORD_BYTES as usize + 39] = 2;
        std::fs::write(&path, bytes).expect("write invalid dual-label PSV");

        let end = full_range_end(&path);
        let mut loader = BucketedPrefetchedLoader::spawn_with_score_sources(
            &[&path],
            8,
            None,
            None,
            4,
            BucketMode::KingRank9,
            test_spec(),
            false,
            1,
            end,
            false,
            Some(ScoreSource::DualLabel(DualLabelMode::All)),
            0,
            false,
            0,
            Default::default(),
        )
        .expect("spawn multi-worker dual-label loader");
        let mut error = None;
        for _ in 0..64 {
            match loader.next_batch() {
                Err(err) => {
                    error = Some(err);
                    break;
                }
                Ok(Some(slot)) => loader.recycle(slot),
                Ok(None) => break,
            }
        }
        let err = error.expect("reserved-bit worker error must reach next_batch");
        assert!(err.to_string().contains("record 31"), "got: {err}");
        drop(loader);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn bucketed_loader_zero_workers_normalizes_to_one() {
        let progress = ShogiProgressKPAbs;
        let path = sample_psv_path();
        let end = full_range_end(&path);
        let mut loader = BucketedPrefetchedLoader::spawn(
            &path,
            8,
            None,
            None,
            0,
            progress,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .unwrap();
        let (batch, buckets) = loader.next_batch().unwrap().expect("a batch");
        assert_eq!(batch.n_positions, 8);
        assert_eq!(buckets.len(), 8);
    }

    #[test]
    fn bucketed_loader_score_drop_skips_high_scores() {
        // sample.psv の score がどれも |score| < 1 ということは無い (実教師局面) ので、
        // 巨大な閾値なら全件通る = epoch wrap で問題なく回る。極端に小さい閾値だと
        // 全件 skip → barren error になることを確認。
        let progress = ShogiProgressKPAbs;
        // 閾値 1: |score| >= 1 を skip。score == 0 の局面しか残らない可能性が高く、
        // 100 records 内に 1 batch (=8) ぶん埋まらないと epoch wrap で barren になりうる
        // が、sample.psv に score==0 が 8 件以上ある保証はない → barren error を許容。
        // ここでは「閾値 32000 (= 既定の score-drop 閾値) では全件通る」ことだけ確認する。
        let path = sample_psv_path();
        let end = full_range_end(&path);
        let mut ok_loader = BucketedPrefetchedLoader::spawn(
            &path,
            8,
            Some(32000),
            None,
            2,
            progress,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .unwrap();
        let (batch, _buckets) = ok_loader.next_batch().unwrap().expect("a batch");
        assert_eq!(batch.n_positions, 8);
        drop(ok_loader);

        // 閾値を 1 にして、|score| >= 1 の局面を全部捨てる。残りで batch を埋められ
        // なければ barren error。sample.psv の score 分布次第なので、error か成功か
        // どちらでもよい (hang しないことが要点)。ここでは「呼んで返ってくる」ことの
        // み確認 (panic / hang しない)。
        let mut drop_loader = BucketedPrefetchedLoader::spawn(
            &path,
            100,
            Some(1),
            None,
            1,
            progress,
            test_spec(),
            true,
            9,
            end,
            false,
        )
        .unwrap();
        let _ = drop_loader.next_batch();
    }

    #[test]
    fn bucketed_loader_with_train_end_offset_caps_training_range() {
        // file 全体 100 records のうち先頭 70 records (offset 2800) だけを
        // training に使う。worker は epoch wrap で 70 records を周回しつづける
        // ので、batch_size 8 で 30 batch (= 240 positions) 取っても barren に
        // ならず満タン batch が返り続けることを確認する。
        let progress = ShogiProgressKPAbs;
        let path = sample_psv_path();
        let mut loader = BucketedPrefetchedLoader::spawn(
            &path,
            8,
            None,
            None,
            1,
            progress,
            test_spec(),
            true,
            9,
            2800,
            false,
        )
        .unwrap();
        for _ in 0..30 {
            let (batch, buckets) = loader
                .next_batch()
                .unwrap()
                .expect("epoch wraps within capped range");
            assert_eq!(batch.n_positions, 8);
            assert_eq!(buckets.len(), 8);
            loader.recycle((batch, buckets));
        }
    }

    #[test]
    fn psv_epoch_reader_new_range_wraps_within_range() {
        // 末尾 30 records (offset 2800..4000) の範囲を epoch reader で読む。
        // 100 record 分 next() しても barren error にならず (= range 内 wrap が
        // 効いている)、各 record が必ず内容を返すことを確認する。
        let mut reader =
            PsvEpochReader::new_range(&[sample_psv_path()], 2800, 4000, None, None, None).unwrap();
        for i in 0..100 {
            let _psv = reader
                .next()
                .unwrap_or_else(|e| panic!("wrap should keep returning records (i={i}): {e}"));
        }
    }

    #[test]
    fn psv_epoch_reader_clamps_after_drop() {
        // score だけ既知の synthetic PSV (盤面 bytes は reader レベルでは decode
        // されないので zero 埋めで良い)。drop 32000 → 詰み stamp ±32000 は clamp
        // されずに drop され、生き残りは ±100 に飽和されることを確認する。
        let scores: [i16; 7] = [0, 50, -50, 200, -200, 32000, -32000];
        let mut bytes = Vec::with_capacity(scores.len() * 40);
        for s in scores {
            let mut rec = [0u8; 40];
            rec[32..34].copy_from_slice(&s.to_le_bytes());
            bytes.extend_from_slice(&rec);
        }
        let tmp = std::env::temp_dir().join(format!(
            "nnue-train-clamp-after-drop-{}.psv",
            std::process::id()
        ));
        std::fs::write(&tmp, &bytes).expect("write synthetic psv");

        let mut reader =
            PsvEpochReader::new_range(&[&tmp], 0, bytes.len() as u64, Some(32000), Some(100), None)
                .unwrap();
        let got: Vec<i16> = (0..5).map(|_| reader.next().unwrap().score()).collect();
        std::fs::remove_file(&tmp).ok();
        assert_eq!(got, vec![0, 50, -50, 100, -100]);
    }

    #[test]
    fn bucketed_loader_empty_file_errors_not_hang() {
        let progress = ShogiProgressKPAbs;
        let tmp = std::env::temp_dir().join(format!(
            "nnue-train-bucketed-empty-{}.psv",
            std::process::id()
        ));
        std::fs::write(&tmp, b"").expect("write empty psv");
        let mut loader = BucketedPrefetchedLoader::spawn(
            &tmp,
            8,
            None,
            None,
            1,
            progress,
            test_spec(),
            true,
            9,
            0,
            false,
        )
        .unwrap();
        let err = loader
            .next_batch()
            .expect_err("empty file → barren error, not None and not hang");
        assert!(
            err.to_string().contains("no usable positions"),
            "got: {err}"
        );
        let _ = std::fs::remove_file(&tmp);
    }
}

#[cfg(test)]
#[path = "dataloader_sampling_tests.rs"]
mod sampling_tests;

#[cfg(test)]
#[path = "dataloader_mixing_tests.rs"]
mod mixing_tests;
