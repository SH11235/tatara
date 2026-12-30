//! The optional `.psvf` layout has its own footer magic and requires this reader.
//! Restore a plain PSV stream using `psv-zstd restore`. The Zstandard format
//! description below applies to ordinary `.zst` files only.
//!
//! Seekable Zstandard container for PSV teacher files (`*.psv.zst`).
//!
//! The file uses the Zstandard seekable format (zstd `contrib/seekable_format`): a sequence
//! of independently compressed zstd frames followed by one skippable frame that holds the
//! seek table (compressed size, decompressed size and XXH64 low 32 bits of every frame).
//! Plain `zstd -d` therefore restores the original PSV byte for byte.
//!
//! Every frame decompresses to a whole number of 40-byte PSV records, so the prefix sums of
//! the decompressed sizes are a record-number index: a reader positioned at record `r`
//! decompresses only the frame that contains `r` and the frames after it. Readers expose the
//! container as the uncompressed byte stream, so record numbers, byte ranges, score sidecars
//! and resume positions are the same as for the uncompressed PSV.
//!
//! Training reads do not recompute the per-frame checksums (only the decompressed length of
//! each frame is checked). The checksums are verified when the file is written
//! ([`compress_psv`]) and by [`verify_psv`].

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Instant;

use xxhash_rust::xxh64::{Xxh64, xxh64};

use crate::dataloader::{PSV_RECORD_BYTES, TeacherFormat};

const SKIPPABLE_MAGIC: u32 = 0x184D_2A5E;
const SEEKABLE_MAGIC: u32 = 0x8F92_EAB1;
const SKIPPABLE_HEADER_BYTES: u64 = 8;
const FOOTER_BYTES: u64 = 9;
const CHECKSUM_FLAG: u8 = 0x80;
const RESERVED_BITS: u8 = 0x7C;
/// Seek-table entry size with checksums, as written by [`compress_psv`].
const SEEK_ENTRY_BYTES: u64 = 12;

/// Records per zstd frame written by [`compress_psv`] unless overridden (2.5 MiB of PSV).
pub const DEFAULT_RECORDS_PER_FRAME: u32 = 65_536;

/// Decoder threads per open compressed PSV reader unless [`set_decode_threads`] is called.
pub const DEFAULT_DECODE_THREADS: usize = 2;

static DECODE_THREADS: AtomicUsize = AtomicUsize::new(DEFAULT_DECODE_THREADS);

/// Sets the number of decoder threads that each compressed PSV reader opened afterwards uses.
/// Values below 1 are treated as 1.
pub fn set_decode_threads(threads: usize) {
    DECODE_THREADS.store(threads.max(1), Ordering::Relaxed);
}

pub fn decode_threads() -> usize {
    DECODE_THREADS.load(Ordering::Relaxed)
}

const CUSTOM_MAGIC: u32 = u32::from_le_bytes(*b"PVF1");

fn custom_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("psvf"))
}

/// Whether to use the indexed teacher reader instead of raw PSV byte offsets.
pub fn is_zstd_path(path: &Path) -> bool {
    custom_path(path)
        || path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("zst"))
}

// Preserve every byte. Width is derived from the frame's two sizes.
// A common suffix encodes a 12-bit ply, 2-bit result and 2 flag bits.
// Keep the entire suffix when a field cannot be represented.
fn encode_custom(rows: &[u8], _: &mut zstd::bulk::Compressor<'_>) -> io::Result<Vec<u8>> {
    let mut width = 36;
    for row in rows.chunks_exact(40) {
        if row[37] >= 16 || row[39] > 3 || !matches!(row[38], 0 | 1 | 255 | 128) {
            width = width.max(if row[39] == 0 { 39 } else { 40 });
        }
        if row[34] != 0 || row[35] != 0 {
            width = width.max(38);
        }
    }
    if width == 39 && rows.chunks_exact(40).any(|row| row[39] != 0) {
        width = 40;
    }
    let mut data = Vec::with_capacity(rows.len() / 40 * width);
    for row in rows.chunks_exact(40) {
        if width >= 39 {
            data.extend_from_slice(&row[..width]);
            continue;
        }
        let result = match row[38] {
            0 => 0,
            1 => 1,
            255 => 2,
            _ => 3,
        };
        data.extend_from_slice(&row[..width - 2]);
        data.extend_from_slice(&[row[36], row[37] | result << 4 | row[39] << 6]);
    }
    Ok(data)
}

fn decode_custom(
    data: &[u8],
    out: &mut Vec<u8>,
    expected: usize,
    _: &mut zstd::bulk::Decompressor<'_>,
) -> io::Result<()> {
    let records = expected / 40;
    let width = data.len() / records;
    if !matches!(width, 36 | 38 | 39 | 40) || data.len() != records * width {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid fixed PSV frame size",
        ));
    }
    out.resize(expected, 0);
    for (src, row) in data.chunks_exact(width).zip(out.chunks_exact_mut(40)) {
        match width {
            36 | 38 => {
                row[..width - 2].copy_from_slice(&src[..width - 2]);
                let high = src[width - 1];
                row[36] = src[width - 2];
                row[37] = high & 15;
                row[38] = [0, 1, 255, 128][usize::from(high >> 4 & 3)];
                row[39] = high >> 6;
            }
            _ => row[..width].copy_from_slice(src),
        }
    }
    Ok(())
}

fn invalid(path: &Path, detail: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{} is not a seekable PSV file: {detail}", path.display()),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    offset: u64,
    compressed: u32,
    first_record: u64,
    records: u32,
    checksum: Option<u32>,
}

/// The seek table of one compressed PSV file.
#[derive(Debug)]
pub struct SeekTable {
    custom: bool,
    frames: Vec<Frame>,
    total_records: u64,
}

impl SeekTable {
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut file = File::open(path)?;
        Self::read(&mut file, path)
    }

    fn read(file: &mut File, path: &Path) -> io::Result<Self> {
        let file_size = file.metadata()?.len();
        if file_size < SKIPPABLE_HEADER_BYTES + FOOTER_BYTES {
            return Err(invalid(path, "file is too short to hold a seek table"));
        }
        let mut footer = [0_u8; FOOTER_BYTES as usize];
        file.seek(SeekFrom::Start(file_size - FOOTER_BYTES))?;
        file.read_exact(&mut footer)?;
        let magic = u32::from_le_bytes(footer[5..9].try_into().unwrap());
        let custom = magic == CUSTOM_MAGIC;
        if !custom && magic != SEEKABLE_MAGIC {
            return Err(invalid(
                path,
                "no seek table at the end of the file (a plain zstd stream cannot be read \
                 from the middle; convert the uncompressed PSV with psv-zstd compress)",
            ));
        }
        let frame_count = u64::from(u32::from_le_bytes(footer[0..4].try_into().unwrap()));
        let descriptor = footer[4];
        if descriptor & RESERVED_BITS != 0 {
            return Err(invalid(path, "seek table uses reserved descriptor bits"));
        }
        let has_checksum = descriptor & CHECKSUM_FLAG != 0;
        if custom && (!has_checksum || descriptor != CHECKSUM_FLAG || frame_count == 0) {
            return Err(invalid(path, "invalid psvf descriptor or empty index"));
        }
        let entry_bytes: u64 = if has_checksum { 12 } else { 8 };
        let table_bytes = frame_count * entry_bytes + FOOTER_BYTES;
        if table_bytes + SKIPPABLE_HEADER_BYTES > file_size {
            return Err(invalid(path, "seek table is larger than the file"));
        }
        let data_end = file_size - table_bytes - SKIPPABLE_HEADER_BYTES;
        let mut header = [0_u8; SKIPPABLE_HEADER_BYTES as usize];
        file.seek(SeekFrom::Start(data_end))?;
        file.read_exact(&mut header)?;
        if u32::from_le_bytes(header[0..4].try_into().unwrap()) != SKIPPABLE_MAGIC
            || u64::from(u32::from_le_bytes(header[4..8].try_into().unwrap())) != table_bytes
        {
            return Err(invalid(
                path,
                "seek table frame header does not match its footer",
            ));
        }
        let mut entries = vec![0_u8; (frame_count * entry_bytes) as usize];
        file.read_exact(&mut entries)?;
        let mut frames = Vec::with_capacity(frame_count as usize);
        let mut offset = 0_u64;
        let mut total_records = 0_u64;
        for (index, entry) in entries.chunks_exact(entry_bytes as usize).enumerate() {
            let compressed = u32::from_le_bytes(entry[0..4].try_into().unwrap());
            let decompressed = u64::from(u32::from_le_bytes(entry[4..8].try_into().unwrap()));
            // An empty frame would be skipped by every reader, so a damaged entry claiming
            // zero bytes could hide a whole frame from verification.
            if decompressed == 0 || !decompressed.is_multiple_of(PSV_RECORD_BYTES) {
                return Err(invalid(
                    path,
                    format!(
                        "frame {index} decompresses to {decompressed} bytes, not a positive \
                         whole number of {PSV_RECORD_BYTES}-byte PSV records"
                    ),
                ));
            }
            let records = (decompressed / PSV_RECORD_BYTES) as u32;
            frames.push(Frame {
                offset,
                compressed,
                first_record: total_records,
                records,
                checksum: has_checksum
                    .then(|| u32::from_le_bytes(entry[8..12].try_into().unwrap())),
            });
            offset += u64::from(compressed);
            total_records += u64::from(records);
        }
        // Custom files have an odd length so even a raw PSV/HCPE reader
        // will reject them. An optional single pad byte precedes the index.
        if custom && !offset.is_multiple_of(2) {
            file.seek(SeekFrom::Start(offset))?;
            let mut pad = [0u8];
            file.read_exact(&mut pad)?;
            if pad != [0] {
                return Err(invalid(path, "invalid padding"));
            }
            offset += 1;
        }
        if offset != data_end {
            return Err(invalid(
                path,
                format!(
                    "seek table covers {offset} bytes of frames but the frames end at byte \
                     {data_end} (truncated or modified file)"
                ),
            ));
        }
        Ok(Self {
            custom,
            frames,
            total_records,
        })
    }

    pub fn total_records(&self) -> u64 {
        self.total_records
    }

    /// Size of the uncompressed PSV in bytes.
    pub fn psv_bytes(&self) -> u64 {
        self.total_records * PSV_RECORD_BYTES
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    fn frame_containing(&self, record: u64) -> usize {
        self.frames
            .partition_point(|frame| frame.first_record + u64::from(frame.records) <= record)
    }
}

/// Uncompressed PSV size of a compressed PSV file, read from its seek table.
pub fn psv_bytes(path: &Path) -> io::Result<u64> {
    Ok(SeekTable::open(path)?.psv_bytes())
}

type FrameResult = io::Result<Vec<u8>>;

struct DecodeWorker {
    ready: mpsc::Receiver<FrameResult>,
    spare: mpsc::Sender<Vec<u8>>,
    handle: thread::JoinHandle<()>,
}

/// Reads the uncompressed bytes of records `[start, end)` of a compressed PSV file.
///
/// Frames are decompressed ahead of the consumer by `threads` decoder threads. Decoder `w`
/// handles every frame whose position in the range is congruent to `w` modulo the thread
/// count and the consumer takes frames from the decoders in the same rotation, so bytes are
/// returned in file order. Each decoder keeps at most `PREFETCH_FRAMES + 2` frame buffers in
/// flight and recycles them through its `spare` channel.
///
/// The decoders start on the first read, so a reader that is opened and then replaced without
/// being read (for example by a resume that seeks to a saved position) decompresses nothing.
pub struct ZstdPsvReader {
    path: PathBuf,
    table: Arc<SeekTable>,
    workers: Vec<DecodeWorker>,
    threads: usize,
    verify_checksums: bool,
    first_frame: usize,
    frame_count: usize,
    next_slot: usize,
    start: u64,
    end: u64,
    current: Vec<u8>,
    current_worker: Option<usize>,
    pos: usize,
    limit: usize,
    failed: bool,
}

const PREFETCH_FRAMES: usize = 2;

impl ZstdPsvReader {
    /// Opens records `[start, end)` (record numbers, not bytes).
    pub fn open(path: &Path, start: u64, end: u64) -> io::Result<Self> {
        Self::with_table(path, Arc::new(SeekTable::open(path)?), start, end)
    }

    /// [`Self::open`] with a seek table already read from `path`.
    pub fn with_table(
        path: &Path,
        table: Arc<SeekTable>,
        start: u64,
        end: u64,
    ) -> io::Result<Self> {
        Self::spawn(path, table, start, end, decode_threads(), false)
    }

    fn spawn(
        path: &Path,
        table: Arc<SeekTable>,
        start: u64,
        end: u64,
        threads: usize,
        verify_checksums: bool,
    ) -> io::Result<Self> {
        if start > end || end > table.total_records {
            return Err(io::Error::other(format!(
                "record range [{start}, {end}) is outside the {} records of {}",
                table.total_records,
                path.display()
            )));
        }
        let (first_frame, frame_count) = if start == end {
            (0, 0)
        } else {
            let first = table.frame_containing(start);
            let last = table.frame_containing(end - 1);
            (first, last - first + 1)
        };
        Ok(Self {
            path: path.to_path_buf(),
            table,
            workers: Vec::new(),
            threads: threads.max(1).min(frame_count.max(1)),
            verify_checksums,
            first_frame,
            frame_count,
            next_slot: 0,
            start,
            end,
            current: Vec::new(),
            current_worker: None,
            pos: 0,
            limit: 0,
            failed: false,
        })
    }

    fn start_workers(&mut self) -> io::Result<()> {
        let (first_frame, frame_count, threads) =
            (self.first_frame, self.frame_count, self.threads);
        for worker in 0..threads {
            let (ready_tx, ready) = mpsc::sync_channel(PREFETCH_FRAMES);
            let (spare, spare_rx) = mpsc::channel();
            let job = DecodeJob {
                file: File::open(&self.path)?,
                path: self.path.clone(),
                table: Arc::clone(&self.table),
                frames: (first_frame + worker..first_frame + frame_count).step_by(threads),
                verify_checksums: self.verify_checksums,
                ready: ready_tx,
                spare: spare_rx,
            };
            let handle = thread::Builder::new()
                .name(format!("zstd-psv-{worker}"))
                .spawn(move || decode_frames(job))?;
            self.workers.push(DecodeWorker {
                ready,
                spare,
                handle,
            });
        }
        Ok(())
    }

    fn advance(&mut self) -> io::Result<bool> {
        if let Some(worker) = self.current_worker.take() {
            let _ = self.workers[worker]
                .spare
                .send(std::mem::take(&mut self.current));
        }
        if self.next_slot == self.frame_count {
            return Ok(false);
        }
        if self.workers.is_empty() {
            self.start_workers()?;
        }
        let worker = self.next_slot % self.workers.len();
        let frame = self.table.frames[self.first_frame + self.next_slot];
        let buffer = match self.workers[worker].ready.recv() {
            Ok(Ok(buffer)) => buffer,
            Ok(Err(error)) => return Err(error),
            Err(_) => {
                return Err(io::Error::other(format!(
                    "zstd decoder thread for {} stopped",
                    self.path.display()
                )));
            }
        };
        let frame_end = frame.first_record + u64::from(frame.records);
        let lo = self.start.max(frame.first_record) - frame.first_record;
        let hi = self.end.min(frame_end) - frame.first_record;
        self.current = buffer;
        self.current_worker = Some(worker);
        self.pos = (lo * PSV_RECORD_BYTES) as usize;
        self.limit = (hi * PSV_RECORD_BYTES) as usize;
        self.next_slot += 1;
        Ok(true)
    }
}

impl Read for ZstdPsvReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.failed {
            return Err(io::Error::other(format!(
                "compressed PSV reader for {} already failed",
                self.path.display()
            )));
        }
        loop {
            if self.pos < self.limit {
                let n = buf.len().min(self.limit - self.pos);
                buf[..n].copy_from_slice(&self.current[self.pos..self.pos + n]);
                self.pos += n;
                return Ok(n);
            }
            match self.advance() {
                Ok(true) => {}
                Ok(false) => return Ok(0),
                Err(error) => {
                    self.failed = true;
                    return Err(error);
                }
            }
        }
    }
}

impl Drop for ZstdPsvReader {
    fn drop(&mut self) {
        // Dropping the channels makes a decoder blocked on `send` or on a spare buffer exit.
        for worker in std::mem::take(&mut self.workers) {
            drop(worker.ready);
            drop(worker.spare);
            let _ = worker.handle.join();
        }
    }
}

struct DecodeJob {
    file: File,
    path: PathBuf,
    table: Arc<SeekTable>,
    frames: std::iter::StepBy<std::ops::Range<usize>>,
    verify_checksums: bool,
    ready: mpsc::SyncSender<FrameResult>,
    spare: mpsc::Receiver<Vec<u8>>,
}

fn decode_frames(mut job: DecodeJob) {
    let mut decompressor = match zstd::bulk::Decompressor::new() {
        Ok(decompressor) => decompressor,
        Err(error) => {
            let _ = job.ready.send(Err(error));
            return;
        }
    };
    let mut compressed = Vec::new();
    let mut allocated = 0;
    for index in job.frames.clone() {
        let mut buffer = match job.spare.try_recv() {
            Ok(buffer) => buffer,
            Err(_) if allocated < PREFETCH_FRAMES + 2 => {
                allocated += 1;
                Vec::new()
            }
            Err(_) => match job.spare.recv() {
                Ok(buffer) => buffer,
                Err(_) => return,
            },
        };
        let frame = job.table.frames[index];
        let result = decode_frame(
            &mut job,
            &mut decompressor,
            &mut compressed,
            &mut buffer,
            index,
            frame,
        );
        let failed = result.is_err();
        if job.ready.send(result.map(|()| buffer)).is_err() || failed {
            return;
        }
    }
}

fn decode_frame(
    job: &mut DecodeJob,
    decompressor: &mut zstd::bulk::Decompressor<'_>,
    compressed: &mut Vec<u8>,
    buffer: &mut Vec<u8>,
    index: usize,
    frame: Frame,
) -> io::Result<()> {
    let context = |error: io::Error| {
        io::Error::new(
            error.kind(),
            format!(
                "failed to read zstd frame {index} of {}: {error}",
                job.path.display()
            ),
        )
    };
    compressed.resize(frame.compressed as usize, 0);
    job.file
        .seek(SeekFrom::Start(frame.offset))
        .and_then(|_| job.file.read_exact(compressed))
        .map_err(context)?;
    let expected = frame.records as usize * PSV_RECORD_BYTES as usize;
    buffer.clear();
    buffer.reserve_exact(expected);
    let written = if job.table.custom {
        decode_custom(compressed, buffer, expected, decompressor).map_err(context)?;
        buffer.len()
    } else {
        decompressor
            .decompress_to_buffer(compressed.as_slice(), buffer)
            .map_err(context)?
    };
    if written != expected {
        return Err(context(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("decompressed {written} bytes, seek table says {expected}"),
        )));
    }
    if (job.verify_checksums || job.table.custom)
        && let Some(checksum) = frame.checksum
        && xxh64(buffer, 0) as u32 != checksum
    {
        return Err(context(io::Error::new(
            io::ErrorKind::InvalidData,
            "checksum of the decompressed data does not match the seek table",
        )));
    }
    Ok(())
}

/// Size of a custom container without creating output. The sample is a
/// prefix of whole frames. Only an exhaustive measurement is exact.
#[derive(Debug)]
pub struct SizeEstimate {
    pub input_bytes: u64,
    pub sampled_bytes: u64,
    pub sampled_payload: u64,
    pub projected_bytes: u64,
}

/// Measure the same frame encoding as the psvf writer. Zero means all frames.
pub fn estimate_custom(
    input: &Path,
    level: i32,
    records_per_frame: u32,
    limit: u64,
) -> io::Result<SizeEstimate> {
    if is_zstd_path(input) || TeacherFormat::for_path(input)? != TeacherFormat::Psv {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "plain PSV required",
        ));
    }
    let mut file = File::open(input)?;
    let input_bytes = file.metadata()?.len();
    let frame = u64::from(records_per_frame) * PSV_RECORD_BYTES;
    if frame == 0
        || frame > u64::from(u32::MAX)
        || input_bytes == 0
        || !input_bytes.is_multiple_of(PSV_RECORD_BYTES)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid frame size or PSV length",
        ));
    }
    let frames = input_bytes.div_ceil(frame);
    let table = frames * SEEK_ENTRY_BYTES + FOOTER_BYTES;
    if table > u64::from(u32::MAX) {
        return Err(io::Error::other("seek table exceeds 4 GiB"));
    }
    let sampled_bytes = if limit == 0 {
        input_bytes
    } else {
        input_bytes.min(frame.saturating_mul(limit))
    };
    let mut remaining = sampled_bytes;
    let mut sampled_payload = 0u64;
    let mut compressor = zstd::bulk::Compressor::new(level)?;
    let mut buf = vec![0; frame.min(remaining) as usize];
    while remaining > 0 {
        let chunk = &mut buf[..frame.min(remaining) as usize];
        file.read_exact(chunk)?;
        sampled_payload += encode_custom(chunk, &mut compressor)?.len() as u64;
        remaining -= chunk.len() as u64;
    }
    let payload = u64::try_from(
        (u128::from(sampled_payload) * u128::from(input_bytes)).div_ceil(u128::from(sampled_bytes)),
    )
    .map_err(|_| io::Error::other("container too large"))?;
    let projected_bytes = payload + payload % 2 + table + SKIPPABLE_HEADER_BYTES;
    Ok(SizeEstimate {
        input_bytes,
        sampled_bytes,
        sampled_payload,
        projected_bytes,
    })
}

/// Settings for [`compress_psv`].
#[derive(Clone, Debug)]
pub struct CompressOptions {
    pub level: i32,
    pub records_per_frame: u32,
    pub threads: usize,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            level: 1,
            records_per_frame: DEFAULT_RECORDS_PER_FRAME,
            threads: 4,
        }
    }
}

/// Result of [`compress_psv`] or [`verify_psv`].
#[derive(Clone, Debug)]
pub struct ContainerReport {
    pub records: u64,
    pub frames: usize,
    pub psv_bytes: u64,
    pub compressed_bytes: u64,
    /// XXH64 (seed 0) of the whole uncompressed PSV.
    pub content_xxh64: u64,
    pub compress_seconds: f64,
    pub verify_seconds: f64,
}

/// Suffix of the temporary file that [`compress_psv`] writes next to the output
/// (`.<output name>.<random>.partial`, or `.psv-zstd-<random>.partial` for a long name). A
/// killed conversion may leave it behind. It is safe to delete, and its name does not tell
/// whether verification finished.
pub const PARTIAL_SUFFIX: &str = ".partial";

const FALLBACK_PARTIAL_PREFIX: &str = ".psv-zstd-";

/// Compresses the uncompressed PSV `input` into the seekable container `output`.
///
/// The container is written to a temporary file created exclusively in the output directory
/// (see [`PARTIAL_SUFFIX`]), synced, then decompressed again from that file: the record count,
/// every frame's checksum and the XXH64 of the whole decompressed stream must match the input.
/// Only then is it moved to `output` without replacing anything; if `output` exists by then,
/// the call fails and the temporary file is removed.
pub fn compress_psv(
    input: &Path,
    output: &Path,
    options: &CompressOptions,
) -> io::Result<ContainerReport> {
    if !is_zstd_path(output) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("output {} must end in .zst or .psvf", output.display()),
        ));
    }
    TeacherFormat::for_path(output)?;
    let input_format = TeacherFormat::for_path(input)?;
    if is_zstd_path(input) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("input {} is already compressed", input.display()),
        ));
    }
    if input_format == TeacherFormat::Hcpe {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "input {} is HCPE; only PSV can be compressed",
                input.display()
            ),
        ));
    }
    if options.records_per_frame == 0
        || u64::from(options.records_per_frame) * PSV_RECORD_BYTES > u64::from(u32::MAX)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "records per frame must be in 1..=107374182",
        ));
    }
    if output.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("output {} already exists", output.display()),
        ));
    }
    let input_file = File::open(input)?;
    let psv_bytes = input_file.metadata()?.len();
    if psv_bytes == 0 || !psv_bytes.is_multiple_of(PSV_RECORD_BYTES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "input {} size {psv_bytes} is not a positive multiple of the PSV record size \
                 ({PSV_RECORD_BYTES} bytes)",
                input.display()
            ),
        ));
    }
    let frame_bytes = u64::from(options.records_per_frame) * PSV_RECORD_BYTES;
    let frame_count = psv_bytes.div_ceil(frame_bytes);
    // The seek table stores the frame count and its own length as 32-bit fields.
    if frame_count > u64::from(u32::MAX)
        || frame_count * SEEK_ENTRY_BYTES + FOOTER_BYTES > u64::from(u32::MAX)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{frame_count} frames do not fit in a seek table; raise --records-per-frame"),
        ));
    }

    let parent = match output.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let partial = create_partial(parent, output)?;
    let started = Instant::now();
    let (content_xxh64, compressed_bytes, frames) = write_container(
        input_file,
        psv_bytes,
        partial.as_file().try_clone()?,
        options,
        custom_path(output),
    )?;
    let compress_seconds = started.elapsed().as_secs_f64();

    let verified = verify_psv(partial.path(), options.threads)?;
    let mismatch = if verified.records != psv_bytes / PSV_RECORD_BYTES {
        Some(format!(
            "{} records read back, input has {}",
            verified.records,
            psv_bytes / PSV_RECORD_BYTES
        ))
    } else if verified.content_xxh64 != content_xxh64 {
        Some(format!(
            "content XXH64 {:016x} read back, input has {content_xxh64:016x}",
            verified.content_xxh64
        ))
    } else {
        None
    };
    if let Some(mismatch) = mismatch {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "verification of the compressed output failed ({mismatch}); no output was written"
            ),
        ));
    }
    partial.persist_noclobber(output).map_err(|error| {
        io::Error::new(
            error.error.kind(),
            format!("cannot publish {}: {}", output.display(), error.error),
        )
    })?;
    if let Err(error) = sync_dir(parent) {
        eprintln!(
            "warning: {} was published, but syncing its directory failed: {error}; the new \
             file may not survive a crash or power loss",
            output.display()
        );
    }
    Ok(ContainerReport {
        records: verified.records,
        frames,
        psv_bytes,
        compressed_bytes,
        content_xxh64,
        compress_seconds,
        verify_seconds: verified.verify_seconds,
    })
}

/// Exclusively creates `.<output name>.<random>.partial` in `parent`. The file is removed when
/// the handle is dropped unless it has been persisted.
fn create_partial(parent: &Path, output: &Path) -> io::Result<tempfile::NamedTempFile> {
    let mut prefix = std::ffi::OsString::from(".");
    prefix.push(output.file_name().unwrap_or_default());
    prefix.push(".");
    let mut builder = tempfile::Builder::new();
    builder.prefix(&prefix).suffix(PARTIAL_SUFFIX);
    // The published teacher keeps the temporary file's mode; 0666 lets the umask decide it,
    // as for a file created with `File::create`, instead of the 0600 default of tempfile.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(std::fs::Permissions::from_mode(0o666));
    }
    match builder.tempfile_in(parent) {
        Ok(file) => Ok(file),
        // A long output name can fit the file-name limit while the temporary name does not.
        Err(_) => builder.prefix(FALLBACK_PARTIAL_PREFIX).tempfile_in(parent),
    }
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> io::Result<()> {
    Ok(())
}

struct CompressedFrame {
    data: Vec<u8>,
    decompressed: u32,
    checksum: u32,
}

/// Reads `input` in frame-sized chunks on one thread, compresses them on `threads` threads
/// and writes the frames in input order followed by the seek table.
fn write_container(
    input: File,
    psv_bytes: u64,
    output: File,
    options: &CompressOptions,
    custom: bool,
) -> io::Result<(u64, u64, usize)> {
    let frame_bytes = u64::from(options.records_per_frame) * PSV_RECORD_BYTES;
    let frame_count = psv_bytes.div_ceil(frame_bytes) as usize;
    let threads = options.threads.max(1).min(frame_count);
    let mut output = BufWriter::with_capacity(8 << 20, output);

    let mut chunk_txs = Vec::with_capacity(threads);
    let mut result_rxs = Vec::with_capacity(threads);
    let mut workers = Vec::with_capacity(threads);
    for _ in 0..threads {
        let (chunk_tx, chunk_rx) = mpsc::sync_channel::<Vec<u8>>(2);
        let (result_tx, result_rx) = mpsc::sync_channel::<io::Result<CompressedFrame>>(2);
        let level = options.level;
        workers.push(thread::spawn(move || {
            let mut compressor = match zstd::bulk::Compressor::new(level) {
                Ok(compressor) => compressor,
                Err(error) => {
                    let _ = result_tx.send(Err(error));
                    return;
                }
            };
            for chunk in chunk_rx {
                let result = if custom {
                    encode_custom(&chunk, &mut compressor)
                } else {
                    compressor.compress(&chunk)
                }
                .map(|data| CompressedFrame {
                    data,
                    decompressed: chunk.len() as u32,
                    checksum: xxh64(&chunk, 0) as u32,
                });
                if result_tx.send(result).is_err() {
                    return;
                }
            }
        }));
        chunk_txs.push(chunk_tx);
        result_rxs.push(result_rx);
    }
    let reader = thread::spawn(move || -> io::Result<u64> {
        let mut input = BufReader::with_capacity(8 << 20, input);
        let mut hasher = Xxh64::new(0);
        let mut remaining = psv_bytes;
        for frame in 0..frame_count {
            let len = remaining.min(frame_bytes) as usize;
            let mut chunk = vec![0_u8; len];
            input.read_exact(&mut chunk)?;
            hasher.update(&chunk);
            remaining -= len as u64;
            if chunk_txs[frame % chunk_txs.len()].send(chunk).is_err() {
                return Err(io::Error::other("compression thread stopped"));
            }
        }
        let mut tail = [0_u8; 1];
        if input.read(&mut tail)? != 0 {
            return Err(io::Error::other("input grew during compression"));
        }
        Ok(hasher.digest())
    });

    let mut entries = Vec::with_capacity(frame_count * SEEK_ENTRY_BYTES as usize);
    let mut compressed_total = 0_u64;
    let mut write_result = Ok(());
    let mut workers_stopped = false;
    for frame in 0..frame_count {
        let received = match result_rxs[frame % threads].recv() {
            Ok(result) => result,
            Err(_) => {
                workers_stopped = true;
                Err(io::Error::other("compression thread stopped"))
            }
        };
        let written = received.and_then(|frame| {
            let compressed = u32::try_from(frame.data.len())
                .map_err(|_| io::Error::other("compressed frame exceeds 4 GiB"))?;
            if custom
                && compressed_total
                    + u64::from(compressed)
                    + frame_count as u64 * SEEK_ENTRY_BYTES
                    + SKIPPABLE_HEADER_BYTES
                    + FOOTER_BYTES
                    >= psv_bytes
            {
                return Err(io::Error::other(
                    "psvf would not shrink this input including the index; keep the original PSV",
                ));
            }
            output.write_all(&frame.data)?;
            entries.extend_from_slice(&compressed.to_le_bytes());
            entries.extend_from_slice(&frame.decompressed.to_le_bytes());
            entries.extend_from_slice(&frame.checksum.to_le_bytes());
            compressed_total += u64::from(compressed);
            Ok(())
        });
        if let Err(error) = written {
            write_result = Err(error);
            break;
        }
    }
    drop(result_rxs);
    let reader_result = reader
        .join()
        .unwrap_or_else(|_| Err(io::Error::other("input reader panicked")));
    for worker in workers {
        let _ = worker.join();
    }
    // Workers stop early only after the reader has dropped their input, so the reader's
    // error is then the root cause; otherwise the write-side error is.
    let content_xxh64 = match (reader_result, write_result) {
        (Ok(hash), Ok(())) => hash,
        (Err(error), Ok(())) | (Ok(_), Err(error)) => return Err(error),
        (Err(reader), Err(writer)) => return Err(if workers_stopped { reader } else { writer }),
    };

    let table_bytes = u32::try_from(entries.len() as u64 + FOOTER_BYTES)
        .map_err(|_| io::Error::other("seek table exceeds 4 GiB; use larger frames"))?;
    let frames_u32 = u32::try_from(frame_count)
        .map_err(|_| io::Error::other("too many frames; use larger frames"))?;
    if custom && !compressed_total.is_multiple_of(2) {
        output.write_all(&[0])?;
        compressed_total += 1;
    }
    output.write_all(&SKIPPABLE_MAGIC.to_le_bytes())?;
    output.write_all(&table_bytes.to_le_bytes())?;
    output.write_all(&entries)?;
    output.write_all(&frames_u32.to_le_bytes())?;
    output.write_all(&[CHECKSUM_FLAG])?;
    let magic = if custom { CUSTOM_MAGIC } else { SEEKABLE_MAGIC };
    output.write_all(&magic.to_le_bytes())?;
    let file = output.into_inner().map_err(|error| error.into_error())?;
    file.sync_all()?;
    let total = compressed_total + SKIPPABLE_HEADER_BYTES + u64::from(table_bytes);
    Ok((content_xxh64, total, frame_count))
}

/// Decompresses every frame of `path` from disk, checking each frame's length and seek-table
/// checksum, and returns the record count and the XXH64 of the whole decompressed stream.
pub fn verify_psv(path: &Path, threads: usize) -> io::Result<ContainerReport> {
    let started = Instant::now();
    let table = Arc::new(SeekTable::open(path)?);
    if table.frames.iter().any(|frame| frame.checksum.is_none()) {
        return Err(invalid(path, "seek table has no frame checksums"));
    }
    let records = table.total_records;
    let frames = table.frame_count();
    let compressed_bytes = std::fs::metadata(path)?.len();
    let mut reader = ZstdPsvReader::spawn(path, table, 0, records, threads, true)?;
    let mut hasher = Xxh64::new(0);
    let mut buffer = vec![0_u8; 4 << 20];
    let mut psv_bytes = 0_u64;
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
        psv_bytes += n as u64;
    }
    if psv_bytes != records * PSV_RECORD_BYTES {
        return Err(invalid(
            path,
            format!("decompressed {psv_bytes} bytes, seek table says {records} records"),
        ));
    }
    Ok(ContainerReport {
        records,
        frames,
        psv_bytes,
        compressed_bytes,
        content_xxh64: hasher.digest(),
        compress_seconds: 0.0,
        verify_seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_psv(dir: &Path, records: u64) -> PathBuf {
        let path = dir.join("input.psv");
        let mut data = Vec::with_capacity((records * PSV_RECORD_BYTES) as usize);
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for record in 0..records {
            for byte in 0..PSV_RECORD_BYTES {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // Low-entropy bytes so the frames actually compress.
                data.push(if byte < 8 {
                    (record >> (byte * 8)) as u8
                } else {
                    (state >> 61) as u8
                });
            }
        }
        std::fs::write(&path, data).unwrap();
        path
    }

    fn options(records_per_frame: u32, threads: usize) -> CompressOptions {
        CompressOptions {
            level: 1,
            records_per_frame,
            threads,
        }
    }

    fn read_range(path: &Path, start: u64, end: u64, threads: usize) -> Vec<u8> {
        let table = Arc::new(SeekTable::open(path).unwrap());
        let mut reader = ZstdPsvReader::spawn(path, table, start, end, threads, false).unwrap();
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        out
    }

    #[test]
    fn round_trip_matches_every_record_range() {
        let dir = tempfile::tempdir().unwrap();
        let input = synthetic_psv(dir.path(), 1_003);
        let output = dir.path().join("out.psv.zst");
        let report = compress_psv(&input, &output, &options(100, 3)).unwrap();
        assert_eq!(report.records, 1_003);
        assert_eq!(report.frames, 11);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        assert_eq!(psv_bytes(&output).unwrap(), 1_003 * PSV_RECORD_BYTES);

        let original = std::fs::read(&input).unwrap();
        let mut decoded = Vec::new();
        zstd::stream::read::Decoder::new(File::open(&output).unwrap())
            .unwrap()
            .read_to_end(&mut decoded)
            .unwrap();
        assert_eq!(decoded, original, "a plain zstd decoder reads the file");
        let bytes = |start: u64, end: u64| {
            original[(start * PSV_RECORD_BYTES) as usize..(end * PSV_RECORD_BYTES) as usize]
                .to_vec()
        };
        for (start, end) in [
            (0, 1_003),
            (0, 0),
            (1_003, 1_003),
            (99, 101),
            (100, 200),
            (350, 351),
            (999, 1_003),
        ] {
            for threads in [1, 2, 4] {
                assert_eq!(
                    read_range(&output, start, end, threads),
                    bytes(start, end),
                    "range [{start}, {end}) threads {threads}"
                );
            }
        }
    }

    #[test]
    fn existing_output_and_misaligned_input_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let input = synthetic_psv(dir.path(), 10);
        let output = dir.path().join("out.psv.zst");
        std::fs::write(&output, b"keep").unwrap();
        assert_eq!(
            compress_psv(&input, &output, &options(4, 1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"keep");

        let torn = dir.path().join("torn.psv");
        std::fs::write(&torn, vec![0_u8; 41]).unwrap();
        let torn_output = dir.path().join("torn.psv.zst");
        assert!(compress_psv(&torn, &torn_output, &options(4, 1)).is_err());
        assert!(!torn_output.exists());
        let hcpe = dir.path().join("teacher.hcpe");
        std::fs::write(&hcpe, vec![0_u8; 760]).unwrap();
        assert!(compress_psv(&hcpe, &dir.path().join("teacher.psv.zst"), &options(4, 1)).is_err());
        assert!(
            compress_psv(&input, &dir.path().join("frames.psv.zst"), &options(1, 1)).is_ok(),
            "one record per frame is representable for small inputs"
        );
        let mut names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "frames.psv.zst",
                "input.psv",
                "out.psv.zst",
                "teacher.hcpe",
                "torn.psv"
            ],
            "failed conversions leave no output or temporary file"
        );
    }

    #[test]
    fn corrupted_frame_fails_verification_and_truncation_fails_open() {
        let dir = tempfile::tempdir().unwrap();
        let input = synthetic_psv(dir.path(), 300);
        let output = dir.path().join("out.psv.zst");
        compress_psv(&input, &output, &options(100, 2)).unwrap();
        let mut bytes = std::fs::read(&output).unwrap();

        let truncated = dir.path().join("truncated.psv.zst");
        std::fs::write(&truncated, &bytes[..bytes.len() - 1]).unwrap();
        assert!(SeekTable::open(&truncated).is_err());

        let plain = dir.path().join("plain.psv.zst");
        std::fs::write(
            &plain,
            zstd::bulk::compress(&std::fs::read(&input).unwrap(), 1).unwrap(),
        )
        .unwrap();
        let message = SeekTable::open(&plain).unwrap_err().to_string();
        assert!(message.contains("no seek table"), "{message}");

        // A damaged entry claiming an empty frame must not let readers skip that frame.
        let table_start = bytes.len() - (FOOTER_BYTES + 3 * SEEK_ENTRY_BYTES) as usize;
        let mut empty_entry = bytes.clone();
        empty_entry[table_start + 4..table_start + 8].copy_from_slice(&0_u32.to_le_bytes());
        let empty = dir.path().join("empty-entry.psv.zst");
        std::fs::write(&empty, &empty_entry).unwrap();
        let message = SeekTable::open(&empty).unwrap_err().to_string();
        assert!(
            message.contains("frame 0 decompresses to 0 bytes"),
            "{message}"
        );

        // Flip one byte of the last literal section of frame 0; zstd itself may or may not
        // notice, but the seek-table checksum must.
        let table = SeekTable::open(&output).unwrap();
        let frame = table.frames[0];
        let target = (frame.offset + u64::from(frame.compressed) - 4) as usize;
        bytes[target] ^= 0x55;
        let corrupt = dir.path().join("corrupt.psv.zst");
        std::fs::write(&corrupt, &bytes).unwrap();
        assert!(verify_psv(&corrupt, 2).is_err());
    }

    #[test]
    fn dropping_a_partially_read_reader_stops_its_decoders() {
        let dir = tempfile::tempdir().unwrap();
        let input = synthetic_psv(dir.path(), 2_000);
        let output = dir.path().join("out.psv.zst");
        compress_psv(&input, &output, &options(10, 2)).unwrap();
        let unread = ZstdPsvReader::open(&output, 1_000, 2_000).unwrap();
        assert!(
            unread.workers.is_empty(),
            "decoders start on the first read"
        );
        drop(unread);
        let mut reader = ZstdPsvReader::open(&output, 0, 2_000).unwrap();
        let mut record = [0_u8; PSV_RECORD_BYTES as usize];
        reader.read_exact(&mut record).unwrap();
        drop(reader);
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test]
    fn indexed_round_trip_and_no_growth() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("rows.psv");
        let c = dir.path().join("rows.psvf");
        let mut bytes = include_bytes!("../../shogi-format/tests/data/sample.psv").repeat(10);
        bytes[37] = 255;
        bytes[39] = 241;
        std::fs::write(&p, &bytes).unwrap();
        let opts = CompressOptions {
            threads: 2,
            records_per_frame: 123,
            ..Default::default()
        };
        let report = compress_psv(&p, &c, &opts).unwrap();
        assert!(report.compressed_bytes < report.psv_bytes);
        let estimate = estimate_custom(&p, opts.level, opts.records_per_frame, 0).unwrap();
        assert_eq!(estimate.projected_bytes, report.compressed_bytes);
        assert_eq!(estimate.sampled_bytes, report.psv_bytes);
        assert_eq!(
            estimate_custom(&p, opts.level, opts.records_per_frame, 2)
                .unwrap()
                .sampled_bytes,
            2 * 123 * 40
        );
        assert_eq!(report.compressed_bytes % 2, 1);
        for (a, b) in [(0, 1000), (3, 124), (123, 947), (999, 1000), (1000, 1000)] {
            let mut read = Vec::new();
            ZstdPsvReader::open(&c, a, b)
                .unwrap()
                .read_to_end(&mut read)
                .unwrap();
            assert_eq!(read, bytes[a as usize * 40..b as usize * 40]);
        }
        let small = dir.path().join("small.psvf");
        std::fs::write(&p, [0x7f; 40]).unwrap();
        assert!(compress_psv(&p, &small, &opts).is_err());
        assert!(!small.exists());
        let mut bad = std::fs::read(&c).unwrap();
        bad[5] ^= 1;
        std::fs::write(&c, bad).unwrap();
        assert!(verify_psv(&c, 1).is_err());
        assert!(
            ZstdPsvReader::open(&c, 0, 1)
                .unwrap()
                .read_to_end(&mut Vec::new())
                .is_err()
        );
    }
}

#[cfg(test)]
#[test]
fn packed_suffix_preserves_flags_and_fallback_widths() {
    let mut compressor = zstd::bulk::Compressor::new(1).unwrap();
    let mut decompressor = zstd::bulk::Decompressor::new().unwrap();
    let mut bytes = Vec::new();
    for ply in [0u16, 255, 256, 4095] {
        for result in [0, 1, 128, 255] {
            for flags in 0..4 {
                let mut row = [0u8; 40];
                row[36..38].copy_from_slice(&ply.to_le_bytes());
                row[38] = result;
                row[39] = flags;
                bytes.extend_from_slice(&row);
            }
        }
    }
    for width in [36, 38, 40, 39] {
        match width {
            38 => bytes[35] = 221,
            40 => bytes[37] = 255,
            39 => {
                for r in bytes.chunks_exact_mut(40) {
                    r[39] = 0;
                }
            }
            _ => {}
        }
        let data = encode_custom(&bytes, &mut compressor).unwrap();
        assert_eq!(data.len(), bytes.len() / 40 * width);
        let mut decoded = Vec::new();
        decode_custom(&data, &mut decoded, bytes.len(), &mut decompressor).unwrap();
        assert_eq!(decoded, bytes);
    }
}
