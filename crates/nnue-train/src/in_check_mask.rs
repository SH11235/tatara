//! 教師の各行について、手番側の玉に王手がかかっているかを記録した bitmap。
//!
//! 行 `8*j+k` を byte `j` の下位から `k` 番目の bit に置く。大きさは行数を 8 で割って切り上げた
//! byte 数で、末尾の未使用 bit は 0。行は score や勝敗に依存しないので、同じ局面が同じ順に並ぶ
//! 教師どうしで共有できる。

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use crate::dataloader::{
    TeacherFileLoader, teacher_data_bytes, teacher_data_label, teacher_format,
};

const WRITE_BLOCK: u64 = 1 << 18;
const VERIFY_BLOCK: u64 = 1024;
const VERIFY_BLOCKS: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InCheckCounts {
    pub records: u64,
    pub in_check: u64,
}

fn record_count(paths: &[impl AsRef<Path>]) -> io::Result<u64> {
    let record_bytes = teacher_format(paths)?.record_bytes();
    let bytes = teacher_data_bytes(paths)?;
    if !bytes.is_multiple_of(record_bytes) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "teacher file {} size {bytes} is not a multiple of the record size ({record_bytes} bytes)",
                teacher_data_label(paths).display()
            ),
        ));
    }
    Ok(bytes / record_bytes)
}

/// 行 `[start, end)` の bit を求める。`start` を最下位の bit に置く。
fn check_range(paths: &[impl AsRef<Path>], start: u64, end: u64) -> io::Result<Vec<u8>> {
    let record_bytes = teacher_format(paths)?.record_bytes();
    let mut loader = TeacherFileLoader::new_range(paths, start * record_bytes, end * record_bytes)?;
    let mut bits = vec![0; (end - start).div_ceil(8) as usize];
    for index in 0..end - start {
        let record = loader.next_record()?.ok_or(io::ErrorKind::UnexpectedEof)?;
        let in_check = record.is_in_check().map_err(|error| {
            io::Error::new(
                error.kind(),
                format!(
                    "{}: record {}: {error}",
                    teacher_data_label(paths).display(),
                    start + index
                ),
            )
        })?;
        bits[(index / 8) as usize] |= u8::from(in_check) << (index % 8);
    }
    Ok(bits)
}

/// `paths` を指定順に連結した教師の bitmap を作る。`progress` には書き終えた行数と全行数を渡す。
pub fn write(
    paths: &[impl AsRef<Path> + Sync],
    output: &Path,
    threads: usize,
    mut progress: impl FnMut(u64, u64),
) -> io::Result<InCheckCounts> {
    let records = record_count(paths)?;
    if records == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "teacher {} has no records",
                teacher_data_label(paths).display()
            ),
        ));
    }
    let blocks = records.div_ceil(WRITE_BLOCK);
    let next_block = AtomicU64::new(0);
    let mut in_check = 0;
    crate::artifact::write_atomic_keeping_read_only(output, |file| {
        std::thread::scope(|scope| {
            let (results, blocks_done) = mpsc::sync_channel(threads.max(1));
            for _ in 0..threads.max(1) {
                let results = results.clone();
                let next_block = &next_block;
                scope.spawn(move || {
                    loop {
                        let block = next_block.fetch_add(1, Ordering::Relaxed);
                        if block >= blocks {
                            return;
                        }
                        let start = block * WRITE_BLOCK;
                        let bits = check_range(paths, start, records.min(start + WRITE_BLOCK));
                        let failed = bits.is_err();
                        if results.send((block, bits)).is_err() || failed {
                            return;
                        }
                    }
                });
            }
            drop(results);
            let mut pending = BTreeMap::new();
            let mut written = 0;
            for (block, bits) in blocks_done {
                pending.insert(block, bits?);
                while let Some(bits) = pending.remove(&written) {
                    in_check += bits
                        .iter()
                        .map(|byte| u64::from(byte.count_ones()))
                        .sum::<u64>();
                    file.write_all(&bits)?;
                    written += 1;
                    progress(records.min(written * WRITE_BLOCK), records);
                }
            }
            if written != blocks {
                return Err(io::Error::other("check worker stopped"));
            }
            Ok(())
        })
    })?;
    Ok(InCheckCounts { records, in_check })
}

/// 教師の全体に散らした行を復号し、bitmap の値と比べる。行数の違いは大きさだけでは 7 行まで
/// 見えず、行数が同じ別の教師の bitmap も大きさでは区別できない。
pub(crate) fn verify(paths: &[impl AsRef<Path>], mask: &Path) -> io::Result<()> {
    let records = record_count(paths)?;
    let mut file = File::open(mask)?;
    let mut check = |start: u64, end: u64| -> io::Result<()> {
        let expected = check_range(paths, start, end)?;
        let mut actual = vec![0; expected.len()];
        file.seek(SeekFrom::Start(start / 8))?;
        file.read_exact(&mut actual)?;
        if !(end - start).is_multiple_of(8) {
            *actual.last_mut().unwrap() &= (1 << ((end - start) % 8)) - 1;
        }
        if actual != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "in-check mask {} does not match teacher {} between records {start} and {end}; write the mask again for this teacher",
                    mask.display(),
                    teacher_data_label(paths).display()
                ),
            ));
        }
        Ok(())
    };
    if records <= VERIFY_BLOCK * VERIFY_BLOCKS {
        return check(0, records);
    }
    for block in 0..VERIFY_BLOCKS {
        let last = records - VERIFY_BLOCK;
        let start = (u128::from(last) * u128::from(block) / u128::from(VERIFY_BLOCKS - 1)) as u64;
        check(start / 8 * 8, start + VERIFY_BLOCK)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../shogi-format/tests/data/sample.psv");
        std::fs::read(path).unwrap()
    }

    #[test]
    fn written_bits_match_each_row_across_files_and_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let sample = sample();
        let rows = WRITE_BLOCK as usize * 2 + 13;
        let data: Vec<u8> = sample.iter().copied().cycle().take(rows * 40).collect();
        let paths = [dir.path().join("a.psv"), dir.path().join("b.psv")];
        let split = (WRITE_BLOCK as usize + 5) * 40;
        std::fs::write(&paths[0], &data[..split]).unwrap();
        std::fs::write(&paths[1], &data[split..]).unwrap();
        let mask = dir.path().join("check.bits");
        let mut last = (0, 0);
        let counts = write(&paths, &mask, 3, |done, all| last = (done, all)).unwrap();
        assert_eq!(last, (rows as u64, rows as u64));

        let expected: Vec<bool> = sample
            .chunks_exact(40)
            .map(|row| {
                let mut record = shogi_format::PackedSfenValue::default();
                record.as_bytes_mut().copy_from_slice(row);
                shogi_features::threat::is_in_check(&record.decode())
            })
            .collect();
        let bits = std::fs::read(&mask).unwrap();
        assert_eq!(bits.len(), rows.div_ceil(8));
        for row in 0..bits.len() * 8 {
            let expected = row < rows && expected[row % expected.len()];
            assert_eq!(bits[row / 8] >> (row % 8) & 1 != 0, expected, "row {row}");
        }
        let in_check = (0..rows).filter(|row| expected[row % expected.len()]);
        assert_eq!(counts.records, rows as u64);
        assert_eq!(counts.in_check, in_check.count() as u64);
        assert!(counts.in_check > 0);
        verify(&paths, &mask).unwrap();
        // 連結の順が違えば、大きさが同じでも別の教師として拒否する。
        let error = verify(&[&paths[1], &paths[0]], &mask).unwrap_err();
        assert!(
            error.to_string().contains("does not match teacher"),
            "{error}"
        );
    }

    #[test]
    fn a_broken_row_fails_without_leaving_a_mask() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("broken.hcpe");
        let sample =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../shogi-format/tests/data/sample.hcpe");
        let mut data = std::fs::read(sample).unwrap();
        data[7 * 38..7 * 38 + 32].fill(0xff);
        std::fs::write(&path, data).unwrap();
        let mask = dir.path().join("check.bits");
        let error = write(&[&path], &mask, 2, |_, _| {}).unwrap_err();
        assert!(error.to_string().contains("record 7"), "{error}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}
