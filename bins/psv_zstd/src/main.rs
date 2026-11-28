//! Converts uncompressed PSV teacher files into the seekable Zstandard container that
//! `nnue-train --data` reads directly, and verifies such containers.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use nnue_train::zstd_psv::{self, CompressOptions, ContainerReport};
use xxhash_rust::xxh64::Xxh64;

#[derive(Parser, Debug)]
#[command(
    name = "psv-zstd",
    about = "Compress PSV teacher files for nnue-train and verify compressed files"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Compress an uncompressed PSV into a seekable `.psv.zst` file. The output is written
    /// to a temporary file next to OUTPUT (named `.<name>.<random>.partial`), synced, decompressed again from that file and
    /// compared with the input (record count, per-frame checksums and a checksum of the whole
    /// content), and only then moved to OUTPUT, never replacing an existing file. The input is
    /// left unchanged.
    Compress {
        /// Uncompressed PSV file (40 bytes per position). HCPE (`.hcpe`) is rejected.
        input: PathBuf,
        /// Output path; must end in `.zst` and must not exist. Defaults to INPUT with `.zst`
        /// appended.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Zstandard compression level.
        #[arg(long, default_value_t = 1,
            value_parser = clap::value_parser!(i32).range(-7..=22))]
        level: i32,
        /// Positions per independently compressed frame. Reading from a given position
        /// decompresses the whole frame that contains it; larger frames compress slightly
        /// better.
        #[arg(long, default_value_t = zstd_psv::DEFAULT_RECORDS_PER_FRAME,
            value_parser = clap::value_parser!(u32).range(1..=107_374_182))]
        records_per_frame: u32,
        /// Compression and verification threads.
        #[arg(long, default_value_t = 4,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=256))]
        threads: usize,
    },
    /// Decompress every frame of a `.psv.zst` file and check it against the seek table.
    Verify {
        file: PathBuf,
        /// Also compare the decompressed content with this uncompressed PSV.
        #[arg(long)]
        against: Option<PathBuf>,
        /// Decompression threads.
        #[arg(long, default_value_t = 4,
            value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..=256))]
        threads: usize,
    },
}

fn default_output(input: &Path) -> PathBuf {
    let mut name = input.as_os_str().to_os_string();
    name.push(".zst");
    PathBuf::from(name)
}

fn print_report(path: &Path, report: &ContainerReport) {
    let ratio = report.compressed_bytes as f64 / report.psv_bytes.max(1) as f64;
    println!("file={}", path.display());
    println!("records={}", report.records);
    println!("frames={}", report.frames);
    println!("psv_bytes={}", report.psv_bytes);
    println!("compressed_bytes={}", report.compressed_bytes);
    println!("compressed_ratio={ratio:.4}");
    println!("content_xxh64={:016x}", report.content_xxh64);
    if report.compress_seconds > 0.0 {
        println!(
            "compress_seconds={:.1} ({:.0} MB/s of PSV)",
            report.compress_seconds,
            report.psv_bytes as f64 / report.compress_seconds / 1e6
        );
    }
    println!(
        "verify_seconds={:.1} ({:.0} MB/s of PSV)",
        report.verify_seconds,
        report.psv_bytes as f64 / report.verify_seconds.max(1e-9) / 1e6
    );
}

fn plain_xxh64(path: &Path) -> std::io::Result<(u64, u64)> {
    let mut reader = BufReader::with_capacity(8 << 20, File::open(path)?);
    let mut hasher = Xxh64::new(0);
    let mut buffer = vec![0_u8; 8 << 20];
    let mut bytes = 0_u64;
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            return Ok((bytes, hasher.digest()));
        }
        hasher.update(&buffer[..n]);
        bytes += n as u64;
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Command::Compress {
            input,
            output,
            level,
            records_per_frame,
            threads,
        } => {
            let output = output.unwrap_or_else(|| default_output(&input));
            let report = zstd_psv::compress_psv(
                &input,
                &output,
                &CompressOptions {
                    level,
                    records_per_frame,
                    threads,
                },
            )?;
            print_report(&output, &report);
        }
        Command::Verify {
            file,
            against,
            threads,
        } => {
            let report = zstd_psv::verify_psv(&file, threads)?;
            print_report(&file, &report);
            if let Some(original) = against {
                let (bytes, hash) = plain_xxh64(&original)?;
                if bytes != report.psv_bytes || hash != report.content_xxh64 {
                    return Err(format!(
                        "{} differs from {} ({bytes} bytes, XXH64 {hash:016x})",
                        file.display(),
                        original.display()
                    )
                    .into());
                }
                println!("matches={}", original.display());
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
