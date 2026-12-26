use std::time::{Duration, Instant};

use crate::cli::{Cli, InCheckMaskArgs};

pub(crate) fn run(cli: &Cli, args: &InCheckMaskArgs) -> Result<(), Box<dyn std::error::Error>> {
    if cli.data.is_empty() {
        return Err("in-check-mask requires --data".into());
    }
    if !cli.mix_data.is_empty() {
        return Err("in-check-mask writes one mask per run; pass a mixed teacher as --data".into());
    }
    let start = Instant::now();
    let mut reported = start;
    let counts = nnue_train::in_check_mask::write(
        &cli.data,
        &args.mask_output,
        cli.threads,
        |done, all| {
            if reported.elapsed() >= Duration::from_secs(10) {
                reported = Instant::now();
                eprintln!("[in-check-mask] {done}/{all} records");
            }
        },
    )?;
    println!(
        "[in-check-mask] {} | records={} in_check={} | {:.1}s",
        args.mask_output.display(),
        counts.records,
        counts.in_check,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
