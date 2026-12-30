//! Measure ordered, packed LayerStack input without CUDA.
use nnue_train::{
    dataloader::{BucketMode, BucketedLoaderOptions, BucketedPrefetchedLoader, teacher_data_bytes},
    packed_indices::PageableIndices,
    sampling::Sampling,
};
use sha2::{Digest, Sha256};
use shogi_features::{FeatureSet, ThreatProfile};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

#[cfg(target_os = "linux")]
fn cpu() -> Option<f64> {
    static RATE: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let rate = (*RATE.get_or_init(|| {
        let output = std::process::Command::new("getconf")
            .arg("CLK_TCK")
            .output()
            .ok()?;
        std::str::from_utf8(&output.stdout)
            .ok()?
            .trim()
            .parse()
            .ok()
    }))?;
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    Some((fields.next()?.parse::<f64>().ok()? + fields.next()?.parse::<f64>().ok()?) / rate)
}

#[cfg(windows)]
fn cpu() -> Option<f64> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            process: *mut std::ffi::c_void,
            creation: *mut u64,
            exit: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }
    let (mut creation, mut exit, mut kernel, mut user) = (0, 0, 0, 0);
    // SAFETY: the process pseudo-handle stays valid. Each FILETIME occupies two
    // adjacent DWORDs and the four distinct destinations are aligned for u64.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut creation,
            &mut exit,
            &mut kernel,
            &mut user,
        )
    };
    (ok != 0).then_some((kernel + user) as f64 / 1e7)
}
#[cfg(not(any(windows, target_os = "linux")))]
fn cpu() -> Option<f64> {
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(8..=9).contains(&args.len()) {
        return Err(
            "cpu_supply PATH WORKERS BATCH BATCHES POS_PER_SEC WINDOW_MIB speed|digest|make-mask [MASK]"
                .into(),
        );
    }
    let path = PathBuf::from(&args[1]);
    let workers: usize = args[2].parse()?;
    let batch: usize = args[3].parse()?;
    let steps: usize = args[4].parse()?;
    let target: u64 = args[5].parse()?;
    let window: usize = args[6].parse()?;
    let mode = args[7].as_str();
    if workers == 0 || batch == 0 || steps == 0 || !matches!(mode, "speed" | "digest" | "make-mask")
    {
        return Err("invalid options".into());
    }
    let spec = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::Full);
    let paths = [path];
    let mask = args.get(8).map(PathBuf::from);
    if mode == "make-mask" {
        let output = mask.as_deref().ok_or("missing mask output")?;
        if output.try_exists()? {
            return Err("output exists".into());
        }
        let start = Instant::now();
        let before = cpu();
        let counts = nnue_train::in_check_mask::write(&paths, output, workers, |_, _| {})?;
        let seconds = cpu().zip(before).map_or(f64::NAN, |(a, b)| a - b);
        println!(
            "{counts:?} elapsed={:.3} cpu_s={seconds:.3}",
            start.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    let mut loader = BucketedPrefetchedLoader::spawn_packed_resumable(
        &paths,
        BucketedLoaderOptions {
            sampling: Sampling {
                skip_in_check: true,
                ..Default::default()
            },
            batch_size: batch,
            score_drop_abs: Some(4144),
            score_clamp_abs: None,
            num_workers: workers,
            bucket_mode: BucketMode::Spec(
                "ownking:2/3/7+oppking:2/3/7"
                    .parse::<shogi_features::BucketSpec>()
                    .map_err(|e| e.to_string())?,
            ),
            feature_set: spec,
            compute_bucket: true,
            num_buckets: 16,
            train_end_offset: teacher_data_bytes(&paths)?,
            monitor_active: false,
            labels: Default::default(),
            skip_mask: None,
            in_check_mask: mask.as_deref(),
            teacher_shuffle_buffer_mib: window,
            teacher_shuffle: window > 0,
            teacher_shuffle_seed: 17,
        },
        &[],
        0,
        None,
        Arc::new(PageableIndices),
    )?;
    let verify = mode == "digest";
    let mut digest = Sha256::new();
    if !verify {
        for _ in 0..(4 * workers + 4) {
            let slot = loader.next_batch()?.ok_or("early EOF")?;
            loader.recycle(slot);
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    let before = cpu();
    let start = Instant::now();
    let mut wait = Duration::ZERO;
    for i in 1..=steps {
        let now = Instant::now();
        let (b, buckets) = loader.next_batch()?.ok_or("early EOF")?;
        wait += now.elapsed();
        assert_eq!(b.n_positions, batch);
        if verify {
            for &v in buckets.iter().chain(&b.nnz) {
                digest.update(v.to_le_bytes());
            }
            for &v in b.score.iter().chain(&b.wdl) {
                digest.update(v.to_le_bytes());
            }
            for side in b.packed.as_ref().unwrap().used() {
                for &v in side {
                    digest.update(v.to_le_bytes());
                }
            }
        }
        loader.recycle((b, buckets));
        if target != 0 && !verify {
            let due = Duration::from_secs_f64(i as f64 * batch as f64 / target as f64);
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
    }
    if verify {
        println!(
            "sha256={} cursor={:?}",
            digest
                .finalize()
                .iter()
                .map(|v| format!("{v:02x}"))
                .collect::<Vec<_>>()
                .join(""),
            loader.position()
        );
        return Ok(());
    }
    let elapsed = start.elapsed().as_secs_f64();
    let seconds = cpu().zip(before).map_or(f64::NAN, |(a, b)| a - b);
    let positions = (steps * batch) as f64;
    println!(
        "pos_s={:.0} cpu_ns_pos={:.2} cores={:.3} wait_pct={:.3} elapsed={elapsed:.3}",
        positions / elapsed,
        seconds * 1e9 / positions,
        seconds / elapsed,
        100. * wait.as_secs_f64() / elapsed
    );
    Ok(())
}
