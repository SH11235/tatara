use std::sync::Arc;

use nnue_train::dataloader::{
    Batch, BucketedLoaderOptions, BucketedPrefetchedLoader, LabelOptions, TeacherPosition,
};
use nnue_train::packed_indices::{IndexAllocator, IndexBuffer};
use nnue_train::trainer::TrainerBackend;
use shogi_features::{FeatureSet, FeatureSetSpec, ThreatProfile};

use super::*;
use crate::pinned_indices::{PinnedIndexAllocator, PinnedIndexBuffer};
use crate::trainer_common::{copy_ft_qat, pack_sparse_index_rows};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const BATCH: usize = 32;
const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

fn spec() -> FeatureSetSpec {
    FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::Full)
        .with_threat_width(64)
        .with_ft_factorize()
}

fn bucket_mode() -> BucketMode {
    BucketMode::Spec("ownking:2/3/7+oppking:2/3/7".parse().unwrap())
}

fn trainer(ctx: &Arc<CudaContext>) -> Result<GpuTrainer> {
    GpuTrainer::new(
        ctx,
        BATCH,
        128,
        16,
        64,
        LayerStackHead::DenseConcat,
        16,
        bucket_mode(),
        PrecisionFlags {
            tf32: true,
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: true,
            ft_state_host: false,
        },
        spec(),
        OptimizerKind::Ranger,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        Some(1e-4),
        None,
        &LayerStackInit::default_uniform(),
    )
}

fn loader(
    resume: Option<&TeacherPosition>,
    packed: Option<Arc<dyn IndexAllocator>>,
) -> Result<BucketedPrefetchedLoader> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/shogi-format/tests/data/sample.psv");
    let options = BucketedLoaderOptions {
        sampling: Default::default(),
        batch_size: BATCH,
        score_drop_abs: None,
        score_clamp_abs: None,
        num_workers: 2,
        bucket_mode: bucket_mode(),
        feature_set: spec(),
        compute_bucket: true,
        num_buckets: 16,
        train_end_offset: std::fs::metadata(&path)?.len(),
        monitor_active: false,
        skip_mask: None,
        in_check_mask: None,
        labels: LabelOptions::default(),
        teacher_shuffle_buffer_mib: 0,
        teacher_shuffle: false,
        teacher_shuffle_seed: 0,
    };
    Ok(match packed {
        Some(packed) => BucketedPrefetchedLoader::spawn_packed_resumable(
            &[path],
            options,
            &[],
            0,
            resume,
            packed,
        ),
        None => BucketedPrefetchedLoader::spawn_mixed_resumable(&[path], options, &[], 0, resume),
    }?)
}

/// Every host-supplied device input of the last step, and the rows the device expanded.
#[derive(Debug, PartialEq)]
struct DeviceInputs {
    packed: [Vec<i32>; 2],
    counts: Vec<i32>,
    rows: [Vec<Vec<i32>>; 2],
    buckets: Vec<i32>,
    labels: [Vec<u32>; 2],
}

fn device_inputs(t: &GpuTrainer, batch: &Batch) -> Result<DeviceInputs> {
    let used = BATCH + batch.nnz.iter().sum::<i32>() as usize;
    let [(stm, nstm), _] = t.ws.compact_inputs.as_ref().ok_or("packed device input")?;
    let prefix = |buffer: &DeviceBuffer<i32>| -> Result<Vec<i32>> {
        Ok(buffer.to_host_vec(&t.stream)?[..used].to_vec())
    };
    let rows = |buffer: &DeviceBuffer<i32>| -> Result<Vec<Vec<i32>>> {
        let values = buffer.to_host_vec(&t.stream)?;
        Ok(values
            .chunks_exact(batch.max_active)
            .zip(&batch.nnz)
            .map(|(row, &n)| row[..n as usize].to_vec())
            .collect())
    };
    let bits = |buffer: &DeviceBuffer<f32>| -> Result<Vec<u32>> {
        let values = buffer.to_host_vec(&t.stream)?;
        Ok(values.into_iter().map(f32::to_bits).collect())
    };
    Ok(DeviceInputs {
        packed: [prefix(stm)?, prefix(nstm)?],
        counts: t.ws.nnz_dev.to_host_vec(&t.stream)?,
        rows: [rows(&t.ws.stm_idx_dev)?, rows(&t.ws.nstm_idx_dev)?],
        buckets: t.ws.bucket_idx_dev.to_host_vec(&t.stream)?,
        labels: [bits(&t.ws.score_dev)?, bits(&t.ws.wdl_dev)?],
    })
}

fn assert_same_weights(what: &str, expected: &GpuTrainer, actual: &GpuTrainer) -> Result<()> {
    let expected = expected.raw_checkpoint_state_to_host()?;
    let actual = actual.raw_checkpoint_state_to_host()?;
    assert_eq!(expected.0, actual.0);
    for ((name, expected), (_, actual)) in expected.1.iter().zip(&actual.1) {
        let scale = expected.0.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let difference = expected
            .0
            .iter()
            .zip(&actual.0)
            .fold(0.0_f32, |m, (a, b)| m.max((a - b).abs()));
        println!("{what} {name}: largest difference {difference:e}, largest weight {scale:e}");
        assert!(difference <= 2.0e-9 + 2.0e-6 * scale, "{what} {name}");
    }
    Ok(())
}

#[test]
fn packed_loader_batches_reproduce_padded_training() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
    let mut reference = trainer(&ctx)?;
    let mut page_locked = trainer(&ctx)?;
    let mut pageable = trainer(&ctx)?;
    let mut padded_loader = loader(None, None)?;
    let allocator = page_locked
        .packed_index_allocator()
        .ok_or("page-locked allocator")?;
    let mut packed_loader = loader(None, Some(allocator))?;
    let mut previous = None;
    let mut saved = None;
    let dir = std::env::temp_dir();
    let path = dir.join(format!("tatara-packed-input-{}.ckpt", std::process::id()));
    let mut inputs = Vec::new();
    for step in 0..9 {
        let padded = padded_loader.next_batch()?.ok_or("batch")?;
        let packed = packed_loader.next_batch()?.ok_or("batch")?;
        let indices = packed.0.packed.as_ref().ok_or("packed batch")?;
        assert!(
            indices
                .buffers()
                .iter()
                .all(|&buffer| { (buffer as &dyn std::any::Any).is::<PinnedIndexBuffer>() })
        );
        for (side, actual) in [&padded.0.stm_indices, &padded.0.nstm_indices]
            .into_iter()
            .zip(indices.used())
        {
            let mut expected = vec![std::mem::MaybeUninit::new(0); BATCH + side.len()];
            let len =
                pack_sparse_index_rows(side, &padded.0.nnz, padded.0.max_active, &mut expected);
            let expected: Vec<i32> = expected[..len]
                .iter()
                // SAFETY: every element was initialized above.
                .map(|value| unsafe { value.assume_init() })
                .collect();
            assert_eq!(actual, expected);
        }

        TrainerBackend::train_step(&mut reference, &padded.0, &padded.1, 1e-3, 0.0.into(), LOSS)?;
        TrainerBackend::train_step(
            &mut page_locked,
            &packed.0,
            &packed.1,
            1e-3,
            0.0.into(),
            LOSS,
        )?;
        // The clone holds pageable buffers, as after a refused page-locked allocation.
        TrainerBackend::train_step(
            &mut pageable,
            &packed.0.clone(),
            &packed.1,
            1e-3,
            0.0.into(),
            LOSS,
        )?;
        let expected = device_inputs(&reference, &padded.0)?;
        assert_eq!(device_inputs(&page_locked, &padded.0)?, expected);
        assert_eq!(device_inputs(&pageable, &padded.0)?, expected);
        inputs.push(expected);

        if step == 3 {
            // A validation batch in padded form uses the same transfer slots.
            for t in [&mut reference, &mut page_locked, &mut pageable] {
                t.flush_pending_loss()?;
                TrainerBackend::validate_step(t, &padded.0, &padded.1, 0.0, LOSS)?;
            }
            reference.save_raw_checkpoint(
                &path,
                1,
                &nnue_train::trainer::CheckpointProducer::run_id_only("packed-input"),
                None,
            )?;
            saved = Some(padded_loader.position().clone());
        }
        padded_loader.recycle(padded);
        if let Some(slot) = previous.replace(packed) {
            packed_loader.recycle(slot);
        }
    }
    assert_same_weights("page-locked", &reference, &page_locked)?;
    assert_same_weights("pageable", &reference, &pageable)?;

    // A checkpoint written while training from padded rows continues from packed batches.
    let mut resumed = trainer(&ctx)?;
    resumed.load_raw_checkpoint(&path, false)?;
    std::fs::remove_file(&path)?;
    resumed.sync_ft_forward_weights()?;
    let allocator = resumed.packed_index_allocator().ok_or("allocator")?;
    let mut resumed_loader = loader(saved.as_ref(), Some(allocator))?;
    for expected in &inputs[4..] {
        let slot = resumed_loader.next_batch()?.ok_or("batch")?;
        TrainerBackend::train_step(&mut resumed, &slot.0, &slot.1, 1e-3, 0.0.into(), LOSS)?;
        assert_eq!(&device_inputs(&resumed, &slot.0)?, expected);
        // Returned at once: the buffers themselves must keep workers off a queued transfer.
        resumed_loader.recycle(slot);
    }
    assert_same_weights("resumed", &reference, &resumed)?;
    Ok(())
}

/// Sleeping waits, also when chosen while a loss is on its way, give the losses of polling waits.
#[test]
fn blocking_waits_reproduce_polling_training() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
    let run = |blocking_from: Option<usize>| -> Result<(Vec<f64>, GpuTrainer)> {
        let mut t = trainer(&ctx)?;
        let configure = |t: &mut GpuTrainer| {
            t.configure_speed(nnue_train::experiment::SpeedOptions {
                blocking_gpu_wait: true,
                ..Default::default()
            })
        };
        if blocking_from == Some(0) {
            configure(&mut t)?;
        }
        let allocator = t.packed_index_allocator().ok_or("allocator")?;
        let mut loader = loader(None, Some(allocator))?;
        let mut losses = Vec::new();
        for step in 0..9 {
            if step > 0 && blocking_from == Some(step) {
                configure(&mut t)?;
            }
            let slot = loader.next_batch()?.ok_or("batch")?;
            let indices = slot.0.packed.as_ref().ok_or("packed batch")?;
            for buffer in indices.buffers() {
                let buffer = (buffer as &dyn std::any::Any).downcast_ref::<PinnedIndexBuffer>();
                let buffer = buffer.ok_or("page-locked buffer")?;
                assert_eq!(buffer.waits_block(), blocking_from == Some(0));
            }
            losses.push(TrainerBackend::train_step(
                &mut t,
                &slot.0,
                &slot.1,
                1e-3,
                0.0.into(),
                LOSS,
            )?);
            loader.recycle(slot);
        }
        losses.push(t.flush_pending_loss()?);
        assert_eq!(t.input_ring.waits_block(), blocking_from.is_some());
        assert_eq!(t.loss_ring.waits_block(), blocking_from.is_some());
        Ok((losses, t))
    };
    let (expected, polling) = run(None)?;
    assert!(expected[1..].iter().all(|&loss| loss > 0.0));
    for from in [0, 4] {
        let (losses, sleeping) = run(Some(from))?;
        for (a, b) in expected.iter().zip(&losses) {
            assert!((a - b).abs() <= 1e-6 * a, "{expected:?} {losses:?}");
        }
        assert_same_weights("sleeping", &polling, &sleeping)?;
    }
    Ok(())
}

#[test]
fn step_timing_counts_steps_queued_after_the_device_ran_dry() -> Result<()> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
    let mut t = trainer(&ctx)?;
    let mut validation = loader(None, t.packed_index_allocator())?;
    let mut loader = loader(None, t.packed_index_allocator())?;
    let mut step = |t: &mut GpuTrainer| -> Result<()> {
        let slot = loader.next_batch()?.ok_or("batch")?;
        TrainerBackend::train_step(t, &slot.0, &slot.1, 1e-3, 0.0.into(), LOSS)?;
        loader.recycle(slot);
        Ok(())
    };
    for _ in 0..2 {
        // The first step of a superbatch has no earlier step to follow.
        step(&mut t)?;
        assert_eq!(t.take_step_timing().ok_or("timing")?.late_steps, 0);
        for _ in 0..3 {
            t.stream.synchronize()?;
            step(&mut t)?;
        }
        let timing = t.take_step_timing().ok_or("timing")?;
        assert_eq!(timing.late_steps, 3);
        assert!(timing.gpu_wait > std::time::Duration::ZERO);
        t.flush_pending_loss()?;
        t.take_step_timing();
        assert_eq!(t.take_step_timing(), Some(Default::default()));

        // Held-out batches run between two superbatches and belong to neither.
        for _ in 0..3 {
            let slot = validation.next_batch()?.ok_or("batch")?;
            TrainerBackend::validate_step(&mut t, &slot.0, &slot.1, 0.0, LOSS)?;
            validation.recycle(slot);
        }
        assert_eq!(t.take_step_timing(), Some(Default::default()));
    }

    // Work queued before a step keeps it unfinished while the next one is queued.
    let len = 64 << 20;
    let (from, to) = (
        DeviceBuffer::<f32>::zeroed(&t.stream, len)?,
        DeviceBuffer::<f32>::zeroed(&t.stream, len)?,
    );
    step(&mut t)?;
    for _ in 0..200 {
        copy_ft_qat(&t.stream, &t.module, &from, &to, 0, FtQa::Qa127)?;
    }
    step(&mut t)?;
    t.take_step_timing();
    step(&mut t)?;
    assert_eq!(t.take_step_timing().ok_or("timing")?.late_steps, 0);

    // Dense QAT queues work before the upload, so a step is counted once, before that work.
    t.configure_qat(Some(crate::qat::QatMode::Dense))?;
    for _ in 0..3 {
        t.stream.synchronize()?;
        step(&mut t)?;
    }
    assert_eq!(t.take_step_timing().ok_or("timing")?.late_steps, 3);
    for _ in 0..200 {
        copy_ft_qat(&t.stream, &t.module, &from, &to, 0, FtQa::Qa127)?;
    }
    step(&mut t)?;
    t.take_step_timing();
    t.input_ring.count_late_step_before_upload()?;
    t.stream.synchronize()?;
    step(&mut t)?;
    assert_eq!(t.take_step_timing().ok_or("timing")?.late_steps, 0);
    Ok(())
}

#[test]
fn page_locked_buffers_wait_for_queued_transfers() -> Result<()> {
    const LEN: usize = 16 << 20;
    let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
    let stream = ctx.new_stream()?;
    let allocator = PinnedIndexAllocator::new(&stream, false);
    let first = DeviceBuffer::<i32>::zeroed(&stream, LEN)?;
    let second = DeviceBuffer::<i32>::zeroed(&stream, LEN)?;
    let upload = |buffer: &dyn IndexBuffer, device| {
        (buffer as &dyn std::any::Any)
            .downcast_ref::<PinnedIndexBuffer>()
            .ok_or("page-locked buffer")?
            .upload(device, LEN)
    };
    let mut buffer = allocator.allocate(LEN)?;
    buffer.writable()?.fill(1);
    // Copies queued ahead keep the transfer of `buffer` pending while the writer starts.
    let ahead = allocator.allocate(LEN)?;
    for _ in 0..16 {
        upload(&*ahead, &second)?;
    }
    upload(&*buffer, &first)?;
    // Another thread, like a decode worker, has no current CUDA context.
    let buffer = std::thread::spawn(move || {
        buffer.writable().expect("transfer finished").fill(2);
        buffer
    })
    .join()
    .expect("writer thread");
    upload(&*buffer, &second)?;
    std::thread::spawn(move || drop(buffer))
        .join()
        .expect("dropping thread");
    assert!(first.to_host_vec(&stream)?.iter().all(|&v| v == 1));
    assert!(second.to_host_vec(&stream)?.iter().all(|&v| v == 2));
    Ok(())
}
