use nnue_train::trainer::{OutputFormat, TrainerBackend};
use shogi_features::{FeatureSet, FeatureSetSpec, ThreatProfile};

use super::*;

const BATCH: usize = 64;
const FT_OUT: usize = 128;
const LOSS: LossKind = LossKind::Sigmoid { scale: 1.0 / 600.0 };

fn train(t: &mut GpuTrainer, steps: usize) -> Result<(), Box<dyn std::error::Error>> {
    let mut batch = BatchData::smoke_dummy(BATCH, t.feature_set);
    for (i, score) in batch.score.iter_mut().enumerate() {
        *score = i as f32 * 31.0 - 900.0;
    }
    for _ in 0..steps {
        assert!(t.step(&batch.as_ref(), 1e-2, 0.0, LOSS)?.is_finite());
    }
    TrainerBackend::flush_pending_loss(t)?;
    TrainerBackend::finish_superbatch(t)?;
    Ok(())
}

/// Files written from a snapshot after more training equal the files saved directly at that point.
#[test]
fn snapshot_files_equal_direct_files() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = crate::tests::gpu_test_context::test_cuda_context_reserving_gib(3)?;
    let threat = |width: usize| -> FeatureSetSpec {
        FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::StepAttacker)
            .with_threat_width(width)
    };
    for (spec, fp16, bounded) in [
        (threat(64).with_ft_factorize(), true, true),
        (threat(FT_OUT).with_ft_factorize(), true, false),
        (threat(FT_OUT), false, true),
    ] {
        let mut t = GpuTrainer::new(
            &ctx,
            BATCH,
            FT_OUT,
            16,
            64,
            LayerStackHead::DenseConcat,
            4,
            BucketMode::ProgressKpAbs,
            PrecisionFlags {
                tf32: true,
                ft_fp16: fp16,
                ft_fp16_out: fp16,
                fp16_opt_state: fp16,
                ft_state_host: false,
            },
            spec,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
            None,
            None,
            &LayerStackInit::default_uniform(),
        )?;
        if bounded {
            t.ft_weight_clamp_i8 = true;
            t.threat_weight_clamp_i8 = true;
            t.enable_ft_weight_qat()?;
        }
        t.sync_ft_forward_weights()?;
        train(&mut t, 7)?;

        let dir = std::env::temp_dir().join(format!("tatara-snapshot-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = |name: &str| dir.join(name);
        let producer = CheckpointProducer {
            run_id: "run",
            net_id: "net",
            recipe_fingerprint: Some(5),
        };
        t.save_checkpoint(&path("direct.bin"), Some(16), OutputFormat::Tatara)?;
        t.save_resume_checkpoint(&path("direct.ckpt"), 3, &producer, Some(9))?;
        let mut snapshot = t
            .snapshot_checkpoint(3, &producer, Some(9))?
            .ok_or("the trainer has no snapshot")?;
        train(&mut t, 6)?;
        t.save_resume_checkpoint(&path("later.ckpt"), 3, &producer, Some(9))?;
        std::thread::spawn({
            let (bin, raw) = (path("snapshot.bin"), path("snapshot.ckpt"));
            move || -> std::io::Result<()> {
                snapshot.save_checkpoint(&bin, Some(16), OutputFormat::Tatara)?;
                snapshot.save_resume_checkpoint(&raw)
            }
        })
        .join()
        .map_err(|_| "the writer panicked")??;

        let read = |name: &str| std::fs::read(path(name));
        // Comparing with `assert!` keeps a failure from printing the files.
        assert!(read("snapshot.bin")? == read("direct.bin")?);
        assert!(read("snapshot.ckpt")? == read("direct.ckpt")?);
        assert!(read("later.ckpt")? != read("direct.ckpt")?);
        t.load_raw_checkpoint(&path("snapshot.ckpt"), false)?;
        assert_eq!(t.step_count, 7);
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}
