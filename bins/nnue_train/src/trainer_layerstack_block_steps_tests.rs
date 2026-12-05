use super::*;
use crate::tests::gpu_test_context::test_cuda_context_reserving_gib;
use nnue_format::layerstack_weights::coalesce_ft_factorized;
use shogi_features::{FeatureSet, ThreatProfile};

fn check_cache_matches_export(trainer: &GpuTrainer) -> Result<(), Box<dyn std::error::Error>> {
    let half = trainer.ft_w_h.as_ref();
    #[cfg(feature = "native")]
    let half = half.or(trainer.partial_ft_w_h.as_ref());
    let cache = if let Some(half) = half {
        half.to_host_vec(&trainer.stream)?
            .into_iter()
            .map(|weight| weight as f32)
            .collect::<Vec<_>>()
    } else {
        trainer
            .ft_w_fold32
            .as_ref()
            .unwrap()
            .to_host_vec(&trainer.stream)?
    };
    let exported = trainer.to_layerstack_weights()?;
    let master = trainer.ft_w.to_host_vec(&trainer.stream)?;
    let raw = coalesce_ft_factorized(&trainer.feature_set, trainer.ws.ft_out, &master);
    let piece_end = trainer
        .ft_weight_block_steps
        .as_ref()
        .unwrap()
        .host
        .as_bytes()
        .len()
        * FT_WEIGHT_BLOCK_SIZE;
    assert_ne!(exported.ft_w[..piece_end], raw[..piece_end]);
    assert_eq!(exported.ft_w[piece_end..], raw[piece_end..]);
    assert_eq!(cache.len(), exported.ft_w.len());
    for (index, (&cached, &weight)) in cache.iter().zip(&exported.ft_w).enumerate() {
        assert_eq!(cached, (weight as f16) as f32, "FT element {index}");
    }
    Ok(())
}

#[test]
fn piece_ft_block_steps_project_forward_after_optimizer_and_lookahead()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = test_cuda_context_reserving_gib(3)?;
    let piece = FeatureSet::HalfKaHmMerged.spec();
    let threat = piece.with_threat_profile(ThreatProfile::CrossSide);
    let bucket_mode: BucketMode = BucketMode::Spec("ownking:2/3".parse()?);
    let width = 128;
    let mut init = LayerStackInit::default_uniform();
    init.set_piece_ft_min_half_width(0.02);

    for (features, _fused) in [
        (piece, true),
        (piece, false),
        (threat.with_ft_factorize(), true),
        (threat.with_threat_width(32).with_ft_factorize(), true),
        (threat.with_threat_width(32).with_ft_factorize(), false),
    ] {
        let mut trainer = GpuTrainer::new(
            &ctx,
            16,
            width,
            16,
            32,
            LayerStackHead::SplitSkip,
            3,
            bucket_mode,
            PrecisionFlags {
                tf32: true,
                ft_fp16: true,
                ft_fp16_out: true,
                fp16_opt_state: true,
                ft_state_host: false,
            },
            features,
            OptimizerKind::Ranger,
            OptimGroupConfig::resolve(0.01, None, None, None, None, None, None),
            None,
            None,
            &init,
        )?;
        #[cfg(feature = "native")]
        trainer.set_ft_fused_optimizer_enabled_for_test(_fused);

        let piece_rows = features.ft_in() - features.threat_dims();
        let bytes = [1, 2, 4]
            .into_iter()
            .cycle()
            .take(piece_rows * width / FT_WEIGHT_BLOCK_SIZE)
            .collect();
        let steps = FtWeightBlockSteps::parse(bytes, piece_rows, width)?;
        trainer.set_ft_weight_block_steps(steps, [0; 32])?;

        let mut initial = trainer.ft_w.to_host_vec(&trainer.stream)?;
        initial[0] = 6.0;
        initial[32] = -6.0;
        initial[64] = 6.0;
        if features.ft_factorize() {
            initial[features.ft_weight_len(width) + 1] = 0.02;
        }
        trainer.ft_w = DeviceBuffer::from_host(&trainer.stream, &initial)?;
        trainer.sync_ft_forward_weights()?;
        check_cache_matches_export(&trainer)?;

        let mut batch = BatchData::smoke_dummy(16, features);
        for (row, bucket) in batch.bucket_idx.iter_mut().enumerate() {
            *bucket = (row % 3) as i32;
        }
        batch.score.fill(180.0);
        batch.wdl.fill(0.8);
        for step in 1..=RANGER_K {
            assert!(
                trainer
                    .step(&batch.as_ref(), 0.001, 0.5, SMOKE_LOSS_WRM)?
                    .is_finite()
            );
            if step == 1 || step == RANGER_K {
                check_cache_matches_export(&trainer)?;
            }
        }
        assert_ne!(trainer.ft_w.to_host_vec(&trainer.stream)?, initial);
    }
    Ok(())
}
