//! FT factorizer の trainer 結合テスト (一部は GPU 必要)。
//!
//! 仮想行 zero-init の不変条件 (step-1 の forward が OFF 構成と一致する) と仮想行の
//! 学習を実 GPU trainer で、fold と export coalesce の一致を CPU で検証する。

use gpu_kernels::sparse::ft_factorize::{
    FT_FACTORIZE_BASE, FT_FACTORIZE_PER_EFFECT_BUCKET, FT_FACTORIZE_POOL_EFFECT_BUCKETS,
    FtFactorizeLayout,
};
use gpu_runtime::CudaContext;
use nnue_train::init::LayerStackInit;
use nnue_train::trainer::LossKind;
use shogi_features::{EffectBucketConfig, FeatureSet, FtFactorizeMode};

use crate::arch::*;
use crate::trainer_common::{BatchData, PrecisionFlags};
use crate::trainer_layerstack::{GpuTrainer, OptimGroupConfig};

const B: usize = 64;
// 重み buffer (w/m/v/slow/grad × ft_in) が VRAM を支配するため、テストは
// FT 出力次元を縮小して並列実行時の他 GPU テストとの競合を避ける。
const FT_OUT_TEST: usize = 256;
const LOSS: LossKind = LossKind::Sigmoid { scale: 290.0 };

fn make_trainer(
    ctx: &std::sync::Arc<CudaContext>,
    feature_set: shogi_features::FeatureSetSpec,
) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
    GpuTrainer::new(
        ctx,
        B,
        FT_OUT_TEST,
        DEFAULT_L1_OUT,
        DEFAULT_L2_OUT,
        nnue_format::LayerStackHead::SplitSkip,
        DEFAULT_NUM_BUCKETS,
        nnue_train::dataloader::BucketMode::ProgressKpAbs,
        PrecisionFlags::default(),
        feature_set,
        nnue_train::optimizer::OptimizerKind::Ranger,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        None,
        None,
        &LayerStackInit::default_uniform(),
    )
}

// 学習時 forward が読む comb (fold) と export の畳み込み (coalesce) は別実装なので、
// 片側だけが変わると学習時と推論時の重みが黙って食い違う。どちらも 1 要素 1 加算なので
// bit 一致で比べる。
#[test]
fn threat_ft_fold_virtual_cpu_matches_export_coalesce() {
    use shogi_features::ThreatProfile;

    let spec = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide)
        .with_ft_factorize();
    let ft_out = 4;
    let train_n = spec.train_ft_in() * ft_out;
    let w: Vec<f32> = (0..train_n)
        .map(|i| ((i * 41 % 223) as f32 - 111.0) * 0.005)
        .collect();
    let pair_starts = spec.threat_factorize_pair_starts();

    let mut comb = vec![0.0_f32; spec.ft_in() * ft_out];
    gpu_kernels::sparse::ft_factorize::ft_fold_virtual_cpu(
        &w,
        &mut comb,
        FtFactorizeLayout {
            base_ft_in: spec.base_ft_in(),
            ft_in: spec.ft_in(),
            ft_out,
            piece_inputs: spec.piece_inputs(),
            nb: 1,
            mode: FT_FACTORIZE_BASE,
            threat_pair_starts: &pair_starts,
        },
    );
    let coalesced = nnue_format::layerstack_weights::coalesce_ft_factorized(&spec, ft_out, &w);
    assert_eq!(comb, coalesced);
}

#[test]
fn effect_bucket_ft_fold_virtual_cpu_matches_export_coalesce() {
    for (mode, kernel_mode) in [
        (
            FtFactorizeMode::PoolEffectBuckets,
            FT_FACTORIZE_POOL_EFFECT_BUCKETS,
        ),
        (
            FtFactorizeMode::PerEffectBucket,
            FT_FACTORIZE_PER_EFFECT_BUCKET,
        ),
    ] {
        let spec = FeatureSet::HalfKaHmMerged
            .spec()
            .with_effect_bucket_config(EffectBucketConfig::KINGFIXED_2X2)
            .with_ft_factorize_mode(mode);
        let ft_out = 4;
        let train_n = spec.train_ft_in() * ft_out;
        let w: Vec<f32> = (0..train_n)
            .map(|i| ((i * 37 % 211) as f32 - 105.0) * 0.007)
            .collect();

        let mut comb = vec![0.0_f32; spec.ft_in() * ft_out];
        gpu_kernels::sparse::ft_factorize::ft_fold_virtual_cpu(
            &w,
            &mut comb,
            FtFactorizeLayout {
                base_ft_in: spec.ft_in(),
                ft_in: spec.ft_in(),
                ft_out,
                piece_inputs: spec.piece_inputs(),
                nb: spec.effect_bucket_config().unwrap().nb,
                mode: kernel_mode,
                threat_pair_starts: &[],
            },
        );
        let coalesced = nnue_format::layerstack_weights::coalesce_ft_factorized(&spec, ft_out, &w);
        assert_eq!(comb, coalesced, "{mode:?}");
    }
}

#[test]
fn ft_factorize_first_step_matches_off_and_virtual_rows_learn()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let base = FeatureSet::HalfKaHmMerged.spec();
    let fact = base.with_ft_factorize();
    // index 列は factorizer 非依存なので ON / OFF で同一 batch を共有する —
    // 「両者が同じ実特徴を見る」前提を fixture の同一性で構造的に保証する。
    // ON の仮想行は trainer の fold / reduce kernel だけが配線する。VRAM
    // 節約のため trainer は逐次生成し同時保持しない。
    let batch = BatchData::smoke_dummy(B, base);
    let (loss_off, w_off) = {
        let mut t_off = make_trainer(&ctx, base)?;
        let loss = t_off.step(&batch.as_ref(), 1e-3, 0.5, LOSS)?;
        (loss, t_off.to_layerstack_weights()?)
    };
    let (loss_on, w_on) = {
        let mut t_on = make_trainer(&ctx, fact)?;
        let loss = t_on.step(&batch.as_ref(), 1e-3, 0.5, LOSS)?;
        (loss, t_on.to_layerstack_weights()?)
    };

    // 仮想行は zero-init なので step-1 の forward / loss は一致する
    // (loss_acc の atomic 加算順による揺らぎのみ許容)。
    let tol = loss_off.abs() * 1e-6 + 1e-12;
    assert!(
        (loss_on - loss_off).abs() <= tol,
        "step-1 loss must match: on={loss_on:e} off={loss_off:e}"
    );

    // optimizer 1 step 後: 仮想行は勾配を受けて動くため、coalesce 済み export は
    // OFF と一致しなくなる (実 block の更新は同一勾配なので、差分 = 仮想行の学習)。
    assert_eq!(w_on.ft_w.len(), w_off.ft_w.len());
    assert!(
        w_on.ft_w != w_off.ft_w,
        "仮想行が学習されていれば coalesced ft_w は OFF と異なる"
    );
    // 「差分 = 仮想行の寄与」の裏付け: coalesce は加算で、実 block の更新勾配は
    // 仮想行の有無に依存しないため、ON−OFF の残差は同一 p を持つ feature 間で
    // 一致する (仮想行 1 本分)。先頭の数 p で確認する。
    let pi = base.piece_inputs();
    for p in 0..8 {
        let d0 = w_on.ft_w[p * FT_OUT_TEST] - w_off.ft_w[p * FT_OUT_TEST];
        let d1 = w_on.ft_w[(pi + p) * FT_OUT_TEST] - w_off.ft_w[(pi + p) * FT_OUT_TEST];
        assert!(
            (d0 - d1).abs() <= d0.abs().max(d1.abs()) * 1e-5 + 1e-7,
            "残差が仮想行由来なら plane 間で一致する: p={p} d0={d0:e} d1={d1:e}"
        );
    }
    Ok(())
}

/// PSQT 有効の trainer を作る (psqt_init は base 形状)。factorize 有効 spec を
/// 渡すと PSQT block もpiece-input 仮想行を持ち、`psqt_init` の base 行を実 block に置いて
/// 仮想 block は zero append される。
fn make_trainer_psqt(
    ctx: &std::sync::Arc<CudaContext>,
    feature_set: shogi_features::FeatureSetSpec,
    psqt_init: &[f32],
) -> Result<GpuTrainer, Box<dyn std::error::Error>> {
    GpuTrainer::new(
        ctx,
        B,
        FT_OUT_TEST,
        DEFAULT_L1_OUT,
        DEFAULT_L2_OUT,
        nnue_format::LayerStackHead::SplitSkip,
        DEFAULT_NUM_BUCKETS,
        nnue_train::dataloader::BucketMode::ProgressKpAbs,
        PrecisionFlags::default(),
        feature_set,
        nnue_train::optimizer::OptimizerKind::Ranger,
        OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
        None,
        Some(psqt_init),
        &LayerStackInit::default_uniform(),
    )
}

#[test]
fn ft_factorize_psqt_nonzero_init_virtual_block_is_zero() -> Result<(), Box<dyn std::error::Error>>
{
    // material 等の非 zero base init でも仮想 block は zero append され、学習前の coalesced
    // psqt_w は base init のままになる。
    let ctx = CudaContext::new(0)?;
    let base = FeatureSet::HalfKaHmMerged.spec();
    let pn = base.ft_in() * DEFAULT_NUM_BUCKETS;
    // 決定論的な非 zero base init (material prior の代わり)。
    let init: Vec<f32> = (0..pn).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    let w_on = make_trainer_psqt(&ctx, base.with_ft_factorize(), &init)?.to_layerstack_weights()?;
    let pw_on = w_on.psqt_w.expect("psqt on");
    assert_eq!(pw_on.len(), pn, "coalesced psqt_w は base 形状");
    assert_eq!(pw_on, init, "仮想 block zero なので coalesced = base init");
    Ok(())
}

#[test]
fn ft_factorize_psqt_virtual_rows_learn() -> Result<(), Box<dyn std::error::Error>> {
    // 1 step 後: psqt 仮想行が grad を受けて動くため、coalesce 済み psqt_w は非
    // factorize psqt と一致しなくなる。残差は同一 p を持つ feature 間で一致する
    // (仮想行 1 本分の畳み込み、FT の同型テストと同じ裏取り)。psqt forward は
    // 初期 zero なので実 block の grad は両構成で同一 → 差分 = 仮想行の寄与。
    let ctx = CudaContext::new(0)?;
    let base = FeatureSet::HalfKaHmMerged.spec();
    let fact = base.with_ft_factorize();
    let batch = BatchData::smoke_dummy(B, base);
    let init = vec![0.0_f32; base.ft_in() * DEFAULT_NUM_BUCKETS];
    let w_off = {
        let mut t = make_trainer_psqt(&ctx, base, &init)?;
        t.step(&batch.as_ref(), 1e-3, 0.5, LOSS)?;
        t.to_layerstack_weights()?
    };
    let w_on = {
        let mut t = make_trainer_psqt(&ctx, fact, &init)?;
        t.step(&batch.as_ref(), 1e-3, 0.5, LOSS)?;
        t.to_layerstack_weights()?
    };
    let pw_off = w_off.psqt_w.expect("psqt off");
    let pw_on = w_on.psqt_w.expect("psqt on");
    assert_eq!(pw_on.len(), pw_off.len());
    assert!(
        pw_on != pw_off,
        "psqt 仮想行が学習されていれば coalesced psqt_w は OFF と異なる"
    );
    let nb = DEFAULT_NUM_BUCKETS;
    let pi = base.piece_inputs();
    for p in 0..8 {
        let d0 = pw_on[p * nb] - pw_off[p * nb];
        let d1 = pw_on[(pi + p) * nb] - pw_off[(pi + p) * nb];
        assert!(
            (d0 - d1).abs() <= d0.abs().max(d1.abs()) * 1e-5 + 1e-7,
            "psqt 残差が仮想行由来なら plane 間で一致する: p={p} d0={d0:e} d1={d1:e}"
        );
    }
    Ok(())
}
