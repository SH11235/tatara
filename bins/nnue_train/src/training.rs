#[cfg(any(feature = "gpu", test))]
use std::path::Path;
#[cfg(feature = "gpu")]
use std::path::PathBuf;

#[cfg(feature = "gpu")]
use gpu_runtime::CudaContext;
#[cfg(any(feature = "gpu", test))]
use nnue_format::LayerStackWeights;
#[cfg(feature = "gpu")]
use nnue_format::{SimpleActivation, SimpleId, SimpleWeights};
#[cfg(any(feature = "gpu", test))]
use nnue_train::dataloader::BucketMode;
#[cfg(feature = "gpu")]
use nnue_train::dataloader::{DualLabelMode, ScoreSource};
#[cfg(feature = "gpu")]
use nnue_train::experiment::{
    DataInfo, ExperimentDoc, ExperimentLogger, Lineage, LineageKind, Params, SamplingParams,
};
#[cfg(feature = "gpu")]
use nnue_train::init::{LayerStackInit, SimpleInit, WeightLayer};
#[cfg(any(feature = "gpu", test))]
use nnue_train::optimizer::OptimizerKind;
#[cfg(feature = "gpu")]
use nnue_train::schedule::WdlScheduler;
#[cfg(any(feature = "gpu", test))]
use nnue_train::schedule::{LrSchedulerEnum, WdlSchedulerEnum};
#[cfg(feature = "gpu")]
use nnue_train::trainer::TrainingConfig;
#[cfg(any(feature = "gpu", test))]
use nnue_train::trainer::{
    LATEST_CHECKPOINTS_DIR, LossKind, TILED_BATCH_ALIGNMENT, validate_checkpoint_net_id,
};
#[cfg(feature = "gpu")]
use shogi_features::progress_kpabs::ShogiProgressKPAbs;
#[cfg(feature = "gpu")]
use shogi_features::{EffectBucketConfig, FtFactorizeMode, ThreatProfile};
#[cfg(any(feature = "gpu", test))]
use shogi_features::{FeatureSet, FeatureSetSpec, KINGRANK9_NUM_BUCKETS};

#[cfg(any(feature = "gpu", test))]
use crate::cli::*;
#[cfg(any(feature = "gpu", test))]
use crate::optim_groups::OptimGroupConfig;
#[cfg(feature = "gpu")]
use crate::{trainer_common::PrecisionFlags, trainer_layerstack::*, trainer_simple::*};

#[cfg(any(feature = "gpu", test))]
// kernel の per-bucket backward 容量 (arch.rs) が正典。値の乖離を防ぐため再輸出する。
const MAX_LAYERSTACK_BUCKETS: usize = crate::arch::MAX_SUPPORTED_NUM_BUCKETS;

/// experiment.json へ記録する dual-label mode の canonical 名。両 logger で共有する。
#[cfg(feature = "gpu")]
fn dual_label_param(cli: &Cli) -> Option<String> {
    cli.dual_label_psv
        .map(DualLabelMode::from)
        .map(|mode| mode.canonical_name().to_string())
}

/// 窓サイズと「shuffle 有効」の実効値を一箇所で確定する。config / experiment
/// logger / 起動ログは全てこの値を使う (導出を重複させて矛盾した記録を残さない)。
#[cfg(feature = "gpu")]
fn resolve_teacher_shuffle(cli: &Cli) -> (usize, bool) {
    let resolved = cli.teacher_shuffle_buffer_mib.resolve();
    let shuffle = TeacherShuffleBufferMib::effective_shuffle(resolved, cli.no_teacher_shuffle);
    println!(
        "[train] teacher shuffle window: {}",
        cli.teacher_shuffle_buffer_mib
            .describe(resolved, shuffle, cli.teacher_shuffle_seed)
    );
    if resolved == 0 && (cli.no_teacher_shuffle || cli.teacher_shuffle_seed != 0) {
        eprintln!(
            "[train] warning: --no-teacher-shuffle / --teacher-shuffle-seed have no effect on input order \
             without --teacher-shuffle-buffer-mib > 0"
        );
    }
    (resolved, shuffle)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn layerstack_export_fv_scale(
    override_value: Option<i32>,
    loss: LossKind,
    score_scale: f32,
) -> Option<i32> {
    override_value.or_else(|| match loss {
        LossKind::Sigmoid { .. } => Some(
            ((nnue_format::layerstack_weights::QA * nnue_format::layerstack_weights::QB) as f32
                / score_scale)
                .round() as i32,
        ),
        LossKind::Wrm { .. } => None,
    })
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn simple_export_fv_scale(override_value: Option<i32>, score_scale: f32) -> i32 {
    override_value.unwrap_or_else(|| nnue_format::simple_weights::simple_fv_scale(score_scale))
}

#[cfg(any(feature = "gpu", test))]
fn simple_fv_scale_after_load(
    override_value: Option<i32>,
    checkpoint_value: Option<i32>,
    loaded_value: i32,
) -> i32 {
    override_value.or(checkpoint_value).unwrap_or(loaded_value)
}

#[cfg(any(feature = "gpu", test))]
fn validate_simple_effective_fv_scale(
    fv_scale: i32,
    source: &str,
    score_scale: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    if fv_scale <= 0 {
        return Err(format!(
            "effective fv_scale resolved to {fv_scale} from {source}, but it must be positive; \
             lower --scale (currently {score_scale}) so round(8128 / --scale) is at least 1, \
             or set a positive --fv-scale explicitly"
        )
        .into());
    }
    Ok(())
}

#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Default)]
struct OomFeatureConfig<'a> {
    threat_profile: Option<&'a str>,
    effect_bucket_config: Option<&'a str>,
}

/// GPU buffer 確保が OOM した時の actionable error。tunable な current config と
/// メモリ削減手段を列挙する。`gpu_runtime::is_out_of_memory` で OOM と判定した
/// ときだけ呼ぶ。`accumulator_flag` は FT 出力次元を下げる flag (LayerStack
/// `--ft-out` / Simple `--l1`)、feature 拡張 config は LayerStack のみ Some。
/// `--ft-fp16` / `--ft-fp16-out` は棋力 trade-off のため remedy には挙げず
/// (診断用に current 値だけ表示)、メモリ専用の `--fp16-opt-state` を推奨する。
#[cfg(feature = "gpu")]
fn gpu_oom_error(
    batch_size: usize,
    ft_fp16: bool,
    ft_fp16_out: bool,
    fp16_opt_state: bool,
    accumulator_flag: &str,
    accumulator_dim: usize,
    feature_config: OomFeatureConfig<'_>,
) -> Box<dyn std::error::Error> {
    use std::fmt::Write as _;
    let mut msg = String::from("GPU out of memory while allocating training buffers (");
    let _ = write!(msg, "batch-size={batch_size}");
    let _ = write!(msg, ", {accumulator_flag}={accumulator_dim}");
    let _ = write!(
        msg,
        ", ft-fp16={ft_fp16}, ft-fp16-out={ft_fp16_out}, fp16-opt-state={fp16_opt_state}"
    );
    if let Some(p) = feature_config.threat_profile {
        let _ = write!(msg, ", threat-profile={p}");
    }
    if let Some(c) = feature_config.effect_bucket_config {
        let _ = write!(msg, ", effect-bucket={c}");
    }
    msg.push_str(").\nReduce GPU memory by one or more of:\n");
    if !fp16_opt_state {
        msg.push_str("  - add `--fp16-opt-state` (optimizer の moment buffer を f16 化し約半減)\n");
    }
    let _ = writeln!(
        msg,
        "  - lower `{accumulator_flag}` (FT 出力次元。buffer はこれに概ね線形)"
    );
    if matches!(feature_config.threat_profile, Some(p) if p != "off") {
        msg.push_str(
            "  - smaller `--threat-profile` (dims 降順: full > compact-symdedup / compact-direct > same-class > same-class-major-pawn > cross-side > step-attacker、または off)\n",
        );
    }
    if matches!(feature_config.effect_bucket_config, Some(c) if c != "off") {
        msg.push_str("  - smaller `--effect-bucket` (2x2 uses fewer FT rows than 3x3, or off)\n");
    }
    msg.push_str("  - smaller `--batch-size`");
    msg.into()
}

#[cfg(any(feature = "gpu", test))]
#[derive(Clone, Copy)]
struct SharedPrecisionFlags {
    ft_fp16: bool,
    ft_fp16_out: bool,
    fp16_opt_state: bool,
    tf32: bool,
}

#[cfg(any(feature = "gpu", test))]
struct SharedCliValidation {
    feature_set: FeatureSetSpec,
    precision: SharedPrecisionFlags,
    optimizer: OptimizerKind,
    beta1_override: Option<f32>,
}

#[cfg(feature = "gpu")]
fn parse_effect_bucket_config(
    name: &str,
) -> Result<Option<EffectBucketConfig>, Box<dyn std::error::Error>> {
    let config = match name {
        "off" => None,
        "2x2-kingfixed" => Some(EffectBucketConfig::KINGFIXED_2X2),
        "2x2-kingbucketed" => Some(EffectBucketConfig::KINGBUCKETED_2X2),
        "3x3-kingfixed" => Some(EffectBucketConfig::KINGFIXED_3X3),
        "3x3-kingbucketed" => Some(EffectBucketConfig::KINGBUCKETED_3X3),
        _ => {
            return Err(format!(
                "--effect-bucket '{name}' is not a known config (expected one of: off, \
                 2x2-kingfixed, 2x2-kingbucketed, 3x3-kingfixed, 3x3-kingbucketed)"
            )
            .into());
        }
    };
    Ok(config)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn is_forward_only(cli: &Cli) -> bool {
    cli.eval_only || cli.rescore_input.is_some()
}

/// The note for a run that trains nothing but was given training speed options.
#[cfg(feature = "native")]
pub(crate) fn forward_only_speed_note(
    cli: &Cli,
    speed: &crate::cli::SpeedArgs,
) -> Option<&'static str> {
    (is_forward_only(cli) && speed.options() != Default::default()).then_some(
        "the training speed options have no effect and are not checked with --eval-only or \
         --rescore-input",
    )
}

/// Rescoring takes the record count and the sidecar identity from the input's file size, so a
/// compressed PSV must be decompressed (`zstd -d`) first.
#[cfg(any(feature = "gpu", test))]
fn reject_compressed_rescore_input(
    input: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    if nnue_train::zstd_psv::is_zstd_path(input) {
        return Err(format!(
            "--rescore-input requires uncompressed PSV; decompress {} with `zstd -d` first",
            input.display()
        )
        .into());
    }
    Ok(())
}

/// Resolve the rescore input once and reject a known HCPE target before sidecar handling.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn canonicalize_rescore_input(
    input: &std::path::Path,
) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    let canonical = input.canonicalize().map_err(|e| {
        format!(
            "failed to canonicalize --rescore-input {}: {e}",
            input.display()
        )
    })?;
    if nnue_train::dataloader::is_hcpe_path(&canonical) {
        return Err(format!(
            "--rescore-input requires PSV, not HCPE: {}",
            canonical.display()
        )
        .into());
    }
    reject_compressed_rescore_input(&canonical)?;
    Ok(canonical)
}

/// `--rescore-input` の flag 整合を検証する。リスコアの不変条件は「全行・原順序・
/// 無フィルタ・strict fp32」なので、行を落とす / score を変える / 数値精度を変える
/// flag との併用は silent に無視せず明示 reject する (`--eval-only` と同じ検証方針)。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_rescore_cli(
    cli: &Cli,
    layerstack: &LayerstackArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    if cli.rescore_input.is_none() {
        for (name, given) in [
            ("--rescore-output", cli.rescore_output.is_some()),
            ("--rescore-score-scale", cli.rescore_score_scale.is_some()),
        ] {
            if given {
                return Err(format!("{name} is only used with --rescore-input").into());
            }
        }
        return Ok(());
    }
    if let Some(input) = &cli.rescore_input
        && nnue_train::dataloader::is_hcpe_path(input)
    {
        return Err(format!(
            "--rescore-input requires PSV, not HCPE: {}",
            input.display()
        )
        .into());
    }
    if let Some(input) = &cli.rescore_input {
        reject_compressed_rescore_input(input)?;
    }
    if cli.eval_only {
        return Err("--rescore-input and --eval-only are mutually exclusive".into());
    }
    if cli.init_from.is_none() && cli.resume.is_none() {
        return Err(
            "--rescore-input requires --init-from (.bin) or --resume (.ckpt) — the weights \
             that produce the score labels"
                .into(),
        );
    }
    if cli.rescore_output.is_none() {
        return Err("--rescore-input requires --rescore-output (the sidecar directory)".into());
    }
    if cli.rescore_score_scale.is_none() {
        return Err(
            "--rescore-input requires an explicit --rescore-score-scale (no default: pass the \
             nnue2score value the net generation was trained with, e.g. 1200 for the n2s1200 \
             generation)"
                .into(),
        );
    }
    if !cli.data.is_empty() || cli.test_data.is_some() || cli.test_tail_positions.is_some() {
        return Err(
            "--rescore-input cannot be combined with --data / --test-data / \
             --test-tail-positions (rescore reads every record of --rescore-input in order, \
             with no training-side filtering)"
                .into(),
        );
    }
    if cli.score_drop_abs.is_some() || cli.score_clamp_abs.is_some() {
        return Err(
            "--rescore-input cannot be combined with --score-drop-abs / --score-clamp-abs; \
             the sidecar must cover every record and input scores are not read"
                .into(),
        );
    }
    if cli.threat_ablate.is_some() || cli.threat_norm_dump {
        return Err(
            "--rescore-input cannot be combined with --threat-ablate / --threat-norm-dump".into(),
        );
    }
    if cli.batch_size < 16 {
        return Err(format!(
            "--rescore-input requires --batch-size >= 16 (got {}); the loader pads the \
             final chunk to a multiple of 16 and the chunk size must cover at least one \
             padded tile",
            cli.batch_size
        )
        .into());
    }
    if cli.ft_fp16
        || (cli.ft_weight_qat && !cli.rescore_qat_forward)
        || layerstack.ft_fp16_out
        || cli.fp16_opt_state
        || cli.all_optim
        || layerstack.tf32
    {
        if cli.rescore_qat_forward {
            return Err(
                "--rescore-qat-forward cannot be combined with --tf32 / --ft-fp16 / \
                 --ft-fp16-out / --fp16-opt-state / --all-optim"
                    .into(),
            );
        }
        return Err(
            "--rescore-input cannot be combined with --tf32 / --ft-fp16 / --ft-fp16-out / \
             --fp16-opt-state / --all-optim / --ft-weight-qat; rescore labels are produced with the strict \
             FP32 forward path"
                .into(),
        );
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_rescore_qat_mode(
    cli: &Cli,
    mode: crate::qat::QatMode,
) -> Result<(), Box<dyn std::error::Error>> {
    if mode != crate::qat::QatMode::Off && cli.rescore_input.is_some() && !cli.rescore_qat_forward {
        return Err("--rescore-input does not support dense QAT; use --qat off".into());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_bucket_mode(
    args: &LayerstackArgs,
) -> Result<BucketMode, Box<dyn std::error::Error>> {
    if args.bucket_mode == "spec" {
        if !(2..=MAX_LAYERSTACK_BUCKETS).contains(&args.num_buckets()) {
            return Err(format!(
                "--num-buckets must be in [2, {MAX_LAYERSTACK_BUCKETS}] for spec (got {})",
                args.num_buckets()
            )
            .into());
        }
        let spec = args
            .bucket_spec
            .ok_or("--bucket-mode spec requires --bucket-spec")?;
        if args.progress_coeff.is_some() {
            return Err("--progress-coeff is not used with --bucket-mode spec".into());
        }
        if args.num_buckets() != spec.num_buckets() {
            return Err("--num-buckets does not match --bucket-spec".into());
        }
        return Ok(BucketMode::Spec(spec));
    }
    if args.bucket_spec.is_some() {
        return Err("--bucket-spec requires --bucket-mode spec".into());
    }
    let (mode, warning) = BucketMode::parse_cli(&args.bucket_mode)?;
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    match mode {
        BucketMode::ProgressKpAbs | BucketMode::ProgressKpAbsQ16 => {
            if !(1..=MAX_LAYERSTACK_BUCKETS).contains(&args.num_buckets()) {
                return Err(format!(
                    "--num-buckets must be in [1, {MAX_LAYERSTACK_BUCKETS}] for {} (got {})",
                    mode.canonical_name(),
                    args.num_buckets()
                )
                .into());
            }
            Ok(mode)
        }
        BucketMode::Spec(_) => unreachable!("spec handled above"),
        BucketMode::KingRank9 => {
            if args.num_buckets() != KINGRANK9_NUM_BUCKETS {
                return Err(format!(
                    "--num-buckets must be {KINGRANK9_NUM_BUCKETS} when --bucket-mode kingrank9 is used (got {}); KingRank9 has a fixed 3x3 bucket layout",
                    args.num_buckets(),
                )
                .into());
            }
            if args.progress_coeff.is_some() {
                return Err(
                    "--progress-coeff is not used with --bucket-mode kingrank9; remove it".into(),
                );
            }
            Ok(BucketMode::KingRank9)
        }
    }
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_output_format(
    output_format: OutputFormatArg,
    bucket_mode: BucketMode,
) -> Result<(), Box<dyn std::error::Error>> {
    if output_format == OutputFormatArg::Yaneuraou && !matches!(bucket_mode, BucketMode::KingRank9)
    {
        return Err("--output-format yaneuraou requires LayerStack --bucket-mode kingrank9".into());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
impl SharedCliValidation {
    fn start_superbatch(
        &self,
        cli: &Cli,
        resumed_superbatch: Option<usize>,
    ) -> Result<usize, Box<dyn std::error::Error>> {
        let start_superbatch = cli
            .start_superbatch
            .unwrap_or_else(|| resumed_superbatch.map_or(1, |sb| sb + 1));
        if start_superbatch == 0 {
            return Err("--start-superbatch must be >= 1 (1-indexed)".into());
        }
        Ok(start_superbatch)
    }
}

pub(crate) fn validate_init_seed(cli: &crate::cli::Cli) -> Result<(), String> {
    if cli.init_seed.is_some() && cli.init_from.is_some() && !cli.init_ft_only {
        if matches!(cli.arch, crate::cli::ArchCommand::Simple(_)) {
            return Err("--init-seed has no effect with --init-from on simple".to_string());
        }
        return Err("--init-seed with --init-from requires --init-ft-only".to_string());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
fn validate_shared_cli(
    cli: &Cli,
    ft_fp16_out_raw: bool,
    tf32_raw: bool,
) -> Result<SharedCliValidation, Box<dyn std::error::Error>> {
    cli.validate_score_sources()?;
    let feature_set = FeatureSet::from_canonical_name(&cli.feature_set)
        .ok_or_else(|| -> Box<dyn std::error::Error> {
            let names: Vec<&str> = FeatureSet::ALL
                .iter()
                .map(|fs| fs.canonical_name())
                .collect();
            format!(
                "--feature-set '{}' is not a known feature set (expected one of: {})",
                cli.feature_set,
                names.join(", ")
            )
            .into()
        })?
        .spec();

    let optimizer = OptimizerKind::parse(&cli.optimizer).ok_or_else(|| {
        format!(
            "--optimizer '{}' is not a known optimizer (expected one of: ranger, radam, adamw, sgd)",
            cli.optimizer
        )
    })?;
    if let Some(beta1) = cli.beta1 {
        nnue_train::optimizer::validate_beta1(beta1)?;
    }
    if cli.adam_bias_correction && optimizer != OptimizerKind::AdamW {
        return Err("--adam-bias-correction requires --optimizer adamw".into());
    }
    if cli.transfer_radam_momentum && optimizer != OptimizerKind::Sgd {
        return Err("--transfer-radam-momentum requires --optimizer sgd".into());
    }
    // `--ft-fp16-out` は weight FP16 path の上に積む拡張なので `--ft-fp16` を要求する。
    if ft_fp16_out_missing_ft_fp16(ft_fp16_out_raw, cli.ft_fp16, cli.all_optim) {
        return Err(
            "--ft-fp16-out requires --ft-fp16 (FT activation FP16 builds on the weight \
             FP16 path)"
                .into(),
        );
    }
    // NaN / 範囲外を kernel に流さない。WDL 値の範囲は [`build_wdl_scheduler`] が検証する。
    if !(cli.lr.is_finite() && cli.lr > 0.0) {
        return Err(format!("--lr must be finite and > 0 (got {})", cli.lr).into());
    }
    if !cli.lr_gamma.is_finite() || cli.lr_gamma <= 0.0 {
        return Err(format!("--lr-gamma must be finite and > 0 (got {})", cli.lr_gamma).into());
    }
    if let Some(mult) = cli.l1_lr_mult
        && (!mult.is_finite() || mult < 0.0)
    {
        return Err(format!("--l1-lr-mult must be finite and >= 0 (got {mult})").into());
    }
    if !cli.weight_decay.is_finite() || cli.weight_decay < 0.0 {
        return Err(format!(
            "--weight-decay must be finite and >= 0 (got {})",
            cli.weight_decay
        )
        .into());
    }
    if !cli.batch_size.is_multiple_of(TILED_BATCH_ALIGNMENT) {
        return Err(format!(
            "--batch-size must be a multiple of {TILED_BATCH_ALIGNMENT} (got {}); tiled dense \
             matmul kernels require b % {TILED_BATCH_ALIGNMENT} == 0",
            cli.batch_size
        )
        .into());
    }
    if cli.threads == 0 {
        return Err("--threads must be >= 1".into());
    }
    if cli.init_from.is_some() && cli.resume.is_some() {
        return Err("--init-from and --resume are mutually exclusive (--init-from injects weights but resets the optimizer state; --resume preserves it)".into());
    }
    if cli.superbatches == 0 {
        return Err("--superbatches must be >= 1".into());
    }
    if let Some(0) = cli.keep_checkpoints {
        return Err(
            "--keep-checkpoints must be >= 1 when set (0 would delete every raw checkpoint)".into(),
        );
    }

    Ok(SharedCliValidation {
        feature_set,
        optimizer,
        beta1_override: cli.beta1,
        precision: SharedPrecisionFlags {
            ft_fp16: cli.ft_fp16 || cli.all_optim,
            ft_fp16_out: ft_fp16_out_raw || cli.all_optim,
            fp16_opt_state: cli.fp16_opt_state || cli.all_optim,
            tf32: tf32_raw || cli.all_optim,
        },
    })
}

#[cfg(any(feature = "gpu", test))]
fn lock_sgd_transfer_destination(
    output: &Path,
    net_id: &str,
) -> Result<std::fs::File, Box<dyn std::error::Error>> {
    let filename_prefix = format!("{net_id}-");
    let namespace = output.join(&filename_prefix);
    let prefix = namespace
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("invalid --net-id")?
        .to_lowercase();
    let directory = namespace.parent().ok_or("invalid --output")?;
    std::fs::create_dir_all(directory)
        .map_err(|error| nnue_train::artifact::path_error(directory, error))?;
    let lock_path = directory.join(format!(".{prefix}sgd-transfer.lock"));
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|error| nnue_train::artifact::path_error(&lock_path, error))?;
    lock.try_lock()
        .map_err(|error| nnue_train::artifact::path_error(&lock_path, error.into()))?;
    let latest_namespace = validate_checkpoint_net_id(output, net_id, true)
        .is_ok()
        .then(|| output.join(LATEST_CHECKPOINTS_DIR).join(&filename_prefix));
    let latest_directory = latest_namespace.as_deref().and_then(Path::parent);
    for (directory, latest) in
        std::iter::once((directory, false)).chain(latest_directory.map(|path| (path, true)))
    {
        let entries = match std::fs::read_dir(directory) {
            Ok(entries) => entries,
            Err(e)
                if latest
                    && matches!(
                        e.kind(),
                        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                    ) =>
            {
                continue;
            }
            Err(error) => return Err(nnue_train::artifact::path_error(directory, error).into()),
        };
        for entry in entries {
            let entry =
                entry.map_err(|error| nnue_train::artifact::path_error(directory, error))?;
            let name = entry.file_name().to_string_lossy().to_lowercase();
            let Some((sb, extension)) = name
                .strip_prefix(&prefix)
                .and_then(|suffix| suffix.split_once('.'))
            else {
                continue;
            };
            let matches = if latest {
                extension == "ckpt" && sb.bytes().all(|byte| byte.is_ascii_digit())
            } else {
                matches!(extension, "bin" | "ckpt" | "loader.json")
            };
            if matches && sb.parse::<usize>().is_ok() {
                return Err(format!(
                    "--transfer-radam-momentum starts at superbatch 1 and would reuse checkpoint names in {}; select a different --output or --net-id",
                    directory.display()
                ).into());
            }
        }
    }
    Ok(lock)
}

// clap `requires` is checked before global args are propagated across the subcommand, so the
// dependency on --ft-weight-qat is checked after parsing.
pub(crate) fn validate_ft_weight_qat_start(cli: &crate::cli::Cli) -> Result<(), String> {
    if cli.ft_i8_clamp && !cli.ft_weight_qat {
        return Err("--ft-i8-clamp requires --ft-weight-qat".into());
    }
    if cli.ft_i8_clamp
        && (!cfg!(feature = "native")
            || !matches!(cli.arch, crate::cli::ArchCommand::LayerStack(_)))
    {
        return Err("--ft-i8-clamp requires native LayerStack".into());
    }
    if cli.ft_weight_qat_start_sb.is_none() {
        return Ok(());
    }
    if !cli.ft_weight_qat {
        return Err("--ft-weight-qat-start-sb requires --ft-weight-qat".into());
    }
    if cli.eval_only {
        return Err(
            "--ft-weight-qat-start-sb applies to training only; evaluate with or without --ft-weight-qat".into(),
        );
    }
    if !cli.rescore_qat_forward
        && let Some(start) = cli.ft_weight_qat_start_sb
        && start > cli.superbatches as u64
    {
        return Err(format!(
            "--ft-weight-qat-start-sb {start} is after the last superbatch {}",
            cli.superbatches
        ));
    }
    Ok(())
}

pub(crate) fn validate_rescore_qat_forward(cli: &crate::cli::Cli) -> Result<(), String> {
    if !cli.rescore_qat_forward {
        return Ok(());
    }
    if cli.transfer_radam_momentum {
        return Err(
            "--rescore-qat-forward cannot be combined with --transfer-radam-momentum".into(),
        );
    }
    if cli.rescore_input.is_none() {
        return Err("--rescore-qat-forward is only used with --rescore-input".into());
    }
    if !matches!(cli.arch, crate::cli::ArchCommand::LayerStack(_)) {
        return Err(
            "--rescore-qat-forward is only supported with the layerstack subcommand".into(),
        );
    }
    if cli.resume.is_none() {
        return Err("--rescore-qat-forward requires --resume with a raw checkpoint (.ckpt)".into());
    }
    Ok(())
}

pub(crate) fn validate_ft_sampling(cli: &crate::cli::Cli) -> Result<(), String> {
    if !(0.05..=1.0).contains(&cli.ft_grad_keep) {
        return Err("--ft-grad-keep must be between 0.05 and 1".into());
    }
    if cli.ft_grad_keep == 1.0 {
        return Ok(());
    }
    if !cfg!(feature = "native")
        || !matches!(cli.arch, crate::cli::ArchCommand::LayerStack(_))
        || cli.eval_only
        || cli.rescore_input.is_some()
        || cli.threat_ablate.is_some()
        || cli.threat_norm_dump
        || cli.data.is_empty()
    {
        return Err("--ft-grad-keep requires native LayerStack training with --data".into());
    }
    if cli.freeze_ft {
        return Err("--ft-grad-keep conflicts with --freeze-ft".into());
    }
    if matches!(&cli.arch, crate::cli::ArchCommand::LayerStack(args) if matches!(args.ft_pair_rows, crate::cli::FtPairRows::Limit(1..)))
    {
        return Err("--ft-grad-keep conflicts with --ft-pair-rows".into());
    }
    Ok(())
}

pub(crate) fn validate_ft_weight_clamp(cli: &crate::cli::Cli) -> Result<(), String> {
    let flag = if cli.threat_weight_clamp_i8 {
        "--threat-weight-clamp-i8"
    } else if cli.ft_weight_clamp_i8 {
        "--ft-weight-clamp-i8"
    } else {
        if cli.ft_weight_clamp_i8_interval.is_some() {
            return Err(
                "--ft-weight-clamp-i8-interval requires --ft-weight-clamp-i8 or --threat-weight-clamp-i8"
                    .into(),
            );
        }
        return Ok(());
    };
    let crate::cli::ArchCommand::LayerStack(layerstack) = &cli.arch else {
        return Err(format!("{flag} requires layerstack"));
    };
    if cli.threat_weight_clamp_i8 && layerstack.threat_profile == "off" {
        return Err(format!(
            "{flag} requires Threat features (--threat-profile)"
        ));
    }
    if !cfg!(feature = "native") {
        return Err(format!("{flag} requires the native CUDA backend"));
    }
    if cli.freeze_ft {
        return Err(format!("{flag} conflicts with --freeze-ft"));
    }
    if cli.data.is_empty() || cli.eval_only || cli.rescore_input.is_some() || cli.threat_norm_dump {
        return Err(format!("{flag} requires training with --data"));
    }
    Ok(())
}

#[cfg(feature = "gpu")]
pub(crate) fn run_training(
    cli: &Cli,
    layerstack_head: Option<nnue_format::LayerStackHead>,
) -> Result<(), Box<dyn std::error::Error>> {
    if matches!(cli.arch, ArchCommand::Simple(_)) && (cli.freeze_ft || cli.init_ft_only) {
        return Err("--freeze-ft and --init-ft-only require layerstack".into());
    }
    // アーキ種別で host pipeline を分岐する。Simple は別 driver
    // ([`run_simple_training`]) で受け、LayerStack 側はそのまま既存の flow を継続する。
    let layerstack = match &cli.arch {
        ArchCommand::LayerStack(args) => args,
        ArchCommand::Simple(args) => return run_simple_training(cli, args),
        ArchCommand::BuildInfo => {
            return Err("build-info does not run training".into());
        }
        ArchCommand::BenchPos(_) => {
            return Err("bench-pos must be dispatched before run_training".into());
        }
        ArchCommand::LoaderDigest(_) => {
            return Err("loader-digest must be dispatched before run_training".into());
        }
        #[cfg(any(feature = "oxide-parity", feature = "native"))]
        ArchCommand::NativeBench(_) => {
            return Err("native-bench must be dispatched before training".into());
        }
    };

    // --data は通常学習と --eval-only --test-tail-positions では必須だが、
    // --threat-norm-dump と --eval-only --test-data は学習データを読まないので任意。
    // 必須経路では参照点で明示 error にする (None のまま誤って学習に進ませない)。
    let data = (!cli.data.is_empty()).then_some(cli.data.as_slice());

    if (cli.threat_ablate.is_some() || cli.threat_norm_dump) && cli.init_from.is_none() {
        return Err(
            "--threat-ablate / --threat-norm-dump require --init-from (a quantised \
                    threat .bin to load and mask)"
                .into(),
        );
    }
    if cli.eval_only && cli.init_from.is_none() && cli.resume.is_none() {
        return Err("--eval-only requires --init-from or --resume (weights to evaluate)".into());
    }
    if layerstack.qat_warmup_steps.is_some()
        && !(is_forward_only(cli) && cli.resume.is_some())
        && (layerstack.qat == Some(crate::qat::QatMode::Off)
            || (cli.resume.is_none() && layerstack.qat.is_none()))
    {
        return Err("--qat-warmup-steps requires --qat dense".into());
    }
    validate_rescore_cli(cli, layerstack)?;

    let shared = validate_shared_cli(cli, layerstack.ft_fp16_out, layerstack.tf32)?;
    let feature_set = shared.feature_set;
    let (teacher_shuffle_buffer_mib, teacher_shuffle) = resolve_teacher_shuffle(cli);

    let head = layerstack_head.ok_or("a LayerStack head is required")?;
    if head == nnue_format::LayerStackHead::DenseConcat
        && cli.output_format == OutputFormatArg::Yaneuraou
    {
        return Err("DenseConcat cannot be converted to YaneuraOu SFNN".into());
    }
    // Threat profile の解決。`off` は base と bit-identical (None)。
    let threat_profile = match layerstack.threat_profile.as_str() {
        "off" => None,
        name => Some(ThreatProfile::from_cli(name).ok_or_else(
            || -> Box<dyn std::error::Error> {
                format!(
                    "--threat-profile '{name}' is not a known profile (expected one of: off, {})",
                    ThreatProfile::available()
                )
                .into()
            },
        )?),
    };
    #[cfg(feature = "king-features")]
    if layerstack.king_features != "off"
        && (threat_profile != Some(ThreatProfile::Full) || layerstack.threat_defended)
    {
        return Err(
            "--king-features requires --threat-profile full without --threat-defended".into(),
        );
    }
    let effect_bucket_config = parse_effect_bucket_config(&layerstack.effect_bucket_config)?;
    if cli.output_format == OutputFormatArg::Yaneuraou
        && cli.ft_qa() == nnue_format::layerstack_weights::FtQa::Qa255
    {
        return Err("--output-format yaneuraou requires --ft-qa 127".into());
    }
    if cli.output_format == OutputFormatArg::Yaneuraou
        && (layerstack.psqt || threat_profile.is_some() || effect_bucket_config.is_some())
    {
        return Err(
            "--output-format yaneuraou supports plain LayerStack only; PSQT, threat-profile, and effect-bucket models are not representable in YaneuraOu SFNN"
                .into(),
        );
    }
    if threat_profile.is_some() && effect_bucket_config.is_some() {
        return Err("--effect-bucket is mutually exclusive with --threat-profile".into());
    }
    // PSQT shortcut は全 FT row に material prior を載せる設計で、base row 限定の
    // 境界処理が要る feature 拡張とは同時に使わない。factorizer と threat の併用は
    // threat path で解禁する。
    if threat_profile.is_some() && layerstack.psqt {
        return Err(
            "--threat-profile is mutually exclusive with --psqt for now (the PSQT shortcut \
             must be restricted to base FT rows when threat features are concatenated, which \
             is not yet wired)"
                .into(),
        );
    }
    if effect_bucket_config.is_some() && layerstack.psqt {
        return Err(
            "--effect-bucket is mutually exclusive with --psqt for now (the PSQT shortcut \
             must be restricted to effect bucket FT rows explicitly)"
                .into(),
        );
    }
    // spec の modifier 適用 (確定はこの 1 箇所)。threat と factorizer は独立に
    // 連結でき、両 ON の FT layout は `[base real | threat real | virtual piece-input rows]`。
    // effect bucket は base row 全体を bucket 数倍に展開し、factorizer は共有 mode に応じた
    // piece-input 仮想行 を後ろへ連結する。factorizer は default ON で `--no-ft-factorize` が opt-out。`--init-from` は
    // factorizer と排他で auto-suppress する (量子化 .bin は仮想行を持たないため
    // 初期化元にできない)。threat profile は init-from でも保持する (threat row は
    // .bin に書かれており初期化できる)。
    let feature_set = match (threat_profile, effect_bucket_config) {
        (Some(profile), None) => {
            println!("[train] --threat-profile {profile} → FT input extended by threat dims");
            let spec = feature_set.with_threat_profile(profile);
            #[cfg(feature = "king-features")]
            let spec = match layerstack.king_features.as_str() {
                "pins" => spec.with_pinned_pieces(),
                _ => spec,
            };
            if layerstack.threat_defended {
                spec.with_threat_defended()
            } else {
                spec
            }
        }
        (None, Some(config)) => {
            println!(
                "[train] --effect-bucket {} → FT input extended by effect buckets",
                layerstack.effect_bucket_config
            );
            feature_set.with_effect_bucket_config(config)
        }
        (None, None) => feature_set,
        (Some(_), Some(_)) => {
            unreachable!("effect bucket and threat are rejected before spec construction")
        }
    };
    let feature_set = if let Some(width) = layerstack.threat_width {
        if threat_profile.is_none()
            || width == 0
            || !width.is_multiple_of(2)
            || width > layerstack.ft_out
        {
            return Err(
                "--threat-width requires Threat features and a positive even width <= --ft-out"
                    .into(),
            );
        }
        feature_set.with_threat_width(width)
    } else {
        feature_set
    };
    // Only the packed Threat path implements these two options.
    let feature_set = if feature_set.threat_profile().is_some()
        && (cli.ft_i8_clamp || cli.threat_square_factorize)
    {
        feature_set.with_packed_threat()
    } else {
        feature_set
    };
    let feature_set = if cli.ft_factorize_enabled() {
        if cli.init_from.is_some() {
            println!(
                "[train] --init-from set → ft-factorizer disabled (a quantised .bin has no \
                 virtual factorizer rows)"
            );
            feature_set
        } else {
            let mode = if feature_set.effect_bucket_config().is_some() {
                match layerstack.ft_factorize_effect_bucket_share {
                    EffectBucketFactorizeShare::PoolBuckets => FtFactorizeMode::PoolEffectBuckets,
                    EffectBucketFactorizeShare::PerBucket => FtFactorizeMode::PerEffectBucket,
                }
            } else {
                FtFactorizeMode::Base
            };
            feature_set.with_ft_factorize_mode(mode)
        }
    } else {
        feature_set
    };
    if cli.king_aux_weight != 0.0
        && (!cli.king_aux_weight.is_finite()
            || cli.king_aux_weight < 0.0
            || !cfg!(feature = "native")
            || layerstack.ft_out < 3
            || cli.freeze_ft
            || feature_set.feature_set() != shogi_features::FeatureSet::HalfKaHmMerged
            || feature_set.effect_bucket_config().is_some())
    {
        return Err("--king-aux-weight requires a finite nonnegative weight, native HalfKA_hm-merged, trainable FT with at least three columns and no effect buckets".into());
    }
    let rows = layerstack.ft_out;
    let pairs_supported = FtPairRows::supported(
        cfg!(feature = "native"),
        cli.freeze_ft,
        shared.precision.ft_fp16_out,
        rows,
        feature_set.threat_width(rows),
        feature_set.max_active(),
    ) && cli.ft_grad_keep == 1.0;
    if matches!(layerstack.ft_pair_rows, FtPairRows::Limit(1..)) && !pairs_supported {
        return Err("--ft-pair-rows requires native LayerStack training with unfrozen FT, partial-width Threat, --ft-fp16-out or --all-optim, widths divisible by four and at most 256 active features".into());
    }
    let mut feature_set = apply_threat_square_factorize(cli, layerstack, feature_set)?;
    if cli.king_region_factorize || cli.king_relative_factorize {
        validate_king_region_trainer(
            feature_set,
            layerstack.ft_out,
            layerstack.psqt,
            cli.king_relative_factorize,
        )?;
        if !cli.precision_steps.is_empty() {
            return Err(format!(
                "{} cannot be combined with --precision-steps",
                king_factor_flag(cli.king_relative_factorize)
            )
            .into());
        }
        feature_set = if cli.king_relative_factorize {
            feature_set.with_king_relative_factorize()
        } else {
            feature_set.with_king_region_factorize()
        };
    }

    validate_ft_row_lr_mults(cli, layerstack, feature_set)?;
    // The forward-copy refresh after a clamp (fold / FP16 mirror) launches with a 32-bit element count,
    // so a larger FT would keep reading pre-clamp weights in the next forward pass.
    if (cli.ft_weight_clamp_i8 || cli.threat_weight_clamp_i8)
        && feature_set.train_ft_weight_len(layerstack.ft_out) > u32::MAX as usize
    {
        return Err(format!(
            "--ft-weight-clamp-i8 / --threat-weight-clamp-i8 support at most {} FT weight elements (got {})",
            u32::MAX,
            feature_set.train_ft_weight_len(layerstack.ft_out)
        )
        .into());
    }
    let bucket_mode = validate_bucket_mode(layerstack)?;
    validate_output_format(cli.output_format, bucket_mode)?;
    let midpoint_bucket = layerstack.num_buckets() / 2;
    // 学習は progress 係数未指定を中央 bucket に縮退させるが、リスコアで同じ縮退を
    // 許すと全行が誤 routing のラベルになる。rescore 経路のみ明示エラーにする。
    if cli.rescore_input.is_some()
        && bucket_mode.uses_progress_coeff()
        && layerstack.progress_coeff.is_none()
    {
        return Err(format!(
            "--rescore-input with --bucket-mode {} requires --progress-coeff \
             (without it every position would silently fall into bucket {midpoint_bucket})",
            bucket_mode.canonical_name()
        )
        .into());
    }
    validate_nonnegative_optim_flags(per_group_optim_flags(cli))?;
    if cli.norm_loss && (!cli.norm_loss_factor.is_finite() || cli.norm_loss_factor < 0.0) {
        return Err(format!(
            "--norm-loss-factor must be finite and >= 0 (got {})",
            cli.norm_loss_factor
        )
        .into());
    }
    // loss kernel の選択: --win-rate-model → loss_wrm、未指定 → loss_wdl。
    let loss = if cli.win_rate_model {
        build_wrm_loss(cli)?
    } else {
        if !(cli.scale.is_finite() && cli.scale > 0.0) {
            return Err(format!("--scale must be finite and > 0 (got {})", cli.scale).into());
        }
        LossKind::Sigmoid {
            scale: 1.0 / cli.scale,
        }
    };
    let fv_scale = layerstack_export_fv_scale(layerstack.fv_scale, loss, cli.scale);
    // FT 出力次元は backward の gather kernel が grid を `ft_out / 128` で launch する
    // ため 128 の倍数でなければ末尾行の勾配が計算されない。
    if layerstack.ft_out == 0 || !layerstack.ft_out.is_multiple_of(128) {
        return Err(format!(
            "--ft-out must be a positive multiple of 128 (got {})",
            layerstack.ft_out
        )
        .into());
    }
    // L1 出力次元は skip 1 dim を除いた残りが L2 入力になるので、`l1_effective >= 1`
    // (= `l1_out >= 2`) を要求する。上限 256 は bias backward kernel の shared-mem
    // accumulator (PARTIAL) 固定容量。L1 系 tiled dense matmul kernel は出力次元を
    // 16 幅の out-tile に分割して扱うため、`l1_out` は 16 の倍数でなくてよい。
    if layerstack.l1 < 2 || layerstack.l1 > 256 {
        return Err(format!(
            "--l1 must be in [2, 256] (got {}); the L1 output reserves 1 skip dim and the \
             rest feeds L2",
            layerstack.l1
        )
        .into());
    }
    // L2 出力次元の上限 256 は bias backward kernel の shared-mem accumulator
    // (PARTIAL) 固定容量。L2 / L3 kernel は出力次元を runtime 引数で受けるため
    // `l2_out` は特定数の倍数でなくてよい。
    if layerstack.l2 < 2 || layerstack.l2 > 256 {
        return Err(format!(
            "--l2 must be in [2, 256] (got {}); it is the L2 per-bucket dense output width",
            layerstack.l2
        )
        .into());
    }
    head.validate_dimensions(layerstack.l1, layerstack.l2)?;
    std::fs::create_dir_all(&cli.output)
        .map_err(|error| nnue_train::artifact::path_error(&cli.output, error))?;
    let _transfer_lock = cli
        .transfer_radam_momentum
        .then(|| lock_sgd_transfer_destination(&cli.output, &cli.net_id))
        .transpose()?;

    // progress 系 mode のみ process-global coefficient を使う。KingRank9 は玉位置から
    // 直接求めるため file I/O も progress model 初期化も行わない。
    let mut rescore_coeff_identity: Option<crate::rescore_driver::LoadedArtifact> = None;
    if bucket_mode.uses_progress_coeff() {
        match &layerstack.progress_coeff {
            Some(p) => {
                println!(
                    "[train] loading {} coeff: {}",
                    bucket_mode.canonical_name(),
                    p.display()
                );
                if cli.rescore_input.is_some() {
                    // fingerprint の sha256 をロードに使った byte 列そのものから
                    // 計算する (読み直すと差し替え時に hash と実体が乖離する)。
                    // 読みと identity は同じ canonical path。
                    let canonical = p.canonicalize().map_err(|e| {
                        format!(
                            "failed to canonicalize --progress-coeff {}: {e}",
                            p.display()
                        )
                    })?;
                    let bytes = std::fs::read(&canonical)?;
                    rescore_coeff_identity =
                        Some(crate::rescore_driver::LoadedArtifact::from_loaded_bytes(
                            &canonical, &bytes,
                        )?);
                    ShogiProgressKPAbs::load_from_bytes(&bytes).map_err(
                        |e| -> Box<dyn std::error::Error> {
                            format!("failed to load --progress-coeff {}: {e}", p.display()).into()
                        },
                    )?;
                } else {
                    ShogiProgressKPAbs::load_from_bin(p).map_err(
                        |e| -> Box<dyn std::error::Error> {
                            format!("failed to load --progress-coeff {}: {e}", p.display()).into()
                        },
                    )?;
                }
            }
            None => eprintln!(
                "[train] note: --progress-coeff not given; all positions map to bucket {midpoint_bucket} (sigmoid(0) = 0.5)"
            ),
        }
    }

    // norm-dump は load した threat FT 重みの host 側 L2 分解だけで GPU を要さない。
    // CUDA context / GpuTrainer の構築前に load → dump → return し、GPU 非搭載の
    // ホストでも回せるようにする (--threat-ablate / --eval-only は GPU で評価するため対象外)。
    if cli.threat_norm_dump {
        let init = cli
            .init_from
            .as_ref()
            .ok_or("--threat-norm-dump requires --init-from")?;
        let mut reader = std::io::BufReader::new(nnue_train::artifact::open(init)?);
        let weights = LayerStackWeights::load_quantised_with_psqt(
            &mut reader,
            feature_set,
            layerstack.ft_out,
            layerstack.l1,
            layerstack.l2,
            layerstack.num_buckets(),
            layerstack.psqt,
        )?;
        if weights.head != head {
            return Err("input network head does not match --layerstack-head".into());
        }
        crate::threat_ablate::norm_dump(&weights, layerstack.ft_out);
        return Ok(());
    }

    let ctx = CudaContext::new(0)?;
    println!("[train] CUDA context ready, building GpuTrainer (LayerStack)...");
    println!("[train] optimizer: {}", shared.optimizer.name());
    println!(
        "[train] beta1: {}",
        shared.optimizer.resolve_beta1(shared.beta1_override)
    );
    // `--all-optim` は 4 risky 速度 flag を一括 ON にする shortcut (個別 flag と OR)。
    // 実効値は起動時 log に展開出力し reproducibility 確保。
    let SharedPrecisionFlags {
        ft_fp16,
        ft_fp16_out,
        fp16_opt_state,
        tf32,
    } = shared.precision;
    if cli.all_optim {
        println!(
            "[train] --all-optim → ft_fp16={ft_fp16} ft_fp16_out={ft_fp16_out} \
             fp16_opt_state={fp16_opt_state} tf32={tf32}"
        );
    }
    let norm_loss_factor = if cli.norm_loss {
        println!(
            "[train] norm loss active (factor = {})",
            cli.norm_loss_factor
        );
        Some(cli.norm_loss_factor)
    } else {
        None
    };
    // PSQT shortcut の初期 weight (`--psqt` 有効時のみ確保)。`zeroed` は全 0、`material`
    // は piece centipawn / out_scaling で全 bucket 同値を書く (Stockfish 系の prior)。
    // out_scaling 規約: WRM 有効時は `wrm_nnue2score` (= net_output が logit(WRM(cp)) の
    // domain、PSQT も同 scale で寄与する)、無効時は `scale` (= sigmoid 経路の cp → logit
    // 変換係数)。
    let psqt_init_vec: Option<Vec<f32>> = if layerstack.psqt {
        let n = feature_set.ft_in() * layerstack.num_buckets();
        let vec = match layerstack.psqt_init {
            PsqtInit::Zeroed => vec![0.0_f32; n],
            PsqtInit::Material => {
                let out_scaling = if cli.win_rate_model {
                    cli.wrm_nnue2score
                } else {
                    cli.scale
                };
                if !(out_scaling.is_finite() && out_scaling > 0.0) {
                    return Err(format!(
                        "--psqt-init material requires a positive out_scaling \
                         (got {} from {})",
                        out_scaling,
                        if cli.win_rate_model {
                            "--wrm-nnue2score"
                        } else {
                            "--scale"
                        }
                    )
                    .into());
                }
                shogi_features::psqt_material_values(
                    &feature_set,
                    layerstack.num_buckets(),
                    out_scaling,
                )
            }
        };
        println!(
            "[train] PSQT shortcut: enabled (init={:?}, out_scaling={})",
            layerstack.psqt_init,
            if cli.win_rate_model {
                cli.wrm_nnue2score
            } else {
                cli.scale
            }
        );
        Some(vec)
    } else {
        println!("[train] PSQT shortcut: disabled");
        None
    };

    let init_spec = build_layerstack_init_spec(cli);
    let optim_groups = resolve_layerstack_optim_groups(cli);
    let per_group_recorded = per_group_optim_overridden(cli);
    for (name, value) in ft_row_lr_flags(cli) {
        if let Some(value) = value {
            println!("[train] {name}={value}");
        }
    }
    if per_group_recorded {
        println!(
            "[train] per-group optim: ft(wd={}, lr_mult={}) l1(lr_mult={}) dense(wd={}, lr_mult={}) \
             bias(wd={}, lr_mult={})",
            optim_groups.ft.weight_decay,
            optim_groups.ft.lr_mult,
            optim_groups
                .effective(crate::optim_groups::OptimGroupKind::L1, 1.0)
                .1,
            optim_groups.dense.weight_decay,
            optim_groups.dense.lr_mult,
            optim_groups.bias.weight_decay,
            optim_groups.bias.lr_mult,
        );
    }
    // --eval-only と --rescore-input は forward (+ eval-only は loss) しか使わない
    // ため、optimizer state と backward workspace を確保しない forward-only trainer
    // で構築する (同一 batch size でも device memory が学習構成より大幅に小さく、
    // 12GB 級 GPU で大 batch が通る)。
    let mut trainer = GpuTrainer::new_with_options(
        &ctx,
        cli.batch_size,
        layerstack.ft_out,
        layerstack.l1,
        layerstack.l2,
        head,
        layerstack.num_buckets(),
        bucket_mode,
        PrecisionFlags {
            tf32,
            ft_fp16,
            ft_fp16_out,
            fp16_opt_state,
            ft_state_host: layerstack.ft_state_host,
        },
        feature_set,
        shared.optimizer,
        optim_groups,
        norm_loss_factor,
        psqt_init_vec.as_deref(),
        &init_spec,
        is_forward_only(cli),
        initial_ft_qat(cli),
    )
    .map_err(|e| {
        if gpu_runtime::is_out_of_memory(e.as_ref()) {
            gpu_oom_error(
                cli.batch_size,
                ft_fp16,
                ft_fp16_out,
                fp16_opt_state,
                "--ft-out",
                layerstack.ft_out,
                OomFeatureConfig {
                    threat_profile: Some(layerstack.threat_profile.as_str()),
                    effect_bucket_config: Some(layerstack.effect_bucket_config.as_str()),
                },
            )
        } else {
            e
        }
    })?;
    trainer.wdl_ignore_draws = cli.wdl_ignore_draws;
    trainer.configure_king_aux(cli.king_aux_weight, cli.king_aux_stats)?;
    #[cfg(feature = "native")]
    if !cli.precision_steps.is_empty() {
        trainer.configure_precision_diagnostic(
            &ctx,
            cli.precision_steps.clone(),
            cli.precision_samples,
            cli.precision_seed,
        )?;
    }
    trainer.set_freeze_ft(cli.freeze_ft);
    let (ft_pair_rows, reason) = layerstack.ft_pair_rows.resolve(
        pairs_supported,
        is_forward_only(cli),
        trainer.gathers_tiles_for_cache(),
    );
    if layerstack.ft_pair_rows == FtPairRows::Auto {
        println!("[train] --ft-pair-rows auto -> {ft_pair_rows} ({reason})");
    }
    #[cfg(feature = "native")]
    {
        trainer.ft_pair_limit = ft_pair_rows;
        trainer.ft_pairs_optional = layerstack.ft_pair_rows == FtPairRows::Auto;
    }
    if layerstack.use_l1_shared_from_buckets(is_forward_only(cli)) {
        trainer.enable_l1_shared_from_buckets()?;
    }
    trainer.ft_qa = cli.ft_qa();
    trainer.ft_weight_clamp_i8 = cli.ft_weight_clamp_i8;
    trainer.threat_weight_clamp_i8 = cli.threat_weight_clamp_i8;
    trainer.ft_weight_clamp_i8_interval = cli.ft_weight_clamp_interval();
    if layerstack.stack_shared_delta {
        trainer.enable_stack_shared_delta()?;
    }
    // resume / init-from の処理 → 開始 superbatch と (resume なら) 親 run id /
    // 保存済 LR horizon を決める。
    // rescore の fingerprint 用に、ロード時点で固定した artifact identity。
    let mut rescore_net_identity: Option<crate::rescore_driver::LoadedArtifact> = None;
    trainer.adam_bias_correction = cli.adam_bias_correction;
    trainer.beta1_override = shared.beta1_override;
    let (resumed_superbatch, resume_producer, resumed_lr_horizon): (
        Option<usize>,
        Option<crate::ckpt::ResumeProducer>,
        Option<usize>,
    ) = if let Some(init) = &cli.init_from {
        println!(
            "[train] injecting pretrained weights from {} (optimizer state reset)",
            init.display()
        );
        // rescore は fingerprint に「ロードに使った byte 列そのもの」の sha256 を
        // 書くため、file を一括で読んでから同じ buffer で parse する。学習経路は
        // 従来どおり streaming (数百 MB を余分に保持しない)。
        let mut weights = if cli.init_ft_only {
            load_ft_source(
                init,
                feature_set,
                layerstack.ft_out,
                layerstack
                    .psqt
                    .then_some((bucket_mode, layerstack.num_buckets())),
            )?
        } else if cli.rescore_input.is_some() {
            // hash とロードの対象を同じ実体にするため、canonical path に解決して
            // から読む (symlink 差し替えで両者が乖離しないように)。
            let canonical = init.canonicalize().map_err(|e| {
                format!("failed to canonicalize --init-from {}: {e}", init.display())
            })?;
            let bytes = std::fs::read(&canonical)?;
            rescore_net_identity = Some(crate::rescore_driver::LoadedArtifact::from_loaded_bytes(
                &canonical, &bytes,
            )?);
            let mut reader = std::io::Cursor::new(&bytes[..]);
            LayerStackWeights::load_quantised_with_psqt(
                &mut reader,
                feature_set,
                layerstack.ft_out,
                layerstack.l1,
                layerstack.l2,
                layerstack.num_buckets(),
                layerstack.psqt,
            )?
        } else {
            let mut reader = std::io::BufReader::new(nnue_train::artifact::open(init)?);
            LayerStackWeights::load_quantised_with_psqt(
                &mut reader,
                feature_set,
                layerstack.ft_out,
                layerstack.l1,
                layerstack.l2,
                layerstack.num_buckets(),
                layerstack.psqt,
            )?
        };
        if is_forward_only(cli) {
            if let Some(requested) = cli.explicit_ft_qa()
                && requested != weights.ft_qa
            {
                return Err(format!(
                    "input network FT scale is {}, but --ft-qa is {}",
                    weights.ft_qa.scale(),
                    requested.scale(),
                )
                .into());
            }
            trainer.ft_qa = weights.ft_qa;
        } else if weights.ft_qa != trainer.ft_qa {
            if cli.explicit_ft_qa().is_none() {
                return Err(format!(
                    "input network FT scale is {}, but training uses --ft-qa {}; pass --ft-qa explicitly to choose the training scale",
                    weights.ft_qa.scale(),
                    trainer.ft_qa.scale(),
                )
                .into());
            }
            println!(
                "[train] --init-from FT scale {} is re-quantized to --ft-qa {} on export",
                weights.ft_qa.scale(),
                trainer.ft_qa.scale(),
            );
        }
        if let Some(spec) = cli.threat_ablate.as_deref() {
            let stats = crate::threat_ablate::apply(&mut weights, layerstack.ft_out, spec)
                .map_err(std::io::Error::other)?;
            println!(
                "[ablate] spec={spec} zeroed_dims={} zeroed_pairs={} (threat_dims={})",
                stats.zeroed_dims,
                stats.zeroed_pairs,
                weights.feature_set.threat_dims(),
            );
        }
        if cli.init_ft_only {
            trainer.load_ft_weights(&weights)?;
        } else {
            trainer.load_layerstack_weights(&weights)?;
        }
        (None, None, None)
    } else if let Some(ckpt) = &cli.resume {
        // rescore は .ckpt (数 GB 級) を stream hash → 直後にロード → stat 等値の
        // 検証で identity を固定する (hash とロードの間の差し替えを検出可能にする)。
        // hash とロードは同じ canonical path を使う (symlink 差し替えで「hash した
        // 物」と「読んだ物」が乖離しないように)。
        let ckpt = if cli.rescore_input.is_some() {
            let canonical = ckpt
                .canonicalize()
                .map_err(|e| format!("failed to canonicalize --resume {}: {e}", ckpt.display()))?;
            rescore_net_identity = Some(crate::rescore_driver::LoadedArtifact::hash_file(
                &canonical,
            )?);
            canonical
        } else {
            ckpt.clone()
        };
        let (sb, producer, lr_horizon) =
            trainer.load_raw_checkpoint(&ckpt, cli.transfer_radam_momentum)?;
        if let Some(identity) = &rescore_net_identity {
            identity.verify_unchanged("--resume checkpoint")?;
        }
        if cli.transfer_radam_momentum {
            println!(
                "[train] starting SGD from RAdam weights and momentum in {} (source superbatch {sb})",
                ckpt.display(),
            );
        } else {
            println!(
                "[train] resuming from {} at superbatch {}",
                ckpt.display(),
                sb + 1
            );
        }
        if producer.run_id.is_none() {
            println!(
                "[train] note: {} predates producer run id embedding; \
                 experiment.json lineage.parent_id will be omitted",
                ckpt.display()
            );
        }
        (Some(sb), Some(producer), lr_horizon)
    } else {
        (None, None, None)
    };

    if cli.resume.is_none() && layerstack.lookahead_init.as_deref() == Some("fast") {
        trainer.initialize_lookahead_from_master()?;
    }
    trainer.configure_qat(layerstack.qat)?;
    trainer.qat_warmup_steps = crate::qat::resolve_warmup(
        layerstack.qat_warmup_steps,
        trainer.qat_warmup_steps,
        trainer.qat_mode,
        cli.resume.is_some() && !cli.transfer_radam_momentum,
        is_forward_only(cli),
    )?;
    if let Some(steps) = trainer.qat_warmup_steps {
        println!(
            "[train] QAT warmup: {steps} optimizer updates; active={}",
            trainer.qat_active()
        );
    }
    validate_rescore_qat_mode(cli, trainer.qat_mode)?;
    println!(
        "[train] dense QAT={} (dense weights/biases and activations)",
        trainer.qat_mode.name()
    );

    // start_superbatch の決定 + 範囲チェック (1 <= start <= --superbatches)。
    let start_superbatch = shared.start_superbatch(
        cli,
        resumed_superbatch.filter(|_| !cli.transfer_radam_momentum),
    )?;
    // 学習しない経路には train-range 制約を課さない。これを課すと最終
    // checkpoint (start = saved_sb + 1 > --superbatches) を --resume で評価 /
    // リスコアできない。
    if start_superbatch > cli.superbatches && !is_forward_only(cli) {
        return Err(format!(
            "--start-superbatch {start_superbatch} > --superbatches {} (nothing to train); pass a larger --superbatches or a smaller start",
            cli.superbatches
        )
        .into());
    }
    if cli.resume.is_some() && cli.start_superbatch.is_some() {
        println!(
            "[train] (--start-superbatch {start_superbatch} overrides the resumed checkpoint's superbatch+1)"
        );
    }

    let lr_scheduler =
        build_layerstack_lr_scheduler(cli, resumed_lr_horizon, trainer.lr_total_steps)?;
    if let Some(scheduler) = &lr_scheduler {
        validate_wsd_branch(
            cli,
            scheduler,
            resumed_lr_horizon,
            trainer.lr_total_steps,
            start_superbatch,
            nnue_train::trainer::TrainerBackend::completed_steps(&trainer),
        )?;
    }
    let wdl_scheduler = build_wdl_scheduler(cli)?;
    let cfg = TrainingConfig {
        control_file: cli.control_file.clone(),
        resume_checkpoint: cli.resume.clone().filter(|_| !cli.transfer_radam_momentum),
        resume_superbatch_override: cli.start_superbatch.is_some(),
        resume_input: cli.resume_input.into(),
        progress_coeff: layerstack.progress_coeff.clone(),
        net_id: cli.net_id.clone(),
        feature_set,
        output_dir: cli.output.clone(),
        start_superbatch,
        end_superbatch: cli.superbatches,
        batches_per_superbatch: cli.batches_per_superbatch,
        batch_size: cli.batch_size,
        save_rate: cli.save_rate,
        latest_checkpoint_rate: cli.latest_checkpoint_rate,
        fv_scale,
        output_format: cli.output_format.into(),
        keep_raw_checkpoints: cli.keep_checkpoints,
        loss,
        validation_wdl: cli.validation_wdl,
        wdl_jitter: cli.wdl_jitter(),
        score_drop_abs: cli.score_drop_abs,
        sampling: cli.sampling(),
        score_clamp_abs: cli.score_clamp_abs,
        score_source: cli.score_source().map(ScoreSource::to_path_buf),
        skip_mask: cli.skip_mask.clone(),
        mix_sources: cli.mix_sources(),
        mix_seed: cli.mix_seed,
        tree_sample_eval_only: cli.tree_sample_eval_only,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        teacher_shuffle_seed: cli.teacher_shuffle_seed,
        threads: cli.threads,
        test_data: cli.test_data.clone(),
        test_positions: cli.test_positions,
        test_tail_positions: cli.test_tail_positions,
        compute_bucket: true,
        num_buckets: layerstack.num_buckets(),
        monitor_fp16_clamps: cli.monitor_fp16_clamps,
        monitor_active_features: cli.monitor_active_features,
    };

    #[cfg(feature = "native")]
    {
        trainer.configure_ft_sampling(cli.ft_grad_keep, cli.teacher_shuffle_seed)?;
        trainer.configure_ft_i8(cli.ft_i8_clamp)?;
        if let Some(note) = forward_only_speed_note(cli, &layerstack.speed) {
            println!("[train] {note}");
        }
        if !is_forward_only(cli) {
            trainer.configure_speed(layerstack.speed.options())?;
            if !cli.freeze_ft && !crate::trainer_layerstack::l1_input_gradient_fused(layerstack.l1)
            {
                println!(
                    "[train] FT output gradient: separate kernels, slower than the fused kernel for at most 64 L1 outputs"
                );
            }
        }
    }
    #[cfg(not(feature = "native"))]
    if layerstack.speed.options() != Default::default() {
        return Err("the training speed options require the native backend".into());
    }

    // forward 用 FT weight (`--ft-fp16` の mirror / factorizer の comb) を学習
    // 開始時の `ft_w` (init / --init-from / --resume いずれか) と一度同期する。
    // 以降は optimizer (mirror) または step 末の fold (comb) が維持する。
    if cli.ft_weight_qat {
        match cli.ft_weight_qat_start_sb {
            Some(start) => trainer.ft_weight_qat_start_sb = Some(start),
            None => trainer.enable_ft_weight_qat()?,
        }
    }
    trainer.sync_ft_forward_weights()?;
    #[cfg(feature = "native")]
    if !is_forward_only(cli) {
        let superbatches = (cli.superbatches + 1).saturating_sub(start_superbatch) as u64;
        let steps = superbatches.saturating_mul(cli.batches_per_superbatch as u64);
        for note in trainer.speed_option_notes(start_superbatch as u64, steps) {
            println!("[train] {note}");
        }
    }

    if let Some(rescore_input) = &cli.rescore_input {
        if cli.rescore_qat_forward && cli.ft_weight_qat_start_sb.is_some() {
            // Held-out validation runs at the end of the saved superbatch.
            nnue_train::trainer::TrainerBackend::begin_superbatch(
                &mut trainer,
                resumed_superbatch.ok_or("--rescore-qat-forward requires --resume")?,
            )?;
        }
        let qat_forward = cli.rescore_qat_forward.then(|| trainer.rescore_qat_state());
        if let Some(state) = &qat_forward {
            let warmup = state
                .warmup_steps
                .map_or_else(|| "none".to_string(), |steps| steps.to_string());
            let ft_schedule = match (cli.ft_weight_qat, cli.ft_weight_qat_start_sb) {
                (false, _) => "--ft-weight-qat absent".to_string(),
                (true, None) => "--ft-weight-qat from the first superbatch".to_string(),
                (true, Some(start)) => format!("--ft-weight-qat --ft-weight-qat-start-sb {start}"),
            };
            println!(
                "[rescore] QAT forward: dense_mode={} dense_active={} completed_updates={} \
                 warmup_steps={warmup} ft_weight_qat_active={} ({ft_schedule}) ft_qa={}",
                state.mode.name(),
                state.dense_active,
                state.completed_updates,
                state.ft_weight_qat_active,
                state.ft_qa.scale(),
            );
        }
        // flag 整合は validate_rescore_cli で検証済み。ここでは解決済みの値と
        // ロード時に固定した identity を driver へ渡すだけ。入力 PSV も一度だけ
        // canonical に解決し、fingerprint / loader / 最終検証の全消費を同じ実体に
        // 揃える (worker が chunk ごとに open する path も canonical になる)。
        let rescore_input = canonicalize_rescore_input(rescore_input)?;
        let weights_source = if cli.init_from.is_some() {
            "init-from-bin"
        } else {
            "resume-ckpt"
        };
        let ft_factorize = if feature_set.ft_factorize() {
            match feature_set.ft_factorize_mode() {
                shogi_features::FtFactorizeMode::Base => "base",
                shogi_features::FtFactorizeMode::PoolEffectBuckets => "pool-effect-buckets",
                shogi_features::FtFactorizeMode::PerEffectBucket => "per-effect-bucket",
            }
        } else {
            "off"
        };
        let rescore_cfg = crate::rescore_driver::RescoreConfig {
            input: &rescore_input,
            output_dir: cli
                .rescore_output
                .as_deref()
                .ok_or("--rescore-input requires --rescore-output")?,
            score_scale: cli
                .rescore_score_scale
                .ok_or("--rescore-input requires --rescore-score-scale")?,
            score_clip: cli.rescore_score_clip,
            batch_size: cli.batch_size,
            feature_set,
            bucket_mode,
            num_buckets: layerstack.num_buckets(),
            net: rescore_net_identity.ok_or("--rescore-input requires --init-from or --resume")?,
            weights_source,
            arch: layerstack_architecture(
                layerstack.ft_out,
                layerstack.l1,
                layerstack.l2,
                layerstack.num_buckets(),
                head,
            ),
            threat_profile: layerstack.threat_profile.clone(),
            effect_bucket: layerstack.effect_bucket_config.clone(),
            ft_factorize,
            psqt: layerstack.psqt,
            stack_shared_delta: layerstack.stack_shared_delta,
            progress_coeff: rescore_coeff_identity,
            qat_forward,
        };
        return crate::rescore_driver::run_rescore(&mut trainer, &rescore_cfg);
    }

    let Some(lr_scheduler) = lr_scheduler else {
        // eval-only は resume の位置が --superbatches を超えていても評価できる。
        cfg.validate_test_positions()?;
        let wdl_lambda = cli
            .validation_wdl
            .unwrap_or_else(|| wdl_scheduler.blend(0, cfg.end_superbatch, cfg.end_superbatch));
        let set = match (&cfg.test_data, cfg.test_tail_positions) {
            (Some(test_path), None) => {
                nnue_train::validation::HeldoutSet::load_from_range_with_score_sources(
                    &[test_path],
                    0,
                    nnue_train::dataloader::teacher_file_bytes(test_path)?,
                    cfg.batch_size,
                    cfg.score_drop_abs,
                    cfg.score_clamp_abs,
                    cfg.test_positions,
                    &bucket_mode,
                    cfg.feature_set,
                    cfg.num_buckets,
                    nnue_train::dataloader::LabelOptions {
                        score_source: None,
                        tree_sample_eval_only: cfg.tree_sample_eval_only,
                    },
                )?
            }
            (None, Some(n)) => {
                if n == 0 {
                    return Err("--test-tail-positions must be >= 1".into());
                }
                let data = data.ok_or(
                    "--eval-only --test-tail-positions requires --data (the file whose tail is the held-out set)",
                )?;
                let file_size = nnue_train::dataloader::teacher_data_bytes(data)?;
                let record_bytes = nnue_train::dataloader::teacher_format(data)?.record_bytes();
                let tail_bytes = n.checked_mul(record_bytes).ok_or_else(|| {
                    std::io::Error::other("--test-tail-positions * record size overflows u64")
                })?;
                if tail_bytes >= file_size {
                    return Err("--test-tail-positions leaves no data to evaluate".into());
                }
                nnue_train::validation::HeldoutSet::load_from_range_with_score_sources(
                    data,
                    file_size - tail_bytes,
                    file_size,
                    cfg.batch_size,
                    cfg.score_drop_abs,
                    cfg.score_clamp_abs,
                    cfg.test_positions,
                    &bucket_mode,
                    cfg.feature_set,
                    cfg.num_buckets,
                    nnue_train::dataloader::LabelOptions {
                        score_source: cfg.score_source.as_ref().map(ScoreSource::as_deref),
                        tree_sample_eval_only: cfg.tree_sample_eval_only,
                    },
                )?
            }
            _ => {
                return Err(
                    "--eval-only requires exactly one of --test-tail-positions / --test-data"
                        .into(),
                );
            }
        };
        let report =
            set.with_decode_threads(cfg.threads)
                .evaluate(&mut trainer, wdl_lambda, loss)?;
        println!(
            "[eval-only] test_loss={:.8} test_accuracy={:.6} n_positions={} n_counted={} \
             wdl_lambda={wdl_lambda}",
            report.mean_loss, report.accuracy, report.n_positions, report.n_counted,
        );
        return Ok(());
    };

    trainer.lr_total_steps = lr_scheduler.total_steps();

    // ここに到達 = 通常学習 (eval-only / norm-dump は上で return 済)。学習には --data が要る。
    let data = data.ok_or("training requires --data")?;

    let keep_bucket = cfg.sampling.prepare_keep_bucket()?;
    let sampling_params = SamplingParams::with_prepared_keep_bucket(
        cfg.tree_sample_eval_only,
        cfg.sampling.clone(),
        keep_bucket.as_ref(),
    );
    let mut experiment = build_experiment_logger(
        cli,
        sampling_params,
        layerstack,
        ft_pair_rows,
        head,
        trainer.qat_mode,
        trainer.qat_warmup_steps,
        bucket_mode,
        feature_set,
        start_superbatch,
        resumed_superbatch,
        resume_producer,
        data,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        &lr_scheduler,
        fv_scale,
    )?;
    println!("[train] experiment log: {}", experiment.path().display());
    if let Some(decay) = cli.l1_shared_weight_decay {
        println!("[train] l1_shared_weight_decay={decay}");
    }
    if cli.adam_bias_correction {
        println!("[train] adam_bias_correction=true");
    }
    if let Some(mult) = cli.l1_lr_mult {
        println!("[train] l1_lr_mult={mult}");
    }

    let result = nnue_train::trainer::run_with_prepared_keep_bucket(
        &mut trainer,
        data,
        (&bucket_mode, keep_bucket),
        &lr_scheduler,
        &wdl_scheduler,
        &cfg,
        Some(&mut experiment),
    );
    if result.is_err() {
        // run が error 終了したことを experiment.json に残す (status は "running"
        // のまま、results.interrupted を立てる)。`run` は正常終了時のみ
        // status を "completed" にする。
        experiment.mark_interrupted();
        if let Err(e) = experiment.write() {
            eprintln!(
                "[train] warning: failed to write experiment log {}: {e}",
                experiment.path().display()
            );
        }
    }
    result?;
    Ok(())
}

/// PSV 教師データ 1 局面のバイト数 (`shogi_format::PackedSfenValue` = `[u8; 40]`)。
/// crate 側 `nnue_train::dataloader::PSV_RECORD_BYTES` を re-export している。
#[cfg(feature = "gpu")]
pub(crate) use nnue_train::dataloader::PSV_RECORD_BYTES;

/// LayerStack network の architecture 記述子 (FT → L1 → L2、progress N-bucket)。
/// experiment.json `params.architecture` に記録する。FT 出力次元は `--ft-out`、L1
/// 出力次元は `--l1`、L2 出力次元は `--l2`、bucket 数は `--num-buckets` で可変。
#[cfg(feature = "gpu")]
pub(crate) fn layerstack_architecture(
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
    head: nnue_format::LayerStackHead,
) -> String {
    match head {
        nnue_format::LayerStackHead::SplitSkip => {
            format!("LayerStack-{ft_out}-{l1_out}-{l2_out}-{num_buckets}bucket")
        }
        nnue_format::LayerStackHead::DenseConcat => {
            format!("LayerStacks-DenseConcat {ft_out}-{l1_out}-{l2_out} ({num_buckets} buckets)")
        }
    }
}

/// `--lr-schedule` と関連 flag から runtime LR scheduler を構築する。`--lr` /
/// `--lr-gamma` の finite/正値検証は caller 側で済ませている前提で、ここでは
/// schedule 固有 flag (decay 終端 / one-cycle 係数 / warmup) を検証する。
/// LayerStack / Simple 両 driver が同じ配線を共有するための単一エントリポイント。
///
/// linear/cosine/exponential の終端 (`--lr-final-superbatch` 未指定時) と one-cycle
/// の total horizon は `--superbatches` から決まるため、resume で `--superbatches` を
/// 変えると同じ superbatch でも返す lr が変わる (曲線が伸縮する)。step は horizon を
/// 持たず `--superbatches` に依存しないので影響を受けない。
///
/// `resumed_horizon` は v5+ checkpoint から復元した保存済 horizon ([`crate::ckpt`])。
/// 指定時は `--superbatches` 由来の default より優先され、curve が `--superbatches`
/// から独立に再現される。優先順位は [`resolve_lr_horizon`] 参照。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn build_lr_scheduler(
    cli: &Cli,
    resumed_horizon: Option<usize>,
) -> Result<LrSchedulerEnum, Box<dyn std::error::Error>> {
    build_lr_scheduler_with_steps(cli, resumed_horizon, cli.lr_total_steps)
}

#[cfg(any(feature = "gpu", test))]
fn build_lr_scheduler_with_steps(
    cli: &Cli,
    resumed_horizon: Option<usize>,
    total_steps: Option<u64>,
) -> Result<LrSchedulerEnum, Box<dyn std::error::Error>> {
    use nnue_train::schedule::*;

    if total_steps.is_some()
        && !matches!(
            cli.lr_schedule,
            LrScheduleArg::OneCycle | LrScheduleArg::Wsd
        )
    {
        return Err("--lr-total-steps requires --lr-schedule one-cycle or wsd".into());
    }
    if total_steps == Some(0) {
        return Err("--lr-total-steps must be positive".into());
    }
    let lr = cli.lr;
    // linear / cosine / exponential の減衰終端 superbatch。優先順位は explicit
    // --lr-final-superbatch > resume した保存 horizon > --superbatches。horizon を
    // 使う schedule の arm 内でのみ解決する (horizon を持たない step / constant /
    // drop で resume horizon の note を出さないため)。
    let decay_horizon =
        || resolve_lr_horizon(cli.lr_final_superbatch, resumed_horizon, cli.superbatches);

    let base = match cli.lr_schedule {
        LrScheduleArg::Step => LrSchedulerEnum::Step(StepLR {
            start: lr,
            gamma: cli.lr_gamma,
            step: cli.lr_step.max(1),
        }),
        LrScheduleArg::Constant => LrSchedulerEnum::Constant(ConstantLR { value: lr }),
        LrScheduleArg::Drop => LrSchedulerEnum::Drop(DropLR {
            start: lr,
            gamma: cli.lr_gamma,
            drop: cli.lr_step,
        }),
        LrScheduleArg::Linear => {
            let final_superbatch = decay_horizon();
            validate_decay(cli.lr_final, final_superbatch, false)?;
            LrSchedulerEnum::LinearDecay(LinearDecayLR {
                initial_lr: lr,
                final_lr: cli.lr_final,
                final_superbatch,
            })
        }
        LrScheduleArg::Cosine => {
            let final_superbatch = decay_horizon();
            validate_decay(cli.lr_final, final_superbatch, false)?;
            LrSchedulerEnum::CosineDecay(CosineDecayLR {
                initial_lr: lr,
                final_lr: cli.lr_final,
                final_superbatch,
            })
        }
        LrScheduleArg::Exponential => {
            let final_superbatch = decay_horizon();
            validate_decay(cli.lr_final, final_superbatch, true)?;
            LrSchedulerEnum::ExponentialDecay(ExponentialDecayLR {
                initial_lr: lr,
                final_lr: cli.lr_final,
                final_superbatch,
            })
        }
        LrScheduleArg::OneCycle => {
            validate_cycle_factors(cli)?;
            if let Some(total) = total_steps {
                LrSchedulerEnum::StepOneCycle(StepOneCycleLR::new(
                    lr,
                    cli.lr_warmup_pct,
                    cli.lr_div_factor,
                    cli.lr_final_div_factor,
                    total,
                ))
            } else {
                let total = resolve_lr_horizon(None, resumed_horizon, cli.superbatches).max(1);
                LrSchedulerEnum::OneCycle(OneCycleLR::new(
                    lr,
                    cli.lr_warmup_pct,
                    cli.lr_div_factor,
                    cli.lr_final_div_factor,
                    total,
                ))
            }
        }
        LrScheduleArg::Wsd => {
            validate_cycle_factors(cli)?;
            if cli.lr_warmup_pct >= 1.0 {
                return Err(format!(
                    "--lr-warmup-pct must be below 1.0 for --lr-schedule wsd (got {}); a warmup \
                     over the whole schedule never reaches the peak or the decay",
                    cli.lr_warmup_pct
                )
                .into());
            }
            if !cli.lr_decay_pct.is_finite() || !(0.0..=1.0).contains(&cli.lr_decay_pct) {
                return Err(format!(
                    "--lr-decay-pct must be finite and in [0.0, 1.0] (got {})",
                    cli.lr_decay_pct
                )
                .into());
            }
            let (total, per_update) = match total_steps {
                Some(total) => (total, true),
                None => {
                    let horizon = decay_horizon();
                    if horizon == 0 {
                        return Err("--lr-final-superbatch must be >= 1".into());
                    }
                    (horizon as u64, false)
                }
            };
            LrSchedulerEnum::Wsd(WsdLR::new(
                lr,
                cli.lr_div_factor,
                cli.lr_final_div_factor,
                wsd_phases(cli, total),
                per_update,
            ))
        }
    };

    match cli.lr_warmup_steps {
        Some(_)
            if matches!(
                cli.lr_schedule,
                LrScheduleArg::OneCycle | LrScheduleArg::Wsd
            ) =>
        {
            Err(
                "--lr-warmup-steps cannot be combined with --lr-schedule one-cycle or wsd \
                 (they carry their own warmup)"
                    .into(),
            )
        }
        Some(w) => Ok(base.with_warmup(w)),
        None => Ok(base),
    }
}

/// one-cycle と wsd が共有する warmup 割合・初期と最終の除数を検証する。
#[cfg(any(feature = "gpu", test))]
fn validate_cycle_factors(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    if !cli.lr_warmup_pct.is_finite() || !(0.0..=1.0).contains(&cli.lr_warmup_pct) {
        return Err(format!(
            "--lr-warmup-pct must be finite and in [0.0, 1.0] (got {})",
            cli.lr_warmup_pct
        )
        .into());
    }
    if !(cli.lr_div_factor.is_finite() && cli.lr_div_factor >= 1.0) {
        return Err(format!(
            "--lr-div-factor must be finite and >= 1 (got {}); the initial LR is \
             --lr / --lr-div-factor and must not exceed the peak --lr",
            cli.lr_div_factor
        )
        .into());
    }
    if !(cli.lr_final_div_factor.is_finite() && cli.lr_final_div_factor > 0.0) {
        return Err(format!(
            "--lr-final-div-factor must be finite and > 0 (got {})",
            cli.lr_final_div_factor
        )
        .into());
    }
    Ok(())
}

/// wsd の phase 境界。`--lr-warmup-pct` は f32 で受けるため、f64 へ直接広げると
/// 0.45 が 0.44999998... になり `floor(total * pct)` が 1 減る。10 進の最短表現を
/// 経由して、指定した小数そのものの f64 で境界を求める。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn wsd_phases(cli: &Cli, total: u64) -> nnue_train::schedule::WsdPhases {
    let warmup_pct = cli
        .lr_warmup_pct
        .to_string()
        .parse::<f64>()
        .unwrap_or(f64::from(cli.lr_warmup_pct));
    nnue_train::schedule::WsdPhases::new(total, warmup_pct, cli.lr_decay_pct)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn build_layerstack_lr_scheduler(
    cli: &Cli,
    resumed_horizon: Option<usize>,
    saved_steps: Option<u64>,
) -> Result<Option<LrSchedulerEnum>, Box<dyn std::error::Error>> {
    if is_forward_only(cli) {
        return Ok(None);
    }
    build_resumed_lr_scheduler(cli, resumed_horizon, saved_steps).map(Some)
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn build_resumed_lr_scheduler(
    cli: &Cli,
    resumed_horizon: Option<usize>,
    saved_steps: Option<u64>,
) -> Result<LrSchedulerEnum, Box<dyn std::error::Error>> {
    if let Some(saved) = saved_steps {
        // wsd accepts a different total so that a stable-phase checkpoint can
        // start a shorter or longer decay; validate_wsd_branch checks the position.
        let total = match cli.lr_schedule {
            LrScheduleArg::Wsd => cli.lr_total_steps.unwrap_or(saved),
            LrScheduleArg::OneCycle if cli.lr_total_steps.is_none_or(|n| n == saved) => saved,
            _ => return Err("resumed optimizer-step one-cycle or wsd checkpoint requires --lr-schedule one-cycle with the same --lr-total-steps, or --lr-schedule wsd".into()),
        };
        build_lr_scheduler_with_steps(cli, None, Some(total))
    } else {
        if cli.resume.is_some() && !cli.transfer_radam_momentum && cli.lr_total_steps.is_some() {
            return Err(
                "--lr-total-steps does not match the resumed checkpoint's superbatch schedule"
                    .into(),
            );
        }
        build_lr_scheduler(cli, resumed_horizon)
    }
}

/// wsd を checkpoint から別の終点で再開する (一定区間の幹から減衰の枝を作る) とき、
/// 再開位置が保存された終点の schedule と新しい schedule の両方で一定区間にあることを
/// 確かめる。warmup / decay の割合は今の CLI の値を両方に使う。終点が保存値と同じ
/// 再開、wsd 以外、resume しない run では何もしない。
///
/// `next_superbatch` は再開後に最初に学習する superbatch、`completed_steps` は
/// checkpoint までの optimizer update 数。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_wsd_branch(
    cli: &Cli,
    scheduler: &LrSchedulerEnum,
    resumed_horizon: Option<usize>,
    saved_steps: Option<u64>,
    next_superbatch: usize,
    completed_steps: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let LrSchedulerEnum::Wsd(wsd) = scheduler else {
        return Ok(());
    };
    if cli.resume.is_none() || cli.transfer_radam_momentum {
        return Ok(());
    }
    let (saved, position, unit) = if wsd.per_update {
        (saved_steps, completed_steps, "optimizer update")
    } else {
        (
            resumed_horizon.map(|h| h as u64),
            next_superbatch.saturating_sub(1) as u64,
            "superbatch index",
        )
    };
    let Some(saved) = saved.filter(|&saved| saved != wsd.phases.total) else {
        return Ok(());
    };
    let trunk = wsd_phases(cli, saved);
    if trunk.is_stable(position) && wsd.phases.is_stable(position) {
        println!(
            "[train] wsd branch: resuming at {unit} {position} in the stable phase; \
             horizon {saved} -> {}",
            wsd.phases.total
        );
        return Ok(());
    }
    Err(format!(
        "wsd horizon {} differs from the checkpoint's {saved}, but the resume position \
         ({unit} {position}) is outside the stable phase of the checkpoint's schedule \
         [{}, {}] or of the new schedule [{}, {}]; resume from a stable-phase checkpoint \
         or keep the saved horizon",
        wsd.phases.total,
        trunk.warmup,
        trunk.decay_start,
        wsd.phases.warmup,
        wsd.phases.decay_start
    )
    .into())
}

/// LR schedule の horizon (decay の `final_superbatch` / one-cycle の
/// `total_superbatch`) を解決する。優先順位:
///
/// 1. `explicit` — resume か否かに関わらず明示された CLI horizon flag
///    (decay の `--lr-final-superbatch`)。superbatch 単位の one-cycle では `None`。
/// 2. `resumed` — v5+ checkpoint から復元した保存済 horizon。curve を
///    `--superbatches` から独立に再現させる。
/// 3. `default` — `--superbatches` 由来の fallback (新規 run / 保存 horizon 無し)。
///
/// resume 時に保存 horizon が default を上書きする / 明示 flag が保存 horizon を
/// 上書きする場合は operator 向けに 1 行 note を出す。
#[cfg(any(feature = "gpu", test))]
fn resolve_lr_horizon(explicit: Option<usize>, resumed: Option<usize>, default: usize) -> usize {
    match (explicit, resumed) {
        (Some(e), Some(saved)) => {
            println!(
                "[train] note: explicit --lr-final-superbatch {e} overrides the resumed \
                 checkpoint LR horizon {saved}"
            );
            e
        }
        (Some(e), None) => e,
        (None, Some(saved)) => {
            println!(
                "[train] using saved LR horizon {saved} from checkpoint \
                 (schedule curve stays independent of --superbatches)"
            );
            saved
        }
        (None, None) => default,
    }
}

/// linear / cosine / exponential 減衰の終端パラメータを検証する。`require_positive`
/// は exponential 用 (幾何補間 `(final/initial)^lambda` のため `final_lr > 0` を要求)。
#[cfg(any(feature = "gpu", test))]
fn validate_decay(
    final_lr: f32,
    final_superbatch: usize,
    require_positive: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !final_lr.is_finite() || final_lr < 0.0 {
        return Err(format!("--lr-final must be finite and >= 0 (got {final_lr})").into());
    }
    if require_positive && final_lr <= 0.0 {
        return Err(
            "--lr-schedule exponential requires --lr-final > 0 (geometric interpolation)".into(),
        );
    }
    if final_superbatch == 0 {
        return Err("--lr-final-superbatch must be >= 1".into());
    }
    Ok(())
}

/// 非有限な f32 (NaN / inf) を `0.0` に丸める。experiment.json の数値フィールド
/// に使う。JSON は非有限値を表現できず、混入すると serialise が丸ごと失敗して
/// 構造化ログが 1 件も書けなくなる。`--scale` は `--win-rate-model` 指定時に
/// CLI 側の finite 検証を経ないため防御する。
#[cfg(feature = "gpu")]
pub(crate) fn finite_or_zero(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

/// per-group optimizer override flag の `(CLI 名, 指定値)` 一覧。layerstack 経路の
/// 値 validation と simple 経路の reject が同じ表を参照する (flag 追加時の漏れ防止)。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn per_group_optim_flags(cli: &Cli) -> [(&'static str, Option<f32>); 7] {
    [
        ("--l1-shared-weight-decay", cli.l1_shared_weight_decay),
        ("--ft-weight-decay", cli.ft_weight_decay),
        ("--dense-weight-decay", cli.dense_weight_decay),
        ("--bias-weight-decay", cli.bias_weight_decay),
        ("--ft-lr-mult", cli.ft_lr_mult),
        ("--dense-lr-mult", cli.dense_lr_mult),
        ("--bias-lr-mult", cli.bias_lr_mult),
    ]
}

/// per-group optimizer override flag が一つでも指定されているか。`true` のとき
/// log と experiment.json に有効 per-group 値を記録する (全 `None` の既定 run では
/// 記録を省き、大域 `weight_decay` フィールドのみで足りる)。
#[cfg(feature = "gpu")]
pub(crate) fn per_group_optim_overridden(cli: &Cli) -> bool {
    per_group_optim_flags(cli).iter().any(|(_, v)| v.is_some())
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn ft_row_lr_flags(cli: &Cli) -> [(&'static str, Option<f32>); 6] {
    [
        ("--ft-piece-lr-mult", cli.ft_piece_lr_mult),
        ("--threat-lr-mult", cli.threat_lr_mult),
        (
            "--threat-pair-virtual-lr-mult",
            cli.threat_pair_virtual_lr_mult,
        ),
        (
            "--threat-square-virtual-lr-mult",
            cli.threat_square_virtual_lr_mult,
        ),
        (
            "--king-relative-virtual-lr-mult",
            cli.king_relative_virtual_lr_mult,
        ),
        (
            "--king-region-virtual-lr-mult",
            cli.king_region_virtual_lr_mult,
        ),
    ]
}

/// The Threat square factors are wired only into the compact-width Threat kernels with a
/// separate fold step; the other FT paths fold a single virtual row per real row.
#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_threat_square_trainer(
    feature_set: FeatureSetSpec,
    ft_out: usize,
    psqt: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(feature = "native") {
        return Err("--threat-square-factorize requires the native CUDA backend".into());
    }
    if !feature_set.ft_factorize() || feature_set.threat_profile().is_none() {
        return Err(
            "--threat-square-factorize requires the FT factorizer and --threat-profile".into(),
        );
    }
    if feature_set.effect_bucket_config().is_some() {
        return Err("--threat-square-factorize cannot be combined with effect buckets".into());
    }
    let width = feature_set.threat_width(ft_out);
    if !feature_set.packed_threat(ft_out) || !width.is_multiple_of(8) || !ft_out.is_multiple_of(4) {
        return Err(
            "--threat-square-factorize requires packed Threat rows, a Threat width \
                    (--threat-width, or --ft-out without it) that is a multiple of 8, \
                    and an --ft-out divisible by 4"
                .into(),
        );
    }
    if psqt {
        return Err("--threat-square-factorize cannot be combined with --psqt".into());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
fn king_factor_flag(relative: bool) -> &'static str {
    if relative {
        "--king-relative-factorize"
    } else {
        "--king-region-factorize"
    }
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn validate_king_region_trainer(
    spec: FeatureSetSpec,
    ft_out: usize,
    psqt: bool,
    relative: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(feature = "native")
        || spec.feature_set() != shogi_features::FeatureSet::HalfKaHmMerged
        || !spec.ft_factorize()
        || spec.effect_bucket_config().is_some()
        || !spec.packed_threat(ft_out)
        || !ft_out.is_multiple_of(4)
        || psqt
    {
        return Err(format!("{} requires native LayerStack, HalfKA_hm-merged, FT factorization, compact Threat rows, FT width divisible by 4, and PSQT disabled", king_factor_flag(relative)).into());
    }
    Ok(())
}

/// Adds the Threat square factors to the LayerStack feature set when requested.
#[cfg(any(feature = "gpu", test))]
fn apply_threat_square_factorize(
    cli: &Cli,
    layerstack: &LayerstackArgs,
    feature_set: FeatureSetSpec,
) -> Result<FeatureSetSpec, Box<dyn std::error::Error>> {
    if !cli.threat_square_factorize {
        return Ok(feature_set);
    }
    if cli.init_from.is_some() || !feature_set.ft_factorize() {
        return Err(
            "--threat-square-factorize requires the FT factorizer, which --init-from and \
             --no-ft-factorize turn off"
                .into(),
        );
    }
    if feature_set.threat_profile().is_none() {
        return Err("--threat-square-factorize requires --threat-profile".into());
    }
    if !cli.precision_steps.is_empty() {
        return Err("--threat-square-factorize cannot be combined with --precision-steps".into());
    }
    let feature_set = feature_set.with_threat_square_factorize();
    validate_threat_square_trainer(feature_set, layerstack.ft_out, layerstack.psqt)?;
    Ok(feature_set)
}

#[cfg(any(feature = "gpu", test))]
fn validate_nonnegative_optim_flags(
    flags: impl IntoIterator<Item = (&'static str, Option<f32>)>,
) -> Result<(), Box<dyn std::error::Error>> {
    for (name, value) in flags {
        if let Some(value) = value
            && (!value.is_finite() || value < 0.0)
        {
            return Err(format!("{name} must be finite and >= 0 (got {value})").into());
        }
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
fn validate_ft_row_lr_mults(
    cli: &Cli,
    layerstack: &LayerstackArgs,
    feature_set: FeatureSetSpec,
) -> Result<(), Box<dyn std::error::Error>> {
    validate_nonnegative_optim_flags(ft_row_lr_flags(cli))?;
    if cli.threat_lr_mult.is_some() && feature_set.threat_dims() == 0 {
        return Err("--threat-lr-mult requires Threat features (--threat-profile)".into());
    }
    if cli.threat_pair_virtual_lr_mult.is_some() && feature_set.threat_factorize_pair_count() == 0 {
        return Err(
            "--threat-pair-virtual-lr-mult requires Threat features and the FT factorizer".into(),
        );
    }
    if cli.threat_square_virtual_lr_mult.is_some() && !feature_set.threat_square_factorize() {
        return Err("--threat-square-virtual-lr-mult requires --threat-square-factorize".into());
    }
    let groups = resolve_layerstack_optim_groups(cli);
    if groups.uniform_ft_lr_mult(feature_set).is_some() {
        return Ok(());
    }
    if !cfg!(feature = "native") {
        return Err("different FT row learning rates require the native CUDA backend".into());
    }
    if layerstack.psqt {
        return Err("different FT row learning rates cannot be combined with --psqt".into());
    }
    if !cli.precision_steps.is_empty() {
        return Err(
            "different FT row learning rates cannot be combined with --precision-steps".into(),
        );
    }
    let width = feature_set.threat_width(layerstack.ft_out);
    if width != layerstack.ft_out && !width.is_multiple_of(8) {
        return Err("different FT row learning rates require --threat-width to be a multiple of 8 for compact Threat rows".into());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
fn resolve_layerstack_optim_groups(cli: &Cli) -> OptimGroupConfig {
    OptimGroupConfig::resolve(
        cli.weight_decay,
        cli.ft_weight_decay,
        cli.dense_weight_decay,
        cli.bias_weight_decay,
        cli.ft_lr_mult,
        cli.dense_lr_mult,
        cli.bias_lr_mult,
    )
    .with_l1_lr_mult(cli.l1_lr_mult)
    .with_l1_shared_weight_decay(cli.l1_shared_weight_decay)
    .with_ft_row_lr_mults(cli.ft_piece_lr_mult, cli.threat_lr_mult)
    .with_king_virtual_lr_mult(
        cli.king_relative_virtual_lr_mult
            .or(cli.king_region_virtual_lr_mult),
    )
    .with_threat_virtual_lr_mults(
        cli.threat_pair_virtual_lr_mult,
        cli.threat_square_virtual_lr_mult,
    )
}

/// simple サブコマンドが解釈しない global フラグを明示エラーで弾く (silent no-op 回避)。
///
/// simple driver ([`run_simple_training`]) と `SimpleGpuTrainer` は、global フラグの
/// 大半 (data / feature-set / LR・WDL schedule / loss・WRM パラメータ / precision
/// (`--ft-fp16` / `--fp16-opt-state` / `--all-optim`) / init (`--init-ft` / `--init-l1..3`) /
/// checkpoint / monitor / `--ft-factorize` / `--norm-loss`) を消費する。layerstack 専用で
/// simple が解釈しないのは本関数が弾く 2 群だけ:
///   - `--eval-only` / `--threat-ablate` / `--threat-norm-dump`: layerstack の eval / threat
///     経路専用。
///   - per-group optimizer override (`--ft/dense/bias-weight-decay` / `--ft/dense/bias-lr-mult`):
///     simple の weight decay は全層で同じ係数を使う。
///
/// 他の layerstack 専用 flag の enforce は別所が担う: `--optimizer` は
/// [`validate_shared_cli`] が未知の optimizer 名を reject、`--init-l1-shared` は
/// [`build_simple_init_spec`] が reject (simple に L1 shared term は無い)。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn reject_simple_unsupported_flags(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    if cli.output_format == OutputFormatArg::Yaneuraou {
        return Err(
            "--output-format yaneuraou is supported only with the layerstack subcommand".into(),
        );
    }
    if cli.eval_only || cli.threat_ablate.is_some() || cli.threat_norm_dump {
        return Err(
            "--eval-only / --threat-ablate / --threat-norm-dump are only supported with the \
             layerstack subcommand"
                .into(),
        );
    }
    if cli.rescore_input.is_some()
        || cli.rescore_output.is_some()
        || cli.rescore_score_scale.is_some()
    {
        return Err(
            "--rescore-input / --rescore-output / --rescore-score-scale are only supported \
             with the layerstack subcommand"
                .into(),
        );
    }
    if cli.king_region_factorize || cli.king_relative_factorize {
        return Err(format!(
            "{} is only supported with the layerstack subcommand",
            king_factor_flag(cli.king_relative_factorize)
        )
        .into());
    }
    if cli.threat_square_factorize {
        return Err(
            "--threat-square-factorize is only supported with the layerstack subcommand".into(),
        );
    }
    if let Some((name, _)) = per_group_optim_flags(cli)
        .into_iter()
        .chain(ft_row_lr_flags(cli))
        .find(|(_, v)| v.is_some())
    {
        return Err(format!(
            "{name} is only supported with the layerstack subcommand, not the simple trainer \
             (simple supports --l1-lr-mult and global --weight-decay)"
        )
        .into());
    }
    Ok(())
}

/// simple トレーナは `--win-rate-model` (WRM) を必須とし、学習出力と量子化 export の
/// score scale が一致することを検証する。非 WRM の loss_wdl は
/// net_output ≈ cp (±数千) に収束するが、simple の quantised export は dense weight を
/// int8 clamp (±127/QB ≈ ±1.98) で書くため、出力層がその大きな出力スケールを構成
/// できず clamp 端へ飽和し、量子化ネットの評価値が破綻する。WRM 経路は
/// net_output = logit(WRM(cp)) = O(1) で dense clamp と整合するため安全。この不整合は
/// 学習中の符号ベース test accuracy には現れないので CLI で早期に弾く。
///
/// WRM の学習出力は `--wrm-nnue2score` 単位だが、simple の `fv_scale` は CLI override、
/// 読み込んだ net / checkpoint、`--scale` からの導出の順で決まる。override 未指定時は
/// 読み込み元の有無にかかわらず両 scale の一致を必須とする。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn require_simple_win_rate_model(cli: &Cli) -> Result<(), Box<dyn std::error::Error>> {
    if !cli.win_rate_model {
        return Err(
            "the simple trainer requires --win-rate-model: the plain sigmoid loss \
             path converges to net_output ≈ cp, which the int8 dense weight clamp (±127/QB) \
             cannot represent, so the exported output layer saturates and the evaluation breaks \
             (the sign-based test accuracy will not surface this). To recover a plain sigmoid, \
             degenerate the WRM to identity with --scale <scale> --wrm-in-offset 0 \
             --wrm-target-offset 0 --wrm-in-scaling <scale> --wrm-target-scaling <scale> \
             --wrm-nnue2score <scale> (pass the same explicit <scale> to all four scale options; \
             when --fv-scale is omitted, --scale must equal --wrm-nnue2score even with \
             --init-from or --resume. Fresh training and resumes from v8 or earlier derive \
             fv_scale from --scale, while --init-from and v9+ resume checkpoints retain their \
             loaded values. Setting --fv-scale explicitly waives the equality requirement)."
                .into(),
        );
    }
    if !(cli.scale.is_finite() && cli.scale > 0.0) {
        return Err(format!("--scale must be finite and > 0 (got {})", cli.scale).into());
    }
    let fv_scale_is_overridden =
        matches!(&cli.arch, ArchCommand::Simple(args) if args.fv_scale.is_some());
    if !fv_scale_is_overridden && cli.scale != cli.wrm_nnue2score {
        return Err(format!(
            "the simple trainer requires matching training and export score scales when \
             --fv-scale is omitted: --scale ({}) must equal --wrm-nnue2score ({}); set \
             --fv-scale explicitly to waive this equality requirement",
            cli.scale, cli.wrm_nnue2score
        )
        .into());
    }
    Ok(())
}

#[cfg(any(feature = "gpu", test))]
pub(crate) fn simple_fv_scale_warning(
    cli: &Cli,
    fv_scale_is_derived: bool,
) -> Option<&'static str> {
    let wdl_is_always_zero = (cli.eval_only || !cli.wdl_jitter().enabled())
        && cli.wdl == 0.0
        && cli.wdl_cycle_delta.unwrap_or(0.0) == 0.0
        && cli.start_wdl.unwrap_or(0.0) == 0.0
        && cli.end_wdl.unwrap_or(0.0) == 0.0;
    let derived_scale_is_exact = cli.wrm_in_scaling == cli.wrm_target_scaling
        && cli.wrm_in_offset.abs() == cli.wrm_target_offset.abs()
        && wdl_is_always_zero;

    (fv_scale_is_derived && !derived_scale_is_exact).then_some(
        "derived fv_scale is only a label-scale approximation unless WRM input/target scaling \
         matches, offset magnitudes match, and WDL lambda stays zero; set --fv-scale explicitly \
         to use a measured evaluation scale",
    )
}

/// `--win-rate-model` 指定時の WRM loss パラメータを検証して [`LossKind::Wrm`] を作る。
/// CLI フラグの finite / 正値チェックは利用者向けのエラーメッセージのため、
/// layerstack / simple 両 entry で共有するこの helper で前段に行う。
#[cfg(feature = "gpu")]
pub(crate) fn build_wrm_loss(cli: &Cli) -> Result<LossKind, Box<dyn std::error::Error>> {
    if !(cli.wrm_in_scaling.is_finite() && cli.wrm_in_scaling > 0.0) {
        return Err(format!(
            "--wrm-in-scaling must be finite and > 0 (got {})",
            cli.wrm_in_scaling
        )
        .into());
    }
    if !cli.wrm_in_offset.is_finite() {
        return Err(format!("--wrm-in-offset must be finite (got {})", cli.wrm_in_offset).into());
    }
    if !(cli.wrm_nnue2score.is_finite() && cli.wrm_nnue2score > 0.0) {
        return Err(format!(
            "--wrm-nnue2score must be finite and > 0 (got {})",
            cli.wrm_nnue2score
        )
        .into());
    }
    if !cli.wrm_target_offset.is_finite() {
        return Err(format!(
            "--wrm-target-offset must be finite (got {})",
            cli.wrm_target_offset
        )
        .into());
    }
    if !(cli.wrm_target_scaling.is_finite() && cli.wrm_target_scaling > 0.0) {
        return Err(format!(
            "--wrm-target-scaling must be finite and > 0 (got {})",
            cli.wrm_target_scaling
        )
        .into());
    }
    // pow_exp は誤差 |err| の冪。grad は |err|^(pow_exp-1) を含むので pow_exp >= 1 が要る。
    if !(cli.loss_pow_exp.is_finite() && cli.loss_pow_exp >= 1.0) {
        return Err(format!(
            "--loss-pow-exp must be finite and >= 1 (got {})",
            cli.loss_pow_exp
        )
        .into());
    }
    // qp_asymmetry は過大評価の追加ペナルティで >= 0。<= -1 では asym <= 0 となり当該
    // 局面の loss が負・勾配が反転するため reject する。
    if !(cli.loss_qp_asymmetry.is_finite() && cli.loss_qp_asymmetry >= 0.0) {
        return Err(format!(
            "--loss-qp-asymmetry must be finite and >= 0 (got {})",
            cli.loss_qp_asymmetry
        )
        .into());
    }
    // weight boost は w1/w2 >= 0 (重み増幅用途)。w2 < 0 は weight base 0 で `0^負 = inf`
    // を生み、w1 < 0 は de-emphasis で boost の意図に反する。w1,w2 >= 0 で weight >= 1、
    // Σw >= n > 0 が保証される。
    if !(cli.loss_weight_boost_w1.is_finite() && cli.loss_weight_boost_w1 >= 0.0) {
        return Err(format!(
            "--loss-weight-boost-w1 must be finite and >= 0 (got {})",
            cli.loss_weight_boost_w1
        )
        .into());
    }
    if !(cli.loss_weight_boost_w2.is_finite() && cli.loss_weight_boost_w2 >= 0.0) {
        return Err(format!(
            "--loss-weight-boost-w2 must be finite and >= 0 (got {})",
            cli.loss_weight_boost_w2
        )
        .into());
    }
    Ok(LossKind::Wrm {
        nnue2score: cli.wrm_nnue2score,
        in_scaling: cli.wrm_in_scaling,
        in_offset: cli.wrm_in_offset,
        target_offset: cli.wrm_target_offset,
        target_scaling: cli.wrm_target_scaling,
        pow_exp: cli.loss_pow_exp,
        qp_asymmetry: cli.loss_qp_asymmetry,
        weight_boost_w1: cli.loss_weight_boost_w1,
        weight_boost_w2: cli.loss_weight_boost_w2,
    })
}

/// CLI フラグから WDL lambda scheduler を構築する。`--start-wdl` と `--end-wdl`
/// を両方指定すると `start → end` の線形 taper、いずれも未指定なら `--wdl` の
/// 一定 lambda になる。片方だけの指定は error。`--wdl` と `--start-wdl` /
/// `--end-wdl` の同時指定は clap の `conflicts_with` で parse 時に reject される。
/// base と schedule の値が finite かつ `[0.0, 1.0]` に収まることを要求する
/// (kernel に NaN / 範囲外を流さない)。cycle delta は負でもよい。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn build_wdl_scheduler(
    cli: &Cli,
) -> Result<WdlSchedulerEnum, Box<dyn std::error::Error>> {
    fn check(name: &str, value: f32) -> Result<f32, Box<dyn std::error::Error>> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(format!("{name} must be finite and in [0.0, 1.0] (got {value})").into());
        }
        Ok(value)
    }

    if let Some(value) = cli.validation_wdl {
        check("--validation-wdl", value)?;
    }

    if cli.wdl_cycle_delta.is_some() && (cli.start_wdl.is_some() || cli.end_wdl.is_some()) {
        return Err("--wdl-cycle-delta cannot be combined with --start-wdl or --end-wdl".into());
    }
    if cli.wdl_cycle_delta.is_some()
        && (!cli.wdl_cycle_warmup_pct.is_finite()
            || !(0.0..=1.0).contains(&cli.wdl_cycle_warmup_pct))
    {
        return Err(format!(
            "--wdl-cycle-warmup-pct must be finite and in [0.0, 1.0] (got {})",
            cli.wdl_cycle_warmup_pct
        )
        .into());
    }
    if cli.wdl_cycle_delta.is_some() && cli.wdl_schedule_superbatch == Some(0) {
        return Err("--wdl-schedule-superbatch must be >= 1".into());
    }
    if let Some(delta) = cli.wdl_cycle_delta {
        let base = check("--wdl", cli.wdl)?;
        if !delta.is_finite() {
            return Err(format!("--wdl-cycle-delta must be finite (got {delta})").into());
        }
        check("--wdl plus --wdl-cycle-delta", base + delta)?;
        return Ok(WdlSchedulerEnum::cycle(
            base,
            delta,
            cli.wdl_cycle_warmup_pct,
            Some(cli.wdl_schedule_superbatch.unwrap_or(cli.superbatches)),
        ));
    }

    match (cli.start_wdl, cli.end_wdl) {
        (Some(start), Some(end)) => Ok(WdlSchedulerEnum::linear(
            check("--start-wdl", start)?,
            check("--end-wdl", end)?,
        )),
        (Some(_), None) | (None, Some(_)) => {
            Err("--start-wdl and --end-wdl must be set together for a linear WDL taper".into())
        }
        (None, None) => Ok(WdlSchedulerEnum::constant(check("--wdl", cli.wdl)?)),
    }
}

/// `path` の basename を `String` で返す。file_name が取れなければ path 全体の
/// 表示文字列で代替する。
#[cfg(feature = "gpu")]
pub(crate) fn file_basename(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

/// 初期化方式を experiment.json 用に要約する。override が無い既定の run、および
/// `--init-from` / `--resume` で重みが上書きされる run では `None` を返す (初期化
/// 選択が実 weight に効かないので記録しても reader を混乱させるだけ)。override が
/// あれば差し替えた層名を記す。
#[cfg(feature = "gpu")]
pub(crate) fn init_summary_for_log(cli: &Cli) -> Option<String> {
    if cli.transfer_radam_momentum {
        return Some("RAdam checkpoint with momentum transfer".to_string());
    }
    if (cli.init_from.is_some() && !cli.init_ft_only) || cli.resume.is_some() {
        return None;
    }
    let overridden: Vec<&str> = [
        ("ft", !cli.init_ft_only && cli.init_ft.is_some()),
        ("ft_bias", !cli.init_ft_only && cli.init_ft_bias.is_some()),
        ("l1", cli.init_l1.is_some()),
        ("l1_shared_weight", cli.init_l1_shared.is_some()),
        ("l2", cli.init_l2.is_some()),
        ("l3", cli.init_l3.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, set)| set.then_some(name))
    .collect();
    if overridden.is_empty() {
        return None;
    }
    Some(format!("overrides: {}", overridden.join(",")))
}

#[cfg(feature = "gpu")]
fn initial_ft_qat(cli: &Cli) -> Option<nnue_format::layerstack_weights::FtQa> {
    (cli.ft_weight_qat
        && cli.ft_weight_qat_start_sb.unwrap_or(1) == 1
        && cli.init_from.is_none()
        && cli.resume.is_none()
        && !is_forward_only(cli))
    .then(|| cli.ft_qa())
}

/// LayerStack の weight 初期化 spec を CLI から組み立てる (既定値 + per-layer override)。
#[cfg(feature = "gpu")]
pub(crate) fn build_layerstack_init_spec(cli: &Cli) -> LayerStackInit {
    let mut spec =
        LayerStackInit::uniform_with_seed(cli.init_seed.filter(|_| cli.resume.is_none()));
    if let Some(ov) = cli.init_ft {
        spec.apply_weight_override(WeightLayer::Ft, ov);
    }
    if let Some(ov) = cli.init_ft_bias {
        spec.apply_ft_bias_override(ov, cli.init_seed.filter(|_| cli.resume.is_none()));
    }
    if let Some(ov) = cli.init_l1 {
        spec.apply_weight_override(WeightLayer::L1, ov);
    }
    if let Some(ov) = cli.init_l1_shared {
        spec.apply_weight_override(WeightLayer::L1Shared, ov);
    }
    if let Some(ov) = cli.init_l2 {
        spec.apply_weight_override(WeightLayer::L2, ov);
    }
    if let Some(ov) = cli.init_l3 {
        spec.apply_weight_override(WeightLayer::L3, ov);
    }
    spec
}

/// Simple の weight 初期化 spec を CLI から組み立てる。`--init-l1-shared` は L1 shared term を持たない
/// Simple では error。
#[cfg(feature = "gpu")]
pub(crate) fn build_simple_init_spec(cli: &Cli) -> Result<SimpleInit, Box<dyn std::error::Error>> {
    let mut spec = SimpleInit::uniform_with_seed(cli.init_seed.filter(|_| cli.resume.is_none()));
    if let Some(ov) = cli.init_ft {
        spec.apply_weight_override(WeightLayer::Ft, ov)?;
    }
    if let Some(ov) = cli.init_l1 {
        spec.apply_weight_override(WeightLayer::L1, ov)?;
    }
    if let Some(ov) = cli.init_l1_shared {
        spec.apply_weight_override(WeightLayer::L1Shared, ov)?;
    }
    if let Some(ov) = cli.init_l2 {
        spec.apply_weight_override(WeightLayer::L2, ov)?;
    }
    if let Some(ov) = cli.init_l3 {
        spec.apply_weight_override(WeightLayer::L3, ov)?;
    }
    Ok(spec)
}

/// `--resume` した run の lineage。親 run の id は resume 元 `*.ckpt` (format version 3+)
/// に埋め込まれたもので、version 1/2 の `*.ckpt` では省略される。続きか派生か
/// (`kind`) は [`resolve_lineage_kind`] で決める。
#[cfg(feature = "gpu")]
pub(crate) fn build_lineage(
    cli: &Cli,
    producer: Option<&crate::ckpt::ResumeProducer>,
    resumed_from_superbatch: usize,
    params: &Params,
    data_info: &DataInfo,
) -> Option<Lineage> {
    let ckpt = cli.resume.as_ref()?;
    let recipe = nnue_train::experiment::recipe_fingerprint(params, &data_info.name);
    Some(Lineage {
        parent_id: producer.and_then(|p| p.run_id.clone()),
        resumed_from_checkpoint: file_basename(ckpt),
        resumed_from_superbatch,
        kind: resolve_lineage_kind(
            if cli.transfer_radam_momentum {
                Some(LineageKind::Fork)
            } else {
                cli.lineage_kind.map(Into::into)
            },
            producer,
            &cli.net_id,
            recipe,
        ),
    })
}

/// resume した run が親の続きか派生か。指定があればそれを使い、無ければ親 checkpoint の
/// net id とレシピの指紋が今回の run と一致するかで決める。親 checkpoint がどちらかを
/// 記録していなければ (format version 10 以前) 判定せず `None`。
#[cfg(feature = "gpu")]
pub(crate) fn resolve_lineage_kind(
    requested: Option<LineageKind>,
    producer: Option<&crate::ckpt::ResumeProducer>,
    net_id: &str,
    recipe_fingerprint: u64,
) -> Option<LineageKind> {
    if requested.is_some() {
        return requested;
    }
    let producer = producer?;
    let same_net = producer.net_id.as_deref()? == net_id;
    let same_recipe = producer.recipe_fingerprint? == recipe_fingerprint;
    Some(if same_net && same_recipe {
        LineageKind::Resume
    } else {
        LineageKind::Fork
    })
}

#[cfg(feature = "gpu")]
struct ExperimentTrainerParams {
    qat_warmup_steps: Option<u64>,
    qat: String,
    architecture: String,
    feature_set: FeatureSetSpec,
    threat_width: Option<usize>,
    stack_shared_delta: Option<bool>,
    ft_pair_rows: Option<usize>,
    l0: usize,
    l1: usize,
    l2: usize,
    num_buckets: Option<usize>,
    bucket_mode: Option<String>,
    activation: Option<String>,
    progress_coeff: Option<String>,
    optim_groups: Option<OptimGroupConfig>,
    norm_loss_factor: Option<f32>,
    qa: i32,
    qb: i32,
    tf32: bool,
    ft_fp16: bool,
    ft_fp16_out: bool,
    fp16_opt_state: bool,
}

#[cfg(feature = "gpu")]
fn build_experiment_params(
    cli: &Cli,
    sampling: SamplingParams,
    start_superbatch: usize,
    teacher_shuffle_buffer_mib: usize,
    teacher_shuffle: bool,
    lr_schedule: &LrSchedulerEnum,
    trainer: ExperimentTrainerParams,
) -> std::io::Result<Params> {
    let is_wrm = cli.win_rate_model;
    let beta1 = OptimizerKind::parse(&cli.optimizer)
        .map(|kind| kind.resolve_beta1(cli.beta1))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("--optimizer '{}' is not a known optimizer", cli.optimizer),
            )
        })?;
    Ok(Params {
        qat: trainer.qat,
        trainer_build: Some(crate::build_identity::trainer_build()),
        trainer_backend: Some(crate::build_identity::runtime_backend().into()),
        architecture: trainer.architecture,
        feature_set: trainer.feature_set.canonical_name().to_string(),
        ft_in: trainer.feature_set.ft_in(),
        threat_width: trainer.threat_width,
        ft_factorize: trainer.feature_set.ft_factorize().then_some(true),
        stack_shared_delta: trainer.stack_shared_delta,
        ft_pair_rows: trainer.ft_pair_rows,
        l0: trainer.l0,
        l1: trainer.l1,
        l2: trainer.l2,
        num_buckets: trainer.num_buckets,
        optimizer: cli.optimizer.to_ascii_lowercase(),
        beta1,
        lookahead_init: match &cli.arch {
            ArchCommand::LayerStack(args) => args.lookahead_init.clone(),
            _ => None,
        },
        bucket_mode: trainer.bucket_mode,
        activation: trainer.activation,
        progress_coeff: trainer.progress_coeff,
        lr: finite_or_zero(cli.lr),
        lr_gamma: finite_or_zero(cli.lr_gamma),
        lr_step: cli.lr_step.max(1),
        qat_warmup_steps: trainer.qat_warmup_steps,
        lr_total_steps: lr_schedule.total_steps(),
        lr_schedule: lr_schedule.to_string(),
        batch_size: cli.batch_size,
        batches_per_superbatch: cli.batches_per_superbatch,
        superbatches: cli.superbatches,
        start_superbatch,
        wdl: finite_or_zero(cli.wdl),
        start_wdl: cli.start_wdl.map(finite_or_zero),
        end_wdl: cli.end_wdl.map(finite_or_zero),
        wdl_cycle_delta: cli.wdl_cycle_delta.map(finite_or_zero),
        wdl_cycle_warmup_pct: cli
            .wdl_cycle_delta
            .map(|_| finite_or_zero(cli.wdl_cycle_warmup_pct)),
        wdl_schedule_superbatch: cli.wdl_schedule_superbatch,
        validation_wdl: cli.validation_wdl.map(finite_or_zero),
        wdl_ignore_draws: cli.wdl_ignore_draws,
        wdl_jitter: cli.wdl_jitter(),
        scale: finite_or_zero(cli.scale),
        weight_decay: finite_or_zero(cli.weight_decay),
        ft_weight_decay: trainer.optim_groups.map(|groups| groups.ft.weight_decay),
        ft_weight_clamp_i8: cli.ft_weight_clamp_i8.then_some(true),
        ft_grad_keep: (cli.ft_grad_keep < 1.0).then_some(cli.ft_grad_keep),
        speed: match &cli.arch {
            ArchCommand::LayerStack(args) => args.speed.options(),
            _ => Default::default(),
        },
        ft_weight_qat: cli.ft_weight_qat.then_some(true),
        ft_i8_clamp: cli.ft_i8_clamp.then_some(true),
        ft_qa: cli
            .explicit_ft_qa()
            .filter(|&ft_qa| ft_qa != nnue_format::layerstack_weights::FtQa::Qa127)
            .map(|ft_qa| ft_qa as u16),
        ft_weight_qat_start_sb: cli.ft_weight_qat_start_sb,
        threat_weight_clamp_i8: cli.threat_weight_clamp_i8.then_some(true),
        ft_weight_clamp_i8_interval: cli.ft_weight_clamp_interval(),
        dense_weight_decay: trainer.optim_groups.map(|groups| groups.dense.weight_decay),
        bias_weight_decay: trainer.optim_groups.map(|groups| groups.bias.weight_decay),
        ft_lr_mult: trainer.optim_groups.map(|groups| groups.ft.lr_mult),
        dense_lr_mult: trainer.optim_groups.map(|groups| groups.dense.lr_mult),
        bias_lr_mult: trainer.optim_groups.map(|groups| groups.bias.lr_mult),
        l1_lr_mult: cli.l1_lr_mult,
        l1_shared_weight_decay: cli.l1_shared_weight_decay,
        adam_bias_correction: cli.adam_bias_correction.then_some(true),
        ft_piece_lr_mult: cli.ft_piece_lr_mult,
        threat_lr_mult: cli.threat_lr_mult,
        threat_defended: matches!(&cli.arch, ArchCommand::LayerStack(args) if args.threat_defended),
        king_region_factorize: cli.king_region_factorize.then_some(true),
        king_aux_weight: (cli.king_aux_weight > 0.0).then_some(cli.king_aux_weight),
        king_relative_factorize: cli.king_relative_factorize.then_some(true),
        king_relative_virtual_lr_mult: cli
            .king_relative_factorize
            .then_some(cli.king_relative_virtual_lr_mult.unwrap_or(1.0)),
        king_region_virtual_lr_mult: cli
            .king_region_factorize
            .then_some(cli.king_region_virtual_lr_mult.unwrap_or(1.0)),
        threat_square_factorize: cli.threat_square_factorize.then_some(true),
        threat_square_virtual_lr_mult: cli.threat_square_factorize.then(|| {
            cli.threat_square_virtual_lr_mult
                .unwrap_or(crate::optim_groups::DEFAULT_THREAT_SQUARE_VIRTUAL_LR_MULT)
        }),
        threat_pair_virtual_lr_mult: cli.threat_pair_virtual_lr_mult,
        norm_loss_factor: trainer.norm_loss_factor,
        qa: trainer.qa,
        qb: trainer.qb,
        loss_kind: if is_wrm { "wrm" } else { "sigmoid" }.to_string(),
        wrm_in_scaling: is_wrm.then(|| finite_or_zero(cli.wrm_in_scaling)),
        wrm_in_offset: is_wrm.then(|| finite_or_zero(cli.wrm_in_offset)),
        wrm_nnue2score: is_wrm.then(|| finite_or_zero(cli.wrm_nnue2score)),
        wrm_target_offset: is_wrm.then(|| finite_or_zero(cli.wrm_target_offset)),
        wrm_target_scaling: is_wrm.then(|| finite_or_zero(cli.wrm_target_scaling)),
        wrm_pow_exp: is_wrm.then(|| finite_or_zero(cli.loss_pow_exp)),
        wrm_qp_asymmetry: is_wrm.then(|| finite_or_zero(cli.loss_qp_asymmetry)),
        wrm_weight_boost_w1: is_wrm.then(|| finite_or_zero(cli.loss_weight_boost_w1)),
        wrm_weight_boost_w2: is_wrm.then(|| finite_or_zero(cli.loss_weight_boost_w2)),
        score_drop_abs: cli.score_drop_abs,
        sampling,
        score_clamp_abs: cli.score_clamp_abs.map(i32::from),
        mix_data: cli
            .mix_sources()
            .iter()
            .map(|source| nnue_train::experiment::MixDataParam {
                name: file_basename(&source.path),
                rate: source.rate,
                score_drop_abs: source.score_drop_abs,
                score_clamp_abs: source.score_clamp_abs,
                keep_rate: source.keep_rate,
                dual_label_psv: source
                    .dual_label_psv
                    .map(|mode| mode.canonical_name().to_string()),
                score_override: source.score_override.as_deref().map(file_basename),
            })
            .collect(),
        mix_seed: (!cli.mix_data.is_empty()).then_some(cli.mix_seed),
        score_override: cli.score_override.as_deref().map(file_basename),
        score_override_mask: cli.score_override_mask.as_deref().map(file_basename),
        skip_mask: cli
            .skip_mask
            .as_deref()
            .map(nnue_train::loader_state::skip_mask_identity)
            .transpose()?,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        teacher_shuffle_seed: cli.teacher_shuffle_seed,
        dual_label_psv: dual_label_param(cli),
        init_from: cli.init_from.as_deref().map(file_basename),
        init_seed: cli.init_seed,
        freeze_ft: cli.freeze_ft,
        init_ft_only: cli.init_ft_only,
        init_preset: init_summary_for_log(cli),
        // test_data / test_positions / test_tail_positions は対応する CLI フラグ
        // 指定時のみ Some を記録する (未指定 run の experiment.json では省略)。
        // test_positions の省略は held-out source の全局面を使う意味になる。
        // test_data と test_tail_positions は clap conflicts_with で同時指定不能。
        test_data: cli.test_data.as_deref().map(file_basename),
        test_positions: cli
            .test_positions
            .filter(|_| cli.test_data.is_some() || cli.test_tail_positions.is_some()),
        test_tail_positions: cli.test_tail_positions,
        tf32: trainer.tf32,
        ft_fp16: trainer.ft_fp16,
        ft_fp16_out: trainer.ft_fp16_out,
        fp16_opt_state: trainer.fp16_opt_state,
        threads: cli.threads,
    })
}

/// 学習 run の experiment.json ロガーを CLI 設定から組み立てる。書き込み先は
/// `{--output}/experiments/{id}.json`、`id` は `{net_id}-{UTC 開始時刻}`。
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu")]
pub(crate) fn build_experiment_logger(
    cli: &Cli,
    sampling: SamplingParams,
    layerstack: &LayerstackArgs,
    ft_pair_rows: usize,
    head: nnue_format::LayerStackHead,
    qat: crate::qat::QatMode,
    qat_warmup_steps: Option<u64>,
    bucket_mode: BucketMode,
    feature_set: FeatureSetSpec,
    start_superbatch: usize,
    resumed_superbatch: Option<usize>,
    resume_producer: Option<crate::ckpt::ResumeProducer>,
    data: &[PathBuf],
    teacher_shuffle_buffer_mib: usize,
    teacher_shuffle: bool,
    lr_schedule: &LrSchedulerEnum,
    fv_scale: Option<i32>,
) -> std::io::Result<ExperimentLogger> {
    let start_secs = nnue_train::experiment::now_epoch_secs();
    // id 末尾に process id を付ける。同一 net_id / output で複数プロセスが同一
    // 秒に開始しても (sweep / retry script 等)、pid が異なるため experiment.json
    // の書き込み先 path が衝突せず、incremental write の上書き喪失が起きない。
    let id = format!(
        "{}-{}-{}",
        cli.net_id,
        nnue_train::experiment::format_utc_compact(start_secs),
        std::process::id()
    );
    let name = cli.experiment_name.clone().unwrap_or_else(|| {
        if cli.transfer_radam_momentum {
            format!("{} (RAdam to SGD)", cli.net_id)
        } else if cli.resume.is_some() {
            format!("{} (resume @sb{start_superbatch})", cli.net_id)
        } else {
            cli.net_id.clone()
        }
    });

    // per-group override 指定時のみ experiment.json に有効 per-group 値を記録する。
    // resolve は CLI のみに依存する純関数 (`run_training` の trainer 構築と同じ入力)。
    let per_group_recorded = per_group_optim_overridden(cli);
    let optim_groups = resolve_layerstack_optim_groups(cli);
    let params = build_experiment_params(
        cli,
        sampling,
        start_superbatch,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        lr_schedule,
        ExperimentTrainerParams {
            qat: qat.name().into(),
            qat_warmup_steps,
            architecture: layerstack_architecture(
                layerstack.ft_out,
                layerstack.l1,
                layerstack.l2,
                layerstack.num_buckets(),
                head,
            ),
            feature_set,
            threat_width: (feature_set.threat_width(layerstack.ft_out) != layerstack.ft_out)
                .then_some(feature_set.threat_width(layerstack.ft_out)),
            stack_shared_delta: layerstack.stack_shared_delta.then_some(true),
            ft_pair_rows: Some(ft_pair_rows),
            l0: layerstack.ft_out,
            l1: layerstack.l1,
            l2: layerstack.l2,
            num_buckets: Some(layerstack.num_buckets()),
            // CLI の生文字列 (非推奨 alias があり得る) ではなく、パース済み mode の
            // canonical 名を記録する。experiment.json の bucket_mode は常に canonical。
            bucket_mode: Some(bucket_mode.identity()),
            activation: None,
            progress_coeff: layerstack.progress_coeff.as_deref().map(file_basename),
            optim_groups: per_group_recorded.then_some(optim_groups),
            norm_loss_factor: cli
                .norm_loss
                .then_some(cli.norm_loss_factor)
                .map(finite_or_zero),
            qa: nnue_format::layerstack_weights::QA,
            qb: nnue_format::layerstack_weights::QB,
            tf32: layerstack.tf32 || cli.all_optim,
            ft_fp16: cli.ft_fp16 || cli.all_optim,
            ft_fp16_out: layerstack.ft_fp16_out || cli.all_optim,
            fp16_opt_state: cli.fp16_opt_state || cli.all_optim,
        },
    )?;

    let data_info = build_data_info(cli, data);
    let lineage = build_lineage(
        cli,
        resume_producer.as_ref(),
        resumed_superbatch.unwrap_or(start_superbatch.saturating_sub(1)),
        &params,
        &data_info,
    );

    let command_args = std::env::args().collect::<Vec<_>>();
    let command_path_args = crate::cli::path_arg_indices(&command_args);
    let json_path = cli.output.join("experiments").join(format!("{id}.json"));
    let doc = ExperimentDoc::new(
        id,
        name,
        start_secs,
        crate::build_identity::experiment_commit(),
        command_args,
        command_path_args,
        lineage,
        params,
        data_info,
        fv_scale,
    );
    Ok(ExperimentLogger::new(json_path, doc))
}

/// `--data` の raw record 数から `--test-tail-positions` 分を差し引いて
/// training-only な局面数を返す。両 builder (LayerStack / Simple) が同じ
/// 算出ロジックを使うための単一エントリポイント。`data` の metadata 読み
/// 出しに失敗したときは `0`、`--test-tail-positions` が raw 件数以上の場合は
/// raw record 数をそのまま返す (`trainer::run` 側で `validate` 経由 reject
/// される前提の defensive fallback)。形式を決められない入力は PSV として数える
/// (その入力は `trainer::run` が error にする)。
#[cfg(feature = "gpu")]
pub(crate) fn build_data_info(cli: &Cli, data: &[PathBuf]) -> DataInfo {
    let record_bytes = nnue_train::dataloader::teacher_format(data)
        .map_or(PSV_RECORD_BYTES, |format| format.record_bytes());
    let total_records = nnue_train::dataloader::teacher_data_bytes(data)
        .map(|bytes| bytes / record_bytes)
        .unwrap_or(0);
    let train_records = match cli.test_tail_positions {
        Some(n) if n < total_records => total_records - n,
        _ => total_records,
    };
    DataInfo {
        name: data
            .iter()
            .map(|path| file_basename(path))
            .collect::<Vec<_>>()
            .join(" + "),
        positions: train_records,
        total_positions: 0,
        dataset_passes: 0.0,
    }
}

/// Simple アーキ用の experiment.json ロガーを CLI 設定から組み立てる。
/// 量子化 multiplier (`qa` / `qb`) は活性化と `simple_weights` の固定値から決める。
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "gpu")]
pub(crate) fn build_experiment_logger_simple(
    cli: &Cli,
    sampling: SamplingParams,
    id: SimpleId,
    start_superbatch: usize,
    resumed_superbatch: Option<usize>,
    resume_producer: Option<crate::ckpt::ResumeProducer>,
    data: &[PathBuf],
    teacher_shuffle_buffer_mib: usize,
    teacher_shuffle: bool,
    ft_fp16: bool,
    ft_fp16_out: bool,
    fp16_opt_state: bool,
    tf32: bool,
    lr_schedule: &LrSchedulerEnum,
    // export される `.bin` の実効値。入力 weight と CLI override の解決後に trainer
    // が保持する値を渡す。
    fv_scale: i32,
) -> std::io::Result<ExperimentLogger> {
    let start_secs = nnue_train::experiment::now_epoch_secs();
    let net_id_compact = format!(
        "{}-{}-{}",
        cli.net_id,
        nnue_train::experiment::format_utc_compact(start_secs),
        std::process::id()
    );
    let name = cli.experiment_name.clone().unwrap_or_else(|| {
        if cli.transfer_radam_momentum {
            format!("{} (RAdam to SGD)", cli.net_id)
        } else if cli.resume.is_some() {
            format!("{} (resume @sb{start_superbatch})", cli.net_id)
        } else {
            cli.net_id.clone()
        }
    });

    let architecture = format!(
        "simple-{}-{}x2-{}-{}-{}",
        id.feature_set.canonical_name(),
        id.ft_out,
        id.l1_out,
        id.l2_out,
        id.activation.canonical_name(),
    );

    let params = build_experiment_params(
        cli,
        sampling,
        start_superbatch,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        lr_schedule,
        ExperimentTrainerParams {
            qat: "off".into(),
            qat_warmup_steps: None,
            architecture,
            feature_set: id.feature_set,
            threat_width: None,
            stack_shared_delta: None,
            ft_pair_rows: None,
            l0: id.ft_out,
            l1: id.l1_out,
            l2: id.l2_out,
            num_buckets: None,
            bucket_mode: None,
            activation: Some(id.activation.canonical_name().to_string()),
            progress_coeff: None,
            optim_groups: None,
            norm_loss_factor: cli.norm_loss.then_some(cli.norm_loss_factor),
            qa: id.activation.qa(),
            qb: nnue_format::simple_weights::QB,
            tf32,
            ft_fp16,
            ft_fp16_out,
            fp16_opt_state,
        },
    )?;

    let data_info = build_data_info(cli, data);
    let lineage = build_lineage(
        cli,
        resume_producer.as_ref(),
        resumed_superbatch.unwrap_or(start_superbatch.saturating_sub(1)),
        &params,
        &data_info,
    );

    let command_args = std::env::args().collect::<Vec<_>>();
    let command_path_args = crate::cli::path_arg_indices(&command_args);
    let json_path = cli
        .output
        .join("experiments")
        .join(format!("{net_id_compact}.json"));
    let doc = ExperimentDoc::new(
        net_id_compact,
        name,
        start_secs,
        crate::build_identity::experiment_commit(),
        command_args,
        command_path_args,
        lineage,
        params,
        data_info,
        Some(fv_scale),
    );
    Ok(ExperimentLogger::new(json_path, doc))
}

/// Simple アーキの層次元 preset 文字列 (`"<l1>x2-<l2>-<l3>"`、`<l1>` = FT 出力、
/// `<l2>` / `<l3>` = 隠れ層。`--arch` の help と同表記) を
/// `(ft_out, l1_out, l2_out)` にパースする。
///
/// 例: `"256x2-32-32"` → `(256, 32, 32)`、`"1024x2-128-64"` → `(1024, 128, 64)`。
/// 形式不一致や非整数は `--arch` の不正値として `InvalidInput` で返す。
#[cfg(any(feature = "gpu", test))]
pub(crate) fn parse_simple_preset(
    s: &str,
) -> Result<(usize, usize, usize), Box<dyn std::error::Error>> {
    let (head, tail) = s
        .split_once('-')
        .ok_or_else(|| -> Box<dyn std::error::Error> {
            format!("--arch '{s}' must look like '<l1>x2-<l2>-<l3>' (e.g. '256x2-32-32')").into()
        })?;
    let ft_out_str = head
        .strip_suffix("x2")
        .ok_or_else(|| -> Box<dyn std::error::Error> {
            format!("--arch '{s}': leading FT block must end with 'x2' (e.g. '256x2-32-32')").into()
        })?;
    let ft_out: usize = ft_out_str
        .parse()
        .map_err(|_| -> Box<dyn std::error::Error> {
            format!(
                "--arch '{s}': '{ft_out_str}' is not a non-negative integer for the <l1> (FT) block"
            )
            .into()
        })?;
    let (l1_out_str, l2_out_str) =
        tail.split_once('-')
            .ok_or_else(|| -> Box<dyn std::error::Error> {
                format!("--arch '{s}': trailing block must look like '<l2>-<l3>' (got '{tail}')")
                    .into()
            })?;
    let l1_out: usize = l1_out_str
        .parse()
        .map_err(|_| -> Box<dyn std::error::Error> {
            format!("--arch '{s}': '{l1_out_str}' is not a non-negative integer for the <l2> block")
                .into()
        })?;
    let l2_out: usize = l2_out_str
        .parse()
        .map_err(|_| -> Box<dyn std::error::Error> {
            format!("--arch '{s}': '{l2_out_str}' is not a non-negative integer for the <l3> block")
                .into()
        })?;
    Ok((ft_out, l1_out, l2_out))
}

/// Simple 4 層アーキの training driver。`run_training` から `ArchCommand::Simple`
/// 分岐で呼ばれる。LayerStack 側 (`run_training` 本体) と並ぶ単独 entrypoint で、
/// trainer 構築・init_from / resume・lr / wdl スケジューラ・superbatch loop は
/// 同じ `nnue_train::trainer::run` driver を使う。
#[cfg(feature = "gpu")]
pub(crate) fn run_simple_training(
    cli: &Cli,
    simple_args: &SimpleArgs,
) -> Result<(), Box<dyn std::error::Error>> {
    // simple が解釈しない layerstack 専用 global フラグ (eval/threat 系・per-group optim) を
    // silent no-op せず明示 reject する。`--data` 展開より前に弾く: main は `--eval-only`
    // 等では `--data` 不在でも本 driver に dispatch するため、後段の `data.expect` より前で
    // reject しないと clean error が panic に化ける。監査内容は関数 doc を参照。
    reject_simple_unsupported_flags(cli)?;
    require_simple_win_rate_model(cli)?;
    let data = cli.data.as_slice();
    assert!(!data.is_empty(), "run_simple_training called with --data");

    let shared = validate_shared_cli(cli, simple_args.ft_fp16_out, simple_args.tf32)?;
    let feature_set = shared.feature_set;
    let (teacher_shuffle_buffer_mib, teacher_shuffle) = resolve_teacher_shuffle(cli);
    if cli.norm_loss && (!cli.norm_loss_factor.is_finite() || cli.norm_loss_factor < 0.0) {
        return Err(format!(
            "--norm-loss-factor must be finite and >= 0 (got {})",
            cli.norm_loss_factor
        )
        .into());
    }
    // 層次元の決定: --arch preset + --l1 / --l2 / --l3 override。
    let (preset_ft_out, preset_l1_out, preset_l2_out) = parse_simple_preset(&simple_args.arch)?;
    let ft_out = simple_args.l1.unwrap_or(preset_ft_out);
    let l1_out = simple_args.l2.unwrap_or(preset_l1_out);
    let l2_out = simple_args.l3.unwrap_or(preset_l2_out);
    // `SimpleGpuTrainer::new` の検査は `ft_out % 4 == 0` のみで 0 を素通しする
    // (`0 % 4 == 0`)。0 次元は層が機能しない退化アーキのまま学習が走ってしまう
    // ので、CLI で分かる error にして reject する。
    if ft_out == 0 || !ft_out.is_multiple_of(4) {
        return Err(format!(
            "Simple FT output dimension must be a positive multiple of 4 (got {ft_out}); \
             set it via --arch '<l1>x2-<l2>-<l3>' (the <l1> block) or --l1"
        )
        .into());
    }
    if l1_out == 0 || l2_out == 0 {
        return Err(format!(
            "Simple hidden layer dimensions must be >= 1 (got <l2>={l1_out}, <l3>={l2_out}); \
             set them via --arch '<l1>x2-<l2>-<l3>' or --l2 / --l3"
        )
        .into());
    }
    let activation = SimpleActivation::from_canonical_name(&simple_args.activation).ok_or_else(
        || -> Box<dyn std::error::Error> {
            format!(
                "--activation '{}' is not implemented (expected one of: crelu, screlu, pairwise)",
                simple_args.activation
            )
            .into()
        },
    )?;
    if cli.ft_weight_qat && activation.qa() != nnue_format::layerstack_weights::QA {
        return Err("--ft-weight-qat requires an FT export scale of 127".into());
    }
    // FT factorizer は default ON で `--no-ft-factorize` が opt-out。Simple の feature set は
    // threat / effect bucket を持たないので mode は Base 固定 (piece-input 仮想行のみ)。仮想行を
    // 持つ .bin は無いため `--init-from` とは排他で auto-suppress する。量子化 .bin は仮想行を
    // 実行へ畳み込んで shape が非 factorize と同形になるので推論側の変更は不要。
    let feature_set = if cli.ft_factorize_enabled() {
        if cli.init_from.is_some() {
            println!(
                "[train] --init-from set → ft-factorizer disabled (a quantised .bin has no \
                 virtual factorizer rows)"
            );
            feature_set
        } else {
            println!(
                "[train] ft-factorizer ON (virtual piece-input rows folded into the exported .bin)"
            );
            feature_set.with_ft_factorize_mode(FtFactorizeMode::Base)
        }
    } else {
        feature_set
    };
    let id = SimpleId {
        feature_set,
        activation,
        ft_out,
        l1_out,
        l2_out,
    };

    // loss_wdl は `require_simple_win_rate_model` が入口で弾く (dense int8 clamp と非整合)
    // ため、simple の loss は WRM に限られる。
    let loss = build_wrm_loss(cli)?;

    // `--init-l1-shared` は Simple では受け付けないため CUDA 初期化より前に解決して
    // 早期 reject する (CUDA context 作成のコストを払わせない)。
    let init_spec = build_simple_init_spec(cli)?;

    std::fs::create_dir_all(&cli.output)
        .map_err(|error| nnue_train::artifact::path_error(&cli.output, error))?;
    let _transfer_lock = cli
        .transfer_radam_momentum
        .then(|| lock_sgd_transfer_destination(&cli.output, &cli.net_id))
        .transpose()?;

    // Simple は bucket-aware progress を持たない: dataloader に渡す
    // `ShogiProgressKPAbs` は zero-weight default (全 position が bucket 4)、
    // TrainerBackend::train_step 内で bucket index は無視される。
    let progress = ShogiProgressKPAbs;

    let ctx = CudaContext::new(0)?;
    println!("[train] CUDA context ready, building SimpleGpuTrainer...");
    println!("[train] optimizer: {}", shared.optimizer.name());
    println!(
        "[train] beta1: {}",
        shared.optimizer.resolve_beta1(shared.beta1_override)
    );
    // 推論側 evaluation scale。FT 活性化出力は活性化に依らず 127-scale のため
    // fv_scale も活性化非依存。override 未指定時は
    // round(FT_OUTPUT_QA × QB / 学習 scale) で導出する。`cli.scale` は前段で
    // 有限・正値を保証済。
    let fv_scale = simple_export_fv_scale(simple_args.fv_scale, cli.scale);
    let norm_loss_factor = if cli.norm_loss {
        println!(
            "[train] norm loss active (factor = {})",
            cli.norm_loss_factor
        );
        Some(cli.norm_loss_factor)
    } else {
        None
    };
    // `--all-optim` は 4 risky 速度 flag を一括 ON にする shortcut (個別 flag と OR)。
    // 実効値は起動時 log に展開出力し reproducibility 確保 (--all-optim だけでなく
    // どの flag が ON になったかを後で `tail train.log` で見て experiment.json の
    // 設定再現に使う)。
    let SharedPrecisionFlags {
        ft_fp16,
        ft_fp16_out,
        fp16_opt_state,
        tf32,
    } = shared.precision;
    if cli.all_optim {
        println!(
            "[train] --all-optim → ft_fp16={ft_fp16} ft_fp16_out={ft_fp16_out} \
             fp16_opt_state={fp16_opt_state} tf32={tf32}"
        );
    }
    let mut trainer = SimpleGpuTrainer::new(
        &ctx,
        cli.batch_size,
        id,
        shared.optimizer,
        cli.weight_decay,
        norm_loss_factor,
        fv_scale,
        PrecisionFlags {
            tf32,
            ft_fp16,
            ft_fp16_out,
            fp16_opt_state,
            ft_state_host: false,
        },
        &init_spec,
    )
    .map_err(|e| {
        if gpu_runtime::is_out_of_memory(e.as_ref()) {
            gpu_oom_error(
                cli.batch_size,
                ft_fp16,
                ft_fp16_out,
                fp16_opt_state,
                "--l1",
                ft_out,
                OomFeatureConfig::default(),
            )
        } else {
            e
        }
    })?;
    trainer.wdl_ignore_draws = cli.wdl_ignore_draws;
    trainer.l1_lr_mult = cli.l1_lr_mult.unwrap_or(1.0);

    trainer.adam_bias_correction = cli.adam_bias_correction;
    trainer.beta1_override = shared.beta1_override;
    let (resumed_superbatch, resume_producer, resumed_lr_horizon, checkpoint_fv_scale): (
        Option<usize>,
        Option<crate::ckpt::ResumeProducer>,
        Option<usize>,
        Option<i32>,
    ) = if let Some(init) = &cli.init_from {
        println!(
            "[train] injecting pretrained weights from {} (optimizer state reset)",
            init.display()
        );
        let mut reader = std::io::BufReader::new(nnue_train::artifact::open(init)?);
        let weights = SimpleWeights::load(&mut reader, id)?;
        trainer.load_simple_weights(&weights)?;
        (None, None, None, None)
    } else if let Some(ckpt) = &cli.resume {
        let (sb, producer, lr_horizon, fv_scale) =
            trainer.load_raw_checkpoint(ckpt, cli.transfer_radam_momentum)?;
        if cli.transfer_radam_momentum {
            println!(
                "[train] starting SGD from RAdam weights and momentum in {} (source superbatch {sb})",
                ckpt.display(),
            );
        } else {
            println!(
                "[train] resuming from {} at superbatch {}",
                ckpt.display(),
                sb + 1
            );
        }
        (Some(sb), Some(producer), lr_horizon, fv_scale)
    } else {
        (None, None, None, None)
    };

    let effective_fv_scale = simple_fv_scale_after_load(
        simple_args.fv_scale,
        checkpoint_fv_scale,
        trainer.fv_scale(),
    );
    let fv_scale_source = if simple_args.fv_scale.is_some() {
        "the --fv-scale override"
    } else if checkpoint_fv_scale.is_some() {
        "the raw checkpoint"
    } else if cli.init_from.is_some() {
        "the --init-from .bin"
    } else {
        "the --scale-derived value"
    };
    validate_simple_effective_fv_scale(effective_fv_scale, fv_scale_source, cli.scale)?;
    trainer.set_fv_scale(effective_fv_scale);
    println!("[train] fv_scale: {}", trainer.fv_scale());
    let fv_scale_is_derived =
        simple_args.fv_scale.is_none() && cli.init_from.is_none() && checkpoint_fv_scale.is_none();
    if let Some(warning) = simple_fv_scale_warning(cli, fv_scale_is_derived) {
        eprintln!("[train] warning: {warning}");
    }

    // forward が読む FT weight (factorizer の comb / `--ft-fp16` mirror) を学習開始時の
    // `ft_w` (init / --init-from / --resume いずれか) から一度同期する。以降は factorizer
    // の comb は step 末の fold、`--ft-fp16` mirror は optimizer が維持する。factorizer 無効
    // かつ `--ft-fp16` 未指定なら no-op。
    if cli.ft_weight_qat {
        match cli.ft_weight_qat_start_sb {
            Some(start) => trainer.ft_weight_qat_start_sb = Some(start),
            None => trainer.enable_ft_weight_qat()?,
        }
    }
    trainer.sync_ft_forward_weights()?;

    let start_superbatch = shared.start_superbatch(
        cli,
        resumed_superbatch.filter(|_| !cli.transfer_radam_momentum),
    )?;
    if start_superbatch > cli.superbatches {
        return Err(format!(
            "--start-superbatch {start_superbatch} > --superbatches {} (nothing to train)",
            cli.superbatches
        )
        .into());
    }

    let lr_scheduler = build_resumed_lr_scheduler(cli, resumed_lr_horizon, trainer.lr_total_steps)?;
    validate_wsd_branch(
        cli,
        &lr_scheduler,
        resumed_lr_horizon,
        trainer.lr_total_steps,
        start_superbatch,
        nnue_train::trainer::TrainerBackend::completed_steps(&trainer),
    )?;
    trainer.lr_total_steps = lr_scheduler.total_steps();
    let wdl_scheduler = build_wdl_scheduler(cli)?;
    let cfg = TrainingConfig {
        control_file: cli.control_file.clone(),
        resume_checkpoint: cli.resume.clone().filter(|_| !cli.transfer_radam_momentum),
        resume_superbatch_override: cli.start_superbatch.is_some(),
        resume_input: cli.resume_input.into(),
        progress_coeff: None,
        net_id: cli.net_id.clone(),
        feature_set,
        output_dir: cli.output.clone(),
        start_superbatch,
        end_superbatch: cli.superbatches,
        batches_per_superbatch: cli.batches_per_superbatch,
        batch_size: cli.batch_size,
        save_rate: cli.save_rate,
        latest_checkpoint_rate: cli.latest_checkpoint_rate,
        fv_scale: Some(trainer.fv_scale()),
        output_format: cli.output_format.into(),
        keep_raw_checkpoints: cli.keep_checkpoints,
        loss,
        validation_wdl: cli.validation_wdl,
        wdl_jitter: cli.wdl_jitter(),
        score_drop_abs: cli.score_drop_abs,
        sampling: cli.sampling(),
        score_clamp_abs: cli.score_clamp_abs,
        score_source: cli.score_source().map(ScoreSource::to_path_buf),
        skip_mask: cli.skip_mask.clone(),
        mix_sources: cli.mix_sources(),
        mix_seed: cli.mix_seed,
        tree_sample_eval_only: cli.tree_sample_eval_only,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        teacher_shuffle_seed: cli.teacher_shuffle_seed,
        threads: cli.threads,
        test_data: cli.test_data.clone(),
        test_positions: cli.test_positions,
        test_tail_positions: cli.test_tail_positions,
        compute_bucket: false,
        // Simple アーキは bucket-less で compute_bucket=false により bucket 計算
        // 自体が skip される。値は dataloader の `num_buckets >= 1` assertion を
        // 通すための placeholder。
        num_buckets: 1,
        monitor_fp16_clamps: cli.monitor_fp16_clamps,
        monitor_active_features: cli.monitor_active_features,
    };

    let keep_bucket = cfg.sampling.prepare_keep_bucket()?;
    let sampling_params = SamplingParams::with_prepared_keep_bucket(
        cfg.tree_sample_eval_only,
        cfg.sampling.clone(),
        keep_bucket.as_ref(),
    );
    let mut experiment = build_experiment_logger_simple(
        cli,
        sampling_params,
        id,
        start_superbatch,
        resumed_superbatch,
        resume_producer,
        data,
        teacher_shuffle_buffer_mib,
        teacher_shuffle,
        ft_fp16,
        ft_fp16_out,
        fp16_opt_state,
        tf32,
        &lr_scheduler,
        trainer.fv_scale(),
    )?;
    println!("[train] experiment log: {}", experiment.path().display());
    if let Some(decay) = cli.l1_shared_weight_decay {
        println!("[train] l1_shared_weight_decay={decay}");
    }
    if cli.adam_bias_correction {
        println!("[train] adam_bias_correction=true");
    }
    if let Some(mult) = cli.l1_lr_mult {
        println!("[train] l1_lr_mult={mult}");
    }

    let result = nnue_train::trainer::run_with_prepared_keep_bucket(
        &mut trainer,
        data,
        (&progress, keep_bucket),
        &lr_scheduler,
        &wdl_scheduler,
        &cfg,
        Some(&mut experiment),
    );
    if result.is_err() {
        experiment.mark_interrupted();
        if let Err(e) = experiment.write() {
            eprintln!(
                "[train] warning: failed to write experiment log {}: {e}",
                experiment.path().display()
            );
        }
    }
    result?;
    Ok(())
}

#[cfg(test)]
mod shared_cli_tests {
    use super::*;

    #[test]
    fn path_options_refuse_argument_shapes_whose_positions_cannot_be_tracked() {
        use clap::{Arg, Command, value_parser};
        let path = || {
            Arg::new("data")
                .long("data")
                .value_parser(value_parser!(std::path::PathBuf))
        };
        let collect = |command: Command| crate::cli::collect_path_options_for_test(&command);
        assert_eq!(
            collect(Command::new("t").arg(path())),
            Some(vec!["data".to_string()])
        );
        assert_eq!(collect(Command::new("t").arg(path().short('d'))), None);
        assert_eq!(collect(Command::new("t").arg(path().num_args(1..))), None);
        assert_eq!(
            collect(Command::new("t").subcommand(Command::new("sub").arg(path().short('d')))),
            None
        );
        assert_eq!(
            collect(
                Command::new("t")
                    .arg(path())
                    .arg(Arg::new("label").long("label").allow_hyphen_values(true))
            ),
            None
        );
        assert_eq!(
            collect(
                Command::new("t").arg(path()).arg(
                    Arg::new("scale")
                        .long("scale")
                        .allow_hyphen_values(true)
                        .value_parser(value_parser!(i32))
                )
            ),
            Some(vec!["data".to_string()])
        );
    }

    #[test]
    fn path_arg_indices_marks_values_of_path_arguments() {
        let argv: Vec<String> = [
            "nnue-train",
            "--data",
            "/srv/teachers/private alice",
            "--test-data=floodgate.psv",
            "--lr",
            "0.001",
            "layerstack",
            "--progress-coeff",
            "progress.bin",
            "--fv-scale",
            "37",
        ]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
        assert_eq!(crate::cli::path_arg_indices(&argv), Some(vec![2, 3, 8]));

        let repeated: Vec<String> = [
            "nnue-train",
            "--data",
            "/private/a.psv",
            "layerstack",
            "--data",
            "/private/b.psv",
            "--net-id=/private/b.psv",
        ]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
        // global 引数を 2 回指定すると clap は最後の値しか持たず、位置の値と食い違うので書かない。
        assert_eq!(crate::cli::path_arg_indices(&repeated), None);

        let same_value: Vec<String> = [
            "nnue-train",
            "--data",
            "x.psv",
            "--net-id=x.psv",
            "layerstack",
        ]
        .iter()
        .map(|arg| arg.to_string())
        .collect();
        assert_eq!(crate::cli::path_arg_indices(&same_value), Some(vec![2]));

        let invalid: Vec<String> = ["nnue-train", "--no-such-option"]
            .iter()
            .map(|arg| arg.to_string())
            .collect();
        assert_eq!(crate::cli::path_arg_indices(&invalid), None);
    }

    #[test]
    fn layerstack_fv_scale_follows_loss_and_override() {
        let wrm = LossKind::Wrm {
            nnue2score: 600.0,
            in_scaling: 340.0,
            in_offset: 270.0,
            target_offset: 270.0,
            target_scaling: 380.0,
            pow_exp: 2.0,
            qp_asymmetry: 0.0,
            weight_boost_w1: 0.0,
            weight_boost_w2: 0.5,
        };
        assert_eq!(
            layerstack_export_fv_scale(None, LossKind::Sigmoid { scale: 1.0 / 290.0 }, 290.0,),
            Some(28)
        );
        assert_eq!(layerstack_export_fv_scale(None, wrm, 290.0), None);
        assert_eq!(layerstack_export_fv_scale(Some(41), wrm, 290.0), Some(41));

        let cli = Cli::try_parse_from(["nnue-trainer", "layerstack", "--fv-scale", "37"])
            .expect("cli parse");
        let ArchCommand::LayerStack(args) = cli.arch else {
            unreachable!()
        };
        assert_eq!(args.fv_scale, Some(37));

        for invalid in ["0", "-1"] {
            let error = Cli::try_parse_from(["nnue-trainer", "layerstack", "--fv-scale", invalid])
                .expect_err("non-positive fv_scale must be rejected")
                .to_string();
            assert!(
                error.contains("fv_scale must be greater than zero"),
                "{error}"
            );
        }
    }

    #[test]
    fn simple_fv_scale_derives_or_uses_override() {
        assert_eq!(simple_export_fv_scale(None, 1200.0), 7);
        assert_eq!(simple_export_fv_scale(Some(14), 1200.0), 14);

        let cli =
            Cli::try_parse_from(["nnue-trainer", "simple", "--fv-scale", "14"]).expect("cli parse");
        let ArchCommand::Simple(args) = cli.arch else {
            unreachable!()
        };
        assert_eq!(args.fv_scale, Some(14));

        for invalid in ["0", "-1"] {
            let error = Cli::try_parse_from(["nnue-trainer", "simple", "--fv-scale", invalid])
                .expect_err("non-positive fv_scale must be rejected")
                .to_string();
            assert!(
                error.contains("fv_scale must be greater than zero"),
                "{error}"
            );
        }
    }

    #[test]
    fn simple_fv_scale_resolves_override_then_checkpoint_then_loaded_value() {
        let loaded_from_bin = 7;
        let derived = simple_export_fv_scale(None, 1200.0);

        assert_eq!(simple_fv_scale_after_load(Some(21), Some(14), derived), 21);
        assert_eq!(simple_fv_scale_after_load(None, Some(14), derived), 14);
        assert_eq!(simple_fv_scale_after_load(None, None, derived), derived);
        assert_eq!(simple_fv_scale_after_load(None, None, loaded_from_bin), 7);
    }

    #[test]
    fn simple_scale_that_derives_zero_fv_scale_is_rejected() {
        let score_scale = 20_000.0;
        let fv_scale = simple_export_fv_scale(None, score_scale);
        assert_eq!(fv_scale, 0);

        let err =
            validate_simple_effective_fv_scale(fv_scale, "the --scale-derived value", score_scale)
                .expect_err("zero effective fv_scale must reject");
        let message = err.to_string();
        assert!(message.contains("resolved to 0 from the --scale-derived value"));
        assert!(message.contains("lower --scale (currently 20000)"));
        assert!(message.contains("set a positive --fv-scale explicitly"));
    }
    use clap::Parser;

    fn parse(extra: &[&str]) -> Cli {
        let mut argv = vec!["nnue-trainer"];
        argv.extend_from_slice(extra);
        // global init flag を subcommand の前に置く。layerstack は追加必須引数なし。
        argv.push("layerstack");
        Cli::try_parse_from(argv).expect("cli parse")
    }

    #[test]
    fn ft_i8_cli_validation() {
        assert!(validate_ft_weight_qat_start(&parse(&["--ft-i8-clamp"])).is_err());
        let split = Cli::try_parse_from([
            "nnue-trainer",
            "--ft-weight-qat",
            "layerstack",
            "--ft-i8-clamp",
            "--ft-qa",
            "255",
        ])
        .unwrap();
        assert_eq!(
            validate_ft_weight_qat_start(&split).is_ok(),
            cfg!(feature = "native")
        );
    }

    #[test]
    fn ft_weight_qat_start_sb_cli_validation() {
        assert!(validate_ft_weight_qat_start(&parse(&[])).is_ok());
        assert!(validate_ft_weight_qat_start(&parse(&["--ft-weight-qat-start-sb", "10"])).is_err());
        let split = Cli::try_parse_from([
            "nnue-trainer",
            "--ft-weight-qat",
            "layerstack",
            "--ft-weight-qat-start-sb",
            "10",
        ])
        .expect("cli parse");
        assert_eq!(split.ft_weight_qat_start_sb, Some(10));
        assert!(validate_ft_weight_qat_start(&split).is_ok());
        assert!(
            validate_ft_weight_qat_start(&parse(&[
                "--ft-weight-qat",
                "--ft-weight-qat-start-sb",
                "10",
                "--eval-only",
            ]))
            .is_err()
        );
    }

    #[test]
    fn ft_weight_clamp_i8_cli_validation() {
        let defaults = parse(&[]);
        assert!(!defaults.ft_weight_clamp_i8);
        assert!(!defaults.threat_weight_clamp_i8);
        assert_eq!(defaults.ft_weight_clamp_interval(), None);
        assert!(validate_ft_weight_clamp(&defaults).is_ok());
        for steps in ["0", "2"] {
            let without_flag = parse(&["--ft-weight-clamp-i8-interval", steps]);
            assert_eq!(
                validate_ft_weight_clamp(&without_flag).unwrap_err(),
                "--ft-weight-clamp-i8-interval requires --ft-weight-clamp-i8 or --threat-weight-clamp-i8"
            );
        }
        let simple = Cli::try_parse_from(["nnue-train", "simple", "--ft-weight-clamp-i8"]).unwrap();
        assert_eq!(
            validate_ft_weight_clamp(&simple).unwrap_err(),
            "--ft-weight-clamp-i8 requires layerstack"
        );

        let enabled = parse(&["--ft-weight-clamp-i8", "--data", "teacher.psv"]);
        if cfg!(feature = "native") {
            assert!(validate_ft_weight_clamp(&enabled).is_ok());
            let frozen = parse(&[
                "--ft-weight-clamp-i8",
                "--freeze-ft",
                "--data",
                "teacher.psv",
            ]);
            assert_eq!(
                validate_ft_weight_clamp(&frozen).unwrap_err(),
                "--ft-weight-clamp-i8 conflicts with --freeze-ft"
            );
        } else {
            assert_eq!(
                validate_ft_weight_clamp(&enabled).unwrap_err(),
                "--ft-weight-clamp-i8 requires the native CUDA backend"
            );
        }
    }

    #[test]
    fn threat_weight_clamp_i8_cli_validation() {
        let simple =
            Cli::try_parse_from(["nnue-train", "simple", "--threat-weight-clamp-i8"]).unwrap();
        assert_eq!(
            validate_ft_weight_clamp(&simple).unwrap_err(),
            "--threat-weight-clamp-i8 requires layerstack"
        );
        let no_threat = parse(&["--threat-weight-clamp-i8", "--data", "teacher.psv"]);
        assert_eq!(
            validate_ft_weight_clamp(&no_threat).unwrap_err(),
            "--threat-weight-clamp-i8 requires Threat features (--threat-profile)"
        );
        let args = [
            "nnue-train",
            "layerstack",
            "--threat-profile",
            "cross-side",
            "--threat-weight-clamp-i8",
            "--data",
            "teacher.psv",
        ];
        let defaults = Cli::try_parse_from(args).unwrap();
        assert_eq!(defaults.ft_weight_clamp_interval(), Some(0));
        let periodic = Cli::try_parse_from(
            args.into_iter()
                .chain(["--ft-weight-clamp-i8-interval", "7"]),
        )
        .unwrap();
        assert_eq!(periodic.ft_weight_clamp_interval(), Some(7));
        assert!(!periodic.ft_weight_clamp_i8);
        if cfg!(feature = "native") {
            assert!(validate_ft_weight_clamp(&defaults).is_ok());
            assert!(validate_ft_weight_clamp(&periodic).is_ok());
            let frozen = Cli::try_parse_from(args.into_iter().chain(["--freeze-ft"])).unwrap();
            assert_eq!(
                validate_ft_weight_clamp(&frozen).unwrap_err(),
                "--threat-weight-clamp-i8 conflicts with --freeze-ft"
            );
        } else {
            assert_eq!(
                validate_ft_weight_clamp(&defaults).unwrap_err(),
                "--threat-weight-clamp-i8 requires the native CUDA backend"
            );
        }
    }

    #[test]
    fn init_seed_cli_accepts_u64_and_checks_weight_loading_modes() {
        assert!(parse(&[]).init_seed.is_none());
        for arch in ["layerstack", "simple"] {
            let cli =
                Cli::try_parse_from(["nnue-train", arch, "--init-seed", "18446744073709551615"])
                    .expect("valid seed");
            assert_eq!(cli.init_seed, Some(u64::MAX));
            for bad in ["-1", "18446744073709551616", "abc"] {
                let arg = format!("--init-seed={bad}");
                assert!(Cli::try_parse_from(["nnue-train", arch, &arg]).is_err());
            }
        }
        let cli = parse(&["--init-seed", "42", "--init-from", "base.bin"]);
        assert!(
            validate_init_seed(&cli)
                .unwrap_err()
                .contains("--init-ft-only")
        );
        let cli = parse(&[
            "--init-seed",
            "42",
            "--init-from",
            "base.bin",
            "--init-ft-only",
        ]);
        assert!(validate_init_seed(&cli).is_ok());
        let cli = parse(&["--init-seed", "42", "--resume", "base.ckpt"]);
        assert!(validate_init_seed(&cli).is_ok());
    }

    #[test]
    fn latest_checkpoint_rate_validates_range_and_training_mode() {
        assert_eq!(parse(&[]).latest_checkpoint_rate, None);
        for rate in ["0", "3", "4"] {
            let cli = parse(&["--save-rate", "3", "--latest-checkpoint-rate", rate]);
            let error = cli.validate_latest_checkpoint_rate().unwrap_err();
            assert!(
                error.contains("must be >= 1 and less than --save-rate"),
                "{error}"
            );
        }
        let cli = Cli::try_parse_from([
            "nnue-trainer",
            "--save-rate",
            "3",
            "simple",
            "--latest-checkpoint-rate",
            "1",
        ])
        .unwrap();
        assert_eq!(cli.latest_checkpoint_rate, Some(1));
        cli.validate_latest_checkpoint_rate().unwrap();

        for mode in [&["--eval-only"][..], &["--rescore-input", "input.psv"]] {
            let mut args = vec!["--latest-checkpoint-rate", "1"];
            args.extend_from_slice(mode);
            let error = parse(&args).validate_latest_checkpoint_rate().unwrap_err();
            assert!(
                error.contains("cannot be combined with evaluation-only or rescoring"),
                "{error}"
            );
        }
        for mode in [&["--threat-norm-dump"][..], &["--threat-ablate", "all"]] {
            let mut args = vec!["--latest-checkpoint-rate", "1"];
            args.extend_from_slice(mode);
            let error = parse(&args).validate_latest_checkpoint_rate().unwrap_err();
            assert!(
                error.contains(&format!("cannot be combined with {}", mode[0])),
                "{error}"
            );
        }
    }

    #[test]
    fn ft_row_lr_cli_validates_range_and_requires_threat_features() {
        use shogi_features::ThreatProfile;

        let base = FeatureSet::HalfKaHmMerged.spec();
        let threat = base.with_threat_profile(ThreatProfile::CrossSide);
        let validate = |cli: &Cli, feature_set| {
            let ArchCommand::LayerStack(args) = &cli.arch else {
                unreachable!()
            };
            validate_ft_row_lr_mults(cli, args, feature_set)
        };
        for name in ["--ft-piece-lr-mult", "--threat-lr-mult"] {
            for value in ["-0.01", "NaN", "inf"] {
                let flag = format!("{name}={value}");
                let error = validate(&parse(&[&flag]), threat).unwrap_err().to_string();
                assert!(error.contains(&format!("{name} must be finite and >= 0")));
            }
        }
        let cli = parse(&["--ft-piece-lr-mult", "0", "--threat-lr-mult", "0"]);
        assert_eq!(
            (cli.ft_piece_lr_mult, cli.threat_lr_mult),
            (Some(0.0), Some(0.0))
        );
        assert!(validate(&cli, threat).is_ok());
        assert!(
            validate(&cli, base)
                .unwrap_err()
                .to_string()
                .contains("--threat-lr-mult requires Threat features")
        );
    }

    #[test]
    fn king_region_factors_require_native_compact_halfka_hm_merged() {
        use shogi_features::{FeatureSet, ThreatProfile};

        let plain = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::StepAttacker)
            .with_ft_factorize();
        let compact = plain.with_threat_width(64);
        assert!(validate_king_region_trainer(plain, 128, false, false).is_err());
        assert!(validate_king_region_trainer(compact, 128, true, false).is_err());
        assert!(
            validate_king_region_trainer(compact.without_ft_factorize(), 128, false, false)
                .is_err()
        );
        assert_eq!(
            validate_king_region_trainer(compact.with_threat_square_factorize(), 128, false, false)
                .is_ok(),
            cfg!(feature = "native"),
        );
    }

    #[test]
    fn threat_square_factorize_validates_its_configuration() {
        use shogi_features::ThreatProfile;

        let base = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
        let threat = base
            .with_threat_profile(ThreatProfile::Full)
            .with_threat_width(512);
        let apply = |cli: &Cli, feature_set| {
            let ArchCommand::LayerStack(args) = &cli.arch else {
                unreachable!()
            };
            apply_threat_square_factorize(cli, args, feature_set)
                .and_then(|spec| validate_ft_row_lr_mults(cli, args, spec).map(|()| spec))
        };
        let error = |cli: &Cli, feature_set| apply(cli, feature_set).unwrap_err().to_string();
        let off = parse(&[]);
        assert_eq!(apply(&off, threat).unwrap(), threat);
        let on = parse(&["--threat-square-factorize"]);
        if !cfg!(feature = "native") {
            assert!(error(&on, threat).contains("native CUDA"));
            return;
        }
        let spec = apply(&on, threat).unwrap();
        assert!(spec.threat_square_factorize());
        assert_eq!(spec.ft_in(), threat.ft_in());
        assert_eq!(spec.feature_hash(), threat.feature_hash());
        assert_eq!(
            spec.train_ft_in(),
            threat.train_ft_in() + spec.threat_square_factor_rows()
        );
        assert!(error(&on, base).contains("--threat-profile"));
        assert!(error(&on, threat.without_ft_factorize()).contains("FT factorizer"));
        let full_width = base.with_threat_profile(ThreatProfile::Full);
        assert!(error(&on, full_width).contains("packed Threat rows"));
        assert!(apply(&on, full_width.with_packed_threat()).is_ok());
        let norm = parse(&["--threat-square-factorize", "--norm-loss"]);
        assert_eq!(apply(&norm, threat).unwrap(), spec);
        let mut psqt = parse(&["--threat-square-factorize"]);
        if let ArchCommand::LayerStack(args) = &mut psqt.arch {
            args.psqt = true;
        }
        assert!(error(&psqt, threat).contains("--psqt"));
        let mut diagnostic = parse(&["--threat-square-factorize"]);
        diagnostic.precision_steps = vec![1];
        assert!(error(&diagnostic, threat).contains("--precision-steps"));
        let odd_width = base
            .with_threat_profile(ThreatProfile::Full)
            .with_threat_width(500);
        assert!(error(&on, odd_width).contains("multiple of 8"));
        let square_mult = parse(&["--threat-square-virtual-lr-mult", "0.2"]);
        assert!(error(&square_mult, threat).contains("--threat-square-factorize"));
        let pair_mult = parse(&["--threat-pair-virtual-lr-mult", "0"]);
        assert!(apply(&pair_mult, threat).is_ok());
        assert!(error(&pair_mult, base).contains("--threat-pair-virtual-lr-mult"));
        let negative = parse(&[
            "--threat-square-factorize",
            "--threat-square-virtual-lr-mult=-1",
        ]);
        assert!(error(&negative, threat).contains("must be finite and >= 0"));
    }

    #[test]
    fn king_virtual_lr_requires_the_corresponding_factorizer() {
        for (flag, factorizer) in [
            (
                "--king-relative-virtual-lr-mult",
                "--king-relative-factorize",
            ),
            ("--king-region-virtual-lr-mult", "--king-region-factorize"),
        ] {
            let cli = Cli::try_parse_from(["nnue-trainer", factorizer, "layerstack", flag, "0.5"])
                .unwrap();
            assert!(crate::cli::validate_king_factor_flags(&cli).is_ok());
            let missing = Cli::try_parse_from(["nnue-trainer", "build-info", flag, "0.5"]).unwrap();
            assert!(
                crate::dispatch(&missing, None)
                    .unwrap_err()
                    .to_string()
                    .contains(factorizer)
            );
        }
        let conflicting = Cli::try_parse_from([
            "nnue-trainer",
            "--king-relative-factorize",
            "layerstack",
            "--king-region-factorize",
        ])
        .unwrap();
        assert!(
            crate::dispatch(&conflicting, None)
                .unwrap_err()
                .to_string()
                .contains("mutually exclusive")
        );
    }

    #[test]
    fn different_ft_row_rates_require_an_eligible_fused_optimizer() {
        use shogi_features::ThreatProfile;

        let base = FeatureSet::HalfKaHmMerged.spec().with_ft_factorize();
        let threat = base.with_threat_profile(ThreatProfile::CrossSide);
        let validate = |cli: &Cli, feature_set| {
            let ArchCommand::LayerStack(args) = &cli.arch else {
                unreachable!()
            };
            validate_ft_row_lr_mults(cli, args, feature_set)
        };
        let cli = parse(&["--ft-piece-lr-mult", "0"]);
        if cfg!(feature = "native") {
            assert!(validate(&cli, base).is_ok());
            assert!(validate(&cli, threat.with_threat_width(32)).is_ok());
            assert!(
                validate(&cli, threat.with_threat_width(30))
                    .unwrap_err()
                    .to_string()
                    .contains("--threat-width")
            );
            let mut diagnostic = parse(&["--ft-piece-lr-mult", "0"]);
            diagnostic.precision_steps = vec![1];
            assert!(
                validate(&diagnostic, base)
                    .unwrap_err()
                    .to_string()
                    .contains("--precision-steps")
            );
            let mut psqt = parse(&["--ft-piece-lr-mult", "0"]);
            if let ArchCommand::LayerStack(args) = &mut psqt.arch {
                args.psqt = true;
            }
            assert!(
                validate(&psqt, base)
                    .unwrap_err()
                    .to_string()
                    .contains("--psqt")
            );
        } else {
            assert!(
                validate(&cli, base)
                    .unwrap_err()
                    .to_string()
                    .contains("native CUDA")
            );
        }
        let identity = parse(&["--ft-piece-lr-mult", "1", "--threat-lr-mult", "1"]);
        assert!(validate(&identity, threat.with_threat_width(30)).is_ok());
    }

    fn shared_cli_error(extra: &[&str], ft_fp16_out: bool) -> String {
        match validate_shared_cli(&parse(extra), ft_fp16_out, false) {
            Ok(_) => panic!("shared CLI validation unexpectedly accepted input"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn resume_batch_change_preserves_one_cycle_horizon_and_superbatch_rate() {
        use nnue_train::schedule::LrScheduler;
        let original = parse(&[
            "--lr-schedule",
            "one-cycle",
            "--superbatches",
            "20",
            "--batch-size",
            "128",
            "--batches-per-superbatch",
            "10",
        ]);
        let resumed = parse(&[
            "--lr-schedule",
            "one-cycle",
            "--superbatches",
            "30",
            "--batch-size",
            "64",
            "--batches-per-superbatch",
            "20",
        ]);
        let before = build_lr_scheduler(&original, None).unwrap();
        let after = build_lr_scheduler(&resumed, before.horizon()).unwrap();
        assert_eq!(before.horizon(), after.horizon());
        for sb in [2, 10, 19, 20] {
            assert_eq!(before.lr(9, sb).to_bits(), after.lr(19, sb).to_bits());
        }
        for value in ["NaN", "inf", "-0.1"] {
            let flag = format!("--l1-shared-weight-decay={value}");
            assert!(
                validate_nonnegative_optim_flags(per_group_optim_flags(&parse(&[&flag]))).is_err()
            );
        }
    }

    #[test]
    fn adam_bias_correction_requires_adamw() {
        for optimizer in ["ranger", "radam", "sgd"] {
            assert!(
                shared_cli_error(&["--optimizer", optimizer, "--adam-bias-correction"], false)
                    .contains("requires --optimizer adamw")
            );
        }
        let cli = parse(&[
            "--optimizer",
            "adamw",
            "--adam-bias-correction",
            "--l1-shared-weight-decay",
            "0.3",
        ]);
        assert!(cli.adam_bias_correction);
        assert!(validate_shared_cli(&cli, false, false).is_ok());
        assert_eq!(
            resolve_layerstack_optim_groups(&cli)
                .effective(crate::optim_groups::OptimGroupKind::L1Shared, 0.1)
                .0,
            0.3
        );
    }

    #[test]
    fn shared_cli_validation_rejects_invalid_common_values() {
        assert!(
            shared_cli_error(&["--feature-set", "unknown"], false)
                .contains("--feature-set 'unknown' is not a known feature set")
        );
        assert!(
            shared_cli_error(&["--optimizer", "adam"], false)
                .contains("--optimizer 'adam' is not a known optimizer")
        );
        assert!(shared_cli_error(&["--lr", "0"], false).contains("--lr must be finite and > 0"));
        assert!(
            shared_cli_error(&["--lr-gamma", "NaN"], false)
                .contains("--lr-gamma must be finite and > 0")
        );
        for arg in ["--l1-lr-mult=NaN", "--l1-lr-mult=inf", "--l1-lr-mult=-1"] {
            assert!(
                shared_cli_error(&[arg], false).contains("--l1-lr-mult must be finite and >= 0")
            );
        }
        assert!(
            shared_cli_error(&["--weight-decay=-1"], false)
                .contains("--weight-decay must be finite and >= 0")
        );
        assert_eq!(
            shared_cli_error(&["--threads", "0"], false),
            "--threads must be >= 1"
        );
        assert_eq!(
            shared_cli_error(&["--superbatches", "0"], false),
            "--superbatches must be >= 1"
        );
        assert!(
            shared_cli_error(&["--keep-checkpoints", "0"], false)
                .contains("--keep-checkpoints must be >= 1 when set")
        );
    }

    #[test]
    fn shared_cli_validation_resolves_optimizer_kind() {
        for (arg, expected) in [
            ("ranger", OptimizerKind::Ranger),
            ("radam", OptimizerKind::RAdam),
            ("adamw", OptimizerKind::AdamW),
            ("AdamW", OptimizerKind::AdamW),
        ] {
            let shared = validate_shared_cli(&parse(&["--optimizer", arg]), false, false)
                .expect("valid shared CLI");
            assert_eq!(shared.optimizer, expected, "--optimizer {arg}");
        }
    }

    #[test]
    fn beta1_defaults_per_optimizer_and_is_overridden_when_given() {
        for (optimizer, default) in [
            ("ranger", 0.99),
            ("radam", 0.9),
            ("adamw", 0.9),
            ("sgd", 0.9),
        ] {
            let shared = validate_shared_cli(&parse(&["--optimizer", optimizer]), false, false)
                .expect("valid shared CLI");
            assert_eq!(shared.beta1_override, None);
            assert_eq!(
                shared.optimizer.resolve_beta1(shared.beta1_override),
                default
            );

            let shared = validate_shared_cli(
                &parse(&["--optimizer", optimizer, "--beta1", "0.95"]),
                false,
                false,
            )
            .expect("valid shared CLI");
            assert_eq!(shared.beta1_override, Some(0.95));
            assert_eq!(shared.optimizer.resolve_beta1(shared.beta1_override), 0.95);
        }
        assert!(validate_shared_cli(&parse(&["--beta1", "0"]), false, false).is_ok());
        for bad in ["1", "1.5", "-0.1", "NaN"] {
            let arg = format!("--beta1={bad}");
            assert!(
                shared_cli_error(&[&arg], false).contains("--beta1 must be in [0, 1)"),
                "{arg}"
            );
        }
    }

    #[test]
    fn radam_momentum_transfer_requires_checkpoint_rate_and_data() {
        let with_checkpoint = [
            "nnue-trainer",
            "layerstack",
            "--resume",
            "state.ckpt",
            "--data",
            "teacher.psv",
            "--optimizer",
            "sgd",
            "--transfer-radam-momentum",
        ];
        assert!(
            Cli::try_parse_from(with_checkpoint)
                .unwrap_err()
                .to_string()
                .contains("--lr")
        );
        let without_data = [
            "nnue-trainer",
            "layerstack",
            "--resume",
            "state.ckpt",
            "--optimizer",
            "sgd",
            "--transfer-radam-momentum",
            "--lr",
            "0.01",
        ];
        assert!(
            Cli::try_parse_from(without_data)
                .unwrap_err()
                .to_string()
                .contains("--data")
        );
        let valid = parse(&[
            "--resume",
            "state.ckpt",
            "--data",
            "teacher.psv",
            "--optimizer",
            "sgd",
            "--transfer-radam-momentum",
            "--lr",
            "0.01",
        ]);
        let shared = validate_shared_cli(&valid, false, false).expect("valid SGD transfer");
        assert_eq!(shared.optimizer, OptimizerKind::Sgd);
        assert_eq!(shared.start_superbatch(&valid, None).unwrap(), 1);
        let wrong_optimizer = shared_cli_error(
            &[
                "--resume",
                "state.ckpt",
                "--data",
                "teacher.psv",
                "--transfer-radam-momentum",
                "--lr",
                "0.01",
            ],
            false,
        );
        assert!(wrong_optimizer.contains("requires --optimizer sgd"));
    }

    #[test]
    fn sgd_transfer_refuses_to_reuse_checkpoint_names() {
        let dir =
            std::env::temp_dir().join(format!("tatara-sgd-destination-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Source-1.CKPT"), b"source").unwrap();
        assert!(lock_sgd_transfer_destination(&dir, "source").is_err());
        let lock = lock_sgd_transfer_destination(&dir, "team/New-Net").unwrap();
        assert!(lock_sgd_transfer_destination(&dir, "team/new-net").is_err());
        drop(lock);
        assert!(lock_sgd_transfer_destination(&dir, "team/new-net").is_ok());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sgd_transfer_refuses_latest_checkpoint_for_nested_net_id() {
        let dir = std::env::temp_dir().join(format!(
            "tatara-sgd-latest-destination-{}",
            std::process::id()
        ));
        let latest = dir.join("latest-checkpoints/team");
        std::fs::create_dir_all(&latest).unwrap();
        std::fs::write(latest.join("Other-Net-1.ckpt"), b"other").unwrap();
        std::fs::write(latest.join("New-Net-1.loader.json"), b"orphan").unwrap();
        assert!(lock_sgd_transfer_destination(&dir, "team/new-net").is_ok());

        std::fs::write(latest.join("New-Net-1.CKPT"), b"source").unwrap();
        let error = lock_sgd_transfer_destination(&dir, "team/new-net").unwrap_err();
        assert!(error.to_string().contains("would reuse checkpoint names"));
        assert!(latest.join("New-Net-1.CKPT").is_file());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sgd_transfer_outside_output_checks_only_regular_destination() {
        let dir = std::env::temp_dir().join(format!(
            "tatara-sgd-outside-destination-{}",
            std::process::id()
        ));
        let output = dir.join("run");
        let latest = output.join(LATEST_CHECKPOINTS_DIR);
        std::fs::create_dir_all(&latest).unwrap();
        std::fs::write(latest.join("x-1.ckpt"), b"unrelated").unwrap();
        std::fs::write(output.join("x-1.ckpt"), b"unrelated").unwrap();
        let lock = lock_sgd_transfer_destination(&output, "../x").unwrap();
        drop(lock);

        std::fs::write(dir.join("x-1.ckpt"), b"conflict").unwrap();
        let error = lock_sgd_transfer_destination(&output, "../x").unwrap_err();
        assert!(error.to_string().contains("would reuse checkpoint names"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shared_cli_validation_pins_unified_errors() {
        let batch_error = shared_cli_error(&["--batch-size", "17"], false);
        assert!(batch_error.contains("--batch-size must be a multiple of 16 (got 17)"));
        assert!(batch_error.contains("tiled dense matmul kernels require b % 16 == 0"));

        let init_resume_error = shared_cli_error(
            &["--init-from", "base.bin", "--resume", "state.ckpt"],
            false,
        );
        assert!(init_resume_error.contains("--init-from and --resume are mutually exclusive"));
        assert!(init_resume_error.contains("--init-from injects weights"));
        assert!(init_resume_error.contains("--resume preserves it"));
    }

    #[test]
    fn shared_cli_validation_checks_fp16_dependency_and_expands_all_optim() {
        assert!(shared_cli_error(&[], true).contains("--ft-fp16-out requires --ft-fp16"));

        let shared =
            validate_shared_cli(&parse(&["--all-optim"]), false, false).expect("valid shared CLI");
        assert_eq!(shared.feature_set, FeatureSet::HalfKaHmMerged.spec());
        assert!(shared.precision.ft_fp16);
        assert!(shared.precision.ft_fp16_out);
        assert!(shared.precision.fp16_opt_state);
        assert!(shared.precision.tf32);
    }

    #[test]
    fn shared_cli_validation_resolves_start_superbatch() {
        let cli = parse(&[]);
        let shared = validate_shared_cli(&cli, false, false).expect("valid shared CLI");
        assert_eq!(shared.start_superbatch(&cli, None).unwrap(), 1);
        assert_eq!(shared.start_superbatch(&cli, Some(6)).unwrap(), 7);

        let cli = parse(&["--start-superbatch", "3"]);
        let shared = validate_shared_cli(&cli, false, false).expect("valid shared CLI");
        assert_eq!(shared.start_superbatch(&cli, Some(6)).unwrap(), 3);

        let cli = parse(&["--start-superbatch", "0"]);
        let shared = validate_shared_cli(&cli, false, false).expect("valid shared CLI");
        assert_eq!(
            shared.start_superbatch(&cli, None).unwrap_err().to_string(),
            "--start-superbatch must be >= 1 (1-indexed)"
        );
    }

    #[test]
    fn parse_simple_preset_accepts_valid_presets() {
        assert_eq!(parse_simple_preset("256x2-32-32").unwrap(), (256, 32, 32));
        assert_eq!(
            parse_simple_preset("1024x2-128-64").unwrap(),
            (1024, 128, 64)
        );
        assert_eq!(parse_simple_preset("512x2-8-64").unwrap(), (512, 8, 64));
    }

    #[test]
    fn parse_simple_preset_rejects_malformed_input() {
        // 'x2' suffix 欠落 / block 不足 / 非整数 / 空文字列。
        assert!(parse_simple_preset("256-32-32").is_err());
        assert!(parse_simple_preset("256x2-32").is_err());
        assert!(parse_simple_preset("ax2-32-32").is_err());
        assert!(parse_simple_preset("256x2-a-32").is_err());
        assert!(parse_simple_preset("256x2-32-a").is_err());
        assert!(parse_simple_preset("").is_err());
    }

    #[test]
    fn parse_simple_preset_passes_zero_dims_to_caller_validation() {
        // parse 自体は 0 を通す (型上は非負整数)。0 次元の reject は
        // `run_simple_training` の次元検証が担う。
        assert_eq!(parse_simple_preset("0x2-0-0").unwrap(), (0, 0, 0));
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use clap::Parser;

    fn parse(extra: &[&str]) -> Cli {
        let mut argv = vec!["nnue-trainer"];
        argv.extend_from_slice(extra);
        argv.push("layerstack");
        Cli::try_parse_from(argv).expect("cli parse")
    }

    #[test]
    fn ft_bias_initialisation_and_seed() {
        use nnue_train::init::{LayerInit, WeightShape, sample};
        let default = parse(&[]);
        assert!(default.init_ft_bias.is_none());
        assert_eq!(
            build_layerstack_init_spec(&default).ft_b,
            LayerInit::zeroed()
        );
        let values = |args: &[&str]| {
            sample(
                WeightShape::flat(64, 100),
                &build_layerstack_init_spec(&parse(args)).ft_b,
            )
        };
        assert_eq!(values(&["--init-ft-bias", "const:0.1"]), vec![0.1; 64]);
        let uniform = |seed| values(&["--init-ft-bias", "uniform:abs:0.2", "--init-seed", seed]);
        let v = uniform("42");
        assert!(v.iter().all(|x| x.abs() <= 0.2));
        assert!(v.iter().any(|&x| x != v[0]));
        assert_eq!(v, uniform("42"));
        assert_ne!(v, uniform("43"));
        for bad in ["const", "const:NaN", "const:inf", "const:1:2"] {
            assert!(
                Cli::try_parse_from(["nnue-train", "--init-ft-bias", bad, "layerstack"]).is_err()
            );
        }
    }

    #[test]
    fn trainer_rejects_inactive_quantized_ft_at_construction()
    -> Result<(), Box<dyn std::error::Error>> {
        let ctx = crate::tests::gpu_test_context::test_cuda_context()?;
        let build = |bias: &str| {
            let cli = parse(&[
                "--ft-weight-qat",
                "--init-ft",
                "zero",
                "--init-ft-bias",
                bias,
            ]);
            GpuTrainer::new_with_options(
                &ctx,
                17,
                640,
                16,
                32,
                nnue_format::LayerStackHead::SplitSkip,
                2,
                BucketMode::ProgressKpAbs,
                PrecisionFlags::default(),
                FeatureSet::HalfKaHmMerged.spec(),
                OptimizerKind::RAdam,
                OptimGroupConfig::resolve(0.0, None, None, None, None, None, None),
                None,
                None,
                &build_layerstack_init_spec(&cli),
                is_forward_only(&cli),
                initial_ft_qat(&cli),
            )
        };
        for bias in ["zero", "const:-0.1", "const:0.001"] {
            let err = build(bias)
                .err()
                .expect("inactive FT must fail construction");
            assert!(err.to_string().contains("--init-ft-bias"), "{err}");
        }
        build("const:0.1")?;
        Ok(())
    }

    #[test]
    fn initial_ft_qat_checks_only_fresh_first_superbatch() {
        use nnue_train::init::{WeightShape, sample, sample_ft};
        let features = FeatureSet::HalfKaHmMerged
            .spec()
            .with_threat_profile(ThreatProfile::Full)
            .with_ft_factorize();
        let check = |args: &[&str]| {
            let cli = parse(args);
            let Some(qa) = initial_ft_qat(&cli) else {
                return Ok(());
            };
            let spec = build_layerstack_init_spec(&cli);
            let w = sample_ft(features, 2, &spec.ft_w, spec.threat_seed);
            let b = sample(WeightShape::flat(2, features.ft_in()), &spec.ft_b);
            validate_initial_ft_qat(qa, &w[..features.ft_weight_len(2)], &b)
        };
        let qat = "--ft-weight-qat";
        let start = "--ft-weight-qat-start-sb";
        let err = check(&[qat, "--ft-qa", "255"]).unwrap_err();
        assert!(err.contains("--init-ft-bias") && err.contains(start));
        assert!(check(&[qat, start, "1"]).is_err());
        assert!(check(&[qat, "--init-ft-bias", "const:0.001"]).is_err());
        assert!(check(&[qat, "--init-ft-bias", "const:0.1"]).is_ok());
        assert!(check(&[qat, "--init-ft", "uniform:abs:0.01"]).is_ok());
        assert!(check(&[qat, start, "2"]).is_ok());
        assert!(check(&[]).is_ok());
        for flag in ["--resume", "--init-from"] {
            let args = [qat, flag, "weights", "--init-ft-bias", "const:0.1"];
            assert!(initial_ft_qat(&parse(&args)).is_none());
            assert_eq!(init_summary_for_log(&parse(&args)), None);
        }
        for qa in [
            nnue_format::layerstack_weights::FtQa::Qa127,
            nnue_format::layerstack_weights::FtQa::Qa255,
        ] {
            let tie = 0.5 / qa.scale() as f32;
            assert!(validate_initial_ft_qat(qa, &[0.0], &[-0.1, tie]).is_err());
            assert!(validate_initial_ft_qat(qa, &[0.0], &[-0.1, tie.next_up()]).is_ok());
            assert!(validate_initial_ft_qat(qa, &[-tie], &[tie]).is_err());
            assert!(validate_initial_ft_qat(qa, &[tie.next_up()], &[0.0]).is_ok());
        }
    }

    #[test]
    fn init_ft_only_logs_only_output_overrides() {
        let mut args = vec![
            "--init-from",
            "base.bin",
            "--init-ft-only",
            "--init-ft-bias",
            "const:0.1",
        ];
        assert_eq!(init_summary_for_log(&parse(&args)), None);
        args.extend(["--init-ft", "zero", "--init-l3", "zero"]);
        assert_eq!(
            init_summary_for_log(&parse(&args)).as_deref(),
            Some("overrides: l3")
        );
    }

    #[test]
    fn default_run_logs_no_init_summary() {
        assert_eq!(init_summary_for_log(&parse(&[])), None);
    }

    #[test]
    fn override_logs_overridden_layers() {
        let cli = parse(&["--init-ft", "uniform:fanin"]);
        assert_eq!(init_summary_for_log(&cli).as_deref(), Some("overrides: ft"));
    }

    #[test]
    fn multiple_overrides_are_listed() {
        let cli = parse(&["--init-ft", "uniform:fanin", "--init-l2", "zero"]);
        assert_eq!(
            init_summary_for_log(&cli).as_deref(),
            Some("overrides: ft,l2")
        );
    }

    /// `params.bucket_mode` は CLI の生文字列ではなくパース済み mode の canonical 名
    /// を記録する。非推奨 alias で起動した run の experiment.json にも alias 綴りが
    /// 混入しないことを固定する。
    #[test]
    fn layerstack_logger_records_canonical_bucket_mode_for_alias_input() {
        let dir = std::env::temp_dir().join(format!("tatara-bucket-alias-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let data = dir.join("teacher.psv");
        std::fs::write(&data, [0u8; PSV_RECORD_BYTES as usize]).expect("write teacher");

        let out = dir.join("out");
        let out_str = out.to_str().expect("utf8 path");
        let cli = Cli::try_parse_from([
            "nnue-trainer",
            "--init-seed",
            "42",
            "--output",
            out_str,
            "layerstack",
            "--bucket-mode",
            BucketMode::LEGACY_PROGRESS_KPABS_NAME,
        ])
        .expect("cli parse");
        let ArchCommand::LayerStack(ref layerstack) = cli.arch else {
            unreachable!("layerstack subcommand was requested");
        };
        let bucket_mode = validate_bucket_mode(layerstack).expect("alias must be accepted");

        let logger = build_experiment_logger(
            &cli,
            SamplingParams::default(),
            layerstack,
            1000,
            nnue_format::LayerStackHead::SplitSkip,
            crate::qat::QatMode::Dense,
            Some(100),
            bucket_mode,
            FeatureSet::HalfKaHmMerged.spec(),
            1,
            None,
            None,
            std::slice::from_ref(&data),
            256,
            false,
            &LrSchedulerEnum::Constant(nnue_train::schedule::ConstantLR { value: 0.001 }),
            None,
        )
        .unwrap();
        logger.write().expect("write experiment.json");

        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(logger.path()).expect("read json"))
                .expect("parse json");
        assert_eq!(
            json["params"]["bucket_mode"],
            serde_json::json!(BucketMode::ProgressKpAbs.canonical_name())
        );
        assert_eq!(json["params"]["ft_pair_rows"], 1000);
        assert_eq!(json["params"]["qat"], "dense");
        assert_eq!(json["params"]["qat_warmup_steps"], 100);
        assert_eq!(json["params"]["init_seed"], 42);
        assert!(
            layerstack.qat.is_none(),
            "metadata uses the inherited effective mode"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ft_sampling_validation() {
        let parse = |arch| {
            Cli::try_parse_from([
                "nnue-trainer",
                arch,
                "--data",
                "teacher.psv",
                "--ft-grad-keep",
                "0.5",
            ])
            .unwrap()
        };
        assert!(validate_ft_sampling(&parse("simple")).is_err());
        let mut cli = parse("layerstack");
        for ratio in [0.05, 0.5] {
            cli.ft_grad_keep = ratio;
            assert_eq!(validate_ft_sampling(&cli).is_ok(), cfg!(feature = "native"));
        }
        let set_pairs = |cli: &mut Cli, rows| {
            let crate::cli::ArchCommand::LayerStack(args) = &mut cli.arch else {
                unreachable!()
            };
            args.ft_pair_rows = rows;
        };
        assert_eq!(validate_ft_sampling(&cli).is_ok(), cfg!(feature = "native"));
        set_pairs(&mut cli, FtPairRows::Limit(1000));
        assert!(validate_ft_sampling(&cli).is_err());
        set_pairs(&mut cli, FtPairRows::Limit(0));
        cli.freeze_ft = true;
        assert!(validate_ft_sampling(&cli).is_err());
        cli.ft_grad_keep = 1.0;
        assert!(validate_ft_sampling(&cli).is_ok());
        cli.freeze_ft = false;
        for ratio in [0.0, 0.049, 1.01, f32::NAN, f32::INFINITY] {
            cli.ft_grad_keep = ratio;
            assert!(validate_ft_sampling(&cli).is_err());
        }
    }

    #[test]
    fn ft_weight_options_are_recorded_in_experiment_json_and_recipe() {
        let dir =
            std::env::temp_dir().join(format!("tatara-ft-clamp-params-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = dir.join("teacher.psv");
        std::fs::write(&data, [0u8; PSV_RECORD_BYTES as usize]).unwrap();
        let build = |extra: &[&str]| {
            let mut cli = Cli::try_parse_from(
                ["nnue-trainer", "layerstack"]
                    .into_iter()
                    .chain(extra.iter().copied()),
            )
            .unwrap();
            cli.output = dir.clone();
            let ArchCommand::LayerStack(ref layerstack) = cli.arch else {
                unreachable!()
            };
            build_experiment_logger(
                &cli,
                SamplingParams::default(),
                layerstack,
                0,
                nnue_format::LayerStackHead::SplitSkip,
                crate::qat::QatMode::Off,
                None,
                BucketMode::ProgressKpAbs,
                FeatureSet::HalfKaHmMerged
                    .spec()
                    .with_threat_profile(ThreatProfile::CrossSide)
                    .with_ft_factorize(),
                1,
                None,
                None,
                std::slice::from_ref(&data),
                0,
                false,
                &LrSchedulerEnum::Constant(nnue_train::schedule::ConstantLR { value: 0.001 }),
                None,
            )
            .unwrap()
        };
        let read = |logger: &ExperimentLogger| {
            logger.write().unwrap();
            serde_json::from_str::<serde_json::Value>(
                &std::fs::read_to_string(logger.path()).unwrap(),
            )
            .unwrap()
        };
        let disabled = build(&[]);
        let json = read(&disabled);
        assert!(json["params"].get("ft_grad_keep").is_none());
        assert_eq!(
            disabled.recipe_fingerprint(),
            build(&["--ft-grad-keep", "1"]).recipe_fingerprint()
        );
        let sampled = build(&["--ft-grad-keep", "0.5"]);
        assert_eq!(read(&sampled)["params"]["ft_grad_keep"], 0.5);
        assert_ne!(disabled.recipe_fingerprint(), sampled.recipe_fingerprint());
        for (flag, key) in [
            ("--l1-skip-zero-shared", "l1_skip_zero_shared"),
            ("--ft-grad-keep-norm-in-post", "ft_grad_keep_norm_in_post"),
            ("--batch-dense-optimizer", "batch_dense_optimizer"),
            ("--l1-grad-from-levels", "l1_grad_from_levels"),
            ("--fuse-ft-forward-post", "fuse_ft_forward_post"),
            ("--fuse-layerstack-tail", "fuse_layerstack_tail"),
        ] {
            assert!(json["params"].get(key).is_none());
            let enabled = build(&[flag]);
            assert_eq!(read(&enabled)["params"][key], true);
            assert_ne!(disabled.recipe_fingerprint(), enabled.recipe_fingerprint());
        }
        for (flag, key, off, on) in [
            ("--ft-dense-rows", "ft_dense_rows", "0", "256"),
            ("--ft-update-interval", "ft_update_interval", "1", "3"),
        ] {
            assert!(json["params"].get(key).is_none());
            let explicit_off = build(&[flag, off]);
            assert!(read(&explicit_off)["params"].get(key).is_none());
            assert_eq!(
                disabled.recipe_fingerprint(),
                explicit_off.recipe_fingerprint()
            );
            let enabled = build(&[flag, on]);
            assert_eq!(read(&enabled)["params"][key].to_string(), on);
            assert_ne!(disabled.recipe_fingerprint(), enabled.recipe_fingerprint());
        }
        assert_eq!(json["params"]["beta1"].as_f64().unwrap() as f32, 0.99_f32);
        assert!(json["params"].get("lookahead_init").is_none());
        for mode in ["zero", "fast"] {
            let logger = build(&["--lookahead-init", mode]);
            assert_eq!(read(&logger)["params"]["lookahead_init"], mode);
            assert_eq!(disabled.recipe_fingerprint(), logger.recipe_fingerprint());
        }
        let explicit_beta1 = build(&["--beta1", "0.99"]);
        let beta1 = build(&["--beta1", "0.9"]);
        assert_eq!(
            read(&beta1)["params"]["beta1"].as_f64().unwrap() as f32,
            0.9_f32
        );
        assert_eq!(
            disabled.recipe_fingerprint(),
            explicit_beta1.recipe_fingerprint()
        );
        assert_ne!(disabled.recipe_fingerprint(), beta1.recipe_fingerprint());
        assert!(json["params"].get("ft_weight_clamp_i8").is_none());
        assert!(json["params"].get("threat_weight_clamp_i8").is_none());
        assert!(json["params"].get("ft_weight_clamp_i8_interval").is_none());

        assert!(json["params"].get("ft_qa").is_none());
        let explicit_default = build(&["--ft-qa", "127"]);
        let fine = build(&["--ft-qa", "255"]);
        assert_eq!(read(&fine)["params"]["ft_qa"], 255);
        assert_eq!(
            disabled.recipe_fingerprint(),
            explicit_default.recipe_fingerprint()
        );
        assert_ne!(disabled.recipe_fingerprint(), fine.recipe_fingerprint());

        assert!(json["params"].get("init_preset").is_none());
        let bias = build(&["--init-ft-bias", "const:0.1"]);
        assert_eq!(read(&bias)["params"]["init_preset"], "overrides: ft_bias");
        assert_eq!(disabled.recipe_fingerprint(), bias.recipe_fingerprint());

        assert!(!parse(&[]).ft_weight_qat);
        assert!(json["params"].get("ft_weight_qat").is_none());
        assert!(parse(&["--ft-weight-qat"]).ft_weight_qat);
        let qat = build(&["--ft-weight-qat"]);
        assert_eq!(read(&qat)["params"]["ft_weight_qat"], true);
        assert_ne!(disabled.recipe_fingerprint(), qat.recipe_fingerprint());
        assert!(read(&qat)["params"].get("ft_i8_clamp").is_none());
        let scaled = build(&["--ft-weight-qat", "--ft-qa", "255"]);
        let packed = build(&["--ft-weight-qat", "--ft-qa", "255", "--ft-i8-clamp"]);
        assert_eq!(read(&packed)["params"]["ft_i8_clamp"], true);
        assert_ne!(scaled.recipe_fingerprint(), packed.recipe_fingerprint());
        let delayed = build(&["--ft-weight-qat", "--ft-weight-qat-start-sb", "10"]);
        assert_eq!(read(&delayed)["params"]["ft_weight_qat_start_sb"], 10);
        assert!(read(&qat)["params"].get("ft_weight_qat_start_sb").is_none());
        assert_ne!(qat.recipe_fingerprint(), delayed.recipe_fingerprint());

        let default_interval = build(&["--ft-weight-clamp-i8"]);
        let json = read(&default_interval);
        assert_eq!(json["params"]["ft_weight_clamp_i8"], true);
        assert_eq!(json["params"]["ft_weight_clamp_i8_interval"], 0);
        assert!(json["params"].get("threat_weight_clamp_i8").is_none());
        assert!(json["params"].get("save_rate").is_none());

        let threat_only = build(&["--threat-weight-clamp-i8"]);
        let json = read(&threat_only);
        assert_eq!(json["params"]["threat_weight_clamp_i8"], true);
        assert!(json["params"].get("ft_weight_clamp_i8").is_none());
        assert_eq!(json["params"]["ft_weight_clamp_i8_interval"], 0);
        assert_ne!(
            threat_only.recipe_fingerprint(),
            disabled.recipe_fingerprint()
        );
        assert_ne!(
            threat_only.recipe_fingerprint(),
            default_interval.recipe_fingerprint()
        );

        let both = build(&["--ft-weight-clamp-i8", "--threat-weight-clamp-i8"]);
        let json = read(&both);
        assert_eq!(json["params"]["threat_weight_clamp_i8"], true);
        assert_eq!(json["params"]["ft_weight_clamp_i8"], true);
        assert_eq!(json["params"]["ft_weight_clamp_i8_interval"], 0);
        assert_ne!(both.recipe_fingerprint(), threat_only.recipe_fingerprint());

        let explicit = build(&[
            "--ft-weight-clamp-i8",
            "--ft-weight-clamp-i8-interval",
            "42",
        ]);
        let json = read(&explicit);
        assert_eq!(json["params"]["ft_weight_clamp_i8"], true);
        assert_eq!(json["params"]["ft_weight_clamp_i8_interval"], 42);
        let different_save_rate = build(&[
            "--ft-weight-clamp-i8",
            "--ft-weight-clamp-i8-interval",
            "42",
            "--save-rate",
            "100",
            "--latest-checkpoint-rate",
            "5",
        ]);
        let json = read(&different_save_rate);
        assert!(json["params"].get("save_rate").is_none());
        assert!(json["params"].get("latest_checkpoint_rate").is_none());
        assert_eq!(
            explicit.recipe_fingerprint(),
            different_save_rate.recipe_fingerprint()
        );
        assert_ne!(
            disabled.recipe_fingerprint(),
            default_interval.recipe_fingerprint()
        );
        assert_ne!(
            default_interval.recipe_fingerprint(),
            explicit.recipe_fingerprint()
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// `results.fv_scale` は builder に渡された実効値 (trainer が export に使う値) を
    /// 記録する。CLI の `--scale` から再計算すると `--init-from` で入力 `.bin` の値を
    /// 引き継いだ場合に export と食い違うため、素通しであることを固定する。
    #[test]
    fn simple_logger_records_effective_fv_scale_not_cli_scale() {
        let dir = std::env::temp_dir().join(format!("tatara-fv-scale-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let data = dir.join("teacher.psv");
        std::fs::write(&data, [0u8; PSV_RECORD_BYTES as usize]).expect("write teacher");

        let out = dir.join("out");
        let mut argv = vec!["nnue-trainer"];
        let out_str = out.to_str().expect("utf8 path");
        argv.extend_from_slice(&["--scale", "600", "--output", out_str]);
        argv.push("simple");
        let cli = Cli::try_parse_from(argv).expect("cli parse");

        // CLI 由来値と実効値を意図的にずらす (`--init-from` で入力 `.bin` の値を
        // 引き継いだ状況に相当)。
        let cli_derived = nnue_format::simple_weights::simple_fv_scale(cli.scale);
        let effective = cli_derived + 14;
        assert_ne!(cli_derived, effective);

        let logger = build_experiment_logger_simple(
            &cli,
            SamplingParams::default(),
            SimpleId {
                feature_set: FeatureSet::HalfKp.spec(),
                activation: SimpleActivation::CReLU,
                ft_out: 256,
                l1_out: 32,
                l2_out: 32,
            },
            0,
            None,
            None,
            std::slice::from_ref(&data),
            256,
            true,
            false,
            false,
            false,
            false,
            &LrSchedulerEnum::Constant(nnue_train::schedule::ConstantLR { value: 0.001 }),
            effective,
        )
        .unwrap();
        logger.write().expect("write experiment.json");

        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(logger.path()).expect("read json"))
                .expect("parse json");
        assert_eq!(json["results"]["fv_scale"], serde_json::json!(effective));
        assert!(json["params"].get("init_seed").is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn init_from_run_logs_no_summary() {
        // `--init-from` は重みを上書きするので override 指定は実 weight に効かない。
        let cli = parse(&["--init-ft", "uniform:fanin", "--init-from", "base.bin"]);
        assert_eq!(init_summary_for_log(&cli), None);
    }

    /// per-group optimizer flag の検出 (`per_group_optim_flags` /
    /// `per_group_optim_overridden`)。既定 run では未指定、いずれか 1 つでも指定すると
    /// overridden になり、simple 経路の reject が指定 flag 名を特定できる。
    #[test]
    fn per_group_optim_flag_detection() {
        let cli = parse(&[]);
        assert!(!per_group_optim_overridden(&cli));
        assert!(per_group_optim_flags(&cli).iter().all(|(_, v)| v.is_none()));

        let cli = parse(&["--bias-weight-decay", "0"]);
        assert!(per_group_optim_overridden(&cli));
        let specified: Vec<&str> = per_group_optim_flags(&cli)
            .iter()
            .filter(|(_, v)| v.is_some())
            .map(|(name, _)| *name)
            .collect();
        assert_eq!(specified, ["--bias-weight-decay"]);

        let cli = parse(&[
            "--l1-shared-weight-decay",
            "0.4",
            "--ft-weight-decay",
            "0.1",
            "--dense-weight-decay",
            "0.2",
            "--bias-weight-decay",
            "0.3",
            "--ft-lr-mult",
            "1.5",
            "--dense-lr-mult",
            "2.0",
            "--bias-lr-mult",
            "0.5",
        ]);
        let values: Vec<f32> = per_group_optim_flags(&cli)
            .iter()
            .map(|(_, v)| v.expect("all flags set"))
            .collect();
        assert_eq!(values, [0.4, 0.1, 0.2, 0.3, 1.5, 2.0, 0.5]);
    }

    #[test]
    fn gpu_oom_error_lists_relevant_remedies() {
        // fp16-opt-state off + threat on: current 値を出し、全 remedy を提示。
        let m = gpu_oom_error(
            65536,
            false,
            false,
            false,
            "--ft-out",
            1536,
            OomFeatureConfig {
                threat_profile: Some("full"),
                effect_bucket_config: Some("off"),
            },
        )
        .to_string();
        assert!(m.contains("--ft-out=1536"));
        assert!(m.contains("threat-profile=full"));
        assert!(m.contains("add `--fp16-opt-state`"));
        assert!(m.contains("lower `--ft-out`"));
        assert!(m.contains("smaller `--threat-profile`"));
        assert!(m.contains("smaller `--batch-size`"));

        // fp16-opt-state 既に on + threat off (Simple): 該当しない remedy は省く。
        let m2 = gpu_oom_error(
            4096,
            true,
            false,
            true,
            "--l1",
            256,
            OomFeatureConfig::default(),
        )
        .to_string();
        assert!(m2.contains("--l1=256"));
        assert!(!m2.contains("add `--fp16-opt-state`"));
        assert!(!m2.contains("smaller `--threat-profile`"));
        assert!(m2.contains("lower `--l1`"));
        assert!(m2.contains("smaller `--batch-size`"));
    }

    fn producer(net_id: Option<&str>, fingerprint: Option<u64>) -> crate::ckpt::ResumeProducer {
        crate::ckpt::ResumeProducer {
            run_id: Some("run-a".to_string()),
            net_id: net_id.map(str::to_string),
            recipe_fingerprint: fingerprint,
        }
    }

    #[test]
    fn lineage_kind_follows_net_id_and_recipe() {
        let same = producer(Some("net-a"), Some(7));
        assert_eq!(
            resolve_lineage_kind(None, Some(&same), "net-a", 7),
            Some(LineageKind::Resume)
        );
        assert_eq!(
            resolve_lineage_kind(None, Some(&same), "net-b", 7),
            Some(LineageKind::Fork)
        );
        assert_eq!(
            resolve_lineage_kind(None, Some(&same), "net-a", 8),
            Some(LineageKind::Fork)
        );
    }

    #[test]
    fn lineage_kind_is_unknown_for_old_checkpoints_unless_requested() {
        let legacy = producer(None, None);
        assert_eq!(resolve_lineage_kind(None, Some(&legacy), "net-a", 7), None);
        assert_eq!(resolve_lineage_kind(None, None, "net-a", 7), None);
        assert_eq!(
            resolve_lineage_kind(
                Some(LineageKind::Fork),
                Some(&producer(Some("net-a"), Some(7))),
                "net-a",
                7
            ),
            Some(LineageKind::Fork)
        );
        assert_eq!(
            resolve_lineage_kind(Some(LineageKind::Resume), Some(&legacy), "net-a", 7),
            Some(LineageKind::Resume)
        );
    }

    #[test]
    fn lineage_kind_flag_requires_resume() {
        let argv = ["nnue-trainer", "--lineage-kind", "fork", "layerstack"];
        assert!(Cli::try_parse_from(argv).is_err());
        let cli = parse(&["--resume", "net-a-420.ckpt", "--lineage-kind", "fork"]);
        assert_eq!(cli.lineage_kind, Some(crate::cli::LineageKindArg::Fork));
    }
}

#[cfg(any(feature = "gpu", test))]
fn load_ft_source(
    path: &std::path::Path,
    feature_set: shogi_features::FeatureSetSpec,
    ft_out: usize,
    psqt_routing: Option<(BucketMode, usize)>,
) -> Result<LayerStackWeights, Box<dyn std::error::Error>> {
    use nnue_format::layerstack_weights::{read_layerstack_arch, stored_num_buckets};
    use std::io::{Read, Seek};
    let mut file = std::io::BufReader::new(nnue_train::artifact::open(path)?);
    let arch = read_layerstack_arch(&mut file)?;
    let affine_dims: Vec<usize> = arch
        .split("AffineTransform[")
        .skip(1)
        .map(|s| s.split("<-").next().unwrap().parse::<usize>())
        .collect::<Result<_, _>>()?;
    if affine_dims.len() != 3 {
        return Err("invalid LayerStack affine dimensions".into());
    }
    file.rewind()?;
    let mut header = vec![0; 16 + arch.len()];
    file.read_exact(&mut header)?;
    let buckets = stored_num_buckets(&header)?;
    file.rewind()?;
    let weights = LayerStackWeights::load_quantised_with_psqt(
        &mut file,
        feature_set,
        ft_out,
        affine_dims[2],
        affine_dims[1],
        buckets,
        psqt_routing.is_some(),
    )?;
    if let Some((target_mode, target_buckets)) = psqt_routing {
        let source_spec = weights.bucket_spec.ok_or(
            "--init-ft-only with --psqt requires ls_bucket= in the source net to verify PSQT routing",
        )?;
        if !matches!(target_mode, BucketMode::Spec(spec) if spec == source_spec)
            || target_buckets != weights.num_buckets
        {
            return Err(
                "--init-ft-only with --psqt requires matching bucket mode, count and spec".into(),
            );
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod ft_source_tests {
    use super::*;

    #[test]
    fn ft_source_reads_its_own_output_dimensions_and_bucket_count() {
        let spec = shogi_features::FeatureSet::HalfKp
            .spec()
            .with_threat_profile(shogi_features::ThreatProfile::CrossSide)
            .with_threat_width(2);
        let mut source = LayerStackWeights::zeroed(spec, 4, 6, 8, 3);
        source.bucket_spec = Some("ownking:2/3".parse().unwrap());
        source
            .ft_w
            .fill(16.0 / nnue_format::layerstack_weights::QA as f32);
        source
            .ft_b
            .fill(32.0 / nnue_format::layerstack_weights::QA as f32);
        let path =
            std::env::temp_dir().join(format!("tatara-ft-source-{}.bin", std::process::id()));
        source
            .save_quantised(&mut std::fs::File::create(&path).unwrap(), None)
            .unwrap();
        let loaded = load_ft_source(&path, spec, 4, None).unwrap();
        assert!(loaded.ft_w == source.ft_w);
        assert_eq!(loaded.ft_b, source.ft_b);
        assert_eq!(loaded.num_buckets, 3);
        assert_eq!(loaded.bucket_spec, source.bucket_spec);
        assert!(load_ft_source(&path, spec.with_threat_width(4), 4, None).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn ft_source_with_psqt_requires_verifiable_matching_routing() {
        let features = FeatureSet::HalfKp.spec();
        let mut source = LayerStackWeights::zeroed_with_psqt(features, 4, 4, 4, 9);
        let path = std::env::temp_dir().join(format!("tatara-ft-psqt-{}.bin", std::process::id()));
        let write_source = |source: &LayerStackWeights| {
            source
                .save_quantised(&mut std::fs::File::create(&path).unwrap(), None)
                .unwrap();
        };
        write_source(&source);
        let err = load_ft_source(&path, features, 4, Some((BucketMode::ProgressKpAbs, 9)))
            .err()
            .unwrap();
        assert!(err.to_string().contains("requires ls_bucket="), "{err}");

        let spec = "handmajor3+ownking:2/3".parse().unwrap();
        source.bucket_spec = Some(spec);
        write_source(&source);
        for target in [
            (BucketMode::KingRank9, 9),
            (
                BucketMode::Spec("handmajor3+oppking:2/3".parse().unwrap()),
                9,
            ),
            (BucketMode::Spec(spec), 8),
        ] {
            let err = load_ft_source(&path, features, 4, Some(target))
                .err()
                .unwrap();
            assert!(
                err.to_string()
                    .contains("matching bucket mode, count and spec"),
                "{err}"
            );
        }
        let loaded = load_ft_source(&path, features, 4, Some((BucketMode::Spec(spec), 9))).unwrap();
        assert_eq!(loaded.bucket_spec, source.bucket_spec);
        assert_eq!(loaded.psqt_w, source.psqt_w);
        std::fs::remove_file(path).unwrap();
    }
}
