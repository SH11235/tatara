//! 構造化実験ログ — 学習 run ごとに 1 件の experiment.json を書き出す。
//!
//! 学習 run の loss 軌跡・パラメータ・throughput を、人間可読の stdout と別に
//! 機械可読な JSON として残す。出力 1 ファイルはそのまま実験管理 Web アプリ
//! `nnue-lab` の取り込み口 (`ExperimentJsonV1` zod schema) に投入できる。
//!
//! 要点:
//!
//! - `nnue-lab` ExperimentJsonV1 の互換 superset。必須フィールド (`id` / `name`
//!   / `date` / `params.{lr,batch_size,superbatches}` / `history[]`) は常に
//!   schema どおりの型で出力する。補助回帰を有効にした run は
//!   `history[].king_aux` に回帰誤差と任意の勾配比を記録する。
//! - 1 run = 1 ファイル。crash 耐性は incremental write で得る:
//!   superbatch ごとに temp file + rename で全体を atomic に書き直すため、
//!   中断時も最後の書き込みが `status: "running"` の妥当な JSON として残る。
//!
//! [`ExperimentLogger`] が書き込み先 path と incremental な集約状態を保持し、
//! serialise 対象の本体 ([`ExperimentDoc`]) を更新しながら書き出す。

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// `nnue-lab` ExperimentJsonV1 と整合する schema 契約 version。producer (本
/// トレーナー) 自身の version は [`Generator::version`] が別に持つ。
///
/// version 2 は held-out validation メトリクスを optional フィールドとして含む:
/// `HistoryEntry::test_loss` / `test_accuracy`、`Results::best_test_loss`
/// (+ superbatch)、`Params::test_data` / `test_positions`。いずれも `--test-data`
/// 未指定の run では出力されない。
pub const SCHEMA_VERSION: u32 = 2;

// `results.fv_scale` はアーキと loss により異なるため、呼び出し側が実際に export
// する値を渡す。LayerStack の arch string で省略する場合は JSON でも省略する。

// =============================================================================
// serialise 対象の本体
// =============================================================================

/// experiment.json を書き出した producer の識別。
#[derive(Debug, Clone, Serialize)]
pub struct Generator {
    pub name: String,
    pub version: String,
}

impl Generator {
    /// 本トレーナーを表す `Generator` (`name = "tatara"`、version は crate
    /// version)。
    pub fn tatara() -> Self {
        Self {
            name: "tatara".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// resume した run が親 run の続きか、親から派生した別の実験か。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LineageKind {
    /// 同じ学習の続き (中断からの再開や、総 superbatch 数を延ばした継続)。
    Resume,
    /// 親の checkpoint から設定を変えて始めた別の実験。
    Fork,
}

/// resume した run が持つ、親 run / resume 元 checkpoint への参照。
#[derive(Debug, Clone, Serialize)]
pub struct Lineage {
    /// 親 run の experiment.json `id`。解決できない場合は省略する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// `--resume` で指定された raw checkpoint のファイル名。
    pub resumed_from_checkpoint: String,
    /// resume 元 checkpoint が表す完了 superbatch。
    pub resumed_from_superbatch: usize,
    /// 親の続きか派生か。`--lineage-kind` の指定、無ければ親 checkpoint の net id と
    /// レシピの指紋との比較で決める。親 checkpoint が指紋を持たない (version 10 以前)
    /// うえ指定も無ければ省略する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<LineageKind>,
}

/// レシピの指紋から除く params の key。resume で変わるのが当然の値 (総 superbatch 数・開始位置・
/// 重みの読み込み元・層の初期化 override) と、学習に使う局面・重み更新を変えない設定 (build・backend・スレッド数・
/// 外部の検証データとその WDL)。shuffle の窓サイズは既定 (`auto`) ではホストのメモリ量から
/// 決まり、同じ再開でも機械によって値が変わる一方、変わるのは窓の中の局面の順序だけなので除く。
/// LR schedule の表記は resume で checkpoint の horizon が復元されるので、同じレシピの続きなら
/// 変わらず、指紋に残す。`lr_gamma` / `lr_step` は効く schedule (step / drop) では表記に現れ、
/// それ以外では学習に効かないので除く。
const NON_RECIPE_PARAMS: &[&str] = &[
    "superbatches",
    "start_superbatch",
    "init_from",
    "init_ft_only",
    "init_preset",
    "lookahead_init",
    "trainer_build",
    "trainer_backend",
    "ft_pair_rows",
    "threads",
    "lr_gamma",
    "lr_step",
    "teacher_shuffle_buffer_mib",
    "test_data",
    "test_positions",
    "validation_wdl",
];

/// 学習のレシピ (params から `NON_RECIPE_PARAMS` を除いたものと教師データ名) の指紋。
/// resume 元 checkpoint に埋め込み、resume した run が同じレシピの続きかを判定するのに使う。
/// key を整列した JSON の FNV-1a 64 で、値は版をまたいで比較するので計算方法を変えない。
pub fn recipe_fingerprint(params: &Params, data_name: &str) -> u64 {
    let value = serde_json::to_value(params).expect("Params serializes to JSON");
    let mut recipe: std::collections::BTreeMap<String, serde_json::Value> = match value {
        serde_json::Value::Object(map) => map
            .into_iter()
            .filter(|(key, _)| !NON_RECIPE_PARAMS.contains(&key.as_str()))
            .collect(),
        _ => std::collections::BTreeMap::new(),
    };
    // beta1 を記録していなかった run の指紋と揃えるため、種別の既定値と同じ beta1 は
    // 指紋に含めない。
    let default_beta1 =
        crate::optimizer::OptimizerKind::parse(&params.optimizer).map(|k| k.default_beta1());
    if default_beta1 == Some(params.beta1) {
        recipe.remove("beta1");
    }
    for (key, value) in [
        (
            "king_relative_virtual_lr_mult",
            params.king_relative_virtual_lr_mult,
        ),
        (
            "king_region_virtual_lr_mult",
            params.king_region_virtual_lr_mult,
        ),
    ] {
        if value == Some(1.0) {
            recipe.remove(key);
        }
    }
    // Checkpoints without the flag must have the same fingerprint as an explicit false.
    if !params.threat_defended {
        recipe.remove("threat_defended");
    }
    recipe.insert(
        "data".to_string(),
        serde_json::Value::String(data_name.to_string()),
    );
    // WDL の taper / cycle は、horizon (`wdl_schedule_superbatch`) を指定しなければ総 superbatch
    // 数を終端に使う。その場合は総 superbatch 数を延ばすと同じ superbatch の WDL が変わるので、
    // 終端として指紋に含める。
    let wdl_scheduled =
        params.start_wdl.is_some() || params.end_wdl.is_some() || params.wdl_cycle_delta.is_some();
    if wdl_scheduled && params.wdl_schedule_superbatch.is_none() {
        recipe.insert(
            "wdl_horizon".to_string(),
            serde_json::Value::from(params.superbatches),
        );
    }
    let canonical = serde_json::to_string(&recipe).expect("recipe serializes to JSON");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in canonical.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Additional teacher basename and its expected fraction of training positions.
#[derive(Debug, Clone, Serialize)]
pub struct MixDataParam {
    pub name: String,
    pub rate: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_drop_abs: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_clamp_abs: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dual_label_psv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_override: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SamplingParams {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    tree_sample_eval_only: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    sampling: Option<serde_json::Value>,
}

impl SamplingParams {
    pub fn new(tree_sample_eval_only: bool, mut sampling: crate::sampling::Sampling) -> Self {
        if !tree_sample_eval_only {
            sampling.tree_sample_accept = 1.0;
        }
        if let Some(crate::sampling::KeepBucket::ProgressKpAbs { progress_coeff, .. }) =
            &mut sampling.keep_bucket
            && let Some(name) = progress_coeff.file_name()
        {
            *progress_coeff = name.into();
        }
        Self {
            tree_sample_eval_only,
            sampling: (!sampling.is_default()).then(|| sampling.settings(tree_sample_eval_only)),
        }
    }

    pub fn with_prepared_keep_bucket(
        tree_sample_eval_only: bool,
        sampling: crate::sampling::Sampling,
        prepared: Option<&crate::sampling::PreparedKeepBucket>,
    ) -> Self {
        let mut params = Self::new(tree_sample_eval_only, sampling);
        if let Some(identity) = prepared.and_then(|bucket| bucket.identity.get("progress_coeff"))
            && let Some(settings) = &mut params.sampling
        {
            settings["keep_bucket"]["progress_coeff_identity"] = identity.clone();
        }
        params
    }
}

/// 学習の速さのために計算の順序や精度、更新の頻度を変えるオプション。すべて無効が既定で、
/// 無効な項目は記録に現れない。
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct SpeedOptions {
    /// dense QAT で共有 L1 重みが 0 の step で、その内積を計算しない。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub l1_skip_zero_shared: bool,
    /// 局面を選ぶ勾配の大きさを、FT 活性の勾配を書く kernel の中で求める。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ft_grad_keep_norm_in_post: bool,
    /// FT 以外の重みとバイアスの更新を 1 組の kernel でまとめて行う。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub batch_dense_optimizer: bool,
    /// L1 重みの勾配を、入力の小数の写しではなく 0..=127 の整数の入力から求める。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub l1_grad_from_levels: bool,
    /// FT の forward と、その活性から L1 の入力を作る計算を 1 つの kernel で行う。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fuse_ft_forward_post: bool,
    /// L1 の出力から L1 の勾配までを 1 つの kernel で計算する。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub fuse_layerstack_tail: bool,
    /// 行列積で勾配を求める、出現の多い FT 行の数。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_dense_rows: Option<usize>,
    /// FT の重みを、この step 数ごとに勾配の和でまとめて更新する。計算の順序や精度だけを
    /// 変える他の項目と違い、学習の結果が変わる。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_update_interval: Option<u64>,
}

/// 学習パラメータ。`nnue-lab` が index する key (`architecture` / `lr` 等) と、
/// 本リポ固有の knob (`loss_kind` / `ft_fp16` 等) を flat に並べる。flat 配置は
/// `nnue-lab` のパラメータ差分表が run 間で比較できるようにするため。
#[derive(Debug, Clone, Serialize)]
pub struct Params {
    pub qat: String,
    /// Build provenance, independent of recipe and runtime working directory.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trainer_build: Option<TrainerBuild>,
    /// Backend selected for this run; parity builds can select either kernel implementation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trainer_backend: Option<String>,

    pub architecture: String,
    /// 入力 feature set の canonical 名 (`halfka-hm-merged` 等)。
    pub feature_set: String,
    /// 入力 feature 総次元 `ft_in` (feature set ごとに異なる)。export 形状の
    /// base 値で、FT factorizer の仮想行は含めない。
    pub ft_in: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threat_width: Option<usize>,
    /// Whether CrossSide Threat rows are split by target defense.
    #[serde(default)]
    pub threat_defended: bool,
    /// FT factorizer (学習時仮想特徴) を有効にした run なら `Some(true)`。
    /// 無効の run では省略 (factorizer 以前の run の JSON と同形)。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_factorize: Option<bool>,
    /// Enables shared-delta parameterization for LayerStack L2/L3. L1 already
    /// has a shared term in the base architecture and is therefore not represented here.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stack_shared_delta: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_pair_rows: Option<usize>,
    /// FT 出力次元 (per-perspective)。入力次元ではない点に注意。
    pub l0: usize,
    pub l1: usize,
    pub l2: usize,
    /// output bucket 数。bucket を持たないアーキ (Simple 等) では未指定。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_buckets: Option<usize>,
    pub optimizer: String,
    /// optimizer に渡した beta1 (`--beta1` か種別の既定値)。記録の無い古い
    /// experiment.json は種別の既定値で学習している。
    pub beta1: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookahead_init: Option<String>,
    /// bucket mode の canonical 名 (`progresskpabs` 等)。bucket 無しアーキでは未指定。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bucket_mode: Option<String>,
    /// per-perspective 活性化の canonical 名 (`crelu` / `screlu`)。LayerStack のように
    /// 活性化を struct に持たないアーキでは未指定。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation: Option<String>,
    /// progress 係数ファイルの basename。未指定なら省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_coeff: Option<String>,
    pub lr: f32,
    pub lr_gamma: f32,
    pub lr_step: usize,
    /// 実効 LR スケジュールの説明 (`--lr-schedule` 選択と解決済みパラメータ)。
    /// `lr` / `lr_gamma` / `lr_step` は step スケジュール用の生 flag 値で、
    /// 他スケジュールでは未使用なため、再現に必要な実効形をここに残す。
    pub lr_schedule: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qat_warmup_steps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr_total_steps: Option<u64>,
    pub batch_size: usize,
    pub batches_per_superbatch: usize,
    pub superbatches: usize,
    pub start_superbatch: usize,
    /// constant WDL lambda。`--start-wdl` / `--end-wdl` による linear taper 時は
    /// scheduler に使われず、taper の値は `start_wdl` / `end_wdl` 側に入る。
    pub wdl: f32,
    /// linear WDL taper の始点 / 終点。`--start-wdl` / `--end-wdl` 指定時のみ
    /// `Some` で、constant lambda (`--wdl`) の run では省略する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_wdl: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_wdl: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wdl_cycle_delta: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wdl_cycle_warmup_pct: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wdl_schedule_superbatch: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_wdl: Option<f32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub wdl_ignore_draws: bool,
    #[serde(skip_serializing_if = "crate::wdl_jitter::WdlJitter::is_disabled")]
    pub wdl_jitter: crate::wdl_jitter::WdlJitter,
    pub scale: f32,
    pub weight_decay: f32,
    /// optimizer の param-group (ft / dense / bias) ごとの有効 weight_decay と
    /// lr_mult。per-group override flag を一つでも指定した run でのみ 6 値すべてを
    /// `Some` で記録し、全未指定の既定 run では省略する (大域 `weight_decay` と
    /// lr_mult=1.0 が全 group に適用され、`weight_decay` フィールドで足りるため)。
    /// `ft` は入力側重み、`dense` は全結合層の重み、`bias` は全 bias。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_weight_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_weight_clamp_i8: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_grad_keep: Option<f32>,
    #[serde(flatten)]
    pub speed: SpeedOptions,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_weight_qat: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_i8_clamp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_weight_qat_start_sb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_qa: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threat_weight_clamp_i8: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_weight_clamp_i8_interval: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_weight_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias_weight_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_lr_mult: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_lr_mult: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias_lr_mult: Option<f32>,
    /// Explicit learning-rate multiplier for the weights of the first dense layer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub l1_lr_mult: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub l1_shared_weight_decay: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adam_bias_correction: Option<bool>,
    /// Explicit multiplier on the FT learning rate for real piece rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_piece_lr_mult: Option<f32>,
    /// Explicit multiplier on the FT learning rate for real Threat rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threat_lr_mult: Option<f32>,
    /// `true` when the shared Threat square rows are trained; omitted otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threat_square_factorize: Option<bool>,
    /// `true` when the shared king-region piece rows are trained.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_region_factorize: Option<bool>,
    /// Weight of the training-only king targets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_aux_weight: Option<f32>,
    /// Share piece rows by offset from each perspective king.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_relative_factorize: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_relative_virtual_lr_mult: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_region_virtual_lr_mult: Option<f32>,
    /// Effective learning-rate multiplier of the Threat square rows (with the factorization only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threat_square_virtual_lr_mult: Option<f32>,
    /// Explicit learning-rate multiplier of the threat-pair virtual rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threat_pair_virtual_lr_mult: Option<f32>,
    /// norm loss (per-weight-group L2-norm 正則化) の強度係数。`--norm-loss` 有効時
    /// のみ `Some(factor)`、無効な run では省略する (`--norm-loss-factor`)。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norm_loss_factor: Option<f32>,
    pub qa: i32,
    pub qb: i32,
    /// `"sigmoid"` または `"wrm"`。
    pub loss_kind: String,
    /// WRM loss の sigmoid パラメータ。`loss_kind == "wrm"` のときのみ `Some`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_in_scaling: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_in_offset: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_nnue2score: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_target_offset: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_target_scaling: Option<f32>,
    /// WRM loss の nnue-pytorch 一般化パラメータ (`--loss-pow-exp` /
    /// `--loss-qp-asymmetry` / `--loss-weight-boost-w1` / `-w2`)。`loss_kind ==
    /// "wrm"` のときのみ `Some`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_pow_exp: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_qp_asymmetry: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_weight_boost_w1: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wrm_weight_boost_w2: Option<f32>,
    /// `|score| >= score_drop_abs` の局面を loss から除外する閾値。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_drop_abs: Option<i32>,
    #[serde(flatten)]
    pub sampling: SamplingParams,
    /// drop を生き残った局面の score を `[-c, c]` に飽和させる閾値。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_clamp_abs: Option<i32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mix_data: Vec<MixDataParam>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mix_seed: Option<u64>,
    /// `--score-override` の入力ファイル basename。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_override: Option<String>,
    /// `--score-override-mask` の入力ファイル basename。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_override_mask: Option<String>,
    /// `--skip-mask` の basename・サイズ・ファイル全体の SHA-256。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skip_mask: Option<serde_json::Value>,
    /// PSV record 内の DL score 選択方式 (`all` / `gated`)。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dual_label_psv: Option<String>,
    /// `--init-from` の入力ファイル basename (pretrained start)。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub init_from: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub init_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub freeze_ft: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub init_ft_only: bool,
    /// 重み初期化の override 要約 (`--init-{ft,l1,l1-shared,l2,l3}` で差し替えた層名)。
    /// override の無い既定の run では省略する。field 名は experiment.json schema
    /// 互換のため従来どおり `init_preset`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub init_preset: Option<String>,
    /// held-out validation 用ファイルの basename (`--test-data`)。未指定なら省略。
    /// `--test-tail-positions` 経路では同 file (= training PSV) の末尾を holdout
    /// にするためここではなく `test_tail_positions` 側に N が入る。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_data: Option<String>,
    /// held-out validation の検証局面数の上限 (`--test-positions` の要求値)。
    /// 実際の評価数は上限内の使用可能な局面数を 16 の倍数に切り下げた値で、
    /// 学習 batch の大きさに依存しない。
    /// `--test-data` または `--test-tail-positions` と `--test-positions` を指定した
    /// ときだけ `Some`。省略した run は held-out source の全局面を評価する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_positions: Option<usize>,
    /// `--test-tail-positions` の値 (training PSV 末尾を holdout に分離する局面数)。
    /// 同 file 内 holdout 経路でのみ `Some`、外部 file holdout (`--test-data`) と
    /// holdout 無しでは省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_tail_positions: Option<u64>,
    pub tf32: bool,
    pub ft_fp16: bool,
    pub ft_fp16_out: bool,
    pub fp16_opt_state: bool,
    pub teacher_shuffle_buffer_mib: usize,
    pub teacher_shuffle: bool,
    pub teacher_shuffle_seed: u64,
    pub threads: usize,
}

/// 教師データの情報。`positions` は **training に使える局面数**
/// (`--test-tail-positions N` 指定時は file 中の生 record 数から N を引いた値)。
/// `total_positions` は実際に学習に流した総局面数 (training 範囲を pass 回数倍)。
#[derive(Debug, Clone, Serialize)]
pub struct DataInfo {
    /// 教師データファイルの basename。
    pub name: String,
    /// 教師データのうち training に使える局面数。`--test-tail-positions N`
    /// で末尾 N を holdout に切り出す場合、ここは raw 局面数 − N (= training
    /// range の長さ)。`dataset_passes` の分母として使われる。
    pub positions: u64,
    /// 学習で消費した局面数 (superbatch ごとに加算)。
    pub total_positions: u64,
    /// `total_positions / positions` (= データセット通過回数)。
    pub dataset_passes: f64,
}

/// run 全体の集約結果。
#[derive(Debug, Clone, Serialize)]
pub struct Results {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_ft_pair_rows: Option<usize>,
    /// In-check exclusions after reader sampling per teacher, including prefetch and rereads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_in_check: Option<Vec<u64>>,
    /// Cumulative bitmap exclusions per teacher, including prefetch and epoch rereads.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_by_mask: Option<Vec<u64>>,
    pub training_time_seconds: u64,
    pub fv_scale: Option<i32>,
    /// `control.json` で適用された実効終了 superbatch。control 未適用なら省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_superbatches: Option<usize>,
    /// 最小 loss と、それを記録した superbatch。1 点も記録されていなければ省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_loss_superbatch: Option<usize>,
    /// 最小の held-out `test_loss` と、それを記録した superbatch。held-out
    /// validation が一度も走らなかった (`--test-data` 未指定) 場合は省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_test_loss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub best_test_loss_superbatch: Option<usize>,
    /// run 全体の平均 throughput (consumed positions / wall time)。
    pub mean_pos_per_sec: u64,
    /// run が error で中断されたか (`mark_interrupted` 済か)。
    pub interrupted: bool,
    /// Failure details; absent for successful or externally interrupted runs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct KingAuxMetrics {
    pub attacked_squares_mse: f64,
    pub escape_squares_mse: f64,
    pub declaration_points_mse: f64,
    pub mse: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gradient: Option<KingAuxGradientRatios>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct KingAuxGradientRatios {
    pub ft_weight_ratio: Option<f64>,
    pub ft_bias_ratio: Option<f64>,
}

/// superbatch 1 点分の training loss と、有効時の held-out validation メトリクス。
#[derive(Debug, Clone, Serialize)]
pub struct HistoryEntry {
    pub superbatch: usize,
    pub loss: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub king_aux: Option<KingAuxMetrics>,
    /// held-out 検証データ上の平均 loss。`--test-data` 指定時のみ `Some`。
    /// 非有限値 (発散) は JSON 数値に表せないため `None` として記録する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_loss: Option<f64>,
    /// held-out 検証データ上の sign-agreement accuracy (`[0, 1]`、引き分け除外)。
    /// `--test-data` 指定時のみ `Some`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test_accuracy: Option<f64>,
}

/// Compiler and source information embedded in the trainer executable.
/// A null dirty state means Git status could not be determined.
#[derive(Debug, Clone, Serialize)]
pub struct TrainerBuild {
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    pub backend: String,
    pub rustc: String,
    pub target: String,
    pub profile: String,
    pub opt_level: String,
    pub debug: String,
}
/// experiment.json として serialise される本体。フィールドは `nnue-lab`
/// ExperimentJsonV1 の key 名と一致させる。
#[derive(Debug, Clone, Serialize)]
pub struct ExperimentDoc {
    pub schema_version: u32,
    pub generator: Generator,
    pub id: String,
    pub name: String,
    /// run 開始時刻 (ISO 8601 UTC)。
    pub date: String,
    /// `"running"` または `"completed"`。
    pub status: String,
    /// 直近の書き込み時刻 (ISO 8601 UTC)。
    pub last_updated_at: String,
    /// tatara の source revision。取得できなければ省略。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit: Option<String>,
    /// 起動時の引数を空白でつないだもの。引数の区切りは復元できないので、区切りが要るときは
    /// `command_args` を使う。
    pub command: String,
    /// 起動時の引数 (argv) をそのまま並べたもの。
    pub command_args: Vec<String>,
    /// `command_args` のうち、ファイルパスを値に取る引数 (`PathBuf` の引数) の値を含む位置。
    /// nnue-lab は公開時にこの位置の引数を伏せてコマンドを見せる。引数を解釈できず位置を
    /// 決められなかったときは省略し、nnue-lab はコマンドを丸ごと隠す。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command_path_args: Option<Vec<usize>>,
    /// resume した run のみ持つ。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lineage: Option<Lineage>,
    pub params: Params,
    pub data: DataInfo,
    pub results: Results,
    pub history: Vec<HistoryEntry>,
    /// run が書き出した checkpoint ファイル名の生成記録 (informational)。
    pub checkpoints: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub control_history: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<serde_json::Value>,
}

/// status 文字列。`nnue-lab` の enum が `running` / `completed` のみ受け付ける
/// ため、この 2 値だけ使う (error 中断は `status` は `running` のまま
/// [`Results::interrupted`] で表す)。
const STATUS_RUNNING: &str = "running";
const STATUS_COMPLETED: &str = "completed";

impl ExperimentDoc {
    /// run 開始時点の `ExperimentDoc` を組み立てる (`status = "running"`、
    /// `history` 空、`results` は 0 埋め)。`date` / `last_updated_at` は
    /// `start_epoch_secs` から導出する。
    ///
    /// `fv_scale` は **実際に export される NNUE の値**を渡すこと。experiment.json は
    /// 公開の実験トラッカーに投入され、利用者はこの値をエンジンの `FV_SCALE` に設定する
    /// ため、`.bin` の arch string と食い違うと誤った評価スケールで対局させることになる。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        name: String,
        start_epoch_secs: u64,
        commit: Option<String>,
        command_args: Vec<String>,
        command_path_args: Option<Vec<usize>>,
        lineage: Option<Lineage>,
        params: Params,
        data: DataInfo,
        fv_scale: Option<i32>,
    ) -> Self {
        let date = format_utc_iso(start_epoch_secs);
        Self {
            schema_version: SCHEMA_VERSION,
            generator: Generator::tatara(),
            id,
            name,
            last_updated_at: date.clone(),
            date,
            status: STATUS_RUNNING.to_string(),
            commit,
            command: command_args.join(" "),
            command_args,
            command_path_args,
            lineage,
            params,
            data,
            results: Results {
                skipped_in_check: None,
                effective_ft_pair_rows: None,
                skipped_by_mask: None,
                training_time_seconds: 0,
                fv_scale,
                target_superbatches: None,
                best_loss: None,
                best_loss_superbatch: None,
                best_test_loss: None,
                best_test_loss_superbatch: None,
                mean_pos_per_sec: 0,
                interrupted: false,
                failure_reason: None,
            },
            history: Vec::new(),
            checkpoints: Vec::new(),
            control_history: Vec::new(),
            stopped: None,
        }
    }
}

// =============================================================================
// ExperimentLogger — incremental write を駆動する
// =============================================================================

/// experiment.json の書き込み先 path と incremental な集約状態を保持し、
/// superbatch ごとに [`ExperimentDoc`] を更新して atomic に書き出す。
pub struct ExperimentLogger {
    doc: ExperimentDoc,
    path: PathBuf,
    /// これまでに消費した局面数 (`record_superbatch` で加算)。
    positions_trained: u64,
}

impl ExperimentLogger {
    pub fn record_ft_pairs(&mut self, count: usize) {
        self.doc.results.effective_ft_pair_rows = Some(count);
    }
    pub fn record_skipped_by_mask(&mut self, counts: Vec<u64>) {
        self.doc.results.skipped_by_mask = Some(counts);
    }

    pub fn record_skipped_in_check(&mut self, counts: Vec<u64>) {
        self.doc.results.skipped_in_check = Some(counts);
    }

    /// `path` に書き出すロガーを作る。`path` 末尾は run 一意なファイル名。
    pub fn new(path: PathBuf, doc: ExperimentDoc) -> Self {
        Self {
            doc,
            path,
            positions_trained: 0,
        }
    }

    /// run の `id` (= experiment.json `id`)。
    pub fn id(&self) -> &str {
        &self.doc.id
    }

    /// この run のレシピの指紋 ([`recipe_fingerprint`])。
    pub fn recipe_fingerprint(&self) -> u64 {
        recipe_fingerprint(&self.doc.params, &self.doc.data.name)
    }

    /// 書き込み先 path。
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn record_control(&mut self, sb: usize, target: Option<usize>, pause: bool) {
        self.doc.control_history.push(
            serde_json::json!({"superbatch": sb, "target_superbatches": target, "pause": pause}),
        );
    }

    pub fn record_stop(&mut self, sb: usize, pause: bool) {
        self.doc.stopped = Some(serde_json::json!({"superbatch": sb, "paused": pause}));
    }

    /// `control.json` で適用された実効終了 superbatch を記録する。
    pub fn set_target_superbatches(&mut self, target: usize) {
        self.doc.results.target_superbatches = Some(target);
        self.touch();
    }

    /// 1 superbatch 完了を記録する。`history` に 1 点追加し、`results` 集約値
    /// (`best_loss` / `best_test_loss` / `mean_pos_per_sec` /
    /// `training_time_seconds`) と `data.total_positions` / `data.dataset_passes`
    /// を更新する。
    /// 非有限な training loss は失敗として記録し、履歴と集約値には加えない。
    ///
    /// `elapsed_seconds` は run 開始からの経過秒 (wall time)。`test_loss` /
    /// `test_accuracy` は held-out validation を走らせた場合のメトリクス
    /// (`--test-data` 未指定なら `None`)。非有限な `test_loss` / `test_accuracy`
    /// は JSON 数値に表せないため `None` に落として記録する (発散シグナルは
    /// 呼び出し側が別途警告する)。
    pub fn record_superbatch(
        &mut self,
        superbatch: usize,
        mean_loss: f64,
        sb_positions: u64,
        elapsed_seconds: f64,
        test_metrics: (Option<f64>, Option<f64>),
        king_aux: Option<KingAuxMetrics>,
    ) {
        let (test_loss, test_accuracy) = test_metrics;
        if !mean_loss.is_finite() {
            self.mark_failed(
                format!("non-finite training loss at superbatch {superbatch}: {mean_loss}"),
                elapsed_seconds,
            );
            return;
        }
        self.positions_trained = self.positions_trained.saturating_add(sb_positions);
        // held-out メトリクスは非有限値を JSON に出せないため None に落とす
        // (0.0 だと best_test_loss を誤って更新するので 0.0 化はしない)。
        let test_loss = test_loss.filter(|v| v.is_finite());
        let test_accuracy = test_accuracy.filter(|v| v.is_finite());
        self.doc.history.push(HistoryEntry {
            superbatch,
            loss: mean_loss,
            king_aux,
            test_loss,
            test_accuracy,
        });

        if mean_loss.is_finite()
            && self
                .doc
                .results
                .best_loss
                .is_none_or(|best| mean_loss < best)
        {
            self.doc.results.best_loss = Some(mean_loss);
            self.doc.results.best_loss_superbatch = Some(superbatch);
        }

        if let Some(tl) = test_loss
            && self.doc.results.best_test_loss.is_none_or(|best| tl < best)
        {
            self.doc.results.best_test_loss = Some(tl);
            self.doc.results.best_test_loss_superbatch = Some(superbatch);
        }

        let elapsed = elapsed_seconds.max(0.0);
        self.doc.results.training_time_seconds = elapsed.round() as u64;
        self.doc.results.mean_pos_per_sec = if elapsed > 0.0 {
            (self.positions_trained as f64 / elapsed).round() as u64
        } else {
            0
        };
        self.doc.data.total_positions = self.positions_trained;
        self.doc.data.dataset_passes = if self.doc.data.positions > 0 {
            self.positions_trained as f64 / self.doc.data.positions as f64
        } else {
            0.0
        };
        self.touch();
    }

    /// checkpoint ファイル名を `checkpoints` の生成記録に追加する。
    pub fn note_checkpoint(&mut self, file_name: impl Into<String>) {
        self.doc.checkpoints.push(file_name.into());
    }

    /// run の正常終了を記録する (`status = "completed"`)。
    pub fn mark_finished(&mut self, elapsed_seconds: f64) {
        if self.doc.results.failure_reason.is_some() {
            return;
        }
        self.doc.status = STATUS_COMPLETED.to_string();
        self.doc.results.training_time_seconds = elapsed_seconds.max(0.0).round() as u64;
        self.touch();
    }

    /// run が error で中断されたことを記録する。`status` は `running` のまま
    /// 残し (`nnue-lab` enum 制約)、[`Results::interrupted`] を立てる。
    pub fn mark_interrupted(&mut self) {
        self.doc.results.interrupted = true;
        self.touch();
    }

    /// Keep the existing status vocabulary while preserving a diagnostic for a failed run.
    pub fn mark_failed(&mut self, reason: String, elapsed_seconds: f64) {
        self.doc.status = STATUS_RUNNING.to_string();
        self.doc.results.interrupted = true;
        self.doc.results.failure_reason = Some(reason);
        let elapsed = elapsed_seconds.max(0.0);
        self.doc.results.training_time_seconds = elapsed.round() as u64;
        self.doc.results.mean_pos_per_sec = if elapsed > 0.0 {
            (self.positions_trained as f64 / elapsed).round() as u64
        } else {
            0
        };
        self.touch();
    }

    /// 現在の [`ExperimentDoc`] を experiment.json に atomic に書き出す。
    ///
    /// 書き込みと同期が成功するまで既存の JSON を保持する。
    pub fn write(&self) -> io::Result<()> {
        crate::artifact::write_atomic(&self.path, |writer| {
            let context = |error| crate::artifact::path_error(&self.path, error);
            serde_json::to_writer_pretty(&mut *writer, &self.doc)
                .map_err(|error| context(error.into()))?;
            writer.write_all(b"\n").map_err(context)
        })
    }

    /// `last_updated_at` を現在時刻に更新する。
    fn touch(&mut self) {
        self.doc.last_updated_at = format_utc_iso(now_epoch_secs());
    }
}

// =============================================================================
// UTC 時刻フォーマット (chrono 非依存、host-only)
// =============================================================================

/// 現在の UNIX 時刻 (秒)。システム時刻が UNIX epoch より前なら 0。
pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// UNIX 時刻 (秒) を `YYYY-MM-DDTHH:MM:SSZ` (ISO 8601 UTC) に整形する。
/// `nnue-lab` zod の `.datetime()` が要求する形式。
pub fn format_utc_iso(epoch_secs: u64) -> String {
    let (y, mo, d, h, mi, s) = civil_from_epoch(epoch_secs);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}Z")
}

/// UNIX 時刻 (秒) を `YYYYMMDDtHHMMSSz` の compact 表記に整形する。run `id` の
/// 時刻成分に使う。
pub fn format_utc_compact(epoch_secs: u64) -> String {
    let (y, mo, d, h, mi, s) = civil_from_epoch(epoch_secs);
    format!("{y:04}{mo:02}{d:02}t{h:02}{mi:02}{s:02}z")
}

/// UNIX 時刻 (秒) を UTC の `(year, month, day, hour, minute, second)` に変換
/// する。日付部分は Howard Hinnant の `civil_from_days` アルゴリズム。
fn civil_from_epoch(epoch_secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = (rem / 3_600) as u32;
    let minute = ((rem % 3_600) / 60) as u32;
    let second = (rem % 60) as u32;

    // civil_from_days: 1970-01-01 を 0 日目とする日番号 → (year, month, day)。
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day, hour, minute, second)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `results.fv_scale` は呼び出し側が渡した値をそのまま記録する。固定値に戻すと
    /// simple (scale から導出) で `.bin` と食い違うため、素通しであることを守る。
    #[test]
    fn fv_scale_is_taken_from_caller() {
        let doc = sample_doc();
        assert_eq!(
            doc.results.fv_scale,
            Some(nnue_format::layerstack_weights::FV_SCALE)
        );

        let simple_fv_scale = nnue_format::simple_weights::simple_fv_scale(600.0);
        assert_ne!(simple_fv_scale, nnue_format::layerstack_weights::FV_SCALE);
        let doc = ExperimentDoc::new(
            "exp".to_string(),
            "exp".to_string(),
            1_747_000_000,
            None,
            vec!["nnue-train".to_string()],
            None,
            None,
            sample_params(),
            sample_data(),
            Some(simple_fv_scale),
        );
        assert_eq!(doc.results.fv_scale, Some(simple_fv_scale));

        let mut doc = sample_doc();
        doc.results.fv_scale = None;
        let results = serde_json::to_value(&doc.results).expect("serialise results");
        assert!(results.get("fv_scale").is_some());
        assert!(results["fv_scale"].is_null());
    }

    #[test]
    fn sampling_options_change_recipe_fingerprint() {
        let base = sample_params();
        let original = recipe_fingerprint(&base, "teacher.psv");
        let variants = [
            crate::sampling::Sampling {
                skip_in_check: true,
                ..Default::default()
            },
            crate::sampling::Sampling {
                keep_rate: 0.25,
                ..Default::default()
            },
            crate::sampling::Sampling {
                min_ply: Some(18),
                ..Default::default()
            },
            crate::sampling::Sampling {
                ply_keep_curve: vec![(0.0, 0.5)],
                ..Default::default()
            },
            crate::sampling::Sampling {
                bucket_keep_rates: Some(vec![1.0; 9]),
                ..Default::default()
            },
            crate::sampling::Sampling {
                skip_seed: 42,
                ..Default::default()
            },
        ];
        for sampling in variants {
            let mut params = base.clone();
            params.sampling = SamplingParams::new(false, sampling);
            assert_ne!(recipe_fingerprint(&params, "teacher.psv"), original);
        }
    }

    #[test]
    fn skip_mask_content_changes_recipe_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("skip.bin");
        let mut params = sample_params();
        let off = recipe_fingerprint(&params, "teacher.psv");
        std::fs::write(&path, [1, 0]).unwrap();
        params.skip_mask = Some(crate::loader_state::skip_mask_identity(&path).unwrap());
        let enabled = recipe_fingerprint(&params, "teacher.psv");
        assert_ne!(off, enabled);
        std::fs::write(&path, [2, 0]).unwrap();
        params.skip_mask = Some(crate::loader_state::skip_mask_identity(&path).unwrap());
        assert_ne!(recipe_fingerprint(&params, "teacher.psv"), enabled);
    }

    #[test]
    fn skip_mask_identity_covers_every_byte() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("skip.bin");
        let mut bytes = vec![0_u8; 64 * 1024];
        std::fs::write(&path, &bytes).unwrap();
        let before = crate::loader_state::skip_mask_identity(&path).unwrap();
        bytes[10_000] = 1;
        std::fs::write(&path, &bytes).unwrap();
        assert_ne!(
            crate::loader_state::skip_mask_identity(&path).unwrap(),
            before
        );
    }

    #[test]
    fn independent_sampling_params_fingerprint_the_loaded_coefficients() {
        use crate::sampling::{KeepBucket, Sampling};

        let root = tempfile::tempdir().unwrap();
        let progress_coeff = root.path().join("progress.bin");
        let mut bytes =
            vec![0; size_of::<f64>() * shogi_features::SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS];
        std::fs::write(&progress_coeff, &bytes).unwrap();
        let sampling = Sampling {
            keep_bucket: Some(KeepBucket::ProgressKpAbs {
                progress_coeff: progress_coeff.clone(),
                num_buckets: 8,
            }),
            bucket_keep_rates: Some(vec![0.5; 8]),
            ..Default::default()
        };
        let first = sampling.prepare_keep_bucket().unwrap();
        let first_identity = crate::artifact::artifact_bytes_identity(&bytes);
        bytes[..size_of::<f64>()].copy_from_slice(&1.0_f64.to_le_bytes());
        std::fs::write(&progress_coeff, &bytes).unwrap();
        let changed = sampling.prepare_keep_bucket().unwrap();

        let mut params = sample_params();
        params.sampling =
            SamplingParams::with_prepared_keep_bucket(false, sampling.clone(), first.as_ref());
        assert_eq!(
            serde_json::to_value(&params).unwrap()["sampling"]["keep_bucket"],
            serde_json::json!({
                "mode": "progresskpabs",
                "num_buckets": 8,
                "progress_coeff": "progress.bin",
                "progress_coeff_identity": first_identity,
            }),
        );
        let fingerprint = recipe_fingerprint(&params, "teacher.psv");
        params.sampling =
            SamplingParams::with_prepared_keep_bucket(false, sampling, changed.as_ref());
        assert_eq!(
            serde_json::to_value(&params).unwrap()["sampling"]["keep_bucket"]["progress_coeff_identity"],
            crate::artifact::artifact_bytes_identity(&bytes),
        );
        assert_ne!(fingerprint, recipe_fingerprint(&params, "teacher.psv"));
    }

    #[test]
    fn recipe_fingerprint_ignores_resume_and_environment_settings() {
        let base = sample_params();
        let fingerprint = recipe_fingerprint(&base, "teacher.psv");

        let mut extended = sample_params();
        extended.superbatches += 800;
        extended.start_superbatch = 421;
        extended.init_preset = Some("overrides: ft".to_string());
        extended.threads += 8;
        extended.trainer_backend = Some("native".to_string());
        extended.validation_wdl = Some(0.25);
        extended.teacher_shuffle_buffer_mib += 256;
        extended.lr_gamma = 0.5;
        extended.lr_step += 3;
        assert_eq!(recipe_fingerprint(&extended, "teacher.psv"), fingerprint);

        let mut schedule = sample_params();
        schedule.lr_schedule = "constant".to_string();
        assert_ne!(recipe_fingerprint(&schedule, "teacher.psv"), fingerprint);
        let mut steps = sample_params();
        steps.lr_total_steps = Some(100);
        assert_ne!(recipe_fingerprint(&steps, "teacher.psv"), fingerprint);
        assert_eq!(serde_json::to_value(&steps).unwrap()["lr_total_steps"], 100);
        assert!(
            serde_json::to_value(&base)
                .unwrap()
                .get("qat_warmup_steps")
                .is_none()
        );
        let mut warmup = sample_params();
        warmup.qat_warmup_steps = Some(100);
        assert_ne!(recipe_fingerprint(&warmup, "teacher.psv"), fingerprint);
        assert_eq!(
            serde_json::to_value(&warmup).unwrap()["qat_warmup_steps"],
            100
        );
        let mut holdout = sample_params();
        holdout.test_tail_positions = Some(10_000);
        assert_ne!(recipe_fingerprint(&holdout, "teacher.psv"), fingerprint);

        let mut changed = sample_params();
        changed.qat = "dense".to_string();
        assert_ne!(recipe_fingerprint(&changed, "teacher.psv"), fingerprint);
        let mut changed_lr = sample_params();
        changed_lr.lr *= 0.5;
        assert_ne!(recipe_fingerprint(&changed_lr, "teacher.psv"), fingerprint);
        assert_ne!(recipe_fingerprint(&base, "other.psv"), fingerprint);
    }

    #[test]
    fn optimizer_options_are_omitted_unless_requested_and_fingerprinted() {
        let base = sample_params();
        let value = serde_json::to_value(&base).unwrap();
        assert!(value.get("l1_shared_weight_decay").is_none());
        assert!(value.get("adam_bias_correction").is_none());
        let original = recipe_fingerprint(&base, "teacher.psv");
        let mut changed = base.clone();
        changed.l1_shared_weight_decay = Some(0.0);
        assert_ne!(recipe_fingerprint(&changed, "teacher.psv"), original);
        assert_eq!(
            serde_json::to_value(&changed).unwrap()["l1_shared_weight_decay"],
            0.0
        );
        let mut changed = base;
        changed.adam_bias_correction = Some(true);
        assert_ne!(recipe_fingerprint(&changed, "teacher.psv"), original);
        assert_eq!(
            serde_json::to_value(&changed).unwrap()["adam_bias_correction"],
            true
        );
    }

    #[test]
    fn l1_lr_mult_is_optional_and_changes_recipe_fingerprint() {
        let mut params = sample_params();
        params.dense_lr_mult = Some(2.0);
        assert!(
            serde_json::to_value(&params)
                .unwrap()
                .get("l1_lr_mult")
                .is_none()
        );
        let fallback = recipe_fingerprint(&params, "teacher.psv");

        params.l1_lr_mult = Some(1.0);
        assert_eq!(serde_json::to_value(&params).unwrap()["l1_lr_mult"], 1.0);
        let explicit = recipe_fingerprint(&params, "teacher.psv");
        assert_ne!(fallback, explicit);

        params.l1_lr_mult = Some(0.25);
        assert_ne!(explicit, recipe_fingerprint(&params, "teacher.psv"));
    }

    #[test]
    fn ft_row_lr_mults_are_optional_and_change_the_recipe_fingerprint() {
        let base = sample_params();
        let base_json = serde_json::to_value(&base).unwrap();
        let default_fingerprint = recipe_fingerprint(&base, "teacher.psv");
        for (key, set) in [
            (
                "ft_piece_lr_mult",
                (|p: &mut Params, mult| p.ft_piece_lr_mult = mult) as fn(&mut Params, Option<f32>),
            ),
            ("threat_lr_mult", |p: &mut Params, mult| {
                p.threat_lr_mult = mult
            }),
        ] {
            assert!(base_json.get(key).is_none());
            let mut params = base.clone();
            set(&mut params, Some(1.0));
            assert_eq!(serde_json::to_value(&params).unwrap()[key], 1.0);
            let explicit = recipe_fingerprint(&params, "teacher.psv");
            assert_ne!(default_fingerprint, explicit);

            set(&mut params, Some(0.0));
            assert_eq!(serde_json::to_value(&params).unwrap()[key], 0.0);
            assert_ne!(explicit, recipe_fingerprint(&params, "teacher.psv"));
        }
    }

    #[test]
    fn recipe_fingerprint_counts_the_superbatch_count_as_the_wdl_horizon() {
        let mut taper = sample_params();
        taper.start_wdl = Some(0.0);
        taper.end_wdl = Some(1.0);
        taper.wdl_schedule_superbatch = None;
        let fingerprint = recipe_fingerprint(&taper, "teacher.psv");
        let mut longer = taper.clone();
        longer.superbatches += 800;
        assert_ne!(recipe_fingerprint(&longer, "teacher.psv"), fingerprint);

        taper.wdl_schedule_superbatch = Some(400);
        longer.wdl_schedule_superbatch = Some(400);
        assert_eq!(
            recipe_fingerprint(&longer, "teacher.psv"),
            recipe_fingerprint(&taper, "teacher.psv")
        );
    }

    #[test]
    fn mixing_recipe_records_ordered_names_rates_and_seed() {
        let base = sample_params();
        let value = serde_json::to_value(&base).unwrap();
        assert!(value.get("mix_data").is_none());
        assert!(value.get("mix_seed").is_none());
        let mut mixed = base.clone();
        mixed.mix_data = vec![MixDataParam {
            name: "tree.psv".into(),
            rate: 0.03,
            score_drop_abs: None,
            score_clamp_abs: None,
            keep_rate: None,
            dual_label_psv: None,
            score_override: None,
        }];
        mixed.mix_seed = Some(0);
        let hash = recipe_fingerprint(&mixed, "main.psv");
        assert_ne!(hash, recipe_fingerprint(&base, "main.psv"));
        let value = serde_json::to_value(&mixed).unwrap();
        assert_eq!(
            value["mix_data"],
            serde_json::json!([{"name": "tree.psv", "rate": 0.03}])
        );
        assert_eq!(recipe_fingerprint(&base, "main.psv"), 0x4bf0_04b9_8bee_10a0);
        assert_eq!(hash, 0x08f6_75e6_1952_e498);
        let mut marked = mixed.clone();
        marked.sampling = SamplingParams::new(true, Default::default());
        let marked_hash = recipe_fingerprint(&marked, "main.psv");
        assert_eq!(marked_hash, 0xd781_420e_46d2_e7a1);
        marked.sampling = SamplingParams::new(
            true,
            crate::sampling::Sampling {
                tree_sample_accept: 0.25,
                ..Default::default()
            },
        );
        assert_eq!(
            serde_json::to_value(&marked).unwrap()["sampling"]["tree_sample_accept"],
            0.25
        );
        assert_ne!(recipe_fingerprint(&marked, "main.psv"), marked_hash);

        let mut overridden = mixed.clone();
        overridden.mix_data[0].keep_rate = Some(1.0);
        assert_eq!(
            serde_json::to_value(&overridden).unwrap()["mix_data"][0]["keep_rate"],
            1.0
        );
        assert_ne!(recipe_fingerprint(&overridden, "main.psv"), hash);

        for mode in ["all", "gated"] {
            let mut dual = mixed.clone();
            dual.mix_data[0].dual_label_psv = Some(mode.into());
            assert_eq!(
                serde_json::to_value(&dual).unwrap()["mix_data"][0]["dual_label_psv"],
                mode
            );
            assert_ne!(hash, recipe_fingerprint(&dual, "main.psv"));
        }
        for changed in 0..5 {
            let mut params = mixed.clone();
            match changed {
                0 => params.mix_data[0].name = "other.psv".into(),
                1 => params.mix_data[0].rate = 0.04,
                2 => params.mix_seed = Some(1),
                3 => params.mix_data[0].score_drop_abs = Some(1000),
                _ => params.mix_data[0].score_clamp_abs = Some(100),
            }
            assert_ne!(hash, recipe_fingerprint(&params, "main.psv"));
        }
    }

    #[test]
    fn threat_defended_is_recorded_and_changes_the_recipe_fingerprint() {
        let mut params = sample_params();
        let off = recipe_fingerprint(&params, "teacher.psv");
        assert_eq!(
            serde_json::to_value(&params).unwrap()["threat_defended"],
            false
        );
        params.threat_defended = true;
        assert_eq!(
            serde_json::to_value(&params).unwrap()["threat_defended"],
            true
        );
        assert_ne!(recipe_fingerprint(&params, "teacher.psv"), off);
    }

    /// 指紋は checkpoint に保存して版をまたいで比較するので、計算方法が変わったら検出する。
    #[test]
    fn recipe_fingerprint_is_stable() {
        assert_eq!(
            recipe_fingerprint(&sample_params(), "teacher.psv"),
            RECIPE_FINGERPRINT_PIN
        );
    }

    /// 既定値の beta1 は指紋に入らないので、beta1 を記録していなかった版の
    /// checkpoint と同じ指紋になる (`recipe_fingerprint_is_stable` の固定値が同じ根拠)。
    #[test]
    fn beta1_is_recorded_and_only_a_non_default_value_changes_the_recipe() {
        let base = sample_params();
        assert_eq!(
            serde_json::to_value(&base).unwrap()["beta1"],
            serde_json::json!(0.99_f32)
        );
        let original = recipe_fingerprint(&base, "teacher.psv");

        let mut overridden = base.clone();
        overridden.beta1 = 0.9;
        assert_ne!(recipe_fingerprint(&overridden, "teacher.psv"), original);

        let mut radam = base.clone();
        radam.optimizer = "radam".to_string();
        radam.beta1 = 0.9;
        let mut radam_overridden = radam.clone();
        radam_overridden.beta1 = 0.99;
        assert_ne!(
            recipe_fingerprint(&radam, "teacher.psv"),
            recipe_fingerprint(&radam_overridden, "teacher.psv")
        );
    }

    #[test]
    fn ft_qa_255_is_recorded_in_the_recipe() {
        let mut params = sample_params();
        assert!(
            serde_json::to_value(&params)
                .unwrap()
                .get("ft_qa")
                .is_none()
        );
        params.ft_qa = Some(255);
        assert_eq!(serde_json::to_value(&params).unwrap()["ft_qa"], 255);
        assert_ne!(
            recipe_fingerprint(&params, "teacher.psv"),
            RECIPE_FINGERPRINT_PIN
        );
    }

    #[test]
    fn init_seed_is_optional_and_changes_the_recipe_fingerprint() {
        let mut params = sample_params();
        assert!(
            serde_json::to_value(&params)
                .unwrap()
                .get("init_seed")
                .is_none()
        );
        params.init_seed = Some(0);
        let zero = recipe_fingerprint(&params, "teacher.psv");
        assert_ne!(zero, RECIPE_FINGERPRINT_PIN);
        params.init_seed = Some(u64::MAX);
        assert_ne!(recipe_fingerprint(&params, "teacher.psv"), zero);
        assert_eq!(
            serde_json::to_value(&params).unwrap()["init_seed"].as_u64(),
            Some(u64::MAX)
        );
    }

    #[test]
    fn lineage_kind_serializes_lowercase_and_is_omitted_when_unknown() {
        let lineage = |kind| Lineage {
            parent_id: None,
            resumed_from_checkpoint: "net-420.ckpt".to_string(),
            resumed_from_superbatch: 420,
            kind,
        };
        let json = serde_json::to_value(lineage(Some(LineageKind::Fork))).unwrap();
        assert_eq!(json["kind"], "fork");
        let json = serde_json::to_value(lineage(None)).unwrap();
        assert!(json.get("kind").is_none());
    }

    const RECIPE_FINGERPRINT_PIN: u64 = 9_919_731_180_111_153_735;

    fn sample_params() -> Params {
        Params {
            qat: "off".into(),
            trainer_build: None,
            trainer_backend: None,
            architecture: "LayerStack-1536-16-32-9bucket".to_string(),
            feature_set: "halfka-hm-merged".to_string(),
            threat_width: None,
            ft_in: 73_305,
            ft_factorize: None,
            stack_shared_delta: None,
            ft_pair_rows: None,
            l0: 1536,
            l1: 16,
            l2: 32,
            num_buckets: Some(9),
            optimizer: "ranger".to_string(),
            beta1: 0.99,
            lookahead_init: None,
            bucket_mode: Some("progresskpabs".to_string()),
            activation: None,
            progress_coeff: Some("progress.bin".to_string()),
            lr: 8.75e-4,
            lr_gamma: 0.995,
            lr_step: 1,
            qat_warmup_steps: None,
            lr_total_steps: None,
            lr_schedule: "start 0.000875 gamma 0.995 drop every 1 superbatches".to_string(),
            batch_size: 65_536,
            batches_per_superbatch: 6_104,
            superbatches: 400,
            start_superbatch: 1,
            wdl: 0.0,
            start_wdl: None,
            end_wdl: None,
            wdl_cycle_delta: None,
            wdl_cycle_warmup_pct: None,
            wdl_schedule_superbatch: None,
            validation_wdl: None,
            wdl_ignore_draws: false,
            wdl_jitter: Default::default(),
            scale: 290.0,
            weight_decay: 0.0,
            ft_weight_decay: None,
            ft_weight_clamp_i8: None,
            ft_grad_keep: None,
            speed: Default::default(),
            ft_weight_qat: None,
            ft_i8_clamp: None,
            ft_weight_qat_start_sb: None,
            ft_qa: None,
            threat_weight_clamp_i8: None,
            ft_weight_clamp_i8_interval: None,
            dense_weight_decay: None,
            bias_weight_decay: None,
            ft_lr_mult: None,
            dense_lr_mult: None,
            bias_lr_mult: None,
            l1_lr_mult: None,
            l1_shared_weight_decay: None,
            adam_bias_correction: None,
            ft_piece_lr_mult: None,
            threat_lr_mult: None,
            threat_square_factorize: None,
            king_region_factorize: None,
            king_aux_weight: None,
            king_relative_factorize: None,
            threat_defended: false,
            threat_square_virtual_lr_mult: None,
            king_relative_virtual_lr_mult: None,
            king_region_virtual_lr_mult: None,
            threat_pair_virtual_lr_mult: None,
            norm_loss_factor: None,
            qa: 127,
            qb: 64,
            loss_kind: "wrm".to_string(),
            wrm_in_scaling: Some(340.0),
            wrm_in_offset: Some(270.0),
            wrm_nnue2score: Some(600.0),
            wrm_target_offset: Some(270.0),
            wrm_target_scaling: Some(380.0),
            wrm_pow_exp: Some(2.0),
            wrm_qp_asymmetry: Some(0.0),
            wrm_weight_boost_w1: Some(0.0),
            wrm_weight_boost_w2: Some(0.5),
            score_drop_abs: None,
            sampling: Default::default(),
            score_clamp_abs: None,
            mix_data: Vec::new(),
            mix_seed: None,
            score_override: None,
            score_override_mask: None,
            skip_mask: None,
            dual_label_psv: None,
            init_from: None,
            init_seed: None,
            freeze_ft: false,
            init_ft_only: false,
            init_preset: None,
            test_data: None,
            test_positions: None,
            test_tail_positions: None,
            tf32: false,
            ft_fp16: true,
            ft_fp16_out: true,
            fp16_opt_state: false,
            teacher_shuffle_buffer_mib: 256,
            teacher_shuffle: true,
            teacher_shuffle_seed: 0,
            threads: 16,
        }
    }

    fn sample_data() -> DataInfo {
        DataInfo {
            name: "teacher.psv".to_string(),
            positions: 800_000_000,
            total_positions: 0,
            dataset_passes: 0.0,
        }
    }

    fn sample_doc() -> ExperimentDoc {
        ExperimentDoc::new(
            "rshogi-20260517t041530z".to_string(),
            "rshogi".to_string(),
            1_747_000_000,
            Some("7beb263".to_string()),
            vec![
                "nnue-train".to_string(),
                "--data".to_string(),
                "teacher.psv".to_string(),
            ],
            None,
            None,
            sample_params(),
            sample_data(),
            Some(nnue_format::layerstack_weights::FV_SCALE),
        )
    }

    #[test]
    fn command_keeps_argv_alongside_the_joined_string() {
        let argv = vec![
            "nnue-train".to_string(),
            "--data".to_string(),
            "/srv/teachers/private alice".to_string(),
        ];
        let doc = ExperimentDoc::new(
            "net-20260517t041530z".to_string(),
            "net".to_string(),
            1_747_000_000,
            None,
            argv.clone(),
            Some(vec![2]),
            None,
            sample_params(),
            sample_data(),
            None,
        );
        let json = serde_json::to_value(&doc).unwrap();
        assert_eq!(json["command_args"], serde_json::json!(argv));
        assert_eq!(json["command"], argv.join(" "));
        assert_eq!(json["command_path_args"], serde_json::json!([2]));

        let unknown = sample_doc();
        let json = serde_json::to_value(&unknown).unwrap();
        assert!(json.get("command_path_args").is_none());
    }

    #[test]
    fn civil_from_epoch_known_values() {
        // epoch 0 = 1970-01-01T00:00:00Z
        assert_eq!(civil_from_epoch(0), (1970, 1, 1, 0, 0, 0));
        // epoch 1_700_000_000 = 2023-11-14T22:13:20Z
        assert_eq!(civil_from_epoch(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    }

    #[test]
    fn format_utc_renders_iso_and_compact() {
        assert_eq!(format_utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_compact(1_700_000_000), "20231114t221320z");
    }

    #[test]
    fn ft_pair_rows_record_limit_and_effective_count() {
        let mut doc = sample_doc();
        let original = recipe_fingerprint(&doc.params, "teacher.psv");
        doc.params.ft_pair_rows = Some(0);
        assert_eq!(recipe_fingerprint(&doc.params, "teacher.psv"), original);
        doc.params.ft_pair_rows = Some(1000);
        let mut logger = ExperimentLogger::new(PathBuf::new(), doc);
        let recipe = logger.recipe_fingerprint();
        assert_eq!(recipe, original);
        logger.record_ft_pairs(900);
        let json = serde_json::to_value(&logger.doc).unwrap();
        assert_eq!(json["params"]["ft_pair_rows"], 1000);
        assert_eq!(json["results"]["effective_ft_pair_rows"], 900);
        assert_eq!(logger.recipe_fingerprint(), recipe);
    }

    #[test]
    fn new_doc_is_running_with_empty_history() {
        let doc = sample_doc();
        assert_eq!(doc.status, "running");
        assert_eq!(doc.schema_version, 2);
        assert!(doc.history.is_empty());
        // date は開始 epoch から ISO 8601 UTC で導出され、初期 last_updated_at と一致。
        assert_eq!(doc.date, format_utc_iso(1_747_000_000));
        assert_eq!(doc.date, doc.last_updated_at);
    }

    #[test]
    fn record_superbatch_updates_history_and_aggregates() {
        let mut logger = ExperimentLogger::new(PathBuf::from("/tmp/unused.json"), sample_doc());
        logger.record_superbatch(1, 0.04, 1_000_000, 10.0, (None, None), None);
        logger.record_superbatch(2, 0.03, 1_000_000, 20.0, (None, None), None);
        logger.record_superbatch(3, 0.035, 1_000_000, 30.0, (None, None), None);

        assert_eq!(logger.doc.history.len(), 3);
        assert_eq!(logger.doc.results.best_loss, Some(0.03));
        assert_eq!(logger.doc.results.best_loss_superbatch, Some(2));
        assert_eq!(logger.doc.data.total_positions, 3_000_000);
        // 3_000_000 positions / 30 s = 100_000 pos/s
        assert_eq!(logger.doc.results.mean_pos_per_sec, 100_000);
        // 3_000_000 consumed / 800_000_000 dataset
        assert!((logger.doc.data.dataset_passes - 0.00375).abs() < 1e-9);
    }

    #[test]
    fn non_finite_loss_records_failure_without_a_history_point() {
        for loss in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut logger = ExperimentLogger::new(PathBuf::from("unused.json"), sample_doc());
            logger.record_superbatch(1, 0.04, 1_000, 1.0, (None, None), None);
            logger.record_superbatch(2, loss, 1_000, 2.0, (None, None), None);
            logger.mark_finished(3.0);
            let value = serde_json::to_value(&logger.doc).unwrap();
            assert_eq!(value["status"], "running");
            assert_eq!(value["results"]["interrupted"], true);
            assert!(
                value["results"]["failure_reason"]
                    .as_str()
                    .unwrap()
                    .contains("superbatch 2")
            );
            assert_eq!(value["history"].as_array().unwrap().len(), 1);
            assert_eq!(value["history"][0]["loss"], 0.04);
            assert_eq!(value["results"]["best_loss"], 0.04);
            assert_eq!(value["results"]["training_time_seconds"], 2);
            assert_eq!(value["results"]["mean_pos_per_sec"], 500);
            assert_eq!(value["data"]["total_positions"], 1_000);
        }
    }

    #[test]
    fn record_superbatch_tracks_validation_metrics() {
        let mut logger = ExperimentLogger::new(PathBuf::from("/tmp/unused.json"), sample_doc());
        logger.record_superbatch(1, 0.04, 1_000, 1.0, (Some(0.05), Some(0.81)), None);
        logger.record_superbatch(2, 0.03, 1_000, 2.0, (Some(0.042), Some(0.84)), None);
        // 非有限な test_loss は None に落ち、history にも best_test_loss にも入らない。
        logger.record_superbatch(3, 0.02, 1_000, 3.0, (Some(f64::INFINITY), Some(0.9)), None);

        assert_eq!(logger.doc.history[0].test_loss, Some(0.05));
        assert_eq!(logger.doc.history[0].test_accuracy, Some(0.81));
        assert_eq!(logger.doc.history[2].test_loss, None);
        // best_test_loss は最小の有限 test_loss (sb2) を採る。
        assert_eq!(logger.doc.results.best_test_loss, Some(0.042));
        assert_eq!(logger.doc.results.best_test_loss_superbatch, Some(2));
    }

    #[test]
    fn validation_metrics_omitted_when_never_recorded() {
        // `--test-data` 無し相当: test_loss / test_accuracy を渡さない run。
        let mut logger = ExperimentLogger::new(PathBuf::from("/tmp/unused.json"), sample_doc());
        logger.record_superbatch(1, 0.04, 1_000, 1.0, (None, None), None);
        let v = serde_json::to_value(&logger.doc).expect("serialise");
        assert!(v["history"][0].get("test_loss").is_none());
        assert!(v["history"][0].get("test_accuracy").is_none());
        assert!(v["results"].get("best_test_loss").is_none());
    }

    #[test]
    fn mark_interrupted_keeps_running_status() {
        let mut logger = ExperimentLogger::new(PathBuf::from("/tmp/unused.json"), sample_doc());
        logger.record_superbatch(1, 0.04, 1_000, 1.0, (None, None), None);
        logger.mark_interrupted();
        // error 中断は status を "running" のまま、interrupted フラグで表す。
        assert_eq!(logger.doc.status, "running");
        assert!(logger.doc.results.interrupted);
    }

    #[test]
    fn write_produces_valid_json_and_is_idempotent_path() {
        let dir = std::env::temp_dir().join(format!("nnue-exp-test-{}", std::process::id()));
        let path = dir.join("experiments").join("rshogi-test.json");
        let mut logger = ExperimentLogger::new(path.clone(), sample_doc());
        logger.record_superbatch(1, 0.04, 1_000_000, 10.0, (Some(0.05), Some(0.8)), None);
        logger.note_checkpoint("rshogi-20.bin");
        logger.note_checkpoint("rshogi-20.ckpt");
        logger.mark_finished(12.0);
        logger.write().expect("write ok");

        let raw = std::fs::read_to_string(&path).expect("file exists");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        assert_eq!(v["schema_version"], 2);
        assert_eq!(v["status"], "completed");
        // held-out メトリクスを渡した superbatch は history に出る。
        assert_eq!(v["history"][0]["test_loss"], 0.05);
        assert_eq!(v["history"][0]["test_accuracy"], 0.8);
        assert_eq!(v["generator"]["name"], "tatara");
        assert_eq!(v["params"]["lr"], 0.000875);
        assert_eq!(v["history"][0]["superbatch"], 1);
        assert_eq!(v["checkpoints"][0], "rshogi-20.bin");
        assert_eq!(v["results"]["interrupted"], false);
        // 上書きでも有効な JSON のまま (incremental write を模す)。
        logger.write().expect("rewrite ok");
        let raw2 = std::fs::read_to_string(&path).expect("file still exists");
        serde_json::from_str::<serde_json::Value>(&raw2).expect("still valid json");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn experiment_json_records_decided_settings_and_fingerprints_them() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experiment.json");
        let mut doc = sample_doc();
        let base = recipe_fingerprint(&doc.params, "teacher.psv");
        let mut sampling = crate::sampling::Sampling {
            decided_score: Some(1000),
            decided_accept: Some(0.25),
            ..Default::default()
        };
        doc.params.sampling = SamplingParams::new(false, sampling.clone());
        let filtered = recipe_fingerprint(&doc.params, "teacher.psv");
        assert_ne!(base, filtered);
        sampling.decided_accept = Some(0.5);
        let mut changed = doc.params.clone();
        changed.sampling = SamplingParams::new(false, sampling);
        assert_ne!(filtered, recipe_fingerprint(&changed, "teacher.psv"));

        ExperimentLogger::new(path.clone(), doc).write().unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(json["params"]["sampling"]["decided_score"], 1000);
        assert_eq!(json["params"]["sampling"]["decided_accept"], 0.25);
    }

    #[test]
    fn experiment_json_records_wld_skip_and_its_target_parameters() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("experiment.json");
        let mut doc = sample_doc();
        let base = recipe_fingerprint(&doc.params, "teacher.psv");
        let settings = crate::sampling::WldSkip {
            target_offset: 190.0,
            target_scaling: 260.0,
        };
        let mut sampling = crate::sampling::Sampling {
            wld_skip: Some(settings),
            ..Default::default()
        };
        doc.params.sampling = SamplingParams::new(false, sampling.clone());
        let filtered = recipe_fingerprint(&doc.params, "teacher.psv");
        assert_ne!(base, filtered);
        sampling.wld_skip.as_mut().unwrap().target_scaling = 300.0;
        let mut changed = doc.params.clone();
        changed.sampling = SamplingParams::new(false, sampling);
        assert_ne!(filtered, recipe_fingerprint(&changed, "teacher.psv"));

        ExperimentLogger::new(path.clone(), doc).write().unwrap();
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(
            json["params"]["sampling"]["wld_skip"],
            serde_json::json!(settings)
        );
    }

    #[test]
    fn optional_fields_are_omitted_when_none() {
        // commit / lineage / wrm_* なし、loss_kind sigmoid の doc。
        let mut params = sample_params();
        params.loss_kind = "sigmoid".to_string();
        params.wrm_in_scaling = None;
        params.wrm_in_offset = None;
        params.wrm_nnue2score = None;
        params.wrm_target_offset = None;
        params.wrm_target_scaling = None;
        params.progress_coeff = None;
        let doc = ExperimentDoc::new(
            "net-20260517t041530z".to_string(),
            "net".to_string(),
            1_747_000_000,
            None,
            vec!["nnue-train".to_string()],
            None,
            None,
            params,
            sample_data(),
            Some(nnue_format::layerstack_weights::FV_SCALE),
        );
        let v = serde_json::to_value(&doc).expect("serialise");
        assert!(v.get("commit").is_none());
        assert!(v.get("lineage").is_none());
        assert!(v["results"].get("target_superbatches").is_none());
        assert!(v["params"].get("wrm_in_scaling").is_none());
        assert!(v["params"].get("progress_coeff").is_none());
        assert!(v["params"].get("dual_label_psv").is_none());
        // linear WDL taper を使わない run では start/end は省略 (constant lambda は `wdl`)。
        assert!(v["params"].get("start_wdl").is_none());
        assert!(v["params"].get("end_wdl").is_none());
    }

    #[test]
    fn tree_sample_flag_is_serialized_and_fingerprinted() {
        let mut params = sample_params();
        let original = recipe_fingerprint(&params, "samples");
        assert!(
            serde_json::to_value(&params)
                .unwrap()
                .get("tree_sample_eval_only")
                .is_none()
        );
        params.sampling = SamplingParams::new(true, Default::default());
        assert_eq!(
            serde_json::to_value(&params).unwrap()["tree_sample_eval_only"],
            true
        );
        assert_ne!(original, recipe_fingerprint(&params, "samples"));
    }

    #[test]
    fn only_enabled_wdl_jitter_is_serialized_and_changes_recipe_fingerprint() {
        let mut params = sample_params();
        let original = recipe_fingerprint(&params, "teacher.psv");
        let default_json = serde_json::to_value(&params).unwrap();
        assert!(default_json.get("wdl_jitter").is_none());
        params.wdl_jitter.seed = 42;
        params.wdl_jitter.cycle = true;
        assert_eq!(serde_json::to_value(&params).unwrap(), default_json);
        assert_eq!(recipe_fingerprint(&params, "teacher.psv"), original);

        params.wdl_jitter.batch_std = 0.125;
        assert_ne!(recipe_fingerprint(&params, "teacher.psv"), original);
        assert_eq!(
            serde_json::to_value(&params).unwrap()["wdl_jitter"]["batch_std"],
            0.125
        );
        params.wdl_jitter.batch_std = 0.0;
        params.wdl_jitter.sample_std = 0.125;
        let enabled = recipe_fingerprint(&params, "teacher.psv");
        assert_ne!(enabled, original);
        assert_eq!(
            serde_json::to_value(&params).unwrap()["wdl_jitter"]["sample_std"],
            0.125
        );
        params.wdl_jitter.seed = 11;
        assert_ne!(recipe_fingerprint(&params, "teacher.psv"), enabled);
    }

    #[test]
    fn filtered_tree_sample_accept_is_serialized_and_changes_recipe_fingerprint() {
        let mut params = sample_params();
        let sampling = crate::sampling::Sampling {
            keep_rate: 0.5,
            ..Default::default()
        };
        params.sampling = SamplingParams::new(false, sampling.clone());
        assert_eq!(
            recipe_fingerprint(&params, "teacher.psv"),
            0xd708_cd9a_08df_7e83
        );
        assert!(
            serde_json::to_value(&params).unwrap()["sampling"]
                .get("tree_sample_accept")
                .is_none()
        );

        params.sampling = SamplingParams::new(true, sampling);
        assert_eq!(
            serde_json::to_value(&params).unwrap()["sampling"]["tree_sample_accept"],
            1.0
        );
        assert_ne!(
            recipe_fingerprint(&params, "teacher.psv"),
            0x64fa_6b52_5f2f_869c
        );
    }

    #[test]
    fn dual_label_mode_is_serialized() {
        let mut params = sample_params();
        params.dual_label_psv = Some("gated".to_string());
        let doc = ExperimentDoc::new(
            "net-dual-label".to_string(),
            "net".to_string(),
            1_747_000_000,
            None,
            vec!["nnue-train".to_string()],
            None,
            None,
            params,
            sample_data(),
            Some(nnue_format::layerstack_weights::FV_SCALE),
        );
        let value = serde_json::to_value(&doc).expect("serialise");
        assert_eq!(value["params"]["dual_label_psv"], "gated");
    }

    #[test]
    fn linear_wdl_taper_is_serialized() {
        // linear taper run (`--start-wdl` / `--end-wdl`) は両 field を効値で記録する。
        let mut params = sample_params();
        params.start_wdl = Some(0.0);
        params.end_wdl = Some(0.75);
        let doc = ExperimentDoc::new(
            "net-20260517t041530z".to_string(),
            "net".to_string(),
            1_747_000_000,
            None,
            vec!["nnue-train".to_string()],
            None,
            None,
            params,
            sample_data(),
            Some(nnue_format::layerstack_weights::FV_SCALE),
        );
        let v = serde_json::to_value(&doc).expect("serialise");
        assert_eq!(v["params"]["start_wdl"], 0.0);
        assert_eq!(v["params"]["end_wdl"], 0.75);
    }
}
