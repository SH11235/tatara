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

use crate::superbatch_schedule::SuperbatchSchedule;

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
    "in_check_masks",
    "lr_gamma",
    "lr_step",
    "teacher_shuffle_buffer_mib",
    "test_data",
    "test_positions",
    "validation_wdl",
    "validation_rate",
    "blocking_gpu_wait",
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
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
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
    /// 残した局面の FT の勾配を、局面ごとの倍率を付けた 8 bit の整数に丸めてから集約する。
    /// 勾配に丸めの誤差が加わり、学習の結果が変わる。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ft_grad_gather_i8: bool,
    /// 勾配の無い FT 行の moment を書かず、次に使うときに経過した step 数だけまとめて減衰する。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ft_lazy_moments: bool,
    /// FT の重みを、この step 数ごとに勾配の和でまとめて更新する。学習の結果が変わる。
    /// superbatch で切り替える run では文字列になる。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ft_update_interval: Option<SuperbatchSchedule<u64>>,
    /// FT の活性を、bias を足して 0..=255 に丸めた 1 byte の整数で保存する。勾配を通す列と
    /// 丸めが変わるので、学習の結果が少し変わる。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ft_u8_activation: bool,
    /// FT の勾配に使う局面を、FT の勾配を求める前に L1 の勾配から選ぶ。選ぶ確率が変わり、
    /// FT のバイアスの勾配も選んだ局面だけから求めるので、学習の結果が変わる。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ft_grad_keep_from_l1: bool,
    /// 毎 step の loss と入力転送の完了を、CPU を使い続けずに眠って待つ。学習の結果は変わらない。
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub blocking_gpu_wait: bool,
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
    /// held-out validation の間隔 (superbatch 数)。毎 superbatch なら省略する。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_rate: Option<usize>,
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
    /// FT の重みの勾配に使う局面の割合。superbatch で切り替える run では文字列になる。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ft_grad_keep: Option<SuperbatchSchedule<f32>>,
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
    /// 主教師・追加教師の順の王手の bitmap の basename。使わない教師は `null`。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_check_masks: Option<Vec<Option<String>>>,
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
    /// 重み初期化の要約 (`--init-{ft,ft-bias,l1,l1-shared,l2,l3}` で差し替えた層名と、
    /// FT の QAT を最初から使うときの FT bias の既定値)。どちらも無い run では省略する。field 名は experiment.json schema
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
    /// 学習スレッドが次の batch の受け取りに使った秒数。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loader_wait_secs: Option<f64>,
    /// 学習スレッドが GPU の完了を待った秒数。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_wait_secs: Option<f64>,
    /// GPU が前の step を終えて空いた後に発行した step の数。
    #[serde(skip_serializing_if = "Option::is_none")]
    pub late_steps: Option<u64>,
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
            loader_wait_secs: None,
            gpu_wait_secs: None,
            late_steps: None,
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

    /// 直前の [`Self::record_superbatch`] の点に、学習スレッドの待ち時間を加える。
    pub fn record_waits(
        &mut self,
        loader_wait: std::time::Duration,
        step_timing: Option<crate::trainer::StepTiming>,
    ) {
        let seconds = |wait: std::time::Duration| wait.as_millis() as f64 / 1000.0;
        if let Some(entry) = self.doc.history.last_mut() {
            entry.loader_wait_secs = Some(seconds(loader_wait));
            entry.gpu_wait_secs = step_timing.map(|timing| seconds(timing.gpu_wait));
            entry.late_steps = step_timing.map(|timing| timing.late_steps);
        }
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
        extended.validation_rate = Some(5);
        extended.speed.blocking_gpu_wait = true;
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

    /// 指紋は checkpoint に保存して版をまたいで比較するので、計算方法が変わったら検出する。
    #[test]
    fn recipe_fingerprint_is_stable() {
        assert_eq!(
            recipe_fingerprint(&sample_params(), "teacher.psv"),
            RECIPE_FINGERPRINT_PIN
        );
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
            validation_rate: None,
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
            in_check_masks: None,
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
    fn format_utc_renders_iso_and_compact() {
        assert_eq!(format_utc_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_utc_compact(1_700_000_000), "20231114t221320z");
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

    /// 公開時に path を伏せる側は、項目が無いことを「位置が不明」と読む。
    #[test]
    fn command_path_args_index_the_recorded_argv() {
        let mut doc = sample_doc();
        let json = serde_json::to_value(&doc).unwrap();
        assert!(json.get("command_path_args").is_none());
        doc.command_path_args = Some(vec![2]);
        let json = serde_json::to_value(&doc).unwrap();
        assert_eq!(json["command_path_args"], serde_json::json!([2]));
        assert_eq!(json["command_args"][2], "teacher.psv");
    }
}
