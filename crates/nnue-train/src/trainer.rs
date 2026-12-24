//! Training-loop driver — host-side superbatch loop for the NNUE trainer。
//!
//! GPU 非依存の trait ([`TrainerBackend`]) 越しに 1 batch 分の forward / backward
//! / optimizer step を呼び出す superbatch loop を提供する。`bins/nnue_train::
//! GpuTrainer` が `TrainerBackend` を impl し、本 module の [`run`] がそれを
//! 駆動する (`nnue-train` crate は `gpu-runtime` に依存せず、kernel launch は
//! bin 側に置く設計)。
//!
//! ## ループ構造
//!
//! ```text
//! effective_end = end_superbatch
//! sb = start_superbatch
//! while sb <= effective_end:
//!     poll target_superbatches and update effective_end
//!     for batch_idx in 0..batches_per_superbatch:
//!         lr  = lr_scheduler.lr_at_step(batch_idx, sb, backend.completed_steps())
//!         wdl = wdl_scheduler.blend(batch_idx, sb, end_superbatch)
//!         fill Batch + per-position bucket from the PSV stream
//!           (EOF → 同 file を開き直す = 次 epoch)
//!         loss += backend.train_step(batch, buckets, lr, wdl, loss_kind)
//!     poll pause and update effective_end
//!     report(sb, loss / positions, pos/s, ETA)
//!     if sb % save_rate == 0 || sb == effective_end:
//!         backend.save_checkpoint("{output_dir}/{net_id}-{sb}.bin")          # 量子化 (推論用)
//!         backend.save_resume_checkpoint("{output_dir}/{net_id}-{sb}.ckpt", sb, producer, lr_horizon)  # raw f32 + optimizer state (resume 用)
//!         if keep_raw_checkpoints == Some(n): 直近 n 個より古い *.ckpt を削除
//! ```
//!
//! `start_superbatch != 1` で呼ぶと resume になる: lr/wdl scheduler は superbatch
//! index 駆動 (`StepLR` は `(sb-1)/step` を使う) なので `start_superbatch` を
//! 渡せば lr が自動で正しい値に戻る。weight + optimizer state の復元自体は
//! backend 側で別途行う必要がある (`bins/nnue_train --resume` 経路)。
//!
//! ## per-position output bucket
//!
//! `ShogiProgressKPAbs::bucket` が `floor(sigmoid(Σ w·x) * num_buckets)` を
//! `0..num_buckets-1` に clamp する (LayerStack `--num-buckets` で N を選ぶ、
//! [`TrainingConfig::num_buckets`])。`progress.bin` 未指定時は重み 0 で全局面
//! が `floor(0.5 * N) = N/2` (N=8/9 ともに bucket 4) に collapse する。
//!
//! ## score-drop-abs の近似
//!
//! `--score-drop-abs t` は本来「`|score| >= t` の position の per-position
//! loss weight を 0 にする」semantics。本実装は **batch に push しない (skip)**
//! で近似する。loss/gradient へ寄与しない点は同じだが、batch の構成 (slot
//! 割当・順序) は厳密一致しない。
//!
//! ## 決定論性
//!
//! Decode は並列でも batch を入力順に渡す。保存する読み位置は最後に学習へ渡した
//! batch の直後であり、decode worker や shuffle producer の先読み位置を含めない。

use std::fs::OpenOptions;
use std::io::{self, ErrorKind, IsTerminal, Write};
use std::path::{Component, Components, Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use shogi_features::FeatureSetSpec;
#[cfg(test)]
use shogi_features::progress_kpabs::ShogiProgressKPAbs;

use crate::dataloader::{Batch, BucketMode, BucketedPrefetchedLoader, DualLabelMode, ScoreSource};
use crate::experiment::{ExperimentLogger, format_utc_iso, now_epoch_secs};
use crate::packed_indices::IndexAllocator;
use crate::schedule::{LrScheduler, WdlScheduler};
use crate::wdl_jitter::WdlJitter;
use gpu_kernels::pointwise::wdl_jitter::WdlBlend;

/// Position tile width required by the GPU tiled dense kernels.
pub const TILED_BATCH_ALIGNMENT: usize = 16;

// =============================================================================
// LossKind — どの loss kernel で 1 step を回すか
// =============================================================================

/// training step で使う loss の種別と固定パラメータ。
///
/// backend ([`TrainerBackend::train_step`]) はこの enum で分岐して対応する
/// loss kernel (`loss_wdl` / `loss_wrm`) を起動する。本 enum 自体は GPU には
/// 触らず CPU-only crate に置ける。
///
/// - [`LossKind::Sigmoid`] — plain sigmoid-MSE (`p = sigmoid(out * scale)`,
///   target = `lambda*wdl + (1-lambda)*sigmoid(score * scale)`)。net_output が
///   cp 単位 (`out ≈ cp`) で収束する。
/// - [`LossKind::Wrm`] — win-rate-model loss。prediction / target 双方に WRM 変換を
///   適用するため net_output が `out ≈ cp / nnue2score` (O(1)) で収束する。
///   `nnue2score` / `in_scaling` / `in_offset` / `target_offset` / `target_scaling` は
///   いずれも CLI から本 enum field 経由で渡る。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LossKind {
    /// plain sigmoid-MSE。`scale = 1.0 / --scale` (典型値 `1/290`)。
    Sigmoid { scale: f32 },
    /// win-rate-model loss。
    ///
    /// - `nnue2score` = `--wrm-nnue2score` (既定 600)
    /// - `in_scaling` = `--wrm-in-scaling` (既定 340、prediction 側のみ)
    /// - `in_offset` = `--wrm-in-offset` (既定 270、WRM prediction sigmoid の中心)
    /// - `target_offset` = `--wrm-target-offset` (既定 270、WRM target sigmoid の中心)
    /// - `target_scaling` = `--wrm-target-scaling` (既定 380、WRM target sigmoid の
    ///   入力スケール)
    ///
    /// 以下は nnue-pytorch `calculate_sf_loss` の一般化 loss パラメータ。既定値
    /// (`pow_exp=2 / qp_asymmetry=0 / weight_boost_w1=0`) では plain な二乗誤差に
    /// 帰着し、loss kernel の bit-identical 経路を通る。
    /// - `pow_exp` = `--loss-pow-exp` (既定 2.0、誤差の冪)
    /// - `qp_asymmetry` = `--loss-qp-asymmetry` (既定 0.0、`qf > target` の過大評価
    ///   ペナルティ係数)
    /// - `weight_boost_w1` / `weight_boost_w2` = `--loss-weight-boost-w1` /
    ///   `--loss-weight-boost-w2` (既定 0.0 / 0.5、決着寄り局面の loss 重み増幅。
    ///   `w1=0` で weight≡1)
    Wrm {
        nnue2score: f32,
        in_scaling: f32,
        in_offset: f32,
        target_offset: f32,
        target_scaling: f32,
        pow_exp: f32,
        qp_asymmetry: f32,
        weight_boost_w1: f32,
        weight_boost_w2: f32,
    },
}

impl LossKind {
    /// extended (nnue-pytorch 一般化) loss 経路が必要か。既定の拡張パラメータ
    /// (`pow_exp=2 / qp_asymmetry=0 / weight_boost_w1=0`) では二乗誤差に帰着するため
    /// `false` を返し、loss kernel は bit-identical な default 経路を通る。
    pub fn wrm_extended(&self) -> bool {
        match *self {
            LossKind::Sigmoid { .. } => false,
            LossKind::Wrm {
                pow_exp,
                qp_asymmetry,
                weight_boost_w1,
                ..
            } => pow_exp != 2.0 || qp_asymmetry != 0.0 || weight_boost_w1 != 0.0,
        }
    }
}

impl LossKind {
    /// CLI / config から渡されたパラメータが loss kernel に流せる値か検証する。
    fn validate(&self) -> io::Result<()> {
        match *self {
            LossKind::Sigmoid { scale } => {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(io::Error::other(format!(
                        "loss scale must be finite and > 0 (got {scale})"
                    )));
                }
            }
            LossKind::Wrm {
                nnue2score,
                in_scaling,
                in_offset,
                target_offset,
                target_scaling,
                pow_exp,
                qp_asymmetry,
                weight_boost_w1,
                weight_boost_w2,
            } => {
                if !nnue2score.is_finite() || nnue2score <= 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm nnue2score must be finite and > 0 (got {nnue2score})"
                    )));
                }
                if !in_scaling.is_finite() || in_scaling <= 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm in_scaling must be finite and > 0 (got {in_scaling})"
                    )));
                }
                if !in_offset.is_finite() {
                    return Err(io::Error::other(format!(
                        "wrm in_offset must be finite (got {in_offset})"
                    )));
                }
                if !target_offset.is_finite() {
                    return Err(io::Error::other(format!(
                        "wrm target_offset must be finite (got {target_offset})"
                    )));
                }
                if !target_scaling.is_finite() || target_scaling <= 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm target_scaling must be finite and > 0 (got {target_scaling})"
                    )));
                }
                // pow_exp は誤差 |err| の冪。grad は |err|^(pow_exp-1) を含むので
                // pow_exp >= 1 でないと err→0 で発散する (既定 2.0)。
                if !pow_exp.is_finite() || pow_exp < 1.0 {
                    return Err(io::Error::other(format!(
                        "wrm pow_exp must be finite and >= 1 (got {pow_exp})"
                    )));
                }
                // qp_asymmetry は過大評価 (qf > target) の追加ペナルティで >= 0。負値は
                // asym = 1 + qp_asymmetry を 1 未満にし、<= -1 では asym <= 0 で当該局面の
                // loss が負・勾配符号が反転する (最適化が逆方向に進む) ため reject する。
                if !qp_asymmetry.is_finite() || qp_asymmetry < 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm qp_asymmetry must be finite and >= 0 (got {qp_asymmetry})"
                    )));
                }
                // weight boost は決着寄り局面の重みを増幅する用途で w1/w2 >= 0。w1 < 0
                // は重み < 1 の de-emphasis で boost の意図に反し、w2 < 0 は weight base
                // が 0 (pf=0.5 や飽和) のとき `0^負 = inf` を生むため reject する。
                // w1,w2 >= 0 なら weight >= 1、Σw >= n > 0 が保証され loss_wrm の 1/Σw が
                // 安全になる。
                if !weight_boost_w1.is_finite() || weight_boost_w1 < 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm weight_boost_w1 must be finite and >= 0 (got {weight_boost_w1})"
                    )));
                }
                if !weight_boost_w2.is_finite() || weight_boost_w2 < 0.0 {
                    return Err(io::Error::other(format!(
                        "wrm weight_boost_w2 must be finite and >= 0 (got {weight_boost_w2})"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for LossKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            LossKind::Sigmoid { scale } => write!(f, "sigmoid-MSE(scale={scale:.6})"),
            LossKind::Wrm {
                nnue2score,
                in_scaling,
                in_offset,
                target_offset,
                target_scaling,
                pow_exp,
                qp_asymmetry,
                weight_boost_w1,
                weight_boost_w2,
            } => write!(
                f,
                "wrm(nnue2score={nnue2score}, in_scaling={in_scaling}, \
                 in_offset={in_offset}, target_offset={target_offset}, \
                 target_scaling={target_scaling}, pow_exp={pow_exp}, \
                 qp_asymmetry={qp_asymmetry}, weight_boost_w1={weight_boost_w1}, \
                 weight_boost_w2={weight_boost_w2})"
            ),
        }
    }
}

// =============================================================================
// ValidationStepOutput — forward + loss のみの 1 batch 出力
// =============================================================================

/// [`TrainerBackend::validate_step`] の結果 — held-out 1 batch の forward + loss
/// 出力。weight 更新は伴わない。
#[derive(Debug, Clone)]
pub struct ValidationStepOutput {
    /// batch 内の重み付き誤差の和 (正規化前)。
    pub weighted_loss_sum: f64,
    /// batch 内の重みの和。重みなしの loss では局面数。
    pub weight_sum: f64,
    /// position ごとの net 出力スカラ (`batch.n_positions` 個、batch の position
    /// 順)。sign-agreement accuracy の計算に使う。
    pub net_output: Vec<f32>,
}

// =============================================================================
// TrainerBackend — 1 batch 分の forward → loss → backward → optimizer step
// =============================================================================

/// resume 用 checkpoint を書き出す学習 run の識別情報。
#[derive(Debug, Clone, Copy)]
pub struct CheckpointProducer<'a> {
    /// experiment.json の `id` (resume 時の `lineage.parent_id`)。実験ログが無ければ空文字列。
    pub run_id: &'a str,
    /// 出力ファイル名の元になる net id。
    pub net_id: &'a str,
    /// レシピの指紋 ([`crate::experiment::recipe_fingerprint`])。実験ログが無ければ `None`。
    pub recipe_fingerprint: Option<u64>,
}

impl<'a> CheckpointProducer<'a> {
    /// run id だけを持つ識別情報 (net id とレシピの指紋は「未記録」)。
    pub fn run_id_only(run_id: &'a str) -> Self {
        Self {
            run_id,
            net_id: "",
            recipe_fingerprint: None,
        }
    }
}

/// 1 batch 分の training step を実行する backend。
///
/// `bins/nnue_train::GpuTrainer` が impl する。本 trait を介すことで loop driver
/// を GPU 非依存に保ち (CPU-only crate に置ける)、mock backend で単体テストできる。
pub trait TrainerBackend {
    /// Memory for loader batches in packed form, or `None` when [`Self::train_step`] reads the
    /// padded rows of the batch.
    fn packed_index_allocator(&self) -> Option<std::sync::Arc<dyn IndexAllocator>> {
        None
    }

    fn prepare_ft_pairs(&mut self, _batch: &Batch) -> io::Result<Option<usize>> {
        Ok(None)
    }

    /// Number of optimizer steps already applied, including steps restored by resume.
    fn completed_steps(&self) -> u64;

    /// 1 batch 分 (forward → loss kernel → backward → optimizer step) を実行し、
    /// batch 全体で累積した二乗誤差 (`Σ err²`、まだ position 数で割っていない値)
    /// を返す。caller が報告時に position 数で割って平均 loss にする。
    ///
    /// - `batch`: HalfKA_hm sparse + score/wdl/norm (`batch.n_positions` が有効件数)
    /// - `bucket_idx`: `batch.n_positions` 個の output bucket index
    ///   (`0..num_buckets-1`、N は LayerStack `--num-buckets` で決まる runtime 値)
    /// - `lr`: learning rate (`LrScheduler` 由来)
    /// - `wdl_lambda`: WDL blend with any training jitter
    /// - `loss`: どの loss kernel を起動するか (sigmoid-MSE / WRM) + 固定パラメータ
    fn train_step(
        &mut self,
        batch: &Batch,
        bucket_idx: &[i32],
        lr: f32,
        wdl_lambda: WdlBlend,
        loss: LossKind,
    ) -> io::Result<f64>;

    /// backend が前 step の loss を pipeline 経由で遅延報告する場合 (例えば pinned
    /// host ring を使った async loss readback) に、内部に滞留している未報告分の
    /// `Σ err²` を drain して返す。default 実装は `0.0` を返す (同期 readback 実装
    /// 向け)。
    ///
    /// caller は superbatch 末尾、または非有限 loss による停止前に呼び出す。
    /// 戻る前に pending な入力転送を完了し、batch の破棄を安全にすること。背景:
    /// async pipeline では `train_step` の N 番目の呼出が `step N-1` の loss を
    /// 返し、最後の batch (`step N_per_sb - 1`) の loss は呼出されないまま残る。
    /// `flush_pending_loss` を sb 末で 1 回呼んでこの残量を sb_loss に加算することで、
    /// 1 sb の loss 集計が正確になる。
    fn flush_pending_loss(&mut self) -> io::Result<f64> {
        Ok(0.0)
    }

    /// Prepare training state that changes at the start of superbatch `sb` (1-indexed).
    fn begin_superbatch(&mut self, _sb: usize) -> io::Result<()> {
        Ok(())
    }

    fn take_king_aux_metrics(&mut self) -> io::Result<Option<crate::experiment::KingAuxMetrics>> {
        Ok(None)
    }

    /// Apply any optimizer maintenance scheduled at the superbatch boundary.
    fn finish_superbatch(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// 1 batch 分の **forward + loss のみ** を実行する (backward / optimizer step
    /// なし、weight は一切更新しない)。held-out validation 用。
    ///
    /// 引数は [`TrainerBackend::train_step`] と同じ意味 (ただし `lr` は不要)。
    /// [`crate::validation::HeldoutSet::evaluate`] は全 batch の重み付き誤差の和を
    /// 重みの総和で割り、position ごとの net 出力から sign-agreement accuracy を求める。
    ///
    /// `wdl_lambda` は jitter を含まない validation 用の値。
    fn validate_step(
        &mut self,
        batch: &Batch,
        bucket_idx: &[i32],
        wdl_lambda: f32,
        loss: LossKind,
    ) -> io::Result<ValidationStepOutput>;

    /// 現在の weight を量子化 NNUE binary として `path` に書き出す (推論用
    /// artifact、`nnue-format` の `save_quantised` 相当を backend 内で実行する)。
    fn save_checkpoint(
        &mut self,
        path: &Path,
        fv_scale: Option<i32>,
        output_format: OutputFormat,
    ) -> io::Result<()>;

    /// resume 用 **raw f32 checkpoint** を `path` に書き出す。
    ///
    /// 量子化 `.bin` ([`TrainerBackend::save_checkpoint`]) と違い、全 weight
    /// group の raw f32 値に加えて optimizer state (`m` / `v` / `slow`)
    /// と step counter、および現在の `superbatch` 番号を保存する。これを
    /// `--resume` で読み戻すと optimizer state ごと学習を再開できる
    /// (`--init-from` の weight だけ注入する経路と違い、optimizer 状態も
    /// 復元される真の resume)。
    ///
    /// backend 側は device → host download → file 書き出し (`.tmp` へ書いてから
    /// `rename` で atomic に置換) を行う。本 crate は GPU 非依存なので device I/O は
    /// backend 任せ。`producer` はこの checkpoint を書き出す学習 run の識別情報で、
    /// `*.ckpt` に埋め込まれて resume 時の lineage (親参照と、続きか派生かの判定) に使う。
    ///
    /// `lr_horizon` は LR schedule の終端 superbatch ([`LrScheduler::horizon`])。
    /// `*.ckpt` に埋め込まれ、resume 時に curve を `--superbatches` から独立に
    /// 再現するのに使う。horizon を持たない schedule では `None`。
    fn save_resume_checkpoint(
        &mut self,
        path: &Path,
        superbatch: usize,
        producer: &CheckpointProducer,
        lr_horizon: Option<usize>,
    ) -> io::Result<()>;

    /// 累積 FP16 clamp event count + 累積処理要素数を device から読み出す。
    ///
    /// 戻り値 `(clamp_count, elems_processed)`:
    /// - `clamp_count`: `--ft-fp16-out` 経路で `dft_scale * grad` を `±65504`
    ///   (f16 有限域) に cap した要素数の合計 (累積)。
    /// - `elems_processed`: 同 kernel が処理した FP16 書き込み要素数の合計
    ///   (累積)。clamp ratio の分母。
    ///
    /// `--ft-fp16-out` 無し / clamp 計装を持たない backend では両方 `0`。caller
    /// ([`run`]) は sb 末で読み、前回値との差分から sb 内 ratio を出して
    /// `[fp16-clamp]` log line にする。
    fn read_fp16_clamp_count(&mut self) -> io::Result<(u64, u64)> {
        Ok((0, 0))
    }
}

// =============================================================================
// TrainingConfig
// =============================================================================

/// 推論用 checkpoint の出力形式。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputFormat {
    /// tatara LayerStack / Simple quantised binary。
    #[default]
    Tatara,
    /// YaneuraOu SFNNWithoutPsqt evaluation file。
    Yaneuraou,
}

/// 1 回の [`run`] に渡す training hyper-parameter 一式。
///
/// LayerStack (bucket-aware) / Simple (bucket-less) どちらの backend で学習する
/// にも要る subset。bucket 数 N は [`TrainingConfig::num_buckets`] で持つ (既定 8、
/// LayerStack `--num-buckets` 由来)。learning rate / WDL schedule は別に
/// [`LrScheduler`] / [`WdlScheduler`] を渡す。
#[derive(Clone, Debug)]
pub struct TrainingConfig {
    pub control_file: Option<PathBuf>,
    pub resume_checkpoint: Option<PathBuf>,
    pub resume_superbatch_override: bool,
    /// `--resume` で `.loader.json` の読み位置を戻すか、教師の先頭から読み直すか。
    pub resume_input: crate::loader_state::ResumeInput,
    pub progress_coeff: Option<PathBuf>,
    /// network id — checkpoint file 名にのみ使う (`{net_id}-{sb}.bin`)。
    pub net_id: String,
    /// 入力 feature set spec。dataloader の sparse index 化に使う
    /// (どの feature set で学習するかの単一の真実源)。
    pub feature_set: FeatureSetSpec,
    /// checkpoint の出力先 directory (呼び出し側で作成しておくこと)。
    pub output_dir: PathBuf,
    /// 開始 superbatch (1-indexed, inclusive)。
    pub start_superbatch: usize,
    /// 終了 superbatch (inclusive)。
    pub end_superbatch: usize,
    /// 1 superbatch あたりの batch 数。
    pub batches_per_superbatch: usize,
    /// 1 batch あたりの position 数。
    pub batch_size: usize,
    /// `save_rate` superbatch ごと (および末尾) に checkpoint を書き出す。
    pub save_rate: usize,
    /// 通常保存の間に、指定した superbatch 間隔で再開用 checkpoint を保存する。
    pub latest_checkpoint_rate: Option<usize>,
    /// LayerStack arch string に書く `fv_scale`。`None` は token を省略する。
    pub fv_scale: Option<i32>,
    /// 推論用 checkpoint の serialization format。
    pub output_format: OutputFormat,
    /// `Some(n)` のとき、新しい raw checkpoint (`{net_id}-{sb}.ckpt`) を書いた
    /// 後、直近 `n` 個より古い raw checkpoint を削除する (`--keep-checkpoints`)。
    /// `None` は全 raw checkpoint を保持。raw state は ~1.8GB/個 なので
    /// save-rate × superbatches が大きい長期ランでは明示指定推奨。量子化 `.bin`
    /// (~116MB) は本設定に関わらず常に全保持する (推論 artifact なので保守的に)。
    pub keep_raw_checkpoints: Option<usize>,
    /// どの loss kernel で学習するか (sigmoid-MSE / WRM) + 固定パラメータ。
    pub loss: LossKind,
    /// validation に使う WDL lambda。未指定時は各 superbatch の training lambda。
    pub validation_wdl: Option<f32>,
    pub wdl_jitter: WdlJitter,
    /// `Some(t)` のとき `|score| >= t` の position を skip する (`--score-drop-abs`)。
    pub score_drop_abs: Option<i32>,
    pub sampling: crate::sampling::Sampling,
    /// `Some(c)` のとき drop を生き残った position の score を `[-c, c]` に飽和
    /// させる (`--score-clamp-abs`)。教師の encode 変種 (clip 上限の違い等) を
    /// 単一の上限へ正規化する用途。i16 なのは PSV score の表現域に合わせ、
    /// 消費側の縮小 cast (wrap) を型で不可能にするため。
    pub score_clamp_abs: Option<i16>,
    /// PSV の base score を差し替える sidecar または record 内 dual-label。
    pub score_source: Option<ScoreSource<PathBuf>>,
    pub skip_mask: Option<PathBuf>,
    pub tree_sample_eval_only: bool,
    /// Independently cycling teachers sampled before window shuffle.
    pub mix_sources: Vec<crate::dataloader::MixSource>,
    /// Stateless teacher-selection seed, combined with the output record ordinal.
    pub mix_seed: u64,
    /// Teacher window memory in MiB, including record metadata, per window. Two windows are used so the producer can fill
    /// one while decode workers consume the other. `0` restores direct sequential reading.
    pub teacher_shuffle_buffer_mib: usize,
    /// Shuffle records within each raw PSV window. Callers pass the effective value
    /// (`false` when the buffer size is zero) so config, logs, and experiment metadata agree.
    pub teacher_shuffle: bool,
    /// Base seed for deterministic per-epoch, per-window shuffle.
    pub teacher_shuffle_seed: u64,
    /// dataloader の prefetch worker 数 (`--threads`)。`0` は `1` 扱い。
    /// `1` で reader の決定論的順序を維持、`>= 2` で並列パース (1 epoch 内の
    /// batch delivery 順序は非決定的になる; [`BucketedPrefetchedLoader`] doc 参照)。
    pub threads: usize,
    /// `Some` のとき held-out validation 用 PSV / HCPE file。各 superbatch 末に
    /// forward-only 検証を走らせ test_loss / test_accuracy を report する。
    pub test_data: Option<PathBuf>,
    /// held-out validation 1 回あたりの検証局面数の上限。`None` は held-out source の
    /// 使用可能な局面をすべて使う。
    /// `test_data` / `test_tail_positions` がいずれも `None` のときは無視される。
    pub test_positions: Option<usize>,
    /// `Some(n)` のとき `data_path` 末尾 `n` 局面を training stream から除外し
    /// held-out 専用に分離する (`--test-tail-positions`)。training は
    /// `[0, file_size - n * record_bytes)`、validation は
    /// `[file_size - n * record_bytes, file_size)` を読む。`test_data` と
    /// 同時指定は `validate()` で error。
    pub test_tail_positions: Option<u64>,
    /// dataloader worker で選択された bucket mode を計算して per-position
    /// bucket を `Batch` と共に返すか。LayerStack (bucket-aware) は `true`、Simple
    /// (bucket-less) は `false` で worker CPU 仕事を ~1 board 推論分削減できる。
    /// `false` のとき backend に渡る `bucket_idx` は空 slice になるので backend は
    /// 参照してはならない (Simple `TrainerBackend::train_step` は元から bucket_idx
    /// を使わない契約)。
    pub compute_bucket: bool,
    /// LayerStack の output bucket 数 (`--num-buckets`)。dataloader worker が
    /// bucket mode が `0..num_buckets-1` を emit
    /// するために必要。`compute_bucket = false` の Simple 経路では bucket 計算
    /// 自体が skip されるため値は参照されない (任意の `>= 1` で可)。
    pub num_buckets: usize,
    /// `true` のとき各 superbatch 末で backend の累積 FP16 clamp event count を
    /// 読んで `[fp16-clamp] sb=N total=X delta=Y elems=Z ratio=R` line を stderr に
    /// 出す (`--monitor-fp16-clamps`)。`false` は no-op (D2H read も skip、kernel
    /// 側 atomic 計数は常時有効だが host 報告のみ gate)。`--ft-fp16-out` 無しの
    /// run では FP16 clamp kernel 自体が launch されないため total は常に 0。
    pub monitor_fp16_clamps: bool,
    /// `true` のとき dataloader worker が各 position の実 active feature 数
    /// (`Batch::push_decoded_counting` の `written`) を histogram に集計し、各
    /// superbatch 末に `[active-hist] sb=N positions=T mean=M p50=.. p90=.. p99=..
    /// max=..` line を、run 終了時に non-zero bin の full dump (`[active-hist]
    /// count[k]=n`) を stderr に出す (`--monitor-active-features`)。stats は累積
    /// histogram に対して計算する。`false` では histogram を確保せず worker の
    /// ホットパスに計装コードを通さない (feature-set 非依存、threat off でも動く)。
    pub monitor_active_features: bool,
}

impl TrainingConfig {
    /// held-out で少なくとも 1 tile を評価できる上限かを確認する。
    pub fn validate_test_positions(&self) -> io::Result<()> {
        if self
            .test_positions
            .is_some_and(|limit| limit < TILED_BATCH_ALIGNMENT)
        {
            return Err(io::Error::other(format!(
                "--test-positions must be >= {TILED_BATCH_ALIGNMENT} for held-out validation"
            )));
        }
        Ok(())
    }

    fn validate(&self) -> io::Result<()> {
        validate_checkpoint_net_id(
            &self.output_dir,
            &self.net_id,
            self.latest_checkpoint_rate.is_some(),
        )?;
        if self.start_superbatch == 0 {
            return Err(io::Error::other(
                "start_superbatch must be >= 1 (1-indexed)",
            ));
        }
        if self.end_superbatch < self.start_superbatch {
            return Err(io::Error::other(format!(
                "end_superbatch ({}) < start_superbatch ({})",
                self.end_superbatch, self.start_superbatch
            )));
        }
        if self.batches_per_superbatch == 0 {
            return Err(io::Error::other("batches_per_superbatch must be >= 1"));
        }
        if self.batch_size == 0 {
            return Err(io::Error::other("batch_size must be >= 1"));
        }
        if self.save_rate == 0 {
            return Err(io::Error::other("save_rate must be >= 1"));
        }
        if let Some(rate) = self.latest_checkpoint_rate
            && (rate == 0 || rate >= self.save_rate)
        {
            return Err(io::Error::other(
                "--latest-checkpoint-rate must be >= 1 and less than --save-rate",
            ));
        }
        if let Some(0) = self.keep_raw_checkpoints {
            return Err(io::Error::other(
                "keep_raw_checkpoints must be >= 1 when set (0 would delete every raw checkpoint)",
            ));
        }
        self.loss.validate()?;
        self.sampling
            .validate(true, self.compute_bucket, self.num_buckets)?;
        crate::dataloader::validate_mix_sources(&self.mix_sources)?;
        crate::dataloader::shuffle_window_records(
            self.teacher_shuffle_buffer_mib,
            self.batch_size,
        )?;
        crate::dataloader::validate_score_limits(self.score_drop_abs, self.score_clamp_abs)?;
        if self.test_data.is_some() && self.test_tail_positions.is_some() {
            return Err(io::Error::other(
                "test_data and test_tail_positions are mutually exclusive \
                 (pick one held-out source: external PSV/HCPE file or training-data tail)",
            ));
        }
        if self.test_tail_positions == Some(0) {
            return Err(io::Error::other(
                "test_tail_positions must be >= 1 when set",
            ));
        }
        if self.test_data.is_some() || self.test_tail_positions.is_some() {
            self.validate_test_positions()?;
        }
        if self.num_buckets == 0 {
            return Err(io::Error::other("num_buckets must be >= 1"));
        }
        Ok(())
    }
}

// =============================================================================
// ActiveHistStats — 実 active feature 数 histogram の要約統計
// =============================================================================

/// 実 active feature 数 histogram (`bin[k]` = active 数 `k` の position 数) から
/// 計算した分布要約 (`--monitor-active-features` の superbatch 末 line 用)。
struct ActiveHistStats {
    /// histogram に入っている総 position 数 (= bin の総和)。
    positions: u64,
    /// active 数の算術平均。
    mean: f64,
    /// 50 / 90 / 99 percentile (nearest-rank: 累積が `ceil(p * N)` に達する最小
    /// bin index)。
    p50: usize,
    p90: usize,
    p99: usize,
    /// non-zero だった最大 bin index (= 観測された最大 active 数)。
    max: usize,
}

impl ActiveHistStats {
    /// `histogram` (index = active 数、値 = 出現 position 数) から統計を計算する。
    /// 総和が 0 (= 1 position も入っていない) なら `None`。
    fn from_histogram(histogram: &[u64]) -> Option<Self> {
        let positions: u64 = histogram.iter().sum();
        if positions == 0 {
            return None;
        }
        let weighted: u128 = histogram
            .iter()
            .enumerate()
            .map(|(active, &count)| active as u128 * count as u128)
            .sum();
        let mean = weighted as f64 / positions as f64;

        // nearest-rank percentile: 累積 count が threshold 以上になる最小 bin。
        let percentile = |p: f64| -> usize {
            let threshold = (p * positions as f64).ceil() as u64;
            let mut cumulative = 0u64;
            for (active, &count) in histogram.iter().enumerate() {
                cumulative += count;
                if cumulative >= threshold {
                    return active;
                }
            }
            histogram.len().saturating_sub(1)
        };

        let max = histogram.iter().rposition(|&count| count > 0).unwrap_or(0);

        Some(Self {
            positions,
            mean,
            p50: percentile(0.50),
            p90: percentile(0.90),
            p99: percentile(0.99),
            max,
        })
    }
}

// =============================================================================
// run — superbatch loop
// =============================================================================

struct ControlState {
    effective_target: usize,
    ignored_stale_target: Option<usize>,
    warned_extension: bool,
}

impl ControlState {
    fn new(effective_target: usize) -> Self {
        Self {
            effective_target,
            ignored_stale_target: None,
            warned_extension: false,
        }
    }

    fn should_warn_stale(&mut self, requested: usize) -> bool {
        if self.ignored_stale_target == Some(requested) {
            return false;
        }
        self.ignored_stale_target = Some(requested);
        true
    }

    fn should_warn_extension(&mut self) -> bool {
        !std::mem::replace(&mut self.warned_extension, true)
    }
}

#[derive(Deserialize)]
struct ControlFile {
    target_superbatches: Option<usize>,
}

#[derive(Serialize)]
struct ControlHistoryEntry {
    #[serde(rename = "type")]
    kind: &'static str,
    timestamp: String,
    target_superbatches: usize,
    superbatch: usize,
}

fn apply_control(
    control_path: &Path,
    history_path: &Path,
    applied: &mut ControlState,
    current_superbatch: usize,
    start_superbatch: usize,
    max_target: Option<usize>,
) -> Option<usize> {
    let text = match std::fs::read_to_string(control_path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return None,
        Err(e) => {
            eprintln!(
                "[control] warning: failed to read {}: {e}; ignoring",
                control_path.display()
            );
            return None;
        }
    };
    let parsed: ControlFile = match serde_json::from_str(&text) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!(
                "[control] warning: failed to parse {}: {e}; ignoring",
                control_path.display()
            );
            return None;
        }
    };
    let requested = parsed.target_superbatches?;
    if requested < start_superbatch {
        if applied.should_warn_stale(requested) {
            eprintln!(
                "[control] warning: ignoring stale target_superbatches={requested} from {} below run start_superbatch={start_superbatch}",
                control_path.display()
            );
        }
        return None;
    }
    applied.ignored_stale_target = None;

    let mut target = requested.max(current_superbatch);
    if let Some(limit) = max_target
        && target > limit
    {
        if applied.should_warn_extension() {
            eprintln!(
                "[control] warning: ignoring extension to target_superbatches={requested}; the LR or WDL schedule has a horizon, so the target is capped at the original --superbatches={limit}"
            );
        }
        target = limit;
    }
    if target == applied.effective_target {
        return None;
    }

    applied.effective_target = target;
    println!("[control] applied: target_superbatches={target} (superbatch={current_superbatch})");
    let entry = ControlHistoryEntry {
        kind: "control",
        timestamp: format_utc_iso(now_epoch_secs()),
        target_superbatches: target,
        superbatch: current_superbatch,
    };
    if let Err(e) = append_control_history(history_path, &entry) {
        eprintln!(
            "[control] warning: failed to append {}: {e}; training will continue",
            history_path.display()
        );
    }
    Some(target)
}

fn append_control_history(path: &Path, entry: &impl Serialize) -> io::Result<()> {
    let context = |error| crate::artifact::path_error(path, error);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(context)?;
    serde_json::to_writer(&mut file, entry).map_err(|error| context(error.into()))?;
    file.write_all(b"\n").map_err(context)
}

/// superbatch training loop を実行し、`cfg.output_dir` 配下に checkpoint を書き出す。
///
/// - `backend`: GPU step を実行する backend (`bins/nnue_train::GpuTrainer`)
/// - `data_path`: PSV file (`PackedSfenValue` × N、40 bytes 固定) または拡張子 `.hcpe` の
///   HCPE file (`HuffmanCodedPosAndEval` × N、38 bytes 固定)
/// - `bucket_mode`: dataloader と held-out validation に共通の bucket 算出方式。
///   progresskpabs の重みは process-global なので呼び出し前に load 済であること
/// - `lr_scheduler` / `wdl_scheduler`: superbatch / batch index から lr / wdl lambda を返す
/// - `cfg`: hyper-parameter (superbatch 範囲、batch 構成、save 間隔、loss scale、score-drop-abs、`threads`)
/// - `experiment`: `Some` のとき、run 開始時・superbatch ごと・正常終了時に
///   experiment.json を atomic に書き出す。run 開始時の書き込みに失敗したら学習を
///   始めずにエラーを返し、それ以降の失敗は warning のみで training は止めない。
///   `None` なら構造化ログを残さない
///
/// 各 superbatch の開始時に `cfg.output_dir/control.json` を読み、
/// `target_superbatches` があれば実効終了点を更新する。LR / WDL に horizon があれば
/// 実効終了点は元の終了点までに制限される。
/// `cfg.control_file` があればそのパスだけを読む。
/// 起動後に書き換えた制御ファイルの `pause=true` は superbatch 終了時に保存して停止する。
///
/// PSV stream は [`BucketedPrefetchedLoader`] で `cfg.threads` 本の worker から
/// `decode()` 1 回 / position の bucket-aware 先読み + ring-buffer 再利用される。
/// decode worker 数にかかわらず batch は入力順に学習へ渡す。
pub fn run<B, L, W, M>(
    backend: &mut B,
    data_paths: &[impl AsRef<Path>],
    bucket_mode: &M,
    lr_scheduler: &L,
    wdl_scheduler: &W,
    cfg: &TrainingConfig,
    experiment: Option<&mut ExperimentLogger>,
) -> io::Result<()>
where
    B: TrainerBackend,
    L: LrScheduler,
    W: WdlScheduler,
    M: Copy + Into<BucketMode>,
{
    run_with_prepared_keep_bucket(
        backend,
        data_paths,
        (bucket_mode, None),
        lr_scheduler,
        wdl_scheduler,
        cfg,
        experiment,
    )
}

/// Use the same prepared sampling bucket for training and the experiment recipe.
/// A supplied bucket must be prepared from the sampling definition in `cfg`.
pub fn run_with_prepared_keep_bucket<B, L, W, M>(
    backend: &mut B,
    data_paths: &[impl AsRef<Path>],
    (bucket_mode, prepared): (&M, Option<crate::sampling::PreparedKeepBucket>),
    lr_scheduler: &L,
    wdl_scheduler: &W,
    cfg: &TrainingConfig,
    mut experiment: Option<&mut ExperimentLogger>,
) -> io::Result<()>
where
    B: TrainerBackend,
    L: LrScheduler,
    W: WdlScheduler,
    M: Copy + Into<BucketMode>,
{
    cfg.validate()?;
    let mut latest = if cfg.latest_checkpoint_rate.is_some() {
        let checkpoints = LatestCheckpoints::new(&cfg.output_dir, &cfg.net_id);
        checkpoints.check_start(cfg.start_superbatch)?;
        Some(checkpoints)
    } else {
        None
    };
    if let Some(bucket) = &prepared
        && Some(&bucket.definition) != cfg.sampling.keep_bucket.as_ref()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "prepared sampling bucket does not match the training sampling definition",
        ));
    }

    let data_path = &crate::dataloader::teacher_data_label(data_paths);
    let format = crate::dataloader::teacher_format(data_paths)?;
    crate::dataloader::LabelOptions {
        score_source: cfg.score_source.as_ref().map(ScoreSource::as_deref),
        tree_sample_eval_only: cfg.tree_sample_eval_only,
    }
    .validate_format(format, data_path)?;
    let record_bytes = format.record_bytes();

    // data file の byte サイズを取って record alignment を確認。
    // `--test-tail-positions` の split 計算がここで record 境界に揃うか
    // 決まるため、tail 経路に入る前に確実に reject する。
    let file_size = crate::dataloader::teacher_data_bytes(data_paths)?;
    if !file_size.is_multiple_of(record_bytes) {
        return Err(io::Error::other(format!(
            "data file {} size {file_size} is not a multiple of {} record size \
             ({record_bytes} bytes); the file is corrupted or the extension does not match its format",
            data_path.display(),
            format.name(),
        )));
    }

    let train_end_offset = match cfg.test_tail_positions {
        Some(n) => {
            let tail_bytes = n.checked_mul(record_bytes).ok_or_else(|| {
                io::Error::other(format!(
                    "test_tail_positions ({n}) * record size ({record_bytes}) overflows u64"
                ))
            })?;
            if tail_bytes >= file_size {
                return Err(io::Error::other(format!(
                    "test_tail_positions ({n}) leaves no training records \
                     (data file {} has {} records)",
                    data_path.display(),
                    file_size / record_bytes,
                )));
            }
            file_size - tail_bytes
        }
        None => file_size,
    };

    let identities = crate::loader_state::LoaderState::identities(data_paths)?;
    let mix_identities = cfg
        .mix_sources
        .iter()
        .map(|source| crate::loader_state::LoaderState::identities(&[&source.path]))
        .collect::<io::Result<Vec<_>>>()?;
    let score_settings = match &cfg.score_source {
        None => serde_json::Value::Null,
        Some(ScoreSource::DualLabel(mode)) => {
            serde_json::json!({"dual_label": mode.canonical_name()})
        }
        Some(ScoreSource::Sidecar { scores, mask }) => serde_json::json!({
            "scores": crate::loader_state::LoaderState::identities(&[scores])?,
            "mask": mask.as_ref().map(|path| crate::loader_state::LoaderState::identities(&[path])).transpose()?,
        }),
    };
    let mut sampling_settings = cfg.sampling.settings(cfg.tree_sample_eval_only);
    let prepared = match prepared {
        Some(bucket) => Some(bucket),
        None => cfg.sampling.prepare_keep_bucket()?,
    };
    let (keep_bucket, bucket_inputs) = if let Some(prepared) = prepared {
        sampling_settings
            .as_object_mut()
            .unwrap()
            .remove("keep_bucket");
        (Some(prepared.evaluator), prepared.identity)
    } else if cfg.sampling.bucket_keep_rates.is_some() {
        (
            None,
            serde_json::json!({
                "mode": Into::<BucketMode>::into(*bucket_mode).identity(),
                "count": cfg.num_buckets,
                "progress_coeff": cfg.progress_coeff.as_deref()
                    .map(crate::loader_state::artifact_identity).transpose()?,
            }),
        )
    } else {
        (None, serde_json::Value::Null)
    };
    let mut settings = serde_json::json!({
        "train_end_offset": train_end_offset,
        "record_bytes": record_bytes,
        "batch_size": cfg.batch_size,
        "score_drop_abs": cfg.score_drop_abs,
        "score_clamp_abs": cfg.score_clamp_abs,
        "score_source": score_settings,
        "tree_sample_eval_only": cfg.tree_sample_eval_only,
        "shuffle_buffer_mib": cfg.teacher_shuffle_buffer_mib,
        "window_records": crate::dataloader::shuffle_window_records(
            cfg.teacher_shuffle_buffer_mib, cfg.batch_size
        )?,
        "shuffle": cfg.teacher_shuffle,
        "seed": cfg.teacher_shuffle_seed,
        "sampling": sampling_settings,
        "bucket_inputs": bucket_inputs,
        "mix_rates": cfg.mix_sources.iter().map(|s| s.rate).collect::<Vec<_>>(),
        "mix_seed": if cfg.mix_sources.is_empty() { 0 } else { cfg.mix_seed },
    });
    if let Some(path) = cfg.skip_mask.as_deref() {
        settings["skip_mask"] = crate::loader_state::skip_mask_identity(path)?;
    }
    let mix_drop = cfg
        .mix_sources
        .iter()
        .map(|s| s.score_drop_abs)
        .collect::<Vec<_>>();
    let mix_clamp = cfg
        .mix_sources
        .iter()
        .map(|s| s.score_clamp_abs)
        .collect::<Vec<_>>();
    let mix_keep = cfg
        .mix_sources
        .iter()
        .map(|s| s.keep_rate)
        .collect::<Vec<_>>();
    let mix_dual_label = cfg
        .mix_sources
        .iter()
        .map(|s| s.dual_label_psv.map(DualLabelMode::canonical_name))
        .collect::<Vec<_>>();
    if mix_dual_label.iter().any(Option::is_some) {
        settings["mix_dual_label_psv"] = serde_json::json!(mix_dual_label);
    }
    if cfg
        .mix_sources
        .iter()
        .any(|source| source.score_override.is_some())
    {
        let identities = cfg
            .mix_sources
            .iter()
            .map(|source| {
                source
                    .score_override
                    .as_ref()
                    .map(|path| crate::loader_state::LoaderState::identities(&[path]))
                    .transpose()
            })
            .collect::<io::Result<Vec<_>>>()?;
        settings["mix_score_override"] = serde_json::json!(identities);
    }
    if mix_keep.iter().any(Option::is_some) {
        settings["mix_keep_rate"] = serde_json::json!(mix_keep);
    }
    if mix_drop.iter().any(Option::is_some) {
        settings["mix_score_drop_abs"] = serde_json::json!(mix_drop);
    }
    if mix_clamp.iter().any(Option::is_some) {
        settings["mix_score_clamp_abs"] = serde_json::json!(mix_clamp);
    }
    if cfg.resume_checkpoint.is_some() && cfg.resume_superbatch_override {
        eprintln!(
            "[train] warning: --start-superbatch overrides resume; restarting teacher input from the beginning without restoring loader positions"
        );
    }
    let restart_input = cfg.resume_input == crate::loader_state::ResumeInput::Restart;
    if cfg.resume_checkpoint.is_some() && restart_input && !cfg.resume_superbatch_override {
        eprintln!(
            "[train] --resume-input restart: restarting teacher input from the beginning without restoring loader positions"
        );
    }
    let restore_input = !cfg.resume_superbatch_override && !restart_input;
    let track_batch_jitter = cfg.wdl_jitter.batch_std > 0.0 && cfg.wdl_jitter.batch_decay > 0.0;
    let resume_state = cfg
        .resume_checkpoint
        .as_deref()
        .filter(|_| restore_input || track_batch_jitter)
        .map(crate::loader_state::LoaderState::load)
        .transpose()?
        .flatten();
    if cfg.resume_checkpoint.is_some() && restore_input && resume_state.is_none() {
        eprintln!(
            "[train] warning: checkpoint has no loader state; restarting teacher input from the beginning"
        );
    }
    let mut batch_jitter_state = 0.0;
    if cfg.resume_checkpoint.is_some() && track_batch_jitter {
        match resume_state
            .as_ref()
            .and_then(|state| state.wdl_jitter_state)
        {
            Some(state) => {
                let saved = f64::from_bits(state.batch_state_bits);
                let completed_steps = backend.completed_steps();
                if state.completed_steps != completed_steps {
                    eprintln!(
                        "[train] warning: batch WDL jitter state is for step {}, checkpoint is at step {completed_steps}; restarting batch jitter from zero",
                        state.completed_steps
                    );
                } else if !saved.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "batch WDL jitter state is non-finite",
                    ));
                } else {
                    batch_jitter_state = saved;
                }
            }
            None => eprintln!(
                "[train] warning: checkpoint has no batch WDL jitter state; restarting batch jitter from zero"
            ),
        }
    }
    let resume_position = resume_state
        .as_ref()
        .filter(|_| restore_input)
        .map(|state| {
            state.validate_mixed(
                &identities,
                &mix_identities,
                &settings,
                cfg.start_superbatch - 1,
            )
        })
        .transpose()?;
    let mut loader = BucketedPrefetchedLoader::spawn_with_prepared_sampling(
        data_paths,
        crate::dataloader::BucketedLoaderOptions {
            sampling: cfg.sampling.clone(),
            batch_size: cfg.batch_size,
            score_drop_abs: cfg.score_drop_abs,
            score_clamp_abs: cfg.score_clamp_abs,
            num_workers: cfg.threads,
            bucket_mode: (*bucket_mode).into(),
            feature_set: cfg.feature_set,
            compute_bucket: cfg.compute_bucket,
            num_buckets: cfg.num_buckets,
            train_end_offset,
            monitor_active: cfg.monitor_active_features,
            skip_mask: cfg.skip_mask.as_deref(),
            labels: crate::dataloader::LabelOptions {
                score_source: cfg.score_source.as_ref().map(ScoreSource::as_deref),
                tree_sample_eval_only: cfg.tree_sample_eval_only,
            },
            teacher_shuffle_buffer_mib: cfg.teacher_shuffle_buffer_mib,
            teacher_shuffle: cfg.teacher_shuffle,
            teacher_shuffle_seed: cfg.teacher_shuffle_seed,
        },
        &cfg.mix_sources,
        cfg.mix_seed,
        resume_position,
        keep_bucket,
        backend.packed_index_allocator(),
    )?;

    let (score_override, score_override_mask, dual_label_psv) = match &cfg.score_source {
        Some(ScoreSource::Sidecar { scores, mask }) => (Some(scores), mask.as_ref(), None),
        Some(ScoreSource::DualLabel(mode)) => (None, None, Some(*mode)),
        None => (None, None, None),
    };

    let jitter_description = if cfg.wdl_jitter.enabled() {
        let jitter = cfg.wdl_jitter;
        format!(
            " | wdl-jitter: sample {} batch {} decay {} cycle {} seed {}",
            jitter.sample_std, jitter.batch_std, jitter.batch_decay, jitter.cycle, jitter.seed
        )
    } else {
        String::new()
    };
    println!(
        "[train] data={} | net_id={} | superbatches {}..={} | {} batches/sb x bs {} \
         | lr-sched: {lr_scheduler} | wdl-sched: {wdl_scheduler}{jitter_description} | loss: {} | score-drop-abs {:?} | score-clamp-abs {:?} | score-override {:?} | score-override-mask {:?} | dual-label-psv {:?} | teacher-window {} MiB x2 | teacher-shuffle {} seed {} | dataloader threads {}",
        data_path.display(),
        cfg.net_id,
        cfg.start_superbatch,
        cfg.end_superbatch,
        cfg.batches_per_superbatch,
        cfg.batch_size,
        cfg.loss,
        cfg.score_drop_abs,
        cfg.score_clamp_abs,
        score_override,
        score_override_mask,
        dual_label_psv.map(DualLabelMode::canonical_name),
        cfg.teacher_shuffle_buffer_mib,
        cfg.teacher_shuffle,
        cfg.teacher_shuffle_seed,
        cfg.threads.max(1),
    );

    // held-out validation 集合を起動時に固定読み込みする
    // (`--test-data` または `--test-tail-positions` 指定時)。毎 superbatch 末に
    // 同じ集合で test_loss / test_accuracy を測る。`validate()` で両者の同時
    // 指定は reject 済みなので exhaustive な 4-arm match で意図を明示。
    let heldout = match (&cfg.test_data, cfg.test_tail_positions) {
        (Some(test_path), None) => {
            let set = crate::validation::HeldoutSet::load_from_range_with_score_sources(
                &[test_path],
                0,
                crate::dataloader::teacher_file_bytes(test_path)?,
                cfg.batch_size,
                cfg.score_drop_abs,
                cfg.score_clamp_abs,
                cfg.test_positions,
                bucket_mode,
                cfg.feature_set,
                cfg.num_buckets,
                crate::dataloader::LabelOptions {
                    score_source: None,
                    tree_sample_eval_only: cfg.tree_sample_eval_only,
                },
            )?
            .with_decode_threads(cfg.threads);
            println!(
                "[train] held-out validation (external file): data={} | {} batches ({} positions)",
                test_path.display(),
                set.n_batches(),
                set.n_positions(),
            );
            Some(set)
        }
        (None, Some(_)) => {
            let set = crate::validation::HeldoutSet::load_from_range_with_score_sources(
                data_paths,
                train_end_offset,
                file_size,
                cfg.batch_size,
                cfg.score_drop_abs,
                cfg.score_clamp_abs,
                cfg.test_positions,
                bucket_mode,
                cfg.feature_set,
                cfg.num_buckets,
                crate::dataloader::LabelOptions {
                    score_source: cfg.score_source.as_ref().map(ScoreSource::as_deref),
                    tree_sample_eval_only: cfg.tree_sample_eval_only,
                },
            )?
            .with_decode_threads(cfg.threads);
            println!(
                "[train] held-out validation (training tail): data={} | range [{}, {}) | \
                 {} batches ({} positions)",
                data_path.display(),
                train_end_offset,
                file_size,
                set.n_batches(),
                set.n_positions(),
            );
            Some(set)
        }
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!("validate() rejects test_data + test_tail_positions"),
    };

    // experiment.json を run 開始時点 (`status: "running"`) で一度書く。以降は
    // superbatch ごとに incremental に上書きする。開始時の書き込みの成功を学習開始の
    // 条件にして、記録の残らない置き場で長い run を回さない。
    if let Some(log) = experiment.as_mut() {
        log.write().map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "failed to write experiment log {}: {e}",
                    log.path().display()
                ),
            )
        })?;
    }

    let positions_per_sb =
        (cfg.batches_per_superbatch as u64).saturating_mul(cfg.batch_size as u64);
    let run_start = Instant::now();

    // backend の async H2D で `train_step` が返って直ぐ `loader.recycle` すると、
    // queue 済 H2D copy のソース (`batch.stm_indices` 等の pageable `Vec`) を worker
    // thread が reset / 再充填してしまう。これを防ぐため **1 step 遅延 recycle**:
    // 直前 batch を `prev_pending` に保持し、次 `train_step` が queue 済 H2D を消化
    // した時点で recycle する (次 step の event sync が直前 batch の full pipeline
    // 完了を保証する)。同期 backend では実害なしだが、async backend を含めて統一形。
    // backend が確保した index buffer は書き込み前に自分の転送完了を待つので、この遅延は
    // worker をそこで待たせない役割になる。
    let mut prev_pending: Option<(Batch, Vec<i32>)> = None;

    // sb 内 batch 進捗 print の頻度 (env var で可変、`0` で disable)。stderr が
    // TTY なら `\r` で同 line を上書き、それ以外 (pipe / `tee` ファイル等) なら
    // `\n` で改行して log file が pure text に保たれるようにする。
    let progress_every = std::env::var("NNUE_TRAIN_BATCH_PROGRESS_EVERY")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(128);
    let progress_terminator = if io::stderr().is_terminal() {
        '\r'
    } else {
        '\n'
    };

    // FP16 clamp monitor の前回 sb 末累積値 (delta 計算用)。`--monitor-fp16-clamps`
    // 無しなら read 自体 skip するので未使用。
    let mut prev_fp16_clamp_count: u64 = 0;
    let mut prev_fp16_clamp_elems: u64 = 0;

    let control_path = cfg
        .control_file
        .clone()
        .unwrap_or_else(|| cfg.output_dir.join("control.json"));
    println!("[control] file: {}", control_path.display());
    let mut live_control = LiveControl::default();
    live_control.poll(&control_path);
    if live_control.value.pause {
        eprintln!(
            "[control] warning: ignoring startup pause=true; rewrite the control file with pause=true to pause training"
        );
    }
    live_control.pause_requested = false;
    let control_history_path = cfg.output_dir.join("control_history.jsonl");
    let max_target =
        (lr_scheduler.has_horizon() || wdl_scheduler.has_horizon()).then_some(cfg.end_superbatch);
    let mut control = ControlState::new(cfg.end_superbatch);
    let mut sb = cfg.start_superbatch;
    loop {
        if let Some(target) = apply_control(
            &control_path,
            &control_history_path,
            &mut control,
            sb,
            cfg.start_superbatch,
            max_target,
        ) && let Some(log) = experiment.as_mut()
        {
            log.set_target_superbatches(target);
            write_experiment_log(log);
        }
        let mut effective_target = control.effective_target;
        backend.begin_superbatch(sb)?;
        let sb_start = Instant::now();
        let mut sb_loss: f64 = 0.0;
        let mut sb_positions: u64 = 0;
        let mut teacher_counts = if cfg.mix_sources.is_empty() {
            Vec::new()
        } else {
            vec![0u64; cfg.mix_sources.len() + 1]
        };
        let mut sb_printed_progress = false;

        for batch_idx in 0..cfg.batches_per_superbatch {
            let lr = lr_scheduler.lr_at_step(batch_idx, sb, backend.completed_steps());
            let wdl = if cfg.wdl_jitter.enabled() {
                let (base, coefficient) =
                    wdl_scheduler.jitter_base(batch_idx, sb, cfg.end_superbatch);
                cfg.wdl_jitter.next(
                    base,
                    coefficient,
                    backend.completed_steps(),
                    &mut batch_jitter_state,
                )
            } else {
                wdl_scheduler
                    .blend(batch_idx, sb, cfg.end_superbatch)
                    .into()
            };

            let (batch, buckets) = loader.next_batch()?.ok_or_else(|| {
                io::Error::other(
                    "dataloader stopped supplying batches unexpectedly (workers exited without an error)",
                )
            })?;
            let n_pos = batch.n_positions;
            for (total, count) in teacher_counts.iter_mut().zip(&batch.teacher_counts) {
                *total += count;
            }

            if prev_pending.is_none()
                && let Some(count) = backend.prepare_ft_pairs(&batch)?
                && let Some(log) = experiment.as_mut()
            {
                log.record_ft_pairs(count);
                if count != 0 {
                    log.write()?;
                }
            }
            let loss = backend.train_step(&batch, &buckets, lr, wdl, cfg.loss)?;
            // 直前 batch を recycle: 詰めた index buffer は書き込み前に自分の転送完了を待ち、
            // それ以外の H2D は今 `train_step` 呼出内の event sync で完了済 (lag-1 pipeline)。
            // very first batch は prev_pending=None で no-op。
            if let Some(prev) = prev_pending.take() {
                loader.recycle(prev);
            }
            prev_pending = Some((batch, buckets));
            sb_loss += loss;
            sb_positions += n_pos as u64;

            if !sb_loss.is_finite() {
                let mut reason = format!(
                    "non-finite training loss reported at superbatch {sb}, batch {}: {sb_loss}",
                    batch_idx + 1,
                );
                // The reported loss can lag behind the queued transfer of the current batch.
                if let Err(error) = backend.flush_pending_loss() {
                    reason.push_str(&format!("; failed to drain pending work: {error}"));
                }
                return Err(record_training_failure(
                    &mut experiment,
                    reason,
                    run_start.elapsed().as_secs_f64(),
                ));
            }

            // batch 進捗 print: `progress_every` batches ごとに sb 内 pos/s + % +
            // batch count を stderr に出す。TTY なら `\r` で上書き、pipe なら `\n`
            // で改行 (`tee` log が editor で binary 判定されないよう)。
            if progress_every > 0
                && (batch_idx + 1) % progress_every == 0
                && batch_idx + 1 < cfg.batches_per_superbatch
            {
                let done = batch_idx + 1;
                let pct = 100.0 * done as f64 / cfg.batches_per_superbatch as f64;
                let pps = sb_positions as f64 / sb_start.elapsed().as_secs_f64().max(1e-9);
                let mut stderr = io::stderr().lock();
                let written = write!(
                    stderr,
                    "{}[train] sb {}/{} [{:.1}% ({}/{} batches, {:.0} pos/s)]",
                    progress_terminator,
                    sb,
                    effective_target,
                    pct,
                    done,
                    cfg.batches_per_superbatch,
                    pps,
                )
                .is_ok();
                if written {
                    let _ = stderr.flush();
                    sb_printed_progress = true;
                }
            }
        }
        // progress line は terminator を **prefix** に置く format で書いている
        // ため、TTY (`\r` 上書き) でも pipe (`\n` 改行) でも最後の line は末尾
        // 改行を持たない。sb 完了 println が直後に続くと同一 line に追記されて
        // しまうので、progress を 1 回でも印字した sb は明示的に改行を入れて
        // line を terminate する。`sb_printed_progress` で 0 回 sb の余分な
        // 空行を抑制。
        if sb_printed_progress {
            eprintln!();
        }
        // backend が前 step の loss を遅延報告する pipeline 実装 (async loss readback
        // 等) の場合、sb 内最後 batch の loss が未報告のまま残る。`flush_pending_loss`
        // で drain して sb_loss に加算することで、1 sb の loss 集計が正確になる
        // (同期 readback の default 実装は `0.0` を返すので no-op)。
        sb_loss += backend.flush_pending_loss()?;

        let king_aux = backend.take_king_aux_metrics()?;
        let sb_secs = sb_start.elapsed().as_secs_f64().max(1e-9);
        let mean_loss = if sb_positions == 0 {
            f64::NAN
        } else {
            sb_loss / sb_positions as f64
        };
        if !mean_loss.is_finite() {
            return Err(record_training_failure(
                &mut experiment,
                format!(
                    "non-finite training loss after pending loss at superbatch {sb}: {mean_loss}"
                ),
                run_start.elapsed().as_secs_f64(),
            ));
        }
        backend.finish_superbatch()?;
        live_control.poll(&control_path);
        if live_control.pause_requested && sb >= effective_target {
            println!("[control] ignoring pause request because training has completed");
            live_control.pause_requested = false;
        }
        if live_control.pause_requested {
            effective_target = sb;
            let entry = serde_json::json!({
                "type": "control",
                "timestamp": format_utc_iso(now_epoch_secs()),
                "superbatch": sb,
                "pause": true,
            });
            if let Err(e) = append_control_history(&control_history_path, &entry) {
                eprintln!(
                    "[control] warning: failed to append {}: {e}; training will continue",
                    control_history_path.display()
                );
            }
            if let Some(log) = experiment.as_mut() {
                log.record_control(sb, None, true);
            }
        }

        let pos_per_sec = sb_positions as f64 / sb_secs;
        let remaining_positions = positions_per_sb.saturating_mul((effective_target - sb) as u64);
        let eta_secs = if pos_per_sec > 0.0 {
            remaining_positions as f64 / pos_per_sec
        } else {
            f64::NAN
        };
        let lr_now = lr_scheduler.lr_at_step(0, sb, backend.completed_steps().saturating_sub(1));
        let wdl_now = wdl_scheduler.blend(0, sb, cfg.end_superbatch);
        let validation_wdl = cfg.validation_wdl.unwrap_or(wdl_now);

        // held-out validation: superbatch 末に forward-only 検証を 1 回走らせる
        // (`--test-data` 指定時のみ)。training step と同じ loss kind と、当 superbatch
        // jitter を除いた代表の wdl_lambda (`wdl_now` = batch_idx 0 の blend) で
        // 測り、test_loss を同 superbatch の training loss と比較可能にする。
        // `validation_wdl` が指定された場合は全 validation でその固定値を使う。
        let validation = match &heldout {
            Some(set) => {
                let report = set.evaluate(backend, validation_wdl, cfg.loss)?;
                if !report.mean_loss.is_finite() {
                    eprintln!(
                        "[train] warning: superbatch {sb} held-out validation loss is \
                         non-finite ({}) — possible divergence",
                        report.mean_loss
                    );
                }
                Some(report)
            }
            None => None,
        };
        let val_str = match &validation {
            Some(r) => format!(
                " | test_loss {:.6} | test_acc {:.4}{}",
                r.mean_loss,
                r.accuracy,
                cfg.validation_wdl
                    .map(|_| format!(" | validation_wdl {:.3}", validation_wdl))
                    .unwrap_or_default()
            ),
            None => String::new(),
        };

        let king_aux_str = king_aux.map_or_else(String::new, |metrics| {
            let mut line = format!(
                " | king_aux_mse {:.6} (attacks {:.6}, escapes {:.6}, declaration {:.6})",
                metrics.mse,
                metrics.attacked_squares_mse,
                metrics.escape_squares_mse,
                metrics.declaration_points_mse,
            );
            if let Some(gradient) = metrics.gradient {
                let ratio = |value: Option<f64>| {
                    value.map_or_else(|| "n/a".to_string(), |v| format!("{v:.4e}"))
                };
                line.push_str(&format!(
                    " | king_aux_grad_ratio ft_weight {} ft_bias {}",
                    ratio(gradient.ft_weight_ratio),
                    ratio(gradient.ft_bias_ratio),
                ));
            }
            line
        });

        println!(
            "[train] superbatch {}/{} | loss {:.6} | {:.0} pos/s | lr {:.4e} | wdl {:.3} | sb {:.1}s | ETA {}{}{}",
            sb,
            effective_target,
            mean_loss,
            pos_per_sec,
            lr_now,
            wdl_now,
            sb_secs,
            format_hms(eta_secs),
            val_str,
            king_aux_str,
        );

        for (source, count) in teacher_counts.iter().enumerate() {
            let name = if source == 0 {
                "main".to_string()
            } else {
                cfg.mix_sources[source - 1]
                    .path
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            };
            println!(
                "[teacher-mix] sb={sb} source={source} name={name:?} positions={count} fraction={:.8}",
                *count as f64 / sb_positions as f64
            );
        }

        if cfg.monitor_fp16_clamps {
            // dft FP16 書き込みで `±65504` cap が当たった要素数 (累積) と処理要素数
            // (累積) を device から読み、当 sb の delta + ratio を出す。`--ft-fp16-out`
            // 無し / clamp 計装を持たない backend では `(0, 0)` で delta 0 / elems 0 /
            // ratio 0 になる。
            let (total_count, total_elems) = backend.read_fp16_clamp_count()?;
            let delta_count = total_count.saturating_sub(prev_fp16_clamp_count);
            let delta_elems = total_elems.saturating_sub(prev_fp16_clamp_elems);
            prev_fp16_clamp_count = total_count;
            prev_fp16_clamp_elems = total_elems;
            let ratio = if delta_elems > 0 {
                delta_count as f64 / delta_elems as f64
            } else {
                0.0
            };
            eprintln!(
                "[fp16-clamp] sb={} total={} delta={} elems={} ratio={:.3e}",
                sb, total_count, delta_count, delta_elems, ratio,
            );
        }

        if cfg.sampling.log_enabled
            || cfg.skip_mask.is_some()
            || !cfg.sampling.is_default()
            || cfg
                .mix_sources
                .iter()
                .any(|source| source.keep_rate.is_some())
        {
            if cfg.skip_mask.is_some() {
                let counts = loader.skipped_by_mask_counts();
                for (teacher, count) in counts.iter().enumerate() {
                    eprintln!(
                        "[sampling] sb={sb} teacher={teacher} skipped_by_mask={count} (includes prefetch)"
                    );
                }
                if let Some(log) = experiment.as_mut() {
                    log.record_skipped_by_mask(counts);
                }
            }
            if cfg.sampling.skip_in_check {
                let counts = loader.skipped_in_check_counts();
                for (teacher, count) in counts.iter().enumerate() {
                    eprintln!(
                        "[sampling] sb={sb} teacher={teacher} skipped_in_check={count} (includes prefetch)"
                    );
                }
                if let Some(log) = experiment.as_mut() {
                    log.record_skipped_in_check(counts);
                }
            }
            for (teacher, (read, kept)) in loader.sampling_teacher_counts().into_iter().enumerate()
            {
                eprintln!(
                    "[sampling] sb={sb} teacher={teacher} read={read} kept={kept} (includes prefetch)"
                );
            }
            let (read, kept) = loader.sampling_counts();
            eprintln!("[sampling] sb={sb} cumulative read={read} kept={kept} (includes prefetch)");
            if cfg.sampling.decided_enabled() {
                let (kept, skipped) = loader.decided_sampling_counts();
                eprintln!(
                    "[sampling] sb={sb} teacher=0 decided_kept={kept} decided_skipped={skipped} (includes prefetch)"
                );
            }
            if cfg.sampling.wld_skip.is_some() {
                let (kept, skipped) = loader.wld_sampling_counts();
                eprintln!(
                    "[sampling] sb={sb} teacher=0 wld_kept={kept} wld_skipped={skipped} (includes prefetch)"
                );
            }
            if let Some(counts) = loader.sampling_bucket_counts() {
                let bucket_key = if cfg.sampling.keep_bucket.is_some() {
                    "keep_bucket"
                } else {
                    "bucket"
                };
                for (bucket, (read, kept)) in counts.into_iter().enumerate() {
                    eprintln!(
                        "[sampling] sb={sb} {bucket_key}={bucket} read={read} kept={kept} (after reader filters, includes prefetch)"
                    );
                }
            }
        }
        if cfg.monitor_active_features
            && let Some(hist) = loader.active_histogram_snapshot()
            && let Some(stats) = ActiveHistStats::from_histogram(&hist)
        {
            // 累積 histogram に対する分布統計 (実 active feature 数)。overflow は
            // `push_decoded_counting` 側の hard-error で弾かれるため histogram には
            // 現れない。
            eprintln!(
                "[active-hist] sb={} positions={} mean={:.1} p50={} p90={} p99={} max={}",
                sb, stats.positions, stats.mean, stats.p50, stats.p90, stats.p99, stats.max,
            );
        }

        let saved = sb.is_multiple_of(cfg.save_rate) || sb == effective_target;
        let mut save_latest = latest.as_mut().filter(|_| {
            !saved
                && cfg
                    .latest_checkpoint_rate
                    .is_some_and(|rate| sb.is_multiple_of(rate))
        });
        if saved || save_latest.is_some() {
            let mut loader_state = crate::loader_state::LoaderState::from_position(
                sb,
                &identities,
                &mix_identities,
                loader.position(),
                &settings,
            )?;
            if saved {
                std::fs::create_dir_all(&cfg.output_dir)
                    .map_err(|error| crate::artifact::path_error(&cfg.output_dir, error))?;
                let path = cfg.output_dir.join(format!("{}-{}.bin", cfg.net_id, sb));
                backend.save_checkpoint(&path, cfg.fv_scale, cfg.output_format)?;
                println!("[train] checkpoint saved: {}", path.display());
            }

            // resume 用 raw checkpoint: weight raw f32 + optimizer state + step + sb。
            // 実験ログがあれば run id を渡し `*.ckpt` に埋め込む (resume 時に
            // その run が lineage の親として参照される)。
            let raw_path = if let Some(latest) = &mut save_latest {
                latest.create_directory()?;
                latest.directory.join(format!("{}{sb}.ckpt", latest.prefix))
            } else {
                cfg.output_dir.join(format!("{}-{}.ckpt", cfg.net_id, sb))
            };
            let producer = CheckpointProducer {
                run_id: experiment
                    .as_deref()
                    .map(ExperimentLogger::id)
                    .unwrap_or(""),
                net_id: &cfg.net_id,
                recipe_fingerprint: experiment
                    .as_deref()
                    .map(ExperimentLogger::recipe_fingerprint),
            };
            backend.save_resume_checkpoint(&raw_path, sb, &producer, lr_scheduler.horizon())?;
            loader_state.wdl_jitter_state =
                track_batch_jitter.then(|| crate::loader_state::WdlJitterState {
                    completed_steps: backend.completed_steps(),
                    batch_state_bits: batch_jitter_state.to_bits(),
                });
            loader_state.save(&raw_path)?;
            if let Some(latest) = save_latest {
                println!("[train] latest checkpoint saved: {}", raw_path.display());
                if let Err(e) = latest.prune_after_sync(sync_latest_directory) {
                    eprintln!("[train] warning: cannot prune latest checkpoints: {e}");
                }
            } else {
                println!("[train] resume checkpoint saved: {}", raw_path.display());
                if let Some(keep) = cfg.keep_raw_checkpoints {
                    prune_old_raw_checkpoints(&cfg.output_dir, &cfg.net_id, keep);
                }
            }
        }

        // superbatch の処理 (checkpoint 保存を含む) をすべて終えてから
        // experiment.json を更新する。これで `checkpoints` に載せたファイル名は
        // 書き込み時点で実在する。
        if let Some(log) = experiment.as_mut() {
            log.record_superbatch(
                sb,
                mean_loss,
                sb_positions,
                run_start.elapsed().as_secs_f64(),
                (
                    validation.map(|r| r.mean_loss),
                    validation.map(|r| r.accuracy),
                ),
                king_aux,
            );
            if saved {
                log.note_checkpoint(format!("{}-{}.bin", cfg.net_id, sb));
                log.note_checkpoint(format!("{}-{}.ckpt", cfg.net_id, sb));
            }
            write_experiment_log(log);
        }

        if sb == effective_target {
            break;
        }
        sb += 1;
    }

    // 最後に残った batch を recycle: 直前 sb 末の `flush_pending_loss` 内 event sync で
    // 当該 batch の H2D は完了済、loader に返しても安全。
    if let Some(prev) = prev_pending.take() {
        loader.recycle(prev);
    }

    // 学習終了時に 1 回だけ full histogram を dump (non-zero bin のみ)。累積なので
    // run 全体の実 active feature 数分布になる。
    if cfg.monitor_active_features
        && let Some(hist) = loader.active_histogram_snapshot()
    {
        for (active, count) in hist.iter().enumerate() {
            if *count > 0 {
                eprintln!("[active-hist] count[{active}]={count}");
            }
        }
    }

    println!(
        "[train] done in {} ({} superbatches)",
        format_hms(run_start.elapsed().as_secs_f64()),
        sb + 1 - cfg.start_superbatch,
    );

    if let Some(log) = experiment.as_mut() {
        log.record_stop(sb, live_control.pause_requested);
        if live_control.pause_requested {
            log.mark_interrupted();
        } else {
            log.mark_finished(run_start.elapsed().as_secs_f64());
        }
        write_experiment_log(log);
    }
    if live_control.pause_requested {
        return Err(io::Error::other(TrainingPaused));
    }
    Ok(())
}

/// Successful pause after a durable superbatch checkpoint.
#[derive(Debug)]
pub struct TrainingPaused;
impl std::fmt::Display for TrainingPaused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("training paused at superbatch boundary (exit code 75)")
    }
}
impl std::error::Error for TrainingPaused {}

#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct LiveControlFile {
    #[serde(default)]
    pause: bool,
}

#[derive(Default)]
struct LiveControl {
    value: LiveControlFile,
    pause_requested: bool,
    warned: bool,
    revision: Option<(Option<std::time::SystemTime>, Vec<u8>)>,
}
impl LiveControl {
    fn poll(&mut self, path: &Path) -> bool {
        let parsed = std::fs::read(path).and_then(|bytes| {
            let value =
                serde_json::from_slice::<LiveControlFile>(&bytes).map_err(io::Error::other)?;
            let modified = std::fs::metadata(path)?.modified().ok();
            Ok((value, (modified, bytes)))
        });
        match parsed {
            Ok((value, revision)) => {
                if self.revision.as_ref() == Some(&revision) {
                    return false;
                }
                self.pause_requested |= value.pause;
                self.revision = Some(revision);
                self.value = value;
                true
            }
            Err(e) if e.kind() == ErrorKind::NotFound => false,
            Err(e) => {
                if !self.warned {
                    eprintln!(
                        "[control] warning: {}: {e}; keeping previous values",
                        path.display()
                    );
                    self.warned = true;
                }
                false
            }
        }
    }
}

fn record_training_failure(
    experiment: &mut Option<&mut ExperimentLogger>,
    reason: String,
    elapsed_seconds: f64,
) -> io::Error {
    if let Some(log) = experiment.as_mut() {
        log.mark_failed(reason.clone(), elapsed_seconds);
        write_experiment_log(log);
    }
    io::Error::other(reason)
}

/// experiment.json を書き出し、失敗時は warning のみ出して training を止めない
/// (構造化ログは補助情報であり、書き込み失敗で学習を落とさない)。
fn write_experiment_log(log: &ExperimentLogger) {
    if let Err(e) = log.write() {
        eprintln!(
            "[train] warning: failed to write experiment log {}: {e}",
            log.path().display()
        );
    }
}

/// `{net_id}-{sb}.ckpt` 形式の raw checkpoint のうち、superbatch 番号 (`sb`) の
/// 大きい順に `keep` 個だけ残し、それより古いものを削除する
/// (`--keep-checkpoints`)。量子化 `.bin` には触らない (推論 artifact なので全保持)。
///
/// 削除失敗 (権限・他プロセス) は警告のみで `run` を止めない (training 続行優先)。
/// `keep == 0` は `TrainingConfig::validate` で reject 済の想定だが、万一渡されても
/// 全削除はしない (no-op で警告)。
fn prune_old_raw_checkpoints(output_dir: &Path, net_id: &str, keep: usize) {
    if keep == 0 {
        eprintln!(
            "[train] warning: keep_raw_checkpoints=0 ignored (would delete all raw checkpoints)"
        );
        return;
    }
    let prefix = format!("{net_id}-");
    let warn = |error| {
        eprintln!(
            "[train] warning: cannot list raw checkpoints for pruning: {}",
            crate::artifact::path_error(output_dir, error)
        );
    };
    let entries = match std::fs::read_dir(output_dir) {
        Ok(entries) => entries,
        Err(error) => {
            warn(error);
            return;
        }
    };
    // (superbatch 番号, パス) を収集。`{net_id}-<digits>.ckpt` だけ対象。
    let mut found: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                warn(error);
                return;
            }
        };
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(rest) = name.strip_prefix(&prefix) else {
            continue;
        };
        let Some(num_str) = rest.strip_suffix(".ckpt") else {
            continue;
        };
        if let Ok(sb) = num_str.parse::<usize>() {
            found.push((sb, path));
        }
    }
    if found.len() <= keep {
        return;
    }
    // superbatch 降順 → 先頭 `keep` 個を残し、残りを削除。
    found.sort_by_key(|(sb, _)| std::cmp::Reverse(*sb));
    for (sb, path) in found.into_iter().skip(keep) {
        match std::fs::remove_file(&path) {
            Ok(()) => {
                let sidecar = path.with_extension("loader.json");
                if let Err(e) = std::fs::remove_file(&sidecar)
                    && e.kind() != ErrorKind::NotFound
                {
                    eprintln!(
                        "[train] warning: failed to prune {}",
                        crate::artifact::path_error(&sidecar, e)
                    );
                }
                println!(
                    "[train] pruned old raw checkpoint: {} (sb {sb})",
                    path.display()
                );
            }
            Err(e) => eprintln!(
                "[train] warning: failed to prune checkpoint at sb {sb}: {}",
                crate::artifact::path_error(&path, e)
            ),
        }
    }
}

pub const LATEST_CHECKPOINTS_DIR: &str = "latest-checkpoints";

fn lexical_absolute_path(path: &Path) -> io::Result<PathBuf> {
    let absolute = std::path::absolute(if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    })?;
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            _ => normalized.push(component),
        }
    }
    Ok(normalized)
}

fn components_after_prefix<'a>(
    path: &'a Path,
    prefix: &Path,
    ignore_ascii_case: bool,
) -> Option<Components<'a>> {
    let mut remaining = path.components();
    for expected in prefix.components() {
        let actual = remaining.next()?;
        let matches = match (actual, expected) {
            (Component::Prefix(_), Component::Prefix(_))
            | (Component::Normal(_), Component::Normal(_))
                if ignore_ascii_case =>
            {
                actual
                    .as_os_str()
                    .eq_ignore_ascii_case(expected.as_os_str())
            }
            _ => actual == expected,
        };
        if !matches {
            return None;
        }
    }
    Some(remaining)
}

pub fn validate_checkpoint_net_id(output_dir: &Path, net_id: &str, latest: bool) -> io::Result<()> {
    let destination = lexical_absolute_path(&output_dir.join(net_id))?;
    let output = lexical_absolute_path(output_dir)?;
    let prefix = format!("{net_id}-");
    // A trailing `..` becomes a file name once it acquires the superbatch suffix.
    let file_prefix = lexical_absolute_path(&output_dir.join(&prefix))?;
    let reserved = |path: &Path| {
        matches!(
            components_after_prefix(path, &output, cfg!(windows))
                .and_then(|mut relative| relative.next()),
            Some(Component::Normal(name)) if name.eq_ignore_ascii_case(LATEST_CHECKPOINTS_DIR)
        )
    };
    if reserved(&destination) || reserved(&file_prefix) {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!(
                "--net-id resolves to the reserved {LATEST_CHECKPOINTS_DIR} directory under --output; choose a different net ID"
            ),
        ));
    }
    if latest
        && (components_after_prefix(&destination, &output, cfg!(windows)).is_none()
            || Path::new(&prefix)
                .components()
                .any(|component| !matches!(component, Component::Normal(_) | Component::CurDir)))
    {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "--latest-checkpoint-rate requires a relative --net-id without parent directory components",
        ));
    }
    Ok(())
}

#[cfg(unix)]
fn sync_latest_directory(directory: &Path) -> io::Result<()> {
    std::fs::File::open(directory)?.sync_all()
}

#[cfg(not(unix))]
fn sync_latest_directory(_: &Path) -> io::Result<()> {
    Ok(())
}

struct LatestCheckpoints {
    output_dir: PathBuf,
    directory: PathBuf,
    prefix: String,
    sync_ancestors: bool,
}

impl LatestCheckpoints {
    fn new(output_dir: &Path, net_id: &str) -> Self {
        let namespace = output_dir
            .join(LATEST_CHECKPOINTS_DIR)
            .join(format!("{net_id}-"));
        Self {
            output_dir: output_dir.into(),
            directory: namespace.parent().expect("namespace has a parent").into(),
            prefix: namespace
                .file_name()
                .and_then(|name| name.to_str())
                .expect("namespace ends in a UTF-8 file name")
                .into(),
            sync_ancestors: cfg!(unix),
        }
    }

    fn create_directory(&mut self) -> io::Result<()> {
        if cfg!(unix) && !self.sync_ancestors && !self.directory.try_exists()? {
            self.sync_ancestors = true;
        }
        std::fs::create_dir_all(&self.directory)
            .map_err(|error| crate::artifact::path_error(&self.directory, error))
    }

    fn files(&self, extension: &str) -> io::Result<Vec<(usize, PathBuf)>> {
        let entries = match std::fs::read_dir(&self.directory) {
            Ok(entries) => entries,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(crate::artifact::path_error(&self.directory, error)),
        };
        let mut found = Vec::new();
        for entry in entries {
            let entry =
                entry.map_err(|error| crate::artifact::path_error(&self.directory, error))?;
            let name = entry.file_name();
            if let Some(digits) = name
                .to_str()
                .and_then(|name| {
                    let (prefix, suffix) = name.split_at_checked(self.prefix.len())?;
                    prefix.eq_ignore_ascii_case(&self.prefix).then_some(suffix)
                })
                .and_then(|name| name.strip_suffix(extension))
                && digits.bytes().all(|byte| byte.is_ascii_digit())
                && let Ok(sb) = digits.parse::<usize>()
                && !entry
                    .file_type()
                    .map_err(|error| crate::artifact::path_error(&entry.path(), error))?
                    .is_dir()
            {
                found.push((sb, entry.path()));
            }
        }
        Ok(found)
    }

    fn check_start(&self, start_superbatch: usize) -> io::Result<()> {
        let mut conflicts: Vec<_> = self
            .files(".ckpt")?
            .into_iter()
            .chain(self.files(".loader.json")?)
            .chain(self.files(".bin")?)
            .filter(|(sb, _)| *sb >= start_superbatch)
            .collect();
        if conflicts.is_empty() {
            return Ok(());
        }
        conflicts.sort_unstable();
        let paths = conflicts
            .iter()
            .map(|(_, path)| {
                let description = if path.extension().is_some_and(|extension| extension == "bin") {
                    " (regular checkpoint in the reserved directory)".to_owned()
                } else {
                    Self::matching_regular_bin(path)?.map_or_else(String::new, |bin| {
                        format!(
                            " (regular checkpoint in the reserved directory, matching {})",
                            bin.display()
                        )
                    })
                };
                Ok(format!("  {}{description}", path.display()))
            })
            .collect::<io::Result<Vec<_>>>()?
            .join("\n");
        Err(io::Error::new(
            ErrorKind::AlreadyExists,
            format!(
                "checkpoint files already exist in the reserved directory at or after starting superbatch {start_superbatch}. Move them elsewhere or delete them before starting:\n{paths}"
            ),
        ))
    }

    fn prune_after_sync(
        &mut self,
        mut sync: impl FnMut(&Path) -> io::Result<()>,
    ) -> io::Result<()> {
        // Existing directory entries may be unsynced after an interrupted save.
        for directory in self.directory.ancestors() {
            let sync_path = if directory.as_os_str().is_empty() {
                Path::new(".")
            } else {
                directory
            };
            if let Err(e) = sync(sync_path)
                && !matches!(e.kind(), ErrorKind::Unsupported | ErrorKind::InvalidInput)
            {
                return Err(io::Error::new(
                    e.kind(),
                    format!("cannot sync {}: {e}", sync_path.display()),
                ));
            }
            if !self.sync_ancestors || directory == self.output_dir {
                break;
            }
        }
        self.sync_ancestors = false;
        self.prune()
    }

    fn matching_regular_bin(path: &Path) -> io::Result<Option<PathBuf>> {
        let bin = if path
            .extension()
            .is_some_and(|extension| extension == "json")
        {
            path.with_extension("").with_extension("bin")
        } else {
            path.with_extension("bin")
        };
        match std::fs::symlink_metadata(&bin) {
            Ok(metadata) => Ok((!metadata.is_dir()).then_some(bin)),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(crate::artifact::path_error(&bin, error)),
        }
    }

    fn warn_regular_checkpoint(bin: &Path) {
        eprintln!(
            "[train] warning: skipping regular checkpoint in the reserved directory: {}",
            bin.display()
        );
    }

    fn prune(&self) -> io::Result<()> {
        let mut checkpoints = self.files(".ckpt")?;
        checkpoints.sort_by_key(|(sb, _)| std::cmp::Reverse(*sb));
        let mut complete = 0;
        let mut oldest_retained = None;
        let mut protected_sidecars = std::collections::HashSet::new();
        for (sb, path) in checkpoints {
            let sidecar = path.with_extension("loader.json");
            if let Some(bin) = Self::matching_regular_bin(&path)? {
                if complete == 2 {
                    Self::warn_regular_checkpoint(&bin);
                    protected_sidecars.insert(sidecar);
                }
            } else if complete == 2 {
                Self::remove(&path)?;
                Self::remove(&sidecar)?;
            } else if sidecar.is_file() {
                complete += 1;
                oldest_retained = Some(sb);
            }
        }
        if complete == 2
            && let Some(cutoff) = oldest_retained
        {
            for (sb, path) in self.files(".loader.json")? {
                if sb < cutoff && !protected_sidecars.contains(&path) {
                    if let Some(bin) = Self::matching_regular_bin(&path)? {
                        Self::warn_regular_checkpoint(&bin);
                    } else {
                        Self::remove(&path)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn remove(path: &Path) -> io::Result<()> {
        match std::fs::remove_file(path) {
            Ok(()) => println!("[train] latest checkpoint pruned: {}", path.display()),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => {
                return Err(crate::artifact::path_error(path, e));
            }
        }
        Ok(())
    }
}

/// 秒数を `1h23m45s` / `12m05s` / `42s` 形式に整形する (`??` if not finite)。
fn format_hms(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "??".to_string();
    }
    let total = secs as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h{m:02}m{s:02}s")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::schedule::{
        ConstantLR, ConstantWDL, LinearDecayLR, LinearWDL, LrSchedulerEnum, SequenceLR,
        SequenceWDL, StepLR, WdlSchedulerEnum,
    };

    fn sample_psv_path() -> PathBuf {
        // crates/nnue-train/Cargo.toml から相対で shogi-format/tests/data/sample.psv。
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/nnue-train has a parent dir")
            .join("shogi-format/tests/data/sample.psv")
    }

    /// loop driver の挙動 (step 回数 / checkpoint path / bucket 受け渡し) を検証する
    /// 最小 backend。GPU には触らず、loss は単調減少する dummy 値を返す。
    pub(crate) struct MockBackend {
        steps: usize,
        step_loss: Option<(usize, f64)>,
        pending_losses: std::collections::VecDeque<f64>,
        flush_calls: usize,
        saves: Vec<PathBuf>,
        /// raw resume checkpoint の保存呼び出し (path, superbatch)。
        resume_saves: Vec<(PathBuf, usize)>,
        resume_lr_horizons: Vec<Option<usize>>,
        /// `save_resume_checkpoint` に渡された producer run id (呼び出し順)。
        resume_run_ids: Vec<String>,
        last_buckets: Vec<i32>,
        max_batch_positions: usize,
        seen_lr: Vec<f32>,
        seen_wdl: Vec<WdlBlend>,
        validation_wdl: Vec<f32>,
        seen_scores: Vec<f32>,
        seen_features: Vec<Vec<i32>>,
        write_checkpoints: bool,
        bucketless: bool,
        packed: bool,
        control_updates: Vec<(usize, PathBuf, String)>,
        /// `validate_step` の呼び出し回数 (held-out validation の検証用)。
        validate_steps: usize,
        /// `read_fp16_clamp_count` の呼び出し回数。`--monitor-fp16-clamps` が
        /// sb 末に呼んだ回数の検証用。
        clamp_reads: usize,
        /// `read_fp16_clamp_count` が返す `(count, elems)` の擬似累積。`train_step`
        /// 1 回ごとに `(7, 100)` ずつ増やし、sb 末 delta が log line に反映される
        /// ことを確認する。
        clamp_count_sim: u64,
        clamp_elems_sim: u64,
    }

    impl MockBackend {
        pub(crate) fn new() -> Self {
            Self {
                steps: 0,
                step_loss: None,
                pending_losses: std::collections::VecDeque::new(),
                flush_calls: 0,
                saves: Vec::new(),
                resume_saves: Vec::new(),
                resume_lr_horizons: Vec::new(),
                resume_run_ids: Vec::new(),
                last_buckets: Vec::new(),
                max_batch_positions: 0,
                seen_lr: Vec::new(),
                seen_wdl: Vec::new(),
                validation_wdl: Vec::new(),
                seen_scores: Vec::new(),
                seen_features: Vec::new(),
                write_checkpoints: false,
                bucketless: false,
                packed: false,
                control_updates: vec![],
                validate_steps: 0,
                clamp_reads: 0,
                clamp_count_sim: 0,
                clamp_elems_sim: 0,
            }
        }

        fn with_file_writes(mut self) -> Self {
            self.write_checkpoints = true;
            self
        }
    }

    impl TrainerBackend for MockBackend {
        fn packed_index_allocator(&self) -> Option<std::sync::Arc<dyn IndexAllocator>> {
            self.packed.then(|| {
                std::sync::Arc::new(crate::packed_indices::PageableIndices)
                    as std::sync::Arc<dyn IndexAllocator>
            })
        }

        fn completed_steps(&self) -> u64 {
            self.steps as u64
        }

        fn train_step(
            &mut self,
            batch: &Batch,
            bucket_idx: &[i32],
            lr: f32,
            wdl_lambda: WdlBlend,
            loss: LossKind,
        ) -> io::Result<f64> {
            assert_eq!(
                bucket_idx.len(),
                if self.bucketless {
                    0
                } else {
                    batch.n_positions
                },
                "one bucket per position in bucketed training"
            );
            assert!(batch.n_positions <= batch.batch_size);
            assert!(lr > 0.0, "lr should be positive");
            assert!(
                loss.validate().is_ok(),
                "loss params should be valid: {loss}"
            );
            assert!(wdl_lambda.lambda.is_finite());
            assert!(
                bucket_idx.iter().all(|&b| (0..9).contains(&b)),
                "bucket in 0..9: {bucket_idx:?}"
            );
            self.steps += 1;
            for (step, path, text) in &self.control_updates {
                if *step == self.steps {
                    std::fs::write(path, text)?;
                }
            }
            self.last_buckets = bucket_idx.to_vec();
            self.max_batch_positions = self.max_batch_positions.max(batch.n_positions);
            self.seen_scores
                .extend_from_slice(&batch.score[..batch.n_positions]);
            assert_eq!(batch.packed.is_some(), self.packed);
            let [stm, nstm] = batch.active_rows();
            for (stm, nstm) in stm.zip(nstm) {
                self.seen_features.push([stm, nstm].concat());
            }
            self.seen_lr.push(lr);
            self.seen_wdl.push(wdl_lambda);
            self.clamp_count_sim += 7;
            self.clamp_elems_sim += 100;
            if let Some((step, value)) = self.step_loss
                && self.steps == step
            {
                return Ok(value);
            }
            // 単調減少する dummy loss (loss 推移の monotonic decreasing assertion 用)。
            Ok(1.0 / self.steps as f64)
        }

        fn flush_pending_loss(&mut self) -> io::Result<f64> {
            self.flush_calls += 1;
            Ok(self.pending_losses.pop_front().unwrap_or(0.0))
        }

        fn validate_step(
            &mut self,
            batch: &Batch,
            bucket_idx: &[i32],
            wdl_lambda: f32,
            loss: LossKind,
        ) -> io::Result<ValidationStepOutput> {
            assert_eq!(
                bucket_idx.len(),
                if self.bucketless {
                    0
                } else {
                    batch.n_positions
                },
                "one bucket per position in bucketed training"
            );
            assert!(wdl_lambda.is_finite());
            assert!(
                loss.validate().is_ok(),
                "loss params should be valid: {loss}"
            );
            self.validate_steps += 1;
            self.validation_wdl.push(wdl_lambda);
            // Integer scores give exact sums across batch boundaries.
            let net_output = batch.score[..batch.n_positions].to_vec();
            let weighted = matches!(
                loss,
                LossKind::Wrm { weight_boost_w1, .. } if weight_boost_w1 > 0.0
            );
            let mut weighted_loss_sum = 0.0;
            let mut weight_sum = 0.0;
            for &score in &net_output {
                let score = f64::from(score);
                let weight = if weighted { 1.0 + score.abs() } else { 1.0 };
                weighted_loss_sum += weight * score.powi(2);
                weight_sum += weight;
            }
            Ok(ValidationStepOutput {
                weighted_loss_sum,
                weight_sum,
                net_output,
            })
        }

        fn save_checkpoint(
            &mut self,
            path: &Path,
            _fv_scale: Option<i32>,
            _output_format: OutputFormat,
        ) -> io::Result<()> {
            self.saves.push(path.to_path_buf());
            if self.write_checkpoints {
                crate::artifact::write_atomic(path, |writer| {
                    writer.write_all(b"mock quantised checkpoint")
                })?;
            }
            Ok(())
        }

        fn save_resume_checkpoint(
            &mut self,
            path: &Path,
            superbatch: usize,
            producer: &CheckpointProducer,
            lr_horizon: Option<usize>,
        ) -> io::Result<()> {
            self.resume_saves.push((path.to_path_buf(), superbatch));
            self.resume_lr_horizons.push(lr_horizon);
            self.resume_run_ids.push(producer.run_id.to_string());
            if self.write_checkpoints {
                crate::artifact::write_atomic(path, |writer| {
                    writer.write_all(b"mock resume checkpoint")
                })?;
            }
            Ok(())
        }

        fn read_fp16_clamp_count(&mut self) -> io::Result<(u64, u64)> {
            self.clamp_reads += 1;
            Ok((self.clamp_count_sim, self.clamp_elems_sim))
        }
    }

    fn base_cfg() -> TrainingConfig {
        TrainingConfig {
            control_file: None,
            resume_checkpoint: None,
            resume_superbatch_override: false,
            resume_input: Default::default(),
            progress_coeff: None,
            net_id: "test".to_string(),
            feature_set: shogi_features::FeatureSet::HalfKaHmMerged.spec(),
            output_dir: unique_output_path("unused"),
            start_superbatch: 1,
            end_superbatch: 3,
            batches_per_superbatch: 2,
            batch_size: 8,
            save_rate: 2,
            latest_checkpoint_rate: None,
            fv_scale: Some(nnue_format::layerstack_weights::FV_SCALE),
            output_format: OutputFormat::Tatara,
            keep_raw_checkpoints: None,
            loss: LossKind::Sigmoid { scale: 1.0 / 290.0 },
            validation_wdl: None,
            wdl_jitter: Default::default(),
            score_drop_abs: None,
            sampling: Default::default(),
            score_clamp_abs: None,
            score_source: None,
            skip_mask: None,
            mix_sources: Vec::new(),
            mix_seed: 0,
            tree_sample_eval_only: false,
            teacher_shuffle_buffer_mib: 0,
            teacher_shuffle: false,
            teacher_shuffle_seed: 0,
            threads: 2,
            test_data: None,
            test_positions: None,
            test_tail_positions: None,
            compute_bucket: true,
            num_buckets: 9,
            monitor_fp16_clamps: false,
            monitor_active_features: false,
        }
    }

    fn unique_output_path(label: &str) -> PathBuf {
        static NEXT_PATH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        loop {
            let sequence = NEXT_PATH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "nnue-train-trainer-{label}-{}-{sequence}",
                std::process::id()
            ));
            if !path.exists() {
                return path;
            }
        }
    }

    fn temp_output_dir(label: &str) -> PathBuf {
        let dir = unique_output_path(label);
        std::fs::create_dir_all(&dir).expect("create temporary output directory");
        dir
    }

    fn sample_hcpe_path() -> PathBuf {
        sample_psv_path().with_extension("hcpe")
    }

    #[test]
    fn optimizer_step_cycle_continues_across_changed_batch_geometry() {
        use crate::schedule::StepOneCycleLR;
        let lr = LrSchedulerEnum::StepOneCycle(StepOneCycleLR::new(0.01, 0.3, 25.0, 100.0, 10));
        let dir = tempfile::tempdir().unwrap();
        let cfg = TrainingConfig {
            output_dir: dir.path().into(),
            batch_size: 4,
            batches_per_superbatch: 2,
            end_superbatch: 2,
            save_rate: 100,
            threads: 1,
            ..base_cfg()
        };
        let mut before = MockBackend::new();
        run(
            &mut before,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &lr,
            &ConstantWDL { value: 0.0 },
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(before.completed_steps(), 4);
        let mut after = MockBackend::new();
        after.steps = before.steps;
        let resumed = TrainingConfig {
            batch_size: 2,
            batches_per_superbatch: 4,
            start_superbatch: 3,
            end_superbatch: 5,
            ..cfg
        };
        run(
            &mut after,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &lr,
            &ConstantWDL { value: 0.0 },
            &resumed,
            None,
        )
        .unwrap();
        assert_eq!(after.completed_steps(), 16);
        for (step, value) in before.seen_lr.iter().chain(&after.seen_lr).enumerate() {
            assert_eq!(value.to_bits(), lr.lr_at_step(0, 1, step as u64).to_bits());
        }
        assert!(after.seen_lr.windows(2).any(|v| v[0] != v[1]));
        assert_eq!(after.seen_lr[5..], vec![lr.lr_at_step(0, 1, 9); 7]);
    }

    #[test]
    fn wsd_branch_continues_trunk_updates_with_a_shorter_decay() {
        use crate::schedule::{WsdLR, WsdPhases};
        let trunk = LrSchedulerEnum::Wsd(WsdLR::new(
            0.01,
            25.0,
            1e3,
            WsdPhases::new(40, 0.05, 0.45),
            true,
        ));
        let branch = LrSchedulerEnum::Wsd(WsdLR::new(
            0.01,
            25.0,
            1e3,
            WsdPhases::new(12, 0.05, 0.45),
            true,
        ));
        let dir = tempfile::tempdir().unwrap();
        let cfg = TrainingConfig {
            output_dir: dir.path().into(),
            batch_size: 4,
            batches_per_superbatch: 2,
            end_superbatch: 2,
            save_rate: 100,
            threads: 1,
            ..base_cfg()
        };
        let mut before = MockBackend::new();
        let wdl = ConstantWDL { value: 0.0 };
        run(
            &mut before,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &trunk,
            &wdl,
            &cfg,
            None,
        )
        .unwrap();
        let mut after = MockBackend::new();
        after.steps = before.steps;
        let resumed = TrainingConfig {
            batches_per_superbatch: 4,
            start_superbatch: 3,
            end_superbatch: 5,
            ..cfg
        };
        run(
            &mut after,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &branch,
            &wdl,
            &resumed,
            None,
        )
        .unwrap();
        assert_eq!(after.completed_steps(), 16);
        for (step, value) in before.seen_lr.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                trunk.lr_at_step(0, 1, step as u64).to_bits()
            );
        }
        for (offset, value) in after.seen_lr.iter().enumerate() {
            let step = 4 + offset as u64;
            assert_eq!(value.to_bits(), branch.lr_at_step(0, 1, step).to_bits());
        }
        assert_eq!(before.seen_lr[3], 0.01);
        assert_eq!(after.seen_lr[..3], [0.01; 3]);
        assert_eq!(after.seen_lr[7..], vec![branch.lr_at_step(0, 1, 11); 5]);
        assert!(after.seen_lr[7] < 1e-6);
    }

    #[test]
    fn tree_sample_flag_reaches_external_and_tail_heldout() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("samples.psv");
        let mut bytes = std::fs::read(sample_psv_path()).unwrap()[..32 * 40].to_vec();
        for (i, record) in bytes.chunks_exact_mut(40).enumerate() {
            record[39] = if i == 16 { 2 } else { 0 };
        }
        std::fs::write(&path, bytes).unwrap();
        for tail in [false, true] {
            let cfg = TrainingConfig {
                tree_sample_eval_only: true,
                test_data: (!tail).then_some(path.clone()),
                test_tail_positions: tail.then_some(16),
                batch_size: 16,
                test_positions: Some(32),
                ..base_cfg()
            };
            let mut backend = MockBackend::new();
            let error = run(
                &mut backend,
                &[&path],
                &BucketMode::KingRank9,
                &StepLR {
                    start: 1.0e-3,
                    gamma: 0.9,
                    step: 1,
                },
                &ConstantWDL { value: 0.5 },
                &cfg,
                None,
            )
            .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("held-out PSV record 16"));
            assert_eq!(backend.steps, 0);
        }
    }

    #[test]
    fn run_trains_on_hcpe_data() {
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = base_cfg();
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_hcpe_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("HCPE training data is accepted");
        assert_eq!(backend.steps, 6);
        assert_eq!(backend.max_batch_positions, cfg.batch_size);
    }

    #[test]
    fn run_counts_hcpe_tail_positions_in_38_byte_records() {
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            test_tail_positions: Some(100),
            test_positions: Some(TILED_BATCH_ALIGNMENT),
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        let error = run(
            &mut backend,
            &[sample_hcpe_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect_err("a 100-position tail leaves no HCPE training records");
        assert!(error.to_string().contains("has 100 records"), "{error}");
        assert_eq!(backend.steps, 0);
    }

    #[test]
    fn run_rejects_hcpe_with_dual_label_scores() {
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            score_source: Some(ScoreSource::DualLabel(DualLabelMode::Gated)),
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        for name in ["teacher.hcpe", "teacher.HCPE"] {
            let error = run(
                &mut backend,
                &[Path::new(name)],
                &progress,
                &lr,
                &wdl,
                &cfg,
                None,
            )
            .expect_err("dual-label needs the PSV reserved fields");
            assert!(
                error
                    .to_string()
                    .contains("--dual-label-psv requires PSV input"),
                "{error}"
            );
        }
        assert_eq!(backend.steps, 0);
    }

    fn run_drives_superbatches_with_threads(threads: usize) {
        let progress = ShogiProgressKPAbs; // zero weights → p = sigmoid(0) = 0.5 → bucket 4
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            threads,
            ..base_cfg()
        };
        let mut backend = MockBackend::new();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");

        // 3 superbatch × 2 batch = 6 train_step。
        assert_eq!(backend.steps, 6);
        assert_eq!(
            backend.max_batch_positions, cfg.batch_size,
            "every batch fully filled (file wraps)"
        );
        // save_rate=2 → sb 2 (2 % 2 == 0) と sb 3 (== end_superbatch) で save。
        assert_eq!(
            backend.saves,
            vec![
                cfg.output_dir.join("test-2.bin"),
                cfg.output_dir.join("test-3.bin"),
            ]
        );
        // raw resume checkpoint は同 superbatch で `{net_id}-{sb}.ckpt` に保存される。
        assert_eq!(
            backend.resume_saves,
            vec![
                (cfg.output_dir.join("test-2.ckpt"), 2),
                (cfg.output_dir.join("test-3.ckpt"), 3),
            ]
        );
        // 各 superbatch で lr が gamma 倍 (StepLR step=1, gamma=0.9)。batch 内は一定。
        // (lr は train_step 呼び出し順 = run の loop 順で決まり、dataloader の worker
        // 順序には依らない。)
        assert!((backend.seen_lr[0] - 1.0e-3).abs() < 1e-9);
        assert!((backend.seen_lr[2] - 1.0e-3 * 0.9).abs() < 1e-9); // 2nd superbatch, 1st batch
        // zero-weight progress → 全 position が bucket 4。
        assert!(!backend.last_buckets.is_empty());
        assert!(
            backend.last_buckets.iter().all(|&b| b == 4),
            "got {:?}",
            backend.last_buckets
        );
    }

    #[test]
    fn run_drives_superbatches_and_writes_checkpoints_single_worker() {
        // threads=1: 決定論的逐次 read 相当のパス。
        run_drives_superbatches_with_threads(1);
    }

    #[test]
    fn run_drives_superbatches_and_writes_checkpoints_multi_worker() {
        // threads>=2: 並列パース。順序は非決定的でも step 回数 / checkpoint / bucket /
        // lr schedule は不変。
        run_drives_superbatches_with_threads(4);
    }

    #[test]
    fn run_with_start_superbatch_offset_resumes_loop_and_lr_schedule() {
        // `start_superbatch != 1` (resume) で呼んだとき:
        //  - 正しい step 回数 (start..=end の superbatch 数 × batches/sb)
        //  - checkpoint / resume-checkpoint が start..=end の番号で命名される
        //  - lr schedule が offset を反映する (StepLR sb=3 = start * gamma^2)
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            start_superbatch: 3,
            end_superbatch: 5,
            save_rate: 2, // sb 4 (4 % 2 == 0) と sb 5 (== end) で save
            threads: 1,
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");

        // 3 superbatch (3,4,5) × 2 batch = 6 step。
        assert_eq!(backend.steps, 6);
        // save_rate=2 → sb 4, sb 5。番号は start_superbatch offset を反映。
        assert_eq!(
            backend.saves,
            vec![
                cfg.output_dir.join("test-4.bin"),
                cfg.output_dir.join("test-5.bin"),
            ]
        );
        assert_eq!(
            backend.resume_saves,
            vec![
                (cfg.output_dir.join("test-4.ckpt"), 4),
                (cfg.output_dir.join("test-5.ckpt"), 5),
            ]
        );
        // lr schedule: sb 3 (1st batch) = start * gamma^((3-1)/1) = start * gamma^2。
        // StepLR は `start * gamma^((sb-1)/step)` (resume 時は sb を渡せば自動で正しい lr)。
        let expected_sb3 = 1.0e-3 * 0.9_f32 * 0.9_f32;
        assert!(
            (backend.seen_lr[0] - expected_sb3).abs() < 1e-9,
            "sb3 lr = {} expected {expected_sb3}",
            backend.seen_lr[0]
        );
        // sb 5 (5th step = 1st batch of sb 5) = start * gamma^4。
        let expected_sb5 = 1.0e-3 * 0.9_f32.powi(4);
        assert!(
            (backend.seen_lr[4] - expected_sb5).abs() < 1e-9,
            "sb5 lr = {} expected {expected_sb5}",
            backend.seen_lr[4]
        );
    }

    /// experiment.json テスト用の最小 `Params` (sigmoid loss、held-out 既定 None)。
    fn experiment_params() -> crate::experiment::Params {
        crate::experiment::Params {
            threat_width: None,
            qat: "off".into(),
            trainer_build: None,
            trainer_backend: None,
            architecture: "LayerStack-1536-16-32-9bucket".to_string(),
            feature_set: "halfka-hm-merged".to_string(),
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
            progress_coeff: None,
            lr: 1.0e-3,
            lr_gamma: 0.9,
            lr_step: 1,
            qat_warmup_steps: None,
            lr_total_steps: None,
            lr_schedule: "start 0.001 gamma 0.9 drop every 1 superbatches".to_string(),
            batch_size: 8,
            batches_per_superbatch: 2,
            superbatches: 3,
            start_superbatch: 1,
            wdl: 0.0,
            start_wdl: None,
            end_wdl: None,
            wdl_cycle_delta: None,
            wdl_cycle_warmup_pct: None,
            wdl_schedule_superbatch: None,
            validation_wdl: None,
            wdl_jitter: Default::default(),
            wdl_ignore_draws: false,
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
            loss_kind: "sigmoid".to_string(),
            wrm_in_scaling: None,
            wrm_in_offset: None,
            wrm_nnue2score: None,
            wrm_target_offset: None,
            wrm_target_scaling: None,
            wrm_pow_exp: None,
            wrm_qp_asymmetry: None,
            wrm_weight_boost_w1: None,
            wrm_weight_boost_w2: None,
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
            ft_fp16: false,
            ft_fp16_out: false,
            fp16_opt_state: false,
            teacher_shuffle_buffer_mib: 0,
            teacher_shuffle: false,
            teacher_shuffle_seed: 0,
            threads: 1,
        }
    }

    fn experiment_logger(path: PathBuf, id: &str) -> ExperimentLogger {
        use crate::experiment::{DataInfo, ExperimentDoc};

        let doc = ExperimentDoc::new(
            id.to_string(),
            id.to_string(),
            1_747_000_000,
            None,
            vec![
                "nnue-train".to_string(),
                "--data".to_string(),
                "sample.psv".to_string(),
            ],
            None,
            None,
            experiment_params(),
            DataInfo {
                name: "sample.psv".to_string(),
                positions: 1_000,
                total_positions: 0,
                dataset_passes: 0.0,
            },
            Some(nnue_format::layerstack_weights::FV_SCALE),
        );
        ExperimentLogger::new(path, doc)
    }

    #[test]
    fn packed_batches_train_and_resume_like_padded_batches() {
        let dir = tempfile::tempdir().unwrap();
        let path = sample_psv_path();
        let train = |packed, cfg: &TrainingConfig| {
            let mut backend = MockBackend::new().with_file_writes();
            backend.packed = packed;
            run(
                &mut backend,
                std::slice::from_ref(&path),
                &ShogiProgressKPAbs,
                &ConstantLR { value: 1e-3 },
                &ConstantWDL { value: 0.0 },
                cfg,
                None,
            )
            .unwrap();
            (backend.seen_features, backend.seen_scores)
        };
        let state = |output: &Path, superbatch: usize| {
            crate::loader_state::LoaderState::load(&output.join(format!("test-{superbatch}.ckpt")))
                .unwrap()
                .expect("loader state")
        };
        for (window_mib, filtered) in [(0, false), (1, false), (0, true), (1, true)] {
            let config = |name: &str| TrainingConfig {
                batch_size: 16,
                output_dir: dir.path().join(format!("{name}-{window_mib}-{filtered}")),
                batches_per_superbatch: 5,
                end_superbatch: 4,
                save_rate: 1,
                threads: 3,
                test_data: Some(path.clone()),
                test_positions: Some(32),
                teacher_shuffle_buffer_mib: window_mib,
                teacher_shuffle: window_mib != 0,
                mix_sources: vec![crate::dataloader::MixSource::new(path.clone(), 0.25)],
                sampling: crate::sampling::Sampling {
                    bucket_keep_rates: filtered.then(|| vec![0.6; 9]),
                    ..Default::default()
                },
                ..base_cfg()
            };
            let padded = config("padded");
            let expected = train(false, &padded);
            let packed = config("packed");
            assert_eq!(train(true, &packed), expected);
            for superbatch in 1..=4 {
                assert_eq!(
                    format!("{:?}", state(&packed.output_dir, superbatch)),
                    format!("{:?}", state(&padded.output_dir, superbatch)),
                );
            }

            let resumed = TrainingConfig {
                start_superbatch: 3,
                resume_checkpoint: Some(padded.output_dir.join("test-2.ckpt")),
                ..config("resumed")
            };
            let (features, scores) = train(true, &resumed);
            let consumed = 2 * 5 * 16;
            assert_eq!(features, expected.0[consumed..]);
            assert_eq!(scores, expected.1[consumed..]);
            assert_eq!(
                format!("{:?}", state(&resumed.output_dir, 4)),
                format!("{:?}", state(&padded.output_dir, 4)),
            );
        }
    }

    #[test]
    fn skip_mask_records_counts_preserves_validation_and_checks_restore_identity() {
        let dir = tempfile::tempdir().unwrap();
        let path = sample_psv_path();
        let mask = dir.path().join("skip.bin");
        let bits = [[0xff; 6].as_slice(), &[0; 7]].concat();
        std::fs::write(&mask, &bits).unwrap();
        let lr = StepLR {
            start: 1e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let mut validation_loss = None;
        for enabled in [false, true] {
            let output = tempfile::tempdir_in(dir.path()).unwrap();
            let json_path = output.path().join("experiment.json");
            let cfg = TrainingConfig {
                batch_size: 16,
                output_dir: output.path().into(),
                batches_per_superbatch: 1,
                end_superbatch: 1,
                save_rate: 1,
                threads: 1,
                test_data: Some(path.clone()),
                test_positions: Some(96),
                skip_mask: enabled.then(|| mask.clone()),
                mix_sources: vec![crate::dataloader::MixSource::new(path.clone(), 0.25)],
                ..base_cfg()
            };
            let mut backend = MockBackend::new().with_file_writes();
            let mut logger = experiment_logger(json_path.clone(), "mask-filter");
            run(
                &mut backend,
                std::slice::from_ref(&path),
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                &cfg,
                Some(&mut logger),
            )
            .unwrap();
            let value: serde_json::Value =
                serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
            let loss = value["history"][0]["test_loss"].as_f64().unwrap();
            if enabled {
                assert_eq!(Some(loss), validation_loss);
                let counts = value["results"]["skipped_by_mask"].as_array().unwrap();
                assert_eq!(counts.len(), 2);
                assert!(counts[0].as_u64().unwrap() >= 48);
                assert_eq!(counts[1], 0);
            } else {
                validation_loss = Some(loss);
                assert!(value["results"].get("skipped_by_mask").is_none());
            }

            let mut resumed = TrainingConfig {
                start_superbatch: 2,
                end_superbatch: 2,
                resume_checkpoint: Some(output.path().join("test-1.ckpt")),
                ..cfg
            };
            let mut train = |cfg: &TrainingConfig| {
                run(
                    &mut backend,
                    std::slice::from_ref(&path),
                    &ShogiProgressKPAbs,
                    &lr,
                    &wdl,
                    cfg,
                    None,
                )
            };
            resumed.skip_mask = (!enabled).then(|| mask.clone());
            assert!(
                train(&resumed)
                    .unwrap_err()
                    .to_string()
                    .contains("skip_mask")
            );
            resumed.skip_mask = enabled.then(|| mask.clone());
            if enabled {
                let mut changed = bits.clone();
                changed[0] ^= 1;
                std::fs::write(&mask, changed).unwrap();
                assert!(
                    train(&resumed)
                        .unwrap_err()
                        .to_string()
                        .contains("skip_mask")
                );
                std::fs::write(&mask, &bits).unwrap();
            }
            train(&resumed).unwrap();

            resumed.skip_mask = (!enabled).then(|| mask.clone());
            resumed.resume_input = crate::loader_state::ResumeInput::Restart;
            train(&resumed).unwrap();
            resumed.resume_input = crate::loader_state::ResumeInput::Restore;
            resumed.resume_superbatch_override = true;
            train(&resumed).unwrap();
        }
    }

    #[test]
    fn skip_in_check_records_counts_preserves_validation_and_rejects_changed_resume() {
        for enabled in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let json_path = dir.path().join("experiment.json");
            let mut logger = experiment_logger(json_path.clone(), "check-filter");
            let cfg = TrainingConfig {
                batch_size: 16,
                output_dir: dir.path().into(),
                batches_per_superbatch: 1,
                end_superbatch: 1,
                save_rate: 1,
                threads: 1,
                test_data: Some(sample_psv_path()),
                test_positions: Some(96),
                sampling: crate::sampling::Sampling {
                    skip_in_check: enabled,
                    ..Default::default()
                },
                ..base_cfg()
            };
            let lr = StepLR {
                start: 1e-3,
                gamma: 0.9,
                step: 1,
            };
            let wdl = ConstantWDL { value: 0.0 };
            let mut backend = MockBackend::new().with_file_writes();
            run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                &cfg,
                Some(&mut logger),
            )
            .unwrap();
            let value: serde_json::Value =
                serde_json::from_slice(&std::fs::read(json_path).unwrap()).unwrap();
            assert!(value["history"][0]["test_loss"].is_number());
            if enabled {
                assert!(value["results"]["skipped_in_check"][0].as_u64().unwrap() > 0);
            } else {
                assert!(value["results"].get("skipped_in_check").is_none());
            }
            let checkpoint = dir.path().join("test-1.ckpt");
            let state = crate::loader_state::LoaderState::load(&checkpoint)
                .unwrap()
                .unwrap();
            assert_eq!(
                state.settings["sampling"].get("skip_in_check"),
                enabled.then_some(&serde_json::Value::Bool(true))
            );
            let mut changed = TrainingConfig {
                start_superbatch: 2,
                end_superbatch: 2,
                resume_checkpoint: Some(checkpoint),
                ..cfg
            };
            changed.sampling.skip_in_check = !enabled;
            let error = run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                &changed,
                None,
            )
            .unwrap_err();
            assert!(error.to_string().contains("sampling"), "{error}");
            changed.sampling.skip_in_check = enabled;
            run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                &changed,
                None,
            )
            .unwrap();
            changed.sampling.skip_in_check = !enabled;
            for mode in ["restart", "explicit_superbatch", "missing_sidecar"] {
                let output = tempfile::tempdir().unwrap();
                changed.output_dir = output.path().into();
                changed.resume_input = if mode == "restart" {
                    crate::loader_state::ResumeInput::Restart
                } else {
                    crate::loader_state::ResumeInput::Restore
                };
                changed.resume_superbatch_override = mode == "explicit_superbatch";
                if mode == "missing_sidecar" {
                    let legacy = output.path().join("legacy.ckpt");
                    std::fs::copy(changed.resume_checkpoint.as_ref().unwrap(), &legacy).unwrap();
                    changed.resume_checkpoint = Some(legacy);
                }
                run(
                    &mut backend,
                    &[sample_psv_path()],
                    &ShogiProgressKPAbs,
                    &lr,
                    &wdl,
                    &changed,
                    None,
                )
                .unwrap_or_else(|error| panic!("{mode}: {error}"));
            }
        }
    }

    #[test]
    fn non_finite_training_loss_preserves_completed_checkpoints() {
        for loss in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for from_pending in [false, true] {
                for completed in [0, 1] {
                    let dir = temp_output_dir("non-finite-loss");
                    let json_path = dir.join("experiment.json");
                    let mut logger = experiment_logger(json_path.clone(), "non-finite-loss");
                    let cfg = TrainingConfig {
                        output_dir: dir.clone(),
                        batches_per_superbatch: 1,
                        save_rate: 1,
                        keep_raw_checkpoints: Some(1),
                        threads: 1,
                        ..base_cfg()
                    };
                    let mut backend = MockBackend::new().with_file_writes();
                    if from_pending {
                        backend
                            .pending_losses
                            .extend(std::iter::repeat_n(0.0, completed));
                        backend.pending_losses.push_back(loss);
                    } else {
                        backend.step_loss = Some((completed + 1, loss));
                    }
                    let error = run(
                        &mut backend,
                        &[sample_psv_path()],
                        &ShogiProgressKPAbs,
                        &StepLR {
                            start: 1e-3,
                            gamma: 0.9,
                            step: 1,
                        },
                        &ConstantWDL { value: 0.0 },
                        &cfg,
                        Some(&mut logger),
                    )
                    .unwrap_err();
                    assert!(error.to_string().contains("non-finite training loss"));
                    assert_eq!(backend.steps, completed + 1);
                    assert_eq!(backend.flush_calls, completed + 1);
                    assert_eq!(backend.saves.len(), completed);
                    assert_eq!(backend.resume_saves.len(), completed);
                    assert!(!dir.join(format!("test-{}.bin", completed + 1)).exists());
                    assert!(!dir.join(format!("test-{}.ckpt", completed + 1)).exists());
                    if completed == 1 {
                        assert_eq!(
                            std::fs::read(dir.join("test-1.bin")).unwrap(),
                            b"mock quantised checkpoint"
                        );
                        assert_eq!(
                            std::fs::read(dir.join("test-1.ckpt")).unwrap(),
                            b"mock resume checkpoint"
                        );
                    }
                    let value: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(&json_path).unwrap()).unwrap();
                    assert_eq!(value["status"], "running");
                    assert_eq!(value["results"]["interrupted"], true);
                    assert_eq!(value["results"]["failure_reason"], error.to_string());
                    assert_eq!(value["history"].as_array().unwrap().len(), completed);
                    assert_eq!(
                        value["checkpoints"].as_array().unwrap().len(),
                        completed * 2
                    );
                    std::fs::remove_dir_all(dir).unwrap();
                }
            }
        }
    }

    #[test]
    fn loss_accumulation_overflow_fails_without_an_experiment_logger() {
        let mut backend = MockBackend::new();
        backend.step_loss = Some((1, f64::MAX));
        backend.pending_losses.push_back(f64::MAX);
        let cfg = TrainingConfig {
            batches_per_superbatch: 1,
            threads: 1,
            ..base_cfg()
        };
        let error = run(
            &mut backend,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &StepLR {
                start: 1e-3,
                gamma: 0.9,
                step: 1,
            },
            &ConstantWDL { value: 0.0 },
            &cfg,
            None,
        )
        .unwrap_err();
        assert!(error.to_string().contains("non-finite training loss"));
        assert!(backend.saves.is_empty());
        assert!(backend.resume_saves.is_empty());
    }

    #[test]
    fn long_output_paths_allow_training_and_resume() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("training".repeat(21));
        let output = root.join("checkpoints".repeat(16));
        let experiment_path = root.join("experiment".repeat(16)).join("experiment.json");
        let history_path = output.join("control_history.jsonl");
        let mut logger = experiment_logger(experiment_path.clone(), "long-path");
        let cfg = TrainingConfig {
            output_dir: output.clone(),
            batch_size: 8,
            batches_per_superbatch: 1,
            end_superbatch: 2,
            save_rate: 1,
            threads: 1,
            ..base_cfg()
        };
        let lr = StepLR {
            start: 1e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let progress = ShogiProgressKPAbs;
        let mut backend = MockBackend::new().with_file_writes();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            Some(&mut logger),
        )?;

        let checkpoint = output.join("test-2.ckpt");
        let sidecar = checkpoint.with_extension("loader.json");
        let network = checkpoint.with_extension("bin");
        for path in [&sidecar, &checkpoint, &network, &experiment_path] {
            assert!(path.as_os_str().to_string_lossy().chars().count() > 260);
            assert!(crate::artifact::open(path)?.metadata()?.len() > 0);
        }
        append_control_history(&history_path, &serde_json::json!({"superbatch": 2}))?;
        assert!(!std::fs::read(&history_path)?.is_empty());

        let resumed = TrainingConfig {
            start_superbatch: 3,
            end_superbatch: 3,
            resume_checkpoint: Some(checkpoint),
            ..cfg
        };
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &resumed,
            None,
        )?;
        let state = crate::loader_state::LoaderState::load(&output.join("test-3.ckpt"))?;
        assert!(state.is_some());
        assert_eq!(backend.steps, 3);
        Ok(())
    }

    #[test]
    fn run_writes_experiment_json() {
        // `run` に ExperimentLogger を渡すと、run 完了時に status "completed" の
        // experiment.json が書かれ、history が superbatch 数、checkpoints が
        // 保存した .bin/.ckpt 名で埋まることを検証する。
        let dir = std::env::temp_dir().join(format!(
            "nnue-train-exp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let json_path = dir.join("experiments").join("exp-test.json");

        let mut logger = experiment_logger(json_path.clone(), "exp-test");

        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = base_cfg(); // start 1, end 3, save_rate 2
        let mut backend = MockBackend::new();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            Some(&mut logger),
        )
        .expect("run ok");

        let raw = std::fs::read_to_string(&json_path).expect("experiment.json written");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        assert_eq!(v["status"], "completed");
        // start 1 .. end 3 → history 3 点。
        assert_eq!(v["history"].as_array().expect("history array").len(), 3);
        // save_rate 2 → sb 2, sb 3 で checkpoint。各 .bin + .ckpt = 4 件。
        assert_eq!(
            v["checkpoints"]
                .as_array()
                .expect("checkpoints array")
                .len(),
            4
        );
        assert_eq!(v["results"]["interrupted"], false);
        // resume checkpoint には logger の run id が渡される (`*.ckpt` の producer
        // run id 埋め込み経路)。sb 2 / sb 3 の 2 回とも実験ログの id と一致する。
        assert_eq!(backend.resume_run_ids, vec!["exp-test", "exp-test"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_stops_before_training_when_experiment_json_cannot_be_written() {
        let output_dir = temp_output_dir("exp-unwritable");
        let blocker = output_dir.join("experiments");
        std::fs::write(&blocker, b"not a directory").expect("write blocker file");
        let mut logger = experiment_logger(blocker.join("exp-test.json"), "exp-test");
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let mut backend = MockBackend::new();

        let error = run(
            &mut backend,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &lr,
            &ConstantWDL { value: 0.0 },
            &base_cfg(),
            Some(&mut logger),
        )
        .unwrap_err();

        assert!(error.to_string().contains("failed to write experiment log"));
        assert_eq!(backend.steps, 0);
        assert!(backend.saves.is_empty());
        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn control_stops_after_current_superbatch_and_records_completion() {
        let output_dir = temp_output_dir("stop-current");
        std::fs::write(
            output_dir.join("control.json"),
            r#"{"target_superbatches": 1}"#,
        )
        .expect("write control.json");
        let experiment_path = output_dir.join("experiment.json");
        let mut logger = experiment_logger(experiment_path.clone(), "control-stop");
        let cfg = TrainingConfig {
            output_dir: output_dir.clone(),
            threads: 1,
            ..base_cfg()
        };
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let mut backend = MockBackend::new().with_file_writes();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            Some(&mut logger),
        )
        .expect("controlled run ok");

        assert_eq!(backend.steps, cfg.batches_per_superbatch);
        assert_eq!(backend.saves, vec![output_dir.join("test-1.bin")]);
        assert_eq!(
            backend.resume_saves,
            vec![(output_dir.join("test-1.ckpt"), 1)]
        );
        assert!(output_dir.join("test-1.bin").is_file());
        assert!(output_dir.join("test-1.ckpt").is_file());

        let experiment: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&experiment_path).expect("read experiment.json"),
        )
        .expect("parse experiment.json");
        assert_eq!(experiment["status"], "completed");
        assert_eq!(experiment["results"]["target_superbatches"], 1);
        assert_eq!(experiment["history"].as_array().unwrap().len(), 1);
        assert_eq!(experiment["checkpoints"].as_array().unwrap().len(), 2);

        let history = std::fs::read_to_string(output_dir.join("control_history.jsonl"))
            .expect("read control history");
        let records: Vec<serde_json::Value> = history
            .lines()
            .map(|line| serde_json::from_str(line).expect("valid history record"))
            .collect();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["type"], "control");
        assert_eq!(records[0]["target_superbatches"], 1);
        assert_eq!(records[0]["superbatch"], 1);
        assert!(records[0]["timestamp"].as_str().unwrap().ends_with('Z'));

        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn control_target_below_current_superbatch_clamps_to_current() {
        // run 途中で現在 sb より小さい (ただし start 以上の) target を書いた
        // 「今すぐ止めたい」ケース: 実効 target は現在 sb に clamp され、history
        // にも clamp 後の値が記録される。
        let output_dir = temp_output_dir("clamp-current");
        let control_path = output_dir.join("control.json");
        let history_path = output_dir.join("control_history.jsonl");
        std::fs::write(&control_path, r#"{"target_superbatches": 3}"#).expect("write control.json");
        let mut control = ControlState::new(8);

        let applied = apply_control(&control_path, &history_path, &mut control, 5, 1, None);

        assert_eq!(applied, Some(5));
        assert_eq!(control.effective_target, 5);
        let history = std::fs::read_to_string(&history_path).expect("read control history");
        let record: serde_json::Value =
            serde_json::from_str(history.lines().next().expect("one record"))
                .expect("valid history record");
        assert_eq!(record["target_superbatches"], 5);
        assert_eq!(record["superbatch"], 5);
        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn repeated_stale_control_warning_is_deduplicated() {
        let mut control = ControlState::new(5);

        assert!(control.should_warn_stale(2));
        assert!(!control.should_warn_stale(2));
        assert!(control.should_warn_stale(1));
        control.ignored_stale_target = None;
        assert!(control.should_warn_stale(2));
    }

    #[test]
    fn extension_warning_is_requested_once_per_run() {
        for mut control in [ControlState::new(3), ControlState::new(3)] {
            assert!(control.should_warn_extension());
            assert!(!control.should_warn_extension());
            assert!(!control.should_warn_extension());
        }
    }

    #[test]
    fn stale_control_before_resume_start_is_ignored() {
        let output_dir = temp_output_dir("resume-stale");
        std::fs::write(
            output_dir.join("control.json"),
            r#"{"target_superbatches": 2}"#,
        )
        .expect("write stale control.json");
        let cfg = TrainingConfig {
            output_dir: output_dir.clone(),
            start_superbatch: 3,
            end_superbatch: 5,
            save_rate: 10,
            threads: 1,
            ..base_cfg()
        };
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let mut backend = MockBackend::new().with_file_writes();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("stale control must not stop resumed training");

        assert_eq!(backend.steps, 3 * cfg.batches_per_superbatch);
        assert_eq!(backend.saves, vec![output_dir.join("test-5.bin")]);
        assert_eq!(
            backend.resume_saves,
            vec![(output_dir.join("test-5.ckpt"), 5)]
        );
        assert!(!output_dir.join("control_history.jsonl").exists());
        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn valid_control_after_resume_start_stops_at_target() {
        let output_dir = temp_output_dir("resume-valid");
        std::fs::write(
            output_dir.join("control.json"),
            r#"{"target_superbatches": 4}"#,
        )
        .expect("write control.json");
        let cfg = TrainingConfig {
            output_dir: output_dir.clone(),
            start_superbatch: 3,
            end_superbatch: 5,
            save_rate: 10,
            threads: 1,
            ..base_cfg()
        };
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let mut backend = MockBackend::new().with_file_writes();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("valid control must stop resumed training at target");

        assert_eq!(backend.steps, 2 * cfg.batches_per_superbatch);
        assert_eq!(backend.saves, vec![output_dir.join("test-4.bin")]);
        assert_eq!(
            backend.resume_saves,
            vec![(output_dir.join("test-4.ckpt"), 4)]
        );
        assert!(output_dir.join("test-4.bin").is_file());
        assert!(output_dir.join("test-4.ckpt").is_file());
        let history = std::fs::read_to_string(output_dir.join("control_history.jsonl"))
            .expect("read control history");
        assert_eq!(history.lines().count(), 1);
        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn missing_unreadable_and_malformed_control_do_not_stop_training() {
        for case in ["missing", "unreadable", "malformed"] {
            let output_dir = temp_output_dir(case);
            let control_path = output_dir.join("control.json");
            match case {
                "unreadable" => std::fs::create_dir(&control_path).expect("create control dir"),
                "malformed" => {
                    std::fs::write(&control_path, "{ not json").expect("write malformed control")
                }
                "missing" => {}
                _ => unreachable!(),
            }
            let cfg = TrainingConfig {
                output_dir: output_dir.clone(),
                threads: 1,
                ..base_cfg()
            };
            let progress = ShogiProgressKPAbs;
            let lr = StepLR {
                start: 1.0e-3,
                gamma: 0.9,
                step: 1,
            };
            let wdl = ConstantWDL { value: 0.0 };
            let mut backend = MockBackend::new();

            run(
                &mut backend,
                &[sample_psv_path()],
                &progress,
                &lr,
                &wdl,
                &cfg,
                None,
            )
            .expect("invalid or absent control must not fail training");

            assert_eq!(backend.steps, 6, "case={case}");
            assert!(!output_dir.join("control_history.jsonl").exists());
            let _ = std::fs::remove_dir_all(&output_dir);
        }
    }

    #[test]
    fn control_extends_horizon_free_training_and_saves_resumable_final_checkpoint() {
        let baseline_dir = tempfile::tempdir().unwrap();
        let extended_dir = tempfile::tempdir().unwrap();
        let resumed_dir = tempfile::tempdir().unwrap();
        let lr = StepLR {
            start: 8.75e-4,
            gamma: 0.995,
            step: 1,
        };
        let lr = LrSchedulerEnum::Step(lr);
        let wdl = WdlSchedulerEnum::constant(0.5);
        let cfg = TrainingConfig {
            output_dir: baseline_dir.path().into(),
            end_superbatch: 4,
            save_rate: 10,
            threads: 1,
            ..base_cfg()
        };
        let run_training = |backend: &mut MockBackend, cfg: &TrainingConfig, logger| {
            run(
                backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                cfg,
                logger,
            )
            .unwrap();
        };
        let mut baseline = MockBackend::new();
        run_training(&mut baseline, &cfg, None);

        let output_dir = extended_dir.path();
        let extended_cfg = TrainingConfig {
            output_dir: output_dir.into(),
            end_superbatch: 2,
            ..cfg.clone()
        };
        let experiment_path = output_dir.join("experiment.json");
        let mut logger = experiment_logger(experiment_path.clone(), "control-extend");
        let mut extended = MockBackend::new().with_file_writes();
        extended.control_updates.push((
            cfg.batches_per_superbatch,
            output_dir.join("control.json"),
            r#"{"target_superbatches": 4}"#.to_owned(),
        ));
        run_training(&mut extended, &extended_cfg, Some(&mut logger));

        assert_eq!(extended.steps, 4 * cfg.batches_per_superbatch);
        assert_eq!(extended.seen_lr, baseline.seen_lr);
        assert_eq!(extended.seen_wdl, baseline.seen_wdl);
        let checkpoint = output_dir.join("test-4.ckpt");
        assert_eq!(extended.saves, [output_dir.join("test-4.bin")]);
        assert_eq!(extended.resume_saves, [(checkpoint.clone(), 4)]);
        assert_eq!(extended.resume_lr_horizons, [None]);
        assert!(output_dir.join("test-4.bin").is_file());
        assert!(checkpoint.is_file());
        let loader_state = crate::loader_state::LoaderState::load(&checkpoint)
            .unwrap()
            .unwrap();
        assert_eq!(loader_state.superbatch, 4);

        let experiment: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(experiment_path).unwrap()).unwrap();
        assert_eq!(experiment["status"], "completed");
        assert_eq!(experiment["results"]["target_superbatches"], 4);
        assert_eq!(experiment["history"].as_array().unwrap().len(), 4);
        let history = std::fs::read_to_string(output_dir.join("control_history.jsonl")).unwrap();
        let entry: serde_json::Value = serde_json::from_str(&history).unwrap();
        assert_eq!(entry["target_superbatches"], 4);
        assert_eq!(entry["superbatch"], 2);

        let resume_cfg = TrainingConfig {
            output_dir: resumed_dir.path().into(),
            resume_checkpoint: Some(checkpoint),
            start_superbatch: 5,
            end_superbatch: 6,
            ..cfg
        };
        let mut resumed = MockBackend::new();
        resumed.steps = extended.steps;
        run_training(&mut resumed, &resume_cfg, None);
        assert_eq!(
            resumed.seen_lr,
            [lr.lr(0, 5), lr.lr(1, 5), lr.lr(0, 6), lr.lr(1, 6)]
        );
    }

    #[test]
    fn control_clamps_extension_when_either_schedule_has_a_horizon() {
        let step = LrSchedulerEnum::Step(StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        });
        let decay = LrSchedulerEnum::LinearDecay(LinearDecayLR {
            initial_lr: 1.0e-3,
            final_lr: 1.0e-4,
            final_superbatch: 3,
        });
        for (lr, wdl, jitter_cycle) in [
            (decay, WdlSchedulerEnum::constant(0.5), false),
            (step.clone(), WdlSchedulerEnum::linear(0.1, 0.9), false),
            (step, WdlSchedulerEnum::cycle(0.5, 0.0, 0.5, Some(3)), true),
        ] {
            let output_dir = tempfile::tempdir().unwrap();
            std::fs::write(
                output_dir.path().join("control.json"),
                r#"{"target_superbatches": 99}"#,
            )
            .unwrap();
            let cfg = TrainingConfig {
                output_dir: output_dir.path().into(),
                threads: 1,
                wdl_jitter: WdlJitter {
                    sample_std: if jitter_cycle { 0.1 } else { 0.0 },
                    cycle: jitter_cycle,
                    ..WdlJitter::default()
                },
                ..base_cfg()
            };
            let mut backend = MockBackend::new();
            run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &lr,
                &wdl,
                &cfg,
                None,
            )
            .unwrap();
            assert_eq!(backend.steps, 6);
            assert!(!output_dir.path().join("control_history.jsonl").exists());
            assert_eq!(
                backend.resume_saves.last(),
                Some(&(output_dir.path().join("test-3.ckpt"), 3))
            );
        }
    }

    #[test]
    fn control_rejects_sequence_extension_past_switch_after_original_end() {
        fn assert_extension_rejected(lr: &impl LrScheduler, wdl: &impl WdlScheduler) {
            let output_dir = tempfile::tempdir().unwrap();
            std::fs::write(
                output_dir.path().join("control.json"),
                r#"{"target_superbatches": 5}"#,
            )
            .unwrap();
            let cfg = TrainingConfig {
                output_dir: output_dir.path().into(),
                end_superbatch: 3,
                threads: 1,
                ..base_cfg()
            };
            let mut backend = MockBackend::new();
            run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                lr,
                wdl,
                &cfg,
                None,
            )
            .unwrap();
            assert_eq!(backend.steps, 3 * cfg.batches_per_superbatch);
            assert_eq!(backend.resume_saves.last().unwrap().1, 3);
        }

        let lr = ConstantLR { value: 1.0e-3 };
        let wdl = ConstantWDL { value: 0.5 };
        let sequence_lr = SequenceLR {
            first: lr.clone(),
            second: ConstantLR { value: 1.0e-4 },
            first_scheduler_final_superbatch: 4,
        };
        let sequence_wdl = SequenceWDL {
            first: wdl.clone(),
            second: ConstantWDL { value: 0.6 },
            first_scheduler_final_superbatch: 4,
        };
        assert_extension_rejected(&lr, &sequence_wdl);
        assert_extension_rejected(&sequence_lr, &wdl);
    }

    #[test]
    fn control_history_append_failure_does_not_stop_training() {
        let output_dir = temp_output_dir("history-unwritable");
        std::fs::write(
            output_dir.join("control.json"),
            r#"{"target_superbatches": 2}"#,
        )
        .expect("write control.json");
        std::fs::create_dir(output_dir.join("control_history.jsonl"))
            .expect("create directory at history path");
        let cfg = TrainingConfig {
            output_dir: output_dir.clone(),
            threads: 1,
            ..base_cfg()
        };
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let mut backend = MockBackend::new();

        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("history failure must not fail training");

        assert_eq!(backend.steps, 4);
        assert_eq!(backend.saves, vec![output_dir.join("test-2.bin")]);
        let _ = std::fs::remove_dir_all(&output_dir);
    }

    #[test]
    fn control_keeps_original_lr_and_wdl_schedule_horizon() {
        let baseline_dir = temp_output_dir("schedule-baseline");
        let controlled_dir = temp_output_dir("schedule-controlled");
        std::fs::write(
            controlled_dir.join("control.json"),
            r#"{"target_superbatches": 2, "unknown_field": true}"#,
        )
        .expect("write control.json");
        let base = TrainingConfig {
            end_superbatch: 4,
            save_rate: 10,
            threads: 1,
            ..base_cfg()
        };
        let progress = ShogiProgressKPAbs;
        let lr = LinearDecayLR {
            initial_lr: 1.0e-3,
            final_lr: 1.0e-4,
            final_superbatch: base.end_superbatch,
        };
        let wdl = LinearWDL {
            start: 0.1,
            end: 0.9,
        };

        let baseline_cfg = TrainingConfig {
            output_dir: baseline_dir.clone(),
            ..base.clone()
        };
        let mut baseline = MockBackend::new();
        run(
            &mut baseline,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &baseline_cfg,
            None,
        )
        .expect("baseline run ok");

        let controlled_cfg = TrainingConfig {
            output_dir: controlled_dir.clone(),
            ..base
        };
        let mut controlled = MockBackend::new();
        run(
            &mut controlled,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &controlled_cfg,
            None,
        )
        .expect("controlled run ok");

        assert_eq!(controlled.steps, 4);
        assert_eq!(controlled.seen_lr, baseline.seen_lr[..controlled.steps]);
        assert_eq!(controlled.seen_wdl, baseline.seen_wdl[..controlled.steps]);
        assert_eq!(controlled.saves, vec![controlled_dir.join("test-2.bin")]);
        assert_eq!(
            controlled.resume_saves,
            vec![(controlled_dir.join("test-2.ckpt"), 2)]
        );
        let history = std::fs::read_to_string(controlled_dir.join("control_history.jsonl"))
            .expect("read control history");
        assert_eq!(history.lines().count(), 1);

        let _ = std::fs::remove_dir_all(&baseline_dir);
        let _ = std::fs::remove_dir_all(&controlled_dir);
    }

    #[test]
    fn wdl_jitter_resumes_through_training_driver_and_skips_validation() {
        let full_dir = tempfile::tempdir().unwrap();
        let resume_dir = tempfile::tempdir().unwrap();
        let data = sample_psv_path();
        let cfg = TrainingConfig {
            output_dir: full_dir.path().into(),
            end_superbatch: 2,
            save_rate: 1,
            test_data: Some(data.clone()),
            batch_size: 16,
            test_positions: Some(16),
            wdl_jitter: WdlJitter {
                sample_std: 0.1,
                batch_std: 0.15,
                batch_decay: 0.8,
                seed: 42,
                cycle: true,
            },
            ..base_cfg()
        };
        let scheduler = crate::schedule::WdlSchedulerEnum::cycle(0.4, 0.2, 0.5, Some(4));
        let lr = StepLR {
            start: 0.001,
            gamma: 0.9,
            step: 1,
        };
        let run_training = |backend: &mut MockBackend, cfg: &TrainingConfig| {
            run(
                backend,
                &[&data],
                &ShogiProgressKPAbs,
                &lr,
                &scheduler,
                cfg,
                None,
            )
            .unwrap();
        };
        let mut full = MockBackend::new();
        run_training(&mut full, &cfg);
        assert_eq!(
            full.validation_wdl,
            [scheduler.blend(0, 1, 2), scheduler.blend(0, 2, 2)]
        );
        assert!(full.seen_wdl[0].sample_std > 0.0);
        assert!(full.seen_wdl[0].sample_std < cfg.wdl_jitter.sample_std);

        let first_cfg = TrainingConfig {
            output_dir: resume_dir.path().into(),
            end_superbatch: 1,
            ..cfg.clone()
        };
        let mut first = MockBackend::new().with_file_writes();
        run_training(&mut first, &first_cfg);
        assert_eq!(first.seen_wdl, full.seen_wdl[..first.steps]);

        let resume_cfg = TrainingConfig {
            output_dir: resume_dir.path().into(),
            resume_checkpoint: Some(resume_dir.path().join("test-1.ckpt")),
            start_superbatch: 2,
            resume_input: crate::loader_state::ResumeInput::Restart,
            validation_wdl: Some(0.75),
            ..cfg
        };
        let mut resumed = MockBackend::new();
        resumed.steps = first.steps;
        run_training(&mut resumed, &resume_cfg);
        assert_eq!(resumed.seen_wdl, full.seen_wdl[first.steps..]);
        assert_eq!(resumed.validation_wdl, [0.75]);

        let checkpoint = resume_cfg.resume_checkpoint.as_ref().unwrap();
        let mut sidecar = crate::loader_state::LoaderState::load(checkpoint)
            .unwrap()
            .unwrap();
        let saved_jitter = sidecar.wdl_jitter_state.unwrap();
        assert_ne!(f64::from_bits(saved_jitter.batch_state_bits), 0.0);
        let (base, coefficient) =
            scheduler.jitter_base(0, resume_cfg.start_superbatch, resume_cfg.end_superbatch);
        let expected =
            resume_cfg
                .wdl_jitter
                .next(base, coefficient, first.completed_steps(), &mut 0.0);
        for state in [
            None,
            Some(crate::loader_state::WdlJitterState {
                completed_steps: saved_jitter.completed_steps + 1,
                ..saved_jitter
            }),
        ] {
            sidecar.wdl_jitter_state = state;
            sidecar.save(checkpoint).unwrap();
            let mut restarted = MockBackend::new();
            restarted.steps = first.steps;
            run_training(&mut restarted, &resume_cfg);
            assert_eq!(restarted.seen_wdl[0], expected);
        }
    }

    #[test]
    fn run_with_test_data_runs_held_out_validation_each_superbatch() {
        // `--test-data` 相当: cfg.test_data を渡すと各 superbatch 末に
        // validate_step が呼ばれる。training step 数は影響を受けない。
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            test_data: Some(sample_psv_path()),
            batch_size: 16,
            test_positions: Some(16),
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");
        // 3 superbatch、各 superbatch 末に検証 batch 1 個 = validate_step 3 回。
        assert_eq!(backend.validate_steps, 3);
        // training step (3 sb × 2 batch/sb) は held-out validation の有無に依らない。
        assert_eq!(backend.steps, 6);
    }

    #[test]
    fn run_with_test_data_records_validation_in_experiment_json() {
        // held-out validation の結果が run → record_superbatch → experiment.json
        // の history / results まで配線されていることを検証する。
        let dir = std::env::temp_dir().join(format!(
            "nnue-train-exp-val-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let json_path = dir.join("experiments").join("exp-val.json");
        let mut logger = experiment_logger(json_path.clone(), "exp-val");

        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            test_data: Some(sample_psv_path()),
            batch_size: 16,
            test_positions: Some(16),
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            Some(&mut logger),
        )
        .expect("run ok");

        let raw = std::fs::read_to_string(&json_path).expect("experiment.json written");
        let v: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        // history の各 superbatch に test_loss / test_accuracy が載る。
        let h0 = &v["history"][0];
        assert!(
            h0["test_loss"].is_number(),
            "history[0].test_loss missing: {h0}"
        );
        assert!(
            h0["test_accuracy"].is_number(),
            "history[0].test_accuracy missing: {h0}"
        );
        // best_test_loss は results に集約される。
        assert!(v["results"]["best_test_loss"].is_number());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn run_without_test_data_skips_validation() {
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 1.0,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = base_cfg(); // test_data: None
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");
        assert_eq!(
            backend.validate_steps, 0,
            "--test-data 未指定なら held-out validation は走らない"
        );
    }

    #[test]
    fn run_without_fp16_clamp_monitor_skips_clamp_read() {
        // `--monitor-fp16-clamps` 未指定 (= base_cfg().monitor_fp16_clamps == false) なら
        // backend の `read_fp16_clamp_count` を呼ばない (D2H copy / log line 共に skip)。
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 1.0,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = base_cfg(); // monitor_fp16_clamps: false
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");
        assert_eq!(
            backend.clamp_reads, 0,
            "monitor_fp16_clamps=false なら read_fp16_clamp_count は呼ばれない"
        );
    }

    #[test]
    fn run_with_fp16_clamp_monitor_reads_each_superbatch() {
        // `--monitor-fp16-clamps` 指定で各 sb 末に backend の `read_fp16_clamp_count`
        // を 1 回呼ぶ。base_cfg は start=1 / end=3 で 3 sb 走る。
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 1.0,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            monitor_fp16_clamps: true,
            ..base_cfg()
        };
        let mut backend = MockBackend::new();
        run(
            &mut backend,
            &[sample_psv_path()],
            &progress,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .expect("run ok");
        let expected_sb_count = cfg.end_superbatch - cfg.start_superbatch + 1;
        assert_eq!(
            backend.clamp_reads, expected_sb_count,
            "monitor_fp16_clamps=true なら sb 数だけ read される"
        );
        // MockBackend は train_step ごとに (count, elems) を (+7, +100) ずつ
        // 累積する。run 完了時 backend.steps = sb 数 × batches/sb で、最終 D2H
        // read は正確に (7 * steps, 100 * steps) を返さなければならない。
        let expected_count = 7 * backend.steps as u64;
        let expected_elems = 100 * backend.steps as u64;
        let (final_count, final_elems) = backend
            .read_fp16_clamp_count()
            .expect("read_fp16_clamp_count ok");
        assert_eq!(final_count, expected_count);
        assert_eq!(final_elems, expected_elems);
    }

    #[test]
    fn config_validate_enforces_test_positions_minimum_for_both_sources() {
        for (test_data, test_tail_positions) in [(Some(sample_psv_path()), None), (None, Some(16))]
        {
            let mut cfg = TrainingConfig {
                test_data,
                test_tail_positions,
                test_positions: Some(TILED_BATCH_ALIGNMENT - 1),
                ..base_cfg()
            };
            let err = cfg.validate().expect_err("less than one tile");
            assert!(err.to_string().contains("--test-positions must be >= 16"));
            cfg.test_positions = Some(TILED_BATCH_ALIGNMENT);
            cfg.validate().expect("one tile is valid");
            cfg.test_positions = None;
            cfg.validate()
                .expect("omitting the limit uses the whole source");
        }
    }

    #[test]
    fn config_validate_rejects_test_data_and_tail_together() {
        // 同時指定は held-out source 二重で意味不明 → error。
        let err = TrainingConfig {
            test_data: Some(sample_psv_path()),
            test_positions: Some(TILED_BATCH_ALIGNMENT),
            test_tail_positions: Some(16),
            ..base_cfg()
        }
        .validate()
        .expect_err("must reject simultaneous test_data + test_tail_positions");
        assert!(err.to_string().contains("mutually exclusive"), "got: {err}");
    }

    #[test]
    fn config_validate_rejects_zero_tail() {
        let err = TrainingConfig {
            test_tail_positions: Some(0),
            test_positions: Some(TILED_BATCH_ALIGNMENT),
            ..base_cfg()
        }
        .validate()
        .expect_err("test_tail_positions == 0 should error");
        assert!(err.to_string().contains(">= 1"), "got: {err}");
    }

    #[test]
    fn latest_checkpoint_saves_raw_pairs_between_regular_saves_and_resumes() {
        use crate::loader_state::LoaderState;

        let full_dir = tempfile::tempdir().unwrap();
        let interrupted_dir = tempfile::tempdir().unwrap();
        let cfg = TrainingConfig {
            output_dir: full_dir.path().into(),
            end_superbatch: 6,
            save_rate: 3,
            latest_checkpoint_rate: Some(1),
            batch_size: 17,
            batches_per_superbatch: 7,
            teacher_shuffle: true,
            teacher_shuffle_buffer_mib: 1,
            teacher_shuffle_seed: 91,
            wdl_jitter: WdlJitter {
                batch_std: 0.15,
                batch_decay: 0.8,
                seed: 42,
                ..Default::default()
            },
            ..base_cfg()
        };
        let train = |backend: &mut MockBackend,
                     cfg: &TrainingConfig,
                     logger: Option<&mut ExperimentLogger>| {
            run(
                backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &ConstantLR { value: 0.001 },
                &ConstantWDL { value: 0.4 },
                cfg,
                logger,
            )
        };
        let latest_files = |dir: &Path| {
            std::fs::read_dir(dir.join("latest-checkpoints"))
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect::<std::collections::BTreeSet<_>>()
        };
        let expected_latest = [
            "test-4.ckpt",
            "test-4.loader.json",
            "test-5.ckpt",
            "test-5.loader.json",
        ]
        .map(String::from)
        .into();

        let log_path = full_dir.path().join("experiment.json");
        let mut log = experiment_logger(log_path.clone(), "latest-checkpoint");
        let mut full = MockBackend::new().with_file_writes();
        train(&mut full, &cfg, Some(&mut log)).unwrap();

        let expected_files = [
            "latest-checkpoints/test-1.ckpt",
            "latest-checkpoints/test-2.ckpt",
            "test-3.ckpt",
            "latest-checkpoints/test-4.ckpt",
            "latest-checkpoints/test-5.ckpt",
            "test-6.ckpt",
        ];
        for (index, file) in expected_files.into_iter().enumerate() {
            assert_eq!(
                full.resume_saves[index],
                (full_dir.path().join(file), index + 1)
            );
            assert_eq!(full.resume_run_ids[index], "latest-checkpoint");
        }
        assert_eq!(full.resume_saves.len(), expected_files.len());
        assert_eq!(
            full.saves,
            [
                full_dir.path().join("test-3.bin"),
                full_dir.path().join("test-6.bin")
            ]
        );
        for sb in [3, 6] {
            for extension in ["bin", "ckpt", "loader.json"] {
                assert!(
                    full_dir
                        .path()
                        .join(format!("test-{sb}.{extension}"))
                        .is_file()
                );
            }
        }
        assert_eq!(latest_files(full_dir.path()), expected_latest);
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&log_path).unwrap()).unwrap();
        assert_eq!(
            doc["checkpoints"],
            serde_json::json!(["test-3.bin", "test-3.ckpt", "test-6.bin", "test-6.ckpt"])
        );

        let interrupted_cfg = TrainingConfig {
            output_dir: interrupted_dir.path().into(),
            ..cfg
        };
        let mut interrupted = MockBackend::new().with_file_writes();
        let saved_steps = 5 * interrupted_cfg.batches_per_superbatch;
        interrupted.step_loss = Some((saved_steps + 1, f64::NAN));
        let error = train(&mut interrupted, &interrupted_cfg, None).unwrap_err();
        assert!(error.to_string().contains("non-finite training loss"));
        assert_eq!(latest_files(interrupted_dir.path()), expected_latest);
        let checkpoint = interrupted_dir
            .path()
            .join("latest-checkpoints/test-5.ckpt");
        let loader = LoaderState::load(&checkpoint).unwrap().unwrap();
        assert_eq!(loader.superbatch, 5);
        assert_eq!(
            loader.wdl_jitter_state.unwrap().completed_steps,
            saved_steps as u64
        );

        let mut resumed = MockBackend::new().with_file_writes();
        resumed.steps = saved_steps;
        let resumed_cfg = TrainingConfig {
            start_superbatch: loader.superbatch + 1,
            resume_checkpoint: Some(checkpoint),
            ..interrupted_cfg
        };
        train(&mut resumed, &resumed_cfg, None).unwrap();
        let saved_positions = saved_steps * resumed_cfg.batch_size;
        assert_eq!(resumed.seen_scores, full.seen_scores[saved_positions..]);
        assert_eq!(resumed.seen_features, full.seen_features[saved_positions..]);
        assert_eq!(resumed.seen_wdl, full.seen_wdl[saved_steps..]);
        assert_eq!(latest_files(interrupted_dir.path()), expected_latest);
    }

    #[test]
    fn latest_checkpoint_prunes_only_older_matching_files() {
        let dir = tempfile::tempdir().unwrap();
        let latest = LatestCheckpoints::new(dir.path(), "net");
        std::fs::create_dir(&latest.directory).unwrap();

        let preserved = [
            "net-5.ckpt",
            "net-5.loader.json",
            "net-10.ckpt",
            "net-10.loader.json",
            "net-11.ckpt",
            "net-x.ckpt",
            "net-+1.ckpt",
            "net-1.ckpt.bak",
            ".net-1.ckpt.random.tatara-tmp",
            "other-1.ckpt",
            "net-extra-1.ckpt",
            "net-1.bin",
            "net-1.ckpt",
            "net-1.loader.json",
            "net-4.bin",
            "net-4.loader.json",
        ];
        let obsolete = ["NeT-2.ckpt", "NeT-2.loader.json", "NET-3.loader.json"];
        for name in preserved.into_iter().chain(obsolete) {
            std::fs::write(latest.directory.join(name), b"").unwrap();
        }
        for name in obsolete {
            std::fs::write(dir.path().join(name), b"").unwrap();
        }

        latest.prune().unwrap();

        for name in obsolete {
            assert!(!latest.directory.join(name).exists(), "{name}");
            assert!(dir.path().join(name).is_file(), "{name}");
        }
        for name in preserved {
            assert!(latest.directory.join(name).is_file(), "{name}");
        }
    }

    #[test]
    fn latest_checkpoint_startup_refuses_conflicts_without_removing_files() {
        let dir = tempfile::tempdir().unwrap();
        let latest = dir.path().join("latest-checkpoints");
        std::fs::create_dir(&latest).unwrap();
        let earlier = ["test-2.ckpt", "test-2.loader.json", "TEST-3.loader.json"];
        let conflicts = [
            "Test-5.ckpt",
            "Test-5.loader.json",
            "TEST-7.ckpt",
            "tEsT-9.loader.json",
        ];
        for name in earlier.into_iter().chain(conflicts).chain(["other-5.ckpt"]) {
            std::fs::write(latest.join(name), name).unwrap();
        }

        let mut cfg = TrainingConfig {
            output_dir: dir.path().into(),
            start_superbatch: 5,
            end_superbatch: 5,
            save_rate: 3,
            ..base_cfg()
        };
        let train = |cfg: &TrainingConfig| {
            let mut backend = MockBackend::new().with_file_writes();
            let result = run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &ConstantLR { value: 0.001 },
                &ConstantWDL { value: 0.4 },
                cfg,
                None,
            );
            (result, backend.steps)
        };

        train(&cfg).0.unwrap();
        cfg.latest_checkpoint_rate = Some(1);
        cfg.resume_checkpoint = Some(latest.join("Test-5.ckpt"));
        let (result, steps) = train(&cfg);
        assert_eq!(steps, 0);
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        let message = error.to_string();
        assert!(message.contains("Move them elsewhere or delete them"));
        for name in conflicts {
            assert!(message.contains(name), "{message}");
            assert_eq!(std::fs::read_to_string(latest.join(name)).unwrap(), name);
        }
        for name in earlier.into_iter().chain(["other-5.ckpt"]) {
            assert!(!message.contains(name), "{message}");
            assert_eq!(std::fs::read_to_string(latest.join(name)).unwrap(), name);
        }

        cfg.resume_checkpoint = None;
        cfg.start_superbatch = 8;
        cfg.end_superbatch = 8;
        let (result, steps) = train(&cfg);
        assert_eq!(steps, 0);
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        assert!(error.to_string().contains("tEsT-9.loader.json"));
        assert_eq!(
            std::fs::read_to_string(latest.join("tEsT-9.loader.json")).unwrap(),
            "tEsT-9.loader.json"
        );

        for name in conflicts {
            std::fs::remove_file(latest.join(name)).unwrap();
        }
        cfg.start_superbatch = 5;
        cfg.end_superbatch = 5;
        let bin = latest.join("TeSt-5.bin");
        std::fs::write(&bin, "regular checkpoint").unwrap();
        let (result, steps) = train(&cfg);
        assert_eq!(steps, 0);
        let error = result.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        assert!(error.to_string().contains("TeSt-5.bin"));
        assert_eq!(std::fs::read_to_string(&bin).unwrap(), "regular checkpoint");
        std::fs::remove_file(bin).unwrap();

        train(&cfg).0.unwrap();
        for name in earlier {
            assert_eq!(std::fs::read_to_string(latest.join(name)).unwrap(), name);
        }

        cfg.start_superbatch = 1;
        assert!(cfg.resume_checkpoint.is_none());
        let (result, steps) = train(&cfg);
        assert_eq!(steps, 0);
        let message = result.unwrap_err().to_string();
        assert!(message.contains("starting superbatch 1"));
        for name in earlier {
            assert!(message.contains(name), "{message}");
            assert_eq!(std::fs::read_to_string(latest.join(name)).unwrap(), name);
        }
    }

    #[test]
    fn latest_checkpoint_startup_identifies_regular_checkpoint_in_reserved_directory() {
        let dir = tempfile::tempdir().unwrap();
        let latest = LatestCheckpoints::new(dir.path(), "net");
        std::fs::create_dir(&latest.directory).unwrap();
        let regular = ["net-3.bin", "net-3.ckpt", "net-3.loader.json"];
        for name in regular {
            std::fs::write(latest.directory.join(name), name).unwrap();
        }

        let error = latest.check_start(3).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::AlreadyExists);
        let message = error.to_string();
        assert!(message.contains("regular checkpoint in the reserved directory"));
        for name in regular {
            assert!(message.contains(name), "{message}");
            assert_eq!(
                std::fs::read_to_string(latest.directory.join(name)).unwrap(),
                name
            );
        }
        latest.check_start(4).unwrap();
    }

    #[test]
    fn checkpoint_output_prefix_matches_whole_components_by_platform_case_rule() {
        let output = Path::new("C:/Runs/A");
        let destination = Path::new("c:/runs/a/latest-checkpoints/net");
        let mut relative = components_after_prefix(destination, output, true).unwrap();
        assert_eq!(
            relative.next(),
            Some(Component::Normal(LATEST_CHECKPOINTS_DIR.as_ref()))
        );
        assert!(components_after_prefix(destination, output, false).is_none());
        assert!(components_after_prefix(Path::new("C:/Runs/A/net"), output, false).is_some());
        for outside in ["D:/runs/a/net", "C:/runs/ab/net", "C:/runs"] {
            assert!(components_after_prefix(Path::new(outside), output, true).is_none());
        }
        assert!(components_after_prefix(Path::new("C:/ä/net"), Path::new("C:/Ä"), true).is_none());
    }

    #[test]
    fn config_validate_rejects_reserved_latest_checkpoint_net_id() {
        let dir = tempfile::tempdir().unwrap();
        let output_dir = dir.path().join("child/../run");
        let absolute_net_id = dir.path().join("run/latest-checkpoints/net");
        for latest_checkpoint_rate in [None, Some(1)] {
            for net_id in [
                "latest-checkpoints",
                "latest-checkpoints/net",
                "LaTeSt-ChEcKpOiNtS/net",
                "./LATEST-CHECKPOINTS/net",
                "team/../latest-checkpoints/net",
                "latest-checkpoints/..",
                absolute_net_id.to_str().unwrap(),
            ] {
                let cfg = TrainingConfig {
                    output_dir: output_dir.clone(),
                    net_id: net_id.into(),
                    save_rate: 3,
                    latest_checkpoint_rate,
                    ..base_cfg()
                };
                let error = cfg.validate().unwrap_err();
                assert_eq!(error.kind(), ErrorKind::InvalidInput);
                assert!(error.to_string().contains("reserved latest-checkpoints"));
            }
            let cfg = TrainingConfig {
                net_id: "team/./net".into(),
                save_rate: 3,
                latest_checkpoint_rate,
                ..base_cfg()
            };
            cfg.validate().unwrap();
        }
        validate_checkpoint_net_id(&output_dir, "team/latest-checkpoints", false).unwrap();
        validate_checkpoint_net_id(&output_dir, "latest-checkpoints-other/net", false).unwrap();
    }

    #[test]
    fn net_id_outside_output_is_allowed_without_latest_checkpoints() {
        let mut cfg = TrainingConfig {
            net_id: "../x".into(),
            save_rate: 3,
            ..base_cfg()
        };
        cfg.validate().unwrap();
        cfg.latest_checkpoint_rate = Some(1);
        let error = cfg.validate().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(
            error
                .to_string()
                .contains("--latest-checkpoint-rate requires")
        );
    }

    #[test]
    fn latest_checkpoint_prunes_only_after_successful_or_unsupported_sync() {
        for kind in [
            ErrorKind::PermissionDenied,
            ErrorKind::Unsupported,
            ErrorKind::InvalidInput,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut latest = LatestCheckpoints::new(dir.path(), "team/net");
            std::fs::create_dir_all(&latest.directory).unwrap();
            for sb in 1..=3 {
                for extension in ["ckpt", "loader.json"] {
                    std::fs::write(latest.directory.join(format!("net-{sb}.{extension}")), b"")
                        .unwrap();
                }
            }

            let latest_directory = latest.directory.clone();
            let result = latest.prune_after_sync(|directory| {
                if directory == latest_directory {
                    Err(kind.into())
                } else {
                    Ok(())
                }
            });
            if kind == ErrorKind::PermissionDenied {
                assert_eq!(result.unwrap_err().kind(), kind);
            } else {
                result.unwrap();
            }
            for extension in ["ckpt", "loader.json"] {
                assert_eq!(
                    latest
                        .directory
                        .join(format!("net-1.{extension}"))
                        .is_file(),
                    kind == ErrorKind::PermissionDenied
                );
                for sb in [2, 3] {
                    assert!(
                        latest
                            .directory
                            .join(format!("net-{sb}.{extension}"))
                            .is_file()
                    );
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn latest_checkpoint_syncs_new_directory_entries_before_pruning() {
        let dir = tempfile::tempdir().unwrap();
        let mut latest = LatestCheckpoints::new(dir.path(), "team/subteam/net");
        latest.create_directory().unwrap();
        let obsolete = latest.directory.join("net-1.ckpt");
        for sb in 1..=3 {
            for extension in ["ckpt", "loader.json"] {
                std::fs::write(latest.directory.join(format!("net-{sb}.{extension}")), b"")
                    .unwrap();
            }
        }

        let reserved = dir.path().join(LATEST_CHECKPOINTS_DIR);
        let mut synced = Vec::new();
        let error = latest
            .prune_after_sync(|path| {
                synced.push(path.to_path_buf());
                if path == reserved {
                    return Err(ErrorKind::PermissionDenied.into());
                }
                Ok(())
            })
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
        assert_eq!(
            synced,
            [
                latest.directory.clone(),
                reserved.join("team"),
                reserved.clone()
            ]
        );
        assert!(obsolete.is_file());

        latest.create_directory().unwrap();
        synced.clear();
        latest
            .prune_after_sync(|path| {
                synced.push(path.to_path_buf());
                if path == reserved {
                    return Err(ErrorKind::Unsupported.into());
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(
            synced,
            [
                latest.directory.clone(),
                reserved.join("team"),
                reserved,
                dir.path().to_path_buf(),
            ]
        );
        assert!(!obsolete.exists());

        latest.create_directory().unwrap();
        latest
            .prune_after_sync(|path| {
                assert_eq!(path, dir.path().join("latest-checkpoints/team/subteam"));
                Ok(())
            })
            .unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn latest_checkpoint_first_save_syncs_existing_directory_ancestors() {
        let dir = tempfile::tempdir().unwrap();
        let reserved = dir.path().join(LATEST_CHECKPOINTS_DIR);
        let leaf = reserved.join("team");
        std::fs::create_dir_all(&leaf).unwrap();
        let mut latest = LatestCheckpoints::new(dir.path(), "team/net");
        latest.create_directory().unwrap();

        let mut synced = Vec::new();
        latest
            .prune_after_sync(|directory| {
                synced.push(directory.to_path_buf());
                Ok(())
            })
            .unwrap();
        assert_eq!(synced, [leaf, reserved, dir.path().to_path_buf()]);
    }

    #[test]
    fn latest_checkpoint_retains_two_pairs_for_nested_net_id() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = TrainingConfig {
            output_dir: dir.path().into(),
            net_id: "team/New-Net".into(),
            end_superbatch: 4,
            save_rate: 4,
            latest_checkpoint_rate: Some(1),
            ..base_cfg()
        };
        std::fs::create_dir(dir.path().join("team")).unwrap();
        let mut backend = MockBackend::new().with_file_writes();
        run(
            &mut backend,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &ConstantLR { value: 0.001 },
            &ConstantWDL { value: 0.4 },
            &cfg,
            None,
        )
        .unwrap();

        let latest = dir.path().join("latest-checkpoints/team");
        for name in [
            "New-Net-2.ckpt",
            "New-Net-2.loader.json",
            "New-Net-3.ckpt",
            "New-Net-3.loader.json",
        ] {
            assert!(latest.join(name).is_file(), "{name}");
        }
        assert_eq!(std::fs::read_dir(&latest).unwrap().count(), 4);
        assert!(dir.path().join("team/New-Net-4.ckpt").is_file());
    }

    #[test]
    fn keep_raw_checkpoints_prunes_oldest() {
        // `--keep-checkpoints N` 相当。end_superbatch=6, save_rate=1 で
        // 6 個の .ckpt が書かれるが keep=2 なら直近 2 個 (sb 5, 6) だけ残る。
        // (MockBackend は実 file を書かないので、テスト用に空 file を実 dir に置いて
        //  prune ロジックを exercise する。)
        let dir = std::env::temp_dir().join(format!(
            "nnue-train-trainer-prune-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir tmp");

        // 既存 .ckpt と .bin を散らかしておく (`.bin` は prune 対象外であることを確認)。
        for sb in 1..=4usize {
            std::fs::write(dir.join(format!("net-{sb}.ckpt")), b"x").unwrap();
            std::fs::write(dir.join(format!("net-{sb}.loader.json")), b"{}").unwrap();
            std::fs::write(dir.join(format!("net-{sb}.bin")), b"x").unwrap();
        }
        // 別 net_id の .ckpt は触られないこと。
        std::fs::write(dir.join("other-1.ckpt"), b"x").unwrap();
        // 数値でない名前は無視されること。
        std::fs::write(dir.join("net-foo.ckpt"), b"x").unwrap();
        let latest = dir.join("latest-checkpoints");
        std::fs::create_dir(&latest).unwrap();
        std::fs::write(latest.join("net-0.ckpt"), b"x").unwrap();
        std::fs::write(latest.join("net-0.loader.json"), b"{}").unwrap();

        prune_old_raw_checkpoints(&dir, "net", 2);

        // sb 3, 4 だけ残る (sb 1, 2 削除)。
        assert!(
            !dir.join("net-1.ckpt").exists(),
            "net-1.ckpt should be pruned"
        );
        assert!(
            !dir.join("net-2.ckpt").exists(),
            "net-2.ckpt should be pruned"
        );
        assert!(dir.join("net-3.ckpt").exists(), "net-3.ckpt should be kept");
        assert!(dir.join("net-4.ckpt").exists(), "net-4.ckpt should be kept");
        for sb in 1..=4usize {
            assert_eq!(dir.join(format!("net-{sb}.loader.json")).exists(), sb >= 3);
        }
        // .bin は全部残る。
        for sb in 1..=4usize {
            assert!(
                dir.join(format!("net-{sb}.bin")).exists(),
                "net-{sb}.bin kept"
            );
        }
        // 別 net_id / 非数値名は無傷。
        assert!(dir.join("other-1.ckpt").exists());
        assert!(dir.join("net-foo.ckpt").exists());
        assert!(latest.join("net-0.ckpt").exists());
        assert!(latest.join("net-0.loader.json").exists());

        // keep >= 個数 のときは何も消さない。
        prune_old_raw_checkpoints(&dir, "net", 10);
        assert!(dir.join("net-3.ckpt").exists());
        assert!(dir.join("net-4.ckpt").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_raw_checkpoints_sorts_numerically_not_lexically() {
        // superbatch 番号は parse 済 `usize` で降順 sort される (string sort
        // への regression 検出)。
        // 9, 10, 11 を keep=2 で prune したとき、数値 sort なら最古の 9 が消え 10/11 が残る。
        // lexical (string) sort に regress すると "10" < "11" < "9" となり 11 を誤って消す。
        let dir = std::env::temp_dir().join(format!(
            "nnue-train-trainer-prune-numeric-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir tmp");

        for sb in [9usize, 10, 11] {
            std::fs::write(dir.join(format!("net-{sb}.ckpt")), b"x").unwrap();
        }

        prune_old_raw_checkpoints(&dir, "net", 2);

        assert!(
            !dir.join("net-9.ckpt").exists(),
            "net-9.ckpt should be pruned (smallest superbatch by numeric sort)"
        );
        assert!(
            dir.join("net-10.ckpt").exists(),
            "net-10.ckpt should be kept (lexical sort would wrongly prune it)"
        );
        assert!(
            dir.join("net-11.ckpt").exists(),
            "net-11.ckpt should be kept (newest)"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_data_file_errors_instead_of_looping_forever() {
        // 空 file は即 EOF → epoch wrap が無限ループする危険があるが、dataloader 内の
        // `PsvEpochReader` の `MAX_BARREN_PASSES` ガードで error にして抜け、worker が
        // error slot 経由で run に伝える。
        let progress = ShogiProgressKPAbs;
        let lr = StepLR {
            start: 1.0e-3,
            gamma: 1.0,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let cfg = TrainingConfig {
            end_superbatch: 1,
            batches_per_superbatch: 1,
            threads: 1,
            ..base_cfg()
        };

        let tmp = std::env::temp_dir().join(format!(
            "nnue-train-trainer-empty-{}.psv",
            std::process::id()
        ));
        std::fs::write(&tmp, b"").expect("write empty psv");

        let mut backend = MockBackend::new();
        let result = run(&mut backend, &[&tmp], &progress, &lr, &wdl, &cfg, None);
        let _ = std::fs::remove_file(&tmp);

        let err = result.expect_err("empty data file should error, not hang");
        assert!(
            err.to_string().contains("no usable positions"),
            "got: {err}"
        );
        assert_eq!(backend.steps, 0, "no step should run on an empty data file");
    }

    #[test]
    fn config_validate_rejects_bad_ranges() {
        assert!(base_cfg().validate().is_ok());
        assert!(
            TrainingConfig {
                start_superbatch: 0,
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                start_superbatch: 5,
                end_superbatch: 4,
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                batch_size: 0,
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                batches_per_superbatch: 0,
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                save_rate: 0,
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                keep_raw_checkpoints: Some(0),
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                keep_raw_checkpoints: Some(3),
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
        assert!(
            TrainingConfig {
                loss: LossKind::Sigmoid { scale: 0.0 },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                loss: LossKind::Sigmoid { scale: f32::NAN },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.0,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 0.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.0,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: -1.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.0,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        // target_scaling <= 0 は WRM target sigmoid を壊すので reject。
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 0.0,
                    pow_exp: 2.0,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        // in_offset は任意の有限値だが非有限値は reject (target_offset と同じ扱い)。
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: f32::NAN,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.0,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        // 拡張パラメータ (pow_exp / qp_asymmetry / weight boost) を有効化した WRM は ok。
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.5,
                    qp_asymmetry: 0.3,
                    weight_boost_w1: 1.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
        // pow_exp < 1 は grad が err→0 で発散するので reject。
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 0.5,
                    qp_asymmetry: 0.0,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        // 拡張パラメータの非有限値は reject。
        assert!(
            TrainingConfig {
                loss: LossKind::Wrm {
                    nnue2score: 600.0,
                    in_scaling: 340.0,
                    in_offset: 270.0,
                    target_offset: 270.0,
                    target_scaling: 380.0,
                    pow_exp: 2.0,
                    qp_asymmetry: f32::NAN,
                    weight_boost_w1: 0.0,
                    weight_boost_w2: 0.5
                },
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        // 拡張パラメータの負値は reject: qp_asymmetry<0 (asym<=0 で勾配反転)、weight
        // boost の w1<0 (de-emphasis) / w2<0 (weight base 0 で inf)。
        for (qp, w1, w2) in [
            (-2.0_f32, 0.0_f32, 0.5_f32),
            (0.0, -1.0, 0.5),
            (0.0, 0.0, -0.5),
        ] {
            assert!(
                TrainingConfig {
                    loss: LossKind::Wrm {
                        nnue2score: 600.0,
                        in_scaling: 340.0,
                        in_offset: 270.0,
                        target_offset: 270.0,
                        target_scaling: 380.0,
                        pow_exp: 2.0,
                        qp_asymmetry: qp,
                        weight_boost_w1: w1,
                        weight_boost_w2: w2
                    },
                    ..base_cfg()
                }
                .validate()
                .is_err(),
                "qp={qp} w1={w1} w2={w2} must be rejected"
            );
        }
        // score-drop-abs は >= 1。0 や負値は「全 position を drop」になるので reject。
        assert!(
            TrainingConfig {
                score_drop_abs: Some(0),
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                score_drop_abs: Some(-1),
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                score_drop_abs: Some(32000),
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
        // score-clamp-abs は >= 1 (上限 i16::MAX は型で保証)。
        for bad in [0, -1] {
            assert!(
                TrainingConfig {
                    score_clamp_abs: Some(bad),
                    ..base_cfg()
                }
                .validate()
                .is_err(),
                "score_clamp_abs {bad} must be rejected"
            );
        }
        assert!(
            TrainingConfig {
                score_clamp_abs: Some(4144),
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
        // clamp >= drop は「drop 生存者に clamp が一度も発火しない」silent no-op
        // 構成なので reject。clamp < drop は OK。
        assert!(
            TrainingConfig {
                score_drop_abs: Some(3000),
                score_clamp_abs: Some(4144),
                ..base_cfg()
            }
            .validate()
            .is_err()
        );
        assert!(
            TrainingConfig {
                score_drop_abs: Some(32000),
                score_clamp_abs: Some(4144),
                ..base_cfg()
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn pause_resume_matches_uninterrupted_teacher_sequence() {
        assert_pause_resume_sequence(false, false, false, None);
    }

    #[test]
    fn pause_resume_sampling_mixing_and_window_shuffle_matches_continuation() {
        assert_pause_resume_sequence(true, true, false, None);
    }

    #[test]
    fn pause_resume_filter_free_tree_sampling_accepts_legacy_loader_settings() {
        assert_pause_resume_sequence(false, true, false, None);
    }

    #[test]
    fn independent_sampling_rejects_changed_definition_and_resumes_matching_input() {
        assert_pause_resume_sequence(true, true, true, None);
    }

    #[test]
    fn prepared_sampling_bucket_must_match_training_definition() {
        use crate::sampling::{KeepBucket, Sampling};

        let cfg = TrainingConfig {
            sampling: Sampling {
                keep_bucket: Some(KeepBucket::Spec {
                    spec: "handmajor3".into(),
                }),
                bucket_keep_rates: Some(vec![1.0; 3]),
                ..Default::default()
            },
            ..base_cfg()
        };
        let lr = StepLR {
            start: 0.001,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let output = tempfile::tempdir().unwrap();
        let data = [output.path().join("missing.psv")];
        for spec in ["handmajor4", "ownking:2/3"] {
            let prepared = Sampling {
                keep_bucket: Some(KeepBucket::Spec { spec: spec.into() }),
                ..Default::default()
            }
            .prepare_keep_bucket()
            .unwrap();
            let error = run_with_prepared_keep_bucket(
                &mut MockBackend::new(),
                &data,
                (&BucketMode::KingRank9, prepared),
                &lr,
                &wdl,
                &cfg,
                None,
            )
            .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().contains("prepared sampling bucket"));
        }
    }

    #[test]
    fn independent_progress_sampling_rejects_changed_coefficient_contents() {
        use crate::sampling::{KeepBucket, Sampling};

        let output = tempfile::tempdir().unwrap();
        let coeff = output.path().join("progress.bin");
        let mut bytes = vec![0; 8 * shogi_features::SHOGI_PROGRESS_KP_ABS_NUM_WEIGHTS];
        std::fs::write(&coeff, &bytes).unwrap();
        let mut cfg = TrainingConfig {
            sampling: Sampling {
                keep_bucket: Some(KeepBucket::ProgressKpAbs {
                    progress_coeff: coeff.clone(),
                    num_buckets: 8,
                }),
                bucket_keep_rates: Some(vec![1.0; 8]),
                ..Default::default()
            },
            output_dir: output.path().to_path_buf(),
            end_superbatch: 1,
            ..base_cfg()
        };
        let lr = StepLR {
            start: 0.001,
            gamma: 0.9,
            step: 1,
        };
        let wdl = ConstantWDL { value: 0.0 };
        let data = [sample_psv_path()];
        let prepared = cfg.sampling.prepare_keep_bucket().unwrap();
        run_with_prepared_keep_bucket(
            &mut MockBackend::new().with_file_writes(),
            &data,
            (&BucketMode::KingRank9, prepared),
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .unwrap();
        let checkpoint = output.path().join("test-1.ckpt");
        let state = crate::loader_state::LoaderState::load(&checkpoint)
            .unwrap()
            .unwrap();
        assert_eq!(
            state.settings["bucket_inputs"]["progress_coeff"],
            crate::loader_state::artifact_identity(&coeff).unwrap()
        );

        bytes[..8].copy_from_slice(&0.25f64.to_le_bytes());
        std::fs::write(&coeff, bytes).unwrap();
        cfg.start_superbatch = 2;
        cfg.end_superbatch = 2;
        cfg.resume_checkpoint = Some(checkpoint);
        let err = run(
            &mut MockBackend::new(),
            &data,
            &BucketMode::KingRank9,
            &lr,
            &wdl,
            &cfg,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("bucket_inputs") && err.contains("sha256"),
            "{err}"
        );
    }

    #[test]
    fn pause_resume_mixed_dual_label_all_settings() {
        assert_pause_resume_sequence(true, false, false, Some(DualLabelMode::All));
    }

    #[test]
    fn pause_resume_mixed_dual_label_gated_settings() {
        assert_pause_resume_sequence(true, false, false, Some(DualLabelMode::Gated));
    }

    fn assert_pause_resume_sequence(
        combined: bool,
        tree_sample_eval_only: bool,
        independent: bool,
        dual_label: Option<DualLabelMode>,
    ) {
        use crate::sampling::KeepBucket;

        for threads in [1, 4] {
            for (buffer, shuffle) in [(0, false), (1, true)] {
                for data in [sample_psv_path(), sample_hcpe_path()] {
                    let output = tempfile::tempdir().unwrap();
                    let data = if dual_label.is_some() && data.extension().unwrap() == "psv" {
                        let mut bytes = std::fs::read(&data).unwrap();
                        for (record, (base, second, gate)) in bytes.chunks_exact_mut(40).zip(
                            [
                                (1200_i16, -200_i16, 0),
                                (200, 1200, 0),
                                (-300, 200, 1),
                                (300, -200, 0),
                            ]
                            .into_iter()
                            .cycle(),
                        ) {
                            record[32..34].copy_from_slice(&base.to_le_bytes());
                            record[34..36].copy_from_slice(&second.to_le_bytes());
                            record[39] = gate;
                        }
                        let path = output.path().join("dual.psv");
                        std::fs::write(&path, bytes).unwrap();
                        path
                    } else {
                        data
                    };
                    let paths = if threads == 4 {
                        vec![data.clone(), data.clone()]
                    } else {
                        vec![data.clone()]
                    };
                    let psv = data.extension().unwrap() == "psv";
                    if independent && !psv {
                        continue;
                    }
                    let cfg = TrainingConfig {
                        tree_sample_eval_only: tree_sample_eval_only && psv,
                        output_dir: output.path().to_path_buf(),
                        batch_size: 17,
                        batches_per_superbatch: 7,
                        end_superbatch: 5,
                        teacher_shuffle_buffer_mib: buffer,
                        teacher_shuffle: shuffle,
                        teacher_shuffle_seed: 91,
                        mix_sources: if combined {
                            vec![
                                crate::dataloader::MixSource {
                                    score_drop_abs: Some(1000),
                                    keep_rate: Some(0.75),
                                    dual_label_psv: dual_label.filter(|_| psv),
                                    ..crate::dataloader::MixSource::new(data.clone(), 0.2)
                                },
                                crate::dataloader::MixSource::new(data.clone(), 0.3),
                            ]
                        } else {
                            vec![]
                        },
                        mix_seed: 73,
                        sampling: if combined {
                            crate::sampling::Sampling {
                                keep_rate: 0.8,
                                bucket_keep_rates: psv
                                    .then(|| vec![0.6; if independent { 4 } else { 9 }]),
                                keep_bucket: independent.then(|| KeepBucket::Spec {
                                    spec: "ownking:2/3/7".into(),
                                }),
                                min_ply: psv.then_some(20),
                                skip_seed: 17,
                                wld_skip: psv.then_some(crate::sampling::WldSkip {
                                    target_offset: 150.0,
                                    target_scaling: 240.0,
                                }),
                                decided_score: Some(200),
                                decided_accept: Some(0.6),
                                ..Default::default()
                            }
                        } else {
                            Default::default()
                        },
                        score_drop_abs: if shuffle { Some(400) } else { None },
                        score_clamp_abs: if shuffle { Some(100) } else { None },
                        compute_bucket: data.extension().unwrap() == "psv",
                        threads,
                        ..base_cfg()
                    };
                    let lr = StepLR {
                        start: 0.001,
                        gamma: 0.9,
                        step: 1,
                    };
                    let wdl = ConstantWDL { value: 0.0 };
                    let mut baseline = MockBackend::new();
                    baseline.bucketless = !cfg.compute_bucket;
                    run(
                        &mut baseline,
                        &paths,
                        &ShogiProgressKPAbs,
                        &lr,
                        &wdl,
                        &cfg,
                        None,
                    )
                    .unwrap();
                    let control = output.path().join("live.json");
                    std::fs::write(&control, "{}").unwrap();
                    let paused_cfg = TrainingConfig {
                        control_file: Some(control.clone()),
                        ..cfg.clone()
                    };
                    let mut paused = MockBackend::new().with_file_writes();
                    paused.control_updates = vec![(
                        cfg.batches_per_superbatch,
                        control.clone(),
                        r#"{"pause":true}"#.into(),
                    )];
                    paused.bucketless = !cfg.compute_bucket;
                    let result = run(
                        &mut paused,
                        &paths,
                        &ShogiProgressKPAbs,
                        &lr,
                        &wdl,
                        &paused_cfg,
                        None,
                    );
                    assert!(
                        result
                            .unwrap_err()
                            .get_ref()
                            .unwrap()
                            .is::<TrainingPaused>()
                    );
                    let checkpoint = output.path().join("test-1.ckpt");
                    let state = crate::loader_state::LoaderState::load(&checkpoint)
                        .unwrap()
                        .unwrap();
                    assert_eq!(state.version, 1);
                    assert_eq!(
                        state.settings["tree_sample_eval_only"],
                        serde_json::json!(cfg.tree_sample_eval_only)
                    );
                    assert_eq!(state.superbatch, 1);
                    assert_eq!(
                        state.settings["window_records"],
                        serde_json::json!(
                            crate::dataloader::shuffle_window_records(buffer, cfg.batch_size)
                                .unwrap()
                        )
                    );
                    assert_eq!(state.teachers.len(), if combined { 3 } else { 1 });
                    if combined {
                        assert_eq!(state.settings["sampling"]["decided_score"], 200);
                        assert_eq!(state.settings["sampling"]["decided_accept"], 0.6);
                        assert!(
                            state.teachers[0].position.ordinal > 0
                                || state.teachers[0].position.window_offset > 0
                        );
                        assert_eq!(state.teachers[0].position.mixes.len(), 2);
                    }
                    std::fs::write(&control, "{}").unwrap();
                    let resumed_cfg = TrainingConfig {
                        start_superbatch: 2,
                        resume_checkpoint: Some(checkpoint),
                        ..paused_cfg
                    };
                    if let Some(settings) = cfg.sampling.wld_skip {
                        assert_eq!(
                            state.settings["sampling"]["wld_skip"],
                            serde_json::json!(settings)
                        );
                        let mut changed = resumed_cfg.clone();
                        changed.sampling.wld_skip.as_mut().unwrap().target_offset += 1.0;
                        let error = run(
                            &mut MockBackend::new(),
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &changed,
                            None,
                        )
                        .unwrap_err();
                        assert!(error.to_string().contains("wld_skip"), "{error}");
                    } else {
                        assert!(state.settings["sampling"].get("wld_skip").is_none());
                    }
                    if independent {
                        assert_eq!(
                            state.settings["bucket_inputs"]["mode"],
                            "spec:ownking:2/3/7"
                        );
                        assert_eq!(state.settings["bucket_inputs"]["count"], 4);
                        let mut changed = resumed_cfg.clone();
                        changed.sampling.keep_bucket = Some(KeepBucket::Spec {
                            spec: "oppking:2/3/7".into(),
                        });
                        let error = run(
                            &mut MockBackend::new(),
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &changed,
                            None,
                        )
                        .unwrap_err();
                        assert!(error.to_string().contains("bucket_inputs"), "{error}");
                    }
                    if let Some(mode) = dual_label.filter(|_| psv) {
                        assert_eq!(
                            state.settings["mix_dual_label_psv"],
                            serde_json::json!([mode.canonical_name(), null])
                        );
                    } else {
                        assert!(state.settings.get("mix_dual_label_psv").is_none());
                    }
                    if combined && psv {
                        let mut changed = resumed_cfg.clone();
                        changed.mix_sources[0].dual_label_psv = match dual_label {
                            Some(DualLabelMode::Gated) => Some(DualLabelMode::All),
                            _ => Some(DualLabelMode::Gated),
                        };
                        let error = run(
                            &mut MockBackend::new(),
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &changed,
                            None,
                        )
                        .unwrap_err();
                        assert!(error.to_string().contains("mix_dual_label_psv"), "{error}");
                    }
                    if combined {
                        assert_eq!(
                            state.settings["mix_score_drop_abs"],
                            serde_json::json!([1000, null])
                        );
                        assert_eq!(
                            state.settings["mix_keep_rate"],
                            serde_json::json!([0.75, null])
                        );
                        let mut changed = resumed_cfg.clone();
                        changed.mix_sources[0].score_drop_abs = Some(1001);
                        changed.mix_sources[0].keep_rate = Some(0.8);
                        changed.sampling.decided_accept = Some(0.5);
                        if cfg.tree_sample_eval_only {
                            assert_eq!(state.settings["sampling"]["tree_sample_accept"], 1.0);
                            changed.sampling.tree_sample_accept = 0.25;
                        }
                        let error = run(
                            &mut MockBackend::new(),
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &changed,
                            None,
                        )
                        .unwrap_err();
                        assert!(error.to_string().contains("loader state does not match"));
                        assert!(error.to_string().contains("mix_score_drop_abs"));
                        assert!(error.to_string().contains("mix_keep_rate"));
                        assert!(error.to_string().contains("decided_accept"));
                        if cfg.tree_sample_eval_only {
                            assert!(error.to_string().contains("tree_sample_accept"));
                        }
                    } else {
                        assert!(state.settings["sampling"].get("decided_score").is_none());
                        assert!(state.settings["sampling"].get("decided_accept").is_none());
                        assert!(state.settings.get("mix_score_drop_abs").is_none());
                        assert!(state.settings.get("mix_keep_rate").is_none());
                    }
                    if !(combined && cfg.tree_sample_eval_only) {
                        assert!(
                            state.settings["sampling"]
                                .get("tree_sample_accept")
                                .is_none()
                        );
                    }
                    assert!(state.settings.get("mix_score_clamp_abs").is_none());
                    if buffer > 0 {
                        let mut mismatched = state.clone();
                        let missing_or_changed_key = if combined && cfg.tree_sample_eval_only {
                            mismatched.settings["sampling"]
                                .as_object_mut()
                                .unwrap()
                                .remove("tree_sample_accept");
                            assert!(state.teachers[0].position.window_offset > 0);
                            "tree_sample_accept"
                        } else {
                            mismatched.settings["window_records"] = serde_json::json!(
                                state.settings["window_records"].as_u64().unwrap() + 1
                            );
                            "window_records"
                        };
                        mismatched
                            .save(resumed_cfg.resume_checkpoint.as_ref().unwrap())
                            .unwrap();
                        let error = run(
                            &mut MockBackend::new(),
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &resumed_cfg,
                            None,
                        )
                        .unwrap_err();
                        assert!(error.to_string().contains("loader state does not match"));
                        assert!(error.to_string().contains(missing_or_changed_key));
                        assert!(error.to_string().contains("--resume-input restart"));
                        let restart_cfg = TrainingConfig {
                            resume_input: crate::loader_state::ResumeInput::Restart,
                            output_dir: resumed_cfg.output_dir.join("restart"),
                            ..resumed_cfg.clone()
                        };
                        let mut restarted = MockBackend::new();
                        restarted.bucketless = !cfg.compute_bucket;
                        run(
                            &mut restarted,
                            &paths,
                            &ShogiProgressKPAbs,
                            &lr,
                            &wdl,
                            &restart_cfg,
                            None,
                        )
                        .unwrap();
                        state
                            .save(resumed_cfg.resume_checkpoint.as_ref().unwrap())
                            .unwrap();
                    }
                    let mut resumed = MockBackend::new();
                    resumed.bucketless = !cfg.compute_bucket;
                    run(
                        &mut resumed,
                        &paths,
                        &ShogiProgressKPAbs,
                        &lr,
                        &wdl,
                        &resumed_cfg,
                        None,
                    )
                    .unwrap();
                    paused.seen_features.extend(resumed.seen_features);
                    assert_eq!(paused.seen_features, baseline.seen_features);
                    paused.seen_scores.extend(resumed.seen_scores);
                    assert_eq!(
                        paused.seen_scores, baseline.seen_scores,
                        "threads={threads} window={buffer} data={data:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn rewritten_true_pause_is_detected_even_if_false_was_not_polled() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("control.json");
        std::fs::write(&path, r#"{"pause":true}"#).unwrap();
        let mut control = LiveControl::default();
        control.poll(&path);
        control.pause_requested = false;
        let initial = control.revision.as_ref().unwrap().0.unwrap();
        std::fs::write(&path, r#"{"pause":false}"#).unwrap();
        std::fs::write(&path, r#"{"pause":true}"#).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(initial + std::time::Duration::from_secs(1))
            .unwrap();
        control.poll(&path);
        assert!(control.pause_requested);
    }

    #[test]
    fn final_superbatch_pause_completes_experiment_normally() {
        let output = tempfile::tempdir().unwrap();
        let path = output.path().join("control.json");
        let experiment_path = output.path().join("experiment.json");
        let mut logger = experiment_logger(experiment_path.clone(), "final-pause");
        let cfg = TrainingConfig {
            output_dir: output.path().to_path_buf(),
            ..base_cfg()
        };
        let mut backend = MockBackend::new().with_file_writes();
        backend.control_updates = vec![(
            cfg.end_superbatch * cfg.batches_per_superbatch,
            path,
            r#"{"pause":true}"#.into(),
        )];
        run(
            &mut backend,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &StepLR {
                start: 0.001,
                gamma: 0.9,
                step: 1,
            },
            &ConstantWDL { value: 0.0 },
            &cfg,
            Some(&mut logger),
        )
        .unwrap();
        let doc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(experiment_path).unwrap()).unwrap();
        assert_eq!(doc["status"], "completed");
        assert_eq!(doc["results"]["interrupted"], false);
        assert_eq!(doc["stopped"]["paused"], false);
    }

    #[test]
    fn explicit_resume_superbatch_restarts_input_without_loading_sidecar() {
        let output = tempfile::tempdir().unwrap();
        let checkpoint = output.path().join("test-1.ckpt");
        std::fs::write(checkpoint.with_extension("loader.json"), b"invalid").unwrap();
        let cfg = TrainingConfig {
            output_dir: output.path().to_path_buf(),
            resume_checkpoint: Some(checkpoint),
            resume_superbatch_override: true,
            start_superbatch: 2,
            end_superbatch: 2,
            ..base_cfg()
        };
        let mut backend = MockBackend::new().with_file_writes();
        run(
            &mut backend,
            &[sample_psv_path()],
            &ShogiProgressKPAbs,
            &StepLR {
                start: 0.001,
                gamma: 0.9,
                step: 1,
            },
            &ConstantWDL { value: 0.0 },
            &cfg,
            None,
        )
        .unwrap();
        assert_eq!(backend.steps, cfg.batches_per_superbatch);
    }

    #[test]
    fn explicit_control_file_overrides_default() {
        for explicit in [None, Some(r#"{"target_superbatches":2}"#)] {
            let output = tempfile::tempdir().unwrap();
            std::fs::write(
                output.path().join("control.json"),
                r#"{"target_superbatches":1,"pause":true}"#,
            )
            .unwrap();
            let path = output.path().join("override.json");
            if let Some(text) = explicit {
                std::fs::write(&path, text).unwrap();
            }
            let cfg = TrainingConfig {
                output_dir: output.path().to_path_buf(),
                control_file: Some(path),
                ..base_cfg()
            };
            let mut backend = MockBackend::new().with_file_writes();
            run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &StepLR {
                    start: 0.001,
                    gamma: 0.9,
                    step: 1,
                },
                &ConstantWDL { value: 0.0 },
                &cfg,
                None,
            )
            .unwrap();
            let end = if explicit.is_some() {
                2
            } else {
                cfg.end_superbatch
            };
            assert_eq!(backend.steps, end * cfg.batches_per_superbatch);
        }
    }

    #[test]
    fn default_control_pause_requires_a_rewrite_after_startup() {
        for (initial, updates, paused_at) in [
            (None, vec![], None),
            (Some(r#"{"pause":true}"#), vec![], None),
            (Some("{}"), vec![(1, r#"{"pause":true}"#)], Some(1)),
            (
                Some(r#"{"pause":true}"#),
                vec![(1, r#"{ "pause": true }"#)],
                Some(1),
            ),
            (Some("{}"), vec![(3, r#"{"pause":true}"#)], None),
            (
                Some(r#"{"pause":false}"#),
                vec![(1, r#"{"pause":true}"#)],
                Some(1),
            ),
            (
                Some(r#"{"pause":true}"#),
                vec![(1, r#"{"pause":false}"#), (2, r#"{"pause":true}"#)],
                Some(2),
            ),
        ] {
            let output = tempfile::tempdir().unwrap();
            let path = output.path().join("control.json");
            if let Some(text) = initial {
                std::fs::write(&path, text).unwrap();
            }
            let cfg = TrainingConfig {
                output_dir: output.path().to_path_buf(),
                save_rate: 10,
                latest_checkpoint_rate: Some(1),
                ..base_cfg()
            };
            let mut backend = MockBackend::new().with_file_writes();
            let final_text = updates.last().map(|(_, text)| *text).or(initial);
            backend.control_updates = updates
                .into_iter()
                .map(|(sb, text)| (sb * cfg.batches_per_superbatch, path.clone(), text.into()))
                .collect();
            let result = run(
                &mut backend,
                &[sample_psv_path()],
                &ShogiProgressKPAbs,
                &StepLR {
                    start: 0.001,
                    gamma: 0.9,
                    step: 1,
                },
                &ConstantWDL { value: 0.0 },
                &cfg,
                None,
            );
            if paused_at.is_some() {
                assert!(
                    result
                        .unwrap_err()
                        .get_ref()
                        .unwrap()
                        .is::<TrainingPaused>()
                );
            } else {
                result.unwrap();
            }
            let history = output.path().join("control_history.jsonl");
            if let Some(sb) = paused_at {
                let text = std::fs::read_to_string(history).unwrap();
                let entries: Vec<serde_json::Value> = text
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0]["pause"], true);
                assert_eq!(entries[0]["superbatch"], sb);
            } else {
                assert!(!history.exists());
            }
            let end = paused_at.unwrap_or(cfg.end_superbatch);
            assert_eq!(backend.steps, end * cfg.batches_per_superbatch);
            assert!(output.path().join(format!("test-{end}.bin")).is_file());
            assert!(output.path().join(format!("test-{end}.ckpt")).exists());
            assert!(
                output
                    .path()
                    .join(format!("test-{end}.loader.json"))
                    .exists()
            );
            assert!(
                !output
                    .path()
                    .join(format!("latest-checkpoints/test-{end}.ckpt"))
                    .exists()
            );
            assert_eq!(std::fs::read_to_string(&path).ok().as_deref(), final_text);
        }
    }

    #[test]
    fn format_hms_renders_expected_buckets() {
        assert_eq!(format_hms(0.0), "0s");
        assert_eq!(format_hms(42.0), "42s");
        assert_eq!(format_hms(125.0), "2m05s");
        assert_eq!(format_hms(3661.0), "1h01m01s");
        assert_eq!(format_hms(f32::NAN as f64), "??");
        assert_eq!(format_hms(-1.0), "??");
    }
}
