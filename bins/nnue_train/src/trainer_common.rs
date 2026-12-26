use std::sync::Arc;
use std::time::{Duration, Instant};

use gpu_runtime::{
    CudaContext, CudaEvent, CudaModule, CudaStream, DeviceBuffer, LaunchConfig, cuda_launch,
};
use nnue_format::layerstack_weights::FtQa;
use nnue_train::{dataloader::Batch, packed_indices::PackedIndices};
use shogi_features::FeatureSetSpec;

use crate::kernel_module::*;
#[cfg(feature = "oxide")]
use crate::kernels::*;

pub(crate) const FT_QAT_PIECE_ONLY: u32 = u32::MAX;

pub(crate) fn copy_ft_qat(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    source: &DeviceBuffer<f32>,
    destination: &DeviceBuffer<f32>,
    threat_start: usize,
    ft_qa: FtQa,
) -> Result<(), Box<dyn std::error::Error>> {
    debug_assert_eq!(source.len(), destination.len());
    let mut config = cfg_1d(1);
    config.grid_dim.0 = u32::try_from(source.len().max(1).div_ceil(config.block_dim.0 as usize))?;
    let qat_boundary = threat_start as u64 | (u64::from(ft_qa == FtQa::Qa255) << 63);
    // SAFETY: source and destination are separate live allocations of the same size.
    unsafe {
        cuda_launch! {
            kernel: ft_qat_copy, stream: stream, module: module, config: config,
            args: [slice(source), slice(destination), qat_boundary]
        }
    }?;
    Ok(())
}

pub(crate) fn round_ft_for_export(weights: &mut [f32], bias: &mut [f32], ft_qa: FtQa) {
    let qa = ft_qa.scale() as f32;
    // Snap the export snapshot before the format-specific writer applies its integer bounds.
    for value in weights.iter_mut().chain(bias) {
        *value = (*value * qa).round_ties_even() / qa;
    }
}

#[cfg(test)]
#[test]
fn ft_qat_export_preserves_ties_and_format_bounds() -> std::io::Result<()> {
    use nnue_format::LayerStackWeights;
    use shogi_features::{FeatureSet, ThreatProfile};

    let spec = FeatureSet::HalfKaHmMerged
        .spec()
        .with_threat_profile(ThreatProfile::CrossSide);
    let mut net = LayerStackWeights::zeroed(spec, 4, 4, 4, 2);
    let threat_start = spec.base_ft_in() * 4;
    net.ft_b.copy_from_slice(&[1.5, -1.5, 300.0, -300.0]);
    net.ft_w[..4].copy_from_slice(&[1.5, -1.5, 300.0, -300.0]);
    net.ft_w[threat_start..threat_start + 4].copy_from_slice(&[1.75, -1.75, 0.5, -0.5]);
    round_ft_for_export(&mut net.ft_w, &mut net.ft_b, net.ft_qa);
    let mut bytes = Vec::new();
    net.save_quantised(&mut bytes, None)?;
    let decoded = LayerStackWeights::load_quantised(&mut bytes.as_slice(), spec, 4, 4, 4, 2)?;
    let dequant = |q: [i16; 4]| q.map(|v| f32::from(v) / 127.0);
    assert_eq!(decoded.ft_b, dequant([190, -190, 32767, -32768]));
    assert_eq!(decoded.ft_w[..4], dequant([190, -190, 32767, -32768]));
    assert_eq!(
        decoded.ft_w[threat_start..threat_start + 4],
        dequant([127, -127, 64, -64])
    );
    Ok(())
}

pub(crate) trait SaveQuantisedExport {
    fn save_quantised_export<W: std::io::Write>(
        &self,
        writer: &mut W,
        fv_scale: Option<i32>,
        output_format: nnue_train::trainer::OutputFormat,
    ) -> std::io::Result<()>;
}

impl SaveQuantisedExport for nnue_format::LayerStackWeights {
    fn save_quantised_export<W: std::io::Write>(
        &self,
        writer: &mut W,
        fv_scale: Option<i32>,
        output_format: nnue_train::trainer::OutputFormat,
    ) -> std::io::Result<()> {
        match output_format {
            nnue_train::trainer::OutputFormat::Tatara => self.save_quantised(writer, fv_scale),
            nnue_train::trainer::OutputFormat::Yaneuraou => {
                nnue_format::save_yaneuraou(writer, self)
            }
        }
    }
}

impl SaveQuantisedExport for nnue_format::SimpleWeights {
    fn save_quantised_export<W: std::io::Write>(
        &self,
        writer: &mut W,
        _fv_scale: Option<i32>,
        output_format: nnue_train::trainer::OutputFormat,
    ) -> std::io::Result<()> {
        match output_format {
            nnue_train::trainer::OutputFormat::Tatara => self.save_quantised(writer),
            nnue_train::trainer::OutputFormat::Yaneuraou => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "--output-format yaneuraou is supported only for the LayerStack architecture",
            )),
        }
    }
}

/// GPU trainer の数値精度と optimizer state の形式を選択する。既定値はすべて無効。
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PrecisionFlags {
    /// cuBLAS の dense 演算で TF32 Tensor Core math mode を使う。無効時は FP32。
    /// 詳細は [`CublasHandle::new`] を参照。
    pub(crate) tf32: bool,
    /// FT forward weight を FP16 mirror または factorized comb から読み込む。
    pub(crate) ft_fp16: bool,
    /// FT activation とその gradient を FP16 で保持する。`ft_fp16` を必要とする。
    pub(crate) ft_fp16_out: bool,
    /// FT weight の optimizer moment を scale 付き FP16 で保持する。
    pub(crate) fp16_opt_state: bool,
    pub(crate) ft_state_host: bool,
}

/// `ft_w` の optimizer moment (`m` / `v`) buffer。既定は `f32`、`--fp16-opt-state` で
/// `f16` (格納時 scale 付き、[`radam_step_f16state`])。`ft_w` は 112.6M 要素で
/// optimizer phase の DRAM traffic を占めるため `f16` 化の効果がある一方、他 9 group
/// の moment は小さく `f16` 化の意味が無いので `f32` (`DeviceBuffer<f32>`) のまま。
pub(crate) enum MomentBuf {
    F32(DeviceBuffer<f32>),
    F16(DeviceBuffer<f16>),
}

impl MomentBuf {
    /// 要素数 `n` の 0 初期化 moment buffer。`fp16` で `f16` / `f32` を選ぶ。
    pub(crate) fn zeroed(
        stream: &CudaStream,
        n: usize,
        fp16: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if fp16 {
            Ok(MomentBuf::F16(DeviceBuffer::<f16>::zeroed(stream, n)?))
        } else {
            Ok(MomentBuf::F32(DeviceBuffer::<f32>::zeroed(stream, n)?))
        }
    }

    #[cfg(feature = "native")]
    pub(crate) fn zeroed_mapped(
        stream: &CudaStream,
        n: usize,
        fp16: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if fp16 {
            Ok(MomentBuf::F16(DeviceBuffer::<f16>::zeroed_mapped(
                stream, n,
            )?))
        } else {
            Ok(MomentBuf::F32(DeviceBuffer::<f32>::zeroed_mapped(
                stream, n,
            )?))
        }
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn is_mapped(&self) -> bool {
        match self {
            MomentBuf::F32(b) => b.is_mapped(),
            MomentBuf::F16(b) => b.is_mapped(),
        }
    }

    /// device → host download し **真値の `f32`** で返す (raw checkpoint 用)。`f16`
    /// variant は格納値が `scale` 倍されているので割り戻す (`f32` variant は scale
    /// 無関係でそのまま)。
    pub(crate) fn to_host_f32(
        &self,
        stream: &CudaStream,
        scale: f32,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        match self {
            MomentBuf::F32(b) => Ok(b.to_host_vec(stream)?),
            MomentBuf::F16(b) => {
                let inv = 1.0_f32 / scale;
                Ok(b.to_host_vec(stream)?
                    .into_iter()
                    .map(|x| (x as f32) * inv)
                    .collect())
            }
        }
    }

    /// device → host download。[`Self::to_host_f32`] と違い格納精度のまま返す。
    pub(crate) fn to_host_tensor(
        &self,
        stream: &CudaStream,
        scale: f32,
    ) -> Result<crate::ckpt::HostTensor, Box<dyn std::error::Error>> {
        Ok(match self {
            MomentBuf::F32(b) => crate::ckpt::HostTensor::F32(b.to_host_vec(stream)?),
            MomentBuf::F16(b) => crate::ckpt::HostTensor::ScaledF16 {
                values: b.to_host_vec(stream)?,
                inverse_scale: 1.0_f32 / scale,
            },
        })
    }

    /// **真値の `f32`** slice から moment buffer を作る (raw checkpoint resume 用)。
    /// `fp16` で variant を選ぶ。`f16` variant は `scale` を掛けてから半精度化し、
    /// `f16` 有限域 (`|x| <= 65504`) を超える値は clamp する (`f32` で書かれた
    /// checkpoint を `--fp16-opt-state` で resume したとき外れ値が `inf` 化して以降の
    /// step を壊すのを防ぐ。[`radam_step_f16state`] の格納時 clamp と同方針)。
    pub(crate) fn from_host_f32(
        stream: &CudaStream,
        data: &[f32],
        fp16: bool,
        scale: f32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if fp16 {
            Ok(MomentBuf::F16(DeviceBuffer::from_host(
                stream,
                &moment_to_f16(data, scale),
            )?))
        } else {
            Ok(MomentBuf::F32(DeviceBuffer::from_host(stream, data)?))
        }
    }

    pub(crate) fn copy_from_host_f32(
        &mut self,
        stream: &CudaStream,
        data: &[f32],
        fp16: bool,
        scale: f32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            MomentBuf::F32(b) if !fp16 && b.len() == data.len() => {
                b.copy_from_host(stream, data)?;
            }
            MomentBuf::F16(b) if fp16 && b.len() == data.len() => {
                b.copy_from_host(stream, &moment_to_f16(data, scale))?;
            }
            _ => *self = Self::from_host_f32(stream, data, fp16, scale)?,
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn cu_deviceptr(&self) -> u64 {
        match self {
            MomentBuf::F32(b) => b.cu_deviceptr(),
            MomentBuf::F16(b) => b.cu_deviceptr(),
        }
    }
}

fn moment_to_f16(data: &[f32], scale: f32) -> Vec<f16> {
    data.iter()
        .map(|&x| (x * scale).clamp(-65504.0, 65504.0) as f16)
        .collect()
}

pub(crate) fn upload_into(
    stream: &CudaStream,
    dst: &mut DeviceBuffer<f32>,
    src: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    if dst.len() == src.len() {
        dst.copy_from_host(stream, src)?;
    } else {
        *dst = DeviceBuffer::from_host(stream, src)?;
    }
    Ok(())
}

/// [`GpuTrainer::step_impl`] の出力。
///
/// `loss` は batch 全体の二乗誤差和 (`Σ err²`、position 数で割る前)。`net_output`
/// は held-out validation (`validate == true`) のときだけ position ごとの net
/// 出力スカラ (`n_pos` 個) で埋まり、通常の training step では空。
pub(crate) struct StepOutput {
    pub(crate) loss: f64,
    pub(crate) net_output: Vec<f32>,
}

/// Smoke / trainer 用の 1 batch 入力データ。
/// owned 版 (smoke path) と borrowed 版 (train_step path) を統一するため scalar の
/// `per_pos_norm` を持ち (= 1/n_pos)、ref 化された slice を直接 H2D 投入する。
pub(crate) struct BatchData<'a> {
    pub(crate) n_pos: usize,
    pub(crate) stm_indices: &'a [i32], // (n_pos × max_active)、-1 padding 可
    pub(crate) nstm_indices: &'a [i32],
    /// `Some` なら index はここにあり、上の 2 slice は空。
    pub(crate) packed: Option<&'a PackedIndices>,
    pub(crate) nnz: &'a [i32], // (n_pos)、両 perspective 共通の実 active 数
    pub(crate) bucket_idx: &'a [i32], // (n_pos)、progress-kpabs が emit する 0..num_buckets-1
    pub(crate) score: &'a [f32], // (n_pos)、target eval cp の元
    pub(crate) wdl: &'a [f32], // (n_pos)、0.0 (Loss) / 0.5 (Draw) / 1.0 (Win) / 負 (score のみ)
    pub(crate) per_pos_norm: f32, // 1/n_pos scalar (loss kernel が `norm[bi]` を本値の broadcast で読む)
}

/// `BatchData` を owned 形で組み立てるための一時 buffer (smoke / test 用)。本体 train_step
/// path では `BatchData::from_batch_ref` を使う (slice 借用)。
pub(crate) struct BatchDataOwned {
    pub(crate) n_pos: usize,
    pub(crate) stm_indices: Vec<i32>,
    pub(crate) nstm_indices: Vec<i32>,
    pub(crate) nnz: Vec<i32>,
    pub(crate) bucket_idx: Vec<i32>,
    pub(crate) score: Vec<f32>,
    pub(crate) wdl: Vec<f32>,
}

impl BatchDataOwned {
    pub(crate) fn as_ref(&self) -> BatchData<'_> {
        let n = self.n_pos;
        BatchData {
            n_pos: n,
            stm_indices: &self.stm_indices,
            nstm_indices: &self.nstm_indices,
            packed: None,
            nnz: &self.nnz,
            bucket_idx: &self.bucket_idx,
            score: &self.score,
            wdl: &self.wdl,
            per_pos_norm: if n == 0 { 0.0 } else { 1.0_f32 / n as f32 },
        }
    }
}

impl BatchData<'_> {
    /// 決定論的な smoke 用 dummy batch。bucket_idx=0、small random sparse indices。
    /// `feature_set` で `max_active` (1 perspective あたり active feature 数) と
    /// index の範囲 `[0, ft_in)` が決まる。
    pub(crate) fn smoke_dummy(n_pos: usize, feature_set: FeatureSetSpec) -> BatchDataOwned {
        let ft_in = feature_set.ft_in();
        let max_active = feature_set.max_active();
        let mut stm_indices = vec![-1_i32; n_pos * max_active];
        let mut nstm_indices = vec![-1_i32; n_pos * max_active];
        // 各 position に max_active 個の deterministic 実 index を入れる。
        // range [0, ft_in) で seed-based に分散。index 列は factorizer 非依存
        // (仮想行は trainer の fold / reduce kernel が配線する)。
        let mut s: u64 = 0xdead_beef;
        for b in 0..n_pos {
            for k in 0..max_active {
                // xorshift
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let idx = (s as usize % ft_in) as i32;
                stm_indices[b * max_active + k] = idx;
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let idx2 = (s as usize % ft_in) as i32;
                nstm_indices[b * max_active + k] = idx2;
            }
        }
        BatchDataOwned {
            n_pos,
            stm_indices,
            nstm_indices,
            nnz: vec![max_active as i32; n_pos],
            bucket_idx: vec![0_i32; n_pos],
            score: vec![0.0_f32; n_pos],
            wdl: vec![0.5_f32; n_pos],
        }
    }

    /// bucket-aware backend (LayerStack) 用: `nnue-train` dataloader の `Batch` +
    /// per-position bucket (= `n_pos` 個) から borrowed `BatchData` を作る (`.to_vec()` を
    /// 避けて 22 MB の CPU memcpy を削減)。`bucket_idx.len() == n_pos` を厳密 assert する
    /// ので、誤って空 slice を渡すと panic で検出される。
    pub(crate) fn from_batch_ref<'a>(batch: &'a Batch, bucket_idx: &'a [i32]) -> BatchData<'a> {
        let n_pos = batch.n_positions;
        assert_eq!(
            bucket_idx.len(),
            n_pos,
            "bucket_idx len ({}) must equal batch.n_positions ({})",
            bucket_idx.len(),
            n_pos
        );
        Self::from_batch_inner(batch, bucket_idx)
    }

    /// bucket-less backend (Simple) 用: bucket_idx は空 slice。`TrainingConfig::compute_bucket
    /// = false` で worker が bucket 計算を skip した経路で使う (`SimpleGpuTrainer::train_step`
    /// は元から bucket_idx を参照しない契約のため空 slice で安全)。LayerStack 経路で誤って
    /// 本 fn を呼ぶと bucket_idx 不在で backend kernel が読む先がなくなるが、それは
    /// host driver の責任で本 fn 内は検査しない (LayerStack ↔ Simple の host driver は
    /// 別 path で型混在しない)。
    pub(crate) fn from_batch_ref_bucketless<'a>(batch: &'a Batch) -> BatchData<'a> {
        Self::from_batch_inner(batch, &[])
    }

    pub(crate) fn from_batch_inner<'a>(batch: &'a Batch, bucket_idx: &'a [i32]) -> BatchData<'a> {
        let n_pos = batch.n_positions;
        let max_active = batch.feature_set.max_active();
        assert_eq!(
            batch.max_active,
            max_active,
            "Batch::max_active ({}) must equal feature set '{}' max_active ({})",
            batch.max_active,
            batch.feature_set.canonical_name(),
            max_active
        );
        let span = if batch.packed.is_some() {
            0
        } else {
            n_pos * max_active
        };
        let norm = if n_pos == 0 {
            0.0
        } else {
            1.0_f32 / n_pos as f32
        };
        BatchData {
            n_pos,
            stm_indices: &batch.stm_indices[..span],
            nstm_indices: &batch.nstm_indices[..span],
            packed: batch.packed.as_ref(),
            nnz: &batch.nnz[..n_pos],
            bucket_idx,
            score: &batch.score[..n_pos],
            wdl: &batch.wdl[..n_pos],
            per_pos_norm: norm,
        }
    }
}

macro_rules! trainer_backend_impl {
    (
        trainer: $trainer:ty,
        feature_set: $($feature_set:ident).+,
        batch: $batch_kind:ident,
        weights: $weights:ident,
        $(snapshot: $snapshot:ident,)?
        $(index_allocator: $index_allocator:ident,)?
        $(prepare_pairs: $prepare_pairs:ident,)?
        $(begin_superbatch: $begin_superbatch:ident,)?
        $(finish_superbatch: $finish_superbatch:ident,)?
        $(king_aux_metrics: $king_aux_metrics:ident,)?
        step_error: $step_error:literal,
        validate_error: $validate_error:literal,
        flush_error: $flush_error:literal,
        weights_error: $weights_error:literal,
        resume_error: $resume_error:literal $(,)?
    ) => {
        impl nnue_train::trainer::TrainerBackend for $trainer {
            fn completed_steps(&self) -> u64 {
                self.step_count
            }

            $(
                #[cfg(feature = "native")]
                fn packed_index_allocator(
                    &self,
                ) -> Option<std::sync::Arc<dyn nnue_train::packed_indices::IndexAllocator>> {
                    self.$index_allocator()
                }
            )?

            $(
                #[cfg(feature = "native")]
                fn prepare_ft_pairs(&mut self, batch: &nnue_train::dataloader::Batch) -> std::io::Result<Option<usize>> {
                    self.$prepare_pairs(batch).map(Some).map_err(|e| std::io::Error::other(e.to_string()))
                }
            )?
            fn train_step(
                &mut self,
                batch: &nnue_train::dataloader::Batch,
                bucket_idx: &[i32],
                lr: f32,
                wdl_lambda: gpu_kernels::pointwise::wdl_jitter::WdlBlend,
                loss: nnue_train::trainer::LossKind,
            ) -> std::io::Result<f64> {
                // dataloader が出した batch の feature set が trainer 構築時に選んだ
                // feature set と一致することを確認する。buffer サイズ / kernel launch
                // 次元は trainer の feature set 前提で確保済のため、不一致は
                // out-of-bounds になる。
                if batch.feature_set != self.$($feature_set).+ {
                    return Err(std::io::Error::other(format!(
                        "batch feature set '{}' does not match trainer feature set '{}'",
                        batch.feature_set.canonical_name(),
                        self.$($feature_set).+.canonical_name(),
                    )));
                }
                let data = $crate::trainer_common::trainer_backend_impl!(
                    @batch $batch_kind,
                    batch,
                    bucket_idx
                );
                self.step(&data, lr, wdl_lambda, loss)
                    .map_err(|e| std::io::Error::other(format!($step_error, e)))
            }

            fn validate_step(
                &mut self,
                batch: &nnue_train::dataloader::Batch,
                bucket_idx: &[i32],
                wdl_lambda: f32,
                loss: nnue_train::trainer::LossKind,
            ) -> std::io::Result<nnue_train::trainer::ValidationStepOutput> {
                // dataloader が出した batch の feature set が trainer 構築時に選んだ
                // feature set と一致することを確認する。buffer サイズ / kernel launch
                // 次元は trainer の feature set 前提で確保済のため、不一致は
                // out-of-bounds になる。
                if batch.feature_set != self.$($feature_set).+ {
                    return Err(std::io::Error::other(format!(
                        "batch feature set '{}' does not match trainer feature set '{}'",
                        batch.feature_set.canonical_name(),
                        self.$($feature_set).+.canonical_name(),
                    )));
                }
                let data = $crate::trainer_common::trainer_backend_impl!(
                    @batch $batch_kind,
                    batch,
                    bucket_idx
                );
                let timing = self.input_ring.timing();
                let out = self
                    .validate(&data, wdl_lambda, loss)
                    .map_err(|e| std::io::Error::other(format!($validate_error, e)))?;
                self.input_ring.resume_timing(timing);
                let n = batch.n_positions as f64;
                let (weighted_loss_sum, weight_sum) = if loss.wrm_extended() && n > 0.0 {
                    let weight_sum = self
                        .weight_sum_acc
                        .to_host_vec(&self.stream)
                        .map_err(|e| std::io::Error::other(format!($validate_error, e)))?[0];
                    // The kernel scales the batch numerator by n / weight_sum for training.
                    (out.loss * (weight_sum / n), weight_sum)
                } else {
                    (out.loss, n)
                };
                Ok(nnue_train::trainer::ValidationStepOutput {
                    weighted_loss_sum,
                    weight_sum,
                    net_output: out.net_output,
                })
            }

            fn flush_pending_loss(&mut self) -> std::io::Result<f64> {
                self.input_ring.drained = true;
                self.loss_ring
                    .flush_pending_loss()
                    .map_err(|e| std::io::Error::other(format!($flush_error, e)))
            }

            fn take_step_timing(&mut self) -> Option<nnue_train::trainer::StepTiming> {
                Some($crate::trainer_common::take_step_timing(
                    &mut self.loss_ring,
                    &mut self.input_ring,
                ))
            }

            $(
                fn begin_superbatch(&mut self, sb: usize) -> std::io::Result<()> {
                    self.$begin_superbatch(sb)
                }
            )?

            $(
                fn finish_superbatch(&mut self) -> std::io::Result<()> {
                    self.$finish_superbatch()
                }
            )?

            $(
                fn take_king_aux_metrics(&mut self) -> std::io::Result<Option<nnue_train::experiment::KingAuxMetrics>> {
                    self.$king_aux_metrics().map_err(|err| std::io::Error::other(err.to_string()))
                }
            )?

            fn save_checkpoint(
                &mut self,
                path: &std::path::Path,
                fv_scale: Option<i32>,
                output_format: nnue_train::trainer::OutputFormat,
            ) -> std::io::Result<()> {
                let weights = self
                    .$weights()
                    .map_err(|e| std::io::Error::other(format!($weights_error, e)))?;
                nnue_train::artifact::write_atomic_keeping_read_only(path, |writer| {
                    weights.save_quantised_export(writer, fv_scale, output_format)
                        .map_err(|error| nnue_train::artifact::path_error(path, error))
                })
            }

            fn save_resume_checkpoint(
                &mut self,
                path: &std::path::Path,
                superbatch: usize,
                producer: &nnue_train::trainer::CheckpointProducer,
                lr_horizon: Option<usize>,
            ) -> std::io::Result<()> {
                self.save_raw_checkpoint(path, superbatch, producer, lr_horizon)
                    // `io::Error` は downcast して `ErrorKind` を保持したまま返す。
                    .map_err(|e| match e.downcast::<std::io::Error>() {
                        Ok(io_err) => *io_err,
                        Err(other) => std::io::Error::other(format!($resume_error, other)),
                    })
            }

            $(
                fn snapshot_checkpoint(
                    &mut self,
                    superbatch: usize,
                    producer: &nnue_train::trainer::CheckpointProducer,
                    lr_horizon: Option<usize>,
                ) -> std::io::Result<
                    Option<Box<dyn nnue_train::checkpoint_writer::CheckpointSource + Send>>,
                > {
                    let snapshot = self
                        .$snapshot(superbatch, producer, lr_horizon)
                        .map_err(|e| std::io::Error::other(format!($resume_error, e)))?;
                    Ok(Some(Box::new(snapshot)))
                }
            )?

            fn read_fp16_clamp_count(&mut self) -> std::io::Result<(u64, u64)> {
                // `to_host_vec` 内部の `stream.synchronize` で十分。cumulative counter は
                // superbatch 末の報告にだけ使うため、同期 path で問題ない。
                let host = self
                    .fp16_clamp_counter
                    .to_host_vec(&self.stream)
                    .map_err(|e| {
                        std::io::Error::other(format!("clamp counter D2H failed: {e}"))
                    })?;
                Ok((host[0], self.fp16_clamp_elems_written))
            }
        }
    };
    (@batch bucketed, $batch:ident, $bucket_idx:ident) => {
        $crate::trainer_common::BatchData::from_batch_ref($batch, $bucket_idx)
    };
    (@batch bucketless, $batch:ident, $bucket_idx:ident) => {{
        // bucketless 経路では下流が `bucket_idx` に触れないため、受け取るだけでよい。
        let _ = $bucket_idx;
        $crate::trainer_common::BatchData::from_batch_ref_bucketless($batch)
    }};
}

pub(crate) use trainer_backend_impl;

/// `LaunchConfig` builder for 1D launch with `BLOCK_DIM` per block.
pub(crate) fn cfg_1d(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: grid_dim_1d(n, BLOCK_DIM),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// 各局面の有効な特徴を巡る kernel の起動範囲。native の kernel は 1 局面を 1 warp が受け持ち、
/// cuda-oxide の kernel は 1 枠を 1 thread が受け持つ。後者の範囲は native の kernel にも足りる。
pub(crate) fn cfg_active_features(batch: usize, max_active: usize) -> LaunchConfig {
    let threads = if cfg!(feature = "native") {
        32
    } else {
        max_active.max(32)
    };
    cfg_1d(batch * threads)
}

/// `dense_bias_grad_tiled` が扱える out_dim の上限。kernel の shared `PARTIAL` 容量
/// (= block_dim 上限) と一致させる。`block_dim = R * out_dim <= 256` を保証するため、
/// caller は out_dim がこれを超える層では generic `bias_grad` に fall back する。
pub(crate) const DENSE_BIAS_GRAD_MAX_OUT: u32 = 256;

/// Grid sizing 用の device occupancy パラメータ。grid 上限を実機の SM 数から導出する
/// ため、trainer 構築時に 1 度だけ問い合わせて保持する。特定 GPU 固定の grid 上限を
/// 避けるためのもの。
#[derive(Clone, Copy)]
pub(crate) struct DeviceOccupancy {
    /// SM 数 (`CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`)。
    sm_count: u32,
    /// SM あたり常駐 thread 上限 (`CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`)。
    max_threads_per_sm: u32,
}

impl DeviceOccupancy {
    /// `ctx` の device から SM 数 / SM あたり thread 上限を問い合わせる。driver attribute
    /// 照会で kernel launch には非依存 (`CudaContext::compute_capability` と同経路)。
    pub(crate) fn query(ctx: &CudaContext) -> Result<Self, Box<dyn std::error::Error>> {
        let (sm, threads) = gpu_runtime::device_occupancy_attributes(ctx)?;
        Ok(Self {
            sm_count: sm.max(1) as u32,
            max_threads_per_sm: threads.max(1) as u32,
        })
    }

    /// `block_dim` thread の block で全 SM を thread 占有上限まで埋める block 数
    /// `sm_count * floor(max_threads_per_sm / block_dim)`。grid をこれ以上に増やしても
    /// occupancy は頭打ちになる。caller の `block_dim` は常に ~128 以上なので thread
    /// 占有が SM あたり常駐 block 数のハード上限より先に効き、その上限の別途クランプは
    /// 要らない。
    pub(crate) fn fill_blocks(self, block_dim: u32) -> u32 {
        let per_sm = (self.max_threads_per_sm / block_dim.max(1)).max(1);
        self.sm_count.saturating_mul(per_sm).max(1)
    }

    /// SM 数 / SM thread 上限を直接与えて構築する (CUDA device 非依存の単体テスト用)。
    #[cfg(test)]
    pub(crate) const fn from_counts(sm_count: u32, max_threads_per_sm: u32) -> Self {
        Self {
            sm_count,
            max_threads_per_sm,
        }
    }
}

/// `dense_bias_grad_tiled` の launch config。`block_dim = R * out_dim` で `R` は
/// `floor(DENSE_BIAS_GRAD_MAX_OUT / out_dim)` を超えない最大 2 冪 (kernel の tree
/// reduction が `R` を完全に畳める前提、`block_dim <= DENSE_BIAS_GRAD_MAX_OUT` も満たす)。
/// grid は batch を `R` 行/thread で覆う上限 `ceil(batch / R)` と、実機 SM を thread 占有
/// 上限まで埋める `occ.fill_blocks(block_dim)` の小さい方。後者で grid を occupancy が
/// 頭打ちになる点に抑え、余分な global atomic contention を避ける (SM 数を実機問い合わせ
/// 値から導くので特定 GPU 非依存)。caller は `1 <= out_dim <= DENSE_BIAS_GRAD_MAX_OUT`
/// を保証する。
pub(crate) fn cfg_dense_bias_grad(occ: DeviceOccupancy, batch: u32, out_dim: u32) -> LaunchConfig {
    debug_assert!(
        (1..=DENSE_BIAS_GRAD_MAX_OUT).contains(&out_dim),
        "cfg_dense_bias_grad requires 1 <= out_dim <= {DENSE_BIAS_GRAD_MAX_OUT}, got {out_dim}"
    );
    let cap = (DENSE_BIAS_GRAD_MAX_OUT / out_dim).max(1);
    let mut r = 1_u32;
    while r * 2 <= cap {
        r *= 2;
    }
    let block = r * out_dim;
    let grid = batch.div_ceil(r).clamp(1, occ.fill_blocks(block));
    LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `norm_loss_reduce` 用 2D launch。x = group (`BLOCK_DIM` 単位)、y = pos チャンク
/// (`group_len` を最大 64 分割し atomic 部分和を並列化)。1 thread は要素を 1 つずつ
/// 待って読むので、所要時間は group の数でなく 1 thread が読む要素数で決まる。
pub(crate) fn cfg_norm_loss_reduce(n_groups: usize, group_len: usize) -> LaunchConfig {
    let grid_x = (n_groups as u32).div_ceil(BLOCK_DIM);
    let chunks = group_len.div_ceil(32).clamp(1, 64) as u32;
    LaunchConfig {
        grid_dim: (grid_x, chunks, 1),
        block_dim: (BLOCK_DIM, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `buf` の全 byte を 0 にする (stream 上、async)。`DeviceBuffer::zeroed` の
/// 再 alloc を伴わず既存 buffer を in-place で reset するため (grad / `loss_acc` の
/// 毎 step reset で `cudaMalloc`/`cudaFree` の stream stall を回避)。
pub(crate) fn memset_zero<T: gpu_runtime::DeviceElement>(
    stream: &CudaStream,
    buf: &DeviceBuffer<T>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = buf.num_bytes();
    if bytes > 0 {
        // SAFETY: `buf.cu_deviceptr()` は本 `DeviceBuffer` が確保した `bytes` byte の
        // 有効 device ptr、`stream` は同 context (`buf` も `stream` も `GpuTrainer` が
        // 同 context から作る)。`cuMemsetD8Async` は overlap を要求しない。0 fill は
        // f32/f64 ともに数値 0.0 を表すバイトパターン (全 0) なので型に依らず正しい。
        gpu_runtime::memset_d8_async(buf, 0, stream)?;
    }
    Ok(())
}

/// `i32` buffer の全要素を `-1` (= 0xFFFFFFFF) に async fill。bucket sort padding 行
/// の bucket marker / perm sentinel を invalid に初期化する用途。`memset_d8(0xFF)` は
/// 二の補数で -1 を作るため i32 専用 (符号無し型に対しては UINT_MAX を意味する)。
pub(crate) fn memset_minus_one_i32(
    stream: &CudaStream,
    buf: &DeviceBuffer<i32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = buf.num_bytes();
    if bytes > 0 {
        // SAFETY: [`memset_zero`] と同じ前提 — `buf.cu_deviceptr()` は本
        // `DeviceBuffer` が確保した `bytes` byte の有効 device ptr、`stream` は
        // 同 context。0xFF fill が i32 の -1 になる根拠は関数 doc を参照。
        gpu_runtime::memset_d8_async(buf, 0xFF, stream)?;
    }
    Ok(())
}

/// bucket sort 用の padded sorted layout 容量を計算する。各 bucket は次 16-row 境界に
/// align するため最大 `(num_buckets + 1) * 15` 行の padding を要する。安全側で
/// `(num_buckets + 1) * 16` を上乗せして 16 倍数に切り上げる。`+ 1` は invalid bin
/// (bucket idx `< 0` / `>= num_buckets`) の slot 分。
pub(crate) fn padded_sort_batch(batch: usize, num_buckets: usize) -> usize {
    let raw = batch + (num_buckets + 1) * 16;
    raw.div_ceil(16) * 16
}

/// pre-allocated device buffer に host slice を async memcpy。`DeviceBuffer::from_host`
/// の毎-step cudaMalloc/Free を排除するため。Caller は `buf` と `src` の長さが一致
/// (バッチ毎 fixed shape) を保証。
pub(crate) fn copy_host_to_device_async_i32(
    stream: &CudaStream,
    buf: &DeviceBuffer<i32>,
    src: &[i32],
) -> Result<(), Box<dyn std::error::Error>> {
    assert!(
        src.len() <= buf.len(),
        "src.len()={} exceeds buf.len()={}",
        src.len(),
        buf.len()
    );
    let bytes = std::mem::size_of_val(src);
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: `buf.cu_deviceptr()` は確保済みの有効 device ptr で、直上の assert
    // により `bytes` は容量内。`stream` は同 context。copy は async のため `src`
    // の生存は caller が保証する: pinned 経路 (`InputUploadRing`) は h2d 完了
    // event で slot 再利用を gate し、`PinnedIndexBuffer` は書き込みと解放の前に自分の
    // 転送完了 event を待ち、pageable 経路 (`BatchData` の slice) は
    // 「pageable src は staging へ copy してから return する」という CUDA Driver
    // API の同期挙動 (API synchronization behavior) に依る。
    unsafe { gpu_runtime::memcpy_htod_async(buf, src, stream)? };
    Ok(())
}

pub(crate) fn copy_host_to_device_async_f32(
    stream: &CudaStream,
    buf: &DeviceBuffer<f32>,
    src: &[f32],
) -> Result<(), Box<dyn std::error::Error>> {
    assert!(
        src.len() <= buf.len(),
        "src.len()={} exceeds buf.len()={}",
        src.len(),
        buf.len()
    );
    let bytes = std::mem::size_of_val(src);
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: [`copy_host_to_device_async_i32`] と同じ前提 (assert 済み容量 +
    // 同 context + `src` 生存は caller 保証)。
    unsafe { gpu_runtime::memcpy_htod_async(buf, src, stream)? };
    Ok(())
}

// ===========================================================================
// cuBLAS FFI — `dense_mm_bwd_weight_tiled` (L1 shared weight bwd) を `cublasSgemm_v2`
// に置換。CUDA Toolkit 12.x の dynamic link で取得 (`build.rs` で
// `cargo:rustc-link-lib=dylib=cublas`)。
// ===========================================================================

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct cublasContext {
    _opaque: [u8; 0],
}
#[allow(non_camel_case_types)]
pub(crate) type cublasHandle_t = *mut cublasContext;
#[allow(non_camel_case_types)]
pub(crate) type cublasStatus_t = std::os::raw::c_int;
#[allow(non_camel_case_types)]
pub(crate) type cublasOperation_t = std::os::raw::c_int;

pub(crate) const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub(crate) const CUBLAS_OP_N: cublasOperation_t = 0;
pub(crate) const CUBLAS_OP_T: cublasOperation_t = 1;

// `cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)` を呼ぶと、以後の
// Sgemm は FP32 input → TF32 (8-bit exp + 10-bit mantissa) cast → TC mma →
// FP32 accum に lower される (Ampere+)。FP32 比 ~2x スループット、~10-bit
// mantissa の精度低下。
//
// `cublasMath_t` enum (`/usr/local/cuda-*/include/cublas_api.h`、CUDA 12.9 時点):
//   CUBLAS_DEFAULT_MATH                              = 0
//   CUBLAS_TENSOR_OP_MATH                            = 1  (deprecated alias、FP16 TC fallback)
//   CUBLAS_PEDANTIC_MATH                             = 2
//   CUBLAS_TF32_TENSOR_OP_MATH                       = 3
//   CUBLAS_FP32_EMULATED_BF16X9_MATH                 = 4  (Hopper+ BF16x9 emulation)
//   CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16 (bit mask)
#[allow(non_camel_case_types)]
pub(crate) type cublasMath_t = std::os::raw::c_uint;
pub(crate) const CUBLAS_DEFAULT_MATH: cublasMath_t = 0;
pub(crate) const CUBLAS_TF32_TENSOR_OP_MATH: cublasMath_t = 3;

#[link(name = "cublas", kind = "dylib")]
unsafe extern "C" {
    fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t;
    fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t;
    fn cublasSetStream_v2(
        handle: cublasHandle_t,
        stream_id: *mut std::os::raw::c_void,
    ) -> cublasStatus_t;
    fn cublasSetMathMode(handle: cublasHandle_t, mode: cublasMath_t) -> cublasStatus_t;
    fn cublasSgemm_v2(
        handle: cublasHandle_t,
        transa: cublasOperation_t,
        transb: cublasOperation_t,
        m: std::os::raw::c_int,
        n: std::os::raw::c_int,
        k: std::os::raw::c_int,
        alpha: *const f32,
        a: *const f32,
        lda: std::os::raw::c_int,
        b: *const f32,
        ldb: std::os::raw::c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: std::os::raw::c_int,
    ) -> cublasStatus_t;
    #[cfg(feature = "native")]
    fn cublasGemmEx(
        handle: cublasHandle_t,
        transa: cublasOperation_t,
        transb: cublasOperation_t,
        m: std::os::raw::c_int,
        n: std::os::raw::c_int,
        k: std::os::raw::c_int,
        alpha: *const std::ffi::c_void,
        a: *const std::ffi::c_void,
        a_type: std::os::raw::c_int,
        lda: std::os::raw::c_int,
        b: *const std::ffi::c_void,
        b_type: std::os::raw::c_int,
        ldb: std::os::raw::c_int,
        beta: *const std::ffi::c_void,
        c: *mut std::ffi::c_void,
        c_type: std::os::raw::c_int,
        ldc: std::os::raw::c_int,
        compute_type: std::os::raw::c_int,
        algo: std::os::raw::c_int,
    ) -> cublasStatus_t;
}

/// `cudaDataType` / `cublasComputeType_t` / `cublasGemmAlgo_t` values from the CUDA headers.
#[cfg(feature = "native")]
const CUDA_R_32F: std::os::raw::c_int = 0;
#[cfg(feature = "native")]
const CUDA_R_16F: std::os::raw::c_int = 2;
#[cfg(feature = "native")]
const CUBLAS_COMPUTE_32F: std::os::raw::c_int = 68;
#[cfg(feature = "native")]
const CUBLAS_GEMM_DEFAULT: std::os::raw::c_int = -1;

/// Row-major `C[m, n] += scale * X[k, m]^T Y[k, n]` (or `=`) with row strides in elements.
#[cfg(feature = "native")]
pub(crate) struct HalfGemm {
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) x: *const f16,
    pub(crate) x_stride: usize,
    pub(crate) y: *const f16,
    pub(crate) y_stride: usize,
    pub(crate) c: *mut f32,
    pub(crate) c_stride: usize,
    pub(crate) scale: f32,
    pub(crate) add: bool,
}

/// RAII wrapper for `cublasHandle_t`。Create 失敗 / Set stream 失敗 / Destroy 失敗を
/// `Result` で返す。CUDA stream に bind して以後の Sgemm を同 stream で in-order 実行。
pub(crate) struct CublasHandle {
    handle: cublasHandle_t,
}

// SAFETY: `cublasHandle_t` は CUDA driver が tracking する opaque handle。cuBLAS API は
// driver thread safety guarantees に従い handle を別 thread から呼び出してよい
// (`cublasSetStream_v2` が thread-affinity を切り替えるとき内部 lock を取る)。
unsafe impl Send for CublasHandle {}

impl CublasHandle {
    /// `enable_tf32 = true` で Ampere+ Tensor Core を TF32 mode で活用する
    /// (`cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH)`)。Sgemm の FP32
    /// input は内部で TF32 (8-bit exp + 10-bit mantissa) cast → TC mma → FP32
    /// accum に lower され、throughput と引き換えに仮数 ~3 桁の精度低下を受ける。
    /// `false` では `CUBLAS_DEFAULT_MATH` (純 FP32 path、TC 不使用) を使う。
    ///
    /// 本 handle は fwd (`sgemm_fwd_rowmajor`) / bwd (`sgemm_xt_y_rowmajor`)
    /// 双方で共有されるため、L1 shared forward と weight backward の両 Sgemm に同
    /// mode が効く。
    pub(crate) fn new(
        stream: &CudaStream,
        enable_tf32: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut handle: cublasHandle_t = std::ptr::null_mut();
        // SAFETY: cublasCreate_v2 は &mut handle に新規 handle を書き、CUBLAS_STATUS_SUCCESS
        // 以外を返したら handle は invalid (read 禁止)。失敗時は早期 return。
        let status = unsafe { cublasCreate_v2(&mut handle as *mut _) };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasCreate_v2 failed: status={status}").into());
        }
        // SAFETY: handle is valid (above), stream.cu_stream() returns the wrapped CUstream。
        let status = unsafe { cublasSetStream_v2(handle, stream.cu_stream().cast()) };
        if status != CUBLAS_STATUS_SUCCESS {
            // SAFETY: handle is valid (cleanup before erroring).
            unsafe {
                cublasDestroy_v2(handle);
            }
            return Err(format!("cublasSetStream_v2 failed: status={status}").into());
        }
        let mode = if enable_tf32 {
            CUBLAS_TF32_TENSOR_OP_MATH
        } else {
            CUBLAS_DEFAULT_MATH
        };
        // SAFETY: handle is valid.
        let status = unsafe { cublasSetMathMode(handle, mode) };
        if status != CUBLAS_STATUS_SUCCESS {
            // SAFETY: handle is valid (cleanup before erroring).
            unsafe {
                cublasDestroy_v2(handle);
            }
            let label = if enable_tf32 { "TF32" } else { "FP32" };
            return Err(format!("cublasSetMathMode({label}) failed: status={status}").into());
        }
        Ok(Self { handle })
    }

    /// row-major C[M, N] = A[M, K] @ B[K, N]、`alpha=1`, `beta=0` (overwrite)。
    /// fwd_l1_shared 用: combined_sorted[padded B, ft_out] @ l1_shared_weight[ft_out, l1_out] → l1_shared_out[padded B, l1_out]。
    ///
    /// col-major cuBLAS で row-major matmul を計算する転置 trick: 同 memory 表現
    /// を cublas は col-major と解釈するので、`A_rm[m, k]` は `A_cm[k, m]`、
    /// `B_rm[k, n]` は `B_cm[n, k]`、`C_rm[m, n]` は `C_cm[n, m]` と等価。
    ///   row-major C[m, n] = sum_k A[m, k] * B[k, n]
    ///   = col-major C[n, m] = sum_k B_cm[n, k] * A_cm[k, m]
    /// → cublas call: A_arg=B_dev, B_arg=A_dev, transA=N, transB=N, m=N, n=M, k=K,
    ///   lda=N, ldb=K, ldc=N。両 trans=N の単純形なので bwd 用 `sgemm_xt_y_rowmajor`
    ///   (X^T @ Y、transB=T) より素直。
    ///
    /// SAFETY:
    /// - 全 device pointer は `cudaMalloc` 由来、長さは仕様分 (a.len() >= m*k、
    ///   b.len() >= k*n、c.len() >= m*n)。
    /// - stream は `cublasSetStream_v2` で bind 済の同一 stream を再利用。
    /// - math mode は handle 作成時の `enable_tf32` 引数で固定 ([`CublasHandle::new`]):
    ///   `true` で `CUBLAS_TF32_TENSOR_OP_MATH` (Ampere+ TC 経由、仮数 10-bit)、
    ///   `false` で `CUBLAS_DEFAULT_MATH` (純 FP32 path)。本関数は mode 非依存で
    ///   呼び出し可能、numeric tolerance は CLI `--tf32` 指定有無で変動する。
    /// - `beta=0` overwrite なので `c_ptr` の事前内容は使われない (caller は
    ///   `c_ptr` への書き込みを同 stream 内 in-order で行うこと、別 stream からの
    ///   race 書き込みは未定義動作)。
    pub(crate) unsafe fn sgemm_fwd_rowmajor(
        &self,
        m: i32,
        n: i32,
        k: i32,
        a_ptr: *const f32, // row-major [m, k]
        b_ptr: *const f32, // row-major [k, n]
        c_ptr: *mut f32,   // row-major [m, n]
    ) -> Result<(), Box<dyn std::error::Error>> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let status = unsafe {
            cublasSgemm_v2(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n, // cublas m = N (cols of C in col-major)
                m, // cublas n = M (rows of C in col-major)
                k,
                &alpha,
                b_ptr, // cublas A = B (row-major [k, n] = col-major [n, k])
                n,
                a_ptr, // cublas B = A (row-major [m, k] = col-major [k, m])
                k,
                &beta,
                c_ptr,
                n,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSgemm_v2 (fwd) failed: status={status}").into());
        }
        Ok(())
    }

    /// FP16 inputs with FP32 accumulation and output.
    ///
    /// SAFETY: every pointer is device memory covering its rows at the given stride, and `c`
    /// does not overlap the inputs.
    #[cfg(feature = "native")]
    pub(crate) unsafe fn gemm_half_xt_y_rowmajor(
        &self,
        g: &HalfGemm,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let alpha = g.scale;
        let beta = f32::from(u8::from(g.add));
        // Row-major storage is the column-major transpose, so C^T = Y^T X is evaluated.
        let status = unsafe {
            cublasGemmEx(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                i32::try_from(g.n)?,
                i32::try_from(g.m)?,
                i32::try_from(g.k)?,
                (&raw const alpha).cast(),
                g.y.cast(),
                CUDA_R_16F,
                i32::try_from(g.y_stride)?,
                g.x.cast(),
                CUDA_R_16F,
                i32::try_from(g.x_stride)?,
                (&raw const beta).cast(),
                g.c.cast(),
                CUDA_R_32F,
                i32::try_from(g.c_stride)?,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasGemmEx failed: status={status}").into());
        }
        Ok(())
    }

    /// row-major C[M, N] = X^T @ Y、X[K, M] row-major、Y[K, N] row-major (X^T Y の reduce
    /// 軸は K)。col-major cuBLAS で計算するため転置 trick を使う:
    /// cublas は C_cm[N, M] = Y_cm[N, K] @ (X_cm[M, K])^T を計算、行列要素は同 memory。
    /// 詳細は call 元コメント参照。`alpha=1`, `beta=0` (overwrite)。
    ///
    /// SAFETY: 全 device pointer は cudaMalloc 由来 + 各 buffer 長 == 仕様分、stream は
    /// `cublasSetStream_v2` で bind 済の同一 stream を再利用。caller が形状不変条件
    /// (X.len() >= k*m、Y.len() >= k*n、C.len() >= m*n) を保証。
    pub(crate) unsafe fn sgemm_xt_y_rowmajor(
        &self,
        m: i32,
        n: i32,
        k: i32,
        x_ptr: *const f32, // row-major [k, m]
        y_ptr: *const f32, // row-major [k, n]
        c_ptr: *mut f32,   // row-major [m, n]
    ) -> Result<(), Box<dyn std::error::Error>> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // col-major cuBLAS で row-major C_rm = X_rm^T @ Y_rm を出すには:
        //   cublas C_cm[N, M] = Y_cm[N, K] @ (X_cm[M, K])^T と計算 (Y は trans=N、X は trans=T)
        //   Y_cm[n, k] = Y_rm[k, n] (同 memory)、X_cm[m, k] = X_rm[k, m] (同 memory)。
        //   結果 C_cm[n, m] = sum_k Y_rm[k, n] * X_rm[k, m] = C_rm[m, n] (同 memory)。
        // 引数: A=Y, B=X, transA=N, transB=T, m=N, n=M, k=K, lda=N, ldb=M, ldc=N。
        let status = unsafe {
            cublasSgemm_v2(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                n, // m for cublas = n (out_dim)
                m, // n for cublas = m (in_dim)
                k,
                &alpha,
                y_ptr,
                n,
                x_ptr,
                m,
                &beta,
                c_ptr,
                n,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSgemm_v2 failed: status={status}").into());
        }
        Ok(())
    }

    /// row-major C[M, N] = X @ Y^T、X[M, K] row-major、Y[N, K] row-major。bwd_input 用:
    /// dx[B, in_dim] = dy[B, out_dim] @ w[in_dim, out_dim]^T、reduce 軸は out_dim。
    /// col-major cuBLAS で計算する転置 trick:
    ///   C_rm[m, n] = sum_k X_rm[m, k] * Y_rm[n, k]
    ///   = C_cm[n, m] = sum_k Y_cm[k, n] * X_cm[k, m]   (X_rm[m, k] と X_cm[k, m] は同 memory)
    ///   → cublas A=Y (transA=T、shape [k, n] → 効果 [n, k])、B=X (transB=N、shape [k, m])
    ///     m_cublas=n、n_cublas=m、k_cublas=k、lda=k、ldb=k、ldc=n。
    /// `alpha=1`, `beta=0` (overwrite)。
    ///
    /// SAFETY: 全 device pointer は cudaMalloc 由来 + 各 buffer 長 >= 仕様分、stream は
    /// `cublasSetStream_v2` で bind 済の同一 stream を再利用。caller が形状不変条件
    /// (X.len() >= m*k、Y.len() >= n*k、C.len() >= m*n) を保証。
    pub(crate) unsafe fn sgemm_x_yt_rowmajor(
        &self,
        m: i32,
        n: i32,
        k: i32,
        x_ptr: *const f32, // row-major [m, k]
        y_ptr: *const f32, // row-major [n, k]
        c_ptr: *mut f32,   // row-major [m, n]
    ) -> Result<(), Box<dyn std::error::Error>> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let status = unsafe {
            cublasSgemm_v2(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                &alpha,
                y_ptr,
                k,
                x_ptr,
                k,
                &beta,
                c_ptr,
                n,
            )
        };
        if status != CUBLAS_STATUS_SUCCESS {
            return Err(format!("cublasSgemm_v2 (bwd_input) failed: status={status}").into());
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle is valid (created in new()).
            unsafe {
                cublasDestroy_v2(self.handle);
            }
        }
    }
}

fn timed_wait(event: &CudaEvent, waited: &mut Duration) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    event.synchronize()?;
    *waited += start.elapsed();
    Ok(())
}

/// `step()` 末尾の `loss_acc.to_host_vec` (内部で `stream.synchronize`) を排除し
/// host が次 batch の launch を即発行できるようにする ring。
///
/// 2-slot ring + 1-step lag: step N で device の `loss_acc` を pinned cell[N%2] に
/// async D2H + event record。返り値は step N-1 の loss (event[(N-1)%2] sync 後に
/// pinned cell[(N-1)%2] を読む)。最初の 1 step は前 step が無いので 0.0 を返す。
///
/// pinned host (`cuMemHostAlloc`) なので driver は staging copy 無しで直接 DMA、
/// 8 byte D2H + event record は host work と完全並行。
///
/// 末尾 step の loss は [`AsyncLossRing::flush_pending_loss`] で drain する。
/// [`crate::TrainerBackend::flush_pending_loss`] 経由で本 ring の `flush_pending_loss`
/// が superbatch 末で 1 回呼ばれ、未報告分が `sb_loss` に加算される。これにより
/// pipeline 化しても per-sb loss 集計は正確 (`sum(L_0..L_{N-1})`、warmup placeholder
/// 0 は sum に影響なし)。
pub(crate) struct AsyncLossRing {
    pinned: [*mut f64; 2],
    events: [CudaEvent; 2],
    step: usize,
    primed: bool,
    /// host が loss の event を待った時間の累計。
    waited: Duration,
}

// SAFETY: `pinned` は `cuMemHostAlloc` で確保した page-locked memory、CUDA driver の
// 内部 tracking 経由でアクセスされる。pointer 自体は host メモリで `Send` 安全。
unsafe impl Send for AsyncLossRing {}

impl AsyncLossRing {
    pub(crate) fn new(
        ctx: &std::sync::Arc<CudaContext>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut pinned = [std::ptr::null_mut::<f64>(); 2];
        for slot in pinned.iter_mut() {
            // SAFETY: allocation ownership transfers to this ring and Drop releases it after sync.
            let p = unsafe { gpu_runtime::alloc_pinned_host(std::mem::size_of::<f64>())? };
            unsafe {
                // 初期値 0 (warmup で読まれないが defensive)
                std::ptr::write(p as *mut f64, 0.0);
            }
            *slot = p as *mut f64;
        }
        let events = [ctx.new_event(None)?, ctx.new_event(None)?];
        Ok(Self {
            pinned,
            events,
            step: 0,
            primed: false,
            waited: Duration::ZERO,
        })
    }

    /// Chooses how the host waits for the loss of the previous step: asleep or polling.
    #[cfg(feature = "native")]
    pub(crate) fn set_blocking_waits(
        &mut self,
        ctx: &std::sync::Arc<CudaContext>,
        blocking: bool,
    ) -> gpu_runtime::Result<()> {
        if self.primed {
            // The new events are not recorded, so a loss still on its way has to arrive first.
            self.events[(self.step + 1) % 2].synchronize()?;
        }
        self.events = [
            host_wait_event(ctx, blocking)?,
            host_wait_event(ctx, blocking)?,
        ];
        Ok(())
    }

    #[cfg(all(test, feature = "native"))]
    pub(crate) fn waits_block(&self) -> bool {
        self.events.iter().all(CudaEvent::is_blocking)
    }

    /// `loss_acc` (device 1-cell f64) を async D2H で pinned[cur] へ copy、event 記録。
    /// 前 step (= step - 1) の event を sync して pinned[prev] を読み返り値とする。
    /// 最初の呼出 (warmup) は 0.0 を返す。
    pub(crate) fn read_and_queue_next(
        &mut self,
        stream: &CudaStream,
        loss_acc: &DeviceBuffer<f64>,
    ) -> Result<f64, Box<dyn std::error::Error>> {
        let cur = self.step % 2;
        // SAFETY: pinned[cur] is page-locked host memory (cuMemHostAlloc 8 bytes),
        // loss_acc has len == 1 (= 8 bytes), stream 上 in-order なので async D2H は
        // 直前の memset/atomic 完了後に実行される。
        unsafe {
            gpu_runtime::memcpy_dtoh_async(
                std::slice::from_raw_parts_mut(self.pinned[cur], 1),
                loss_acc,
                stream,
            )?;
        }
        self.events[cur].record(stream)?;

        let returned = if self.primed {
            let prev = (self.step + 1) % 2; // = (step - 1) % 2
            timed_wait(&self.events[prev], &mut self.waited)?;
            // SAFETY: event sync 完了 = D2H 完了、pinned[prev] に書き込まれた f64 を読む。
            unsafe { *self.pinned[prev] }
        } else {
            self.primed = true;
            0.0
        };

        self.step += 1;
        Ok(returned)
    }

    /// pipeline 末尾の drain: 最後に queue した step (= step - 1) の event を sync
    /// して pinned[(step - 1) % 2] の loss を返す。未呼出 (warmup 直後など primed
    /// = false) なら 0.0 を返す。
    ///
    /// `primed` を `false` に戻し `step` も 0 にリセットする。これにより次回 call
    /// は warmup として 0.0 を返し、その次の call から再び lag-1 の正常 pipeline が
    /// 始まる。caller (sb 末尾の trainer) は本 fn の返り値を sb_loss に加算する。
    pub(crate) fn flush_pending_loss(&mut self) -> Result<f64, Box<dyn std::error::Error>> {
        let returned = if self.primed {
            let last = (self.step + 1) % 2;
            timed_wait(&self.events[last], &mut self.waited)?;
            // SAFETY: event sync 完了 = D2H 完了、pinned[last] に書き込まれた f64 を読む。
            unsafe { *self.pinned[last] }
        } else {
            0.0
        };
        // 次回 sb は warmup から再開する (step も reset することで step % 2 計算が
        // 一貫し、pinned/event 再利用に矛盾無し)。
        self.primed = false;
        self.step = 0;
        Ok(returned)
    }
}

#[cfg(feature = "native")]
pub(crate) fn host_wait_event(
    ctx: &std::sync::Arc<CudaContext>,
    blocking: bool,
) -> gpu_runtime::Result<CudaEvent> {
    if blocking {
        ctx.new_blocking_event()
    } else {
        ctx.new_event(None)
    }
}

impl Drop for AsyncLossRing {
    fn drop(&mut self) {
        // pinned cell を free する前に未完了の async D2H を待つ。さもなければ in-flight な
        // memcpy_dtoh_async が解放後 host memory に書き戻して UB になる。primed = false の
        // 場合は record されていない event なので skip。失敗は無視 (Drop 中の error 報告は
        // 実用上困難、driver が in-flight copy を tracking する debug-build 動作と等価)。
        if self.primed {
            for event in self.events.iter() {
                let _ = event.synchronize();
            }
        }
        for slot in self.pinned.iter() {
            if !slot.is_null() {
                // SAFETY: cuMemHostAlloc で確保した pointer は cuMemFreeHost で解放する。
                // 上の event sync で in-flight D2H が完了済。
                unsafe {
                    let _ = gpu_runtime::free_pinned_host((*slot).cast());
                }
            }
        }
    }
}

#[cfg(feature = "native")]
pub(crate) fn pack_sparse_index_rows(
    indices: &[i32],
    nnz: &[i32],
    stride: usize,
    destination: &mut [std::mem::MaybeUninit<i32>],
) -> usize {
    assert_eq!(indices.len(), nnz.len() * stride);
    let (offsets, values) = destination.split_at_mut(nnz.len());
    let mut written = 0;
    for ((row, &count), offset) in indices.chunks_exact(stride).zip(nnz).zip(offsets) {
        let count = usize::try_from(count).expect("active index count must be nonnegative");
        offset.write(u32::try_from(written).expect("compact index offset exceeds u32") as i32);
        values[written..written + count].write_copy_of_slice(&row[..count]);
        written += count;
    }
    nnz.len() + written
}

/// step 先頭の入力 H2D (`stm/nstm idx` + `bucket/score/wdl` の 5 buffer) を専用
/// copy stream で発行し、直前 step の compute と overlap させる ring。
///
/// 入力は dataloader から pageable な `Vec` で来る。pageable のままだと
/// `cuMemcpyHtoDAsync` は driver の同期 staging copy になり copy engine の DMA を
/// 使えず、compute と並走しない。pinned host buffer を経由し compute stream とは
/// 別の copy stream で発行することで、H2D は直前 step の compute と並走する。
///
/// 2-slot pinned ring: step N は `pinned[N%2]` を使う。`pinned[N%2]` を最後に読んだ
/// H2D (= step N-2) の event を [`upload`](Self::upload) 冒頭で sync してから上書き
/// するので、in-flight な H2D が読んでいる pinned を host が書き換える race は起きない。
///
/// device 側の double-buffer (直前 step が読む buffer と次 step を H2D する buffer の
/// 物理分離) は caller (`step_impl`) が active / back buffer を `mem::swap` して担う。
/// 本 ring は H2D 先として「現在 active な」device buffer を受け取り、H2D 完了 event を
/// compute stream に待たせる。
pub(crate) struct InputUploadRing {
    pub(crate) copy_stream: std::sync::Arc<CudaStream>,
    // pinned host staging。stm/nstm は `batch * max_active`、nnz/bucket/score/wdl は `batch`。
    // コンパクト入力の stm/nstm は各行の offset 用に 1 要素ずつ余分に確保する。
    // bucket は LayerStack のみ持ち、Simple アーキは bucket-less 入力なので `None`。
    pinned_stm: [*mut i32; 2],
    pinned_nstm: [*mut i32; 2],
    pinned_nnz: [*mut i32; 2],
    pinned_bucket: Option<[*mut i32; 2]>,
    pinned_score: [*mut f32; 2],
    pinned_wdl: [*mut f32; 2],
    /// 各 slot の H2D 完了 event (copy stream に record)。compute stream が forward 前に待つ。
    h2d_done: [CudaEvent; 2],
    /// 各 slot を使った step の compute 完了 event (compute stream に record、
    /// [`mark_step_done`](Self::mark_step_done))。同じ物理 device buffer を次に使う
    /// step (= 2 step 後) の H2D 前に copy stream が待ち、in-flight な compute が
    /// 読んでいる buffer を H2D が上書きする race を防ぐ。
    step_done: [CudaEvent; 2],
    /// stm/nstm pinned の要素容量。
    cap_idx: usize,
    compact_stride: Option<usize>,
    /// nnz/bucket/score/wdl pinned の要素容量 (`batch`)。
    cap_scalar: usize,
    step: usize,
    /// host が前回の H2D の完了を待った時間の累計。
    waited: Duration,
    /// 前 step の compute が終わってから入力を発行した step の数。
    late_steps: u64,
    /// `true` なら、次の入力の転送では `late_steps` を数えない。GPU が空の状態から始まる step か、
    /// 転送より前に数え終えた step。
    pub(crate) drained: bool,
}

// SAFETY: 非 `Send` な field は raw pointer `pinned_*` のみ。これは `cuMemHostAlloc` で
// 確保した page-locked host memory への pointer で、`InputUploadRing` が単独 owner、
// 全 access は `&mut self` method (`upload` / `mark_step_done`) 経由で直列化される。
// raw pointer 経由の aliasing も内部からの concurrent access も無いので別 thread へ
// 移しても安全 (`AsyncLossRing` と同じ理由)。
unsafe impl Send for InputUploadRing {}

impl InputUploadRing {
    /// LayerStack 用: copy stream + 2-slot pinned buffer + event を確保する (bucket あり)。
    /// `batch` は最大 position 数、`max_active` は 1 perspective あたりの active feature 数
    /// (feature set 依存)。
    pub(crate) fn new(
        ctx: &std::sync::Arc<CudaContext>,
        batch: usize,
        max_active: usize,
        compact_indices: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_inner(ctx, batch, max_active, true, compact_indices)
    }

    /// Simple アーキ用: bucket buffer を確保しないバリアント。Simple は bucket-less 入力
    /// で kernel への bucket dispatch も無いため、bucket H2D 経路自体を持たない。
    pub(crate) fn new_simple(
        ctx: &std::sync::Arc<CudaContext>,
        batch: usize,
        max_active: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_inner(ctx, batch, max_active, false, false)
    }

    pub(crate) fn new_inner(
        ctx: &std::sync::Arc<CudaContext>,
        batch: usize,
        max_active: usize,
        has_bucket: bool,
        compact_indices: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let copy_stream = ctx.new_stream()?;
        let cap_idx = batch.max(1) * (max_active + usize::from(compact_indices));
        let cap_scalar = batch.max(1);
        let pinned_bucket = if has_bucket {
            Some(alloc_pinned_host::<i32>(cap_scalar)?)
        } else {
            None
        };
        Ok(Self {
            copy_stream,
            pinned_stm: alloc_pinned_host::<i32>(cap_idx)?,
            pinned_nstm: alloc_pinned_host::<i32>(cap_idx)?,
            pinned_nnz: alloc_pinned_host::<i32>(cap_scalar)?,
            pinned_bucket,
            pinned_score: alloc_pinned_host::<f32>(cap_scalar)?,
            pinned_wdl: alloc_pinned_host::<f32>(cap_scalar)?,
            h2d_done: [ctx.new_event(None)?, ctx.new_event(None)?],
            step_done: [ctx.new_event(None)?, ctx.new_event(None)?],
            cap_idx,
            compact_stride: compact_indices.then_some(max_active),
            cap_scalar,
            step: 0,
            waited: Duration::ZERO,
            late_steps: 0,
            drained: true,
        })
    }

    /// Chooses how the host waits for the input copies: asleep or polling.
    #[cfg(feature = "native")]
    pub(crate) fn set_blocking_waits(
        &mut self,
        ctx: &std::sync::Arc<CudaContext>,
        blocking: bool,
    ) -> gpu_runtime::Result<()> {
        // The new events are not recorded, so copies that read the pinned slots have to finish.
        self.copy_stream.synchronize()?;
        self.h2d_done = [
            host_wait_event(ctx, blocking)?,
            host_wait_event(ctx, blocking)?,
        ];
        Ok(())
    }

    #[cfg(feature = "native")]
    pub(crate) fn waits_block(&self) -> bool {
        self.h2d_done.iter().all(CudaEvent::is_blocking)
    }

    /// `batch` の入力 6 slice を pinned 経由で `dev_*` (caller が swap で active 化した
    /// device buffer) へ copy stream で async H2D し、`compute_stream` に H2D 完了を
    /// 待たせる。
    ///
    /// caller (`step_impl`) は呼出前に active / back device buffer を `mem::swap` 済で、
    /// `dev_*` は直前 step が読んでいない側の物理 buffer であること。これにより H2D は
    /// 直前 step の compute と物理 buffer 競合なしに並走する。
    ///
    /// `packed` があれば index はそこから送り、`h_stm` / `h_nstm` は読まない。同じ copy stream
    /// 用の page-locked buffer なら直接転送し、それ以外は ring の pinned を経由する。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload(
        &mut self,
        compute_stream: &CudaStream,
        dev_stm: &DeviceBuffer<i32>,
        h_stm: &[i32],
        dev_nstm: &DeviceBuffer<i32>,
        h_nstm: &[i32],
        dev_nnz: &DeviceBuffer<i32>,
        h_nnz: &[i32],
        dev_bucket: &DeviceBuffer<i32>,
        h_bucket: &[i32],
        dev_score: &DeviceBuffer<f32>,
        h_score: &[f32],
        dev_wdl: &DeviceBuffer<f32>,
        h_wdl: &[f32],
        packed: Option<&PackedIndices>,
        overlap_index_staging: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert!(
            h_stm.len() <= self.cap_idx && h_nstm.len() <= self.cap_idx,
            "input batch ({} idx) exceeds pinned capacity {}",
            h_stm.len().max(h_nstm.len()),
            self.cap_idx
        );
        assert!(
            h_bucket.len() <= self.cap_scalar
                && h_nnz.len() <= self.cap_scalar
                && h_score.len() <= self.cap_scalar
                && h_wdl.len() <= self.cap_scalar,
            "input batch (scalar) exceeds pinned capacity {}",
            self.cap_scalar
        );
        let slot = self.step % 2;
        if self.step >= 2 {
            // この物理 device buffer を最後に使った step (= step-2) の compute 完了を
            // copy stream に待たせてから H2D する。host は loss_ring 経由で複数 step
            // 先行しうるため、待たないと step-2 の backward がまだ読んでいる input
            // buffer を H2D が上書きする race になる。step 0/1 は当該 slot 未 record。
            self.copy_stream.wait(&self.step_done[slot])?;
            // 同 slot の pinned を最後に read した H2D (= step-2) の完了を host が待ち、
            // in-flight な H2D の読み元 pinned を下の copy_nonoverlapping が壊さないよう
            // にする。
            timed_wait(&self.h2d_done[slot], &mut self.waited)?;
        }
        let pinned_bucket = self
            .pinned_bucket
            .as_ref()
            .expect("InputUploadRing::upload (LayerStack) requires bucket-enabled ring");
        let cs: &CudaStream = &self.copy_stream;
        if let Some(packed) = packed {
            // The device expands `nnz.len()` rows and finds the indices right after their offsets.
            if self.compact_stride.is_none() || packed.rows() != h_nnz.len() {
                return Err(
                    "packed input indices need a full batch and packed device input".into(),
                );
            }
        }
        let direct = match packed {
            Some(packed) => self.upload_page_locked(packed, dev_stm, dev_nstm)?,
            None => false,
        };
        let [h_stm, h_nstm] = match packed {
            Some(_) if direct => [&[][..]; 2],
            Some(packed) => packed.used(),
            None => [h_stm, h_nstm],
        };
        let stage = |source: &[i32], pinned: *mut i32| {
            assert!(source.len() <= self.cap_idx);
            #[cfg(feature = "native")]
            if packed.is_none()
                && let Some(stride) = self.compact_stride
            {
                // SAFETY: this slot's DMA has finished. Only the packed prefix is initialized.
                let dest = unsafe { std::slice::from_raw_parts_mut(pinned.cast(), self.cap_idx) };
                return pack_sparse_index_rows(source, h_nnz, stride, dest);
            }
            // SAFETY: the slot's DMA has finished, and source fits in the pinned allocation.
            unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), pinned, source.len()) };
            source.len()
        };
        let stm = self.pinned_stm[slot];
        let nstm = self.pinned_nstm[slot];
        let stm_len = stage(h_stm, stm);
        let upload_stm = || {
            // SAFETY: this prefix was initialized above and stays pinned until h2d_done.
            copy_host_to_device_async_i32(cs, dev_stm, unsafe {
                std::slice::from_raw_parts(stm, stm_len)
            })
        };
        let overlap = overlap_index_staging || self.compact_stride.is_some();
        if overlap {
            upload_stm()?;
        }
        let nstm_len = stage(h_nstm, nstm);
        // SAFETY: each source fits and the scalar allocations are disjoint from the index DMA.
        unsafe {
            std::ptr::copy_nonoverlapping(h_nnz.as_ptr(), self.pinned_nnz[slot], h_nnz.len());
            std::ptr::copy_nonoverlapping(h_bucket.as_ptr(), pinned_bucket[slot], h_bucket.len());
            std::ptr::copy_nonoverlapping(h_score.as_ptr(), self.pinned_score[slot], h_score.len());
            std::ptr::copy_nonoverlapping(h_wdl.as_ptr(), self.pinned_wdl[slot], h_wdl.len());
        }
        if !overlap {
            upload_stm()?;
        }
        // SAFETY: the initialized source ranges stay pinned until h2d_done.
        unsafe {
            copy_host_to_device_async_i32(
                cs,
                dev_nstm,
                std::slice::from_raw_parts(nstm, nstm_len),
            )?;
            copy_host_to_device_async_i32(
                cs,
                dev_nnz,
                std::slice::from_raw_parts(self.pinned_nnz[slot], h_nnz.len()),
            )?;
            copy_host_to_device_async_i32(
                cs,
                dev_bucket,
                std::slice::from_raw_parts(pinned_bucket[slot], h_bucket.len()),
            )?;
            copy_host_to_device_async_f32(
                cs,
                dev_score,
                std::slice::from_raw_parts(self.pinned_score[slot], h_score.len()),
            )?;
            copy_host_to_device_async_f32(
                cs,
                dev_wdl,
                std::slice::from_raw_parts(self.pinned_wdl[slot], h_wdl.len()),
            )?;
        }
        self.h2d_done[slot].record(cs)?;
        self.count_late_step()?;
        // compute stream は H2D 完了後に forward が input を読むよう待つ。
        compute_stream.wait(&self.h2d_done[slot])?;
        Ok(())
    }

    /// Queues the index copies straight from `packed` when its buffers are page-locked and tied to
    /// this copy stream. Returns whether it did.
    #[cfg(feature = "native")]
    fn upload_page_locked(
        &self,
        packed: &PackedIndices,
        dev_stm: &DeviceBuffer<i32>,
        dev_nstm: &DeviceBuffer<i32>,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let [Some(stm), Some(nstm)] = packed.buffers().map(|buffer| {
            (buffer as &dyn std::any::Any)
                .downcast_ref::<crate::pinned_indices::PinnedIndexBuffer>()
                .filter(|buffer| buffer.uses(&self.copy_stream))
        }) else {
            return Ok(false);
        };
        let len = packed.used()[0].len();
        stm.upload(dev_stm, len)?;
        nstm.upload(dev_nstm, len)?;
        Ok(true)
    }

    #[cfg(not(feature = "native"))]
    fn upload_page_locked(
        &self,
        _packed: &PackedIndices,
        _dev_stm: &DeviceBuffer<i32>,
        _dev_nstm: &DeviceBuffer<i32>,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        Ok(false)
    }

    /// Simple アーキ用 upload: bucket buffer を持たない 5 buffer 版
    /// (stm/nstm/nnz/score/wdl)。
    /// 動作セマンティクスは [`upload`](Self::upload) と同じ — caller が active/back を
    /// `mem::swap` 済の `dev_*` に対し pinned 経由 copy stream で先行 H2D し、compute
    /// stream に H2D 完了を待たせる。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_simple(
        &mut self,
        compute_stream: &CudaStream,
        dev_stm: &DeviceBuffer<i32>,
        h_stm: &[i32],
        dev_nstm: &DeviceBuffer<i32>,
        h_nstm: &[i32],
        dev_nnz: &DeviceBuffer<i32>,
        h_nnz: &[i32],
        dev_score: &DeviceBuffer<f32>,
        h_score: &[f32],
        dev_wdl: &DeviceBuffer<f32>,
        h_wdl: &[f32],
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert!(
            self.pinned_bucket.is_none(),
            "InputUploadRing::upload_simple called on bucket-enabled ring (LayerStack); \
             use InputUploadRing::new_simple to construct the ring"
        );
        assert!(
            h_stm.len() <= self.cap_idx && h_nstm.len() <= self.cap_idx,
            "input batch ({} idx) exceeds pinned capacity {}",
            h_stm.len().max(h_nstm.len()),
            self.cap_idx
        );
        assert!(
            h_nnz.len() <= self.cap_scalar
                && h_score.len() <= self.cap_scalar
                && h_wdl.len() <= self.cap_scalar,
            "input batch (scalar) exceeds pinned capacity {}",
            self.cap_scalar
        );
        let slot = self.step % 2;
        if self.step >= 2 {
            self.copy_stream.wait(&self.step_done[slot])?;
            timed_wait(&self.h2d_done[slot], &mut self.waited)?;
        }
        // SAFETY: pinned[slot] は cap 要素確保済 host memory、上 assert で `src.len() <= cap` を
        // 保証。step >= 2 の slot は h2d_done sync で前回 H2D 完了済。
        unsafe {
            std::ptr::copy_nonoverlapping(h_stm.as_ptr(), self.pinned_stm[slot], h_stm.len());
            std::ptr::copy_nonoverlapping(h_nstm.as_ptr(), self.pinned_nstm[slot], h_nstm.len());
            std::ptr::copy_nonoverlapping(h_nnz.as_ptr(), self.pinned_nnz[slot], h_nnz.len());
            std::ptr::copy_nonoverlapping(h_score.as_ptr(), self.pinned_score[slot], h_score.len());
            std::ptr::copy_nonoverlapping(h_wdl.as_ptr(), self.pinned_wdl[slot], h_wdl.len());
        }
        let cs: &CudaStream = &self.copy_stream;
        // SAFETY: pinned[slot] は直上で先頭 `h_*.len()` 要素を初期化済、`from_raw_parts`
        // で `src.len() <= dev.len()` を満たすよう slice 化 (helper が assert)。
        unsafe {
            copy_host_to_device_async_i32(
                cs,
                dev_stm,
                std::slice::from_raw_parts(self.pinned_stm[slot], h_stm.len()),
            )?;
            copy_host_to_device_async_i32(
                cs,
                dev_nstm,
                std::slice::from_raw_parts(self.pinned_nstm[slot], h_nstm.len()),
            )?;
            copy_host_to_device_async_i32(
                cs,
                dev_nnz,
                std::slice::from_raw_parts(self.pinned_nnz[slot], h_nnz.len()),
            )?;
            copy_host_to_device_async_f32(
                cs,
                dev_score,
                std::slice::from_raw_parts(self.pinned_score[slot], h_score.len()),
            )?;
            copy_host_to_device_async_f32(
                cs,
                dev_wdl,
                std::slice::from_raw_parts(self.pinned_wdl[slot], h_wdl.len()),
            )?;
        }
        self.h2d_done[slot].record(cs)?;
        self.count_late_step()?;
        compute_stream.wait(&self.h2d_done[slot])?;
        Ok(())
    }

    pub(crate) fn timing(&self) -> (Duration, u64) {
        (self.waited, self.late_steps)
    }

    /// 検証の batch の分を計時から除く。検証は GPU の完了まで待つので、次の step は GPU が
    /// 空の状態から始まる。
    pub(crate) fn resume_timing(&mut self, (waited, late_steps): (Duration, u64)) {
        self.waited = waited;
        self.late_steps = late_steps;
        self.drained = true;
    }

    /// 入力の転送より先に compute を発行する step が、その直前に呼ぶ。転送のときに数え直すと、
    /// 先に発行した compute が動いている間に前 step が終わった場合も遅れに数えてしまう。
    #[cfg(feature = "native")]
    pub(crate) fn count_late_step_before_upload(
        &mut self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.count_late_step()?;
        self.drained = true;
        Ok(())
    }

    /// 本 step の最初の compute を発行する直前に呼ぶ。
    fn count_late_step(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if !std::mem::take(&mut self.drained) && self.step_done[(self.step + 1) % 2].query()? {
            self.late_steps += 1;
        }
        Ok(())
    }

    /// step の compute が input buffer を読み終えた (= step 全体が完了した) ことを
    /// `compute_stream` 上の event に記録し、step counter を進める。`step_impl` 末尾で
    /// 呼ぶ。同じ物理 device buffer を使う次 step ([`upload`](Self::upload) の step+2)
    /// が H2D 前にこの event を待ち、buffer reuse race を防ぐ。
    pub(crate) fn mark_step_done(
        &mut self,
        compute_stream: &CudaStream,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let slot = self.step % 2;
        self.step_done[slot].record(compute_stream)?;
        self.step += 1;
        Ok(())
    }
}

/// 前回の呼び出し以降の計時を取り出す。
pub(crate) fn take_step_timing(
    loss: &mut AsyncLossRing,
    input: &mut InputUploadRing,
) -> nnue_train::trainer::StepTiming {
    nnue_train::trainer::StepTiming {
        gpu_wait: std::mem::take(&mut loss.waited) + std::mem::take(&mut input.waited),
        late_steps: std::mem::take(&mut input.late_steps),
    }
}

impl Drop for InputUploadRing {
    fn drop(&mut self) {
        // pinned を free する前に in-flight な H2D を完了させる。copy stream を sync
        // すれば全 H2D が完了する。失敗は無視 (Drop 中の error 報告は実用上困難)。
        let _ = self.copy_stream.synchronize();
        let bucket_slots: &[*mut i32] = match self.pinned_bucket.as_ref() {
            Some(slots) => slots.as_slice(),
            None => &[],
        };
        for slot in self
            .pinned_stm
            .iter()
            .chain(self.pinned_nstm.iter())
            .chain(self.pinned_nnz.iter())
            .chain(bucket_slots.iter())
        {
            if !slot.is_null() {
                // SAFETY: cuMemHostAlloc で確保した pointer を cuMemFreeHost で解放。
                // 上の copy stream sync で in-flight H2D は完了済。
                unsafe {
                    let _ = gpu_runtime::free_pinned_host((*slot).cast());
                }
            }
        }
        for slot in self.pinned_score.iter().chain(self.pinned_wdl.iter()) {
            if !slot.is_null() {
                // SAFETY: 同上。
                unsafe {
                    let _ = gpu_runtime::free_pinned_host((*slot).cast());
                }
            }
        }
    }
}

/// `cuMemHostAlloc` で page-locked host memory を `n` 要素分 2 slot 確保する。
pub(crate) fn alloc_pinned_host<T>(n: usize) -> Result<[*mut T; 2], Box<dyn std::error::Error>> {
    let mut out = [std::ptr::null_mut::<T>(); 2];
    for slot in out.iter_mut() {
        // SAFETY: allocation ownership transfers to the returned slot array.
        let p = unsafe { gpu_runtime::alloc_pinned_host(n * std::mem::size_of::<T>())? };
        *slot = p as *mut T;
    }
    Ok(out)
}

#[cfg(all(test, feature = "native"))]
#[test]
fn partial_threat_compact_indices_preserve_active_rows() {
    let indices = [7, 7, -1, 99, 8, 9, 10, 11, -1, 5, 6, 12];
    let nnz = [2, 0, 4];
    let mut packed = [std::mem::MaybeUninit::new(i32::MIN); 15];
    let written = pack_sparse_index_rows(&indices, &nnz, 4, &mut packed);
    let packed = packed.map(|value| {
        // SAFETY: all elements were initialized before packing.
        unsafe { value.assume_init() }
    });
    assert_eq!(written, 9);
    assert_eq!(&packed[..written], &[0, 2, 2, 7, 7, -1, 5, 6, 12]);
    assert_eq!(&packed[written..], &[i32::MIN; 6]);
}
