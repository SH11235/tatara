use std::path::Path;

#[cfg(feature = "gpu")]
use gpu_runtime::{CudaStream, DeviceBuffer};
use nnue_format::ArchKind;
use nnue_train::dataloader::BucketMode;
use nnue_train::optimizer::OptimizerKind;
#[cfg(test)]
pub(crate) use nnue_train::raw_checkpoint::RAW_CKPT_MAGIC;
#[cfg(any(feature = "gpu", test))]
use nnue_train::raw_checkpoint::read_raw_ckpt_group_len;
#[cfg(test)]
pub(crate) use nnue_train::raw_checkpoint::write_f32_slice;
#[cfg(all(feature = "gpu", not(test)))]
use nnue_train::raw_checkpoint::write_f32_slice;
#[cfg(any(feature = "gpu", test))]
pub(crate) use nnue_train::raw_checkpoint::write_raw_ckpt_header;
use nnue_train::raw_checkpoint::{
    F32_IO_CHUNK_BYTES, PARTIAL_THREAT_CKPT_VERSION, PARTIAL_THREAT_RADAM_CKPT_VERSION,
    PARTIAL_THREAT_SGD_CKPT_VERSION, RawCkptReadMode, RawCkptReader, SGD_CHECKPOINT_VERSION,
    read_raw_ckpt_exact,
};
#[cfg(feature = "gpu")]
use nnue_train::raw_checkpoint::{MAX_RUN_ID_BYTES, TENSORS_PER_GROUP, write_raw_ckpt_group};
pub(crate) use nnue_train::raw_checkpoint::{RawCkptArch, RawCkptMeta};
use shogi_features::FeatureSet;

#[cfg(feature = "gpu")]
use crate::arch::{FT_OPT_M_SCALE, FT_OPT_V_SCALE};
#[cfg(feature = "gpu")]
use crate::trainer_common::MomentBuf;

// ===========================================================================
// raw checkpoint format (`--resume` 用)
//
// layout (全 little-endian):
//
//   magic        b"RNRC"             (4 bytes)
//   version      u32 (1..=20)              (4 bytes)
//   v16 envelope u32 layout (11..=15) + u64 LR total steps; remainder uses layout
//   v17 envelope u32 layout + u64 LR total steps (0 = absent) + u8 Adam bias correction
//   v18 envelope v17 fields + u64 QAT warmup steps
//   v19 envelope v17 fields + u16 FT scale + u8 warmup flag + optional u64 QAT warmup steps
//   v20 envelope v19 fields + f32 king virtual learning-rate multiplier
//   fs_name_len  u32                 (4 bytes、feature set canonical 名の長さ)
//   fs_name      UTF-8 [fs_name_len]  (feature set canonical 名、例 "halfka-hm-merged")
//   ft_in        u64                 (学習側 FT 入力次元、feature set 依存)
//   ft_out       u64                 (FT 出力次元、`--ft-out`)
//   max_active   u64                 (学習側の 1 perspective あたり active feature 数)
//   ft_factorize u8                  (v6+、FT factorizer 有効 flag)
//   feature_hash u32                 (v7+、feature mapping identity)
//   threat_width u64               (v13+, packed Threat row width)
//   run_id_len   u32                 (4 bytes、producer run id の長さ、0 可)
//   run_id       UTF-8 [run_id_len]   (この checkpoint を書いた run の experiment.json `id`)
//   arch_len     u32                 (4 bytes、arch kind canonical 名の長さ)
//   arch_kind    UTF-8 [arch_len]     (arch kind canonical 名、例 "layerstack")
//   bucket_mode_len u32              (v8+、bucket mode 名の長さ、bucket 無しは 0)
//   bucket_mode  UTF-8 [bucket_mode_len] (例 "progresskpabs" / "progresskpabsq16" / "kingrank9"。
//                reader は非推奨 alias "progress8kpabs" も progresskpabs として受理)
//   topo_count   u64                 (topology 次元の個数)
//   topology     u64 [topo_count]     (arch 固有の層次元列)
//   superbatch   u64  (この checkpoint が表す完了 superbatch、resume はこの +1 から)
//   step_count   u64  (optimizer step counter)
//   lr_horizon   u64  (v5+、LR schedule の終端 superbatch。0 = horizon 無し)
//   fv_scale     i32  (v9+、Simple の実効 evaluation scale。0 = 未記録)
//   qat_flags    u32  (v10+, 0 = off, 1 = dense)
//   net_id_len   u32  (v11+、producer net id の長さ、0 = 未記録)
//   net_id       UTF-8 [net_id_len] (この checkpoint を書いた run の net id)
//   recipe_fp    u64  (v11+、producer のレシピの指紋。0 = 未記録)
//   num_groups   u64
//   then for each of num_groups groups (group 順と各 group の名前 / 要素数は arch
//   固有 — 各 trainer の `raw_ckpt_group_sources` を参照):
//     len u64
//     w[f32 × len]
//     m[f32 × len]
//     v[f32 × len]
//     slow[f32 × len]
//
// header 部の write / read は write_raw_ckpt_header / read_raw_ckpt_header、
// group 本体込みの file 全体は save_raw_checkpoint_file / load_raw_checkpoint_file。
// version 互換規則は RAW_CKPT_VERSION の doc を参照。
// ===========================================================================

/// resume 元 checkpoint を書き出した run の識別情報 (header に記録が無い項目は `None`)。
/// `lineage.parent_id` と、resume した run が続きか派生かの判定に使う。
#[cfg(feature = "gpu")]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ResumeProducer {
    pub(crate) run_id: Option<String>,
    pub(crate) net_id: Option<String>,
    pub(crate) recipe_fingerprint: Option<u64>,
}

impl RawCkptHeader {
    #[cfg(any(feature = "gpu", test))]
    pub(crate) fn validate_adam_bias_correction(&self, requested: bool) -> std::io::Result<()> {
        if self.adam_bias_correction != requested {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "--adam-bias-correction mismatch: checkpoint={}, requested={requested}",
                    self.adam_bias_correction
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn prepare_optimizer_state(
        &mut self,
        path: &Path,
        groups: &mut [RawCkptGroup],
        optimizer: OptimizerKind,
        transfer_radam_momentum: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if transfer_radam_momentum {
            if self.sgd || optimizer != OptimizerKind::Sgd {
                return Err(invalid_data(
                    "--transfer-radam-momentum requires a RAdam checkpoint and --optimizer sgd"
                        .to_string(),
                ));
            }
            if self.version != PARTIAL_THREAT_RADAM_CKPT_VERSION {
                self.check_radam_producer(path)?;
            }
            // RAdam's m is a normalized gradient EMA, which SGD reads as (1 - beta1)
            // times its momentum buffer, so m carries over even if the two runs use
            // different beta1 values.
            for (_, _, variance, slow) in groups {
                variance.fill(0.0);
                slow.fill(0.0);
            }
            self.step_count = 0;
            self.lr_horizon = None;
            self.lr_total_steps = None;
        } else if self.version == PARTIAL_THREAT_RADAM_CKPT_VERSION
            && optimizer != OptimizerKind::RAdam
        {
            return Err(invalid_data(
                "Version 15 compact checkpoints require --optimizer radam for resume; to start SGD, use --optimizer sgd with --transfer-radam-momentum"
                    .to_string(),
            ));
        } else if self.sgd != (optimizer == OptimizerKind::Sgd) {
            return Err(invalid_data(
                "SGD checkpoints require --optimizer sgd; to start SGD from a RAdam checkpoint, use --transfer-radam-momentum"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn check_radam_producer(&self, checkpoint: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let missing_metadata = |path: Option<&Path>| {
            if self.version != PARTIAL_THREAT_CKPT_VERSION {
                return Ok(());
            }
            let error = std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "--transfer-radam-momentum requires producer metadata identifying RAdam for a version 13 compact checkpoint",
            );
            Err(match path {
                Some(path) => nnue_train::artifact::path_error(path, error).into(),
                None => error.into(),
            })
        };
        let Some(run_id) = self.producer_run_id.as_deref() else {
            return missing_metadata(None);
        };
        let run_path = Path::new(run_id);
        if !run_path
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
        {
            return Err(invalid_data(
                "invalid checkpoint producer run id".to_string(),
            ));
        }
        let checkpoint = checkpoint
            .canonicalize()
            .map_err(|error| nnue_train::artifact::path_error(checkpoint, error))?;
        let Some(directory) = checkpoint.ancestors().nth(run_path.components().count()) else {
            return missing_metadata(None);
        };
        let metadata = directory.join("experiments").join(format!("{run_id}.json"));
        let file = match nnue_train::artifact::open(&metadata) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return missing_metadata(Some(&metadata));
            }
            Err(error) => return Err(error.into()),
        };
        let experiment: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|error| nnue_train::artifact::path_error(&metadata, error.into()))?;
        if experiment["id"].as_str() != Some(run_id)
            || experiment["params"]["optimizer"].as_str() != Some("radam")
        {
            return Err(invalid_data(format!(
                "RAdam source checkpoint optimizer could not be verified from {}",
                metadata.display()
            )));
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn producer(&self) -> ResumeProducer {
        ResumeProducer {
            run_id: self.producer_run_id.clone(),
            net_id: self.producer_net_id.clone(),
            recipe_fingerprint: self.producer_recipe_fingerprint,
        }
    }
}

/// raw checkpoint 1 group 分の host buffer (`w`, `m`, `v`, `slow` の f32 Vec、`grad` は含めない)。
pub(crate) type RawCkptGroup = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// LayerStack の `load_raw_checkpoint` の戻り値: `(完了 superbatch, producer の識別情報,
/// LR-schedule horizon)`。caller は superbatch+1 から resume し、horizon を
/// `build_lr_scheduler` に渡す。
#[cfg(feature = "gpu")]
pub(crate) type RawCkptResumeState = (usize, ResumeProducer, Option<usize>);

/// Simple raw checkpoint の resume metadata。末尾は保存済み `fv_scale`。
#[cfg(feature = "gpu")]
pub(crate) type SimpleRawCkptResumeState = (usize, ResumeProducer, Option<usize>, Option<i32>);

/// raw checkpoint 1 group 分の device-side 参照。weight name + 要素数 +
/// `(w, m, v, slow)` device buffer の借用。trainer が format の group 順に並べた
/// 列を [`save_raw_checkpoint_file`] / [`load_raw_checkpoint_file`] へ渡す。
#[cfg(feature = "gpu")]
pub(crate) struct RawCkptGroupSource<'a> {
    pub(crate) name: &'static str,
    pub(crate) len: usize,
    pub(crate) bufs: RawCkptGroupBufs<'a>,
}

/// [`RawCkptGroupSource`] の buffer 借用部。`Uniform` は w/m/v/slow 全部
/// `DeviceBuffer<f32>` の group、`FtMoment` は `m` / `v` が [`MomentBuf`]
/// (`--fp16-opt-state` で `f16` 格納) の ft_w group。
#[cfg(feature = "gpu")]
pub(crate) enum RawCkptGroupBufs<'a> {
    Uniform {
        w: &'a DeviceBuffer<f32>,
        m: &'a DeviceBuffer<f32>,
        v: &'a DeviceBuffer<f32>,
        slow: &'a DeviceBuffer<f32>,
    },
    FtMoment {
        w: &'a DeviceBuffer<f32>,
        m: &'a MomentBuf,
        v: &'a MomentBuf,
        slow: &'a DeviceBuffer<f32>,
    },
}

#[cfg(feature = "gpu")]
impl RawCkptGroupSource<'_> {
    /// device → host download。`FtMoment` の `m` / `v` は格納精度 (`f32`/`f16`) に
    /// 依らず**真値 `f32`** に戻す — checkpoint format は mode 非依存で、resume 時に
    /// 当該 run の精度へ再 quantize される。
    pub(crate) fn to_host(
        &self,
        stream: &CudaStream,
    ) -> Result<RawCkptGroup, Box<dyn std::error::Error>> {
        Ok(match self.bufs {
            RawCkptGroupBufs::Uniform { w, m, v, slow } => (
                w.to_host_vec(stream)?,
                m.to_host_vec(stream)?,
                v.to_host_vec(stream)?,
                slow.to_host_vec(stream)?,
            ),
            RawCkptGroupBufs::FtMoment { w, m, v, slow } => (
                w.to_host_vec(stream)?,
                m.to_host_f32(stream, FT_OPT_M_SCALE)?,
                v.to_host_f32(stream, FT_OPT_V_SCALE)?,
                slow.to_host_vec(stream)?,
            ),
        })
    }
}

/// One downloaded tensor in the precision it has on the device.
#[cfg(feature = "gpu")]
pub(crate) enum HostTensor {
    F32(Vec<f32>),
    ScaledF16 {
        values: Vec<f16>,
        inverse_scale: f32,
    },
}

#[cfg(feature = "gpu")]
impl HostTensor {
    fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::ScaledF16 { values, .. } => values.len(),
        }
    }

    /// Writes the true values as FP32, whatever the stored precision.
    fn write<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        match self {
            Self::F32(values) => write_f32_slice(w, values),
            Self::ScaledF16 {
                values,
                inverse_scale,
            } => {
                let mut expanded = Vec::with_capacity(values.len().min(F32_IO_CHUNK_BYTES / 4));
                for chunk in values.chunks(F32_IO_CHUNK_BYTES / 4) {
                    expanded.clear();
                    expanded.extend(chunk.iter().map(|&x| (x as f32) * inverse_scale));
                    write_f32_slice(w, &expanded)?;
                }
                Ok(())
            }
        }
    }
}

/// Host copy of a whole raw checkpoint. FP16 moments stay in FP16 until they are written, so the
/// copy needs less memory than the file has bytes.
#[cfg(feature = "gpu")]
pub(crate) struct RawCkptSnapshot {
    header: Vec<u8>,
    /// Master weights, first moment, second moment and slow weights of each group.
    groups: Vec<[HostTensor; TENSORS_PER_GROUP]>,
}

#[cfg(feature = "gpu")]
impl RawCkptSnapshot {
    pub(crate) fn new(
        stream: &CudaStream,
        arch: &RawCkptArch,
        meta: &RawCkptMeta,
        sources: &[RawCkptGroupSource<'_>],
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut header = Vec::new();
        write_header(&mut header, arch, meta, sources.len())?;
        let groups = sources
            .iter()
            .map(|source| {
                let host = |buffer: &DeviceBuffer<f32>| buffer.to_host_vec(stream);
                let tensors = match source.bufs {
                    RawCkptGroupBufs::Uniform { w, m, v, slow } => [
                        HostTensor::F32(host(w)?),
                        HostTensor::F32(host(m)?),
                        HostTensor::F32(host(v)?),
                        HostTensor::F32(host(slow)?),
                    ],
                    RawCkptGroupBufs::FtMoment { w, m, v, slow } => [
                        HostTensor::F32(host(w)?),
                        m.to_host_tensor(stream, FT_OPT_M_SCALE)?,
                        v.to_host_tensor(stream, FT_OPT_V_SCALE)?,
                        HostTensor::F32(host(slow)?),
                    ],
                };
                check_group_lengths(source, tensors.each_ref().map(HostTensor::len))?;
                Ok(tensors)
            })
            .collect::<Result<_, Box<dyn std::error::Error>>>()?;
        Ok(Self { header, groups })
    }

    /// Master weights of the first group, which is the FT weight table in every architecture.
    pub(crate) fn ft_weights(&self) -> &[f32] {
        match &self.groups[0][0] {
            HostTensor::F32(values) => values,
            HostTensor::ScaledF16 { .. } => unreachable!("master weights are FP32"),
        }
    }

    /// Writes the same file as [`save_raw_checkpoint_file`].
    pub(crate) fn write(&self, path: &Path) -> std::io::Result<()> {
        nnue_train::artifact::write_atomic(path, |w| {
            let mut write = || {
                std::io::Write::write_all(w, &self.header)?;
                for group in &self.groups {
                    std::io::Write::write_all(w, &(group[0].len() as u64).to_le_bytes())?;
                    for tensor in group {
                        tensor.write(w)?;
                    }
                }
                Ok(())
            };
            write().map_err(|error| nnue_train::artifact::path_error(path, error))
        })
    }
}

/// LayerStack アーキの topology header (v4+、PSQT 無し): FT 出力次元・L1 出力次元・
/// L2 出力次元・bucket 数。`load_raw_checkpoint` がこの並びを checkpoint と照合する。
/// FT 出力次元は `--ft-out`、L1 出力次元は `--l1`、L2 出力次元は `--l2`、bucket
/// 数は `--num-buckets` で可変 (resume 時に topology dim 列がそのまま照合され、
/// 不一致は load 時に reject される)。
pub(crate) const fn layerstack_topology(
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
) -> [u64; 4] {
    [
        ft_out as u64,
        l1_out as u64,
        l2_out as u64,
        num_buckets as u64,
    ]
}

/// PSQT 有効時の LayerStack topology header: 末尾に PSQT bucket 数 (= `num_buckets`)
/// を追加し、PSQT 無し ckpt (`[..., num_buckets]`, 4 dims) と PSQT 有り ckpt
/// (`[..., num_buckets, num_buckets]`, 5 dims) を `topo_count` で弁別可能にする。
/// `--resume` で PSQT 有無を跨ぐ load は dim 数不一致で reject される。PSQT bucket
/// は LayerStack bucket と必ず一致するため同 `num_buckets` を 2 回書く。
#[cfg(feature = "gpu")]
pub(crate) const fn layerstack_topology_with_psqt(
    ft_out: usize,
    l1_out: usize,
    l2_out: usize,
    num_buckets: usize,
) -> [u64; 5] {
    [
        ft_out as u64,
        l1_out as u64,
        l2_out as u64,
        num_buckets as u64,
        num_buckets as u64,
    ]
}

/// `read_raw_ckpt_header` が返す raw checkpoint header の解析結果。
#[derive(Debug)]
pub(crate) struct RawCkptHeader {
    version: u32,
    pub(crate) sgd: bool,
    pub(crate) qat_dense: bool,
    /// この checkpoint が表す完了 superbatch 番号。
    pub(crate) superbatch: usize,
    /// optimizer step counter (ranger では lookahead lerp の周期判定にも使う)。
    pub(crate) step_count: u64,
    /// format 記載の weight group 数 (caller が arch 期待値と照合する)。
    pub(crate) num_groups: u64,
    /// producer run の experiment.json id (version 3+ かつ記録ありなら `Some`)。
    pub(crate) producer_run_id: Option<String>,
    /// LR-schedule horizon (version 5+ かつ horizon を持つ schedule なら `Some`)。
    /// version 1..=4 や horizon を持たない schedule では `None`。
    pub(crate) lr_horizon: Option<usize>,
    pub(crate) qat_warmup_steps: Option<u64>,
    pub(crate) lr_total_steps: Option<u64>,
    #[cfg(any(feature = "gpu", test))]
    pub(crate) adam_bias_correction: bool,
    /// Simple の実効 evaluation scale。version 1..=8 または未記録なら `None`。
    pub(crate) fv_scale: Option<i32>,
    pub(crate) king_virtual_lr_mult: f32,
    /// producer run の net id (version 11+ かつ記録ありなら `Some`)。
    pub(crate) producer_net_id: Option<String>,
    /// producer run のレシピの指紋 (version 11+ かつ記録ありなら `Some`)。
    pub(crate) producer_recipe_fingerprint: Option<u64>,
}

/// raw checkpoint の header を読み、`expected` の arch identity と照合する。
/// 対応する形式は `RAW_CKPT_VERSION` を参照。不一致や破損は `InvalidData` になる。
///
/// version 1..=3 は arch-kind header を持たず暗黙に `layerstack`。version 4 は
/// arch_kind 名と topology 次元列を `expected` と照合する。version 5 は
/// `step_count` の後に LR-schedule horizon の `u64` を持つ (`0` = horizon 無し)。
/// version 7 は feature-set header に feature hash、version 8 は arch kind の直後に
/// bucket mode 名、version 9 は LR-schedule horizon の直後に `fv_scale` を持つ。
/// version 7 以前の LayerStack は `progresskpabs` と解釈する。
pub(crate) fn read_raw_ckpt_header<R: std::io::Read>(
    r: &mut R,
    expected: &RawCkptArch,
) -> Result<RawCkptHeader, Box<dyn std::error::Error>> {
    let mut reader = RawCkptReader::new(r, RawCkptReadMode::Resume)?;
    if reader.ft_qa() != expected.ft_qa {
        return Err(invalid_data(format!(
            "checkpoint FT scale is {}, but --ft-qa is {}",
            reader.ft_qa().scale(),
            expected.ft_qa.scale(),
        )));
    }
    let version = reader.version();
    let want_name = expected.feature_set.canonical_name();

    if let Some(features) = reader.features()? {
        let fs_name = features.name;
        let ckpt_ft_in = features.train_ft_in;
        let ckpt_ft_out = features.ft_out;
        let ckpt_max_active = features.max_active;
        let ckpt_ft_factorize = features.ft_factorize;
        let ckpt_feature_hash = features.feature_hash;
        let width = features.threat_width.unwrap_or(expected.ft_out);
        if width != expected.feature_set.threat_width(expected.ft_out as usize) as u64 {
            return Err(invalid_data("raw checkpoint Threat width mismatch".into()));
        }
        let want = expected.feature_set;
        if fs_name != want_name {
            return Err(invalid_data(format!(
                "raw checkpoint feature set mismatch: checkpoint is '{fs_name}', \
                 requested '{want_name}' (cannot resume across feature sets)"
            )));
        }
        // 次元照合より先に factorize 状態を見る (on/off 跨ぎは ft_in も必ず
        // ずれるが、原因が読めるエラーを先に出す)。
        if ckpt_ft_factorize != want.ft_factorize() {
            return Err(invalid_data(format!(
                "raw checkpoint ft-factorize mismatch: checkpoint {ckpt_ft_factorize}, \
                 requested {} (cannot resume across --ft-factorize on/off)",
                want.ft_factorize()
            )));
        }
        if let Some(ckpt_feature_hash) = ckpt_feature_hash {
            let want_feature_hash = want.feature_hash();
            if ckpt_feature_hash != want_feature_hash {
                return Err(invalid_data(format!(
                    "raw checkpoint feature hash mismatch: got {ckpt_feature_hash:#010x}, \
                     want {want_feature_hash:#010x} (effect bucket config / threat profile / --threat-defended mismatch)"
                )));
            }
        } else if want.effect_bucket_config().is_some() {
            return Err(invalid_data(
                "raw checkpoint for this EffectBucket spec requires a checkpoint with feature hash"
                    .to_string(),
            ));
        }
        if ckpt_ft_in != want.train_ft_in() as u64 {
            let other = if want.threat_square_factorize() {
                let plain = want
                    .without_ft_factorize()
                    .with_ft_factorize_mode(want.ft_factorize_mode());
                Some(if want.king_relative_factorize() {
                    plain.with_king_relative_factorize()
                } else if want.king_region_factorize() {
                    plain.with_king_region_factorize()
                } else {
                    plain
                })
            } else if want.ft_factorize() && want.threat_profile().is_some() {
                Some(want.with_threat_square_factorize())
            } else {
                None
            };
            let region_rows = (2 * want.piece_inputs()) as u64;
            let hint = match other {
                _ if want.feature_set() == shogi_features::FeatureSet::HalfKaHmMerged
                    && want.threat_profile().is_some()
                    && ckpt_ft_in.abs_diff(want.train_ft_in() as u64) == region_rows =>
                {
                    " (the checkpoint and the command line differ in --king-region-factorize)"
                }
                Some(other) if ckpt_ft_in == other.train_ft_in() as u64 => {
                    " (the checkpoint and the command line differ in --threat-square-factorize)"
                }
                _ => "",
            };
            return Err(invalid_data(format!(
                "raw checkpoint ft_in mismatch: got {ckpt_ft_in}, want {}{hint}",
                want.train_ft_in()
            )));
        }
        if ckpt_ft_out != expected.ft_out {
            return Err(invalid_data(format!(
                "raw checkpoint ft_out mismatch: got {ckpt_ft_out}, want {}",
                expected.ft_out
            )));
        }
        // factorize 有効時は base に加え 2×base も受理する: v6 の factorized
        // file には、仮想特徴を sparse index 列に流す実装が書いた 2×base 値の
        // 個体が存在する (RAW_CKPT_VERSION doc 参照)。tensor payload (group 長
        // は train_ft_in 由来) は max_active 値に依らず同一で、この field の差
        // だけで読める checkpoint を弾く理由がない。version 番号では弁別でき
        // ないため値で受理する。
        let legacy_factorized_max_active =
            want.ft_factorize() && ckpt_max_active == 2 * want.max_active() as u64;
        // Threat's sparse input capacity can grow without changing any checkpoint tensors.
        let legacy_threat_max_active = want.threat_profile().is_some()
            && ckpt_max_active == (want.feature_set().spec().max_active() + 128) as u64;
        if ckpt_max_active != want.max_active() as u64
            && !legacy_factorized_max_active
            && !legacy_threat_max_active
        {
            return Err(invalid_data(format!(
                "raw checkpoint max_active mismatch: got {ckpt_max_active}, want {}",
                want.max_active()
            )));
        }
    } else if expected.feature_set.effect_bucket_config().is_some() {
        return Err(invalid_data(
            "raw checkpoint for this EffectBucket spec requires a checkpoint with feature hash"
                .to_string(),
        ));
    } else if want_name != FeatureSet::HalfKaHmMerged.spec().canonical_name() {
        return Err(invalid_data(format!(
            "raw checkpoint version 1 is always 'halfka-hm-merged', \
             requested '{want_name}' (cannot resume across feature sets)"
        )));
    }

    let producer_run_id = reader.producer_run_id()?;

    if let Some(arch_name) = reader.arch_name()? {
        let ckpt_arch = ArchKind::from_canonical_name(&arch_name).ok_or_else(|| {
            invalid_data(format!(
                "raw checkpoint has unknown arch kind '{arch_name}'"
            ))
        })?;
        if ckpt_arch != expected.arch_kind {
            return Err(invalid_data(format!(
                "raw checkpoint arch kind mismatch: checkpoint is '{}', requested '{}' \
                 (cannot resume across architectures)",
                ckpt_arch.canonical_name(),
                expected.arch_kind.canonical_name()
            )));
        }
        let ckpt_bucket_mode = if let Some(bucket_mode) = reader.bucket_mode()? {
            // 旧名 alias で書かれた checkpoint も canonical 名の checkpoint と同じ
            // mode として照合する。未知の mode 名は正規化せずそのまま比較に回し、
            // 下の不一致エラーで surface させる。
            (!bucket_mode.is_empty()).then(|| {
                BucketMode::parse(&bucket_mode).map_or(bucket_mode, |(mode, _)| mode.identity())
            })
        } else if ckpt_arch == ArchKind::LayerStack {
            // bucket-mode header を持たない version の LayerStack は、当時唯一の
            // mode だった progresskpabs として照合する。
            Some(BucketMode::ProgressKpAbs.canonical_name().to_string())
        } else {
            None
        };
        if ckpt_bucket_mode.as_deref() != expected.bucket_mode {
            if let (Some(got), Some(want)) = (ckpt_bucket_mode.as_deref(), expected.bucket_mode) {
                return Err(invalid_data(format!(
                    "checkpoint bucket mode '{got}' does not match --bucket-mode '{want}'"
                )));
            }
            return Err(invalid_data(format!(
                "raw checkpoint bucket mode {:?} does not match architecture '{}'",
                ckpt_bucket_mode.as_deref().unwrap_or(""),
                expected.arch_kind.canonical_name()
            )));
        }
        let topo_count = reader.topology_count()?;
        if expected.arch_kind == ArchKind::LayerStack
            && (topo_count == 6) != (expected.topology.len() == 6)
        {
            return Err(invalid_data(
                "raw checkpoint LayerStack head mismatch".into(),
            ));
        }
        if topo_count != expected.topology.len() as u64 {
            return Err(invalid_data(format!(
                "raw checkpoint topology dim count {topo_count} != expected {}",
                expected.topology.len()
            )));
        }
        for (i, &want_dim) in expected.topology.iter().enumerate() {
            let got = reader.topology_dim()?;
            if got != want_dim {
                return Err(invalid_data(format!(
                    "raw checkpoint topology dim {i} mismatch: got {got}, want {want_dim} \
                     (network architecture mismatch)"
                )));
            }
        }
    } else if expected.arch_kind != ArchKind::LayerStack {
        return Err(invalid_data(format!(
            "raw checkpoint version {version} predates the arch-kind header and is \
             always 'layerstack', requested '{}' (cannot resume across architectures)",
            expected.arch_kind.canonical_name()
        )));
    } else if expected.topology.len() == 6 {
        return Err(invalid_data(
            "raw checkpoint LayerStack head mismatch".into(),
        ));
    } else if expected.bucket_mode != Some(BucketMode::ProgressKpAbs.canonical_name()) {
        return Err(invalid_data(format!(
            "checkpoint bucket mode '{}' does not match --bucket-mode '{}'",
            BucketMode::ProgressKpAbs.canonical_name(),
            expected.bucket_mode.unwrap_or("")
        )));
    }

    let superbatch_u64 = reader.superbatch()?;
    let superbatch: usize = superbatch_u64.try_into().map_err(|_| {
        invalid_data(format!(
            "raw checkpoint superbatch {superbatch_u64} exceeds usize::MAX"
        ))
    })?;
    let step_count = reader.step_count()?;
    let lr_horizon = reader
        .lr_horizon()?
        .map(|horizon| {
            usize::try_from(horizon).map_err(|_| {
                invalid_data(format!(
                    "raw checkpoint lr_horizon {horizon} exceeds usize::MAX"
                ))
            })
        })
        .transpose()?;

    let fv_scale = reader.fv_scale()?;
    if let Some(value) = fv_scale.filter(|&value| value < 0) {
        return Err(invalid_data(format!(
            "raw checkpoint fv_scale {value} is invalid (must be non-negative)"
        )));
    }

    let flags = reader.qat_flags()?;
    let qat_dense = nnue_train::raw_checkpoint::decode_qat_flags(flags)
        .filter(|_| flags == 0 || expected.arch_kind == ArchKind::LayerStack)
        .ok_or_else(|| invalid_data(format!("unsupported QAT mode {flags}")))?;

    let (producer_net_id, producer_recipe_fingerprint) = reader.producer_recipe()?;
    let num_groups = reader.group_count()?;

    Ok(RawCkptHeader {
        version,
        sgd: matches!(
            version,
            SGD_CHECKPOINT_VERSION | PARTIAL_THREAT_SGD_CKPT_VERSION
        ),
        qat_dense,
        superbatch,
        step_count,
        num_groups,
        producer_run_id,
        lr_horizon,
        qat_warmup_steps: reader.qat_warmup_steps(),
        lr_total_steps: reader.lr_total_steps(),
        #[cfg(any(feature = "gpu", test))]
        adam_bias_correction: reader.adam_bias_correction(),
        fv_scale,
        king_virtual_lr_mult: reader.king_virtual_lr_mult(),
        producer_net_id,
        producer_recipe_fingerprint,
    })
}

/// raw checkpoint を `path` に atomic に書き出す。header (arch identity + counters +
/// `num_groups` = `groups.len()`) に続けて `groups` を列挙順に書く。group 本体の
/// layout は各 group につき `len u64 + w[f32×len] + m[f32×len] + v[f32×len] +
/// slow[f32×len]` (全 little-endian)。device → host download は group 単位で write と
/// interleave するので、host 側のピークは最大 group (ft_w、~113M f32 = ~450MB) 1 個分。
///
/// 排他的な一時ファイルへ書き込み、同期してから atomic に置換する。
/// 書き込み途中で停止しても `path` は前回の完全な checkpoint のまま。
///
/// `meta.run_id` が空文字列、または [`MAX_RUN_ID_BYTES`] 超過 (warning を出して
/// 省略) のときは run id を持たない checkpoint になり、resume 時の
/// `lineage.parent_id` は解決されない。
#[cfg(feature = "gpu")]
pub(crate) fn save_raw_checkpoint_file(
    path: &Path,
    stream: &CudaStream,
    arch: &RawCkptArch,
    meta: &RawCkptMeta,
    groups: &[RawCkptGroupSource<'_>],
) -> Result<(), Box<dyn std::error::Error>> {
    nnue_train::artifact::write_atomic(path, |w| -> Result<(), Box<dyn std::error::Error>> {
        write_header(w, arch, meta, groups.len())
            .map_err(|error| nnue_train::artifact::path_error(path, error))?;
        for g in groups {
            let (w_host, m_host, v_host, slow_host) = g.to_host(stream)?;
            check_group_lengths(
                g,
                [w_host.len(), m_host.len(), v_host.len(), slow_host.len()],
            )?;
            write_raw_ckpt_group(w, [&w_host, &m_host, &v_host, &slow_host])
                .map_err(|error| nnue_train::artifact::path_error(path, error))?;
        }
        Ok(())
    })
}

#[cfg(feature = "gpu")]
fn write_header<W: std::io::Write>(
    w: &mut W,
    arch: &RawCkptArch,
    meta: &RawCkptMeta,
    groups: usize,
) -> std::io::Result<()> {
    // 過長な run id (`{net_id}-{時刻}-{pid}`、通常数十バイト) は lineage という
    // メタデータのために学習を中断させる価値がない。上限超過時は埋め込みを
    // 省略 (長さ 0) し、warning を出して checkpoint 保存は続行する。
    let run_id = if meta.run_id.len() > MAX_RUN_ID_BYTES {
        eprintln!(
            "[train] warning: producer run id ({} bytes) exceeds {MAX_RUN_ID_BYTES}; \
             omitting it from the superbatch {} checkpoint (resume lineage parent will be \
             unresolved)",
            meta.run_id.len(),
            meta.superbatch,
        );
        ""
    } else {
        meta.run_id
    };
    write_raw_ckpt_header(w, arch, &RawCkptMeta { run_id, ..*meta }, groups as u64)
}

/// 念のため device buffer の要素数を arch 期待値と照合する (内部整合性)。
#[cfg(feature = "gpu")]
fn check_group_lengths(
    group: &RawCkptGroupSource<'_>,
    lengths: [usize; TENSORS_PER_GROUP],
) -> Result<(), Box<dyn std::error::Error>> {
    for (label, got) in ["w", "m", "v", "slow"].into_iter().zip(lengths) {
        if got != group.len {
            return Err(format!(
                "raw checkpoint: group {} {label} buffer len {got} != expected {}",
                group.name, group.len
            )
            .into());
        }
    }
    Ok(())
}

/// raw checkpoint を読み、header 照合 + 全 group の host `Vec` を返す (`--resume` 用)。
/// `expected_groups` は format の group 順の `(name, 要素数)` で、header の
/// `num_groups` / 各 group の `len` をこれと照合し、不一致は `InvalidData` で
/// reject する。全 group を読み切ってから返すので、caller は読み途中の失敗で
/// device 側が中途半端な state になる心配なく upload できる (trailing garbage は
/// 許容、足りないのは `read_exact` が弾く)。
pub(crate) fn load_raw_checkpoint_file(
    path: &Path,
    expected_arch: &RawCkptArch,
    expected_groups: &[(&'static str, usize)],
) -> Result<(RawCkptHeader, Vec<RawCkptGroup>), Box<dyn std::error::Error>> {
    let mut r = std::io::BufReader::new(nnue_train::artifact::open(path)?);
    let context = |error: Box<dyn std::error::Error>| -> Box<dyn std::error::Error> {
        match error.downcast::<std::io::Error>() {
            Ok(error) => nnue_train::artifact::path_error(path, *error).into(),
            Err(error) => error,
        }
    };
    let header = read_raw_ckpt_header(&mut r, expected_arch).map_err(context)?;
    if header.num_groups != expected_groups.len() as u64 {
        return Err(invalid_data(format!(
            "raw checkpoint num_groups {} != expected {}; for LayerStack, check whether \
             --stack-shared-delta matches the checkpoint",
            header.num_groups,
            expected_groups.len()
        )));
    }
    let mut groups = Vec::with_capacity(expected_groups.len());
    for &(name, expected_len) in expected_groups {
        groups.push(read_raw_ckpt_group(&mut r, name, expected_len).map_err(context)?);
    }
    Ok((header, groups))
}

/// 1 group 分 (len + w/m/v/slow の f32 × len) を読む。file 記載 `len` と
/// `expected_len` の不一致 / `u64 → usize` overflow は `InvalidData` で reject。
fn read_raw_ckpt_group<R: std::io::Read>(
    r: &mut R,
    name: &str,
    expected_len: usize,
) -> Result<RawCkptGroup, Box<dyn std::error::Error>> {
    let len_u64 =
        read_raw_ckpt_group_len(r, RawCkptReadMode::Resume, &format!("group {name} len"))?;
    let len: usize = len_u64.try_into().map_err(|_| {
        invalid_data(format!(
            "raw checkpoint group {name} len {len_u64} exceeds usize::MAX"
        ))
    })?;
    if len != expected_len {
        return Err(invalid_data(format!(
            "raw checkpoint group {name} len mismatch: got {len}, want {expected_len} \
             (network architecture mismatch)"
        )));
    }
    let w_host = read_f32_vec_io(r, len, &format!("group {name} w"))?;
    let m_host = read_f32_vec_io(r, len, &format!("group {name} m"))?;
    let v_host = read_f32_vec_io(r, len, &format!("group {name} v"))?;
    let slow_host = read_f32_vec_io(r, len, &format!("group {name} slow"))?;
    Ok((w_host, m_host, v_host, slow_host))
}

/// raw checkpoint の magic/version/dim 検証で使う
/// `io::ErrorKind::InvalidData` の `Box<dyn Error>` を作る短縮 helper。
pub(crate) fn invalid_data(msg: String) -> Box<dyn std::error::Error> {
    Box::new(std::io::Error::new(std::io::ErrorKind::InvalidData, msg))
}

/// `r.read_exact(buf)` を呼び、`UnexpectedEof` (= file が途中で切れている、破損 / 部分書き)
/// を `InvalidData` + context message に正規化する。raw checkpoint の robustness contract
/// 「malformed input は全部 `InvalidData`、panic しない」を満たすため、`load_raw_checkpoint`
/// 内の全 `read_exact` はこの helper 経由で呼ぶ (`what` は読もうとしていた field の説明)。
pub(crate) fn read_exact_or_invalid<R: std::io::Read>(
    r: &mut R,
    buf: &mut [u8],
    what: &str,
) -> std::io::Result<()> {
    read_raw_ckpt_exact(r, buf, RawCkptReadMode::Resume, what)
}

/// little-endian f32 を `n` 個読み、`io::Result` を返す。`what` は短読み
/// (破損 file) 時の context message に使う (`UnexpectedEof` → `InvalidData` に
/// 正規化、`read_exact_or_invalid` 経由)。
pub(crate) fn read_f32_vec_io<R: std::io::Read>(
    r: &mut R,
    n: usize,
    what: &str,
) -> std::io::Result<Vec<f32>> {
    n.checked_mul(4)
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("f32 vec len {n} exceeds allocation size limit"),
            )
        })?;
    let mut out = Vec::with_capacity(n);
    let mut bytes = vec![0_u8; n.min(F32_IO_CHUNK_BYTES / 4) * 4];
    while out.len() < n {
        let chunk_bytes = ((n - out.len()).min(F32_IO_CHUNK_BYTES / 4)) * 4;
        read_exact_or_invalid(r, &mut bytes[..chunk_bytes], what)?;
        for chunk in bytes[..chunk_bytes].chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }
    Ok(out)
}
