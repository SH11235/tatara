//! held-out validation — 学習に使わない別 PSV / HCPE データで loss / accuracy を測る。
//!
//! training loss は学習が今まさにフィットしているデータ上の値でバイアスがある。
//! held-out (勾配更新に一度も使わない) データ上の loss / accuracy は汎化性能の
//! 不偏推定で、過学習や発散 (NaN) を SPRT 自己対局より早く・安く検出できる。
//!
//! ## 構成
//!
//! - [`HeldoutSet`] は test data の先頭から固定の検証集合を作る
//!   (毎 superbatch 同じ集合で測ることで loss/accuracy の軌跡が低分散になる)。
//!   教師 record のまま持ち、特徴への展開は評価のたびに batch ごとに行う。
//! - 各 superbatch 末に [`HeldoutSet::evaluate`] が backend の
//!   [`TrainerBackend::validate_step`] (forward + loss のみ) を全 batch に回し、
//!   [`ValidationReport`] (平均 loss と sign-agreement accuracy) を返す。
//!
//! ## sign-agreement accuracy
//!
//! `test_value_accuracy` は「モデル出力の符号が実際の対局結果と一致した割合」。
//! 引き分け (`wdl == 0.5`) は符号が定義できないため分母から除外する。scale 不変
//! (出力の絶対値スケールに依らない) なので loss と違い run / 設定をまたいで
//! 比較できる。

use std::io;
use std::path::Path;
use std::sync::mpsc;

#[cfg(test)]
use crate::dataloader::DualLabelMode;
use shogi_features::FeatureSetSpec;
#[cfg(test)]
use shogi_features::progress_kpabs::ShogiProgressKPAbs;

use crate::dataloader::{
    Batch, BucketMode, LabelOptions, ScoreOverrideReader, ScoreSource, TeacherFileLoader,
    TeacherFormat, TeacherRecord, teacher_data_label, teacher_format,
};
use crate::trainer::{LossKind, TILED_BATCH_ALIGNMENT, TrainerBackend};

/// held-out validation 1 回分の集計結果。
#[derive(Debug, Clone, Copy)]
pub struct ValidationReport {
    /// held-out 全 position の平均 loss (重み付き誤差の総和 / 重みの総和)。
    pub mean_loss: f64,
    /// sign-agreement accuracy (`[0, 1]`)。引き分けは分母から除外。分母が 0
    /// (全て引き分け) なら `NaN`。
    pub accuracy: f64,
    /// 検証に使った position 総数。
    pub n_positions: u64,
    /// accuracy の分母 (= `n_positions` − 引き分け数)。
    pub n_counted: u64,
}

/// 起動時に固定した held-out 検証集合。各 superbatch 末に同じ集合で評価する。
pub struct HeldoutSet {
    /// 絞り込みと score の差し替えを済ませた record。件数は [`TILED_BATCH_ALIGNMENT`] の倍数。
    records: Vec<TeacherRecord>,
    /// `records` と同じ並びの bucket。学習側と同じ [`BucketMode`] で決める。
    buckets: Vec<u8>,
    batch_size: usize,
    score_clamp_abs: Option<i16>,
    feature_set: FeatureSetSpec,
    decode_threads: usize,
}

impl std::fmt::Debug for HeldoutSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HeldoutSet")
            .field("n_positions", &self.n_positions())
            .field("n_batches", &self.n_batches())
            .finish_non_exhaustive()
    }
}

impl HeldoutSet {
    /// test PSV / HCPE file の **先頭から** 固定の検証集合を読み込む
    /// ([`HeldoutSet::load_from_range`] の `[0, file_size)` 特化)。
    ///
    /// `test_positions` と使用可能な局面数の少ない方 (`None` なら使用可能な局面数) を
    /// [`TILED_BATCH_ALIGNMENT`] の倍数に切り下げる。末尾の batch は `batch_size` 未満でもよい。
    /// PSV を逐次読みし EOF で打ち切る (学習 loader のような epoch wrap はしない —
    /// 検証集合に同一局面が重複しないため)。`score_drop_abs` 指定時は学習と同じく
    /// `|score| >= t` の局面を除外し、`score_clamp_abs` 指定時は生き残った局面の
    /// score を `[-c, c]` に飽和させる。
    ///
    /// 切り下げ後の局面数が 0 の場合は error を返す。
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        path: &Path,
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        test_positions: Option<usize>,
        bucket_mode: &(impl Copy + Into<BucketMode>),
        feature_set: FeatureSetSpec,
        num_buckets: usize,
    ) -> io::Result<Self> {
        let file_size = crate::dataloader::teacher_file_bytes(path)?;
        Self::load_from_range_with_score_sources(
            &[path],
            0,
            file_size,
            batch_size,
            score_drop_abs,
            score_clamp_abs,
            test_positions,
            bucket_mode,
            feature_set,
            num_buckets,
            None,
        )
    }

    /// test PSV / HCPE file の `[start_offset, end_offset)` byte range から固定の検証
    /// 集合を読み込む。training data の末尾 N 局面を holdout 専用に分離する
    /// (`--test-tail-positions`) 経路で使う。挙動は [`HeldoutSet::load`] と同じく
    /// EOF (= range 末尾) で打ち切り、wrap はしない。range 検証 (alignment /
    /// `end <= file_size` / `start <= end`) は入力形式の loader に委譲する。
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_range(
        path: &Path,
        start_offset: u64,
        end_offset: u64,
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        test_positions: Option<usize>,
        bucket_mode: &(impl Copy + Into<BucketMode>),
        feature_set: FeatureSetSpec,
        num_buckets: usize,
    ) -> io::Result<Self> {
        Self::load_from_range_with_score_sources(
            &[path],
            start_offset,
            end_offset,
            batch_size,
            score_drop_abs,
            score_clamp_abs,
            test_positions,
            bucket_mode,
            feature_set,
            num_buckets,
            None,
        )
    }

    /// PSV / HCPE range を sidecar または dual-label の明示的な score source で読む。
    /// dual-label は PSV だけが持つ field を使うため HCPE では error。
    #[allow(clippy::too_many_arguments)]
    pub fn load_from_range_with_score_sources<'a>(
        paths: &[impl AsRef<Path>],
        start_offset: u64,
        end_offset: u64,
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        test_positions: Option<usize>,
        bucket_mode: &(impl Copy + Into<BucketMode>),
        feature_set: FeatureSetSpec,
        num_buckets: usize,
        options: impl Into<LabelOptions<'a>>,
    ) -> io::Result<Self> {
        let path = &teacher_data_label(paths);
        let format = teacher_format(paths)?;
        let mut options = options.into();
        // HCPE には padding の印が無いので、印の付いた held-out は起こり得ない。
        if format == TeacherFormat::Hcpe {
            options.tree_sample_eval_only = false;
        }
        options.validate_format(format, path)?;
        let score_source = options.score_source;
        let mut loader = TeacherFileLoader::new_range(paths, start_offset, end_offset)?;
        let (mut score_override, dual_label_psv) = match score_source {
            Some(ScoreSource::Sidecar { scores, mask }) => (
                Some(ScoreOverrideReader::new(paths, scores, mask, start_offset)?),
                None,
            ),
            Some(ScoreSource::DualLabel(mode)) => (None, Some(mode)),
            None => (None, None),
        };
        let mut record_index = start_offset / format.record_bytes();
        let available = (end_offset - start_offset) / format.record_bytes();
        Self::load_records(
            || {
                let Some(mut record) = loader.next_record()? else {
                    return Ok(None);
                };
                if let TeacherRecord::Psv(psv) = &mut record {
                    options.apply_tree_sample(psv, record_index, path, true)?;
                }
                if let Some(score_override) = &mut score_override {
                    score_override.apply(&mut record)?;
                }
                if let (Some(mode), TeacherRecord::Psv(psv)) = (dual_label_psv, &mut record) {
                    mode.apply(psv, record_index, path)?;
                }
                record_index += 1;
                Ok(Some(record))
            },
            usize::try_from(available).unwrap_or(usize::MAX),
            path,
            batch_size,
            score_drop_abs,
            score_clamp_abs,
            test_positions,
            bucket_mode,
            feature_set,
            num_buckets,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_records(
        mut next_record: impl FnMut() -> io::Result<Option<TeacherRecord>>,
        available: usize,
        path: &Path,
        batch_size: usize,
        score_drop_abs: Option<i32>,
        score_clamp_abs: Option<i16>,
        test_positions: Option<usize>,
        bucket_mode: &(impl Copy + Into<BucketMode>),
        feature_set: FeatureSetSpec,
        num_buckets: usize,
    ) -> io::Result<Self> {
        if batch_size == 0 || !batch_size.is_multiple_of(TILED_BATCH_ALIGNMENT) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "held-out batch size must be a positive multiple of {TILED_BATCH_ALIGNMENT}"
                ),
            ));
        }
        assert!(num_buckets >= 1, "num_buckets must be >= 1");
        let limit = test_positions.map_or(usize::MAX, |t| t - t % TILED_BATCH_ALIGNMENT);
        let expected = available.min(limit);
        let bucket_mode = (*bucket_mode).into();
        let mut records = Vec::new();
        let mut buckets = Vec::new();
        records
            .try_reserve_exact(expected)
            .and_then(|()| buckets.try_reserve_exact(expected))
            .map_err(|err| {
                io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "cannot allocate memory for {expected} held-out positions of {}; \
                     set a smaller --test-positions: {err}",
                        path.display()
                    ),
                )
            })?;
        // 展開できない record を最初の評価まで持ち越さず、起動時にエラーにする。
        let mut probe = Batch::with_capacity(1, feature_set);
        while records.len() < limit {
            let Some(record) = next_record()? else {
                break;
            };
            let board = record.decode()?;
            if let Some(t) = score_drop_abs
                && i64::from(board.score).abs() >= i64::from(t)
            {
                continue;
            }
            probe.reset();
            probe.push_decoded(&board)?;
            records.push(record);
            buckets.push(bucket_mode.bucket_board(&board, num_buckets));
        }
        records.truncate(records.len() - records.len() % TILED_BATCH_ALIGNMENT);
        records.shrink_to_fit();
        buckets.truncate(records.len());
        buckets.shrink_to_fit();

        if records.is_empty() {
            let within = test_positions
                .map(|t| format!(" within the requested limit of {t}"))
                .unwrap_or_default();
            return Err(io::Error::other(format!(
                "held-out validation needs at least {TILED_BATCH_ALIGNMENT} usable positions in {}{within}",
                path.display()
            )));
        }
        Ok(Self {
            records,
            buckets,
            batch_size,
            score_clamp_abs,
            feature_set,
            decode_threads: 1,
        })
    }

    /// 評価のときに局面を展開する thread 数 (`0` は `1` 扱い)。結果は変わらない。
    pub fn with_decode_threads(mut self, threads: usize) -> Self {
        self.decode_threads = threads.max(1);
        self
    }

    /// 検証集合の position 総数。
    pub fn n_positions(&self) -> u64 {
        self.records.len() as u64
    }

    /// 検証 batch 数。
    pub fn n_batches(&self) -> usize {
        self.records.len().div_ceil(self.batch_size)
    }

    fn fill_batch(&self, records: &[TeacherRecord], batch: &mut Batch) -> io::Result<()> {
        batch.fill_parallel(records.len(), self.decode_threads, |i, row| {
            let mut board = records[i].decode()?;
            // Clamp after filtering so mate scores cannot bypass score-drop.
            if let Some(c) = self.score_clamp_abs {
                board.score = board.score.clamp(-c, c);
            }
            row.write(self.feature_set, &board).map(drop)
        })
    }

    /// 検証 batch を先頭から順に `visit` へ渡す。`visit` の間に次の batch を展開しておくので、
    /// 同時に持つ展開済みの batch は 2 つまで。
    fn for_each_batch(
        &self,
        mut visit: impl FnMut(&Batch, &[i32]) -> io::Result<()>,
    ) -> io::Result<()> {
        let capacity = self.batch_size.min(self.records.len());
        let (empty_tx, empty_rx) = mpsc::channel();
        let (filled_tx, filled_rx) = mpsc::channel();
        for _ in 0..self.n_batches().min(2) {
            empty_tx
                .send(Batch::with_capacity(capacity, self.feature_set))
                .expect("receiver is alive");
        }
        std::thread::scope(|scope| {
            scope.spawn(move || {
                for records in self.records.chunks(self.batch_size) {
                    // 受け手が途中で抜けたら channel が閉じるので、残りは展開しない。
                    let Ok(mut batch) = empty_rx.recv() else {
                        return;
                    };
                    let filled = self.fill_batch(records, &mut batch).map(|()| batch);
                    if filled_tx.send(filled).is_err() {
                        return;
                    }
                }
            });
            // この closure を抜けるときに channel を閉じ、展開側を待たせたままにしない。
            let (empty_tx, filled_rx) = (empty_tx, filled_rx);
            let mut batch_buckets = Vec::with_capacity(capacity);
            for (filled, buckets) in filled_rx
                .into_iter()
                .zip(self.buckets.chunks(self.batch_size))
            {
                let batch = filled?;
                batch_buckets.clear();
                batch_buckets.extend(buckets.iter().copied().map(i32::from));
                visit(&batch, &batch_buckets)?;
                // 最後の batch のあとは展開側が終わっていて、受け取り手がいない。
                let _ = empty_tx.send(batch);
            }
            Ok(())
        })
    }

    /// backend の forward + loss のみを全検証 batch に回し、平均 loss と
    /// sign-agreement accuracy を集計する。weight は一切更新しない。
    ///
    /// `wdl_lambda` / `loss` は caller が validation 用に選んだ値を渡す。
    pub fn evaluate<B: TrainerBackend>(
        &self,
        backend: &mut B,
        wdl_lambda: f32,
        loss: LossKind,
    ) -> io::Result<ValidationReport> {
        let mut weighted_loss_sum = 0.0_f64;
        let mut weight_sum = 0.0_f64;
        let mut n_correct = 0_u64;
        let mut n_counted = 0_u64;
        self.for_each_batch(|batch, buckets| {
            let out = backend.validate_step(batch, buckets, wdl_lambda, loss)?;
            weighted_loss_sum += out.weighted_loss_sum;
            weight_sum += out.weight_sum;
            let (correct, counted) = sign_agreement(&out.net_output, batch);
            n_correct += correct;
            n_counted += counted;
            Ok(())
        })?;
        let mean_loss = weighted_loss_sum / weight_sum;
        let accuracy = if n_counted == 0 {
            f64::NAN
        } else {
            n_correct as f64 / n_counted as f64
        };
        Ok(ValidationReport {
            mean_loss,
            accuracy,
            n_positions: self.n_positions(),
            n_counted,
        })
    }
}

/// model 出力の符号が実際の対局結果と一致した数を `(n_correct, n_counted)` で返す。
///
/// `net_output` と `batch.wdl` はともに **手番側 (side-to-move) 視点**で揃っている
/// (loss kernel が両者を blend する前提)。
///
/// - `net_output[i] > 0` を「手番側が有利と予測」、`batch.wdl[i] > 0.5` を「実際に
///   手番側が勝った」と解釈し、両者の bool が一致したら correct。
/// - 引き分け (`wdl == 0.5`) と score-only (`wdl < 0`) は分母から除外する。
///
/// `net_output` は `batch` の position 順に並ぶ per-position scalar。長さが
/// `batch.n_positions` 未満なら短い方までを見る (防御的)。
pub fn sign_agreement(net_output: &[f32], batch: &Batch) -> (u64, u64) {
    let n = batch.n_positions.min(net_output.len());
    let mut n_correct = 0_u64;
    let mut n_counted = 0_u64;
    for (&out, &wdl) in net_output[..n].iter().zip(&batch.wdl[..n]) {
        if wdl == 0.5 || wdl < 0.0 {
            continue; // 引き分けは符号が定義できないため除外
        }
        let predicted_win = out > 0.0;
        let actual_win = wdl > 0.5;
        if predicted_win == actual_win {
            n_correct += 1;
        }
        n_counted += 1;
    }
    (n_correct, n_counted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataloader::{PSV_RECORD_BYTES, PsvFileLoader};
    use crate::trainer::tests::MockBackend;
    use shogi_features::FeatureSet;
    use std::path::PathBuf;

    fn decoded_batches(set: &HeldoutSet) -> Vec<(Batch, Vec<i32>)> {
        let mut batches = Vec::new();
        set.for_each_batch(|batch, buckets| {
            batches.push((batch.clone(), buckets.to_vec()));
            Ok(())
        })
        .expect("decode held-out batches");
        batches
    }

    fn test_spec() -> FeatureSetSpec {
        FeatureSet::HalfKaHmMerged.spec()
    }

    /// shogi-format crate test fixture (100 records × 40 bytes)。
    fn sample_psv_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("crates/nnue-train has a parent dir")
            .join("shogi-format/tests/data/sample.psv")
    }

    fn sample_psv_variant(
        name: &str,
        records: usize,
        mut edit: impl FnMut(usize, &mut [u8]),
    ) -> PathBuf {
        let mut bytes = std::fs::read(sample_psv_path()).expect("read sample PSV");
        bytes.truncate(records * PSV_RECORD_BYTES as usize);
        for (index, record) in bytes
            .chunks_exact_mut(PSV_RECORD_BYTES as usize)
            .enumerate()
        {
            edit(index, record);
        }
        let path = std::env::temp_dir().join(format!(
            "nnue-train-heldout-{name}-{}.psv",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write sample PSV variant");
        path
    }

    #[test]
    #[ignore = "requires an external HCPE file"]
    fn heldout_set_loads_external_hcpe() {
        let path = std::env::var_os("TATARA_HCPE_CROSSCHECK")
            .map(PathBuf::from)
            .expect("set TATARA_HCPE_CROSSCHECK");
        let set = HeldoutSet::load(
            &path,
            16,
            None,
            None,
            Some(128),
            &BucketMode::KingRank9,
            test_spec(),
            9,
        )
        .expect("load HCPE held-out data");
        assert_eq!(set.n_batches(), 8);
        assert_eq!(set.n_positions(), 128);
    }

    /// 任意の `wdl` ベクタで `n_positions` 件の `Batch` を作る (sign_agreement テスト用)。
    fn batch_with_wdl(wdl: &[f32]) -> Batch {
        let mut b = Batch::with_capacity(wdl.len().max(1), test_spec());
        b.n_positions = wdl.len();
        for (i, &w) in wdl.iter().enumerate() {
            b.wdl[i] = w;
        }
        b
    }

    #[test]
    fn sign_agreement_counts_matches_and_excludes_draws() {
        // wdl: Win, Loss, Draw, Win, Loss
        let batch = batch_with_wdl(&[1.0, 0.0, 0.5, 1.0, 0.0]);
        //          pred: +(win ✓) +(loss ✗) -(skip) -(win ✗) -(loss ✓)
        let net_output = [0.7_f32, 0.3, 0.9, -0.2, -0.5];
        let (correct, counted) = sign_agreement(&net_output, &batch);
        // 引き分け 1 件を除く 4 件が分母、うち一致は idx 0 と idx 4 の 2 件。
        assert_eq!(counted, 4);
        assert_eq!(correct, 2);
    }

    #[test]
    fn heldout_set_dispatches_kingrank9_without_progress_weights() {
        let path = sample_psv_path();
        let set = HeldoutSet::load(
            &path,
            16,
            None,
            None,
            Some(16),
            &BucketMode::KingRank9,
            test_spec(),
            9,
        )
        .expect("load KingRank9 held-out set");

        let mut reader = PsvFileLoader::new(&path).expect("open sample PSV");
        let mut expected = Vec::new();
        for _ in 0..16 {
            let board = reader
                .next_psv()
                .expect("read sample PSV")
                .expect("sample record")
                .decode();
            expected.push(i32::from(shogi_features::kingrank9_bucket_board(&board)));
        }
        assert_eq!(decoded_batches(&set)[0].1, expected);
    }

    #[test]
    fn sign_agreement_all_draws_counts_nothing() {
        let batch = batch_with_wdl(&[0.5, 0.5, 0.5]);
        let net_output = [1.0_f32, -1.0, 0.0];
        assert_eq!(sign_agreement(&net_output, &batch), (0, 0));
    }

    #[test]
    fn sign_agreement_zero_output_predicts_loss() {
        // net_output == 0.0 は `> 0.0` が false なので「先手敗北」予測扱い。
        let batch = batch_with_wdl(&[1.0, 0.0]);
        let (correct, counted) = sign_agreement(&[0.0_f32, 0.0], &batch);
        assert_eq!(counted, 2);
        assert_eq!(correct, 1); // idx 1 (Loss) のみ一致
    }

    #[test]
    fn heldout_set_rounds_limit_down_and_keeps_partial_batch() {
        let set = HeldoutSet::load(
            &sample_psv_path(),
            32,
            None,
            None,
            Some(55),
            &ShogiProgressKPAbs,
            test_spec(),
            9,
        )
        .expect("load held-out set");
        assert_eq!(set.n_batches(), 2);
        assert_eq!(set.n_positions(), 48);
        let batches = decoded_batches(&set);
        assert_eq!(batches[0].0.n_positions, 32);
        assert_eq!(batches[1].0.n_positions, 16);
        assert_eq!(batches[1].1.len(), 16);
    }

    #[test]
    fn heldout_set_is_independent_of_batch_size() {
        let load = |batch_size| {
            HeldoutSet::load(
                &sample_psv_path(),
                batch_size,
                None,
                None,
                Some(55),
                &BucketMode::KingRank9,
                test_spec(),
                9,
            )
            .expect("load held-out set")
        };
        let split = load(32);
        let whole = load(64);
        let whole_batches = decoded_batches(&whole);
        let (reference, reference_buckets) = &whole_batches[0];
        let mut start = 0;
        for (batch, buckets) in &decoded_batches(&split) {
            let end = start + batch.n_positions;
            let indices = start * batch.max_active..end * batch.max_active;
            let len = batch.n_positions * batch.max_active;
            assert_eq!(
                batch.stm_indices[..len],
                reference.stm_indices[indices.clone()]
            );
            assert_eq!(batch.nstm_indices[..len], reference.nstm_indices[indices]);
            assert_eq!(
                batch.score[..batch.n_positions],
                reference.score[start..end]
            );
            assert_eq!(batch.wdl[..batch.n_positions], reference.wdl[start..end]);
            assert_eq!(batch.nnz[..batch.n_positions], reference.nnz[start..end]);
            assert_eq!(buckets, &reference_buckets[start..end]);
            start = end;
        }
        assert_eq!(start, reference.n_positions);
        let expected_loss = reference.score[..start]
            .iter()
            .map(|&score| f64::from(score).powi(2))
            .sum::<f64>()
            / start as f64;

        let evaluate = |set: &HeldoutSet| {
            set.evaluate(
                &mut MockBackend::new(),
                0.5,
                LossKind::Sigmoid { scale: 1.0 },
            )
            .expect("evaluate on CPU test backend")
        };
        let split = evaluate(&split);
        let whole = evaluate(&whole);
        assert_eq!(split.n_positions, 48);
        assert_eq!(split.n_positions, whole.n_positions);
        assert!(split.n_counted > 0);
        assert_eq!(split.n_counted, whole.n_counted);
        assert_eq!(split.accuracy, whole.accuracy);
        assert_eq!(split.mean_loss, whole.mean_loss);
        assert_eq!(split.mean_loss, expected_loss);
    }

    #[test]
    fn heldout_batches_match_sequential_decode_for_any_thread_count() {
        // 満杯の batch 2 つを使い回すよう、96 局面を 16 局面ずつに分ける。score drop で
        // record の並びと batch の行をずらす。
        let path = sample_psv_variant("sequential", 100, |index, record| {
            let score = if index == 5 { 2000 } else { index as i16 * 12 };
            record[32..34].copy_from_slice(&score.to_le_bytes());
        });
        let loss = LossKind::Sigmoid { scale: 1.0 };
        for spec in [
            test_spec(),
            test_spec().with_threat_profile(shogi_features::ThreatProfile::Full),
        ] {
            let mut boards = Vec::new();
            let mut reader = PsvFileLoader::new(&path).expect("open sample PSV");
            while let Some(psv) = reader.next_psv().expect("read sample PSV") {
                let mut board = psv.decode();
                if board.score < 2000 {
                    board.score = board.score.min(1000);
                    boards.push(board);
                }
            }
            boards.truncate(96);
            let mut expected_loss = 0.0;
            let mut expected_accuracy = (0, 0);
            let expected: Vec<_> = boards
                .chunks(16)
                .map(|boards| {
                    let mut batch = Batch::with_capacity(16, spec);
                    let mut buckets = Vec::new();
                    for board in boards {
                        batch.push_decoded(board).unwrap();
                        buckets.push(i32::from(shogi_features::kingrank9_bucket_board(board)));
                    }
                    let out = MockBackend::new()
                        .validate_step(&batch, &buckets, 0.5, loss)
                        .unwrap();
                    expected_loss += out.weighted_loss_sum;
                    let (correct, counted) = sign_agreement(&out.net_output, &batch);
                    expected_accuracy.0 += correct;
                    expected_accuracy.1 += counted;
                    (batch, buckets)
                })
                .collect();
            for threads in [0, 1, 3, 16, 100] {
                let set = HeldoutSet::load(
                    &path,
                    16,
                    Some(2000),
                    Some(1000),
                    None,
                    &BucketMode::KingRank9,
                    spec,
                    9,
                )
                .expect("load held-out set")
                .with_decode_threads(threads);
                let batches = decoded_batches(&set);
                assert_eq!(batches.len(), expected.len());
                for ((batch, buckets), (reference, reference_buckets)) in
                    batches.iter().zip(&expected)
                {
                    assert_eq!(buckets, reference_buckets);
                    assert_eq!(batch.n_positions, reference.n_positions);
                    assert_eq!(batch.nnz, reference.nnz);
                    assert_eq!(batch.score, reference.score);
                    assert_eq!(batch.wdl, reference.wdl);
                    for (i, &nnz) in batch.nnz.iter().enumerate() {
                        let start = i * batch.max_active;
                        let row = start..start + nnz as usize;
                        assert_eq!(
                            batch.stm_indices[row.clone()],
                            reference.stm_indices[row.clone()]
                        );
                        assert_eq!(batch.nstm_indices[row.clone()], reference.nstm_indices[row]);
                    }
                }
                for _ in 0..2 {
                    let report = set.evaluate(&mut MockBackend::new(), 0.5, loss).unwrap();
                    assert_eq!(report.mean_loss.to_bits(), (expected_loss / 96.0).to_bits());
                    assert_eq!(report.n_counted, expected_accuracy.1);
                    assert_eq!(
                        report.accuracy.to_bits(),
                        (expected_accuracy.0 as f64 / expected_accuracy.1 as f64).to_bits()
                    );
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn heldout_iteration_stops_at_the_first_visitor_error() {
        let set = HeldoutSet::load(
            &sample_psv_path(),
            16,
            None,
            None,
            None,
            &BucketMode::KingRank9,
            test_spec(),
            9,
        )
        .expect("load held-out set");
        let mut visited = 0;
        let err = set
            .for_each_batch(|_, _| {
                visited += 1;
                Err(io::Error::other("stop"))
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "stop");
        assert_eq!(visited, 1);
    }

    #[test]
    fn heldout_weighted_loss_is_independent_of_batch_size() {
        let path = sample_psv_variant("weighted-loss", 48, |index, record| {
            let score = if index < 32 { 1_i16 } else { 3 };
            record[32..34].copy_from_slice(&score.to_le_bytes());
        });
        let make_set = |batch_size| {
            HeldoutSet::load(
                &path,
                batch_size,
                None,
                None,
                None,
                &BucketMode::KingRank9,
                test_spec(),
                9,
            )
            .expect("load held-out set")
        };
        let loss = LossKind::Wrm {
            nnue2score: 600.0,
            in_scaling: 340.0,
            in_offset: 270.0,
            target_offset: 270.0,
            target_scaling: 380.0,
            pow_exp: 2.0,
            qp_asymmetry: 0.0,
            weight_boost_w1: 1.0,
            weight_boost_w2: 0.5,
        };
        let evaluate = |batch_size| {
            make_set(batch_size)
                .evaluate(&mut MockBackend::new(), 0.5, loss)
                .expect("evaluate weighted loss")
                .mean_loss
        };
        assert_eq!(evaluate(32), evaluate(48));
        assert_eq!(evaluate(48), 5.0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn heldout_set_stops_at_eof_when_file_smaller_than_requested() {
        let set = HeldoutSet::load(
            &sample_psv_path(),
            64,
            None,
            None,
            Some(100_000),
            &ShogiProgressKPAbs,
            test_spec(),
            9,
        )
        .expect("load held-out set");
        assert_eq!(set.n_batches(), 2);
        assert_eq!(set.n_positions(), 96);
        let batches = decoded_batches(&set);
        assert_eq!(batches[1].0.n_positions, 32);
        assert_eq!(batches[1].1.len(), 32);
    }

    #[test]
    fn heldout_set_without_limit_uses_every_usable_position() {
        let load = |test_positions| {
            HeldoutSet::load(
                &sample_psv_path(),
                64,
                None,
                None,
                test_positions,
                &ShogiProgressKPAbs,
                test_spec(),
                9,
            )
            .expect("load held-out set")
        };
        let whole = load(None);
        assert_eq!(whole.n_positions(), 96);
        assert_eq!(whole.n_batches(), 2);
        assert_eq!(whole.n_positions(), load(Some(100_000)).n_positions());
    }

    #[test]
    fn heldout_set_score_clamp_saturates_batch_scores() {
        // sample.psv (実教師局面 = |score| > 10 を含む) を clamp 10 で読むと、
        // 全 batch の score が [-10, 10] に収まる。
        let progress = ShogiProgressKPAbs;
        let set = HeldoutSet::load(
            &sample_psv_path(),
            16,
            None,
            Some(10),
            Some(96),
            &progress,
            test_spec(),
            9,
        )
        .expect("load held-out set");
        for (batch, _) in &decoded_batches(&set) {
            for bi in 0..batch.n_positions {
                assert!(
                    batch.score[bi].abs() <= 10.0,
                    "score {} exceeds clamp",
                    batch.score[bi]
                );
            }
        }
    }

    #[test]
    fn heldout_set_load_from_range_reads_tail_records() {
        let path = sample_psv_variant("tail", 100, |index, record| {
            record[32..34].copy_from_slice(&(index as i16).to_le_bytes());
        });
        let set = HeldoutSet::load_from_range(
            &path,
            45 * PSV_RECORD_BYTES,
            100 * PSV_RECORD_BYTES,
            32,
            None,
            None,
            Some(100),
            &ShogiProgressKPAbs,
            test_spec(),
            9,
        )
        .expect("load tail range");
        assert_eq!(set.n_batches(), 2);
        assert_eq!(set.n_positions(), 48);
        let batches = decoded_batches(&set);
        assert_eq!(batches[0].0.score[0], 45.0);
        let last = &batches[1].0;
        assert_eq!(last.n_positions, 16);
        assert_eq!(last.score[15], 92.0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn tree_sample_heldout_rejects_marks_before_filtering() {
        let path = sample_psv_variant("tree-heldout", 16, |index, record| {
            record[39] = if index == 8 { 2 } else { 0 };
            record[32..34].copy_from_slice(&300_i16.to_le_bytes());
        });
        for start in [0, 8 * PSV_RECORD_BYTES] {
            let err = HeldoutSet::load_from_range_with_score_sources(
                &[&path],
                start,
                16 * PSV_RECORD_BYTES,
                16,
                Some(200),
                None,
                Some(16),
                &BucketMode::KingRank9,
                test_spec(),
                9,
                LabelOptions {
                    score_source: None,
                    tree_sample_eval_only: true,
                },
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            assert!(err.to_string().contains("held-out PSV record 8"));
            assert!(err.to_string().contains(&path.display().to_string()));
        }
        HeldoutSet::load(
            &path,
            16,
            None,
            None,
            Some(16),
            &BucketMode::KingRank9,
            test_spec(),
            9,
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn tree_sample_flag_accepts_hcpe_heldout() {
        let hcpe = sample_psv_path().with_file_name("sample.hcpe");
        let set = HeldoutSet::load_from_range_with_score_sources(
            &[&hcpe],
            0,
            16 * 38,
            16,
            None,
            None,
            Some(16),
            &BucketMode::KingRank9,
            test_spec(),
            9,
            LabelOptions {
                score_source: None,
                tree_sample_eval_only: true,
            },
        )
        .unwrap();
        assert_eq!(set.n_positions(), 16);
    }

    #[test]
    fn sign_agreement_excludes_eval_only_rows() {
        let batch = batch_with_wdl(&[crate::dataloader::EVAL_ONLY_WDL, 1.0, 0.0]);
        assert_eq!(sign_agreement(&[1.0, 1.0, -1.0], &batch), (2, 2));
    }

    #[test]
    fn tail_heldout_applies_gated_dual_label_scores() {
        let path = sample_psv_variant("dual-tail", 24, |index, record| {
            let base = 100 + index as i16;
            let dl = 1000 + index as i16;
            record[32..34].copy_from_slice(&base.to_le_bytes());
            record[34..36].copy_from_slice(&dl.to_le_bytes());
            record[39] = u8::from(index == 8 || index == 23);
        });
        let set = HeldoutSet::load_from_range_with_score_sources(
            &[&path],
            8 * PSV_RECORD_BYTES,
            24 * PSV_RECORD_BYTES,
            16,
            None,
            None,
            Some(16),
            &BucketMode::KingRank9,
            test_spec(),
            9,
            Some(ScoreSource::DualLabel(DualLabelMode::Gated)),
        )
        .expect("load dual-label tail held-out set");
        let scores = &decoded_batches(&set)[0].0.score;
        assert_eq!(scores[0], 108.0, "gate bit preserves the first base score");
        assert_eq!(scores[15], 123.0, "gate bit preserves the last base score");
        assert_eq!(
            scores[1..15],
            (1009..1023).map(|score| score as f32).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn external_test_data_load_keeps_base_psv_scores() {
        let path = sample_psv_variant("external-base", 16, |index, record| {
            let base = 200 + index as i16;
            let dl = -1000 - index as i16;
            record[32..34].copy_from_slice(&base.to_le_bytes());
            record[34..36].copy_from_slice(&dl.to_le_bytes());
            record[39] = 0;
        });
        let set = HeldoutSet::load(
            &path,
            16,
            None,
            None,
            Some(16),
            &BucketMode::KingRank9,
            test_spec(),
            9,
        )
        .expect("load external test data as plain PSV");
        assert_eq!(
            decoded_batches(&set)[0].0.score,
            (200..216).map(|score| score as f32).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn heldout_set_load_from_range_errors_when_empty_range() {
        // 空 range (start == end) は 1 件も埋められず error。
        let progress = ShogiProgressKPAbs;
        let err = HeldoutSet::load_from_range(
            &sample_psv_path(),
            4000,
            4000,
            16,
            None,
            None,
            Some(16),
            &progress,
            test_spec(),
            9,
        )
        .expect_err("empty range should error");
        assert!(
            err.to_string().contains("at least 16 usable positions"),
            "got: {err}"
        );
    }

    #[test]
    fn heldout_set_requires_at_least_one_tile() {
        let path = sample_psv_variant("below-tile", 20, |index, record| {
            let score = if index < 15 { 0_i16 } else { 300 };
            record[32..34].copy_from_slice(&score.to_le_bytes());
        });
        for (limit, drop_abs) in [(100, Some(300)), (15, None)] {
            let err = HeldoutSet::load(
                &path,
                32,
                drop_abs,
                None,
                Some(limit),
                &ShogiProgressKPAbs,
                test_spec(),
                9,
            )
            .expect_err("fewer than one tile should error");
            assert!(
                err.to_string().contains("at least 16 usable positions"),
                "{err}"
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn hcpe_tail_heldout_matches_psv_tail() {
        let progress = ShogiProgressKPAbs;
        let load = |path: &Path, record_bytes: u64| {
            HeldoutSet::load_from_range(
                path,
                70 * record_bytes,
                100 * record_bytes,
                16,
                None,
                None,
                Some(16),
                &progress,
                test_spec(),
                9,
            )
            .expect("load tail range")
        };
        let psv = load(&sample_psv_path(), PSV_RECORD_BYTES);
        let hcpe = load(&sample_psv_path().with_extension("hcpe"), 38);
        assert_eq!(hcpe.n_positions(), 16);
        let (psv, hcpe) = (decoded_batches(&psv), decoded_batches(&hcpe));
        let (psv_batch, psv_buckets) = &psv[0];
        let (hcpe_batch, hcpe_buckets) = &hcpe[0];
        assert_eq!(psv_buckets, hcpe_buckets);
        assert_eq!(psv_batch.score, hcpe_batch.score);
        assert_eq!(psv_batch.wdl, hcpe_batch.wdl);
        assert_eq!(psv_batch.nnz, hcpe_batch.nnz);
        assert_eq!(psv_batch.stm_indices, hcpe_batch.stm_indices);
        assert_eq!(psv_batch.nstm_indices, hcpe_batch.nstm_indices);
    }

    #[test]
    fn hcpe_tail_heldout_seeks_the_score_sidecar_by_record() {
        let progress = ShogiProgressKPAbs;
        let scores = std::env::temp_dir().join(format!(
            "nnue-train-hcpe-tail-sidecar-{}.scores",
            std::process::id()
        ));
        let replacement: Vec<u8> = (0..100_i16).flat_map(|i| (i * 3).to_le_bytes()).collect();
        std::fs::write(&scores, &replacement).unwrap();
        let load = |path: &Path, record_bytes: u64| {
            HeldoutSet::load_from_range_with_score_sources(
                &[path],
                70 * record_bytes,
                100 * record_bytes,
                16,
                None,
                None,
                Some(16),
                &progress,
                test_spec(),
                9,
                Some(ScoreSource::Sidecar {
                    scores: scores.as_path(),
                    mask: None,
                }),
            )
            .expect("load tail range with sidecar")
        };
        let psv = load(&sample_psv_path(), PSV_RECORD_BYTES);
        let hcpe = load(&sample_psv_path().with_extension("hcpe"), 38);
        let _ = std::fs::remove_file(&scores);
        let expected: Vec<f32> = (70..86_i16).map(|i| f32::from(i * 3)).collect();
        let (psv, hcpe) = (decoded_batches(&psv), decoded_batches(&hcpe));
        assert_eq!(hcpe[0].0.score[..16], expected[..]);
        assert_eq!(psv[0].0.score, hcpe[0].0.score);
        assert_eq!(psv[0].0.stm_indices, hcpe[0].0.stm_indices);
    }
}
