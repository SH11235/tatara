[English](partial-threat-width.md) | **日本語**

# Threat の部分幅

LayerStack の学習では、駒の FT (feature transformer) の幅を保ったまま、Threat 側の列数だけを減らせます。

```text
nnue-train --data /path/to/train.psv --output /path/to/run layerstack --layerstack-head split-skip --progress-coeff /path/to/progress.bin --ft-out 1536 --threat-profile full --threat-width 512
```

学習データ、出力先、スケジュールなどの option は、通常の学習と同じように指定します。
`--progress-coeff` を省略すると、既定の bucket mode ではすべての局面が中央の bucket に入ります。
`--threat-width` は `layerstack` の option で、Threat profile をあわせて指定する必要があります。値には `--ft-out` 以下の正の偶数を指定できます。
省略すると FT の出力と同じ幅 (全幅) になります。全幅を明示的に指定した場合でも、学習時の配置と出力ファイルは省略時と同じです。
部分幅を指定した場合は `experiment.json` の `params.threat_width` に記録されます。全幅の場合、この項目は含まれません。

`--threat-square-factorize`、`--king-region-factorize`、`--king-relative-factorize`、`--ft-i8-clamp`、`--ft-grad-gather-i8` のいずれかを使う場合、`--ft-update-interval` に 2 以上を指定する場合、FT の出力が FP16 (`--ft-fp16-out`) で `--gpu-fast-paths` と 1 未満の `--ft-grad-keep` を組み合わせる場合 (`--psqt` と `--precision-steps` がないとき)は、全幅でも後述の[詰めた配置](#学習時の重みの配置)が使われます。ファイルの形式は変わりません。

## 相互の利きの片方を省く

2 つの駒が互いに利きを付け合っている場合、通常の Threat では向きごとに 1 つずつ特徴が有効になります。
次の profile では片方だけを残すため、有効になる特徴が少なくなります。

| `--threat-profile` | Profile ID | Threat の入力数 | 内容 |
| --- | --- | --- | --- |
| `full-symdedup` | 4 | 216,720 | 異なる種類の駒どうしで、片方の向きを省く |
| `center-symdedup` | 5 | 216,720 | 同じ種類の駒どうしでも、盤の中央に近い駒からの利きを省く |
| `compact-symdedup` | 6 | 198,288 | 有効になる特徴は `center-symdedup` と同じ。決して有効にならない入力行を除く |
| `compact-direct` | 7 | 198,288 | `compact-symdedup` と同じ表を使い、玉の位置に応じた Threat の升の左右反転を行わない |

同じ種類の駒どうしでは、盤の中央からの距離を筋、段の順に比べます。どちらも等しい場合は、両方の向きを残します。
異なる種類の駒どうしでは、距離に関係なく必ず片方を省きます。
なお、入力数が同じであっても、異なる profile の間で重みを流用することはできません。エンジン側も、同じ profile ID に対応したものを使ってください。

## 守られている駒への利きを区別する

`--threat-profile cross-side` を使う場合、`--threat-defended` を指定できます。
対象の利き自体は変えずに、96,320 行を 2 つの区分に分けて扱います。
現在の盤面で、利きを付けられた駒と同じ側の駒 (玉を含む) がその升に利いている場合、両視点とも Threat 内の番号に 96,320 を足します。
駒の特徴や、有効になる特徴の数は変わりません。学習時だけ使う Threat の因子は、区分ごとに持ちます。

出力ファイルの architecture 文字列には、`Threat=192640`、`ThreatProfile=10`、`ThreatDefended=1` が含まれます。
特徴の hash は、CrossSide の hash と `threat-defended` の FNV-1a 32 bit hash との XOR です。
データの並びは従来と同じで、Threat の行数が 192,640 行になります。`--threat-defended` を指定しない場合、CrossSide の header や行の配置は変わりません。
この指定は `experiment.json` の `params.threat_defended` に記録されます。
学習や評価で重みを読み込む際は、ファイルと同じ指定にしてください。

## 学習時の重みの配置

FT の出力幅を L、Threat の幅を T とします。部分幅を使う場合、Threat の列 j は j < T/2 なら FT の列 j に、それ以外なら L/2 + j - T/2 に対応します。
つまり、pairwise の前半と後半それぞれについて、先頭の T/2 列に Threat の値が入ります。
駒の行と FT の bias の幅は L のままです。特徴の番号や Threat profile、量子化の倍率、PSQT の動作も変わりません。

学習時の行列は、`[駒の実際の行 × L, Threat の実際の行 × T, 駒の仮想行 × L, Threat の仮想行 × T]` の順に詰めて配置します。
仮想行が含まれるのは、FT factorizer を使う場合だけです。
Threat の仮想行には駒の組ごとの行が入り、`--threat-square-factorize` を指定した場合はその後に升の行が続きます ([学習スケジュール](training-schedule.ja.md#threat-の升の因子分解--threat-square-factorize)を参照)。
また、`--king-region-factorize` を指定した場合は、Threat の仮想行の後に、玉の段の区分 (敵陣・中段) ごとの駒の共有行が全幅で続きます。
optimizer の moment や lookahead の重みも同じ配置になります。

forward 時は、factorizer の仮想行を足し込んだ重みを、同じく詰めた配置のキャッシュから読み込みます。仮想行の足し込みは、optimizer の更新後と checkpoint の読み込み後にそれぞれ 1 回行います。
重みに FP16 を使う場合、native backend のキャッシュは FP16 となり、`--ft-i8-clamp` を併用すると int8 になります。一方、cuda-oxide backend では FP16 に丸めた値を FP32 で保持します。
FP16 の出力や optimizer の状態にも対応しています。

native backend の forward では、玉の bucket ごとに局面をまとめて処理します。両方の幅が 8 の倍数であれば 4 列ずつ読み込み、FP16 の出力かつ両方の幅が 16 の倍数であれば 8 列ずつ読み込みます。
native backend の optimizer は、Threat の幅が 8 の倍数で FT の幅が 4 の倍数のとき、駒と Threat をそれぞれの幅のまま 1 つの kernel にまとめて更新します。
それ以外の幅のときや cuda-oxide backend を使うときは、処理ごとに分かれた optimizer の kernel を使います。
FT のノルムの集計は、行を分割して GPU で並列に実行します。1 つにまとめた更新では、次の step で使うノルムも同時に集計します。
勾配の集計も、同じ詰めた配置のまま行います。
なお、`--precision-steps` を使う場合は、全幅にしたうえで、この配置が選ばれる option を外す必要があります。

Threat 特徴がなくても、`--ft-i8-clamp` や `--ft-grad-gather-i8` を使う場合、`--ft-update-interval` に 2 以上を指定する場合、FT の出力が FP16 (`--ft-fp16-out`) で `--gpu-fast-paths` と 1 未満の `--ft-grad-keep` を組み合わせる場合 (`--psqt` と `--precision-steps` がないとき)は、同じ配置になります。この場合は駒の行だけで構成され、幅はすべて L です。
これらの option を使わない学習とデータの並びが同じなので、checkpoint やネットワークの形式は変わりません。これらの option を使っていた学習を使わずに再開することも、その逆もできます。

## 学習の高速化

学習を高速化する option やその条件、GPU ごとの gather の選び方については、[学習の高速化](training-speed.ja.md)で説明しています。
部分幅が必要な `--ft-pair-rows` を除き、これらの option は部分幅の Threat、全幅の Threat、Threat 特徴なしのいずれでも使えます。
部分幅を使う場合、`--threat-width` を 16 の倍数にしておけば、すべての option の幅に関する条件を満たせます。

## 量子化ファイルの形式

LayerStack の version は `0x7AF32F21` のままです。整数はすべて little endian です。
header は `LayerStackWeights::write_quantised_header` によって、次の順に書き出されます。

1. version (u32)
2. 従来と同じネットワークの hash (u32)
3. architecture 文字列の byte 数 (u32)
4. architecture 文字列
5. 出力 bucket の数 (u32)
6. 従来と同じ feature transformer の hash (u32)

部分幅を使う場合のみ、architecture 文字列に `,ThreatWidth=T` (T は 10 進の整数) が入ります。その後ろに `,ls_bucket=...` や `,qa=255` が続くこともあります。
幅を表す項目はこれだけで、データ本体には幅の値を書き出しません。
`Threat=<特徴数>` や、省略されることのある `ThreatProfile=<id>` の意味は変わりません。
ファイルを読み込む側は、重みを解釈する前に幅を検証する必要があります。全幅の場合はこの項目を出力しないため、従来と同じ byte 列になります。

データ本体の並び順も従来と同じで、圧縮した FT の bias、圧縮した駒の FT の重み、PSQT (使う場合)、Threat の重み、LayerStack の全結合層の順に並びます。
Threat profile の ID が 0 以外の場合は、Threat の重みの直前に u32 で書き出されます。
Threat の重みは非圧縮の符号付き i8 で、特徴ごとに T 列ずつ連続して書き出されます。
倍率は FT の倍率 (`--ft-qa`、既定は 127) と同じで、値は [-127,127] の範囲に収めます。Threat の bias はありません。
全幅の場合は、従来どおり特徴ごとに L 列が書き出されます。

`eval-sfen` は architecture 文字列から `ThreatWidth` を読み取り、同じ列対応を使います。
部分幅のファイルを使うには、この項目と幅を詰めた行を読み込めるエンジンが必要です。

## checkpoint

全幅の raw checkpoint の version は、Ranger・RAdam・AdamW が 11、SGD が 12 です。
部分幅の場合は、Ranger と AdamW が 13、SGD が 14、RAdam が 15 になります。
version 13 の checkpoint から SGD へ momentum を引き継ぐには、作成元が RAdam であることを示す記録が必要です。
部分幅の version では、特徴の hash の直後かつ作成元の run ID の前に、Threat の幅を u64 で 1 つ追加します。header 内のほかの項目や、パラメータの並び順は変わりません。

`--lr-total-steps`、`--adam-bias-correction`、`--qat-warmup-steps`、`--ft-qa 255` のいずれかを使う場合、あるいは玉の仮想行の学習率に既定以外の倍率を指定する場合は、この形式の前に追加の情報が付きます。
その場合、ファイル先頭の version は 16 から 20 のいずれかになり、その後に前述の version が配置の version として入ります。

再開時には幅を検証するため、異なる幅では再開できません。
量子化ファイルから学習を始める場合も、profile と `--threat-width` をファイルに合わせる必要があります。

## 速度の比較方法

どちらの幅でも、内容に偏りのない同じ小規模な PSV と、同じ進行度の係数を使います。PSV は 100 万から 400 万局面ほどで十分で、末尾まで読むと先頭に戻ります。計測時は、GPU を使うほかの処理を止めておきます。

RTX 5090 では、native CUDA のビルド対象を明示します。GPU を検出せずにビルドされた成果物が残っていても、Cargo が作り直します。

```bash
TATARA_CUDA_COMPUTE=120 cargo build -p nnue-trainer --release -j 4
```

ほかの GPU では、`120` をその GPU の compute capability の数値に置き換えます。

次の例では、1 回あたり 384 batch の学習を、幅ごとに 2 回ずつ実行します。factorizer は既定どおり有効です。実行前に、`SHOGI_DATA` に共有データの置き場所を設定してください。checkpoint を上書きしないよう、出力先は毎回新しく作成します。

```bash
set -euo pipefail
psv=/path/to/small.psv
progress=/path/to/progress.bin
mkdir -p "${SHOGI_DATA:?}/runs/tatara"
bench_root=$(mktemp -d "$SHOGI_DATA/runs/tatara/threat-width-bench.XXXXXX")
unset NNUE_TRAIN_STEP_PROFILE
export NNUE_TRAIN_BATCH_PROGRESS_EVERY=0
for repeat in 1 2; do
  for width in full 512; do
    width_args=()
    if [[ "$width" != full ]]; then
      width_args=(--threat-width "$width")
    fi
    target/release/nnue-train \
      --data "$psv" --output "$bench_root/width-$width-run-$repeat" \
      --batch-size 65536 \
      --superbatches 3 --batches-per-superbatch 128 \
      --teacher-shuffle-buffer-mib 0 --optimizer ranger --norm-loss \
      layerstack --progress-coeff "$progress" --layerstack-head split-skip --ft-out 1536 --l1 16 --l2 64 --num-buckets 8 \
      --qat dense --threat-profile full "${width_args[@]}" \
      2>&1 | tee "$bench_root/width-$width-run-$repeat.log"
  done
done
```

比較には superbatch 2 と 3 の `pos/s` を使います。最初の superbatch には、kernel やデータ読み込みの準備が含まれるためです。この値は学習とデータ読み込みにかかった時間から求めたもので、checkpoint の書き込み時間は含みません。結果を示す際は、2 回分の値と GPU の機種を記載してください。

幅が異なると loss も変わるため、loss が一致するかどうかで計算の正しさを確かめることはできません。学習器の変更前後で速度を比べる場合は、変更前と変更後のそれぞれで同じ幅 512 のコマンドを実行します。

部分幅の kernel、optimizer の計算結果の一致、checkpoint からの再開は、速度の比較とは別に GPU 上で確認します。

```bash
cargo test -p nnue-trainer --release -j 4 partial_threat_ -- --test-threads=1
cargo test -p nnue-trainer --release -j 4 fused_ft_optimizer_matches_separate_launches -- --test-threads=1
```

## pin された駒

Cargo の feature `king-features` を有効にして `nnue-trainer` をビルドし、`--threat-profile full` とあわせて `--king-features pins` を指定すると、pin された駒の升も学習できます。

升の行は、視点から見た自分側と相手側で 1 組ずつあります。FT factorizer を使う場合、追加された行は自分側と相手側のそれぞれで 1 組の因子を共有します。Threat の升の因子は、従来の利きの行にのみ使われます。

書き出したネットワークの header には `PinnedPieces=1` が記録され、利用するには対応したエンジンが必要です。既定値は `--king-features off` です。pin の行を持つネットワークを調べたり、checkpoint から書き出したりする場合は、`eval-sfen` と `ckpt-average` も同じ Cargo の feature を有効にしてビルドしてください。
