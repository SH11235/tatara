[English](partial-threat-width.md) | **日本語**

# Threat の部分幅

LayerStack の学習では、駒の FT (feature transformer) の幅を保ったまま、Threat の行の列数だけを減らせます。

```text
nnue-train --data /path/to/train.psv --output /path/to/run layerstack --layerstack-head split-skip --ft-out 1536 --threat-profile full --threat-width 512
```

学習データ、出力先、スケジュールなどの option は、通常の学習と同じように指定します。
`--threat-width` は `layerstack` の option で、Threat profile の指定が必要です。`--ft-out` 以下の正の偶数を指定できます。
省略すると FT の出力と同じ幅 (全幅) になります。全幅を明示した場合も、学習時の配置と出力ファイルは省略した場合と同じです。
部分幅は `experiment.json` の `params.threat_width` に記録されます。全幅の場合、この項目はありません。

`--threat-square-factorize`、`--king-region-factorize`、`--king-relative-factorize`、`--ft-i8-clamp`、`--ft-grad-gather-i8`、2 以上の `--ft-update-interval` を使う場合は、全幅でも後述の[詰めた配置](#学習時の重みの配置)を使います。ファイルの形式は変わりません。

## 互いの利きの片方を省く

2 つの駒が互いに利きを付けている場合、Threat は通常、向きごとに 1 つずつ特徴を有効にします。
次の profile は片方だけを残すので、有効になる特徴が少なくなります。

| `--threat-profile` | Profile ID | Threat の入力数 | 違い |
| --- | --- | --- | --- |
| `full-symdedup` | 4 | 216,720 | 種類の違う駒どうしで、片方の向きを省く |
| `center-symdedup` | 5 | 216,720 | 同じ種類の駒どうしでも、盤の中央に近い駒からの利きを省く |
| `compact-symdedup` | 6 | 198,288 | 有効になる特徴は `center-symdedup` と同じ。有効になることのない入力の行を除く |
| `compact-direct` | 7 | 198,288 | `compact-symdedup` と同じ表を使い、玉の位置による Threat の升の左右反転をしない |

同じ種類の駒どうしでは、中央からの距離を筋、段の順に比べます。どちらも等しい場合は、両方の向きを残します。
種類の違う駒どうしでは、距離に関係なく必ず片方を省きます。
入力数が同じでも、異なる profile の間で重みを移すことはできません。エンジンも、同じ profile ID に対応したものを使ってください。

## 守られている駒への利きを分ける

`--threat-profile cross-side` では、`--threat-defended` を指定できます。
対象の利きは変えずに、96,320 行を 2 つの区分に分けます。
現在の盤面で、利きを付けられた駒と同じ側の駒 (玉を含む) がその升に利いていれば、両視点とも Threat 内の番号に 96,320 を足します。
駒の特徴と、有効になる特徴の数は変わりません。学習時だけに使う Threat の因子は、区分ごとに持ちます。

書き出したファイルの architecture 文字列には、`Threat=192640`、`ThreatProfile=10`、`ThreatDefended=1` が入ります。
特徴の hash は、CrossSide の hash と、`threat-defended` の FNV-1a 32 bit hash の XOR です。
データの並びは従来と同じで、Threat の行が 192,640 行になります。指定しない場合、CrossSide の header と行の配置は変わりません。
この指定は、`experiment.json` の `params.threat_defended` に記録されます。
学習や評価で重みを読み込むときは、ファイルと同じ指定にしてください。

## 学習時の重みの配置

FT の出力幅を L、Threat の幅を T とします。部分幅の Threat の列 j は、j < T/2 なら FT の列 j に、それ以外なら L/2 + j - T/2 に対応します。
つまり、pairwise の前半と後半のそれぞれで、先頭の T/2 列に Threat の値が入ります。
駒の行と FT の bias の幅は L のままです。特徴の番号、Threat profile、量子化の倍率、PSQT の動作は変わりません。

学習時の行列は、`[駒の実際の行 × L, Threat の実際の行 × T, 駒の仮想行 × L, Threat の仮想行 × T]` の順に詰めて並べます。
仮想行があるのは、FT factorizer を使う場合だけです。
Threat の仮想行には、駒の組ごとの行が入ります。`--threat-square-factorize` を使う場合は、その後に升の行が続きます
([学習スケジュール](training-schedule.ja.md#threat-の升の因子--threat-square-factorize)を参照)。
`--king-region-factorize` を使う場合は、Threat の仮想行の後に、玉の位置ごとの駒の行が全幅で続きます。
optimizer の moment と lookahead の重みも、同じ配置です。

forward では、factorizer の仮想行を足し込んだ重みを、同じ詰めた配置のキャッシュから読みます。足し込みは、optimizer の更新後と checkpoint の読み込み後に 1 回ずつ行います。
重みを FP16 にする場合、native backend のキャッシュは FP16 で、`--ft-i8-clamp` を使うと int8 になります。cuda-oxide backend では、FP16 に丸めた値を FP32 で持ちます。
FP16 の出力と optimizer の状態にも対応しています。

native の forward は、玉の bucket ごとに局面をまとめ、両方の幅が 8 の倍数なら 4 列ずつ読みます。FP16 の出力で両方の幅が 16 の倍数なら、8 列ずつ読みます。
Threat の幅が 8 の倍数で FT の幅が 4 の倍数なら、native の optimizer は、駒と Threat をそれぞれの幅のまま、まとめた 1 つの kernel で更新します。
それ以外の幅と cuda-oxide backend では、処理ごとに分かれた optimizer の kernel を使います。
FT のノルムの集計は、行を分けて GPU で並列に行います。まとめた更新では、次の step で使うノルムも同時に集計します。
勾配の集計も、同じ詰めた配置で行います。
`--precision-steps` を使うには、全幅にし、この配置を選ぶ option を外す必要があります。

Threat 特徴がない場合も、`--ft-i8-clamp`、`--ft-grad-gather-i8`、2 以上の `--ft-update-interval` を使うと、同じ配置になります。このときは駒の行だけで、幅はすべて L です。
これらを使わない学習と並びが同じなので、checkpoint とネットワークの形式は変わりません。使っていた学習を使わずに再開することも、その逆もできます。

## 学習の速さ

学習を速くする option とその条件、GPU ごとの gather の選び方は、[学習の高速化](training-speed.ja.md)で説明しています。
部分幅が必要な `--ft-pair-rows` を除き、部分幅の Threat、全幅の Threat、Threat 特徴なしのどれでも使えます。
部分幅の `--threat-width` を 16 の倍数にすれば、すべての option の幅の条件を満たします。

## 量子化したファイルの形式

LayerStack の version は `0x7AF32F21` のままです。整数はすべて little endian です。
header を書く関数は `LayerStackWeights::write_quantised_header` で、次の順に書きます。

1. version (u32)
2. 従来と同じネットワークの hash (u32)
3. architecture 文字列の byte 数 (u32)
4. architecture 文字列
5. 出力 bucket の数 (u32)
6. 従来と同じ feature transformer の hash (u32)

部分幅の場合だけ、architecture 文字列に `,ThreatWidth=T` が入ります。T は 10 進の整数です。その後に `,ls_bucket=...` や `,qa=255` が続くことがあります。
幅を表す項目はこれだけで、データ本体には幅の値を書きません。
`Threat=<特徴数>` と、省略されることのある `ThreatProfile=<id>` の意味は変わりません。
ファイルを読む側は、重みを解釈する前に幅を検査する必要があります。全幅の場合はこの項目を書かず、従来と同じ byte 列になります。

データ本体の順序も従来と同じです。圧縮した FT の bias、圧縮した駒の FT の重み、PSQT (使う場合)、Threat の重み、LayerStack の全結合層の順に並びます。
Threat profile の ID が 0 以外なら、Threat の重みの直前に u32 で書きます。
Threat の重みは圧縮しない符号付き i8 で、特徴ごとに T 列を続けて書きます。
倍率は FT の倍率 (`--ft-qa`、既定は 127) と同じで、値は [-127,127] に収めます。Threat の bias はありません。
全幅の場合は、従来どおり特徴ごとに L 列を書きます。

`eval-sfen` は architecture 文字列から `ThreatWidth` を読み取り、同じ列の対応を使います。
部分幅のファイルを使うには、この項目と幅を詰めた行を読めるエンジンが必要です。

## checkpoint

全幅の raw checkpoint の version は、Ranger、RAdam、AdamW が 11、SGD が 12 です。
部分幅の場合は、Ranger と AdamW が 13、SGD が 14、RAdam が 15 です。
version 13 の checkpoint から SGD へ momentum を引き継ぐには、作成元が RAdam だと分かる記録が必要です。
部分幅の version では、特徴の hash の直後、作成元の run ID の前に、Threat の幅を u64 で 1 つ追加します。header のほかの項目と、パラメータの並びは変わりません。

`--lr-total-steps`、`--adam-bias-correction`、`--qat-warmup-steps`、`--ft-qa 255`、既定以外の玉の仮想行の学習率の倍率を使うと、この形式の前に追加の情報が付きます。
その場合、ファイルの先頭の version は 16 から 20 になり、続けて上の version が配置の version として入ります。

再開時には幅を検査し、異なる幅では再開できません。
量子化したファイルから学習を始める場合も、profile と `--threat-width` をファイルに合わせる必要があります。

## 速さの比べ方

両方の幅で、内容に偏りのない同じ小さな PSV と、同じ進行度の係数を使います。PSV は 100 万から 400 万局面ほどで十分です。末尾まで読むと先頭に戻ります。
ほかに GPU を使う処理は止めておきます。
RTX 5090 では、native CUDA のビルド対象を明示します。GPU を検出せずにビルドした成果物が残っていても、Cargo が作り直します。

```bash
TATARA_CUDA_COMPUTE=120 cargo build -p nnue-trainer --release -j 4
```

ほかの GPU では、`120` をその GPU の compute capability の数値に置き換えます。

次の例では、1 回に 384 batch の学習を、幅ごとに 2 回ずつ行います。factorizer は既定どおり有効です。
実行する前に、`SHOGI_DATA` に共有データの置き場所を設定してください。checkpoint を上書きしないように、出力先は毎回新しく作ります。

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

superbatch 2 と 3 の `pos/s` を比べます。最初の superbatch には、kernel とデータの読み込みの準備が入ります。
この値は、学習とデータの読み込みの時間から求めたもので、checkpoint の書き込みは含みません。
結果を示すときは、2 回の値と GPU の機種を書いてください。
幅が違えば loss も違うので、loss が一致するかどうかで計算の正しさは確かめられません。
学習器の変更前後の速さを比べる場合は、それぞれの版で同じ幅 512 のコマンドを実行します。

部分幅の kernel、optimizer の計算の一致、checkpoint からの再開は、速さとは別に GPU で確かめます。

```bash
cargo test -p nnue-trainer --release -j 4 partial_threat_ -- --test-threads=1
cargo test -p nnue-trainer --release -j 4 fused_ft_optimizer_matches_separate_launches -- --test-threads=1
```

## pin された駒

Cargo の feature `king-features` を付けて `nnue-trainer` をビルドし、`--threat-profile full` と一緒に `--king-features pins` を指定すると、pin された駒の升も学習できます。
升の行は、視点から見た自分側と相手側で 1 組ずつあります。FT factorizer を使う場合、追加した行は、側ごとに 1 つの組の因子を共有します。
Threat の升の因子は、従来の利きの行だけに使います。
書き出したネットワークの header には `PinnedPieces=1` が入り、対応するエンジンが必要です。既定は `--king-features off` です。
pin の行を持つネットワークを調べたり、checkpoint から書き出したりする場合は、`eval-sfen` と `ckpt-average` も同じ Cargo の feature を付けてビルドしてください。
