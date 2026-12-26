[English](held-out-validation.md) | **日本語**

# held-out validation

held-out validation は、重みの更新に一度も使わない局面で loss を測る機能です。SPRT の自己対局を待たずに、過学習や発散（NaN）に気付けます。

既定では、superbatch が終わるたびに検証用の局面を forward だけで評価し、結果を学習ログに `test_loss` / `test_acc`、`experiment.json` に `test_loss` / `test_accuracy` として記録します。検証は、次のセクションのオプションで検証用の局面を指定した場合にのみ行われます。学習全体の流れは[学習 Quickstart](training-quickstart.ja.md)を参照してください。

## 使用するオプション

| オプション | 役割 |
|---|---|
| `--test-tail-positions <N>` | `--data` の末尾の N 局面を検証用に使用します |
| `--test-data <PATH>` | 別の PSV または HCPE ファイルを検証用に使用します |
| `--test-positions <K>` | 1 回の検証で評価する局面数の上限です。上記どちらのオプションとも併用でき、省略するとすべて評価します |

`--test-tail-positions` と `--test-data` は、どちらか一方だけを指定してください。どちらも指定しない場合、検証は行われません。

`--test-positions` を省略すると、利用可能な局面をすべて評価します（`--test-data` ならファイル全体、`--test-tail-positions` なら取り分けた末尾の全体が対象です）。指定した場合は、利用可能な局面を先頭から上限数まで使用します。
いずれの場合も、局面数は 16 の倍数に切り下げられます。学習の batch サイズには影響されません。また、利用可能な局面が 16 に満たないとエラーになります。
`--score-drop-abs` と `--score-clamp-abs` は、学習用の局面と同様に検証用の局面にも適用されます。

検証用の局面は起動時に 1 回だけ読み込まれ、毎回同じ局面が評価されます。ホストメモリ上には教師レコードをそのまま保持するため、1 局面あたり約 40 バイト（100 万局面で約 40 MB）を使用します。特徴への展開は評価時に batch ごとに行われ、最大で `--threads` 本のスレッドが使われます。
評価中はこれに加えて展開済みの batch を最大 2 つ保持します（batch サイズ 65536 で約 50 MB、Threat 特徴を使う場合は約 250 MB）。
検証にかかる時間は局面数に比例して長くなるため、大きな検証用ファイルを使う場合は `--test-positions` で上限を設定しておくとよいでしょう。

検証の回数を減らしたい場合は `--validation-rate N` を指定します。N superbatch ごとと最後の superbatch でのみ検証が行われるようになり、学習結果を変えずに所要時間を短縮できます。
検証を行わなかった superbatch の `test_loss` / `test_accuracy` は `experiment.json` に記録されません。`best_test_loss` は検証を行った superbatch の中での最小値となり、N が 2 以上の場合は `params.validation_rate` に記録されます。

## 検証用局面の選び方

- **`--test-tail-positions <N>`（推奨）**: `--data` の末尾の N 局面を検証用に取り分けます。レコード長を R（PSV は 40、HCPE は 38）とすると、学習では `[0, file_end - N * R)`、検証では `[file_end - N * R, file_end)` の範囲を読み込みます。範囲が重ならないため、取り分けたレコードが学習に使われることはありません。検証用のファイルを別に用意・管理する手間も省けます。学習に使える局面数は N だけ減りますが、たとえば 10 億局面のうち 100 万局面であれば約 0.1% に過ぎず、影響はほとんどありません。
- **`--test-data <path>`**: 検証専用の PSV または HCPE ファイルを使用します。拡張子が `.hcpe` なら Apery / dlshogi の 38 バイト形式、`.psv.zst` なら[圧縮 PSV](compressed-teacher.ja.md)、それ以外は 40 バイトの PSV として読み込みます。生成方法や時期が異なるなど、`--data` とは独立した局面で検証したい場合に使用してください。検証のためだけに `--data` を 2 つのファイルに分割する利点はありません。

## 使用例

末尾の 100 万局面を取り分け、superbatch ごとにすべて評価する例です。`SHOGI_DATA` は、[学習 Quickstart](training-quickstart.ja.md#チェックポイントの保存先)の説明に従ってあらかじめ設定しておいてください。

```bash
run_name=my-held-out-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"

target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --test-tail-positions 1000000 \
  --output "${run_dir:?}" --net-id "$run_name" \
  --superbatches <N> --threads <N> \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

## 指標の読み方

`test_loss` は、`train_loss` と同じ loss（sigmoid-MSE または WRM）で計算されます。WDL の lambda には、既定では各 superbatch のスケジュール値が使われます（スケジュールの決め方は[学習スケジュール](training-schedule.ja.md#wdl-lambda-スケジュール)を参照してください）。`--validation-wdl` を指定すると、検証で使う lambda を固定できます。なお、WDL の jitter は学習にのみ使われ、検証では使われません。

`test_loss` と `train_loss` の差が広がっていく場合は、過学習が疑われます。発散して NaN になるときは、`train_loss` より先に `test_loss` に異常が現れることが多いです。

`test_acc` / `test_accuracy` は、ネットワークの出力の符号が対局結果と一致した割合で、引き分けの局面は数えません。loss の値の大きさに左右されないため、loss の設定が異なる学習同士でも比較できます。

## 学習済みネットワークの評価・分析

以下のオプションを使うと、学習し直さずに**学習済みの**ネットワークをこれまでと同じ方法で評価できます。これらのオプションは `layerstack` サブコマンドでのみ使用できます。

| オプション | 動作 |
|---|---|
| `--eval-only` | `--init-from` または `--resume` の重みを読み込み、検証を 1 回だけ行います。`test_loss` と `test_accuracy` を表示して終了し、学習は行いません |
| `--threat-ablate <spec>` | 評価前に Threat 特徴のうち指定した分類の重みを 0 にし、`test_loss` がどれだけ増えるかでその分類の寄与を測ります。Threat を使うネットワークと `--init-from` が必要です |
| `--threat-norm-dump` | Threat 特徴の重みの L2 ノルムを駒の組の分類ごとに表示して終了します。評価は行わず、GPU も使いません。必要なのは `--init-from` だけです |

`--eval-only` を使う場合も、検証用の局面（`--test-tail-positions` または `--test-data`）の指定が必要です。`--test-positions` を指定する場合は 16 以上にしてください。また、`--test-tail-positions` を使うときは `--data` も併せて指定する必要がありますが、`--test-data` を使うときは `--data` は不要です。

`--validation-wdl` を省略すると、WDL の lambda にはスケジュールの最後の superbatch の値が使われます。feature set（`--threat-profile` を含む）、`--ft-out`、`--l1`、`--l2`、`--num-buckets` は読み込むネットワークに合わせて指定してください。なお、`--ft-weight-qat-start-sb` は `--eval-only` と併用できません。

`--threat-ablate` の `<spec>` には、次のいずれかを指定します。

| spec | 0 にする特徴 |
|---|---|
| `all` | すべて |
| `slider-attacker` | 攻める駒が長い利きを持つもの |
| `step-attacker` | 攻める駒が長い利きを持たないもの |
| `bigslider-attacker` | 攻める駒が大駒のもの |
| `defense` | 利きの元と先の駒が同じ側のもの |
| `attack` | 利きの元と先の駒が違う側のもの |
| `same-class` | 利きの元と先の駒種の分類が同じもの |
| `random:<seed>:<dims>` | 無作為に選んだ `<dims>` 個の特徴（同じ seed なら同じ特徴になるため、ほかの分類と比べる基準に使えます） |

`--eval-only` を付けないと、重みを 0 にしたあとそのまま**学習**が始まってしまいます。寄与を測るときは、必ず `--eval-only` と一緒に指定してください。

```bash
# 長い利きを持つ駒が攻める Threat 特徴の寄与: 0 にする前と後の held-out loss を比べる。
target/release/nnue-train --init-from <threat.bin> --eval-only \
  --data <psv> --test-tail-positions 1000000 --test-positions 100000 \
  layerstack --threat-profile <profile> --progress-coeff <progress.bin>

target/release/nnue-train --init-from <threat.bin> --eval-only --threat-ablate slider-attacker \
  --data <psv> --test-tail-positions 1000000 --test-positions 100000 \
  layerstack --threat-profile <profile> --progress-coeff <progress.bin>

# Threat 特徴のどの分類に重みが大きく割り当てられたかを表示する（GPU も検証用データも不要）。
target/release/nnue-train --init-from <threat.bin> --threat-norm-dump \
  layerstack --threat-profile <profile>
```
