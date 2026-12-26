[English](held-out-validation.md) | **日本語**

# held-out validation

held-out validation は、重みの更新に一度も使わない局面で loss を測る機能である。SPRT の自己対局を待たずに、過学習や発散（NaN）に気付ける。

既定では、superbatch が終わるたびに、検証用の局面を forward だけで評価する。結果は学習ログに `test_loss` / `test_acc`、`experiment.json` に `test_loss` / `test_accuracy` として記録する。
検証は、次の節の option で検証用の局面を指定したときだけ行う。学習全体の流れは[学習 Quickstart](training-quickstart.ja.md)を参照。

## 使う option

| option | 役割 |
|---|---|
| `--test-tail-positions <N>` | `--data` の末尾の N 局面を検証に使う |
| `--test-data <PATH>` | 別の PSV または HCPE ファイルを検証に使う |
| `--test-positions <K>` | 1 回の検証で評価する局面数の上限。上のどちらと組み合わせてもよい。省略するとすべて評価する |

`--test-tail-positions` と `--test-data` は、どちらか一方だけを指定する。どちらも指定しなければ検証は行わない。

`--test-positions` を省略すると、使える局面をすべて評価する。`--test-data` ならファイル全体、`--test-tail-positions` なら取り分けた末尾の全体が対象になる。指定した場合は、使える局面を先頭から上限まで使う。
どちらの場合も、局面数は 16 の倍数に切り下げる。学習の batch サイズには影響されない。使える局面が 16 に満たないとエラーになる。
`--score-drop-abs` と `--score-clamp-abs` は、学習用の局面と同じように検証用の局面にも適用する。

検証用の局面は起動時に 1 回だけ読み込み、毎回同じ局面を評価する。ホストのメモリには教師のレコードをそのまま置くので、1 局面あたり約 40 バイト（100 万局面で約 40 MB）を使う。特徴への展開は、評価するときに batch ごとに行う。
評価中は、これに加えて展開済みの batch を最大 2 つ保持する（batch サイズ 65536 で約 50 MB、Threat 特徴を使う場合は約 250 MB）。展開には最大で `--threads` 本のスレッドを使う。
局面数に比例して検証の時間も長くなるので、大きな検証用ファイルを使うときは `--test-positions` で上限を決めるとよい。

検証の回数を減らしたいときは `--validation-rate N` を指定する。N superbatch ごとと、最後の superbatch だけで検証するようになり、学習の結果を変えずに時間を短縮できる。
検証しなかった superbatch の `test_loss` / `test_accuracy` は `experiment.json` に記録されない。`best_test_loss` は、検証した superbatch の中での最小値になる。N が 2 以上のときは `params.validation_rate` に記録する。

## どちらの局面を使うか

- **`--test-tail-positions <N>`（推奨）**: `--data` の末尾の N 局面を検証用に取り分ける。レコードの長さを R（PSV は 40、HCPE は 38）とすると、学習は `[0, file_end - N * R)`、検証は `[file_end - N * R, file_end)` の範囲を読む。範囲が重ならないので、取り分けたレコードが学習に使われることはない。検証用のファイルを別に用意したり管理したりする手間もない。学習に使える局面は N だけ減るが、たとえば 10 億局面のうち 100 万局面なら約 0.1% で、影響はほとんどない。
- **`--test-data <path>`**: 検証専用の PSV または HCPE ファイルを使う。拡張子が `.hcpe` なら Apery / dlshogi の 38 バイト形式、`.psv.zst` なら[圧縮 PSV](compressed-teacher.ja.md)、それ以外は 40 バイトの PSV として読む。生成方法や時期が違うなど、`--data` とは独立した局面で検証したいときに使う。検証のためだけに `--data` を 2 つのファイルに分ける利点はない。

## 使用例

末尾の 100 万局面を取り分け、superbatch ごとにすべて評価する例を示す。`SHOGI_DATA` は、[学習 Quickstart](training-quickstart.ja.md#チェックポイントの保存先)の説明に従って設定しておく。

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

`test_loss` は、`train_loss` と同じ loss（sigmoid-MSE または WRM）で計算する。WDL の lambda は、既定では各 superbatch のスケジュールの値を使う。スケジュールの決め方は[学習スケジュール](training-schedule.ja.md#wdl-lambda-スケジュール)を参照。
`--validation-wdl` を指定すると、検証で使う lambda を固定できる。WDL の jitter は学習だけに使い、検証では使わない。

`test_loss` と `train_loss` の差が広がっていくときは、過学習が疑われる。発散して NaN になる場合は、`train_loss` より先に `test_loss` に異常が現れることが多い。

`test_acc` / `test_accuracy` は、ネットワークの出力の符号が対局結果と一致した割合である。引き分けの局面は数えない。loss の値の大きさに左右されないので、loss の設定が違う学習どうしでも比べられる。

## 学習済みのネットワークを調べる

次の option を使うと、学習し直さずに、**学習済みの**ネットワークを上と同じ方法で評価できる。`layerstack` サブコマンドでだけ使える。

| option | 動作 |
|---|---|
| `--eval-only` | `--init-from` または `--resume` の重みを読み込み、検証を 1 回だけ行う。`test_loss` と `test_accuracy` を表示して終了し、学習はしない |
| `--threat-ablate <spec>` | 評価の前に、Threat 特徴のうち指定した分類の重みを 0 にする。`test_loss` がどれだけ増えるかで、その分類の寄与を測る。Threat を使うネットワークと `--init-from` が必要 |
| `--threat-norm-dump` | Threat 特徴の重みの L2 ノルムを、駒の組の分類ごとに表示して終了する。評価は行わず、GPU も使わない。必要なのは `--init-from` だけ |

`--eval-only` にも検証用の局面（`--test-tail-positions` または `--test-data`）が必要である。`--test-positions` を指定する場合は 16 以上にする。`--test-tail-positions` を使うときは `--data` も指定する。`--test-data` を使うときは `--data` は要らない。

`--validation-wdl` を省略すると、WDL の lambda はスケジュールの最後の superbatch の値になる。feature set（`--threat-profile` を含む）、`--ft-out`、`--l1`、`--l2`、`--num-buckets` は、読み込むネットワークに合わせる。`--ft-weight-qat-start-sb` は `--eval-only` と併用できない。

`--threat-ablate` の `<spec>` には次のどれかを指定する。

| spec | 0 にする特徴 |
|---|---|
| `all` | すべて |
| `slider-attacker` | 攻める駒が長い利きを持つもの |
| `step-attacker` | 攻める駒が長い利きを持たないもの |
| `bigslider-attacker` | 攻める駒が大駒のもの |
| `defense` | 利きの元と先の駒が同じ側のもの |
| `attack` | 利きの元と先の駒が違う側のもの |
| `same-class` | 利きの元と先の駒種の分類が同じもの |
| `random:<seed>:<dims>` | `<dims>` 個の特徴を無作為に選ぶ。同じ seed なら同じ特徴になるので、ほかの分類と比べる基準に使える |

`--eval-only` を付けないと、重みを 0 にした後にそのまま**学習**を始める。寄与を測るときは必ず `--eval-only` と一緒に指定する。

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
