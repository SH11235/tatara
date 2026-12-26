[English](progress-bin.md) | **日本語**

# 局面の進行度による bucket 分け: `progress.bin` の用意

`layerstack` アーキテクチャでは、各局面を N 個の bucket のいずれかに振り分けます。既定の方式（`progresskpabs`）や `progresskpabsq16` では、局面の進行度に応じて bucket を選びます。`progress.bin` は、ある局面が 1 局の中でどこまで進んでいるかを推定するための KP-abs 係数です。このページでは、`progress.bin` の学習方法と、作成した係数によって局面がどのように振り分けられるかを確認する方法を説明します。

bucket を持たない `simple` アーキテクチャや、別の規則で bucket を選ぶ `kingrank9`・`spec` では、`progress.bin` は不要です。学習全体の流れについては、[学習 Quickstart](training-quickstart.ja.md) を参照してください。

進行度を学習して出力の bucket に割り当てる考え方は、[nodchip 氏の記事](https://nodchip.hatenablog.com/entry/2026/02/04/000000)に基づいています。

## progress.bin の生成

進行度の係数は `progress-kpabs-train` で学習します。GPU を使用するため、学習器と同じ環境が必要です（[セットアップ](setup.ja.md)）。

> **データはシャッフルしないでください。** `--data` には**対局が連続した** PSV を渡します。これは、局面が対局順に並び、1 局のすぐ後ろに次の対局が続くファイルです。`progress-kpabs-train` は `game_ply` が増加しなくなった地点を次の対局の開始とみなして 1 局ずつ読み込み、各局面にその対局内での相対的な位置をラベルとして付けます。シャッフルした PSV では対局の境界が判別できず、ラベルが意味をなさなくなるため、正しい係数を学習できません。一方、NNUE の学習（`nnue-train`）では一般にシャッフルした PSV を使う方がよいため、同じファイルを両方に使わないでください。

入力できるのは非圧縮の PSV のみで、`.psv.zst` は読み込めません。複数のファイルを指定する場合はカンマで区切って渡します。

次の例では、[学習 Quickstart](training-quickstart.ja.md#チェックポイントの保存先) と同じデータ配置を使っています。

```bash
cargo build --release -p progress-kpabs-train

progress_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/my-progress-run"
mkdir -p -- "$progress_dir"

target/release/progress-kpabs-train \
  --data <path/to/consecutive-psv.bin> \
  --output "${progress_dir:?}/progress.bin" \
  --games-per-step 1024 --epochs 5
```

`--epochs` には epoch の総数を指定します（既定値は 1）。各 epoch が終わるたびに、`--output` と同じ場所に checkpoint `progress.e<N>.bin` を書き出します。最後の epoch の結果は、`--output` にも書き出します。

### epoch の選び方

どの epoch の出力を使うかは、試しながら決めることになります。`progress.bin` は bucket の割り当てを決めるためのものであり、NNUE の学習の収束とは関係がないため、必要な epoch 数はデータによって異なります。

判断の目安が欲しい場合は、`--val-fraction <f>`（0〜0.5、例: `0.05`）を指定します。指定した割合に近い数の対局を検証用に取り分け、各 epoch の終了時にその loss（`val_loss`）を表示します。データは対局順に並んでいる必要があるためシャッフルは行わず、入力の順で N 局ごとに 1 局を検証用に回します。なお、このオプションを指定すると、epoch ごとにデータを読み込む回数が 1 回増えます。

`val_loss` は異常がないかを確認し、epoch を選ぶための目安であり、品質を正確に表す指標ではありません。

- 進行度のモデルは、特徴ごとの重みを足し合わせて sigmoid に通すだけの単純な構造のため、過学習しにくくなっています。通常、`train_loss` と `val_loss` の差は小さく保たれるため、差がはっきり開いていく場合に注意してください。
- 本来の目的は局面を適切に bucket へ分けることであり、平均二乗誤差はその近似にすぎません。`val_loss` が最小になる epoch にこだわらず、下がり方が落ち着いた epoch を選んでください。
- 最終的な `progress.bin` の良し悪しは、それを使って学習した LayerStack NNUE の棋力で判断します。

## bucket 分布の確認

`progress-bucket-survey` を使うと、PSV の局面が各 bucket に振り分けられる割合を調べられます。CPU のみで動作します。こちらも入力は非圧縮の PSV に限られます。

```bash
cargo build --release -p progress-bucket-survey
target/release/progress-bucket-survey \
  --data teacher.psv --progress "${progress_dir:?}/progress.bin" --num-buckets 8 \
  --compare-bucket-spec 'ownking:4/7+oppking:4/7' --samples 200000
```

bucket の分け方は、次のいずれかで指定します。

- `--progress <progress.bin>`（bucket 数が 8 でない場合は `--num-buckets` も指定）
- `--bucket-spec <spec>`

別の分け方とクロス集計したい場合は、`--compare-bucket-spec` または `--compare-progress` を追加します。`--compare-progress` を指定した場合で bucket 数が 8 でないときは、`--compare-num-buckets` も指定します。表の各セルは、調査した全局面に対する割合（%）を表します。

| オプション | 既定値 | 意味 |
|---|---|---|
| `--data` | 必須 | PSV ファイル。複数ある場合は繰り返し指定するか、カンマで区切る |
| `--samples` | 50000 | 調べる局面の総数。ファイルサイズに応じて割り振る |
| `--chunks` | 32 | 1 ファイル内で等間隔に読み込む箇所の数。`1` にすると `--offset` の位置から連続して読み込む |
| `--stride` | 1 | 各箇所の中で N 局面ごとに 1 局面を読み込む |
| `--offset` | 0 | 各ファイルの先頭で読み飛ばす局面数 |
| `--per-pack` | off | ファイルごとの表も出力 |
| `--tsv` | off | 件数と割合をタブ区切りで出力 |

割り当てが 1 局面だけのファイルでは、対象範囲の中央を読み込みます。TSV では、行・列・全体の合計を `all` で表します。また、`scope` 列はファイルごとの行が `pack`、全ファイルをまとめた行が `aggregate` になります。

納得のいく `progress.bin` ができたら、`layerstack` の net を学習するときに `nnue-train` の `--progress-coeff` へ渡します（[学習 Quickstart](training-quickstart.ja.md) を参照）。
