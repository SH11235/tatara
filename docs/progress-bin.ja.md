[English](progress-bin.md) | **日本語**

# 局面の進行度で分ける bucket: `progress.bin` の用意

`layerstack` アーキテクチャは、各局面を N 個の bucket のどれかに振り分ける。既定の bucket の決め方
(`progresskpabs`) と `progresskpabsq16` では、局面の進行度で bucket を選ぶ。`progress.bin` は、局面が 1 局の中で
どこまで進んでいるかを推定するための KP-abs 係数である。このページでは、`progress.bin` を学習する方法と、
できた係数で局面がどう分かれるかを確かめる方法を説明する。

bucket を持たない `simple` アーキテクチャと、別の規則で bucket を選ぶ `kingrank9` と `spec` では、
`progress.bin` は要らない。学習全体の流れは[学習 Quickstart](training-quickstart.ja.md) を参照。

進行度を学習して出力の bucket に割り当てる考え方は、
[nodchip 氏の記事](https://nodchip.hatenablog.com/entry/2026/02/04/000000)に基づく。

## progress.bin の生成

進行度の係数は `progress-kpabs-train` で学習する。GPU を使うので、学習器と同じ環境が必要になる
([セットアップ](setup.ja.md))。

> **データはシャッフルしない。** `--data` には**対局が連続した** PSV を渡す。局面が対局の順に並び、1 局の後に
> 次の対局が続くファイルである。`progress-kpabs-train` は、`game_ply` が増えなくなったところを次の対局の始まりと
> みなして 1 局ずつ読み、各局面に、その対局の中での相対的な位置をラベルとして付ける。シャッフルした PSV では
> 対局の境界が分からなくなり、ラベルが意味を持たないので、正しい係数を学習できない。NNUE の学習 (`nnue-train`)
> は逆に、一般にシャッフルした PSV の方がよい。同じファイルを両方に使わないこと。

入力は非圧縮の PSV に限る。`.psv.zst` は読めない。複数のファイルはカンマで区切って渡す。

次の例は、[学習 Quickstart](training-quickstart.ja.md#チェックポイントの保存先) と同じデータの置き方を使っている。

```bash
cargo build --release -p progress-kpabs-train

progress_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/my-progress-run"
mkdir -p -- "$progress_dir"

target/release/progress-kpabs-train \
  --data <path/to/consecutive-psv.bin> \
  --output "${progress_dir:?}/progress.bin" \
  --games-per-step 1024 --epochs 5
```

`--epochs` には epoch の総数を指定する (既定は 1)。epoch が終わるたびに、`--output` と同じ場所に checkpoint
`progress.e<N>.bin` を書く。最後の epoch の結果は `--output` にも書く。

### epoch の選び方

どの epoch の出力を使うかは、試しながら決めることになる。`progress.bin` は bucket の割り当てを決めるだけで、
NNUE の学習がどう収束するかとは関係がないので、必要な epoch 数はデータによって変わる。

選ぶ目安が欲しいときは `--val-fraction <f>` (0〜0.5、例: `0.05`) を付ける。指定した割合に近い数の対局を検証用に
取り分け、各 epoch の終わりにその loss (`val_loss`) を表示する。データは対局の順に並べておく必要があるので、
シャッフルはせず、入力の順で N 局ごとに 1 局を検証に回す。epoch ごとにデータを読む回数が 1 回増える。

`val_loss` は異常が無いかを確かめ、epoch を選ぶための目安であり、品質を正確に表す指標ではない。

- 進行度のモデルは、特徴ごとの重みを足して sigmoid に通すだけの単純なものなので、過学習しにくい。
  `train_loss` と `val_loss` の差は小さいのが普通で、差がはっきり広がっていくときに注意する。
- 本来の目的は局面をうまく bucket に分けることで、平均二乗誤差はその近似でしかない。`val_loss` が最小の epoch に
  こだわらず、下がり方が落ち着いた epoch を選ぶ。
- 最終的な `progress.bin` の良し悪しは、それを使って学習した LayerStack NNUE の棋力で判断する。

## bucket の分布の確認

`progress-bucket-survey` は、PSV の局面が各 bucket に入る割合を調べる。CPU だけで動く。これも入力は非圧縮の PSV に
限る。

```bash
cargo build --release -p progress-bucket-survey
target/release/progress-bucket-survey \
  --data teacher.psv --progress "${progress_dir:?}/progress.bin" --num-buckets 8 \
  --compare-bucket-spec 'ownking:4/7+oppking:4/7' --samples 200000
```

bucket の決め方は、次のどちらかで指定する。

- `--progress <progress.bin>`。bucket 数が 8 でなければ `--num-buckets` も付ける
- `--bucket-spec <spec>`

別の決め方とのクロス集計が欲しいときは、`--compare-bucket-spec` か `--compare-progress` を加える。
`--compare-progress` の bucket 数が 8 でなければ `--compare-num-buckets` も付ける。表の各セルは、調べた局面全体に
対する割合 (%) を表す。

| オプション | 既定値 | 意味 |
|---|---|---|
| `--data` | 必須 | PSV ファイル。複数あるときは繰り返して指定するか、カンマで区切る |
| `--samples` | 50000 | 調べる局面の総数。ファイルの大きさに応じて割り振る |
| `--chunks` | 32 | 1 ファイルの中で等間隔に読む箇所の数。`1` にすると `--offset` の位置から続けて読む |
| `--stride` | 1 | 各箇所の中で N 局面ごとに 1 局面を読む |
| `--offset` | 0 | 各ファイルの先頭で読み飛ばす局面数 |
| `--per-pack` | off | ファイルごとの表も出す |
| `--tsv` | off | 件数と割合をタブ区切りで出す |

割り振りが 1 局面だけのファイルでは、対象になる範囲の中央を読む。TSV では、行、列、全体の合計を `all` で表す。
`scope` 列は、ファイルごとの行では `pack`、全ファイルをまとめた行では `aggregate` になる。

納得のいく `progress.bin` ができたら、`layerstack` の net を学習するときに `nnue-train` の `--progress-coeff` に渡す
([学習 Quickstart](training-quickstart.ja.md) を参照)。
