[English](net-to-yaneuraou.md) | **日本語**

# tatara と YaneuraOu の LayerStack ネットワークの変換

LayerStack のネットワークを tatara と YaneuraOu SFNN の間で変換するツールは 2 つある。

- `net_to_yo`: tatara → YaneuraOu
- `net_from_yo`: YaneuraOu → tatara

どちらも、特徴の種類と、FT や隠れ層の大きさを入力ファイルのアーキテクチャ文字列から読み取るので、指定する必要はない。ただし、bucket の選び方は自分で指定する（[bucket の選び方](#bucket-の選び方)を参照）。
このページでは、2 つのツールに共通する内容を説明する。`net_from_yo` がエラーにする入力の詳細は、[YaneuraOu SFNN から tatara への変換](net-from-yaneuraou.ja.md)を参照。

## `net_to_yo`: tatara → YaneuraOu

tatara の LayerStack の `.bin` を、YaneuraOu の SFNN 評価関数ファイルに変換する。出力先には、入力とは別のパスを指定する。

```bash
cargo run --release -p net-to-yo -- \
  --input /path/to/tatara.bin \
  --output /path/to/eval/nn.bin \
  --assume-kingrank9   # progresskpabs で学習したネットワークでは --assume-progresskpabs
```

## `nnue-train` から YaneuraOu 形式で直接書き出す

LayerStack を KingRank9 で学習する場合は、推論用の checkpoint を最初から YaneuraOu SFNN の形式で書き出せる。同じ重みを tatara の `.bin` に書き出してから `net_to_yo` で変換した場合と、バイト単位で同じファイルになる。

```bash
cargo run --release -p nnue-trainer -- \
  --data /path/to/training.psv \
  --output /path/to/checkpoints \
  --output-format yaneuraou \
  layerstack --layerstack-head split-skip \
  --bucket-mode kingrank9
```

`--output-format` の既定値は `tatara` である。`yaneuraou` を指定できるのは、head が SplitSkip、bucket mode が KingRank9、FT scale が 127 で、追加の機能を使わない LayerStack だけである。ほかの bucket mode、simple、DenseConcat、PSQT、Threat、EffectBucket、`--ft-qa 255` ではエラーになる。
bucket mode は学習の設定から分かるので、ここでは `--assume-kingrank9` は要らない。

`progresskpabs` で学習したネットワークは、tatara の `.bin` で書き出し、`net_to_yo --assume-progresskpabs` で変換する。

## `net_from_yo`: YaneuraOu → tatara

`net_to_yo` とは逆に、YaneuraOu の SFNN 評価関数ファイルを、tatara の量子化した LayerStack の `.bin` に変換する。ほかの学習器が YaneuraOu 形式で書き出した SFNN のネットワークを、tatara や rshogi で読み込んで評価や対局に使うときに利用する。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/eval/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # 進行度で bucket を選ぶネットワークでは --assume-progresskpabs
```

特徴の種類と層の大きさは、アーキテクチャ文字列（`ModelType=SFNNWithoutPsqt;Features=<name>…`）から読み取る。既定の名前 `SFNN-1536-V2` と、生成された名前のどちらにも対応する。
`SFNNWithoutPsqt` でない（PSQT がある）、`Features` が知らない名前である、`LayerStack` の数がネットワーク名の末尾と合わない、のどれかに当てはまる入力はエラーにする。FT のデータの先頭に `_` が付いた形式（`_COMPRESSED_LEB128`）も読める。全結合層の重みを 32 の倍数に揃えるための余分な列は取り除く。

2 つのツールは、同じ規則で量子化とデータの並べ替えを行う。そのため、現在の形式で `fv_scale=28` の `.bin` なら、`net_to_yo` で変換してから `net_from_yo` で戻すと、元のファイルとバイト単位で一致する。次の `.bin` では一致しない。

- `fv_scale` がないか、28 以外の値のもの。YaneuraOu SFNN の形式にはこの値を保存する場所がなく、`net_from_yo` は `fv_scale=28` を書くためである。
- 古い version のヘッダを持つもの。戻したファイルには現在のヘッダを書くためである。

## bucket の選び方

bucket をどのように選ぶネットワークなのかは、tatara の `.bin` には記録されておらず、YaneuraOu SFNN のファイルの名前だけでも決められない。学習で使った `--bucket-mode` に合わせて、次のどちらか一方を必ず指定する。

| 学習時の `--bucket-mode` | 指定する option | YaneuraOu のネットワーク名 | LayerStack の数 |
|---|---|---|---|
| `kingrank9` | `--assume-kingrank9` | `SFNN-1536` / `SFNN_<key>_<ft>_<h1>_<h2>_K3K3` | 9 |
| `progresskpabs` | `--assume-progresskpabs` | `SFNN_<key>_<ft>_<h1>_<h2>_PROGRESS<N>`（N = 1 では末尾なし） | N（1〜9） |

### 進行度で bucket を選ぶネットワークを YaneuraOu で使う

学習に使った進行度の係数（`progress.bin`、[用意の方法](progress-bin.ja.md)）を `nn.bin` と同じディレクトリに置き、`YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>_progress<N>` でビルドする。

YaneuraOu のアーキテクチャ生成器が対応する進行度の bucket 数は 2、3、4、8、16、32 である。tatara は 1〜64 個の bucket で学習でき、`net_to_yo` は 1〜9 個に対応する。したがって、生成器の進行度用のビルドで使えるのは 2、3、4、8 個のものになる。N = 1 のネットワークは、末尾のない `YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>`（LayerStack が 1 つ）で使い、`progress.bin` は要らない。

進行度の計算方法は YaneuraOu のビルドによって違い、f32 で計算するものと、係数と閾値を 65536 倍した整数で計算するものがある。整数で計算するビルドでは、bucket の境界にごく近い局面で、tatara の f32 の計算と違う bucket を選ぶことがある。

### 進行度を使う 9 stack のファイル

`_progress<N>` のビルドはちょうど N 個の stack を読み、それより多いファイルは読み込みに失敗する。一方、YaneuraOu の派生実装の中には、`_K3K3` という名前の 9 stack のファイルを読み、先頭の N 個から進行度で選ぶものもある。`net_from_yo --assume-progresskpabs` はこのファイルにも対応し、9 bucket の `.bin` として書き出す。

元の進行度の bucket 数 N は、どちらのファイルにも記録されていない。tatara の評価や学習のツールは、保存された bucket 数（9）で進行度を等分する。そのため、N が 9 より小さいネットワークでは元のビルドと違う bucket を選び、元の評価を再現できない。
rshogi では、`LS_PROGRESS_BUCKETS=<N>` で保存された数より少ない bucket 数を指定でき、`LS_BUCKET_MODE=progresskpabsq16` で整数による進行度の計算を選べる。

## 対応する特徴と層の大きさ

tatara の 5 種類の特徴は、YaneuraOu SFNN の特徴と同じ Apery-BonaPiece の番号の付け方を使っている。そのため、重みを並べ替えずにそのまま移せる。

| tatara の特徴 | YaneuraOu の特徴 | `nnue_arch_gen.py` のキー |
|---|---|---|
| `HalfKp` | `HalfKP(Friend)` | `halfkp` |
| `HalfKaSplit` | `HalfKA1(Friend)` | `halfka1` |
| `HalfKaMerged` | `HalfKA2(Friend)` | `halfka2` |
| `HalfKaHmSplit` | `HalfKA_hm1(Friend)` | `halfkahm1` |
| `HalfKaHmMerged` | `HalfKA_hm2(Friend)` | `halfkahm2` |

FT の出力（`ft_out`）は 32 の倍数で 8192 以下、L1 の出力（`l1_out`）と L2 の出力（`l2_out`）は 4096 以下に対応する。YaneuraOu は同じ構成でビルドする。名前は `YANEURAOU_ENGINE_SFNN_<key>_<ft_out>_<l1_out-1>_<l2_out>_k3k3` で、進行度を使う場合は末尾を `_progress<N>` にする。
KingRank9 で `HalfKaHmMerged` 1536-16-32 のネットワークだけは、YaneuraOu の既定の名前 `SFNN-1536` で書き出す。それ以外は、生成器と同じ名前を大文字で書く。

YaneuraOu は `DISTINGUISH_GOLDS` を無効（既定）にしてビルドする。有効にすると、成駒を別の種類の駒として扱って特徴の次元が変わるため、番号が合わなくなる。

## YaneuraOu 形式に変換できないネットワーク

次の `.bin` は YaneuraOu SFNN で表せないので、`net_to_yo` がエラーにする。

- PSQT、Threat、EffectBucket を使うネットワーク
- head が DenseConcat のネットワーク
- FT scale が 255（`qa=255`）のネットワーク
- `--bucket-mode spec` で学習したネットワーク（`ls_bucket=...`）
- bucket の数が合わないもの。`--assume-kingrank9` では 9、`--assume-progresskpabs` では 1〜9 でなければならない

## ファイル形式

YaneuraOu の SFNNwoPSQT の読み込み処理は、4 つのハッシュ（version、top-level、feature-transformer、network）を調べる。どれも特徴の種類や層の大きさによらない固定の値で、`net_to_yo` もその値を書く。version 以外の不一致は YaneuraOu では警告になるだけだが、既存の YaneuraOu のファイルとバイト単位で一致する値を書いている。

FT の bias と重みは、それぞれ 1 つの signed LEB128 のデータとして保存する。全結合層は、bias を little-endian の i32 で保存し、続けて i8 の重みを行ごとに並べる。各行は 32 の倍数になるように 0 で埋める。
YaneuraOu は全結合層と FT の重みを読み込むときに SIMD 用の順番へ並べ替えるので、ファイルには並べ替える前の順番で保存する。

## FV_SCALE

量子化の scale はどちらの形式でも同じで、FT が 127（QA）、全結合層の重みが 64（QB）、全結合層の bias が 8128（QA×QB）である。そのため、変換で scale が変わることはない。YaneuraOu SFNN のアーキテクチャ文字列には `fv_scale` を保存する場所がないので、`net_to_yo` はこの値を引き継がない。

tatara が LayerStack を書き出すときの `fv_scale` は次のように決まる。

- `--fv-scale N` を指定すると、`fv_scale=N` を書く。
- 指定しない場合、sigmoid-MSE の学習では `round(QA×QB / --scale)` を書く。既定の `--scale 290` では 28 になる。
- 指定しない場合、WRM の学習では `fv_scale` を書かない。評価値への変換の係数が、loss だけからは決まらないためである。

`nnue-train --output-format yaneuraou` でも `fv_scale` は保存されないので、`--fv-scale` を指定しても出力は変わらない。評価に使うときは、YaneuraOu の `FV_SCALE` option に目的の値を設定する。

使う値が決まったら、`net-fv-scale` で tatara の `.bin` のアーキテクチャ文字列に書き込める。

```bash
cargo run --release -p net-fv-scale -- \
  --input /path/to/input.bin \
  --output /path/to/output.bin \
  --fv-scale N
```

N は 1〜128 である。出力先には入力とは別のファイルを指定し、シンボリックリンクは指定できない。`--fv-scale N` の代わりに `--remove` を指定すると、この項目を削除する。Simple のネットワークは読み込むときにこの項目が必要なので、`--remove` は LayerStack だけで使える。

`.bin` を書き換えない場合は、ネットワークを読み込む前に、YaneuraOu や rshogi へ `setoption name FV_SCALE value N` を送る。rshogi はこの項目がなくてもエラーにせず、`FV_SCALE_HALFKA=16` を使う。値を指定し忘れると、評価値がネットワークの出力を 16 で割った値になるので注意する。
`net_from_yo` は、YaneuraOu SFNN のファイルから元の値を知ることができないので、`fv_scale=28` を書く。
