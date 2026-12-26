[English](net-to-yaneuraou.md) | **日本語**

# tatara と YaneuraOu 間の LayerStack ネットワーク変換

tatara と YaneuraOu SFNN の間で LayerStack ネットワークを変換するツールは 2 つあります。

- `net_to_yo`: tatara → YaneuraOu
- `net_from_yo`: YaneuraOu → tatara

どちらも、特徴の種類や FT・隠れ層の大きさは入力ファイルのアーキテクチャ文字列から読み取るため、指定する必要はありません。ただし、bucket の選び方は指定する必要があります（[bucket の選び方](#bucket-の選び方)を参照してください）。
このページでは、2 つのツールに共通する内容を説明します。`net_from_yo` でエラーになる入力の詳細については、[YaneuraOu SFNN から tatara への変換](net-from-yaneuraou.ja.md)を参照してください。

## `net_to_yo`: tatara → YaneuraOu

tatara の LayerStack `.bin` ファイルを、YaneuraOu の SFNN 評価関数ファイルに変換します。出力先には、入力とは別のパスを指定してください。

```bash
cargo run --release -p net-to-yo -- \
  --input /path/to/tatara.bin \
  --output /path/to/eval/nn.bin \
  --assume-kingrank9   # progresskpabs で学習したネットワークでは --assume-progresskpabs
```

## `nnue-train` から YaneuraOu 形式で直接書き出す

KingRank9 で LayerStack を学習する場合は、推論用の checkpoint を最初から YaneuraOu SFNN 形式で書き出せます。同じ重みを tatara の `.bin` に書き出してから `net_to_yo` で変換した場合と、バイト単位で同じファイルになります。

```bash
cargo run --release -p nnue-trainer -- \
  --data /path/to/training.psv \
  --output /path/to/checkpoints \
  --output-format yaneuraou \
  layerstack --layerstack-head split-skip \
  --bucket-mode kingrank9
```

`--output-format` の既定値は `tatara` です。`yaneuraou` を指定できるのは、head が SplitSkip、bucket mode が KingRank9、FT scale が 127 で、追加機能を使わない LayerStack に限られます。ほかの bucket mode、simple、DenseConcat、PSQT、Threat、EffectBucket、`--ft-qa 255` ではエラーになります。
bucket mode は学習の設定から分かるため、ここでは `--assume-kingrank9` は不要です。

`progresskpabs` で学習したネットワークは、tatara の `.bin` として書き出したあと、`net_to_yo --assume-progresskpabs` で変換してください。

## `net_from_yo`: YaneuraOu → tatara

`net_to_yo` とは逆に、YaneuraOu の SFNN 評価関数ファイルを、量子化された tatara の LayerStack `.bin` ファイルに変換します。ほかの学習器が YaneuraOu 形式で書き出した SFNN ネットワークを、tatara や rshogi に読み込んで評価や対局に使うときに利用します。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/eval/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # 進行度で bucket を選ぶネットワークでは --assume-progresskpabs
```

特徴の種類と層の大きさは、アーキテクチャ文字列（`ModelType=SFNNWithoutPsqt;Features=<name>…`）から読み取ります。既定の名前である `SFNN-1536-V2` と、生成された名前のどちらにも対応しています。
`SFNNWithoutPsqt` でない（PSQT がある）、`Features` が未知の名前である、`LayerStack` の数がネットワーク名の末尾と一致しない、のいずれかに該当する入力はエラーになります。FT データの先頭に `_` が付いた形式（`_COMPRESSED_LEB128`）も読み込めます。全結合層の重みを 32 の倍数に揃えるための余分な列は取り除きます。

2 つのツールは、同じ規則で量子化とデータの並べ替えを行います。そのため、現在の形式で `fv_scale=28` の `.bin` であれば、`net_to_yo` で変換してから `net_from_yo` で戻すと、元のファイルとバイト単位で一致します。ただし、次の `.bin` では一致しません。

- `fv_scale` がない、または 28 以外の値のもの。YaneuraOu SFNN 形式にはこの値を保存する場所がなく、`net_from_yo` が `fv_scale=28` を書き込むためです。
- 古い version のヘッダを持つもの。戻したファイルには現在のヘッダを書き込むためです。

## bucket の選び方

ネットワークがどの方式で bucket を選ぶかは、tatara の `.bin` には記録されておらず、YaneuraOu SFNN ファイルの名前だけでは特定できません。学習時に使った `--bucket-mode` に合わせて、次のどちらか一方を必ず指定してください。

| 学習時の `--bucket-mode` | 指定する option | YaneuraOu のネットワーク名 | LayerStack の数 |
|---|---|---|---|
| `kingrank9` | `--assume-kingrank9` | `SFNN-1536` / `SFNN_<key>_<ft>_<h1>_<h2>_K3K3` | 9 |
| `progresskpabs` | `--assume-progresskpabs` | `SFNN_<key>_<ft>_<h1>_<h2>_PROGRESS<N>`（N = 1 では末尾なし） | N（1〜9） |

### 進行度で bucket を選ぶネットワークを YaneuraOu で使う

学習に使った進行度の係数（`progress.bin`、[用意の方法](progress-bin.ja.md)）を `nn.bin` と同じディレクトリに置き、`YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>_progress<N>` でビルドします。

YaneuraOu のアーキテクチャ生成器が対応する進行度の bucket 数は 2、3、4、8、16、32 です。一方、tatara は 1〜64 個の bucket で学習でき、`net_to_yo` は 1〜9 個に対応します。したがって、生成器の進行度用ビルドで使えるのは 2、3、4、8 個のネットワークになります。N = 1 のネットワークは、末尾のない `YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>`（LayerStack が 1 つ）で使い、`progress.bin` は不要です。

進行度の計算方法は YaneuraOu のビルドによって異なり、f32 で計算するものと、係数と閾値を 65536 倍した整数で計算するものがあります。整数で計算するビルドでは、bucket の境界にごく近い局面で、tatara の f32 計算とは異なる bucket が選ばれることがあります。

### 進行度を使う 9 stack のファイル

`_progress<N>` のビルドはちょうど N 個の stack を読み込むため、stack 数がそれより多いファイルは読み込みに失敗します。一方、YaneuraOu の派生実装の中には、`_K3K3` という名前の 9 stack のファイルを読み込み、先頭の N 個から進行度で選ぶものもあります。`net_from_yo --assume-progresskpabs` はこのようなファイルにも対応しており、9 bucket の `.bin` として書き出します。

元の進行度の bucket 数 N は、どちらのファイルにも記録されていません。tatara の評価ツールや学習ツールは、保存されている bucket 数（9）で進行度を等分します。そのため、N が 9 より小さいネットワークでは元のビルドとは異なる bucket が選ばれ、元の評価を再現できません。
rshogi では、`LS_PROGRESS_BUCKETS=<N>` で保存された数より少ない bucket 数を指定でき、`LS_BUCKET_MODE=progresskpabsq16` で整数による進行度計算を選べます。

## 対応する特徴と層の大きさ

tatara の 5 種類の特徴は、YaneuraOu SFNN の特徴と同じ Apery-BonaPiece の番号付けを採用しています。そのため、重みを並べ替えることなくそのまま移せます。

| tatara の特徴 | YaneuraOu の特徴 | `nnue_arch_gen.py` のキー |
|---|---|---|
| `HalfKp` | `HalfKP(Friend)` | `halfkp` |
| `HalfKaSplit` | `HalfKA1(Friend)` | `halfka1` |
| `HalfKaMerged` | `HalfKA2(Friend)` | `halfka2` |
| `HalfKaHmSplit` | `HalfKA_hm1(Friend)` | `halfkahm1` |
| `HalfKaHmMerged` | `HalfKA_hm2(Friend)` | `halfkahm2` |

層の大きさは、FT の出力（`ft_out`）が 32 の倍数で 8192 以下、L1 の出力（`l1_out`）が 2049 以下、L2 の出力（`l2_out`）が 4096 以下に対応しています。YaneuraOu も同じ構成でビルドしてください。名前は `YANEURAOU_ENGINE_SFNN_<key>_<ft_out>_<l1_out-1>_<l2_out>_k3k3` で、進行度を使う場合は末尾を `_progress<N>` にします。
なお、KingRank9 で `HalfKaHmMerged` 1536-16-32 のネットワークだけは、YaneuraOu の既定の名前である `SFNN-1536` で書き出します。それ以外は、生成器と同じ名前を大文字で書き込みます。

YaneuraOu をビルドする際は、`DISTINGUISH_GOLDS` を無効（既定）にしてください。有効にすると、成駒が別の種類の駒として扱われて特徴の次元が変わるため、番号が合わなくなります。

## YaneuraOu 形式に変換できないネットワーク

次の `.bin` は YaneuraOu SFNN 形式で表現できないため、`net_to_yo` でエラーになります。

- PSQT、Threat、EffectBucket を使うネットワーク
- head が DenseConcat のネットワーク
- FT scale が 255（`qa=255`）のネットワーク
- `--bucket-mode spec` で学習したネットワーク（`ls_bucket=...`）
- bucket の数が条件に合わないネットワーク（`--assume-kingrank9` では 9、`--assume-progresskpabs` では 1〜9 である必要があります）

## ファイル形式

YaneuraOu の SFNNwoPSQT の読み込み処理では、4 つのハッシュ（version、top-level、feature-transformer、network）を確認します。いずれも特徴の種類や層の大きさによらない固定値であり、`net_to_yo` もその値を書き込みます。version 以外の不一致は YaneuraOu 側で警告になるだけですが、既存の YaneuraOu ファイルとバイト単位で一致する値を書き込んでいます。

FT の bias と重みは、それぞれ 1 つの signed LEB128 データとして保存します。全結合層は、bias を little-endian の i32 で保存し、続けて i8 の重みを行ごとに並べます。各行は 32 の倍数になるように 0 で埋めます。
YaneuraOu は全結合層と FT の重みを読み込む際に SIMD 用の順序へ並べ替えるため、ファイルには並べ替え前の順序で保存します。

## FV_SCALE

量子化の scale はどちらの形式でも同じで、FT が 127（QA）、全結合層の重みが 64（QB）、全結合層の bias が 8128（QA×QB）です。そのため、変換しても scale は変わりません。YaneuraOu SFNN のアーキテクチャ文字列には `fv_scale` を保存する場所がないため、`net_to_yo` はこの値を引き継ぎません。

tatara が LayerStack を書き出すとき、`fv_scale` は次のように決まります。

- `--fv-scale N` を指定した場合は、`fv_scale=N` を書き込みます。
- 指定しない場合、sigmoid-MSE の学習では `round(QA×QB / --scale)` を書き込みます。既定の `--scale 290` では 28 になります。
- 指定しない場合、WRM の学習では `fv_scale` を書き込みません。loss だけでは評価値への変換係数が決まらないためです。

`nnue-train --output-format yaneuraou` でも `fv_scale` は保存されないため、`--fv-scale` を指定しても出力は変わりません。評価に使うときは、YaneuraOu の `FV_SCALE` option に目的の値を設定してください。

使う値が決まったら、`net-fv-scale` を使って tatara の `.bin` 内のアーキテクチャ文字列に書き込めます。

```bash
cargo run --release -p net-fv-scale -- \
  --input /path/to/input.bin \
  --output /path/to/output.bin \
  --fv-scale N
```

N は 1〜128 です。出力先には入力とは別のファイルを指定してください。シンボリックリンクは指定できません。`--fv-scale N` の代わりに `--remove` を指定すると、この項目を削除します。Simple のネットワークは読み込み時にこの項目が必要なため、`--remove` は LayerStack でのみ使えます。

`.bin` を書き換えない場合は、ネットワークを読み込む前に YaneuraOu や rshogi へ `setoption name FV_SCALE value N` を送ってください。rshogi は `fv_scale` の項目がなくてもエラーにせず、`FV_SCALE_HALFKA=16` を使います。値を指定し忘れると、評価値がネットワークの出力を 16 で割った値になるため注意してください。

YaneuraOu SFNN のファイルからは元の値が分からないため、`net_from_yo` は `fv_scale=28` を書き込みます。
