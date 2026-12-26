[English](arch-string.md) | **日本語**

# アーキテクチャ文字列

量子化した NNUE のファイル（`*.bin`）のヘッダには、ネットワークの構造を表す文字列が入っている。人が読めるだけでなく、プログラムがファイルの内容を確かめるためにも使う。この文書では、文字列の組み立て方と構成ごとの例を説明する。

## 役割

- どの特徴、どの層の大きさ、どの活性化で作られたネットワークかを、ファイル自体に記録する。
- ファイルを読むときに、要求したネットワークと照合する。一致しなければ、別のネットワークの重みを誤って使う前にエラーにする。

文字列は、`crates/nnue-format` の次の 2 つの関数で組み立てる。

- `layerstack_weights::build_arch_str`: 複数の bucket（`--num-buckets`、既定 8）を持つ LayerStack 用。`fv_scale` より後ろの項目は、同じファイルの `save_quantised` が追加する。
- `simple_weights::build_arch_str`: bucket のない 4 層の Simple 用。

## 全体の構造

文字列は 1 行で、項目をカンマで区切る。

```
Features=<...>,Network=<...>,fv_scale=<N>
```

LayerStack では、使っている機能に応じて項目が増える。`fv_scale` 以外は、その機能を使わなければ書かない。

`Features` と `Network` の間には、次の順番で入る。

| 項目 | 書く条件と内容 |
|---|---|
| `PSQT=<num_buckets>` | `--psqt` を使うとき。ファイルには、この数の bucket を持つ PSQT のデータが入る |
| `Threat=<dims>` | Threat profile を使うとき。値は Threat の入力の数 |
| `ThreatProfile=<id>` | Threat profile が `full`（ID 0）以外のとき。profile の一覧は [Threat の部分幅](partial-threat-width.ja.md)を参照 |
| `EffectBucket=<config>` | effect bucket を使う特徴のとき。値は `2x2fixed`、`2x2bucketed`、`3x3fixed`、`3x3bucketed` のどれかで、bucket の数と、玉の特徴も bucket に分けるかどうかを表す |
| `Head=DenseConcat` | head が DenseConcat のとき |

`Network` と `fv_scale` の後ろには、次の順番で入る。

| 項目 | 書く条件 |
|---|---|
| `ThreatDefended=1` | `--threat-defended` を使うとき |
| `PinnedPieces=1` | `--king-features pins` を使うとき（cargo feature の `king-features` を有効にしたビルドだけ） |
| `ThreatWidth=<width>` | Threat の行の幅が FT より狭いとき |
| `ls_bucket=<spec>` | `--bucket-mode spec` を使うとき。例: `ls_bucket=handmajor3+ownking:2/3` |
| `qa=255` | FT scale が 255（`--ft-qa 255`）のとき。この項目がなければ 127 |

したがって、`fv_scale` が文字列の最後になるとは限らない。

例を示す。

```
Features=<...>,PSQT=<N>,Network=<...>,fv_scale=<N>
Features=<...>,EffectBucket=2x2fixed,Network=<...>,fv_scale=<N>
Features=<...>,Threat=<dims>,ThreatProfile=<id>,Network=<...>,fv_scale=<N>,ThreatWidth=<width>,qa=255
```

### Features の項目

FT（feature transformer）の入力と出力を表す。

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>x2]
```

- `<feature_name>`: 特徴の名前（`HalfKaHmMerged`、`HalfKP` など）
- `(Friend)`: FT を視点ごとに使うことを表す
- `[<input_size>-><ft_out>x2]`: FT の入力と出力の次元。`x2` は、手番側（stm）と相手側（nstm）の 2 つの視点の出力をつなぐことを表す

Simple で `--activation pairwise` を使うときだけ、書き方が変わる。

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>/2x2]-Pairwise
```

`/2` と末尾の `-Pairwise` は、pairwise 積によって FT の出力の数が半分になることを表す。推論エンジンは、この `-Pairwise` の有無で pairwise のネットワークかどうかを判断する（`simple_weights::arch_identity`）。

### Network の式

層の重なりを、**関数の入れ子**として書く。最も内側が FT の出力で、最も外側が 1 つの値の出力になる。`InputSlice` を `AffineTransform` と活性化の項目が順に包み、一番外の `AffineTransform[1<-...]` がネットワークの出力を作る。

| 項目 | 意味 |
|---|---|
| `InputSlice[<d>(0:<d>)]` | FT の出力（`<d>` = `ft_out × 2`）を入力として受け取る |
| `AffineTransform[<out><-<in>](...)` | `<in>` 個の入力から `<out>` 個の出力を計算する全結合層 |
| `AffineTransformSparseInput[<out><-<in>](...)` | 疎な入力用の全結合層。FT の出力を直接受け取る最初の全結合層に使う |
| `ClippedReLU[<d>](...)` | `<d>` 個の要素の clipped ReLU |
| `SqrClippedReLU[<d>](...)` | `<d>` 個の要素の squared clipped ReLU |

### fv_scale

`fv_scale=<N>` は、推論のときに出力を評価値へ変換する係数である。

- **Simple** では必ず書く。値は次の順番で決める。明示した `--fv-scale <N>`、`--resume` で読んだ version 9 以降の checkpoint に保存された値、`--init-from` で読んだネットワークの値、`round(127 × QB / --scale)`。最後の式は活性化の種類によらない。活性化の出力の scale が常に 127 だからである。
- **LayerStack** では、`--fv-scale <N>` を指定するとその値を書く。指定しない場合、sigmoid-MSE の学習では `round(127 × QB / --scale)` を書き、WRM の学習（`--win-rate-model`）では項目を書かない。後から設定する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照。

QB は 64 である。構造が同じでも値は変わることがあるので、後で説明する**照合には使わない**。

## LayerStack の例

特徴が `HalfKaHmMerged`、FT の出力が 1536、`fv_scale=28` の場合は次のようになる。

```
Features=HalfKaHmMerged(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-30](SqrClippedReLU[30](AffineTransform[16<-3072](InputSlice[3072(0:3072)]))))),fv_scale=28
```

内側から順に読む。

| 項目 | 内容 |
|---|---|
| `InputSlice[3072(0:3072)]` | FT の出力 3072 = 1536 × 2 視点 |
| `AffineTransform[16<-3072]` | 最初の全結合層。3072 → 16 |
| `SqrClippedReLU[30]` | 15 個の出力の二乗側と線形側の活性化。合わせて 30 要素 |
| `AffineTransform[32<-30]` | 30 → 32 |
| `ClippedReLU[32]` | 32 要素の clipped ReLU |
| `AffineTransform[1<-32]` | 出力層。32 → 1 |

これは SplitSkip の head の例である。SplitSkip では、`fc_0` の最後の出力を最終出力に直接加えるために使い、残りの出力を活性化する。

文字列は全結合層のつながりを要約したもので、L1 の共有重み、最終出力に直接加える値、pairwise 積、bucket ごとに重みが分かれていることは表さない。bucket の数は、文字列の後ろにある専用の項目（`num_buckets`、u32）に記録する。古い version 番号 `0x7AF32F20` のファイルにはこの項目がなく、bucket は必ず 9 個である。現在の version は `0x7AF32F21` である。
構造とファイルの配置の全体は、`crates/nnue-format/src/layerstack_weights.rs` のモジュールの説明に書いてある。

### DenseConcat

`nnue-train layerstack --layerstack-head dense-concat --ft-out 2304 --l1 16 --l2 64` のように指定すると、DenseConcat を使う。L1 は 16 の正の倍数、L2 は 32 か 64 にする。

新しい学習では、`--layerstack-head split-skip` か `--layerstack-head dense-concat` を必ず指定する。`--resume` と `--eval-only` では保存された head を使うので、指定する場合は同じものにする。head の記録がない checkpoint は SplitSkip として読む。層の大きさは、保存されたネットワークと同じにする。

ヘッダでは、`Network=` の直前に `Head=DenseConcat,` が入る。`Head=` のないファイルは SplitSkip として読み、知らない値があればエラーにする。FT 2304、L1 16、L2 64 の例を示す。

```text
Features=HalfKaHmMerged(Friend)[73305->2304x2],Head=DenseConcat,Network=AffineTransform[1<-160](DenseConcat[160](AffineTransform[64<-32](SqrClippedReLU[32](AffineTransform[16<-4608](InputSlice[4608(0:4608)])))))
```

`fc_1` の入力の幅は `2*L1`、`fc_2` の入力の幅 `C` は `2*L1 + 2*L2` である。文字列では FT の両方の視点を `FT*2` と書くが、ファイルに保存する `fc_0` の入力の幅は、両方の視点で pairwise 積を取った後の `FT` になる。

ファイル全体の並びは SplitSkip と同じである。各 bucket は little-endian の `fc_hash` で始まり、次の順番で続く。

| 層 | bias（i32） | 重み（i8） |
|---|---|---|
| `fc_0` | `L1` | `L1 × pad32(FT)` |
| `fc_1` | `L2` | `L2 × pad32(2*L1)` |
| `fc_2` | 1 | `1 × pad32(C)` |

重みは出力の行ごとに並べ、各行の入力の末尾を 32 の倍数になるまで 0 で埋める。`fc_hash` とヘッダの network hash は、それぞれ SplitSkip の値と `0x44434E43` の排他的論理和である。

bias は `127*64` 倍、重みは 64 倍して、最も近い整数に丸める。ちょうど中間の値は 0 から遠い側に丸める。bias は i32、重みは i8 の範囲に収める。`fc_0` の共有パラメータは、bucket ごとのパラメータに足してから量子化する。
`fc_0` と `fc_1` の出力 `o` からは、それぞれ次の 2 つの値を計算する。

- 二乗側: `clamp((o*o) >> 19, 0, 127)`
- 線形側: `clamp(o >> 6, 0, 127)`

`fc_1` には `[fc_0 の二乗側, fc_0 の線形側]` を入力する。`fc_2` には、その後ろに `[fc_1 の二乗側, fc_1 の線形側]` をつないで入力する。
`fc_2` の出力に `fc_0[L1-2] - fc_0[L1-1]` を足し、SplitSkip と同じ方法で評価値に変換する。FT、PSQT、Threat、EffectBucket、bucket の選び方も SplitSkip と同じである。YaneuraOu SFNN への変換はエラーになる。

## Simple の例

Simple は、FT と 3 つの全結合層からなる 4 層のネットワークで、bucket はない。文字列の全結合層は、実際の層と 1 対 1 に対応する。以下は、特徴が `HalfKaHmMerged`、FT の出力が 256、隠れ層が 32 と 32 の場合の例である。

活性化が `crelu` の場合（`fv_scale=28`）

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

活性化が `screlu` の場合（`fv_scale=28`）

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](SqrClippedReLU[32](AffineTransform[32<-32](SqrClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

`crelu` の例を内側から順に読む。

| 項目 | 内容 |
|---|---|
| `InputSlice[512(0:512)]` | FT の出力 512 = 256 × 2 視点 |
| `AffineTransformSparseInput[32<-512]` | L1 の全結合層。512 → 32 |
| `ClippedReLU[32]` | L1 の出力の活性化 |
| `AffineTransform[32<-32]` | L2 の全結合層。32 → 32 |
| `ClippedReLU[32]` | L2 の出力の活性化 |
| `AffineTransform[1<-32]` | L3 の出力層。32 → 1 |

LayerStack と違う点は次のとおり。

- 活性化の項目は `--activation` で決まり、`crelu` なら `ClippedReLU`、`screlu` なら `SqrClippedReLU` になる。LayerStack と違い、2 か所とも同じ項目を使う。`pairwise` の全結合層は CReLU で活性化するので、Network の式は `ClippedReLU` のままである。`crelu` との違いは、[Features の項目](#features-の項目)の末尾に付く `-Pairwise` だけになる。
- FT の直後の全結合層を `AffineTransformSparseInput` と書く。LayerStack では、同じ層を `AffineTransform` と書く。

## 読み込むときの照合

- **Simple** では、要求したネットワークから `,fv_scale=` より前の部分（特徴、FT の次元、全結合層の次元、活性化）を組み立て、完全に一致することを確かめる。
- **LayerStack** では、文字列の先頭（`Features=...` の項目）、文字列に書かれた L1 の幅、network hash、bucket の数を確かめる。PSQT の有無、Threat の設定（入力の数、profile、幅、defended）、EffectBucket の設定も、要求したネットワークと一致する必要がある。
  - `Head=` は上で説明したとおりに head を決める。知らない値や重複があればエラーになる。
  - DenseConcat では、`Network=` の式が FT、L1、L2 の大きさと完全に一致することも確かめる。
  - `ls_bucket` は bucket の数と合っている必要があり、`qa` は 127 か 255 でなければならない。
  - `HandCount` を含む文字列には対応しておらず、エラーになる。

`fv_scale` は、学習の scale、明示した値、checkpoint や入力のネットワークから引き継いだ値によって変わるため、構造が同じでも違うことがある。ファイルには記録するが、照合では無視する。

## 関連

- `crates/nnue-format/src/layerstack_weights.rs`: LayerStack の文字列の組み立てと照合
- `crates/nnue-format/src/simple_weights.rs`: Simple の文字列の組み立てと照合
