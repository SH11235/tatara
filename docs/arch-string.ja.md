[English](arch-string.md) | **日本語**

# アーキテクチャ文字列

量子化した NNUE ファイル（`*.bin`）のヘッダには、ネットワークの構造を表す文字列が記録されています。人が読んで構造を確認できるだけでなく、プログラムがファイルの内容を検証する際にも使われます。この文書では、アーキテクチャ文字列の組み立て方と、構成ごとの例を説明します。

## 役割

- どの特徴量・層のサイズ・活性化関数で構成されたネットワークかを、ファイル自体に記録します。
- ファイルの読み込み時に、要求されたネットワーク構成と照合します。一致しない場合は、別のネットワークの重みを誤って使う前にエラーにします。

アーキテクチャ文字列は、`crates/nnue-format` の次の 2 つの関数で組み立てます。

- `layerstack_weights::build_arch_str`: 複数の bucket（`--num-buckets`、既定 8）を持つ LayerStack 用。`fv_scale` より後ろの項目は、同じファイル内の `save_quantised` が追加します。
- `simple_weights::build_arch_str`: bucket を持たない 4 層の Simple 用。

## 全体の構造

文字列は 1 行で構成され、各項目をカンマで区切ります。

```
Features=<...>,Network=<...>,fv_scale=<N>
```

LayerStack では、使用している機能に応じて項目が増えます。`fv_scale` 以外は、対応する機能を使わない場合は出力されません。

`Features` と `Network` の間には、次の順番で項目が入ります。

| 項目 | 出力条件と内容 |
|---|---|
| `PSQT=<num_buckets>` | `--psqt` を使うとき。ファイルには、この数の bucket を持つ PSQT データが入ります |
| `Threat=<dims>` | Threat profile を使うとき。値は Threat の入力数です |
| `ThreatProfile=<id>` | Threat profile が `full`（ID 0）以外のとき。profile の一覧は [Threat の部分幅](partial-threat-width.ja.md) を参照してください |
| `EffectBucket=<config>` | effect bucket を使う特徴量のとき。値は `2x2fixed`、`2x2bucketed`、`3x3fixed`、`3x3bucketed` のいずれかで、bucket の数と、玉の特徴量も bucket に分けるかどうかを表します |
| `Head=DenseConcat` | head が DenseConcat のとき |

`Network` と `fv_scale` の後ろには、次の順番で項目が入ります。

| 項目 | 出力条件 |
|---|---|
| `ThreatDefended=1` | `--threat-defended` を使うとき |
| `PinnedPieces=1` | `--king-features pins` を使うとき（cargo feature の `king-features` を有効にしたビルドのみ） |
| `ThreatWidth=<width>` | Threat の行の幅が FT より狭いとき |
| `ls_bucket=<spec>` | `--bucket-mode spec` を使うとき（例: `ls_bucket=handmajor3+ownking:2/3`） |
| `qa=255` | FT scale が 255（`--ft-qa 255`）のとき。この項目がない場合は 127 です |

したがって、`fv_scale` が文字列の末尾になるとは限りません。

構成例を次に示します。

```
Features=<...>,PSQT=<N>,Network=<...>,fv_scale=<N>
Features=<...>,EffectBucket=2x2fixed,Network=<...>,fv_scale=<N>
Features=<...>,Threat=<dims>,ThreatProfile=<id>,Network=<...>,fv_scale=<N>,ThreatWidth=<width>,qa=255
```

### Features

FT（feature transformer）の入出力を表します。

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>x2]
```

- `<feature_name>`: 特徴量の名前（`HalfKaHmMerged`、`HalfKP` など）
- `(Friend)`: FT を視点ごとに適用することを表します。
- `[<input_size>-><ft_out>x2]`: FT の入力次元と出力次元。`x2` は、手番側（stm）と相手側（nstm）の 2 つの視点の出力を連結することを表します。

Simple で `--activation pairwise` を使う場合のみ、表記が変わります。

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>/2x2]-Pairwise
```

`/2` と末尾の `-Pairwise` は、pairwise 積によって FT の出力数が半分になることを表しています。推論エンジンは、この `-Pairwise` の有無によって pairwise ネットワークかどうかを判定します（`simple_weights::arch_identity`）。

### Network

層の構成を**関数の入れ子**で表します。最も内側が FT の出力で、最も外側が 1 つの出力値になります。`InputSlice` を `AffineTransform` と活性化関数が順に包み、一番外側の `AffineTransform[1<-...]` がネットワークの出力を作ります。

| 項目 | 意味 |
|---|---|
| `InputSlice[<d>(0:<d>)]` | FT の出力（`<d>` = `ft_out × 2`）を入力として受け取ります |
| `AffineTransform[<out><-<in>](...)` | `<in>` 個の入力から `<out>` 個の出力を計算する全結合層 |
| `AffineTransformSparseInput[<out><-<in>](...)` | 疎な入力向けの全結合層。FT の出力を直接受け取る最初の全結合層で使います |
| `ClippedReLU[<d>](...)` | `<d>` 要素の clipped ReLU |
| `SqrClippedReLU[<d>](...)` | `<d>` 要素の squared clipped ReLU |

### fv_scale

`fv_scale=<N>` は、推論時に出力を評価値へ変換するための係数です。

- **Simple** では必ず出力されます。値は、明示した `--fv-scale <N>`、`--resume` で読み込んだ version 9 以降の checkpoint に保存された値、`--init-from` で読み込んだネットワークの値、`round(127 × QB / --scale)` の優先順で決まります。活性化関数の出力 scale が常に 127 であるため、最後の式は活性化関数の種類によらず共通です。
- **LayerStack** では、`--fv-scale <N>` を指定した場合はその値を出力します。指定しない場合、sigmoid-MSE の学習では `round(127 × QB / --scale)` を出力し、WRM の学習（`--win-rate-model`）ではこの項目を出力しません。後から設定する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照してください。

QB は 64 です。ネットワーク構造が同じでも値は変わることがあるため、後述する**照合には使いません**。

## LayerStack の例

特徴量が `HalfKaHmMerged`、FT の出力次元が 1536、`fv_scale=28` の場合は次のようになります。

```
Features=HalfKaHmMerged(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-30](SqrClippedReLU[30](AffineTransform[16<-3072](InputSlice[3072(0:3072)]))))),fv_scale=28
```

内側から順に見ていきます。

| 項目 | 内容 |
|---|---|
| `InputSlice[3072(0:3072)]` | FT の出力（3072 = 1536 × 2 視点） |
| `AffineTransform[16<-3072]` | 最初の全結合層（3072 → 16） |
| `SqrClippedReLU[30]` | 15 個の出力に対する二乗側と線形側の活性化（合わせて 30 要素） |
| `AffineTransform[32<-30]` | 30 → 32 |
| `ClippedReLU[32]` | 32 要素の clipped ReLU |
| `AffineTransform[1<-32]` | 出力層（32 → 1） |

これは SplitSkip head の例です。SplitSkip では、`fc_0` の最後の出力を最終出力に直接加算し、残りの出力を活性化します。

アーキテクチャ文字列は全結合層の接続関係を要約したものであり、L1 の共有重み、最終出力に直接加算する値、pairwise 積、bucket ごとに重みが分かれている点までは表しません。bucket の数は、文字列の後ろにある専用フィールド（`num_buckets`、u32）に記録されます。古い version 番号 `0x7AF32F20` のファイルにはこのフィールドがなく、bucket 数は常に 9 です。現在の version は `0x7AF32F21` です。

全体の構造とファイルレイアウトの詳細は、`crates/nnue-format/src/layerstack_weights.rs` のモジュールドキュメントに記載されています。

### DenseConcat

DenseConcat は、`nnue-train layerstack --layerstack-head dense-concat --ft-out 2304 --l1 16 --l2 64` のように指定して使用します。L1 は 16 の正の倍数、L2 は 32 または 64 を指定してください。

新規の学習では、`--layerstack-head split-skip` または `--layerstack-head dense-concat` の指定が必須です。`--resume` と `--eval-only` では保存済みの head が使われるため、明示的に指定する場合は同じ head を指定してください。head の記録がない checkpoint は SplitSkip として読み込みます。また、各層のサイズは保存されているネットワークと一致させる必要があります。

ヘッダでは、`Network=` の直前に `Head=DenseConcat,` が入ります。`Head=` のないファイルは SplitSkip として読み込み、未知の値がある場合はエラーにします。FT 2304、L1 16、L2 64 の場合の例を次に示します。

```text
Features=HalfKaHmMerged(Friend)[73305->2304x2],Head=DenseConcat,Network=AffineTransform[1<-160](DenseConcat[160](AffineTransform[64<-32](SqrClippedReLU[32](AffineTransform[16<-4608](InputSlice[4608(0:4608)])))))
```

`fc_1` の入力幅は `2*L1`、`fc_2` の入力幅 `C` は `2*L1 + 2*L2` です。文字列では FT の両視点を `FT*2` と表記しますが、ファイルに保存する `fc_0` の入力幅は、両方の視点で pairwise 積を取った後の `FT` になります。

ファイル全体のレイアウトは SplitSkip と同じです。各 bucket は little-endian の `fc_hash` で始まり、次の順番でデータが並びます。

| 層 | bias（i32） | 重み（i8） |
|---|---|---|
| `fc_0` | `L1` | `L1 × pad32(FT)` |
| `fc_1` | `L2` | `L2 × pad32(2*L1)` |
| `fc_2` | 1 | `1 × pad32(C)` |

重みは出力の行ごとに並べ、各行の入力の末尾は 32 の倍数になるまで 0 で埋めます。`fc_hash` とヘッダの network hash は、それぞれ SplitSkip の値と `0x44434E43` の排他的論理和です。

量子化では、bias を `127*64` 倍、重みを 64 倍して最も近い整数に丸めます。ちょうど中間の値は 0 から遠い側へ丸め、bias は i32、重みは i8 の範囲に収めます。`fc_0` の共有パラメータは、bucket ごとのパラメータに加算してから量子化します。

`fc_0` と `fc_1` の出力 `o` からは、それぞれ次の 2 つの値を計算します。

- 二乗側: `clamp((o*o) >> 19, 0, 127)`
- 線形側: `clamp(o >> 6, 0, 127)`

`fc_1` には `[fc_0 の二乗側, fc_0 の線形側]` を入力します。`fc_2` には、その後ろに `[fc_1 の二乗側, fc_1 の線形側]` を連結して入力します。`fc_2` の出力に `fc_0[L1-2] - fc_0[L1-1]` を加算し、SplitSkip と同じ方法で評価値に変換します。FT、PSQT、Threat、EffectBucket、および bucket の選択方法も SplitSkip と同じです。YaneuraOu SFNN への変換はエラーになります。

## Simple の例

Simple は、FT と 3 つの全結合層からなる 4 層のネットワークで、bucket はありません。文字列中の全結合層は、実際の層と 1 対 1 に対応します。特徴が `HalfKaHmMerged`、FT の出力が 256、隠れ層が 32 と 32 の場合の例を以下に示します。

活性化関数が `crelu` の場合（`fv_scale=28`）

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

活性化関数が `screlu` の場合（`fv_scale=28`）

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](SqrClippedReLU[32](AffineTransform[32<-32](SqrClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

`crelu` の例を内側から順に読むと、次のようになります。

| 項目 | 内容 |
|---|---|
| `InputSlice[512(0:512)]` | FT の出力（512 = 256 × 2 視点） |
| `AffineTransformSparseInput[32<-512]` | L1 の全結合層（512 → 32） |
| `ClippedReLU[32]` | L1 出力の活性化 |
| `AffineTransform[32<-32]` | L2 の全結合層（32 → 32） |
| `ClippedReLU[32]` | L2 出力の活性化 |
| `AffineTransform[1<-32]` | L3 の出力層（32 → 1） |

LayerStack との違いは次のとおりです。

- 活性化の項目は `--activation` の指定で決まり、`crelu` の場合は `ClippedReLU`、`screlu` の場合は `SqrClippedReLU` になります。LayerStack とは異なり、2 か所とも同じ項目を使います。`pairwise` の場合、全結合層は CReLU で活性化するため、Network の式は `ClippedReLU` のまま変わりません。`crelu` との違いは、[Features の項目](#features-の項目)の末尾に `-Pairwise` が付く点だけです。
- FT の直後の全結合層は `AffineTransformSparseInput` と表記します。LayerStack では、同じ層を `AffineTransform` と表記します。

## 読み込み時の照合

- **Simple** では、要求されたネットワークから `,fv_scale=` より前の部分（特徴、FT の次元、全結合層の次元、活性化）を組み立て、完全に一致することを確認します。
- **LayerStack** では、文字列の先頭（`Features=...` の項目）、文字列中の L1 の幅、network hash、bucket の数を確認します。また、PSQT の有無、Threat の設定（入力数、profile、幅、defended）、EffectBucket の設定も、要求されたネットワークと一致している必要があります。
  - `Head=` は前述のとおりに head を決めます。未知の値や重複がある場合はエラーになります。
  - DenseConcat では、`Network=` の式が FT、L1、L2 のサイズと完全に一致することも確認します。
  - `ls_bucket` は bucket の数と一致し、`qa` は 127 または 255 である必要があります。
  - `HandCount` を含む文字列には対応していないため、エラーになります。

`fv_scale` は、学習時の scale、明示的に指定した値、checkpoint や入力ネットワークから引き継いだ値によって変わるため、構造が同じでも値が異なることがあります。そのため、ファイルには記録しますが、照合では無視します。

## 関連

- `crates/nnue-format/src/layerstack_weights.rs`: LayerStack の文字列の組み立てと照合
- `crates/nnue-format/src/simple_weights.rs`: Simple の文字列の組み立てと照合
