[English](net-from-yaneuraou.md) | **日本語**

# YaneuraOu SFNN から tatara への変換

`net_from_yo` は、YaneuraOu の SFNN 評価関数ファイル（`nn.bin`）を tatara の LayerStack の `.bin` に変換する。`net_to_yo` とは逆向きの変換である。特徴の種類と、FT や隠れ層の大きさは、ファイルのアーキテクチャ文字列から読み取るので、指定する必要はない。出力先には、入力とは別のパスを指定する。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/yaneuraou/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # 進行度で bucket を選ぶネットワークでは --assume-progresskpabs
```

逆向きの変換と `fv_scale` については、[tatara と YaneuraOu の LayerStack ネットワークの変換](net-to-yaneuraou.ja.md)を参照。

## 対応する特徴と層の大きさ

`net_to_yo` と同じく、SFNN の 5 種類の特徴に対応する。番号の付け方は同じ Apery-BonaPiece の規則なので、並べ替えは行わない。

| YaneuraOu の特徴 | tatara の特徴 |
|---|---|
| `HalfKP(Friend)` | `HalfKp` |
| `HalfKA1(Friend)` | `HalfKaSplit` |
| `HalfKA2(Friend)` | `HalfKaMerged` |
| `HalfKA_hm1(Friend)` | `HalfKaHmSplit` |
| `HalfKA_hm2(Friend)` | `HalfKaHmMerged` |

- 特徴の種類と FT の出力の数は、`Features=<name>(Friend)[<in>-><ft>x2]` から読み取る。
- L1 と L2 の出力の数は `Network=` から読み取る。既定の名前 `SFNN-1536`（または `SFNN-1536-V2`）は、必ず `HalfKA_hm2`、FT 1536、L1 16、L2 32 を表す。それ以外は、生成器と同じ `SFNN_<key>_<ft>_<h1>_<h2>[_k3k3 | _progress<N>]` の形で、`l1_out = h1 + 1`、`l2_out = h2` になる。大文字と小文字のどちらでもよい。
- LayerStack の数は、名前の末尾で決まる。`_k3k3` なら 9、`_progress<N>` なら N、どちらもなければ 1 である。既定の名前では 9 になる。

## bucket の選び方の指定

bucket をどのように選ぶネットワークなのかは、名前だけでは決められない。YaneuraOu の派生実装の中には、`_k3k3` という名前の 9 stack のファイルを読み、先頭の N 個から進行度で選ぶものがあるためである。そこで、次のどちらか一方を必ず指定する。

- `--assume-kingrank9`: 既定の名前と `_k3k3` のファイルに対応する。
- `--assume-progresskpabs`: `_progress<N>`、末尾のない名前、9 stack の `_k3k3` のファイルに対応する。LayerStack の数はファイルにある数のまま変えない。

進行度の係数はファイルに含まれない。YaneuraOu は、`nn.bin` と同じディレクトリの `progress.bin` から読む。9 stack の `_k3k3` として保存されたネットワークでは、元の進行度の bucket 数も記録されていない。
tatara のツールは保存された bucket 数で進行度を等分するので、このようなネットワークの元の評価は再現できない。rshogi では bucket 数を別に指定できる。詳しくは[bucket の選び方](net-to-yaneuraou.ja.md#bucket-の選び方)を参照。

## 変換できない入力

- version、top-level、feature-transformer、各 LayerStack のハッシュのどれかが、YaneuraOu SFNNwoPSQT の決まった値と違う。SFNN ではないか、壊れたファイルである。
- `ModelType` が `SFNNWithoutPsqt` でない（PSQT がある）、特徴の名前が知らないものである、または head が DenseConcat である。
- `LayerStack=<n>` が、ネットワーク名の示す数と違う。
- 名前の末尾が `_k3k3_progress<N>` のような組み合わせであるか、持ち駒や 9x9 の玉の位置を表すものなど、対応していないものである。
- 指定した bucket の選び方と合わない。`--assume-kingrank9` で既定の名前と `_k3k3` 以外のファイルを指定した場合や、`--assume-progresskpabs` で LayerStack が 10 個以上あるファイルを指定した場合が当てはまる。
- アーキテクチャ文字列の中で内容が食い違っている。たとえば、ネットワーク名と `Features` で FT の次元が違う場合や、既定の名前なのに `HalfKA_hm2`、FT 1536 でない場合である。
- 層の大きさが対応する範囲にない。たとえば、FT の出力が 32 の倍数でない場合や、大きすぎる場合である。

## ファイル形式

YaneuraOu SFNNwoPSQT の 4 つのハッシュ（version、top-level、feature-transformer、network）は、特徴の種類や層の大きさによらない固定の値で、変換のときに確かめる。

FT は、`COMPRESSED_LEB128` という文字列で始まる signed LEB128 のデータとして保存されている。実際の YaneuraOu のネットワークでは、その前に ASCII の `_` が付いていることがあり、その場合は読み飛ばす。
全結合層は、bias を little-endian の i32 で保存し、続けて i8 の重みを行ごとに並べている。各行は 32 の倍数になるように 0 で埋めてある。重みは、YaneuraOu が SIMD 用に並べ替える前の順番で保存されているので、そのまま読み込む。

量子化の scale は、FT が 127（QA）、全結合層の重みが 64（QB）、全結合層の bias が 8128（QA×QB）である。元の値への戻し方は `net_to_yo` の量子化と対になっているので、量子化した値は誤差なく復元される。現在の形式で `fv_scale=28` の tatara の `.bin` なら、`net_to_yo` で変換してから `net_from_yo` で戻すと、バイト単位で一致する。
YaneuraOu のファイルには `fv_scale` が含まれないので、`net_from_yo` は常に `fv_scale=28` を書く。変更する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照。
