[English](net-from-yaneuraou.md) | **日本語**

# YaneuraOu SFNN から tatara への変換

`net_from_yo` は、YaneuraOu の SFNN 評価関数ファイル（`nn.bin`）を tatara の LayerStack の `.bin` に変換するツールです。`net_to_yo` とは逆向きの変換を行います。特徴の種類や FT・隠れ層のサイズは、ファイル内のアーキテクチャ文字列から読み取るため、指定する必要はありません。出力先には、入力とは別のパスを指定してください。

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/yaneuraou/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # 進行度で bucket を選ぶネットワークでは --assume-progresskpabs
```

逆向きの変換と `fv_scale` については、[tatara と YaneuraOu の LayerStack ネットワークの変換](net-to-yaneuraou.ja.md)を参照してください。

## 対応する特徴と層のサイズ

`net_to_yo` と同様に、SFNN の 5 種類の特徴に対応しています。どちらも同じ Apery-BonaPiece の番号規則に従っているため、並べ替えは行いません。

| YaneuraOu の特徴 | tatara の特徴 |
|---|---|
| `HalfKP(Friend)` | `HalfKp` |
| `HalfKA1(Friend)` | `HalfKaSplit` |
| `HalfKA2(Friend)` | `HalfKaMerged` |
| `HalfKA_hm1(Friend)` | `HalfKaHmSplit` |
| `HalfKA_hm2(Friend)` | `HalfKaHmMerged` |

- 特徴の種類と FT の出力数は、`Features=<name>(Friend)[<in>-><ft>x2]` から読み取ります。
- L1 と L2 の出力数は `Network=` から読み取ります。既定の名前である `SFNN-1536`（または `SFNN-1536-V2`）は、必ず `HalfKA_hm2`、FT 1536、L1 16、L2 32 を表します。それ以外は生成器と同じ `SFNN_<key>_<ft>_<h1>_<h2>[_k3k3 | _progress<N>]` の形式で、`l1_out = h1 + 1`、`l2_out = h2` になります。大文字・小文字は区別しません。
- LayerStack の数は名前の末尾で決まります。`_k3k3` なら 9、`_progress<N>` なら N、どちらもなければ 1 です。既定の名前の場合は 9 になります。

## bucket の選び方の指定

ネットワークが bucket をどのように選ぶかは、名前だけでは判別できません。YaneuraOu の派生実装の中には、`_k3k3` という名前の 9 stack のファイルを読み込み、先頭の N 個から進行度に応じて選ぶものがあるためです。そのため、次のどちらか一方を必ず指定してください。

- `--assume-kingrank9`: 既定の名前と `_k3k3` のファイルに対応します。
- `--assume-progresskpabs`: `_progress<N>`、末尾のない名前、および 9 stack の `_k3k3` のファイルに対応します。LayerStack の数は、ファイルに保存されている数のまま変更しません。

進行度の係数はファイルに含まれていません。YaneuraOu は、`nn.bin` と同じディレクトリにある `progress.bin` から読み込みます。また、9 stack の `_k3k3` として保存されたネットワークには、元の進行度の bucket 数も記録されていません。
tatara のツールは保存された bucket 数で進行度を等分するため、このようなネットワークでは元の評価を再現できません。rshogi では bucket 数を別に指定できます。詳しくは[bucket の選び方](net-to-yaneuraou.ja.md#bucket-の選び方)を参照してください。

## 変換できない入力

- version、top-level、feature-transformer、各 LayerStack のハッシュのいずれかが、YaneuraOu SFNNwoPSQT の固定値と一致しません。SFNN ではないか、ファイルが破損しています。
- `ModelType` が `SFNNWithoutPsqt` ではない（PSQT がある）、特徴名が未知である、または head が DenseConcat になっています。
- `LayerStack=<n>` の値が、ネットワーク名の示す数と一致しません。
- 名前の末尾が `_k3k3_progress<N>` のような組み合わせになっているか、持ち駒や 9x9 の玉の位置を表すものなど、未対応の指定です。
- 指定した bucket の選び方とファイルが一致しません。`--assume-kingrank9` で既定の名前・`_k3k3` 以外のファイルを指定した場合や、`--assume-progresskpabs` で LayerStack が 10 個以上あるファイルを指定した場合が該当します。
- アーキテクチャ文字列の中で内容が食い違っています。たとえば、ネットワーク名と `Features` で FT の次元が異なる場合や、既定の名前なのに `HalfKA_hm2`、FT 1536 ではない場合です。
- 層のサイズが対応範囲外です。たとえば、FT の出力数が 32 の倍数でない場合や、大きすぎる場合です。

## ファイル形式

YaneuraOu SFNNwoPSQT の 4 つのハッシュ（version、top-level、feature-transformer、network）は、特徴の種類や層のサイズによらない固定値であり、変換時に検証します。

FT は、`COMPRESSED_LEB128` という文字列で始まる signed LEB128 のデータとして保存されています。実際の YaneuraOu のネットワークでは、その前に ASCII の `_` が付いていることがありますが、その場合は読み飛ばします。
全結合層は、bias が little-endian の i32 で保存され、続けて i8 の重みが行ごとに並んでいます。各行は 32 の倍数になるよう 0 でパディングされています。重みは YaneuraOu が SIMD 用に並べ替える前の順序で保存されているため、そのまま読み込みます。

量子化の scale は、FT が 127（QA）、全結合層の重みが 64（QB）、全結合層の bias が 8128（QA×QB）です。元の値へ戻す処理は `net_to_yo` の量子化と対になっているため、量子化した値は誤差なく復元されます。現在の形式で `fv_scale=28` の tatara の `.bin` であれば、`net_to_yo` で変換してから `net_from_yo` で戻すと、バイト単位で一致します。
YaneuraOu のファイルには `fv_scale` が含まれていないため、`net_from_yo` は常に `fv_scale=28` を書き込みます。変更する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照してください。
