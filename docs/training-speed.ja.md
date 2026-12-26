[English](training-speed.md) | **日本語**

# 学習の高速化

LayerStack の学習時間を短くする `nnue-train` の option を、試す順番に沿って説明します。
部分幅の `--threat-width` が必要な `--ft-pair-rows` を除き、どの option も Threat 特徴なしで使えます。
`--all-optim`、`--validation-rate`、`--skip-in-check` はどのアーキテクチャでも指定できます。
それ以外は、native CUDA backend で LayerStack を学習するときの option です。

## 試す順番

1. **`--all-optim`**: 数値の精度を下げて (FP16 と TF32)、計算を速くします。
2. **`--gpu-fast-paths`**: GPU の速い計算経路のうち、その構成で使えるものをまとめて有効にします。計算式と更新回数は変わりません。
3. **学習結果が変わる option**: `--ft-grad-keep` や `--ft-update-interval` などです。学習時間をさらに短くできますが、採用する前に、棋力への影響を自分の学習で確かめてください。

学習の log で `loader_wait` が大きい場合は、教師の読み込みが間に合っておらず、これらの option を使ってもあまり速くなりません。
先に[教師の読み込みが上限になっている場合](#教師の読み込みが上限になっている場合)を見てください。

次のコマンドは、1 と 2 を使う例です。`layerstack` の後ろに書いた option は `layerstack` 専用で、前に書くとエラーになります。
`--all-optim`、`--ft-grad-keep`、`--ft-qa`、`--ft-weight-qat`、`--ft-i8-clamp` は、前後どちらにも書けます。

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths
```

`--qat dense` は、出力層を量子化した値で学習する指定です ([Dense QAT](dense-qat.ja.md))。
速い計算経路のいくつかはこの指定を必要としますが、高速化のための option ではなく、学習方法の選択です。
指定しない場合、`--gpu-fast-paths` は該当する経路を外し、学習はそのまま進みます。

3 まで進む場合は、たとえば FT の勾配を一部の局面だけから求め、FT の重みを 3 step に 1 回更新します。

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim --ft-grad-keep 0.5 \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths --ft-update-interval 3
```

使うエンジンが FT の倍率 255 の net を読める場合は、`--ft-qa 255 --ft-weight-qat --ft-i8-clamp` も追加できます。
さらに `--ft-u8-activation` と `--ft-grad-keep-from-l1` も試せます。

## option の一覧

FT (feature transformer) は、最初にある最も大きな層です。
速さの目安は、DenseConcat、16 bucket、`--ft-out 1536`、`--batch-size 65536` で測った値です。
伸び率は GPU と構成によって変わります。複数の option を使ったときの伸び率は、それぞれの伸び率の足し算にはなりません。

### 丸め以外は学習結果が変わらない option

計算式と更新回数は変わりません。ただし丸めは変わることがあるため、option を付けない学習と重みが完全に一致するわけではありません。
`--all-optim` は計算の精度も下げるので、棋力に影響することがあります。

| option | 効果 | 必要な条件 | 速さの目安 |
| --- | --- | --- | --- |
| `--all-optim` | FT の重み・活性値・optimizer の状態を FP16 で持ち、行列積に TF32 を使う | TF32 の効果を得るには Ampere 以降の GPU | [README](../README.ja.md) を参照 |
| `--gpu-fast-paths` | [計算式を変えない option の表](#計算式を変えない速い計算経路)の上から 6 つのうち、その構成で使えるものを有効にする | なし (使えない経路は外される) | [計測例](#計測例)を参照 |
| `--ft-dense-rows N` | 出現回数の多い行の FT の勾配を、行列積で合計する | 1 未満の `--ft-grad-keep`、`--ft-fp16-out` | 自分の GPU で比べる |
| `--ft-lazy-moments` | 勾配の無い FT の行の moment を、次に使うときまで更新しない | ほとんどの構成で条件なし | 単独では計測の揺れ (約 2%) と区別できない |
| `--ft-pair-rows` | 特徴の組で勾配の和を共有する | 部分幅の Threat。1 未満の `--ft-grad-keep` とは併用不可 | `auto` のままでよい ([FT の勾配和の共有](#ft-の勾配和の共有)) |
| `--l1-shared-from-buckets` | L1 の共有重みの勾配を、各 bucket の勾配の和から求める | なし | 既定で有効 |
| `--blocking-gpu-wait` | GPU を待つ間、最大で CPU 1 コア分を空ける | なし | CPU が上限のときに効く |

### 学習結果が変わる option

どれも既定では無効です。棋力への影響は、自分の学習で確かめてください。

| option | 効果 | 主な条件 | 速さの目安 |
| --- | --- | --- | --- |
| `--ft-grad-keep R` | FT の重みの勾配を、無作為に選んだ一部の局面から求める | FT を固定しない学習 | [計測例](#計測例)を参照 |
| `--ft-update-interval K` | FT の重みを K step に 1 回更新する | 1 未満の `--ft-grad-keep`、`--optimizer ranger`、FP16 の FT の重みと活性値 | 計測例を参照 |
| `--ft-i8-clamp` | FT の重みを ±127 に収め、int8 で読む | `--ft-weight-qat`、`--ft-qa 255`、FP16 の FT の重みと活性値 | 計測例を参照 |
| `--ft-u8-activation` | FT の活性値を 1 byte で保存する | `--qat dense`、`--ft-i8-clamp` | 単独では計測の揺れ (約 2%) と区別できない |
| `--ft-grad-keep-from-l1` | `--ft-grad-keep` で使う局面を、FT の勾配を計算する前に選ぶ | 1 未満の `--ft-grad-keep`、`--ft-fp16-out`、L1 の出力が 64 以下 | RTX 5090 では、Threat の幅 512・全幅とも約 +6% |
| `--ft-grad-gather-i8` | FT の出力の勾配を int8 に丸めてから合計する | 1 未満の `--ft-grad-keep`、`--ft-fp16-out`、対応する gather | RTX 5090 では、全幅の Threat で約 +7%、幅 512 では差が見えない。RTX 3080 Ti では、幅 512 で約 +14%、全幅ではメモリ不足で動かない |

最後の 2 つの値は、`--ft-grad-keep`、`--ft-update-interval 3`、`--ft-i8-clamp` を使っている状態に追加したときの伸びです。

表の条件にある FP16 の指定 (`--ft-fp16` と `--ft-fp16-out`) は、`--all-optim` に含まれます。

### 計測例

RTX 3080 Ti、Threat 特徴なしで、option を順に追加したときの速さです。どの行も `--all-optim` と `--qat dense` を付けています。

| option | 万局面/秒 |
| --- | ---: |
| 高速化 option なし | 262 |
| `--ft-grad-keep 0.5` と、計算式を変えない option | 370 |
| + `--ft-update-interval 3` | 478 |
| + `--ft-i8-clamp` と、それを前提にする option | 543 |
| + `--ft-grad-keep-from-l1` | 594 |
| + `--ft-grad-gather-i8` (`TATARA_PARTIAL_GATHER=interleaved-tile` を指定) | 608 |

この GPU で `--ft-grad-gather-i8` を使うには、`TATARA_PARTIAL_GATHER` に `interleaved` か `interleaved-tile` を指定する必要があります。
指定しないと、起動時にエラーで止まります。

## 数値の精度を下げる (`--all-optim`)

`--all-optim` は、`--ft-fp16`、`--ft-fp16-out`、`--fp16-opt-state`、`--tf32` をまとめて有効にします。
一部だけを使う場合は、個別に指定します。`--ft-fp16-out` には `--ft-fp16` が必要です。
`--ft-fp16` と `--fp16-opt-state` は `simple` や `layerstack` の前にも書けますが、`--ft-fp16-out` と `--tf32` は後ろに書きます。

## 計算式を変えない速い計算経路

次の option は既定では無効です。それぞれの条件を満たせば、組み合わせて使えます。

| option | 効果 | 必要な条件 |
| --- | --- | --- |
| `--l1-skip-zero-shared` | dense QAT が L1 の共有重みを 0 に保っている間、FT の勾配で共有重みとの積を省く | `--qat dense`、`--ft-fp16-out`。L1 の出力が 64 を超える場合は `--l1-shared-from-buckets=true` も必要 (この場合は積がすでに省かれているので効果なし) |
| `--ft-grad-keep-norm-in-post` | `--ft-grad-keep` に使う勾配のノルムを、FT の出力の勾配を書き込むときに求める | 1 未満の `--ft-grad-keep`、`--ft-fp16-out`、L1 の出力が 64 以下。`--ft-grad-keep-from-l1` や、0 より大きい `--king-aux-weight` と併用すると効果なし |
| `--batch-dense-optimizer` | FT の重み以外の重みと bias をまとめて更新する | なし |
| `--l1-grad-from-levels` | L1 の重みの勾配を、整数の L1 の入力から求める | `--qat dense`、`--ft-fp16-out`、`--l1-shared-from-buckets=true` |
| `--fuse-ft-forward-post` | FT の和と L1 の入力を 1 回の処理で求める | `--qat dense`、`--ft-i8-clamp` |
| `--fuse-layerstack-tail` | L2、L3、loss とそれらの勾配を 1 つの kernel で求める | `--qat dense`、`--layerstack-head dense-concat`、L1 の出力が 16・32・48・64・80 のいずれか、L2 の出力が 64 以下 |
| `--ft-dense-rows N` | 出現回数の多い約 N 行の FT の勾配を、行列積で合計する。N は 4096 以下の 128 の倍数で、0 (既定) なら無効 | 1 未満の `--ft-grad-keep`、`--ft-fp16-out`。部分幅の `--threat-width` は 8 の倍数。`--freeze-ft`、`--psqt`、`--precision-steps` とは併用不可 |
| `--ft-lazy-moments` | 勾配の無い FT の行では、保存してある optimizer の moment を書き換えず、次に使うときに経過した step 数の分だけ減衰させる | 部分幅の `--threat-width` は 8 の倍数。`--freeze-ft`、`--psqt`、`--precision-steps` とは併用不可 |

`--l1-shared-from-buckets` は既定で有効です。

### `--gpu-fast-paths`

表の上から 6 つの option を有効にします。条件を満たさないものと、ほかの option との組み合わせで効果がなくなるものは外します。
有効にした option と、外した option とその理由は、起動時の log に出ます。外した option があっても、学習は続きます。
選択は学習の開始位置や終了位置に左右されないので、再開した学習でも同じ option が有効になります。
計算式と更新回数は変わりませんが、丸めは変わることがあります。棋力への影響は確かめていません。

`--ft-dense-rows`、`--ft-lazy-moments`、`--blocking-gpu-wait` と、学習結果が変わる option は、指定したとおりのままです。
QAT や `--ft-grad-keep` を自動で有効にすることもありません。
有効になった option は、`experiment.json` に 1 つずつ記録されます。
`--all-optim` とは別の option で、両方を同時に指定できます。

### 条件の検査と起動時の log

個別に指定した option が条件を満たさない場合は、起動時にエラーで止まります。
指定した option のうち、学習の最後まで効かないものと、QAT が始まってから効くものは、起動時の log に出ます。

`--eval-only` と `--rescore-input` では、上の表の option、`--gpu-fast-paths`、`--blocking-gpu-wait`、`--ft-update-interval`、
`--ft-u8-activation`、`--ft-grad-keep-from-l1`、`--ft-grad-gather-i8` は効果がなく、そのことが log に出ます。
1 未満の `--ft-grad-keep` を指定するとエラーになります。

## 学習結果が変わる option の詳細

### `--ft-grad-keep`

`--ft-grad-keep R` (0.05 以上 1 以下) は、FT の重みの勾配を、batch から無作為に選んだ一部の局面だけで求めます。
使う局面の割合は、およそ R です。勾配の大きい局面ほど高い確率で選び、選んだ局面の勾配はその確率で割ります。
そのため勾配の期待値は変わりませんが、ばらつきは大きくなります。
FT の bias の勾配は、`--ft-grad-keep-from-l1` を指定しない限り、すべての局面から求めます。

最初は 0.5 を試してください。値を小さくすると、ばらつきが大きく増えます。既定の 1 では、すべての局面を使います。
1 未満にすると `--ft-pair-rows auto` は無効になります。`--freeze-ft` や、正の値の `--ft-pair-rows` とは併用できません。

### `--ft-update-interval`

`--ft-update-interval K` (1、2、3、6 のいずれか) は、K step 分の勾配の和を使って、FT の重みを K step に 1 回更新します。
その間の学習率、weight decay、norm-loss はまとめて適用し、optimizer の 2 次の moment には、合計した勾配の 2 乗を使います。
FT の bias と、FT より後ろの層は、毎 step 更新します。既定の 1 では、FT の重みも毎 step 更新します。

superbatch の長さが K の倍数でなくても、superbatch の最後には必ず更新します。
新しい学習の最初の数 step は、optimizer が分散の推定値をまだ使わないため、毎 step 更新します。

必要な条件は、`--optimizer ranger` (既定)、1 未満の `--ft-grad-keep`、`--ft-factorize` (既定で有効)、`--ft-fp16`、`--ft-fp16-out` です。
部分幅の `--threat-width` は 8 の倍数にします。
`--freeze-ft`、`--psqt`、`--precision-steps`、正の値の `--ft-pair-rows`、0 より大きい `--ft-weight-clamp-i8-interval` とは併用できません。
この option に、FT の重みの範囲を制限する働きはありません。

### 学習の途中で値を切り替える

`--ft-grad-keep` と `--ft-update-interval` は、指定した superbatch から値を変えられます。

```text
--ft-update-interval 6,3@120   # 最初は 6、superbatch 120 から 3
--ft-grad-keep 0.35,0.5@81     # 最初は 0.35、superbatch 81 から 0.5
```

superbatch の番号は 2 以上で、小さい順に書きます。`--ft-grad-keep` で値を切り替える場合は、すべての値を 1 未満にします。
GPU のメモリは、最も大きい割合に合わせて確保します。
`experiment.json` には、切り替える場合は文字列、1 つの値の場合は数値で記録されます。

学習を再開するときは、同じ値を指定してください。値は superbatch の番号で決まるので、切り替える場合もほかの指定は要りません。

### `--ft-i8-clamp`

FT の forward で、factorizer を畳み込んだ重みを ±127 に収め、int8 にしたものを読みます。書き出す重みも同じ範囲に収めます。
どちらも FT の重みの QAT と同時に始まるので、`--ft-weight-qat-start-sb` で指定した superbatch より前は何も変わりません。

必要な条件は、`--ft-weight-qat`、`--ft-qa 255`、`--ft-fp16`、`--ft-fp16-out` です。
部分幅の `--threat-width` は 16 の倍数にします。1 局面で有効になる特徴は、視点ごとに 257 個以下でなければなりません。
環境変数 `TATARA_PARTIAL_FORWARD` を設定していると使えません。

`--ft-qa 255` を指定すると、書き出すファイルが変わります。エンジン側が FT の倍率 255 に対応している必要があり、
`--output-format yaneuraou` は使えません。

### `--ft-u8-activation`

範囲を制限した後の FT の活性値を、FP16 ではなく、1/255 刻みの 1 byte で保存します。
FT の出力を読み書きするメモリの転送量が半分になります。
L1 の入力は変わりませんが、FT の勾配は少し変わります。値がちょうど 0 か 255 の列では勾配が 0 になり、勾配に掛ける活性値には FP16 の丸めが入りません。
`--qat dense` と `--ft-i8-clamp` が必要で、0 より大きい `--king-aux-weight` とは併用できません。
両方の QAT が始まるまでは FP16 を使います。

### `--ft-grad-keep-from-l1`

`--ft-grad-keep` で使う局面を FT の勾配を計算する前に選び、選んだ局面だけで勾配を計算します。
局面を選ぶ確率は、L1 の入力での勾配のノルムに比例します。このノルムには FT の活性化関数の影響が入らないため、同じ割合でも、FT の重みの勾配のばらつきは既定の選び方より大きくなります。
FT の bias の勾配も、選んだ局面だけから求めます。どちらの勾配も、平均は変わりません。

1 未満の `--ft-grad-keep` と `--ft-fp16-out` が必要で、L1 の出力は 64 以下に限ります。
0 より大きい `--king-aux-weight` とは併用できません。併用した `--ft-grad-keep-norm-in-post` は効果がなくなります。

### `--ft-grad-gather-i8`

`--ft-grad-keep` で選んだ局面の FT の出力の勾配を int8 に丸めてから、特徴ごとに合計します。
倍率は局面ごとに、両視点を通した最大の絶対値から決めます。そのため、最大値の約 1/254 より小さい値は 0 になります。
`--ft-dense-rows` で合計する行は FP16 のままです。
GPU のメモリを、約 2 × batch size × `--ft-out` byte 多く使います。

1 未満の `--ft-grad-keep`、`--ft-fp16-out`、8192 以下の `--ft-out` と、両視点をまとめて読む gather が必要です。
部分幅の `--threat-width` は 8 の倍数にします。
L2 が 80 MiB 以上の GPU では、ほとんどの幅で、対応する gather が自動で選ばれます。
それ以外の GPU では、`TATARA_PARTIAL_GATHER` に `interleaved` か `interleaved-tile` を指定してください。
`--freeze-ft`、`--psqt`、`--precision-steps` とは併用できません。この節のほかの option とは併用できます。

FT の幅が広く、勾配が L2 cache に収まらない構成のための option です。効果は GPU と幅によって違うので、有無を比べて決めてください。

## 教師の読み込みが上限になっている場合

GPU が教師の読み込みを待っていると、ここまでの option の効果は表れません。
`[train] superbatch` の行の末尾で、学習スレッドが何を待っていたかが分かります。

| 値 | 意味 |
| --- | --- |
| `loader_wait` | 次の batch が dataloader から届くのを待った秒数 |
| `gpu_wait` | GPU の step や入力の転送が終わるのを待った秒数 |
| `late_steps` | 前の step を GPU が終えた後に発行した step の数 |

同じ行にある superbatch の時間 (`sb ...s`) と比べます。

- `loader_wait` が大きく、`late_steps` も多い場合は、教師の読み込みが上限です。GPU 向けの option はあまり効きません。
- `gpu_wait` が大きく、`loader_wait` が 0 に近い場合は、GPU が上限です。このページの option で速くなる可能性があります。

`experiment.json` にも、superbatch ごとに `loader_wait_secs`、`gpu_wait_secs`、`late_steps` として記録されます。
held-out validation にかかった時間は、これらの値にも `pos/s` にも含まれません。

教師の読み込みが上限の場合は、次の方法を試してください。

- `--threads` を増やします。CPU の物理コア数を目安にしてください。圧縮した教師 (`.psv.zst`) では、`--zstd-decode-threads` も増やします。
- `--blocking-gpu-wait` を試します。loss や入力の転送を待つスレッドが、繰り返し確認する代わりに休止するので、最大で CPU 1 コア分を dataloader やほかのプログラムに回せます。学習結果は変わりません。ただし、再び動き出すまでに時間がかかるため、GPU の step がとても短い場合は遅くなることがあります。
- `--skip-in-check` を使う場合は、王手の判定結果を一度書き出し、`--in-check-mask` で渡します。判定のための復号を省けます。batch の内容は変わりません。手順は[学習局面の間引き](training-quickstart.ja.md#学習局面の間引き)を参照してください。なお、`--skip-in-check` を使うかどうかで学習する局面が変わります。速さのためではなく、学習方法として選んでください。

`--validation-rate N` を指定すると、held-out validation を N superbatch ごとと最後の superbatch だけで行います。
検証に時間がかかる場合に全体の時間を短くできますが、`pos/s` は上がりません。
学習結果は変わりません。検証しなかった superbatch の `test_loss` は記録されません。
詳しくは [held-out validation](held-out-validation.ja.md) を参照してください。

## GPU による違い

### 自分の GPU で比べる

1. データと設定を同じにし、出力先だけを分けます。superbatch は 3 以上にします。
2. option なし、option ありの順に実行し、次に逆の順でもう一度実行します。
3. superbatch 2 以降の `pos/s` を比べます。最初の superbatch には、kernel と dataloader の準備の時間が入ります。
4. どの実行でも `loader_wait` が小さいことを確かめます。大きい場合は、教師の読み込みの速さを比べていることになります。

約 2% 以下の差は、何度測っても同じ向きに出る場合を除き、計測の揺れと考えてください。
QAT が始まってから効く option は、QAT が有効になっている状態で比べます。

### FT の勾配和の共有

通常は、`--ft-pair-rows` と `--l1-shared-from-buckets` を既定のままにしてかまいません。
`--ft-pair-rows auto` は、互いに重ならない特徴の組を最大 1,000 組選び、勾配の和を共有します。
有効になるのは、列の tile が GPU の L2 cache の半分を超えるために tile gather が自動で選ばれた場合だけです (L2 の大きさが分かり、80 MiB 未満の GPU)。
それ以外では上限が 0 になります。幅だけを理由に tile が選ばれた場合、`TATARA_PARTIAL_GATHER` で gather を指定した場合、
Threat の幅が 8 の倍数でない場合、評価やリスコアだけを行う場合も 0 です。上限と理由は起動時の log に出ます。

組を使うには、native CUDA で FT の重みを学習し、FT の出力を FP16 にする必要があります (`--all-optim`、または `--ft-fp16` と `--ft-fp16-out`)。
さらに、Threat が部分幅であること、両方の幅が 4 の倍数であること、有効な特徴が視点ごとに 256 個以下であること、`--ft-grad-keep` が既定の 1 であることが条件です。
条件を満たさない場合、`auto` は組を使いません。
使わない場合は `--ft-pair-rows 0`、上限を自分で決める場合は正の整数を指定します。

次の表は、FT 1536、Threat 512、16 bucket、batch size 65536 で、`--ft-grad-keep` を使わない場合の推奨値です。

| GPU | 自動で選ばれる gather | 推奨する `--ft-pair-rows` |
| --- | --- | --- |
| RTX 3080 Ti (L2 6 MiB) | tile | `auto` (1000 になる) |
| RTX 5090 (L2 約 96 MiB) | interleaved | `auto` (0 になる) |
| その他の GPU | L2 の大きさによる | まず `auto`。次に、上の手順で 0 と 1000 を比べる |

その他の GPU では、1000 のほうが 0 より何度測っても速ければ、1000 を指定します。

自動で選ばれた gather が interleaved か interleaved tile の場合は、組を使わないでください。組を使うと row gather に切り替わるためです。
tile gather の場合、実際の行には tile を使い、組には row gather を使います。
この構成では、組を使うと GPU のメモリが約 60 MiB 多く必要になります。`auto` では、そのメモリを確保できなければ組を使わずに学習を続けます。

組は、再開した場合も含めて、最初の学習 batch から選びます。その batch も通常どおり学習に使います。
同時に現れた回数を視点ごとに数え、両視点の分を合計します。特徴も組も、8 回以上現れたものだけが対象です。
駒と Threat のそれぞれの区分の中で、回数と行の幅の積が大きい順に選び、同点の場合は特徴の番号で決めます。1 つの特徴は 1 つの組にしか入りません。
checkpoint と書き出したファイルに、組の表は入りません。
`experiment.json` には、決まった上限を `params.ft_pair_rows`、選んだ組の数を `results.effective_ft_pair_rows` として記録します。

LayerStack の学習では、L1 の共有重みの勾配も、既定で各 bucket の勾配の和から求めます。TF32 を使う経路では、重みを先に足してから積を計算できます。
`--l1-shared-from-buckets` で明示的に有効にし、`--l1-shared-from-buckets=false` で無効にします。
`--ft-pair-rows` と `--l1-shared-from-buckets` は、学習の目的関数を変えません。
ただし、特に TF32 では浮動小数点の丸めが変わることがあり、その後の学習で重みの差が広がることがあります。

### gather の選び方

gather は、FT の勾配を特徴の行ごとに合計する GPU の kernel です。L2 cache の大きさ、batch size、幅から自動で選ばれます。
Threat が全幅の場合や Threat 特徴がない場合、L2 の大きい GPU では、勾配の計算に使う局面の FT の勾配が L2 に収まらず、そのうち 256 列分なら収まるときに interleaved tile gather を使います。

gather を比べるには、`TATARA_PARTIAL_GATHER` に `row`、`interleaved`、`tile`、`interleaved-tile` のいずれかを指定します。既定は `auto` です。
`tile` と `interleaved-tile` では、`interleaved-tile:512x4` のように、GPU の 1 block のスレッド数と特徴の行数も指定できます。
スレッド数は 1024 以下の 32 の倍数で、行数で割り切れる値にします。1 block が受け持つ列数は `2 * スレッド数 / 行数` です。

この環境変数が効くのは、native CUDA の学習で FT の出力を FP16 にし、両方の幅が 4 の倍数で、次のどれかを使う場合です:
部分幅の `--threat-width`、`--ft-i8-clamp`、`--ft-grad-gather-i8`、`--threat-square-factorize`、`--king-region-factorize`、
`--king-relative-factorize`、2 以上の `--ft-update-interval`。
interleaved と interleaved tile には、Threat の幅が 8 の倍数であることと、`--psqt` を使わないことも必要です。
`--ft-grad-keep` を使わない tile gather でも、Threat の幅を 8 の倍数にする必要があります。条件を満たさない場合は row gather になります。
起動時の log には、特徴の組を準備する前に選ばれた gather の名前か、環境変数が効かないことが出ます。

### optimizer の 1 スレッドが受け持つ行数

FT の optimizer では、GPU の 1 スレッドが受け持つ行数を、L2 が 80 MiB 以上なら 8、それ以外なら 4 にします。
比べる場合は、`TATARA_FT_OPTIMIZER_ROWS` に `2`、`4`、`8`、`16` のいずれかを指定します。既定は `auto` で、行数は起動時の log に出ます。
その回の更新の結果は変わりませんが、`--norm-loss` を使う場合は、次の更新で使う列のノルムの丸めが変わることがあります。

## 関連するページ

- [学習 Quickstart](training-quickstart.ja.md): 学習の手順と主な option
- [Threat の部分幅](partial-threat-width.ja.md): Threat の行を狭くして FT を小さくする設定
- [Dense QAT](dense-qat.ja.md): `--qat dense` と warmup
- [`bench-pos`](bench-pos.ja.md): 実データを使った、再現できる速度の計測
