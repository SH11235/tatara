[English](training-speed.md) | **日本語**

# 学習の高速化

LayerStack の学習時間を短くする `nnue-train` の option を、試す順番に沿って説明します。
`--ft-pair-rows` は部分幅の `--threat-width` を必要としますが、それ以外の option はすべて Threat 特徴なしで使えます。
`--all-optim`、`--validation-rate`、`--skip-in-check` はどのアーキテクチャでも指定できます。
それ以外は、native CUDA backend で LayerStack を学習するときに使う option です。

## 試す順番

1. **`--all-optim`**: FP16 と TF32 を使って数値精度を下げ、計算を速くします。
2. **`--gpu-fast-paths`**: GPU の高速な計算経路のうち、現在の構成で使えるものをまとめて有効にします。勾配に使う局面の選び方と更新回数は変わりませんが、丸めの結果は変わります。
3. **学習結果が変わる option**: `--ft-grad-keep` や `--ft-update-interval` などが該当します。学習時間をさらに短くできますが、採用する前に自分の学習で棋力への影響を確認してください。

学習の log で `loader_wait` が大きい場合は、教師の読み込みが追いついていないため、これらの option を使ってもあまり速くなりません。
先に[教師データの読み込みがボトルネックになっている場合](#教師データの読み込みがボトルネックになっている場合)を参照してください。

次は 1 と 2 を組み合わせた実行例です。`layerstack` の後ろに書かれている option は `layerstack` 専用のため、前に書くとエラーになります。
一方で、`--all-optim`、`--ft-grad-keep`、`--ft-qa`、`--ft-weight-qat`、`--ft-i8-clamp` は前後どちらにも書けます。

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths
```

`--qat dense` は、出力層を量子化した値で学習するための指定です ([Dense QAT](dense-qat.ja.md))。
高速な計算経路の中にはこの指定を必要とするものもありますが、高速化のための option ではなく学習方法の選択です。
指定しなかった場合、`--gpu-fast-paths` は該当する経路を外してそのまま学習を進めます。

3 まで進む場合は、たとえば一部の局面だけから FT の勾配を求め、FT の重みを 3 step に 1 回更新します。

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim --ft-grad-keep 0.5 \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths --ft-update-interval 3
```

使用するエンジンが FT の倍率 255 の net を読み込める場合は、`--ft-qa 255 --ft-weight-qat --ft-i8-clamp` も追加できます。
この場合、`--gpu-fast-paths` で有効になる経路も増えます。さらに、`--ft-grad-keep-from-l1` も試せます。

## option の一覧

FT (feature transformer) は、先頭にある最も大きな層です。
以下の速さの目安は、DenseConcat、16 bucket、`--ft-out 1536`、`--batch-size 65536` の構成で計測した値です。
高速化の伸び率は GPU や構成によって異なります。また、複数の option を組み合わせても、それぞれの伸び率を足し合わせた結果にはなりません。

### 丸め以外は学習結果が変わらない option

計算式と更新回数は変わりませんが、丸めの挙動が変わることがあるため、option を付けない場合と重みが完全に一致するわけではありません。
`--ft-u8-activation` と `--ft-grad-gather-i8` は値を 1 byte に丸めて持つため、ほかの option より丸めの幅が大きくなります。
また、`--all-optim` は計算精度も下げるため、棋力に影響が出ることがあります。

| option | 効果 | 必要な条件 | 速さの目安 |
| --- | --- | --- | --- |
| `--all-optim` | FT の重み・活性値・optimizer の状態を FP16 で保持し、行列積に TF32 を使う | TF32 の効果を得るには Ampere 以降の GPU が必要 | [README](../README.ja.md) を参照 |
| `--gpu-fast-paths` | [計算式を変えない option の表](#計算式を変えない高速化-option)にある option のうち、現在の構成で使えるものを有効にする | なし (使えない経路は外される) | [計測例](#計測例)を参照 |
| `--ft-dense-rows N` | 出現回数の多い FT の行について、勾配を行列積で合計する | `--ft-grad-keep` が 1 未満、`--ft-fp16-out` | RTX 5090 では、384 行で約 +6% |
| `--ft-lazy-moments` | 勾配がない FT の行について、moment を次に使うときまで更新しない | ほとんどの構成で条件なし | 単独では計測のばらつき (約 2%) と区別できない |
| `--ft-u8-activation` | FT の活性値を 1 byte で保存する | `--qat dense`、`--ft-i8-clamp` | 単独では計測のばらつき (約 2%) と区別できない |
| `--ft-grad-gather-i8` | FT の出力勾配を int8 に丸めてから合計する | `--ft-grad-keep` が 1 未満、`--ft-fp16-out` | RTX 5090 では、FT 1536 (Threat 幅 512・全幅) で約 +3〜5%、FT 3072 (全幅) で約 +9% |
| `--ft-pair-rows` | 特徴の組で勾配の和を共有する | 部分幅の Threat。`--ft-grad-keep` が 1 未満の場合は併用不可 | `auto` のままでよい ([FT の勾配和の共有](#ft-の勾配和の共有)) |
| `--l1-shared-from-buckets` | L1 の共有重みの勾配を、各 bucket の勾配の和から求める | なし | 既定で有効 |
| `--blocking-gpu-wait` | GPU の完了を待つ間、最大で CPU 1 コア分を空ける | なし | CPU が上限に達しているときに効く |

### 学習結果が変わる option

いずれも既定では無効です。棋力への影響は、自分の学習で確認してください。

| option | 効果 | 主な条件 | 速さの目安 |
| --- | --- | --- | --- |
| `--ft-grad-keep R` | 無作為に選んだ一部の局面から FT の重みの勾配を求める | FT を固定しない学習 | [計測例](#計測例)を参照 |
| `--ft-update-interval K` | FT の重みを K step に 1 回更新する | `--ft-grad-keep` が 1 未満、`--optimizer ranger`、FT の重みと活性値が FP16。`--init-from` とは併用不可 | 計測例を参照 |
| `--ft-i8-clamp` | FT の重みを ±127 に収め、int8 で読み込む | `--ft-weight-qat`、`--ft-qa 255`、FT の重みと活性値が FP16 | 計測例を参照 |
| `--ft-grad-keep-from-l1` | `--ft-grad-keep` で使う局面を、FT の勾配を計算する前に選ぶ | `--ft-grad-keep` が 1 未満、`--ft-fp16-out`、L1 の出力が 64 以下 | RTX 5090 では、Threat 幅 512・全幅ともに約 +6% |

`--ft-dense-rows`、`--ft-grad-gather-i8`、`--ft-grad-keep-from-l1` の値は、`--ft-grad-keep`、`--ft-update-interval 3`、`--ft-i8-clamp` を有効にした状態に追加したときの伸び率です。

なお、表の条件にある FP16 関連の指定 (`--ft-fp16` と `--ft-fp16-out`) は、`--all-optim` に含まれています。

### 計測例

RTX 3080 Ti を用い、Threat 特徴なしの条件で option を順に追加したときの学習速度です。すべての行で `--all-optim` と `--qat dense` を指定しています。

| option | 万局面/秒 |
| --- | ---: |
| 高速化 option なし | 262 |
| `--ft-grad-keep 0.5` と、`--ft-i8-clamp` を前提としない経路 (`--ft-grad-gather-i8` を除く) | 370 |
| + `--ft-update-interval 3` | 478 |
| + `--ft-i8-clamp` とそれを前提とする option | 543 |
| + `--ft-grad-keep-from-l1` | 594 |
| + `--ft-grad-gather-i8` | 608 |

## 数値の精度を下げる (`--all-optim`)

`--all-optim` を指定すると、`--ft-fp16`、`--ft-fp16-out`、`--fp16-opt-state`、`--tf32` がまとめて有効になります。
一部だけを使いたい場合は、個別に指定してください。なお、`--ft-fp16-out` を使うには `--ft-fp16` が必要です。
また、`--ft-fp16` と `--fp16-opt-state` は `simple` や `layerstack` の前にも書けますが、`--ft-fp16-out` と `--tf32` は後ろに書きます。

## 計算式を変えない高速化 option

次の option は既定では無効です。それぞれの条件を満たせば、組み合わせて使えます。

| option | 効果 | 必要な条件 |
| --- | --- | --- |
| `--l1-skip-zero-shared` | dense QAT で L1 の共有重みが 0 に保たれている間、FT の勾配計算で共有重みとの積を省く | `--qat dense`、`--ft-fp16-out`。L1 の出力が 64 を超える場合は `--l1-shared-from-buckets=true` も必要 (この場合、積はすでに省かれているため効果なし) |
| `--ft-grad-keep-norm-in-post` | `--ft-grad-keep` で使う勾配のノルムを、FT 出力の勾配を書き込む際に計算する | `--ft-grad-keep` が 1 未満、`--ft-fp16-out`、L1 の出力が 64 以下。`--ft-grad-keep-from-l1` または 0 より大きい `--king-aux-weight` と併用すると効果なし |
| `--batch-dense-optimizer` | FT の重み以外の重みと bias をまとめて更新する | なし |
| `--l1-grad-from-levels` | 整数の L1 入力から L1 の重みの勾配を計算する | `--qat dense`、`--ft-fp16-out`、`--l1-shared-from-buckets=true` |
| `--fuse-ft-forward-post` | FT の和と L1 入力を 1 回の処理でまとめて計算する | `--qat dense`、`--ft-i8-clamp` |
| `--fuse-layerstack-tail` | L2、L3、loss とそれらの勾配を 1 つの kernel で計算する | `--qat dense`、`--layerstack-head dense-concat`、L1 の出力が 16・32・48・64・80 のいずれか、L2 の出力が 64 以下 |
| `--ft-dense-rows N` | FT の勾配のうち、出現回数の多い約 N 行を行列積で合計する。N は 4096 以下の 128 の倍数。既定では無効で、`--gpu-fast-paths` を指定すると 384 になる。0 を指定すると常に無効 | `--ft-grad-keep` が 1 未満、`--ft-fp16-out`。部分幅の `--threat-width` は 8 の倍数。`--freeze-ft`、`--psqt`、`--precision-steps` とは併用不可 |
| `--ft-u8-activation` | FT の活性値を 1/255 刻みの 1 byte で保存する ([詳細](#--ft-u8-activation)) | `--qat dense`、`--ft-i8-clamp`。0 より大きい `--king-aux-weight` とは併用不可 |
| `--ft-grad-gather-i8` | FT の出力勾配を int8 に丸めてから合計する ([詳細](#--ft-grad-gather-i8)) | `--ft-grad-keep` が 1 未満、`--ft-fp16-out`、8192 以下の `--ft-out`。`TATARA_PARTIAL_GATHER` に `row` または `tile` を指定した場合は使えない。部分幅の `--threat-width` は 8 の倍数。`--freeze-ft`、`--psqt`、`--precision-steps` とは併用不可 |
| `--ft-lazy-moments` | 勾配のない FT の行では、保存されている optimizer の moment を書き換えず、次に使うときに経過した step 数分だけ減衰させる | 部分幅の `--threat-width` は 8 の倍数。`--freeze-ft`、`--psqt`、`--precision-steps` とは併用不可 |

`--l1-shared-from-buckets` は既定で有効です。

### `--gpu-fast-paths`

上の表の option をまとめて有効にします。条件を満たさない option や、ほかの option との組み合わせで効果がなくなる option は自動で除外されます。
有効になった option、除外された option、およびその理由は、起動時の log に出力されます。除外された option があっても、学習はそのまま続行されます。
どの option が選ばれるかは学習の開始位置や終了位置に左右されないため、GPU メモリが足りていれば、学習を再開した場合も同じ option が有効になります。
勾配に使う局面の選び方と更新回数は変わりませんが、丸めの結果は変わります。`--ft-grad-keep` で選ばれる局面も、丸めの違いで一部が入れ替わることがあります。棋力への影響は確認していません。

`--ft-dense-rows` に値を指定すると、その値が使われます。0 を指定すると対象から外れます。
`--ft-grad-gather-i8` と `--ft-dense-rows` を有効にすると、使用する GPU メモリが増えます。起動時にメモリが足りない場合は、この順に、足りるまで対象から外れます。
個別に指定した option は外れません。空きメモリが異なる環境で再開すると選択が変わり、別の recipe として記録されることがあります。

`--blocking-gpu-wait` と、学習結果が変わる option は、指定した設定がそのまま使われます。
QAT や `--ft-grad-keep` が自動で有効になることもありません。
有効になった option は、`experiment.json` に 1 つずつ記録されます。
`--all-optim` とは別の option であり、両方を同時に指定できます。

### 条件チェックと起動時の log

個別に指定した option が条件を満たさない場合は、起動時にエラーで終了します。
指定した option のうち、学習の最後まで効果がないものと、QAT が始まってから効果が出るものは、起動時の log に出力されます。

`--eval-only` や `--rescore-input` を指定した場合、上の表の option、`--gpu-fast-paths`、`--blocking-gpu-wait`、`--ft-update-interval`、`--ft-u8-activation`、`--ft-grad-keep-from-l1`、`--ft-grad-gather-i8` は効果がなく、その旨が log に出力されます。
`--eval-only` や `--rescore-input` と一緒に `--ft-grad-keep` へ 1 未満の値を指定すると、エラーになります。

### `--ft-u8-activation`

範囲を制限した後の FT の活性値を、FP16 ではなく 1/255 刻みの 1 byte で保存します。
これにより、FT の出力を読み書きする際のメモリ転送量が半分になります。
L1 の入力は変わりませんが、FT の勾配は少し変わります。値がちょうど 0 または 255 の列では勾配が 0 になり、勾配に掛ける活性値には FP16 の丸めが入りません。
使用するには `--qat dense` と `--ft-i8-clamp` が必要で、0 より大きい `--king-aux-weight` とは併用できません。
両方の QAT が始まるまでは FP16 が使われます。

### `--ft-grad-gather-i8`

`--ft-grad-keep` で選んだ局面について、FT 出力の勾配を int8 に丸めてから特徴ごとに合計します。
倍率は、局面ごとに FT の列を先頭から 128 列ずつに区切り、各区間で両視点を通じた絶対値の最大値から決めます。そのため、区間の最大値の約 1/254 より小さい値は 0 になります。
なお、`--ft-dense-rows` で合計する行は FP16 のままです。
また、GPU メモリを batch size × (2 × `--ft-out` + 4 × ceil(`--ft-out` / 128)) byte 多く消費します。gather が interleaved tile に切り替わる場合は、さらに 4 × (FT の入力の特徴数 + 1 + batch size × 視点ごとの有効な特徴の上限) byte が必要です。

使用するには、1 未満の `--ft-grad-keep`、`--ft-fp16-out`、8192 以下の `--ft-out` が必要です。
部分幅の `--threat-width` は 8 の倍数にする必要があります。
勾配は、両視点をまとめて読み込む gather で合計します。自動で選ばれた gather が視点ごとに読み込むもの (row または tile) だった場合は、interleaved tile に切り替わります。
`TATARA_PARTIAL_GATHER` を指定する場合は、`auto`、`interleaved`、`interleaved-tile` のいずれかにしてください ([gather の選び方](#gather-の選び方)を参照)。
`--freeze-ft`、`--psqt`、`--precision-steps` とは併用できませんが、ほかの高速化 option とは併用できます。

FT の幅が広く、勾配が L2 cache に収まらない構成向けの option です。効果は GPU や幅によって異なるため、有効・無効を比較して判断してください。

## 学習結果が変わる option の詳細

### `--ft-grad-keep`

`--ft-grad-keep R` (0.05 以上 1 以下) を指定すると、batch から無作為に選んだ一部の局面だけを使って FT の重みの勾配を計算します。
使用される局面の割合はおよそ R です。勾配が大きい局面ほど高い確率で選ばれ、選ばれた局面の勾配はその確率で割られます。
このため勾配の期待値は変わりませんが、ばらつきが大きくなります。
局面を選ぶ seed には、shuffle のバッファを使わない場合でも `--teacher-shuffle-seed` の値を使います。同じ学習を再現するときは、同じ seed を指定してください。
FT の bias の勾配については、`--ft-grad-keep-from-l1` を指定しない限り、すべての局面から計算します。

最初は 0.5 を試してみてください。値を小さくすると、ばらつきが大きく増えます。既定値の 1 では、すべての局面を使います。
1 未満にすると、`--ft-pair-rows auto` は無効になります。また、`--freeze-ft` や正の値の `--ft-pair-rows` とは併用できません。

### `--ft-update-interval`

`--ft-update-interval K` (1、2、3、6 のいずれか) を指定すると、K step 分の勾配を合計して、FT の重みを K step に 1 回更新します。
その間の学習率、weight decay、norm-loss はまとめて適用され、optimizer の 2 次の moment には合計した勾配の 2 乗が使われます。
FT の bias と FT より後ろの層は、毎 step 更新されます。既定値の 1 では、FT の重みも毎 step 更新されます。

superbatch の長さが K の倍数でなくても、superbatch の最後には必ず更新が行われます。
また、新規学習の最初の数 step では optimizer が分散の推定値をまだ使わないため、毎 step 更新されます。

K を 2 以上にするには、`--optimizer ranger` (既定)、1 未満の `--ft-grad-keep`、`--ft-factorize` (既定で有効)、`--ft-fp16`、`--ft-fp16-out` が必要です。
部分幅の `--threat-width` は 8 の倍数にする必要があります。
`--freeze-ft`、`--psqt`、`--precision-steps`、正の値の `--ft-pair-rows`、0 より大きい `--ft-weight-clamp-i8-interval` とは併用できません。
`--init-from` も、使うと FT factorizer が無効になるため併用できません。
環境変数 `TATARA_PARTIAL_FOLD` は未設定にするか、`fused` を設定してください。
なお、この option には FT の重みの範囲を制限する働きはありません。

### 学習の途中で値を切り替える

`--ft-grad-keep` と `--ft-update-interval` は、指定した superbatch から値を切り替えられます。

```text
--ft-update-interval 6,3@120   # 最初は 6、superbatch 120 から 3
--ft-grad-keep 0.35,0.5@81     # 最初は 0.35、superbatch 81 から 0.5
```

superbatch の番号は 2 以上を指定し、小さい順に記述します。`--ft-grad-keep` で値を切り替える場合は、すべての値を 1 未満にする必要があります。
GPU メモリは、指定した中で最も大きい割合に合わせて確保されます。
`experiment.json` には、途中で切り替える場合は文字列として、値が 1 つの場合は数値として記録されます。

学習を再開するときも、同じ指定をそのまま渡してください。適用される値は superbatch の番号で決まるため、途中で切り替える場合でも追加の指定は不要です。

### `--ft-i8-clamp`

FT の forward で、factorizer を畳み込んだ重みを ±127 に収めて int8 にしたものを読み込みます。書き出す重みも同じ範囲に収めます。
いずれも FT の重みの QAT と同時に始まるため、`--ft-weight-qat-start-sb` で指定した superbatch より前では動作は変わりません。

使用するには、`--ft-weight-qat`、`--ft-qa 255`、`--ft-fp16`、`--ft-fp16-out` が必要です。
部分幅の `--threat-width` は 16 の倍数にする必要があります。また、1 局面で有効になる特徴は、視点ごとに 257 個以下でなければなりません。
環境変数 `TATARA_PARTIAL_FORWARD` が設定されている場合は使えません。また、`--precision-steps` とは併用できません。

`--ft-qa 255` を指定すると書き出されるファイルが変わります。エンジン側が FT の倍率 255 に対応している必要があり、`--output-format yaneuraou` は使えません。

### `--ft-grad-keep-from-l1`

`--ft-grad-keep` で使用する局面を FT の勾配計算の前に選び、選ばれた局面だけを対象に勾配を計算します。
各局面が選ばれる確率は、L1 入力における勾配のノルムに比例します。このノルムには FT の活性化関数の影響が含まれないため、同じ割合でも、FT の重みの勾配のばらつきは既定の選び方より大きくなります。
FT の bias の勾配も、選んだ局面だけから計算します。どちらの勾配も平均は変わりません。

使用するには 1 未満の `--ft-grad-keep` と `--ft-fp16-out` が必要で、L1 の出力は 64 以下に限られます。
0 より大きい `--king-aux-weight` とは併用できません。また、`--ft-grad-keep-norm-in-post` と併用した場合、`--ft-grad-keep-norm-in-post` の効果はなくなります。

## 教師データの読み込みがボトルネックになっている場合

GPU が教師データの読み込みを待っている状態では、ここまでの option の効果は出ません。
`[train] superbatch` 行の末尾を見れば、学習スレッドが何を待っていたかが分かります。

| 値 | 意味 |
| --- | --- |
| `loader_wait` | dataloader から次の batch が届くのを待った秒数 |
| `gpu_wait` | GPU の step や入力転送の完了を待った秒数 |
| `late_steps` | GPU が前の step を終えた後に発行された step の数 |

これらの値は、同じ行にある superbatch の所要時間 (`sb ...s`) と見比べて判断します。

- `loader_wait` が大きく、`late_steps` も多い場合は、教師データの読み込みがボトルネックになっています。GPU 向けの option はあまり効きません。
- `gpu_wait` が大きく、`loader_wait` が 0 に近い場合は、GPU がボトルネックになっています。このページの option で高速化できる可能性があります。

`experiment.json` にも、superbatch ごとに `loader_wait_secs`、`gpu_wait_secs`、`late_steps` として記録されます。
なお、held-out validation にかかった時間は、これらの値にも `pos/s` にも含まれません。

教師データの読み込みがボトルネックになっている場合は、次の方法を試してください。

- `--threads` を増やします。目安は CPU の物理コア数です。圧縮された教師データ (`.psv.zst`) を使う場合は、`--zstd-decode-threads` も増やします。
- `--blocking-gpu-wait` を試します。loss や入力転送の完了を待つスレッドが、繰り返し確認する代わりに休止するようになるため、最大で CPU 1 コア分を dataloader やほかのプログラムに回せます。学習結果は変わりません。ただし、スレッドが再び動き出すまでに時間がかかるため、GPU の step がごく短い場合は遅くなることがあります。
- `--skip-in-check` を使う場合は、あらかじめ王手の判定結果を書き出しておき、`--in-check-mask` で渡します。これにより判定のための復号を省けます。batch の内容は変わりません。手順は[学習局面の間引き](training-quickstart.ja.md#学習局面の間引き)を参照してください。なお、`--skip-in-check` を使うかどうかで学習する局面が変わります。高速化のためではなく、学習方法として選んでください。

`--validation-rate N` を指定すると、held-out validation を N superbatch ごとと最後の superbatch でのみ実行します。
検証に時間がかかっている場合は全体の処理時間を短縮できますが、`pos/s` は上がりません。
学習結果も変わりません。検証しなかった superbatch の `test_loss` は記録されません。
詳しくは [held-out validation](held-out-validation.ja.md) を参照してください。

## GPU ごとの違い

### 手元の GPU で比べる

1. データと設定を揃え、出力先だけを分けます。superbatch は 3 以上にします。
2. option なし、option ありの順に実行し、次に逆の順でもう一度実行します。
3. superbatch 2 以降の `pos/s` を比べます。最初の superbatch には、kernel や dataloader の準備時間が含まれるためです。
4. どの実行でも `loader_wait` が小さいことを確認します。大きい場合は、教師データの読み込み速度を比べていることになります。

約 2% 以下の差は、何度測っても同じ傾向が出る場合を除き、計測のばらつきと考えてください。
QAT が始まってから効く option は、QAT が有効になっている状態で比べます。

### FT の勾配和の共有

通常は、`--ft-pair-rows` と `--l1-shared-from-buckets` は既定のままにしておいてかまいません。
`--ft-pair-rows auto` では、互いに重複しない特徴のペアを最大 1,000 組選び、勾配の和を共有します。
これが有効になるのは、列の tile が GPU の L2 cache の半分を超えるために tile gather が自動で選ばれた場合のみです (L2 の容量を取得でき、80 MiB 未満の GPU)。
それ以外の場合は上限が 0 になります。幅だけを理由に tile が選ばれた場合、`TATARA_PARTIAL_GATHER` で gather を指定した場合、Threat の幅が 8 の倍数でない場合、評価やリスコアだけを行う場合も 0 です。決まった上限と理由は起動時の log に出力されます。

特徴のペアを使うには、native CUDA で FT の重みを学習し、FT の出力を FP16 にする必要があります (`--all-optim`、または `--ft-fp16` と `--ft-fp16-out`)。
さらに、Threat が部分幅であること、両方の幅が 4 の倍数であること、視点ごとの有効な特徴が 256 個以下であること、`--ft-grad-keep` が既定の 1 であることが条件です。
条件を満たさない場合、`auto` ではペアを使いません。
使わない場合は `--ft-pair-rows 0`、上限を自分で決める場合は正の整数を指定します。

次の表は、FT 1536、Threat 512、16 bucket、batch size 65536 で、`--ft-grad-keep` を使わない場合の推奨値です。

| GPU | 自動で選ばれる gather | 推奨する `--ft-pair-rows` |
| --- | --- | --- |
| RTX 3080 Ti (L2 6 MiB) | tile | `auto` (1000 になる) |
| RTX 5090 (L2 約 96 MiB) | interleaved | `auto` (0 になる) |
| その他の GPU | L2 の容量による | まず `auto`。次に、上の手順で 0 と 1000 を比較 |

その他の GPU では、何度測っても 1000 のほうが 0 より速ければ、1000 を指定します。

自動で選ばれた gather が interleaved または interleaved tile の場合は、ペアを使わないでください。ペアを使うと row gather に切り替わってしまうためです。
tile gather の場合は、実際の行に tile を使い、ペアには row gather を使います。
この構成では、ペアを使うと GPU メモリが約 60 MiB 多く必要になります。`auto` の場合、そのメモリを確保できなければペアを使わずに学習を続けます。

ペアは、再開した場合も含め、最初の学習 batch から選びます。その batch も通常どおり学習に使います。
特徴どうしが同時に出現した回数を視点ごとに数え、両視点の分を合計します。特徴もペアも、8 回以上出現したものだけが対象です。
駒と Threat それぞれの区分の中で、出現回数と行の幅の積が大きい順に選び、同点の場合は特徴の番号で決めます。1 つの特徴は 1 つのペアにしか含まれません。
checkpoint や書き出したファイルには、ペアの表は含まれません。
`experiment.json` には、決まった上限が `params.ft_pair_rows`、選ばれたペアの数が `results.effective_ft_pair_rows` として記録されます。

LayerStack の学習では、L1 の共有重みの勾配も、既定で各 bucket の勾配の和から求めます。TF32 を使う経路では、先に重みを足してから積を計算できます。
明示的に有効にするには `--l1-shared-from-buckets`、無効にするには `--l1-shared-from-buckets=false` を指定します。
`--ft-pair-rows` と `--l1-shared-from-buckets` は、どちらも学習の目的関数を変えません。
ただし、特に TF32 では浮動小数点の丸めが変わることがあり、その後の学習で重みの差が広がる場合があります。

### gather の選び方

gather は、FT の勾配を特徴の行ごとに合計する GPU の kernel です。L2 cache の容量、batch size、幅をもとに自動で選ばれます。
`--ft-out` と Threat の幅の合計が 5120 以上の場合は、どの GPU でも tile gather を使います (Threat 特徴がなければ、Threat の幅は 0 とみなします)。
合計が 5120 未満で、Threat が全幅か、Threat 特徴がない場合は、L2 が 80 MiB 以上の GPU で、勾配計算に使う局面の FT 勾配全体は L2 に収まらないものの、そのうち 256 列分なら収まるときに interleaved tile gather を使います。

`--ft-grad-gather-i8` を使う場合は、どちらの条件でも row や tile の代わりに interleaved tile gather を使います。

gather を比べるには、`TATARA_PARTIAL_GATHER` に `row`、`interleaved`、`tile`、`interleaved-tile` のいずれかを指定します。既定値は `auto` です。
`tile` と `interleaved-tile` では、`interleaved-tile:512x4` のように、GPU の 1 block あたりのスレッド数と特徴の行数も指定できます。
スレッド数は 1024 以下の 32 の倍数で、行数で割り切れる値にしてください。1 block が担当する列数は `2 * スレッド数 / 行数` で、`--ft-grad-gather-i8` を使う場合はその 2 倍です。

この環境変数が有効になるのは、native CUDA の学習で FT の出力を FP16 にし、両方の幅が 4 の倍数で、かつ次のいずれかを使う場合です。
対象は、部分幅の `--threat-width`、`--ft-i8-clamp`、`--ft-grad-gather-i8`、1 未満の `--ft-grad-keep` と組み合わせた `--gpu-fast-paths`、`--threat-square-factorize`、`--king-region-factorize`、`--king-relative-factorize`、2 以上の `--ft-update-interval` です。
さらに、interleaved と interleaved tile には、Threat の幅が 8 の倍数であることと、`--psqt` を使わないことも必要です。
`--ft-grad-keep` を使わない tile gather でも、Threat の幅が 8 の倍数である必要があります。条件を満たさない場合は row gather になります。
起動時の log には、特徴のペアを準備する前に選ばれた gather の名前か、環境変数が効かないことが出力されます。

### optimizer で 1 スレッドが担当する行数

FT の optimizer では、GPU の 1 スレッドが担当する行数を、L2 が 80 MiB 以上なら 8、それ以外なら 4 にします。
設定を比べる場合は、`TATARA_FT_OPTIMIZER_ROWS` に `2`、`4`、`8`、`16` のいずれかを指定します。既定値は `auto` で、選ばれた行数は起動時の log に出力されます。
この設定を変えてもその回の更新結果は変わりませんが、`--norm-loss` を使う場合は、次の更新で使う列のノルムの丸めが変わることがあります。

## 関連ページ

- [学習クイックスタート](training-quickstart.ja.md): 学習の手順と主な option
- [Threat の部分幅](partial-threat-width.ja.md): Threat の行を狭くして FT を小さくする設定
- [Dense QAT](dense-qat.ja.md): `--qat dense` と warmup
- [`bench-pos`](bench-pos.ja.md): 実データを使った再現可能な速度計測
