[English](training-quickstart.md) | **日本語**

# 学習 Quickstart

`nnue-train` で将棋 NNUE を一から学習する手順と、よく変える option を説明する。
公式に対応している GPU は Ampere 以降 (sm_80+)。既定のビルドは、搭載している GPU の
compute capability を `nvidia-smi` で自動検出する (Turing も検出できる)。
toolchain と CUDA / NVCC の準備は [docs/setup.ja.md](setup.ja.md) を参照。

学習する NNUE は、アーキテクチャ (`simple` / `layerstack`) と入力 feature set を選んで
決める (選択肢は [README](../README.ja.md) の「学習できる NNUE」を参照)。
このページでは、次の 2 つの構成を例に手順を示す。

- **例 1: HalfKP NNUE** (`simple` アーキテクチャ) — 最小の構成。bucket を使わないので準備が少ない
- **例 2: LayerStack NNUE** — 局面の進行度で分けた bucket (既定は 8 個) を使う構成

目次:

- [必要な入力](#必要な入力)、[チェックポイントの保存先](#チェックポイントの保存先)
- [例 1: HalfKP (simple)](#例-1-halfkp-nnue-を学習-simple-アーキ)、[例 2: LayerStack](#例-2-layerstack-nnue-を学習)
- [GPU ごとの速度の設定](#gpu-ごとの速度の設定)
- [主な option](#主な-option): [学習量の目安](#学習量の目安)、[学習局面の間引き](#学習局面の間引き)、
  [別の教師を混ぜる](#別の教師を割合を決めて混ぜる)、[先読みと shuffle](#教師データの先読みとshuffle)、
  [教師データの条件](#教師データの条件)
- [教師 pool のリスコア](#教師-pool-のリスコア-score-sidecar)、[held-out validation](#held-out-validation)
- [学習の中断と再開](#学習中断再開)
- [出力ファイル](#出力-artifact-の見方)、[動作確認](#動作確認-smoke)、[トラブルシューティング](#トラブルシューティング)

## 必要な入力

| ファイル | 形式 | 用途 | サイズの目安 |
|---|---|---|---:|
| 教師データ | PSV: `PackedSfenValue` × N (1 局面 40 bytes 固定)、圧縮した PSV (拡張子 `.zst`、[圧縮した PSV 教師](compressed-teacher.ja.md) を参照)、または HCPE: `HuffmanCodedPosAndEval` × N (1 局面 38 bytes 固定、拡張子 `.hcpe`) | `--data` で渡す | 数百 GB |
| progress 係数 | `progress.bin` (f64 LE、玉 81 マス × KP-abs 駒入力 1548 = `1_003_104` bytes 固定) | LayerStack の `progresskpabs` / `progresskpabsq16` mode で `--progress-coeff` に渡す。`kingrank9` と `simple` では使わない | 1.0 MB |
| (任意) 学習済み NNUE | 量子化 `.bin` (`save_quantised` 形式) | `--init-from` で重みを読み込む (optimizer の状態は初期化される) | — |

`--data` には 1 つのファイルを渡す。繰り返すと、同じ形式の複数のファイルを指定した順につなぎ、1 つの教師として読む。
形式は拡張子で決まる。`.hcpe` (大文字と小文字は区別しない) は HCPE、`.zst` は `psv-zstd compress`
で作った圧縮 PSV、それ以外は PSV として読む。圧縮した PSV と圧縮していない PSV は一緒に使える。
symlink を渡すときは、リンク名と実体の名前が同じ形式を表している必要がある。

可変長の hcpe3 は直接読めないので、[rshogi のツール群](https://github.com/SH11235/rshogi/tree/main/crates/tools) の
`hcpe3_to_psv` で PSV に変換する。異なる形式の教師を一緒に使うときも、先に PSV へ変換する
(HCPE には `hcpe_to_psv` を使う)。教師は事前にシャッフルしておく。

## チェックポイントの保存先

共有データのディレクトリ構成を使う場合は、`SHOGI_DATA` にチェックアウトの外の
絶対パスを設定する。学習ごとに `$SHOGI_DATA/runs/tatara/` の下へ別のディレクトリを作り、
チェックポイント、量子化した `.bin`、`experiment.json` をまとめて保存する。

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
```

以下の例では `--output` に `$run_dir` を渡す。`--output` には書き込める場所なら
どのパスでも指定できる。省略すると、現在の作業ディレクトリの下の `checkpoints/` を使う。

## 例 1: HalfKP NNUE を学習 (simple アーキ)

`simple` アーキテクチャは bucket を持たないので、`progress.bin` は要らない。最小の構成は次のとおり。

```bash
target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp \
  --superbatches <N> \
  --threads <N> \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple
```

`simple` の学習には `--win-rate-model` が必要になる。通常の sigmoid loss では net の出力が
centipawn の大きさに収束するが、int8 の出力層ではその大きさを表せないため、
`--win-rate-model` が無いと起動時にエラーになる。上の `--wrm-*` の値を使うと、WRM の式は通常の sigmoid と同じになる。
そのため、この構成では `--scale`、2 つの `--wrm-*-scaling`、`--wrm-nnue2score` に同じ値を指定する。

`.bin` に書き出す `fv_scale` は次の順に決まる。

1. `simple --fv-scale <N>` を指定すると、常に `N` を書き出す。
2. v9 以降の checkpoint から `--resume` したときは、checkpoint に保存された値を使う。
3. `--init-from` で読み込んだときは、入力した net の値を使う。
4. どれにも当てはまらなければ、`round(127 × QB / --scale)` で計算する。

`simple --fv-scale` を省略する場合は、重みを読み込むかどうかによらず、`--scale` と
`--wrm-nnue2score` を同じ値にする必要がある。`--fv-scale` を指定すれば、同じ値でなくてもよい。

計算で決まる値は教師の評価値の尺度に基づくもので、棋力が最も高くなる値とは限らない。
最適な値は対局で確かめ、`--fv-scale` で `.bin` に書き込むか、エンジン側の option で指定する。

`simple` の既定は `--arch 256x2-32-32` と `--activation crelu`。`--superbatches` の決め方と、
ほかに指定できる option は [主な option](#主な-option) を参照。

## 例 2: LayerStack NNUE を学習

LayerStack は bucket ごとに出力層を持つ。局面をどの bucket に割り当てるかは `--bucket-mode` で選ぶ。

| `--bucket-mode` | bucket 数 | `progress.bin` | 割り当て方 |
|---|---|---|---|
| `progresskpabs` (既定) | 1〜64、既定 8 | 使う | 局面の進行度で分ける |
| `progresskpabsq16` | 1〜64、既定 8 | 使う | 同じ進行度を整数で計算する。`round(w * 65536)` を合計して整数の閾値と比べる方式で、rshogi の `LS_BUCKET_MODE=progresskpabsq16` と同じ。`progresskpabs` と結果が変わるのは、bucket の境界にごく近い局面だけ |
| `kingrank9` | 9 | 使わない | 手番側から見た両玉の段で 3x3 に分ける。YaneuraOu の KingRank9 と同じ |
| `spec` | 2〜64 | 使わない | `--bucket-spec` で選んだ局面の属性で分ける ([局面の属性で bucket を分ける](#局面の属性で-bucket-を分ける) を参照) |

学習、リスコア、推論では同じ mode を使う。進行度を使う mode では、`progress-kpabs-train` で
`progress.bin` を学習し、`progress-bucket-survey` で分布を確かめておく。手順は
[局面の進行度で分ける bucket: `progress.bin` の用意](progress-bin.ja.md) を参照。

### 学習

LayerStack を新しく学習するときは、`--layerstack-head split-skip` か
`--layerstack-head dense-concat` のどちらかを必ず指定する。`--resume` と `--eval-only` では
保存されている head を使うので、指定する場合は同じものにする。
詳しくは [アーキテクチャ文字列の形式](arch-string.ja.md) を参照。

```bash
run_name=my-layerstack-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"

target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --superbatches <N> \
  --threads <N> \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

KingRank9 を使う場合は、最後の行を次のように置き換える。

```bash
  layerstack --layerstack-head split-skip --bucket-mode kingrank9
```

`kingrank9` で `--num-buckets` を省略すると 9 になる。9 以外の値と `--progress-coeff` はエラーになる。

進行度を使う 2 つの mode で `--progress-coeff` を付け忘れると、全局面が真ん中の bucket
(8 個なら 4 番) に入る。起動時に注意が表示されるだけで学習は進むので、気を付ける。

`layerstack` の既定は `--feature-set halfka-hm-merged` と 8 bucket。FT の出力次元は
`--ft-out` で変えられる (128 の倍数、既定 1536)。

### 局面の属性で bucket を分ける

`--bucket-mode spec --bucket-spec '<軸>+<軸>'` を指定すると、局面の属性で bucket を分ける。
たとえば `--bucket-spec 'ownking:4/7+oppking:4/7'` は、両玉の段を 3 段ずつに区切って
9 bucket に分ける。分け方は KingRank9 (YaneuraOu の k3k3) と同じだが、bucket の番号の並びは
`--bucket-mode kingrank9` と異なる。

軸は `+` で 3 つまでつなげられ、左の軸ほど上位の桁になる。たとえば
`handmajor4+ownking:4/7+oppking:4/7` は 36 bucket になる。

| 軸 | 値 |
|---|---|
| `ownking:<区切り>` / `oppking:<区切り>` | 手番側 / 相手側の玉の段。それぞれの自陣の最下段を 1 と数える。指定した段から次の帯が始まる。`ownking:2/3` なら 1 段目、2 段目、3〜9 段目の 3 つに分かれる |
| `handmajor3` | 飛車か角を持ち駒にしているのが、どちらでもないか両方なら 0、手番側だけなら 1、相手側だけなら 2 |
| `handmajor4` | `handmajor3` と同じだが、両方が持っている場合を 3 として区別する |

bucket 数は各軸の値の数を掛けたもので、2〜64 に収まる必要がある。`--num-buckets` を指定する場合は
この数と一致させる。`--progress-coeff` は併用できない。

この mode で学習した `.bin` には `ls_bucket=` という項目が入る。`--init-from <net.bin>` は
`--eval-only` でも学習でもこれを読み取るので、spec を指定し直す必要はない
(`--init-ft-only` を付けたときだけは、分け方を自分で指定する)。
この `.bin` を読むエンジンやツールは、spec による bucket 分けに対応している必要がある。

### FT の量子化倍率と FT 重みの QAT

LayerStack で `--ft-qa 255` を指定すると、駒の FT 重み、FT bias、Threat の重みを
より細かい刻みで量子化する。既定の倍率は 127。255 で書き出した `.bin` には `qa=255` が記録され、
対応するエンジンが必要になる。PSQT と dense 層の量子化倍率は変わらない。

- raw checkpoint から再開するときは、保存時と同じ倍率を指定する。
- `--eval-only --init-from <net.bin>` は、ファイルに記録された倍率を使う。
- `--init-from` から学習するときは、`--ft-qa` が新しい学習の倍率になる。ファイルの倍率が
  既定の 127 と違う場合は、`--ft-qa` を明示しないと起動時にエラーで止まる。

`--ft-weight-qat` を指定すると、forward で `.bin` に書き出すときと同じように丸めた FT の値を使う。
具体的には、書き出す整数値を FT の倍率で割った値になる。factorizer の行があれば先に実際の行へ足し込み、
そのうえで重みと bias に倍率を掛けて丸める (ちょうど中間の値は偶数側に丸める)。
駒の FT 重みと FT bias は i16 の範囲 `[-32768, 32767]` に、Threat の FT 重みは対称な i8 の範囲
`[-127, 127]` に収める。`--ft-fp16` を付けた場合は、この値を FP16 で保持する。
勾配で更新するのは FP32 の元の重みで、raw checkpoint にもこちらを保存する。
次の節の重みのクランプは、これとは別に働く。
対応するのは LayerStack と、活性化関数が CReLU か Pairwise の `simple`。

**初期値の注意。** 初期の重みが小さいと、丸めたときにすべて 0 になり、FT が学習できなくなることがある。

- 倍率 127 では、FT の既定の初期化 `uniform:fanin` の幅 (片側) は `sqrt(1 / fan_in)` になる。FT の入力が
  254² = 64,516 行を超えると (たとえば `halfka-hm-merged`)、この幅が半刻み (0.5/127) より
  小さくなり、FT の重みがすべて 0 に丸められる。丸めた bias にも正の値がなければ、
  クランプ後の出力がすべて 0 になって勾配が流れない。
- 倍率 255 では、Threat の無い `halfka-hm-merged` なら丸めた後も 0 でない値が残るので、
  最初の superbatch から `--ft-weight-qat` を使える。
- Threat 特徴を加えると、`uniform:fanin` の fan_in は駒と Threat の行数の合計になる。
  合計が (2 × 255)² = 260,100 行を超えると、倍率 255 でも幅が半刻み (0.5/255) より小さくなる。
  `--init-ft uniform:fanin-per-feature` を使うと、駒の行は `sqrt(1 / 駒の行数)`、
  Threat の行は `sqrt(1 / Threat の行数)` の幅で初期化する。Threat が無ければ `uniform:fanin` と同じになる。

学習が止まるのを避けるため、最初の superbatch から丸める LayerStack の新しい学習では、
feature set や倍率によらず FT bias の初期値を定数 0.1 にする。それ以外の LayerStack の学習では
`zero` が既定になる。0.1 を使ったかどうかは、起動時のログと experiment JSON の
`params.init_preset` で確かめられる。`--init-ft-bias` を指定すると (たとえば `zero` や `const:0.05`)、
常にその値を使う。その結果、丸めた重みがすべて 0 で、丸めた bias に正の値も無い場合は、
学習を始める前にエラーで止まる。

bias が負の値で始まったユニットは、入力の重みの和が bias の絶対値を超えるまで出力が 0 のままで、
勾配も受け取らない。そのため、`uniform:abs:0.1` のように 0 を中心に広く散らすと、
多くのユニットが学習の最後まで働かないことがある。

丸めを途中から始めることもできる。`--ft-weight-qat-start-sb N` を指定すると、`N` より前の superbatch では
丸めない重みを使い、superbatch `N` の最初の step の前に丸めを有効にする
(`N` 以降から再開したときも丸める)。`--eval-only` では使えない。

### FT 重みを i8 の範囲に収める

次の option は、native CUDA backend の LayerStack を `--data` で学習するときに使える。
`--freeze-ft` とは併用できない。

| option | 働き |
|---|---|
| `--ft-weight-clamp-i8` | factorizer の行を足し込んだ駒の FT 重みを、±127 を FT の倍率で割った範囲に収める |
| `--threat-weight-clamp-i8` | Threat の重みを同じ範囲に収める。Threat の幅が FT と同じ場合にも、狭い場合にも使える。`--threat-profile` が必要 |
| `--ft-weight-clamp-i8-interval <steps>` | 各 superbatch の終わりではなく、optimizer の N step ごとに範囲へ収める (既定の 0 は superbatch ごと)。上の 2 つの両方に効き、少なくとも一方の指定が必要 |

2 つのクランプは片方だけでも両方でも使え、FT factorizer や `--ft-fp16` とも併用できる。
Threat のクランプは実際の行の重みだけを動かし、factorizer の行は変えない。

raw checkpoint には学習中の重みをそのまま保存する。`.bin` を書き出すときは、足し込んだ重みのコピーを
範囲に収める。駒の FT 重みは指定した倍率の i16 で書き、Threat の重みは i8 の範囲に
収まっていることを確かめる。

### 出力層だけを学習する

`--init-from <net.bin> --init-ft-only --freeze-ft` を指定すると、FT (Threat と PSQT を含む) を
読み込んで固定し、出力層だけを新しい初期値から学習する。初期値は `--init-l1` / `--init-l1-shared` /
`--init-l2` / `--init-l3` で指定できる。同じ FT のまま bucket の分け方だけを変えて試すときに使える。
比較の基準にする学習では、初期化と固定の option をそろえ、進行度の mode とその係数を指定する。

feature set と FT の幅は元の net に合わせる。PSQT は bucket ごとに列を持つので、`--psqt` を付ける場合は、
元の net が `--bucket-mode spec` で学習したもので、新しい学習でも同じ spec を使う必要がある。

## GPU ごとの速度の設定

普段は速度の option を指定しなくてよい。LayerStack の学習では、FT の勾配の和を共有するかどうかを
GPU と構成から自動で決める (`--ft-pair-rows`)。L1 の共有項の勾配は、既定で各 bucket の勾配を
足し合わせて求める (`--l1-shared-from-buckets`)。GPU ごとの推奨値、手動での指定方法、手元の GPU での
短い比較の手順は [FT の勾配和の共有](training-speed.ja.md#ft-の勾配和の共有) を参照。

`layerstack` の `--gpu-fast-paths` は、GPU で速く計算する経路のうち、その構成で使えるものを
まとめて有効にする。計算式と更新回数は変わらないが、丸めが変わることがあり、棋力への影響は
確かめていない。数値の精度を下げる `--all-optim` (FP16 と TF32) とは別の option で、両方を指定できる。
対象の option と条件は [計算式を変えない速い計算経路](training-speed.ja.md#計算式を変えない速い計算経路) を参照。

## 主な option

`nnue-train` の既定値は、動作確認向けの小さい値になっている。実際の学習でよく変える option を表に示す。
`layerstack` や `simple` と書いた option は、そのサブコマンドの後ろに置く。それ以外は
サブコマンドの前後どちらにも置ける。`--data` のように繰り返す option は、前か後ろの
どちらか一方にまとめる。

| option | 既定値 | 説明 |
|---|---:|---|
| `--superbatches` | 10 | 学習する superbatch 数。既定の 10 は動作確認用なので、実際の学習ではずっと大きい値にする ([学習量の目安](#学習量の目安) を参照) |
| `--batch-size` | 16384 | 1 回の勾配更新に使う局面数。GPU の処理速度だけでなく、勾配のばらつきや更新回数を通じて学習の結果にも影響する |
| `--feature-set` | halfka-hm-merged | 入力 feature set。`halfkp` / `halfka-split` / `halfka-merged` / `halfka-hm-split` / `halfka-hm-merged` から選ぶ ([README](../README.ja.md) を参照) |
| `--latest-checkpoint-rate` | なし | 通常の保存の合間にも、N superbatch ごとに raw checkpoint と教師の読み位置を `<--output>/latest-checkpoints/` へ保存し、新しい 2 組を残す。`1 <= N < --save-rate` で指定する |
| `--keep-checkpoints` | すべて残す | 通常の保存で作る raw `.ckpt` (重みと optimizer の状態) を、新しい N 個だけ残す。学習の失敗を後から調べるには、すべて残す既定のままが安全。ただし容量は増えていく。`--save-rate 20` で 400 superbatch 学習すると、`.ckpt` 20 個 × 約 1.8 GB (既定の LayerStack) で約 36 GB になる。容量が足りないときに制限する。量子化した `.bin` は常にすべて残る |
| `--win-rate-model` | OFF (layerstack) / 必須 (simple) | WRM (win-rate-model) loss を使う。`net_output ≈ cp / --wrm-nnue2score` に収束する。`layerstack` では任意で、指定しなければ sigmoid の二乗誤差を使う。`simple` では必須で、`simple --fv-scale` を省略する場合は、重みを読み込むかどうかによらず `--scale` と `--wrm-nnue2score` を同じ値にする。上の例では両方が 290 なので `FV_SCALE=28` になる。調整用の option は [WRM loss のチューニング](wrm-loss-tuning.ja.md) を参照 |
| `--fv-scale` (`simple`) | なし | アーキテクチャ文字列に書き出す評価値の尺度 (正の整数)。省略したときの値の決まり方と条件は [例 1](#例-1-halfkp-nnue-を学習-simple-アーキ) を参照。v9 以降の checkpoint から再開するときは指定し直さなくてよい。v8 以前では、指定し直さないと `--scale` から計算した値に戻る。`layerstack` にも `--fv-scale` があり、省略すると、通常の sigmoid loss では `--scale` から計算し、WRM loss では値を書き出さないのでエンジン側で指定する |
| `--optimizer` | ranger | `ranger`、`radam`、`adamw`、`sgd` (古典的な momentum) から選ぶ。raw `.ckpt` から通常の再開をするときは、元と同じ optimizer を指定する |
| `--lookahead-init` (`layerstack`) | zero | Ranger で、新しく初期化した層の slow 重みの初期値を決める。`zero` は 0 から始める。`fast` は最初の更新の前に FP32 の重みをコピーする。どちらの場合も、`--init-from` で読み込んだ層は読み込んだ重みを、`--resume` では保存された slow 重みを使う |
| `--beta1` | optimizer による | 一次モーメントの減衰率 (beta1)。どの optimizer でも `[0, 1)` の範囲で指定できる。省略すると `ranger` は 0.99、`radam`・`adamw`・`sgd` は 0.9 になる (`sgd` では momentum の値)。使った値は experiment.json の `beta1` に記録される。再開するときは元と同じ値を指定する。`--lineage-kind` を指定せず自動判定に任せた場合、値が違う run は派生 (fork) として記録される |
| `--init-seed <u64>` | 組み込みの seed | `layerstack` と `simple` の重みを乱数で初期化するときの seed。乱数を使う `--init-*` の指定にも効く。`--init-from` と併用するには `--init-ft-only` が必要で、新しく初期化する出力層に使われる。`--resume` では checkpoint の重みを使うが、同じ設定の続きと判定されるように元の seed を指定する |
| `--transfer-radam-momentum` | off | `--optimizer sgd --resume <RAdam の .ckpt> --lr <SGD の学習率>` と一緒に使う。量子化前の重みと勾配の一次モーメントを引き継ぎ、SGD の更新回数、学習率のスケジュール、教師の読み位置は最初から始める。元の run が `--optimizer radam` だったことを確かめ、出力先か net ID を新しくする |
| `--score-drop-abs` | なし | 評価値の絶対値がこの値以上の局面を学習から除く。詰みに近い極端な評価値を除くのに使う。1 以上で指定する |
| `--skip-in-check` | off | 手番側の玉に王手がかかっている局面を、すべての学習教師 (PSV と HCPE) から除く。混ぜた教師と tree sample も対象になる。検証用のデータは変わらない |
| `--in-check-mask <PATH>` / `--mix-in-check-mask <PATH\|none>` | なし | `--skip-in-check` の判定を事前に済ませた結果を渡し、判定のための復号を省く。[学習局面の間引き](#学習局面の間引き) を参照 |
| `--skip-mask <PATH>` | off | bitmap で指定した行を主教師から除く。[学習局面の間引き](#学習局面の間引き) を参照 |
| `--score-clamp-abs` | なし | 残った局面の評価値を `[-N, N]` に収める。評価値の上限が異なる教師ファイルをそろえるのに使う。`--score-drop-abs` と併用する場合は、その値より小さくする |
| `--mix-data PATH` / `--mix-rate R` | なし | 別の教師を指定した割合で混ぜる。2 つを同じ順序で繰り返す。割合はそれぞれ正の値で、合計は 1 未満にする。残りは `--data` から取る。教師の形式はすべて同じにする。[別の教師を割合を決めて混ぜる](#別の教師を割合を決めて混ぜる) を参照 |
| `--mix-seed` | 0 | 局面ごとにどの教師から取るかを決める seed。shuffle の seed とは独立している。`--mix-data` が必要 |
| `--threads` | 16 | **必ず設定する。** GPU の処理が速いので、CPU の dataloader が遅さの原因になりやすい。CPU の物理コア数から始めて調整する。1 のような小さい値では pos/s が大きく下がる。`NNUE_TRAIN_STEP_PROFILE=1` を付けると、h2d / fwd / bwd / optimizer それぞれの時間を確認できる |
| `--teacher-shuffle-buffer-mib` | 0 | 教師を先読みして shuffle する窓の大きさ (1 つの窓あたりの MiB)。既定の `0` では窓を使わず順番に読むので、教師はディスク上でシャッフルしておく。正の値にすると、2 つの窓で先読みし、epoch ごとに窓の中を shuffle する。`auto` では総 RAM と cgroup の上限 (入れ子の cgroup v2 を含む) の小さい方の 1/16 を使い、4096 MiB を上限とする。窓を 2 つ使うので、増えるメモリは実際の値のおよそ 2 倍になる |
| `--no-teacher-shuffle` | OFF | 2 つの窓による先読みは残し、窓の中の shuffle だけを止める。先読みの効果と並べ替えの効果を分けて調べるのに使う。`--teacher-shuffle-buffer-mib` が 0 より大きいときだけ効く |
| `--teacher-shuffle-seed` | 0 | 窓の中の shuffle に使う seed。epoch と窓の番号を組み合わせて使う (`--teacher-shuffle-buffer-mib` が 0 より大きいときだけ効く)。同じ値なら並べ替えも同じになる。worker が複数でも、batch は入力の順に学習へ渡る |
| `--test-tail-positions` | なし | `--data` の末尾 N 局面を検証用に取り分け、学習に使わない ([held-out validation](#held-out-validation) を参照)。held-out validation にはこの方法を勧める |
| `--test-positions` | なし (全部) | `--test-tail-positions` か `--test-data` を使うとき、1 回の検証で評価する局面数の上限。省略すると、検証用の使える局面をすべて評価する。局面数は、学習の batch size によらず 16 の倍数に切り下げる |
| `--bucket-mode` (`layerstack`) | progresskpabs | 局面を bucket に割り当てる方法。`progresskpabs` / `progresskpabsq16` / `kingrank9` / `spec` から選ぶ。違いは [例 2](#例-2-layerstack-nnue-を学習) の表を参照 |
| `--num-buckets` (`layerstack`) | 8 (`kingrank9` は 9、`spec` は定義から決まる) | `progresskpabs` / `progresskpabsq16` では 1〜64 の整数で、局面は `min(N-1, floor(progress * N))` 番の bucket に入る。`kingrank9` では 9 だけを指定できる。9 bucket の checkpoint や `.bin` を進行度の mode で `--resume` / `--init-from` するときは `--num-buckets 9` を指定する |

`--batches-per-superbatch` (6104)、`--lr` (8.75e-4)、`--save-rate` (20) などは既定のままでよい。
学習率と WDL のスケジュールや、学習時だけ WDL lambda に加える jitter については
[学習スケジュール](training-schedule.ja.md) を参照。

### 学習量の目安

1 superbatch は `batches-per-superbatch × batch-size` 局面で、既定値では約 1 億局面になる。
これは、上流のチェス向け NNUE トレーナー
[nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) の 1 epoch
(`--epoch-size` の既定は 1 億局面) とほぼ同じ規模で、nnue-pytorch の既定は 800 epoch。
`--superbatches` は、教師データの量と過学習の兼ね合いで決める。

所要時間は、GPU と、FP16 を使うかどうかなどの構成によって大きく変わる。

### 学習局面の間引き

次の option は、学習に使う局面を間引いたり除いたりする。既定では何も間引かない。検証用の局面
(`--test-data` と `--test-tail-positions`) には適用しない。

| option | 既定値 | 意味 |
|------------|------|------|
| `--keep-rate R` | 1 | 局面を残す確率。`0 < R <= 1` |
| `--min-ply N` | なし | `game_ply <= N` の PSV の局面を捨てる。HCPE では使えない |
| `--ply-keep-curve POINTS` | なし | 手数ごとの残す確率を `手数:確率` の点で指定し、カンマで区切る。手数は 0 以上で小さい順に並べ、確率は `[0, 1]` にする。HCPE では使えない |
| `--bucket-keep-rates r0,r1,...` | なし | bucket ごとの残す確率。間引き用の bucket の数だけ `[0, 1]` の値を並べる。LayerStack の出力層を選ぶ bucket を使うが、[別の bucket を定義する](#ルーティングと別の-bucket-で間引く) こともできる |
| `--skip-seed N` | 0 | 間引きに使う seed |
| `--decided-score N` と `--decided-accept F` | 無効 | 主教師だけに適用する。学習に使う評価値の絶対値が `N` 以上の局面を、確率 `F` (`[0, 1]`) で残す。必ず両方を指定する。`N` は `[1, 32768]` |
| `--wld-skip` | 無効 | 主教師の PSV だけに適用する。学習に使う評価値と、記録された勝敗がどれだけ合っているかに応じて局面を残す |

たとえば `--keep-rate 0.25 --min-ply 18 --ply-keep-curve
"0:0.025,22:0.05,25.5:0.2,29.5:0.8,32:1"` は、一様な間引きと序盤の間引きを組み合わせる。
指定した点の間は直線で補間し、両端の外側では端の確率を使う。

**適用の順序と組み合わせ。** `--score-drop-abs`、`--min-ply` と一様な間引き、`--decided-score`、手数ごとの確率、
`--wld-skip`、`--skip-mask`、`--skip-in-check`、bucket ごとの確率の順に適用する。
`--score-clamp-abs` は `--decided-score` の直後に適用する。一様な間引き、手数、bucket の確率は掛け合わせる。
`--decided-score` の判定には別の乱数を使う。

**`--decided-score`** は、dual-label PSV や score sidecar から選んだ後、`--score-clamp-abs` を適用する前の
評価値で判定する。混ぜた教師と、[`--tree-sample-eval-only`](#tree-sample) で扱う印の付いた局面は
対象にしない。ログの `decided_kept` と `decided_skipped` は、この判定まで進んだ局面を数える。

**`--wld-skip`** は、評価値を WRM の目標値 `p` に変換する。`p` は引き分けを半分と数える期待値で、
純粋な勝率ではない。手番側が勝った局面は確率 `p` で、負けた局面は確率 `1 - p` で残す。
この判定にも別の乱数を使う。

- `p` の計算には、loss と同じクランプ後の評価値と、`--wrm-target-offset`、`--wrm-target-scaling` を使う。
  sigmoid loss で学習する場合も同じ。
- 引き分け、勝敗の記録が無い局面、印の付いた tree sample、混ぜた教師は対象にしない。
  印の付いた tree sample に記録された勝敗は対局の結果ではないため、`--tree-sample-eval-only` を
  付けない場合も対象外になる。
- ログの `wld_kept` と `wld_skipped` は、この判定をした局面だけを数える。

**再現性。** 局面を残すかどうかは、seed、教師の番号 (`--data` は 0、`--mix-data` は指定順に 1 から)、
0 から数えた epoch、教師の中での行の位置だけで決まる。shuffle の窓や `--threads` には左右されない。
捨てた分は後の局面で補うので、batch の局面数は減らない。教師を 5 周続けて読んでも使える局面が
1 つも無ければ、エラーで止まる。

**ログと記録。** これらの option を使うと、superbatch ごとに、教師別と全体の累計を `read` (読んだ数) と
`kept` (残した数) で表示する。先読みした局面も含む。出力層を選ぶ bucket で間引く場合は、
手前の条件を通った局面数と残した局面数を bucket 別にも表示する。印の付いた tree sample は両方に数える。
設定は `experiment.json` の `params.sampling` に保存され、学習の設定が同じかを見分ける
recipe fingerprint に含まれる。すべて既定値なら省略される。

#### 王手がかかっている局面を除く

`--skip-in-check` は、手番側に王手がかかっている局面をすべての学習教師から除く。使ったことは
`experiment.json` の `params.sampling.skip_in_check` に記録され、項目が無ければ使っていない。
除いた局面数は、`[sampling]` のログと `results.skipped_in_check` に、主教師、混ぜた教師の順で記録される。
先読みした分と 2 周目以降に読んだ分も含み、起動するたびに 0 から数える。手前の条件で捨てた局面は含まない。

王手の判定には局面の復号が必要になる。教師ごとに判定の結果を一度書き出しておき、
学習に渡すと、この復号を省ける。

```bash
target/release/nnue-train --data <teacher.psv> --threads 16 \
  in-check-mask --mask-output <teacher.check.bits>
target/release/nnue-train --data <teacher.psv> --skip-in-check \
  --in-check-mask <teacher.check.bits> ... \
  layerstack --layerstack-head split-skip ...
```

- `--data` が複数あるときは、両方のコマンドに同じファイルを同じ順序で渡す。
- 混ぜる教師の分は、そのファイルを `--data` に指定して書き出す。学習では
  `--mix-in-check-mask PATH|none` を `--mix-data` と同じ順序で、ファイルごとに 1 つずつ指定する。
- 渡しても渡さなくても、batch、除いた局面数、再開の位置は変わらない。再開するときに付け外しできる。
- 判定の結果は局面だけで決まる。同じ局面に別の評価値を付けた教師でも同じファイルを使え、
  `teacher.psv` から作ったものは `teacher.psv.zst` にも使える。
- 起動時に大きさを確かめ、教師の全体から選んだ最大 65536 行と照合する。合わなければエラーになる。
- 復号できない HCPE の行があると、書き出しは失敗する。判定の結果を渡さずに `--skip-in-check` を使う場合は、
  HCPE の全行を復号するので、壊れた行があれば必ずエラーになる。結果を渡した場合は、間引きで捨てる行を復号しない。
  PSV で復号するのは、ほかの条件を通った行だけ。
- 使ったファイル名は、`experiment.json` の `params.in_check_masks` に主教師から順に記録される。

#### 指定した行を除く

`--skip-mask <PATH>` は、bitmap で印を付けた行を主教師 (PSV と HCPE) から除く。tree sample も対象になる。
混ぜた教師と検証用のデータには影響しない。`--score-override` や `--dual-label-psv` と併用できる。

- `--data` のファイルを指定順につなぎ、行を 0 から数える。検証用に取り分けた末尾も数に入れる。
  byte `j` の下位から `k` 番目の bit が、行 `8*j+k` に対応する。
- ファイルの大きさは、行数を 8 で割って切り上げた byte 数にする。最後の byte で余った bit は 0 にする。
- 除いた数は、`[sampling]` のログと `results.skipped_by_mask` に `skipped_in_check` と同じ順で記録される。
  王手もかかっている行はこちらに数える。bucket ごとの確率より前に数えるので、
  bucket の間引きで捨てられるはずだった行も含まれる。

#### 再開するときに除き方を変える

通常の再開では、`--skip-in-check` の有無が変わったときと、`--skip-mask` の有無、ファイル名、大きさ、SHA-256 の
どれかが変わったときにエラーになる。SHA-256 は起動時にファイル全体を読んで計算するので、
1 GiB あたり数秒かかる。変更して再開するには、`--resume-input restart` を付けるか、
`--start-superbatch` を明示する。この場合、教師は先頭から読み直す。
`.loader.json` の無い古い checkpoint では警告だけが出る。

#### ルーティングと別の bucket で間引く

玉の段で出力層を選びながら、局面の進行度で間引くには、
`--keep-progress-coeff progress.bin --keep-num-buckets 8` を使う。

```bash
target/release/nnue-train --data teacher.psv \
  --keep-progress-coeff progress.bin --keep-num-buckets 8 \
  --bucket-keep-rates 1,1,1,1,0.9,0.7,0.5,0.3 \
  layerstack --layerstack-head split-skip --bucket-mode spec --bucket-spec 'ownking:4/7+oppking:4/7'
```

spec で分けて間引くには、たとえば `--keep-bucket-spec 'handmajor3'` と 3 つの確率を指定する。
bucket 数は spec から決まる。進行度を使う場合は既定で 8 個、指定できる範囲は 1〜64 個。
2 つの方法は併用できない。間引き専用の bucket は `simple` でも使える。
教師の分布と、出力層を選ぶ bucket との重なりは、[bucket の分布を調べるツール](progress-bin.ja.md#bucket-の分布の確認) で確認できる。

混ぜた教師も同じ設定を使う。ただし、`--mix-keep-rate` に数値を指定した教師では、その確率を使う。
dual-label PSV では、どちらの評価値を使っても、同じ局面は同じ bucket に入る。

既定では、どの bucket でも結果が変わらないことが乱数の値から分かった局面では、bucket の計算を省く。
このため bucket 別の局面数は表示されない。`--monitor-keep-buckets` を付けると、すべての候補を bucket に分け、
正確な数を `[sampling]` の `keep_bucket` の行に表示する。どちらでも、残る局面は同じになる。

`experiment.json` の `params.sampling.keep_bucket` には、spec、または係数のファイル名と bucket 数を記録する。
保存した読み位置から再開するときは、間引きの定義と係数ファイルの内容を照合する。

### 別の教師を割合を決めて混ぜる

```bash
target/release/nnue-train --data main.psv \
  --mix-data tree.psv --mix-rate 0.03 --mix-seed 42 \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

この例では、学習局面の約 3% を `tree.psv` から、約 97% を `main.psv` から取る。
さらに教師を増やすときは、`--mix-data` と `--mix-rate` を同じ順序で繰り返す。

混ぜる教師ごとの扱いは、次の option で決める。`--mix-data` と同じ順序でファイルごとに 1 つずつ、
サブコマンドの前か後ろの一方にまとめて指定する。どの教師にも指定しないなら省略できる。

| option | 指定できる値 | 省略したとき |
|---|---|---|
| `--mix-score-drop-abs` / `--mix-score-clamp-abs` | `N`、または主教師と同じ値を使う `inherit`。クランプの値は除外の閾値より小さくする | `inherit` |
| `--mix-keep-rate` | 印の無い局面を残す確率 `F` (`[0, 1]`)。数値を指定すると、ほかの間引きはこの教師に適用しない。`inherit` なら主教師の間引きを使う | `inherit` |
| `--mix-dual-label-psv` | `all`、`gated`、`none`、または主教師の `--dual-label-psv` と同じにする `inherit` (主教師に指定が無ければエラー) | `none` |
| `--mix-score-override` | score sidecar のパス、または `none` | `none` |
| `--mix-in-check-mask` | 王手の判定結果のパス、または `none`。`--skip-in-check` が必要 | `none` |

**割合。** 割合は、bucket によらない条件を通った後の期待値で、batch ごとに局面数を固定するものではない。
bucket の間引きで局面を捨てると、教師を選ぶところからやり直す。印の付いた tree sample と、
`--mix-keep-rate` に数値を指定した教師の局面は、bucket の間引きを必ず通る。そのため、主教師の局面が
多く捨てられると、これらの局面を含む教師の割合が指定より大きくなることがある。
`[teacher-mix]` のログで実際の局面数を確かめ、`--mix-rate` を調整する。

**評価値の選び方。** 教師ごとに、まず使う評価値を選び、除外の閾値以上の局面を捨ててから、
残りの評価値をクランプする。

- PSV の行は、34〜35 byte 目 (0 から数える) に 2 つ目の評価値を持てる。`--dual-label-psv all` は全行でこれを使い、
  `gated` は 39 byte 目の bit 0 が立っている行だけ元の評価値を使う。`--mix-dual-label-psv` も同じ規則で選ぶ。
  どちらも PSV でだけ使える。
- score sidecar は、1 行につき 1 つの little-endian i16 を並べたファイル。`--score-override-mask` を使うと、
  bitmap の bit が立っている行では元の評価値を残す。
- `--dual-label-psv` と `--score-override` は `--data` の教師にだけ効く。サブコマンドの前後のうち、
  `--data` と同じ側に置く。
- 1 つの教師で sidecar と dual-label は併用できない。`--mix-score-override` と `--mix-dual-label-psv` を
  両方使うときは、sidecar を使う教師の `--mix-dual-label-psv` を `none` にする。

**読み方。** 各教師は、それぞれ末尾まで読むと先頭に戻る。`--test-tail-positions` が末尾を取り分けるのは
主教師だけで、混ぜる教師は全部読む。混ぜる教師からは、検証に使う局面をあらかじめ除いておく。
空の教師や、使える局面が 1 つも無い教師は、選ばれた時点でエラーになる。どの教師から取るかは、
`--mix-seed` と、混ぜた後の局面の通し番号だけで決まる。shuffle の窓を使う場合は、混ぜた後の局面で窓を埋める。

**評価値だけで学習する局面。** 勝敗の無い局面は、結果を 0 (引き分け) として記録し、
`--wdl-ignore-draws` を付けると評価値だけで学習できる。この指定は、主教師を含む全教師の
本当の引き分けにも効く。勝ちと負けの局面には効かない。`--wdl 0` なら、全局面を評価値だけで学習する。

**ログと記録。** `[teacher-mix]` には、各 superbatch で実際に学習した局面の数と割合を教師ごとに表示する。
先読みしただけの局面は含まない。source 0 が主教師で、1 以降は `--mix-data` の順。
`experiment.json` には、ファイル名、割合、教師ごとの設定を `params.mix_data` に、seed を `params.mix_seed` に
記録する。どちらも recipe fingerprint に含まれる。再開するときは、これらの設定と sidecar が
同じファイルかどうかを照合する。

### tree sample

`--tree-sample-eval-only` は、印の付いた PSV の局面を、WDL のスケジュールによらず
評価値だけで学習する (WDL の重みは 0)。印は、padding の byte (39 byte 目) の bit 1 で付ける。
PSV 形式の `--data` が必要で、すべての教師に適用する。

`--tree-sample-accept F` は、印の付いた局面を確率 `F` (0〜1、既定 1) で残す。印の付いた局面には、
`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、`--mix-keep-rate` を適用しない。

この option を使うとき、padding の byte で立ててよいのは bit 0 と bit 1 だけになる。

- 主教師では、bit 0 は `--dual-label-psv gated` の印として働く。
- 混ぜる教師では、`--mix-dual-label-psv gated` のときだけ bit 0 をその印として読む。
  `all` か `gated` (`inherit` で引き継いだ場合を含む) では、bit 1 が立った行はエラーになる。
- `--test-data` と `--test-tail-positions` に印の付いた局面があるとエラーになる。

### 教師データの先読みとshuffle

既定 (`--teacher-shuffle-buffer-mib 0`) では教師を順番に読むので、ディスク上でシャッフルしておく。
正の値か `auto` を指定すると shuffle の窓を使う。学習が 1 つの窓を使っている間に、裏で次の窓を読んで
並べ替える。並べ方は epoch ごとに変わるので、同じファイルを何周読んでも同じ順序にはならない。

```bash
# 窓 1 つにつき 1 GiB (追加のメモリは最大で約 2 GiB)、seed を固定
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 1024 --teacher-shuffle-seed 42 \
  layerstack --layerstack-head split-skip ...

# 並べ替えずに、先読みの効果だけを測る
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 256 --no-teacher-shuffle \
  layerstack --layerstack-head split-skip ...

# メモリ量に合わせた窓で先読みして shuffle する (遅いストレージ向け)
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib auto \
  layerstack --layerstack-head split-skip ...
```

- **メモリ。** 窓を 2 つ持つので、増えるメモリは行ごとの管理情報を含めて最大で指定値の 2 倍になる。
  たとえば 4096 では約 8 GiB 増える。
- **`auto`。** 総 RAM と cgroup のメモリ上限 (入れ子の cgroup v2 を含む) の小さい方の 1/16 を 1 つの窓に使い、
  4096 MiB を上限とする。8/16/32/64 GiB 以上のメモリでは、それぞれ 512 MiB/1 GiB/2 GiB/4 GiB になる。
  ほかのプロセスが使っているメモリの量では変わらない。
- **大きさの選び方。** 大きい窓は HDD の長い待ちを吸収しやすいが、最初の batch までの時間、並べ替えの CPU 時間、
  メモリへのランダムアクセスが増える。256 のような小さい値なら、これらを抑えられる。
- **窓に入る局面数。** batch の倍数に切り下げる。1 batch に満たない大きさはエラーになる。epoch の終わりの局面を
  次の epoch と混ぜることはない。ただし、教師を混ぜる場合の窓は、個々の教師の epoch の境目をまたぐ。
- **記録。** 起動時のログ (`N MiB x2 (auto)`) と `experiment.json` で、実際の大きさを確認できる。

score sidecar、`--score-drop-abs`、`--score-clamp-abs` は、窓に入れる前に適用する。

`--threads` は、局面の復号と特徴の抽出をする worker の数を決める。教師の行を読んで間引く補助の
worker も、これとは別に同じ数だけ起動する。補助の worker は全教師で共有し、窓を使わないときも動く。
教師ごとに、4096 行のまとまりを最大 64 個まで先読みする。窓の並べ替えは、`--threads` によらず
別の 1 スレッドで行う。worker の数が変わっても、batch が学習に渡る順序は変わらない。
bucket の間引きを強くするほど、学習に使う 1 局面あたりに復号する局面は増える。

### 教師データの条件

`--data`、`--test-data`、`loader-digest` サブコマンドは、PSV、圧縮した PSV、HCPE を読める。
リスコア (`--rescore-input`) で読めるのは圧縮していない PSV だけで、`.hcpe` や `.zst` という名前のファイルは
エラーになる。score sidecar は行数で対応づけるので、どの形式でも使える。
PSV にしか無い項目を読む option (`--dual-label-psv`、`--min-ply`、`--tree-sample-eval-only` など) は、
HCPE ではエラーになる。

- 行の形式と局面が正しいことを保証する道具で作った教師を使う。学習では、起動時にファイル全体を調べたり、
  PSV の局面ごとに構造を検査したりしない。HCPE では、Huffman 符号や駒数が正しくない行を復号した時点で、
  エラーになって学習が止まる。
- 学習中は入力ファイルを変更しない。教師を作り直すときは、別のファイルに書く。
- PSV のリスコアでは、評価値を書き出す前に玉の配置と駒の総数を検査する。指し手が合法かどうかや、
  あらゆる壊れ方を調べるわけではない。

## 教師 pool のリスコア (score sidecar)

`--rescore-input` は、PSV の全行に学習済み net の forward で評価値を付け直し、
little-endian i16 の score sidecar (`<入力名>.scores.i16`) に入力と同じ順で 1 行に 1 つずつ書き出す。

```bash
target/release/nnue-train \
  --rescore-input /path/to/pool.psv --rescore-output /path/to/scores/ \
  --rescore-score-scale 1200 --batch-size 65536 \
  --init-from /path/to/net.bin \
  layerstack --ft-out 3072 --l1 16 --l2 32 --num-buckets 9 \
  --bucket-mode progresskpabs --progress-coeff /path/to/progress.bin
```

- `--rescore-score-scale` に既定値はない。その net の学習に使った `--wrm-nnue2score` の値を渡す。
  評価値は `net_output * scale` を丸め、`± --rescore-score-clip` (既定 10000) に収めたもの。
- 重みは `--init-from` (量子化した `.bin`) か `--resume` (raw `.ckpt`) から読む。`.bin` では、量子化して
  元に戻した重みで評価し、`.ckpt` では FP32 の元の重みで評価する。どちらを使ったかは
  `.meta.json` に記録される。
- 中断しても再開できる。`.in-progress` のファイルに、評価値に影響する条件 (net の sha256、bucket の分け方、
  progress 係数、評価値への変換、ビルドの commit) を記録してある。条件がすべて同じなら記録された行の続きから書き、
  1 つでも変わっていれば最初から作り直す。ただし、`--resume` の `.ckpt` や入力の PSV を、大きさと更新時刻が同じ
  別のファイルに置き換えても検出できない。
- 変更のある Git チェックアウトや、Git の外でビルドした binary では、完了済みの sidecar を飛ばすことも、
  中断した続きから再開することもできない。長いリスコアには、変更の無いチェックアウトでビルドした binary を使う。
- 既定では FP32 の厳密な forward を使う。どちらの方式でも、`--score-drop-abs` などの学習用の条件と、
  `--tf32`・`--ft-fp16` などの精度を下げる option は使えない。既定の方式では `--ft-weight-qat` と dense QAT も
  使えないので、`--qat dense` で学習した checkpoint を `--resume` に渡すときは `--qat off` を付ける。
- 進行度を使う bucket mode では、`--progress-coeff` が必要になる。

`--resume /path/to/net.ckpt` と `--rescore-qat-forward` を付けると、学習中の検証と同じ forward で評価値を計算し、
エンジンの整数計算による評価値と局面ごとに比べられる。検証の値を再現できるのは、FT の forward を FP32 で
計算した学習だけ。この方式では `--ft-fp16`、`--ft-fp16-out`、`--tf32` は使えない。
結果は `<入力名>.scores.i16.qat-forward` に入力と同じ順で書き出す。進行状況のファイルと `.meta.json` も別に作る。

重み、完了した更新回数、dense QAT の warmup は raw checkpoint から読む。`--qat` を省略すると、
保存された設定を引き継ぐ。`--ft-qa 127` か `--ft-qa 255` は checkpoint の倍率に合わせる。
FT 重みの QAT の設定は checkpoint に記録されないので、`--ft-weight-qat` と `--ft-weight-qat-start-sb` は、
付けていなかった場合も含めて学習時と同じにする。`--ft-weight-qat-start-sb N` を指定した場合、
保存された superbatch が `N` 以上なら丸めが有効になる。実際に使った QAT の状態は、起動時のログ、
進行状況のファイル、`.meta.json` で確認できる。

## held-out validation

過学習や発散 (NaN) に、SPRT の自己対局を待たずに気付くには、held-out validation を使う。
勾配の更新にまったく使わない局面を superbatch ごとに評価し、`test_loss` と `test_acc` を表示する。
`--test-tail-positions` (または `--test-data`) で有効になる。検証用の使える局面をすべて評価し、
`--test-positions` を指定するとその数までに抑える。関連する option、検証用の局面の選び方、指標の読み方は
[held-out validation](held-out-validation.ja.md) を参照。

## 学習中断・再開

raw `.ckpt` には、**重み、optimizer の状態 (m / v / slow / step)、superbatch の番号** という
学習の状態がすべて入っている。電源断や GPU のエラーで止まっても、学習時と同じ option と
サブコマンドに `--resume` を足せば再開できる。確かめることと外す option は
[電源断などで止まった後の再開](#電源断などで止まった後の再開) を参照。

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
sb=20 # チェックポイントのファイル名にある superbatch 番号に置き換える。
target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp --superbatches <N> --threads <N> \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  --resume "${run_dir:?}/${run_name}-${sb}.ckpt" \
  simple
```

通常は checkpoint の次の superbatch から続ける。`--start-superbatch N` を明示すると、
過去の superbatch からやり直せる。この場合、教師は先頭から読み直す。

`simple` の `fv_scale` は、v9 以降の形式の checkpoint に保存されているので指定し直さなくてよい。
v8 以前から再開するときは `simple --fv-scale <N>` を指定し直す。省略すると `--scale` から計算した値に戻る。
どの形式でも、`--fv-scale` を省略するなら `--scale` と `--wrm-nnue2score` を同じ値にする必要がある。
この条件は checkpoint を読む前に検査する。

終点のある学習率スケジュールでは、終点も checkpoint に保存される。再開時に `--superbatches` を変えても、
学習率の曲線は変わらない。どの値が優先されるかは
[Horizon と resume](training-schedule.ja.md#horizon-と-resume) を参照。

> **`--resume` と `--init-from` の違い**: `--init-from` は量子化した `.bin` から重みだけを読み込み、
> optimizer の状態は **初期化する** (fine-tuning や追加の学習に使う)。`--resume` は raw `.ckpt` から
> 重みと optimizer の状態の両方を復元し、止まったところから続ける。2 つは同時に指定できない。

### 電源断などで止まった後の再開

電源断、OS の再起動、プロセスの強制終了で学習が止まっても、最後に保存した checkpoint から再開できる。
失うのは、その checkpoint より後に学習した分だけで、保存が完了していれば最大で
`--save-rate` (既定 20) superbatch 分になる。1 superbatch に時間がかかる場合は、
失ってもよい時間から `--save-rate` を決める。

再開する前に、次のことを確かめる。

1. 同じ出力先に書き込んでいる trainer が無いこと。
2. 学習が終わっていないこと。最後の superbatch (`--superbatches`) の `.bin` と `.ckpt` があれば、
   学習は終わっているので、やり直す必要はない。その `.loader.json` が無くても、experiment JSON が
   `completed` になっていなくても同じ。ただし、これは出力先を run ごとに分け、以前の run の
   ファイルが残っていない場合の話になる。制御ファイルで終了点を変えた run では、変えた後の終了点で判断する。
3. 再開に使う checkpoint を選ぶ。同じ保存で書かれた同名の `.loader.json` が隣にある
   `<net-id>-<sb>.ckpt` のうち、番号が最も大きいものを使う。`--latest-checkpoint-rate` を付けた run では、
   `latest-checkpoints/` にある組も候補に入れる
   ([止まったときに失う量を減らす](#止まったときに失う量を減らす) を参照)。
   - 保存では `.bin`、`.ckpt`、`.loader.json` をこの順に 1 つずつ置き換える。保存の途中で止まったときや、
     保存直後の電源断で `.loader.json` の置き換えだけが失われたときは、`.loader.json` の無い `.ckpt` が残る。
     その `.ckpt` から再開すると、警告が出て教師を先頭から読み直すことになるので、1 つ前の checkpoint を使う。
   - 同じ出力先に同じ番号の superbatch を保存し直すと (学習をやり直した場合など)、新しい `.ckpt` の隣に
     古い `.loader.json` が残ることがある。trainer は 2 つが同じ保存のものかどうかを調べないので、
     番号が重なる run は別の出力先に保存する。
   - `.loader.json` のそろった組が無く `.ckpt` だけがある場合は、`--resume-input restart` を付けると、重みと
     optimizer の状態を戻し、教師を先頭から読む。`.ckpt` が 1 つも無ければ、最初から学習し直す。
4. 残っている一時ファイルは削除してよい。`.bin` と `.ckpt` の一時ファイルは `.tatara-tmp` で終わる隠しファイル
   (通常は `.<出力ファイル名>.<乱数>.tatara-tmp`)、`.loader.json` の一時ファイルは `.tmp` で始まる
   隠しファイルになっている。どちらも checkpoint として読まれることはない。
5. 制御ファイル (既定は出力先の `control.json`、`--control-file` を指定した場合はそのパス) で終了点を変えた run では、
   再開の前に [superbatch 境界で停止する](#superbatch-境界で停止する) の再開時の注意を読んで従う。
   `pause` は起動時には無視されるので、true のままでもよい。

再開のコマンドは、学習時と同じ option とサブコマンドに `--resume <選んだ .ckpt>` を足したものになる
([上の例](#学習中断再開) を参照)。元のコマンドに次の option があれば外す。

- `--init-from` と、それと一緒に使う `--init-ft-only`・`--threat-ablate` (`--resume` と併用できない)。
  `--init-from` を使うと FT factorizer が無効になるので、代わりに `--no-ft-factorize` を付ける。
  付けないと checkpoint と次元が合わず、学習が始まらない。
- `--transfer-radam-momentum` (RAdam から SGD へ移した run の場合。`--optimizer sgd` は残す)。
- `--lineage-kind` (残すとその値が記録される。外せば trainer が checkpoint と設定から判定する)。
- `--start-superbatch` (残すと読み位置を復元せず、教師を先頭から読む)。
- `--resume-input restart` (教師を先頭から読む)。
- 以前の `--resume` (今回選んだ `.ckpt` に置き換える)。

再開すると、次の状態が元に戻る。

- 重みと optimizer の状態 (更新回数を含む)。学習率のスケジュールは再開した superbatch から続く。
  `--lr-total-steps` を使う one-cycle では、更新回数から続く。
- 教師の読み位置。epoch、読み位置、shuffle の窓の中で使い終えた位置を `.loader.json` から戻す。
  `--threads` の値によらず、中断しなかった場合と同じ順序の局面で学習が続く
  ([読み位置を含む一時停止・再開](#読み位置を含む一時停止再開) を参照)。

再開した run は、新しい experiment JSON (`--output` の下の `experiments/`、`id` も別) に記録される。
止まった run の JSON はそこで更新が止まるので、status は `running` のまま残る。再開した run の JSON は、
最初の run と次の点が違う (`command_args`、`date`、`history` なども run ごとに変わる)。
`params` を比べるスクリプトでは、これらの違いと、外した option に対応する `params`
(`init_from`、`init_ft_only` など) が無くなることを考慮する。

- `name` が `<net-id> (resume @sb<checkpoint の番号 + 1>)` になる (`--experiment-name` を指定しない場合)。
- `params.start_superbatch` が checkpoint の番号 + 1 になる。
- `params.init_preset` が無くなる。これは `--init-ft` などで初期値を変えた層と、`--ft-weight-qat` に伴う
  FT bias の既定値を示す項目だが、再開では重みを checkpoint から読むため。
- `lineage` が加わる。再開に使った checkpoint の名前と superbatch、それを保存した run の
  `id` (`parent_id`) が入るので、元の run の JSON をたどれる。run の `id` を記録していない古い checkpoint では、
  `parent_id` は省略される。

### 止まったときに失う量を減らす

LayerStack の trainer は、superbatch の終わりに状態をホストのメモリへコピーし、次の superbatch を
学習しながら別のスレッドでファイルに書く。`checkpoint saved` の行は、そのファイルを書き終えてから表示される。
`experiment.json` には、書き終えた superbatch の終わりにファイル名が載る。
次の保存の前と終了の前には、実行中の書き込みが終わるのを待つ。書き込みに失敗すると、superbatch の終わりか
次の保存の前に学習が止まる。書き込みの途中で強制終了すると、その checkpoint は失われるが、
それより前の checkpoint は壊れない。書き込みの間は、最大で `.ckpt` の約 1.25 倍の空きメモリが必要になる。

`--latest-checkpoint-rate` を使うと、`--output` の下の `latest-checkpoints/` に、`<net-id>-<sb>.ckpt` と
対応する `.loader.json` の組も保存する。新しい組を書き終えるたびに、そろっている組のうち番号の大きい 2 組を残し、
それより古い組を削除する。次の組を書いている間は 3 組分の容量が必要になる。
残った 2 組は学習が終わっても消えないので、要らなければ削除してよい。
通常の保存では量子化した `.bin` も書き出し、既定ではすべて残す。`--keep-checkpoints` は通常の保存にだけ効く。

`--latest-checkpoint-rate N` を使う場合、強制終了で失う学習は最大 N superbatch になる。Unix では、
`latest-checkpoints/` に保存するたびにディレクトリも同期する。一方、通常の保存では、この option の有無によらず、
`.loader.json` を書いた後のディレクトリの同期をしない。そのため、通常の保存の直後に電源が落ちると、
`latest-checkpoints/` にある 1 つ前の組まで戻り、最大でおよそ 2N superbatch を失うことがある。ディレクトリの同期が
I/O エラーで失敗した場合は、警告を出して古い組を残す。Windows では、OS がファイルの置き換えを
ディスクに書き終えた、最も新しい組まで戻る。

- **電源断や強制終了に備える場合**は、`--save-rate 20 --latest-checkpoint-rate 1` を使う。
  増える時間の割合は、1 回の保存にかかる時間を 1 superbatch の時間で割って見積もる。
  たとえば、約 3.6 GB の raw checkpoint の保存に 3 秒、1 superbatch に約 4 分かかるなら、約 1% になる。
- **途中で止まる心配が少ない場合**は、既定の `--save-rate 20` を使い、`--latest-checkpoint-rate` は付けない。
  通常の保存は、途中の net の評価と止まったときの再開に使うので、間隔を空けすぎない。

出力先は run ごとに分け、過去の superbatch から分岐するときも新しい出力先を使う。出力先に 1 つの学習の
履歴だけがあるなら、通常のディレクトリと `latest-checkpoints/` の両方から、`.loader.json` のそろった
最も番号の大きい `.ckpt` を選び、`--resume` に渡す。

`--latest-checkpoint-rate` を付けたとき、同じ net ID で、開始する superbatch 以降の番号の `.ckpt`、
`.loader.json`、`.bin` が `latest-checkpoints/` に残っていると、学習は始まらない。表示されたファイルを移動するか
削除してから起動する。たとえば、`.ckpt` を書いた後、`.loader.json` を書く前に止まった場合は、
その `.ckpt` を移動か削除してから、1 つ前の組を使って再開する。

`--latest-checkpoint-rate` を付ける場合、net ID には親ディレクトリ (`..`) を含まない相対パスを使う。
この option の有無によらず、保存先が `--output` 直下の `latest-checkpoints/` に入る net ID は使えない。
このディレクトリ名は、ASCII の大文字と小文字を区別せずに判定する。

### superbatch 境界で停止する

実行中の学習の終了点を superbatch の境目で変えるには、出力先に `control.json` を書く。

```json
{"target_superbatches": 1000}
```

trainer は superbatch を始めるたびにこのファイルを読む。始めようとしている superbatch より小さい値を書いても、
その superbatch までは学習する。元の `--superbatches` を超えて延ばせるのは、学習率と WDL のどちらの
スケジュールにも終点が無い場合だけになる (たとえば、`--lr-gamma` と `--lr-step` を使う step と、
一定の WDL の組み合わせ)。どちらかに終点があれば、元の `--superbatches` が上限になり、run ごとに 1 回だけ
警告が出る。`--lr-final-superbatch` や `--wdl-schedule-superbatch` で終点を明示し、曲線が学習の終了点に
左右されない場合も同じ。最後の superbatch では、`--save-rate` によらず `.bin`、`.ckpt`、`.loader.json` を必ず保存し、
`experiment.json` の status を `completed` にする。

適用した変更は `control_history.jsonl` に追記される。制御ファイルが無いのは普通の状態なので、何も表示しない。
読み込みに失敗したときや JSON が壊れているときは警告を出し、学習は続ける。学習率と WDL のスケジュールは
元の設定のままで、進捗と残り時間の表示には新しい終了点を使う。

延長した run を再開するときは、`--superbatches` に、延長後の終了点以上で、再開する superbatch
(通常は checkpoint の番号 + 1) 以上の値を指定する。同じ出力先で再開する場合は、先に `control.json` を
削除するか、新しい終了点に書き換える。再開する superbatch より小さい値は、前の run の残りとみなして
警告を出して無視し、`control_history.jsonl` にも記録しない。

既定では `--output` の下の `control.json` を読む。`--control-file /path/to/control.json` を指定すると、
既定のファイルの代わりにそのパスだけを読む。読むパスは起動時に 1 回表示する。
trainer がこのファイルを書き換えることはない。書きかけの JSON を読まれないように、一時ファイルに書いてから rename する。
`experiment.json` では、`params.superbatches` に起動時の値が残り、
`results.target_superbatches` に適用した終了点が記録される。

同じファイルに `"pause": true` を加えると、学習を一時停止できる。trainer は起動後に書き換えられた
(更新時刻か内容が変わった) ファイルから `pause=true` を読むと、その superbatch の終わりで止まる。
このとき、`--save-rate` によらず、重みと optimizer の状態を `.ckpt` に、教師の読み位置を `.loader.json` に、
推論用の重みを `.bin` に保存し、終了コード **75** で終わる。`pause` は superbatch の終わりごとに読み、
適用したことを `control_history.jsonl` に追記する。

```json
{"target_superbatches": 1000, "pause": true}
```

起動した時点で `pause=true` になっていた場合は、警告を出して無視する。true のまま置いておいても止まらない。
もう一度止めるには、`pause=true` のファイルを書き直す。途中で false にする必要はない。
最後の superbatch で一時停止を指示した場合は、無視したことを表示し、通常どおり完了して終了コード 0 で終わる。
一時停止した run の `experiment.json` には、中断したことが記録される。適用した一時停止は `control_history` に、
終わった superbatch と一時停止かどうかは `stopped` に入る。SIGINT や SIGTERM を受けても、保存して止まる
動作にはならない。保存して止めるには制御ファイルを使う。

### 読み位置を含む一時停止・再開

`.ckpt` は、同じ名前の `.loader.json` と一緒に保管する。`.loader.json` には、教師ごとの epoch と読み位置
(複数の `--data` は 1 つの教師として扱う)、教師を混ぜた後の通し番号、shuffle の窓の中の位置が入っている。
先読みしただけで学習に使っていない局面は、再開したときに読み直す。

再開するときは、次の項目が保存時と一致している必要がある。違っていると、起動時に違う項目を表示して止まる。

- 各教師のファイル名と大きさ。置き場所のディレクトリは変わってもよい。
- 間引きの確率と seed、混ぜる割合と seed、学習に使う範囲、評価値の処理、shuffle の設定。
- 窓を使う場合は、窓に入る局面数。
- bucket ごとに間引く場合は、bucket の mode と数、進行度係数ファイルの大きさと SHA-256。

batch size と superbatch あたりの batch 数は変えてもよい。ただし、窓を使う場合は、batch size を変えると
窓に入る局面数が変わり、この照合で止まることがある。大きさが同じまま教師の中身が変わっても検出できないので、
教師のファイルは変更しない。

教師や設定を変えて再開するには `--resume-input restart` を付ける。重みと optimizer の状態は復元し、
教師は先頭から読む。`.loader.json` の無い古い checkpoint から再開したときと、`--start-superbatch` を
指定したときも、警告を出して教師を先頭から読む。`.loader.json` の形式の version が未知の場合はエラーになる。

一時停止した学習を続けるには、`.loader.json` を残したまま、同じ引数に `--resume <最後の .ckpt>` を足して起動する。
起動時の `pause` は無視されるので、true のままでも再開できる。

### 出力ファイルの置き換え方

量子化した `.bin`、raw `.ckpt`、experiment JSON、リスコアの完了を示すファイルは、出力先と同じディレクトリの
一時ファイルに書き、ディスクに同期してから、rename で出力先を置き換える。rename より前に失敗した場合は、
前のファイルが完全なまま残り、一時ファイルは削除される。リスコアの sidecar だけは同じファイルに追記し、
進行状況のファイルを使って再開する。

Unix では、rename の後に親ディレクトリも同期する。この同期に失敗しても、新しいファイルは完全な状態で
置かれているので、`[artifact] warning:` の行を表示して学習を続ける。ただし、ファイルシステムが自分で
書き終えるまでの間は、クラッシュや電源断で rename が失われる可能性がある。ディレクトリの同期に対応していない
ファイルシステムでは、警告を出さずに省略する。Windows では、ディレクトリの同期を行わない。

rename で置き換えるため、次の点に注意する。

- 出力先のファイルが既にあって書き込める場合でも、ディレクトリに書き込めなければならない。
- 既存のファイルを置き換えるときは、古いファイルと新しいファイルの両方が入る空き容量が必要になる。
- 出力先が symlink なら、通常のファイルに置き換わる。ほかの hardlink には古い内容が残る。
- 既存の通常のファイルの Unix の permission は引き継ぐ。所有者と ACL は、書き込んだプロセスのものになる。
  新しいファイルは、そのときの umask に従う。
- 書き込み用に開けない `.bin` (たとえば `chmod a-w` したもの) は置き換えず、保存は permission のエラーで失敗する。
  `.ckpt`、experiment JSON、完了を示すファイルは、ファイル自体に書き込み権限が無くても置き換える。
  これらを守りたいときは、ディレクトリの権限で保護する。

強制終了、保存中の Ctrl-C、OOM による終了、電源断では、一時ファイルが残ることがある。一時ファイルは
`.<出力ファイル名>.<乱数>.tatara-tmp` という名前の隠しファイルで
(たとえば `.rshogi-100.ckpt.Ab3xYz.tatara-tmp`)、元のファイルと同じくらいの大きさになることもある。
checkpoint として読まれることはないが、ほかの trainer が使っている可能性があるので、自動では削除しない。
そのディレクトリに書き込んでいる trainer が無いことを確かめてから削除する。

Windows では、標準ライブラリの rename で置き換える。この動作は自動テストで確認していない。
ほかのプログラムが出力先を開いていて置き換えられないときは、そのプログラムを閉じてやり直す。

## 出力 artifact の見方

学習すると、`--output` (例では `$run_dir`) に次のファイルができる。

| ファイル | 形式 | 用途 |
|---|---|---|
| `<net-id>-<sb>.bin` | 量子化した NNUE | **推論エンジンで使うファイル** (形式は `crates/nnue-format` を参照) |
| `<net-id>-<sb>.ckpt` | raw f32 の重みと optimizer の状態 | `--resume` に使う。推論には使わない (`--keep-checkpoints` で古いものを削除できる) |
| `<net-id>-<sb>.loader.json` | 教師の識別情報と読み位置 | `.ckpt` と一緒に保管する (`--keep-checkpoints` では `.ckpt` と一緒に削除される) |
| `experiments/<id>.json` | JSON | 学習の設定、superbatch ごとの結果、再開元の記録 |

`<net-id>-<最後の superbatch>.bin` が最終的な net になる。この `.bin` は
[rshogi](https://github.com/SH11235/rshogi) エンジンで読み込む。YaneuraOu など、ほかの将棋エンジンでは
そのままでは読めない ([学習した net の使い方](../README.ja.md#学習した-net-の使い方) を参照)。
棋力は、エンジンに組み込んで対局で測る。

## 動作確認 (smoke)

教師を用意する前に GPU の動作だけを確かめたい場合は、`--data` を付けずにサブコマンドだけを指定する。
forward と backward を 1 step だけ実行する smoke test が動く。

```bash
target/release/nnue-train simple
# → 最後に "[smoke/simple] PASSED" の行が出れば、GPU での計算は正常

target/release/nnue-train layerstack --layerstack-head split-skip
# → "[smoke] PASSED"
```

`--layerstack-head dense-concat` には smoke test が無く、`--data` が必要になる。

小さな学習 (1 superbatch × 3 batch) で、全体の流れを数秒で確かめることもできる。

```bash
target/release/nnue-train --data <PSV> \
  --output /tmp/smoke --net-id smoke \
  --superbatches 1 --batches-per-superbatch 3 \
  --save-rate 1 --threads 4 \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple
```

## トラブルシューティング

| 症状 | 原因と対処 |
|---|---|
| `kernel artifact nnue_train.{cubin,ptx,ll} not found` | `oxide` を選んでビルドした場合だけ起きる。最初に `bash scripts/build-kernels.sh` を実行し、kernel を作る必要がある。詳しくは [docs/setup.ja.md](setup.ja.md) を参照 |
| ビルド時に `libcublas.so` をリンクできない | `CUDA_TOOLKIT_PATH`、`CUDA_HOME`、`CUDA_PATH` と、`/usr/local/cuda` などの標準の場所に CUDA Toolkit が見つからない。`CUDA_TOOLKIT_PATH=/path/to/cuda-12.x` を指定してビルドし直す |
| 実行時に `libcublas.so` が見つからない | 動的リンカーが CUDA Toolkit の場所を知らない。その `lib64` ディレクトリを `LD_LIBRARY_PATH` か `ldconfig` の設定に加える |
| `CUDA_ERROR_INVALID_PTX` (driver error 218) | binary に入っている PTX が GPU に合っていない。既定のビルドは `nvidia-smi` で GPU を検出するが、GPU が変わったことを Cargo は検知しない。GPU を交換したら `cargo clean -p cuda-native-runtime` を実行してからビルドし直す。`oxide` のビルドで Ampere より前の GPU (sm_75) を使う場合は、`CUDA_OXIDE_TARGET=sm_75` を export してからビルドし直して実行する |
| pos/s が極端に低い (RTX 3080 Ti で 500K 未満) | `[train] superbatch` の行の末尾で、学習スレッドが何を待ったかが分かる。`loader_wait` が大きければ dataloader が追いついておらず、`gpu_wait` が大きければ GPU の処理が上限になっている。`late_steps` は、GPU が空いた後に step を送った回数。dataloader が追いついていなければ `--threads` を増やす (CPU の物理コア数から始める。[主な option](#主な-option) を参照)。`NNUE_TRAIN_STEP_PROFILE=1` を付けると、h2d / fwd / bwd / optimizer にかかった時間 (ms) が標準エラー出力に表示される |
| `--batch-size must be a multiple of 16` というエラー | GPU の行列積の kernel が、batch size が 16 の倍数であることを前提にしている。16 の倍数を指定する (既定の 16384 は条件を満たす) |

## 関連

- [docs/setup.ja.md](setup.ja.md) — toolchain の準備 (CUDA / NVCC、任意で cuda-oxide)
- [局面の進行度で分ける bucket: `progress.bin` の用意](progress-bin.ja.md) — LayerStack の bucket に使う係数の学習と確認
- [held-out validation](held-out-validation.ja.md) — `test_loss` / `test_acc` の使い方と読み方
- [学習スケジュール](training-schedule.ja.md) — 学習率と WDL lambda のスケジュール
- [WRM loss のチューニング](wrm-loss-tuning.ja.md) — WRM の変換式と調整用の option (勝率への変換と loss の一般化)
- [学習の高速化](training-speed.ja.md) — 学習を速くする option と、その効果の確かめ方
