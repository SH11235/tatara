[English](training-quickstart.md) | **日本語**

# 学習クイックスタート

`nnue-train` を使って将棋の NNUE を一から学習する手順と、よく変更する option を説明します。
公式に対応している GPU は Ampere 以降 (sm_80+) です。既定のビルドでは、搭載している GPU の compute capability を `nvidia-smi` で自動検出します (Turing も検出できます)。
toolchain と CUDA / NVCC の準備については、[docs/setup.ja.md](setup.ja.md) を参照してください。

学習する NNUE の構成は、アーキテクチャ (`simple` / `layerstack`) と入力 feature set を選んで決めます (選択肢は [README](../README.ja.md) の「学習できる NNUE」を参照してください)。
このページでは、次の 2 つの構成を例に手順を説明します。

- **例 1: HalfKP NNUE** (`simple` アーキテクチャ): 最小の構成です。bucket を使わないため、事前の準備が少なくて済みます。
- **例 2: LayerStack NNUE**: 局面の進行度に応じて分けた bucket (既定は 8 個) を使う構成です。

目次:

- [必要な入力](#必要な入力)、[チェックポイントの保存先](#チェックポイントの保存先)
- [例 1: HalfKP (simple)](#例-1-halfkp-nnue-を学習-simple-アーキ)、[例 2: LayerStack](#例-2-layerstack-nnue-を学習する)
- [GPU ごとの速度設定](#gpu-ごとの速度設定)
- [主な option](#主な-option): [学習量の目安](#学習量の目安)、[学習局面の間引き](#学習局面の間引き)、[別の教師を混ぜる](#別の教師を割合を決めて混ぜる)、[先読みと shuffle](#教師データの先読みと-shuffle)、[教師データの条件](#教師データの条件)
- [教師 pool のリスコア](#教師-pool-のリスコア-score-sidecar)、[held-out validation](#held-out-validation)
- [学習の中断と再開](#学習中断再開)
- [出力ファイル](#出力ファイルの見方)、[動作確認](#動作確認)、[トラブルシューティング](#トラブルシューティング)

## 必要な入力

| ファイル | 形式 | 用途 | サイズの目安 |
|---|---|---|---:|
| 教師データ | PSV: `PackedSfenValue` × N (1 局面 40 bytes 固定)、圧縮 PSV (拡張子 `.zst`。[圧縮した PSV 教師](compressed-teacher.ja.md) を参照)、または HCPE: `HuffmanCodedPosAndEval` × N (1 局面 38 bytes 固定、拡張子 `.hcpe`) | `--data` で指定します | 数百 GB |
| progress 係数 | `progress.bin` (f64 LE、玉 81 マス × KP-abs 駒入力 1548 = `1_003_104` bytes 固定) | LayerStack の `progresskpabs` / `progresskpabsq16` モードで `--progress-coeff` に指定します (`kingrank9` と `simple` では使いません) | 1.0 MB |
| (任意) 学習済み NNUE | 量子化済み `.bin` (`save_quantised` 形式) | `--init-from` で重みを読み込みます (optimizer の状態は初期化されます) | — |

`--data` には 1 つのファイルを指定します。`--data` を複数回指定すると、同じ形式の複数ファイルを指定した順に連結し、1 つの教師データとして読み込みます。
ファイル形式は拡張子で決まります。`.hcpe` (大文字・小文字は区別しません) は HCPE、`.zst` は `psv-zstd compress` で作成した圧縮 PSV、それ以外は PSV として読み込みます。圧縮した PSV と圧縮していない PSV は併用できます。
symlink を渡す場合は、リンク名と実体のファイル名が同じ形式を表している必要があります。

可変長の hcpe3 は直接読み込めないため、[rshogi のツール群](https://github.com/SH11235/rshogi/tree/main/crates/tools) の `hcpe3_to_psv` で PSV に変換してください。異なる形式の教師データを一緒に使う場合も、あらかじめ PSV へ変換しておく必要があります (HCPE の変換には `hcpe_to_psv` を使います)。また、教師データは事前にシャッフルしておいてください。

## チェックポイントの保存先

共有データのディレクトリ構成を使う場合は、`SHOGI_DATA` にチェックアウトの外にある絶対パスを設定します。学習ごとに `$SHOGI_DATA/runs/tatara/` の下に個別のディレクトリを作成し、チェックポイント、量子化した `.bin`、`experiment.json` をまとめて保存します。

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
```

以降の例では `--output` に `$run_dir` を指定します。`--output` には書き込み可能な場所であればどのパスでも指定できます。省略した場合は、現在の作業ディレクトリの下にある `checkpoints/` が使われます。

## 例 1: HalfKP NNUE を学習 (simple アーキ)

`simple` アーキテクチャには bucket がないため、`progress.bin` は不要です。最小の構成は次のとおりです。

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

`simple` の学習には `--win-rate-model` が必要です。通常の sigmoid loss では net の出力が centipawn の大きさに収束しますが、int8 の出力層ではその大きさを表現できないため、`--win-rate-model` を指定しないと起動時にエラーになります。上記の `--wrm-*` の値を指定すると、WRM の式は通常の sigmoid と同じになります。そのため、この構成では `--scale`、2 つの `--wrm-*-scaling`、`--wrm-nnue2score` に同じ値を指定します。

`.bin` に書き出す `fv_scale` は、次の優先順で決まります。

1. `simple --fv-scale <N>` を指定した場合は、常に `N` を書き出します。
2. v9 以降の checkpoint から `--resume` した場合は、checkpoint に保存されている値を使います。
3. `--init-from` で読み込んだ場合は、入力した net の値を使います。
4. いずれにも当てはまらない場合は、`round(127 × QB / --scale)` で計算します。

`simple --fv-scale` を省略する場合は、重みを読み込むかどうかにかかわらず、`--scale` と `--wrm-nnue2score` に同じ値を指定する必要があります。`--fv-scale` を指定する場合は、同じ値でなくてもかまいません。

計算で決まる値は教師データの評価値の尺度に基づくものであり、棋力が最も高くなる値とは限りません。最適な値は対局で確かめたうえで、`--fv-scale` で `.bin` に書き込むか、エンジン側の option で指定してください。

`simple` の既定値は `--arch 256x2-32-32` と `--activation crelu` です。`--superbatches` の決め方や、ほかに指定できる option については、[主な option](#主な-option) を参照してください。

## 例 2: LayerStack NNUE を学習する

LayerStack は、bucket ごとに出力層を持っています。局面をどの bucket に割り当てるかは、`--bucket-mode` で指定します。

| `--bucket-mode` | bucket 数 | `progress.bin` | 割り当て方 |
|---|---|---|---|
| `progresskpabs` (既定) | 1〜64、既定 8 | 使う | 局面の進行度で分けます。 |
| `progresskpabsq16` | 1〜64、既定 8 | 使う | `progresskpabs` と同じ進行度を整数で計算します。`round(w * 65536)` を合計して整数の閾値と比べる方式で、rshogi の `LS_BUCKET_MODE=progresskpabsq16` と同じです。`progresskpabs` と結果が異なるのは、bucket の境界にごく近い局面だけです。 |
| `kingrank9` | 9 | 使わない | 手番側から見た両玉の段で 3x3 に分けます。YaneuraOu の KingRank9 と同じです。 |
| `spec` | 2〜64 | 使わない | `--bucket-spec` で指定した局面の属性で分けます ([局面の属性で bucket を分ける](#局面の属性で-bucket-を分ける) を参照)。 |

学習、リスコア、推論では同じ mode を使います。進行度を使う mode では、あらかじめ `progress-kpabs-train` で `progress.bin` を学習し、`progress-bucket-survey` で分布を確認しておきます。手順については、[局面の進行度で分ける bucket: `progress.bin` の用意](progress-bin.ja.md) を参照してください。

### 学習

LayerStack を新規に学習するときは、`--layerstack-head split-skip` か `--layerstack-head dense-concat` のどちらかを必ず指定します。`--resume` と `--eval-only` では保存済みの head を使うため、明示的に指定する場合は保存時と同じものを指定してください。詳しくは、[アーキテクチャ文字列の形式](arch-string.ja.md) を参照してください。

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

KingRank9 を使う場合は、最後の行を次のように置き換えます。

```bash
  layerstack --layerstack-head split-skip --bucket-mode kingrank9
```

`kingrank9` では、`--num-buckets` を省略すると 9 になります。9 以外の値を指定した場合や、`--progress-coeff` を併用した場合はエラーになります。

進行度を使う 2 つの mode で `--progress-coeff` を指定し忘れると、すべての局面が中央の bucket (8 個なら 4 番) に割り当てられます。起動時に注意が表示されるだけで学習自体はそのまま進んでしまうため、注意してください。

`layerstack` の既定値は `--feature-set halfka-hm-merged`、bucket 数 8 です。FT の出力次元は `--ft-out` で変更できます (128 の倍数、既定 1536)。

### 局面の属性で bucket を分ける

`--bucket-mode spec --bucket-spec '<軸>+<軸>'` を指定すると、局面の属性に応じて bucket を分けられます。たとえば `--bucket-spec 'ownking:4/7+oppking:4/7'` と指定すると、両玉の段を 3 段ずつに区切って 9 bucket に分けます。分け方は KingRank9 (YaneuraOu の k3k3) と同じですが、bucket 番号の並びは `--bucket-mode kingrank9` と異なります。

軸は `+` で 3 つまで連結でき、左に書いた軸ほど上位の桁になります。たとえば `handmajor4+ownking:4/7+oppking:4/7` では 36 bucket になります。

| 軸 | 値 |
|---|---|
| `ownking:<区切り>` / `oppking:<区切り>` | 手番側 / 相手側の玉の段です。それぞれ自陣の最下段を 1 と数え、指定した段から次の区分が始まります。たとえば `ownking:2/3` なら 1 段目、2 段目、3〜9 段目の 3 つに分かれます。 |
| `handmajor3` | 飛車または角を持ち駒にしている側による分類です。どちらでもないか両方なら 0、手番側だけなら 1、相手側だけなら 2 になります。 |
| `handmajor4` | `handmajor3` と同じですが、両方が持っている場合を 3 として区別します。 |

bucket 数は各軸の値の個数を掛け合わせた数になり、2〜64 の範囲に収まっている必要があります。`--num-buckets` を指定する場合は、この数と一致させてください。また、`--progress-coeff` とは併用できません。

この mode で学習した `.bin` には `ls_bucket=` という項目が記録されます。`--init-from <net.bin>` は `--eval-only` でも学習でもこの項目を読み取るため、spec を指定し直す必要はありません (`--init-ft-only` を付けたときだけは、bucket の分け方を自分で指定します)。なお、この `.bin` を読み込むエンジンやツールは、spec による bucket 分けに対応している必要があります。

### FT の量子化倍率と FT 重みの QAT

LayerStack で `--ft-qa 255` を指定すると、駒の FT 重み、FT bias、Threat の重みをより細かい刻みで量子化できます。既定の倍率は 127 です。255 で書き出した `.bin` には `qa=255` が記録されるため、これに対応したエンジンが必要です。PSQT と dense 層の量子化倍率は変わりません。

- raw checkpoint から再開するときは、保存時と同じ倍率を指定します。
- `--eval-only --init-from <net.bin>` では、ファイルに記録された倍率を使います。
- `--init-from` から学習するときは、`--ft-qa` の値が新しい学習の倍率になります。ファイルの倍率が既定の 127 と異なる場合は、`--ft-qa` を明示しないと起動時にエラーで停止します。

`--ft-weight-qat` を指定すると、forward 計算時に `.bin` へ書き出すときと同様に丸めた FT の値を使います。具体的には、書き出す整数値を FT の倍率で割った値になります。factorizer の行がある場合は先に実際の行へ足し込んだうえで、重みと bias に倍率を掛けて丸めます (ちょうど中間の値は偶数側に丸めます)。その際、駒の FT 重みと FT bias は i16 の範囲 `[-32768, 32767]` に、Threat の FT 重みは対称な i8 の範囲 `[-127, 127]` に収めます。`--ft-fp16` を付けた場合は、この丸めた値を FP16 で保持します。勾配によって更新されるのは元の FP32 の重みであり、raw checkpoint にもこちらが保存されます。なお、次の節で説明する重みのクランプは、これとは別に働きます。対応しているのは LayerStack と、活性化関数が CReLU または Pairwise の `simple` です。

**初期値に関する注意:** 初期の重みが小さいと、丸めたときにすべて 0 になってしまい、FT が学習できなくなることがあります。

- 倍率 127 では、FT の既定の初期化 `uniform:fanin` の幅 (片側) は `sqrt(1 / fan_in)` になります。`halfka-hm-merged` のように FT の入力が 254² = 64,516 行を超えると、この幅が半刻み (0.5/127) より小さくなり、FT の重みがすべて 0 に丸められます。丸めた bias にも正の値がない場合、クランプ後の出力がすべて 0 になって勾配が流れなくなります。
- 倍率 255 では、Threat のない `halfka-hm-merged` であれば丸めた後も 0 でない値が残るため、最初の superbatch から `--ft-weight-qat` を使えます。
- Threat 特徴を加えると、`uniform:fanin` の fan_in は駒と Threat の行数の合計になります。この合計が (2 × 255)² = 260,100 行を超えると、倍率 255 でも幅が半刻み (0.5/255) より小さくなります。`--init-ft uniform:fanin-per-feature` を指定すると、駒の行は `sqrt(1 / 駒の行数)`、Threat の行は `sqrt(1 / Threat の行数)` の幅で初期化されます。Threat がない場合は `uniform:fanin` と同じになります。

学習が止まってしまうのを防ぐため、最初の superbatch から丸める LayerStack の新規学習では、feature set や倍率にかかわらず FT bias の初期値が定数 0.1 になります。それ以外の LayerStack の学習では、`zero` が既定です。0.1 が使われたかどうかは、起動時のログと experiment JSON の `params.init_preset` で確認できます。`--init-ft-bias` を指定した場合 (たとえば `zero` や `const:0.05`) は、常にその値を使います。その結果、丸めた重みがすべて 0 になり、かつ丸めた bias にも正の値がない場合は、学習を開始する前にエラーで停止します。

bias が負の値から始まったユニットは、入力の重みの和が bias の絶対値を超えるまで出力が 0 のままとなり、勾配も受け取りません。そのため、`uniform:abs:0.1` のように 0 を中心に広く分布させると、多くのユニットが学習の最後まで働かないままになることがあります。

丸めは学習の途中から始めることもできます。`--ft-weight-qat` と一緒に `--ft-weight-qat-start-sb N` (`N` は 1 以上 `--superbatches` 以下) を指定すると、`N` より前の superbatch では丸めない重みを使い、superbatch `N` の最初の step の直前に丸めを有効にします (`N` 以降から再開したときも丸めます)。なお、`--eval-only` では使えません。

### FT 重みを i8 の範囲に収める

次の option は、native CUDA backend の LayerStack を `--data` で学習するときに使えます。`--freeze-ft` とは併用できません。

| option | 働き |
|---|---|
| `--ft-weight-clamp-i8` | factorizer の行を足し込んだ駒の FT 重みを、±127 を FT の倍率で割った範囲に収めます。 |
| `--threat-weight-clamp-i8` | Threat の重みを同じ範囲に収めます。Threat の幅が FT と同じ場合にも狭い場合にも使えます (`--threat-profile` が必要です)。 |
| `--ft-weight-clamp-i8-interval <steps>` | 各 superbatch の終了時ではなく、optimizer の N step ごとに範囲へ収めます (既定の 0 は superbatch ごと)。上の 2 つの両方に効き、少なくとも一方の指定が必要です。 |

2 つのクランプは片方だけでも両方でも使え、FT factorizer や `--ft-fp16` とも併用できます。Threat のクランプは実際の行の重みだけを調整し、factorizer の行は変更しません。

raw checkpoint には、学習中の重みがそのまま保存されます。`.bin` を書き出すときは、足し込んだ重みのコピーを範囲に収めます。駒の FT 重みは指定した倍率の i16 として書き出し、Threat の重みは i8 の範囲に収まっていることを確認します。

### 出力層だけを学習する

`--init-from <net.bin> --init-ft-only --freeze-ft` を指定すると、FT (Threat と PSQT を含む) を読み込んで固定したうえで、出力層だけを新しい初期値から学習できます。初期値は `--init-l1` / `--init-l1-shared` / `--init-l2` / `--init-l3` で指定します。同じ FT を使ったまま bucket の分け方だけを変えて試したいときに使えます。比較の基準となる学習では、初期化と固定に関する option をそろえ、進行度の mode とその係数を指定してください。

feature set と FT の幅は元の net に合わせてください。PSQT は bucket ごとに列を持っているため、`--psqt` を指定する場合は、元の net が `--bucket-mode spec` で学習されたものであり、かつ新しい学習でも同じ spec を使う必要があります。

## GPU ごとの速度設定

通常は、速度に関する option を指定する必要はありません。LayerStack の学習では、FT の勾配の和を共有するかどうかが GPU と構成に応じて自動で決まります (`--ft-pair-rows`)。また、L1 の共有項の勾配は、既定で各 bucket の勾配を足し合わせて求めます (`--l1-shared-from-buckets`)。GPU ごとの推奨値や手動での指定方法、手元の GPU を使った簡単な比較手順については、[FT の勾配和の共有](training-speed.ja.md#ft-の勾配和の共有) を参照してください。

`layerstack` の `--gpu-fast-paths` は、GPU 上の高速な計算経路のうち、その構成で利用できるものをまとめて有効にします。勾配に使う局面の選び方と更新回数は変わりませんが、丸めの結果は変わります。棋力への影響は確認していません。数値精度を下げる `--all-optim` (FP16 と TF32) とは別の option なので、両方を同時に指定することもできます。対象となる option と条件については、[計算式を変えない速い計算経路](training-speed.ja.md#計算式を変えない高速化-option) を参照してください。

## 主な option

`nnue-train` の既定値は、動作確認向けの小さい値になっています。実際の学習でよく変更する option を以下の表にまとめます。表中で `layerstack` や `simple` と記載した option は、該当するサブコマンドの後ろに指定してください。それ以外の option はサブコマンドの前後どちらにも指定できます。ただし、`--data` のように複数回指定する option は、前後どちらか一方にまとめてください。

| option | 既定値 | 説明 |
|---|---:|---|
| `--superbatches` | 10 | 学習する superbatch 数です。既定値の 10 は動作確認用なので、実際の学習ではずっと大きい値を指定します ([学習量の目安](#学習量の目安) を参照)。 |
| `--batch-size` | 16384 | 1 回の勾配更新に使う局面数です。GPU の処理速度だけでなく、勾配のばらつきや更新回数を通じて学習結果にも影響します。 |
| `--feature-set` | halfka-hm-merged | 入力の feature set です。`halfkp` / `halfka-split` / `halfka-merged` / `halfka-hm-split` / `halfka-hm-merged` から選びます ([README](../README.ja.md) を参照)。 |
| `--latest-checkpoint-rate` | なし | 通常の保存の合間にも、N superbatch ごとに raw checkpoint と教師データの読み込み位置を `<--output>/latest-checkpoints/` へ保存し、直近 2 組を残します。`1 <= N < --save-rate` の範囲で指定します。 |
| `--keep-checkpoints` | すべて残す | 通常の保存で生成される raw `.ckpt` (重みと optimizer の状態) を、直近 N 個だけ残します。学習の失敗を後から調査するには、すべて残す既定値のままにしておくのが安全ですが、ディスク使用量は増えていきます。`--save-rate 20` で 400 superbatch 学習すると、`.ckpt` 20 個 × 約 1.8 GB (既定の LayerStack) で約 36 GB になります。空き容量が足りないときに個数を制限してください。なお、量子化した `.bin` は常にすべて残ります。 |
| `--win-rate-model` | OFF (layerstack) / 必須 (simple) | WRM (win-rate-model) loss を使います。出力は `net_output ≈ cp / --wrm-nnue2score` に収束します。`layerstack` では任意で、指定しない場合は sigmoid の二乗誤差が使われます。`simple` では必須です。`simple --fv-scale` を省略する場合は、重みを読み込むかどうかにかかわらず `--scale` と `--wrm-nnue2score` を同じ値にしてください。上の例では両方が 290 なので `FV_SCALE=28` になります。調整用の option は [WRM loss のチューニング](wrm-loss-tuning.ja.md) を参照してください。 |
| `--fv-scale` (`simple`) | なし | アーキテクチャ文字列に書き出す評価値のスケール (正の整数) です。省略時の値の決まり方と条件は [例 1](#例-1-halfkp-nnue-を学習-simple-アーキ) を参照してください。v9 以降の checkpoint から再開する場合は再指定不要ですが、v8 以前では指定し直さないと `--scale` から計算した値に戻ります。`layerstack` にも `--fv-scale` があり、省略した場合は通常の sigmoid loss では `--scale` から計算され、WRM loss では値が書き出されないためエンジン側で指定する必要があります。 |
| `--optimizer` | ranger | `ranger`、`radam`、`adamw`、`sgd` (古典的な momentum) から選びます。raw `.ckpt` から通常どおり再開する場合は、元と同じ optimizer を指定してください。 |
| `--lookahead-init` (`layerstack`) | zero | Ranger において、新しく初期化した層の slow 重みの初期値を決めます。`zero` は 0 で初期化し、`fast` は初回更新の前に FP32 の重みをコピーします。いずれの場合も、`--init-from` で読み込んだ層には読み込んだ重みが、`--resume` では保存されていた slow 重みが使われます。 |
| `--beta1` | optimizer による | 一次モーメントの減衰率 (beta1) です。どの optimizer でも `[0, 1)` の範囲で指定できます。省略時は `ranger` が 0.99、`radam`・`adamw`・`sgd` が 0.9 になります (`sgd` では momentum として使われます)。使用した値は experiment.json の `beta1` に記録されます。再開時は元と同じ値を指定してください。`--lineage-kind` を指定せず自動判定に任せた場合、値が異なる run は派生 (fork) として記録されます。 |
| `--init-seed <u64>` | 組み込みの seed | `layerstack` と `simple` の重みを乱数で初期化する際の seed です。乱数を使う他の `--init-*` 指定にも適用されます。`--init-from` と併用するには `--init-ft-only` が必要で、その場合は新しく初期化する出力層に使われます。`--resume` では checkpoint の重みを使いますが、同じ設定の続きと判定されるよう元の seed を指定してください。 |
| `--transfer-radam-momentum` | off | `--optimizer sgd --resume <RAdam の .ckpt> --lr <SGD の学習率>` と組み合わせて使います。量子化前の重みと勾配の一次モーメントを引き継ぎつつ、SGD の更新回数・学習率のスケジュール・教師データの読み込み位置は最初から始めます。元の run が `--optimizer radam` であったことを確認し、出力先または net ID は新しく指定してください。 |
| `--score-drop-abs` | なし | 評価値の絶対値がこの値以上の局面を学習から除外します。詰みに近い極端な評価値を除くために使い、1 以上の値を指定します。 |
| `--skip-in-check` | off | 手番側の玉に王手がかかっている局面を、すべての学習用教師データ (PSV と HCPE) から除外します。混ぜる教師データと tree sample も対象ですが、検証用データには影響しません。 |
| `--in-check-mask <PATH>` / `--mix-in-check-mask <PATH\|none>` | なし | 事前に計算した `--skip-in-check` の判定結果を渡すことで、王手判定のための復号を省きます ([学習局面の間引き](#学習局面の間引き) を参照)。 |
| `--skip-mask <PATH>` | off | bitmap で指定した行をメインの教師データから除外します ([学習局面の間引き](#学習局面の間引き) を参照)。 |
| `--score-clamp-abs` | なし | 残った局面の評価値を `[-N, N]` の範囲に収めます。評価値の上限が異なる教師ファイル同士をそろえるのに使います。`--score-drop-abs` と併用する場合は、その値より小さい値を指定してください。 |
| `--mix-data PATH` / `--mix-rate R` | なし | 別の教師データを指定した割合で混ぜます。2 つの option を同じ順序で繰り返し指定してください。各割合は正の値とし、合計が 1 未満になるようにします。残りの割合は `--data` から取得されます。すべての教師データの形式は統一してください ([別の教師を割合を決めて混ぜる](#別の教師を割合を決めて混ぜる) を参照)。 |
| `--mix-seed` | 0 | 局面ごとにどの教師データから取得するかを決める seed です。shuffle 用の seed とは独立しています。`--mix-data` の指定が必要です。 |
| `--threads` | 16 | **必ず設定してください。** GPU の処理が速いため、CPU 側の dataloader がボトルネックになりやすくなります。CPU の物理コア数を目安に始めて調整してください。1 のような小さい値では pos/s が大きく低下します。`NNUE_TRAIN_STEP_PROFILE=1` を付けて実行すると、h2d / fwd / bwd / optimizer の各所要時間を確認できます。 |
| `--teacher-shuffle-buffer-mib` | 0 | 教師データを先読みして shuffle するためのバッファサイズ (バッファ 1 つあたりの MiB) です。既定の `0` ではバッファを使わず順番に読み込むため、教師データはあらかじめディスク上でシャッフルしておいてください。正の値を指定すると 2 つのバッファで先読みし、epoch ごとにバッファ内を shuffle します。`auto` を指定すると、総 RAM と cgroup の上限 (入れ子の cgroup v2 を含む) の小さい方の 1/16 が使われ、上限は 4096 MiB です。バッファを 2 つ使うため、増加するメモリは実際の設定値のおよそ 2 倍になります。 |
| `--no-teacher-shuffle` | OFF | 2 つのバッファによる先読みは残したまま、バッファ内の shuffle だけを無効にします。先読みの効果とシャッフルの効果を切り分けて調べる際に使います。`--teacher-shuffle-buffer-mib` が 0 より大きい場合のみ有効です。 |
| `--teacher-shuffle-seed` | 0 | バッファ内の shuffle に使う seed です。epoch とバッファ番号を組み合わせて使用します。教師データの並び順に影響するのは、`--teacher-shuffle-buffer-mib` が 0 より大きい場合だけです。`--ft-grad-keep` を 1 未満にすると、バッファを使わない場合でも、勾配計算に使う局面を選ぶ seed として使われます。同じ値を指定すれば並び順も再現され、worker が複数あっても batch は入力順に学習へ渡されます。 |
| `--test-tail-positions` | なし | `--data` の末尾 N 局面を検証用に取り分け、学習には使いません ([held-out validation](#held-out-validation) を参照)。held-out validation にはこの方法を推奨します。 |
| `--test-positions` | なし (全部) | `--test-tail-positions` または `--test-data` を使う場合に、1 回の検証で評価する局面数の上限を、16 以上の値で指定します。省略すると、検証に使える局面をすべて評価します。評価する局面数は、学習時の batch size にかかわらず 16 の倍数に切り下げられます。 |
| `--bucket-mode` (`layerstack`) | progresskpabs | 局面を bucket に割り当てる方式です。`progresskpabs` / `progresskpabsq16` / `kingrank9` / `spec` から選びます。各方式の違いは [例 2](#例-2-layerstack-nnue-を学習する) の表を参照してください。 |
| `--num-buckets` (`layerstack`) | 8 (`kingrank9` は 9、`spec` は定義から決まる) | `progresskpabs` / `progresskpabsq16` では 1〜64 の整数を指定でき、各局面は `min(N-1, floor(progress * N))` 番の bucket に割り当てられます。`kingrank9` では 9 のみ指定できます。9 bucket の checkpoint や `.bin` を進行度ベースの mode で `--resume` / `--init-from` する場合は、`--num-buckets 9` を指定してください。 |

`--batches-per-superbatch` (6104)、`--lr` (8.75e-4)、`--save-rate` (20) などは既定値のままで構いません。学習率や WDL のスケジュール、および学習時のみ WDL lambda に加える jitter については、[学習スケジュール](training-schedule.ja.md) を参照してください。

### 学習量の目安

1 superbatch あたりの局面数は `batches-per-superbatch × batch-size` で、既定値では約 1 億局面になります。これは、上流のチェス向け NNUE トレーナーである [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) の 1 epoch (`--epoch-size` の既定値は 1 億局面) とほぼ同じ規模です。なお、nnue-pytorch の既定は 800 epoch です。`--superbatches` は、教師データの量と過学習のバランスを見て決めてください。

所要時間は、使用する GPU や FP16 の有無などの構成によって大きく変わります。

### 学習局面の間引き

次の option は、学習に使う局面を間引いたり除外したりします。既定では何も間引きません。また、検証用の局面 (`--test-data` と `--test-tail-positions`) には適用されません。

| option | 既定値 | 意味 |
|------------|------|------|
| `--keep-rate R` | 1 | 局面を残す確率 (`0 < R <= 1`) です。 |
| `--min-ply N` | なし | `game_ply <= N` に該当する PSV の局面を除外します。HCPE では使えません。 |
| `--ply-keep-curve POINTS` | なし | 手数ごとの残存確率を `手数:確率` の形式で指定し、カンマで区切ります。手数は 0 以上で昇順に並べ、確率は `[0, 1]` の範囲にします。HCPE では使えません。 |
| `--bucket-keep-rates r0,r1,...` | なし | bucket ごとの残存確率です。間引き用 bucket の数だけ `[0, 1]` の値を並べます。通常は LayerStack の出力層を選ぶ bucket を使いますが、[別の bucket を定義する](#ルーティングと別の-bucket-で間引く) こともできます。 |
| `--skip-seed N` | 0 | 間引きに使う seed です。 |
| `--decided-score N` と `--decided-accept F` | 無効 | メインの教師データのみに適用されます。学習に使う評価値の絶対値が `N` 以上の局面を、確率 `F` (`[0, 1]`) で残します。必ず両方を指定してください。`N` の範囲は `[1, 32768]` です。 |
| `--wld-skip` | 無効 | メインの教師データの PSV のみに適用されます。学習に使う評価値と、記録された勝敗の一致度に応じて局面を残します。 |

たとえば `--keep-rate 0.25 --min-ply 18 --ply-keep-curve
"0:0.025,22:0.05,25.5:0.2,29.5:0.8,32:1"` と指定すると、一様な間引きと序盤の間引きを組み合わせられます。指定した点の間は直線で補間され、両端の外側では端の確率がそのまま使われます。

**適用順序と組み合わせ:** `--score-drop-abs`、`--min-ply` と一様な間引き、`--decided-score`、手数ごとの確率、`--wld-skip`、`--skip-mask`、`--skip-in-check`、bucket ごとの確率の順に適用されます。`--score-clamp-abs` は `--decided-score` の直後に適用されます。一様な間引き・手数・bucket の確率は掛け合わせて使われ、`--decided-score` の判定には別の乱数が使われます。

**`--decided-score`** は、dual-label PSV や score sidecar から評価値を選んだ後、`--score-clamp-abs` を適用する前の値で判定します。混ぜる教師データと、[`--tree-sample-eval-only`](#tree-sample) で扱うフラグ付きの局面は対象外です。ログの `decided_kept` と `decided_skipped` には、この判定まで進んだ局面数が記録されます。

**`--wld-skip`** は、評価値を WRM の目標値 `p` に変換します。`p` は引き分けを半分として数える期待値であり、純粋な勝率ではありません。手番側が勝った局面は確率 `p` で、負けた局面は確率 `1 - p` で残します。この判定にも別の乱数が使われます。

- `p` の計算には、loss と同じクランプ後の評価値と、`--wrm-target-offset`、`--wrm-target-scaling` を使います。これは sigmoid loss で学習する場合も同じです。
- 引き分け、勝敗の記録がない局面、フラグ付きの tree sample、混ぜる教師データは対象外です。フラグ付きの tree sample に記録された勝敗は対局結果ではないため、`--tree-sample-eval-only` を付けていない場合も対象外になります。
- ログの `wld_kept` と `wld_skipped` には、この判定が行われた局面のみがカウントされます。

**再現性:** 局面を残すかどうかは、seed、教師データの番号 (`--data` が 0、`--mix-data` は指定順に 1 以降)、0 始まりの epoch 番号、教師データ内の行位置だけで決まります。shuffle 用のバッファや `--threads` には左右されません。除外された分は後続の局面で補われるため、batch の局面数は減りません。教師データを 5 周続けて読み込んでも使える局面が 1 つもない場合は、エラーで停止します。

**ログと記録:** これらの option を使うと、superbatch ごとに教師データ別と全体の累計が `read` (読んだ数) と `kept` (残した数) で表示されます。先読みした局面も含まれます。出力層を選ぶ bucket で間引く場合は、その手前の条件を通過した局面数と残した局面数も bucket 別に表示されます (フラグ付きの tree sample は両方にカウントされます)。設定は `experiment.json` の `params.sampling` に保存され、学習設定の同一性を判定する recipe fingerprint にも含まれます。すべて既定値の場合は省略されます。

#### 王手がかかっている局面を除く

`--skip-in-check` を指定すると、手番側に王手がかかっている局面がすべての学習用教師データから除外されます。有効にした場合は `experiment.json` の `params.sampling.skip_in_check` に記録され、この項目がなければ無効です。除外した局面数は、`[sampling]` ログと `results.skipped_in_check` に、メインの教師データ、混ぜる教師データの順で記録されます。先読みした分や 2 周目以降に読み込んだ分も含まれ、起動のたびに 0 からカウントされます。手前の条件で除外された局面は含まれません。

王手の判定には局面の復号が必要です。教師データごとに判定結果をあらかじめ書き出しておき、学習時に渡すことで、この復号処理を省けます。

```bash
target/release/nnue-train --data <teacher.psv> --threads 16 \
  in-check-mask --mask-output <teacher.check.bits>
target/release/nnue-train --data <teacher.psv> --skip-in-check \
  --in-check-mask <teacher.check.bits> ... \
  layerstack --layerstack-head split-skip ...
```

- `--data` に複数のファイルを指定する場合は、両方のコマンドに同じファイルを同じ順序で渡してください。
- 混ぜる教師データの分は、そのファイルを `--data` に指定して書き出します。学習時には `--mix-in-check-mask PATH|none` を、`--mix-data` と同じ順序でファイルごとに 1 つずつ指定してください。
- 判定結果を渡すかどうかで、batch、除外される局面数、再開位置は変わりません。再開時に指定を付け外しすることもできます。
- 判定結果は局面のみで決まります。同じ局面に別の評価値を付けた教師データでも同じファイルを使えるほか、`teacher.psv` から作成したものは `teacher.psv.zst` にも使えます。
- 起動時にファイルサイズを確認し、教師データ全体から選んだ最大 65536 行と照合します。一致しなければエラーになります。
- 復号できない HCPE の行があると、書き出しは失敗します。判定結果を渡さずに `--skip-in-check` を使う場合は HCPE の全行を復号するため、壊れた行があれば必ずエラーになります。判定結果を渡した場合は、間引きで除外される行は復号されません。なお、PSV で復号されるのは他の条件を通過した行のみです。
- 使用したファイル名は、`experiment.json` の `params.in_check_masks` にメインの教師データから順に記録されます。

#### 指定した行を除く

`--skip-mask <PATH>` は、bitmap で指定した行をメインの教師データ (PSV と HCPE) から除外します。tree sample も対象になりますが、混ぜる教師データと検証用データには影響しません。`--score-override` や `--dual-label-psv` と併用できます。

- `--data` のファイルを指定順に連結したものとして、行を 0 から数えます。検証用に取り分けた末尾も含めて数えます。byte `j` の下位から `k` 番目の bit が、行 `8*j+k` に対応します。
- ファイルサイズは、行数を 8 で割って切り上げた byte 数にします。最終 byte で余った bit は 0 にしてください。
- 除外した局面数は、`[sampling]` ログと `results.skipped_by_mask` に `skipped_in_check` と同じ順で記録されます。王手もかかっている行はこちらにカウントされます。また、bucket ごとの確率判定より前にカウントされるため、bucket の間引きで除外されるはずだった行も含まれます。

#### 再開時に除外条件を変更する

通常の再開では、`--skip-in-check` の有無が変わった場合や、`--skip-mask` の有無・ファイル名・ファイルサイズ・SHA-256 のいずれかが変わった場合にエラーになります。SHA-256 は起動時にファイル全体を読み込んで計算するため、1 GiB あたり数秒かかります。条件を変更して再開するには、`--resume-input restart` を付けるか、`--start-superbatch` を明示してください。この場合、教師データは先頭から読み直されます。なお、`.loader.json` のない古い checkpoint では警告のみが出力されます。

#### ルーティングと別の bucket で間引く

玉の段で出力層を選びつつ、局面の進行度で間引くには、`--keep-progress-coeff progress.bin --keep-num-buckets 8` を使います。

```bash
target/release/nnue-train --data teacher.psv \
  --keep-progress-coeff progress.bin --keep-num-buckets 8 \
  --bucket-keep-rates 1,1,1,1,0.9,0.7,0.5,0.3 \
  layerstack --layerstack-head split-skip --bucket-mode spec --bucket-spec 'ownking:4/7+oppking:4/7'
```

spec に基づいて分けて間引くには、たとえば `--keep-bucket-spec 'handmajor3'` と 3 つの確率を指定します。bucket 数は spec から決まります。進行度を使う場合の bucket 数は既定で 8、指定できる範囲は 1〜64 です。これら 2 つの方法は併用できません。間引き専用の bucket は `simple` でも使えます。教師データの分布や、出力層を選ぶ bucket との重なりは、[bucket の分布を調べるツール](progress-bin.ja.md#bucket-分布の確認) で確認できます。

混ぜる教師データにも同じ設定が適用されます。ただし、`--mix-keep-rate` に数値を指定した教師データでは、その確率が使われます。dual-label PSV では、どちらの評価値を使っても、同じ局面は同じ bucket に入ります。

既定では、乱数の値からどの bucket でも結果が変わらないと分かった局面について、bucket の計算を省略します。そのため、bucket 別の局面数は表示されません。`--monitor-keep-buckets` を付けると、すべての候補を bucket に分類し、正確な局面数を `[sampling]` の `keep_bucket` 行に表示します。どちらの設定でも、残る局面は同じです。

`experiment.json` の `params.sampling.keep_bucket` には、spec、または係数ファイル名と bucket 数が記録されます。保存された読み込み位置から再開する際は、間引きの定義と係数ファイルの内容が照合されます。

### 別の教師を割合を決めて混ぜる

```bash
target/release/nnue-train --data main.psv \
  --mix-data tree.psv --mix-rate 0.03 --mix-seed 42 \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

この例では、学習局面の約 3% を `tree.psv` から、約 97% を `main.psv` から取得します。さらに教師データを増やす場合は、`--mix-data` と `--mix-rate` を同じ順序で繰り返し指定してください。

混ぜる教師データごとの扱いは、次の option で指定します。`--mix-data` と同じ順序でファイルごとに 1 つずつ、サブコマンドの前後どちらか一方にまとめて指定してください。どの教師データにも指定しない場合は省略できます。

| option | 指定できる値 | 省略したとき |
|---|---|---|
| `--mix-score-drop-abs` / `--mix-score-clamp-abs` | `N`、またはメインの教師データと同じ値を使う `inherit` を指定します。クランプ値は除外の閾値より小さくします | `inherit` |
| `--mix-keep-rate` | フラグのない局面を残す確率 `F` (`[0, 1]`) を指定します。数値を指定すると、他の間引き設定はこの教師データに適用されません。`inherit` を指定するとメインの教師データの間引き設定を使います | `inherit` |
| `--mix-dual-label-psv` | `all`、`gated`、`none`、またはメインの教師データの `--dual-label-psv` と同じ設定にする `inherit` を指定します (メイン側に指定がなければエラーになります) | `none` |
| `--mix-score-override` | score sidecar のパス、または `none` | `none` |
| `--mix-in-check-mask` | 王手判定結果のパス、または `none` (`--skip-in-check` の指定が必要) | `none` |

**割合:** 指定した割合は、bucket に依存しない条件を通過した後の期待値であり、batch ごとに局面数を固定するものではありません。bucket の間引きで局面が除外されると、教師データを選ぶところからやり直します。フラグ付きの tree sample と、`--mix-keep-rate` に数値を指定した教師データの局面は、bucket の間引きを必ず通過します。そのため、メインの教師データの局面が多く除外されると、これらの局面を含む教師データの割合が指定値より大きくなることがあります。`[teacher-mix]` ログで実際の局面数を確認し、`--mix-rate` を調整してください。

**評価値の選び方:** 教師データごとに、まず使用する評価値を選び、除外の閾値以上の局面を取り除いてから、残った局面の評価値をクランプします。

- PSV の各行は、34〜35 byte 目 (0 始まり) に 2 つ目の評価値を持てます。`--dual-label-psv all` は全行でこの 2 つ目の評価値を使い、`gated` は 39 byte 目の bit 0 が立っている行のみ元の評価値を使います。`--mix-dual-label-psv` でも同じ規則が適用されます。どちらも PSV 専用です。
- score sidecar は、1 行につき 1 つの little-endian i16 を並べたファイルです。`--score-override-mask` を使うと、bitmap の bit が立っている行では元の評価値が残ります。
- `--dual-label-psv` と `--score-override` は `--data` の教師データのみに適用されます。サブコマンドの前後のうち、`--data` と同じ側に指定してください。
- 1 つの教師データで score sidecar と dual-label は併用できません。`--mix-score-override` と `--mix-dual-label-psv` を両方使う場合は、sidecar を使う教師データの `--mix-dual-label-psv` に `none` を指定してください。

**読み込み方法:** 各教師データは、末尾まで到達すると先頭に戻ります。`--test-tail-positions` で末尾が検証用に取り分けられるのはメインの教師データのみで、混ぜる教師データはすべて読み込みます。混ぜる教師データからは、検証に使う局面をあらかじめ除いておいてください。空の教師データや、使える局面が 1 つもない教師データは、選択された時点でエラーになります。どの教師データから取得するかは、`--mix-seed` と混合後の局面の通し番号だけで決まります。shuffle 用のバッファを使う場合は、混合後の局面でバッファを埋めます。

**評価値のみで学習する局面:** 勝敗の記録がない局面は、結果を 0 (引き分け) として記録したうえで `--wdl-ignore-draws` を付けると評価値のみで学習できます。ただし、この指定はメインの教師データを含むすべての教師データの実際の引き分け局面にも効きます (勝ちと負けの局面には影響しません)。なお、`--wdl 0` を指定すると、`--wdl-cycle-delta` や WDL の jitter を使う場合を除き、すべての局面を評価値だけで学習します。

**ログと記録:** `[teacher-mix]` には、各 superbatch で実際に学習した局面数と割合が教師データごとに表示されます。先読みしただけの局面は含みません。source 0 がメインの教師データで、1 以降が `--mix-data` の順です。`experiment.json` には、ファイル名・割合・教師データごとの設定が `params.mix_data` に、seed が `params.mix_seed` に記録され、どちらも recipe fingerprint に含まれます。再開する際は、これらの設定に加えて sidecar が同じファイルかどうかも照合されます。

### tree sample

`--tree-sample-eval-only` を指定すると、フラグ付きの PSV 局面を WDL のスケジュールにかかわらず評価値のみで学習します (WDL の重みは 0 になります)。フラグは、padding byte (39 byte 目) の bit 1 で表現します。PSV 形式の `--data` が必要で、すべての教師データに適用されます。

`--tree-sample-accept F` は、フラグ付きの局面を確率 `F` (0〜1、既定値 1) で残します。フラグ付きの局面には、`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、`--mix-keep-rate` は適用されません。

この option を使う場合、padding byte で立ててよいのは bit 0 と bit 1 のみです。

- メインの教師データでは、bit 0 が `--dual-label-psv gated` のフラグとして機能します。
- 混ぜる教師データでは、`--mix-dual-label-psv gated` を指定したときのみ bit 0 がそのフラグとして解釈されます。また、`all` または `gated` (`inherit` で引き継いだ場合を含む) では、bit 1 が立っている行はエラーになります。
- `--test-data` と `--test-tail-positions` にフラグ付きの局面があるとエラーになります。

### 教師データの先読みと shuffle

既定 (`--teacher-shuffle-buffer-mib 0`) では教師データを順番に読み込むため、あらかじめディスク上でシャッフルしておいてください。正の値または `auto` を指定すると shuffle 用のバッファ (以下「窓」とも呼びます) が使われます。学習が一方のバッファを使っている間に、裏でもう一方のバッファを読み込んで並べ替えます。並べ替え方は epoch ごとに変わるため、同じファイルを何周しても同じ順序にはなりません。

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

- **メモリ使用量:** バッファを 2 つ確保するため、増加するメモリは行ごとの管理情報を含めて最大で指定値の 2 倍になります。たとえば 4096 を指定すると約 8 GiB 増えます。
- **`auto`:** 総 RAM と cgroup のメモリ上限 (入れ子の cgroup v2 を含む) のうち小さい方の 1/16 をバッファ 1 つ分に使い、4096 MiB を上限とします。メモリが 8/16/32/64 GiB 以上の場合、それぞれ 512 MiB/1 GiB/2 GiB/4 GiB になります。他のプロセスが使っているメモリ量には左右されません。
- **サイズの選び方:** バッファを大きくすると HDD の長い読み込み待ちを吸収しやすくなりますが、最初の batch までの待ち時間、並べ替えの CPU 時間、メモリへのランダムアクセスが増えます。256 のような小さい値にすれば、これらを抑えられます。
- **バッファに入る局面数:** batch の倍数に切り下げられ、1 batch に満たないサイズはエラーになります。epoch 末尾の局面が次の epoch と混ざることはありません。ただし、複数の教師データを混ぜる場合、バッファは個々の教師データの epoch の境界をまたぎます。
- **記録:** 起動時のログ (`N MiB x2 (auto)`) と `experiment.json` で、実際のサイズを確認できます。

score sidecar、`--score-drop-abs`、`--score-clamp-abs` は、バッファに入れる前に適用されます。

`--threads` は、局面の復号と特徴抽出を行う worker 数を指定します。これとは別に、教師データの行を読み込んで間引く補助 worker も同じ数だけ起動します。補助 worker はすべての教師データで共有され、バッファを使わない場合も動作します。教師データごとに、4096 行単位のまとまりを最大 64 個まで先読みします。バッファ内の並べ替えは、`--threads` の値にかかわらず別の 1 スレッドで行います。worker の数が変わっても、batch が学習へ渡される順序は変わりません。なお、bucket の間引きを強くするほど、学習に使う 1 局面に対して復号する局面数は増えます。

学習を終了するときは、実行中の読み込みが終わるのを待ちます。そのため、ストレージが遅かったり応答しなくなったりした場合は、終了までに時間がかかることがあります。

### 教師データの条件

`--data`、`--test-data`、`loader-digest` サブコマンドは、PSV、圧縮された PSV、HCPE のいずれにも対応しています。一方、リスコア (`--rescore-input`) で読み込めるのは非圧縮の PSV のみで、`.hcpe` や `.zst` という名前のファイルはエラーになります。score sidecar は行数で対応づけるため、どの形式でも使用できます。PSV 固有の項目を参照する option (`--dual-label-psv`、`--min-ply`、`--tree-sample-eval-only` など) は、HCPE ではエラーになります。

- 行形式と局面の正しさを保証するツールで作成した教師データを使用してください。学習時には、起動時にファイル全体を検証したり、PSV の局面ごとに構造を検査したりはしません。HCPE では、Huffman 符号や駒数が不正な行を復号した時点でエラーとなり、学習が停止します。
- 学習中は入力ファイルを変更しないでください。教師データを作り直す場合は、別のファイルに書き出してください。
- PSV のリスコアでは、評価値を書き出す前に玉の配置と駒の総数を検査します。ただし、指し手の合法性やあらゆる破損パターンまで調べるわけではありません。

## 教師 pool のリスコア (score sidecar)

`--rescore-input` を指定すると、学習済み net の forward で PSV の全行の評価値を計算し直し、little-endian i16 の score sidecar (`<入力名>.scores.i16`) に出力します。評価値は入力と同じ順序で、1 行につき 1 つずつ書き出されます。

```bash
target/release/nnue-train \
  --rescore-input /path/to/pool.psv --rescore-output /path/to/scores/ \
  --rescore-score-scale 1200 --batch-size 65536 \
  --init-from /path/to/net.bin \
  layerstack --ft-out 3072 --l1 16 --l2 32 --num-buckets 9 \
  --bucket-mode progresskpabs --progress-coeff /path/to/progress.bin
```

- `--rescore-score-scale` に既定値はありません。その net の学習時に使った `--wrm-nnue2score` の値を指定してください。評価値は、`net_output * scale` を丸めたうえで `± --rescore-score-clip` (既定 10000) の範囲に収めた値になります。
- 重みは `--init-from` (量子化済みの `.bin`) または `--resume` (raw `.ckpt`) から読み込みます。`.bin` の場合は量子化してから元に戻した重みを使い、`.ckpt` の場合は FP32 の元の重みを使って評価します。どちらを使ったかは `.meta.json` に記録されます。
- 処理を中断しても途中から再開できます。`.in-progress` ファイルには評価値に影響する条件 (net の sha256、bucket の分け方、progress 係数、評価値への変換、ビルド時の commit) が記録されており、条件がすべて一致すれば記録済みの行の続きから書き出します。1 つでも変わっていれば最初から作り直します。ただし、`--resume` に渡す `.ckpt` や入力 PSV を、ファイルサイズと更新時刻が同じ別のファイルに置き換えても検出できません。
- 変更のある Git チェックアウトや Git の外でビルドした binary では、完了済みの sidecar をスキップすることも、中断した続きから再開することもできません。時間のかかるリスコアには、変更のないチェックアウトでビルドした binary を使ってください。
- 既定では FP32 による厳密な forward を使います。既定の方式でも後述の `--rescore-qat-forward` でも、`--score-drop-abs` などの学習用の条件や、`--tf32`・`--ft-fp16` などの精度を下げる option は使えません。さらに既定の方式では `--ft-weight-qat` と dense QAT も使えないため、`--qat dense` で学習した checkpoint を `--resume` に渡す際は `--qat off` を付けてください。
- 進行度を使う bucket mode では、`--progress-coeff` の指定が必要です。

`--resume /path/to/net.ckpt` に `--rescore-qat-forward` を併用すると、学習中の検証と同じ forward で評価値を計算でき、エンジンの整数計算による評価値と局面ごとに比較できます。ただし、検証の値を再現できるのは FT の forward を FP32 で計算した学習に限られます。この方式では `--ft-fp16`、`--ft-fp16-out`、`--tf32` は使えません。結果は `<入力名>.scores.i16.qat-forward` に入力と同じ順序で書き出され、進行状況ファイルと `.meta.json` も別に作成されます。

重み、完了した更新回数、dense QAT の warmup は raw checkpoint から読み込みます。`--qat` を省略した場合は保存されている設定を引き継ぎます。`--ft-qa 127` または `--ft-qa 255` を、checkpoint の倍率に合わせて指定してください。FT 重みの QAT 設定は checkpoint に記録されないため、`--ft-weight-qat` と `--ft-weight-qat-start-sb` は指定していなかった場合も含めて学習時と同じにします。`--ft-weight-qat-start-sb N` を指定した場合は、保存されている superbatch が `N` 以上であれば丸めが有効になります。実際に使った QAT の状態は、起動時のログ、進行状況ファイル、`.meta.json` で確認できます。

## held-out validation

SPRT の自己対局を待たずに過学習や発散 (NaN) に気付くには、held-out validation を使います。勾配の更新には一切使わない局面を superbatch ごとに評価し、`test_loss` と `test_acc` を表示します。`--test-tail-positions` (または `--test-data`) を指定すると有効になります。検証に使える局面をすべて評価し、`--test-positions` を指定した場合はその数までに抑えます。関連する option や検証用局面の選び方、指標の読み方については、[held-out validation](held-out-validation.ja.md) を参照してください。

## 学習中断・再開

raw `.ckpt` には、**重み、optimizer の状態 (m / v / slow / step)、superbatch の番号** といった学習の状態がすべて保存されています。電源断や GPU のエラーで学習が止まっても、学習時と同じ option とサブコマンドに `--resume` を付け加えれば再開できます。再開前に確認すべき点や外すべき option については、[電源断などで止まった後の再開](#電源断などで止まった後の再開) を参照してください。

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

通常は、checkpoint の次の superbatch から学習を続けます。`--start-superbatch N` を明示すると過去の superbatch からやり直すこともできますが、その場合は教師データを先頭から読み直します。

`simple` の `fv_scale` は v9 以降の形式の checkpoint に保存されているため、再開時に指定し直す必要はありません。v8 以前の形式から再開するときは `simple --fv-scale <N>` を改めて指定してください (省略すると `--scale` から計算した値に戻ります)。なお、どの形式であっても、`--fv-scale` を省略する場合は `--scale` と `--wrm-nnue2score` を同じ値にする必要があります。この条件は checkpoint を読み込む前に検査されます。

終点のある学習率スケジュールを使っている場合、その終点も checkpoint に保存されます。再開時に `--superbatches` を変更しても、学習率の曲線は変わりません。どの値が優先されるかの詳細は、[Horizon と resume](training-schedule.ja.md#horizon-と-resume) を参照してください。

> **`--resume` と `--init-from` の違い**: `--init-from` は量子化した `.bin` から重みだけを読み込み、optimizer の状態は **初期化します** (fine-tuning や追加学習に使います)。一方、`--resume` は raw `.ckpt` から重みと optimizer の状態の両方を復元し、中断した時点から学習を続けます。この 2 つは同時に指定できません。

### 電源断などで止まった後の再開

電源断や OS の再起動、プロセスの強制終了で学習が止まっても、最後に保存した checkpoint から再開できます。失われるのはその checkpoint より後に進んだ学習分だけで、保存がすべて完了していれば最大でも `--save-rate` (既定は 20) superbatch 分にとどまります。ただし LayerStack では、checkpoint の書き込み中に止まると、1 つ前の checkpoint より後の学習分も失われます。詳しくは[止まったときに失う量を減らす](#止まったときに失う量を減らす)を参照してください。1 superbatch の処理に時間がかかる場合は、失っても許容できる時間から `--save-rate` を決めてください。

再開する前に、次の点を確認してください。

1. 同じ出力先に書き込んでいる trainer が動いていないことを確認します。
2. 学習がまだ終わっていないことを確認します。最後の superbatch (`--superbatches`) の `.bin` と `.ckpt` がそろっていれば、学習はすでに完了しているためやり直す必要はありません。その `.loader.json` がなくても、experiment JSON が `completed` になっていなくても同様です。ただし、これは run ごとに出力先を分けており、以前の run のファイルが残っていない場合に限ります。制御ファイルで終了点を変更した run では、変更後の終了点を基準に判断してください。
3. 再開に使う checkpoint を選びます。同じ保存タイミングで書かれた同名の `.loader.json` が並んでいる `<net-id>-<sb>.ckpt` のうち、番号が最も大きいものを使います。`--latest-checkpoint-rate` を付けた run では、`latest-checkpoints/` にある組も候補に含めます ([止まったときに失う量を減らす](#止まったときに失う量を減らす) を参照)。
   - 保存時は `.bin`、`.ckpt`、`.loader.json` の順に 1 つずつ置き換えます。そのため、保存の途中で停止した場合や、保存直後の電源断で `.loader.json` の置き換えだけが失われた場合は、`.loader.json` のない `.ckpt` が残ります。こうした `.ckpt` から再開すると警告が出て教師データを先頭から読み直すことになるため、1 つ前の checkpoint を使ってください。
   - 学習をやり直した際などに、同じ出力先へ同じ番号の superbatch を保存し直すと、新しい `.ckpt` の隣に古い `.loader.json` が残ることがあります。trainer は 2 つが同じ保存のものかどうかを調べないため、番号が重なる run は別の出力先に保存してください。
   - `.loader.json` のそろった組がなく `.ckpt` だけが残っている場合は、`--resume-input restart` を付けて再開すると、重みと optimizer の状態を復元したうえで教師データを先頭から読み込みます。`.ckpt` が 1 つもない場合は、最初から学習し直してください。
4. 残っている一時ファイルは削除してかまいません。`.bin` と `.ckpt` の一時ファイルは `.tatara-tmp` で終わる隠しファイル (通常は `.<出力ファイル名>.<乱数>.tatara-tmp`)、`.loader.json` の一時ファイルは `.tmp` で始まる隠しファイルです。いずれも checkpoint として読み込まれることはありません。
5. 制御ファイル (既定は出力先の `control.json`、`--control-file` を指定した場合はそのパス) で終了点を変更した run では、再開前に [superbatch 境界で停止する](#superbatch-境界で停止する) の再開時の注意事項を読んで従ってください。`pause` は起動時に無視されるため、true のままでもかまいません。

再開時は、学習時と同じ option とサブコマンドに `--resume <選んだ .ckpt>` を付け加えて実行します ([上の例](#学習中断再開) を参照)。元のコマンドに次の option が含まれている場合は外してください。

- `--init-from` および併用する `--init-ft-only`・`--threat-ablate` (`--resume` とは併用できません)。`--init-from` を使うと FT factorizer が無効になるため、代わりに `--no-ft-factorize` を付けてください。付けないと checkpoint と次元が合わず、学習が始まりません。また、`--init-from` のファイルから bucket の spec を引き継いでいた学習では、`--bucket-mode spec --bucket-spec '<spec>'` も付けてください。`--resume` は spec を読み取らないため、付けないと起動時にエラーで停止します。
- `--transfer-radam-momentum` (RAdam から SGD へ移行した run の場合。`--optimizer sgd` は残します)。
- `--lineage-kind` (残すとその値がそのまま記録されます。外せば trainer が checkpoint と設定から判定します)。
- `--start-superbatch` (残すと読み位置を復元せず、教師データを先頭から読み込みます)。
- `--resume-input restart` (残すと教師データを先頭から読み込みます)。
- 以前の `--resume` (今回選んだ `.ckpt` に置き換えます)。

再開すると、次の状態が復元されます。

- 重みと optimizer の状態 (更新回数を含む)。学習率スケジュールは再開した superbatch から続き、`--lr-total-steps` を使う one-cycle では更新回数から続きます。
- 教師データの読み位置。epoch、読み込み位置、shuffle の窓の中で使い終えた位置を `.loader.json` から復元します。`--threads` の値にかかわらず、中断しなかった場合と同じ順序の局面で学習が続きます ([読み位置を含む一時停止・再開](#読み位置を含む一時停止再開) を参照)。

再開した run は、新しい experiment JSON (`--output` 配下の `experiments/`、`id` も別) に記録されます。止まった run の JSON はその時点で更新が止まるため、status は `running` のまま残ります。再開した run の JSON は、最初の run と次の点が異なります (`command_args`、`date`、`history` なども run ごとに変わります)。`params` を比較するスクリプトを使う場合は、これらの違いに加えて、外した option に対応する `params` (`init_from`、`init_ft_only` など) がなくなることも考慮してください。

- `--experiment-name` を指定しない場合、`name` が `<net-id> (resume @sb<checkpoint の番号 + 1>)` になります。
- `params.start_superbatch` が checkpoint の番号 + 1 になります。
- `params.init_preset` がなくなります。これは `--init-ft` などで初期値を変えた層や、`--ft-weight-qat` に伴う FT bias の既定値を示す項目ですが、再開時は checkpoint から重みを読み込むため出力されません。
- `lineage` が追加されます。再開に使った checkpoint の名前と superbatch、それを保存した run の `id` (`parent_id`) が記録されるため、元の run の JSON をたどれます。run の `id` を記録していない古い checkpoint では、`parent_id` は省略されます。

### 止まったときに失う量を減らす

LayerStack の trainer は、superbatch の終わりに状態をホストメモリへコピーし、次の superbatch の学習を進めながら別スレッドでファイルへ書き出します。`checkpoint saved` の行はファイルへの書き出しが終わった後に表示され、`experiment.json` には書き出しが終わった superbatch の終了時点でファイル名が記録されます。次の保存や学習終了の前には、進行中の書き出しが終わるのを待ちます。書き出しに失敗した場合は、superbatch の終わりか次の保存の前に学習が止まります。書き出しの途中で強制終了された場合、その checkpoint は失われますが、それ以前の checkpoint が壊れることはありません。書き出しの間は、最大で `.ckpt` の約 1.25 倍の空きメモリが必要です。

`--latest-checkpoint-rate` を使うと、`--output` 配下の `latest-checkpoints/` にも、`<net-id>-<sb>.ckpt` と対応する `.loader.json` の組が保存されます。新しい組を書き終えるたびに、そろっている組のうち番号の大きい 2 組を残し、それより古い組は自動で削除されます。次の組を書いている間は 3 組分の容量が必要です。残った 2 組は学習が終わっても消えないため、不要であれば削除してかまいません。一方、通常の保存では量子化した `.bin` も書き出され、既定ではすべて残ります。`--keep-checkpoints` はこの通常の保存にだけ効きます。

`--latest-checkpoint-rate N` を使う場合、強制終了で失われるのは、最大で N superbatch 分に、最後の checkpoint を書き込んでいる間に進んだ学習分を加えた量になります。たとえば N が 1 のとき、superbatch 10 の checkpoint を書き終える前に superbatch 11 の途中で止まると、superbatch 9 まで戻ります。Unix では、`latest-checkpoints/` に保存するたびにディレクトリも同期されます。一方、通常の保存ではこの option の有無にかかわらず、`.loader.json` を書いた後のディレクトリ同期を行いません。そのため、通常の保存の直後に電源が落ちると、`latest-checkpoints/` にある 1 つ前の組まで戻ることになり、最大でおよそ 2N superbatch 分が失われることがあります。書き込みが終わっていなかった場合は、その間に進んだ学習分も失われます。ディレクトリの同期が I/O エラーで失敗した場合は、警告を出したうえで古い組を残します。Windows では、OS がファイルの置き換えをディスクへ書き終えていた最新の組まで戻ります。

- **電源断や強制終了に備える場合**は、`--save-rate 20 --latest-checkpoint-rate 1` を使います。保存によって増える時間の割合は、1 回の保存にかかる時間を 1 superbatch の時間で割って見積もれます。たとえば、約 3.6 GB の raw checkpoint の保存に 3 秒、1 superbatch に約 4 分かかるなら、増加分は約 1% です。
- **途中で止まる心配が少ない場合**は、既定の `--save-rate 20` を使い、`--latest-checkpoint-rate` は付けません。通常の保存は学習途中の net の評価や停止時の再開に使うため、間隔を空けすぎないようにしてください。

出力先は run ごとに分け、過去の superbatch から分岐するときも新しい出力先を使ってください。出力先に 1 つの学習履歴だけが入っている状態なら、通常のディレクトリと `latest-checkpoints/` の両方を確認し、`.loader.json` のそろった最も番号の大きい `.ckpt` を選んで `--resume` に渡します。

`--latest-checkpoint-rate` を付けた場合、同じ net ID で開始する superbatch 以降の番号の `.ckpt`、`.loader.json`、`.bin` が `latest-checkpoints/` に残っていると、学習は始まりません。表示されたファイルを移動または削除してから起動してください。たとえば、`.ckpt` を書いた後、`.loader.json` を書く前に止まった場合は、その `.ckpt` を移動または削除してから、1 つ前の組を使って再開します。

`--latest-checkpoint-rate` を付ける場合、net ID には親ディレクトリ (`..`) を含まない相対パスを使ってください。また、この option の有無にかかわらず、保存先が `--output` 直下の `latest-checkpoints/` に入る net ID は使えません。このディレクトリ名の判定では、ASCII の大文字と小文字は区別されません。

### superbatch 境界で停止する

実行中の学習の終了点を superbatch の境界で変更するには、出力先に `control.json` を作成します。

```json
{"target_superbatches": 1000}
```

trainer は各 superbatch の開始時にこのファイルを読み込みます。これから始めようとする superbatch より小さい値を書いても、その superbatch までは学習を実行します。元の `--superbatches` を超えて延長できるのは、学習率と WDL のどちらのスケジュールにも終点がない場合だけです (たとえば、`--lr-gamma` と `--lr-step` を使う step スケジュールと、一定の WDL の組み合わせ)。どちらかに終点がある場合は元の `--superbatches` が上限となり、run ごとに 1 回だけ警告が出ます。`--lr-final-superbatch` や `--wdl-schedule-superbatch` で終点を明示しており、曲線が学習の終了点に左右されない場合も同様です。最後の superbatch では、`--save-rate` にかかわらず `.bin`、`.ckpt`、`.loader.json` を必ず保存し、`experiment.json` の status を `completed` にします。

適用された変更は `control_history.jsonl` に追記されます。制御ファイルがないのは通常の状態なので、何も表示されません。読み込みに失敗した場合や JSON が壊れている場合は警告を出し、学習を続けます。学習率と WDL のスケジュールは元の設定のままで、進捗と残り時間の表示にだけ新しい終了点が使われます。

延長した run を再開するときは、`--superbatches` に、延長後の終了点以上かつ再開する superbatch (通常は checkpoint の番号 + 1) 以上の値を指定してください。同じ出力先で再開する場合は、あらかじめ `control.json` を削除するか、新しい終了点に書き換えます。再開する superbatch より小さい値が書かれている場合は、前の run の残りとみなして警告を出して無視し、`control_history.jsonl` にも記録しません。

既定では `--output` 配下の `control.json` を読み込みます。`--control-file /path/to/control.json` を指定すると、既定のファイルの代わりにそのパスだけを読み込みます。読み込むパスは起動時に 1 回表示されます。trainer がこのファイルを書き換えることはありません。書きかけの JSON を読み込まれないよう、更新時は一時ファイルへ書き出してから rename してください。`experiment.json` には、`params.superbatches` に起動時の値がそのまま残り、`results.target_superbatches` に適用された終了点が記録されます。

同じファイルに `"pause": true` を書き加えると、学習を一時停止できます。trainer は起動後に書き換えられた (更新時刻または内容が変わった) ファイルから `pause=true` を読み取ると、その superbatch の終わりで停止します。このとき、`--save-rate` にかかわらず、重みと optimizer の状態を `.ckpt` に、教師データの読み位置を `.loader.json` に、推論用の重みを `.bin` にそれぞれ保存し、終了コード **75** で終了します。`pause` は superbatch の終わりごとに読み込まれ、適用されたことが `control_history.jsonl` に追記されます。

```json
{"target_superbatches": 1000, "pause": true}
```

起動時点で `pause=true` になっていた場合は、警告を出して無視します。true のまま置いておいても学習は止まりません。もう一度止めたいときは、`pause=true` のファイルを書き直してください (途中で false にする必要はありません)。最後の superbatch で一時停止を指示した場合は、無視した旨を表示し、通常どおり完了して終了コード 0 で終了します。一時停止した run の `experiment.json` には中断したことが記録され、適用した一時停止は `control_history` に、終わった superbatch と一時停止かどうかは `stopped` にそれぞれ入ります。SIGINT や SIGTERM を受けても保存して止まる動作にはならないため、保存して止めたい場合は制御ファイルを使ってください。

### 読み位置を含む一時停止・再開

`.ckpt` は、同じ名前の `.loader.json` とセットで保管してください。`.loader.json` には、教師データごとの epoch と読み込み位置 (複数の `--data` は 1 つの教師データとして扱います)、教師データを混ぜた後の通し番号、shuffle の窓の中の位置が記録されています。先読みしただけで学習に使っていない局面は、再開時に読み直されます。

再開するときは、次の項目が保存時と一致している必要があります。不一致がある場合は、起動時に異なる項目を表示して止まります。

- 各教師データのファイル名とサイズ (配置先のディレクトリは変わってもかまいません)
- 間引きの確率と seed、混ぜる割合と seed、学習に使う範囲、評価値の処理、shuffle の設定
- 窓を使う場合は、窓に入る局面数
- bucket ごとに間引く場合は、bucket の mode と数、進行度係数ファイルのサイズと SHA-256

batch size と superbatch あたりの batch 数は変えてもかまいません。ただし、窓を使う場合は batch size を変えると窓に入る局面数が変わり、この照合で止まることがあります。ファイルサイズが変わらないまま中身だけが変更されても検出できないため、教師データのファイル自体は変更しないでください。

教師データや設定を変えて再開するには `--resume-input restart` を付けます。重みと optimizer の状態は復元され、教師データは先頭から読み込みます。`.loader.json` のない古い checkpoint から再開した場合や、`--start-superbatch` を指定した場合も、警告を出して教師データを先頭から読み込みます。`.loader.json` の形式の version が未知の場合はエラーになります。

一時停止した学習を続けるには、`.loader.json` を残したまま、同じ引数に `--resume <最後の .ckpt>` を付け加えて起動します。起動時の `pause` は無視されるため、true のままでも再開できます。

### 出力ファイルの置き換え方

量子化した `.bin`、raw `.ckpt`、experiment JSON、およびリスコアの完了を示すファイルは、出力先と同じディレクトリ内の一時ファイルへ書き出し、ディスクに同期してから rename で出力先を置き換えます。rename より前に失敗した場合は、前のファイルが完全な状態で残り、一時ファイルは削除されます。ただし、リスコアの sidecar だけは同じファイルに追記し、進行状況のファイルを使って再開します。

Unix では、rename の後に親ディレクトリも同期します。この同期に失敗しても新しいファイル自体は完全な状態で置かれているため、`[artifact] warning:` の行を表示して学習を続けます。ただし、ファイルシステムが書き出しを終えるまでの間にクラッシュや電源断が起きると、rename が失われる可能性があります。ディレクトリの同期に対応していないファイルシステムでは、警告を出さずにこの処理を省略します。Windows ではディレクトリの同期は行いません。

rename で置き換えるため、次の点に注意してください。

- 出力先のファイルが既にあって書き込み可能な場合でも、親ディレクトリへの書き込み権限が必要です。
- 既存のファイルを置き換えるときは、古いファイルと新しいファイルの両方が入る空き容量が必要です。
- 出力先が symlink の場合は通常のファイルに置き換わります。他の hardlink には古い内容が残ります。
- 既存の通常ファイルが持つ Unix の permission は引き継がれますが、所有者と ACL は書き込んだプロセスのものになります。新しいファイルは、その時点の umask に従います。
- 書き込み用に開けない `.bin` (たとえば `chmod a-w` したもの) は置き換えられず、保存は permission エラーで失敗します。一方、`.ckpt`、experiment JSON、完了を示すファイルは、ファイル自体に書き込み権限がなくても置き換えられます。これらを保護したい場合は、ディレクトリの権限で守ってください。

強制終了、保存中の Ctrl-C、OOM による終了、電源断では、一時ファイルが残ることがあります。一時ファイルは `.<出力ファイル名>.<乱数>.tatara-tmp` (たとえば `.rshogi-100.ckpt.Ab3xYz.tatara-tmp`) という名前の隠しファイルで、元のファイルと同程度のサイズになることもあります。checkpoint として読み込まれることはありませんが、他の trainer が使っている可能性があるため、自動では削除されません。同じディレクトリに書き込んでいる trainer がないことを確認してから削除してください。

Windows では、標準ライブラリの rename で置き換えます。なお、この動作は自動テストでは確認していません。他のプログラムが出力先を開いていて置き換えられないときは、そのプログラムを閉じてやり直してください。

## 出力ファイルの見方

学習を実行すると、`--output` (例では `$run_dir`) に次のファイルが生成されます。

| ファイル | 形式 | 用途 |
|---|---|---|
| `<net-id>-<sb>.bin` | 量子化した NNUE | **推論エンジンで使うファイル** (形式は `crates/nnue-format` を参照) |
| `<net-id>-<sb>.ckpt` | raw f32 の重みと optimizer の状態 | `--resume` での再開に使います。推論には使いません (`--keep-checkpoints` で古いファイルを削除できます)。 |
| `<net-id>-<sb>.loader.json` | 教師データの識別情報と読み込み位置 | `.ckpt` と一緒に保管します (`--keep-checkpoints` 指定時は `.ckpt` と同時に削除されます)。 |
| `experiments/<id>.json` | JSON | 学習の設定、superbatch ごとの結果、再開元の記録 |

`<net-id>-<最後の superbatch>.bin` が最終的な net になります。この `.bin` は [rshogi](https://github.com/SH11235/rshogi) エンジンで読み込みます。YaneuraOu など、ほかの将棋エンジンではそのままでは読み込めません (詳しくは [学習した net の使い方](../README.ja.md#学習済み-net-の使い方) を参照してください)。棋力は、エンジンに組み込んで対局させて測ります。

## 動作確認

教師データを用意する前に GPU の動作だけを確認したい場合は、`--data` を付けずにサブコマンドだけを指定します。forward と backward を 1 step だけ実行する smoke test が動きます。

```bash
target/release/nnue-train simple
# → 最後に "[smoke/simple] PASSED" の行が出れば、GPU での計算は正常

target/release/nnue-train layerstack --layerstack-head split-skip
# → "[smoke] PASSED"
```

ただし、`--layerstack-head dense-concat` には smoke test が用意されていないため、`--data` の指定が必要です。

また、小規模な学習 (1 superbatch × 3 batch) を実行して、全体の流れを数秒で確認することもできます。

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
| `kernel artifact nnue_train.{cubin,ptx,ll} not found` | `oxide` を選んでビルドした場合にのみ発生します。あらかじめ `bash scripts/build-kernels.sh` を実行して kernel を生成しておく必要があります。詳しくは [docs/setup.ja.md](setup.ja.md) を参照してください。 |
| ビルド時に `libcublas.so` をリンクできない | `CUDA_TOOLKIT_PATH`、`CUDA_HOME`、`CUDA_PATH` や、`/usr/local/cuda` などの標準的な場所に CUDA Toolkit が見つからないことが原因です。`CUDA_TOOLKIT_PATH=/path/to/cuda-12.x` を指定してビルドし直してください。 |
| 実行時に `libcublas.so` が見つからない | 動的リンカーの検索パスに CUDA Toolkit のライブラリが含まれていません。CUDA Toolkit の `lib64` ディレクトリを `LD_LIBRARY_PATH` に追加するか、`ldconfig` に登録してください。 |
| `CUDA_ERROR_INVALID_PTX` (driver error 218) | バイナリに含まれる PTX が使用中の GPU に対応していません。既定のビルドでは `nvidia-smi` で GPU を検出しますが、GPU の変更は Cargo に検知されません。GPU を交換した場合は、`cargo clean -p cuda-native-runtime --release` を実行してからビルドし直してください。また、`oxide` のビルドで Ampere より前の GPU (sm_75) を使う場合は、`CUDA_OXIDE_TARGET=sm_75` を export してからビルドし直して実行してください。 |
| pos/s が極端に低い (RTX 3080 Ti で 500K 未満) | `[train] superbatch` 行の末尾を見ると、学習スレッドがどの処理で待たされているかを確認できます。`loader_wait` が大きければ dataloader の供給が追いついておらず、`gpu_wait` が大きければ GPU の処理が上限に達しています。`late_steps` は、GPU が空いた後に step を送った回数です。dataloader が追いついていない場合は `--threads` を増やしてください (まずは CPU の物理コア数から試してください。詳しくは [主な option](#主な-option) を参照してください)。また、`NNUE_TRAIN_STEP_PROFILE=1` を指定すると、h2d / fwd / bwd / optimizer にかかった時間 (ms) が標準エラー出力に表示されます。 |
| `--batch-size must be a multiple of 16` というエラー | GPU の行列積 kernel は、batch size が 16 の倍数であることを前提としています。16 の倍数を指定してください (既定値の 16384 はこの条件を満たしています)。 |

## 関連ドキュメント

- [docs/setup.ja.md](setup.ja.md) — toolchain の準備 (CUDA / NVCC、任意で cuda-oxide)
- [局面の進行度で分ける bucket: `progress.bin` の用意](progress-bin.ja.md) — LayerStack の bucket に使う係数の学習と確認
- [held-out validation](held-out-validation.ja.md) — `test_loss` / `test_acc` の使い方と見方
- [学習スケジュール](training-schedule.ja.md) — 学習率と WDL lambda のスケジュール
- [WRM loss のチューニング](wrm-loss-tuning.ja.md) — WRM の変換式と調整用の option (勝率への変換と loss の一般化)
- [学習の高速化](training-speed.ja.md) — 学習を速くする option と、その効果の確認方法
