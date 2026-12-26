[English](training-quickstart.md) | **日本語**

# 学習 Quickstart

`nnue-train` で将棋 NNUE を 1 から学習するための最短手順。GPU は Ampere+
(sm_80+) 公式。既定ビルドは搭載 GPU の compute capability (Turing 含む) を
`nvidia-smi` で自動検出する。toolchain と CUDA / NVCC の準備は
[docs/setup.ja.md](setup.ja.md) を参照。

学習する NNUE はアーキテクチャ(`simple` / `layerstack`)と入力 feature set を
選んで決める(選択肢は [README](../README.ja.md) の「学習できる NNUE」を参照)。
本ページは 2 つの構成を例に手順を示す:

- **例 1: HalfKP NNUE**(`simple` アーキ)— 最小構成。bucket を使わず前準備が少ない
- **例 2: LayerStack NNUE** — 局面進行度の bucket(既定 8)を使う構成

## 必要な入力

| ファイル | 形式 | 用途 | サイズ目安 |
|---|---|---|---:|
| 教師データ | PSV: `PackedSfenValue` × N (40 bytes 固定 / 局面)、圧縮した PSV (拡張子 `.zst`、[圧縮した PSV 教師](compressed-teacher.ja.md))、または HCPE: `HuffmanCodedPosAndEval` × N (38 bytes 固定 / 局面、拡張子 `.hcpe`) | `--data` で渡す | 数百 GB |
| progress 係数 | `progress.bin` (f64 LE、玉 81 マス × KP-abs 駒入力 1548 = `1_003_104` bytes 固定) | LayerStack の `progresskpabs` / `progresskpabsq16` mode で `--progress-coeff` に渡す。`kingrank9` と simple では不要 | 1.0 MB |
| (任意) pretrained NNUE | 量子化 `.bin` (`save_quantised` 形式) | `--init-from` で weight 注入 (optimizer は reset) | — |

`--data` を繰り返すと、同じ形式の複数ファイルを指定順に 1 つの教師として読む。形式は拡張子で決まり、`.hcpe` (大文字小文字不問) は HCPE、
`.zst` は `psv-zstd compress` で作った圧縮 PSV、それ以外は PSV として読む。圧縮と非圧縮の PSV は混ぜてよい。symlink はリンク名と実体の名前が同じ形式を示す必要がある。
可変長の hcpe3 は直接読めないので、[rshogi のツール群](https://github.com/SH11235/rshogi/tree/main/crates/tools) の
`hcpe3_to_psv` で PSV に変換してから使う。形式の混在した教師で学習するときは、
PSV に変換 (HCPE は `hcpe_to_psv`) しておく。教師は事前にシャッフルしておく。

## チェックポイントの保存先

共有データのディレクトリ構成を使う場合は、`SHOGI_DATA` にチェックアウト外の
絶対パスを設定する。学習ごとに `$SHOGI_DATA/runs/tatara/` 配下の別ディレクトリを使い、
チェックポイント、量子化モデル、学習記録をまとめて保存する。

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
```

以下の例では `--output` に `$run_dir` を渡す。`--output` には書き込み可能な任意のパスを
指定できる。省略時は、現在の作業ディレクトリからの相対パス `checkpoints/` を使う。

## 例 1: HalfKP NNUE を学習 (simple アーキ)

`simple` アーキは bucket を持たないので `progress.bin` が要らない。最小構成:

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

`simple` トレーナは `--win-rate-model` が必須。int8 の出力層は plain sigmoid loss
が収束する centipawn スケールの出力を表現できないため、plain sigmoid 経路は起動時に
reject される。上記の `--wrm-*` 値は WRM を plain sigmoid へ恒等退化させる設定で、
この設定では `--scale`、各 `--wrm-*-scaling`、`--wrm-nnue2score` に同じ値を使う。
`simple --fv-scale` を省略した場合は weight 読み込みの有無にかかわらず
`--scale = --wrm-nnue2score` が必須。書き出す `fv_scale` は v9 以降の
`--resume` checkpoint に保存された値、`--init-from` の入力 net の値、
`round(127 × QB / --scale)` の導出値の順に解決する。
`simple --fv-scale <N>` を明示すると常に `N` を書き出し、この等値要件を免除する。

導出値は学習ラベル基準の公称値であり、対局での最適値とは限らない。対局で最適値を
測って `--fv-scale` で焼き込むか、エンジン側 option で指定する。

`simple` は既定で `--arch 256x2-32-32` / `--activation crelu`。`--superbatches`
の決め方と、追加で指定できる option は下記「主な option」を参照。

## 例 2: LayerStack NNUE を学習

`layerstack` の既定の bucket mode `progresskpabs` は
局面進行度を 1–64 bucket に分けるため、`progress-kpabs-train` で `progress.bin` を
学習し、`progress-bucket-survey` で分布を確認する。手順は
[局面進行度 bucket: `progress.bin` の用意](progress-bin.ja.md) を参照。
`progresskpabsq16` は同じ `progress.bin` と bucket 数を使い、係数を整数
(`round(w * 65536)`) で合計して整数の閾値と比べる。rshogi の
`LS_BUCKET_MODE=progresskpabsq16` が使う routing で、`progresskpabs` と bucket が
変わるのは、bucket の境界のごく近くで係数の丸めが向きを決める局面だけ。学習・リスコア・推論は同じ mode に揃える。
`kingrank9` は YaneuraOu KingRank9 と同じく、双方の玉段を手番側視点へ正規化して
3x3 の固定 9 bucket に分ける。この mode では `progress.bin` は使わない。

### 学習

LayerStack の新規学習では `--layerstack-head split-skip` または
`--layerstack-head dense-concat` を指定する。再開と評価のみの実行では保存済みの
head を使い、明示する場合は保存済みの値と一致させる。[アーキ形式](arch-string.md)を参照。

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

KingRank9 を使う場合は末尾を次のように置き換える:

```bash
  layerstack --layerstack-head split-skip --bucket-mode kingrank9
```

`kingrank9` では `--num-buckets` を省くと 9 になる(9 以外はエラー)。

`layerstack` は既定で `--feature-set halfka-hm-merged` / 8 bucket。FT 出力次元は `--ft-out`(128 の倍数、既定 1536)で変えられる。

`--bucket-mode spec --bucket-spec '<軸>+<軸>'` は局面の属性で出力の bucket を分ける。
たとえば KingRank9 (やねうら王でいう k3k3) と同じ、両玉の段を 3 段ずつに分ける 9 bucket は
`--bucket-spec 'ownking:4/7+oppking:4/7'` と書ける (bucket の番号の並びは `--bucket-mode kingrank9` と異なる)。
1〜3 軸を `+` で結び、左端の軸を最上位桁とする。
たとえば `handmajor4+ownking:4/7+oppking:4/7` は 36 bucket に分ける。
`ownking` / `oppking` は各玉の自陣最下段を 1 とした段で、cut 以下ではなく
**cut 以上**の値を次の帯に入れる。`ownking:2/3` は 1、2、3〜9 の 3 帯。
`handmajor3` は双方に手駒の飛角が無い／双方にある=0、手番側だけ=1、相手だけ=2。
`handmajor4` は双方にある場合を 3 に分ける。bucket 数は軸の帯数の積 (最大 64) で、
`--num-buckets` を指定する場合は一致が必要。`--progress-coeff` は併用できない。

LayerStack の `--ft-qa 255` は、駒の FT 重み、FT bias、Threat の重みを細かい刻みで
量子化する。既定の倍率は 127。255 で書き出した `.bin` には `qa=255` が入り、対応する
エンジンが必要になる。PSQT と出力層の量子化倍率は共通。raw checkpoint の再開時は
保存時と同じ FT 倍率を指定する。`--eval-only --init-from <net.bin>` はファイルから倍率を読む。
`--init-from` から学習する場合、新しい学習の倍率は `--ft-qa` で指定する。

`--ft-weight-qat` を指定すると、forward には `.bin` に書き出す FT の整数値を
FT の倍率で割った値を使う。factorizer の畳み込み後にその倍率を掛け、中間値は偶数側に
丸める。駒の FT 重みと FT bias は i16 の範囲 `[-32768, 32767]`、Threat の FT 重みは
対称な i8 の範囲 `[-127, 127]` に収める。`--ft-fp16` の場合は、この値を FP16 で保持する。
勾配で更新する FP32 master は raw checkpoint に保存する。オプションの重みクランプは
指定された間隔で別途適用する。LayerStack と、活性化が CReLU または Pairwise の Simple に対応する。

LayerStack で `halfka-hm-merged` を fan-in で初期化する場合 (`uniform:fanin`)、
倍率 255 では丸めた後も非ゼロの値が残り、最初の superbatch から `--ft-weight-qat` を使える。
Threat 特徴を足すと、`uniform:fanin` の fan_in は駒と Threat の行数の合計になる。
合計が (2 × 255)² = 260,100 行を超えると、半値幅は倍率 255 の半刻み (0.5/255) より小さくなる。
`--init-ft uniform:fanin-per-feature` は駒の行を `sqrt(1 / 駒の行数)`、Threat の行を
`sqrt(1 / Threat の行数)` で初期化する。Threat が無い特徴量では `uniform:fanin` と同じになる。
倍率 127 で FT の入力行が 254² = 64,516 を
超える特徴量 (例: `halfka-hm-merged`) では半値幅 `sqrt(1 / fan_in)` が半刻み (0.5/127)
より小さく、FT の重みがすべて 0 に丸まる。丸めた bias もすべて 0 以下なら、clamp 後の出力がすべて 0 になり勾配が流れない。
これを避けるため、最初の superbatch から丸める LayerStack の新規の学習では、特徴量や倍率によらず
FT bias の既定の初期値を定数 0.1 にする。それ以外の LayerStack の学習の既定は `zero`。
`--init-ft-bias` を指定すると (例: `zero`、`const:0.05`)、常にその値を使う。
その結果、丸めた重みがすべて 0 で正の bias も無い場合は、学習を始める前にエラーで止まる。
bias が負で始まったユニットは、入力の重みの和が bias の絶対値を超えない限り出力も勾配も 0 のままになる。
`uniform:abs:0.1` のように 0 を中心に広く散らす指定では、多くのユニットが学習の最後まで発火しないことがある。
既定の 0.1 を使ったことは、起動時の log と experiment JSON の `params.init_preset` で確認できる。
丸めを後から有効にする場合は `--ft-weight-qat-start-sb N` で丸めの開始を遅らせる。`N` より前の superbatch は丸めない
重みで学習し、superbatch `N` の最初の step の前 (`N` 以降から再開したときも同じ) に丸めを
有効にする。`--eval-only` とは併用できない。

native CUDA backend の `--ft-weight-clamp-i8` を指定すると、畳み込み後の駒 FT 重みを
各 superbatch の終了時に ±127 を FT の倍率で割った範囲に収める。
`--ft-weight-clamp-i8-interval <steps>` で optimizer の N 更新ごとに変更できる
(0 は superbatch ごと)。raw checkpoint には学習中の重みをそのまま保存する。
`.bin` に書き出すときは、畳み込み後の駒 FT 重みのコピーをクランプし、指定した FT の倍率で i16 値として保存する。
FT factorizer や `--ft-fp16` と併用できる。

native CUDA backend の `--threat-weight-clamp-i8` は、全幅と圧縮幅の Threat FT
重みを畳み込み後に同じ範囲に収める。`--threat-profile` が必要で、
単独でも `--ft-weight-clamp-i8` と併用しても使える。間隔の指定には Threat のみを
有効にした場合も `--ft-weight-clamp-i8-interval` を使う。学習中は実の行の重みを
調整し、因子分解の仮想行は保持する。`.bin` の書き出しでは畳み込み後のコピーを
クランプし、raw i8 の範囲を検査する。raw checkpoint には学習中の重みをそのまま保存する。

`--init-from <net.bin> --init-ft-only --freeze-ft` で FT (Threat・PSQT を含む) を
読み込んで固定し、出力層を `--init-l1` / `--init-l1-shared` / `--init-l2` / `--init-l3`
で初期化して学習できる。入力特徴と FT 幅は元の net に合わせる。
PSQT は bucket 列を持つため、PSQT 付き net の FT だけを読む場合は bucket 数と spec を変えられない。
対照には同じ初期化・固定オプションで進行度 mode と係数を指定する。
保存した `.bin` の `ls_bucket=` token は `--eval-only --init-from <net.bin>` で自動的に読まれる。
spec routing は対応する reader が必要。


## GPU ごとの速度の設定

普段は何も指定しなくてかまいません。LayerStack の学習では、FT の勾配和を共有するかを自動で決め、L1 の共有勾配は既定で各 bucket の勾配から求めます。GPU ごとの目安、手動での指定方法、手元の GPU での比較手順は [FT の勾配和の共有](partial-threat-width.md#sharing-ft-gradient-sums) を参照してください。

`layerstack` の `--gpu-fast-paths` は、GPU の速い計算経路のうち、その構成で使えるものをまとめて有効にします。計算式と更新回数は変えませんが、丸めは変わることがあり、棋力への影響は確かめていません。数値の精度を下げる `--all-optim` とは別の option で、併用できます。対象の option と条件は [Faster training with the same objective](partial-threat-width.md#faster-training-with-the-same-objective) を参照してください。

## 主な option

`nnue-train` の CLI 既定値は動作確認 (smoke) 向けに小さい。本番学習で主に
変更するのは:

| option | CLI 既定 | 説明 |
|---|---:|---|
| `--superbatches` | 10 | 学習する superbatch 数。既定 10 は smoke 用、本番はもっと大きくする (下記「学習量の目安」) |
| `--batch-size` | 16384 | 勾配更新 1 回あたりの局面数。GPU throughput と学習特性 (勾配のばらつき・更新回数) の両方に効く学習ハイパーパラメータ |
| `--feature-set` | halfka-hm-merged | 入力 feature set。`halfkp` / `halfka-split` / `halfka-merged` / `halfka-hm-split` / `halfka-hm-merged` から選ぶ ([README](../README.ja.md) 参照) |
| `--latest-checkpoint-rate` | なし | 通常保存の間に N superbatch ごとに raw checkpoint と loader state を `<--output>/latest-checkpoints/` に保存し、新しい 2 組を保持する。`1 <= N < --save-rate` を指定する |
| `--keep-checkpoints` | 全保持 | 通常保存の raw `.ckpt` (weight + optimizer state) を直近 N 個に保つ。既定の全保持が学習失敗の追跡には無難。ただし `--save-rate 20` で 400 sb 学習すると `.ckpt` 20 本 × 約 1.8 GB (既定 LayerStack アーキ) ≈ 36 GB になるため、ストレージが逼迫する場合は制限する。量子化 `.bin` は常に全保持 |
| `--win-rate-model` | OFF (layerstack) / 必須 (simple) | WRM (win-rate-model) loss。`net_output ≈ cp / --wrm-nnue2score` で収束する。`layerstack` では任意 (未指定なら plain sigmoid-MSE)。`simple` トレーナは必須で、`simple --fv-scale` 省略時は weight 読み込みの有無にかかわらず `--scale = --wrm-nnue2score` も必須。上の例は両方を 290 とし、`FV_SCALE=28` になる。loss の調整パラメータは [WRM loss のチューニング](wrm-loss-tuning.ja.md) を参照 |
| `--fv-scale` (`simple`) | なし | export するアーキ文字列に書く正の整数の評価値スケール。明示値が常に最優先。省略時は v9 以降の `--resume` checkpoint、`--init-from` の入力 net、`round(127 × QB / --scale)` の導出値の順に解決し、weight 読み込みの有無にかかわらず `--scale = --wrm-nnue2score` が必須。v9 以降は再指定不要。v8 以前では override を再指定しないと導出値へ戻る |
| `--optimizer` | ranger | `ranger`、`radam`、`adamw`、`sgd`（古典的な momentum）から選ぶ。raw `.ckpt` からの通常再開は元と同じ optimizer を指定する。 |
| `--lookahead-init` | zero | LayerStack の Ranger で新規初期化した層の slow 重みを `zero` は 0 に、`fast` は初回更新前の FP32 master 重みに設定する。どちらも `--init-from` で読み込んだ層は読み込み値、`--resume` では保存済みの slow 重みを使う。 |
| `--beta1` | optimizer ごと | 一次モーメントの減衰率 beta1 を、どの optimizer でもこの値にする。`[0, 1)` の範囲で指定する。省略時は `ranger` が 0.99、`radam`・`adamw`・`sgd` が 0.9（`sgd` では momentum）。使った値は experiment.json の `beta1` に記録される。再開では元と同じ値を指定し、`--lineage-kind` を指定せず続きか派生かを自動で判定するとき、違う値にした run は派生として記録される。 |
| `--init-seed <u64>` | 組み込みのシード | `layerstack` と `simple` の乱数による重み初期化のシード。乱数を使う `--init-*` の指定にも適用する。`--init-from` との併用には `--init-ft-only` が必要で、新しく初期化する出力層に適用する。`--resume` ではチェックポイントの重みを読み込み、レシピの照合には元のシードを再指定する。 |
| `--transfer-radam-momentum` | off | `--optimizer sgd --resume <RAdam の .ckpt> --lr <SGD の初期学習率>` と併用する。量子化前の重みと勾配の一次モーメントを引き継ぎ、SGD の更新回数・学習率スケジュール・教師の読み位置を最初から始める。元の run が `--optimizer radam` だったことを確認し、新しい出力先または net ID を指定する。 |
| `--score-drop-abs` | なし | `|score| >=` この値の局面を loss から除外する (詰み近傍の極端な評価値を弾く) |
| `--skip-in-check` | off | 手番側の玉に王手がかかっている局面を、主教師・mix プール・tree-sample を含む全学習教師 (PSV・HCPE) から除く。検証用データには適用しない。 |
| `--in-check-mask <PATH>` / `--mix-in-check-mask <PATH\|none>` | なし | `--skip-in-check` の判定を事前に計算した結果を渡し、判定のための復号を省く。「学習局面の間引き」を参照。 |
| `--skip-mask <PATH>` | off | LSB-first の bitmap で指定した行を主教師の学習対象から除く。 |
| `--score-clamp-abs` | なし | drop を生き残った局面の score を `[-N, N]` に飽和させる (教師の clip 上限違いを単一上限へ正規化する) |
| `--mix-data PATH` / `--mix-rate R` | なし | 対応する順序で繰り返し、別の教師を指定比率で混ぜる。各 R は有限の正数で、合計は 1 未満。残りは `--data` を指定順につないだ主の教師から取る。全教師の形式は同一であること |
| `--mix-seed` | 0 | 教師の選択に使う状態を持たない乱数の seed。shuffle の seed とは独立 |
| `--threads` | 16 | **必ず設定する。** GPU 処理が高速なため CPU データローダーが律速になりやすく、大き目の値を推奨。CPU 物理コア数を目安にし、小さい値 (例: 1) だと pos/s が大幅に低下する。`NNUE_TRAIN_STEP_PROFILE=1` で h2d / fwd / bwd / optimizer の内訳を確認しながら調整する |
| `--teacher-shuffle-buffer-mib` | 0 | 教師データの先読み・shuffle窓サイズ (MiB、1窓あたり)。既定の`0`は窓を使わない直接逐次読み (教師はディスク上でshuffle済みである前提)。正の値で二重バッファ先読み + epochごとの窓内shuffleを有効化。`auto`は総RAMまたはcgroup上限 (nested cgroup v2の上限を含む) の小さい方の1/16を、上限4096 MiB/窓で使う。2窓を使うため識別情報込みの窓の追加メモリは概ね実効値の2倍 |
| `--no-teacher-shuffle` | OFF | 二重バッファの逐次先読みを維持したまま窓内shuffleだけを無効化する。I/O先読みとshuffleの影響を分けて比較する用途。`--teacher-shuffle-buffer-mib > 0` のときだけ効果がある |
| `--teacher-shuffle-seed` | 0 | dataset epoch・窓番号と組み合わせる窓内shuffleのbase seed (`--teacher-shuffle-buffer-mib > 0` のときだけ効果がある)。同じ値なら窓の permutation が再現し、複数 worker でも学習には入力順で batch を渡す |
| `--test-tail-positions` | なし | `--data` の末尾 N 局面を同一ファイル内の held-out 検証集合として確保する (下記「held-out validation」参照)。held-out validation を有効化したいときの推奨経路 |
| `--test-positions` | なし (全部) | `--test-tail-positions` または `--test-data` 指定時に毎 superbatch 評価する局面数の上限。省略すると held-out source の使用可能な局面をすべて評価する。評価する局面数は学習 batch の大きさに依存せず 16 の倍数に切り下げる |
| `--bucket-mode` (`layerstack`) | progresskpabs | `progresskpabs` は KP-absolute 進行度で routing する。`progresskpabsq16` は同じ進行度を Q16 整数演算で routing する。`kingrank9` は YaneuraOu KingRank9 と同じ固定 9 bucket で、`--progress-coeff` との併用はエラー |
| `--num-buckets` (`layerstack`) | 8(`kingrank9` は 9) | `progresskpabs` / `progresskpabsq16` では `[1, 64]` の整数で、各局面を `min(N-1, floor(progress * N))` へ routing する。`kingrank9` では 9 固定。9 bucket の checkpoint / `.bin` から `--resume` / `--init-from` するときは `--num-buckets 9` を指定する |

### 学習局面の間引き

`--skip-in-check` は score による除外と keep-rate / ply の間引きの後、bucket の間引きの前に適用します。
有効時は `experiment.json` の `params.sampling.skip_in_check` に記録し、省略時は off です。
通常の入力 restore では checkpoint と値が異なる場合に拒否します。
`--resume-input restart` と明示の `--start-superbatch` は変更を許可し、
loader sidecar のない古い checkpoint は警告のみとします。除外件数は `[sampling]` log と
`results.skipped_in_check` に主教師、mix プールの順で記録します。
件数は先読み・epoch の再読み込みを含み、起動ごとにゼロから数えます。
score のフィルタや keep-rate / ply の間引きで除外した行は含みません。

教師の行の読み出しと、bucket 以外の間引きは、全教師で共有する `--threads` 本の補助 worker が 4096 行の塊ごとに並列に行います。
`--skip-in-check` や shuffle の窓の有無によらず同じ経路を使い、補助 worker は特徴抽出用の worker とは別に起動します。
教師ごとに最大 64 個の塊を先読みし、教師ごとに元の順で受け取ってから mix・shuffle するため、batch の順序と resume の位置を維持します。
王手の判定もこの worker が行います。PSV では他の間引きを通った行だけを復号します。
HCPE は壊れた行を必ず報告するため、判定の結果を渡さない教師では全行を復号します。

この復号を省くには、教師ごとに判定の結果を一度書き出し、学習に渡します。

```bash
nnue-train --data <teacher.psv> --threads 16 in-check-mask --mask-output <teacher.check.bits>
nnue-train --data <teacher.psv> --skip-in-check --in-check-mask <teacher.check.bits> ... layerstack
```

`--data` が複数のときは、両方のコマンドに同じファイルを同じ順序で渡します。
追加教師の分は、そのファイルを `--data` に指定して書き出し、`--mix-in-check-mask PATH|none` を
`--mix-data` と同じ順序でファイルごとに一つ指定します。
省けるのは判定のための復号だけです。行の読み出しと間引きに使うので、全教師に渡しても補助 worker は起動します。
batch・除外件数・再開位置は、渡しても渡さなくても同じです。再開時に追加しても外しても構いません。
結果は局面だけで決まるので、同じ行に別の評価値を付けた教師と共有できます。`teacher.psv` で書き出したものは `teacher.psv.zst` にも使えます。
起動時に大きさを確かめ、教師の全体から選んだ最大 65536 行と照合します。合わなければエラーです。
復号できない HCPE の行があると書き出しは失敗します。結果を渡した学習では、間引きで捨てる HCPE の行を復号しません。
使ったファイル名は `params.in_check_masks` に主教師、追加教師の順で記録します。

`--skip-mask <PATH>` は、bit が立った行を主教師 `--data` (PSV・HCPE) の学習対象から除きます。tree-sample も対象です。
`--data` のファイルを指定順に連結した物理行を 0 から数え、byte `j` の下位から `k` 番目の bit を行 `8*j+k` に対応させます。
ファイルサイズは全行数を 8 で割って切り上げた byte 数で、末尾 byte の未使用 bit は 0 にします。
検証用に取り置いた末尾も bitmap の行番号に含めます。適用対象は主教師の学習行だけで、mix プールと検証用データには影響しません。
`--score-override` または `--dual-label-psv` と併用できます。
score や keep-rate / ply などの間引きを通った行は、王手もかかっている場合を含め、マスクで除外した時点で `skipped_by_mask` に数えます。bucket ごとの keep rate より前で数えるので、bucket の間引きでも落ちる行を含むことがあります。
`[sampling]` log と `experiment.json` の `results.skipped_by_mask` に、`skipped_in_check` と同じ教師順で件数を記録します。
通常の入力 restore はマスクの有無、ファイル名、サイズ、ファイル全体の SHA-256 を照合します。SHA-256 は起動時に全体を読んで計算します (1 GiB あたり数秒)。
再開時にマスクを変更するには `--resume-input restart` または明示の `--start-superbatch` を使います。

間引きは明示指定時だけ学習データに適用します。`--test-data` と
`--test-tail-positions` の検証局面には適用しません。既定では元の局面列を維持します。

| オプション | 既定 | 意味 |
|------------|------|------|
| `--keep-rate R` | 1 | 採る確率。有限値で `0 < R <= 1` |
| `--min-ply N` | なし | PSV の `game_ply <= N` を捨てる。HCPE では指定不可 |
| `--ply-keep-curve POINTS` | なし | `手数:確率` をカンマで区切る。手数は非負・昇順、確率は `[0,1]`。HCPE では指定不可 |
| `--bucket-keep-rates r0,r1,...` | なし | 間引き用 bucket 順に `[0,1]` の確率を指定。既定は LayerStack のルーティング bucket |
| `--skip-seed N` | 0 | 状態を持たない採否判定の固定 seed |
| `--decided-score N` と `--decided-accept F` | 無効 | 主教師のみ。学習に使う評価値の絶対値が `N` 以上の局面を確率 `F`（`[0, 1]`）で残します。両方を指定します (`N` は `[1, 32768]`)。無効にするときは両方を省きます。 |
| `--wld-skip` | 無効 | 主教師の PSV に適用します。学習する評価値と記録された勝敗の合い具合で局面を残します。引き分け・結果不明・探索木サンプルの印が付いた行 (`--tree-sample-eval-only` の有無によらない)・混合教師は対象外です。 |

`--wld-skip` はラベル選択とクランプ後の評価値を、`--wrm-target-offset` と `--wrm-target-scaling` を使って WRM の目標値 `p` に変換します (引き分けの半分を含む期待値で、勝つ確率そのものではありません)。sigmoid loss でも同じ変換を使います。手番側が勝った局面は確率 `p`、負けた局面は確率 `1 - p` で残し、判定には独立した決定的な乱数を使います。`wld_kept` と `wld_skipped` はこのフィルターで判定した局面を数えます。`--decided-score` はクランプ前の評価値を使い、印付きの行は `--tree-sample-eval-only` のときだけ対象外にしますが、このフィルターは loss と同じクランプ後の評価値を使い、印付きの行は常に対象外にします (その行の勝敗は対局の結果ではないため)。

例: `--keep-rate 0.25 --min-ply 18 --ply-keep-curve
"0:0.025,22:0.05,25.5:0.2,29.5:0.8,32:1"`。
折れ線の点の間は直線補間し、端の外側は端の確率を使います。
ランダム間引き、手数の折れ線、bucket の採用確率は掛け合わせます。
decided フィルタは `--score-drop-abs`、手数の下限、ランダム間引きの後、手数の折れ線と bucket の判定の前に、独立した乱数で判定します。
dual-label PSV や sidecar で選んだ評価値を `--score-clamp-abs` の適用前に使います。
混合教師と、`--tree-sample-eval-only` で扱うマーク付きの探索木局面は対象外です。
`decided_kept` と `decided_skipped` はこのフィルタまで到達した局面を集計します。
採否は seed・教師 ID・0 始まりの epoch・物理 record 番号のハッシュで決めます。
複数の `--data` は指定順につないだ教師 ID 0 の一本の stream として扱い、
`--mix-data` の教師 ID は指定順に 1, 2, ... とします。
shuffle の窓や `--threads >= 2` の decode 順に採否は依存しません。
bucket の判定は並列 decode worker で行い、特徴抽出にも同じ盤面を使います。
捨てた分は次の record で補い、batch の件数を保ちます。
5 周連続で採用がゼロなら error になります。
間引きのオプションを一つでも指定したときだけ、各 superbatch に教師ごとと全体の累積 `read` / `kept` を出します。
ルーティング bucket で間引く場合は、bucket ごとに reader のフィルタを通過して decode した局面数と、
採用した局面数も出します。集計対象のマーク付き局面は両方の数に含めます。
先読み済みの局面も含みます。設定は `experiment.json` の `params.sampling` に保存し、
recipe fingerprint に含めます。全項目が既定値（seed 0 を含む）の場合だけ省略し、
既存の recipe fingerprint を維持します。

#### ルーティングと別の bucket で間引く

玉段でルーティングしながら進行度で間引くには、次のように指定します。

```bash
nnue-train --data teacher.psv \
  --keep-progress-coeff progress.bin --keep-num-buckets 8 \
  --bucket-keep-rates 1,1,1,1,0.9,0.7,0.5,0.3 \
  layerstack --layerstack-head split-skip --bucket-mode spec --bucket-spec 'ownking:4/7+oppking:4/7'
```

spec を使って間引く場合は、たとえば `--keep-bucket-spec 'handmajor3'` に
3 個の採用確率を渡します。spec では定義から bucket 数が決まります。進行度では
既定 8、指定範囲は 1〜64 です。独立した定義は `simple` でも使えます。
[分布調査ツール](progress-bin.ja.md) では教師の分布とルーティング bucket との
クロス集計を確認できます。

追加教師も同じ設定を継承し、数値の `--mix-keep-rate` を指定した教師はその確率を使います。
`--monitor-keep-buckets` を指定すると、独立した定義を使う教師の読み込み件数と
採用件数を bucket ごとに正確に数え、`[sampling]` の `keep_bucket` 行に出力します。
省略時は、同じハッシュから得た乱数値と採用確率の最小値・最大値で採否が確定する局面の
bucket 計算を省きます。PSV では全 bucket で棄却が確定した局面の decode も省きます。
正確な集計を有効にすると reader のフィルタを通過した全局面の bucket を計算し、
採否の判定には同じ乱数値を使います。
`[teacher-mix]` には間引き後にバッチへ入った局面の割合が出ます。通常局面は
`--min-ply` を通過した後、bucket の確率、`--keep-rate`、手数曲線の確率を
掛け合わせます。`--tree-sample-eval-only` のマーク付き局面は
`--tree-sample-accept` に従います。dual-label PSV はどちらのラベルを使う場合も
盤面が同じなら同じ bucket に入ります。

`experiment.json` の `params.sampling.keep_bucket` に spec または進行度係数の
ファイル名と bucket 数を記録します。保存した入力位置からの再開時には、間引きの定義と
進行度係数の内容を照合します。

### 別の教師を割合を決めて混ぜる

```bash
nnue-train --data main.psv --mix-data tree.psv --mix-rate 0.03 --mix-seed 42 layerstack --layerstack-head split-skip
```

この例では、学習に流れる局面の約 3% を `tree.psv`、約 97% を `main.psv` から取る。
複数の教師を混ぜる場合は `--mix-data` / `--mix-rate` を対応する順序で繰り返す。
同じオプションの繰り返しはサブコマンドの片側にまとめる。比率は score と reader 側の間引きを
通過した局面の期待値であり、バッチごとの固定割当ではない。
bucket で棄却されると worker は教師の選択からやり直す。学習バッチに入る割合は、教師ごとの
選択率に、reader 通過後の局面が bucket の段階で採用される割合を掛けた値に比例する。
マーク付きの局面と、`--mix-keep-rate` に数値を指定した教師の局面は、この段階で必ず
採用される。主の教師の局面が bucket で多く棄却されると、これらの局面を含む追加教師の
割合は指定値より大きくなりうる。`[teacher-mix]` ログの採用件数を見て `--mix-rate` を調整する。
各教師は独立に末尾から先頭へ戻る。追加教師ごとにスコアの閾値を指定するには、
`--mix-score-drop-abs N` や
`--mix-score-clamp-abs N` を `--mix-data` と同じ順序で、ファイルごとに 1 回ずつ指定する。
個別の教師で主の教師の閾値を使うには `inherit` を指定する。オプションを省略すると
全教師がその閾値を引き継ぐ。各教師で使用するスコアを確定してから、
絶対値が drop の閾値以上の局面を除外し、残った局面のスコアを clamp する。両方の閾値が
ある教師では、clamp の閾値を drop の閾値より小さくする。
`--mix-keep-rate F`（0 以上 1 以下）も `--mix-data` と同じ順序でファイルごとに
1 回ずつ指定する。指定した教師では、マークのない局面に対する間引きを確率 F のみにする。
`inherit` を指定した教師は主の教師の間引き設定を引き継ぐ。オプションを省略すると
全教師がその設定を引き継ぐ。数値を指定した場合は `experiment.json` の
`params.mix_data` に `keep_rate` として記録する。
空の教師や全件が除外される教師は、その教師が選ばれた時点でエラーになる。
`--test-tail-positions` が確保する末尾は主の教師だけが対象。混ぜる教師は全件を読むため、
held-out の局面をあらかじめ除いておくこと。

教師の選択は `--mix-seed` と混合後の局面の通し番号のハッシュで決め、乱数生成器の
状態を持たない。shuffle 窓が有効な場合は、混合後の流れで窓を満たしてから shuffle する。
混合時の窓は個々の教師の epoch 境界をまたぐ。窓の局面数は出典情報を含む要素の
実メモリサイズから計算し、batch size の倍数へ切り下げる。混合時も各窓は指定 MiB 以内に
収まり、二つの窓を合わせたメモリは指定値の 2 倍以下になる。
複数の decode worker でも、学習には読み取り順に batch を渡す。
bucket 間引き時は、生 record の塊と通し番号を lock 内で取得し、decode・特徴抽出・
間引きは lock の外で並列に行う。採用局面を塊の番号順に固定サイズの batch へ詰め、
端数は次の batch に回す。詰め直しでは固定長の sparse index とラベルだけをコピーし、
decode は繰り返さない。採用率を下げるほど、学習に渡す局面あたりの decode 件数は増える。
bucket 指定なしでは、従来どおり生 record の塊一つを一つの batch として渡す。

`--dual-label-psv` と `--score-override` (任意のマスクを含む) は、連結した
`--data` にだけ適用する。`--data` とスコアの取得元を指定するオプションは、サブコマンドの
同じ側に置く。追加教師には `--mix-dual-label-psv all|gated|none|inherit` を
`--mix-data` と同じ順序でファイルごとに一つ、サブコマンドの片側に指定する。
省略時と `none` は第二ラベルを選ばない。`all` と `gated` は主教師と同じ規則で
第二ラベルを選び、`inherit` は `--dual-label-psv` のモードを使う。主教師のモードが
未指定なら `inherit` はエラーになる。ラベル選択はスコアの drop・clamp より先に行う。
PSV 専用で、tree-sample マーク (byte 39 bit 1) のある追加教師とは併用できない。
解決したモードは `params.mix_data` の `dual_label_psv` に記録し、再開時にも照合する。

追加教師ごとに評価値の sidecar を渡すには、`--mix-score-override PATH|none` を
`--mix-data` と同じ順序でファイルごとに一つ、サブコマンドの片側に指定する。
sidecar は各行に対応する little-endian i16 の列で、評価値の drop・clamp より先に反映する。
sidecar を使わない教師には `none` を指定する。両方のオプションを使う場合は、sidecar
を使う教師の `--mix-dual-label-psv` に `none` を指定する。sidecar のファイル名は
`params.mix_data` に記録し、入力再開時はファイルの同一性も照合する。

勝敗の無い局面は result を 0 (draw) として記録し、`--wdl-ignore-draws` を指定すれば
評価値だけで学習できる。
この指定は主の教師を含む全教師の実際の引き分けにも効き、勝敗の付いた局面には効かない。
`--wdl 0` なら全局面を評価値だけで学習する。

各 superbatch の `[teacher-mix]` ログに、実際に学習へ渡したバッチの出典別件数と比率を
出す。未消費の先読み分は含めない。source 0 が主の教師、1 以降が `--mix-data` の指定順。
`experiment.json` の `params.mix_data` に指定順の教師 basename、比率、明示したスコア閾値を保存する。
seed は `params.mix_seed` に保存する。これらの項目は recipe fingerprint に含める。混合の指定がなければ既存の局面列と
fingerprint は変わらない。`.loader.json` のない古い checkpoint の resume は教師の読み位置を復元しない。
中断した混合列の再現には、混合後の通し番号と各教師の epoch・次 record 番号の復元も必要になる。

### 教師データの先読みとshuffle

既定 (`--teacher-shuffle-buffer-mib 0`) は窓を使わない直接逐次読みで、教師はディスク上で
shuffle済みである前提を置く。正の値か`auto`を指定すると窓が有効になる。`auto`は総RAMと
cgroupメモリ上限 (nested cgroup v2の上限を含む) の小さい方の1/16を1窓の大きさとし
(上限4096 MiB)、2窓合計が利用可能メモリの1/8に収まるようにする。窓有効時はproducer thread
がPSVをその大きさずつ逐次読みし、一方の窓を
CPU dataloaderが消費している間に次の窓を準備する。窓が完成するとFisher–Yatesで並べ替える。
physical EOFに達した末尾のpartial窓は次のdataset epochと混ぜずに処理し、次epochでは
epoch番号を含む別のseedを使う。元のPSVが事前shuffle済みでも、複数周の学習で毎回同じ
順序を繰り返さずに済む。

`auto`の目安は、RAM 8/16/32/64 GiB以上に対して1窓512 MiB/1 GiB/2 GiB/4 GiB。
窓の局面数は PSV・HCPE とも識別情報込みの要素サイズで割り、batch 単位で切り下げる。
起動ログの`N MiB x2 (auto)`と`experiment.json`には解決後の実効値を記録する。
空きメモリ量は使わないため、同じメモリ上限なら他プロセスやpage cacheの状態で値は変わらない。

識別情報込みの窓の追加メモリは概ね実効値の2倍。`--teacher-shuffle-buffer-mib 4096`なら約8 GiB増える。
大きな窓はHDDの長いstallを
吸収しやすい一方、初回batchまでの読込時間、窓shuffleのCPU時間、random memory
trafficも増やす。窓を使う場合、256などの小さい明示値は初回読込・メモリ・shuffleコストを抑える。
`--threads`はdecode workerと、教師の行を読んで間引く補助workerのそれぞれの数であり、producerの窓shuffle自体は並列化しない。

```bash
# 1 GiB/窓 (窓のメモリは最大約2 GiB追加)、base seedを固定
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 1024 --teacher-shuffle-seed 42 \
  layerstack --layerstack-head split-skip ...

# 二重バッファのI/O効果だけを測る
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 256 --no-teacher-shuffle \
  layerstack --layerstack-head split-skip ...

# メモリ量に応じた窓サイズで先読み + shuffle (遅いストレージ向けのopt-in)
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib auto \
  layerstack --layerstack-head split-skip ...
```

score sidecar、`--score-drop-abs`、`--score-clamp-abs`は元ファイル順で適用してから
窓内shuffleする。`--resume` は checkpoint に隣接する `.loader.json` から
教師の epoch・読み位置・shuffle 窓内の消費数を復元する。未学習の先読み分は含めない。
単一 worker では中断しない場合と同じ局面列になり、並列 decode でも入力範囲は連続する。

学習入力(`--data`)、`--test-data`、`loader-digest`はPSV、圧縮PSV、HCPEを読める。
再評価(`--rescore-input`)は非圧縮のPSV専用で、`.hcpe`や`.zst`という名前のファイルを拒否する。
score sidecar(`--score-override`)はレコード数で対応づけるので、どちらの形式でも使える。
`--dual-label-psv` と `--mix-dual-label-psv all|gated` は PSV 固有の欄から第二ラベルを読むため、HCPE では拒否する。
レコードと局面の正当性を保証する生成処理で作った教師を使う。
学習はその内容を信頼し、起動時の全件走査やdecode済みPSV局面ごとの構造検証は行わない。
HCPEはHuffman符号や駒数が不正なレコードをdecodeした時点でエラーとなり、学習が止まる。
dataset epochをまたぐ場合も含め、学習中は入力ファイルを変更しない。
教師を再生成するときは別のファイルに出力する。
PSVの再評価では、スコアを書き出す前の玉の配置・総駒数の構造検証を引き続き行う。
この検証は、指し手の合法性やあらゆる形式破損を検証するものではない。

学習時の WDL 重みに jitter を加える設定は、[学習スケジュール](training-schedule.ja.md#学習時の-jitter) を参照。

`--tree-sample-eval-only` は PSV の padding byte（byte 39）の bit 1 が立つ局面を、
WDL スケジュールによらず score 項のみ（WDL 重み 0）で学習する。PSV 形式の
`--data` が必要で、フラグは全教師に適用する。主の教師では padding の bit 0 と bit 1 を許可し、
bit 0 は dual-label の gate としても働く。`--mix-dual-label-psv gated` では、追加教師の
bit 0 も主の教師と同じく gate として読む。追加教師の dual-label モードが未指定なら
bit 0 と bit 1 を許可するが、bit 0 を gate としては読まない。
`--mix-dual-label-psv all|gated` (または継承したモード) では bit 1 を拒否する。マーク付き局面は
外部の `--test-data` と `--test-tail-positions` のどちらでも拒否する。
`--tree-sample-accept F` はこのフラグと併用し、全教師のマーク付き局面を
確率 F（0 以上 1 以下、既定値 1）で採用する。マーク付き局面には
`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、
`--mix-keep-rate` を適用しない。

学習loaderをdropすると、direct・windowed双方をレコード境界で取り消す。
高スコアのレコードを読み飛ばしている間や、次のdataset epochを開き直す前も停止を確認する。
通常終了時の取消はexperimentの失敗として扱わない。OS内で既にblockしているreadは取り消せず、
そのreadが返るまで終了処理が待つ場合がある。

`--batches-per-superbatch` (6104) / `--lr` (8.75e-4) / `--save-rate` (20)
などは既定のままでよく、変えたいときだけ渡す。

**学習量の目安**: 1 superbatch = `batches-per-superbatch × batch-size` 局面。
既定の `batch-size` では 1 superbatch ≈ 1 億局面で、これは上流のチェス向け NNUE
トレーナー [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch) の
1 epoch (既定 `--epoch-size` = 1 億局面) とほぼ同じ規模。nnue-pytorch の既定は
800 epoch。`--superbatches` は教師データ量と過学習の兼ね合いを見て決める。

所要時間は GPU と構成 (FP16 モード有無) で大きく変わる。

## 教師 pool のリスコア (score sidecar)

`--rescore-input` は PSV の全 record を学習済み net の forward で relabel し、
little-endian i16 の score sidecar (`<入力名>.scores.i16`、入力順に 1 record
1 score) を書き出す:

```bash
nnue-train   --rescore-input /path/to/pool.psv   --rescore-output /path/to/scores/   --rescore-score-scale 1200   --batch-size 65536   layerstack   --init-from /path/to/net.bin   --ft-out 3072 --l1 16 --l2 32 --num-buckets 9   --bucket-mode progresskpabs --progress-coeff /path/to/progress.bin
```

- `--rescore-score-scale` に既定値はない。net 世代の学習に使った
  `--wrm-nnue2score` を渡す (`score = net_output * scale` を丸めて
  `± --rescore-score-clip` に飽和)。
- 重みは `--init-from` (量子化 `.bin`。ラベルは量子化往復を通る) か `--resume`
  (raw `.ckpt`。fp32 master のラベル) から。どちらを使ったかは sidecar の
  `.meta.json` に記録される。
- 中断再開可能: `.in-progress` marker がラベルを変える全条件 (net sha256、
  routing、progress 係数、score 変換、build commit) の fingerprint を持ち、
  一致する中断 run は記録済み record 数から追記する。条件が 1 つでも変われば
  最初から作り直す。正直な制約が 2 つある: 内容 hash で守られるのは
  `--init-from` の `.bin` と progress 係数 (ロードした byte 列から hash) で、
  `--resume` の `.ckpt` と入力 PSV は size + mtime 検証のみ — 同サイズかつ
  mtime を書き戻した置換は検出できない。また dirty / repo 外 build の binary
  では完了 skip と resume が無効化される (fingerprint に起動ごとの nonce が
  入る) ため、campaign 実行は clean checkout でビルドすること。
- リスコアの既定値は厳密な FP32 forward。どちらのモードでも学習用のフィルター
  (`--score-drop-abs` など) と低精度オプション (`--tf32`、`--ft-fp16` など) は使えない。

`--rescore-qat-forward` と `--resume /path/to/net.ckpt` を指定すると、検証時の
スコアをエンジンの整数評価と局面ごとに比較できる。学習時の検証 forward を再現
できるのは、学習時の FT forward が FP32 の場合に限る。診断モードでは `--ft-fp16`、
`--ft-fp16-out`、`--tf32` は使えない。診断スコアは入力順に
`<入力名>.scores.i16.qat-forward` へ出力し、専用のマーカーと `.meta.json` を付ける。

raw checkpoint から重み、完了済みの更新回数、dense QAT の warmup を復元する。
`--qat` を省略すると保存済みのモードを引き継ぐ。`--ft-qa 127` または
`--ft-qa 255` は checkpoint の FT スケールに合わせる。checkpoint には FT 重みの
QAT スケジュールが保存されないため、`--ft-weight-qat` と
`--ft-weight-qat-start-sb` は省略の有無も含めて学習時と揃える。
`--ft-weight-qat-start-sb N` を指定した場合、保存済みの superbatch が `N` 以上なら
丸めが有効になる。起動ログ、マーカーの fingerprint、`.meta.json` に実際に
適用された QAT の状態を記録する。

## held-out validation

過学習や数値発散 (NaN) を SPRT 自己対局を待たずに早期検知するには、held-out
validation を有効化する。勾配更新に一切使わない局面を毎 superbatch 末に集計し、
`test_loss` / `test_acc` として出力する。`--test-tail-positions`(または
`--test-data`) で有効化し、評価する局面数は `--test-positions` で絞れる。flag・held-out source の選び方・
指標の読み方は [held-out validation](held-out-validation.ja.md) を参照。

## 学習中断・再開

量子化 `.bin`・raw `.ckpt`・experiment JSON・リスコアの完了 marker は、出力先と
同じディレクトリに一意な名前の一時ファイルを作り、書き込み・flush・同期の後に
rename で出力先を置き換える。rename より前の失敗では前回の完全な成果物を保持し、
一時ファイルを削除する。リスコアの score sidecar 本体は従来どおり追記で書き、
in-progress marker で再開する。

Unix では rename 後に親ディレクトリを同期する。この同期が失敗しても完全な
新ファイルは配置済みなので、学習は継続し `[artifact] warning:` の行を出力する。
この場合、ファイルシステムが自身で永続化するまでは、クラッシュや電源断で rename が
失われることがある。ディレクトリ同期に非対応のファイルシステムでは warning なしで
この同期を省略する。Windows ではディレクトリ同期を行わない。

rename による置換に伴う挙動:

- 出力先ファイルが既に存在して書き込み可能でも、出力ディレクトリが書き込み可能で
  ある必要がある。
- 既存ファイルの置換では、旧ファイルと新ファイルの両方が同時に収まる空き容量が
  必要になる。
- 出力先の symlink は通常ファイルに置き換わり、他の hardlink は旧内容のまま残る。
- 既存の通常ファイルの Unix permission bits は維持する。所有者と ACL は書き込んだ
  プロセスのものになる。新規ファイルは現在の umask に従う。
- 書き込み用に開けない既存の `.bin` (例: `chmod a-w` 済み) は置換せず、保存は
  permission エラーで失敗する。`.ckpt`・experiment JSON・完了 marker はファイル
  自体の write permission に関係なく置換するため、これらはディレクトリ側で保護する。

強制終了・保存中の Ctrl-C・OOM kill・電源断では一時ファイルが残ることがある。
一時ファイルは隠しファイルで、出力先の名前を含む
`.<出力ファイル名>.<乱数>.tatara-tmp` (例: `.rshogi-100.ckpt.Ab3xYz.tatara-tmp`) と
いう名前になり、サイズは成果物と同程度になり得る。残留ファイルが checkpoint として
読まれることはない。他の writer が使用中の可能性があるため自動削除はしないので、
そのディレクトリへ書き込む trainer が動いていないことを確認してから削除する。

Windows での置換は標準ライブラリの rename を使う。自動テストでは検証していない。
出力先を開いているプログラムが置換を妨げる場合は、そのプログラムを閉じて再試行する。

raw `.ckpt` は学習状態の **weight + optimizer state (m / v / slow / step) + 現在の
superbatch 番号** を保存する。format v9 以降は `fv_scale` も保存するため再指定不要。
v8 以前から resume する場合は override を保つため `simple --fv-scale <N>` を再指定し、
省略すると `--scale` からの導出値へ戻る。format にかかわらず `--fv-scale` 省略時は
checkpoint を読む前の検証で `--scale = --wrm-nnue2score` が必須。
電源断や GPU エラーで止まっても、学習時と同じ option + アーキ サブコマンドに
`--resume` を足して再開できる (確かめることと外す option は
[電源断などで止まった後の再開](#電源断などで止まった後の再開)):

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
sb=20 # チェックポイントのファイル名にある superbatch 番号に置き換える。
target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp --superbatches <N> --keep-checkpoints 4 \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  --resume "${run_dir:?}/${run_name}-${sb}.ckpt" \
  simple
```

`--resume` あり (`--start-superbatch` 省略) なら checkpoint の sb +1 から再開、
`--start-superbatch N` 明示で過去 sb をやり直すことも可。

horizon を持つ LR schedule では、checkpoint に解決済 horizon が保存され、resume
時に `--superbatches` に依らず curve が再現される。優先順位の詳細は
[Horizon と resume](training-schedule.ja.md#horizon-と-resume) を参照。

### 電源断などで止まった後の再開

電源断・OS の再起動・プロセスの強制終了で学習が止まっても、最後に保存した
checkpoint から再開できる。失うのはその checkpoint より後に学習した分で、
保存が間に合っていれば最大 `--save-rate` (既定 20) superbatch 分になる。
1 superbatch に時間がかかる run では、止まったときに失ってよい時間から
`--save-rate` を決める。

再開の前に次を確かめる。

1. 同じ出力先へ書く trainer が動いていないこと。
2. 学習が終わっていないこと。終了点 (`--superbatches`) の `.bin` と `.ckpt` があれば
   学習は終わっていて、学習し直す必要は無い (`.loader.json` の有無や、experiment
   JSON が `completed` になる前に止まったかは問わない)。この判断は、出力先を run ごとに
   分けていて、前の run のファイルが残っていないことが前提。制御ファイルで終了点を
   変えていた run は、変えた後の終了点で判断する。
3. 再開に使う checkpoint を選ぶ。番号が一番大きい `<net-id>-<sb>.ckpt` のうち、
   同じ保存で書いた `.loader.json` (同名) が隣にあるものを使う。`--latest-checkpoint-rate` を
   付けた run は `latest-checkpoints/` の組も候補に入れる
   ([止まったときに失う量を減らす](#止まったときに失う量を減らす))。
   - 保存は `.bin`・`.ckpt`・`.loader.json` の順に一つずつ置き換える。保存の途中で
     止まったときや、保存の直後の電源断で `.loader.json` の置き換えだけが失われた
     ときは、`.loader.json` の無い `.ckpt` が残る。その `.ckpt` から再開すると警告を
     出して教師を先頭から読み直すので、一つ前の checkpoint を使う。
   - 同じ出力先で同じ番号を保存し直した (やり直した run がある) 場合は、新しい
     `.ckpt` の隣に古い `.loader.json` が残り得る。trainer は二つが同じ保存で書かれた
     ことを照合しないので、番号を保存し直す run は別の出力先に出す。
   - 使える組が無く `.ckpt` だけがあるなら、`--resume-input restart` で重みと
     optimizer の状態を戻し、教師を先頭から読み直せる。`.ckpt` が一つも無ければ、
     最初から学習し直す。
4. 残った一時ファイルは消してよい。`.bin` と `.ckpt` の一時ファイルは
   `.tatara-tmp` で終わる隠しファイル (通常は `.<出力ファイル名>.<乱数>.tatara-tmp`)、
   `.loader.json` の一時ファイルは `.tmp` で始まる隠しファイルになる。どちらも
   checkpoint として読まれることはない。
5. 制御ファイル (既定は出力先の `control.json`、`--control-file` を指定した run は
   そのパス) で終了点を変えていた run は、再開の前に
   [superbatch 境界で停止する](#superbatch-境界で停止する) の resume の注意に従う。
   `pause` は起動時には無視されるので、true のままでもよい。

再開のコマンドは、学習時と同じ option とアーキ サブコマンドに
`--resume <選んだ .ckpt>` を足したものにする ([上の例](#学習中断再開))。
元のコマンドに次の option があれば外す。

- `--init-from` と、それと組で使う `--init-ft-only`・`--threat-ablate`
  (`--resume` と併用できない)。
- `--transfer-radam-momentum` (RAdam から SGD へ引き継いだ run。`--optimizer sgd` は残す)。
- `--lineage-kind` (残すとその値が記録される。外すと trainer が checkpoint と設定から決める)。
- `--start-superbatch` (残すと読み位置を戻さず教師を先頭から読む)。
- `--resume-input restart` (教師を先頭から読む)。
- 前の `--resume` (今回選んだ `.ckpt` に置き換える)。

再開すると次の状態が戻る。

- 重みと optimizer の状態 (更新回数を含む)。学習率の予定は再開した superbatch から
  続く。`--lr-total-steps` を使う one-cycle は更新回数から続く。
- 教師の読み位置。`.loader.json` から epoch・読み位置・shuffle 窓内の消費数を戻す。
  decode worker の数 (`--threads`) によらず、止まらなかった場合と同じ局面列で続く
  ([読み位置を含む一時停止・再開](#読み位置を含む一時停止再開))。

再開した run の記録は、止まった run とは別の experiment JSON
(`--output` 配下の `experiments/`、`id` も別) になる。止まった run の JSON は電源断の
時点で更新が止まるので、status は `running` のまま残る。再開した run の JSON は次の点が
最初の run と違う (`command_args`・`date`・`history` なども run ごとに変わる)。
`params` を照合する script では、次の違いと、上で外した option に対応する `params`
(`init_from`・`init_ft_only` など) が消えることを許す。

- `name` が `<net-id> (resume @sb<checkpoint の sb + 1>)` になる
  (`--experiment-name` を指定しない場合)。
- `params.start_superbatch` が checkpoint の sb + 1 になる。
- `params.init_preset` (`--init-ft` などで差し替えた層と、`--ft-weight-qat` に伴う FT bias の既定値の要約) は書かれない。
  重みを checkpoint から読むため。
- `lineage` が加わる。再開に使った checkpoint の名前と superbatch、その checkpoint を
  保存した run の `id` (`parent_id`) が入るので、元の run の JSON を辿れる。`parent_id` は
  run の `id` を記録していない古い checkpoint では省かれる。

### 止まったときに失う量を減らす

LayerStack の trainer は superbatch の末尾で状態を host memory に写し、次の superbatch を
学習しながら別の thread でファイルを書く。`checkpoint saved` の行はそのファイルを書き終えた
時点で出る。`experiment.json` には、書き終わった superbatch の末尾で載る。次の保存の前と
終了前には、進行中の書き込みを待つ。書き込みに失敗すると、superbatch の末尾か次の保存の前に
学習が止まる。書き込み中に強制終了するとその checkpoint は失われるが、前の checkpoint は壊れない。
書き込み中は、空き host memory が `.ckpt` の大きさの約 1.25 倍まで必要になる。

最新の checkpoint (`--output` 下の `latest-checkpoints/` に置く raw checkpoint) は、
`<net-id>-<sb>.ckpt` と対応する `.loader.json` の組で保存する。新しい組を書き終えるたびに、
完全な組のうち番号の新しい 2 組より古いものを削除する。次の組の書き込み中は合計で
3 組分の容量が必要になる。保持した組は学習終了後も残るので、不要なら削除してよい。
通常保存では量子化 `.bin` も書き出し、既定ではすべて保持する。
`--keep-checkpoints` は通常保存にだけ適用する。

`--latest-checkpoint-rate N` を指定した場合、強制終了で失う学習の進みは最大
N superbatch。Unix では最新の checkpoint を書くたびにディレクトリを同期する。
通常保存は option の有無にかかわらず同じ経路を通り、`.loader.json` のディレクトリは
同期しない。通常保存の直後に電源が落ちると、一つ前の最新の checkpoint まで戻り、
最大でおよそ 2N superbatch 分を失うことがある。ディレクトリの同期時に I/O エラーが
起きた場合は、警告を出して古い組を保持する。Windows では OS がファイルの置き換えを
永続化した最新の組まで戻る。

- **電源断や強制終了に備える**場合は `--save-rate 20 --latest-checkpoint-rate 1` を使う。
  追加時間の割合は、保存 1 回にかかる時間を 1 superbatch の学習時間で割って見積もる。
  例えば raw checkpoint が約 3.6 GB、1 superbatch が約 4 分、保存 1 回が約 3 秒なら約 1%。
- **安定して完走する前提**なら、既定の `--save-rate 20` を使い、`--latest-checkpoint-rate`
  は付けない。通常保存は途中の net の評価と停止後の再開に使うので、`--save-rate`
  を大きくしすぎない。

出力先は run ごとに分け、巻き戻して分岐するときは別の出力先を使う。同じ学習の履歴だけが
ある出力先なら、通常のディレクトリと `latest-checkpoints/` の両方から、対応する
`.loader.json` がそろった最も番号の大きい `.ckpt` を選んで `--resume` に渡す。
`--latest-checkpoint-rate` を付けて起動すると、同じ net-id で開始 superbatch 以上の
`.ckpt`、`.loader.json`、`.bin` のいずれかが予約ディレクトリに残っている場合は起動を断る。表示された
ファイルを別の場所へ退避するか、削除してから起動する。例えば、最新の `.ckpt` を
書いた後、対応する `.loader.json` を書く前に学習が止まった場合は、組になっていない
`.ckpt` を退避または削除してから、一つ前の組を使って option 付きで再開する。

`--latest-checkpoint-rate` を付ける場合、net-id には親ディレクトリ成分のない相対パスを使う。
オプションの有無にかかわらず、保存先が `--output` 直下の `latest-checkpoints/` に入る
net-id は指定できない。予約ディレクトリ名の判定では ASCII の大文字と小文字を区別しない。

### superbatch 境界で停止する

実行中の学習の終了点を superbatch 境界で変えるには、output directory 直下に
`control.json` を書く:

```json
{"target_superbatches": 1000}
```

trainer は各 superbatch の開始時にこのファイルを読む。target の下限は開始する
superbatch。step LR（`--lr-gamma` と `--lr-step`）と一定 WDL の組み合わせのように、
どちらの schedule にも horizon がなければ、元の `--superbatches` を超えて延長できる。
どちらかに horizon があれば、元の `--superbatches` を上限とし、run ごとに一度だけ
警告する。`--lr-final-superbatch` や `--wdl-schedule-superbatch` で horizon を
明示した schedule にも、曲線が run の終了点に依存しない場合を含め、この上限が適用される。
最終 superbatch では `--save-rate` に関係なく `.bin`、`.ckpt`、
`.loader.json` を保存し、`experiment.json` の status は `completed` になる。

適用した変更は `control_history.jsonl` に追記される。ファイル不在は通常状態として
無視する。読込失敗や壊れた JSON は warning のみで学習を継続する。LR / WDL
schedule は元の設定を保ち、進捗と ETA は変更後の target を使う。

延長した run を resume する場合は、延長後の終了点と再開 superbatch（通常は
checkpoint の superbatch に 1 を足した値）の両方を下回らない値を
`--superbatches` に指定する。
同じ output directory で resume する前に、`control.json` を削除するか新しい target
へ書き換えること。resume run の開始 superbatch 未満の target は前の run から残った
stale な値として warning とともに無視され、`control_history.jsonl` にも記録されない。

既定のファイルは `--output` directory 直下の `control.json`。
`--control-file /path/to/control.json` を指定すると、そのパスだけを読み、既定の
ファイルは読まない。読むパスは起動時にログへ一行出す。学習器はファイルを
書き換えない。更新は一時ファイルへ書いて rename すると、途中の JSON を読まずに済む。
`experiment.json` の `params.superbatches` には起動時の値が残り、
`results.target_superbatches` に適用後の終了点が記録される。

同じ制御ファイルを起動後に書き換え、更新時刻または内容が変わったファイルから
`"pause": true` を読んだ superbatch の終わりで、一時停止する。
重み・optimizer の `.ckpt` と読み位置の `.loader.json`、推論用 `.bin` を
`--save-rate` に関係なく保存し、終了コード **75** で終える。pause は各 superbatch
終了時に読み、適用を `control_history.jsonl` に追記する。

```json
{"target_superbatches": 1000, "pause": true}
```

起動時の `pause=true` は警告して無視する。そのまま true を置いても停止しない。
再び止めるには `pause=true` でファイルを書き換える。途中の false を学習器が読む必要はない。
最後の superbatch で pause を受けた場合は、無視した旨を一行出して通常完了する
(終了コード 0、experiment.json は completed)。
`experiment.json` は一時停止時に interrupted を立て、pause の適用を `control_history`、
実際の終了 sb と pause の有無を `stopped` に残す。
SIGINT / SIGTERM は pause に変換しない。保存して止めるには制御ファイルを使う。

### 読み位置を含む一時停止・再開

`.ckpt` と同名の `.loader.json` を一緒に保管する。複数の `--data` は指定順に
連結した一つの教師として扱う。各 `--mix-data` 教師の epoch と次の record、混合の
通し番号、shuffle 窓内の位置も保存・復元する。形式は version 1 とし、一部だけ使った塊の
開始位置と、その塊から既に渡した採用局面数も保存する。再開時は塊を読み直して既使用分を
飛ばすため、先読みが保存位置を追い越さない。未知の version はエラーになる。
窓を使う場合は実際の局面数 (`window_records`) も保存し、再開時に現在の設定から計算した値と
一致しなければエラーになる。窓内の位置の意味が変わるためである。
再開時に全教師の basename とサイズ、間引き確率・seed、混合割合・seed、
教師範囲・score 処理・shuffle 設定が一致しなければ、違う項目を並べて起動時に
エラーで止まる。絶対パスは記録のみで照合せず、教師の移動を許容する。bucket 間引き時は
bucket mode・bucket 数・進行度係数ファイルのサイズと SHA-256 も照合する。
教師や上記の設定を変えて再開するときは `--resume-input restart` を付ける。重みと optimizer
state は復元し、教師は先頭から読み直す。同じサイズの内容変更は検出しないため、読み位置を戻す
再開では教師を変更しないこと。
sidecar がない古い checkpoint は警告を一行出し、従来どおり教師の先頭から読む。
`--resume` と `--start-superbatch` の併用時は警告し、読み位置を復元せず教師の先頭から読む。
batch size と sb 当たり batch 数は変更できる (窓を使う run では、窓の局面数が変わると上記の照合で止まる)。

同名の `.loader.json` を保管したまま、同じ引数に `--resume <最後の.ckpt>` を
加えて再開する。起動時の pause は無視されるため、true のままでも再開できる。

> **`--resume` と `--init-from` の違い**: `--init-from` は量子化 `.bin` から
> weight だけ注入し optimizer state を **reset** する (fine-tuning / continued
> training)、`--resume` は raw `.ckpt` から weight + optimizer 両方復元する
> (真の resume)。両者は排他指定。

## 出力 artifact の見方

学習で `--output`（例では `$run_dir`）配下に生成されるファイル:

| ファイル | 形式 | 用途 |
|---|---|---|
| `<run-name>-<sb>.bin` | 量子化 NNUE binary | **推論エンジンに投入する artifact** (binary layout は `crates/nnue-format` 参照) |
| `<run-name>-<sb>.loader.json` | 教師の識別情報・読み位置 | `.ckpt` と一緒に保管する (`--keep-checkpoints` で一緒に淘汰) |
| `<run-name>-<sb>.ckpt` | raw f32 + optimizer state | `--resume` 用、推論には使わない (`--keep-checkpoints` で淘汰) |

`<run-name>-<最終 sb>.bin` が最終 net。これは [rshogi](https://github.com/SH11235/rshogi)
エンジンでロードする — YaneuraOu など他の将棋エンジンでは読めない
([学習した net の使い方](../README.ja.md#学習した-net-の使い方) 参照)。棋力検証は
エンジンに組み込んで測定する。

## 動作確認 (smoke)

データ準備前に GPU 経路だけ確認したい場合は、アーキ サブコマンドを付けて
`--data` を省略すると `GpuTrainer` の forward / backward path を 1 step だけ
実行する smoke test が走る:

```bash
target/release/nnue-train simple
# → 末尾に "[smoke/simple] PASSED" の行が出れば GPU 経路は健全
```

または小規模 run (1 sb × 3 batches) で全 pipeline を数秒で回す:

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

| 症状 | 原因 / 対応 |
|---|---|
| `kernel artifact nnue_train.{cubin,ptx,ll} not found` | opt-in の `oxide` ビルドのみ: 初回ビルド時 `cd bins/nnue_train && cargo-oxide build` で `.ll` を生成する必要がある。詳細は [docs/setup.ja.md](setup.ja.md) |
| `libcublas.so` 系の link / load エラー | CUDA Toolkit が `/usr/local/cuda` / `CUDA_HOME` / `CUDA_PATH` のいずれにも無い。`CUDA_TOOLKIT_PATH=/path/to/cuda-12.x` で明示する (build.rs / runtime 両方が同じ chain で解決) |
| `CUDA_ERROR_INVALID_PTX` (driver error 218) | 埋め込み PTX が GPU と不一致。既定ビルドは `nvidia-smi` でターゲットを自動検出するが、検出値は Cargo が追跡しないため GPU 交換後は `cargo clean -p cuda-native-runtime` してから再ビルドする。opt-in の `oxide` ビルドで sub-Ampere GPU (sm_75) の場合は `CUDA_OXIDE_TARGET=sm_75` を export してから再ビルド + 実行 |
| pos/s が極端に低い (< 500K on RTX 3080 Ti) | `[train] superbatch` 行の末尾で学習スレッドの待ちが分かる。`loader_wait` が大きければ dataloader が間に合っておらず、`gpu_wait` が大きければ GPU が律速、`late_steps` は GPU が先に空いてから発行した step の数。`--threads` を増やし (CPU 物理コア数を目安に、上記「主な option」参照)、dataloader の prefetch が間に合っているか確認。`NNUE_TRAIN_STEP_PROFILE=1` で各 phase (h2d / fwd / bwd / optimizer) の所要 ms を stderr に出して内訳を確認できる |
| `--batch-size must be a multiple of 16` で reject | tiled dense matmul kernel が `b % 16 == 0` を要求するため、CLI が起動時に明示エラーで reject する。16 の倍数を渡す (既定の 16384 は条件を満たす) |

## 関連

- [docs/setup.ja.md](setup.ja.md) — toolchain (CUDA / NVCC、opt-in cuda-oxide) セットアップ
- [局面進行度 bucket: `progress.bin` の用意](progress-bin.ja.md) — LayerStack の bucket 係数の学習と確認
- [held-out validation](held-out-validation.ja.md) — `test_loss` / `test_acc` の有効化と指標の読み方
- [学習スケジュール](training-schedule.ja.md) — 学習率と WDL lambda のスケジューリング
- [WRM loss のチューニング](wrm-loss-tuning.ja.md) — WRM の変換式と調整引数 (勝率変換 + loss の一般化)
