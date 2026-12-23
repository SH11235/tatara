[English](training-schedule.md) | **日本語**

# 学習スケジュール

1 つの run には独立した 2 つの scheduler がある: **学習率**（`--lr-schedule`）と
**WDL lambda**（`--wdl` / `--start-wdl` / `--end-wdl` /
`--wdl-cycle-delta`）。どちらも CLI 引数と
superbatch index の関数として run ごとに再計算される。学習手順そのものは
[docs/training-quickstart.ja.md](training-quickstart.ja.md) を、各フラグの正確な
構文・範囲・default は `nnue-train --help` を参照（フラグ単位の説明はヘルプ
テキストが唯一の真実源）。本ドキュメントはヘルプでは書けない、各 scheduler の
挙動と `--resume` との相互作用を扱う。

## QAT の warmup（`--qat-warmup-steps`）

LayerStack の `--qat dense --qat-warmup-steps N` は最初の N 回の optimizer
更新を QAT off で行い、完了更新数が N に達した後の更新から dense QAT に切り替える。
更新数は resume をまたいで通算し、学習率スケジュールには依存しない。
resume 時の省略は保存値を継承し、異なる値の明示指定は拒否する。
保存値のない checkpoint は warmup なしとして扱う。
検証はその時点の QAT 状態を使い、整数形式への書き出しは常に master を量子化する。
切り替え範囲と forward-only resume の扱いは [Dense QAT](dense-qat.md#warmup) を参照。

## 学習率スケジュール（`--lr-schedule`）

`--lr-schedule` は学習率を run 全体でどう動かすかを選ぶ。選択肢:

- `step`（default）— `--lr-step` superbatch ごとに `--lr-gamma` を乗じる。
- `constant` — `--lr` を run 全体で固定。
- `drop` — `--lr-step` superbatch 経過後に 1 度だけ `--lr-gamma` を乗じる。
- `linear` / `cosine` / `exponential` — `--lr` から `--lr-final` まで
  `--lr-final-superbatch` までに減衰し、以降は保持。
- `one-cycle` — horizon の最初の `--lr-warmup-pct` で warmup し、以降は
  cosine で anneal する。
- `wsd` — warmup-stable-decay。直線で上げ、最大値で保ち、horizon の最後の
  `--lr-decay-pct` で cosine で下げる（下記）。

`--lr-schedule one-cycle --lr-total-steps N` は通算の optimizer 更新回数で
進み、`--superbatches` とは独立です。N は正の整数で、指定できるのは one-cycle と wsd だけです。
initial は `--lr / --lr-div-factor`、final は initial を `--lr-final-div-factor`
で割った値です。warmup は浮動小数点の境界 `--lr-warmup-pct * N - 1` で終わり、
丸めません。0 始まりの更新番号を使い、PyTorch と同じ half-cosine の区間で、warmup は
その境界で、cooldown は `N - 1` で終わります。warmup の割合は f32 で保持し、境界の
計算では f64 に変換します。境界が整数でないと、max LR ちょうどの更新が無いことが
あります。warmup の割合が 1.0 なら、更新 `N - 1` で max LR に達します。更新 `N` 以降は
更新 `N - 1` の値を保持します。warmup 0 では cooldown から始め、更新 0 で長さ 0 の
warmup 区間になる場合は max LR を使います。

checkpoint に N と完了した更新回数を保存します。resume で N を省略すると保存値を
使い、異なる N や、one-cycle と wsd 以外の schedule は拒否します。checkpoint は
どちらで書いたかを記録しないので、resume でも同じ `--lr-schedule` を指定してください。更新回数の horizon を持たない checkpoint
から、この方式への切り替えも拒否します。batch と 1 superbatch あたりの更新数を
変えても、保存した更新回数と LR 曲線を引き継ぎます。その他の one-cycle option は
resume 時にも同じ値を指定してください。新規学習で `--lr-total-steps` を省略すれば
従来の superbatch 単位の計算です。

### Warmup-stable-decay（`wsd`）

`--lr-schedule wsd` は nnue-pytorch の学習器向けに書かれた warmup-stable-decay
の scheduler に合わせている。horizon を T 単位とし、0 始まりの番号で:

- warmup: 最初の `W = max(1, floor(T * --lr-warmup-pct))` 単位で
  `--lr / --lr-div-factor` から `--lr` まで直線で上げる。
- 一定: 減衰の開始 `S = max(W, T - max(1, floor(T * --lr-decay-pct)))` まで
  `--lr` ちょうどを保つ。
- 減衰: S の `--lr` から番号 `T - 1` の
  `--lr / --lr-div-factor / --lr-final-div-factor` まで half-cosine で下げ、以降は保持する。

wsd では `--lr-warmup-pct` を 1.0 未満にする。horizon 全体が warmup だと、ピークにも
減衰にも届かないため。

割合はコマンドラインに書いた 10 進の値のまま使う（warmup の割合は f32 の精度の範囲で）ので、`floor` には `T * 0.45`
ちょうどが渡る（それより僅かに小さい値にはならない）。

`--lr-total-steps N` を指定すると、one-cycle と同じく単位は optimizer 更新
（T = N、番号は完了した更新回数）になる。指定しなければ単位は superbatch で、
T は `--lr-final-superbatch`（省略時は `--superbatches`）、superbatch n は番号
n - 1 を使い、horizon は減衰 schedule と同じく保存・復元する。one-cycle の既定値
（`--lr-warmup-pct 0.2`、`--lr-final-div-factor 1e4`）は wsd にも効くので、使う値を
明示する。warmup 5%・減衰 45%・最後の除数 1000 の例:

```bash
nnue-train --lr-schedule wsd --lr 8.75e-4 \
  --lr-warmup-pct 0.05 --lr-decay-pct 0.45 \
  --lr-div-factor 25 --lr-final-div-factor 1e3 \
  --superbatches 600 --batches-per-superbatch 6104 --lr-total-steps 3662400 \
  ... layerstack
```

#### 1 本の一定区間の幹から減衰の枝を作る

warmup が終われば一定区間はどの horizon でも同じなので、1 本の幹から長さの違う
run を作れる。幹は最も長い horizon で走らせ、一定区間のうちに checkpoint を
保存する（`--save-rate`。`--keep-checkpoints` を使うなら、枝を作る checkpoint と
`.loader.json` を消される前に別の場所へ写す）。早く終える枝は、一定区間の checkpoint から短い horizon で
再開する:

```bash
# 幹: 600 superbatch。superbatch 110 などで checkpoint を保存する
nnue-train --lr-schedule wsd <recipe> --superbatches 600 \
  --lr-total-steps 3662400 --save-rate 10 --output trunk/ --net-id trunk ... layerstack

# 枝: 200 superbatch の最後の 45% で減衰する。幹の checkpoint から始める
nnue-train --lr-schedule wsd <recipe> --superbatches 200 \
  --lr-total-steps 1220800 --resume trunk/trunk-110.ckpt \
  --output branch200/ --net-id branch200 ... layerstack
```

600 superbatch の枝は幹そのもの。resume の扱い:

- `--lr-total-steps`（superbatch 単位なら `--lr-final-superbatch`）を省略すると
  checkpoint の horizon を使い、元の列をそのまま再現する。
- 異なる値は、再開位置が checkpoint の horizon と新しい horizon の両方で一定区間に
  あるとき（どちらの warmup も終わり、どちらの減衰の開始も過ぎていない）だけ
  受け付ける。判定には今の `--lr-warmup-pct` と `--lr-decay-pct` を両方に使うので、
  幹と同じ値を指定する。外れていれば最初の更新の前にエラーで止まる。
- 枝は checkpoint の隣にある `.loader.json` と一緒に普通の `--resume` で再開し、幹の
  教師の続きを読む。`--start-superbatch` と `--resume-input restart` は教師を先頭から
  読み直す。
- 枝には別の `--output` と `--net-id` を指定し、幹の checkpoint を上書きしない。

optimizer 更新単位と superbatch 単位のどちらの horizon でも同じように枝を作れる。
更新単位なら resume で batch サイズを変えても曲線を保つ。

`--lr-warmup-steps` は `one-cycle` と `wsd`（自前の warmup を持つ）を除く任意の
schedule を、最初の superbatch 内の batch 単位 warmup で追加ラップする。

`--l1-lr-mult` は FT の直後にある全結合層の重みに学習率の倍率を掛ける。
LayerStacks の両 head で L1 の共有重みも対象になる。省略時は LayerStacks では
`--dense-lr-mult`、simple では 1.0 を使う。L1 の weight decay 係数は LayerStacks
では dense の値（共有 L1 の明示的な上書きを除く）、simple では全体の値に従う。resume 時はそのコマンドラインの
倍率を使い、レシピの比較にも含める。

`--l1-shared-weight-decay` は LayerStack の全 bucket 共通の L1 重みだけの decay を上書きする。両 head で利用でき、bucket ごとの L1 重み・他層・bias には影響しない。学習率は `--l1-lr-mult`（省略時は dense の倍率）のまま。値は有限かつ非負に限り、simple では拒否する。省略時は従来の dense decay を使う。

`--adam-bias-correction` は `--optimizer adamw` 専用で、`m_hat = m / (1 - beta1^t)`、`v_hat = v / (1 - beta2^t)` を使い、`w = w * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + epsilon)` の後に既存の weight clamp を適用する。省略時は従来の補正なし AdamW。native CUDA の FT fused / 非 fused、cuda-oxide、FP16 optimizer state の各経路で同じ補正を行う。FP16 state の保存時の丸めは残る。共通 kernel に渡す step 係数とともに epsilon・decay 係数を調整し、実効 epsilon と decoupled decay の率を保つ。

resume 時もこれらの option を指定する。checkpoint は重み・moment・累積 optimizer step `t` を復元する。`--adam-bias-correction` は checkpoint に記録し、resume では同じ指定が要る (この項目の無い checkpoint は補正なしとみなす)。他の option は現在の CLI から決まる。明示した値は起動ログ・experiment の params・recipe fingerprint に記録し、省略時は項目を追加しない。

LayerStacks の学習では、`--ft-piece-lr-mult` が駒特徴の実の行（全 effect bucket を含む）に、
`--threat-lr-mult` が Threat 特徴の実の行（幅を縮めた行を含む）に適用される。Threat の倍率には
`--threat-profile` が必要。いずれも既定値は 1.0 で、schedule の学習率に
`--ft-lr-mult` を掛けた値にさらに掛ける。仮想行と PSQT の重みは FT group の
学習率を使う。weight decay の係数は FT group の値を使い、decoupled decay の強さは
各行の学習率に連動する。norm loss には schedule の学習率を使う。resume 時は
コマンドラインで倍率を指定する。

FT の重みに異なる学習率を使うには、native CUDA の融合 optimizer が必要。
この場合は PSQT と精度診断を無効にし、Threat の幅を縮める場合は 8 の倍数にする。

### Threat の升の因子（`--threat-square-factorize`）

FT factorizer と `--threat-profile` を使うと、攻め駒と受け駒の組ごとに 1 本の
threat-pair 仮想行が共有される。`--threat-square-factorize` は、実の Threat 行に
さらに 3 本の共有行を足す: 組と利く側の升ごと、組と利かれる側の升ごと、組と升の
相対位置ごと（升は Threat の index の正規化済みの升）。0 から始めて学習中だけ使い、
書き出しで実の Threat 行へ畳み込むので、ネットワークのファイルとそれを読むエンジンは
変わらない。`full` profile では `--threat-width` 列の行が 24,948 + 24,948 + 5,688 本増える。

仮想の Threat 行の学習率:

- `--threat-pair-virtual-lr-mult`（既定 1.0）は threat-pair 行の FT の学習率に掛ける。
- `--threat-square-virtual-lr-mult`（既定 0.15）は升の行の、FT の学習率 ×
  `--threat-lr-mult` に掛ける。
- `--king-relative-virtual-lr-mult` と `--king-region-virtual-lr-mult`（既定 1.0）は、
  対応する玉の因子分解の共有行に対する FT 学習率の倍率。
  raw checkpoint からの学習再開には同じ倍率が必要。

この行の元にした nnue-pytorch の学習器の階層の因子分解には組の行が無く、
利く側・利かれる側・相対位置の行は Threat の学習率 × 0.15 で学習する。これに当たるのは
`--threat-pair-virtual-lr-mult 0`（0 で初期化した組の行は 0 のまま）と升の倍率の既定値。
共有の全体の行を max(0.25, 1 − 2 × 倍率) に下げる規則は、そこでは駒の特徴に掛かるもので、
Threat の行には掛からない。

native CUDA backend・layerstack と、8 の倍数の Threat の幅 (`--threat-width`、省略時は
`--ft-out`) が必要。`--init-from`・`--no-ft-factorize`・effect bucket・`--psqt`・
`--precision-steps` とは併用できない。畳み込みは融合 optimizer の後の別の手順で行う。
checkpoint の FT の行数が増えるので、resume には同じ指定が要る。食い違いは checkpoint を
読むときに報告する。`ckpt_average` はこの checkpoint を平均するとき、升の行を本物の
Threat の行に畳み込む。

`--norm-loss` は FT の出力列ごとに、学習する FP32 重みの L2 ノルムを使う。
実の行と、駒・Threat の組・升の仮想行をそれぞれ 1 回ずつ数える。圧縮された Threat の列は
FT の前半・後半の対応する列に入る。FT factorizer が学習パラメータに適用する正則化を
升の行にも適用する。先に畳み込むと、共有重みがそれを使う実の行の数だけ集計に入る。

### 駒特徴の玉位置因子（`--king-region-factorize`）

既定では無効。駒の入力ごとに、玉が敵陣（1〜3段）と中段（4〜6段）にいる場合の
共有行を1行ずつ学習する。段は HalfKA_hm-merged と同じく、後手側を180度回転して数える。
自陣（7〜9段）では既存の全体の共有行を使う。追加行は FT グループの学習率を使い、
ネットの書き出し時に駒の実特徴行へ畳み込む。

native CUDA の LayerStack、`halfka-hm-merged`、Threat、4の倍数の FT 幅、
FT 因子分解が必要。Threat の幅が FT と同じときは、`--threat-square-factorize` か
`--ft-i8-clamp` の指定も必要。norm loss、駒と Threat の i8 制限、FT 重みの QAT、
`--threat-square-factorize` と併用できる。PSQT と FT 精度診断は対象外。
raw チェックポイントから再開する際は、このオプションの有効・無効を揃える。

### resume 時の batch サイズ変更

`--batch-size` と `--batches-per-superbatch` の積を保ちながら変更できる。checkpoint と対応する `.loader.json` を一緒に保管すること。sampling の読みかけ chunk を含め、受理済み局面の位置から新しい batch サイズで再開する。教師の同一性と入力設定の照合は続ける。batch サイズ変更によって実際の shuffle 窓の局面数（`window_records`）が変わる場合は読み位置の復元を拒否する。窓の局面数を変えない batch サイズを選ぶか、`--resume-input restart` を明示して教師の先頭から読み直す。

`--lr-total-steps` を指定した one-cycle と wsd 以外は superbatch 番号を基準とし、保存済み horizon を復元するため batch 数の変更では曲線を伸縮しない。その他の schedule option は CLI 由来なので同じ値を指定する。optimizer の moment と step 数は引き継ぎ、小さい batch では 1 superbatch あたりの更新回数が増える。batch 単位の warmup と WDL jitter は引き続き batch 数を基準とするため、局面数で見た長さは変わる。

### Horizon と resume

**horizon**（curve が終端 LR に到達する superbatch）を持つのは
`linear` / `cosine` / `exponential` 減衰（その `--lr-final-superbatch`）と、
`--lr-total-steps` を指定しない `one-cycle` と `wsd`（wsd は `--lr-final-superbatch` も
horizon に使う）。`--lr-final-superbatch` 省略時、horizon は
`--superbatches` に default するため、stateless な再構築だと `--superbatches` を
変えて resume するたびに curve が伸縮してしまう。

curve を再現可能に保つため、checkpoint は解決済 horizon を記録し `--resume` で
復元する。resume 時の horizon は次の優先順位で決まる:

1. 明示した `--lr-final-superbatch`（decay schedule と wsd）— 最優先。
2. checkpoint に保存された horizon。
3. `--superbatches` — fallback。

`--lr-total-steps` を指定しない one-cycle では、resume 時に保存した superbatch horizon が
`--superbatches` を常に上書きする。これが記録される前に書かれた checkpoint（や
horizon を持たない `step` / `constant` / `drop`）は horizon を持たず
`--superbatches` に fallback する。したがって `step` はそもそも horizon を持たない
ので、`--superbatches` に依らず resume 時に同じ curve を再現する。

## WDL lambda スケジュール

WDL lambda は net を学習させる対象を制御する。各局面には対象が 2 つある:

- **教師 score**（centipawn の評価値を loss の sigmoid / win-rate 変換に通したもの）
- **対局結果**（WDL: `0.0` 負け / `0.5` 引き分け / `1.0` 勝ち）

loss はこの 2 つを 1 つのスカラー `lambda` で blend する:

```
target = lambda * (対局結果) + (1 - lambda) * (教師 score)
```

つまり `lambda = 0` は教師評価値のみ、`lambda = 1` は対局結果のみで学習する。
blend は素の sigmoid-MSE loss でも win-rate-model loss（`--win-rate-model`）でも
同一で、両者で違うのは式の教師 score 側だけ。`lambda` の範囲は `[0.0, 1.0]`。

以下の `... simple` はフルコマンドの省略形で、simple トレーナでは常に必須の
`--win-rate-model` フラグ群を含む（[quickstart](training-quickstart.ja.md#例-1-halfkp-nnue-を学習-simple-アーキ) を参照）。

### 一定 lambda（`--wdl`）

`--wdl <value>` は `lambda` を学習全体で固定する。default は `0.0`（教師 score
のみで学習）。対局結果に常に一定の重みを混ぜたいときに上げる。

```bash
target/release/nnue-train --data <psv> --wdl 0.3 ... simple
```

### 線形 taper（`--start-wdl` / `--end-wdl`）

`--start-wdl <a> --end-wdl <b>` は `lambda` を学習を通して線形補間する: 最初の
superbatch で `a`、最後（`--superbatches`）で `b` になり、その間は superbatch
ごとに等間隔で動く。`--resume` 時は taper が再開地点の superbatch から継続する
（最初からやり直さない）。

- 2 つのフラグは必ず両方指定する。片方だけは error。
- `--wdl` とは排他（同時指定は parse 時に reject される）。

典型的な使い方は、序盤は評価値重視・終盤は結果重視にする curriculum
——序盤は密な教師 score で安定した信号を学び、徐々に疎な対局結果へ重みを移す:

```bash
target/release/nnue-train --data <psv> --start-wdl 0.0 --end-wdl 0.5 ... simple
```

この blend の線形スケジューリングは nnue-pytorch の
`start_lambda → end_lambda` taper
（[model/lambda_utils.py](https://github.com/official-stockfish/nnue-pytorch/blob/e215624/model/lambda_utils.py)）
に倣ったもの。

superbatch が 1 つだけの run（`--superbatches 1`）は補間する区間が無いため、
taper は `--start-wdl` に縮退する。

### cosine cycle（`--wdl-cycle-delta`）

`--wdl-cycle-delta <d>` は `--wdl` を base とし、half-cosine で
`base + d` まで warmup してから base まで cooldown する。warmup の長さは
`--wdl-cycle-warmup-pct`（既定 `0.25`）で指定する。`--wdl-schedule-superbatch`
を指定すると horizon を固定でき、省略時は `--superbatches` を使う。schedule は
superbatch index の関数なので、horizon の入力が変わらない限り resume 後も同じ
曲線を続ける。学習率と違い horizon は checkpoint に保存されないため、resume で
`--superbatches` を延長しうる run では `--wdl-schedule-superbatch` を明示して
曲線を固定すること。horizon が 1 superbatch だと cycle の区間が無く lambda は
base のまま。`--wdl-cycle-warmup-pct 1.0` では cooldown が無く、horizon で
base へ戻る。delta は負でもよいが、`--wdl` との和が `[0, 1]` に収まる必要がある。

### 学習時の jitter

学習時はスケジュールの WDL 重みに乱数を足して、局面ごとの重みを求められる。

```text
lambda_i = clamp(base + batch_jitter + sample_jitter_i, 0, 1)
state = D * state + batch_STD * sqrt(1 - D^2) * N(0, 1)
```

- `--wdl-jitter-sample STD` は局面ごとに独立な正規乱数を足す。
- `--wdl-jitter-batch STD` は batch 内で共通の状態を足す。定常分布の標準偏差は STD。
- `--wdl-jitter-batch-decay D` で相関を指定する。範囲は `[0, 1)`。0 なら batch ごとに独立し、0 より大きい場合は batch STD も正でなければならない。
- `--wdl-jitter-cycle` は両方の乱数項に cycle の cosine 係数を掛ける。`--wdl-cycle-delta` が必要。
- `--wdl-jitter-seed N` で乱数系列を指定する。

STD は有限かつ 0 以上。数値フラグの既定値はすべて 0 で、cycle による倍率は既定で無効。seed の指定や cycle による倍率の有効化には、どちらかの STD が正であることが必要。score のみを使う局面と `--wdl-ignore-draws` の対象は WDL 重み 0 のまま。

CPU 参照実装、cuda-oxide、native CUDA では整数ハッシュと一様乱数への変換が一致する。正規乱数には Box–Muller 法の対数と余弦の丸めによる微小な差が生じることがある。

学習時の式は Stockfish nnue-pytorch の lambda jitter に対応する。tatara の lambda は WDL の重みで、Stockfish の lambda は score の重み。Stockfish は評価時にも jitter を掛ける。tatara は run 間で validation loss を比較できるよう、validation と eval-only で jitter を掛けず、スケジュールまたは `--validation-wdl` の値を使う。

tatara は superbatch 単位で cycle の係数を決め、スケジュールの horizon に達すると係数を 0 にして jitter を消す。Stockfish の `lambda_cycle_jitter` は step 単位の係数を使い、`lambda_cycle_warmup_pct = 1.0` のときは horizon 以降も 1 のまま。

相関のある batch jitter を再開するには checkpoint と対応する `.loader.json` を一緒に保管する。`--resume-input restart` で教師の読み込みを先頭からやり直す場合も、checkpoint に対応する batch jitter の状態は復元する。状態が欠けているか、保存時の optimizer step が checkpoint と異なる場合は、警告を出して 0 から再開する。

### 引き分けと validation

`--wdl-ignore-draws` を指定すると WDL が `0.5` の局面は lambda=0 として教師
score の target を使う。他のラベルには選択した schedule を使う。
`--validation-wdl <value>` を指定すると held-out validation と eval-only の lambda を
固定でき、省略時は training schedule を使う。

`--tree-sample-eval-only` は PSV の padding byte（byte 39）の bit 1 が立つ局面を、
WDL スケジュールによらず score 項のみ（WDL 重み 0）で学習する。PSV 形式の
`--data` が必要。bit 0 の dual-label gate は独立して働く。マーク付き局面は
外部の `--test-data` と `--test-tail-positions` のどちらでも拒否する。padding の
bit 0・bit 1 以外が立つ record もエラーにする。
`--tree-sample-accept F` はこのフラグと併用し、全教師のマーク付き局面を
確率 F（0 以上 1 以下、既定値 1）で採用する。マーク付き局面には
`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、
`--mix-keep-rate` を適用しない。

## 値の記録先

実効スケジュールは run の `experiment.json` の `params` に記録される。`lr_schedule`
は解決済の LR schedule 文字列を持ち、実効 horizon も含む（resume した run では
`--superbatches` 由来の default ではなく復元された horizon が出る）。`wdl`
フィールドは常に存在し（一定 lambda の値）、線形 taper のときは追加で
`start_wdl` / `end_wdl` が記録される（taper でないときは省略）。taper 時は
scheduler が `lambda` を `start_wdl` / `end_wdl` から決めるため `wdl` の値は
使われない。`--validation-wdl` 未指定なら `test_loss` は各 superbatch の jitter なしの
WDL スケジュールを使う（[held-out validation](held-out-validation.ja.md) を参照）。
cycle run では `wdl_cycle_delta` と `wdl_cycle_warmup_pct` も記録され、
`wdl_schedule_superbatch` は明示した場合のみ記録される。`validation_wdl` は
指定時のみ、`wdl_ignore_draws` と `tree_sample_eval_only` は true の場合のみ記録される。
どちらかの jitter の標準偏差が正なら、設定を `wdl_jitter` に記録する。

### 玉周辺の補助回帰

`--king-aux-weight` は既定値 0。正の値で各視点の FT の先頭 3 列（バイアス加算後、活性化前）を固定読み出しとし、玉を外した盤で相手の利きがある隣接升の数 / 8、逃げられる隣接升の数 / 8、敵陣の盤上駒と持ち駒の宣言点 / 54 を予測する。6 出力の二乗誤差の平均に指定係数を掛け、訓練時だけ勾配を加える。追加の推論パラメータはない。

補助を有効にすると、superbatch ごとに 3 目標の重み適用前の平均二乗誤差と、その 3 値の平均を学習ログと `experiment.json` の `history[].king_aux` に記録する。

`--king-aux-stats` は既定で無効。指定すると、各 superbatch の先頭バッチで、FT の先頭 3 列の重みと対応するバイアスについて、重み適用後の補助勾配の L2 ノルムを主勾配の L2 ノルムで割った値も出力する。補助勾配は主勾配との加算や FP16 への丸めの前に測る。主勾配のノルムが 0 の場合はログに `n/a`、JSON に `null` を出す。計測時は GPU と同期する。

native LayerStack の HalfKA_hm-merged、利きバケットなし、FT 更新あり、FT 幅 3 以上が必要。`--all-optim`、`--ft-fp16-out`、`--king-features pins` と併用できる。学習を再開する際は同じ重みを指定する。

### 玉相対の駒共有行

`--king-relative-factorize` は各視点の玉を原点に、盤上駒の種類・所属と筋差・段差を共有行の添字にする。持ち駒は対象外。利用条件は `--king-region-factorize` と同じで、両者は排他。各視点で相手の玉も盤上駒として扱う。第三の駒の特徴に両玉の位置を同時に入れることはできない。再開時も同じ指定を使う。
