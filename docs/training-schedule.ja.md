[English](training-schedule.md) | **日本語**

# 学習スケジュール

学習中に値を変える scheduler は 2 つあり、互いに独立して動く。

- **学習率**: `--lr-schedule` で選ぶ。
- **WDL lambda**: `--wdl`、`--start-wdl` / `--end-wdl`、`--wdl-cycle-delta` で選ぶ。

どちらも、CLI の引数と checkpoint から復元した状態をもとに、起動のたびに計算し直す。
この文書では、各 scheduler の動作と `--resume` したときの扱いを説明する。層や行ごとに学習率を変える option もここで扱う。

学習の始め方は[学習 Quickstart](training-quickstart.ja.md)を参照。
各フラグの正確な書式・範囲・既定値は `nnue-train --help` で確認できる。

## QAT の warmup（`--qat-warmup-steps`）

LayerStack で `--qat dense --qat-warmup-steps N` を指定すると、最初の N 回の optimizer 更新は QAT なしで行い、その次の更新から dense QAT に切り替える。
更新回数は resume をまたいで通算し、学習率スケジュールの影響は受けない。

resume でこの option を省略すると、checkpoint に保存された値を引き継ぐ。保存値と異なる値を指定するとエラーになる。値が保存されていない checkpoint は、warmup なしとして扱う。

検証には、その時点の QAT の状態を使う。整数形式で書き出すときは、warmup 中でも必ず master の重みを量子化する。
切り替わる範囲と、評価だけを行う resume での扱いは [Dense QAT](dense-qat.ja.md#warmup) を参照。

## 学習率スケジュール（`--lr-schedule`）

`--lr-schedule` で、学習率の変え方を次の中から選ぶ。

- `step`（既定）: `--lr-step` superbatch ごとに `--lr-gamma` を掛ける。
- `constant`: 最後まで `--lr` のまま変えない。
- `drop`: `--lr-step` superbatch が過ぎたところで、1 回だけ `--lr-gamma` を掛ける。
- `linear` / `cosine` / `exponential`: `--lr` から始めて、`--lr-final-superbatch` で `--lr-final` になるように下げる。その後は値を保つ。
- `one-cycle`: horizon の最初の `--lr-warmup-pct` で学習率を上げ、その後は cosine で下げる。
- `wsd`: warmup-stable-decay。直線で上げ、最大値をしばらく保ち、horizon の最後の `--lr-decay-pct` を使って cosine で下げる（[後述](#warmup-stable-decaywsd)）。

### optimizer の更新回数で進める one-cycle（`--lr-total-steps`）

`--lr-schedule one-cycle --lr-total-steps N` を指定すると、`--superbatches` とは関係なく、optimizer を 1 回更新するごとに学習率が進む。N は正の整数で、この option を使えるのは one-cycle と wsd だけである。新規の学習で省略すると、superbatch 単位で進む。

- 最初の学習率は `--lr / --lr-div-factor`、最後の学習率は、最初の学習率を `--lr-final-div-factor` で割った値になる。
- 更新は 0 から数える。上げる区間も下げる区間も、PyTorch と同じ half-cosine を使う。warmup は `--lr-warmup-pct * N - 1` で終わり、cooldown は `N - 1` で終わる。更新 N 以降は、更新 `N - 1` の値を保つ。
- warmup の終わりの位置は丸めない。そのため、この位置が整数にならない場合は、学習率がちょうど最大値になる更新がないこともある。warmup の割合は f32 で保持し、この計算のときに f64 に変換する。
- warmup の割合が 1.0 のときは、更新 `N - 1` で最大値に達する。0 のときは cooldown から始まる。warmup の区間の長さが更新 0 でちょうど 0 になる場合、その更新では最大値を使う。

checkpoint には、N と完了した更新回数を保存する。resume したときの扱いは次のとおり。

- N を省略すると保存値を使う。one-cycle では、保存値と異なる N を指定するとエラーになる（wsd では後述の条件を満たせば変更できる）。
- one-cycle と wsd 以外の schedule を指定するとエラーになる。どちらで学習したかは checkpoint に記録されないので、同じ `--lr-schedule` を指定すること。
- 更新回数の horizon を持たない checkpoint から、この方式に切り替えることはできない。
- batch サイズや 1 superbatch あたりの batch 数を変えても、保存された更新回数と学習率の曲線はそのまま続く。one-cycle の他の option は、元の学習と同じ値を指定する。

### Warmup-stable-decay（`wsd`）

`--lr-schedule wsd` は、nnue-pytorch の学習器向けに書かれた warmup-stable-decay の scheduler と同じ計算をする。horizon の長さを T とし、位置を 0 から数えると、次の 3 つの区間に分かれる。

- warmup: 最初の `W = max(1, floor(T * --lr-warmup-pct))` の間、`--lr / --lr-div-factor` から `--lr` まで直線で上げる。
- 一定: 減衰を始める位置 `S = max(W, T - max(1, floor(T * --lr-decay-pct)))` まで、`--lr` を保つ。
- 減衰: 位置 S の `--lr` から、位置 `T - 1` の `--lr / --lr-div-factor / --lr-final-div-factor` まで half-cosine で下げる。その後は値を保つ。

wsd では `--lr-warmup-pct` を 1.0 未満にする。horizon 全体が warmup になると、最大値にも減衰にも到達しないためである。

割合は、コマンドラインに書いた 10 進の値のとおりに計算する（warmup の割合は f32 の精度の範囲で）。たとえば 0.45 なら `floor` に `T * 0.45` がそのまま渡り、誤差でわずかに小さい値になることはない。

`--lr-total-steps N` を指定すると、one-cycle と同じく optimizer の更新が単位になる。このとき T は N、位置は完了した更新回数である。
指定しなければ superbatch が単位になる。T は `--lr-final-superbatch`（省略時は `--superbatches`）、superbatch n の位置は n - 1 で、horizon は減衰系の schedule と同じように保存・復元する。

one-cycle の既定値（`--lr-warmup-pct 0.2` と `--lr-final-div-factor 1e4`）は wsd でも使われるので、必要な値を明示するとよい。次は、warmup を 5%、減衰を 45%、最後の除数を 1000 にする例である。

```bash
nnue-train --lr-schedule wsd --lr 8.75e-4 \
  --lr-warmup-pct 0.05 --lr-decay-pct 0.45 \
  --lr-div-factor 25 --lr-final-div-factor 1e3 \
  --superbatches 600 --batches-per-superbatch 6104 --lr-total-steps 3662400 \
  ... layerstack
```

#### 1 本の学習から長さの違う学習を分岐させる

warmup が終わった後の一定の区間は、horizon の長さによらず同じ学習率になる。そのため、1 本の学習の途中から、長さの違う複数の学習を分岐させられる。

まず、最も長い horizon で元の学習を走らせ、一定の区間で checkpoint を保存する（`--save-rate`）。`--keep-checkpoints` を使う場合は、分岐に使う checkpoint とその `.loader.json` が削除される前に、別の場所へコピーしておく。
短い学習は、一定の区間の checkpoint から、短い horizon を指定して再開する。

```bash
# 元の学習: 600 superbatch。superbatch 110 などで checkpoint を保存する
nnue-train --lr-schedule wsd <recipe> --superbatches 600 \
  --lr-total-steps 3662400 --save-rate 10 --output trunk/ --net-id trunk ... layerstack

# 分岐: 元の学習の checkpoint から始め、200 superbatch の最後の 45% で減衰させる
nnue-train --lr-schedule wsd <recipe> --superbatches 200 \
  --lr-total-steps 1220800 --resume trunk/trunk-110.ckpt \
  --output branch200/ --net-id branch200 ... layerstack
```

600 superbatch の学習は、元の学習をそのまま最後まで続けたものになる。resume したときの扱いは次のとおり。

- `--lr-total-steps`（superbatch 単位なら `--lr-final-superbatch`）を省略すると、checkpoint の horizon を使い、元の学習率の推移をそのまま再現する。
- 異なる値を指定できるのは、再開する位置が、checkpoint の horizon でも新しい horizon でも一定の区間に入っているときだけである。つまり、どちらの warmup も終わっていて、どちらの減衰の開始位置も過ぎていないことが条件になる。判定には、どちらの horizon にも再開時に指定した `--lr-warmup-pct` と `--lr-decay-pct` を使うので、元の学習と同じ値を指定する。条件を満たさなければ、最初の更新の前にエラーで止まる。
- `.loader.json` を checkpoint の隣に置き、通常の `--resume` で再開する。こうすると、元の学習が読んでいた教師の続きから読む。`--start-superbatch` や `--resume-input restart` を使うと、教師を先頭から読み直す。
- 元の学習の checkpoint を上書きしないように、分岐ごとに別の `--output` と `--net-id` を指定する。

horizon が optimizer の更新単位でも superbatch 単位でも、同じ方法で分岐できる。更新単位の場合は、resume で batch サイズを変えても曲線が変わらない。

### 最初の superbatch での warmup（`--lr-warmup-steps`）

`--lr-warmup-steps` を指定すると、選んだ schedule に加えて、最初の superbatch の中で batch 単位の warmup を行う。`one-cycle` と `wsd` には schedule 自体に warmup があるため、同時に指定するとエラーになる。

### resume 時の batch サイズ変更

`--batch-size` と `--batches-per-superbatch` は、積が変わらない組み合わせであれば resume のときに変更できる。checkpoint と、対応する `.loader.json` は一緒に保管しておく。
教師は、すでに学習に使った局面の続きから、新しい batch サイズで読む。サンプリング中の chunk を途中まで読んでいた場合も、その位置から続ける。教師ファイルと入力の設定は、元の学習と一致している必要がある。

batch サイズを変えたことで shuffle 窓の実際の局面数（`window_records`）が変わる場合は、読み込み位置を復元できずエラーになる。窓の局面数が変わらない batch サイズを選ぶか、`--resume-input restart` を指定して教師を先頭から読み直す。

学習率は、`--lr-total-steps` を指定した one-cycle と wsd を除き、superbatch の番号で決まる。保存された horizon を復元するので、batch 数を変えても曲線は伸び縮みしない。schedule の他の option は CLI の値を使うため、元の学習と同じ値を指定する。

optimizer の moment と更新回数は checkpoint から引き継ぐ。batch を小さくすると、1 superbatch あたりの更新回数は増える。batch 単位の warmup と WDL の batch jitter は batch 数で数えるので、局面数に換算した長さは変わることがある。

### Horizon と resume

**horizon** は、学習率が最終値に達する superbatch を指す。horizon を持つのは次の schedule である。

- `linear` / `cosine` / `exponential`（`--lr-final-superbatch` で指定する）
- `--lr-total-steps` を指定しない `one-cycle` と `wsd`（wsd は `--lr-final-superbatch` でも指定できる）

`--lr-final-superbatch` を省略すると、horizon は `--superbatches` と同じになる。horizon を保存しなければ、resume のときに `--superbatches` を変えるだけで曲線が伸び縮みしてしまう。
これを防ぐため、checkpoint には確定した horizon を記録し、`--resume` で復元する。resume のときの horizon は、次の優先順位で決まる。

1. 明示した `--lr-final-superbatch`（減衰系の schedule と wsd）
2. checkpoint に保存された horizon
3. `--superbatches`

`--lr-total-steps` を指定しない one-cycle では、保存された horizon が常に `--superbatches` より優先される。horizon が記録されていない checkpoint では `--superbatches` を使う。
`step`、`constant`、`drop` には horizon がないので、`--superbatches` を変えても resume 後の曲線は変わらない。

## 層や行ごとの学習率と weight decay

この節の option は、起動のたびにコマンドラインの値を使う。resume するときも同じ option を指定すること。明示した値は起動ログ、`experiment.json` の `params`、recipe fingerprint に記録する。省略した option の項目は記録しない。

`--ft-grad-keep` や `--ft-update-interval` を学習の途中で変える方法は、[学習の高速化](training-speed.ja.md)を参照。

### 最初の全結合層（`--l1-lr-mult`、`--l1-shared-weight-decay`）

`--l1-lr-mult` は、FT の直後にある全結合層（L1）の重みの学習率に掛ける倍率である。LayerStack では、どちらの head でも L1 の共有重みを含む。省略すると、LayerStack では `--dense-lr-mult`、simple では 1.0 を使う。
L1 の weight decay の係数は、LayerStack では全結合層の値、simple では全体の値を使う。

`--l1-shared-weight-decay` は、LayerStack の全 bucket で共有する L1 の重みについてだけ、weight decay の係数を変える。どちらの head でも使える。bucket ごとの L1 の重み、他の層、bias の係数は変わらず、学習率にも影響しない。
値は 0 以上の有限の数で、simple では使えない。省略すると、全結合層の weight decay をそのまま使う。

### AdamW の bias correction（`--adam-bias-correction`）

`--adam-bias-correction` は `--optimizer adamw` と組み合わせて使う。省略すると、AdamW は補正なしで動く。指定すると次の式で更新し、その後に通常どおり重みを範囲内に制限する。

```text
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
w     = w * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + epsilon)
```

native CUDA（FT の融合 optimizer を含む）でも cuda-oxide でも、同じ補正を行う。optimizer state を FP16 で持つ場合にも使えるが、FP16 で保存するときの丸め誤差は残る。kernel には補正済みの step 係数を渡し、それに合わせて epsilon と decay の係数も調整するので、実際に効く epsilon と decoupled decay の強さは上の式のとおりになる。

checkpoint からは、重み、moment、それまでの更新回数 `t` を復元する。補正の有無も checkpoint に記録し、resume では同じ指定が必要になる。この項目がない checkpoint は補正なしとみなす。

### FT の行（`--ft-piece-lr-mult`、`--threat-lr-mult`）

LayerStack の学習では、FT の行の種類ごとに学習率の倍率を指定できる。`--ft-piece-lr-mult` は、駒の特徴の実際の行（すべての effect bucket を含む）に掛かる。`--threat-lr-mult` は、Threat の特徴の実際の行に掛かり、FT より幅を狭くした場合も同じように働く。
`--threat-lr-mult` には `--threat-profile` が必要である。既定値はどちらも 1.0 で、schedule の学習率に `--ft-lr-mult` を掛けた値に、さらに掛ける。

PSQT の重みと、FT factorizer が加える駒の仮想行には、FT 全体の学習率を使う。それ以外の仮想行には、以下で説明する専用の倍率がある。weight decay の係数はどの行も FT の値を使うが、decoupled decay なので、実際の強さは行の学習率に比例する。norm loss には schedule の学習率を使う。

FT の中で異なる学習率を使うには、native CUDA の融合 optimizer が必要になる。このとき PSQT と `--precision-steps` は使えない。Threat の幅を FT より狭くする場合は、8 の倍数にする。

### Threat の升の因子（`--threat-square-factorize`）

FT factorizer と `--threat-profile` を使うと、攻める駒と攻められる駒の組ごとに、1 本の仮想行（threat-pair 行）を共有する。`--threat-square-factorize` を指定すると、実際の Threat の行それぞれに、さらに次の 3 本の共有行を加える。

- 駒の組と、攻める駒のいる升ごとの行
- 駒の組と、攻められる駒のいる升ごとの行
- 駒の組と、2 つの升の相対位置ごとの行

升は、Threat の index を作るときの正規化を済ませたものを使う。共有行は 0 から始めて学習中だけ使い、書き出すときに実際の Threat の行に足し込む。そのため、ネットワークのファイルも、それを読むエンジンも変わらない。`full` profile では、`--threat-width` 列の行が 24,948 + 24,948 + 5,688 本増える。

Threat の仮想行の学習率は次の option で決める。

- `--threat-pair-virtual-lr-mult`（既定 1.0）: threat-pair 行に使う。FT の学習率に掛ける。
- `--threat-square-virtual-lr-mult`（既定 0.15）: 升の行に使う。FT の学習率に `--threat-lr-mult` を掛けた値に、さらに掛ける。

この因子分解は、nnue-pytorch の学習器にある階層的な factorizer にならったものである。元の factorizer には駒の組だけの行がなく、升と相対位置の行を Threat の学習率の 0.15 倍で学習する。同じ条件にするには、`--threat-pair-virtual-lr-mult 0` を指定し、升の倍率は既定値のままにする（0 で初期化した threat-pair 行は 0 のまま変わらない）。元の factorizer には、全体で共有する行の学習率を max(0.25, 1 − 2 × 倍率) に下げる規則もあるが、これは駒の特徴に対するもので、Threat の行には使われない。

使うには、native CUDA の backend、layerstack サブコマンド、8 の倍数の Threat の幅（`--threat-width`、省略時は `--ft-out`）が必要である。`--init-from`、`--no-ft-factorize`、effect bucket、`--psqt`、`--precision-steps` とは併用できない。
共有行の足し込みは、融合 optimizer の後に別の処理として行う。

checkpoint の FT の行が増えるため、resume では同じ指定が必要になる。指定が合わなければ、checkpoint を読むときにエラーになる。`ckpt_average` でこの checkpoint を平均すると、升の行は実際の Threat の行に足し込まれる。

`--norm-loss` は、学習する FP32 の重みの L2 ノルムを使って、FT の出力の列ごとに正則化する。計算には、実際の行と、駒・threat-pair・升の仮想行を 1 回ずつ含める。幅を狭くした Threat の列は、FT の前半と後半のうち対応する列に含める。これは、FT factorizer の学習パラメータに対する正則化を升の行にも広げたものである。先に足し込んでから計算すると、共有する重みを、それを使う行の数だけ重複して数えることになる。

### 玉の段による駒の因子（`--king-region-factorize`）

既定では無効。指定すると、駒の入力ごとに 2 本の共有行を加える。1 本は玉が敵陣（1〜3 段）にいるとき、もう 1 本は中段（4〜6 段）にいるときに使う。段は HalfKA_hm-merged と同じく、後手の玉では盤を 180 度回して数える。玉が 7〜9 段にいるときは、すべての玉の位置で共有する既存の行だけを使う。
加えた行は、FT の学習率に `--king-region-virtual-lr-mult`（既定 1.0）を掛けた値で学習し、書き出すときに駒の実際の行に足し込む。

使うには、native CUDA の LayerStack、`halfka-hm-merged`、Threat profile、4 の倍数の FT 幅、FT factorizer が必要である。norm loss、FT と Threat の重みの i8 制限、FT 重みの QAT、`--threat-square-factorize` とは併用できる。effect bucket、`--psqt`、`--precision-steps` とは併用できない。
raw checkpoint から再開するときは、この option の有無と倍率を元の学習と同じにする。

### 玉との相対位置による駒の共有行（`--king-relative-factorize`）

`--king-relative-factorize` は、各視点の玉から見た筋と段の差が同じで、種類と持ち主も同じ盤上の駒について、1 本の行を共有する。相手の玉も盤上の駒として扱う。持ち駒は対象にならない。
1 本の行が表すのは玉 1 つと駒 1 つの位置関係なので、ある駒と両方の玉との位置関係を同時に表すことはできない。

学習率の倍率は `--king-relative-virtual-lr-mult`（既定 1.0）で指定する。使う条件と resume 時の扱いは `--king-region-factorize` と同じで、この 2 つを同時に指定することはできない。

## 玉の周辺を予測する補助 loss（`--king-aux-weight`）

`--king-aux-weight`（既定 0）を正の値にすると、玉の周辺の状態を FT から予測する loss を、学習のときだけ加える。各視点の FT の先頭 3 列（bias を足した後、活性化の前の値）を、それぞれ次の値の予測として使う。

1. 玉に隣接する升のうち、相手の利きがある升の数 / 8
2. 玉に隣接する升のうち、玉が逃げられる升の数 / 8
3. 敵陣にある盤上の駒と持ち駒の宣言点 / 54

1 と 2 は、盤から玉を取り除いた状態で計算する。両視点を合わせた 6 つの出力の二乗誤差を平均し、指定した重みを掛けた loss の勾配を、本来の勾配に加える。書き出すネットワークのパラメータは増えない。

superbatch ごとに、重みを掛ける前の平均二乗誤差を 3 つの目標それぞれについて求め、その平均とともに学習ログに表示する。同じ値を `experiment.json` の `history[].king_aux` にも記録する。

`--king-aux-stats`（既定では無効）は、`--king-aux-weight` が正のときに使える。各 superbatch の最初の batch で、重みを掛けた補助 loss の勾配の L2 ノルムを、本来の勾配の L2 ノルムで割った値を出力する。値は、先頭 3 列の重みと bias について別々に求める。補助 loss の勾配は、本来の勾配に加える前、FP16 に丸める前のものを測る。本来の勾配のノルムが 0 のときは、ログに `n/a`、JSON に `null` を出す。測定のときは GPU の処理の完了を待つ。

使うには、`--data` を指定した学習で、native CUDA の LayerStack、effect bucket なしの HalfKA_hm-merged、3 以上の FT 幅であることが必要で、FT を固定していないことも条件になる。`--all-optim`、`--ft-fp16-out` と併用できる。cargo feature の `king-features`（既定では無効）を有効にした build では、`--king-features pins` とも併用できる。学習を再開するときは、同じ重みを指定する。

## WDL lambda スケジュール

WDL lambda は、ネットワークを何に近づけるかを決める。各局面には次の 2 つの値がある。

- **教師の score**: centipawn 単位の評価値を、loss の sigmoid または勝率の変換に通した値
- **対局結果**（WDL）: 負けが `0.0`、引き分けが `0.5`、勝ちが `1.0`

loss の計算では、この 2 つを `lambda` の割合で混ぜた値を目標にする。

```
target = lambda * (対局結果) + (1 - lambda) * (教師の score)
```

`lambda = 0` なら教師の評価値だけ、`lambda = 1` なら対局結果だけで学習する。`lambda` の範囲は `[0.0, 1.0]` である。
混ぜ方は、通常の sigmoid-MSE loss でも、`--win-rate-model` を指定したときの loss でも同じで、違うのは教師の score の変換だけである。

以下の例の `... simple` は、コマンドの残りを省略したものである。simple の学習では、`--win-rate-model` に関するフラグも必ず指定する（[Quickstart の例](training-quickstart.ja.md#例-1-halfkp-nnue-を学習-simple-アーキ)を参照）。

### 一定の lambda（`--wdl`）

`--wdl <value>` を指定すると、学習の間ずっと同じ `lambda` を使う。既定値は `0.0` で、教師の score だけで学習する。対局結果も一定の割合で混ぜたいときに値を上げる。

```bash
target/release/nnue-train --data <psv> --wdl 0.3 ... simple
```

### 直線での変化（`--start-wdl` / `--end-wdl`）

`--start-wdl <a> --end-wdl <b>` を指定すると、`lambda` を直線で変化させる。最初の superbatch では `a`、最後の superbatch（`--superbatches`）では `b` になり、その間は superbatch ごとに同じ幅で変わる。`--resume` したときは、再開した superbatch の値から続ける。

- 2 つのフラグは必ず一緒に指定する。片方だけではエラーになる。
- `--wdl` とは同時に指定できない。

よくある使い方は、最初は評価値を重視し、後半で対局結果の割合を増やす方法である。学習の初めは、どの局面にもある教師の score を使って安定して学習し、その後、情報の少ない対局結果に少しずつ重みを移す。

```bash
target/release/nnue-train --data <psv> --start-wdl 0.0 --end-wdl 0.5 ... simple
```

この変化のさせ方は、nnue-pytorch の `start_lambda` / `end_lambda`（[model/lambda_utils.py](https://github.com/official-stockfish/nnue-pytorch/blob/e215624/model/lambda_utils.py)）にならっている。

superbatch が 1 つだけの学習（`--superbatches 1`）では変化させる区間がないので、`--start-wdl` の値を使う。

### cosine cycle（`--wdl-cycle-delta`）

`--wdl-cycle-delta <d>` を指定すると、`lambda` を `--wdl` の値から `--wdl` + d まで half-cosine で変化させ、その後、half-cosine で `--wdl` の値に戻す。d は負でもよいが、`--wdl` との和が `[0, 1]` に収まる必要がある。

最初の変化に使う長さは、horizon に対する割合として `--wdl-cycle-warmup-pct`（既定 `0.25`）で指定する。`1.0` にすると徐々に戻す区間がなくなり、horizon に達したところで `--wdl` の値に戻る。
horizon は `--wdl-schedule-superbatch` で指定し、省略すると `--superbatches` を使う。horizon が 1 superbatch のときは変化させる区間がないので、`lambda` は `--wdl` のまま変わらない。

値は superbatch の番号から計算するので、horizon が同じなら resume の後も同じ曲線が続く。ただし、学習率の horizon と違って checkpoint には保存しない。後で `--superbatches` を増やして再開する可能性がある場合は、最初から `--wdl-schedule-superbatch` を指定しておくこと。

### 学習時の jitter

学習のときは、スケジュールで決まる WDL の重みに乱数を足し、局面ごとに重みを変えられる。

```text
lambda_i = clamp(base + batch_jitter + sample_jitter_i, 0, 1)
state = D * state + batch_STD * sqrt(1 - D^2) * N(0, 1)
```

- `--wdl-jitter-sample STD`: 局面ごとに独立した正規乱数を足す。
- `--wdl-jitter-batch STD`: batch の中で共通の値を足す。この値の定常分布の標準偏差が STD になる。
- `--wdl-jitter-batch-decay D`: 続く batch の間の相関を `[0, 1)` の範囲で指定する。0 なら batch ごとに独立になる。0 より大きくする場合は、`--wdl-jitter-batch` も正の値にする。
- `--wdl-jitter-cycle`: 上の 2 つの乱数に、cosine cycle の係数を掛ける。`--wdl-cycle-delta` が必要になる。
- `--wdl-jitter-seed N`: 乱数列を選ぶ。

標準偏差は 0 以上の有限の数で指定する。数値のフラグの既定値はすべて 0 で、cycle の係数は既定では掛けない。seed と `--wdl-jitter-cycle` は、少なくとも一方の標準偏差が正のときだけ指定できる。score だけで学習する局面と、`--wdl-ignore-draws` の対象になる引き分けの局面では、WDL の重みは 0 のまま変わらない。

整数のハッシュと、そこから一様乱数を作る変換は、CPU の参照実装、cuda-oxide、native CUDA で一致する。正規乱数は、Box–Muller 法の対数と余弦の丸めにより、わずかに異なることがある。

学習時の式は、Stockfish の nnue-pytorch にある lambda jitter に対応する。ただし、tatara の lambda は WDL の重みであるのに対し、nnue-pytorch の lambda は score の重みである。nnue-pytorch は評価のときにも jitter を掛ける。tatara は、学習どうしで validation loss を比べられるように、検証と eval-only では jitter を掛けず、スケジュールの値か `--validation-wdl` の値を使う。

cycle の係数は superbatch ごとに計算し、horizon に達した後は 0 になるので、jitter もなくなる。nnue-pytorch の `lambda_cycle_jitter` は step ごとに係数を計算し、`lambda_cycle_warmup_pct = 1.0` のときは horizon 以降も係数が 1 のままになる。

batch の間で相関のある jitter を resume 後も続けるには、checkpoint と対応する `.loader.json` を一緒に保管する。`--resume-input restart` で教師を先頭から読み直す場合も、checkpoint に対応する batch jitter の状態は復元する。状態が残っていない場合や、保存されたときの optimizer の更新回数が checkpoint と違う場合は、警告を表示して 0 から始める。

### 引き分けと validation

`--wdl-ignore-draws` を指定すると、WDL が `0.5` の局面では lambda を 0 とし、教師の score だけを目標にする。
`--validation-wdl <value>` を指定すると、held-out validation と eval-only で使う lambda を固定できる。省略すると、学習のスケジュールの値を使う。

`--tree-sample-eval-only` は、PSV の padding（byte 39）の bit 1 が立っている局面を、WDL スケジュールに関係なく score だけで（WDL の重み 0 で）学習する。PSV 形式の `--data` が必要である。

- bit 0 はこれとは独立に、dual-label の gate として働く。
- bit 0 と bit 1 以外の padding の bit が立っているレコードがあるとエラーになる。
- `--test-data` のファイルや `--test-tail-positions` の範囲に bit 1 の立った局面があるとエラーになる。

このフラグと一緒に `--tree-sample-accept F` を指定すると、どの教師のものでも、bit 1 の立った局面を確率 F（0 以上 1 以下、既定値 1）で採用する。この局面には、`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、`--mix-keep-rate` は適用しない。

## 値の記録先

実際に使ったスケジュールは、`experiment.json` の `params` に記録する。

| 項目 | 内容 |
|---|---|
| `lr_schedule` | 確定した学習率スケジュールを表す文字列。horizon も含み、resume した学習では復元した horizon になる |
| `wdl` | 一定の lambda の値。常に記録する |
| `start_wdl` / `end_wdl` | lambda を直線で変えるときだけ記録する。このとき lambda はこの 2 つの値で決まり、`wdl` の値は使わない |
| `wdl_cycle_delta` / `wdl_cycle_warmup_pct` | cosine cycle を使うときに記録する |
| `wdl_schedule_superbatch` | 明示したときだけ記録する |
| `validation_wdl` | 指定したときだけ記録する |
| `wdl_ignore_draws` / `tree_sample_eval_only` | 有効にしたときだけ記録する |
| `wdl_jitter` | jitter の標準偏差のどちらかが正のときに、設定を記録する |

`--validation-wdl` を指定しなければ、`test_loss` は各 superbatch の jitter なしの WDL スケジュールを使って計算する（[held-out validation](held-out-validation.ja.md) を参照）。
