[English](training-schedule.md) | **日本語**

# 学習スケジュール

学習中に値を変える scheduler は 2 つあり、互いに独立して動作します。

- **学習率**: `--lr-schedule` で指定します。
- **WDL lambda**: `--wdl`、`--start-wdl` / `--end-wdl`、`--wdl-cycle-delta` で指定します。

どちらも、起動のたびに CLI の引数と checkpoint から復元した状態をもとに計算し直します。
この文書では、各 scheduler の動作と `--resume` したときの扱いを説明します。あわせて、層や行ごとに学習率を変える option についても説明します。

学習の始め方は[学習クイックスタート](training-quickstart.ja.md)を参照してください。
各フラグの正確な書式・範囲・既定値は `nnue-train --help` で確認できます。

## QAT の warmup（`--qat-warmup-steps`）

LayerStack で `--qat dense --qat-warmup-steps N` を指定すると、最初の N 回の optimizer 更新は QAT なしで行われ、その次の更新から dense QAT に切り替わります。
更新回数は resume をまたいで通算され、学習率スケジュールの影響は受けません。

resume 時にこの option を省略すると、checkpoint に保存された値が引き継がれます。保存された値と異なる値を指定するとエラーになります。値が保存されていない checkpoint は、warmup なしとして扱われます。

検証には、その時点の QAT の状態が使われます。整数形式で書き出すときは、warmup 中でも必ず master の重みが量子化されます。
切り替わる範囲や、評価のみを行う resume での扱いについては、[Dense QAT](dense-qat.ja.md#warmup) を参照してください。

## 学習率スケジュール（`--lr-schedule`）

`--lr-schedule` で、学習率の変え方を次の中から選びます。

- `step`（既定）: `--lr-step` superbatch ごとに `--lr-gamma` を掛けます。
- `constant`: 最後まで `--lr` のまま変えません。
- `drop`: `--lr-step` superbatch を過ぎたところで、1 回だけ `--lr-gamma` を掛けます。
- `linear` / `cosine` / `exponential`: `--lr` から始めて、`--lr-final-superbatch` で `--lr-final` になるように下げます。その後はその値を保ちます。
- `one-cycle`: horizon の最初の `--lr-warmup-pct` で学習率を上げ、その後は cosine で下げます。
- `wsd`: warmup-stable-decay です。直線的に上げて最大値をしばらく保ち、horizon の最後の `--lr-decay-pct` を使って cosine で下げます（[後述](#warmup-stable-decaywsd)）。

### optimizer の更新回数で進める one-cycle（`--lr-total-steps`）

`--lr-schedule one-cycle --lr-total-steps N` を指定すると、`--superbatches` とは関係なく、optimizer の更新 1 回ごとに学習率のスケジュールが進みます。N には正の整数を指定します。この option を使えるのは one-cycle と wsd だけです。新規の学習で省略した場合は、superbatch 単位で進みます。

- 最初の学習率は `--lr / --lr-div-factor` になり、最後の学習率はそれを `--lr-final-div-factor` で割った値になります。
- 更新は 0 から数えます。学習率を上げる区間も下げる区間も、PyTorch と同じ half-cosine を使います。warmup は `--lr-warmup-pct * N - 1` で終わり、cooldown は `N - 1` で終わります。更新 N 以降は、更新 `N - 1` の値を保ちます。
- warmup の終了位置は丸めません。そのため、この位置が整数にならない場合は、学習率がちょうど最大値になる更新がないこともあります。warmup の割合は f32 で保持し、この計算のときに f64 に変換します。
- warmup の割合が 1.0 のときは更新 `N - 1` で最大値に達し、0 のときは cooldown から始まります。warmup 区間の長さが更新 0 でちょうど 0 になる場合は、その更新で最大値を使います。

checkpoint には、N と完了した更新回数が保存されます。resume したときの扱いは次のとおりです。

- N を省略すると保存値を使います。one-cycle では、保存値と異なる N を指定するとエラーになります（wsd では後述の条件を満たせば変更できます）。
- one-cycle と wsd 以外の schedule を指定するとエラーになります。どちらで学習したかは checkpoint に記録されないため、同じ `--lr-schedule` を指定してください。
- 更新回数の horizon を持たない checkpoint から、この方式に切り替えることはできません。
- batch サイズや 1 superbatch あたりの batch 数を変えても、保存された更新回数と学習率の曲線はそのまま引き継がれます。one-cycle の他の option には、元の学習と同じ値を指定してください。

### Warmup-stable-decay（`wsd`）

`--lr-schedule wsd` は、nnue-pytorch の学習器向けに書かれた warmup-stable-decay の scheduler と同じ計算を行います。horizon の長さを T とし、位置を 0 から数えると、次の 3 つの区間に分かれます。

- warmup: 最初の `W = max(1, floor(T * --lr-warmup-pct))` の間、`--lr / --lr-div-factor` から `--lr` まで直線的に上げます。
- 一定: 減衰を始める位置 `S = max(W, T - max(1, floor(T * --lr-decay-pct)))` まで、`--lr` を保ちます。
- 減衰: 位置 S の `--lr` から、位置 `T - 1` の `--lr / --lr-div-factor / --lr-final-div-factor` まで half-cosine で下げます。その後はその値を保ちます。

wsd では `--lr-warmup-pct` を 1.0 未満にしてください。horizon 全体が warmup になると、最大値にも減衰にも到達しないためです。

割合は、コマンドラインで指定した 10 進の値のとおりに計算します（warmup の割合は f32 の精度の範囲内です）。たとえば 0.45 なら `floor` に `T * 0.45` がそのまま渡されるため、誤差でわずかに小さい値になることはありません。

`--lr-total-steps N` を指定すると、one-cycle と同じく optimizer の更新回数が単位になります。このとき T は N、位置は完了した更新回数です。
指定しない場合は superbatch が単位になります。T は `--lr-final-superbatch`（省略時は `--superbatches`）、superbatch n の位置は n - 1 となり、horizon は減衰系の schedule と同じように保存・復元されます。

one-cycle の既定値（`--lr-warmup-pct 0.2` と `--lr-final-div-factor 1e4`）は wsd でも使われるため、必要な値を明示するとよいでしょう。次は、warmup を 5%、減衰を 45%、最後の除数を 1000 にする例です。

```bash
nnue-train --lr-schedule wsd --lr 8.75e-4 \
  --lr-warmup-pct 0.05 --lr-decay-pct 0.45 \
  --lr-div-factor 25 --lr-final-div-factor 1e3 \
  --superbatches 600 --batches-per-superbatch 6104 --lr-total-steps 3662400 \
  ... layerstack
```

#### 1 本の学習から長さの違う学習を分岐させる

warmup が終わった後の一定区間では、horizon の長さによらず学習率が同じになります。そのため、1 本の学習の途中から、長さの異なる複数の学習を分岐させることができます。

まず、最も長い horizon で元の学習を実行し、一定区間の中で checkpoint を保存します（`--save-rate`）。`--keep-checkpoints` を使う場合は、分岐に使う checkpoint とその `.loader.json` が削除される前に、別の場所へコピーしておいてください。
短い学習は、一定区間で保存した checkpoint から、短い horizon を指定して再開します。

```bash
# 元の学習: 600 superbatch。superbatch 110 などで checkpoint を保存する
nnue-train --lr-schedule wsd <recipe> --superbatches 600 \
  --lr-total-steps 3662400 --save-rate 10 --output trunk/ --net-id trunk ... layerstack

# 分岐: 元の学習の checkpoint から始め、200 superbatch の最後の 45% で減衰させる
nnue-train --lr-schedule wsd <recipe> --superbatches 200 \
  --lr-total-steps 1220800 --resume trunk/trunk-110.ckpt \
  --output branch200/ --net-id branch200 ... layerstack
```

600 superbatch の学習は、元の学習をそのまま最後まで続けたものになります。resume したときの扱いは次のとおりです。

- `--lr-total-steps`（superbatch 単位なら `--lr-final-superbatch`）を省略すると、checkpoint の horizon を使い、元の学習率の推移をそのまま再現します。
- 異なる値を指定できるのは、再開する位置が、checkpoint の horizon と新しい horizon の両方で一定区間に入っているときだけです。つまり、どちらの warmup も終わっていて、どちらの減衰の開始位置も過ぎていないことが条件になります。この判定には、どちらの horizon に対しても再開時に指定した `--lr-warmup-pct` と `--lr-decay-pct` を使うため、元の学習と同じ値を指定してください。条件を満たさない場合は、最初の更新の前にエラーで停止します。
- `.loader.json` を checkpoint の隣に置き、通常の `--resume` で再開します。こうすると、元の学習で読んでいた教師の続きから読み込みます。`--start-superbatch` や `--resume-input restart` を使うと、教師を先頭から読み直します。
- 元の学習の checkpoint を上書きしないよう、分岐ごとに別の `--output` と `--net-id` を指定してください。

horizon が optimizer の更新単位でも superbatch 単位でも、同じ方法で分岐できます。更新単位の場合は、resume 時に batch サイズを変えても学習率の曲線は変わりません。

### 最初の superbatch での warmup（`--lr-warmup-steps`）

`--lr-warmup-steps` を指定すると、選んだ schedule に加えて、最初の superbatch 内で batch 単位の warmup を行います。`one-cycle` と `wsd` は schedule 自体に warmup を持つため、同時に指定するとエラーになります。

### resume 時の batch サイズ変更

`--batch-size` と `--batches-per-superbatch` は、積が変わらない組み合わせであれば resume 時に変更できます。checkpoint と対応する `.loader.json` は一緒に保管しておいてください。
教師は、すでに学習に使った局面の続きから新しい batch サイズで読み込みます。サンプリング中の chunk を途中まで読んでいた場合も、その位置から続けます。教師ファイルと入力の設定は、元の学習と一致している必要があります。

batch サイズを変えたことで shuffle 窓の実際の局面数（`window_records`）が変わる場合は、読み込み位置を復元できずエラーになります。窓の局面数が変わらない batch サイズを選ぶか、`--resume-input restart` を指定して教師を先頭から読み直してください。

学習率は、`--lr-total-steps` を指定した one-cycle と wsd を除き、superbatch の番号で決まります。保存された horizon を復元するため、batch 数を変えても学習率の曲線は伸び縮みしません。schedule の他の option には CLI の値を使うため、元の学習と同じ値を指定してください。

optimizer の moment と更新回数は checkpoint から引き継ぎます。batch サイズを小さくすると、1 superbatch あたりの更新回数は増えます。batch 単位の warmup と WDL の batch jitter は batch 数で数えるため、局面数に換算した長さは変わることがあります。

### Horizon と resume

**horizon** は、学習率が最終値に達する superbatch を指します。horizon を持つのは次の schedule です。

- `linear` / `cosine` / `exponential`（`--lr-final-superbatch` で指定）
- `--lr-total-steps` を指定しない `one-cycle` と `wsd`（wsd は `--lr-final-superbatch` でも指定可能）

`--lr-final-superbatch` を省略すると、horizon は `--superbatches` と同じ値になります。horizon を保存しておかないと、resume 時に `--superbatches` を変えるだけで学習率の曲線が伸び縮みしてしまいます。
これを防ぐため、checkpoint には確定した horizon を記録し、`--resume` 時に復元します。resume 時の horizon は、次の優先順位で決まります。

1. 明示した `--lr-final-superbatch`（減衰系の schedule と wsd）
2. checkpoint に保存された horizon
3. `--superbatches`

`--lr-total-steps` を指定しない one-cycle では、保存された horizon が常に `--superbatches` より優先されます。horizon が記録されていない checkpoint では `--superbatches` を使います。
`step`、`constant`、`drop` には horizon がないため、`--superbatches` を変えても resume 後の学習率の曲線は変わりません。

## 層や行ごとの学習率と weight decay

この節の option は、起動するたびにコマンドラインの値が使われます。resume するときも同じ option を指定してください。明示した値は、起動ログ、`experiment.json` の `params`、recipe fingerprint に記録されます。省略した option の項目は記録されません。

`--ft-grad-keep` や `--ft-update-interval` を学習の途中で変更する方法については、[学習の高速化](training-speed.ja.md)を参照してください。

### 最初の全結合層（`--l1-lr-mult`、`--l1-shared-weight-decay`）

`--l1-lr-mult` は、FT の直後にある全結合層（L1）の重みについて、学習率に掛ける倍率を指定します。LayerStack では、どちらの head を使う場合でも L1 の共有重みが対象に含まれます。省略した場合、LayerStack では `--dense-lr-mult` が、simple では 1.0 が使われます。
L1 の weight decay の係数には、LayerStack では全結合層の値が、simple では全体の値が使われます。

`--l1-shared-weight-decay` は、LayerStack の全 bucket で共有する L1 の重みだけ、weight decay の係数を変更します。どちらの head でも使用できます。bucket ごとの L1 の重みや他の層、bias の係数は変わらず、学習率にも影響しません。
値は 0 以上の有限の数を指定します。simple では使えません。省略すると、全結合層の weight decay がそのまま使われます。

### AdamW の bias correction（`--adam-bias-correction`）

`--adam-bias-correction` は `--optimizer adamw` と組み合わせて使います。省略すると、AdamW は補正なしで動作します。指定すると次の式で更新を行い、その後、通常どおり重みを範囲内に制限します。

```text
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
w     = w * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + epsilon)
```

native CUDA（FT の融合 optimizer を含む）でも cuda-oxide でも、同じ補正を行います。optimizer state を FP16 で保持する場合にも使えますが、FP16 で保存する際の丸め誤差は残ります。kernel には補正済みの step 係数を渡し、それに合わせて epsilon と decay の係数も調整しているため、実際に効く epsilon と decoupled decay の強さは上の式のとおりになります。

checkpoint からは、重み、moment、およびそれまでの更新回数 `t` を復元します。補正の有無も checkpoint に記録されるため、resume 時には同じ指定が必要です。この項目がない checkpoint は補正なしとみなされます。

### FT の行（`--ft-piece-lr-mult`、`--threat-lr-mult`）

LayerStack の学習では、FT の行の種類ごとに学習率の倍率を指定できます。`--ft-piece-lr-mult` は、駒の特徴の実際の行（すべての effect bucket を含む）に適用されます。`--threat-lr-mult` は Threat の特徴の実際の行に適用され、幅を FT より狭くした場合も同じように機能します。
`--threat-lr-mult` を使うには `--threat-profile` が必要です。既定値はいずれも 1.0 で、schedule の学習率に `--ft-lr-mult` を掛けた値へ、さらにこの倍率を掛けます。

PSQT の重みと、FT factorizer が追加する駒の仮想行には、FT 全体の学習率を使います。それ以外の仮想行には、以降で説明する専用の倍率が用意されています。weight decay の係数はいずれの行も FT の値を使いますが、decoupled decay のため、実際の強さは各行の学習率に比例します。norm loss には schedule の学習率を使います。

FT 内で異なる学習率を使い分けるには、native CUDA の融合 optimizer が必要です。このとき、PSQT と `--precision-steps` は使えません。Threat の幅を FT より狭くする場合は、8 の倍数にしてください。

### Threat の升の因子分解（`--threat-square-factorize`）

FT factorizer と `--threat-profile` を併用すると、攻める駒と攻められる駒の組ごとに 1 本の仮想行（threat-pair 行）が共有されます。`--threat-square-factorize` を指定すると、実際の Threat の各行に対して、さらに次の 3 本の共有行が追加されます。

- 駒の組と、攻める駒のいる升ごとの行
- 駒の組と、攻められる駒のいる升ごとの行
- 駒の組と、2 つの升の相対位置ごとの行

升には、Threat の index を作成する際に正規化したものを使います。共有行は 0 で初期化して学習中だけ使用し、書き出す際に実際の Threat の行へ足し込みます。そのため、ネットワークのファイルも、それを読み込むエンジンも変わりません。`full` profile では、`--threat-width` 列の行が 24,948 + 24,948 + 5,688 本増えます。

Threat の仮想行の学習率は、次の option で指定します。

- `--threat-pair-virtual-lr-mult`（既定 1.0）: threat-pair 行に適用します。FT の学習率に掛けます。
- `--threat-square-virtual-lr-mult`（既定 0.15）: 升の行に適用します。FT の学習率に `--threat-lr-mult` を掛けた値に、さらに掛けます。

この因子分解は、nnue-pytorch の学習器にある階層的な factorizer にならった仕組みです。元の factorizer には駒の組だけの行がなく、升と相対位置の行を Threat の学習率の 0.15 倍で学習します。これと同じ条件にするには、`--threat-pair-virtual-lr-mult 0` を指定し、升の倍率は既定値のままにします（0 で初期化された threat-pair 行は 0 のまま変わりません）。なお、元の factorizer には全体で共有する行の学習率を max(0.25, 1 − 2 × 倍率) に下げる規則もありますが、これは駒の特徴に対するものであり、Threat の行には適用されません。

この機能を使うには、native CUDA の backend と layerstack サブコマンドを使用し、Threat の幅（`--threat-width`、省略時は `--ft-out`）が 8 の倍数である必要があります。`--init-from`、`--no-ft-factorize`、effect bucket、`--psqt`、`--precision-steps` とは併用できません。
共有行の足し込みは、融合 optimizer の後に別の処理として行います。

checkpoint に含まれる FT の行が増えるため、resume 時にも同じ指定が必要です。指定が一致しない場合、checkpoint の読み込み時にエラーになります。`ckpt_average` でこの checkpoint を平均すると、升の行は実際の Threat の行に足し込まれます。

`--norm-loss` は、学習対象である FP32 の重みの L2 ノルムを使い、FT の出力列ごとに正則化を行います。計算には、実際の行に加えて、駒・threat-pair・升の各仮想行を 1 回ずつ含めます。幅を狭くした Threat の列は、FT の前半と後半のうち対応する列に含めます。これは、FT factorizer の学習パラメータに対する正則化を升の行にも広げたものです。先に足し込んでから計算すると、共有する重みを、それを使う行の数だけ重複して数えてしまうことになります。

### 玉の段による駒の共有行（`--king-region-factorize`）

既定では無効です。指定すると、駒の入力ごとに 2 本の共有行を追加します。1 本は玉が敵陣（1〜3 段）にいるとき、もう 1 本は中段（4〜6 段）にいるときに使います。段の数え方は HalfKA_hm-merged と同じく、後手の玉では盤を 180 度回転させて数えます。玉が 7〜9 段にいるときは、すべての玉の位置で共有する既存の行だけを使います。
追加した行は、FT の学習率に `--king-region-virtual-lr-mult`（既定 1.0）を掛けた値で学習し、書き出す際に駒の実際の行へ足し込みます。

この機能を使うには、native CUDA の LayerStack、`halfka-hm-merged`、Threat profile、4 の倍数の FT 幅、および FT factorizer が必要です。norm loss、FT と Threat の重みの i8 制限、FT 重みの QAT、`--threat-square-factorize` とは併用できますが、effect bucket、`--psqt`、`--precision-steps` とは併用できません。
raw checkpoint から再開するときは、この option の有無と倍率を元の学習と同じにしてください。

### 玉との相対位置による駒の共有行（`--king-relative-factorize`）

`--king-relative-factorize` を指定すると、各視点の玉から見た筋と段の差が同じで、種類と持ち主も同じ盤上の駒について、1 本の行を共有します。相手の玉も盤上の駒として扱いますが、持ち駒は対象になりません。
1 本の行が表すのは玉 1 つと駒 1 つの位置関係のため、ある駒と両方の玉との位置関係を同時に表すことはできません。

学習率の倍率は `--king-relative-virtual-lr-mult`（既定 1.0）で指定します。使う条件と resume 時の扱いは `--king-region-factorize` と同じですが、この 2 つを同時に指定することはできません。

## 玉の周辺を予測する補助 loss（`--king-aux-weight`）

`--king-aux-weight`（既定 0）に正の値を指定すると、玉の周辺の状態を FT から予測する loss を学習時だけ加えます。各視点の FT の先頭 3 列（bias を足した後、活性化前の値）を、それぞれ次の値の予測に使います。

1. 玉に隣接する升のうち、相手の利きがある升の数 / 8
2. 玉に隣接する升のうち、玉が逃げられる升の数 / 8
3. 敵陣にある盤上の駒と持ち駒の宣言点 / 54

1 と 2 は、盤から玉を取り除いた状態で計算します。両視点を合わせた 6 つの出力の二乗誤差を平均し、指定した重みを掛けた loss の勾配を本来の勾配に加えます。書き出すネットワークのパラメータは増えません。

superbatch ごとに、重みを掛ける前の平均二乗誤差を 3 つの目標それぞれについて計算し、それらの平均とあわせて学習ログに表示します。同じ値は `experiment.json` の `history[].king_aux` にも記録されます。

`--king-aux-stats`（既定では無効）は、`--king-aux-weight` が正の値のときに使用できます。各 superbatch の最初の batch で、重みを掛けた補助 loss の勾配の L2 ノルムを、本来の勾配の L2 ノルムで割った値を出力します。この値は、先頭 3 列の重みと bias について別々に求めます。補助 loss の勾配は、本来の勾配に加える前、かつ FP16 に丸める前のものを計測します。本来の勾配のノルムが 0 のときは、ログに `n/a`、JSON に `null` を出力します。なお、測定時には GPU の処理完了を待ちます。

この機能は、`--data` を指定した学習で、native CUDA の LayerStack、effect bucket なしの HalfKA_hm-merged、3 以上の FT 幅を使い、FT を固定していない場合に使用できます。`--all-optim` および `--ft-fp16-out` とは併用できますが、`--ft-u8-activation` および `--ft-grad-keep-from-l1` とは併用できません。また、cargo feature の `king-features`（既定では無効）を有効にした build では、`--king-features pins` とも併用できます。学習を再開するときは、同じ重みを指定してください。

## WDL lambda スケジュール

WDL lambda は、ネットワークの学習目標を決めるパラメータです。各局面には次の 2 つの値があります。

- **教師の score**: centipawn 単位の評価値に、loss の sigmoid 変換または勝率への変換を適用した値
- **対局結果**（WDL）: 負けが `0.0`、引き分けが `0.5`、勝ちが `1.0`

loss を計算するときは、この 2 つを `lambda` の割合で混ぜた値を目標にします。

```
target = lambda * (対局結果) + (1 - lambda) * (教師の score)
```

`lambda = 0` なら教師の評価値だけ、`lambda = 1` なら対局結果だけを使って学習します。`lambda` の範囲は `[0.0, 1.0]` です。
この混ぜ方は通常の sigmoid-MSE loss でも、`--win-rate-model` を指定したときの loss でも同じです。違うのは教師の score の変換方法だけです。

以下の例にある `... simple` は、コマンドの残りを省略した表記です。simple の学習では、`--win-rate-model` に関するフラグも必ず指定してください（[Quickstart の例](training-quickstart.ja.md#例-1-halfkp-nnue-を学習-simple-アーキ)を参照）。

### 一定の lambda（`--wdl`）

`--wdl <value>` を指定すると、学習を通して同じ `lambda` を使います。既定値は `0.0` で、教師の score だけで学習します。対局結果も一定の割合で混ぜたいときは、この値を上げます。

```bash
target/release/nnue-train --data <psv> --wdl 0.3 ... simple
```

### 線形変化（`--start-wdl` / `--end-wdl`）

`--start-wdl <a> --end-wdl <b>` を指定すると、`lambda` を線形に変化させます。最初の superbatch で `a`、最後の superbatch（`--superbatches`）で `b` になり、その間は superbatch ごとに等間隔で変化します。`--resume` で再開したときは、再開時点の superbatch に対応する値から続きます。

- 2 つのフラグは必ずセットで指定します。片方だけではエラーになります。
- `--wdl` とは併用できません。

よくある使い方は、最初は評価値を重視し、後半にかけて対局結果の割合を増やす方法です。学習の初めは、どの局面にもある教師の score を使って安定して学習を進め、その後、情報量の少ない対局結果に少しずつ重みを移します。

```bash
target/release/nnue-train --data <psv> --start-wdl 0.0 --end-wdl 0.5 ... simple
```

このスケジュールは、nnue-pytorch の `start_lambda` / `end_lambda`（[model/lambda_utils.py](https://github.com/official-stockfish/nnue-pytorch/blob/e215624/model/lambda_utils.py)）にならっています。

superbatch が 1 つだけの学習（`--superbatches 1`）では変化させる区間がないため、`--start-wdl` の値をそのまま使います。

### cosine cycle（`--wdl-cycle-delta`）

`--wdl-cycle-delta <d>` を指定すると、`lambda` を `--wdl` の値から `--wdl` + d まで half-cosine で変化させ、その後再び half-cosine で `--wdl` の値に戻します。d は負の値でもかまいませんが、`--wdl` との和が `[0, 1]` に収まる必要があります。

最初の変化区間の長さは、horizon に対する割合として `--wdl-cycle-warmup-pct`（既定値 `0.25`）で指定します。`1.0` にすると徐々に戻す区間がなくなり、horizon に達した時点で `--wdl` の値に戻ります。
horizon は `--wdl-schedule-superbatch` で指定し、省略すると `--superbatches` が使われます。horizon が 1 superbatch のときは変化させる区間がないため、`lambda` は `--wdl` のまま変わりません。

各時点の値は superbatch 番号から計算されるため、horizon が同じなら resume 後も同じ曲線が続きます。ただし、学習率の horizon と異なり checkpoint には保存されません。後から `--superbatches` を増やして再開する可能性がある場合は、最初から `--wdl-schedule-superbatch` を指定しておいてください。

### 学習時の jitter

学習時には、スケジュールで決まる WDL の重みに乱数を足して、局面ごとに重みを変えることができます。

```text
lambda_i = clamp(base + batch_jitter + sample_jitter_i, 0, 1)
state = D * state + batch_STD * sqrt(1 - D^2) * N(0, 1)
```

- `--wdl-jitter-sample STD`: 局面ごとに独立した正規乱数を足します。
- `--wdl-jitter-batch STD`: 同じ batch 内で共通の値を足します。この値の定常分布の標準偏差が STD になります。
- `--wdl-jitter-batch-decay D`: 連続する batch 間の相関を `[0, 1)` の範囲で指定します。0 にすると batch ごとに独立になります。0 より大きい値を指定する場合は、`--wdl-jitter-batch` にも正の値を指定する必要があります。
- `--wdl-jitter-cycle`: 上記 2 つの乱数に、cosine cycle の係数を掛けます。指定するには `--wdl-cycle-delta` が必要です。
- `--wdl-jitter-seed N`: 使う乱数列を指定します。

標準偏差には 0 以上の有限の値を指定します。数値フラグの既定値はすべて 0 で、cycle の係数は既定では掛けません。seed と `--wdl-jitter-cycle` は、少なくとも一方の標準偏差が正のときだけ指定できます。score だけで学習する局面と、`--wdl-ignore-draws` の対象になる引き分けの局面では、WDL の重みは 0 のまま変わりません。

整数のハッシュ計算と、そこから一様乱数へ変換する処理は、CPU の参照実装、cuda-oxide、native CUDA のすべてで一致します。一方、正規乱数は Box–Muller 法で用いる対数や余弦の丸め誤差により、わずかに異なることがあります。

学習時の式は、Stockfish の nnue-pytorch にある lambda jitter に対応しています。ただし、tatara の lambda は WDL の重みであるのに対し、nnue-pytorch の lambda は score の重みです。また、nnue-pytorch は評価時にも jitter を掛けますが、tatara では複数の学習間で validation loss を比較できるように、検証と eval-only では jitter を掛けず、スケジュールの値または `--validation-wdl` の値を使います。

cycle の係数は superbatch ごとに計算し、horizon に達した後は 0 になるため、jitter もなくなります。一方、nnue-pytorch の `lambda_cycle_jitter` は step ごとに係数を計算し、`lambda_cycle_warmup_pct = 1.0` のときは horizon 以降も係数が 1 のままになります。

batch 間で相関のある jitter を resume 後も引き継ぐには、checkpoint と対応する `.loader.json` を一緒に保管してください。`--resume-input restart` で教師データを先頭から読み直す場合でも、checkpoint に対応する batch jitter の状態は復元されます。状態が残っていない場合や、保存時の optimizer の更新回数が checkpoint と一致しない場合は、警告を表示して 0 から始めます。

### 引き分けと validation

`--wdl-ignore-draws` を指定すると、WDL が `0.5` の局面では lambda を 0 とし、教師の score だけを目標にします。
`--validation-wdl <value>` を指定すると、held-out validation と eval-only で使う lambda を固定できます。省略すると、学習のスケジュールの値を使います。

`--tree-sample-eval-only` を指定すると、PSV の padding（byte 39）の bit 1 が立っている局面を、WDL スケジュールに関係なく score だけ（WDL の重み 0）で学習します。使用するには PSV 形式の `--data` が必要です。

- bit 0 はこれとは独立に、dual-label の gate として機能します。
- padding で bit 0 と bit 1 以外の bit が立っているレコードがあるとエラーになります。
- `--test-data` のファイルや `--test-tail-positions` の範囲に bit 1 が立っている局面があるとエラーになります。

このフラグと一緒に `--tree-sample-accept F` を指定すると、どの教師データのものであっても、bit 1 が立っている局面を確率 F（0 以上 1 以下、既定値 1）で採用します。これらの局面には、`--keep-rate`、`--min-ply`、`--ply-keep-curve`、`--bucket-keep-rates`、`--mix-keep-rate` は適用されません。

## 値の記録先

実際に使ったスケジュールは、`experiment.json` の `params` に記録されます。

| 項目 | 内容 |
|---|---|
| `lr_schedule` | 確定した学習率スケジュールを表す文字列です。horizon も含まれ、resume した学習では復元された horizon になります。 |
| `wdl` | 一定の lambda の値です。常に記録されます。 |
| `start_wdl` / `end_wdl` | lambda を線形に変化させるときだけ記録されます。この場合、lambda はこの 2 つの値で決まり、`wdl` の値は使われません。 |
| `wdl_cycle_delta` / `wdl_cycle_warmup_pct` | cosine cycle を使うときに記録されます。 |
| `wdl_schedule_superbatch` | 明示したときだけ記録されます。 |
| `validation_wdl` | 指定したときだけ記録されます。 |
| `wdl_ignore_draws` / `tree_sample_eval_only` | 有効にしたときだけ記録されます。 |
| `wdl_jitter` | jitter の標準偏差のどちらかが正のときに、設定が記録されます。 |

`--validation-wdl` を指定しない場合、`test_loss` は各 superbatch の jitter なしの WDL スケジュールを使って計算されます（[held-out validation](held-out-validation.ja.md) を参照）。
