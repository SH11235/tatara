[English](dense-qat.md) | **日本語**

# Dense QAT

`layerstack --qat dense` を指定すると、LayerStack の全結合層を推論時と同じ整数演算を通して学習します（quantization-aware training、QAT）。新規学習の最初からでも、既存の raw checkpoint からの再開でも使えます。`--qat off` を指定すると、QAT なしで学習します。
この option を指定しても、ネットワーク構造、整数形式の書き出し、optimizer の履歴、FT の精度設定は変わりません。

実行には native CUDA の backend（Linux または Windows）が必要です。QAT を有効にすると、cuda-oxide、`oxide-parity`、`--psqt`、`--stack-shared-delta` は使えません。通常の L1 の共有重みは使用でき、LayerStack の head はどちらでも構いません。

## 動作モードの決まり方

新規学習の既定値は `off` です。version 10 以降の raw checkpoint には、実際に使用したモードが記録されます。それより古い checkpoint は `off` として扱われます。
学習を再開する際、`--qat` を省略すると保存されたモードを引き継ぎ、`dense` または `off` を明示するとその指定が優先されます。

実際に使用したモードは `experiment.json` の `params.qat` に記録されます。明示した指定は、記録されたコマンドから確認できます。checkpoint 形式の version に対応していない trainer は、そのファイルを読み込まずにエラーになります。

## QAT の有無を比較する

QAT の効果を確認するには、同じ checkpoint から 2 通りの条件で続けて学習します。元の checkpoint が superbatch 1200 であれば、**どちらも** 1202 のように近い位置で終了させます。
ネットワーク構造、特徴、教師、optimizer、精度、学習率の引数は元の学習と同じにし、コマンドに次の指定を追加します。共通の option は `layerstack` より前に記述してください。

```text
--resume /path/to/source.ckpt --output /path/to/control --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat off
--resume /path/to/source.ckpt --output /path/to/qat     --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat dense
```

- `--superbatches` に指定するのは追加する数ではなく、終了する superbatch の番号です。
- 学習率の設定は、両方に同じ値を明示してください。horizon のある schedule では、`--lr-final-superbatch` も同じ値にします。
- 精度に関するフラグは、QAT の設定と同時に変更しないでください。
- 元の checkpoint と同じディレクトリに `.loader.json` があれば、どちらも教師の読み込み位置を復元し、同じ局面を同じ順番で読み込みます。これは decode のスレッド数が異なっていても変わりません。`.loader.json` がなければ、どちらも警告を出したうえで教師を先頭から読み込みます。

元の checkpoint は書き換えられません。

## warmup

LayerStack の新規学習で `--qat dense --qat-warmup-steps N` を指定すると、最初は QAT なしで学習を始めます。最初の N 回の optimizer 更新では `--qat off` と同じ forward と backward を使い、その次の更新から dense QAT に切り替えます。
nnue-pytorch の `fake_quant_warmup_steps` と同様に、段階的ではなく一度に切り替わります。学習率スケジュールの影響は受けません。0 を指定すると最初から QAT を使います。この option には dense QAT が必要で、Simple では使えません。

warmup の前後で切り替わるのは、全結合層の重みと bias の量子化、量子化した活性化と出力の計算、およびそれらに対応する backward です。FT の精度設定と、optimizer が重みを範囲内に収める処理は、warmup の前後で変わりません。なお、重みを範囲内に収める処理は `--qat off` でも行います。

held-out の loss と accuracy は、その時点までに完了した更新回数に応じた QAT の状態で計算します。たとえば、N 回目の更新後の検証では dense QAT を使います。整数形式の `.bin` を書き出すときは、warmup 中でも必ず master の重みを量子化します。そのため、`.bin` の出力は浮動小数点で行う検証の結果と異なることがあります。

warmup を指定した場合、または checkpoint から引き継いだ場合は、起動時に表示し、`params.qat_warmup_steps` に記録します。この値は recipe fingerprint の計算にも使います。どちらにも当てはまらない場合は、ログ出力も項目への記録も行いません。

### 学習再開時の warmup

raw checkpoint には、master の重み、optimizer の更新回数、warmup の設定が保存されます。学習を再開するときの扱いは次のとおりです。

- warmup の option を省略すると保存された値を引き継ぎます。保存値と異なる値を指定するとエラーになります。
- warmup の設定がある checkpoint を `--qat off` で再開することはできません。
- warmup の設定がない checkpoint は warmup なしとして扱われ、再開時に追加することはできません。

eval-only と rescore では、option の指定と保存値を比較しません。eval-only と `--rescore-qat-forward` では、保存された更新回数と warmup の設定を、実際に使う QAT のモードと組み合わせて使います。`--qat off` のときは、起動ログ、params、recipe fingerprint のいずれにも warmup を含めません。

raw checkpoint 形式の version は、warmup、FT scale、玉の共有行の倍率の設定によって上がります。checkpoint を読み込むツールは、その version に対応している必要があります。

| 学習の設定 | raw checkpoint の version |
|---|---|
| 玉の共有行の学習率の倍率が 1.0 以外 | 20 |
| 上に当てはまらず、FT scale が 255（warmup の有無を問わない） | 19 |
| 上に当てはまらず、FT scale が 127 で warmup あり | 18 |

## rescore でエンジンの評価と照合する

rescore は既定で厳密な FP32 計算を行います。この場合、実際に使う QAT のモードは `off` でなければなりません。
レコードごとの score をエンジンの整数評価と比較するときは、`--rescore-input` に `--rescore-qat-forward` を付け、`--resume` で raw checkpoint を読み込みます。このとき、`--ft-fp16`、`--ft-fp16-out`、`--tf32`、`--fp16-opt-state`、`--all-optim` は使えません。結果が学習中の検証と一致するのは、FT の forward を FP32 で計算した学習に限られます。

raw checkpoint には dense QAT のモードは記録されますが、FT の重みの QAT をいつから使ったかは記録されません。学習時と同じ `--ft-weight-qat` を指定し、`--ft-weight-qat-start-sb` を使っていた場合はその値も合わせてください。

結果は `<入力の名前>.scores.i16.qat-forward` に書き出されます。起動ログ、marker、`.meta.json` には、dense QAT と FT の重みの QAT の実際の状態が記録されます。rescore の option については、[学習 Quickstart](training-quickstart.ja.md#教師-pool-のリスコア-score-sidecar)を参照してください。

## 量子化する範囲

dense QAT の対象は、FT の出力と全結合層です。FT 内部の加算は浮動小数点で行います。FT の重みの量子化は別の option で指定します。

### FT の出力

- 既定の FT scale 127 では、pairwise 積の出力を 1/127 刻みに切り捨てます。
- `--ft-qa 255` を指定すると、積を取る 2 つの値をそれぞれ scale 255 で丸めて [0, 255] に収め、整数同士で掛けてから右に 9 bit シフトします。その結果を 127 で割った値が全結合層の入力になります。書き出したネットワークには `qa=255` が記録されます。

### FT の重み（`--ft-weight-qat`）

`--ft-weight-qat` を指定すると、共有行を足し込んだ後の FT の重みと bias を、選んだ FT scale で丸めます。ちょうど中間の値は偶数側に丸めます。駒の重みと bias は i16 の `[-32768, 32767]`、Threat の重みは i8 の `[-127, 127]` に収め、FT scale で割ります。FP16 の複製にも、この値を FP16 で保存します。

scale 255 では、`halfka-hm-merged` の fan-in 初期化で 0 以外の重みが残るため、最初の superbatch から FT の重みの QAT を使えます。一方、scale 127 では丸めた結果がすべて 0 になることがあります。そのため、最初の superbatch から丸める新規の LayerStack 学習では、`--init-ft-bias` を指定しない限り、FT の bias を 0.1 から始めます。
`--ft-weight-qat-start-sb N` を指定すると、superbatch `N` から丸めるようになります。N には最後の superbatch 以前の値を指定してください。

### 全結合層

- L1 では、bucket ごとのパラメータと共有パラメータを f32 で加算してから、書き出し時と同様に 1 回だけ量子化します。重みは scale 64 を f64 で掛け、中間の値を 0 から遠い側に丸めて i8 の [-128, 127] に収めます。bias は scale 8128 で i32 の範囲に収めます。
- forward は整数の積和で計算します。二乗の活性化は `clamp((i64(z)*z)>>19,0,127)` で、負の入力にも同じ式を使います。通常の活性化は `clamp(z>>6,0,127)` です。出力は浮動小数点に戻して loss の計算に使います。
- L1 から出力へ直接加える値は、範囲を制限せず整数のまま加算します。
- エンジンが最後に行う FV_SCALE での割り算（0 の方向への切り捨て）は、学習の forward には**含まれません**。書き出した 2 つのネットワークを比較するときは、エンジンに同じ FV_SCALE を指定してください。

### 勾配

丸めには STE（straight-through estimator）を使います。活性化の範囲制限と二乗の微分は、浮動小数点での学習と同じ式に従います。全結合層の重みの量子化は、範囲制限も含めて恒等写像とみなします。入力側への勾配は量子化した重みを使って計算します。L1 の共有パラメータと bucket ごとのパラメータには、どちらにも、足し合わせた重みに対する勾配を渡します。

FP32 の master の重みは、optimizer で更新する前と、forward や backward でエラーが発生したときに元の値へ戻します。raw checkpoint の保存と整数形式の書き出しでは、必ず master の重みを読み込みます。

QAT では追加のバッファと整数の kernel を使うため、QAT なしと同じ速度で学習できるとは限りません。棋力への影響も別途測定する必要があります。
