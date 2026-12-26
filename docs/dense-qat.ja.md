[English](dense-qat.md) | **日本語**

# Dense QAT

`layerstack --qat dense` を指定すると、LayerStack の全結合層を、推論のときと同じ整数の計算を通して学習する（quantization-aware training、QAT）。新しい学習の最初からでも、既存の raw checkpoint の続きからでも使える。`--qat off` は QAT なしの学習になる。
この option で、ネットワークの構造、整数形式の書き出し、optimizer の履歴、FT の精度の設定が変わることはない。

native CUDA の backend（Linux または Windows）が必要である。QAT を有効にすると、cuda-oxide、`oxide-parity`、`--psqt`、`--stack-shared-delta` は使えない。通常の L1 の共有重みは使える。LayerStack の head はどちらでもよい。

## どちらのモードで動くか

新しい学習の既定は `off` である。raw checkpoint には、形式の version 10 以降、実際に使ったモードが記録される。それより古い checkpoint は `off` として扱う。
再開するときに `--qat` を省略すると保存されたモードを引き継ぎ、`dense` か `off` を明示するとその指定を優先する。

実際に使ったモードは `experiment.json` の `params.qat` に記録する。明示した指定は、記録されたコマンドで確認できる。checkpoint の形式の version に対応していない trainer は、そのファイルを読まずにエラーにする。

## QAT の有無を比べる

QAT の効果を見るには、同じ checkpoint の続きを 2 通り学習する。元の checkpoint が superbatch 1200 なら、**どちらも** 1202 のような近い位置で終える。
ネットワークの構造、特徴、教師、optimizer、精度、学習率の引数は元の学習と同じにし、そのコマンドに次の指定を加える。共通の option は `layerstack` より前に書く。

```text
--resume /path/to/source.ckpt --output /path/to/control --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat off
--resume /path/to/source.ckpt --output /path/to/qat     --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat dense
```

- `--superbatches` は追加する数ではなく、終わりの superbatch の番号である。
- 学習率の設定は、両方に同じ値を明示する。horizon のある schedule では、`--lr-final-superbatch` も同じにする。
- 精度に関するフラグを、QAT と同時に変えない。
- 元の checkpoint の隣に `.loader.json` があれば、どちらも教師の読み込み位置を復元し、同じ局面を同じ順番で読む。これは decode のスレッド数が違っても変わらない。`.loader.json` がなければ、どちらも警告を出して教師を先頭から読む。

元の checkpoint は書き換えない。

## warmup

新しい LayerStack の学習で `--qat dense --qat-warmup-steps N` を指定すると、最初は QAT なしで学習する。最初の N 回の optimizer 更新では `--qat off` と同じ forward と backward を使い、その次の更新から dense QAT に切り替える。
nnue-pytorch の `fake_quant_warmup_steps` と同じく、徐々にではなく一度に切り替わる。学習率スケジュールの影響は受けない。0 を指定すると最初から QAT を使う。この option には dense QAT が必要で、Simple では使えない。

warmup で切り替わるのは、全結合層の重みと bias の量子化、量子化した活性化と出力の計算、それに対応する backward である。FT の精度の設定と、optimizer が重みを範囲内に収める処理は、warmup の前後で変わらない。重みを範囲内に収める処理は `--qat off` でも行う。

held-out の loss と accuracy は、その時点までに完了した更新回数で決まる QAT の状態を使って計算する。たとえば更新 N の後の検証では dense QAT を使う。整数形式の `.bin` を書き出すときは、warmup 中でも必ず master の重みを量子化する。そのため、`.bin` の出力は、浮動小数点で行う検証の結果と異なることがある。

warmup を指定したか checkpoint から引き継いだときは、起動時に表示し、`params.qat_warmup_steps` に記録する。この値は recipe fingerprint の計算にも使う。どちらでもなければ、項目もログも出さない。

### 再開するときの warmup

raw checkpoint には、master の重み、optimizer の更新回数、warmup の設定を保存する。学習を再開するときの扱いは次のとおり。

- warmup の option を省略すると保存値を引き継ぐ。異なる値を指定するとエラーになる。
- warmup の設定がある checkpoint を `--qat off` で再開することはできない。
- warmup の設定がない checkpoint は warmup なしとして扱い、再開するときに加えることはできない。

eval-only と rescore では、option と保存値を比べない。eval-only と `--rescore-qat-forward` は、保存された更新回数と warmup を、実際に使う QAT のモードと組み合わせる。`--qat off` のときは、起動ログ、params、recipe fingerprint に warmup を含めない。

raw checkpoint の形式の version は、warmup、FT scale、玉の共有行の倍率によって上がる。checkpoint を読むツールは、その version に対応している必要がある。

| 学習の設定 | raw checkpoint の version |
|---|---|
| 玉の共有行の学習率の倍率が 1.0 以外 | 20 |
| 上に当てはまらず、FT scale が 255（warmup の有無によらない） | 19 |
| 上に当てはまらず、FT scale が 127 で warmup あり | 18 |

## rescore でエンジンの評価と照合する

rescore は、既定では厳密な FP32 で計算する。この場合、実際に使う QAT のモードは `off` でなければならない。
レコードごとの score をエンジンの整数の評価と比べるときは、`--rescore-input` に `--rescore-qat-forward` を付け、`--resume` で raw checkpoint を読み込む。このとき `--ft-fp16`、`--ft-fp16-out`、`--tf32`、`--fp16-opt-state`、`--all-optim` は使えない。結果が学習中の検証と一致するのは、FT の forward を FP32 で計算した学習だけである。

raw checkpoint には dense QAT のモードは記録されるが、FT の重みの QAT をいつから使ったかは記録されない。学習のときと同じ `--ft-weight-qat` を指定し、`--ft-weight-qat-start-sb` を使っていた場合はそれも同じ値にする。

結果は `<入力の名前>.scores.i16.qat-forward` に書き出す。起動ログ、marker、`.meta.json` には、dense QAT と FT の重みの QAT の実際の状態を記録する。rescore の option については[学習 Quickstart](training-quickstart.ja.md#教師-pool-のリスコア-score-sidecar)を参照。

## 量子化する範囲

dense QAT の対象は、FT の出力と全結合層である。FT の内部の足し算は浮動小数点で行う。FT の重みの量子化は、別の option で指定する。

### FT の出力

- 既定の FT scale 127 では、pairwise 積の出力を 1/127 刻みに切り捨てる。
- `--ft-qa 255` では、積を取る 2 つの値をそれぞれ scale 255 で丸めて [0, 255] に収め、整数どうしで掛けてから右に 9 bit シフトする。その結果を 127 で割った値が全結合層の入力になる。書き出したネットワークには `qa=255` を記録する。

### FT の重み（`--ft-weight-qat`）

`--ft-weight-qat` を指定すると、共有行を足し込んだ後の FT の重みと bias を、選んだ FT scale で丸める。ちょうど中間の値は偶数の側に丸める。駒の重みと bias は i16 の `[-32768, 32767]`、Threat の重みは i8 の `[-127, 127]` に収め、FT scale で割る。FP16 の複製にも、この値を FP16 で保存する。

scale 255 では、`halfka-hm-merged` の fan-in 初期化で 0 以外の重みが残るので、最初の superbatch から FT の重みの QAT を使える。scale 127 では、丸めた結果がすべて 0 になることがある。そのため、最初の superbatch から丸める新しい LayerStack の学習では、`--init-ft-bias` を指定しない限り FT の bias を 0.1 から始める。
`--ft-weight-qat-start-sb N` を指定すると、superbatch `N` から丸めるようになる。N は最後の superbatch 以前にする。

### 全結合層

- L1 では、bucket ごとのパラメータと共有パラメータを f32 で足してから、書き出しのときと同じように 1 回だけ量子化する。重みは scale 64 を f64 で掛け、中間の値を 0 から遠い側に丸め、i8 の [-128, 127] に収める。bias は scale 8128 で、i32 の範囲に収める。
- forward は整数の積と和で計算する。二乗の活性化は `clamp((i64(z)*z)>>19,0,127)` で、負の入力にも同じ式を使う。通常の活性化は `clamp(z>>6,0,127)` である。出力は浮動小数点に戻して loss の計算に使う。
- L1 から出力に直接加える値は、範囲を制限せずに整数のまま足す。
- エンジンが最後に行う FV_SCALE での割り算（0 の方向への切り捨て）は、学習の forward には**含まれない**。書き出した 2 つのネットワークを比べるときは、エンジンに同じ FV_SCALE を指定する。

### 勾配

丸めには STE（straight-through estimator）を使う。活性化の範囲の制限と二乗の微分は、浮動小数点の学習の式に従う。全結合層の重みの量子化は、範囲の制限も含めて恒等写像とみなす。入力側への勾配は量子化した重みで計算する。L1 の共有パラメータと bucket ごとのパラメータには、どちらにも、足し合わせた重みに対する勾配を渡す。

FP32 の master の重みは、optimizer で更新する前と、forward や backward でエラーが起きたときに元へ戻す。raw checkpoint の保存と整数形式の書き出しは、必ず master の重みを読む。

QAT では追加のバッファと整数の kernel を使うので、QAT なしと同じ速さで学習できるとは限らない。棋力への影響も別に測る必要がある。
