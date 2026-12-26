[English](precision-diagnostics.md) | **日本語**

# FT の精度の診断

`--precision-steps` は、FT の重みと optimizer の moment を FP16 で保存するときに、丸めでどれだけ誤差が出ているかを調べる option である。FT の重みから無作為に選んだ要素について、指定した optimizer step の統計を出力する。native CUDA で LayerStack を学習するコマンドに、次のように加える。

```text
--precision-steps 1,2441600,7324800 --precision-samples 1024 --precision-seed 20260913
```

| option | 既定値 | 意味 |
|---|---:|---|
| `--precision-steps` | なし（無効） | 測定する optimizer step。カンマで区切って並べる。正の整数 |
| `--precision-samples` | 1024 | 調べる FT の重みの数。1〜65536 |
| `--precision-seed` | 20260913 | 要素を選ぶときの seed |

step は 1 から数えた通算の番号で、raw checkpoint から復元した回数も含む。指定した step を実際に実行すると、`[precision]` で始まる JSON を 1 行出力する。起動時や checkpoint を読んだときには何も出力しない。
新しい学習では、superbatch S の最後の step は S × `--batches-per-superbatch` になる。再開した学習では、保存された optimizer step から数える。
これらの option は `layerstack` の前にも後ろにも書ける。

## 使える条件

`--data` を指定した、native CUDA の LayerStack の学習で使える。FT の moment は FP32 でも、倍率を掛けた FP16 でもよい。forward 用の FP16 の複製と FT factorizer は、使っていてもいなくてもよい。次のものとは併用できない。

- simple と、cuda-oxide または `oxide-parity` のビルド
- `--eval-only`、`--rescore-input`、`--threat-ablate`、`--threat-norm-dump`
- `--freeze-ft`
- FT より狭い `--threat-width`
- `--threat-square-factorize`、`--king-region-factorize`、`--king-relative-factorize`
- 1 より大きい `--ft-update-interval`、`--ft-i8-clamp`、`--ft-grad-gather-i8`、`--ft-dense-rows`、`--ft-lazy-moments`
- `--threat-lr-mult` など、FT の行によって異なる学習率を使う設定

調べるのは FT の重みだけである。FT の bias、全結合層、TF32 の計算、QAT、書き出すときの量子化、FT の出力に対する勾配の保存は対象にならない。その勾配が FP16 の上限に達したかどうかは、`--monitor-fp16-clamps` で調べる。

## 要素の選び方と負荷

学習で使う FT の重みの全要素（実際の行と仮想行の、すべての列）から、重複なしで一様に選ぶ。選ぶ数は、指定した数と FT の要素数の小さいほうになる。選んだ要素は学習の間変わらない。乱数の生成（棄却法を使う SplitMix64）は、学習で使う乱数の状態に影響しない。

結果は、選んだ要素を `base`（実際の行）と `virtual`（factorizer の仮想行）に分けて出力する。`virtual` に入る要素は少ないことも、1 つもないこともある。特徴がどれだけよく現れるかは、選ぶときに考慮しない。FT の幅が違うと、同じ seed でも対応する列や特徴が選ばれるとは限らない。

JSON には `scope=single_optimizer_step` が入る。これは、件数、最大値、合計がすべてその step だけの値であることを表す。間の step の値を累積したり補間したりはしない。
`population_elements`、`base_elements`、`ft_out`、`sample_count`、seed、精度の倍率、factorizer の有無、Lookahead の位置は、測定したときの条件を表す。

この option を指定しなければ、診断用のバッファを確保せず、診断用の kernel や読み出しも実行しない。指定したときの負荷は次のとおり。

- 指定していない step では、通常の optimizer を使う。
- 指定した step では、同じ更新処理に、保存する瞬間の値を記録する処理を加えたものを使う。選んだ要素の値も 2 回読み取る。更新のときには、FT の要素ごとに、選んだ要素かどうかを二分探索で調べる。そのため、負荷は選んだ数だけでは決まらない。FT 全体をもう一度読む処理はない。
- デバイスのメモリは、1 要素あたり 56 バイトと、FP16 の値 1 つ分を使う。指定した step では、ホストが 1 要素あたり 52 バイトを読み、GPU の処理が終わるのを待つ。診断用のバッファを準備するときにも、CUDA context の同期を 1 回行う。

測定する step は、全部ではなく少数に絞る。速度への影響が気になる場合は、実際に使う幅、batch サイズ、GPU で測る。

## moment の項目と割合の分母

`m` と `v` は、それぞれ、選んだ FT の要素を 1 回保存したときの結果を表す。`old` はその step の前に保存されていた値、`candidate` は FP16 の範囲に収める前の、倍率を掛けた FP32 の値、`stored` は実際に保存した値である。
FP32 で保存する場合は倍率が 1 で、範囲の制限もない。誤差の合計は、**倍率を掛ける前の moment の単位**で出力する。非正規化数かどうかは、倍率を掛けた FP16 の値で判定する。

| 項目 | 意味と、割合を求めるときの分母 |
|---|---|
| `samples` | このグループで調べた保存の件数 |
| `nonfinite` | old、candidate、stored のどれかが有限でない件数。分母は `samples` |
| `finite` | 3 つとも有限の件数。有限の値についての割合の分母に使う |
| `input_zero`、`input_nonzero` | candidate が 0 の件数と、0 以外の件数。分母は `finite` |
| `zeroed` | 0 以外の candidate が、上限によらず 0 として保存された件数。分母は `input_nonzero` |
| `capped` | FP16 で保存する前に、m が ±65504、または v が +65504 を超えた件数。分母は `finite` |
| `changed_candidate` | candidate の値が old と違う件数。分母は `finite` |
| `round_to_same` | candidate は変わったが、上限によらず、0 以外の old と同じ値で保存された件数。分母は `changed_candidate` |
| `stored_zero` | 保存した値が 0 の件数。分母は `finite` |
| `stored_subnormal` | 保存した FP16 の値が 0 以外で、絶対値が 2^-14 より小さい件数。分母は `finite` |
| `uncapped_nonzero` | 有限で、上限を超えず、0 でもない candidate の件数。相対誤差の分母に使う |
| `uncapped_abs_error_sum`、`uncapped_abs_error_max` | 上限を超えたものを除いた絶対誤差の合計と最大値。平均の分母は `finite - capped` |
| `uncapped_relative_error_sum` | abs(stored-candidate)/abs(candidate) の合計。0 と、上限を超えたものを除く。平均の分母は `uncapped_nonzero` |
| `total_abs_error_sum` | 上限を超えたものも含めた、保存による絶対誤差の合計。平均の分母は `finite` |

分母が 0 のときは割合を計算しない。有限でない値は別に数え、誤差の合計には含めない。0 の符号は区別しない。上限を超えたかどうかは、保存した値が上限と等しいかどうかではなく、制限する前の値で判定する。
`round_to_same` には、0 になったものと上限を超えたものを含めないが、分母には変化した candidate をすべて含める。表で断っていない限り、1 件が複数の項目に数えられることがある。

`input_zero` と `stored_zero` はアンダーフローの件数ではなく、その特徴が一度も現れていないことを示すものでもない。`zeroed` で分かるのは、保存するときの変換で失われた値だけである。勾配の計算や FP32 の計算ですでに失われたものは分からない。

`optimizer_gradient_nonzero` と `optimizer_gradient_nonfinite` は、optimizer が使った勾配についての件数で、分母は `sampled_elements` である。norm loss は master の重みを直接変えるので、この勾配には含まれない。
値が打ち消し合ったり、範囲を制限されたりすることもあるので、勾配が 0 でも、その特徴が現れなかったとは限らない。特徴が過去に現れた回数は数えていない。

## master の重みと forward 用の複製

変化量の項目には、それぞれ `samples`、`finite`、`changed`、`abs_delta_sum`、`abs_delta_max` がある。`finite` は、変化の前も後も有限の要素の数である。
`changed` を `finite` で割ると変化した割合、`abs_delta_sum` を `finite` で割ると変化量の絶対値の平均になる。有限でない値を含む要素の数は `samples - finite` で求める。値の比較では、0 の符号を区別しない。

- `master_optimizer`: FP32 の master を、optimizer で更新する直前と直後で比べる。weight decay と範囲の制限を含み、Lookahead は含まない。
- `master_norm_loss`: FP32 の master を、norm loss の補正の前と、optimizer で更新する前で比べる。norm loss を使わなければ 0 になる。
- `master_end_of_step`: master を、norm loss の補正の前と、optimizer と Lookahead が終わった後で比べる。
- `forward_fp16`: 実際の行の forward 用 FP16 の複製を、optimizer の前と、Lookahead と仮想行の足し込みが終わった後で比べる。factorizer を使う場合は、実際の行と仮想行を足した値であり、実際の行だけを変換した値ではない。仮想行には forward 用の複製がないので、件数は 0 になる。FP16 の複製を使わない場合は、どちらのグループも件数が 0 になる。

master が変わって forward 用の複製が変わらなくても、FP32 の master の更新が失われたわけではない。forward 用の複製の変化が、実際の行と仮想行のどちらの更新によるものかは、グループの平均だけでは分からない。また、どの項目も棋力への影響を示すものではない。
