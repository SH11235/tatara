[English](precision-diagnostics.md) | **日本語**

# FT の精度診断

`--precision-steps` は、FT の重みと optimizer の moment を FP16 で保存する際、丸めによってどれだけ誤差が出ているかを調べる option です。FT の重みから無作為に選んだ要素について、指定した optimizer step の統計を出力します。native CUDA で LayerStack を学習するコマンドに、次のように追加して指定します。

```text
--precision-steps 1,2441600,7324800 --precision-samples 1024 --precision-seed 20260913
```

| option | 既定値 | 意味 |
|---|---:|---|
| `--precision-steps` | なし（無効） | 測定する optimizer step（正の整数をカンマ区切りで指定） |
| `--precision-samples` | 1024 | 調べる FT の重みの数（1〜65536） |
| `--precision-seed` | 20260913 | 要素を選ぶときの seed |

step は 1 から数えた通算番号で、raw checkpoint から復元した回数も含みます。指定した step が実際に実行されると、`[precision]` で始まる JSON が 1 行出力されます。起動時や checkpoint の読み込み時には何も出力されません。
新規に学習を始める場合、superbatch S の最後の step は S × `--batches-per-superbatch` になります。再開した学習では、保存されている optimizer step から数えます。
これらの option は `layerstack` の前にも後ろにも書けます。

## 使用条件

`--data` を指定した native CUDA の LayerStack の学習で使用できます。FT の moment は FP32 でも、倍率を掛けた FP16 でも構いません。forward 用の FP16 の複製や FT factorizer の有無も問いません。ただし、次の構成・設定とは併用できません。

- simple、および cuda-oxide または `oxide-parity` のビルド
- `--eval-only`、`--rescore-input`、`--threat-ablate`、`--threat-norm-dump`
- `--freeze-ft`
- FT より狭い `--threat-width`
- `--threat-square-factorize`、`--king-region-factorize`、`--king-relative-factorize`
- 1 より大きい `--ft-update-interval`、`--ft-i8-clamp`、`--ft-grad-gather-i8`、`--ft-dense-rows`、`--ft-lazy-moments`
- `--threat-lr-mult` など、FT の行によって異なる学習率を使う設定

診断の対象は FT の重みだけです。FT の bias、全結合層、TF32 の計算、QAT、書き出し時の量子化、FT の出力に対する勾配の保存は対象外です。FT の出力に対する勾配が FP16 の上限に達したかどうかは、`--monitor-fp16-clamps` で調べられます。

## 要素の選び方と負荷

学習で使う FT の重みの全要素（実際の行と仮想行のすべての列）から、重複なしで一様に要素を選びます。選ぶ数は、指定した数と FT の要素数のうち小さいほうです。選んだ要素は学習中ずっと変わりません。乱数の生成には棄却法を使う SplitMix64 を用いており、学習で使う乱数の状態には影響しません。

結果は、選んだ要素を `base`（実際の行）と `virtual`（factorizer の仮想行）に分けて出力します。`virtual` に入る要素は少ないことも、1 つもないこともあります。要素を選ぶ際、特徴の出現頻度は考慮しません。また、FT の幅が異なると、同じ seed でも対応する列や特徴が選ばれるとは限りません。

JSON には `scope=single_optimizer_step` が入ります。これは、件数、最大値、合計がすべてその step 単独の値であることを表しており、途中の step の値を累積したり補間したりはしません。
また、`population_elements`、`base_elements`、`ft_out`、`sample_count`、seed、精度の倍率、factorizer の有無、Lookahead の位置は、測定時の条件を表します。

この option を指定しない場合、診断用のバッファは確保されず、診断用の kernel や読み出しも実行されません。指定した場合の負荷は次のとおりです。

- 指定していない step では、通常の optimizer を使います。
- 指定した step では、通常の更新処理に保存時の値を記録する処理を加えたものを使い、選んだ要素の値も 2 回読み取ります。更新時には、FT の要素ごとに選んだ要素かどうかを二分探索で調べるため、負荷は選んだ数だけでは決まりません。なお、FT 全体を読み直す処理はありません。
- デバイスのメモリは、1 要素あたり 56 バイトと FP16 の値 1 つ分を使います。指定した step では、ホストが 1 要素あたり 52 バイトを読み取り、GPU の処理完了を待ちます。診断用のバッファを準備する際にも、CUDA context の同期が 1 回発生します。

測定する step はすべてではなく、少数に絞って指定してください。速度への影響が気になる場合は、実際に使う幅、batch サイズ、GPU で計測してください。

## moment の項目と割合の分母

`m` と `v` は、それぞれ選んだ FT の要素を 1 回保存したときの結果を表します。`old` はその step の前に保存されていた値、`candidate` は FP16 の範囲に収める前の倍率を掛けた FP32 の値、`stored` は実際に保存された値です。
FP32 で保存する場合、倍率は 1 になり、範囲の制限もありません。誤差の合計は、**倍率を掛ける前の moment の単位**で出力されます。非正規化数かどうかは、倍率を掛けた FP16 の値で判定します。

| 項目 | 意味と割合を求めるときの分母 |
|---|---|
| `samples` | このグループで調べた保存の件数 |
| `nonfinite` | old、candidate、stored のいずれかが有限でない件数。分母は `samples` |
| `finite` | 3 つとも有限である件数。有限の値に関する割合の分母に使用 |
| `input_zero`、`input_nonzero` | candidate が 0 の件数と 0 以外の件数。分母は `finite` |
| `zeroed` | 0 以外の candidate が、上限を超えずに 0 として保存された件数。分母は `input_nonzero` |
| `capped` | FP16 で保存する前に、m が ±65504、または v が +65504 を超えた件数。分母は `finite` |
| `changed_candidate` | candidate の値が old と異なる件数。分母は `finite` |
| `round_to_same` | candidate は変化したものの、上限を超えずに 0 以外の old と同じ値で保存された件数。分母は `changed_candidate` |
| `stored_zero` | 保存された値が 0 の件数。分母は `finite` |
| `stored_subnormal` | 保存された FP16 の値が 0 以外で、絶対値が 2^-14 より小さい件数。分母は `finite` |
| `uncapped_nonzero` | 有限かつ上限を超えず、0 でもない candidate の件数。相対誤差の分母に使用 |
| `uncapped_abs_error_sum`、`uncapped_abs_error_max` | 上限を超えたものを除いた絶対誤差の合計と最大値。平均の分母は `finite - capped` |
| `uncapped_relative_error_sum` | 0 と上限を超えたものを除いた abs(stored-candidate)/abs(candidate) の合計。平均の分母は `uncapped_nonzero` |
| `total_abs_error_sum` | 上限を超えたものも含めた、保存による絶対誤差の合計。平均の分母は `finite` |

分母が 0 のときは割合を計算しません。有限でない値は別に数え、誤差の合計には含めません。0 の符号は区別しません。上限を超えたかどうかは、保存後の値が上限と等しいかではなく、制限前の値で判定します。
`round_to_same` には 0 になったものと上限を超えたものを含めませんが、分母には変化した candidate をすべて含めます。表に断りがない限り、1 件が複数の項目に重複して数えられることがあります。

`input_zero` と `stored_zero` はアンダーフローの件数ではなく、その特徴が一度も現れていないことを示すものでもありません。`zeroed` で分かるのは保存時の変換で失われた値だけで、勾配の計算や FP32 の計算ですでに失われたものは分かりません。

`optimizer_gradient_nonzero` と `optimizer_gradient_nonfinite` は、optimizer が使った勾配に関する件数で、分母は `sampled_elements` です。norm loss は master の重みを直接更新するため、この勾配には含まれません。
勾配は値が打ち消し合ったり範囲を制限されたりすることもあるため、勾配が 0 でもその特徴が現れなかったとは限りません。また、特徴が過去に現れた回数は数えていません。

## master の重みと forward 用の複製

変化量の各項目には、`samples`、`finite`、`changed`、`abs_delta_sum`、`abs_delta_max` があります。`finite` は、変化の前後とも有限である要素の数です。
`changed` を `finite` で割ると変化した割合、`abs_delta_sum` を `finite` で割ると変化量の絶対値の平均になります。有限でない値を含む要素の数は `samples - finite` で求めます。値の比較では 0 の符号を区別しません。

- `master_optimizer`: FP32 の master を、optimizer による更新の直前と直後で比較します。weight decay と範囲の制限は含みますが、Lookahead は含みません。
- `master_norm_loss`: FP32 の master を、norm loss による補正の前と、optimizer による更新の前で比較します。norm loss を使わない場合は 0 になります。
- `master_end_of_step`: master を、norm loss による補正の前と、optimizer および Lookahead の終了後で比較します。
- `forward_fp16`: 実際の行の forward 用 FP16 の複製を、optimizer の前と、Lookahead および仮想行の足し込みが終わった後で比較します。factorizer を使う場合、比較対象は実際の行と仮想行を足した値であり、実際の行だけを変換した値ではありません。仮想行には forward 用の複製がないため、件数は 0 になります。FP16 の複製を使わない場合は、どちらのグループも件数が 0 になります。

master が変化しても forward 用の複製が変わらないことがありますが、FP32 の master の更新が失われたわけではありません。また、forward 用の複製の変化が実際の行と仮想行のどちらの更新によるものかは、グループの平均だけでは分かりません。なお、いずれの項目も棋力への影響を示すものではありません。
