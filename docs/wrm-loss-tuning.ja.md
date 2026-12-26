[English](wrm-loss-tuning.md) | **日本語**

# WRM loss のチューニング

`--win-rate-model` を指定すると、WRM（win-rate-model）loss で学習します。この loss では、教師の score とネットワークの出力をどちらも勝率に変換し、その差の二乗を小さくします。
ネットワークの出力が `cp / 600` に収束して量子化の形式に合うことなど、WRM を使う理由については、[学習 Quickstart](training-quickstart.ja.md) の `--win-rate-model` の説明を参照してください。

このページでは、WRM の変換式と、それを調整するための option を説明します。option は、勝率への変換を決めるものが 5 つ、loss の形を変えるもの（nnue-pytorch にならったもの）が 4 つあります。
これらの option が loss に影響するのは `--win-rate-model` を指定したときだけです。ただし、`--wrm-target-offset` と `--wrm-target-scaling` は、WRM を使わない場合でも `--wld-skip` の計算に使われます。
既定値のままでも学習できるため、手元の score の分布に合わせたいときだけ変更してください。

## WRM の変換

`sigmoid(x) = 1 / (1 + e^(-x))` とします。局面ごとに、予測側（ネットワークの出力）と目標側（教師の score、単位は centipawn）を別々に勝率へ変換します。

```text
# 予測側（ネットワークの出力）
scorenet = net_output * nnue2score
q   = sigmoid((scorenet  - in_offset) / in_scaling)
qm  = sigmoid((-scorenet - in_offset) / in_scaling)
qf  = 0.5 * (1 + q - qm)

# 目標側（教師の score）
pt         = (score  - target_offset) / target_scaling
pmt        = (-score - target_offset) / target_scaling
target_wrm = 0.5 * (1 + sigmoid(pt) - sigmoid(pmt))
target     = lambda * wdl + (1 - lambda) * target_wrm   # lambda は --wdl（既定 0）

loss = mean((qf - target)^2)   # 既定の形。後述の option で変えられる
```

`q` は勝ちの確率、`qm` は負けの確率を、それぞれ片側の sigmoid で表したものです。この 2 つの差から最終的な勝率 `qf` を求めます。

`offset` は片側の sigmoid の中心であり、score がこの値のときに片側の勝率が 0.5 になります。`scaling` は傾きの逆数にあたり、値が小さいほど score の変化に対して勝率が大きく変わります。
`offset` と `scaling` は、予測側と目標側で別々に指定できます。`offset` には有限の数、`scaling` と `--wrm-nnue2score` には正の有限の数を指定してください。

## 勝率の変換を決める 5 つの option

| option | 既定値 | 対象 | 役割 |
|---|---:|---|---|
| `--wrm-nnue2score` | 600 | 共通 | ネットワークの出力を centipawn に戻す係数（`scorenet = net_output * この値`）。ネットワークの出力は `cp / nnue2score` に収束します |
| `--wrm-in-scaling` | 340 | 予測側 | 片側の sigmoid の傾きの逆数 |
| `--wrm-in-offset` | 270 | 予測側 | 片側の sigmoid の中心。`scorenet` がこの値のとき、片側の勝率が 0.5 になります |
| `--wrm-target-offset` | 270 | 目標側 | 片側の sigmoid の中心 |
| `--wrm-target-scaling` | 380 | 目標側 | 片側の sigmoid の傾きの逆数 |

`simple` の学習で `simple --fv-scale` を省略する場合は、重みを読み込むかどうかに関係なく、`--scale` と `--wrm-nnue2score` を同じ値にする必要があります。
`--wrm-nnue2score` を `--scale` とは別に調整したいときは、実測して求めた書き出し用の係数を `simple --fv-scale <N>` で指定してください。この値は version 9 以降の raw checkpoint に保存されるため、学習を再開するときに指定し直す必要はありません。一方、version 8 以前の checkpoint から再開するときは、もう一度指定しないと `--scale` から計算した値に戻ります。

`layerstack` の WRM 学習では、`--fv-scale <N>` を指定しない限り、書き出すネットワークに `fv_scale` は記録されません。後から設定する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照してください。

`--wdl`（上の式の `lambda`）は、WRM の勝率と WDL ラベル（{0, 0.5, 1}）を混ぜる割合です。既定値の 0 では `target_wrm` だけを目標にし、1 では WDL だけを目標にします。
`--wdl-ignore-draws` を指定すると、WDL ラベルが `0.5` の局面では教師の score だけを目標にします。

WRM loss でも、[学習時の WDL lambda の jitter](training-schedule.ja.md#学習時の-jitter) を使えます。
印の付いた局面を score だけで学習する `--tree-sample-eval-only` と、検証で使う lambda については、[引き分けと validation](training-schedule.ja.md#引き分けと-validation) で説明しています。

## loss の形を変える 4 つの option

既定の WRM loss は、二乗誤差の平均 `mean((qf - target)^2)` です。次の 4 つの option を使うと、nnue-pytorch の loss と同じように誤差の計算を変更できます。すべて既定値のままにした場合、結果は二乗誤差と bit 単位で一致します。

score から求めた勝率（WDL を混ぜる前の値）を `pf = target_wrm` とすると、局面ごとの計算は次のようになります。

```text
err    = qf - target
weight = 1 + (2^w1 - 1) * ((pf - 0.5)^2 * pf * (1 - pf))^w2
asym   = (qf > target) ? 1 + qp_asymmetry : 1     # 予測が目標より高いときだけ loss を増やす
loss_i = asym * |err|^pow_exp * weight
loss   = sum(loss_i) / sum(weight)                # 重みの合計で割る
```

| option | 既定値 | 役割 |
|---|---:|---|
| `--loss-pow-exp` | 2.0 | 誤差 `\|qf - target\|` を何乗するか。2.0 なら二乗誤差になります（nnue-pytorch では 2.5 を使用）。1 以上 |
| `--loss-qp-asymmetry` | 0.0 | 予測が目標より高い（`qf > target`）局面の loss を `1 + この値` 倍にします。0 なら高い場合も低い場合も同じに扱います。0 以上（-1 より小さい値では、これらの局面の勾配の符号が逆になります） |
| `--loss-weight-boost-w1` | 0.0 | 局面ごとの重みの強さ。`0` ならすべての局面の重みが 1 になります。値が大きいほど、勝敗がはっきりした局面（`pf` が 0 や 1 に近い局面）を重視します。0 以上 |
| `--loss-weight-boost-w2` | 0.5 | 重みの式の指数で、重みの曲線の形を決めます。`w1` が 0 のときは影響しません。0 以上 |

`pow_exp`、`qp_asymmetry`、`w1` のいずれかが既定値でないとき、loss は局面ごとの重みの合計（`Σ weight`）で割ります。これは nnue-pytorch と同じ仕様です。`w1` と `w2` は 0 以上に制限しているため、重みは必ず 1 以上になり、0 で割られることはありません。
`w1` と `w2` という名前は nnue-pytorch に合わせてあるため、nnue-pytorch の推奨値をそのまま使えます。

## 既定値と再調整

既定値（offset 270、target scaling 380、in scaling 340、nnue2score 600）は、チェスの評価値の分布に合わせた値です。
将棋の score の分布がこれと異なると、勝率がすぐに 0 や 1 に近づきすぎたり、逆になかなか近づかなかったりするため、調整を検討してください。
予測側（`in_*`）と目標側（`target_*`）は独立しているため、教師の勝率の曲線と、ネットワークに学習させる勝率の曲線を別々に調整できます。

調整によって改善したかどうかは、loss の値だけでは判断できません。SPRT の自己対局で棋力を比べて確かめてください。loss の形を変える option も、表示される loss の値だけでなく勾配も変えるため、同じように SPRT で確かめる必要があります。

実際に使った値は、`loss_kind` が `"wrm"` のときに `experiment.json` へ記録されます。

- 勝率の変換: `wrm_in_scaling`、`wrm_in_offset`、`wrm_nnue2score`、`wrm_target_offset`、`wrm_target_scaling`
- loss の形: `wrm_pow_exp`、`wrm_qp_asymmetry`、`wrm_weight_boost_w1`、`wrm_weight_boost_w2`

## 関連

- [学習 Quickstart](training-quickstart.ja.md): `--win-rate-model` を含む主な option の説明
- `experiment.json` の形式: `crates/nnue-train/src/experiment.rs` の型定義（rustdoc）で決まります
