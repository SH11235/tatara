[English](wrm-loss-tuning.md) | **日本語**

# WRM loss のチューニング

`--win-rate-model` を指定すると、WRM（win-rate-model）loss で学習する。この loss は、教師の score とネットワークの出力をどちらも勝率に変換し、その差の二乗を小さくする。
ネットワークの出力が `cp / 600` の値に収束して量子化の形式に合うことなど、WRM を使う理由は[学習 Quickstart](training-quickstart.ja.md) の `--win-rate-model` の説明を参照。

このページでは、WRM の変換式と、それを調整する option を説明する。勝率への変換を決めるものが 5 つ、loss の形を変えるもの（nnue-pytorch にならったもの）が 4 つある。
これらが loss に影響するのは `--win-rate-model` を指定したときだけである。ただし `--wrm-target-offset` と `--wrm-target-scaling` は、WRM を使わない場合でも `--wld-skip` の計算に使われる。
既定値のままでも学習できるので、手元の score の分布に合わせたいときだけ変えればよい。

## WRM の変換

`sigmoid(x) = 1 / (1 + e^(-x))` とする。局面ごとに、予測側（ネットワークの出力）と目標側（教師の score、単位は centipawn）を別々に勝率へ変換する。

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

`q` は勝ち、`qm` は負けの確率を、それぞれ片側の sigmoid で表したものである。この 2 つの差から、最終的な勝率 `qf` を求める。

`offset` は片側の sigmoid の中心で、score がこの値のときに片側の勝率が 0.5 になる。`scaling` は傾きの逆数にあたり、小さいほど score の変化に対して勝率が大きく変わる。
`offset` と `scaling` は、予測側と目標側で別々に指定できる。`offset` には有限の数、`scaling` と `--wrm-nnue2score` には正の有限の数を指定する。

## 勝率の変換を決める 5 つの option

| option | 既定値 | 対象 | 役割 |
|---|---:|---|---|
| `--wrm-nnue2score` | 600 | 共通 | ネットワークの出力を centipawn に戻す係数（`scorenet = net_output * この値`）。ネットワークの出力は `cp / nnue2score` に収束する |
| `--wrm-in-scaling` | 340 | 予測側 | 片側の sigmoid の傾きの逆数 |
| `--wrm-in-offset` | 270 | 予測側 | 片側の sigmoid の中心。`scorenet` がこの値のとき、片側の勝率が 0.5 になる |
| `--wrm-target-offset` | 270 | 目標側 | 片側の sigmoid の中心 |
| `--wrm-target-scaling` | 380 | 目標側 | 片側の sigmoid の傾きの逆数 |

`simple` の学習で `simple --fv-scale` を省略する場合は、重みを読み込むかどうかに関係なく、`--scale` と `--wrm-nnue2score` を同じ値にする必要がある。
`--wrm-nnue2score` を `--scale` と別に調整したいときは、実測して求めた書き出し用の係数を `simple --fv-scale <N>` で指定する。この値は version 9 以降の raw checkpoint に保存されるので、再開するときに指定し直す必要はない。version 8 以前の checkpoint から再開するときは、もう一度指定しないと `--scale` から計算した値に戻る。

`layerstack` の WRM 学習では、`--fv-scale <N>` を指定しない限り、書き出すネットワークに `fv_scale` を記録しない。後から設定する方法は [FV_SCALE](net-to-yaneuraou.ja.md#fv_scale) を参照。

`--wdl`（上の式の `lambda`）は、WRM の勝率と WDL ラベル（{0, 0.5, 1}）を混ぜる割合である。既定値の 0 では `target_wrm` だけ、1 では WDL だけを目標にする。
`--wdl-ignore-draws` を指定すると、WDL ラベルが `0.5` の局面では教師の score だけを目標にする。

WRM loss でも、[学習時の WDL lambda の jitter](training-schedule.ja.md#学習時の-jitter) を使える。
印の付いた局面を score だけで学習する `--tree-sample-eval-only` と、検証で使う lambda の説明は、[引き分けと validation](training-schedule.ja.md#引き分けと-validation) にある。

## loss の形を変える 4 つの option

既定の WRM loss は、二乗誤差の平均 `mean((qf - target)^2)` である。次の 4 つの option を使うと、nnue-pytorch の loss と同じように誤差の計算を変えられる。すべて既定値のままなら、結果は二乗誤差と bit 単位で一致する。

WDL を混ぜる前の、score から求めた勝率を `pf = target_wrm` とすると、局面ごとの計算は次のようになる。

```text
err    = qf - target
weight = 1 + (2^w1 - 1) * ((pf - 0.5)^2 * pf * (1 - pf))^w2
asym   = (qf > target) ? 1 + qp_asymmetry : 1     # 予測が目標より高いときだけ loss を増やす
loss_i = asym * |err|^pow_exp * weight
loss   = sum(loss_i) / sum(weight)                # 重みの合計で割る
```

| option | 既定値 | 役割 |
|---|---:|---|
| `--loss-pow-exp` | 2.0 | 誤差 `\|qf - target\|` を何乗するか。2.0 なら二乗誤差。nnue-pytorch は 2.5 を使う。1 以上 |
| `--loss-qp-asymmetry` | 0.0 | 予測が目標より高い（`qf > target`）局面の loss を `1 + この値` 倍する。0 なら高い場合も低い場合も同じに扱う。0 以上（-1 より小さい値では、これらの局面の勾配の符号が逆になる） |
| `--loss-weight-boost-w1` | 0.0 | 局面ごとの重みの強さ。`0` ならすべての局面の重みが 1 になる。大きいほど、勝敗がはっきりした局面（`pf` が 0 や 1 に近い局面）を重視する。0 以上 |
| `--loss-weight-boost-w2` | 0.5 | 重みの式の指数。重みの曲線の形を決める。`w1` が 0 のときは影響しない。0 以上 |

`pow_exp`、`qp_asymmetry`、`w1` のどれかが既定値でないとき、loss は局面ごとの重みの合計（`Σ weight`）で割る。これは nnue-pytorch と同じである。`w1` と `w2` を 0 以上に限っているので、重みは必ず 1 以上になり、0 で割ることはない。
`w1` と `w2` という名前は nnue-pytorch に合わせてあり、そちらの推奨値をそのまま使える。

## 既定値と再調整

既定値（offset 270、target scaling 380、in scaling 340、nnue2score 600）は、チェスの評価値の分布に合わせた値である。
将棋の score の分布がこれと違うと、勝率がすぐに 0 や 1 に近づきすぎたり、逆になかなか近づかなかったりするので、調整を検討する。
予測側（`in_*`）と目標側（`target_*`）は独立しているので、教師の勝率の曲線と、ネットワークに学習させる勝率の曲線を別々に合わせられる。

調整して良くなったかどうかは、loss の値だけでは判断できない。SPRT の自己対局で棋力を比べて確かめる。loss の形を変える option も、表示される loss の値だけでなく勾配を変えるので、同じように SPRT で確かめる必要がある。

実際に使った値は、`loss_kind` が `"wrm"` のときに `experiment.json` へ記録する。

- 勝率の変換: `wrm_in_scaling`、`wrm_in_offset`、`wrm_nnue2score`、`wrm_target_offset`、`wrm_target_scaling`
- loss の形: `wrm_pow_exp`、`wrm_qp_asymmetry`、`wrm_weight_boost_w1`、`wrm_weight_boost_w2`

## 関連

- [学習 Quickstart](training-quickstart.ja.md): `--win-rate-model` を含む主な option の説明
- `experiment.json` の形式: `crates/nnue-train/src/experiment.rs` の型定義（rustdoc）で決まる
