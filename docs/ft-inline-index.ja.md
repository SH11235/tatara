# FT 勾配の逆引き表に倍率を持たせる実験

native CUDA の学習で `--ft-grad-keep-from-l1` と FP16 の出力勾配を使う。
`--ft-grad-gather-i8` は外し、全条件で `TATARA_PARTIAL_GATHER=interleaved-tile` を指定する。
同じ実行ファイルで `TATARA_FT_INDEX` を切り替える。未設定なら off。

| 設定 | 逆引き表の 1 件 | 数値への影響 |
| --- | --- | --- |
| off | 局面の格納先 32 bit | 基準 |
| exact | 格納先 32 bit と補正倍率 FP32 | 同じ参照順なら同じ演算結果を意図する |
| compact | 格納先 16 bit と倍率 16 bit | 勾配が変わる。batch は最大 65536 |

従来は gather の各スレッドが格納先を使って抽選の補正倍率を引き、勾配のスケールを戻す係数を掛ける。
実験版では scatter がこの乗算を済ませて逆引き表に格納する。両視点の和は別々に求め、最後に合計してから窓の累積値に加える。
scatter の atomicAdd による格納順、行列積、その他の並列演算によって学習全体のビット一致は保証できない。
dense 行の行列積や bias の計算は元の倍率を使う。

compact では倍率の指数をスケールの指数からの差で 5 bit、仮数部を 11 bit で表す。
抽選しきい値は選ばれた局面で 1 以上 2^24 以下なので、補正倍率も 1 以上 2^24 以下に収まる。
丸めは最近接偶数。同一の項に対する倍率の相対誤差の上限は 1/4096 であり、相殺のある合計にはこの上限を適用できない。
exact の追加メモリは両視点で 8 × batch × max_active バイト。batch 65536、max_active 232 なら 116 MiB。compact は追加なし。
いずれも教師データの総局面数には依存しない。

## 手順

環境変数を設定する前に GPU の数値テストを実行する。

```powershell
cargo test --release --locked -p nnue-trainer weighted_index_matches_reference_gradient
cargo test --release --locked -p nnue-trainer exact_index_matches_window_state
cargo build --release --locked -p nnue-trainer
$env:TATARA_PARTIAL_GATHER = 'interleaved-tile'
$env:TATARA_FT_INDEX = 'exact'
```

- 同じ教師、seed、学習設定で出力先を分け、off、exact、compact、compact、exact、off の順で学習する。QAT 開始とウォームアップの後の同じ区間を使う。
- 起動ログの `FT interleaved-tile index` と、プロファイルの `scatter_weighted_slots` および `ft_gather_index64` または `ft_gather_index32` で適用を確認する。
- 主指標は学習全体の局面数/秒。scatter と gather の合計時間、loader_wait、検証 loss も比較する。compact は強さの確認も必要。
- 環境変数は checkpoint に保存されない。再開時も同じ設定を使い、実験後に設定を元に戻す。
