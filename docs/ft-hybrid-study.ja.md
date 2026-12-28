# FT の行列積と gather の分担を決める実験

```powershell
cargo test --release --locked -p nnue-trainer adaptive_dense_split_matches_reference
cargo build --release --locked -p nnue-trainer
$env:TATARA_FT_DENSE_MIN_PER_MILLE = '0'
```

native CUDA で正の `--ft-dense-rows` を指定する。環境変数が未設定なら従来通り出現回数で選ぶ。
指定時は superbatch の先頭 batch で、両視点の間引き前の出現回数にその行が使う列数を掛けて順位を付ける。行列積では部分幅の Threat にも全列の計算費用が掛かるため。

- 部分幅ではまず `--ft-dense-rows 256` のまま未設定と 0 を比較する。0 は幅だけを考慮し、選ぶ行数は同じ。全幅では 0 は従来と同じ行を選ぶ。
- 全幅では `--ft-dense-rows 512` を上限として 10、20、40 を比較する。128 行ごとに、合計スコアを 2 × batch × FT 幅 × 128 で割った値がしきい値以上の組を採用する。20 は 2%。最低 128 行。各値は探索用。起動後の FT dense rows ログに選択行数、駒の行数、間引き前の対象要素数が出る。
- 実際に選ばれた行数と同じ固定設定も比較する。割り当てと行列のゼロ初期化は上限のまま。選択行数に応じて行列積の演算量が変わる。FP16 への倍率の丸め、加算順によって学習結果が変わり得る。

教師、seed、モデル幅を固定して、出力先を分ける。再開時にも同じ環境変数を使う。実験後は元に戻す。速度は split、行列積、gather を含む学習全体で比較し、検証 loss も確認する。
