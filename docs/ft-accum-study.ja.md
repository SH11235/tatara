# FT 勾配を更新の途中だけ BF16 で保持する実験

```powershell
cargo test --release --locked -p nnue-trainer bf16_window_restores_real_rows
cargo build --release --locked -p nnue-trainer
$env:TATARA_PARTIAL_GATHER = 'interleaved-tile'
$env:TATARA_FT_WINDOW = 'bf16-hot'
```

同じ実行ファイルと学習条件で fp32 (既定)、bf16-hot、bf16 を比較する。
`--ft-update-interval 3 --ft-grad-keep 0.5 --ft-dense-rows 256` を含む native CUDA の設定を使う。
FT 幅は 128、Threat 幅は 64 の倍数。1 行当たりの thread 数は 32 の倍数。自動 gather と `--ft-grad-gather-i8` は併用不可。
再開時にも同じ環境変数を設定する。テストと計測では出力先を分け、計測後に変数を元に戻す。

- bf16 は行列積を使わない行の中間値を BF16 に丸める。加算は FP32。更新直前には FP32 に戻す。superbatch 末尾で予定より早く更新するときも復元する。
- bf16-hot はさらに、superbatch 先頭の batch で間引き前の両視点を合わせて 4 回未満しか現れない行を FP32 に残す。正の `--ft-dense-rows` が必要。分類用に 1 行 4 バイト追加する。
- 既存バッファ内に詰めるため、ピーク VRAM は削減しない。学習結果は変化する。

3 step 全てに現れる疎行では、1 要素の gather の論理転送量は 20 バイトから 12 バイトに減る。最初の 1 回しか出ない場合は 4 バイトから 8 バイトに増える。キャッシュと変換の費用があるため、実際の速度は局面数/秒で比較する。プロファイルでは ft_gather_window_bf16 と、途中終了時の ft_expand_window_bf16 を確認する。学習 loss と検証 loss、棋力も別に比較する。
