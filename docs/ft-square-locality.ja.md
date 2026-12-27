# Threat の升の因子で、同じ勾配を近くで読む実験

Full の Threat では、実特徴の各行が移動元、移動先、相対位置の 3 グループに属する。
各グループの出力は独立しており、グループ内の加算順序を固定したまま実行順を変えられる。
初期化時に「出力グループ番号、メンバー列の開始位置、終了位置」の表を GPU に置く。
Full で 55,584 × 12 = 667,008 byte。教師の局面数には依存しない。

## 比較方法

```sh
cargo build --locked --release -p nnue-trainer --bin nnue-train
cargo test --locked --release -p nnue-trainer --bin nnue-train -- threat_square_reduce_sums_member_gradients --test-threads=1
```

同じ実行ファイルで、プロセス起動前に環境変数 `TATARA_FT_SQUARE_ORDER` を切り替える。
PowerShell では `$env:TATARA_FT_SQUARE_ORDER = "local"` のように指定する。

| 値 | 集計順 | カーネル |
|---|---|---|
| 未設定 / base | 元の順 | partial_ft_reduce_squares_active |
| natural | 元の順、表を参照 | partial_ft_reduce_squares_scheduled |
| local | 各グループの先頭の実特徴番号順、同じ番号ならグループ番号順 | partial_ft_reduce_squares_scheduled |

`--threat-square-factorize` を使い、活性行マスク付きの集計が走る構成で計測する。
FT 幅、Threat 幅、出力先の開始位置がいずれも 4 の倍数のときに適用する。
マスクなしや非対応の形状では従来経路を使う。
natural と local はどちらも 1 スレッド 4 列に合わせて起動ブロック数を絞る。
natural と local の差が順序だけの効果で、base と local の差が採否の判断材料になる。

同じ教師範囲・seed・設定で保存先を分け、base / natural / local と逆順を交互に実行する。
プロファイラなしの局面/秒と loss を記録し、別に上記カーネルの時間を集計する。
可能なら Nsight Compute の DRAM 読み込み量と L2 ヒット率も比較する。
保存した重みの比較では base 同士の再現性も確認する。

## CPU 上での再現

```sh
cargo run --locked --release -p shogi-features --example square_locality
```

実装の Full 特徴表と合成した活性マスクを使う。入力と出力の各行を単位とする
完全連想 LRU で、出力書き込みも容量を使う。出力行は 1 回ずつなのでミス集計から除く。
shuffle_window は指定グループ数ごとに処理順を乱す感度分析で、1 のときは並べ替えなし。
GPU のブロック実行順、キャッシュのセクタ、他のバッファとの競合は再現しない。
読み出し命令の数は減らない。キャッシュに残る割合が上がるかを実機で確認する。
