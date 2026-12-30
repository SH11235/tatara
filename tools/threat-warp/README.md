# Full Threat の GPU 単体計測

GPU での局面ごとの列挙時間と、CPU 実装との一致を測ります。学習器は変更しません。入力は両玉がある通常の非圧縮 PSV です。Rust のテストが先頭最大 65,536 局面から盤面の駒番号・手番・両視点の反転フラグを作り、照合用の特徴番号とともに子プロセスへ渡します。変換後の教師ファイルは作りません。子プロセスはテストが作った同一版の表だけを受け取る前提です。

## Windows PowerShell

CUDA 13 と MSVC が利用できる開発者シェルで、リポジトリのルートから実行します。GPU の例は RTX 5090 です。

```powershell
nvcc -arch=sm_120 -O3 -std=c++17 tools/threat-warp/probe.cu -o "$env:TEMP\threat-warp.exe"
if ($LASTEXITCODE -ne 0) { throw "nvcc failed" }
$env:THREAT_PROBE = "$env:TEMP\threat-warp.exe"
$env:THREAT_PSV = (Resolve-Path .\teacher.psv).Path
cargo test --locked --release -p shogi-features --lib compare_full_threat_warp -- --ignored --nocapture
```

## Linux

```sh
nvcc -arch=sm_120 -O3 -std=c++17 tools/threat-warp/probe.cu -o ./threat-warp
export THREAT_PROBE="$PWD/threat-warp"
export THREAT_PSV="$PWD/teacher.psv"
cargo test --locked --release -p shogi-features --lib compare_full_threat_warp -- --ignored --nocapture
```

GPU がない環境では最初の行を `g++ -x c++ -O3 -std=c++17 tools/threat-warp/probe.cu -o ./threat-warp` に替えると同じ方向別の列挙処理を CPU で検査できます。warp 内の書き込み順と速度は GPU 版で確認してください。

## 結果

- `verified` は各局面の件数、両視点の Threat 番号と並び順が全て一致したときだけ出ます。番号は Threat 内での相対値です。
- `kernel_us` はウォームアップ 5 回の後、同じ入力で 100 回実行した 1 回の平均時間です。所要時間には CPU 側の盤面作成、転送、学習用の可変長配列への詰め直しを含みません。GPU 側は 1 局面 192 組分の領域を確保します。
- `codes_bytes` は盤面などの入力 84 バイト × 局面数、`threat_indices_bytes` は元の両視点の有効な Threat 番号の合計バイト数です。学習時の転送量を比べるための参考値です。通常の駒特徴・ラベル・オフセットなどは含みません。
