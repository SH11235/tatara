[English](native-cuda-benchmark.md) | **日本語**

# CUDA C++ backend のベンチマーク

`nnue-train native-bench` は、固定の入力を使って CUDA C++ backend の処理速度を測る、再現性の高いベンチマークです。計測条件、時間測定、実行順序、統計の計算、環境情報の収集、JSON 出力はすべて Rust で実装されており、Linux/WSL と Windows で共通の仕組みを使います。このサブコマンドは、既定のビルドと `oxide-parity` のビルドのどちらでも利用できます。

実データを使って学習全体の速度を測る [`nnue-train bench-pos`](bench-pos.ja.md) とは異なり、`native-bench` はメモリ上に生成した固定の batch を使って、trainer と GPU の速度を測ります。trainer の構築や batch の作成にかかる時間は計測に含めません。

## v1 profile の条件

既定では batch サイズを 16,384 とし、最初の 3 step をウォームアップとしたうえで、続く 100 step の実行時間を測ります。この計測を独立して 3 回繰り返します。入力の既定値を変更する場合は、profile のバージョンを新しくします。

| アーキテクチャ | 入力と構成 |
|---|---|
| LayerStack | `layerstack-halfka-hm-merged-factorized-v1`: factorizer を使う HalfKaHmMerged、FT 1536、L1 16、L2 32（ProgressKpAbs での学習時と同じ 9 bucket） |
| Simple | `simple-halfkp-factorized-v1`: factorizer を使う HalfKP、CReLU、FT 256、L1 32、L2 32 |

既定では、どちらのアーキテクチャでも次の 2 つの精度設定を計測します。

- `fp32`: 精度に関するフラグをすべて無効にします。
- `all-optim`: TF32、FT の重みと出力の FP16、optimizer state の FP16 を有効にします。

精度設定の計測順は、回ごとに入れ替えます。`compare` モードでは cuda-oxide と CUDA C++ の順序も入れ替え、先に計測した側が常に有利になるのを防ぎます。

LayerStack の計測では `progress.bin` を読み込みません。batch の各行に bucket 番号を順番に割り当てて（`row % 9`）、trainer と GPU の速度だけを測ります。progress の計算や実データの読み込みも含めて測りたい場合は、`nnue-train bench-pos` を使ってください。

## 実行方法

CUDA C++ backend のみを計測します。Windows と Linux/WSL で利用できます。

```sh
cargo run -p nnue-trainer --release -- \
  native-bench --architecture all --precision all
```

PowerShell では次のように記述します。

```powershell
cargo run -p nnue-trainer --release -- `
  native-bench --architecture all --precision all
```

cuda-oxide と CUDA C++ を比較します。Linux/WSL で利用できます。

```sh
bash scripts/build-kernels.sh
cargo run -p nnue-trainer --release --no-default-features --features oxide-parity -- \
  native-bench --mode compare --architecture all --precision all
```

対象を絞って計測したい場合は、`--architecture` に `layerstack` または `simple`、`--precision` に `fp32` または `all-optim` を指定します。
計測条件は `--batch-size`、`--warmup-steps`、`--steps`、`--runs` で変更でき、変更した場合は JSON の `parameters.customized` が `true` になります。
使用する CUDA デバイスは `--device`（既定値は 0）、レポートの出力先は `--output-dir` で指定します。

Windows で C++ のビルドツールが `PATH` に通っていない場合は、Visual Studio の Developer PowerShell から実行してください。また、`nvcc` を含む CUDA toolkit も必要です。

Windows で警告 C4819 に続いて `identifier ... is undefined` というエラーが出る場合は、NVCC が使う C++ コンパイラが UTF-8 の kernel ソースを既定の文字コードで読み込んでしまっているのが原因です。現在の build script は MSVC に `/utf-8` を自動で渡しますが、`/utf-8` を渡さない build script のコミットを計測する場合は、Developer PowerShell で `$env:CL = '/utf-8'` を設定してから同じコマンドを実行してください。

## 結果

レポートは、既定では `target/benchmark-results/native-cuda/` に保存されます。形式は [`native-cuda-benchmark-v1.schema.json`](schemas/native-cuda-benchmark-v1.schema.json) で定義されており、次の内容が記録されます。

- 各回の値と、平均・中央値・標本標準偏差・最小値・最大値
- 同じ回どうしで比較した backend 間の差と、FP32 に対する all-optim の速度比
- 精度に関するフラグの内訳と、コマンドライン全体
- コミット、未コミットの変更の有無、Cargo の feature
- プラットフォーム（Windows、WSL、Linux）、GPU、ドライバ、CUDA toolkit、rustc

未コミットの変更がある場合、既定では計測を開始しません。開発中に計測したい場合は `--allow-dirty` を付けて実行できますが、レポートには `dirty: true` が記録されます。
レポートは git の管理対象外である `target/` に保存されます。結果をほかの人に共有する際は、tatara のコミットと実行したコマンドを添えてください。
