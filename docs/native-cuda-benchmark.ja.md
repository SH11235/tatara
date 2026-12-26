[English](native-cuda-benchmark.md) | **日本語**

# CUDA C++ backend のベンチマーク

`nnue-train native-bench` は、決まった入力を使って CUDA C++ backend の速さを測る、再現しやすいベンチマークである。計測の条件、時間の測定、実行する順番、統計、環境情報の収集、JSON の出力はすべて Rust で実装しており、Linux/WSL と Windows で同じものを使う。このサブコマンドは、既定のビルドと `oxide-parity` のビルドで使える。

[`nnue-train bench-pos`](bench-pos.ja.md) は、実データを使って学習全体の速さを測る。これに対して `native-bench` は、メモリ上に作った決まった batch を使い、trainer と GPU の速さを測る。trainer の構築と batch の作成にかかる時間は含まない。

## v1 profile の条件

既定では、batch サイズは 16,384 で、最初の 3 step をウォームアップに使い、続く 100 step の時間を測る。これを独立に 3 回繰り返す。入力の既定値を変えるときは、profile の版を新しくする。

| アーキテクチャ | 入力と構成 |
|---|---|
| LayerStack | `layerstack-halfka-hm-merged-factorized-v1`: factorizer を使う HalfKaHmMerged、FT 1536、L1 16、L2 32。ProgressKpAbs で学習するときと同じ 9 bucket |
| Simple | `simple-halfkp-factorized-v1`: factorizer を使う HalfKP、CReLU、FT 256、L1 32、L2 32 |

既定では、どちらのアーキテクチャでも次の 2 つの精度の設定を測る。

- `fp32`: 精度に関するフラグをすべて無効にする。
- `all-optim`: TF32、FT の重みと出力の FP16、optimizer state の FP16 を有効にする。

精度の設定を測る順番は、回ごとに入れ替える。`compare` モードでは cuda-oxide と CUDA C++ の順番も入れ替え、先に測った側がいつも有利になることを防ぐ。

LayerStack の計測では `progress.bin` を読まない。batch の各行に bucket の番号を順番に割り当て（`row % 9`）、trainer と GPU の速さだけを測る。progress の計算と実データの読み込みも含めて測りたいときは `nnue-train bench-pos` を使う。

## 実行方法

CUDA C++ backend だけを測る。Windows と Linux/WSL で使える。

```sh
cargo run -p nnue-trainer --release -- \
  native-bench --architecture all --precision all
```

PowerShell では次のように書く。

```powershell
cargo run -p nnue-trainer --release -- `
  native-bench --architecture all --precision all
```

cuda-oxide と CUDA C++ を比べる。Linux/WSL で使える。

```sh
bash scripts/build-kernels.sh
cargo run -p nnue-trainer --release --no-default-features --features oxide-parity -- \
  native-bench --mode compare --architecture all --precision all
```

一部だけを測るときは、`--architecture` に `layerstack` か `simple`、`--precision` に `fp32` か `all-optim` を指定する。
計測の条件は `--batch-size`、`--warmup-steps`、`--steps`、`--runs` で変えられる。変えた場合は、JSON の `parameters.customized` が `true` になる。
CUDA デバイスは `--device`（既定 0）、レポートの出力先は `--output-dir` で指定する。

Windows で C++ のビルドツールが `PATH` にない場合は、Visual Studio の Developer PowerShell から実行する。`nvcc` を含む CUDA toolkit も必要である。

Windows で警告 C4819 に続いて `identifier ... is undefined` というエラーが出る場合は、NVCC が使う C++ コンパイラが、UTF-8 の kernel のソースを既定の文字コードとして読んでいる。現在の build script は MSVC に `/utf-8` を自動で渡す。渡さない build script のコミットを測るときは、Developer PowerShell で `$env:CL = '/utf-8'` を設定してから同じコマンドを実行する。

## 結果

レポートは、既定では `target/benchmark-results/native-cuda/` に保存する。形式は [`native-cuda-benchmark-v1.schema.json`](schemas/native-cuda-benchmark-v1.schema.json) で定義している。レポートには次の内容が入る。

- 各回の値と、平均、中央値、標本標準偏差、最小値、最大値
- 同じ回どうしで比べた backend の差と、FP32 に対する all-optim の速度の比
- 精度に関するフラグの内訳と、コマンドラインの全体
- コミットと未コミットの変更の有無、Cargo の feature
- プラットフォーム（Windows、WSL、Linux）、GPU、ドライバ、CUDA toolkit、rustc

コミットしていない変更があると、既定では計測を始めない。開発中は `--allow-dirty` を付けて測れるが、レポートには `dirty: true` が残る。
レポートは git の管理対象外の `target/` に置かれる。結果をほかの人に伝えるときは、tatara のコミットと実行したコマンドを添える。
