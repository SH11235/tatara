[English](bench-pos.md) | **日本語**

# 実データを使った学習速度ベンチマーク

`nnue-train bench-pos` は、実際の PSV を使って学習速度を計測します。通常の学習と同じ dataloader、progress bucket の計算、選択した GPU backend を使用します。計測処理は Rust で実装されており、Linux/WSL と Windows の両方で同じものが動作します。

[`nnue-train native-bench`](native-cuda-benchmark.ja.md) とは計測対象が異なります。`native-bench` はメモリ上に作成した固定の batch を用いて、trainer と GPU の速度だけを測ります。一方、`bench-pos` は実データを用いて、データの読み込み、特徴抽出、bucket 選択、学習までを含めた全体の速度変化を調べるときに使います。

## 設定

設定は 2 つのファイルに分かれています。

- [`bench-pos.toml`](../bench-pos.toml): 計測条件と、計測対象の構成（case）の一覧。git で管理します。
- `bench-pos.local.toml`: ファイルのパスやハードウェアに合わせた設定など、マシンごとに異なる項目。git では管理しません。

最初に、サンプルファイルをコピーして `bench-pos.local.toml` を作成します。

```sh
cp bench-pos.local.toml.example bench-pos.local.toml
```

PowerShell では次のように実行します。ファイルの書式は同じです。

```powershell
Copy-Item bench-pos.local.toml.example bench-pos.local.toml
```

`data` と `progress_coeff` には、手元のファイルを指定します。相対パスは `bench-pos.local.toml` のあるディレクトリを基準に解釈されます。
`data_id` と `progress_id` は、結果レポートに記載する名前です。マシンを問わず同じ名前を付けておけば、絶対パスを公開せずに同じ入力で計測したことを確認できます。レポートには入力ファイルの名前とバイト数も記録されます。

Simple の case だけを測る場合は、`progress_coeff` と `progress_id` を省略できます。LayerStack の case を測るには両方とも必要です。`progress.bin` のサンプルはリポジトリに含まれていないため、計測したい学習で使っている係数ファイルを指定してください。

`threads` は dataloader のスレッド数です。使用するマシンに合わせて設定します。
`lock_gpu_clock = true` にすると、`nvidia-smi` を使って GPU クロックを対応する最大値に固定しようとします。権限不足などの理由で失敗した場合は警告を表示し、固定しないまま計測を続行します。

`work_dir` には、計測対象の学習プロセスに `--output` として渡すディレクトリを指定します（省略可能、既定値は `target/benchmark-work/bench-pos`）。

## 標準の計測条件

`bench-pos.toml` の `standard-v1` profile では、case ごとに学習プロセスを別々に 2 回起動します。1 回の学習では、batch サイズ 65,536、1 superbatch あたり 200 batch として、superbatch を 5 回実行します。
最初の superbatch はファイルキャッシュと GPU のウォームアップに使い、2〜5 番目の superbatch の平均をその回の計測値とします。温度やクロックの変化が常に同じ case に有利にならないよう、偶数回目は case の順番を逆にします。

計測する case は次の 4 つです。

- LayerStack（factorizer を使う HalfKaHmMerged）、FP32
- LayerStack（factorizer を使う HalfKaHmMerged）、all-optim
- Simple（factorizer を使う HalfKP、CReLU、256x2-32-32）、FP32
- Simple（factorizer を使う HalfKP、CReLU、256x2-32-32）、all-optim

これらの条件を変更するときは、profile に別の名前を付けてください。ファイルのパス、スレッド数、クロック固定の設定など、マシンごとに異なる項目は `bench-pos.toml` に書きません。

## 実行方法

計測したい backend でビルドしてから実行します。既定のビルドでは CUDA C++ の backend を計測します。

```sh
cargo build -p nnue-trainer --release
target/release/nnue-train bench-pos
```

Windows でも同様に実行できます。

```powershell
cargo build -p nnue-trainer --release
target\release\nnue-train.exe bench-pos
```

Linux/WSL で cuda-oxide の backend を計測するには、あらかじめ `scripts/setup-cuda-oxide.sh` と `scripts/build-kernels.sh` を実行します。これにより必要な LLVM ツールチェインがセットアップされ、実行時に読み込む PTX が生成されます。その後、`oxide` feature を有効にしてビルドしてください。

```sh
cargo build -p nnue-trainer --release --no-default-features --features oxide
target/release/nnue-train bench-pos
```

一部の case だけを計測するときは `--case` を使います。複数回指定できます。

```sh
target/release/nnue-train bench-pos --case layerstack-fp32
target/release/nnue-train bench-pos --case simple-halfkp-fp32 --case simple-halfkp-all-optim
```

別の設定ファイルを使うときは `--profile` と `--local-config` を、レポートの出力先を変更するときは `--output-dir` を指定します。
未コミットの変更がある状態では計測を開始しません。開発中などでそのまま計測したい場合は `--allow-dirty` を付けてください。

これらの option は `bench-pos` の後ろに書きます。`--help` には学習用の共通 option も表示されますが、このサブコマンドで指定するとエラーになります。マシンによって気付かないうちに条件が変わってしまうのを防ぐため、計測と学習の条件は profile に記述します。

## 結果

JSON 形式のレポートと各プロセスのログは、既定では `target/benchmark-results/bench-pos/` に保存されます。レポートの形式は [`bench-pos-v1.schema.json`](schemas/bench-pos-v1.schema.json) で定義されており、次の内容が記録されます。

- すべての superbatch の値と各回の平均
- 全回を通した平均、中央値、標本標準偏差、最小値、最大値、変動係数（CV）
- 学習に渡した全引数（マシン固有のパスは伏せて記録）と入力ファイルの情報
- コミットと未コミットの変更の有無、backend の feature
- GPU、ドライバ、CUDA toolkit、rustc、OS

ビルド時間は計測に含まれません。superbatch ごとの `pos/s` は通常の学習ループが出力する値であり、実データの読み込みと、特徴および bucket の計算を含みます。各プロセスの開始から終了までの時間は、別の項目に記録されます。
