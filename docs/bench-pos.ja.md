[English](bench-pos.md) | **日本語**

# 実データを使う学習速度のベンチマーク

`nnue-train bench-pos` は、実際の PSV を使って学習の速さを測る。通常の学習と同じ dataloader、progress bucket の計算、選んだ GPU backend を使う。計測の処理は Rust で書かれており、Linux/WSL と Windows で同じものが動く。

[`nnue-train native-bench`](native-cuda-benchmark.ja.md) とは測るものが違う。`native-bench` は、メモリ上に作った決まった batch を使い、trainer と GPU の速さだけを測る。
`bench-pos` は実データを読み、データの読み込み、特徴の抽出、bucket の選択、学習までを含めた全体の速さの変化を調べるときに使う。

## 設定

設定は 2 つのファイルに分かれている。

- [`bench-pos.toml`](../bench-pos.toml): 計測の条件と、計測する構成（case）の一覧。git で管理する。
- `bench-pos.local.toml`: ファイルの場所やハードウェアに合わせた設定など、機械ごとに違うもの。git では管理しない。

最初に、例をコピーして `bench-pos.local.toml` を作る。

```sh
cp bench-pos.local.toml.example bench-pos.local.toml
```

PowerShell では次のようにする。ファイルの書式は同じである。

```powershell
Copy-Item bench-pos.local.toml.example bench-pos.local.toml
```

`data` と `progress_coeff` に、手元のファイルを指定する。相対パスは、`bench-pos.local.toml` があるディレクトリを基準に解釈する。
`data_id` と `progress_id` は、結果のレポートに書く名前である。機械によらず同じ名前を付けておくと、絶対パスを公開しなくても、同じ入力で測ったことを確かめられる。レポートには、入力ファイルの名前とバイト数も記録する。

Simple の case だけを測るなら、`progress_coeff` と `progress_id` は省略できる。LayerStack の case を測るには両方とも必要である。`progress.bin` の見本はリポジトリに含まれていないので、測りたい学習で使っている係数ファイルを指定する。

`threads` は dataloader のスレッド数で、機械に合わせて決める。
`lock_gpu_clock = true` にすると、`nvidia-smi` を使って GPU のクロックを、対応している最大値に固定しようとする。権限が足りないなどの理由で失敗したときは、警告を表示し、固定しないまま計測を続ける。

`work_dir` は省略できる。計測する学習のプロセスに `--output` として渡すディレクトリを指定する（既定は `target/benchmark-work/bench-pos`）。

## 標準の計測条件

`bench-pos.toml` の `standard-v1` profile では、case ごとに学習のプロセスを 2 回、別々に起動する。1 回の学習は、batch サイズ 65,536、200 batch の superbatch を 5 回である。
最初の superbatch はファイルキャッシュと GPU を温めるために使い、2〜5 番目の superbatch の平均をその回の値にする。温度やクロックの変化がいつも同じ case に有利に働かないよう、偶数回目は case の順番を逆にする。

計測する case は次の 4 つである。

- LayerStack（factorizer を使う HalfKaHmMerged）、FP32
- LayerStack（factorizer を使う HalfKaHmMerged）、all-optim
- Simple（factorizer を使う HalfKP、CReLU、256x2-32-32）、FP32
- Simple（factorizer を使う HalfKP、CReLU、256x2-32-32）、all-optim

これらの条件を変えるときは、profile に別の名前を付ける。ファイルの場所、スレッド数、クロック固定の設定など、機械ごとに違うものは `bench-pos.toml` に書かない。

## 実行方法

測りたい backend でビルドしてから実行する。既定のビルドでは CUDA C++ の backend を測る。

```sh
cargo build -p nnue-trainer --release
target/release/nnue-train bench-pos
```

Windows でも同じコマンドを使う。

```powershell
cargo build -p nnue-trainer --release
target\release\nnue-train.exe bench-pos
```

Linux/WSL で cuda-oxide の backend を測るには、先に `scripts/setup-cuda-oxide.sh` と `scripts/build-kernels.sh` を実行する。必要な LLVM のツールチェインが入り、実行時に読み込む PTX が作られる。その後、`oxide` feature を付けてビルドする。

```sh
cargo build -p nnue-trainer --release --no-default-features --features oxide
target/release/nnue-train bench-pos
```

一部の case だけを測るときは `--case` を使う。複数回指定できる。

```sh
target/release/nnue-train bench-pos --case layerstack-fp32
target/release/nnue-train bench-pos --case simple-halfkp-fp32 --case simple-halfkp-all-optim
```

別の設定ファイルを使うときは `--profile` と `--local-config`、レポートの出力先を変えるときは `--output-dir` を指定する。
コミットしていない変更があると計測を始めない。開発中などでそのまま測りたいときは `--allow-dirty` を付ける。

これらの option は `bench-pos` の後ろに書く。`--help` には学習用の共通の option も表示されるが、このサブコマンドで指定するとエラーになる。機械によって条件が気付かないうちに変わらないよう、計測と学習の条件は profile に書く。

## 結果

JSON のレポートと各プロセスのログは、既定では `target/benchmark-results/bench-pos/` に保存する。レポートの形式は [`bench-pos-v1.schema.json`](schemas/bench-pos-v1.schema.json) で定義している。レポートには次の内容が入る。

- すべての superbatch の値と、各回の平均
- 全部の回を通した平均、中央値、標本標準偏差、最小値、最大値、変動係数（CV）
- 学習に渡した引数の全体（機械固有のパスは伏せる）と、入力ファイルの情報
- コミットと未コミットの変更の有無、backend の feature
- GPU、ドライバ、CUDA toolkit、rustc、OS

ビルドの時間は計測に含まない。superbatch ごとの `pos/s` は、通常の学習のループが出す値で、実データの読み込みと、特徴や bucket の計算を含む。各プロセスの開始から終了までの時間は、別の項目に記録する。
