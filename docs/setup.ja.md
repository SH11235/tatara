[English](setup.md) | **日本語**

# 開発環境のセットアップ

tatara は既定で、NVCC がコンパイルして実行ファイルに埋め込む CUDA C++ の kernel と、CUDA Driver API を
使う Rust の host runtime で学習する。このページでは、まずこの既定 (`native`) のビルドを説明する。
Rust から PTX を生成する cuda-oxide の backend は、既定の backend の数値と速さを確かめるためのもので、
学習には必要ない。使う場合は[任意: cuda-oxide backend](#任意-cuda-oxide-backend) を参照。

## 対応 OS

| OS | 対応状況 | 手順 |
|---|---|---|
| Linux | 正式に対応 (Ubuntu 22.04 / 24.04 で確認) | [Linux と WSL2 でのビルド](#linux-と-wsl2-でのビルド) |
| Windows (WSL2) | 対応 | [Windows (WSL2) の準備](#windows-wsl2-の準備)のあと、Linux の手順に進む |
| Windows (native) | 実験的に対応。既定の backend のみ | [Windows native (実験的)](#windows-native-実験的) |
| macOS | GPU を使うビルドには非対応 | NVIDIA GPU のあるリモートの Linux で作業する (下記) |

GPU を使う crate (`gpu-runtime`、`bins/nnue_train`、`bins/progress_kpabs_train`) のビルドには
**NVIDIA GPU と CUDA Toolkit** が必要になる。Apple Silicon と Intel のどちらの Mac でもこの 2 つは使えないため、
macOS ではビルドできない。macOS から開発するときは、NVIDIA GPU のあるリモートの Linux マシン (自前の
サーバーやクラウドの GPU インスタンス) でビルドと学習を行い、Mac は SSH と編集に使う。
CPU だけで動く crate (`shogi-format`、`shogi-features`、`nnue-format` など) は CUDA に依存しないので、
macOS でも編集して `cargo test -p <crate>` を実行できる。workspace 全体を `cargo build` すると、
CUDA に依存する crate のところで失敗する。

## システム要件

| 項目 | 要件 | 備考 |
|---|---|---|
| OS | Linux / WSL2。既定の backend は native Windows でも動く (実験的) | [対応 OS](#対応-os) を参照 |
| GPU | **正式な対応は Ampere 以降 (sm_80 以上)**。Turing (sm_75) でも動く。cuda-oxide で Turing を使うときは `CUDA_OXIDE_TARGET=sm_75` が必要 | [対応 GPU の一覧](#対応-gpu-の一覧)を参照 |
| CUDA Toolkit | 12.x (12.9 で確認)。NVCC が compute_75 以降に対応していること | nvcc と **libcublas** を使う。cuda-oxide では libNVVM と nvJitLink も使う |
| Rust | nightly-2026-04-03 | `rust-toolchain.toml` で固定している。学習器が nightly の `f16` 型を使い、cuda-oxide もこの版を必要とする |
| LLVM (cuda-oxide のみ) | **21 以上、22 を推奨** | apt.llvm.org が jammy と noble の両方に LLVM 20/21/22 を提供している |
| Clang (cuda-oxide のみ) | **clang-21 または 22** と `libclang-common-{21,22}-dev` | `cuda-bindings` の bindgen が使う |

## Linux と WSL2 でのビルド

先に CUDA Toolkit 12.x をインストールし (WSL2 では [Windows (WSL2) の準備](#windows-wsl2-の準備)に従う)、
`nvidia-smi` と `nvcc --version` が動くことを確かめる。

### Rust のインストール

`rustup` がまだ無ければインストールする。

```bash
wget -qO- https://sh.rustup.rs | sh -s -- -y --default-toolchain none
. "$HOME/.cargo/env"   # 今のシェルの PATH に ~/.cargo/bin を加える
```

`--default-toolchain none` を付けると、マシン全体の既定の toolchain を選ばずにインストールする。
リポジトリの中で最初に `cargo` を実行したときに、`rust-toolchain.toml` で固定した nightly と、
`rust-src`、`rustc-dev`、`rust-analyzer`、`clippy`、`llvm-tools` の各 component が自動で入る。

```bash
cd /path/to/tatara
rustup show active-toolchain   # 初回はここで固定した nightly がインストールされる
```

### ビルドと動作確認

```bash
cargo build -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

2 つ目のコマンドは、教師データを使わずに GPU の順伝播と逆伝播を確かめる。最後の行に
`[smoke/simple] PASSED` で始まる行が出れば成功。続きは[学習 Quickstart](training-quickstart.ja.md) を参照。

## 既定のビルドが対象にする GPU

ビルド時に `nvidia-smi` が報告した中で最も低い compute capability を選び、その GPU 向けの機械語と PTX の
両方を埋め込む。CUDA driver は、互換性のある機械語があればそのまま読み込み、それ以外の対応 GPU では
読み込み時に PTX をコンパイルする。

- GPU がインストール済みの toolkit より新しいときは、`nvcc --list-gpu-arch` に出る最も新しい
  アーキテクチャまで対象を下げる。
- GPU かアーキテクチャの一覧を取得できないときは、警告を出して compute capability 75 を対象にする。
- `TATARA_CUDA_COMPUTE` (例: `75`、`120`) は、この選択を上書きしたいときだけ設定する。
- Cargo は GPU の交換に気付かない。GPU を交換したときや `target/` を別のマシンに移したときは、
  `cargo clean -p cuda-native-runtime` を実行してからビルドし直す。

## CUDA Toolkit の場所

CUDA Toolkit が標準の場所にあれば、設定は要らない。

**NVCC** (既定のビルドで使う) は、次の順に探して最初に見つかったものを使う。

1. 環境変数 `NVCC` に指定したパス
2. `CUDA_TOOLKIT_PATH`、`CUDA_HOME`、`CUDA_PATH` の順に、その下の `bin/nvcc`
3. Linux では `/usr/local/cuda/bin/nvcc`、次に `/usr/local/cuda-*` のうち名前順で最後のもの
4. `PATH` にある `nvcc`

**cuBLAS** は `bins/nnue_train` が動的にリンクし、密行列の積に `cublasSgemm_v2` を使う。ビルド時には
次の順で toolkit を探す。

1. `CUDA_TOOLKIT_PATH` (古い別名。ビルド時だけ読む)
2. `CUDA_HOME`
3. `CUDA_PATH`
4. `/usr/local/cuda` → `/usr/local/cuda-13.2` → `/usr/local/cuda-12.9` → `/opt/cuda`

`lib64/libcublas.so` か `lib64/libcublas.so.12` (Windows では `lib\x64\cublas.lib`) がある最初の場所を
使う。どこにも無ければ `cargo:warning` を出して `/usr/local/cuda/lib64` (Windows では `CUDA_PATH` の
`lib\x64`) を使う。この場合にビルドが止まるのは、リンカーが cuBLAS を見つけられなかったときだけ。

標準でない場所に置いているときは、次のように指定する。

```bash
export CUDA_HOME=/path/to/cuda-12.9
# ビルドにだけ効かせる場合
export CUDA_TOOLKIT_PATH=/path/to/cuda-12.9
```

これらの環境変数は、実行時に OS が cuBLAS を読み込む場所までは変えない。学習器が `libcublas.so` を
読み込めないときは、`LD_LIBRARY_PATH` などで toolkit の `lib64` を動的リンカーの検索先に加える。

cuda-oxide の backend では、実行時に `libdevice.10.bc` も探す。まず `CUDA_OXIDE_LIBDEVICE` に指定した
パスを見て、次に上の一覧から `CUDA_TOOLKIT_PATH` を除いた場所を順に見る。

## 対応 GPU の一覧

| 世代 | sm | 代表的な GPU | 既定のビルド | cuda-oxide で `CUDA_OXIDE_TARGET=sm_XX` を指定 |
|---|---|---|---|---|
| Pascal | sm_60/61 | GTX 10xx, P100 | 未検証 (kernel は double の `atomicAdd` に compute capability 6.0 以上が必要。それ以外の制約は無い) | 未検証 (LLVM IR の互換性も未確認) |
| Volta | sm_70 | V100, Titan V | 未検証 | 動く可能性がある (未検証) |
| Turing | sm_75 | RTX 2070 SUPER, GTX 16xx, T4 | ✅ | ✅ 確認済み |
| Ampere | sm_80 | A100, A30 | ✅ | 不要 |
| Ampere | sm_86 | RTX 3080 Ti, RTX 30xx, A40, A10 | ✅ 確認済み (主に使っている環境) | 不要 |
| Ada | sm_89 | RTX 40xx | ✅ | 不要 |
| Hopper | sm_90 | H100, H200 | ✅ | 不要 |
| Blackwell | sm_100/120 | B100, B200, RTX 50xx | ✅ インストール済みの NVCC が対応していればその GPU 向けに、対応していなければ NVCC が対応する最も新しいアーキテクチャ向けにビルドする | 不要 |

## Windows (WSL2) の準備

WSL2 からは NVIDIA GPU を CUDA で使えるので、このページの Linux の手順がそのまま使える。
cuda-oxide を Windows で使うには WSL2 が必要になる。cuda-oxide の
[インストールの文書](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html)には、対象は Linux
だけで Windows には対応しないと書かれている。また、cuda-oxide は rustc の内部 ABI に直接依存している。
開発元がテストしている環境は Ubuntu 24.04 である。

1. **Windows 側に NVIDIA GPU のドライバーを入れる。** WSL2 の CUDA は Windows 側のドライバーを使う。
   WSL2 の中には GPU のドライバーを入れない。
2. **WSL2 と Ubuntu を入れる。** PowerShell (管理者) で次を実行する。

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

3. **WSL2 の中で `nvidia-smi` を実行し、GPU が表示されることを確かめる。** 表示されなければ、Windows 側の
   ドライバーと WSL のカーネル (`wsl --update`) を更新する。
4. **WSL2 の中に CUDA Toolkit を入れる。** NVIDIA が配布する "CUDA on WSL" から `cuda-toolkit-12-x` だけを
   入れる。ドライバー (`cuda-drivers`) は Windows 側にあるので入れない。
5. WSL2 のシェルで [Linux と WSL2 でのビルド](#linux-と-wsl2-でのビルド)に進む。

## Windows native (実験的)

既定の backend は、WSL2 を使わずに Windows で直接ビルドして動かすこともできる。Windows 11、RTX 5090、
driver 596.36、CUDA Toolkit 12.9.86、Visual Studio 2022 (MSVC 19.44)、Rust nightly-2026-04-03 の環境で、
ビルド、GPU の smoke test、学習 1 step を確認している。

### 事前に入れるもの

1. Windows に NVIDIA のドライバーと **CUDA Toolkit 12.x** を入れる。ドライバーだけでは `nvcc.exe`、
   `cuda.lib`、`cublas.lib` が入らない。
2. Visual Studio 2022 または Build Tools 2022 で「C++ によるデスクトップ開発」を入れる。通常の PowerShell で
   `cl.exe` が見つからないときは、Developer PowerShell for VS 2022 を使う。Git Bash やスクリプトから
   ビルドするときは、Visual Studio に付属する `vcvars64.bat` を先に呼び、同じ cmd のセッションで cargo を
   実行する。環境変数の変更はそのプロセスにしか効かないので、別のウィンドウで実行しても意味がない。

   ```bat
   @echo off
   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
   cargo build -p nnue-trainer --release --target-dir target/native
   ```

   これを .cmd ファイルに保存して実行するか、cmd を開いて後ろの 2 行を順に入力する。`Community` は
   使っている edition (Professional、Enterprise、BuildTools) に読み替える。`cl.exe` が PATH に無いと、
   ビルドは `NVCC failed for kernels/native_kernels.cu with status exit code: 1` で失敗する。本当の原因を示す
   `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` は、`-vv` を付けないと表示されない。
3. Rustup を入れる。リポジトリの中で最初に `cargo` を実行すると、`rust-toolchain.toml` で固定した nightly が
   入る。
4. Smart App Control が有効な Windows 11 では、Cargo が生成する署名の無いビルドスクリプトやテストの実行ファイルが
   OS error 4551 でブロックされることがある。native の Rust 開発に使い続けるマシンでは、Windows セキュリティの
   「アプリとブラウザー コントロール」から Smart App Control をオフにする。Microsoft Defender と
   メモリ整合性は有効のままで構わない。Smart App Control は一度オフにすると、通常は Windows をリセットするか
   再インストールしない限り戻せない。WSL2 だけで開発するなら、オンのままにする。

インストールが終わったら、ターミナルを開き直す。今の Developer PowerShell で続けるときは、toolkit の場所と
DLL の検索先を両方設定する。

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
nvidia-smi
nvcc --version
cl
rustc -Vv
cargo -V
```

`CUDA_PATH\lib\x64\cuda.lib` と `cublas.lib` があることも確かめる。`CUDA_PATH` だけを設定して `PATH` に
`CUDA_PATH\bin` を加えないと、ビルドは通るが、学習器の起動時に cuBLAS の DLL が見つからず
`STATUS_DLL_NOT_FOUND (0xc0000135)` で失敗する。

CUDA C++ の kernel のソースには UTF-8 のコメントが含まれている。Windows では、ビルドスクリプトが NVCC の
host compiler (MSVC) に `/utf-8` を自動で渡す。古い commit をビルドするときや、ソースを直接コンパイルする
ときに warning C4819 と `identifier ... is undefined` が続けて出たら、MSVC がソースを CP932 として読んでいる。
Developer PowerShell で `$env:CL = '/utf-8'` を設定してからやり直す。

### Windows でのビルドと動作確認

既定の feature に cuda-oxide は含まれない。次の最初のコマンドで確かめられる。

```powershell
cargo tree -p nnue-trainer --no-default-features --features native |
  Select-String 'cuda-core|cuda-host|cuda-device'
# 何も出力されなければよい

cargo build -p nnue-trainer --release
cargo test -p cuda-native-runtime --features native-cuda --release -- --nocapture
cargo test -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

最後のコマンドは、教師データを使わずに GPU の smoke test を実行する。最後に `[smoke/simple] PASSED` で始まる行が
出れば成功。

次の短い学習では、学習コマンド、dataloader、拡張した WRM、factorizer、FP16 の全経路、TF32、AdamW、norm loss、
2 種類の checkpoint の形式をまとめて確かめられる。

```powershell
$smokeOut = Join-Path ([System.IO.Path]::GetTempPath()) 'tatara-native-simple-cli'
cargo run -p nnue-trainer --release -- simple `
  --data crates/shogi-format/tests/data/sample.psv --output $smokeOut --net-id native-simple-cli `
  --feature-set halfka-hm-merged --arch 8x2-8-8 --activation pairwise `
  --superbatches 1 --batches-per-superbatch 1 --batch-size 64 --threads 1 --save-rate 1 `
  --win-rate-model --scale 600 --wrm-nnue2score 600 `
  --loss-pow-exp 2.5 --loss-qp-asymmetry 0.2 `
  --loss-weight-boost-w1 1.5 --loss-weight-boost-w2 0.75 `
  --optimizer adamw --weight-decay 0.0001 `
  --norm-loss --norm-loss-factor 0.0001 --all-optim
Get-Item "$smokeOut/native-simple-cli-1.bin", "$smokeOut/native-simple-cli-1.ckpt"
```

正常に終了し、2 つのファイルがどちらも空でないことを確かめる。

メモリ上の同じ固定データで OS ごとの学習速度を比べるときは、次を実行する。

```powershell
cargo run -p nnue-trainer --release -- `
  native-bench --architecture all --precision all
```

LayerStack と Simple のそれぞれについて FP32 と `--all-optim` を測り、各 run の結果と環境を JSON に書き出す。
固定の測定条件、Linux/WSL での backend の比較、統計、結果の読み方は
[CUDA C++ backend のベンチマーク](native-cuda-benchmark.ja.md) を参照。

native Windows でも、Linux と同じ kernel を実行ファイルに埋め込む。2 つの学習器が使う kernel はすべて
含まれている。

- Simple: CReLU / SCReLU / Pairwise と、任意の隠れ層の次元
- LayerStack: 層の次元と bucket の決め方の変更、PSQT、feature factorizer、Threat と EffectBucket の特徴
- 両方: FP32 と FP16 の各 option、TF32 の有無、WRM (拡張した設定を含む)、norm loss、
  Ranger / RAdam / AdamW / momentum 付き SGD。sigmoid loss を使えるのは LayerStack だけ

### CPU だけで動く crate

CPU だけで動く crate (`shogi-format`、`shogi-features`、`gpu-kernels`、`nnue-format`、`nnue-train`) は、
MSVC の toolchain でも `cargo test` が通り、CUDA Toolkit は要らない。次のコマンドは、GPU を使う crate を除いた
すべてをテストする。

```powershell
cargo test --workspace --exclude gpu-runtime --exclude progress-kpabs-train --exclude nnue-trainer
```

## 任意: cuda-oxide backend

既定の backend を、Rust から PTX を生成する backend と比べたいときだけセットアップする。Linux と WSL2 で
使える。

### システムパッケージのインストール

Ubuntu (apt) の例を示す。

```bash
# 基本ツール
sudo apt-get update
sudo apt-get install -y wget gnupg lsb-release

# LLVM 21 の一式 (apt.llvm.org)。LLVM 22 を入れるときは `21` を `22` に置き換える
wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh
chmod +x /tmp/llvm.sh
sudo /tmp/llvm.sh 21
sudo apt-get install -y clang-21 libclang-common-21-dev

# 版の番号を付けずに clang を呼べるようにする
sudo update-alternatives --install /usr/bin/clang   clang   /usr/bin/clang-21   100
sudo update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-21 100

# 確認
which llc-21 clang
llc-21 --version | grep nvptx
```

LLVM 21 は sm_75 で、LLVM 22 は sm_86 で使った実績があり、どちらでも動く。

> **LLVM 22 と atomics の syncscope**: cuda-oxide の
> [`atomics` の例の README](https://github.com/NVlabs/cuda-oxide/blob/main/crates/rustc-codegen-cuda/examples/atomics/README.md)
> には、atomic 演算の syncscope を正しく生成するには LLVM 22 以上が必要だと書かれている。この例は LLVM 21 でも
> 最後まで動くが、メモリ順序について正確な PTX が必要な kernel では LLVM 22 を使う。

### cuda-oxide のセットアップ

GPU の kernel は `cargo-oxide` でコンパイルする。これは、cuda-oxide の rustc codegen backend を呼び出す
cargo のサブコマンドである。このリポジトリのスクリプトで両方をインストールできる。cuda-oxide のリポジトリを
自分で clone する必要はない。

```bash
bash scripts/setup-cuda-oxide.sh
```

スクリプトは次のことを行う。

- `Cargo.lock` で固定している cuda-oxide の rev を読む。ライブラリ、`cargo-oxide`、codegen backend の rev が
  そろっていないと ABI が合わない
- rustup / cargo / git / llc / clang / nvcc があるかを調べ、足りないものを表示する (システムパッケージの
  インストールはしない)
- その rev で `cargo install --git ... cargo-oxide` を実行する
- **codegen backend のキャッシュ** (`~/.cargo/cuda-oxide/`) も同じ rev かを確かめ、違えば作り直す
  (理由は[トラブルシューティング](#トラブルシューティング)を参照)
- `cargo-oxide doctor` で環境を診断する

`~/.cargo/bin` を PATH に入れておく。スクリプトは、固定した rev と一致しているものは飛ばす。
`Cargo.toml` (`[workspace.dependencies]`) の rev が変わったときや、kernel のビルドが原因の分からない失敗を
したときは、もう一度実行する。

`cargo-oxide` だけを手動でインストールするときは、`Cargo.lock` の rev に合わせる。

```bash
rev=$(grep -m1 -oE 'cuda-oxide\.git\?rev=[0-9a-f]+' Cargo.lock | sed 's/.*rev=//')
cargo install --git https://github.com/NVlabs/cuda-oxide.git --rev "$rev" --force cargo-oxide
```

この方法では codegen backend のキャッシュの rev はそろわない。`scripts/build-kernels.sh` は、
`setup-cuda-oxide.sh` でキャッシュを確認するまでエラーで止まる。

### kernel のビルド

`cargo-oxide doctor` の全項目が ✓ になったら、リポジトリの root で kernel をビルドし、`oxide` feature で
smoke test を実行する。

```bash
bash scripts/build-kernels.sh
cargo run -p nnue-trainer --release --no-default-features --features oxide -- simple
```

`build-kernels.sh` は `nvidia-smi` で GPU の世代を調べる。Ampere 以降では、より新しい世代でも動く sm_80 向けの
PTX を作る。Turing などの古い GPU では `CUDA_OXIDE_TARGET` を自動で設定する。GPU を判別できないときは、
警告を出して sm_80 向けにビルドする。対象を自分で決めるときは、環境変数を指定する。

```bash
CUDA_OXIDE_TARGET=sm_75 bash scripts/build-kernels.sh
```

sm_80 向けの PTX は Turing の GPU では読み込めず、`CUDA_ERROR_INVALID_PTX` (driver error 218) で失敗する。

スクリプトは `#[kernel]` の関数を NVPTX IR (`.ll`) にコンパイルし、libdevice とリンクしてから、LLVM 21 以上の
`llvm-link` / `opt` / `llc` で `.ptx` に変換する。これらのツールは、名前に `-22` が付くもの、`-21` が付くもの、
何も付かないものの順に探す。環境変数 `LLVM_LINK_BIN` / `OPT_BIN` / `LLC_BIN` で指定することもできる。

1 つの実行ファイルで 2 つの backend を比べるときは、`oxide` の代わりに `oxide-parity` feature を使う。
[CUDA C++ backend のベンチマーク](native-cuda-benchmark.ja.md) を参照。

### sm_75 での制限

`CUDA_OXIDE_TARGET=sm_75` で動くのは、LLVM IR に sm_80 以上を必要とする命令が含まれていないときだけ。

- `cp.async`: global から shared への非同期コピー (sm_80 以上)
- `wgmma`: warpgroup の行列積和 (sm_90 以上、Hopper)
- `tcgen05`: 第 5 世代の Tensor Core (sm_100 以上、Blackwell)
- `tma.*`: Tensor Memory Accelerator (sm_90 以上)
- `cluster.*`: Thread Block Cluster (sm_90 以上)

これらを含む IR は、`llc` か、CUDA driver が PTX を読み込むところで失敗する。kernel を変更したときは、生成された
`.ll` を調べる。`.ll` はリポジトリの root か `bins/nnue_train/` に出力される。

```bash
grep -E '(cp\.async|wgmma|tcgen05|tma\.|cluster\.)' bins/nnue_train/nnue_train.ll
# 何も出力されなければよい
```

### 学習器が kernel を探す順序

`native` のビルドは kernel を実行ファイルに埋め込むので、この節は `oxide` のビルドだけに当てはまる。

学習器は `bins/nnue_train/`、リポジトリの root の順に見て、それぞれの場所で `nnue_train.ll`、
`nnue_train.cubin`、`nnue_train.ptx` の順に探す。`.cubin` と `.ptx` はそのまま読み込む。`.ll` が見つかった
ときは、隣にある `.ptx` の方が新しければそれを使う。そうでなければ、上に挙げた LLVM のツールで起動時に
`.ll` を変換する。変換の対象は `CUDA_OXIDE_TARGET` の値で、未設定なら sm_75 になる。

このため、GPU に合う `.ptx` が既にあれば、どちらかの場所に置くだけで `cargo-oxide` も LLVM も使わずに kernel を
読み込める。sm_80 向けの `.ptx` は Ampere 以降 (sm_86/89/90/100 など) で動く。Turing には sm_75 向けの
`.ptx` が必要になる。kernel のソースを変えると、それまでの `.ptx` は古くなる。`.ptx` は git の管理対象から
外してあり、このリポジトリでは配布していない。kernel を変更しない場合でも、初回は
`scripts/build-kernels.sh` を実行する。

## トラブルシューティング

### 他の人では再現しない device codegen のエラー (cuda-oxide backend のキャッシュの版ずれ)

症状: kernel のビルドが `rustc_codegen_cuda` の中で device codegen のエラー (例: "Unsupported construct" という
変換の失敗) になる。同じソースが他の人の環境ではビルドでき、OS、GPU、LLVM の構成にも違いが見当たらない。

原因: `cargo-oxide` は、使える codegen backend (`~/.cargo/cuda-oxide/librustc_codegen_cuda.so`) が無いと、
このリポジトリが固定している rev ではなく、**その時点の cuda-oxide の `main`** を clone してビルドする。
`cargo-oxide` の CLI を `--rev` 付きでインストールしても、これは変わらない。CLI と backend の `.so` は別々に
作られるため。cuda-oxide の MIR の変換処理はよく変わるので、別の rev から作った backend では、固定した rev
なら起きないエラーが出ることがある。

対処: `bash scripts/setup-cuda-oxide.sh` を実行する。このスクリプトは、固定した rev と手元の rustc の版を
backend のキャッシュに記録し、一致しなければ固定した rev からキャッシュを作り直す。それでも直らなければ、
`rm -rf ~/.cargo/cuda-oxide` を実行してから、もう一度スクリプトを実行する。

### `cargo build` の ICE: "Missing SyntaxContext NN for crate alloc/core/std"

症状: `cargo build` の途中で `rustc` が panic し、`Missing SyntaxContext NN for crate "alloc"` (または `core` /
`std`) と表示される。query stack の末尾には、`Vec::from_parts` や `RawVecInner::with_capacity_in` などの標準
ライブラリのシンボルに対する `type_of` / `associated_item` が出る。`libloading` や `clap_lex` のような基本的な
依存 crate でも同じ panic が起きる。

原因: インストール済みの nightly の標準ライブラリ (`.rlib` / `.rmeta`) が壊れている。コンパイル済みの
metadata の一部が欠けているのに、ほかの箇所がそこを参照している。

対処: 固定した nightly を入れ直す。`~/.cargo/registry` を消したり、toolchain を自分でビルドしたりする必要は
ない。

```bash
toolchain=$(grep -oP 'channel\s*=\s*"\K[^"]+' rust-toolchain.toml)
rustup toolchain uninstall "$toolchain"
rustup show active-toolchain   # rust-toolchain.toml を読み、固定した nightly を入れ直す
cargo clean
cargo build
```

## 関連

- [学習 Quickstart](training-quickstart.ja.md)
- [cuda-oxide のリポジトリ](https://github.com/NVlabs/cuda-oxide)
- [cuda-oxide-book のインストール要件](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html)
