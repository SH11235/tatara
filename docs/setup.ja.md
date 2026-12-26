[English](setup.md) | **日本語**

# 開発環境のセットアップ

tatara は既定では、NVCC でコンパイルして実行ファイルに埋め込んだ CUDA C++ の kernel と、CUDA Driver API を使う Rust の host runtime で学習を行います。このページでは、まずこの既定 (`native`) のビルド手順を説明します。Rust から PTX を生成する cuda-oxide の backend は、既定の backend の数値と速度を確認するためのもので、学習には必要ありません。使用する場合は、[任意: cuda-oxide backend](#cuda-oxide-backend-任意) を参照してください。

## 対応 OS

| OS | 対応状況 | 手順 |
|---|---|---|
| Linux | 正式に対応 (Ubuntu 22.04 / 24.04 で確認済み) | [Linux と WSL2 でのビルド](#linux-と-wsl2-でのビルド) |
| Windows (WSL2) | 対応 | [Windows (WSL2) の準備](#windows-wsl2-の準備) のあと、Linux の手順に進みます |
| Windows (native) | 実験的に対応。既定の backend のみ | [Windows native (実験的)](#windows-ネイティブ-実験的) |
| macOS | GPU を使うビルドには非対応 | NVIDIA GPU のあるリモート Linux で作業します (下記) |

GPU を使う crate (`gpu-runtime`、`bins/nnue_train`、`bins/progress_kpabs_train`) のビルドと実行には、**NVIDIA GPU と CUDA Toolkit** が必要です。Apple Silicon と Intel のどちらの Mac でもこの 2 つは利用できないため、macOS ではビルドできません。macOS から開発する場合は、NVIDIA GPU を搭載したリモートの Linux マシン (自前のサーバーやクラウドの GPU インスタンス) でビルドと学習を行い、Mac は SSH 接続と編集に使います。CPU だけで動作する crate (`shogi-format`、`shogi-features`、`nnue-format` など) は CUDA に依存しないため、macOS でも編集して `cargo test -p <crate>` を実行できます。ただし、workspace 全体を `cargo build` すると、CUDA に依存する crate で失敗します。

## システム要件

| 項目 | 要件 | 備考 |
|---|---|---|
| OS | Linux / WSL2。既定の backend は native Windows でも動作します (実験的) | [対応 OS](#対応-os) を参照 |
| GPU | **正式な対応は Ampere 以降 (sm_80 以上)**。Turing (sm_75) でも動作します。cuda-oxide で Turing を使う場合は `CUDA_OXIDE_TARGET=sm_75` が必要です | [対応 GPU の一覧](#対応-gpu-の一覧) を参照 |
| CUDA Toolkit | 12.x (12.9 で確認済み)。NVCC が compute_75 以降に対応していること | nvcc と **libcublas** を使用します。cuda-oxide では libNVVM と nvJitLink も使用します |
| Rust | nightly-2026-04-03 | `rust-toolchain.toml` で固定しています。学習器が nightly の `f16` 型を使うほか、cuda-oxide もこのバージョンを必要とします |
| LLVM (cuda-oxide のみ) | **21 以上、22 を推奨** | apt.llvm.org が jammy と noble の両方に LLVM 20/21/22 を提供しています |
| Clang (cuda-oxide のみ) | **clang-21 または 22** と `libclang-common-{21,22}-dev` | `cuda-bindings` の bindgen が使用します |

## Linux と WSL2 でのビルド

まず CUDA Toolkit 12.x をインストールし (WSL2 の場合は [Windows (WSL2) の準備](#windows-wsl2-の準備) に従ってください)、`nvidia-smi` と `nvcc --version` が動作することを確認します。

### Rust のインストール

`rustup` がまだ入っていない場合は、次のコマンドでインストールします。

```bash
wget -qO- https://sh.rustup.rs | sh -s -- -y --default-toolchain none
. "$HOME/.cargo/env"   # 今のシェルの PATH に ~/.cargo/bin を加える
```

`--default-toolchain none` を指定すると、マシン全体の既定の toolchain を設定せずにインストールできます。リポジトリ内で最初に `cargo` を実行したときに、`rust-toolchain.toml` で固定された nightly と、`rust-src`、`rustc-dev`、`rust-analyzer`、`clippy`、`llvm-tools` の各 component が自動でインストールされます。

```bash
cd /path/to/tatara
rustup show active-toolchain   # 初回はここで固定した nightly がインストールされる
```

### ビルドと動作確認

```bash
cargo build -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

2 つ目のコマンドは、教師データを使わずに GPU の順伝播と逆伝播を確認します。最後の行が `[smoke/simple] PASSED` で始まっていれば成功です。続きは [学習クイックスタート](training-quickstart.ja.md) を参照してください。

## 既定のビルドが対象にする GPU

ビルド時には、`nvidia-smi` が報告した中で最も低い compute capability を選び、その GPU 向けの機械語と PTX の両方を埋め込みます。CUDA driver は互換性のある機械語があればそのまま読み込み、それ以外の対応 GPU では読み込み時に PTX をコンパイルします。

- GPU がインストール済みの toolkit より新しい場合は、`nvcc --list-gpu-arch` に表示される最も新しいアーキテクチャまで対象を下げます。
- GPU またはアーキテクチャの一覧を取得できない場合は、警告を出して compute capability 75 を対象にします。
- `TATARA_CUDA_COMPUTE` (例: `75`、`120`) は、この選択を上書きしたいときだけ設定してください。
- Cargo は GPU の交換を検知しません。GPU を交換したときや `target/` を別のマシンに移したときは、`cargo clean -p cuda-native-runtime --release` を実行してからビルドし直してください。

## CUDA Toolkit の場所

CUDA Toolkit が標準の場所にあれば、設定は不要です。

既定のビルドで使う **NVCC** は、次の順で検索し、最初に見つかったものを使用します。

1. 環境変数 `NVCC` に指定されたパス
2. `CUDA_TOOLKIT_PATH`、`CUDA_HOME`、`CUDA_PATH` の順で、それぞれの配下にある `bin/nvcc`
3. Linux では `/usr/local/cuda/bin/nvcc`、次に `/usr/local/cuda-*` のうち名前順で最後のもの
4. `PATH` 上の `nvcc`

**cuBLAS** は `bins/nnue_train` が動的にリンクし、密行列の積に `cublasSgemm_v2` を使用します。ビルド時には次の順で toolkit を検索します。

1. `CUDA_TOOLKIT_PATH` (古い別名。ビルド時のみ参照)
2. `CUDA_HOME`
3. `CUDA_PATH`
4. `/usr/local/cuda` → `/usr/local/cuda-13.2` → `/usr/local/cuda-12.9` → `/opt/cuda`

このうち、`lib64/libcublas.so` または `lib64/libcublas.so.12` (Windows では `lib\x64\cublas.lib`) が存在する最初の場所を使用します。いずれにも見つからない場合は、`cargo:warning` を出力して `/usr/local/cuda/lib64` (Windows では `CUDA_PATH` 配下の `lib\x64`) を使用します。この場合、ビルドが失敗するのは、リンカーが cuBLAS を見つけられなかったときだけです。

CUDA Toolkit を標準以外の場所に置いている場合は、次のように指定します。

```bash
export CUDA_HOME=/path/to/cuda-12.9
# ビルドにだけ効かせる場合
export CUDA_TOOLKIT_PATH=/path/to/cuda-12.9
```

これらの環境変数は、実行時に OS が cuBLAS を読み込む場所までは変更しません。学習器が `libcublas.so` を読み込めない場合は、`LD_LIBRARY_PATH` などで toolkit の `lib64` を動的リンカーの検索パスに追加してください。

cuda-oxide の backend では、実行時に `libdevice.10.bc` も検索します。まず `CUDA_OXIDE_LIBDEVICE` に指定したパスを確認し、続いて上の一覧から `CUDA_TOOLKIT_PATH` を除いた場所を順に確認します。

## 対応 GPU の一覧

| 世代 | sm | 代表的な GPU | 既定のビルド | cuda-oxide で `CUDA_OXIDE_TARGET=sm_XX` を指定 |
|---|---|---|---|---|
| Pascal | sm_60/61 | GTX 10xx, P100 | 未検証 (kernel は double の `atomicAdd` に compute capability 6.0 以上が必要で、それ以外の制約はありません) | 未検証 (LLVM IR の互換性も未確認) |
| Volta | sm_70 | V100, Titan V | 未検証 | 動作する可能性があります (未検証) |
| Turing | sm_75 | RTX 2070 SUPER, GTX 16xx, T4 | ✅ | ✅ 確認済み |
| Ampere | sm_80 | A100, A30 | ✅ | 不要 |
| Ampere | sm_86 | RTX 3080 Ti, RTX 30xx, A40, A10 | ✅ 確認済み (主に使用している環境) | 不要 |
| Ada | sm_89 | RTX 40xx | ✅ | 不要 |
| Hopper | sm_90 | H100, H200 | ✅ | 不要 |
| Blackwell | sm_100/120 | B100, B200, RTX 50xx | ✅ インストール済みの NVCC が対応していればその GPU 向けに、未対応であれば NVCC が対応する最も新しいアーキテクチャ向けにビルドします | 不要 |

## Windows (WSL2) の準備

WSL2 からも CUDA で NVIDIA GPU を利用できるため、このページの Linux の手順がそのまま使えます。Windows で cuda-oxide を使うには WSL2 が必要です。cuda-oxide の [インストール手順](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html) には、対象は Linux のみで Windows には対応していないと記載されています。また、cuda-oxide は rustc の内部 ABI に直接依存しています。開発元がテストしている環境は Ubuntu 24.04 です。

1. **Windows 側に NVIDIA GPU ドライバーをインストールします。** WSL2 の CUDA は Windows 側のドライバーを使用します。WSL2 内には GPU ドライバーをインストールしないでください。
2. **WSL2 と Ubuntu をインストールします。** PowerShell (管理者) で次を実行します。

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

3. **WSL2 内で `nvidia-smi` を実行し、GPU が表示されることを確認します。** 表示されない場合は、Windows 側のドライバーと WSL のカーネル (`wsl --update`) を更新してください。
4. **WSL2 内に CUDA Toolkit をインストールします。** NVIDIA が配布する "CUDA on WSL" から `cuda-toolkit-12-x` のみをインストールします。ドライバー (`cuda-drivers`) は Windows 側にあるため、インストールしないでください。
5. WSL2 のシェルで [Linux と WSL2 でのビルド](#linux-と-wsl2-でのビルド) に進みます。

## Windows ネイティブ (実験的)

既定の backend は、WSL2 を使わずに Windows で直接ビルドして実行することもできます。Windows 11、RTX 5090、ドライバー 596.36、CUDA Toolkit 12.9.86、Visual Studio 2022 (MSVC 19.44)、Rust nightly-2026-04-03 の環境で、ビルド、GPU の smoke test、1 step の学習を確認しています。

### 事前準備

1. Windows に NVIDIA ドライバーと **CUDA Toolkit 12.x** をインストールします。ドライバーだけでは `nvcc.exe`、`cuda.lib`、`cublas.lib` は入りません。
2. Visual Studio 2022 または Build Tools 2022 で「C++ によるデスクトップ開発」をインストールします。通常の PowerShell で `cl.exe` が見つからない場合は、Developer PowerShell for VS 2022 を使います。Git Bash やスクリプトからビルドする場合は、Visual Studio に付属する `vcvars64.bat` を先に呼び出し、同じ cmd セッション内で cargo を実行します。環境変数の変更はそのプロセスにしか効かないため、別のウィンドウで実行しても意味がありません。

   ```bat
   @echo off
   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
   cargo build -p nnue-trainer --release --target-dir target/native
   ```

   これを .cmd ファイルに保存して実行するか、cmd を開いて後ろの 2 行を順に入力します。`Community` は、使用しているエディション (Professional、Enterprise、BuildTools) に合わせて読み替えてください。`cl.exe` が PATH にないと、ビルドは `NVCC failed for kernels/native_kernels.cu with status exit code: 1` で失敗します。このとき、本来の原因を示す `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` は `-vv` を付けないと表示されません。
3. Rustup をインストールします。リポジトリ内で最初に `cargo` を実行すると、`rust-toolchain.toml` で固定された nightly がインストールされます。
4. Smart App Control が有効な Windows 11 では、Cargo が生成する未署名のビルドスクリプトやテスト用実行ファイルが OS error 4551 でブロックされることがあります。ネイティブの Rust 開発に使い続けるマシンでは、Windows セキュリティの「アプリとブラウザー コントロール」から Smart App Control をオフにします。Microsoft Defender とメモリ整合性は有効のままで構いません。Smart App Control は一度オフにすると、通常は Windows をリセットするか再インストールしない限り元に戻せません。WSL2 だけで開発する場合は、オンのままにしておいてください。

インストールが終わったら、ターミナルを開き直します。すでに開いている Developer PowerShell でそのまま続ける場合は、CUDA Toolkit の場所と DLL の検索先を両方設定します。

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
nvidia-smi
nvcc --version
cl
rustc -Vv
cargo -V
```

`CUDA_PATH\lib\x64\cuda.lib` と `cublas.lib` が存在することも確認します。`CUDA_PATH` だけを設定して `PATH` に `CUDA_PATH\bin` を加えないと、ビルドは通るものの、学習器の起動時に cuBLAS の DLL が見つからず `STATUS_DLL_NOT_FOUND (0xc0000135)` で失敗します。

CUDA C++ の kernel ソースには UTF-8 のコメントが含まれています。Windows では、ビルドスクリプトが NVCC の host compiler (MSVC) に `/utf-8` を自動で渡します。古いコミットをビルドするときやソースを直接コンパイルするときに、warning C4819 と `identifier ... is undefined` が続けて出た場合は、MSVC がソースを CP932 として読み込んでいます。Developer PowerShell で `$env:CL = '/utf-8'` を設定してからやり直してください。

### Windows でのビルドと動作確認

既定の feature に cuda-oxide は含まれません。以下の最初のコマンドで確認できます。

```powershell
cargo tree -p nnue-trainer --no-default-features --features native |
  Select-String 'cuda-core|cuda-host|cuda-device'
# 何も出力されなければよい

cargo build -p nnue-trainer --release
cargo test -p cuda-native-runtime --features native-cuda --release -- --nocapture
cargo test -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

最後のコマンドは、教師データを使わずに GPU の smoke test を実行します。末尾に `[smoke/simple] PASSED` で始まる行が出力されれば成功です。

次の短い学習では、学習コマンド、dataloader、拡張された WRM、factorizer、FP16 の全経路、TF32、AdamW、norm loss、2 種類の checkpoint 形式をまとめて確認できます。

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

正常に終了し、2 つのファイルがいずれも空でないことを確認します。

メモリ上の同じ固定データを使って OS ごとの学習速度を比較するときは、次のコマンドを実行します。

```powershell
cargo run -p nnue-trainer --release -- `
  native-bench --architecture all --precision all
```

LayerStack と Simple のそれぞれについて FP32 と `--all-optim` を計測し、各 run の結果と環境を JSON に書き出します。固定の測定条件、Linux/WSL での backend 比較、統計、結果の読み方については、[CUDA C++ backend のベンチマーク](native-cuda-benchmark.ja.md) を参照してください。

ネイティブ Windows でも、Linux と同じ kernel が実行ファイルに埋め込まれます。2 つの学習器が使う kernel はすべて含まれています。

- Simple: CReLU / SCReLU / Pairwise、任意の隠れ層の次元
- LayerStack: 層の次元と bucket の決め方の変更、PSQT、feature factorizer、Threat と EffectBucket の特徴
- 両方: FP32 と FP16 の各 option、TF32 の有無、WRM (拡張した設定を含む)、norm loss、Ranger / RAdam / AdamW / momentum 付き SGD (sigmoid loss を使えるのは LayerStack のみ)

### CPU のみで動作する crate

CPU のみで動作する crate (`shogi-format`、`shogi-features`、`gpu-kernels`、`nnue-format`、`nnue-train`) は、MSVC の toolchain でも `cargo test` が通り、CUDA Toolkit は不要です。次のコマンドで、GPU を使う crate を除いたすべてをテストできます。

```powershell
cargo test --workspace --exclude gpu-runtime --exclude progress-kpabs-train --exclude nnue-trainer
```

## cuda-oxide backend (任意)

既定の backend と、Rust から PTX を生成する backend を比較したい場合のみセットアップします。Linux と WSL2 で利用できます。

### システムパッケージのインストール

以下は Ubuntu (apt) での手順例です。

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

LLVM 21 は sm_75、LLVM 22 は sm_86 での利用実績があり、どちらでも動作します。

> **LLVM 22 と atomics の syncscope**: cuda-oxide の [`atomics` の例の README](https://github.com/NVlabs/cuda-oxide/blob/main/crates/rustc-codegen-cuda/examples/atomics/README.md) には、atomic 演算の syncscope を正しく生成するには LLVM 22 以上が必要だと記載されています。この例は LLVM 21 でも最後まで動作しますが、メモリ順序に関して正確な PTX が必要な kernel では LLVM 22 を使用してください。

### cuda-oxide のセットアップ

GPU の kernel は `cargo-oxide` でコンパイルします。`cargo-oxide` は、cuda-oxide の rustc codegen backend を呼び出す cargo のサブコマンドです。`cargo-oxide` と codegen backend はどちらもこのリポジトリのスクリプトでインストールできるため、cuda-oxide のリポジトリを手動で clone する必要はありません。

```bash
bash scripts/setup-cuda-oxide.sh
```

このスクリプトは次の処理を行います。

- `Cargo.lock` に固定されている cuda-oxide の rev を読み取ります。ライブラリ、`cargo-oxide`、codegen backend の rev が一致していないと ABI が合いません。
- rustup / cargo / git / llc / clang / nvcc がインストールされているかを確認し、不足しているものを表示します (システムパッケージのインストールは行いません)。
- 読み取った rev を指定して `cargo install --git ... cargo-oxide` を実行します。
- **codegen backend のキャッシュ** (`~/.cargo/cuda-oxide/`) も同じ rev かを確認し、異なっていれば作り直します (理由は[トラブルシューティング](#トラブルシューティング)を参照してください)。
- `cargo-oxide doctor` で環境を診断します。

`~/.cargo/bin` はあらかじめ PATH に通しておいてください。スクリプトは、固定された rev とすでに一致している項目をスキップします。`Cargo.toml` (`[workspace.dependencies]`) の rev が変わったときや、kernel のビルドで原因不明の失敗が起きたときは、再度実行してください。

`cargo-oxide` のみを手動でインストールする場合は、`Cargo.lock` の rev に合わせてください。

```bash
rev=$(grep -m1 -oE 'cuda-oxide\.git\?rev=[0-9a-f]+' Cargo.lock | sed 's/.*rev=//')
cargo install --git https://github.com/NVlabs/cuda-oxide.git --rev "$rev" --force cargo-oxide
```

ただし、この方法では codegen backend のキャッシュの rev は一致しません。`scripts/build-kernels.sh` は、`setup-cuda-oxide.sh` でキャッシュが確認されるまでエラーで停止します。

### kernel のビルド

`cargo-oxide doctor` の全項目が ✓ になったら、リポジトリの root で kernel をビルドし、`oxide` feature で smoke test を実行します。

```bash
bash scripts/build-kernels.sh
cargo run -p nnue-trainer --release --no-default-features --features oxide -- simple
```

`build-kernels.sh` は `nvidia-smi` で GPU の世代を判別します。Ampere 以降ではより新しい世代でも動作する sm_80 向けの PTX を生成し、Turing などの古い GPU では `CUDA_OXIDE_TARGET` を自動で設定します。GPU を判別できない場合は、警告を出して sm_80 向けにビルドします。ターゲットを明示的に指定したい場合は、環境変数を設定して実行してください。

```bash
CUDA_OXIDE_TARGET=sm_75 bash scripts/build-kernels.sh
```

sm_80 向けの PTX は Turing の GPU では読み込めず、`CUDA_ERROR_INVALID_PTX` (driver error 218) で失敗します。

このスクリプトは、`#[kernel]` の関数を NVPTX IR (`.ll`) にコンパイルして libdevice とリンクしたあと、LLVM 21 以上の `llvm-link` / `opt` / `llc` で `.ptx` に変換します。これらのツールは、末尾に `-22` が付くもの、`-21` が付くもの、何も付かないものの順に探します。環境変数 `LLVM_LINK_BIN` / `OPT_BIN` / `LLC_BIN` で指定することもできます。

1 つの実行ファイルで 2 つの backend を比較する場合は、`oxide` の代わりに `oxide-parity` feature を使用します。詳しくは [CUDA C++ backend のベンチマーク](native-cuda-benchmark.ja.md) を参照してください。

### sm_75 での制限

`CUDA_OXIDE_TARGET=sm_75` で動作するのは、sm_80 以上を必要とする以下の命令が LLVM IR に含まれていない場合のみです。

- `cp.async`: global から shared への非同期コピー (sm_80 以上)
- `wgmma`: warpgroup の行列積和 (sm_90 以上、Hopper)
- `tcgen05`: 第 5 世代の Tensor Core (sm_100 以上、Blackwell)
- `tma.*`: Tensor Memory Accelerator (sm_90 以上)
- `cluster.*`: Thread Block Cluster (sm_90 以上)

これらの命令を含む IR は、`llc` の実行時か、CUDA driver が PTX を読み込む際に失敗します。kernel を変更したときは、生成された `.ll` を確認してください。`.ll` はリポジトリの root または `bins/nnue_train/` に出力されます。

```bash
grep -E '(cp\.async|wgmma|tcgen05|tma\.|cluster\.)' bins/nnue_train/nnue_train.ll
# 何も出力されなければよい
```

### 学習器が kernel を探す順序

`native` ビルドでは kernel が実行ファイルに埋め込まれるため、この節の内容は `oxide` ビルドにのみ当てはまります。

学習器は `bins/nnue_train/`、リポジトリの root の順にディレクトリを確認し、それぞれの中で `nnue_train.ll`、`nnue_train.cubin`、`nnue_train.ptx` の順に探します。`.cubin` と `.ptx` はそのまま読み込みます。`.ll` が見つかった場合、同じディレクトリにある `.ptx` のほうが新しければそちらを使い、そうでなければ前述の LLVM ツールを使って起動時に `.ll` を変換します。変換ターゲットには `CUDA_OXIDE_TARGET` の値が使われ、未設定の場合は sm_75 になります。

このため、お使いの GPU に合った `.ptx` がすでにある場合は、上記のいずれかの場所に配置するだけで、`cargo-oxide` や LLVM を使わずに kernel を読み込めます。sm_80 向けの `.ptx` は Ampere 以降 (sm_86/89/90/100 など) で動作し、Turing では sm_75 向けの `.ptx` が必要です。なお、kernel のソースを変更すると既存の `.ptx` は古くなります。また、`.ptx` は git の管理対象外でありこのリポジトリでは配布していないため、kernel を変更しない場合でも初回は `scripts/build-kernels.sh` を実行してください。

## トラブルシューティング

### 他の環境では再現しない device codegen エラー (cuda-oxide backend キャッシュのバージョン不一致)

症状: kernel のビルド時に `rustc_codegen_cuda` 内で device codegen エラー (例: "Unsupported construct" という変換失敗) が発生します。同じソースが他の環境ではビルドできており、OS・GPU・LLVM の構成にも違いが見当たりません。

原因: `cargo-oxide` は、利用可能な codegen backend (`~/.cargo/cuda-oxide/librustc_codegen_cuda.so`) がない場合、このリポジトリが固定している rev ではなく、**その時点の cuda-oxide の `main`** を clone してビルドします。CLI と backend の `.so` は別々にビルドされるため、`cargo-oxide` の CLI を `--rev` 付きでインストールしてもこの挙動は変わりません。cuda-oxide の MIR 変換処理は頻繁に変更されるため、別の rev からビルドされた backend では、固定された rev なら起きないエラーが発生することがあります。

対処: `bash scripts/setup-cuda-oxide.sh` を実行してください。このスクリプトは、固定された rev とローカルの rustc のバージョンを backend のキャッシュに記録し、一致しない場合は固定された rev からキャッシュを作り直します。それでも解消しない場合は、`rm -rf ~/.cargo/cuda-oxide` を実行してから、もう一度スクリプトを実行してください。

### `cargo build` の ICE: "Missing SyntaxContext NN for crate alloc/core/std"

症状: `cargo build` の途中で `rustc` が panic し、`Missing SyntaxContext NN for crate "alloc"` (または `core` / `std`) と表示されます。query stack の末尾には、`Vec::from_parts` や `RawVecInner::with_capacity_in` といった標準ライブラリのシンボルに対する `type_of` / `associated_item` が出力されます。`libloading` や `clap_lex` のような基本的な依存 crate でも同じ panic が発生します。

原因: インストール済みの nightly の標準ライブラリ (`.rlib` / `.rmeta`) が破損しており、コンパイル済み metadata の欠損部分を他の箇所から参照してしまっています。

対処: 固定されている nightly を再インストールしてください。`~/.cargo/registry` を削除したり、toolchain を自分でビルドしたりする必要はありません。

```bash
toolchain=$(grep -oP 'channel\s*=\s*"\K[^"]+' rust-toolchain.toml)
rustup toolchain uninstall "$toolchain"
rustup show active-toolchain   # rust-toolchain.toml を読み、固定した nightly を入れ直す
cargo clean
cargo build
```

## 関連リンク

- [学習クイックスタート](training-quickstart.ja.md)
- [cuda-oxide のリポジトリ](https://github.com/NVlabs/cuda-oxide)
- [cuda-oxide-book のインストール要件](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html)
