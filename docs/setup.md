**English** | [日本語](setup.ja.md)

# Development environment setup

By default, tatara trains with CUDA C++ kernels that NVCC compiles into the
executable and a portable Rust host runtime built on the CUDA Driver API. This
page covers that default (`native`) build first. The cuda-oxide Rust → PTX
backend is optional; it exists to check the numerics and speed of the default
backend, and you do not need it for training. Its setup is in
[Optional: the cuda-oxide backend](#optional-the-cuda-oxide-backend).

## Supported OSes

| OS | Status | Steps |
|---|---|---|
| Linux | First-class support (verified on Ubuntu 22.04 / 24.04) | [Build on Linux or WSL2](#build-on-linux-or-wsl2) |
| Windows (WSL2) | Supported | [Preparing Windows (WSL2)](#preparing-windows-wsl2), then the Linux steps |
| Windows (native) | Experimental; default backend only | [Native Windows (experimental)](#native-windows-experimental) |
| macOS | GPU builds unsupported | Work on a remote Linux machine with an NVIDIA GPU (see below) |

The GPU crates (`gpu-runtime`, `bins/nnue_train`, `bins/progress_kpabs_train`)
require an **NVIDIA GPU + the CUDA Toolkit**. macOS has neither (on Apple
Silicon or Intel Macs), so it cannot build them. To develop from macOS, build
and train on a remote Linux machine with an NVIDIA GPU (your own server or a GPU
cloud instance) and use the Mac for SSH and editing. The CPU-only crates
(`shogi-format` / `shogi-features` / `nnue-format`, etc.) do not depend on CUDA:
you can edit them on macOS and run `cargo test -p <crate>`. A `cargo build` of
the whole workspace fails at the CUDA-dependent crates.

## System requirements

| Item | Requirement | Notes |
|---|---|---|
| OS | Linux / WSL2; native Windows for the default backend (experimental) | See [Supported OSes](#supported-oses) |
| GPU | **Official: Ampere+ (sm_80+)**. Turing (sm_75) also works; with cuda-oxide it needs `CUDA_OXIDE_TARGET=sm_75` | See the [supported GPU matrix](#supported-gpu-matrix) |
| CUDA Toolkit | 12.x (12.9 verified), with an NVCC that supports compute_75 or later | Uses nvcc and **libcublas**. cuda-oxide also uses libNVVM and nvJitLink |
| Rust | nightly-2026-04-03 | Pinned by `rust-toolchain.toml`. The trainer uses the nightly `f16` type, and cuda-oxide requires this exact version |
| LLVM (cuda-oxide only) | **21 or later; 22 recommended** | apt.llvm.org provides LLVM 20/21/22 for both jammy and noble |
| Clang (cuda-oxide only) | **clang-21 or 22** + `libclang-common-{21,22}-dev` | Needed by bindgen in `cuda-bindings` |

## Build on Linux or WSL2

Install the CUDA Toolkit 12.x first (on WSL2, follow
[Preparing Windows (WSL2)](#preparing-windows-wsl2)) and check that `nvidia-smi`
and `nvcc --version` work.

### Install Rust

If `rustup` is not yet on the host, install it:

```bash
wget -qO- https://sh.rustup.rs | sh -s -- -y --default-toolchain none
. "$HOME/.cargo/env"   # adds ~/.cargo/bin to PATH for the current shell
```

`--default-toolchain none` skips choosing a host-wide default toolchain. The
first `cargo` invocation inside the repository installs the nightly pinned in
`rust-toolchain.toml` together with the `rust-src` / `rustc-dev` /
`rust-analyzer` / `clippy` / `llvm-tools` components:

```bash
cd /path/to/tatara
rustup show active-toolchain   # triggers the pinned-nightly install on first run
```

### Build and run the smoke test

```bash
cargo build -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

The second command checks the forward and backward passes on the GPU without
training data. It has succeeded when the last line starts with
`[smoke/simple] PASSED`. You can now go to the [training quickstart](training-quickstart.md).

## Choosing the GPU target of the default build

The build selects the lowest compute capability reported by `nvidia-smi` and
embeds both machine code and PTX for that target. The driver loads compatible
machine code directly; on other supported GPUs it compiles the PTX at load time.

- If the GPU is newer than the installed toolkit, the target is lowered to the
  highest architecture listed by `nvcc --list-gpu-arch`.
- If the GPU or the architecture list cannot be read, the build prints a warning
  and targets compute capability 75.
- Set `TATARA_CUDA_COMPUTE` (for example `75` or `120`) only to override this
  selection.
- Cargo does not notice a GPU change. After replacing the GPU or moving
  `target/` to another machine, run
  `cargo clean -p cuda-native-runtime --release` and rebuild.

## Resolving the CUDA toolkit root

No configuration is needed when the CUDA Toolkit is in a standard location.

**NVCC** (default build) is taken from the first of these that exists:

1. The path in the `NVCC` environment variable
2. `bin/nvcc` under `CUDA_TOOLKIT_PATH`, `CUDA_HOME`, then `CUDA_PATH`
3. On Linux, `/usr/local/cuda/bin/nvcc`, then the last `/usr/local/cuda-*` in name order
4. `nvcc` on `PATH`

**cuBLAS** is linked dynamically by `bins/nnue_train`, which uses
`cublasSgemm_v2` for dense matrix products. The build looks for a toolkit root in
this order:

1. `CUDA_TOOLKIT_PATH` (a legacy alias, read only at build time)
2. `CUDA_HOME`
3. `CUDA_PATH`
4. `/usr/local/cuda` → `/usr/local/cuda-13.2` → `/usr/local/cuda-12.9` → `/opt/cuda`

It uses the first root that has `lib64/libcublas.so` or `lib64/libcublas.so.12`
(on Windows, `lib\x64\cublas.lib`). If none has it, the build prints a
`cargo:warning` and falls back to `/usr/local/cuda/lib64` (on Windows,
`lib\x64` under `CUDA_PATH`); the build then stops only if the linker cannot find
cuBLAS.

If the toolkit is in a non-standard location:

```bash
export CUDA_HOME=/path/to/cuda-12.9
# or, to affect only the build:
export CUDA_TOOLKIT_PATH=/path/to/cuda-12.9
```

These variables do not tell the OS where to load the cuBLAS library from at run
time. If the trainer cannot load `libcublas.so`, add the toolkit's `lib64` to the
dynamic linker's search path, for example with `LD_LIBRARY_PATH`.

With the cuda-oxide backend, the trainer also looks for `libdevice.10.bc` at run
time: at the path in `CUDA_OXIDE_LIBDEVICE`, then under the roots in the list
above except `CUDA_TOOLKIT_PATH`.

## Supported GPU matrix

| Generation | sm | Representative GPUs | Default build | cuda-oxide with `CUDA_OXIDE_TARGET=sm_XX` |
|---|---|---|---|---|
| Pascal | sm_60/61 | GTX 10xx, P100 | Untested (the kernels require compute capability 6.0+ for double `atomicAdd` and nothing beyond that) | Untested (LLVM IR compatibility also unverified) |
| Volta | sm_70 | V100, Titan V | Untested | May work (untested) |
| Turing | sm_75 | RTX 2070 SUPER, GTX 16xx, T4 | ✅ | ✅ Verified |
| Ampere | sm_80 | A100, A30 | ✅ | Not needed |
| Ampere | sm_86 | RTX 3080 Ti, RTX 30xx, A40, A10 | ✅ Verified (primary) | Not needed |
| Ada | sm_89 | RTX 40xx | ✅ | Not needed |
| Hopper | sm_90 | H100, H200 | ✅ | Not needed |
| Blackwell | sm_100/120 | B100, B200, RTX 50xx | ✅ Built for the GPU when the installed NVCC supports it, otherwise for the highest architecture that NVCC supports | Not needed |

## Preparing Windows (WSL2)

WSL2 sees the NVIDIA GPU through CUDA, so the Linux steps in this file work
inside it. cuda-oxide requires WSL2: its
[installation documentation](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html)
states that it targets Linux only and does not support Windows, and it depends
directly on the rustc internal ABI. Upstream tests it on Ubuntu 24.04.

1. **Install the NVIDIA GPU driver on the Windows host.** WSL2's CUDA uses the
   Windows-side driver; do not install a GPU driver inside WSL2.
2. **Install WSL2 and Ubuntu.** In PowerShell (as administrator):

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

3. **Confirm that `nvidia-smi` shows the GPU inside WSL2.** If it does not, update
   the Windows-side driver and the WSL kernel (`wsl --update`).
4. **Install the CUDA Toolkit inside WSL2.** From NVIDIA's "CUDA on WSL"
   distribution, install only `cuda-toolkit-12-x`. Do not install the driver
   (`cuda-drivers`); it is on the Windows side.
5. Continue with [Build on Linux or WSL2](#build-on-linux-or-wsl2) in the WSL2
   shell.

## Native Windows (experimental)

The default backend also builds and runs on Windows without WSL2. The build, GPU
smoke tests, and one trainer step have been verified on Windows 11 with an
RTX 5090, driver 596.36, CUDA Toolkit 12.9.86, Visual Studio 2022 (MSVC 19.44),
and Rust nightly-2026-04-03.

### Prerequisites

1. Install the NVIDIA driver and the **CUDA Toolkit 12.x** on the Windows host.
   The driver alone does not provide `nvcc.exe`, `cuda.lib`, or `cublas.lib`.
2. Install Visual Studio 2022 or Build Tools 2022 with "Desktop development
   with C++". Use Developer PowerShell for VS 2022 if `cl.exe` is not visible
   from a regular PowerShell session. When building from Git Bash or scripts,
   call the `vcvars64.bat` shipped with Visual Studio first, then run cargo in
   the same cmd session. Environment changes are per-process, so running it in a
   separate window has no effect:

   ```bat
   @echo off
   call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
   cargo build -p nnue-trainer --release --target-dir target/native
   ```

   Save this as a .cmd file and run it, or type the last two lines into a cmd
   window (replace `Community` with your edition: Professional, Enterprise, or
   BuildTools). Builds without `cl.exe` on PATH fail with
   `NVCC failed for kernels/native_kernels.cu with status exit code: 1`; the
   underlying `nvcc fatal : Cannot find compiler 'cl.exe' in PATH` is only
   visible with `-vv`.
3. Install Rustup. The first `cargo` invocation in the repository installs the
   pinned nightly from `rust-toolchain.toml`.
4. On Windows 11 with Smart App Control enabled, unsigned build-script and test
   executables generated by Cargo may be blocked with OS error 4551. On a
   machine used continuously for native Rust development, turn off Smart App
   Control under Windows Security → App & browser control. Microsoft Defender
   and Memory integrity can remain enabled. Smart App Control normally cannot be
   turned back on without resetting or reinstalling Windows; leave it enabled if
   you only develop through WSL2.

Open a new terminal after installing the prerequisites. To continue in the
current Developer PowerShell session, set both the toolkit root and the DLL
search path explicitly:

```powershell
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9'
$env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
nvidia-smi
nvcc --version
cl
rustc -Vv
cargo -V
```

Also confirm that `CUDA_PATH\lib\x64\cuda.lib` and `cublas.lib` exist. If you set
`CUDA_PATH` without adding `CUDA_PATH\bin` to `PATH`, the build succeeds but the
trainer fails at startup with `STATUS_DLL_NOT_FOUND (0xc0000135)` because it
cannot find the cuBLAS DLL.

The CUDA C++ kernel source contains UTF-8 comments. On Windows, the build script
passes `/utf-8` to NVCC's host compiler (MSVC) automatically. When building an
older commit or compiling the source directly, warning C4819 followed by
`identifier ... is undefined` means that MSVC read the source in the CP932 code
page. Set `$env:CL = '/utf-8'` in Developer PowerShell and retry.

### Build and smoke tests

The default features do not include cuda-oxide, which you can confirm with the
first command:

```powershell
cargo tree -p nnue-trainer --no-default-features --features native |
  Select-String 'cuda-core|cuda-host|cuda-device'
# Expect no output

cargo build -p nnue-trainer --release
cargo test -p cuda-native-runtime --features native-cuda --release -- --nocapture
cargo test -p nnue-trainer --release
cargo run -p nnue-trainer --release -- simple
```

The last command runs a GPU smoke test without training data. It has succeeded
when the last line starts with `[smoke/simple] PASSED`.

The following short run covers the training command line, dataloader, extended
WRM, factorizer, all FP16 paths, TF32, AdamW, norm loss, and both checkpoint
formats at once:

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

The run must finish normally and both files must be non-empty.

To compare throughput between OSes on the same fixed in-memory data, run:

```powershell
cargo run -p nnue-trainer --release -- `
  native-bench --architecture all --precision all
```

It measures FP32 and `--all-optim` for both LayerStack and Simple and writes a
JSON report with each run and its environment. See
[Native CUDA benchmark](native-cuda-benchmark.md) for the fixed profile, the
backend comparison on Linux/WSL, the statistics, and how to read the results.

Native Windows runs the same embedded kernels as Linux, and they cover every
kernel that the two trainers can launch:

- Simple: CReLU / SCReLU / Pairwise and arbitrary hidden dimensions
- LayerStack: configurable dimensions and bucket modes, PSQT, feature
  factorization, and Threat and EffectBucket features
- Both: FP32 and the FP16 options, TF32 on or off, WRM (including the extended
  settings), norm loss, and Ranger / RAdam / AdamW / SGD with momentum. The
  sigmoid loss is available for LayerStack only

### CPU-only crates

The CPU-only crates (`shogi-format` / `shogi-features` / `gpu-kernels` /
`nnue-format` / `nnue-train`) pass `cargo test` with the MSVC toolchain and need
no CUDA Toolkit. This command tests everything except the GPU crates:

```powershell
cargo test --workspace --exclude gpu-runtime --exclude progress-kpabs-train --exclude nnue-trainer
```

## Optional: the cuda-oxide backend

Set this up only if you want to compare the default backend with the Rust → PTX
one. It works on Linux and WSL2.

### System install

Assumes Ubuntu (apt):

```bash
# Basic tools
sudo apt-get update
sudo apt-get install -y wget gnupg lsb-release

# The full LLVM 21 series (apt.llvm.org). To install LLVM 22, replace `21` with `22`
wget -qO /tmp/llvm.sh https://apt.llvm.org/llvm.sh
chmod +x /tmp/llvm.sh
sudo /tmp/llvm.sh 21
sudo apt-get install -y clang-21 libclang-common-21-dev

# Make clang reachable without a version suffix
sudo update-alternatives --install /usr/bin/clang   clang   /usr/bin/clang-21   100
sudo update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-21 100

# Verify
which llc-21 clang
llc-21 --version | grep nvptx
```

LLVM 21 has been used on sm_75 and LLVM 22 on sm_86; either works.

> **LLVM 22 and atomics syncscope**: cuda-oxide's
> [`atomics` example README](https://github.com/NVlabs/cuda-oxide/blob/main/crates/rustc-codegen-cuda/examples/atomics/README.md)
> states that atomic operations need LLVM 22 or newer for correct syncscope
> generation. The example completes on LLVM 21 too, but prefer LLVM 22 for
> kernels that need precise PTX around memory ordering.

### Setting up cuda-oxide

GPU kernels are compiled by `cargo-oxide`, a cargo subcommand that drives
cuda-oxide's rustc codegen backend. Install both with this repository's script;
you do not need to clone cuda-oxide yourself:

```bash
bash scripts/setup-cuda-oxide.sh
```

The script does the following:

- Reads the cuda-oxide rev pinned by `Cargo.lock`. The library, `cargo-oxide`, and
  the codegen backend must use the same rev, otherwise their ABIs do not match
- Checks for rustup / cargo / git / llc / clang / nvcc and reports what is missing
  (it does not install system packages)
- Runs `cargo install --git ... cargo-oxide` at that rev
- Checks that the **codegen backend cache** (`~/.cargo/cuda-oxide/`) is on that rev
  too, and rebuilds it if not (see [Troubleshooting](#troubleshooting) for why)
- Diagnoses the environment with `cargo-oxide doctor`

Make sure `~/.cargo/bin` is on your PATH. The script skips whatever already
matches the pinned rev, so rerun it whenever the rev in `Cargo.toml`
(`[workspace.dependencies]`) changes or kernel builds fail for no clear reason.

To install only `cargo-oxide` by hand, use the rev in `Cargo.lock`:

```bash
rev=$(grep -m1 -oE 'cuda-oxide\.git\?rev=[0-9a-f]+' Cargo.lock | sed 's/.*rev=//')
cargo install --git https://github.com/NVlabs/cuda-oxide.git --rev "$rev" --force cargo-oxide
```

This does not pin the codegen backend cache, and `scripts/build-kernels.sh` stops
until `setup-cuda-oxide.sh` has checked it.

### Building the kernels

When `cargo-oxide doctor` shows ✓ for every item, build the kernels from the
repository root and run the smoke test with the `oxide` feature:

```bash
bash scripts/build-kernels.sh
cargo run -p nnue-trainer --release --no-default-features --features oxide -- simple
```

`build-kernels.sh` reads the GPU generation with `nvidia-smi`. On Ampere and later
it builds sm_80 PTX, which is forward-compatible; on older GPUs such as Turing it
sets `CUDA_OXIDE_TARGET` for you. If it cannot detect the GPU, it warns and builds
for sm_80. To choose the target yourself, set the variable:

```bash
CUDA_OXIDE_TARGET=sm_75 bash scripts/build-kernels.sh
```

PTX built for sm_80 does not load on a Turing GPU; it fails with
`CUDA_ERROR_INVALID_PTX` (driver error 218).

The script compiles `#[kernel]` functions to NVPTX IR (`.ll`), links them with
libdevice, and converts the result to `.ptx` with LLVM 21+ `llvm-link` / `opt` /
`llc`. It tries the `-22` tools, then `-21`, then the unsuffixed names; the
`LLVM_LINK_BIN` / `OPT_BIN` / `LLC_BIN` environment variables override them.

To compare the two backends in one executable, use the `oxide-parity` feature
instead; see [Native CUDA benchmark](native-cuda-benchmark.md).

### Limitations on sm_75

`CUDA_OXIDE_TARGET=sm_75` only works when the LLVM IR contains no operation that
needs sm_80 or later:

- `cp.async` — asynchronous global → shared copy (sm_80+)
- `wgmma` — warpgroup matrix-multiply-accumulate (sm_90+ Hopper)
- `tcgen05` — 5th-gen tensor cores (sm_100+ Blackwell)
- `tma.*` — Tensor Memory Accelerator (sm_90+)
- `cluster.*` — Thread Block Cluster (sm_90+)

IR that contains them fails either in `llc` or when the CUDA driver loads the
PTX. If you change the kernels, check the generated `.ll`, which is written to the
repository root or to `bins/nnue_train/`:

```bash
grep -E '(cp\.async|wgmma|tcgen05|tma\.|cluster\.)' bins/nnue_train/nnue_train.ll
# (no output = OK)
```

### How the trainer finds the kernels

The `native` build embeds its kernels, so this applies to the `oxide` build only.

The trainer looks for `nnue_train.ll`, then `nnue_train.cubin`, then
`nnue_train.ptx`, first in `bins/nnue_train/` and then in the repository root. A
`.cubin` or `.ptx` is loaded as is. For a `.ll`, it uses the `.ptx` next to it when
that is newer; otherwise it converts the `.ll` at startup with the LLVM tools
above, targeting `CUDA_OXIDE_TARGET` or sm_75 when the variable is unset.

If you already have a `.ptx` for your GPU, placing it in either directory is
therefore enough to load the kernels without `cargo-oxide` or LLVM. A `.ptx` built
for sm_80 runs on Ampere and later (sm_86/89/90/100…); Turing needs one built for
sm_75. A `.ptx` goes stale when the kernel source changes. It is excluded from
git and this repository does not distribute one, so the first run needs
`scripts/build-kernels.sh` even if you do not modify the kernels.

## Troubleshooting

### Device codegen errors that don't reproduce for others (cuda-oxide backend cache version skew)

Symptom: a kernel build fails inside `rustc_codegen_cuda` with a device codegen
error (e.g. an "Unsupported construct" translation failure), but the same source
builds for other people, and nothing about your OS/GPU/LLVM setup looks
different.

Cause: when `cargo-oxide` finds no usable codegen backend
(`~/.cargo/cuda-oxide/librustc_codegen_cuda.so`), it clones and builds the
**current `main` of upstream cuda-oxide**, not the rev this repository pins.
Installing the `cargo-oxide` CLI with `--rev` does not change that, because the
CLI and the backend `.so` are separate artifacts. cuda-oxide's MIR translation
changes often, so a backend built from another rev can fail where the pinned one
does not.

Fix: run `bash scripts/setup-cuda-oxide.sh`. It records the pinned rev and your
rustc version next to the backend cache and rebuilds the cache from the pinned
rev when they do not match. If that does not help, run
`rm -rf ~/.cargo/cuda-oxide` and run the script again.

### `cargo build` ICE: "Missing SyntaxContext NN for crate alloc/core/std"

Symptom: `cargo build` panics inside `rustc` with `Missing SyntaxContext NN for
crate "alloc"` (or `core` / `std`). The query stack ends in `type_of` /
`associated_item` for a stdlib symbol such as `Vec::from_parts` or
`RawVecInner::with_capacity_in`, and the same panic occurs on basic dependencies
like `libloading` or `clap_lex`.

Cause: the stdlib `.rlib` / `.rmeta` files of the installed nightly toolchain are
corrupted. Entries are missing from the precompiled metadata that other parts of
it still refer to.

Fix: reinstall the pinned nightly. You do not need to delete `~/.cargo/registry`
or build a custom toolchain.

```bash
toolchain=$(grep -oP 'channel\s*=\s*"\K[^"]+' rust-toolchain.toml)
rustup toolchain uninstall "$toolchain"
rustup show active-toolchain   # reads rust-toolchain.toml and reinstalls the pinned nightly
cargo clean
cargo build
```

## Related

- [Training quickstart](training-quickstart.md)
- [cuda-oxide upstream](https://github.com/NVlabs/cuda-oxide)
- [cuda-oxide-book installation requirements](https://nvlabs.github.io/cuda-oxide/getting-started/installation.html)
