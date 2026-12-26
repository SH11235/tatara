**English** | [日本語](README.ja.md)

# tatara

![tatara — forging shogi NNUE in Rust](docs/tatara-hero.jpg)

**A fast Rust trainer for shogi NNUE evaluation networks.**

tatara trains shogi NNUE (Efficiently Updatable Neural Network) evaluation
networks on NVIDIA GPUs. The trainer, data pipeline, and GPU host runtime are
written in Rust. The GPU kernels are hand-fused CUDA C++, compiled by NVCC and
embedded in the executable.

To get started, follow the [setup guide](docs/setup.md) and then the
[training quickstart](docs/training-quickstart.md).

*tatara (踏鞴), the traditional Japanese furnace that smelts iron sand (raw
material) into tamahagane steel — forging a net out of raw data.*

> **NVIDIA only** — both GPU backends target NVIDIA CUDA; ROCm / AMD is out of
> scope. To train comparable shogi NNUE nets on an AMD GPU, see the upstream
> [bullet-shogi](https://github.com/SH11235/bullet-shogi), which has both CUDA
> and HIP backends.

## Speed

Hand-fusing the GPU kernels makes training **very fast**. The figures below
compare the cuda-oxide backend with the upstream CUDA C++ trainer
[bullet-shogi](https://github.com/SH11235/bullet-shogi); the default backend uses
the same fused training design (see [GPU backends](#gpu-backends)).

**cuda-oxide vs bullet-shogi (measured on RTX 3080 Ti)**: for LayerStack, even the
bit-identical default path is **+37%**, and adding the opt-in FP16 modes reaches
up to **~2.1×**. For Simple (HalfKP `512x2-8-64`) it is around **+20%** on the
default and around **+55%** with `--all-optim` (FP16/TF32).

**Throughput** (`--batch-size 65536`, pos/s; fp32 → `--all-optim` (fp16/tf32)). The
`--all-optim` gain is larger on older, more bandwidth-bound GPUs and on bigger nets:

| arch / config (feature) | RTX 5090 | RTX 3080 Ti |
|---|---|---|
| LayerStack `--ft-out 1536` (`halfka-hm-merged`) | 2.45M → 3.13M (+28%) | 0.99M → 1.59M (+61%) |
| LayerStack `--ft-out 768` (`halfka-hm-merged`) | 4.24M → 5.10M (+20%) | 2.05M → 2.97M (+45%) |
| Simple `256x2-32-32` (`halfkp`) | 11.29M → 13.37M (+18%) | 7.30M → 10.10M (+38%) |

`--all-optim` lowers the numerical precision (FP16 / TF32) and can shift playing
strength, so it is off by default. LayerStack also has separate options for faster
GPU code paths, starting with `--gpu-fast-paths`. See
[Training speed](docs/training-speed.md) for what each option changes and
which ones to try first.

Measurement command (teacher-data / progress paths are environment-specific;
compare pos/s with and without `--all-optim`):

```sh
# LayerStack (halfka-hm-merged, needs progress)
cargo run --release --bin nnue-train -- \
  --data /path/to/teacher.psv \
  --feature-set halfka-hm-merged --batch-size 65536 --superbatches 8 [--all-optim] \
  layerstack --layerstack-head split-skip --progress-coeff /path/to/progress.bin \
  --ft-out {1536|768} --l1 {16|8} --l2 32

# HalfKP (simple, no progress needed; the simple trainer requires --win-rate-model)
cargo run --release --bin nnue-train -- \
  --data /path/to/teacher.psv \
  --feature-set halfkp --batch-size 65536 --superbatches 8 [--all-optim] \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple --arch 256x2-32-32
```

The simple trainer only supports the win-rate-model loss: its int8 output layer
cannot represent the centipawn-scale output that the plain sigmoid loss converges
to. The `--wrm-*` values above reduce the WRM to a plain sigmoid, which is why
`--scale`, every `--wrm-*-scaling`, and `--wrm-nnue2score` share the same value.

### `fv_scale` of a simple net

`fv_scale` is written to the exported net and tells the engine how to convert the
net output to centipawns. It is resolved in this order:

1. `simple --fv-scale <N>`, when given
2. The value saved in the `--resume` checkpoint (v9 or later)
3. The value of the `--init-from` input net
4. `round(127 × QB / --scale)`

Without `--fv-scale`, `--scale` must equal `--wrm-nnue2score`, whether or not
weights are loaded. A v9+ checkpoint keeps the value, so you do not need to repeat
`--fv-scale` on resume. When resuming a v8 or earlier checkpoint, repeat it;
otherwise the value falls back to the one derived from `--scale`.

The derived value is a nominal scale based on the training labels and is not
necessarily the best for playing strength. Find the best value through games, then
write it to the net with `--fv-scale` or set the engine-side option.

## What you can train

You choose two things independently: the **architecture** (a subcommand), which
fixes the network structure, and the **input feature set** (`--feature-set`), which
fixes how a board position is turned into an input vector.

### Architecture

| Architecture | Subcommand | Structure |
|---|---|---|
| **LayerStack** | `layerstack` | Uses separate output layers for each position bucket, the same idea as Stockfish's LayerStacks. FT output `--ft-out` (default 1536) → `--l1` (default 16) → `--l2` (default 32) |
| **Simple** | `simple` | A plain NNUE with no bucket split (FT → 2 hidden layers → single output). Layer dimensions are set with `--arch <l1>x2-<l2>-<l3>` (`l1` = FT output, `l2`/`l3` = hidden layers; default `256x2-32-32`); activation crelu / screlu / pairwise |

LayerStack chooses the bucket of a position with `--bucket-mode`:

| `--bucket-mode` | How the bucket is chosen | Number of buckets |
|---|---|---|
| `progresskpabs` (default) | Game progress estimated with the coefficients in `progress.bin` | 1–64 (default 8) |
| `progresskpabsq16` | The same rule with integer Q16 arithmetic | 1–64 (default 8) |
| `kingrank9` | YaneuraOu KingRank9; no progress coefficients | 9 |
| `spec` | The king ranks and major pieces in hand given by `--bucket-spec`; no progress coefficients | Set by the spec (up to 64) |

### Input feature set

`--feature-set` selects one of five (default `halfka-hm-merged`). They differ in
how the kings are included as features:

| `--feature-set` | King handling |
|---|---|
| `halfkp` | Kings themselves are not included as piece features |
| `halfka-split` | Kings are included; own-king and enemy-king features have separate slots |
| `halfka-merged` | Kings are included; own-king and enemy-king features share one slot |
| `halfka-hm-split` | `halfka-split` plus a left-right mirror so the king always sits on one side of the board, compressing king squares 81 → 45 |
| `halfka-hm-merged` (default) | `halfka-merged` plus the same left-right mirror king-square compression |

The default `halfka-hm-merged` applies to shogi the same design as Stockfish's
**HalfKAv2_hm** (left-right king-square mirroring + own-king/enemy-king features
sharing one slot).

On LayerStack, `--threat-profile` adds Threat features (one piece attacking
another) to this set, and `--effect-bucket` splits each feature by EffectBucket.
The two cannot be combined.

### Game-progress coefficients

A separate binary, `progress-kpabs-train`, produces `progress.bin`, the
game-progress coefficients for the LayerStack buckets
([how to prepare it](docs/progress-bin.md)). The approach of
learning game progress and assigning it to output buckets is based on an idea
from [a post by nodchip](https://nodchip.hatenablog.com/entry/2026/02/04/000000).

## Setup

- **OS** — Linux has first-class support. On Windows, use WSL2; native Windows
  works experimentally. macOS cannot build the GPU crates
- **NVIDIA GPU** — see the
  [supported GPU matrix](docs/setup.md#supported-gpu-matrix)
- **CUDA Toolkit 12.x** including NVCC (verified with 12.9)
- **Rust nightly** — pinned in `rust-toolchain.toml` and installed automatically
  by rustup

The [setup guide](docs/setup.md) covers installation for each OS, the build, and
the smoke test. The [training quickstart](docs/training-quickstart.md) covers
running a training run.

### GPU backends

| Cargo feature | Backend | Use |
|---|---|---|
| `native` (default) | CUDA C++ kernels built by NVCC and a portable Rust host runtime | Training |
| `oxide` | The [cuda-oxide](https://github.com/NVlabs/cuda-oxide) Rust → PTX backend | Reference for checking the numerics and speed of the default backend |
| `oxide-parity` | Both | Comparing the two in one executable |

Select a non-default one with `--no-default-features --features <name>`. `oxide` and
`oxide-parity` also need LLVM 21+, Clang, `cargo-oxide`, and kernels built with
`bash scripts/build-kernels.sh`; see
[the cuda-oxide setup](docs/setup.md#optional-the-cuda-oxide-backend) and
[Native CUDA benchmark](docs/native-cuda-benchmark.md).

## Documentation

**Getting started**

- [Setup guide](docs/setup.md) — installation for each OS, the build, supported
  GPUs, and how the CUDA Toolkit is found
- [Training quickstart](docs/training-quickstart.md) — training examples for each
  architecture, the main options, and how to stop and resume

**Preparing data**

- [Game-progress buckets: preparing `progress.bin`](docs/progress-bin.md) —
  training the LayerStack bucket coefficients and checking the bucket split
- [Compressed PSV teachers](docs/compressed-teacher.md) — converting a PSV to
  `.psv.zst` with `psv-zstd` and training on it without decompressing to disk

**Training options**

- [Training speed](docs/training-speed.md) — the options that shorten training,
  the order to try them in, and what each one changes
- [Training schedules](docs/training-schedule.md) — changing the learning rate
  (`--lr-schedule`) and the WDL lambda (`--wdl` / `--start-wdl` / `--end-wdl`)
  during a run
- [Tuning the WRM loss](docs/wrm-loss-tuning.md) — the win-rate conversion used by
  `--win-rate-model` and its options
- [Held-out validation](docs/held-out-validation.md) — enabling `test_loss` /
  `test_acc`, choosing the held-out positions, and reading the metrics
- [Partial Threat width](docs/partial-threat-width.md) — narrowing only the Threat
  weights while keeping the piece FT width, and the exported format
- [Dense QAT](docs/dense-qat.md) — training the LayerStack dense layers through the
  integer arithmetic used at inference (`--qat dense`)
- [FT precision diagnostics](docs/precision-diagnostics.md) — measuring the FP16
  storage error of the optimizer moments and the FT weight changes at chosen steps

**Using and converting nets**

- [Converting tatara nets to YaneuraOu](docs/net-to-yaneuraou.md) — `net_to_yo`,
  the supported architectures, and the file layout
- [Converting YaneuraOu nets to tatara](docs/net-from-yaneuraou.md) — `net_from_yo`
  and the inputs it cannot convert
- [Arch string](docs/arch-string.md) — the string in the quantised `.bin` header
  that describes the architecture, and how it is checked at load time

**Benchmarks and reference**

- [End-to-end training benchmark](docs/bench-pos.md) — measuring training speed on
  real data with `bench-pos`
- [Native CUDA benchmark](docs/native-cuda-benchmark.md) — measuring GPU speed on
  fixed in-memory data with `native-bench`
- [Trainer build provenance](docs/trainer-build-provenance.md) — which commit and
  build settings produced a training run
- [Fused kernel catalog](docs/kernels/fused-pattern-catalog.md) — what each GPU
  kernel does (Japanese only)

## Using the trained net

The quantised `.bin` that tatara produces is designed to be loaded by the
[rshogi](https://github.com/SH11235/rshogi) engine. The `.bin` header and the
SCReLU / Pairwise activations are specific to this project, so other shogi
engines such as YaneuraOu cannot necessarily load it as-is; depending on the
architecture, some nets need additional inference code before they can be
loaded. A supported LayerStack net can be converted to the YaneuraOu format with
[`net_to_yo`](docs/net-to-yaneuraou.md) and back with
[`net_from_yo`](docs/net-from-yaneuraou.md).

Pre-trained reference nets are attached to the
[GitHub Releases](https://github.com/SH11235/tatara/releases). To train your
own net, see the [setup guide](docs/setup.md).

## Glossary

| Abbreviation | Meaning |
|---|---|
| **QAT** | Quantization-aware training — training with quantization in the forward pass |
| **STE** | Straight-through estimator — using a surrogate gradient through rounding |
| **NNUE** | Efficiently Updatable Neural Network — a lightweight evaluation function used by shogi / chess engines |
| **FT** | Feature Transformer — the NNUE's sparse-input → dense layer |
| **LayerStack shared parameters** | `l1_shared_weight` and `l1_shared_bias` are the bucket-independent L1 terms initialized by `--init-l1-shared`; `--stack-shared-delta` adds zero-initialized shared terms to L2/L3 during training |
| **PSV** | PackedSfenValue — a training-data format from bullet-shogi (one position + score + WDL) |
| **DL** | Deep learning — the model-derived score label stored alongside the base search score in a dual-label PSV |
| **zstd / `.psv.zst`** | Zstandard compression. A `.psv.zst` teacher is a PSV stored in the Zstandard seekable format; see [docs/compressed-teacher.md](docs/compressed-teacher.md) |
| **XXH64** | The 64-bit xxHash, a fast non-cryptographic checksum. `psv-zstd` uses it to check compressed teachers against their source |
| **HCPE** | HuffmanCodedPosAndEval — the 38-byte Apery / dlshogi position, score, move, and game-result format |
| **KP / KP-abs** | King-Piece relative feature and its absolute-value variant (for progress / entering-king detection) |
| **Q16** | Fixed-point values scaled by 65536 (16 fractional bits). `--bucket-mode progresskpabsq16` quantises the progress coefficients and bucket thresholds this way |
| **bucket** | Per-output-bucket weight separation (branching by game phase / progress) |
| **PSQT** | Piece-Square Table — a linear per-piece-per-square evaluation table. The LayerStack `--psqt` option adds a per-bucket PSQT output to the network output so the dense path only has to learn non-material structure |
| **EffectBucket** | Feature-set extension that maps each base feature row to `base_index * NB + effect_bucket`, where `EffectBucket=<config>` in the arch string records the bucket count and whether king features are bucketed |
| **FT factorizer** | Training-time virtual FT rows shared across king buckets (LayerStack; **ON by default**, disable with `--no-ft-factorize`). Each virtual row learns the king-bucket-independent component of one piece plane and is folded into the real rows on export, so the `.bin` shape and inference are unchanged. The same idea as nnue-pytorch's feature factorizer (whose default feature set `HalfKAv2_hm^` is also factorized). Works together with `--psqt` (the PSQT block gets the same virtual rows); `--init-from` automatically disables it (logged, since a quantised `.bin` has no virtual rows) |
| **CReLU / SCReLU / Pairwise** | NNUE activation functions. CReLU = Clipped ReLU, SCReLU = Squared Clipped ReLU, Pairwise = elementwise product of the first and second halves, halving the input dimension. Selected by `--activation` on the `simple` architecture |
| **RAdam / Ranger** | Rectified Adam / Ranger optimizer (Ranger = RAdam + lookahead) |
| **WRM** | Win-rate model loss (from bullet `--win-rate-model`) |
| **WSD** | Warmup-stable-decay — a learning-rate schedule that warms up, holds the peak, and decays at the end (`--lr-schedule wsd`); see [docs/training-schedule.md](docs/training-schedule.md#warmup-stable-decay-wsd) |
| **QA / QB / FV_SCALE** | Quantisation scale constants. QA = the FT weight / bias quantisation multiplier (on `simple` it is set by the activation: 127 for CReLU / Pairwise, 255 for SCReLU; on LayerStack it is 127 by default and can be set to 255 with `--ft-qa`); QB = dense-weight scale (64). FV_SCALE converts the net output back to a centipawn evaluation. On `simple`, activation outputs are always on a 127 scale, so the default is `round(127 × QB / training scale)`; `--fv-scale` overrides it, while omission retains the value from a v9+ resume checkpoint, then from an `--init-from` input net |
| **WDL** | Win/Draw/Loss — the game-result target (1.0 / 0.5 / 0.0) blended against the teacher score by the WDL lambda; see [docs/training-schedule.md](docs/training-schedule.md) |
| **WLD** | Win/Loss/Draw — the game result that the `--wld-skip` sampling option compares with the target score |
| **FNV-1a** | Fowler–Noll–Vo hash, variant 1a — a simple non-cryptographic hash. The trainer uses its 64-bit form for the recipe fingerprint stored in resume checkpoints |
| **SHA-256** | Secure Hash Algorithm 2 with a 256-bit digest. The trainer stores the SHA-256 of the progress coefficient file in `*.loader.json` so that a resume with bucket-based skipping can detect a changed file |
| **CV** | Coefficient of variation — sample standard deviation divided by the mean, reported as a percentage for benchmark run-to-run variability |
| **SPRT** | Sequential Probability Ratio Test — a method that plays two nets against each other and sequentially tests the strength difference. Used to confirm the quality of a trained net |
| **superbatch** | A bullet term: the unit of "multiple batches treated as one, advancing the lr/wdl scheduler" |
| **PTX** | Parallel Thread Execution — a virtual ISA for NVIDIA GPUs. CUDA C++ / Rust → PTX (`.ptx` text) → the CUDA driver's JIT compiles it to SASS (real machine code) for execution. It is portable across generations (PTX built for sm_80 runs forward-compatibly on sm_86/89/90). See the supported-GPU matrix in `docs/setup.md` |
| **SASS** | Per-generation real machine code for NVIDIA GPUs. The terminal form the CUDA driver JIT produces from PTX. This repository does not handle it directly |
| **sm_XX** | The compute capability of an NVIDIA GPU (e.g. sm_75 = Turing, sm_86 = Ampere RTX 30xx). Used to specify the target architecture when generating PTX (`CUDA_OXIDE_TARGET=sm_86`, etc.) |

## Related repositories

- [rshogi](https://github.com/SH11235/rshogi) — the shogi engine that loads and plays with the NNUE trained here
- [bullet](https://github.com/jw1912/bullet) — upstream (NNUE training framework)
- [bullet-shogi](https://github.com/SH11235/bullet-shogi) — a shogi-oriented fork of bullet
- [cuda-oxide](https://github.com/NVlabs/cuda-oxide) — the Rust → PTX rustc backend

## Sponsoring

You can support development through [GitHub Sponsors](https://github.com/sponsors/SH11235). The "レシピ" (Recipe) tier gives you access to a private
repository with NNUE training recipes and match results, and to the [sponsor experiment records](https://nnue-lab.sh11235.com/sponsor)
on NNUE Lab (training curves and match results). These materials are in Japanese.

## License

MIT (see [LICENSE](LICENSE)).
For the scope of code taken from bullet-shogi / bullet / cuda-oxide and license
compatibility, see [ATTRIBUTION.md](ATTRIBUTION.md).
