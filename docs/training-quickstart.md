**English** | [日本語](training-quickstart.ja.md)

# Training quickstart

This page shows how to train a shogi NNUE from scratch with `nnue-train`, and
describes the options you are likely to change. The officially supported GPUs are
Ampere and later (sm_80+). The default build detects the compute capability of
the installed GPU, Turing included, with `nvidia-smi`. To set up the toolchain,
CUDA and NVCC, see [docs/setup.md](setup.md).

A trained NNUE is defined by choosing an architecture (`simple` / `layerstack`)
and an input feature set (for the choices, see "What you can train" in the
[README](../README.md)). This page shows the steps using two configurations as
examples:

- **Example 1: HalfKP NNUE** (`simple` architecture) — the minimal
  configuration. No buckets, so little preparation
- **Example 2: LayerStack NNUE** — a configuration that uses game-progress
  buckets (8 by default)

Contents:

- [Required inputs](#required-inputs) and [where to save checkpoints](#choosing-a-checkpoint-directory)
- [Example 1: HalfKP (simple)](#example-1-training-a-halfkp-nnue-simple-architecture) and
  [Example 2: LayerStack](#example-2-training-a-layerstack-nnue)
- [GPU speed settings](#gpu-speed-settings)
- [Key options](#key-options): [how much to train](#how-much-to-train),
  [position sampling](#training-position-sampling), [mixing teachers](#mixing-teachers),
  [read-ahead and shuffle](#teacher-data-read-ahead-and-shuffle),
  [teacher data requirements](#teacher-data-requirements)
- [Rescoring a teacher pool](#rescoring-a-teacher-pool-score-sidecar) and [held-out validation](#held-out-validation)
- [Interrupting and resuming training](#interrupting-and-resuming-training)
- [Output files](#reading-the-output-artifacts), [smoke test](#smoke-test) and [troubleshooting](#troubleshooting)

## Required inputs

| File | Format | Purpose | Approx. size |
|---|---|---|---:|
| Training data | PSV: `PackedSfenValue` × N (fixed 40 bytes / position), a compressed PSV (`.zst` extension, see [Compressed PSV teachers](compressed-teacher.md)), or HCPE: `HuffmanCodedPosAndEval` × N (fixed 38 bytes / position, `.hcpe` extension) | Passed via `--data` | Hundreds of GB |
| progress coefficients | `progress.bin` (f64 LE; 81 king squares × 1548 KP-abs piece inputs = fixed `1_003_104` bytes) | Passed via `--progress-coeff` for LayerStack `progresskpabs` / `progresskpabsq16` mode. Not used by `kingrank9` or `simple` | 1.0 MB |
| (optional) pretrained NNUE | quantised `.bin` (`save_quantised` format) | Injects weights via `--init-from` (the optimizer is reset) | — |

`--data` takes one file; repeat it to read several files of one format in the given order as one
data set. The format is chosen by the extension: `.hcpe` (case-insensitive)
is read as HCPE, `.zst` as a compressed PSV written by `psv-zstd compress`, anything else as PSV.
Compressed and uncompressed PSV files can be combined. For a symlink, the link name and the target name must imply
the same format. Variable-length hcpe3 files cannot be read directly; convert them to PSV first
with `hcpe3_to_psv` from [rshogi's tools](https://github.com/SH11235/rshogi/tree/main/crates/tools). To train on a mix of
formats, convert them to PSV first (`hcpe_to_psv` for HCPE). Shuffle the data in advance.

## Choosing a checkpoint directory

When using a shared data layout, set `SHOGI_DATA` to an absolute path outside
this checkout. Give each training run its own directory under
`$SHOGI_DATA/runs/tatara/` for checkpoints, quantised exports, and
`experiment.json`.

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
```

The examples below pass `$run_dir` to `--output`. You can pass any writable output
path. With `--output` omitted, the CLI uses `checkpoints/` relative to the
current working directory.

## Example 1: Training a HalfKP NNUE (simple architecture)

The `simple` architecture has no buckets, so it does not need `progress.bin`.
The minimal configuration:

```bash
target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp \
  --superbatches <N> \
  --threads <N> \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple
```

The `simple` trainer requires `--win-rate-model`: its int8 output layer cannot
represent the centipawn-scale output that the plain sigmoid loss converges to,
so the plain-sigmoid path is rejected up front. The `--wrm-*` values above
degenerate the WRM to a plain sigmoid, so this configuration uses the same value
for `--scale`, every `--wrm-*-scaling`, and `--wrm-nnue2score`. When
`simple --fv-scale` is omitted, `--scale` must equal `--wrm-nnue2score` whether
or not weights are loaded. The exported `fv_scale` comes from a v9+ `--resume`
checkpoint when available, then from the `--init-from` input net, and otherwise
from `round(127 × QB / --scale)`. Set `simple --fv-scale <N>` to always write
`N` and waive that equality requirement.

The derived value is a nominal scale based on the training labels, not
necessarily the playing-strength optimum. Determine the optimum through games
and bake it in with `--fv-scale`, or set the engine-side option.

`simple` defaults to `--arch 256x2-32-32` / `--activation crelu`. For how to
choose `--superbatches` and the additional options you can pass, see "Key
options" below.

## Example 2: Training a LayerStack NNUE

LayerStack has an output layer for each bucket. `--bucket-mode` selects how positions are
assigned to buckets:

| `--bucket-mode` | Buckets | `progress.bin` | Assignment |
|---|---|---|---|
| `progresskpabs` (default) | 1–64, 8 by default | Used | Game progress |
| `progresskpabsq16` | 1–64, 8 by default | Used | Same progress estimate, computed with integers: it sums `round(w * 65536)` and compares against integer thresholds, like rshogi's `LS_BUCKET_MODE=progresskpabsq16`. The bucket differs from `progresskpabs` only very close to a bucket boundary |
| `kingrank9` | 9 | Not used | A fixed 3x3 grid of both king ranks, seen from the side to move. Matches YaneuraOu KingRank9 |
| `spec` | 2–64 | Not used | Attributes you choose with `--bucket-spec` (see [below](#splitting-buckets-by-position-attributes)) |

Train, rescore and run inference with the same mode. For the progress modes, prepare
`progress.bin` with `progress-kpabs-train` and inspect it with `progress-bucket-survey`, as
described in [Game-progress buckets: preparing `progress.bin`](progress-bin.md).

### Training

New LayerStack training requires a choice of `--layerstack-head split-skip` or
`--layerstack-head dense-concat`. `--resume` and `--eval-only` use the saved head;
an explicit choice must match it. See [the architecture format](arch-string.md).

```bash
run_name=my-layerstack-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"

target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --superbatches <N> \
  --threads <N> \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

For KingRank9, replace the final line with:

```bash
  layerstack --layerstack-head split-skip --bucket-mode kingrank9
```

In `kingrank9` mode, omitting `--num-buckets` selects 9; any other value is
rejected, and so is `--progress-coeff`.

Without `--progress-coeff`, the two progress modes put every position in one
middle bucket (bucket 4 of 8) and only print a note, so do not forget it.

`layerstack` defaults to `--feature-set halfka-hm-merged` / 8 buckets. The FT
output dimension can be changed with `--ft-out` (a multiple of 128, default
1536).

### Splitting buckets by position attributes

`--bucket-mode spec --bucket-spec '<axis>+<axis>'` routes by position attributes.
For example, `--bucket-spec 'ownking:4/7+oppking:4/7'` divides both kings' ranks
into three bands of three ranks, for 9 buckets. This is the same split as
KingRank9 (k3k3 in YaneuraOu), but the bucket numbering differs from
`--bucket-mode kingrank9`.

Join one to three axes with `+`. The leftmost axis is the most significant. For
example, `handmajor4+ownking:4/7+oppking:4/7` gives 36 buckets.

| Axis | Values |
|---|---|
| `ownking:<cuts>` / `oppking:<cuts>` | Rank of the side-to-move / opponent king, counted from that king's home rank (1). A new band starts at each cut: `ownking:2/3` gives the bands 1, 2 and 3–9 |
| `handmajor3` | 0 when neither or both sides hold a rook or bishop in hand, 1 when only the side to move does, 2 when only its opponent does |
| `handmajor4` | Like `handmajor3`, but both sides holding one is a separate value, 3 |

The bucket count is the product of the axis sizes and must be 2 to 64. An
explicit `--num-buckets` must match it, and `--progress-coeff` is rejected.

A `.bin` trained in this mode carries an `ls_bucket=` token. `--init-from
<net.bin>` reads it, for `--eval-only` as well as for training, so you need not repeat
the spec (`--init-ft-only` is the exception: there you choose the routing). An
engine or tool that reads the file must support spec routing.

### FT quantization scale and FT weight QAT

LayerStack accepts `--ft-qa 255` for finer quantization of the piece FT weights,
the FT bias and the Threat weights. The default is 127. A 255-scale export records
`qa=255` and requires a compatible engine. PSQT and dense quantization keep
their existing scales.

- When resuming a raw checkpoint, use the same FT scale.
- `--eval-only --init-from <net.bin>` uses the scale recorded in the file.
- For training with `--init-from`, `--ft-qa` selects the scale of the new run. If
  the file has a different scale from the default 127, give `--ft-qa` explicitly;
  otherwise training stops at startup.

`--ft-weight-qat` makes the forward pass use the same rounded FT values as the
`.bin` export: the FT integers of the export divided by the FT scale. Any
factorizer rows are merged first. Each weight and bias is then multiplied by the
scale and rounded, with ties to even. Piece FT weights and the FT bias saturate to
the i16 range `[-32768, 32767]`, and Threat FT weights to the symmetric i8 range
`[-127, 127]`. With `--ft-fp16`, the resulting values are stored in FP16. Gradients
update the FP32 masters, which raw checkpoints preserve. The optional weight
clamps below apply separately. The flag supports LayerStack, and Simple with
CReLU or Pairwise.

**Initial values.** Small initial weights can all round to zero, which stops
the FT from learning:

- At scale 127, the default FT initialization `uniform:fanin` has a half-width
  `sqrt(1 / fan_in)`. It is below half a step (0.5/127) once the FT has more than
  254² = 64,516 input rows (for example `halfka-hm-merged`), so every FT weight
  rounds to zero. If no rounded bias is positive either, the clamp outputs zero for
  every unit and blocks the gradient.
- At scale 255, `halfka-hm-merged` without Threat keeps nonzero FT values, so you can
  use `--ft-weight-qat` from the first superbatch.
- With Threat features, the fan_in of `uniform:fanin` is the combined number of
  piece and Threat rows. Once it exceeds (2 × 255)² = 260,100, the
  half-width falls below half a step at scale 255 too (0.5/255). `--init-ft
  uniform:fanin-per-feature` initializes the piece rows with `sqrt(1 / piece rows)`
  and the Threat rows with `sqrt(1 / threat rows)` instead. Without Threat features it
  equals `uniform:fanin`.

To keep the FT learning, a new LayerStack run that rounds from the first superbatch
initializes the FT bias to the constant 0.1, whatever the feature set and scale.
Other LayerStack runs default to `zero`. The startup log and `params.init_preset` in
the experiment JSON show when the 0.1 default applies. An explicit `--init-ft-bias`
(for example `zero` or `const:0.05`) always takes precedence, and training stops
before it starts if every rounded weight is zero and no rounded bias is positive.

A unit that starts with a negative bias outputs zero and receives no gradient until
its weighted input sum exceeds the bias magnitude. A wide zero-centered spread such as
`uniform:abs:0.1` can therefore leave many units inactive for the whole run.

You can also delay the rounding with `--ft-weight-qat-start-sb N`: superbatches before
`N` use the unrounded weights, and the rounding turns on before the first step of
superbatch `N` (also when resuming at or after `N`). It requires `--ft-weight-qat`, and
`N` must be from 1 to `--superbatches`. `--eval-only` rejects this option.

### Clamping FT weights to the i8 range

These options require native CUDA LayerStack training with `--data` and cannot be
combined with `--freeze-ft`.

| Option | Effect |
|---|---|
| `--ft-weight-clamp-i8` | Bounds the merged piece FT weights to ±127 divided by the FT scale |
| `--threat-weight-clamp-i8` | Bounds the merged Threat weights in the same way, for full-width and packed Threat rows. Requires `--threat-profile` |
| `--ft-weight-clamp-i8-interval <steps>` | Clamps every N optimizer steps instead of at every superbatch boundary (0, the default). Applies to both clamps, and requires at least one of them |

The two clamps can be used separately or together, and work with the FT factorizer
and `--ft-fp16`. The Threat clamp moves the real rows and leaves the factorizer rows
as they are.

Raw checkpoints store the training weights as they are. Each `.bin` export clamps a
copy of the merged weights: piece FT weights are written as i16 values at the
selected FT scale, and the raw i8 range of the Threat weights is verified.

### Training only the output layers

`--init-from <net.bin> --init-ft-only --freeze-ft` loads the FT (including Threat
and PSQT) and keeps it fixed, while the output layers start from new values set by
`--init-l1` / `--init-l1-shared` / `--init-l2` / `--init-l3`. This lets you try another
bucket routing on the same FT. For a comparison run, use the same initialization and
freeze options with a progress mode and its coefficients.

Match the source net's feature set and FT width. PSQT has one column per bucket, so
with `--psqt` the source net must be a `--bucket-mode spec` net and the new run must use
the same spec.

## GPU speed settings

Usually you can leave the speed options unset. By default, LayerStack training
decides from the GPU and the configuration whether to share FT gradient sums
(`--ft-pair-rows`), and sums the shared L1 gradients from the buckets
(`--l1-shared-from-buckets`). See
[Sharing FT gradient sums](training-speed.md#sharing-ft-gradient-sums) for GPU
recommendations, overrides and a short test on your GPU.

`--gpu-fast-paths` (`layerstack`) enables the faster GPU code paths that your
configuration supports. How positions are chosen for the gradients and the number
of updates stay the same, but values are rounded differently, and the effect on
playing strength has not been tested. It is separate from `--all-optim`, which
lowers the numerical precision (FP16 and TF32); both can be given. See
[Faster training with the same objective](training-speed.md#faster-training-with-the-same-objective).

## Key options

The defaults of `nnue-train` are small, for smoke testing. This table lists the options
you are likely to change for real training. Options marked `layerstack` or `simple` belong
to that subcommand and must come after it. The others can be placed on either side of
the subcommand; keep a repeated option such as `--data` on one side.

| Option | CLI default | Description |
|---|---:|---|
| `--superbatches` | 10 | Number of superbatches to train. The default 10 is for smoke testing; use a much larger value for real training (see [How much to train](#how-much-to-train)) |
| `--batch-size` | 16384 | Number of positions per gradient update. A training hyperparameter that affects both GPU throughput and training dynamics (gradient variance, number of updates) |
| `--feature-set` | halfka-hm-merged | Input feature set. Choose from `halfkp` / `halfka-split` / `halfka-merged` / `halfka-hm-split` / `halfka-hm-merged` (see the [README](../README.md)) |
| `--latest-checkpoint-rate` | — | Save a raw checkpoint and loader state every N superbatches between regular saves under `<--output>/latest-checkpoints/` and keep the two newest pairs. Use `1 <= N < --save-rate` |
| `--keep-checkpoints` | keep all | Keep the most recent N regular raw `.ckpt` files (weight + optimizer state). The default of keeping all is the safe choice for tracking training failures. Note that disk usage adds up: with `--save-rate 20` over a 400-superbatch run you accumulate 20 `.ckpt` files × ~1.8 GB (default LayerStack arch) ≈ 36 GB. Limit it if disk space is tight. Quantised `.bin` files are always kept |
| `--win-rate-model` | OFF (layerstack) / required (simple) | WRM (win-rate-model) loss. Converges to `net_output ≈ cp / --wrm-nnue2score`. On `layerstack` it is optional (without it, plain sigmoid-MSE). The `simple` trainer requires it; when `simple --fv-scale` is omitted, it also requires `--scale = --wrm-nnue2score` whether or not weights are loaded. The example above uses 290 for both, producing `FV_SCALE=28`. See [Tuning the WRM loss](wrm-loss-tuning.md) for the tuning parameters |
| `--fv-scale` (`simple`) | none | Positive integer evaluation scale written to the exported architecture string. An explicit value always wins. When omitted, the value comes from a v9+ `--resume` checkpoint, then from the `--init-from` input net, and otherwise from `round(127 × QB / --scale)`; omission requires `--scale = --wrm-nnue2score` whether or not weights are loaded. A v9+ checkpoint needs no respecification; with v8 or earlier, repeat an override or the value falls back to the derived value. `layerstack` also has `--fv-scale`: when omitted, the plain sigmoid loss derives the value from `--scale`, and the WRM loss writes none, so set it in the engine |
| `--optimizer` | ranger | `ranger`, `radam`, `adamw`, or `sgd` (SGD with classical momentum). For an ordinary raw `.ckpt` resume, select the original optimizer. |
| `--lookahead-init` (`layerstack`) | zero | Ranger starts the slow weights of new layers at zero. `fast` copies FP32 master weights before the first update. Both modes use loaded weights for layers read by `--init-from` and saved slow weights on `--resume`. |
| `--beta1` | per optimizer | Sets the first-moment decay (beta1) of any optimizer to this value, in `[0, 1)`. When omitted, `ranger` uses 0.99 and `radam`, `adamw`, and `sgd` use 0.9 (the momentum for `sgd`). The value used is recorded as `beta1` in experiment.json. On resume, repeat the original value; when `--lineage-kind` is not given and continuation is detected automatically, a run with a different value is recorded as a fork. |
| `--init-seed <u64>` | Built-in seeds | Sets the random initialization of `layerstack` and `simple`, including random `--init-*` overrides. With `--init-from`, requires `--init-ft-only` and seeds the new output layers. With `--resume` the weights come from the checkpoint, but repeat the original seed so that the run is recognised as a continuation of the same recipe. |
| `--transfer-radam-momentum` | off | Use with `--optimizer sgd --resume <RAdam .ckpt> --lr <SGD learning rate>`. Imports the unquantized weights and the first gradient moment. Starts the SGD step count, learning-rate schedule, and teacher input from the beginning. Confirm the source run used `--optimizer radam` and select a new output directory or net ID. |
| `--score-drop-abs` | none | Exclude positions whose absolute score is at least this value from training (rejects extreme evaluations near mate). Must be at least 1 |
| `--skip-in-check` | off | Exclude positions where the side-to-move king is in check from every training teacher (PSV or HCPE), including mixed pools and tree samples. Validation data is unchanged. |
| `--in-check-mask <PATH>` / `--mix-in-check-mask <PATH\|none>` | none | Precomputed check results for `--skip-in-check`, so that rows are not decoded for check detection. See [Training position sampling](#training-position-sampling) |
| `--skip-mask <PATH>` | off | Exclude rows marked by a bitmap from the main teacher. See [Training position sampling](#training-position-sampling) |
| `--score-clamp-abs` | none | Saturate the scores of the remaining positions to `[-N, N]` (normalises teacher files that clip at different ceilings). With `--score-drop-abs`, N must be below that threshold |
| `--mix-data PATH` / `--mix-rate R` | none | Sample an additional teacher at the given rate. Repeat both in matching order; each rate is positive and their sum is less than 1. The remainder comes from `--data`. All teachers must use the same format. See [Mixing teachers](#mixing-teachers) |
| `--mix-seed` | 0 | Seed for choosing the teacher of each position, independent of the shuffle seed. Requires `--mix-data` |
| `--threads` | 16 | **Always set this.** The GPU is fast enough that the CPU dataloader easily becomes the bottleneck. Start from your CPU's physical core count; a small value such as 1 makes pos/s drop sharply. Use `NNUE_TRAIN_STEP_PROFILE=1` to see the h2d / fwd / bwd / optimizer breakdown and tune accordingly |
| `--teacher-shuffle-buffer-mib` | 0 | Teacher-data read-ahead and shuffle window size in MiB, per window. The default 0 reads the teacher sequentially without windows (teachers are expected to be pre-shuffled on disk). A positive value enables double-buffered read-ahead plus per-epoch in-window shuffle; `auto` uses 1/16 of the smaller of total RAM and the cgroup limit (including nested cgroup v2 limits), capped at 4096 MiB per window. Two windows are used, so additional window memory (including record metadata) is approximately twice the effective value |
| `--no-teacher-shuffle` | OFF | Disables only the within-window shuffle while retaining double-buffered sequential read-ahead. Use it to separate the effects of I/O read-ahead and reordering. Takes effect only when `--teacher-shuffle-buffer-mib > 0` |
| `--teacher-shuffle-seed` | 0 | Seed of the shuffle within each window, combined with the dataset epoch and window index. It affects the input order only when `--teacher-shuffle-buffer-mib > 0`. `--ft-grad-keep` below 1 also uses it to choose positions, with or without a window. The same value reproduces each window permutation; training delivers decoded batches in input order even with multiple workers |
| `--test-tail-positions` | none | Reserve the last N positions of `--data` as a held-out validation set in the same file (see [Held-out validation](#held-out-validation)). Recommended whenever you want held-out validation |
| `--test-positions` | none (all) | Maximum usable positions evaluated per superbatch with `--test-tail-positions` or `--test-data`. When omitted, every usable position in the held-out source is evaluated. Must be at least 16. The count rounds down to a multiple of 16 independently of the training batch size |
| `--bucket-mode` (`layerstack`) | progresskpabs | `progresskpabs` routes by the KP-absolute progress estimate. `progresskpabsq16` routes by the same estimate in integer Q16 arithmetic. `kingrank9` matches YaneuraOu KingRank9, requires 9 buckets, and rejects `--progress-coeff`. `spec` routes by `--bucket-spec` (see [Splitting buckets by position attributes](#splitting-buckets-by-position-attributes)) |
| `--num-buckets` (`layerstack`) | 8 (9 for `kingrank9`; from the spec for `spec`) | In `progresskpabs` / `progresskpabsq16` mode, an integer in `[1, 64]`; positions route to `min(N-1, floor(progress * N))`. In `kingrank9` mode this must be 9. Pass `--num-buckets 9` to `--resume` / `--init-from` a 9-bucket checkpoint or `.bin` |

`--batches-per-superbatch` (6104), `--lr` (8.75e-4), `--save-rate` (20) and similar
options can be left at their defaults. For the learning-rate and WDL schedules,
including the training-only WDL lambda jitter, see [Training schedules](training-schedule.md).

### How much to train

One superbatch is `batches-per-superbatch × batch-size` positions. With the defaults
that is about 100 million positions, roughly the same scale as one epoch of the upstream
chess NNUE trainer [nnue-pytorch](https://github.com/official-stockfish/nnue-pytorch)
(default `--epoch-size` = 100 million positions), whose default is 800 epochs.
Decide `--superbatches` by balancing the amount of training data against overfitting.

The time it takes varies greatly with the GPU and the configuration, such as whether
the FP16 modes are on.

### Training position sampling

These options thin out or exclude training positions. They are off by default and never
apply to validation positions (`--test-data` and `--test-tail-positions`).

| Option | Default | Meaning |
|--------|---------|---------|
| `--keep-rate R` | 1 | Keep probability, finite and in `(0, 1]` |
| `--min-ply N` | none | Discard PSV records with `game_ply <= N`; invalid for HCPE |
| `--ply-keep-curve POINTS` | none | Comma-separated `ply:probability` points, with strictly increasing nonnegative plies and probabilities in `[0, 1]`; invalid for HCPE |
| `--bucket-keep-rates r0,r1,...` | none | Probabilities in `[0, 1]`, one per sampling bucket. The sampling buckets are the LayerStack routing buckets unless you [define others](#choosing-a-separate-sampling-bucket) |
| `--skip-seed N` | 0 | Seed for position sampling |
| `--decided-score N` and `--decided-accept F` | off | Main teacher only. Keep positions whose absolute target score is at least `N` with probability `F` in `[0, 1]`. Give both or neither; `N` is in `[1, 32768]` |
| `--wld-skip` | off | Main teacher only, PSV only. Sample positions by how well the target score agrees with the recorded result |

For example, `--keep-rate 0.25 --min-ply 18 --ply-keep-curve
"0:0.025,22:0.05,25.5:0.2,29.5:0.8,32:1"` combines random and early-ply thinning.
The curve is interpolated linearly, with constant values outside its endpoints.

**Order and combination.** Filters apply in this order: `--score-drop-abs`, `--min-ply`
and random thinning, `--decided-score`, the ply curve, `--wld-skip`, `--skip-mask`,
`--skip-in-check`, then the bucket rates. `--score-clamp-abs` applies right after
`--decided-score`. The random, ply-curve and bucket probabilities are multiplied.
`--decided-score` uses a separate draw.

**`--decided-score`** uses the selected label (including dual-label PSV or a score
sidecar) before `--score-clamp-abs`. Mixed teachers and tree samples marked for
[`--tree-sample-eval-only`](#tree-samples) are exempt. The `decided_kept` and
`decided_skipped` counts cover the positions that reach this filter.

**`--wld-skip`** converts the target score to the WRM target `p`, an expected score that
counts half of a draw rather than a pure win probability. A position is kept with
probability `p` if the side to move won and `1 - p` if it lost, using a separate draw.

- `p` uses the score after clamping (the one the loss uses) with the run's
  `--wrm-target-offset` and `--wrm-target-scaling`, also with the sigmoid loss.
- Draws, records without a game result, marked tree samples and mixed teachers are
  exempt. Marked tree samples are exempt even without `--tree-sample-eval-only`,
  because their stored results are not game outcomes.
- `wld_kept` and `wld_skipped` count only positions evaluated by this filter.

**Reproducibility.** A decision depends only on the seed, the teacher (`--data` is 0,
`--mix-data` files are 1 onward in argument order), the zero-based epoch and the record's
position in the teacher. It does not depend on shuffle windows or `--threads`. Rejected
records are replaced so that batches stay full. After five consecutive passes over a
teacher without a usable position, training stops with an error.

**Logs and records.** With any of these options, each superbatch logs the cumulative
`read` and `kept` counts per teacher and in total, including prefetched records. With
routing-bucket sampling it also logs, per bucket, the positions that passed the earlier
filters and those kept; marked tree samples count as both. `experiment.json` stores the
settings as `params.sampling`, which is part of the recipe fingerprint. It is omitted when
everything is at its default.

#### Excluding positions in check

`--skip-in-check` excludes positions where the side to move is in check from every
training teacher. `params.sampling.skip_in_check` in `experiment.json` records it; an
absent value means off. The `[sampling]` log and `results.skipped_in_check` give the
excluded count per teacher, main teacher first. The counts include prefetch and repeated
epochs, start at zero for each invocation, and leave out rows already dropped by the
earlier filters.

Finding checks requires decoding positions. To avoid this, write the check results of
each teacher once and pass them to training:

```bash
target/release/nnue-train --data <teacher.psv> --threads 16 \
  in-check-mask --mask-output <teacher.check.bits>
target/release/nnue-train --data <teacher.psv> --skip-in-check \
  --in-check-mask <teacher.check.bits> ... \
  layerstack --layerstack-head split-skip ...
```

- For several `--data` files, pass the same files in the same order to both commands.
- For additional teachers, write each mask with that file as `--data`, then repeat
  `--mix-in-check-mask PATH|none` once per `--mix-data` file in matching order.
- The batches, exclusion counts and resume positions are the same with and without
  masks, so masks can be added or removed when resuming.
- A mask depends only on the positions. Teachers with the same rows and different scores
  can share it, and a mask written for `teacher.psv` also fits `teacher.psv.zst`.
- Startup checks the size of each mask and compares it with up to 65536 rows sampled
  across the teacher; a mismatch is an error.
- Writing a mask fails if an HCPE row cannot be decoded. Without a mask, `--skip-in-check`
  decodes every HCPE row, so a corrupt row is always reported; with one, a row
  that sampling discards is not decoded. For PSV, only rows that pass the other
  filters are decoded.
- `experiment.json` records the mask names as `params.in_check_masks`, main teacher first.

#### Excluding chosen rows

`--skip-mask <PATH>` excludes the rows marked in a bitmap from the main teacher (PSV or
HCPE), including tree samples. Mixed teachers and validation are unaffected. It can be
combined with `--score-override` or `--dual-label-psv`.

- Number the rows of the `--data` files from zero in command-line order, including any
  held-out tail. Bit `k` of byte `j`, least significant bit first, marks row `8*j+k`.
- The file has one byte per eight rows, rounded up. Unused bits in the last byte are zero.
- The `[sampling]` log and `results.skipped_by_mask` give the counts, in the same order as
  `skipped_in_check`. A marked row that is also in check counts here. The count is taken
  before the bucket rates, so it can include rows that bucket thinning would also drop.

#### Changing exclusions when resuming

A normal resume rejects a changed `--skip-in-check`, and a skip mask whose presence, name,
size or SHA-256 differs. The SHA-256 is read from the whole file at startup, which takes a
few seconds per GiB. To change either, use `--resume-input restart` or an explicit
`--start-superbatch`; the teachers are then read from the beginning. Old checkpoints without
a `.loader.json` only print a warning.

#### Choosing a separate sampling bucket

Use `--keep-progress-coeff progress.bin --keep-num-buckets 8` to thin by game
progress while training with king-rank routing.

```bash
target/release/nnue-train --data teacher.psv \
  --keep-progress-coeff progress.bin --keep-num-buckets 8 \
  --bucket-keep-rates 1,1,1,1,0.9,0.7,0.5,0.3 \
  layerstack --layerstack-head split-skip --bucket-mode spec --bucket-spec 'ownking:4/7+oppking:4/7'
```

To thin by a spec, use for example `--keep-bucket-spec 'handmajor3'` with three rates; the
spec determines the bucket count. Progress uses eight buckets by default and accepts 1 to 64.
The two cannot be combined. A separate definition also works with `simple`. The
[bucket survey](progress-bin.md#checking-the-bucket-distribution) shows the input
distribution and how it overlaps the routing buckets.

Each mixed teacher inherits the definition unless it has a numeric `--mix-keep-rate`.
Dual-label PSV uses the same bucket for a position whichever label it takes.

By default the loader skips classifying a position when the random draw already decides
the outcome for every bucket, so per-bucket counts are not logged. Add
`--monitor-keep-buckets` to classify every candidate and log exact counts as `[sampling]`
rows labeled `keep_bucket`. The positions kept are the same either way.

`params.sampling.keep_bucket` in `experiment.json` records the spec, or the coefficient
filename and bucket count. Resuming saved input positions checks the definition and
the contents of the coefficient file.

### Mixing teachers

```bash
target/release/nnue-train --data main.psv \
  --mix-data tree.psv --mix-rate 0.03 --mix-seed 42 \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

This takes about 3% of the training positions from `tree.psv` and 97% from `main.psv`.
To add more teachers, repeat `--mix-data` and `--mix-rate` in matching order.

The options below set the behaviour of each additional teacher. Repeat an option once per
`--mix-data` file in the same order, on one side of the subcommand, or omit it for all.

| Option | Values | When omitted |
|---|---|---|
| `--mix-score-drop-abs` / `--mix-score-clamp-abs` | `N`, or `inherit` for the main teacher's limit. The clamp must be below the drop threshold | `inherit` |
| `--mix-keep-rate` | `F` in `[0, 1]`, the only sampling probability for the teacher's unmarked positions, or `inherit` for the main teacher's sampling filters | `inherit` |
| `--mix-dual-label-psv` | `all`, `gated`, `none`, or `inherit` for the main teacher's `--dual-label-psv` mode (an error if that is not set) | `none` |
| `--mix-score-override` | A score sidecar path, or `none` | `none` |
| `--mix-in-check-mask` | A mask path, or `none`. Requires `--skip-in-check` | `none` |

**Rates.** A rate is the expected fraction after the filters that do not depend on the
bucket, not a fixed quota per batch. When a bucket rate rejects a position, a teacher is chosen again. Marked tree
samples and teachers with a numeric `--mix-keep-rate` always pass the bucket rates, so
their share can end up above the configured rate when many main-teacher positions are
rejected. Check the delivered counts in the `[teacher-mix]` log and adjust `--mix-rate`.

**Labels.** Each teacher first selects its score, then drops records at or above its drop
threshold, then clamps the rest.

- A PSV record can hold a second score at bytes 34–35. `--dual-label-psv all` uses it for
  every record, and `gated` keeps the stored score where bit 0 of byte 39 is set.
  `--mix-dual-label-psv` works the same way. Both require PSV.
- A sidecar contains one little-endian i16 score per record. `--score-override-mask`
  keeps the stored score where the bitmap bit is set.
- `--dual-label-psv` and `--score-override` apply only to `--data`; put them on the same
  side of the subcommand as `--data`.
- A teacher cannot use both a sidecar and dual labels. If you use both options, give
  `--mix-dual-label-psv none` for each teacher with a sidecar.

**Reading.** Each teacher starts over at its own end. `--test-tail-positions` reserves a
tail of the main teacher only; additional teachers are read in full, so remove held-out
positions from them yourself. An empty teacher, or one with no usable positions, is an
error when it is sampled. The choice of teacher depends only on `--mix-seed` and the position
number in the mixed stream. A shuffle window, when enabled, is filled from the mixed stream.

**Score-only positions.** For positions without a game result, store result 0 (draw) and
use `--wdl-ignore-draws` to train them on the score only. This also affects genuine draws in
every teacher, but not wins and losses. `--wdl 0` trains every position on the score only,
unless you also use `--wdl-cycle-delta` or WDL jitter.

**Logs and records.** `[teacher-mix]` gives the counts and fractions of the batches actually
used for training in each superbatch, without unread prefetched positions. Source 0 is the
main teacher and 1 onward follow the `--mix-data` order. `experiment.json` records the
file names, rates and per-teacher settings in `params.mix_data` and the seed in
`params.mix_seed`; both are part of the recipe fingerprint. A resume checks these settings
and the identity of each sidecar.

### Tree samples

`--tree-sample-eval-only` trains marked PSV positions on the score only (WDL weight 0),
whatever the WDL schedule. A position is marked by bit 1 of the padding byte (byte 39). The
flag requires PSV `--data` and applies to every teacher.

`--tree-sample-accept F` keeps marked positions with probability `F` (0 to 1, default 1).
Marked positions bypass `--keep-rate`, `--min-ply`, `--ply-keep-curve`,
`--bucket-keep-rates` and `--mix-keep-rate`.

With this flag, only bits 0 and 1 of the padding byte may be set:

- In the main teacher, bit 0 keeps its meaning as the `--dual-label-psv gated` gate.
- In an additional teacher, bit 0 is read as the gate only with `--mix-dual-label-psv
  gated`. With `all` or `gated`, including an inherited mode, bit 1 is rejected.
- Marked positions are rejected in `--test-data` and `--test-tail-positions`.

### Teacher-data read-ahead and shuffle

By default (`--teacher-shuffle-buffer-mib 0`) the teacher is read sequentially, so shuffle it
on disk beforehand. A positive value or `auto` enables shuffle windows: while one
window is used for training, the next is read and shuffled in the background. Each epoch is
shuffled differently, so several passes over the same file do not repeat the same order.

```bash
# 1 GiB per window (up to about 2 GiB of additional window memory), with a fixed base seed
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 1024 --teacher-shuffle-seed 42 \
  layerstack --layerstack-head split-skip ...

# Measure double-buffered I/O without reordering
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib 256 --no-teacher-shuffle \
  layerstack --layerstack-head split-skip ...

# Memory-sized read-ahead window plus shuffle (for slow storage)
target/release/nnue-train ... \
  --teacher-shuffle-buffer-mib auto \
  layerstack --layerstack-head split-skip ...
```

- **Memory.** Two windows are kept, so the additional memory is up to twice the given value,
  including the metadata of each record. For example, 4096 adds about 8 GiB.
- **`auto`.** Each window gets 1/16 of the smaller of total RAM and the cgroup memory limit
  (including nested cgroup v2 limits), capped at 4096 MiB. Machines with 8/16/32/64 GiB or
  more get 512 MiB/1 GiB/2 GiB/4 GiB. Memory used by other processes does not change
  the result.
- **Choosing a size.** A larger window absorbs longer HDD stalls, but increases the delay before
  the first batch, the CPU time spent shuffling and the random memory traffic. A small value
  such as 256 keeps these costs low.
- **Window size in positions.** It is rounded down to whole batches; a buffer smaller than one
  batch is an error. The end of an epoch is not mixed with the next epoch, except when
  teachers are mixed: mixed windows cross the epoch boundaries of the individual teachers.
- **Records.** The startup log (`N MiB x2 (auto)`) and `experiment.json` show the resolved size.

Score sidecars, `--score-drop-abs` and `--score-clamp-abs` apply before records enter the
window.

`--threads` sets the number of workers that decode positions and extract features, and also
the number of helper workers that read and filter teacher rows. The helpers are shared by all
teachers and run with or without a window; each teacher is read ahead by at most 64
blocks of 4096 rows. One further thread shuffles the windows, whatever the value of
`--threads`. Batches reach training in the same order for any number of workers. Lower bucket
rates require decoding more candidates per training position.

When training ends, the trainer waits for reads that are already in progress before it exits.
On slow or stalled storage this can take a while.

### Teacher data requirements

`--data`, `--test-data` and the `loader-digest` subcommand accept PSV, compressed PSV and HCPE.
Rescoring (`--rescore-input`) requires an uncompressed PSV and rejects files named `.hcpe` or
`.zst`. A score sidecar is aligned by record count, so it works with every format. Options
that read PSV-only fields (`--dual-label-psv`, `--min-ply`, `--tree-sample-eval-only` and
similar) are rejected for HCPE.

- Use teacher data from a generator that guarantees valid records and positions. Training
  neither scans the whole file at startup nor checks the structure of each PSV position. An
  HCPE record with an invalid Huffman code or piece count stops training when it is decoded.
- Keep the input files unchanged throughout training. Write regenerated data to a different
  file.
- PSV rescoring checks king placement and the total piece count before writing scores, but not
  move legality or every possible form of corruption.

## Rescoring a teacher pool (score sidecar)

`--rescore-input` relabels every record of a PSV file with the forward pass of a
trained network and writes a little-endian i16 score sidecar
(`<input name>.scores.i16`, one score per input record, in input order):

```bash
target/release/nnue-train \
  --rescore-input /path/to/pool.psv --rescore-output /path/to/scores/ \
  --rescore-score-scale 1200 --batch-size 65536 \
  --init-from /path/to/net.bin \
  layerstack --ft-out 3072 --l1 16 --l2 32 --num-buckets 9 \
  --bucket-mode progresskpabs --progress-coeff /path/to/progress.bin
```

- `--rescore-score-scale` has no default: pass the `--wrm-nnue2score` value the
  net generation was trained with (`score = net_output * scale`, rounded and
  clipped to `+/- --rescore-score-clip`, 10000 by default).
- Weights come from `--init-from` (a quantised `.bin`; labels go through the
  quantise/dequantise round trip) or `--resume` (a raw `.ckpt`; fp32 master
  labels). The sidecar's `.meta.json` records which one was used.
- The run is resumable: an `.in-progress` marker holds a fingerprint of every
  label-affecting condition (net sha256, routing, progress coefficients,
  score conversion, build commit), and a matching interrupted run appends from
  the recorded record count. Any changed condition regenerates the sidecar
  from scratch. Replacing the `--resume` `.ckpt` or the input PSV with a file of
  the same size and modification time is not detected.
- A binary built from a modified Git checkout, or outside one, neither skips completed
  sidecars nor resumes interrupted ones. For long rescoring jobs, build from a clean
  checkout.
- Rescore uses the strict FP32 forward by default. Both modes reject training-side
  filters such as `--score-drop-abs` and precision flags such as `--tf32` and
  `--ft-fp16`. The default mode also rejects `--ft-weight-qat` and dense QAT, so with a
  `--resume` checkpoint trained with `--qat dense`, add `--qat off`.
- In the progress bucket modes, `--progress-coeff` is required.

Add `--rescore-qat-forward` with `--resume /path/to/net.ckpt` to compare the
training validation forward with an engine's integer evaluation. This reproduces
validation only for training runs with an FP32 FT forward. Diagnostic rescore
rejects `--ft-fp16`, `--ft-fp16-out` and `--tf32`. The output
`<input name>.scores.i16.qat-forward` contains one diagnostic score per record
in input order and has its own markers and `.meta.json`.

The raw checkpoint supplies the master weights, completed update count and dense
QAT warmup. Omit `--qat` to inherit the saved mode. Match the checkpoint's FT scale
with `--ft-qa 127` or `--ft-qa 255`. The checkpoint does not record the FT weight
QAT schedule, so match the training run's `--ft-weight-qat` and
`--ft-weight-qat-start-sb` settings, including when either flag was omitted.
With `--ft-weight-qat-start-sb N`, rounding is active when the saved superbatch
is at least `N`. The startup log, marker fingerprint and `.meta.json` report the
effective QAT state.

## Held-out validation

To watch for overfitting and divergence (NaN) without waiting for SPRT
self-play, add held-out validation: positions that are never used for a
gradient update, scored each superbatch and reported as `test_loss` /
`test_acc`. Enable it with `--test-tail-positions` (or `--test-data`); every
usable held-out position is evaluated unless `--test-positions` sets a limit. See [Held-out validation](held-out-validation.md) for the
flags, how to pick the held-out source, and how to read the metrics.

## Interrupting and resuming training

A raw `.ckpt` saves the full training state: **weights + optimizer state
(m / v / slow / step) + the current superbatch number**. Format v9 and later
also save `fv_scale`, so it does not need to be respecified. When resuming a v8
or earlier checkpoint, repeat `simple --fv-scale <N>` to preserve an override;
if omitted, the value falls back to the `--scale`-derived value. In every
format, omitting `--fv-scale` requires `--scale = --wrm-nnue2score` because this
validation runs before the checkpoint is read. Even after a power loss or a GPU
error, you can resume by adding `--resume` to the same options + architecture
subcommand used for training (see
[Resuming after a power loss or crash](#resuming-after-a-power-loss-or-crash) for
what to check and which options to remove):

```bash
run_name=my-halfkp-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"
sb=20 # Replace with the superbatch number in the checkpoint filename.
target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --output "${run_dir:?}" --net-id "$run_name" \
  --feature-set halfkp --superbatches <N> --threads <N> \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  --resume "${run_dir:?}/${run_name}-${sb}.ckpt" \
  simple
```

By default, training continues from the superbatch after the checkpoint's. An explicit
`--start-superbatch N` lets you redo past superbatches; the teacher is then read from the
beginning.

For LR schedules with a horizon, the checkpoint records the resolved horizon so
the curve is reproduced on resume independently of `--superbatches`; see
[Horizon and resuming](training-schedule.md#horizon-and-resuming) for the
precedence rules.

> **Difference between `--resume` and `--init-from`**: `--init-from` injects
> only the weights from a quantised `.bin` and **resets** the optimizer state
> (fine-tuning / continued training); `--resume` restores both weights and
> optimizer from a raw `.ckpt` (a true resume). The two are mutually exclusive.

### Resuming after a power loss or crash

If training stops because of a power loss, an OS restart or a killed process, you
can resume it from the last saved checkpoint. You lose only the training done after
that checkpoint: at most `--save-rate` (default 20) superbatches if every save
completed. With LayerStack, a stop while a checkpoint is still being written also
loses the superbatches since the previous one (see
[Reducing the work lost when training stops](#reducing-the-work-lost-when-training-stops)).
When a superbatch takes a long time, choose `--save-rate` from how much
time you can afford to lose.

Before resuming, check the following:

1. No trainer is writing to the same output directory.
2. Training has not finished. If the `.bin` and `.ckpt` of the endpoint
   (`--superbatches`) exist, training has finished and there is no need to train again,
   whether or not its `.loader.json` exists and whether or not the experiment JSON
   reached `completed`. This assumes each run has its own output directory, with no
   files left from an earlier run. For a run whose endpoint a control file changed,
   judge by the changed endpoint.
3. Pick the checkpoint to resume from: the highest-numbered `<net-id>-<sb>.ckpt`
   that has the `.loader.json` of the same name, written by the same save, next to it.
   For a run with `--latest-checkpoint-rate`, also consider the pairs in
   `latest-checkpoints/` (see
   [Reducing the work lost when training stops](#reducing-the-work-lost-when-training-stops)).
   - A save replaces `.bin`, `.ckpt` and `.loader.json` one at a time in that
     order. A stop during a save, or a power loss right after a save that loses only
     the `.loader.json` rename, leaves a `.ckpt` without its `.loader.json`. Resuming
     from that `.ckpt` prints a warning and reads the teacher from the beginning, so
     use the previous checkpoint instead.
   - If the same superbatch number was saved again into the same output directory
     (for example by a repeated run), an old `.loader.json` can sit next to a new
     `.ckpt`. The trainer does not check that the two come from the same save, so
     write runs that save a number again to a different output directory.
   - If no usable pair exists but a `.ckpt` does, `--resume-input restart` restores
     the weights and the optimizer state and reads the teacher from the beginning. If
     there is no `.ckpt` at all, train again from the start.
4. Leftover temporary files can be deleted. Temporary `.bin` and `.ckpt` files are
   hidden files ending in `.tatara-tmp` (usually `.<output file name>.<random>.tatara-tmp`);
   a temporary `.loader.json` is a hidden file whose name starts with `.tmp`. Neither
   is ever read as a checkpoint.
5. If a control file (by default `control.json` in the output directory, or the path
   given with `--control-file`) changed the run's endpoint, read the resume notes in
   [Stopping at a superbatch boundary](#stopping-at-a-superbatch-boundary) before
   resuming and follow them. `pause` is ignored
   at startup, so it may stay true.

The resume command is the same options and architecture subcommand you trained
with, plus `--resume <the chosen .ckpt>` (see the
[example above](#interrupting-and-resuming-training)). Remove these options from the
original command if present:

- `--init-from` and the options used with it, `--init-ft-only` and `--threat-ablate`
  (they cannot be combined with `--resume`). `--init-from` turns the FT factorizer off,
  so add `--no-ft-factorize` in its place; without it, the dimensions do not match the
  checkpoint and training does not start. If the run took its bucket spec from the
  `--init-from` file, also add `--bucket-mode spec --bucket-spec '<spec>'`: `--resume`
  does not read the spec, and training stops at startup without it.
- `--transfer-radam-momentum` (a run that moved from RAdam to SGD; keep
  `--optimizer sgd`).
- `--lineage-kind` (if kept, its value is recorded; without it the trainer decides from
  the checkpoint and the settings).
- `--start-superbatch` (it disables restoring the read position and reads the
  teacher from the beginning).
- `--resume-input restart` (it reads the teacher from the beginning).
- An earlier `--resume` (replace it with the chosen `.ckpt`).

Resuming restores:

- The weights and the optimizer state, including the update count. The
  learning-rate schedule continues from the resumed superbatch; a one-cycle schedule
  with `--lr-total-steps` continues from the update count.
- The teacher read position. The epoch, the read position and the progress inside
  the shuffle window come from `.loader.json`. Whatever the number of decode workers
  (`--threads`), training continues with the same sequence of positions as an
  uninterrupted run (see
  [Pausing and resuming the input stream](#pausing-and-resuming-the-input-stream)).

The resumed run is recorded in a new experiment JSON (under `experiments/` in
`--output`, with its own `id`). The JSON of the stopped run is no longer updated
after the stop, so its status stays `running`. The JSON of the resumed run differs
from the first run in the following ways (`command_args`, `date`, `history` and
similar fields also change per run). Scripts that compare `params` should allow for
these differences, and for the `params` of the options removed above (`init_from`,
`init_ft_only` and similar) disappearing:

- `name` is `<net-id> (resume @sb<checkpoint sb + 1>)` (when `--experiment-name` is
  not given).
- `params.start_superbatch` is the checkpoint superbatch + 1.
- `params.init_preset` (the summary of layers replaced by `--init-ft` and similar
  options, and of the FT bias default used with `--ft-weight-qat`) is omitted, because the weights come from the checkpoint.
- `lineage` is added. It holds the name and superbatch of the checkpoint used and the
  `id` of the run that saved that checkpoint (`parent_id`), so you can trace back to
  that run's JSON. `parent_id` is omitted for old checkpoints that do not record a run
  `id`.

### Reducing the work lost when training stops

The LayerStack trainer copies the state to host memory at the end of a superbatch
and writes the files on a background thread while the next superbatch trains. A
`checkpoint saved` line appears once that file is complete, and `experiment.json`
lists the files at the end of the superbatch in which the write finished. The
trainer waits for a running write before the next save and before it exits. A
write error stops the run at the end of the superbatch or before the next save.
A forced termination during the write loses that checkpoint, and the earlier ones
stay intact. The copy needs up to about 1.25 times the size of the `.ckpt` file in
free host memory while the files are written.

The latest checkpoints (raw checkpoints stored in `latest-checkpoints/` under
`--output`) come in pairs of `<net-id>-<sb>.ckpt` and its matching
`.loader.json`. After writing a new pair, the trainer deletes complete latest
pairs older than the two highest-numbered complete pairs. Allow space for three
pairs while the next one is being written. The retained pairs remain after
training finishes and can be deleted when no longer needed.
Regular saves also export quantised `.bin` files and are all kept by default.
`--keep-checkpoints` applies only to regular saves.

With `--latest-checkpoint-rate N`, a forced termination can cost up to N
superbatches of work, plus what was trained while the last checkpoint was still
being written. For example, with N = 1, a stop during superbatch 11 before the
checkpoint of superbatch 10 is complete goes back to superbatch 9. On Unix, the trainer syncs the directory after each
latest checkpoint. Regular saves write `.loader.json` without syncing its
directory, whether or not the option is enabled. A power loss shortly
after a regular save can therefore roll training back to the preceding latest
checkpoint, costing up to about 2N superbatches of work, plus the training done
during an unfinished write. If a directory sync
fails with an I/O error, the trainer warns and keeps the older pairs. On
Windows, recovery goes back to the newest pair whose file replacements the OS
made durable.

- **Prepare for power loss or forced termination** with
  `--save-rate 20 --latest-checkpoint-rate 1`. Estimate the time overhead by
  dividing the time for one save by the time for one superbatch. For example,
  a 3-second save for a roughly 3.6 GB raw checkpoint adds about 1% to a
  superbatch that takes about 4 minutes.
- **If you expect training to finish reliably**, use the default `--save-rate 20`
  and leave `--latest-checkpoint-rate` unset. Keep regular saves frequent enough
  to evaluate intermediate nets and to resume if training stops.

Use a separate output directory for each run. When branching from an earlier
superbatch, use a new output directory. If the output contains a single
training history, look in both the regular directory and `latest-checkpoints/`
for the highest-numbered `.ckpt` with a matching `.loader.json` and pass it to
`--resume`. With `--latest-checkpoint-rate` enabled, the trainer refuses to
start if any `.ckpt`, `.loader.json`, or `.bin` files for the same net ID remain
in the reserved directory at or after the starting superbatch. Move or delete
the listed files before starting. For example, if training stops after writing
a latest `.ckpt` and before writing its `.loader.json`, move or delete the
lone `.ckpt` before resuming from the preceding pair with the option enabled.

With `--latest-checkpoint-rate` enabled, use a relative net ID without parent
directory components. With or without the option, the trainer rejects net IDs
that resolve into `latest-checkpoints/` directly under `--output`. The
reserved directory name is matched without regard to ASCII case.

### Stopping at a superbatch boundary

To change the target of a running job at a superbatch boundary, write `control.json`
under its output directory:

```json
{"target_superbatches": 1000}
```

The trainer polls this file at the start of each superbatch. The target is at
least the superbatch being started. An extension beyond the original
`--superbatches` requires both schedules to have no horizon, such as step LR
(`--lr-gamma` and `--lr-step`) with constant WDL. If either schedule has a
horizon, the trainer caps the target at the original `--superbatches` and warns
once per run. This cap also applies to schedules with an explicit horizon
(`--lr-final-superbatch` or `--wdl-schedule-superbatch`), even when their curves
are independent of the run's end. The final superbatch always writes `.bin`,
`.ckpt`, and `.loader.json` regardless of `--save-rate`, then marks
`experiment.json` as `completed`.

Applied changes are appended to `control_history.jsonl`. A missing control file
is normal and ignored. Read or parse failures produce a warning but do not stop
training. LR and WDL schedules keep their original settings. Progress and ETA
use the new target.

When resuming an extended run, set `--superbatches` to at least the extended
target and at least the starting superbatch (normally the checkpoint's
superbatch plus one).
Before resuming in the same output directory, remove `control.json` or replace
it with the new target. A target below the resumed run's starting superbatch is
treated as stale state from the previous run, ignored with a warning, and not
recorded in `control_history.jsonl`.

The default path is `control.json` under `--output`. Set
`--control-file /path/to/control.json` to read only that path instead of the default.
The selected path is logged once at startup. The trainer never rewrites the file.
Write a temporary file and rename it to avoid partial JSON.
In `experiment.json`, `params.superbatches` retains the startup value and
`results.target_superbatches` records the applied target.

Add `"pause": true` to the same file to pause at the end of the superbatch where
the trainer reads `pause=true` in a file rewritten after startup (changed modification
time or contents).
It saves weights and optimizer state in `.ckpt`, input positions in `.loader.json`,
and inference weights in `.bin`, regardless of `--save-rate`, then exits with code **75**.
Pause is polled at superbatch ends and its application is appended to `control_history.jsonl`.

```json
{"target_superbatches": 1000, "pause": true}
```

Startup `pause=true` is ignored with a warning. Leaving it true does not pause.
To pause again, rewrite the file with `pause=true`; intermediate false values do not
need to be observed. A pause received at the final superbatch is ignored with a log
message, and training completes normally with exit code 0. `experiment.json` marks paused runs interrupted, records applied
pauses in `control_history`, and records the ending superbatch and pause flag in `stopped`.
SIGINT and SIGTERM are not converted into pause requests; use the control file for a
checkpointed stop.

### Pausing and resuming the input stream

Keep each `.ckpt` together with the `.loader.json` of the same name. The `.loader.json`
stores the epoch and read position of every teacher (several `--data` files count as one),
the position in the mixed stream and the position in the shuffle window. Positions that were
read ahead but not used for training are read again on resume.

On resume, the following must match the saved values. Otherwise training stops at startup
and lists the differences:

- The file name and size of each teacher. The directory may change.
- Sampling probabilities and seeds, mixing rates and seed, the training range, score
  processing and shuffle settings.
- With windows enabled, the number of positions per window.
- With bucket keep rates, the bucket mode and count, and the size and SHA-256 of the progress
  coefficient file.

The batch size and the batches per superbatch may change, but with windows enabled a new
batch size can change the number of positions per window, which stops training at this check.
A teacher whose contents changed at the same size is not detected, so do not modify teacher
files.

To resume with changed teachers or settings, add `--resume-input restart`: the weights and
optimizer state are restored and the teachers are read from the beginning. The same happens,
with a warning, when an old checkpoint has no `.loader.json` or when you pass
`--start-superbatch`. A `.loader.json` with an unknown format version is an error.

Restart with the same arguments plus `--resume <last.ckpt>`, keeping its matching
`.loader.json`. Startup pause is ignored, so leaving it true also allows resuming.

### How output files are replaced

Quantised `.bin` exports, raw `.ckpt` checkpoints, experiment JSON, and rescore
completion markers are written to a uniquely named temporary file in the
destination directory, flushed and synced, then renamed over the destination.
A failure before the rename keeps the previous complete artifact and removes
the temporary file. The rescore score sidecar itself is still appended in place
and resumed through its in-progress marker.

On Unix the parent directory is synced after the rename. If that sync fails,
the complete new file is already in place, so training continues and a
`[artifact] warning:` line is printed; the rename may not survive a crash or
power loss until the filesystem persists it by itself. Filesystems that do not
support directory sync skip the step without a warning. On Windows no directory
sync is attempted.

Consequences of replacing by rename:

- The output directory must be writable, even when the destination file itself
  already exists and is writable.
- Replacing an existing file needs room for the old and the new file at the
  same time.
- A destination symlink is replaced by a regular file, and other hardlinks keep
  the old contents.
- Unix permission bits of an existing regular file are preserved; ownership and
  ACLs become those of the writing process. New files follow the current umask.
- An existing `.bin` export that cannot be opened for writing (for example after
  `chmod a-w`) is not replaced and the save fails with a permission error.
  `.ckpt`, experiment JSON and completion markers are replaced regardless of
  their own write permission, so protect those through the directory.

A forced kill, Ctrl-C during a save, OOM kill or power loss can leave the
temporary file behind. It is hidden and named after its destination:
`.<destination file name>.<random>.tatara-tmp` (for example
`.rshogi-100.ckpt.Ab3xYz.tatara-tmp`), and can be as large as the artifact.
Leftovers are never read as checkpoints and are not removed automatically,
because another writer may still be using them; delete them once no trainer is
writing to that directory.

Replacement on Windows goes through the standard library rename. It has not
been exercised by automated tests; if a program holding the destination open
blocks the replacement, close it and retry.

## Reading the output artifacts

Training writes the following files under `--output` (`$run_dir` in the examples):

| File | Format | Purpose |
|---|---|---|
| `<net-id>-<sb>.bin` | quantised NNUE binary | **The artifact to feed to the inference engine** (for the binary layout, see `crates/nnue-format`) |
| `<net-id>-<sb>.ckpt` | raw f32 weights + optimizer state | For `--resume`; not used for inference (pruned by `--keep-checkpoints`) |
| `<net-id>-<sb>.loader.json` | Teacher identity and input position | Keep with `.ckpt`; pruned together by `--keep-checkpoints` |
| `experiments/<id>.json` | JSON | Training settings, per-superbatch results and the run it was resumed from |

`<net-id>-<final sb>.bin` is the final net. It is loaded by the
[rshogi](https://github.com/SH11235/rshogi) engine. Other shogi engines such as
YaneuraOu cannot read it as it is (see
[Using the trained net](../README.md#using-the-trained-net)). Measure playing
strength by integrating it into the engine.

## Smoke test

To check only the GPU path before preparing data, run the architecture subcommand without
`--data`. It runs one forward and backward step as a smoke test:

```bash
target/release/nnue-train simple
# → if the run ends with a "[smoke/simple] PASSED" line, the GPU path is healthy

target/release/nnue-train layerstack --layerstack-head split-skip
# → "[smoke] PASSED"
```

`--layerstack-head dense-concat` has no smoke test and requires `--data`.

Or run the whole pipeline in a few seconds with a small run (1 sb × 3 batches):

```bash
target/release/nnue-train --data <PSV> \
  --output /tmp/smoke --net-id smoke \
  --superbatches 1 --batches-per-superbatch 3 \
  --save-rate 1 --threads 4 \
  --scale 290 --win-rate-model \
  --wrm-in-offset 0 --wrm-target-offset 0 \
  --wrm-in-scaling 290 --wrm-target-scaling 290 --wrm-nnue2score 290 \
  simple
```

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `kernel artifact nnue_train.{cubin,ptx,ll} not found` | Opt-in `oxide` builds only: build the kernels first with `bash scripts/build-kernels.sh`. For details, see [docs/setup.md](setup.md) |
| `libcublas.so` link error at build time | The build did not find the CUDA Toolkit in `CUDA_TOOLKIT_PATH`, `CUDA_HOME`, `CUDA_PATH` or the standard locations such as `/usr/local/cuda`. Build again with `CUDA_TOOLKIT_PATH=/path/to/cuda-12.x` |
| `libcublas.so` not found at run time | The dynamic loader does not know where the CUDA Toolkit is. Add its `lib64` directory to `LD_LIBRARY_PATH` or to the `ldconfig` settings |
| `CUDA_ERROR_INVALID_PTX` (driver error 218) | The embedded PTX does not match the GPU. The default build detects the target with `nvidia-smi`, but the detected value is not tracked by Cargo — after swapping the GPU, rebuild with `cargo clean -p cuda-native-runtime --release` first. On opt-in `oxide` builds with a sub-Ampere GPU (sm_75), export `CUDA_OXIDE_TARGET=sm_75`, then rebuild and rerun |
| pos/s extremely low (< 500K on an RTX 3080 Ti) | The end of each `[train] superbatch` line shows where the training thread waited: a large `loader_wait` means the dataloader cannot keep up, a large `gpu_wait` means the GPU is the limit, and `late_steps` counts steps queued after the GPU had already gone idle. Increase `--threads` (start from your physical core count, see [Key options](#key-options)) when the dataloader cannot keep up. `NNUE_TRAIN_STEP_PROFILE=1` prints the ms spent in each phase (h2d / fwd / bwd / optimizer) to stderr so you can see the breakdown |
| rejected with `--batch-size must be a multiple of 16` | The tiled dense matmul kernels require `b % 16 == 0`, so the CLI rejects other values at startup. Pass a multiple of 16 (the default 16384 satisfies the condition) |

## Related

- [docs/setup.md](setup.md) — toolchain (CUDA / NVCC, opt-in cuda-oxide) setup
- [Game-progress buckets: preparing `progress.bin`](progress-bin.md) — training and surveying the LayerStack bucket coefficients
- [Held-out validation](held-out-validation.md) — `test_loss` / `test_acc` setup and how to read the metrics
- [Training schedules](training-schedule.md) — learning-rate and WDL lambda scheduling
- [Tuning the WRM loss](wrm-loss-tuning.md) — the WRM transform and its tuning options (win-rate transform + generalized loss form)
- [Training speed](training-speed.md) — options that raise training throughput, and how to test them
