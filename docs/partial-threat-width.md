# Partial Threat width

LayerStack training can keep the piece feature transformer at its full output width while giving Threat rows fewer columns:

```text
nnue-train --data /path/to/train.psv --output /path/to/run layerstack --layerstack-head split-skip --ft-out 1536 --threat-profile full --threat-width 512
```

Use the normal training data, output and schedule options for your run. `--threat-width` is a LayerStack option, requires a Threat profile and accepts a positive even number no larger than `--ft-out`. Omitting it uses the full FT output width. An explicit full width has the same training and artifact layout as omission. `--threat-square-factorize`, `--king-region-factorize`, `--king-relative-factorize`, `--ft-i8-clamp`, `--ft-grad-gather-i8` and `--ft-update-interval` above 1 use the packed layout below at full width too; files are unchanged. `experiment.json` records a partial width as `params.threat_width`; the field is omitted for full width.

## Dropping mutual attacks

When two pieces attack each other, Threat normally activates one feature per
direction. These profiles keep only one of them, so fewer features are active:

| `--threat-profile` | Profile ID | Threat inputs | What changes |
| --- | --- | --- | --- |
| `full-symdedup` | 4 | 216,720 | Drops one direction between pieces of different classes |
| `center-symdedup` | 5 | 216,720 | Also handles pieces of the same class, dropping the attack from the piece nearer the board center |
| `compact-symdedup` | 6 | 198,288 | Same active features as `center-symdedup`, without input rows that can never be active |
| `compact-direct` | 7 | 198,288 | Same table as `compact-symdedup`, without mirroring Threat squares by king position |

For pieces of the same class, distance from the center compares files first, then
ranks; when both are equal, both directions stay active. Between different
classes one direction is always dropped, whatever the distances. Weights cannot be moved between profiles, even when
the number of inputs is the same. Use an engine built for the same profile ID.

## Defended targets

LayerStack accepts `--threat-defended` with `--threat-profile cross-side`. It uses the
same Threat edges and splits their 96,320 rows into two banks. Add 96,320 to the
Threat-local index in both perspectives when a piece of the target's color,
including the king, attacks the target square with the current board occupancy.
The base features and the number of active indices are unchanged. Training-only
Threat factors are allocated per bank.

The exported architecture contains `Threat=192640`, `ThreatProfile=10` and
`ThreatDefended=1`. The feature hash is the CrossSide hash XOR the FNV-1a 32-bit
hash of `threat-defended`. The stream retains its existing layout, with 192,640
Threat rows. Without the flag, the CrossSide header and row layout stay the same.
The run records the flag as `params.threat_defended` in `experiment.json`. When
loading weights for training or evaluation, choose the same setting as the file.


For FT output width L and Threat width T, compact Threat column j maps to FT column j for j < T/2, and to L/2 + j - T/2 otherwise. Thus each pairwise half receives its first T/2 Threat columns. Piece rows and FT bias retain width L. Feature indexing, Threat profile, quantization scale and PSQT behavior are unchanged.

The training matrix is packed as `[piece real × L, Threat real × T, piece virtual × L, Threat virtual × T]`. Virtual rows exist only with the FT factorizer; the Threat virtual block holds the threat-pair rows followed, with `--threat-square-factorize`, by the Threat square rows (see [Training schedules](training-schedule.md#threat-square-factors---threat-square-factorize)). With `--king-region-factorize`, the full-width king-region piece rows follow the Threat virtual block. Optimizer moments and lookahead weights use the same packed layout. Forward reads a packed cache with factorizer contributions folded once after each optimizer step and after checkpoint loading. FP16 weight mode rounds the folded weight to FP16 before caching; the compact cache stores those rounded values as FP32. FP16 outputs and optimizer states are supported. Native forward groups positions by king bucket and loads four columns together when both widths are divisible by eight. The native fused optimizer updates the packed piece and Threat blocks with their respective row widths when the Threat width is divisible by eight and the FT width is divisible by four. Other widths and the cuda-oxide backend use separate optimizer kernels. FT norm reduction partitions rows across the GPU; fused updates accumulate the norms for the following step. Gradient gathering keeps the packed layout. `--precision-steps` requires full width and none of the options that select this layout.

Without Threat features, `--ft-i8-clamp`, `--ft-grad-gather-i8` and `--ft-update-interval` above 1 select the same layout with only the piece blocks, all of width L. That is also the order of a run without these options, so the checkpoint and network formats are the same and either kind of run can resume the other.

## Faster training with changed updates

Six options make training faster and also change what the network learns. All
are off by default. Compare playing strength before adopting them for a recipe.

- `--ft-grad-keep R` (0.05 to 1) computes FT weight gradients from a random
  subset of each batch, about the fraction R of its positions. Positions with
  larger gradients are kept more often, and each kept contribution is divided
  by its probability, so the expected gradient is unchanged while its variance
  grows. FT bias gradients still use every position, unless
  `--ft-grad-keep-from-l1` is given. Start with 0.5. Smaller
  values add much more variance. Values below 1 require native LayerStack
  training, turn `--ft-pair-rows auto` off, and cannot be combined with
  `--freeze-ft` or a positive `--ft-pair-rows`. The default of 1 keeps every
  position.
- `--ft-i8-clamp` makes the FT forward pass read an int8 copy of the merged
  weights, clipped to ±127. The exported weights are clipped the same way. Both
  start together with FT weight QAT, so nothing changes before
  `--ft-weight-qat-start-sb`. It requires native LayerStack training,
  `--ft-weight-qat`, `--ft-qa 255`, `--ft-fp16` and `--ft-fp16-out` (the last
  two are included in `--all-optim`). Threat features are not needed. `--ft-out`
  and a partial `--threat-width` must be divisible by 16, with at most 257
  active features per perspective and automatic forward selection.
- `--ft-update-interval K` (1, 2, 3 or 6) updates the FT weights once per K steps
  from the sum of the K gradients. The learning rates, weight decay and
  norm-loss of those steps are applied together, and the optimizer's second
  moment uses the square of the summed gradient. The FT bias and the layers
  after the FT are still updated on every step. A superbatch always ends with an
  update, even when its length is not a multiple of K. The first few steps of a
  new run, before the optimizer uses its variance estimate, also update every
  time. It requires native
  LayerStack training, `--optimizer ranger`, `--ft-grad-keep` below 1,
  `--ft-factorize`, `--ft-fp16` and `--ft-fp16-out`. Threat features are not
  needed; a partial `--threat-width` must be divisible by 8. It cannot be
  combined with `--freeze-ft`, `--psqt`, `--precision-steps`, `--ft-pair-rows`
  or an `--ft-weight-clamp-i8-interval` above 0. It does not bound the FT
  weights. The default of 1 updates on every step.
- `--ft-u8-activation` stores the clamped FT activations as bytes in units of
  1/255 instead of FP16, which halves the memory traffic of the FT outputs. The
  L1 inputs stay the same. The FT gradient changes slightly: it is zero for
  columns exactly at the levels 0 and 255, and the activations it is multiplied
  by have no FP16 rounding. It requires `--qat dense` and `--ft-i8-clamp`, and
  cannot be combined with a positive `--king-aux-weight`. Steps before both QATs
  start keep FP16.
- `--ft-grad-keep-from-l1` chooses the positions of `--ft-grad-keep` before the
  FT gradient is computed, and computes that gradient only for them. A position
  is kept in proportion to the norm of its gradient at the L1 inputs, which
  ignores the FT activation, so the FT weight gradient varies more than with the
  default choice at the same fraction. FT bias gradients then also come only
  from the kept positions. Both gradients are still unchanged on average. It
  requires `--ft-grad-keep` below 1, `--ft-fp16-out` and at most 64 L1 outputs,
  and cannot be combined with a positive `--king-aux-weight`.
  `--ft-grad-keep-norm-in-post` has no effect with it.
- `--ft-grad-gather-i8` rounds the FT output gradient of each position kept by
  `--ft-grad-keep` to int8 before the sparse index sums it. Each position has
  its own scale, set by its largest value over both perspectives, so values
  below about 1/254 of that become zero. Rows summed by `--ft-dense-rows` keep
  FP16. It can be combined with the other options of this list. It is meant for a wide Threat part or a wide FT on a GPU with a large L2 cache, and
  adds about 2 × batch size × `--ft-out` bytes of GPU memory. It requires
  native LayerStack training, `--ft-grad-keep` below 1, `--ft-fp16-out`,
  `--ft-out` up to 8192, both widths divisible by 8, and a
  gather that reads both perspectives together. Automatic selection uses such a
  gather for most widths on GPUs with at least 80 MiB of L2; elsewhere set
  `TATARA_PARTIAL_GATHER` to `interleaved` or `interleaved-tile`. It cannot be
  combined with `--freeze-ft`, `--psqt` or `--precision-steps`.

`--ft-grad-keep` and `--ft-update-interval` can change during a run. A list such
as `--ft-update-interval 6,3@120` starts with 6 and uses 3 from superbatch 120
on; `--ft-grad-keep 0.35,0.5@81` works the same way. The superbatch numbers must
increase and start at 2 or later. Every ratio of a list must be below 1. GPU
memory is allocated for the largest ratio. `experiment.json` records a list as
text and a single value as a number.

The gain depends on the GPU and is hidden when reading the training data is the
bottleneck. Use the same values when resuming a run. A list needs no other
setting, because the superbatch number selects the value.

## Faster training with the same objective

These LayerStack options are off by default. They change which GPU kernels run
and at most the rounding, not the training objective. They require the native
backend and can be combined when the requirements of each are met.

| Option | Effect | Requirements |
| --- | --- | --- |
| `--l1-skip-zero-shared` | Skips the shared L1 product in the FT gradient while dense QAT holds the shared weights at zero | `--qat dense`, `--ft-fp16-out`; above 64 L1 outputs also `--l1-shared-from-buckets true`, which already skips the product |
| `--ft-grad-keep-norm-in-post` | Computes the gradient norm for `--ft-grad-keep` while writing the FT output gradient | `--ft-grad-keep` below 1, `--ft-fp16-out`, at most 64 L1 outputs |
| `--batch-dense-optimizer` | Updates the weights and biases outside the FT weight table together | None |
| `--l1-grad-from-levels` | Computes the L1 weight gradient from the integer L1 inputs | `--qat dense`, `--ft-fp16-out`, `--l1-shared-from-buckets true` |
| `--fuse-ft-forward-post` | Computes the FT sums and the L1 inputs in one pass | `--qat dense`, `--ft-i8-clamp` |
| `--fuse-layerstack-tail` | Computes L2, L3, the loss and their gradients in one kernel | `--qat dense`, `--layerstack-head dense-concat`, 16, 32, 48, 64 or 80 L1 outputs, at most 64 L2 outputs |
| `--ft-dense-rows N` | Sums the FT gradient of about the N most frequent rows with a matrix product; N is a multiple of 128 up to 4096 | `--ft-grad-keep` below 1, `--ft-fp16-out`, `--ft-out` and `--threat-width` divisible by 8; conflicts with `--freeze-ft`, `--psqt` and `--precision-steps` |
| `--ft-lazy-moments` | Leaves the stored optimizer moments of FT rows without a gradient as they are and decays them by the elapsed steps at their next use | A partial `--threat-width` must be divisible by 8; conflicts with `--freeze-ft`, `--psqt` and `--precision-steps` |

`--gpu-fast-paths` enables the first six options of the table, except those whose
requirements are not met or that would have no effect with your other options.
The startup log lists the enabled options, and each one left out with the
reason; training continues either way. The choice does not depend on where a run
starts or ends, so a resumed run enables the same options. It does not change
the formulas or the number of updates, but rounding can differ, and its effect
on playing strength has not been tested.
`--ft-dense-rows`, `--ft-lazy-moments`, `--blocking-gpu-wait` and the options
that change the training result stay as you set them, and it turns on neither
QAT nor `--ft-grad-keep`. `experiment.json` records the enabled options one by one.
`--all-optim` is a different bundle: it lowers the numerical precision (FP16
and TF32). Both can be given together, and `--all-optim` provides the
`--ft-fp16-out` that several of the options need.

`--blocking-gpu-wait` changes no computation. The threads that wait for the loss
of a step or for an input transfer sleep instead of polling, which frees up to
one CPU core for the data loader or other programs. Try it when the CPU limits
the training speed.

`--l1-shared-from-buckets` is on by default, and `--all-optim` includes
`--ft-fp16-out`. Training stops at startup when a requirement of an option that
you give individually is not met. The startup log also names requested options
that stay inactive for the whole run or start only once QAT does. With
`--eval-only` or `--rescore-input` these options have no effect, and the log
says so.

## Sharing FT gradient sums

Usually you can leave `--ft-pair-rows` and `--l1-shared-from-buckets` at their defaults.
`--ft-pair-rows auto` shares gradient sums for up to 1,000 disjoint feature
pairs only when the trainer automatically chooses tile gather because a column
tile takes more than half of the GPU's L2 cache (known L2 below 80 MiB).
The limit is zero otherwise, including when width alone selects tile,
`TATARA_PARTIAL_GATHER` forces a gather, the Threat width
is not divisible by eight, or the run only evaluates or rescores positions. The startup log gives the limit and reason.

Pairing requires native CUDA training with trainable FT weights, FP16 FT output
(`--all-optim` or `--ft-fp16` with `--ft-fp16-out`), partial-width Threat,
both widths divisible by four and at most 256 active features per perspective.
Auto disables pairing outside these conditions. Use `--ft-pair-rows 0` to
disable it or a positive integer to set the limit explicitly.

These recommendations are for FT 1536, Threat 512, 16 buckets and batch size 65536.

| GPU | Automatic gather | Recommended `--ft-pair-rows` |
| --- | --- | --- |
| RTX 3080 Ti (6 MiB L2) | Tile | `auto` (resolves to 1000) |
| RTX 5090 (about 96 MiB L2) | Interleaved | `auto` (resolves to 0) |
| Other GPUs | Depends on L2 size | `auto`, then compare 0 and 1000 with the steps below |

In the packed layout with full-width Threat or without Threat features, a GPU with a large L2 uses interleaved tile gather when
the kept FT gradients exceed L2 but 256 columns of them fit.

Leave pairing off when the automatic gather is interleaved or interleaved tile,
because pairing switches it to row gather. Tile gather keeps its layout for real rows and uses
row gather for pairs. Pairing needs about 60 MiB more GPU memory in this
configuration. With `auto`, training continues without pairs if that memory is
not available.

To compare gathers, set `TATARA_PARTIAL_GATHER` to `row`, `interleaved`, `tile`
or `interleaved-tile`; the default is `auto`. The last two accept the threads
and feature rows of a GPU block, for example `interleaved-tile:512x4`. A block
covers `2 * threads / rows` columns. The variable applies to native CUDA training
with FP16 FT output and a partial `--threat-width`, `--ft-i8-clamp`,
`--ft-grad-gather-i8`, `--threat-square-factorize`, `--king-region-factorize`,
`--king-relative-factorize` or `--ft-update-interval` above 1, when both widths
are divisible by four. The
interleaved gathers also need a Threat width divisible by eight, and so does tile
gather without `--ft-grad-keep`; otherwise row gather runs. The startup log names
the gather chosen before feature pairing is set up, or says that the variable has
no effect.

The FT optimizer lets each GPU thread update eight rows when L2 is at least
80 MiB and four otherwise. To compare, set `TATARA_FT_OPTIMIZER_ROWS` to `2`,
`4`, `8` or `16`; the default is `auto`, and the startup log gives the number.
It does not change an update, but with `--norm-loss` the column norms that the
next update reads can round differently.

To check your GPU, run four short training jobs with the same data and settings
and separate output directories. Run `--ft-pair-rows 0` then
`--ft-pair-rows 1000`, then repeat in reverse order. Compare pos/s from
superbatch 2 onward. Specify 1000 if it is consistently faster.

LayerStack training also sums bucket gradients for shared L1 parameters by
default. The TF32 path can combine weights before multiplication.
`--l1-shared-from-buckets` enables this explicitly and
`--l1-shared-from-buckets=false` disables it. `--ft-pair-rows` and `--l1-shared-from-buckets` preserve
the training objective. Floating-point rounding can differ, especially with
TF32, so subsequent training can diverge.

The trainer selects pairs from the first training batch, including after resume,
and trains on that batch normally. It pools co-occurrence counts from both
perspectives, counting within each perspective. Features and pairs need at
least eight occurrences. Within each section, pairs are ranked by count times
row width, with feature IDs breaking ties. Each feature can join one pair.
Checkpoints and exports contain no pair table. `experiment.json` records the
resolved limit in `params.ft_pair_rows` and the number selected in
`results.effective_ft_pair_rows`.

## Quantized export

The LayerStack version remains `0x7AF32F21`. All integers are little endian. The header writer is `LayerStackWeights::write_quantised_header`:

1. Version, u32.
2. Existing network hash, u32.
3. Architecture string byte length, u32.
4. Architecture string bytes.
5. Number of output buckets, u32.
6. Existing feature-transform hash, u32.

For partial width only, the architecture string ends with `,ThreatWidth=T`, using a decimal integer. This is the only additional width field; there is no binary width word in the payload. The existing `Threat=<feature count>` and optional `ThreatProfile=<id>` fields retain their meanings. Consumers must validate the width token before interpreting the weight payload. Full width omits the token and retains the existing bytes.

The payload keeps the existing order: compressed FT biases, compressed piece FT weights, optional PSQT, Threat weights, then the existing LayerStack dense layers. A nonzero Threat profile id is still written as u32 immediately before the Threat weights. Threat weights are raw signed i8 in feature-major order, with T consecutive columns per feature. Their scale remains QA=127 and their clamp remains [-127,127]. No Threat bias is added. Full width stores L columns per Threat feature as before.

`eval-sfen` detects `ThreatWidth` from the architecture string and uses the same column mapping. A partial-width file requires an engine reader that understands the token and compact rows.

## Checkpoints

Full-width raw checkpoints use version 11 for Ranger, RAdam, or AdamW and version 12 for SGD. Partial-width raw checkpoints use version 13 for Ranger and AdamW, version 14 for SGD, and version 15 for RAdam. Transferring momentum from a version 13 checkpoint to SGD requires producer metadata identifying RAdam. All partial-width versions add one u64 Threat width immediately after the feature hash and before the producer run id. Other header fields and parameter-group serialization retain their existing order. Resume validates the width and rejects changes of width. Restarting from a quantized file likewise requires the matching profile and `--threat-width`.

## Throughput comparison

Use the same representative small PSV and progress coefficients for both widths. About one to four million PSV records is sufficient; the loader wraps at EOF. Keep other GPU workloads stopped. For an RTX 5090, select the native CUDA target explicitly so Cargo also replaces any artifacts built without GPU detection:

```bash
TATARA_CUDA_COMPUTE=120 cargo build -p nnue-trainer --release -j 4
```

For another GPU, use its numeric compute capability instead of `120`.

The following runs 384 batches per process, twice per width, with the factorizer left at its default enabled setting. Set `SHOGI_DATA` to the shared data root before running. The output directory is unique to avoid overwriting checkpoints:

```bash
set -euo pipefail
psv=/path/to/small.psv
progress=/path/to/progress.bin
mkdir -p "${SHOGI_DATA:?}/runs/tatara"
bench_root=$(mktemp -d "$SHOGI_DATA/runs/tatara/threat-width-bench.XXXXXX")
unset NNUE_TRAIN_STEP_PROFILE
export NNUE_TRAIN_BATCH_PROGRESS_EVERY=0
for repeat in 1 2; do
  for width in full 512; do
    width_args=()
    if [[ "$width" != full ]]; then
      width_args=(--threat-width "$width")
    fi
    target/release/nnue-train \
      --data "$psv" --output "$bench_root/width-$width-run-$repeat" \
      --progress-coeff "$progress" --batch-size 65536 \
      --superbatches 3 --batches-per-superbatch 128 \
      --teacher-shuffle-buffer-mib 0 --optimizer ranger --norm-loss \
      layerstack --layerstack-head split-skip --ft-out 1536 --l1 16 --l2 64 --num-buckets 8 \
      --qat dense --threat-profile full "${width_args[@]}" \
      2>&1 | tee "$bench_root/width-$width-run-$repeat.log"
  done
done
```

Compare the `pos/s` values from superbatches 2 and 3; the first superbatch warms up the kernels and data pipeline. These timings cover training and data loading, and exclude checkpoint writing. Report both repetitions and the GPU model. Losses between different widths are not a numerical equivalence check. For a before/after comparison of the trainer, run the same 512-width command with each trainer revision.

GPU validation of the compact kernels, optimizer equivalence, and checkpoint resume is separate from timing:

```bash
cargo test -p nnue-trainer --release -j 4 partial_threat_ -- --test-threads=1
cargo test -p nnue-trainer --release -j 4 fused_ft_optimizer_matches_separate_launches -- --test-threads=1
```

## Pinned pieces

Build `nnue-trainer` with Cargo feature `king-features` and pass
`--king-features pins` with `--threat-profile full` to learn two sets of pin
squares, one for each side relative to the perspective. The extra rows share
a pair factor per side when FT factorization is enabled. Threat square
factors apply to the existing attack rows. Exported nets carry the
`PinnedPieces=1` header token and require an engine that accepts it.
The default is `--king-features off`. Build `eval-sfen` and `ckpt-average`
with the same Cargo feature to inspect pinned nets and export their checkpoints.
