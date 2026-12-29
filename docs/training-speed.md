**English** | [日本語](training-speed.ja.md)

# Training speed

This page lists the options of `nnue-train` that shorten LayerStack training, in
the order in which to try them. All of them work without Threat features, except
`--ft-pair-rows`, which needs a partial `--threat-width`. Every architecture
accepts `--all-optim`, `--validation-rate` and `--skip-in-check`; the others are
options for LayerStack training on the native CUDA backend.

## What to try, in order

1. **`--all-optim`** lowers the numerical precision (FP16 and TF32).
2. **`--gpu-fast-paths`** enables the faster GPU code paths that your
   configuration supports. How positions are chosen for the gradients and the number
   of updates stay the same, but values are rounded differently.
3. **Options that change the training result**, such as `--ft-grad-keep` and
   `--ft-update-interval`. They can shorten training further. Check their effect
   on playing strength with your own training before adopting them.

If `loader_wait` is large in the training log, these options help little until
the data loader keeps up. See
[When reading the training data is the limit](#when-reading-the-training-data-is-the-limit)
first.

The following command uses steps 1 and 2. Options after `layerstack` belong to
that subcommand and are rejected before it. `--all-optim`, `--ft-grad-keep`,
`--ft-qa`, `--ft-weight-qat` and `--ft-i8-clamp` can be given on either side.

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths
```

`--qat dense` trains with the quantized output layers (see
[Dense QAT](dense-qat.md)). Several fast paths need it, but it is part of the
training recipe rather than a speed option. Without it, `--gpu-fast-paths`
leaves those paths out and training runs as usual.

For step 3, you could compute the FT weight gradient from about half of the
positions and update the FT weights once per three steps:

```bash
nnue-train \
  --data <teacher.psv> --output <run-dir> --net-id <name> \
  --superbatches <N> --batch-size 65536 --threads <N> \
  --all-optim --ft-grad-keep 0.5 \
  layerstack --layerstack-head dense-concat --num-buckets 16 \
  --progress-coeff <progress.bin> --qat dense \
  --gpu-fast-paths --ft-update-interval 3
```

If your engine can read networks with an FT scale of 255, you can also add
`--ft-qa 255 --ft-weight-qat --ft-i8-clamp`, which also lets `--gpu-fast-paths`
enable more paths, and then `--ft-grad-keep-from-l1`.

## Options at a glance

FT is the feature transformer, the first and largest layer. The speed figures
are for DenseConcat with 16 buckets, `--ft-out 1536` and `--batch-size 65536`.
The gains depend on the GPU and the configuration, and the gains of several
options do not add up.

### Options that keep the training result, apart from rounding

These options do not change the training formulas or the number of updates. The
rounding can differ, so the weights are not identical to those of a run without
them. `--ft-u8-activation` and `--ft-grad-gather-i8` round values to one byte,
which is coarser than the rounding of the others. `--all-optim` also lowers the
precision of the calculations, which can affect playing strength.

| Option | Effect | Requirements | Speed |
| --- | --- | --- | --- |
| `--all-optim` | Uses FP16 for the FT weights, the FT activations and the FT optimizer state, and TF32 for matrix products | An Ampere or newer GPU for the TF32 part to help | See the [README](../README.md) |
| `--gpu-fast-paths` | Enables the options of [this table](#faster-training-with-the-same-objective) that apply to your configuration | None; paths that do not apply are left out | See the [measured example](#measured-example) |
| `--ft-dense-rows N` | Sums the FT gradient of the most frequent rows with a matrix product | `--ft-grad-keep` below 1, `--ft-fp16-out` | RTX 5090: about +6% with 384 rows |
| `--ft-lazy-moments` | Skips the optimizer moments of FT rows without a gradient until they are used again | None for most configurations | Alone, within measurement noise (about 2%) |
| `--ft-u8-activation` | Stores the FT activations as bytes | `--qat dense`, `--ft-i8-clamp` | Alone, within measurement noise (about 2%) |
| `--ft-grad-gather-i8` | Rounds the FT output gradient to int8 before summing it | `--ft-grad-keep` below 1, `--ft-fp16-out` | RTX 5090: about +3 to +5% with FT 1536 (Threat width 512 and full width), about +9% with FT 3072 (full width) |
| `--ft-pair-rows` | Shares gradient sums between pairs of features | Partial-width Threat and no `--ft-grad-keep` below 1 | Leave at `auto`; see [Sharing FT gradient sums](#sharing-ft-gradient-sums) |
| `--l1-shared-from-buckets` | Sums the shared L1 gradient from the bucket gradients | None | On by default |
| `--blocking-gpu-wait` | Frees up to one CPU core while waiting for the GPU | None | Helps when the CPU is the limit |

### Options that change the training result

All are off by default. Check their effect on playing strength with your own
training.

| Option | Effect | Main requirements | Speed |
| --- | --- | --- | --- |
| `--ft-grad-keep R` | Computes the FT weight gradient from a random subset of the positions | Trainable FT weights | See the [measured example](#measured-example) |
| `--ft-update-interval K` | Updates the FT weights once per K steps | `--ft-grad-keep` below 1, `--optimizer ranger`, FP16 FT weights and activations, no `--init-from` | See the measured example |
| `--ft-i8-clamp` | Reads the FT weights as int8, clipped to ±127 | `--ft-weight-qat`, `--ft-qa 255`, FP16 FT weights and activations | See the measured example |
| `--ft-grad-keep-from-l1` | Chooses the positions of `--ft-grad-keep` before the FT gradient is computed | `--ft-grad-keep` below 1, `--ft-fp16-out`, at most 64 L1 outputs | RTX 5090: about +6% with Threat width 512 and with full width |

The figures of `--ft-dense-rows`, `--ft-grad-gather-i8` and
`--ft-grad-keep-from-l1` were measured on top of a configuration that already used
`--ft-grad-keep`, `--ft-update-interval 3` and `--ft-i8-clamp`.

`--all-optim` includes the FP16 options that the tables ask for (`--ft-fp16` and
`--ft-fp16-out`).

### Measured example

RTX 3080 Ti, without Threat features, adding options one after another. Every
row uses `--all-optim` and `--qat dense`:

| Options | Million positions/s |
| --- | ---: |
| No speed options | 2.62 |
| `--ft-grad-keep 0.5` and the paths that do not need `--ft-i8-clamp`, except `--ft-grad-gather-i8` | 3.70 |
| + `--ft-update-interval 3` | 4.78 |
| + `--ft-i8-clamp` and the options that need it | 5.43 |
| + `--ft-grad-keep-from-l1` | 5.94 |
| + `--ft-grad-gather-i8` | 6.08 |

## Lower numerical precision (`--all-optim`)

`--all-optim` turns on `--ft-fp16`, `--ft-fp16-out`, `--fp16-opt-state` and
`--tf32`. Give these individually to use only some of them; `--ft-fp16-out`
requires `--ft-fp16`. Before `simple` or `layerstack`, only `--ft-fp16` and
`--fp16-opt-state` are accepted; put `--ft-fp16-out` and `--tf32` after it.

## Faster training with the same objective

These options are off by default and can be combined when the requirements of
each are met.

| Option | Effect | Requirements |
| --- | --- | --- |
| `--l1-skip-zero-shared` | Skips the shared L1 product in the FT gradient while dense QAT holds the shared weights at zero | `--qat dense`, `--ft-fp16-out`; above 64 L1 outputs also `--l1-shared-from-buckets=true`, which already skips the product |
| `--ft-grad-keep-norm-in-post` | Computes the gradient norm for `--ft-grad-keep` while writing the FT output gradient | `--ft-grad-keep` below 1, `--ft-fp16-out`, at most 64 L1 outputs; no effect with `--ft-grad-keep-from-l1` or `--king-aux-weight` above 0 |
| `--batch-dense-optimizer` | Updates the weights and biases outside the FT weight table together | None |
| `--l1-grad-from-levels` | Computes the L1 weight gradient from the integer L1 inputs | `--qat dense`, `--ft-fp16-out`, `--l1-shared-from-buckets=true` |
| `--fuse-ft-forward-post` | Computes the FT sums and the L1 inputs in one pass | `--qat dense`, `--ft-i8-clamp` |
| `--fuse-layerstack-tail` | Computes L2, L3, the loss and their gradients in one kernel | `--qat dense`, `--layerstack-head dense-concat`, 16, 32, 48, 64 or 80 L1 outputs, at most 64 L2 outputs |
| `--ft-dense-rows N` | Sums the FT gradient of about the N most frequent rows with a matrix product; N is a multiple of 128 up to 4096. Off by default, 384 with `--gpu-fast-paths`, and always off with 0 | `--ft-grad-keep` below 1, `--ft-fp16-out`; a partial `--threat-width` must be divisible by 8; conflicts with `--freeze-ft`, `--psqt` and `--precision-steps` |
| `--ft-u8-activation` | Stores the FT activations as bytes in units of 1/255 ([details](#--ft-u8-activation)) | `--qat dense`, `--ft-i8-clamp`; conflicts with `--king-aux-weight` above 0 |
| `--ft-grad-gather-i8` | Rounds the FT output gradient to int8 before summing it ([details](#--ft-grad-gather-i8)) | `--ft-grad-keep` below 1, `--ft-fp16-out`, `--ft-out` up to 8192; not available with `TATARA_PARTIAL_GATHER` set to `row` or `tile`; a partial `--threat-width` must be divisible by 8; conflicts with `--freeze-ft`, `--psqt` and `--precision-steps` |
| `--ft-lazy-moments` | Leaves the stored optimizer moments of FT rows without a gradient as they are and decays them by the elapsed steps at their next use | A partial `--threat-width` must be divisible by 8; conflicts with `--freeze-ft`, `--psqt` and `--precision-steps` |

`--l1-shared-from-buckets` is on by default.

### `--gpu-fast-paths`

`--gpu-fast-paths` enables the options of the table, except those whose
requirements are not met or that would have no effect with your other options.
The startup log lists the enabled options, and each one left out with the
reason; training continues either way. The choice does not depend on where a run
starts or ends, so a resumed run enables the same options as long as GPU memory
suffices. The bundle does not change how positions are chosen for the gradients or
the number of updates, but values are rounded differently, so `--ft-grad-keep` can
keep a few other positions. Its effect on playing strength has not been tested.

A number given with `--ft-dense-rows` is used as it is, and 0 leaves the option
out. `--ft-grad-gather-i8` and `--ft-dense-rows` use additional GPU memory. If it
runs out at startup, the bundle leaves them out in that order until the rest fits;
options that you give individually stay. A run resumed with a different amount of
free memory can therefore get another choice and be recorded as a different
recipe.

`--blocking-gpu-wait` and the options that change the training result stay as you
set them. `--gpu-fast-paths` turns on neither QAT nor `--ft-grad-keep`.
`experiment.json` records the enabled options one by one. `--all-optim` is a
separate bundle, and both can be given together.

### Requirements and the startup log

Training stops at startup when a requirement of an option that you give
individually is not met. The startup log also names requested options that stay
inactive for the whole run or start only once QAT does.

With `--eval-only` or `--rescore-input`, the options of the table above,
`--gpu-fast-paths`, `--blocking-gpu-wait`, `--ft-update-interval`,
`--ft-u8-activation`, `--ft-grad-keep-from-l1` and `--ft-grad-gather-i8` have no
effect, and the log says so. `--ft-grad-keep` below 1 is an error there.

### `--ft-u8-activation`

`--ft-u8-activation` stores the clamped FT activations as bytes in units of 1/255
instead of FP16, which halves the memory traffic of the FT outputs. The L1 inputs
stay the same. The FT gradient changes slightly: it is zero for columns exactly
at the levels 0 and 255, and the activations it is multiplied by have no FP16
rounding. It requires `--qat dense` and `--ft-i8-clamp`, and cannot be combined
with a positive `--king-aux-weight`. Steps before both QATs start keep FP16.

### `--ft-grad-gather-i8`

`--ft-grad-gather-i8` rounds the FT output gradient of each position kept by
`--ft-grad-keep` to int8 before the sparse index sums it. Each group of 128
consecutive FT columns of a position has its own scale, taken from the largest
magnitude over both perspectives in the group, so values below about 1/254 of that
become zero. Rows summed by `--ft-dense-rows` keep FP16. It adds
batch size × (2 × `--ft-out` + 4 × ceil(`--ft-out` / 128)) bytes of GPU memory, and
another 4 × (FT input features + 1 + batch size × the maximum number of active
features per perspective) bytes when it replaces the gather as described below.

It requires `--ft-grad-keep` below 1, `--ft-fp16-out` and `--ft-out` up to 8192. A
partial `--threat-width` must be divisible by 8. The gradients are summed by a
gather that reads both perspectives together: an automatic choice that reads each
perspective separately (row or tile) is replaced by interleaved tile gather. If you
set `TATARA_PARTIAL_GATHER`, use `auto`, `interleaved` or `interleaved-tile` (see
[Choosing the gather](#choosing-the-gather)). The option cannot be combined with
`--freeze-ft`, `--psqt` or `--precision-steps`. It can be
combined with the other speed options.

It is meant for wide FT rows whose gradients do not fit in the L2 cache, and the
gain varies with the GPU and the width. Compare it with and without the option.

## Options that change the training result in detail

### `--ft-grad-keep`

`--ft-grad-keep R` (0.05 to 1) computes FT weight gradients from a random subset
of each batch, about the fraction R of its positions. Positions with larger
gradients are kept more often, and each kept contribution is divided by its
probability, so the expected gradient is unchanged while its variance grows. FT
bias gradients still use every position, unless `--ft-grad-keep-from-l1` is
given.

Start with 0.5. Smaller values add much more variance. The default of 1 keeps
every position. Values below 1 turn `--ft-pair-rows auto` off, and cannot be
combined with `--freeze-ft` or a positive `--ft-pair-rows`.

`--teacher-shuffle-seed` is also the seed of this choice, even without a shuffle
window. Use the same seed to repeat a run.

### `--ft-update-interval`

`--ft-update-interval K` (1, 2, 3 or 6) updates the FT weights once per K steps
from the sum of the K gradients. The learning rates, weight decay and norm-loss
of those steps are applied together, and the optimizer's second moment uses the
square of the summed gradient. The FT bias and the layers after the FT are still
updated on every step. The default of 1 updates the FT weights on every step.

A superbatch always ends with an update, even when its length is not a multiple
of K. The first few steps of a new run, before the optimizer uses its variance
estimate, also update every time.

A K above 1 requires `--optimizer ranger` (the default), `--ft-grad-keep` below 1,
`--ft-factorize` (on by default), `--ft-fp16` and `--ft-fp16-out`. A partial
`--threat-width` must be divisible by 8, and the environment variable
`TATARA_PARTIAL_FOLD` must be unset or `fused`. It cannot be combined with
`--init-from` (which turns the FT factorizer off), `--freeze-ft`, `--psqt`,
`--precision-steps`, a positive `--ft-pair-rows` or an
`--ft-weight-clamp-i8-interval` above 0. The option does not bound the FT weights.

### Changing the values during a run

`--ft-grad-keep` and `--ft-update-interval` accept a list whose values change at
chosen superbatches:

```text
--ft-update-interval 6,3@120   # 6 at first, 3 from superbatch 120 on
--ft-grad-keep 0.35,0.5@81     # 0.35 at first, 0.5 from superbatch 81 on
```

The superbatch numbers must increase and start at 2 or later. Every ratio of a
list must be below 1. GPU memory is allocated for the largest ratio.
`experiment.json` records a list as text and a single value as a number.

Use the same values when resuming a run. A list needs no other setting, because
the superbatch number selects the value.

### `--ft-i8-clamp`

`--ft-i8-clamp` makes the FT forward pass read an int8 copy of the merged
weights, clipped to ±127. The exported weights are clipped the same way. Both
start together with FT weight QAT, so nothing changes before
`--ft-weight-qat-start-sb`.

It requires `--ft-weight-qat`, `--ft-qa 255`, `--ft-fp16` and `--ft-fp16-out`. A
partial `--threat-width` must be divisible by 16, a position can have at most 257
active features per perspective, and `TATARA_PARTIAL_FORWARD` must not be set. It
cannot be combined with `--precision-steps`.

`--ft-qa 255` changes the exported file: the engine has to support an FT scale of
255, and `--output-format yaneuraou` cannot be used.

### `--ft-grad-keep-from-l1`

`--ft-grad-keep-from-l1` chooses the positions of `--ft-grad-keep` before the FT
gradient is computed, and computes that gradient only for them. A position is
kept in proportion to the norm of its gradient at the L1 inputs, which ignores
the FT activation, so the FT weight gradient varies more than with the default
choice at the same fraction. FT bias gradients then also come only from the kept
positions. Both gradients are still unchanged on average.

It requires `--ft-grad-keep` below 1, `--ft-fp16-out` and at most 64 L1 outputs,
and cannot be combined with a positive `--king-aux-weight`.
`--ft-grad-keep-norm-in-post` has no effect with it.

## When reading the training data is the limit

The gains above are hidden when the GPU waits for training data. The end of each
`[train] superbatch` line shows how the training thread spent its waiting time:

| Value | Meaning |
| --- | --- |
| `loader_wait` | Seconds spent waiting for the next batch from the data loader |
| `gpu_wait` | Seconds spent waiting for the GPU to finish a step or an input transfer |
| `late_steps` | Number of steps that were queued after the GPU had already finished the previous one |

Compare them with the length of the superbatch (`sb ...s` on the same line).

- A large `loader_wait` together with many `late_steps` means that the data loader
  is the limit. GPU options do not help much.
- A large `gpu_wait` with `loader_wait` near zero means that the GPU is the limit.
  The options on this page can help.

`experiment.json` records the same values as `loader_wait_secs`, `gpu_wait_secs`
and `late_steps` for each superbatch. Time spent on held-out validation is
included neither in these values nor in `pos/s`.

When the data loader is the limit, try the following:

- Raise `--threads`, starting from the number of physical CPU cores. For
  compressed teachers (`.psv.zst`), also raise `--zstd-decode-threads`.
- Try `--blocking-gpu-wait`. The threads that wait for the loss of a step or for
  an input transfer sleep instead of polling, which frees up to one CPU core for
  the data loader or other programs. The training result does not change. Waking
  up takes longer, so training can become slower when the GPU steps are very
  short.
- If you use `--skip-in-check`, write the check results once and pass them with
  `--in-check-mask`, so that rows are not decoded for check detection. The batches
  stay the same. See
  [Training position sampling](training-quickstart.md#training-position-sampling).
  `--skip-in-check` itself changes which positions are used for training, so
  decide on it as part of the recipe, not for speed.

`--validation-rate N` runs held-out validation only every N superbatches and at
the last one. It shortens the whole run when validation takes long, but does not
raise `pos/s`. The training result does not change; `test_loss` is missing for the
other superbatches. See [Held-out validation](held-out-validation.md).

## Differences between GPUs

### Comparing options on your GPU

1. Use the same data and settings for both runs, separate output directories, and
   at least three superbatches.
2. Run without the option, then with it, then repeat in reverse order.
3. Compare `pos/s` from superbatch 2 onward. The first superbatch includes the
   warm-up of the kernels and the data loader.
4. Check that `loader_wait` is small in all runs. Otherwise you are comparing the
   data loader.

Treat a difference of about 2% or less as noise unless it repeats in every run.
Options that start with QAT need a comparison in which QAT is already active.

### Sharing FT gradient sums

Usually you can leave `--ft-pair-rows` and `--l1-shared-from-buckets` at their
defaults. `--ft-pair-rows auto` shares gradient sums for up to 1,000 disjoint
feature pairs only when the trainer automatically chooses tile gather because a
column tile takes more than half of the GPU's L2 cache (known L2 below 80 MiB).
The limit is zero otherwise, including when width alone selects tile,
`TATARA_PARTIAL_GATHER` forces a gather, the Threat width is not divisible by
eight, or the run only evaluates or rescores positions. The startup log gives the
limit and reason.

Pairing requires native CUDA training with trainable FT weights, FP16 FT output
(`--all-optim` or `--ft-fp16` with `--ft-fp16-out`), partial-width Threat, both
widths divisible by four, at most 256 active features per perspective and
`--ft-grad-keep` at its default of 1. Auto disables pairing outside these
conditions. Use `--ft-pair-rows 0` to disable it or a positive integer to set the
limit explicitly.

These recommendations are for FT 1536, Threat 512, 16 buckets and batch size
65536, without `--ft-grad-keep`.

| GPU | Automatic gather | Recommended `--ft-pair-rows` |
| --- | --- | --- |
| RTX 3080 Ti (6 MiB L2) | Tile | `auto` (resolves to 1000) |
| RTX 5090 (about 96 MiB L2) | Interleaved | `auto` (resolves to 0) |
| Other GPUs | Depends on L2 size | `auto`, then compare 0 and 1000 as described above |

On other GPUs, specify 1000 if it is consistently faster than 0.

Leave pairing off when the automatic gather is interleaved or interleaved tile,
because pairing switches it to row gather. Tile gather keeps its layout for real
rows and uses row gather for pairs. Pairing needs about 60 MiB more GPU memory in
this configuration. With `auto`, training continues without pairs if that memory
is not available.

The trainer selects pairs from the first training batch, including after resume,
and trains on that batch normally. It pools co-occurrence counts from both
perspectives, counting within each perspective. Features and pairs need at least
eight occurrences. Within each section, pairs are ranked by count times row
width, with feature IDs breaking ties. Each feature can join one pair.
Checkpoints and exports contain no pair table. `experiment.json` records the
resolved limit in `params.ft_pair_rows` and the number selected in
`results.effective_ft_pair_rows`.

LayerStack training also sums bucket gradients for shared L1 parameters by
default. The TF32 path can combine weights before multiplication.
`--l1-shared-from-buckets` enables this explicitly and
`--l1-shared-from-buckets=false` disables it. `--ft-pair-rows` and
`--l1-shared-from-buckets` preserve the training objective. Floating-point
rounding can differ, especially with TF32, so subsequent training can diverge.

### Choosing the gather

A gather is the GPU kernel that sums the FT gradient for each feature row. The
trainer chooses one from the L2 cache size, the batch size and the widths. When
`--ft-out` plus the Threat width (0 without Threat features) is 5120 or more, it
uses tile gather on every GPU. Below that, with full-width Threat or without
Threat features, a GPU with at least 80 MiB of L2 uses interleaved tile gather
when the kept FT gradients exceed L2 but 256 columns of them fit. With
`--ft-grad-gather-i8`, interleaved tile gather replaces an automatic row or tile
gather.

To compare gathers, set `TATARA_PARTIAL_GATHER` to `row`, `interleaved`, `tile`
or `interleaved-tile`; the default is `auto`. The last two accept the threads and
feature rows of a GPU block, for example `interleaved-tile:512x4`. The number of
threads is a multiple of 32 up to 1024 and must be divisible by the number of
rows. A block covers `2 * threads / rows` columns, or twice as many with
`--ft-grad-gather-i8`.

The variable applies to native CUDA training with FP16 FT output, both widths
divisible by four, and one of the following: a partial `--threat-width`,
`--ft-i8-clamp`, `--ft-grad-gather-i8`, `--threat-square-factorize`,
`--king-region-factorize`, `--king-relative-factorize`, `--ft-update-interval`
above 1, or `--gpu-fast-paths` together with `--ft-grad-keep` below 1. The
interleaved gathers also need a Threat width divisible by eight and no `--psqt`, and tile gather without `--ft-grad-keep` needs a Threat width
divisible by eight; otherwise row gather runs. The startup log names the gather
chosen before feature pairing is set up, or says that the variable has no effect.

### Rows per optimizer thread

The FT optimizer lets each GPU thread update eight rows when L2 is at least
80 MiB and four otherwise. To compare, set `TATARA_FT_OPTIMIZER_ROWS` to `2`,
`4`, `8` or `16`; the default is `auto`, and the startup log gives the number. It
does not change an update, but with `--norm-loss` the column norms that the next
update reads can round differently.

## Related pages

- [Training quickstart](training-quickstart.md): the training steps and the main options
- [Partial Threat width](partial-threat-width.md): narrower Threat rows, which make the FT smaller
- [Dense QAT](dense-qat.md): `--qat dense` and its warmup
- [`bench-pos`](bench-pos.md): repeatable throughput measurements on real data
