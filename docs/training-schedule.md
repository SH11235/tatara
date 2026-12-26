**English** | [日本語](training-schedule.ja.md)

# Training schedules

A run has two independent schedulers: the **learning rate** (`--lr-schedule`) and
the **WDL lambda** (`--wdl` / `--start-wdl` / `--end-wdl` / `--wdl-cycle-delta`).
Both are recomputed from the CLI arguments and the restored checkpoint state.
This document explains what each scheduler does and how it behaves on
`--resume`, together with the options that change the learning rate of single
layers and rows.

For how to run training, see the [training quickstart](training-quickstart.md).
For the exact syntax, range and default of each flag, run `nnue-train --help`.

## QAT warmup (`--qat-warmup-steps`)

LayerStack `--qat dense --qat-warmup-steps N` disables QAT for the first N
optimizer updates, then switches it on. The counter is cumulative across resume
and independent of the LR schedule. An omitted value inherits the checkpoint;
an explicit mismatch is rejected. A checkpoint without a saved value has no warmup.
Validation uses the current QAT state; integer export always quantizes the masters.
See [Dense QAT](dense-qat.md#warmup) for scope and forward-only resume behavior.

## Learning rate schedule (`--lr-schedule`)

`--lr-schedule` selects how the learning rate moves across the run. The options:

- `step` (default) — multiply the LR by `--lr-gamma` every `--lr-step`
  superbatches.
- `constant` — hold `--lr` for the whole run.
- `drop` — one-shot multiply by `--lr-gamma` after `--lr-step` superbatches.
- `linear` / `cosine` / `exponential` — decay from `--lr` to `--lr-final` by
  `--lr-final-superbatch`, then hold.
- `one-cycle` — warm up over the first `--lr-warmup-pct` of the horizon, then
  cosine-anneal down.
- `wsd` — warmup-stable-decay: warm up linearly, hold the peak, then
  cosine-decay over the last `--lr-decay-pct` of the horizon (see below).

### One-cycle by optimizer updates (`--lr-total-steps`)

With `--lr-schedule one-cycle --lr-total-steps N`, the cycle advances once per
optimizer update, independently of `--superbatches`. N must be positive, and
only one-cycle and wsd accept the option. Without it, a fresh run schedules by
superbatch.

- The initial LR is `--lr / --lr-div-factor`; the final LR is the initial LR
  divided by `--lr-final-div-factor`.
- Updates are counted from zero, and both phases are half-cosines as in PyTorch.
  Warmup ends at `--lr-warmup-pct * N - 1` and cooldown ends at `N - 1`. Update
  N and later hold the value of update `N - 1`.
- The warmup end is not rounded, so when it is not an integer no update
  necessarily lands exactly on the maximum LR. The percentage is stored as f32
  and converted to f64 for this calculation.
- With a warmup percentage of 1.0, update `N - 1` reaches the maximum LR. With
  0, the cycle starts with the cooldown. If the warmup phase has zero length at
  update 0, that update uses the maximum LR.

The checkpoint saves N and the number of completed updates. On resume:

- an omitted N inherits the saved value, and a different N is rejected for
  one-cycle (wsd accepts one in some cases, see below);
- a schedule other than one-cycle or wsd is rejected. The checkpoint does not
  record which of the two wrote it, so pass the same `--lr-schedule`;
- a checkpoint without an update-based horizon cannot switch to this mode;
- changing the batch size or the batches per superbatch keeps the saved update
  count and the LR curve. Keep the other one-cycle options unchanged.

### Warmup-stable-decay (`wsd`)

`--lr-schedule wsd` follows the warmup-stable-decay scheduler written for the
nnue-pytorch trainer. Over a horizon of T units, with indices counted from zero:

- warmup: the first `W = max(1, floor(T * --lr-warmup-pct))` units rise
  linearly from `--lr / --lr-div-factor` to `--lr`;
- stable: `--lr` exactly, up to the decay start
  `S = max(W, T - max(1, floor(T * --lr-decay-pct)))`;
- decay: a half-cosine from `--lr` at S to
  `--lr / --lr-div-factor / --lr-final-div-factor` at index `T - 1`, which is
  then held.

`--lr-warmup-pct` must be below 1.0 for wsd because a warmup over the whole
horizon would never reach the peak or the decay.

The percentages are applied as the decimal values written on the command line
(the warmup percentage within f32 precision), so `floor` sees `T * 0.45` rather
than a value just below it.

With `--lr-total-steps N` the unit is the optimizer update (T = N, the index is
the number of completed updates), as with one-cycle. Without it the unit is the
superbatch: T is `--lr-final-superbatch` (or `--superbatches` when omitted),
superbatch n uses index n - 1, and the horizon is saved and restored as for the
decay schedules. The one-cycle defaults (`--lr-warmup-pct 0.2`,
`--lr-final-div-factor 1e4`) also apply to wsd, so pass the values you want
explicitly. For example, a 5% warmup, a 45% decay and a final divisor of 1000:

```bash
nnue-train --lr-schedule wsd --lr 8.75e-4 \
  --lr-warmup-pct 0.05 --lr-decay-pct 0.45 \
  --lr-div-factor 25 --lr-final-div-factor 1e3 \
  --superbatches 600 --batches-per-superbatch 6104 --lr-total-steps 3662400 \
  ... layerstack
```

#### Branching decays from one stable trunk

Because the stable phase is the same for every horizon once the warmup has
finished, one trunk can produce several run lengths. Run the trunk with the
longest horizon and save checkpoints during its stable phase (`--save-rate`;
with `--keep-checkpoints`, copy the branch-point checkpoint and its
`.loader.json` aside before they are rotated out).
To end a branch earlier, resume a stable-phase checkpoint with a shorter
horizon:

```bash
# trunk: 600 superbatches, checkpoint at superbatch 110 among others
nnue-train --lr-schedule wsd <recipe> --superbatches 600 \
  --lr-total-steps 3662400 --save-rate 10 --output trunk/ --net-id trunk ... layerstack

# branch: decay over the last 45% of 200 superbatches, starting from the trunk
nnue-train --lr-schedule wsd <recipe> --superbatches 200 \
  --lr-total-steps 1220800 --resume trunk/trunk-110.ckpt \
  --output branch200/ --net-id branch200 ... layerstack
```

The 600-superbatch branch is the trunk itself. On resume:

- Omitting `--lr-total-steps` (or, in superbatch mode, `--lr-final-superbatch`)
  keeps the checkpoint's horizon, so the resumed run reproduces the original
  sequence.
- A different value is accepted only when the resume position lies in the
  stable phase of both the checkpoint's horizon and the new one: after the
  warmup of each and no later than each decay start. The check uses the
  current `--lr-warmup-pct` and `--lr-decay-pct` for both, so keep the trunk's
  values. Otherwise training stops with an error before the first step.
- Use plain `--resume` with the checkpoint's `.loader.json` next to it, so the
  branch continues the trunk's teacher stream. `--start-superbatch` and
  `--resume-input restart` read the teachers from the beginning.
- Give the branch its own `--output` and `--net-id` so its checkpoints do not
  overwrite the trunk's.

Both the update-based and the superbatch-based horizon branch this way. The
update-based one also keeps the curve when the batch size changes on resume.

### Warmup within the first superbatch (`--lr-warmup-steps`)

`--lr-warmup-steps` adds a batch-level warmup over the first superbatch to the
selected schedule. `one-cycle` and `wsd` have their own warmup, so combining
them with this option is an error.

### Changing batch size on resume

You can change `--batch-size` and `--batches-per-superbatch` together while
keeping their product constant. Keep the checkpoint and its `.loader.json`
together. Accepted-record offsets, including partially consumed sampling
chunks, are restored with the new batch size. Teacher identities and input
settings must still match. If changing batch size changes the effective
shuffle window size (`window_records`), input restoration is rejected: use a
compatible batch size, or explicitly choose `--resume-input restart` to read
from the beginning.

Learning-rate schedules use superbatch numbers unless one-cycle or wsd has `--lr-total-steps`.
The saved horizon is restored, so changing the batch count does not compress
the curve. Keep the other schedule options unchanged; they come from the CLI.
Optimizer moments and step count continue from the checkpoint; smaller batches
produce more optimizer steps per superbatch. Batch-level warmup and batch WDL
jitter remain measured in batches, so their duration in positions can change.

### Horizon and resuming

The schedules with a **horizon** — the superbatch at which the curve reaches its
terminal LR — are the `linear` / `cosine` / `exponential` decays (their
`--lr-final-superbatch`), and `one-cycle` and `wsd` without `--lr-total-steps`
(wsd also takes `--lr-final-superbatch` as its horizon). When
`--lr-final-superbatch` is omitted, the horizon defaults to `--superbatches`. If
nothing were saved, resuming with a different `--superbatches` would stretch or
shrink the curve.

To keep the curve reproducible, a checkpoint records the resolved horizon and
`--resume` restores it. On resume the horizon is taken from, in priority order:

1. an explicit `--lr-final-superbatch` (decay schedules and wsd) — always wins;
2. the horizon saved in the checkpoint;
3. `--superbatches` — the fallback.

Without `--lr-total-steps`, one-cycle has a superbatch horizon, and the saved one
always wins over `--superbatches`. A checkpoint that holds no horizon falls back
to `--superbatches`. `step`, `constant` and `drop` have no horizon, so their curve
is the same on resume whatever `--superbatches` is.

## Learning rates and decay per layer and row

The options in this section come from the command line on every run, so supply
them again on resume. Values given explicitly appear in the startup log, the
experiment parameters and the recipe fingerprint; omitted options add no fields.

To change `--ft-grad-keep` or `--ft-update-interval` during a run, see
[Training speed](training-speed.md).

### First dense layer (`--l1-lr-mult`, `--l1-shared-weight-decay`)

`--l1-lr-mult` multiplies the scheduled rate for the weights of the first dense
layer after the FT, including the shared weights in both LayerStack heads. When
omitted, LayerStack uses `--dense-lr-mult` and simple uses 1.0. The weight decay
coefficient of L1 is the dense one in LayerStack and the global one in simple.

`--l1-shared-weight-decay` overrides the decay of the LayerStack L1 weights
shared by all buckets, in both heads. Bucket-specific L1 weights, other layers
and biases keep their coefficients, and the learning rate stays the one from
`--l1-lr-mult`. The value must be finite and nonnegative; simple rejects the
option. When omitted, the shared weights use the dense decay.

### AdamW bias correction (`--adam-bias-correction`)

`--adam-bias-correction` requires `--optimizer adamw`; without it AdamW runs
uncorrected. It uses

```text
m_hat = m / (1 - beta1^t)
v_hat = v / (1 - beta2^t)
w     = w * (1 - lr * wd) - lr * m_hat / (sqrt(v_hat) + epsilon)
```

and then applies the usual weight clamp. Native CUDA (including the fused FT
optimizer) and cuda-oxide apply the same correction, also with FP16 optimizer
states, whose rounding error remains. The kernel receives a corrected step size
with epsilon and decay rescaled to match, so the effective epsilon and the
decoupled decay rate are those of the formula.

The checkpoint restores the weights, the moments and the accumulated step `t`.
It also records whether the correction was on, and resume requires the same
setting. A checkpoint without this field counts as uncorrected.

### FT rows (`--ft-piece-lr-mult`, `--threat-lr-mult`)

In LayerStack training, `--ft-piece-lr-mult` scales the learning rate of the
real piece rows (in every effect bucket), and `--threat-lr-mult` scales that of
the real Threat rows, including Threat rows narrower than the FT. The Threat
option requires `--threat-profile`. Both default to 1.0 and multiply the
scheduled rate after `--ft-lr-mult`.

PSQT weights and the virtual piece rows of the FT factorizer use the FT group
rate. The other virtual rows, described below, have their own multipliers. Every
row uses the FT weight decay coefficient, and because decay is decoupled its
strength follows the learning rate of the row. Norm loss uses the scheduled rate.

Different rates within the FT weights require the fused optimizer of native
CUDA. PSQT and `--precision-steps` are then unavailable, and a Threat width
narrower than the FT must be a multiple of 8.

### Threat square factors (`--threat-square-factorize`)

With the FT factorizer and `--threat-profile`, each attacker/attacked piece pair
already shares one virtual threat-pair row. `--threat-square-factorize` adds
three more shared rows to every real Threat row: one per pair and from square,
one per pair and to square, and one per pair and relative offset between the
squares (the normalized squares of the Threat index). They start at zero, are
trained only, and are folded into the real Threat rows on export, so the network
file and the engines that read it are unchanged. For the `full` profile this adds
24,948 + 24,948 + 5,688 rows of `--threat-width` columns.

Learning rates of the virtual Threat rows:

- `--threat-pair-virtual-lr-mult` (default 1.0) multiplies the FT rate for the
  threat-pair rows.
- `--threat-square-virtual-lr-mult` (default 0.15) multiplies the FT rate times
  `--threat-lr-mult` for the square rows.

The hierarchical factorizer of the nnue-pytorch trainer that these rows follow has
no pair row and gives its from / to / relative rows the Threat rate times 0.15,
so it corresponds to `--threat-pair-virtual-lr-mult 0` (the zero-initialized pair
rows then stay at zero) with the default square multiplier. Its rule of lowering
a shared global row to max(0.25, 1 − 2 × multiplier) applies there to the piece
features, not to Threat rows.

The option requires the native CUDA backend, the layerstack subcommand and a
Threat width (`--threat-width`, or `--ft-out` without it) that is a multiple of
8. It cannot be combined with `--init-from`, `--no-ft-factorize`, effect buckets,
`--psqt`, or `--precision-steps`. The fold runs as a separate step after the
fused optimizer. The checkpoint has more FT rows, so resuming requires the same
setting; a mismatch is reported when the checkpoint is read. `ckpt_average`
folds the square rows into the real Threat rows when it averages these
checkpoints.

With `--norm-loss`, each FT output column is regularized using the L2 norm of
its trainable FP32 weights. This includes the real rows and the virtual piece,
Threat-pair, and square rows, each counted once. The packed Threat columns
contribute to the corresponding columns of the two FT halves. This extends the
same parameter-level regularization used by the FT factorizer to the square
rows. Folding first would count a shared weight in every real row that uses it.

### King-region piece factors (`--king-region-factorize`)

By default this option is off. It adds two shared rows per piece input: one for
kings in the enemy camp (ranks 1–3) and one for kings on the middle ranks (4–6).
As in HalfKA_hm-merged, ranks are counted after rotating the board 180 degrees
for the white king. Kings on ranks 7–9 use only the existing row shared by all
king positions. The new rows are trained at the FT learning rate times
`--king-region-virtual-lr-mult` (default 1.0) and are folded into the real piece
rows on export.

The option requires native CUDA LayerStack, `halfka-hm-merged`, a Threat
profile, an FT width divisible by four, and the FT factorizer. It works with
norm loss, the i8 clamps of the FT and Threat weights, FT weight QAT, and
`--threat-square-factorize`. Effect buckets, `--psqt`, and `--precision-steps`
are unsupported. When resuming a raw checkpoint, use the same option and the
same multiplier.

### King-relative piece rows (`--king-relative-factorize`)

`--king-relative-factorize` shares one row among the board pieces of the same
kind and owner that stand at the same file and rank offset from the king of the
perspective. The opponent's king counts as a board piece. Pieces in hand are
not covered. A row describes one piece and one king; it cannot express the
position of a third piece relative to both kings.

The learning rate multiplier is `--king-relative-virtual-lr-mult` (default 1.0).
The requirements and the rules for resuming are those of
`--king-region-factorize`, and the two options are mutually exclusive.

## Auxiliary regression around the king (`--king-aux-weight`)

`--king-aux-weight` (default 0) adds a training-only loss that predicts simple
facts about the king from the FT. A positive value reads the first three FT
columns of each perspective, after the bias and before the activation, as fixed
outputs for these targets:

1. the number of squares next to the king that the opponent attacks, divided by 8;
2. the number of squares next to the king it can escape to, divided by 8;
3. the declaration points of the board pieces in the enemy camp and the pieces
   in hand, divided by 54.

The first two are computed with the king removed from the board. The mean
squared error of the six outputs is multiplied by the weight, and its gradient
is added to the main one. The exported network gains no parameters.

The training log prints the mean squared error of each target before weighting,
and their mean, for every superbatch. `experiment.json` stores them in
`history[].king_aux`.

`--king-aux-stats` (default off) requires a positive weight. On the first batch
of each superbatch it also reports the L2 norm of the weighted auxiliary
gradient divided by that of the main gradient, separately for the weights and
the biases of the three columns. The auxiliary gradient is measured before it is
added to the main gradient or rounded to FP16. When the main norm is 0 the log
shows `n/a` and the JSON stores `null`. The measurement synchronizes with the
GPU.

The option requires training with `--data` on native CUDA LayerStack,
HalfKA_hm-merged without effect buckets, an FT that is not frozen, and an FT
width of at least 3. It can be combined with `--all-optim` and
`--ft-fp16-out`, and with `--king-features pins` in builds that enable the
`king-features` cargo feature (off by default). A positive weight cannot be
combined with `--ft-u8-activation` or `--ft-grad-keep-from-l1`. Use the same
weight when resuming.

## WDL lambda schedule

The WDL lambda controls what target the net is trained against. Every position
has two:

- the **teacher score** (the engine evaluation in centipawns, passed through the
  loss's sigmoid / win-rate transform), and
- the **game result** (WDL: `0.0` loss / `0.5` draw / `1.0` win).

The loss blends them with a single scalar `lambda`:

```
target = lambda * (game result) + (1 - lambda) * (teacher score)
```

So `lambda = 0` trains purely on the teacher evaluation, and `lambda = 1` trains
purely on the game outcome. The blend is identical for the plain sigmoid-MSE
loss and the win-rate-model loss (`--win-rate-model`); only the teacher-score
side of the formula differs between them. `lambda` is in `[0.0, 1.0]`.

The `... simple` invocations below abbreviate a full command; on the simple
trainer that always includes the required `--win-rate-model` flags (see
[the quickstart](training-quickstart.md#example-1-training-a-halfkp-nnue-simple-architecture)).

### Constant lambda (`--wdl`)

`--wdl <value>` holds `lambda` fixed for the whole run. The default is `0.0`
(train purely on the teacher score). Raise it to always mix in some weight on
the game result.

```bash
target/release/nnue-train --data <psv> --wdl 0.3 ... simple
```

### Linear taper (`--start-wdl` / `--end-wdl`)

`--start-wdl <a> --end-wdl <b>` interpolates `lambda` linearly across the run:
it is `a` at the first superbatch and `b` at the last (`--superbatches`),
moving by an equal step each superbatch in between. On `--resume`, the taper
continues from the resumed superbatch rather than restarting.

- Both flags must be given together; either one alone is an error.
- They are mutually exclusive with `--wdl` (passing both is rejected at parse
  time).

The common use is a curriculum that starts evaluation-heavy and ends
result-heavy — train early on the dense teacher score for a stable signal, then
shift weight onto the sparser game outcome:

```bash
target/release/nnue-train --data <psv> --start-wdl 0.0 --end-wdl 0.5 ... simple
```

This linear scheduling of the blend follows nnue-pytorch's
`start_lambda → end_lambda` taper
([model/lambda_utils.py](https://github.com/official-stockfish/nnue-pytorch/blob/e215624/model/lambda_utils.py)).

A single-superbatch run (`--superbatches 1`) has no interval to interpolate
over, so the taper collapses to `--start-wdl`.

### Cosine cycle (`--wdl-cycle-delta`)

`--wdl-cycle-delta <d>` uses `--wdl` as the base and applies a half-cosine
warmup to `base + d`, followed by a half-cosine cooldown to the base. The
warmup occupies `--wdl-cycle-warmup-pct` of the horizon (default `0.25`). The
delta may be negative, provided `--wdl` plus the delta remains in `[0, 1]`. Set
`--wdl-schedule-superbatch` to make the horizon explicit; otherwise it is
`--superbatches`. The schedule is a function of the superbatch index, so resume
continues the same curve as long as the horizon inputs are unchanged; unlike
the learning-rate horizon it is not stored in the checkpoint, so a run that may
be extended with a larger `--superbatches` on resume should pass
`--wdl-schedule-superbatch` explicitly to pin the curve. A single-superbatch
horizon leaves no room for the cycle, so lambda stays at the base. With
`--wdl-cycle-warmup-pct 1.0` there is no cooldown: lambda returns to the base
at the horizon instead of easing back.

### Training jitter

The training loss can perturb the scheduled WDL weight per position:

```text
lambda_i = clamp(base + batch_jitter + sample_jitter_i, 0, 1)
state = D * state + batch_STD * sqrt(1 - D^2) * N(0, 1)
```

- `--wdl-jitter-sample STD` adds independent Gaussian noise per position.
- `--wdl-jitter-batch STD` adds the shared batch state. Its stationary standard deviation is STD.
- `--wdl-jitter-batch-decay D` sets the correlation in `[0, 1)`. A decay of 0 gives independent batches, and a nonzero decay requires positive batch STD.
- `--wdl-jitter-cycle` requires `--wdl-cycle-delta` and multiplies both noise terms by the cycle's cosine coefficient.
- `--wdl-jitter-seed N` selects the deterministic noise sequence.

Both standard deviations must be finite and nonnegative. The numeric flags default to 0 and cycle scaling defaults to off. Setting the seed or enabling cycle scaling requires at least one positive standard deviation. Score-only rows and draws covered by `--wdl-ignore-draws` still get a WDL weight of 0.

The CPU reference, cuda-oxide, and native CUDA use the same integer hash and uniform conversion. The Gaussian samples can differ slightly due to rounding in the Box–Muller logarithm and cosine.

The training formula corresponds to Stockfish nnue-pytorch's lambda jitter, with tatara's lambda weighting WDL and Stockfish's weighting the score. Stockfish also applies jitter during evaluation. tatara uses the unperturbed schedule or `--validation-wdl` for validation and eval-only runs so validation losses can be compared across runs.

tatara computes the cycle coefficient per superbatch and sets it to zero at and beyond the schedule horizon, muting jitter. Stockfish's `lambda_cycle_jitter` uses a per-step coefficient that stays at 1 at and beyond the horizon when `lambda_cycle_warmup_pct = 1.0`.

Keep the checkpoint and its `.loader.json` together to resume correlated batch jitter. `--resume-input restart` restarts teacher input and still restores batch jitter state when it matches the checkpoint. If the batch jitter state is missing or was saved at a different optimizer step, training warns and restarts it from zero.

### Draws and validation

`--wdl-ignore-draws` makes positions whose WDL label is `0.5` use lambda zero,
so their target is derived from the teacher score. `--validation-wdl <value>`
fixes lambda for held-out validation and eval-only runs; without it, validation
uses the training schedule.

`--tree-sample-eval-only` trains PSV positions marked by padding bit 1 (byte 39)
on the score term only (WDL weight 0), regardless of the WDL schedule. It requires
`--data` in PSV format. Bit 0 retains its independent dual-label gate meaning.
Records with padding bits other than bit 0 and bit 1 are rejected. Marked positions
are rejected in external `--test-data` and `--test-tail-positions`.
With this flag, `--tree-sample-accept F` keeps marked positions from any teacher
with probability F (from 0 to 1, default 1). Marked positions bypass
`--keep-rate`, `--min-ply`, `--ply-keep-curve`, `--bucket-keep-rates`, and
`--mix-keep-rate`.

## Where the values are recorded

The effective schedules are written to `params` in the run's `experiment.json`.

| Field | Content |
|---|---|
| `lr_schedule` | The resolved LR schedule as a string, including the effective horizon. A resumed run shows the restored horizon |
| `wdl` | The constant lambda; always present |
| `start_wdl` / `end_wdl` | Recorded only for a linear taper. Lambda then comes from these two values and `wdl` is ignored |
| `wdl_cycle_delta` / `wdl_cycle_warmup_pct` | Recorded for the cosine cycle |
| `wdl_schedule_superbatch` | Recorded only when set explicitly |
| `validation_wdl` | Recorded only when specified |
| `wdl_ignore_draws` / `tree_sample_eval_only` | Recorded only when true |
| `wdl_jitter` | The jitter settings, recorded when at least one standard deviation is positive |

Unless `--validation-wdl` is set, `test_loss` uses the unperturbed WDL schedule at
each superbatch (see [Held-out validation](held-out-validation.md)).
