**English** | [日本語](dense-qat.ja.md)

# Dense QAT

`layerstack --qat dense` trains the dense layers of a LayerStack network through
the integer arithmetic used at inference (quantization-aware training, QAT). It
works from the start of a new run and when continuing an existing raw checkpoint.
`--qat off` trains without it. The option does not change the architecture, the
integer export format, the optimizer history or the FT precision settings.

It requires the native CUDA backend (Linux or Windows). Cuda-oxide,
`oxide-parity`, `--psqt` and `--stack-shared-delta` are rejected when QAT is
enabled. Ordinary L1 shared weights are supported, and so are both LayerStack
heads.

## Which mode applies

A new run defaults to `off`. Raw checkpoints record the effective mode from
format version 10 on; older ones count as `off`. On resume, omitting `--qat`
inherits the saved mode, and an explicit `dense` or `off` overrides it.
`params.qat` in `experiment.json` records the effective mode, and the recorded
command shows the explicit choice. A trainer that does not know the format
version of a checkpoint rejects the file.

## Comparing with and without QAT

To see the effect of QAT, continue one checkpoint twice. For a source at
superbatch 1200, choose a nearby endpoint such as 1202 for **both** branches.
Use the same architecture, feature, teacher, optimizer, precision and
learning-rate arguments as the source, and append these choices to that command,
keeping global options before `layerstack`:

```text
--resume /path/to/source.ckpt --output /path/to/control --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat off
--resume /path/to/source.ckpt --output /path/to/qat     --superbatches 1202 ... layerstack --ft-out 1536 --l1 16 --l2 32 --qat dense
```

- `--superbatches` is the absolute endpoint, not the number of added superbatches.
- Give both branches the same explicit learning-rate settings and, for schedules
  with a horizon, the same `--lr-final-superbatch`.
- Do not change precision flags along with QAT.
- When the source checkpoint has its `.loader.json` next to it, both branches
  restore the teacher read position and continue with the same sequence of
  positions, whatever the number of decode workers. Without it, both print a
  warning and read the teacher from the beginning.

The source checkpoint is not modified.

## Warmup

`--qat dense --qat-warmup-steps N` starts a new LayerStack run without QAT. The
first N optimizer updates use the same forward and backward path as `--qat off`,
and the next update switches to dense QAT. The switch is abrupt, like
nnue-pytorch's `fake_quant_warmup_steps`, and independent of the learning-rate
schedule. Zero enables QAT immediately. The option requires dense QAT and is
unavailable for Simple.

Warmup affects dense weight and bias quantization, the quantized activations and
output, and the corresponding backward pass. FT precision settings and the
optimizer's weight clamps are the same as after warmup; the clamps also apply with
`--qat off`.

Held-out loss and accuracy use the QAT state at the current number of completed
updates. Validation after update N therefore uses dense QAT. Integer `.bin` export
always quantizes the master weights, also during warmup, so its predictions can
differ from the floating-point validation.

When a warmup is requested or inherited, it is printed at startup and recorded as
`params.qat_warmup_steps`, which is part of the recipe fingerprint. Otherwise the
field and the log line are omitted.

### Warmup on resume

Raw checkpoints hold the master weights, the number of optimizer updates and the
warmup setting. When training resumes:

- an omitted warmup option inherits the saved value, and a different value is
  rejected;
- a checkpoint with a warmup setting cannot resume with `--qat off`;
- a checkpoint without the setting has no warmup and cannot be given one.

Eval-only and rescoring do not compare the option with the saved value. Eval-only
and `--rescore-qat-forward` use the saved update count and warmup together with
the effective QAT mode. With `--qat off` they leave the warmup out of the startup
log, the params and the recipe fingerprint.

Warmup, the FT scale and the king-row multiplier raise the format version of the
raw checkpoint. Tools that read the checkpoint must support that version:

| Run | Raw format version |
|---|---|
| A king-row learning-rate multiplier other than 1.0 | 20 |
| Otherwise, FT scale 255, with or without warmup | 19 |
| Otherwise, FT scale 127 with warmup | 18 |

## Checking against an engine by rescoring

Rescoring uses strict FP32 by default and then requires an effective `--qat off`.
To compare the score of each record with an engine's integer evaluation, combine
`--rescore-input` with `--rescore-qat-forward` and `--resume` from a raw
checkpoint. `--ft-fp16`, `--ft-fp16-out`, `--tf32`, `--fp16-opt-state` and
`--all-optim` are rejected. The scores match the validation of the training run
only when that run used an FP32 FT forward.

The raw checkpoint records the dense QAT mode but not the FT weight QAT schedule.
Pass the same `--ft-weight-qat` as the training run and, when it was used, the
same `--ft-weight-qat-start-sb`.

The scores are written to `<input name>.scores.i16.qat-forward`. The startup log,
the marker and `.meta.json` report the effective state of dense and FT weight QAT.
See the [training quickstart](training-quickstart.md#rescoring-a-teacher-pool-score-sidecar)
for the rescore options.

## What is quantized

Dense QAT covers the output of the FT and the dense layers. The FT itself
accumulates in floating point; quantizing its weights is a separate option.

### FT output

- At the default FT scale of 127, the pairwise output is floored onto the 1/127
  grid.
- With `--ft-qa 255`, each factor is rounded at scale 255 and clamped to
  [0, 255], the two integers are multiplied and the product is shifted right by
  nine bits. The result divided by 127 is the dense input. The exported network
  records `qa=255`.

### FT weights (`--ft-weight-qat`)

`--ft-weight-qat` rounds the merged FT weights and bias at the selected FT scale,
ties to even. Piece weights and bias are clipped to i16 `[-32768, 32767]` and
Threat weights to i8 `[-127, 127]`, and the result is divided by the FT scale. FP16
mirrors store these values in FP16.

At scale 255, the fan-in initialization of `halfka-hm-merged` keeps nonzero FT
weights, so FT weight QAT can start at the first superbatch. At scale 127 all
weights can round to zero. A new LayerStack run that rounds from the first
superbatch therefore starts the FT bias at 0.1 unless `--init-ft-bias` is set.
`--ft-weight-qat-start-sb N` delays the rounding until superbatch `N`, which must
not be after the last superbatch.

### Dense layers

- L1 bucket and shared parameters are summed in f32 and quantized once, as in
  export. Dense weights use scale 64, computed in f64, rounded half away from zero
  and clipped to i8 [-128, 127]. Biases use scale 8128 and are clipped to i32.
- The forward pass uses integer products and sums. The square activation is
  `clamp((i64(z)*z)>>19,0,127)`, also for negative inputs, and the ordinary one is
  `clamp(z>>6,0,127)`. Outputs are converted back to floating point for the loss.
- The skip from L1 to the output is added in integer units without clipping.
- The engine's final division by FV_SCALE, which truncates toward zero, is
  **outside** the training forward. When comparing two exported networks, give the
  engine the same FV_SCALE for both.

### Gradients

Rounding uses the straight-through estimator (STE). Clipping and the square
derivative of the activations follow the continuous training expressions. Dense
weight quantization, including its clipping, is treated as the identity. Input
gradients use the quantized weights. Shared and bucket parameters both receive the
gradient of the summed L1 weights.

The FP32 master weights are restored before optimizer updates and when the forward
or backward pass fails. Raw checkpoints and integer export always read the masters.

QAT uses additional buffers and integer kernels, so do not assume the training
speed of a run without it. Its effect on playing strength has to be measured
separately.
