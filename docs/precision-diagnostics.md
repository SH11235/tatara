**English** | [日本語](precision-diagnostics.ja.md)

# FT precision diagnostics

`--precision-steps` measures how much the FT weights and their optimizer moments
lose to rounding when they are stored in FP16. It takes a fixed random sample of
FT weights and prints statistics for the optimizer steps you choose. Append it to
a native CUDA LayerStack training command:

```text
--precision-steps 1,2441600,7324800 --precision-samples 1024 --precision-seed 20260913
```

| Flag | Default | Meaning |
|---|---:|---|
| `--precision-steps` | none (off) | Optimizer steps to measure, separated by commas. Must be positive |
| `--precision-samples` | 1024 | Number of FT weights to sample, 1 to 65536 |
| `--precision-seed` | 20260913 | Seed of the sample |

Steps are absolute, one-based optimizer step counts and include the count restored
from a raw checkpoint. Each listed step that is actually executed prints one JSON
line starting with `[precision]`; nothing is printed at startup or when a
checkpoint is loaded. In a new run, the last step of superbatch S is S times
`--batches-per-superbatch`. After a resume, count from the saved optimizer step.
The options are global and can precede or follow the `layerstack` subcommand.

## Requirements

The diagnostic requires training with `--data` on native CUDA LayerStack. FT
moments may be FP32 or scaled FP16, with or without the FP16 forward copy of the
FT and the FT factorizer. These cannot be combined with it:

- simple, and cuda-oxide or `oxide-parity` builds;
- `--eval-only`, `--rescore-input`, `--threat-ablate`, `--threat-norm-dump`;
- `--freeze-ft`;
- a `--threat-width` narrower than the FT;
- `--threat-square-factorize`, `--king-region-factorize`,
  `--king-relative-factorize`;
- `--ft-update-interval` above 1, `--ft-i8-clamp`, `--ft-grad-gather-i8`,
  `--ft-dense-rows`, `--ft-lazy-moments`;
- different learning rates for rows of the FT, such as `--threat-lr-mult`.

It observes FT weights only, not the FT bias, the dense layers, TF32 arithmetic,
QAT, export quantization, or the storage of the FT output gradient. For the FP16
cap of that gradient, use `--monitor-fp16-clamps`.

## Sampling and cost

The sample is drawn uniformly without replacement from all elements of the FT
weights used in training: every column of every real and virtual row. It has
min(requested size, number of FT elements) elements and stays the same for the
whole run. The generator (SplitMix64 with rejection sampling) does not touch the
random state of training.

The report splits this sample into `base` (real rows) and `virtual` (rows of the
factorizer); `virtual` may be small or empty. The sample is not weighted by how
often a feature is active. With a different FT width, the same seed does not select
corresponding neurons or features.

Each JSON record has `scope=single_optimizer_step`: all counters, maxima and sums
belong to that step alone. They are never accumulated or interpolated over the
steps in between. `population_elements`, `base_elements`, `ft_out`,
`sample_count`, the seed, precision scales, factorization and Lookahead phase
describe the conditions of the measurement.

When the option is off, no diagnostic buffers are allocated and no diagnostic
kernels or readbacks run. With it on:

- Steps that are not listed use the ordinary optimizer.
- A listed step uses a variant of the same update that also captures the values at
  the moment they are stored, and takes two small snapshots of the sampled
  elements. The update then performs a binary search in the sample for every FT
  element, so the cost does not depend only on the sample size. There is no
  additional scan of the whole FT.
- Device memory is 56 bytes per sample plus one FP16 value. On listed steps the host
  reads 52 bytes per sample and waits for the GPU. The CUDA context is also
  synchronized once while the diagnostic buffers are set up.

List only a few steps, not every step. Measure the slowdown with your own width,
batch size and GPU if it matters.

## Moment counters and denominators

`m` and `v` each describe one store per sampled FT element. `old` is the value
stored before the step, `candidate` is the scaled FP32 value before the FP16 cap,
and `stored` is the value actually stored. With FP32 state the scale is 1 and there
is no cap. Error sums are in **unscaled moment units**; the classification as
subnormal uses the scaled FP16 value.

| Field | Meaning / denominator of the rate |
|---|---|
| `samples` | All sampled element stores in this row group |
| `nonfinite` | Any of old/candidate/stored is nonfinite; denominator `samples` |
| `finite` | All three are finite; denominator for general finite-store rates |
| `input_zero`, `input_nonzero` | Candidate is zero/nonzero; denominator `finite` |
| `zeroed` | Nonzero candidate becomes stored zero without cap; denominator `input_nonzero` |
| `capped` | m exceeds ±65504, or v exceeds +65504, before FP16 storage; denominator `finite` |
| `changed_candidate` | Candidate differs numerically from old; denominator `finite` |
| `round_to_same` | Changed candidate stores the old nonzero value, without cap; denominator `changed_candidate` |
| `stored_zero` | Stored value is zero; denominator `finite` |
| `stored_subnormal` | Stored FP16 value is nonzero with magnitude below 2^-14; denominator `finite` |
| `uncapped_nonzero` | Finite, uncapped, nonzero candidates; denominator of the relative error |
| `uncapped_abs_error_sum`, `uncapped_abs_error_max` | Absolute error excluding caps; mean denominator `finite - capped` |
| `uncapped_relative_error_sum` | Sum of abs(stored-candidate)/abs(candidate), excluding zeros and caps; mean denominator `uncapped_nonzero` |
| `total_abs_error_sum` | Absolute storage error including caps; mean denominator `finite` |

Do not divide by a zero denominator. Nonfinite cases are counted separately and
excluded from all error sums. The sign of zero is ignored. A cap is detected from
the value before capping, not from a stored value at the limit. `round_to_same`
excludes zeroing and caps, but its denominator includes all changed candidates.
The categories overlap unless the table says otherwise.

`input_zero` and `stored_zero` do not count underflow, and neither means that a
feature has never appeared. `zeroed` counts values lost in this one conversion to
storage; it cannot show what was already lost while computing the gradient or in
FP32 arithmetic.

`optimizer_gradient_nonzero` and `optimizer_gradient_nonfinite` describe the
gradient the optimizer used; their denominator is `sampled_elements`. Norm loss
changes the master directly and is not part of this gradient. A zero gradient does
not prove that the feature was absent, because values can also cancel or be
clipped. How often a feature appeared in the past is not counted.

## Master and forward copy

Each delta object has `samples`, `finite`, `changed`, `abs_delta_sum` and
`abs_delta_max`. `finite` counts elements that are finite both before and after.
Divide `changed` and the sum by `finite` for the fraction that changed and the mean
absolute update; `samples - finite` is the number with a nonfinite value. Equality
is numeric and ignores the sign of zero.

- `master_optimizer`: the FP32 master immediately before and after its optimizer
  update, including weight decay and clamping, before Lookahead.
- `master_norm_loss`: the FP32 master before the norm-loss correction and before
  the optimizer update (zero when norm loss is disabled).
- `master_end_of_step`: the master before the norm-loss correction and after the
  optimizer and Lookahead.
- `forward_fp16`: the FP16 forward copy of a real row before the optimizer and after
  Lookahead and the factorizer fold. With the factorizer this is the sum of the real
  and virtual rows, not a conversion of the real row alone. Virtual rows have no
  forward copy, so their sample count is zero. Without an FP16 forward copy, both
  groups have a count of zero.

A changed master with an unchanged forward copy does not mean that the update of
the FP32 master was lost. The averages of a row group cannot tell whether a change
in the forward copy came from a real or a virtual row, and none of these numbers
shows an effect on playing strength.
