**English** | [日本語](held-out-validation.ja.md)

# Held-out validation

To watch for overfitting and divergence (NaN) without waiting for SPRT
self-play, add held-out validation: positions that are never used for a
gradient update. Each superbatch ends with a forward-only pass over them; the
training log prints `test_loss` / `test_acc` (compact field name for
console), and `experiment.json` records the same numbers as `test_loss` /
`test_accuracy`. This is opt-in; for the overall training flow see
[docs/training-quickstart.md](training-quickstart.md).

## Three related flags

| Flag | Role | Type |
|---|---|---|
| `--test-tail-positions <N>` | Held-out **source**: the last N positions of `--data` itself | source A |
| `--test-data <PATH>` | Held-out **source**: a separate PSV or HCPE file | source B |
| `--test-positions <K>` | Maximum positions **evaluated** per superbatch from the chosen source (all when omitted) | evaluation size, shared |

`--test-tail-positions` and `--test-data` are alternative held-out sources and
are mutually exclusive — pick one (or neither, to disable held-out
validation). Without `--test-positions`, each validation pass evaluates every
usable position in the chosen source (the whole `--test-data` file, or the whole
reserved tail for `--test-tail-positions`). With `--test-positions`, it uses the
first usable positions in the source up to that limit. Either way the count is
rounded down to a multiple of 16 independently of the training batch size, and
validation requires at least 16 usable positions.

The held-out set is read once at startup and the same set is evaluated each
superbatch. Host memory holds the teacher records themselves, about 40 bytes per
position (about 40 MB per million positions); features are extracted one batch at
a time during evaluation. While evaluating, up to two decoded batches are held as well
(about 50 MB at batch size 65536, or about 250 MB with Threat features). Decoding
uses up to `--threads` threads. Validation time also grows with the number of
positions, so pass `--test-positions` to cap a large validation file.

Validation runs after every superbatch by default. `--validation-rate N` runs it
only every N superbatches and at the last one, which shortens the run without
changing the training. The other superbatches have no `test_loss` /
`test_accuracy` in `experiment.json`, and `best_test_loss` considers only the
validated ones. A value above 1 is recorded as `params.validation_rate`.

## Which source to pick

- **`--test-tail-positions <N>` (recommended)**: reserve the last N positions
  of `--data` itself. Training reads `[0, file_end - N * R)` and validation
  reads `[file_end - N * R, file_end)`, where R is the record size (40 for
  PSV, 38 for HCPE); the two ranges are disjoint by
  construction so contamination cannot occur. One file does both jobs, which
  removes the need to prepare a separate held-out PSV and to keep two files in
  sync. The only cost is that training loses N positions from its pool — for
  `N << total positions` (e.g. 1e6 reserved out of 1e9 trained) this is well
  under 0.1% and not noticeable.
- **`--test-data <path>`**: a separate PSV or HCPE file used only for validation. The
  `.hcpe` extension selects the 38-byte Apery / dlshogi format; other extensions
  use the existing 40-byte PSV reader. Use
  it when you have a held-out set that is meaningfully independent of `--data`
  (different generator, different time period, etc.) and you want that
  independence preserved. For ergonomic reasons alone there is no benefit to
  splitting `--data` into two files.

## Example

Reserve the last 1M positions as held-out and evaluate all of them each superbatch.
For the shared data layout, set `SHOGI_DATA` as shown in the
[training quickstart](training-quickstart.md#choosing-a-checkpoint-directory).

```bash
run_name=my-held-out-run
run_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/$run_name"

target/release/nnue-train \
  --data <path/to/shuffled-psv.bin> \
  --test-tail-positions 1000000 \
  --output "${run_dir:?}" --net-id "$run_name" \
  --superbatches <N> --threads <N> \
  layerstack --layerstack-head split-skip --progress-coeff <path/to/progress.bin>
```

## Reading the metrics

`test_loss` uses the same loss kernel (sigmoid-MSE or WRM) as `train_loss`. By
default it follows the unperturbed WDL schedule at each superbatch. Use
`--validation-wdl` to fix validation at one lambda. WDL jitter applies only during training.
Training can use a constant `--wdl`, a linear `--start-wdl` / `--end-wdl` taper, or a cosine cycle
from `--wdl` and `--wdl-cycle-delta`; see
[Training schedules](training-schedule.md). A widening `test_loss − train_loss`
gap signals overfitting; an early `test_loss` divergence often catches NaN
issues before `train_loss` looks abnormal.

`test_acc` / `test_accuracy` is the sign-agreement between net output and the
game result (draws excluded from the denominator). It is scale-invariant, so
it can be compared across runs and configurations that have different loss
scales.

## One-shot evaluation and threat ablation (diagnostics)

These flags reuse the held-out machinery above to diagnose a *trained* net
without retraining. They operate on the `layerstack` subcommand only.

| Flag | What it does |
|---|---|
| `--eval-only` | Load weights (`--init-from` or `--resume`), run a single held-out pass, print `test_loss` / `test_accuracy`, and exit — no training loop. |
| `--threat-ablate <spec>` | Before the eval pass, zero a pair-class subset of the loaded threat feature rows, so the resulting `test_loss` increase measures that subset's contribution. Threat-enabled net + `--init-from` only. |
| `--threat-norm-dump` | Print a pair-class L2-norm breakdown of the loaded threat feature weights and exit. No eval, no GPU — just `--init-from`. |

`--eval-only` still needs a held-out source (`--test-tail-positions` or
`--test-data`); a `--test-positions` limit, when given, must be at least 16. It does **not** require `--data`
when the source is `--test-data`; `--test-tail-positions` does, because the
tail comes from `--data`. The `--init-from` net's feature set (including
`--threat-profile`) must match the net being loaded.

`--threat-ablate <spec>` accepts: `all`, `slider-attacker`, `step-attacker`,
`bigslider-attacker`, `defense` (attacker and target on the same side),
`attack` (opposite sides), `same-class` (attacker class == target class), or
`random:<seed>:<dims>` (a reproducible null baseline that zeroes that many
threat columns at random, to calibrate against the structural specs). Without
`--eval-only` it zeroes the rows and then *trains*, so pair it with
`--eval-only` for contribution measurement.

```bash
# Contribution of the slider-attacker threat block: held-out loss with vs. without it.
target/release/nnue-train --init-from <threat.bin> --eval-only \
  --data <psv> --test-tail-positions 1000000 --test-positions 100000 \
  layerstack --threat-profile <profile> --progress-coeff <progress.bin>

target/release/nnue-train --init-from <threat.bin> --eval-only --threat-ablate slider-attacker \
  --data <psv> --test-tail-positions 1000000 --test-positions 100000 \
  layerstack --threat-profile <profile> --progress-coeff <progress.bin>

# Where the model put its threat capacity (host-only, no GPU, no held-out data):
target/release/nnue-train --init-from <threat.bin> --threat-norm-dump \
  layerstack --threat-profile <profile>
```
