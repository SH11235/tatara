**English** | [日本語](progress-bin.ja.md)

# Game-progress buckets: preparing `progress.bin`

The `layerstack` architecture routes each position to one of N buckets. In the
default bucket mode (`progresskpabs`) and in `progresskpabsq16`, the bucket is
chosen by game progress: `progress.bin` holds the KP-abs coefficients that
estimate how far a position has advanced within its game. This page covers how to
train `progress.bin` and how to check the bucket split it produces.

You do not need `progress.bin` for the `simple` architecture, which has no
buckets, or for the `kingrank9` and `spec` bucket modes, which use other rules.
For the overall training flow see
[Training quickstart](training-quickstart.md).

The idea of learning game progress and assigning it to output buckets is based
on [a post by nodchip](https://nodchip.hatenablog.com/entry/2026/02/04/000000).

## Generating progress.bin

Train the progress coefficients with `progress-kpabs-train`. It runs on the GPU
and needs the same setup as the trainer ([Setup guide](setup.md)).

> **Do not shuffle the data.** Pass `--data` a PSV of **consecutive games**:
> positions in game order, one game after another. `progress-kpabs-train` reads
> one game at a time, starting a new game where `game_ply` stops increasing, and
> labels each position with its relative position within that game. In a shuffled
> PSV the game boundaries are lost, the labels are meaningless, and the
> coefficients come out wrong. NNUE training (`nnue-train`) is the opposite and
> generally benefits from a *shuffled* PSV, so do not use the same file for both.

The input must be an uncompressed PSV; a `.psv.zst` file is not supported.
Separate several files with commas.

This example uses the shared data layout from the
[training quickstart](training-quickstart.md#choosing-a-checkpoint-directory).

```bash
cargo build --release -p progress-kpabs-train

progress_dir="${SHOGI_DATA:?Set SHOGI_DATA to your data root}/runs/tatara/my-progress-run"
mkdir -p -- "$progress_dir"

target/release/progress-kpabs-train \
  --data <path/to/consecutive-psv.bin> \
  --output "${progress_dir:?}/progress.bin" \
  --games-per-step 1024 --epochs 5
```

`--epochs` is the total number of epochs (default 1). Each epoch writes a
`progress.e<N>.bin` checkpoint next to `--output`, and the last epoch is also
written to `--output` itself.

### Choosing an epoch

Which epoch's output to use takes some trial and error. `progress.bin` only
decides the bucket assignment and is independent of how NNUE training converges,
so the number of epochs you need depends on the data.

To help decide, add `--val-fraction <f>` (0 to 0.5, e.g. `0.05`). It holds out
roughly that fraction of the games and reports their loss (`val_loss`) at the end
of each epoch. Because the data must stay in game order, it holds out every Nth
game in input order instead of shuffling. This adds one extra pass over the data
per epoch.

Treat `val_loss` as a sanity check and a hint for choosing an epoch, not as a
precise quality score:

- The progress model only sums per-feature weights and passes the sum through a
  sigmoid, so it overfits little. A small gap between `train_loss` and `val_loss`
  is normal; watch for a gap that clearly widens.
- What you want is a good bucket split, which the mean squared error only
  approximates. Prefer an epoch where `val_loss` has levelled off over chasing its
  exact minimum.
- Judge the final `progress.bin` by the strength of the LayerStack NNUE trained
  with it.

## Checking the bucket distribution

`progress-bucket-survey` measures the share of PSV positions assigned to each
bucket. It runs on the CPU and also needs an uncompressed PSV.

```bash
cargo build --release -p progress-bucket-survey
target/release/progress-bucket-survey \
  --data teacher.psv --progress "${progress_dir:?}/progress.bin" --num-buckets 8 \
  --compare-bucket-spec 'ownking:4/7+oppking:4/7' --samples 200000
```

Choose the bucket definition in one of two ways:

- `--progress <progress.bin>`, with `--num-buckets` if the count is not 8
- `--bucket-spec <spec>`

To cross-tabulate it with a second definition, add `--compare-bucket-spec`, or
`--compare-progress` with `--compare-num-buckets` if the count is not 8. Each cell
is a percentage of all sampled positions.

| Option | Default | Meaning |
|---|---|---|
| `--data` | required | PSV file. Repeat it, or separate files with commas |
| `--samples` | 50000 | Total positions to sample, split between the files by size |
| `--chunks` | 32 | Evenly spaced windows to read per file. `1` reads one block starting at `--offset` |
| `--stride` | 1 | Read every Nth position within a window |
| `--offset` | 0 | Positions to skip at the start of each file |
| `--per-pack` | off | Also print a table for each file |
| `--tsv` | off | Write counts and fractions as tab-separated rows |

A file whose share is a single position is read at the middle of its eligible
range. In the TSV output, `all` marks row, column and grand totals, and the
`scope` column is `pack` for per-file rows and `aggregate` for combined rows.

Once you have a `progress.bin` you are happy with, pass it to `nnue-train` with
`--progress-coeff` when training a `layerstack` net (see
[Training quickstart](training-quickstart.md)).
