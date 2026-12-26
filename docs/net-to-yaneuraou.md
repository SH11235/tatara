**English** | [日本語](net-to-yaneuraou.ja.md)

# Converting LayerStack networks between tatara and YaneuraOu

Two tools convert LayerStack networks between tatara and YaneuraOu SFNN:

- `net_to_yo`: tatara → YaneuraOu
- `net_from_yo`: YaneuraOu → tatara

Both read the feature set and the FT and hidden-layer dimensions from the
architecture string of the input, so you do not pass them. You do have to state how
the network selects its bucket; see [Bucket routing](#bucket-routing). This page
covers what the two tools have in common. For the reasons `net_from_yo` rejects an
input, see [Converting YaneuraOu SFNN networks to tatara](net-from-yaneuraou.md).

## `net_to_yo`: tatara → YaneuraOu

This converts a tatara LayerStack `.bin` to a YaneuraOu SFNN evaluation file. The
output path must differ from the input path.

```bash
cargo run --release -p net-to-yo -- \
  --input /path/to/tatara.bin \
  --output /path/to/eval/nn.bin \
  --assume-kingrank9   # use --assume-progresskpabs for a net trained with progresskpabs
```

## Writing YaneuraOu files directly from `nnue-train`

When you train a LayerStack network with KingRank9, `nnue-train` can write its
inference checkpoints in the YaneuraOu SFNN format from the start. The files are
byte-identical to exporting the same weights as a tatara `.bin` and converting
them with `net_to_yo`.

```bash
cargo run --release -p nnue-trainer -- \
  --data /path/to/training.psv \
  --output /path/to/checkpoints \
  --output-format yaneuraou \
  layerstack --layerstack-head split-skip \
  --bucket-mode kingrank9
```

`--output-format` defaults to `tatara`. `yaneuraou` accepts only plain LayerStack
networks with the SplitSkip head, KingRank9 and FT scale 127. Other bucket modes,
simple, DenseConcat, PSQT, Threat, EffectBucket and `--ft-qa 255` are errors. The
training configuration already states the bucket mode, so `--assume-kingrank9` is
not needed here.

For a network trained with `progresskpabs`, write a tatara `.bin` and convert it
with `net_to_yo --assume-progresskpabs`.

## `net_from_yo`: YaneuraOu → tatara

This is the inverse of `net_to_yo`: it converts a YaneuraOu SFNN evaluation file
to a quantized tatara LayerStack `.bin`. Use it to load an SFNN network that
another trainer wrote in the YaneuraOu format into tatara or rshogi, for
evaluation or games.

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/eval/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # use --assume-progresskpabs for a progress KP-abs net
```

The feature set and dimensions come from the architecture string
(`ModelType=SFNNWithoutPsqt;Features=<name>…`). Both the default name
`SFNN-1536-V2` and generated names are accepted. An input is rejected when it is
not `SFNNWithoutPsqt` (it has PSQT), when `Features` is unknown, or when the
`LayerStack` count disagrees with the suffix of the network name. FT blocks that
start with an extra `_` (`_COMPRESSED_LEB128`) are accepted. The columns that pad
dense weights to a multiple of 32 are removed.

Both tools use the same quantization and layout rules. For a `.bin` in the current
format with `fv_scale=28`, `net_to_yo` followed by `net_from_yo` therefore returns
the same bytes. Two kinds of input do not:

- a `.bin` with no `fv_scale` or a value other than 28, because the YaneuraOu SFNN
  format has no place for the value and `net_from_yo` writes `fv_scale=28`;
- a `.bin` with the older version header, because the current header is written.

## Bucket routing

A tatara `.bin` does not record how it selects a bucket, and the name of a YaneuraOu
SFNN file does not settle it either. Pass exactly one of these flags, matching the
`--bucket-mode` used in training:

| `--bucket-mode` in training | Flag | YaneuraOu network name | Number of LayerStacks |
|---|---|---|---|
| `kingrank9` | `--assume-kingrank9` | `SFNN-1536` / `SFNN_<key>_<ft>_<h1>_<h2>_K3K3` | 9 |
| `progresskpabs` | `--assume-progresskpabs` | `SFNN_<key>_<ft>_<h1>_<h2>_PROGRESS<N>` (no suffix for N = 1) | N (1–9) |

### Using a progress KP-abs network in YaneuraOu

Put the progress coefficients used in training (`progress.bin`, see
[Preparing progress coefficients](progress-bin.md)) in the same directory as
`nn.bin`, and build `YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>_progress<N>`.

YaneuraOu's architecture generator accepts 2, 3, 4, 8, 16 or 32 progress buckets.
tatara can train 1 to 64 buckets and `net_to_yo` converts 1 to 9, so the bucket
counts that work with a generated progress build are 2, 3, 4 and 8. A network with
N = 1 uses `YANEURAOU_ENGINE_SFNN_<key>_<ft>_<h1>_<h2>` without a suffix (a single
LayerStack) and needs no `progress.bin`.

YaneuraOu builds differ in how they compute progress: in f32, or in integers with
the coefficients and thresholds multiplied by 65536. A build that uses integers can
select a different bucket than tatara's f32 calculation for positions very close
to a bucket boundary.

### Nine-stack files that use progress

A `_progress<N>` build reads exactly N stacks and fails to load a file with more.
Some derivatives of YaneuraOu, however, read a nine-stack file named `_K3K3` and
select among its first N stacks by progress. `net_from_yo --assume-progresskpabs`
accepts these files and writes a `.bin` with 9 buckets.

Neither file records the original number of progress buckets N. The evaluation and
training tools of tatara divide progress evenly by the stored bucket count (9). For
a network with N < 9 they select different buckets than the original build and
cannot reproduce its evaluation. In rshogi, `LS_PROGRESS_BUCKETS=<N>` sets a bucket
count below the stored one, and `LS_BUCKET_MODE=progresskpabsq16` selects the
integer progress calculation.

## Feature sets and dimensions

tatara's five feature sets use the same Apery-BonaPiece index rules as the
YaneuraOu SFNN features, so weights are copied without reordering.

| tatara feature set | YaneuraOu feature | Key in `nnue_arch_gen.py` |
|---|---|---|
| `HalfKp` | `HalfKP(Friend)` | `halfkp` |
| `HalfKaSplit` | `HalfKA1(Friend)` | `halfka1` |
| `HalfKaMerged` | `HalfKA2(Friend)` | `halfka2` |
| `HalfKaHmSplit` | `HalfKA_hm1(Friend)` | `halfkahm1` |
| `HalfKaHmMerged` | `HalfKA_hm2(Friend)` | `halfkahm2` |

The FT output (`ft_out`) must be a multiple of 32 and at most 8192. The L1 output
(`l1_out`) can be at most 2049, and the L2 output (`l2_out`) at most 4096. Build
YaneuraOu for the same architecture: `YANEURAOU_ENGINE_SFNN_<key>_<ft_out>_<l1_out-1>_<l2_out>_k3k3`,
or the suffix `_progress<N>` for progress KP-abs. Only `HalfKaHmMerged` 1536-16-32
with KingRank9 is written with YaneuraOu's default name `SFNN-1536`; every other
network gets the generator's name in upper case.

YaneuraOu must be built with `DISTINGUISH_GOLDS` disabled (the default). Enabling it
puts promoted pieces on separate planes, which changes the feature dimensions, so
the indices no longer match.

## Networks that cannot be converted to YaneuraOu

`net_to_yo` reports an error for a `.bin` that YaneuraOu SFNN cannot represent:

- networks with PSQT, Threat or EffectBucket;
- the DenseConcat head;
- FT scale 255 (`qa=255`);
- networks trained with `--bucket-mode spec` (`ls_bucket=...`);
- a bucket count that does not fit the routing: 9 for `--assume-kingrank9`, 1 to 9
  for `--assume-progresskpabs`.

## File format

The YaneuraOu SFNNwoPSQT loader expects four hashes (version, top level, feature
transformer, network). They are constants that do not depend on the feature set or
the dimensions, and `net_to_yo` writes these values. YaneuraOu only warns about a
mismatch in the hashes other than the version; the tool still writes the values that
match existing YaneuraOu files byte for byte.

FT biases and weights are each one signed LEB128 block. Dense layers store biases as
little-endian i32, followed by i8 weights in row-major order with each row padded
with zeros to a multiple of 32. YaneuraOu rearranges dense and FT weights for SIMD
when it loads them, so the file holds them in the order before that.

## FV_SCALE

Both formats use a scale of 127 (QA) for the FT, 64 (QB) for dense weights and
8128 (QA×QB) for dense biases, so conversion does not change any scale. The
architecture string of YaneuraOu SFNN has no place for `fv_scale`, and `net_to_yo`
does not carry the value over.

When tatara exports a LayerStack network:

- with `--fv-scale N`, it writes `fv_scale=N`;
- without it, sigmoid-MSE training writes `round(QA×QB / --scale)`, which is 28 for
  the default `--scale 290`;
- without it, WRM training writes no `fv_scale`, because the loss alone does not
  determine the factor.

`nnue-train --output-format yaneuraou` does not store `fv_scale` either, so
`--fv-scale` does not change the output. Set YaneuraOu's `FV_SCALE` option to the
value you want.

Once you know the value, `net-fv-scale` writes it into the architecture string of
a tatara `.bin`:

```bash
cargo run --release -p net-fv-scale -- \
  --input /path/to/input.bin \
  --output /path/to/output.bin \
  --fv-scale N
```

N is 1 to 128. The output must be a different file from the input and must not be a
symlink. `--remove` instead of `--fv-scale N` deletes the token; it works for
LayerStack only, because the loaders of Simple networks require the token.

If you leave the `.bin` unchanged, send `setoption name FV_SCALE value N` to
YaneuraOu or rshogi before the network is loaded. rshogi does not report an error
when the token is missing. It falls back to `FV_SCALE_HALFKA=16`, so if you forget
the option, evaluations are the raw score divided by 16. `net_from_yo` cannot
recover the value from a YaneuraOu file and writes `fv_scale=28`.
