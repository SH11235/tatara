**English** | [日本語](arch-string.ja.md)

# Architecture string

The header of a quantized NNUE binary (`*.bin`) contains a string that describes
the network. People can read it, and programs use it to check that a file is the
network they expect. This document explains how the string is built and shows
examples.

## Purpose

- It records the feature set, the layer dimensions and the activations inside the
  file itself.
- A loader compares it with the requested network and rejects a mismatch before
  any weights of a different network are used.

Two functions in `crates/nnue-format` build it:

- `layerstack_weights::build_arch_str` for LayerStack networks (several buckets,
  `--num-buckets`, 8 by default). `save_quantised` in the same file appends the
  tokens that follow `fv_scale`.
- `simple_weights::build_arch_str` for the four-layer Simple networks, which have
  no buckets.

## Overall structure

The string is one line of comma-separated parts:

```
Features=<...>,Network=<...>,fv_scale=<N>
```

LayerStack networks add tokens for the options they use. All of them except
`fv_scale` are omitted when the option is not used.

Between `Features` and `Network`, in this order:

| Token | Written when |
|---|---|
| `PSQT=<num_buckets>` | `--psqt` is on. The file then contains a PSQT block for that many buckets |
| `Threat=<dims>` | A Threat profile is used. The value is the number of Threat inputs |
| `ThreatProfile=<id>` | The Threat profile is not `full` (ID 0). See [Partial Threat width](partial-threat-width.md) for the profiles |
| `EffectBucket=<config>` | The feature set uses effect buckets: `2x2fixed`, `2x2bucketed`, `3x3fixed` or `3x3bucketed`. The value gives the number of buckets and whether king features are bucketed |
| `Head=DenseConcat` | The head is DenseConcat |

After `Network` and `fv_scale`, in this order:

| Token | Written when |
|---|---|
| `ThreatDefended=1` | `--threat-defended` is on |
| `PinnedPieces=1` | `--king-features pins` is on (only in builds with the `king-features` cargo feature) |
| `ThreatWidth=<width>` | The Threat rows are narrower than the FT |
| `ls_bucket=<spec>` | `--bucket-mode spec` is used, e.g. `ls_bucket=handmajor3+ownking:2/3` |
| `qa=255` | The FT scale is 255 (`--ft-qa 255`). Without the token the scale is 127 |

`fv_scale` is therefore not always the last token.

Examples:

```
Features=<...>,PSQT=<N>,Network=<...>,fv_scale=<N>
Features=<...>,EffectBucket=2x2fixed,Network=<...>,fv_scale=<N>
Features=<...>,Threat=<dims>,ThreatProfile=<id>,Network=<...>,fv_scale=<N>,ThreatWidth=<width>,qa=255
```

### Features token

It describes the input and output of the feature transformer (FT):

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>x2]
```

- `<feature_name>`: the feature set (`HalfKaHmMerged`, `HalfKP`, and so on).
- `(Friend)`: marks that the FT is applied once per perspective.
- `[<input_size>-><ft_out>x2]`: the FT input and output dimensions. `x2` means
  that the outputs for the side to move (stm) and the other side (nstm) are
  concatenated.

Only Simple with `--activation pairwise` uses another form:

```
Features=<feature_name>(Friend)[<input_size>-><ft_out>/2x2]-Pairwise
```

`/2` and the `-Pairwise` suffix show that pairwise multiplication halves the FT
output. Inference engines recognize pairwise networks by this suffix
(`simple_weights::arch_identity`).

### Network expression

The layers are written as **nested function calls**, from the FT output in the
innermost position to the scalar output in the outermost one. `InputSlice` is
innermost, `AffineTransform` and activation tokens wrap it in turn, and the
outermost `AffineTransform[1<-...]` produces the single network output.

| Token | Meaning |
|---|---|
| `InputSlice[<d>(0:<d>)]` | Takes the FT output (`<d>` = `ft_out × 2`) as the input |
| `AffineTransform[<out><-<in>](...)` | Dense (affine) layer from `<in>` inputs to `<out>` outputs |
| `AffineTransformSparseInput[<out><-<in>](...)` | Dense layer for sparse input: the first dense layer, which reads the FT output directly |
| `ClippedReLU[<d>](...)` | Clipped ReLU on `<d>` elements |
| `SqrClippedReLU[<d>](...)` | Squared clipped ReLU on `<d>` elements |

### fv_scale

`fv_scale=<N>` is the factor that converts the network output back to an
evaluation at inference.

- **Simple** always writes it. The value is taken from an explicit
  `--fv-scale <N>`, then the value saved in a `--resume` checkpoint of version 9
  or later, then the value in the `--init-from` network, and finally
  `round(127 × QB / --scale)`. The last formula does not depend on the activation,
  because activation outputs always use scale 127.
- **LayerStack** writes the value of `--fv-scale <N>` when it is given. Otherwise
  sigmoid-MSE training writes `round(127 × QB / --scale)`, and WRM training
  (`--win-rate-model`) leaves the token out. See
  [FV_SCALE](net-to-yaneuraou.md#fv_scale) for how to set it later.

QB is 64. Because the value can change without a change of the architecture, it is
**not part of the identity check** described below.

## LayerStack example

The `HalfKaHmMerged` feature set with FT output 1536 and `fv_scale=28`:

```
Features=HalfKaHmMerged(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-30](SqrClippedReLU[30](AffineTransform[16<-3072](InputSlice[3072(0:3072)]))))),fv_scale=28
```

From the inside out:

| Token | Content |
|---|---|
| `InputSlice[3072(0:3072)]` | FT output 3072 = 1536 × 2 perspectives |
| `AffineTransform[16<-3072]` | First dense layer, 3072 → 16 |
| `SqrClippedReLU[30]` | Squared and linear activations of 15 outputs, 30 elements in total |
| `AffineTransform[32<-30]` | 30 → 32 |
| `ClippedReLU[32]` | Clipped ReLU on 32 elements |
| `AffineTransform[1<-32]` | Output layer, 32 → 1 |

This is the SplitSkip head: it reserves the last output of `fc_0` for a shortcut to
the output and activates the others.

The string is a summary of the dense layers. It does not show the shared L1
weights, the shortcut, the pairwise multiplication or the separate weights per
bucket. The number of buckets is stored in its own header field
(`num_buckets`, u32) after the string. Files with the older version number
`0x7AF32F20` have no such field and always hold 9 buckets; the current version is
`0x7AF32F21`. The module documentation of
`crates/nnue-format/src/layerstack_weights.rs` describes the complete
architecture and file layout.

### DenseConcat

`nnue-train layerstack --layerstack-head dense-concat --ft-out 2304 --l1 16 --l2 64`
selects DenseConcat. L1 must be a positive multiple of 16 and L2 must be 32 or
64.

New training requires `--layerstack-head split-skip` or
`--layerstack-head dense-concat`. `--resume` and `--eval-only` use the saved head;
if you pass the option, it must match. A checkpoint without a recorded head is
read as SplitSkip. The dimensions must match the saved network.

The header contains `Head=DenseConcat,` immediately before `Network=`. A file
without `Head=` is read as SplitSkip, and an unknown value is an error. Example
with FT 2304, L1 16 and L2 64:

```text
Features=HalfKaHmMerged(Friend)[73305->2304x2],Head=DenseConcat,Network=AffineTransform[1<-160](DenseConcat[160](AffineTransform[64<-32](SqrClippedReLU[32](AffineTransform[16<-4608](InputSlice[4608(0:4608)])))))
```

The input width of `fc_1` is `2*L1`, and that of `fc_2` is `C = 2*L1 + 2*L2`. The
string writes both FT perspectives as `FT*2`; the serialized input width of `fc_0`
is `FT`, the width after pairwise multiplication of both perspectives.

The outer file layout is the same as for SplitSkip. Each bucket starts with the
little-endian `fc_hash`, followed by:

| Layer | Biases (i32) | Weights (i8) |
|---|---|---|
| `fc_0` | `L1` | `L1 × pad32(FT)` |
| `fc_1` | `L2` | `L2 × pad32(2*L1)` |
| `fc_2` | 1 | `1 × pad32(C)` |

Weights are stored output row by output row, with the inputs of each row padded
with zeros to a multiple of 32. `fc_hash` and the network hash in the header are
the SplitSkip values XOR `0x44434E43`.

Biases are multiplied by `127*64` and weights by 64, then rounded to the nearest
integer, with halves rounded away from zero. Biases are limited to the i32 range
and weights to the i8 range. The shared parameters of `fc_0` are added to those of
each bucket before quantization. Each output `o` of `fc_0` and `fc_1` has two
activations:

- squared: `clamp((o*o) >> 19, 0, 127)`
- linear: `clamp(o >> 6, 0, 127)`

`fc_1` reads `[squared fc_0, linear fc_0]`. `fc_2` reads the same values followed
by `[squared fc_1, linear fc_1]`. `fc_0[L1-2] - fc_0[L1-1]` is added to the output
of `fc_2`, and the sum is scaled to an evaluation as in SplitSkip. FT, PSQT,
Threat, EffectBucket and bucket selection follow the same rules as SplitSkip.
Conversion to YaneuraOu SFNN is an error.

## Simple examples

Simple has four layers (the FT and three dense layers) and no buckets, and the
dense layers match the string one to one. The examples use `HalfKaHmMerged` with
FT output 256 and hidden layers of 32 and 32.

Activation `crelu` (`fv_scale=28`):

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

Activation `screlu` (`fv_scale=28`):

```
Features=HalfKaHmMerged(Friend)[73305->256x2],Network=AffineTransform[1<-32](SqrClippedReLU[32](AffineTransform[32<-32](SqrClippedReLU[32](AffineTransformSparseInput[32<-512](InputSlice[512(0:512)]))))),fv_scale=28
```

The crelu example from the inside out:

| Token | Content |
|---|---|
| `InputSlice[512(0:512)]` | FT output 512 = 256 × 2 perspectives |
| `AffineTransformSparseInput[32<-512]` | L1 dense layer, 512 → 32 |
| `ClippedReLU[32]` | Activation of the L1 output |
| `AffineTransform[32<-32]` | L2 dense layer, 32 → 32 |
| `ClippedReLU[32]` | Activation of the L2 output |
| `AffineTransform[1<-32]` | L3 output layer, 32 → 1 |

Specific to Simple:

- `--activation` selects the activation token: `ClippedReLU` for `crelu` and
  `SqrClippedReLU` for `screlu`, the same in both positions, unlike LayerStack.
  `pairwise` activates the dense layers with CReLU, so its Network expression also
  uses `ClippedReLU`; only the `-Pairwise` suffix of the
  [Features token](#features-token) tells the two apart.
- The first dense layer is written as `AffineTransformSparseInput`, where
  LayerStack writes `AffineTransform`.

## Identity check on load

- **Simple** builds the part before `,fv_scale=` from the requested network
  (feature set, FT dimensions, dense dimensions, activation) and requires an exact
  match.
- **LayerStack** checks the start of the string (the `Features=...` token), the
  L1 width in the string, the network hash and the bucket count. It also requires
  the PSQT, Threat (dimensions, profile, width, defended) and EffectBucket settings
  to match the requested network. `Head=` selects the head as described above; an
  unknown or repeated value is an error. DenseConcat additionally requires the
  `Network=` expression to match the FT, L1 and L2 dimensions exactly. `ls_bucket`
  must agree with the bucket count, and `qa` must be 127 or 255. A string that
  contains `HandCount` is rejected as unsupported.

`fv_scale` depends on the training scale, an explicit override, or a value taken
over from a checkpoint or an input network, so it can differ for the same
architecture. It is stored in the file but ignored in this check.

## Related

- `crates/nnue-format/src/layerstack_weights.rs`: building and checking the
  string for LayerStack
- `crates/nnue-format/src/simple_weights.rs`: building and checking the string
  for Simple
