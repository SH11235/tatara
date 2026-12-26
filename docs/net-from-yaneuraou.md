**English** | [日本語](net-from-yaneuraou.ja.md)

# Converting YaneuraOu SFNN networks to tatara

`net_from_yo` converts a YaneuraOu SFNN evaluation file (`nn.bin`) to a tatara
LayerStack `.bin`. It is the inverse of `net_to_yo`. The feature set and the FT and
hidden-layer dimensions come from the architecture string of the file, so you do
not pass them. The output path must differ from the input path.

```bash
cargo run --release -p net-from-yo -- \
  --input /path/to/yaneuraou/nn.bin \
  --output /path/to/tatara.bin \
  --assume-kingrank9   # use --assume-progresskpabs for a progress KP-abs net
```

For the reverse direction and for `fv_scale`, see
[Converting LayerStack networks between tatara and YaneuraOu](net-to-yaneuraou.md).

## Feature sets and dimensions

Like `net_to_yo`, the tool supports five SFNN feature sets. The indices follow the
same Apery-BonaPiece rules, so nothing is reordered.

| YaneuraOu feature | tatara feature set |
|---|---|
| `HalfKP(Friend)` | `HalfKp` |
| `HalfKA1(Friend)` | `HalfKaSplit` |
| `HalfKA2(Friend)` | `HalfKaMerged` |
| `HalfKA_hm1(Friend)` | `HalfKaHmSplit` |
| `HalfKA_hm2(Friend)` | `HalfKaHmMerged` |

- `Features=<name>(Friend)[<in>-><ft>x2]` gives the feature set and the FT output.
- `Network=` gives the L1 and L2 outputs. The default name `SFNN-1536` (or
  `SFNN-1536-V2`) always means `HalfKA_hm2` with FT 1536, L1 16 and L2 32. Other
  names have the generator's form
  `SFNN_<key>_<ft>_<h1>_<h2>[_k3k3 | _progress<N>]`, with `l1_out = h1 + 1` and
  `l2_out = h2`. Upper and lower case are both accepted.
- The end of the name gives the number of LayerStacks: 9 for `_k3k3`, N for
  `_progress<N>`, and 1 without either. The default name has 9.

## Bucket routing

The network name alone does not settle how a file selects its bucket. Some
derivatives of YaneuraOu read a nine-stack file named `_k3k3` and select among its
first N stacks by progress. For this reason you must pass exactly one of these
flags:

- `--assume-kingrank9` accepts the default name and `_k3k3`.
- `--assume-progresskpabs` accepts `_progress<N>`, a name without a suffix, and
  nine-stack `_k3k3` files. The number of LayerStacks in the file is kept.

The file does not contain the progress coefficients; YaneuraOu reads them from
`progress.bin` in the same directory as `nn.bin`. It also does not record the
original number of progress buckets of a network saved as nine-stack `_k3k3`.
tatara's tools divide progress evenly by the stored bucket count, so they cannot
reproduce the original evaluation of such a network. rshogi lets you set the bucket
count separately. See
[Bucket routing](net-to-yaneuraou.md#bucket-routing) for details.

## Inputs that cannot be converted

- One of the hashes (version, top level, feature transformer, or any LayerStack)
  differs from the constants of YaneuraOu SFNNwoPSQT: the file is not SFNN or is
  damaged.
- `ModelType` is not `SFNNWithoutPsqt` (the network has PSQT), the feature is
  unknown, or the head is DenseConcat.
- `LayerStack=<n>` disagrees with the number given by the network name.
- The name has a combined suffix such as `_k3k3_progress<N>`, or another suffix such
  as one for pieces in hand or 9x9 king squares.
- The file does not fit the routing flag: `--assume-kingrank9` with a name other
  than the default or `_k3k3`, or `--assume-progresskpabs` with 10 or more
  LayerStacks.
- The architecture string contradicts itself, for example when the FT dimension in
  the network name differs from the one in `Features`, or when the default name is
  used for something other than `HalfKA_hm2` with FT 1536.
- A dimension is outside the supported range, for example an FT output that is not a
  multiple of 32 or is too large.

## File format

The four hashes of YaneuraOu SFNNwoPSQT (version, top level, feature transformer,
network) are constants that do not depend on the feature set or the dimensions, and
the tool checks them.

The FT is stored as signed LEB128 blocks with the magic `COMPRESSED_LEB128`. Real
YaneuraOu networks may have an extra ASCII `_` in front of the magic, which is
skipped. Dense layers store biases as little-endian i32, followed by i8 weights in
row-major order with each row padded with zeros to a multiple of 32. The weights are
in the order before YaneuraOu rearranges them for SIMD, so the tool reads them as
they are.

The quantization scale is 127 (QA) for the FT, 64 (QB) for dense weights and 8128
(QA×QB) for dense biases. Dequantization mirrors the quantization in `net_to_yo`, so
values on the quantization grid are restored exactly. A tatara `.bin` in the current
format with `fv_scale=28` comes back byte-identical after `net_to_yo` and
`net_from_yo`. The tool always writes `fv_scale=28`, because the YaneuraOu file does
not contain the value; see [FV_SCALE](net-to-yaneuraou.md#fv_scale) for how to
change it.
