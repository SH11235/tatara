**English** | [日本語](compressed-teacher.ja.md)

# Compressed PSV teachers (`.psv.zst`)

`nnue-train` reads PSV teachers compressed with Zstandard directly, without
decompressing them to disk. Compression saves disk space at the cost of CPU time
during training. Keep the uncompressed PSV for runs where the dataloader limits
training speed.

## Check the size before creating a `.psvf` teacher

Each frame retains the 32 board bytes, packs the ply, result and flags, and omits the move field only if it is zero throughout. Frames use 36 or 38 bytes per row when possible, falling back to 39 or 40 to preserve all values. Pass `--data teacher.psvf` to read it directly. Training checks the checksum of every restored frame. The format-specific instructions below apply to ordinary `.zst` files.

```sh
cargo build --release --locked -p psv-zstd
target/release/psv-zstd estimate teacher.psv
target/release/psv-zstd estimate teacher.psv --frames 0
target/release/psv-zstd compress teacher.psv -o teacher.psvf
target/release/psv-zstd verify teacher.psvf --against teacher.psv
target/release/psv-zstd restore teacher.psvf | cmp - teacher.psv
```

`estimate` writes no files. It projects the total size including the index from the first eight frames by default. Use `--frames 0` for a complete scan. Only `exact=true` gives an exact count for unchanged input and settings. A nonrepresentative prefix can skew the projection.

Keep a compatible `psv-zstd` binary. This custom format requires `psv-zstd restore` for binary PSV output to stdout. Discard partial output on failure. Conversion leaves the original untouched and needs space for one output file on the destination volume. Only files strictly smaller than the original including the index are published. For limited space, convert existing shards one at a time.

## Converting a PSV

```bash
cargo build --release -p psv-zstd
target/release/psv-zstd compress /path/to/teacher.psv            # writes /path/to/teacher.psv.zst
target/release/psv-zstd compress /path/to/teacher.psv -o /other/dir/teacher.psv.zst --threads 8
```

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | input path + `.zst` | Output file. It must end in `.zst` and must not exist |
| `--level` | 1 | Zstandard compression level (-7 to 22) |
| `--records-per-frame` | 65536 | Positions per independently compressed frame (65536 positions = 2.5 MiB of PSV) |
| `--threads` | 4 | Compression and verification threads (1 to 256) |

The input must be an uncompressed PSV; HCPE is rejected. It is not modified or
deleted.

The converter checks its own output before publishing it:

1. It writes a temporary file next to the output and syncs it to disk.
2. It decompresses that file and compares it with the input: the position count,
   each frame's checksum, and an XXH64 checksum of the whole content.
3. Only if everything matches does it move the file to the output path. It never
   replaces an existing file.

A failed conversion removes its temporary file. A killed one may leave it behind
as `.<output name>.<random>.partial` (or `.psv-zstd-<random>.partial` when that
name would be too long). The name does not tell whether verification finished, so
delete the file and convert again.

At the end it prints `key=value` lines: `file`, `records`, `frames`, `psv_bytes`,
`compressed_bytes`, `compressed_ratio`, `content_xxh64`, and the compression and
verification times.

To check an existing file again, optionally against the original:

```bash
target/release/psv-zstd verify /path/to/teacher.psv.zst --against /path/to/teacher.psv
```

## Training with a compressed teacher

Pass the `.psv.zst` file to `nnue-train` in place of the PSV. The file is treated
as compressed when its extension is `.zst`. It works with:

- `--data`, including several files concatenated in order. Compressed and
  uncompressed PSV files can be combined
- `--mix-data`, `--test-data`, `--test-tail-positions`, and the `loader-digest`
  subcommand
- `--score-override` (and its mask), `--dual-label-psv` / `--mix-dual-label-psv`, and
  `--tree-sample-eval-only`

These still need an uncompressed PSV:

- `--rescore-input`
- `progress-kpabs-train` and `progress-bucket-survey`

Compressed HCPE is not supported.

Position numbers, sizes, and byte offsets always refer to the uncompressed PSV. A
score sidecar made for `teacher.psv` therefore works unchanged with
`teacher.psv.zst`, and the order, skipping, mixing, and shuffle windows are the
same as with the uncompressed file.

Startup reads only the seek table. During training, each frame's decompressed
length is checked but its checksum is not recomputed; use `psv-zstd verify` to
check a file that may have been damaged after conversion.

### Resuming

On `--resume`, reading restarts at the frame that contains the saved position;
earlier frames are not decompressed.

The resumed run must use the same teacher files as the run that wrote the
checkpoint. Switching between `teacher.psv` and `teacher.psv.zst` counts as a
different teacher and is rejected. To switch anyway, add `--resume-input restart`,
which reads the teachers from the beginning.

## Speed

Each open compressed file is decompressed ahead of the dataloader by
`--zstd-decode-threads` threads (default 2, 1 to 64), alongside the existing
prefetch workers. Each thread holds up to four decompressed frames (about 10 MiB
at the default frame size).

Raise the value when a compressed teacher limits the training speed, for example
for small networks that train at more than ten million positions per second.
Before choosing, compare against the uncompressed PSV with the same training
options.

## File format

The file uses the Zstandard
[seekable format](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md):
independent zstd frames, each holding a whole number of 40-byte PSV records,
followed by a seek table in a skippable frame. The seek table stores each frame's
compressed size, decompressed size and checksum, so the trainer can find the frame
that holds a given position without reading the data. Any zstd decoder restores
the original PSV:

```bash
zstd -d teacher.psv.zst -o teacher.psv
```

A plain `zstd` stream (for example the output of `zstd teacher.psv`) has no seek
table and is rejected; convert the uncompressed PSV with `psv-zstd compress`
instead.
