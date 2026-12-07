# Compressed PSV teachers (`.psv.zst`)

`nnue-train --data` reads PSV teachers compressed with Zstandard directly, without
decompressing them to disk. Compression saves disk space at the cost of CPU time
during training. Keep the uncompressed PSV for runs where the dataloader limits
training speed.

## Converting a PSV

```bash
cargo build --release -p psv-zstd
target/release/psv-zstd compress /path/to/teacher.psv            # writes /path/to/teacher.psv.zst
target/release/psv-zstd compress /path/to/teacher.psv -o /other/dir/teacher.psv.zst --threads 8
```

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | input path + `.zst` | Output file. It must end in `.zst` and must not exist |
| `--level` | 1 | Zstandard compression level |
| `--records-per-frame` | 65536 | Positions per independently compressed frame (65536 positions = 2.5 MiB of PSV) |
| `--threads` | 4 | Compression and verification threads |

The converter writes a temporary file next to the output
(`.<output name>.<random>.partial`, or `.psv-zstd-<random>.partial` when that name
would be too long), syncs it, then decompresses it again and checks it against
the input: the position count, each frame's checksum, and an XXH64 checksum of
the whole content. The file is moved to the output path only if every check
passes, and the move never replaces an existing file, so every file the
converter publishes has passed verification. A failed conversion removes its
temporary file. A killed one may leave it behind; delete it and convert again
(its name does not tell whether verification finished). The input is not modified or deleted. The input must
be PSV; HCPE is rejected.

At the end it prints `key=value` lines: `records`, `frames`, `psv_bytes`,
`compressed_bytes`, `compressed_ratio`, `content_xxh64`, and the compression and
verification times.

To check an existing file again, optionally against the original:

```bash
target/release/psv-zstd verify /path/to/teacher.psv.zst --against /path/to/teacher.psv
```

## File format

The file uses the Zstandard
[seekable format](https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md):
independent zstd frames, each holding a whole number of 40-byte PSV records,
followed by a seek table in a skippable frame. The seek table stores each frame's
compressed size, decompressed size and checksum, so position numbers map to frames
without reading the data. Any zstd decoder restores the original PSV:

```bash
zstd -d teacher.psv.zst -o teacher.psv
```

A plain `zstd` stream (for example the output of `zstd teacher.psv`) has no seek
table and is rejected; convert the uncompressed PSV with `psv-zstd compress`
instead.

## Training with a compressed teacher

Pass the `.psv.zst` file wherever a PSV is accepted:

- `--data`, including several files concatenated in order. Compressed and
  uncompressed PSV files can be combined
- `--mix-data`, `--test-data`, `--test-tail-positions`, and `loader-digest`
- `--score-override` (and its mask), `--dual-label-psv` / `--mix-dual-label-psv`, and
  `--tree-sample-eval-only`

Position numbers, sizes, and byte offsets always refer to the uncompressed PSV.
A score sidecar made for `teacher.psv` therefore applies unchanged to
`teacher.psv.zst`, and the order, skipping, mixing, and shuffle windows are the
same as with the uncompressed file. On `--resume`, reading restarts at the frame
that contains the saved position; earlier frames are not decompressed.

A run resumed with `--resume` must use the same teacher files as the run that
wrote the checkpoint. Switching between `teacher.psv` and `teacher.psv.zst` is
treated as a different teacher.

Startup reads only the seek table. During training, each frame's decompressed
length is checked but its checksum is not recomputed; use `psv-zstd verify`
to check a file that may have been damaged after conversion.

`--rescore-input` requires an uncompressed PSV. Compressed HCPE is not supported.

## Speed

Each open compressed file is decompressed ahead of the dataloader by
`--zstd-decode-threads` threads (default 2), alongside the existing prefetch
workers. Each thread holds up to four decompressed frames (about 10 MiB at the
default frame size). Raise the value when a compressed teacher limits the
training speed, for example for small networks that train at more than ten
million positions per second. Compare against the uncompressed PSV with the
same recipe before choosing.
