**English** | [日本語](trainer-build-provenance.ja.md)

# Trainer build provenance

`nnue-train` embeds the source commit and compiler settings it was built with, so
that you can tell later which build ran a training run. LayerStack and Simple
training both record this information in `experiment.json`. It describes the
executable itself, so it does not depend on the directory you launch it from.

To print it without loading data or initializing CUDA:

```bash
target/release/nnue-train build-info
```

## Recorded fields

`build-info` prints the object that `experiment.json` stores as
`params.trainer_build`:

| Field | Meaning |
|---|---|
| `commit` | Full source commit, or `null` when it is unknown |
| `dirty` | `true` if there were uncommitted changes (including untracked files that are not ignored) when the build checked, `false` if there were none, `null` if Git status could not be read |
| `backend` | GPU backend the executable was built with: `native`, `oxide`, `oxide-parity`, or `cpu-only` |
| `rustc`, `target`, `profile`, `opt_level`, `debug` | Compiler version and Cargo build settings |

`experiment.json` also has these related fields:

| Field | Meaning |
|---|---|
| top-level `commit` | The same full commit, with `-dirty` appended when there were uncommitted changes. Omitted when the commit or the dirty state is unknown |
| `params.trainer_backend` | Backend that actually ran. An `oxide-parity` build can select either backend at run time, so this can differ from `trainer_build.backend` |
| `command`, `command_args` | The command line, as one string and as an array that keeps the argument boundaries |

If you keep training scripts in another repository, record that repository's
commit yourself; the trainer does not detect it.

An `experiment.json` without `trainer_build` has no verified build information.
Its `commit` may describe the directory the run was launched from, not the
trainer.

## When the information can be wrong

- **The dirty flag can be stale.** Git status is read when Cargo runs the build
  script. New commits, branch switches, and staged changes make Cargo run it
  again, but unstaged edits, new untracked files, and changes to ignored files or
  external dependencies may not. Editing files while a build is running can also
  make the flag wrong.
- **An unpacked source archive is reported as unknown**, even when it sits inside
  another Git repository.
- **It is not a hash of the executable.** Linker flags, dependency overrides, the
  CUDA and cuBLAS libraries, and the kernel files that an `oxide` build loads from
  disk can all differ between builds with the same information. To reproduce a
  binary exactly, keep the executable, those kernel files, and the build steps.

For runs you need to trace, build from a clean, committed checkout. To refresh the
information after uncommitted edits, clean the trainer and rebuild it with the
features you need:

```bash
cargo clean -p nnue-trainer --release
cargo build -p nnue-trainer --release
```

## Effect on rescoring

`--rescore-input` stores the short form of the commit (with `-dirty` when it
applies) in its completion marker and uses it to decide whether an existing output
can be reused. With a build whose commit is dirty or unknown, it cannot tell
whether the same executable made that output, so it neither skips finished files
nor resumes partial ones: every run starts from the beginning. Use a build from a
clean checkout for long rescoring jobs.
