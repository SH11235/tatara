"""Build native CUDA training binaries for comparing FT memory access patterns.

Example: python scripts/ft-memory.py base depth8 prefetch stream scales perm all --gpu-tests
The script never launches a training run. Each binary uses a separate output directory.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

DEPTH = "PAIR_DEPTH=8"
STREAM = "STREAM_WINDOW"
VARIANTS = {
    "base": (),
    "depth8": (DEPTH,),
    "prefetch": (DEPTH, "PREFETCH_WINDOW"),
    "stream": (DEPTH, STREAM),
    "scales": ("EXACT_SCALES",),
    "perm": ("BYTE_PERM",),
    "all": (DEPTH, STREAM, "EXACT_SCALES", "BYTE_PERM"),
}
TESTS = (
    "window_gathers_match_clearing_new_rows",
    "idle_rows_match_storing_every_row",
    "long_idle_rows_follow_fp64",
    "ft_i8_column_tile_matches_f64",
    "u8_activation_matches_integer_reference",
    "speed_options_together_match_the_default_run",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--gpu-tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    exe = "nnue-train.exe" if os.name == "nt" else "nnue-train"
    output = root / "target" / "ft-memory"
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=output))
        print(output, flush=True)
    for name in dict.fromkeys(args.variants):
        flags = " ".join("-DTATARA_FT_" + key for key in VARIANTS[name])
        print(name, flags, flush=True)
        if args.dry_run:
            continue
        target = root / "target" / "ft-memory-build"
        env = dict(os.environ, NVCC_PREPEND_FLAGS=flags, CARGO_TARGET_DIR=str(target))
        env.pop("NVCC_APPEND_FLAGS", None)
        common = ["--locked", "--release", "-p", "nnue-trainer", "--bin", "nnue-train"]
        subprocess.run(["cargo", "build", *common], cwd=root, env=env, check=True)
        if args.gpu_tests:
            subprocess.run(
                ["cargo", "test", *common, "--", *TESTS, "--test-threads=1"],
                cwd=root, env=env, check=True,
            )
        (output / name).mkdir()
        shutil.copy2(target / "release" / exe, output / name / exe)


if __name__ == "__main__":
    main()
