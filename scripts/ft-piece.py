"""Build independent variants of the sampled FP16 piece gather.

python scripts/ft-piece.py base grid early depth8 --gpu-tests
Compare grid to base, then early and depth8 separately to grid.
Use identical training arguments and distinct output paths. Set
TATARA_PARTIAL_GATHER=interleaved-tile:128x1 and --ft-grad-keep 0.5
without --ft-grad-gather-i8. No training is started by this script.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

VARIANTS = {
    "base": (),
    "grid": (),
    "early": ("PIECE_EARLY",),
    "depth8": ("PIECE_DEPTH8",),
}
TESTS = (
    "sampled_piece_grid_covers_every_column",
    "window_gathers_match_clearing_new_rows",
    "speed_options_together_match_the_default_run",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    parser.add_argument("--gpu-tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    exe = "nnue-train.exe" if os.name == "nt" else "nnue-train"
    output = root / "target" / "ft-piece"
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=output))
        print(output, flush=True)
    seen = {}
    for name in dict.fromkeys(args.variants):
        flags = " ".join("-DTATARA_FT_" + key for key in VARIANTS[name])
        grid = "0" if name == "base" else "1"
        print(name, "TATARA_FT_PIECE_GRID=" + grid, flags, flush=True)
        if args.dry_run:
            continue
        target = root / "target" / "ft-piece-build"
        env = dict(os.environ, TATARA_FT_PIECE_GRID=grid,
                   NVCC_PREPEND_FLAGS=flags, CARGO_TARGET_DIR=str(target))
        env.pop("NVCC_APPEND_FLAGS", None)
        common = ["--locked", "--release", "-p", "nnue-trainer", "--bin", "nnue-train"]
        subprocess.run(["cargo", "build", *common], cwd=root, env=env, check=True)
        if args.gpu_tests:
            subprocess.run(
                ["cargo", "test", *common, "--", *TESTS, "--test-threads=1"],
                cwd=root, env=env, check=True,
            )
        binary = target / "release" / exe
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        print(name, digest, flush=True)
        if digest in seen:
            raise RuntimeError(f"{name} and {seen[digest]} have identical binaries")
        seen[digest] = name
        (output / name).mkdir()
        shutil.copy2(binary, output / name / exe)


if __name__ == "__main__":
    main()
