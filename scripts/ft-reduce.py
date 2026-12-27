"""Build standalone FT reduction variants. No training is started.

python scripts/ft-reduce.py base warp load4 --gpu-tests
Use identical trainer arguments and separate output directories for each run.
Compare partial_ft_reduce_active and partial_ft_reduce_squares_active with
windowed FT updates and Threat square factorization enabled.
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
    "warp": ("WARP_REDUCE",),
    "load4": ("LOAD4_REDUCE",),
}
TESTS = (
    "ordered_active_reductions_match_scalar_bits",
    "threat_square_reduce_sums_member_gradients",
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
    output = root / "target" / "ft-reduce"
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(dir=output))
        print(output, flush=True)
    seen = {}
    for name in dict.fromkeys(args.variants):
        flags = " ".join("-DTATARA_FT_" + key for key in VARIANTS[name])
        print(name, flags, flush=True)
        if args.dry_run:
            continue
        target = root / "target" / "ft-reduce-build"
        env = dict(os.environ, NVCC_PREPEND_FLAGS=flags, CARGO_TARGET_DIR=str(target))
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
