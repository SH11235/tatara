"""Build FT optimizer variants. No training is started.

python scripts/ft-idle.py base cold --gpu-tests
Use separate outputs with identical data and --ft-lazy-moments --ft-update-interval 3.
Profile ft_window_optimizer_step_idle_moments after the idle cutoff is reached.
At beta1=0.99 the cutoff needs 2070 idle steps. Compare steps 3000-6000
without a checkpoint in between, and compare the complete run as well.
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
    "cold": ("COLD_ROWS",),
}
TESTS = (
    "expired_window_matches_fresh_zero_moments",
    "idle_rows_match_storing_every_row",
    "long_idle_rows_follow_fp64",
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
    output = root / "target" / "ft-idle"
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
        target = root / "target" / "ft-idle-build"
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
