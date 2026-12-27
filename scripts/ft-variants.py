"""Build standalone variants for the native CUDA trainer. No training is started."""
import argparse
from pathlib import Path
import os
import subprocess
import shutil
import tempfile

flags = {
    "short": "SHORT_GATHER",
    "wide": "WIDE_GATHER",
    "forward": "CONTIGUOUS_FORWARD",
    "squares": "VECTOR_SQUARES",
    "optimizer": "UNROLL_PARTNERS",
}
parser = argparse.ArgumentParser()
parser.add_argument("variants", nargs="+", choices=["base", *flags, "all"])
parser.add_argument("--gpu-tests", action="store_true")
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent.parent
src = (root/"crates/cuda-native-runtime/kernels/native_kernels.cu").read_text()
assert all("defined(TATARA_FT_"+v+")" in src for v in flags.values())
exe = "nnue-train.exe" if os.name == "nt" else "nnue-train"
dest = root / "target" / "ft-variants"
if not args.dry_run:
    dest.mkdir(parents=True, exist_ok=True)
    dest = Path(tempfile.mkdtemp(dir=dest))
    print(dest,flush=True)
for name in args.variants:
    options = list(flags.values()) if name=="all" else ([] if name=="base" else [flags[name]])
    defs = " ".join("-DTATARA_FT_"+key for key in options)
    print(name,defs,flush=True)
    if args.dry_run:
        continue
    env = dict(os.environ, NVCC_PREPEND_FLAGS=defs,
               CARGO_TARGET_DIR=str(root/"target"/"ft-check"))
    env.pop("NVCC_APPEND_FLAGS", None)
    def cargo(action, *extra):
        subprocess.run(["cargo",action,"--locked","--release","-p","nnue-trainer",
                        "--bin","nnue-train",*extra],cwd=root,env=env,check=True)
    cargo("build")
    if args.gpu_tests:
        cargo("test","--","window_gathers_match_clearing_new_rows",
              "threat_square_reduce_sums_member_gradients","idle_rows_match_storing_every_row",
              "u8_activation_matches_integer_reference","speed_options_together_match_the_default_run",
              "--test-threads=1")
    (dest/name).mkdir()
    shutil.copy2(Path(env["CARGO_TARGET_DIR"])/"release"/exe,dest/name/exe)
