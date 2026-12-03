"""Pin and dispatch a PX1 line, or record the registered dry runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/px1"
PACKAGE = Path("/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda")
MODULE = PACKAGE / "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
PIN = "bd0070a47c0f86902317538e37ffcfbea746513b797388b7d668b45c98504740"
DTYPES = ("float32", "bfloat16", "float16")
ROUTES = {
    "positive": ("float32",), "flash-noncausal": ("float16",),
    "int4-noncausal": ("float16", "float32"), "sdpa": DTYPES, "causal-softmax": DTYPES,
    "quant015": DTYPES, "quant100": DTYPES, "selective": DTYPES, "sink": DTYPES,
    "int4": DTYPES, "int4-workspace": DTYPES, "train-forward": DTYPES,
    "bk4": ("bfloat16",), "blend": DTYPES, "blend-sink": DTYPES,
    "legacy": DTYPES, "legacy-sink": DTYPES, "gemm": ("bfloat16",),
    "gemm-cached": ("bfloat16",), "queue": ("bfloat16",),
    "nonfinite": DTYPES, "dense-sp": DTYPES, "eager-sdpa": DTYPES, "encoder-causal": DTYPES,
    "dense-public": ("float32",), "packed-native": ("bfloat16",), "packed-sp": ("float32",),
    "decode-packed": ("float32", "bfloat16"), "decode-tc": ("bfloat16",), "decode-dense": DTYPES, "decode-d1": DTYPES,
    "decode-eb2b": ("bfloat16",), "decode-eb3": ("bfloat16",), "decode-eb4": ("bfloat16",),
    "decode-split": DTYPES, "decode-df": DTYPES, "decoder-full": DTYPES, "decoder-select": DTYPES,
}
ROUTES.update({
    "decode-d1-tensor": ("float16", "bfloat16"),
    "decode-int4-r2": ("float32", "bfloat16"), "decode-int4-tc": ("bfloat16",),
    "queue-key": ("bfloat16",), "gemm-dense": ("bfloat16",), "bk4-nonfinite": ("bfloat16",),
    "quant-nonfinite": DTYPES, "gemm-nonfinite": ("bfloat16",),
})
LINES = {f"{route}_{dtype}": (route, dtype) for route, dtypes in ROUTES.items() for dtype in dtypes}


def preflight(line):
    if line not in LINES or Path.cwd() != ROOT:
        raise ValueError("unknown line or incorrect working directory")
    if hashlib.file_digest(MODULE.open("rb"), "sha256").hexdigest() != PIN:
        raise RuntimeError("production module sha256 mismatch")
    if (ART / "gpu" / line).exists():
        raise FileExistsError(line)
    for path, minimum in [(ROOT, 40), (Path("/tmp"), 25)]:
        if shutil.disk_usage(path).free < minimum * 2**30:
            raise RuntimeError(f"insufficient free space on {path}")


def command(line):
    return ["forge-gpu-run", "--min", "30", "--max", "540", "--label", "px1-" + line,
            "--", "timeout", "500", "nice", "-n", "19", "python3", "-B", "-P",
            "scripts/px1_witness.py", line]


def launch(line):
    preflight(line)
    env = os.environ.copy()
    env.update(TMPDIR="/tmp/px1_scratch", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONNOUSERSITE", None)
    env.pop("PYTHONPATH", None)
    return subprocess.run(command(line), env=env).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "stage"])
    parser.add_argument("line", nargs="?", choices=LINES)
    args = parser.parse_args()
    if args.action == "run":
        return launch(args.line)
    if (os.environ.get("FORGE_GPU_DRY_RUN"), os.environ.get("FORGE_GPU_RUN_LOG"),
            os.environ.get("CUDA_VISIBLE_DEVICES")) != ("1", "/tmp/px1_scratch/forge.log", ""):
        raise RuntimeError("stage requires the registered CPU-only dry-run environment")
    rows = []
    for line in LINES:
        entry = ["timeout", "570", "nice", "-n", "19", "python3", "-B", "-P",
                 "scripts/px1_lines.py", "run", line]
        smoke = subprocess.run(entry, capture_output=True, text=True)
        rows.append(dict(line=line, command=shlex.join(entry), leased_command=shlex.join(command(line)),
                         dry_run_exit=smoke.returncode, stdout=smoke.stdout, stderr=smoke.stderr))
    with (ART / "GPU_LINES.json").open("x") as f:
        json.dump(dict(sha256=PIN, cwd=str(ROOT), positive_control_first=next(iter(LINES)),
                       dry_env={k: os.environ[k] for k in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG",
                                                           "CUDA_VISIBLE_DEVICES")}, lines=rows), f, indent=2)
    return int(any(row['dry_run_exit'] != 78 for row in rows))


if __name__ == "__main__":
    sys.exit(main())
