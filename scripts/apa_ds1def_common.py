"""Path, receipt and machine rails shared by the DS1DEF drivers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
R1_ART = ROOT / "artifacts/apa_ds1def_impl"
R2_ART = R1_ART / "r2"
F1_RUN1 = R1_ART / "f1"
ART = F1_RUN1 / "r2"
R1_BUILD = ROOT / "tensor_cuda/build-ds1def"
BUILD = R1_BUILD / "r3"
HARNESS = ROOT / "scripts/apa_ds1def_harness"
DS1 = ROOT.parent / "tensor_fork_apa_wt_ds1port"
R15 = DS1 / "lead/r15_queue"
TMP = Path("/tmp/ds1def_f1_r2_scratch")
CUDA = Path("/usr/local/cuda-12.6")
PYBIND = Path("/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src")
BASE = "6010c96ec745b22b053490e8310542dfd9a6c174"
PROD = (
    "tensor_cuda/tensor_cuda/apa_decode_session.py",
    "tensor_cuda/tensor_cuda/__init__.py", "tensor_cuda/include/tc/ops.h",
    "tensor_cuda/src/bindings.cpp", "tensor_cuda/src/apa_spo/eb3.cuh",
    "tensor_cuda/src/apa_spo/packed_launcher.cuh",
    "tensor_cuda/tests/test_apa_ds1def_host.py",
)
ARMS = ("B", "P", "MD1", "MD4", "MD5", "MD7")
REUSED = ("B", "B_hooks", "B_nopacked")
NEW_BUILDS = ("P", "P_hooks", "MD1", "MD4", "MD5", "MD7")
MODELS = {"q17": "Qwen3-1.7B", "q4": "Qwen3-4B"}
CELLS = [(model, s) for model, lengths in (("q17", (2048, 8192, 32768)),
                                          ("q4", (2048, 8192))) for s in lengths]
WINDOWS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 35)
ROLES = ("FLASH", "SESSION", "SP")


def speed_cell(model, length, capacity=None):
    return f"{model}/{length}" + (f"/c{capacity}" if capacity is not None else "")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def put(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")


def build_root(arm):
    return (R1_BUILD if arm in REUSED else BUILD) / arm


def rails(*, memory=False):
    for path, floor in ((ROOT, 40), (TMP, 20)):
        if shutil.disk_usage(path).free < floor * 1024**3:
            raise RuntimeError(f"disk stop: fewer than {floor} GiB available at {path}")
    if memory:
        for n in range(31):
            kb = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemAvailable:"))
            if kb >= 12 * 1024**2:
                return kb
            if n < 30:
                time.sleep(60)
        raise RuntimeError("memory stop: MemAvailable below 12 GiB after 30 minutes")


def host_env():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(TMP), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name in ("PYTHONPATH", "TC_APA_SP", "CUDA_LAUNCH_BLOCKING", "APA_FXTC1_VARIANT"):
        env.pop(name, None)
    return env
