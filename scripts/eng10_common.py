"""ENG10 receipt and process boundaries."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(os.path.abspath(__file__)).parents[1]
ART = ROOT / "artifacts/eng10"
RECHECK = ART / "recheck"
TMP = Path("/tmp/eng10_run")
SEAT_TMP = (TMP, Path("/tmp/eng10f2_tmp"), Path("/mnt/ForgeRealm/tmp/eng10f3"),
            Path("/mnt/ForgeRealm/tmp/eng10f4"))
BASE = "0e3fecfe06e9e2a770e618205f5653c16f19ee16"
PYBIND = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
NVCC = "/usr/local/cuda-12.6/bin/nvcc"
PRODUCT = (
    "tensor_cuda/src/apa_spo/eb3.cuh", "tensor_cuda/src/apa_spo/eb4.cuh",
    "tensor_cuda/src/apa_spo/packed_launcher.cuh", "tensor_cuda/src/bindings.cpp",
    "tensor_cuda/tensor_cuda/__init__.py",
)
D_FILES = ("tests/test_bp_kernel_3.py", "tests/test_bp_kernel_4.py", "tensor_cuda/tests/test_eng1.py")
NEW_TEST = "tensor_cuda/tests/test_eng10_verdict_import.py"
ROOTS = ("tensor_cuda/tests", "tests", "tc_signal/tests")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_cpu():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "99", "CPU seat requires CUDA_VISIBLE_DEVICES=99")
    require(any(Path(os.environ["TMPDIR"]).resolve().is_relative_to(p) for p in SEAT_TMP), "TMPDIR outside scratch")


# ENG10 L164 (2026), Linux procfs MemAvailable (2014) and statvfs. Thresholds from order.
def floor(label, build=False, art=ART):
    for attempt in range(21):
        available = int(next(s.split()[1] for s in Path("/proc/meminfo").read_text().splitlines()
                             if s.startswith("MemAvailable:")))
        row = dict(step=label, utc=now(), wait_steps=attempt, mem_available_kib=available,
                   root_free_bytes=shutil.disk_usage("/").free,
                   df=subprocess.check_output(["df", "-h", "/", "/mnt/ForgeRealm"], text=True).splitlines(),
                   load1=os.getloadavg()[0])
        if available >= 12 * 1024**2 and (not build or row["root_free_bytes"] >= 40 * 1024**3):
            return row
        if attempt < 20:
            time.sleep(60)
    write(art / "STOPPED.json", row)
    raise SystemExit("STOP after resource wait")


# ENG9-M1 (2026) exported builds. FIPS 180-4 (2015) file hashes, pinned again for each arm.
def receipt_dir(arm):
    return RECHECK if arm in ("E", "EH", "M") else ART


def archive_dir(arm, kind):
    return TMP / (kind + "_" + arm + ("_r2" if arm == "E" else ""))


def build_record(arm):
    return read(receipt_dir(arm) / f"BUILD_{arm}.json")


def verify(arm):
    rec = build_record(arm)
    path = Path(rec["module"])
    require(rec["arm"] == arm and rec["verdict"] == "PASS" and rec["base"] == BASE, f"wrong build {arm}")
    require(path.is_file() and sha(path) == rec["module_sha256"], f"L103 module sha256 mismatch {arm} {path}")
    return path


def scripts():
    return sorted("scripts/" + p.name for p in (ROOT / "scripts").glob("eng10_*.py"))
