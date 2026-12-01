"""Trace every file-path system call of pytest runs on an export and classify each path."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys


NONPACKED = "/tmp/tv1r2f1_products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
HOME = str(Path.home())
RUNTIME = ("/usr/", "/lib/", "/lib64/", "/etc/", "/proc/", "/sys/", "/dev/", "/run/", "/var/lib/", "/opt/",
           HOME + "/.local/lib/python3", HOME + "/.local/bin/", "/bin/", "/sbin/")
RUNTIME_DIRS = {"/usr", "/etc", "/lib", "/lib64", "/proc", "/sys", "/dev", "/run", "/bin", "/sbin", "/var"}
HOME_PROBES = (HOME + "/.terminfo", HOME + "/.inputrc", HOME + "/.nv/")
PATH_DIRS = {d.rstrip("/") for d in os.environ.get("PATH", "").split(":") if d}
HEADERS = (".h", ".hpp", ".cuh", ".hh")
RUNTIME_PARENTS = {str(parent) for prefix in RUNTIME for parent in Path(prefix).parents}
EXTERNAL = {"huggingface": HOME + "/.cache/huggingface", "voice": "/mnt/ForgeRealm/Project-Voice/"}
PROBE_NAMES = {"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini", "setup.cfg",
               "pyproject.toml", "conftest.py", "pyvenv.cfg", "history", "__init__.py", "__pycache__"}
PROBE_SUFFIXES = (".cpython-312-x86_64-linux-gnu.so", ".abi3.so", ".so", ".py", ".pyc", ".pth", "/lib")
LINE = re.compile(r'^(\d+)\s+(\w+)\((.*)\)\s+=\s+(-?\d+|\?)(?:\s+(\w+))?')
QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')


# Prior art: strace (1991) as a process-tree system-call tracer; PEP 578 audit hooks (2019) see only
# in-process opens. Path classification against the archived tree: no prior art known to me.
def run(export, scratch, label, targets, hide_hf, runner):
    private = scratch / label
    private.mkdir(parents=True)
    trace = private / "strace.log"
    out = private / "pytest.json"
    binds = ["--tmpfs", EXTERNAL["huggingface"]] if hide_hf else []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(private), PYTHONDONTWRITEBYTECODE="1", PWD=str(export),
               PYTHONPATH=os.pathsep.join((str(export / "tensor_cuda"), str(export / "tc_signal"), str(export))),
               APA_P1F1_NON_PACKED_MODULE=NONPACKED)
    command = (["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(private),
                str(private)] + binds + ["--chdir", str(export), "strace", "-f", "-qq", "-e", "trace=%file",
                "-e", "signal=none", "-o", str(trace), sys.executable, "-B", "-P",
                str(runner), "--out", str(out), "--basetemp", str(private / "bt")]
               + targets)
    with (private / "pytest.log").open("xb") as stream:
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1700)
    return process.returncode


def paths_of(syscall, args):
    names = QUOTED.findall(args)
    if not names:
        return []
    if syscall in ("rename", "renameat", "renameat2", "link", "linkat", "symlink", "symlinkat"):
        return names[:2]
    return names[:1]


PROBE_DIRS = {"__pycache__", "conda-meta", "nvidia", "cu13", "cublas", "cuda_cupti", "cuda_nvrtc", "cuda_runtime",
              "cudnn", "cufft", "cufile", "curand", "cusolver", "cusparse", "cusparselt", "nccl", "nvjitlink",
              "nvshmem", "nvtx"}


def probe_parent(rel, known):
    parent = os.path.dirname(rel)
    while parent and os.path.basename(parent) in PROBE_DIRS:
        parent = os.path.dirname(parent)
    return parent == "" or parent in known


def classify(export, record, private):
    tree = set(record["tree"])
    dirs = {str(parent) for name in tree for parent in Path(name).parents}
    products = [p["target"] for p in record["products"].values()]
    product_parents = {str(parent) for t in products for parent in Path(t).parents}
    absent = ("ENOENT", "ENOTDIR")
    known = tree | dirs | {os.path.relpath(t, export) for t in product_parents if t.startswith(str(export) + "/")}
    root = str(export).rstrip("/") + "/"
    result = dict(tracked=0, product=0, runtime=0, scratch=0, probe_noise=0, external={}, flags=[])
    seen = set()
    for raw in (private / "strace.log").read_text(errors="replace").splitlines():
        match = LINE.match(raw)
        if not match:
            continue
        _, syscall, args, ret, errno = match.groups()
        for path in paths_of(syscall, args):
            path = path.encode().decode("unicode_escape") if "\\" in path else path
            full = os.path.normpath(path if path.startswith("/") else os.path.join(str(export), path))
            key = (syscall, full, errno or "")
            if key in seen:
                continue
            seen.add(key)
            writes = syscall in ("unlink", "unlinkat", "rename", "renameat", "renameat2", "mkdir", "mkdirat",
                                 "rmdir", "creat", "truncate") or ("O_WRONLY" in args or "O_RDWR" in args
                                                                  or "O_CREAT" in args)
            if full.startswith(str(private.parent)) or full in ("/", "/tmp", str(export)):
                result["scratch"] += 1
            elif full in product_parents or (full in RUNTIME_PARENTS and not errno):
                result["product" if full in product_parents else "runtime"] += 1
            elif errno in absent and Path(full).name.startswith(("<frozen ", "<string>")):
                result["probe_noise"] += 1
            elif errno in absent and os.path.dirname(full) in PATH_DIRS:
                result["runtime"] += 1
            elif full.startswith(root):
                rel = full[len(root):]
                if any(full == t or full.startswith(t.rstrip("/") + "/") for t in products):
                    result["product"] += 1
                elif rel in tree and not writes:
                    result["tracked"] += 1
                elif rel in dirs and not writes:
                    result["tracked"] += 1
                elif errno in absent and probe_parent(rel, known) and (
                        Path(rel).name in PROBE_NAMES or rel.endswith(PROBE_SUFFIXES + HEADERS)):
                    result["probe_noise"] += 1
                else:
                    result["flags"].append(dict(kind="export-untracked" if not writes else "export-write",
                                                syscall=syscall, path=rel, errno=errno or ""))
            elif any(full.startswith(t.rstrip("/") + "/") or full == t for t in products):
                result["product"] += 1
            elif (full.startswith(RUNTIME) or full in RUNTIME_DIRS or full.startswith("/usr/local/cuda")
                  or (errno in absent and full.startswith(HOME_PROBES))):
                result["runtime"] += 1
            elif any(full.startswith(prefix) for prefix in EXTERNAL.values()):
                name = next(k for k, v in EXTERNAL.items() if full.startswith(v))
                result["external"].setdefault(name, set()).add((full.replace(HOME, "$HOME"), errno or ""))
            elif errno in absent and not full.startswith(("/mnt/", HOME)) and (
                    Path(full).name in PROBE_NAMES or full.endswith(PROBE_SUFFIXES)):
                result["probe_noise"] += 1
            else:
                result["flags"].append(dict(kind="outside", syscall=syscall, path=full.replace(HOME, "$HOME"),
                                            errno=errno or ""))
    result["external"] = {k: sorted(map(list, v)) for k, v in result["external"].items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--runner", type=Path)
    args = parser.parse_args()
    export = args.export.resolve()
    record = json.loads(Path(f"{export}.export.json").read_text())
    plan = json.loads(args.plan.read_text())["runs"]
    args.scratch.mkdir()
    runs = []
    for item in plan:
        code = run(export, args.scratch, item["label"], item["targets"], item.get("hide_hf", False),
                   (args.runner or export / "scripts/tv1r2_suite.py").resolve())
        private = args.scratch / item["label"]
        report = json.loads((private / "pytest.json").read_text())
        verdict = classify(export, record, private)
        bad_reasons = sorted({p["reason"] for p in report["phases"] + report["collection_outcomes"]
                              if p["outcome"] in ("failed", "error") and any(
                                  s in p.get("reason", "") for s in ("ModuleNotFoundError", "FileNotFoundError",
                                                                     "No such file or directory"))})
        outcomes = {}
        for p in report["phases"]:
            if p["phase"] == "call" or p["outcome"] != "passed":
                outcomes[p["id"]] = (p["outcome"], p["reason"])
        runs.append(dict(item, exit=code, flags=verdict.pop("flags"), missing_input_failures=bad_reasons,
                         counts=verdict, outcomes=outcomes))
        print(item["label"], code, len(runs[-1]["flags"]), len(bad_reasons), flush=True)
    passed = all(not r["flags"] and not r["missing_input_failures"] for r in runs)
    with args.out.open("x") as file:
        json.dump(dict(export=str(export), commit=record["commit"], patch=record["patch"], passed=passed,
                       runner=str(args.runner or export / "scripts/tv1r2_suite.py"),
                       runs=runs), file, indent=2, default=list)
        file.write("\n")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
