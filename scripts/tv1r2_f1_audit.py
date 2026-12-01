"""Trace every file-path system call of pytest runs on an export and classify each path."""

import argparse
import ast
import json
import os
from pathlib import Path
import re
from itertools import chain
import subprocess
import sys


NONPACKED = ".tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
HOME = str(Path.home())
RUNTIME = ("/usr/", "/lib/", "/lib64/", "/etc/ld.so", "/etc/ssl/", "/etc/nvidia/", "/etc/localtime", "/proc/", "/sys/", "/dev/", "/run/", "/var/lib/", "/opt/",
           HOME + "/.local/lib/python3", HOME + "/.local/bin/", "/bin/", "/sbin/")
RUNTIME_DIRS = {"/usr", "/etc", "/lib", "/lib64", "/proc", "/sys", "/dev", "/run", "/bin", "/sbin", "/var"}
HOME_PROBES = (HOME + "/.terminfo", HOME + "/.inputrc", HOME + "/.nv/")
PATH_DIRS = {d.rstrip("/") for d in os.environ.get("PATH", "").split(":") if d}
HEADERS = (".h", ".hpp", ".cuh", ".hh")
RUNTIME_PARENTS = {str(parent) for prefix in RUNTIME for parent in Path(prefix).parents}
EXTERNAL = {"huggingface": HOME + "/.cache/huggingface", "voice": "/mnt/ForgeRealm/Project-Voice/artifacts/p1t/fixtures"}
PROBE_NAMES = {"pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml", "tox.ini", "setup.cfg",
               "pyproject.toml", "conftest.py", "pyvenv.cfg", "history", "__init__.py", "__pycache__"}
PROBE_SUFFIXES = (".cpython-312-x86_64-linux-gnu.so", ".abi3.so", ".so", ".py", ".pyc", ".pth", "/lib")
LINE = re.compile(r'^(\d+)\s+(\w+)\((.*)\)\s+=\s+(-?\d+|\?)(?:<[^>]*>)?(?:\s+(\w+))?')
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
               APA_P1F1_NON_PACKED_MODULE=str(export / NONPACKED))
    command = (["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(private),
                str(private)] + binds + ["--chdir", str(export), "strace", "-f", "-qq", "-e", "trace=%file,%process,fchdir", "-yy", "-s", "65535",
                "-e", "signal=none", "-o", str(trace), sys.executable, "-B", "-P",
                str(runner), "--out", str(out), "--basetemp", str(private / "bt")]
               + targets)
    with (private / "pytest.log").open("xb") as stream:
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1700)
    return process.returncode


# Prior art: strace (1991), Linux openat (2006) and CLONE_FS (1995); F2 joins calls by task.
def operations(lines, flags):
    pending = {}
    events = []
    for raw in lines:
        split = re.fullmatch(r"(\d+)\s+(\w+)\((.*)\s*<unfinished \.\.\.>", raw)
        resumed = re.fullmatch(r"(\d+)\s+<\.\.\. (\w+) resumed>(.*)", raw)
        if split:
            pid, name, first = split.groups()
            if pid in pending:
                flags.append(dict(kind="unfinished", record=pending[pid][2]))
            pending[pid] = len(events), name, raw
            events.append(None)
        elif resumed:
            pid, name, tail = resumed.groups()
            previous = pending.pop(pid, None)
            if previous is None or previous[1] != name:
                flags.append(dict(kind="unmatched-resume", record=raw))
                continue
            index, _, first = previous
            events[index] = first.split("<unfinished ...>")[0].rstrip() + tail
        elif raw.strip() and not re.fullmatch(r"\d+\s+(?:\+\+\+.*\+\+\+|---.*---)", raw):
            events.append(raw)
    flags.extend(dict(kind="unfinished", record=row[2]) for row in pending.values())
    return (row for row in events if row is not None)


def resolved_paths(raw, cwd, flags):
    match = LINE.match(raw)
    if not match:
        flags.append(dict(kind="unparsed", record=raw))
        return []
    pid, call, args, ret, errno = match.groups()
    state = cwd.get(pid)
    if call in ("fork", "vfork", "clone", "clone3"):
        if ret.isdigit() and int(ret) > 0 and state is not None:
            cwd[ret] = state if "CLONE_FS" in args else state.copy()
        return []
    if call in ("exit", "exit_group", "wait4", "waitid", "kill", "tgkill"):
        return []
    if call == "fchdir":
        fd = re.fullmatch(r"\d+<(/[^>]*)>", args)
        if ret == "0":
            if not fd or state is None:
                flags.append(dict(kind="unresolved-fchdir", record=raw))
            if state is not None:
                state[0] = fd[1] if fd else None
        return []
    single = {"open", "openat", "openat2", "creat", "stat", "lstat", "statx", "newfstatat", "access",
              "faccessat", "faccessat2", "readlink", "readlinkat", "execve", "execveat", "chdir", "mkdir",
              "mkdirat", "rmdir", "unlink", "unlinkat", "chmod", "fchmodat", "chown", "lchown", "fchownat",
              "truncate", "utime", "utimes", "utimensat", "statfs", "getxattr", "lgetxattr", "listxattr",
              "llistxattr", "mknod", "mknodat", "chroot", "getcwd"}
    multiple = {"link", "linkat", "rename", "renameat", "renameat2", "symlink", "symlinkat"}
    if call not in single | multiple or ret == "?":
        flags.append(dict(kind="unresolved-call", record=raw))
        return []
    names = list(QUOTED.finditer(args))
    indices = [0, 1] if call in ("link", "rename", "linkat", "renameat", "renameat2") else [0]
    if call in ("symlink", "symlinkat"):
        indices = [1]
    found = []
    for i in indices:
        if i >= len(names):
            flags.append(dict(kind="unresolved-path", record=raw))
            break
        token = names[i]
        try:
            path = os.fsdecode(ast.literal_eval("b" + token.group()))
        except (ValueError, SyntaxError):
            flags.append(dict(kind="unresolved-string", record=raw))
            continue
        prefix = args[:token.start()].rstrip()
        descriptor = re.search(r"(?:^|, )(-?\d+|AT_FDCWD)(?:<([^>]+)>)?,\s*$", prefix)
        base = state[0] if state else None
        if descriptor:
            number, target = descriptor.groups()
            if target:
                base = target if target.startswith("/") else None
            elif number != "AT_FDCWD":
                base = None
        if args[token.end():].startswith("...") or (not os.path.isabs(path) and not base):
            flags.append(dict(kind="unresolved-base", record=raw))
            continue
        full = os.path.normpath(path if os.path.isabs(path) else os.path.join(base, path))
        if call == "chdir" and ret == "0":
            cwd.setdefault(pid, [None])[0] = os.path.realpath(full)
        found.append((call, args, full, errno if ret == "-1" else None))
    return found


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
    cwd = {}
    lines = (private / "strace.log").read_text(errors="replace").splitlines()
    if not lines:
        result["flags"].append(dict(kind="empty-trace"))
    for raw in operations(lines, result["flags"]):
        if not cwd and re.match(r"^\d+\s", raw):
            cwd[raw.split()[0]] = [str(export)]
        paths = resolved_paths(raw, cwd, result["flags"])
        resolved = [(call, args, os.path.realpath(path), errno) for call, args, path, errno in paths
                    if not errno and call not in ("readlink", "readlinkat", "lstat")]
        for syscall, args, full, errno in chain(paths, resolved):
            key = (syscall, full, errno or "")
            if key in seen:
                continue
            seen.add(key)
            writes = syscall in ("unlink", "unlinkat", "rename", "renameat", "renameat2", "mkdir", "mkdirat",
                                 "rmdir", "creat", "truncate") or ("O_WRONLY" in args or "O_RDWR" in args
                                                                  or "O_CREAT" in args)
            if (full == str(private) or full.startswith(str(private) + "/")) or full in ("/", "/tmp", str(export)):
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
            elif any(full == prefix.rstrip("/") or full.startswith(prefix.rstrip("/") + "/") for prefix in EXTERNAL.values()):
                name = next(k for k, v in EXTERNAL.items() if full == v.rstrip("/") or full.startswith(v.rstrip("/") + "/"))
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
    required = {r["id"]: "Skipped: " + r["skip_reason"] for r in json.loads(
        (export / "artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json").read_text())
                if r.get("skip_reason", "").startswith("external pinned fixture absent:")}
    expected_plan = json.loads((export / "artifacts/tv1r2/f1/G2_PLAN_F1.json").read_text())["runs"]
    runs = []
    observed = {}
    runner = export / "scripts/tv1r2_suite.py"
    if args.runner and args.runner.resolve() != runner:
        raise SystemExit("audit runner differs from export")
    for item in plan:
        code = run(export, args.scratch, item["label"], item["targets"], item.get("hide_hf", False),
                   (args.runner or export / "scripts/tv1r2_suite.py").resolve())
        private = args.scratch / item["label"]
        if not (private / "pytest.json").is_file() or not (private / "strace.log").is_file():
            runs.append(dict(item, exit=code, flags=[dict(kind="missing-run-evidence",
                             log=(private / "pytest.log").read_text()[-1800:])], outcomes={}))
            continue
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
        collected = set(report["collected"])
        errors = [p for p in report["collection_outcomes"] if p["outcome"] == "failed"]
        flags = verdict.pop("flags")
        phase_map = {}
        for phase in report["phases"]:
            node = phase["id"]
            states = phase_map.setdefault(node, {})
            if phase["phase"] in states:
                flags.append(dict(kind="duplicate-phase", id=node, phase=phase["phase"]))
            states[phase["phase"]] = phase["outcome"]
        for node, states in phase_map.items():
            expected = {"setup", "teardown", "call"} if states.get("setup") == "passed" else {"setup", "teardown"}
            if set(states) != expected:
                flags.append(dict(kind="incomplete-phases", id=node, phases=states))
        if not report["collection_finished"] or errors or code not in (0, 1) or set(outcomes) != collected:
            flags.append(dict(kind="incomplete-run", errors=errors, missing=sorted(collected-outcomes.keys())))
        for target in item["targets"]:
            if not any(n == target or n.startswith(target + "::") for n in outcomes):
                flags.append(dict(kind="no-outcomes", target=target))
        if item.get("hide_hf"):
            observed.update(outcomes)
        runs.append(dict(item, exit=code, collected=sorted(collected), flags=flags, missing_input_failures=bad_reasons,
                         counts=verdict, outcomes=outcomes))
        print(item["label"], code, len(runs[-1]["flags"]), len(bad_reasons), flush=True)
    missing_skips = [node for node, reason in required.items() if observed.get(node) != ("skipped", reason)]
    passed = bool(runs) and plan == expected_plan and not missing_skips and all(
        not r["flags"] and not r.get("missing_input_failures") for r in runs)
    with args.out.open("x") as file:
        json.dump(dict(export=str(export), commit=record["commit"], patch=record["patch"], passed=passed,
                       runner=str(args.runner or export / "scripts/tv1r2_suite.py"),
                       missing_skips=missing_skips, plan_matches=plan == expected_plan, runs=runs), file, indent=2, default=list)
        file.write("\n")
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
