"""Stage and run the ENG7 mixed witnesses and device suites under Amendment 3."""
import ctypes
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eng7_a04 as a04
import eng7_lines as reg

R4 = reg.ART / "r4"
HARNESS = reg.TMP / "r4/harness"
PINS = R4 / "PINS_A3.json"
SUITE_PINS = HARNESS / PINS.name
SUITE = HARNESS / "eng7_gpu_suite.py"
DRY = {"FORGE_GPU_DRY_RUN": "1", "FORGE_GPU_RUN_LOG": str(reg.TMP / "forge.log"), "CUDA_VISIBLE_DEVICES": ""}
KINDS = {"mixed", "suite"}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as receipt:
        json.dump(data, receipt, indent=2)
        receipt.write("\n")


def display(value):
    home = str(Path.home())
    return str(value).replace(home + "/", "$HOME/")


def recorded_path(value):
    return Path.home() / value.removeprefix("$HOME/") if value.startswith("$HOME/") else Path(value)


def executable(name):
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(f"executable required at staging: {name}")
    return Path(path).resolve(strict=True)


def copy_suite(pins):
    HARNESS.mkdir(parents=True, exist_ok=True)
    sources = {SUITE: reg.ROOT / "scripts/eng7_suite.py"}
    sources.update({HARNESS / f"BUILD_{arm}.json": reg.R / f"BUILD_{arm}.json" for arm in ("B", "P")})
    for dest, source in sources.items():
        data = source.read_bytes()
        if dest.exists():
            if dest.read_bytes() != data:
                raise RuntimeError(f"staged copy mismatch: {dest}")
        else:
            with dest.open("xb") as target:
                target.write(data)
    if SUITE_PINS.exists():
        if read(SUITE_PINS) != {"tools": pins}:
            raise RuntimeError(f"staged copy mismatch: {SUITE_PINS}")
    else:
        write(SUITE_PINS, {"tools": pins})
    return {str(dest): reg.sha(source) for dest, source in sources.items()}


# SystemOps GW6/GW8 (2026) supplies the real held-lease checker. A3 pins the resolved executable.
def pin():
    require_dry()
    tools = {name: executable(name) for name in ("forge-gpu-run", "forge-gpu-lease-check", "bwrap", "nice", "timeout", "ldconfig")}
    tools["python"] = Path(sys.executable).resolve(strict=True)
    cache = subprocess.check_output([str(tools["ldconfig"]), "-p"], text=True)
    cudart = next(line.split(" => ")[1] for line in cache.splitlines() if line.strip().startswith("libcudart.so.12 "))
    tools["cudart"] = Path(cudart).resolve(strict=True)
    pins = {name: dict(path=display(path), sha256=reg.sha(path)) for name, path in tools.items()}
    write(PINS, dict(tools=pins, staged=copy_suite(pins), r3_manifest_sha256=reg.sha(reg.R / "GPU_LINES.json")))


def checked_tools():
    pins = read(PINS)["tools"]
    tools = {}
    for name, row in pins.items():
        path = recorded_path(row["path"])
        if (not path.is_absolute() or not path.is_file() or
                (name != "cudart" and not os.access(path, os.X_OK)) or reg.sha(path) != row["sha256"]):
            raise RuntimeError(f"staged executable or library pin mismatch: {path}")
        tools[name] = str(path)
    return tools


def suite_copy(arm):
    pins = read(PINS)
    staged = pins["staged"]
    info = HARNESS / f"BUILD_{arm}.json"
    if (reg.sha(SUITE) != staged[str(SUITE)] or reg.sha(info) != staged[str(info)]
            or read(SUITE_PINS) != {"tools": pins["tools"]} or read(info) != reg.receipt(arm)):
        raise RuntimeError(f"staged suite or build receipt pin mismatch: {arm}")
    return info


def control(arm):
    return reg.DEVICE / arm / "gpu/positive_float32/result.json"


def mixed_result(arm, key):
    return reg.DEVICE / arm / "gpu" / f"mixed-{key}" / "result.json"


# POSIX make (IEEE Std 1003.1-2017) supplies explicit prerequisites. A3 maps line IDs to result files.
def dependencies(desc):
    arm, key, kind = desc["arms"][0], desc["operand"], desc["kind"]
    positive = "eng7-positive_float32" if arm == "P" else f"eng7-{arm}-positive_float32"
    result = {}
    if kind in {"mixed", "zero"} or (kind == "gw" and desc["expected"] != "CONTROL_DETECTED"):
        result[positive] = control(arm)
    if desc["expected"] == "MATCH_BASELINE_LEAK":
        result[f"eng7-B-mixed-{key}"] = mixed_result("B", key)
    if kind == "suite" and arm == "P":
        result["eng7-G4-B"] = reg.DEVICE / "B/G4.json"
    return result


def prerequisite(producer, path):
    try:
        result = read(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"missing prerequisite result {path} (after {producer})") from None
    if producer.endswith("-positive_float32"):
        valid = result["verdict"] == "CONTROL_DETECTED"
    elif producer == "eng7-G4-B":
        valid = result.get("complete") is True and bool(result.get("ids"))
    else:
        valid = result["verdict"] in ("BLOCKER", "NO_CONTENT_DIFFERENCE")
    if not valid:
        raise ValueError(f"invalid prerequisite result {path} (after {producer})")
    return result


def preconditions(desc):
    return {producer: prerequisite(producer, path) for producer, path in dependencies(desc).items()}


def prepare_mixed(arm, key, build):
    import numpy as np
    tree = Path(build["export"])
    w = reg.load("eng7_bound_witness", tree / "scripts/px1_witness.py")
    if key not in a04.ZERO_IDS or w.reg.MODULE != Path(build["module"]) or w.reg.PIN != build["module_sha256"]:
        raise ValueError(f"wrong A04 operand or module binding: {arm} {key}")
    w.np = np
    route, dtype = w.reg.LINES[key]
    return w, route, dtype, mixed_result(arm, key).parent


def mixed_cases():
    return [("base", a04.BASE, False), ("rerun", a04.BASE, False), ("suffix", a04.BASE, True),
            *((f"plus{k}", a04.BASE + k, False) for k in a04.LENGTHS)]


def run_mixed(line, desc, build, prior, tools):
    arm, key = desc["arms"][0], desc["operand"]
    w, route, dtype, target = prepare_mixed(arm, key, build)
    folder = reg.DEVICE / "lines" / line
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    target.mkdir(parents=True, exist_ok=False)
    folder.mkdir(parents=True, exist_ok=True)
    os.chdir(build["export"])
    os.environ.update(TC_ATTN_QTILE="0", TC_APA_SELECTIVE_PATH="0",
                      TC_APAMQ_DF_V2="0", TC_APAMQ_DF_V3="0", TC_APAMQ_DF_V4="0")
    w.tc = w.engine()
    w.memcpy = ctypes.CDLL(tools["cudart"]).cudaMemcpy
    w.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    w.memcpy.restype = ctypes.c_int
    with w.tc.no_grad():
        run = a04.mixed_workload(w, route, dtype)
        saved = {tag: w.save(target, tag, run(n, changed))["out"] for tag, n, changed in mixed_cases()}
    self_pair = w.compare(saved["base"], saved["rerun"], a04.BASE, dtype)
    content = w.compare(saved["base"], saved["suffix"], a04.CUT + 1, dtype)
    length = {k: w.compare(saved["base"], saved[f"plus{k}"], a04.BASE, dtype) for k in a04.LENGTHS}
    verdict = ("NONDETERMINISTIC" if self_pair["differing_words"] else
               "BLOCKER" if content["differing_words"] else "NO_CONTENT_DIFFERENCE")
    result = target / "result.json"
    write(result, dict(verdict=verdict, self_pair=self_pair, content=content, length=length,
                       arm=arm, line=key, mixed=True, module_sha256=w.reg.PIN, base=a04.BASE, cut=a04.CUT))
    expected = desc["expected"]
    scored = verdict in ("BLOCKER", "NO_CONTENT_DIFFERENCE")
    if expected == "MEASURE_BASELINE":
        valid = scored
    elif expected == "MATCH_BASELINE_LEAK":
        valid = scored and verdict == prior[f"eng7-B-mixed-{key}"]["verdict"]
    else:
        valid = verdict == expected
    write(folder / "receipt.json", dict(verdict=verdict, expected=expected, raw_exit=None, result=str(result),
                                       line=line, accepted=valid, builds={arm: build}))
    print(line, verdict, "accepted", valid)
    return int(not valid)


def suite_commands(arm, tools, info, probe=None):
    home = Path.home() / ".local"
    checker = tools["forge-gpu-lease-check"]
    run_dir = reg.TMP / "r3" / f"G4_device_{arm}"
    dev = ["--dev", "/dev"] if probe else ["--dev-bind", "/dev", "/dev"]
    namespace = [tools["bwrap"], "--die-with-parent", "--ro-bind", "/", "/", *dev,
                 "--tmpfs", "/mnt", "--tmpfs", "/tmp", "--bind", str(reg.TMP), str(reg.TMP), "--tmpfs", "/home"]
    for path in (home / "lib/python3.12/site-packages", home / "bin", Path(checker)):
        namespace += ["--ro-bind", str(path), str(path)]
    if probe:
        namespace += ["--ro-bind", str(probe), str(probe)]
    namespace += ["--chdir", reg.receipt(arm)["export"], "--"]
    target = [tools["python"], "-B", "-P", str(SUITE), str(info), str(run_dir), "G4", "--gpu"]
    return namespace, target


def run_suite(arm, prior, tools):
    namespace, target = suite_commands(arm, tools, suite_copy(arm))
    rc = subprocess.run(namespace + target).returncode
    if rc:
        return rc
    current = read(Path(target[5]) / "progress.json")
    (reg.DEVICE / arm).mkdir(parents=True, exist_ok=True)
    dest = reg.DEVICE / arm / "G4.json"
    dest.write_text(json.dumps(current, indent=2) + "\n")
    if arm == "P":
        base = prior["eng7-G4-B"]
        delta = {i: [base["ids"].get(i), current["ids"].get(i)] for i in base["ids"].keys() | current["ids"]
                 if base["ids"].get(i) != current["ids"].get(i)}
        same = set(base["collection_errors"]) == set(current["collection_errors"])
        (reg.DEVICE / "G4_compare.json").write_text(json.dumps(dict(delta=delta, collection_same=same), indent=2))
        return int(bool(delta) or not same)
    return 0


def step(line):
    desc = reg.lines()[line]
    if desc["kind"] not in KINDS:
        raise ValueError(f"not an A3 line: {line}")
    tools = checked_tools()
    subprocess.run([tools["python"], tools["forge-gpu-lease-check"], "--require-held"], check=True)
    prior = preconditions(desc)
    arm = desc["arms"][0]
    build = reg.check(arm)
    if desc["kind"] == "suite":
        return run_suite(arm, prior, tools)
    return run_mixed(line, desc, build, prior, tools)


def command(line, tools):
    return [tools["python"], tools["forge-gpu-run"], "--min", "30", "--max", "540", "--label", line, "--",
            tools["timeout"], "500", tools["nice"], "-n", "19", tools["python"], "-B", "-P", str(Path(__file__).resolve()), "step", line]


def disks():
    while shutil.disk_usage(reg.ROOT).free < 20 * 10**9:
        if shutil.disk_usage(reg.TMP).free < 20 * 10**9:
            raise RuntimeError("staged /tmp floor")
        time.sleep(10)
    if shutil.disk_usage(reg.TMP).free < 20 * 10**9:
        raise RuntimeError("staged /tmp floor")


def require_dry():
    if any(os.environ.get(k) != v for k, v in DRY.items()):
        raise RuntimeError("registered dry environment required")


def launch(line, desc):
    if Path.cwd() != reg.ROOT or desc["kind"] not in KINDS:
        raise RuntimeError("wrong line or cwd")
    tools = checked_tools()
    try:
        preconditions(desc)
    except FileNotFoundError as exc:
        print(f"pre-lease refusal: {exc}", file=sys.stderr)
        if any(os.environ.get(k) != v for k, v in DRY.items()):
            return 1
    reg.check(desc["arms"][0])
    if desc["kind"] == "suite":
        suite_copy(desc["arms"][0])
    disks()
    env = os.environ.copy()
    env.update(TMPDIR=str(reg.TMP), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", TC_APA_SP="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    return subprocess.run(command(line, tools), env=env).returncode


def entry(line, tools):
    return [tools["timeout"], "570", tools["nice"], "-n", "19", tools["python"], "-B", "-P",
            "scripts/eng7_a3.py", "run", line]


def stage():
    require_dry()
    if (R4 / "GPU_LINES.json").exists():
        raise FileExistsError(R4 / "GPU_LINES.json")
    tools = checked_tools()
    old_path = reg.R / "GPU_LINES.json"
    if reg.sha(old_path) != read(PINS)["r3_manifest_sha256"]:
        raise RuntimeError("round-3 manifest pin mismatch")
    old = read(old_path)
    declared = reg.lines()
    rows = []
    rerun = []
    for row in old["lines"]:
        line = row["line"]
        desc = declared[line]
        if any(row[k] != v for k, v in desc.items()):
            raise RuntimeError(f"round-3 registration drift: {line}")
        row = dict(row, after=list(dependencies(desc)))
        if row["kind"] in KINDS:
            argv = entry(line, tools)
            p = subprocess.run(argv, capture_output=True, text=True)
            row.update(command=shlex.join(argv), leased_command=display(shlex.join(command(line, tools))),
                       dry_run_exit=p.returncode, stdout=display(p.stdout), stderr=display(p.stderr))
            rerun.append(line)
        rows.append(row)
    write(R4 / "GPU_LINES.json", dict(old, lines=rows, restaged=rerun,
                                     previous_manifest="artifacts/eng7/r3/GPU_LINES.json"))
    print(len(rerun), "restaged;", sum(r["dry_run_exit"] == 78 for r in rows if r["line"] in rerun), "dry exit 78")
    return int(any(r["dry_run_exit"] != 78 for r in rows if r["line"] in rerun))


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "pin":
        pin()
    elif action == "stage":
        sys.exit(stage())
    elif action == "step" and len(args) == 1:
        sys.exit(step(args[0]))
    elif action == "run" and len(args) == 1:
        sys.exit(launch(args[0], reg.lines()[args[0]]))
    else:
        sys.exit("usage: eng7_a3.py pin|stage|step LINE|run LINE")
