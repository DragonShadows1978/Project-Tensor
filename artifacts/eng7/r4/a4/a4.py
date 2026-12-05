"""Stage and run registered ENG7 A4 lines and CPU gates."""
from collections import Counter
import difflib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_a4 import ART, ROOT, OLD, SCRATCH, ARMS, REFINE, NVCC, dump
import eng7_a3 as a3
import eng7_lines as reg
import eng7_step as historical_step

DEVICE = ART / "device"
HARNESS = SCRATCH / "harness"
HIST_DEVICE = OLD / "device"
SUITE = HARNESS / "eng7_gpu_suite.py"
DRY = a3.DRY
TOOLS = ("forge-gpu-run", "forge-gpu-lease-check", "timeout", "nice", "bwrap")
SB2 = ("gemm", "gemm-cached", "gemm-nonfinite", "queue", "queue-key", "gemm-dense")
CUS = Path("/usr/local/cuda-12.6/targets/x86_64-linux/lib")
STEP = Path(__file__).relative_to(ROOT)


def mark(path):
    return a3.display(path)


def pins():
    p = a3.read(ART / "PINS_A4.json")
    tools = {}
    for name, row in p["tools"].items():
        path = a3.recorded_path(row["path"])
        if not path.is_file() or reg.sha(path) != row["sha256"]:
            raise ValueError(f"staging pin drift: {path}")
        tools[name] = str(path)
    return tools


def receipt(arm):
    return a3.read(ART / f"BUILD_{arm}.json")


def check(arm):
    rec = receipt(arm)
    tree, module = Path(rec["export"]), Path(rec["module"])
    bindings = a3.read(ART / "WITNESS_BINDINGS.json")[arm]
    if reg.sha(module) != rec["module_sha256"] or reg.sha(tree / "scripts/px1_lines.py") != bindings["registry_sha256"]:
        raise ValueError(f"pre-lease module/registry pin mismatch: {arm}")
    if reg.sha(tree / "scripts/px1_witness.py") != reg.WITNESS:
        raise ValueError(f"pre-lease witness pin mismatch: {arm}")
    if any(reg.sha(tree / path) != digest for path, digest in rec["sources"].items()):
        raise ValueError(f"export source drift: {arm}")
    if arm != "B" and reg.sha(ART / f"{arm}.patch") != rec["patch_sha256"]:
        raise ValueError(f"patch drift: {arm}")
    return rec


def command_receipt(name, cmd, paths):
    with (ART / f"{name}.log").open("x") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return dict(command=cmd, sha256={str(path): reg.sha(path) for path in paths})


def pin():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("hidden CUDA devices required")
    HARNESS.mkdir(parents=True)
    tools = {name: a3.executable(name) for name in TOOLS}
    tools["python"] = Path(sys.executable).resolve(strict=True)
    for name, filename in (("cudart", "libcudart.so.12"), ("cublas", "libcublas.so.12")):
        tools[name] = (CUS / filename).resolve(strict=True)
    tool_pins = {k: dict(path=mark(v), sha256=reg.sha(v)) for k, v in tools.items()}
    dump(HARNESS / "PINS_A3.json", {"tools": tool_pins})
    shutil.copyfile(ROOT / "scripts/eng7_suite.py", SUITE)
    for arm in ("B", "P", "M01", "M04"):
        shutil.copyfile(ART / f"BUILD_{arm}.json", HARNESS / f"BUILD_{arm}.json")
    bindings = {}
    old_reg = (reg.SEALED / "px1_lines.py").read_text()
    if reg.sha(reg.SEALED / "px1_lines.py") != reg.REGISTRY or reg.sha(reg.SEALED / "px1_witness.py") != reg.WITNESS:
        raise ValueError("sealed PX1 witness drift")
    for arm in ("B", *ARMS):
        rec = receipt(arm)
        tree, module = Path(rec["export"]), Path(rec["module"])
        location = tree / "scripts"
        location.mkdir(exist_ok=True)
        bound = old_reg.replace('PACKAGE = Path("/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda")',
                                f'PACKAGE = Path("{module.parent}")').replace(
                                    "bd0070a47c0f86902317538e37ffcfbea746513b797388b7d668b45c98504740", rec["module_sha256"])
        if arm != "B":
            with (location / "px1_lines.py").open("x") as dest:
                dest.write(bound)
            shutil.copyfile(reg.SEALED / "px1_witness.py", location / "px1_witness.py")
            (DEVICE / arm).mkdir(parents=True, exist_ok=True)
            (tree / "artifacts").mkdir(exist_ok=True)
            (tree / "artifacts/px1").symlink_to(DEVICE / arm, target_is_directory=True)
        if (location / "px1_lines.py").read_text() != bound or reg.sha(location / "px1_witness.py") != reg.WITNESS:
            raise ValueError(f"witness binding differs from exact pin edit: {arm}")
        bindings[arm] = dict(registry_sha256=reg.sha(location / "px1_lines.py"), witness_sha256=reg.WITNESS,
                             diff="".join(difflib.unified_diff(old_reg.splitlines(True), bound.splitlines(True),
                                                              "sealed/px1_lines.py", "bound/px1_lines.py")))
    dump(ART / "WITNESS_BINDINGS.json", bindings)
    tree = Path(receipt("P")["export"])
    table = tree / "artifacts/apa_sp2/e_q_table.json"
    table_source = tree / "artifacts/_lead_copies/apa_sp2/e_q_table.json"
    if reg.sha(table_source) != table.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("dense-public suite operand mismatch")
    shutil.copyfile(table_source, table)
    dump(ART / "PINS_A4.json", dict(tools=tool_pins,
         files={str(path): reg.sha(path) for path in (SUITE, HARNESS / "PINS_A3.json", table,
             ROOT / "scripts/eng7_a3.py", ROOT / "scripts/eng7_step.py", ROOT / "scripts/eng7_a04.py",
             ART / "a4.py", ART / "build_a4.py", ART / "witnesses.py", ART / "paired.py",
             ART / "host_checks.py", ART / "WITNESS_BINDINGS.json")},
         a3_manifest_sha256=reg.sha(ART.parent / "GPU_LINES.json")))


def compile_witnesses():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only compilation")
    compiler = str(a3.executable("g++"))
    host = SCRATCH / "refine_host.so"
    host_source = ART / "refine_host.cpp"
    records = {"host": command_receipt("build_refine_host", [compiler, "-O3", "-std=c++20", "-shared", "-fPIC",
                    "-ffp-contract=off", "-fno-fast-math", str(host_source), "-o", str(host)],
                    [host_source, host])}
    source = ART / "refine_probe.cu"
    for arm in ("P", "M05R"):
        header = Path(receipt(arm)["export"]) / REFINE
        out = SCRATCH / f"refine_probe_{arm}.so"
        cmd = [NVCC, "-std=c++17", "-O3", "-arch=sm_89", "-shared", "-Xcompiler=-fPIC",
               "--cudart=shared", "-I", str(header.parent), str(source), "-L", str(CUS), "-lcublas",
               "-Xlinker=-rpath", "-Xlinker=" + str(CUS), "-o", str(out)]
        records[arm] = command_receipt(f"build_refine_probe_{arm}", cmd, [source, header, out])
    dump(ART / "BUILD_WITNESSES.json", records)


def witness_pins(kind, arm):
    needed = []
    if kind in ("w1_kernel", "w2", "w3"):
        needed.append(arm)
    if kind == "w2":
        needed.append("host")
    records = a3.read(ART / "BUILD_WITNESSES.json")
    for key in needed:
        for path, digest in records[key]["sha256"].items():
            if reg.sha(Path(path)) != digest:
                raise ValueError("witness build drift: " + path)


def lines():
    old = a3.read(ART.parent / "GPU_LINES.json")
    cases = {}
    for row in old["lines"]:
        line, kind, operand = (row[key] for key in ("line", "kind", "operand"))
        route = operand.rsplit("_", 1)[0]
        mutants = any(arm.startswith("M") for arm in row["arms"])
        if not (line == "eng7-positive_float32" or kind == "suite" or mutants or route in SB2):
            continue
        desc = {k: row[k] for k in ("kind", "arms", "operand", "expected")}
        desc["prior_line"] = line
        if kind == "g2":
            desc["kind"] = "g2_sparse" if route == "gemm" else "g2_dense"
            desc["expected"] = "BELOW_CAP_BAR" if route == "gemm" else "BITWISE_EQUAL"
        if kind == "cost":
            desc["kind"] = "cost_px1"
        cases[line.replace("eng7-", "eng7-a4-", 1)] = desc
    for route in SB2:
        if "eng7-a4-cost-" + route + "_bfloat16" not in cases:
            cases["eng7-a4-cost-" + route + "_bfloat16"] = dict(kind="cost_px1", arms=["B", "P"],
                     operand=route + "_bfloat16", expected="MEASURE")
    for tag in ("2", "3"):
        cases["eng7-a4-cost-gemm-z" + tag] = dict(kind="cost_review", arms=["B", "P"], operand=tag, expected="MEASURE")
    for name, kind, arm, outcome in (
        ("W1-engine", "w1_engine", "P", "PLACEMENT_INVARIANT"),
        ("W1-kernel", "w1_kernel", "P", "PLACEMENT_INVARIANT"),
        ("W2", "w2", "P", "PASS"),
        ("W3", "w3", "P", "PASS"),
        ("M05R-W1-kernel", "w1_kernel", "M05R", "PLACEMENT_DEPENDENT"),
    ):
        cases["eng7-a4-" + name] = dict(kind=kind, arms=[arm], operand="D64-D96-D128", expected=outcome)
    return cases


def dependencies(desc):
    kind, arm = desc["kind"], desc["arms"][0]
    if kind == "suite":
        return ({"eng7-a4-G4-B": DEVICE / "B/G4.json"} if arm == "P" else {})
    if kind == "mixed" or kind == "gw" and desc["expected"] != "CONTROL_DETECTED":
        prefix = "eng7-a4-" + ("" if arm == "P" else arm + "-")
        deps = {prefix + "positive_float32": DEVICE / arm / "gpu/positive_float32/result.json"}
        if kind == "mixed":
            operand = desc["operand"]
            deps["eng7-B-mixed-" + operand] = HIST_DEVICE / "B/gpu" / ("mixed-" + operand) / "result.json"
        return deps
    return {}


def load_dependencies(desc):
    return {key: a3.prerequisite("eng7-G4-B" if key == "eng7-a4-G4-B" else key, path)
            for key, path in dependencies(desc).items()}


def run_env(tools=None):
    env = os.environ.copy()
    env.update(TMPDIR=str(reg.TMP), TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    if tools:
        checker_dir = str(Path(tools["forge-gpu-lease-check"]).parent)
        env["PATH"] = os.pathsep.join([checker_dir, env.get("PATH", os.defpath)])
    return env


def lease(tools):
    resolve = a3.executable("forge-gpu-lease-check")
    if str(resolve) != tools["forge-gpu-lease-check"]:
        raise ValueError("PX1 nested lease checker does not resolve to its staging pin")
    subprocess.run([tools["python"], str(resolve), "--require-held"], check=True)


def dispatch(line, tools):
    return [tools["python"], tools["forge-gpu-run"], "--min", "30", "--max", "540", "--label", line, "--",
            tools["timeout"], "500", tools["nice"], "-n", "19", tools["python"], "-B", "-P",
            str(ROOT / STEP), "step", line]


def run(line):
    if Path.cwd() != ROOT:
        raise ValueError("launch from the worktree root")
    desc, tools = lines()[line], pins()
    pinned = a3.read(ART / "PINS_A4.json")
    if reg.sha(ART.parent / "GPU_LINES.json") != pinned["a3_manifest_sha256"]:
        raise ValueError("A3 manifest drift")
    for path, digest in pinned["files"].items():
        if reg.sha(Path(path)) != digest:
            raise ValueError("staged harness drift: " + path)
    for arm in desc["arms"]:
        check(arm)
    witness_pins(desc["kind"], desc["arms"][0])
    try:
        load_dependencies(desc)
    except FileNotFoundError as exc:
        print(f"pre-lease refusal: {exc}", file=sys.stderr)
        if any(os.environ.get(key) != value for key, value in DRY.items()):
            return 1
    a3.disks()
    return subprocess.run(dispatch(line, tools), env=run_env(tools)).returncode


def destination(line, desc):
    arm, kind, key = desc["arms"][0], desc["kind"], desc["operand"]
    if kind == "suite":
        return DEVICE / arm / "G4.json"
    if kind == "gw":
        return DEVICE / arm / "gpu" / key / "result.json"
    if kind == "mixed":
        return DEVICE / arm / "gpu" / ("mixed-" + key) / "result.json"
    return DEVICE / "lines" / line / "receipt.json"


def stage():
    a3.require_dry()
    tools = pins()
    rows = []
    for line, desc in lines().items():
        entry = [tools["timeout"], "570", tools["nice"], "-n", "19", tools["python"], "-B", "-P", str(STEP), "run", line]
        p = subprocess.run(entry, capture_output=True, text=True, env=run_env(tools))
        deps = dependencies(desc)
        rows.append(dict(line=line, **desc, after=list(deps), after_files={k: str(v) for k, v in deps.items()},
                         result=str(destination(line, desc)), command=shlex.join(entry),
                         leased_command=mark(shlex.join(dispatch(line, tools))), dry_run_exit=p.returncode,
                         stdout=mark(p.stdout), stderr=mark(p.stderr)))
    dump(ART / "GPU_LINES_A4.json", dict(cwd=str(ROOT), env=DRY, lines=rows,
         builds={arm: receipt(arm) for arm in ("B", *ARMS)}))
    print(len(rows), "staged;", sum(row["dry_run_exit"] == 78 for row in rows), "exit 78")
    return int(any(row["dry_run_exit"] != 78 for row in rows))


def suite_argv(arm, gate, gpu, tools):
    rec = receipt(arm)
    info = HARNESS / f"BUILD_{arm}.json"
    if not info.exists() and not gpu:  # L160 fresh archive receipt.
        shutil.copyfile(ART / info.name, info)
    if a3.read(info) != rec:
        raise ValueError(f"suite receipt drift: {arm}")
    out = SCRATCH / f"{gate}_{'device' if gpu else 'cpu'}_{arm}"
    dev = ["--dev-bind", "/dev", "/dev"] if gpu else ["--dev", "/dev"]
    namespace = [tools["bwrap"], "--die-with-parent", "--ro-bind", "/", "/", *dev,
                 "--tmpfs", "/mnt", "--tmpfs", "/tmp", "--bind", str(reg.TMP), str(reg.TMP), "--tmpfs", "/home"]
    home = Path.home() / ".local"
    for path in (home / "lib/python3.12/site-packages", home / "bin", Path(tools["forge-gpu-lease-check"])):
        namespace += ["--ro-bind", str(path), str(path)]
    return out, namespace + ["--chdir", rec["export"], "--", tools["python"], "-B", "-P",
                             str(SUITE), str(info), str(out), gate, *(["--gpu"] if gpu else [])]


def parity(base, current):
    delta = {i: [base["ids"].get(i), current["ids"].get(i)] for i in sorted(base["ids"].keys() | current["ids"].keys())
             if base["ids"].get(i) != current["ids"].get(i)}
    ok = not delta and set(base["collection_errors"]) == set(current["collection_errors"]) and bool(current["ids"])
    return dict(verdict="PASS" if ok else "FAIL", delta=delta,
                collection_errors={k: sorted(rec["collection_errors"]) for k, rec in (("B", base), ("P", current))},
                counts={k: Counter(rec["ids"].values()) for k, rec in (("B", base), ("P", current))})


def cpu(arm, gate):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU-only gate")
    tools = pins()
    out, cmd = suite_argv(arm, gate, False, tools)
    with out.with_suffix(".log").open("xb") as log:
        code = subprocess.run(cmd, env=run_env(tools), stdout=log, stderr=subprocess.STDOUT).returncode
    if not (out / "outcomes.json").is_file():
        print(out.with_suffix(".log").read_text()[-4000:])
        return code or 1
    data = json.loads(mark((out / "outcomes.json").read_text()))
    data.update(command=mark(shlex.join(cmd)), command_exit=code, suite_sha256=reg.sha(SUITE),
                log_sha256=reg.sha(out.with_suffix(".log")))
    dump(ART / f"{gate}_{arm}_CPU.json", data)
    print(arm, gate, code, dict(Counter(data["ids"].values())), flush=True)
    if gate == "G4":
        base = a3.read(OLD / "G4_B_CPU.json")
        result = parity(base, data)
        result.update(baseline_sha256=reg.sha(OLD / "G4_B_CPU.json"), source_drift=data["source_drift"],
                      pytest_exit=data["pytest_exit"])
        dump(ART / f"G4_{arm}_CPU_COMPARE.json", result)
        print(result, flush=True)
        return int(code != 0 or result["verdict"] != "PASS" or bool(data["source_drift"]))
    if arm in ("M01", "M04"):
        return int(code != 1 or list(data["ids"].values()).count("failed") != (4 if arm == "M01" else 6))
    return code


def step_suite(arm, prior, tools):
    out, cmd = suite_argv(arm, "G4", True, tools)
    code = subprocess.run(cmd).returncode
    if code:
        return code
    data = a3.read(out / "progress.json")
    dest = DEVICE / arm / "G4.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dump(dest, data)
    if arm == "P":
        result = parity(prior["eng7-a4-G4-B"], data)
        dump(DEVICE / "G4_COMPARE.json", result)
        return int(result["verdict"] != "PASS")
    return 0


def px1(arm):
    # Reuse the sealed workload entry with the export's two binding substitutions.
    reg.check = check
    return historical_step.setup(arm, "gemm_bfloat16")


def step_gw(line, desc, tools):
    arm, key = desc["arms"][0], desc["operand"]
    tree = Path(receipt(arm)["export"])
    if a3.executable("forge-gpu-lease-check") != Path(tools["forge-gpu-lease-check"]):
        raise ValueError("wrong nested lease checker")
    os.chdir(tree)
    w = reg.load("a4_bound_witness", tree / "scripts/px1_witness.py")
    sys.argv = [str(tree / "scripts/px1_witness.py"), key]
    raw_exit = w.main()
    result = destination(line, desc)
    verdict = a3.read(result)["verdict"]
    return dict(verdict=verdict, raw_exit=raw_exit, result=str(result))


def step(line):
    desc, tools = lines()[line], pins()
    lease(tools)
    prior = load_dependencies(desc)
    arm, kind = desc["arms"][0], desc["kind"]
    builds = {name: check(name) for name in desc["arms"]}
    witness_pins(kind, arm)
    if kind == "suite":
        return step_suite(arm, prior, tools)
    if kind == "mixed":
        reg.DEVICE = DEVICE
        return a3.run_mixed(line, desc, builds[arm], prior, tools)
    folder = DEVICE / "lines" / line
    folder.mkdir(parents=True, exist_ok=False)
    if kind == "gw":
        result = step_gw(line, desc, tools)
    elif kind in ("w1_engine", "w1_kernel", "w2", "w3"):
        import ctypes
        import witnesses as witness
        if kind == "w1_engine":
            w = px1(arm)
            with w.tc.no_grad():
                result = witness.w1_engine(w)
        else:
            probe = witness.extension(SCRATCH / f"refine_probe_{arm}.so")
            host = ctypes.CDLL(str(SCRATCH / "refine_host.so")) if kind == "w2" else None
            result = witness.kernel(kind, ctypes.CDLL(tools["cudart"]), probe, host)
    else:
        from paired import paired
        result = paired(line, desc, folder, tools)
    passed = result["verdict"] == desc["expected"]
    dump(folder / "receipt.json", dict(result, line=line, builds=builds, accepted=passed))
    print(line, result["verdict"], "accepted", passed, flush=True)
    return int(not passed)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "host":
        from host_checks import main
        sys.exit(main(*args))
    if action == "sample":
        from paired import sample
        tools = pins()
        lease(tools)
        sys.exit(sample(*args))
    sys.exit(dict(pin=pin, compile=compile_witnesses, stage=stage, run=run, step=step, cpu=cpu)[action](*args))
