"""Stage, run and compare the TV1 F1 GPU suite lines on clean exports."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/tv1r2"
STEP = "scripts/tv1r2_f1_gpu.py"
BEFORE_COMMIT = "7a21f68e"
NONPACKED = "/tmp/tv1r2f1_products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with open(path, "x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def sha(text):
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", text], capture_output=True, text=True,
                          check=True).stdout.strip()


def exports(plan):
    after = f"/tmp/tv1r2f1_export_{plan['commit'][:12]}"
    if plan["patch"]:
        after += f"_p{plan['patch_sha256'][:12]}"
    return dict(before=Path(f"/tmp/tv1r2f1_export_{plan['before_commit'][:12]}"), after=Path(after))


def ensure_exports(plan):
    maker = load("tv1r2_f1_export")
    paths = exports(plan)
    for arm, commit, patch in (("before", plan["before_commit"], None), ("after", plan["commit"], plan["patch"])):
        if not paths[arm].exists():
            maker.make(commit, paths[arm], str(ROOT / patch) if patch else None, arm)
        check_export(plan, paths[arm], arm)
    return paths


def check_export(plan, path, arm):
    record = read(f"{path}.export.json")
    commit = plan["before_commit"] if arm == "before" else plan["commit"]
    if record["commit"] != commit:
        raise SystemExit(f"TV1R2F1 export commit mismatch {path}")
    if arm == "after" and (record["patch"] or {}).get("sha256") != (plan["patch_sha256"] or None):
        raise SystemExit(f"TV1R2F1 export patch mismatch {path}")
    maker = load("tv1r2_f1_export")
    for name, product in record["products"].items():
        if maker.digest(product["target"]) != product["sha256"]:
            raise SystemExit(f"TV1R2F1 product SHA-256 mismatch {name} {product['target']}")


def forge(line, plan_path):
    return ["forge-gpu-run", "--min", "480", "--max", "540", "--label", f"tv1r2-{line}", "--",
            "timeout", "500s", "python3", "-B", "-P", STEP, "--plan", plan_path, "step", line]


def directory(line):
    return ART / "gpu" / line


# Prior art: Project-Tensor ENG5-S (2026) leased GPU line wrapper with a pre-lease SHA check.
def stage(args):
    old = read(ART / "GPU_PLAN.json")
    commit = sha(args.commit)
    patch_sha = load("tv1r2_f1_export").digest(ROOT / args.patch) if args.patch else None
    lines = {}
    for name, shard in old["lines"].items():
        lines["f1-" + name] = dict(arm=shard["arm"], files=shard["files"])
    plan = dict(commit=commit, before_commit=sha(BEFORE_COMMIT), patch=args.patch, patch_sha256=patch_sha,
                lines=lines, intended="artifacts/tv1r2/f1/INTENDED_CHANGES_F1.json")
    plan_path = Path(args.plan)
    write(ROOT / plan_path, plan)
    paths = ensure_exports(plan)
    rows = []
    log = os.environ.get("FORGE_GPU_RUN_LOG", "/tmp/tv1r2f1_scratch/forge-stage.log")
    for line, shard in lines.items():
        command = forge(line, str(plan_path))
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=log)
        process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30, cwd=ROOT)
        record = dict(line=line, case=shard, forge_exit=process.returncode, inner_timeout_exit=None,
                      stdout=process.stdout, stderr=process.stderr,
                      log_sha256=hashlib.sha256((process.stdout + process.stderr).encode()).hexdigest(),
                      lead_command=f"python3 -B -P {STEP} --plan {plan_path} run {line}",
                      forge_command=shlex.join(command), step_script=STEP,
                      write_once_paths=[f"artifacts/tv1r2/gpu/{line}/", f"/tmp/tv1r2f1_gpu_{line}/"])
        rows.append(record)
        if process.returncode != 78 or "forge-gpu-run: DRY RUN " not in process.stdout:
            break
    lease = next(i for i, code in enumerate((ROOT / STEP).read_text().splitlines(), 1)
                 if 'subprocess.run(["forge-gpu-lease-check", "--require-held"]' in code)
    out = ROOT / plan_path.with_name(plan_path.stem.replace("GPU_PLAN", "GPU_LINES") + ".json")
    write(out, dict(plan=str(plan_path), commit=commit, patch=args.patch, patch_sha256=patch_sha,
                    exports={k: str(v) for k, v in paths.items()}, lease_check=f"{STEP}:{lease}", lines=rows,
                    comparison=f"python3 -B -P {STEP} --plan {plan_path} compare",
                    post_device_smoke=f"python3 -B -P {STEP} smoke",
                    scope="Lead runs each line in its own scope with MemoryMax=12G and OOMPolicy=continue."))
    bad = [r["line"] for r in rows if r["forge_exit"] != 78]
    print(json.dumps(dict(lines=len(rows), staged=len(lines), non_78=bad)))
    return int(bool(bad) or len(rows) != len(lines))


def run(args):
    plan = read(ROOT / args.plan)
    out = directory(args.line)
    if out.exists():
        raise SystemExit(f"TV1R2F1 output exists {out}")
    ensure_exports(plan)
    private = Path(f"/tmp/tv1r2f1_gpu_{args.line}")
    private.mkdir()
    env = dict(os.environ, FORGE_GPU_DRY_RUN="0", FORGE_GPU_RUN_LOG=str(private / "forge.log"), TMPDIR=str(private))
    process = subprocess.run(forge(args.line, args.plan), env=env, capture_output=True, cwd=ROOT)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"
    with log.open("xb") as file:
        file.write(process.stdout + process.stderr)
    marker = out / "step_exit.json"
    inner = read(marker) if marker.exists() else None
    wrapper = private / "forge.log"
    if process.returncode == 124 and wrapper.is_file():
        fields = wrapper.read_text().splitlines()[-1].split("\t")
        if fields[-2:] == ["ran", "124"]:
            inner = 124
    write(out / "RESULT.json", dict(forge_exit=process.returncode, inner_timeout_exit=inner,
                                   log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                                   timed_out=process.returncode == 124))
    return process.returncode


def step(args):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("TV1R2F1 requires a held lease with CUDA visible")
    plan = read(ROOT / args.plan)
    shard = plan["lines"][args.line]
    paths = exports(plan)
    arm = "after" if shard["arm"] in ("after", "lab") else "before"
    check_export(plan, paths[arm], arm)
    export = paths[arm]
    out = directory(args.line)
    out.mkdir(parents=True)
    private = Path(os.environ["TMPDIR"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(export / "tensor_cuda"), str(export / "tc_signal"),
                                                       str(export))),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", APA_P1F1_NON_PACKED_MODULE=NONPACKED)
    for api in (2, 3):
        for batch in (1, 2):
            env.setdefault(f"TC_BWD_R{api}_BP{batch}_FIXTURES", f"/mnt/ForgeRealm/Project-Voice/artifacts/bp{batch}/fixtures")
    if arm == "before":
        env["TC_SIGNAL_PYBIND11_INCLUDE"] = str(export / "tensor_cuda/build/_deps/pybind11-src/include")
    overlay = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
               "--bind", str(out), str(out), "--bind", str(private), str(private), "--chdir", str(export)]
    runner = [sys.executable, "-B", "-P", str(export / "scripts/tv1r2_suite.py")]
    result = out / "outcomes.json"
    if shard["arm"] == "lab":
        lab_env = dict(env, PYTEST_ADDOPTS="--import-mode=importlib")
        process = subprocess.run(overlay + runner + ["--out", str(result), "--basetemp", str(private / "pytest"),
                                                     "--collect"] + shard["files"], env=lab_env)
        code = int(not result.is_file() or process.returncode not in (0, 1, 5))
        default = out / "default_collection.json"
        collection = subprocess.run(overlay + runner + ["--out", str(default), "--basetemp",
                                                        str(private / "default-pytest"), "--collect"], env=env)
        code = code or int(not default.is_file() or collection.returncode not in (0, 1))
    else:
        process = subprocess.run(overlay + runner + ["--out", str(result), "--basetemp", str(private / "pytest")]
                                 + shard["files"], env=env)
        code = 0 if result.is_file() and process.returncode in (0, 1, 5) else 1
    write(out / "step_exit.json", code)
    check_export(plan, export, arm)
    return code


def compare(args, base=None, out=None):
    plan = read(ROOT / args.plan)
    base = base or ART / "gpu"
    groups = {"before": [], "after": [], "lab": []}
    default = []
    for line, shard in plan["lines"].items():
        result = read(base / line / "RESULT.json")
        if result["forge_exit"] != 0 or result["inner_timeout_exit"] != 0:
            raise SystemExit(f"GPU line did not complete {line}")
        groups[shard["arm"]].append(read(base / line / "outcomes.json"))
        if shard["arm"] == "lab":
            default.extend(read(base / line / "default_collection.json")["collected"])
    verdict = load("tv1r2_compare").verdict(groups["before"], groups["after"], groups["lab"],
                                            read(ROOT / plan["intended"]), default)
    verdict["plan"] = args.plan
    write(out or ART / "f1/G3_GPU_COMPARE_F1.json", verdict)
    return int(not verdict["passed"])


def smoke(args):
    scratch = Path(tempfile.mkdtemp(prefix="tv1r2f1_smoke_", dir="/tmp"))
    registered = read(ROOT / "artifacts/tv1r2/f1/INTENDED_CHANGES_F1.json")
    moved = next(r for r in registered if r["change"] == "retire-to-lab")
    returned = next(r for r in registered if r["change"] == "return-to-suite")
    rewrite = next(r for r in registered if r["change"] == "rewrite")
    intended = scratch / "intended.json"
    intended.write_text(json.dumps([moved, returned, rewrite]))
    lab_id = moved["lab"] + "::" + moved["id"].split("::", 1)[1]
    product = "TensorCUDA build product absent: pybind11 headers"

    def receipt(phases, products):
        return dict(root="/x", build_products=products, collection_outcomes=[],
                    collected=sorted({p[0] for p in phases}),
                    phases=[dict(id=i, phase=ph, outcome=o, reason=m) for i, ph, o, m in phases])

    def lay(case, after_phases, products, lab_ids):
        base = scratch / case / "gpu"
        lines = {"s-before": "before", "s-after": "after", "s-lab": "lab"}
        content = {"s-before": receipt([("k::keep", "call", "passed", ""), (returned["id"], "call", "passed", ""),
                                        (moved["id"], "call", "failed", "E")], products),
                   "s-after": receipt(after_phases, products),
                   "s-lab": dict(collected=lab_ids, collection_outcomes=[], phases=[])}
        for line in lines:
            (base / line).mkdir(parents=True)
            (base / line / "RESULT.json").write_text(json.dumps(dict(forge_exit=0, inner_timeout_exit=0)))
            (base / line / "outcomes.json").write_text(json.dumps(content[line]))
        (base / "s-lab" / "default_collection.json").write_text(
            json.dumps(dict(collected=["k::keep", returned["id"], rewrite["id"]])))
        plan_path = scratch / case / "plan.json"
        plan_path.write_text(json.dumps(dict(lines={k: dict(arm=v, files=[]) for k, v in lines.items()},
                                             intended=str(intended))))
        return compare(argparse.Namespace(plan=str(plan_path)), base, scratch / case / "compare.json")

    good = [("k::keep", "call", "passed", ""), (returned["id"], "call", "passed", ""),
            (rewrite["id"], "call", "passed", "")]
    assert lay("match", good, {"pybind11 headers": True}, [lab_id]) == 0
    assert lay("lab-missing", good, {"pybind11 headers": True}, []) == 1
    skipped = [good[0], (returned["id"], "setup", "skipped", f"Skipped: {product}"), good[2]]
    assert lay("skip-present", skipped, {"pybind11 headers": True}, [lab_id]) == 1
    assert lay("reason", [("k::keep", "call", "failed", "RuntimeError: other"), good[1], good[2]],
               {"pybind11 headers": True}, [lab_id]) == 1
    assert lay("rewrite-fails", [good[0], good[1], (rewrite["id"], "call", "failed", "E")],
               {"pybind11 headers": True}, [lab_id]) == 1
    print("smoke ok", scratch)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="artifacts/tv1r2/f1/GPU_PLAN_F1.json")
    sub = parser.add_subparsers(dest="action", required=True)
    staged = sub.add_parser("stage")
    staged.add_argument("--commit", default="HEAD")
    staged.add_argument("--patch")
    for name in ("run", "step"):
        sub.add_parser(name).add_argument("line")
    sub.add_parser("compare")
    sub.add_parser("smoke")
    args = parser.parse_args()
    return {"stage": stage, "run": run, "step": step, "compare": compare, "smoke": smoke}[args.action](args)


if __name__ == "__main__":
    raise SystemExit(main())
