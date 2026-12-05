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
REPO = Path(os.environ.get("TV1R2_SOURCE_ROOT", ROOT))
ART = REPO / "artifacts/tv1r2"
STEP = "scripts/tv1r2_f1_gpu.py"
BEFORE_COMMIT = "7a21f68e"
NONPACKED = ".tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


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
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", text], capture_output=True, text=True,
                          check=True).stdout.strip()


def exports(plan):
    version = plan.get("round", "f2")
    after = f"/tmp/tv1r2{version}_export_{plan['commit'][:12]}"
    if plan["patch"]:
        after += f"_p{plan['patch_sha256'][:12]}"
    return dict(before=Path(f"/tmp/tv1r2{version}_export_{plan['before_commit'][:12]}_{plan['driver_sha256'][:12]}"), after=Path(after))


def ensure_exports(plan):
    maker = load("tv1r2_f1_export")
    paths = exports(plan)
    for arm, commit, patch in (("after", plan["commit"], plan["patch"]), ("before", plan["before_commit"], None)):
        if not paths[arm].exists():
            maker.make(commit, paths[arm], str(REPO / patch) if patch else None, arm, paths["after"] / maker.DRIVER)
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
    patch = (REPO / plan["patch"]) if arm == "after" and plan.get("patch") else None
    if (maker.digest(patch) if patch else None) != (plan.get("patch_sha256") if arm == "after" else None):
        raise SystemExit("patch bytes differ from plan")
    tree = maker.check_tree(path, commit, patch)
    if tree != sorted(record["tree"]):
        raise SystemExit("export inventory differs from commit")
    if maker.digest(path / maker.DRIVER) != plan["driver_sha256"]:
        raise SystemExit("suite driver SHA-256 mismatch")
    allowed = set(tree) | {maker.DRIVER}
    specs = maker.product_specs(arm)
    if set(record["products"]) != set(specs):
        raise SystemExit("export products differ from registration")
    for name, spec in specs.items():
        target = path / spec["target"]
        if maker.digest(target) != spec["sha256"]:
            raise SystemExit(f"product SHA-256 mismatch {name}")
        if target.is_dir():
            allowed.update(str(f.relative_to(path)) for f in target.rglob("*") if f.is_file())
        else:
            allowed.add(str(target.relative_to(path)))
    for base, dirs, names in os.walk(path):
        for name in names + [d for d in dirs if (Path(base)/d).is_symlink()]:
            rel = str((Path(base)/name).relative_to(path))
            if rel not in allowed:
                raise SystemExit(f"undeclared export file {rel}")


def binding(plan, line, plan_path):
    arm = "before" if plan["lines"][line]["arm"] == "before" else "after"
    return dict(line=line, export=str(exports(plan)[arm]), commit=plan["before_commit" if arm=="before" else "commit"],
                patch_sha256=None if arm=="before" else plan["patch_sha256"], driver_sha256=plan["driver_sha256"],
                plan_sha256=hashlib.sha256((REPO / plan_path).read_bytes()).hexdigest())


def forge(line, plan_path):
    exported_step = exports(read(REPO / plan_path))["after"] / STEP
    return ["forge-gpu-run", "--min", "480", "--max", "540", "--label", f"tv1r2-{line}", "--",
            "timeout", "500s", "env", f"TV1R2_SOURCE_ROOT={REPO}", "python3", "-B", "-P", str(exported_step), "--plan", plan_path, "step", line]


def directory(line):
    return ART / "gpu" / line


# Prior art: Project-Tensor ENG5-S (2026) leased GPU line wrapper with a pre-lease SHA check.
def stage(args):
    old = read(ROOT / "artifacts/tv1r2/GPU_PLAN.json")
    commit = sha(args.commit)
    patch_sha = load("tv1r2_f1_export").digest(REPO / args.patch) if args.patch else None
    version = "f2" if Path(args.plan).name == "GPU_PLAN_F2.json" else "f3"
    lines = {}
    for name, shard in old["lines"].items():
        lines[f"{version}-{name}"] = dict(arm=shard["arm"], files=shard["files"])
    intended = "artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json"
    lines[f"{version}-lab-01"]["files"] = sorted({r["lab"] for r in read(ROOT / intended) if r["change"] == "retire-to-lab"})
    plan = dict(round=version, driver_sha256=load("tv1r2_f1_export").digest(ROOT / "scripts/tv1r2_suite.py"), commit=commit, before_commit=sha(BEFORE_COMMIT), patch=args.patch, patch_sha256=patch_sha,
                lines=lines, intended=intended)
    plan_path = Path(args.plan)
    write(REPO / plan_path, plan)
    paths = ensure_exports(plan)
    rows = []
    log = os.environ.get("FORGE_GPU_RUN_LOG", f"/tmp/tv1r2{version}_scratch/forge.log")
    for line, shard in lines.items():
        command = forge(line, str(plan_path))
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=log)
        process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30, cwd=REPO)
        record = dict(binding=binding(plan, line, plan_path), line=line, case=shard, forge_exit=process.returncode, inner_timeout_exit=None,
                      stdout=process.stdout, stderr=process.stderr,
                      log_sha256=hashlib.sha256((process.stdout + process.stderr).encode()).hexdigest(),
                      lead_command=f"python3 -B -P {STEP} --plan {plan_path} run {line}",
                      forge_command=shlex.join(command), step_script=str(paths["after"] / STEP),
                      write_once_paths=[f"artifacts/tv1r2/gpu/{line}/", f"/tmp/tv1r2{version}_gpu_{line}/"])
        rows.append(record)
        if process.returncode != 78 or "forge-gpu-run: DRY RUN " not in process.stdout:
            break
    lease = next(i for i, code in enumerate((ROOT / STEP).read_text().splitlines(), 1)
                 if 'subprocess.run(["forge-gpu-lease-check", "--require-held"]' in code)
    dispatch = shlex.join(["env", f"TV1R2_SOURCE_ROOT={REPO}", "python3", "-B", "-P", str(paths["after"] / STEP)])
    out = REPO / plan_path.with_name(plan_path.stem.replace("GPU_PLAN", "GPU_LINES") + ".json")
    write(out, dict(plan=str(plan_path), commit=commit, patch=args.patch, patch_sha256=patch_sha,
                    exports={k: str(v) for k, v in paths.items()}, lease_check=f"{STEP}:{lease}", lines=rows,
                    comparison=f"{dispatch} --plan {plan_path} compare",
                    post_device_smoke=f"{dispatch} smoke",
                    scope="Lead runs each line in its own scope with MemoryMax=12G and OOMPolicy=continue."))
    bad = [r["line"] for r in rows if r["forge_exit"] != 78 or "forge-gpu-run: DRY RUN " not in r["stdout"]]
    print(json.dumps(dict(lines=len(rows), staged=len(lines), non_78=bad)))
    return int(bool(bad) or len(rows) != len(lines))


def run(args):
    plan = read(REPO / args.plan)
    out = directory(args.line)
    if out.exists():
        raise SystemExit(f"TV1R2F1 output exists {out}")
    ensure_exports(plan)
    private = Path(f"/tmp/tv1r2{plan.get('round', 'f2')}_gpu_{args.line}")
    private.mkdir()
    env = dict(os.environ, FORGE_GPU_DRY_RUN="0", FORGE_GPU_RUN_LOG=str(private / "forge.log"), TMPDIR=str(private))
    process = subprocess.run(forge(args.line, args.plan), env=env, capture_output=True, cwd=REPO)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"
    with log.open("xb") as file:
        file.write(process.stdout + process.stderr)
    marker = out / "step_exit.json"
    inner = read(marker)["exit"] if marker.exists() else None
    wrapper = private / "forge.log"
    if process.returncode == 124 and wrapper.is_file():
        fields = wrapper.read_text().splitlines()[-1].split("\t")
        if fields[-2:] == ["ran", "124"]:
            inner = 124
    write(out / "RESULT.json", dict(binding=binding(plan, args.line, args.plan), forge_exit=process.returncode, inner_timeout_exit=inner,
                                   log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),
                                   timed_out=process.returncode == 124))
    return process.returncode


def step(args):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("TV1R2F1 requires a held lease with CUDA visible")
    plan = read(REPO / args.plan)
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
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", APA_P1F1_NON_PACKED_MODULE=str(export / NONPACKED))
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
    if args.line == f"{plan.get('round', 'f2')}-before-01":
        default = out / "default_collection.json"
        proc = subprocess.run(overlay + runner + ["--out", str(default), "--basetemp", str(private / "default-bt"),
                                                  "--collect"], env=env)
        code = code or int(not default.is_file() or proc.returncode not in (0, 1))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (result, out / "default_collection.json")
             if p.exists()}
    write(out / "step_exit.json", dict(exit=code, binding=binding(plan, args.line, args.plan), files=files))
    check_export(plan, export, arm)
    return code


def compare(args):
    plan = read(REPO / args.plan)
    for arm, path in exports(plan).items():
        check_export(plan, path, arm)
    if ROOT != exports(plan)["after"]:
        raise SystemExit("run the comparison command recorded in the staged GPU lines")
    version = plan.get("round", "f2")
    return compare_shards(args, ART / "gpu", ART / version / f"G3_GPU_COMPARE_{version.upper()}.json")


def compare_shards(args, base, out):
    plan = read(REPO / args.plan)
    groups = {"before": [], "after": [], "lab": []}
    default = {}
    for line, shard in plan["lines"].items():
        result = read(base / line / "RESULT.json")
        if result["forge_exit"] != 0 or result["inner_timeout_exit"] != 0:
            raise SystemExit(f"GPU line did not complete {line}")
        marker = read(base / line / "step_exit.json")
        expected = binding(plan, line, args.plan)
        if marker["exit"] != 0 or marker["binding"] != expected or result["binding"] != expected:
            raise SystemExit(f"shard identity mismatch {line}")
        required = ["outcomes.json"]
        if line == f"{plan.get('round', 'f2')}-before-01" or shard["arm"] == "lab":
            required.append("default_collection.json")
        for name in required:
            path = base / line / name
            if marker["files"].get(name) != hashlib.sha256(path.read_bytes()).hexdigest():
                raise SystemExit(f"shard receipt mismatch {line}/{name}")
        outcome = read(base / line / "outcomes.json")
        if not outcome.get("collection_finished") or outcome.get("root") != expected["export"]:
            raise SystemExit(f"incomplete shard collection {line}")
        groups[shard["arm"]].append(outcome)
        if "default_collection.json" in required:
            default[shard["arm"]] = read(base / line / "default_collection.json")["collected"]
    # Prior art: REV3 P4 (2026); CPU and GPU receipts share the baseline-relative verdict.
    verdict = load("tv1r2_compare").verdict(groups["before"], groups["after"], groups["lab"],
                                            read(exports(plan)["after"] / plan["intended"]), default["lab"], default["before"])
    verdict.update(plan=args.plan, commit=plan["commit"], patch_sha256=plan["patch_sha256"],
                   exports={k:str(v) for k,v in exports(plan).items()})
    write(out, verdict)
    return int(not verdict["passed"])


def smoke(args):
    scratch = Path(tempfile.mkdtemp(prefix="tv1r2f3_smoke_", dir="/tmp"))
    rows = read(ROOT / "artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json")
    selected = [next(r for r in rows if r["change"] == change) for change in ("retire-to-lab", "return-to-suite", "rewrite")]
    moved, returned, rewrite = (r["id"] for r in selected)
    lab = selected[0]["lab"] + "::" + moved.split("::", 1)[1]
    intended = scratch / "intended.json"
    write(intended, selected)
    for case in ("match", "no-lab", "wrong-skip", "reason", "rewrite-fails", "stale-shard"):
        base = scratch / case
        base.mkdir()
        plan_path = base / "plan.json"
        plan = dict(commit="after", before_commit="before", patch=None, patch_sha256=None,
                    driver_sha256="driver", intended=str(intended),
                    lines={"f2-" + arm + "-01": dict(arm=arm) for arm in ("before", "after", "lab")})
        write(plan_path, plan)
        for line, shard in plan["lines"].items():
            arm = shard["arm"]
            out = base / line
            out.mkdir()
            nodes = {"before":[moved, returned, rewrite, "keep"], "after":[returned, rewrite, "keep"],
                     "lab":[] if case == "no-lab" else [lab]}[arm]
            phases = [dict(id=n, phase=p, outcome="passed", reason="") for n in nodes
                      for p in ("setup", "call", "teardown") if arm != "lab"]
            if arm == "after":
                for phase in phases:
                    if phase["phase"] != "call":
                        continue
                    if (case, phase["id"]) in (("reason", "keep"), ("rewrite-fails", rewrite)):
                        phase.update(outcome="failed", reason="unrelated")
                    if case == "wrong-skip" and phase["id"] == returned:
                        phase.update(outcome="skipped", reason="Skipped: TensorCUDA build product absent: non-packed module")
            receipt = dict(root=binding(plan,line,plan_path)["export"], collection_finished=True, collected=nodes, collection_outcomes=[], phases=phases)
            write(out / "outcomes.json", receipt)
            names = ["outcomes.json"]
            if arm != "after":
                write(out / "default_collection.json", dict(collected=nodes if arm=="before" else [returned,rewrite,"keep"]))
                names.append("default_collection.json")
            identity = binding(plan, line, plan_path)
            write(out / "RESULT.json", dict(binding=identity, forge_exit=0, inner_timeout_exit=0))
            if case == "stale-shard" and arm == "after":
                identity["commit"] = "stale"
            write(out / "step_exit.json", dict(exit=0, binding=identity,
                  files={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names}))
        try:
            code = compare_shards(argparse.Namespace(plan=str(plan_path)), base, base / "compare.json")
        except SystemExit as exc:
            if case != "stale-shard" or "shard identity mismatch" not in str(exc):
                raise
            code = 1
        assert code == int(case != "match"), case
    return load("tv1r2_compare").smoke()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="artifacts/tv1r2/f3/GPU_PLAN_F3.json")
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
