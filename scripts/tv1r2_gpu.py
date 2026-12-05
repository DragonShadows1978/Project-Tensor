"""Stage and receipt the leased GPU suite."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path.cwd()
ART = ROOT / "artifacts/tv1r2"
BASE = ROOT / "tensor_cuda/build-tv1r2/baseline_source"
PLAN = ART / "GPU_PLAN.json"
STEP = "scripts/tv1r2_gpu.py"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def module_check(plan):
    for path, sha in plan["modules"].items():
        if digest(ROOT / path) != sha:
            raise SystemExit(f"TV1R2 build SHA-256 mismatch for {path}")


def directory(line):
    return ART / "gpu" / line


def forge(line):
    return ["forge-gpu-run", "--min", "480", "--max", "540", "--label", f"tv1r2-{line}", "--",
            "timeout", "500s", "python3", "-B", "-P", STEP, "step", line]


# Prior art: Project-Tensor ENG5-S (2026) GPU line wrapper and SHA preflight.
def stage(plan):
    module_check(plan)
    rows = []
    for line, shard in plan["lines"].items():
        command = forge(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1",
                   FORGE_GPU_RUN_LOG=os.environ.get("FORGE_GPU_RUN_LOG", "/tmp/tv1r2_r3/forge-stage.log"))
        process = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        output = process.stdout
        record = dict(line=line, case=shard, forge_exit=process.returncode, inner_timeout_exit=None,
                      stdout=output, stderr=process.stderr,
                      log_sha256=hashlib.sha256((output + process.stderr).encode()).hexdigest())
        if process.returncode != 78 or "forge-gpu-run: DRY RUN " not in output:
            raise SystemExit(record)
        rows.append({**record,
                     "lead_command": f"python3 -B -P {STEP} run {line}",
                     "forge_command": shlex.join(command),
                     "write_once_paths": [f"artifacts/tv1r2/gpu/{line}/", f"/tmp/tv1r2_gpu_{line}/"],
                     "step_script": STEP})
    lease = next(i for i, code in enumerate((ROOT / STEP).read_text().splitlines(), 1)
                 if 'subprocess.run(["forge-gpu-lease-check", "--require-held"]' in code)
    write(ART / "GPU_LINES.json", dict(
        lease_check=f"{STEP}:{lease}", modules=plan["modules"], lines=rows,
        comparison=f"python3 -B -P {STEP} compare",
        post_device_smoke=f"python3 -B -P {STEP} smoke",
        g1_gpu_mutants=[], scope="Lead uses MemoryMax=12G and OOMPolicy=continue."))


def run(plan, line):
    out = directory(line)
    if out.exists():
        raise SystemExit(f"TV1R2 output exists {out}")
    module_check(plan)
    private = Path(f"/tmp/tv1r2_gpu_{line}")
    private.mkdir()
    env = dict(os.environ, FORGE_GPU_DRY_RUN="0", FORGE_GPU_RUN_LOG=str(private / "forge.log"),
               TMPDIR=str(private))
    process = subprocess.run(forge(line), env=env, capture_output=True)
    out.mkdir(exist_ok=True, parents=True)
    log = out / "run.log"
    with log.open("xb") as file:
        file.write(process.stdout + process.stderr)
    marker = out / "step_exit.json"
    inner = read(marker) if marker.exists() else None
    wrapper_log = private / "forge.log"
    if process.returncode == 124 and wrapper_log.is_file():
        fields = wrapper_log.read_text().splitlines()[-1].split("\t")
        if fields[-2:] == ["ran", "124"]:
            inner = 124
    write(out / "RESULT.json", dict(forge_exit=process.returncode, inner_timeout_exit=inner,
                                   log_sha256=digest(log), timed_out=process.returncode == 124))
    return process.returncode


def step(plan, line):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("TV1R2 requires a held lease with CUDA visible")
    module_check(plan)
    shard = plan["lines"][line]
    out = directory(line)
    out.mkdir(parents=True)
    private = Path(os.environ["TMPDIR"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(ROOT / "tensor_cuda"), str(BASE / "tc_signal"), str(ROOT))),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for api in (2, 3):
        for batch in (1, 2):
            key = f"TC_BWD_R{api}_BP{batch}_FIXTURES"
            env.setdefault(key, f"/mnt/ForgeRealm/Project-Voice/artifacts/bp{batch}/fixtures")
    overlay = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc",
               "--bind", str(out), str(out), "--bind", str(private), str(private), "--chdir", str(ROOT)]
    if shard["arm"] == "before":
        overlay += ["--ro-bind", str(ROOT / plan["before_module"]), str(ROOT / plan["current_module"])]
        for path in plan["changed"]:
            original = BASE / Path(path).parts[0] / ".tests" / Path(path).name
            overlay += ["--ro-bind", str(original), str(ROOT / path)]
    elif shard["arm"] == "lab":
        env["PYTEST_ADDOPTS"] = "--import-mode=importlib"
    result = out / "outcomes.json"
    collect = ["--collect"] if shard["arm"] == "lab" else []
    process = subprocess.run(overlay + [sys.executable, "-B", "-P", "scripts/tv1r2_suite.py",
                                       "--out", str(result), "--basetemp", str(private / "pytest")]
                             + collect + shard["files"], env=env)
    code = 0 if result.is_file() and process.returncode in (0, 1, 5) else 1
    if code == 0 and shard.get("default_collection"):
        default = out / "default_collection.json"
        root_env = env.copy()
        root_env.pop("PYTEST_ADDOPTS", None)
        collection = subprocess.run(
            overlay + [sys.executable, "-B", "-P", "scripts/tv1r2_suite.py",
                       "--out", str(default), "--basetemp", str(private / "default-pytest"), "--collect"],
            env=root_env,
        )
        code = int(not default.is_file() or collection.returncode not in (0, 1))
    write(out / "step_exit.json", code)
    module_check(plan)
    return code


def outcome_map(receipts):
    collection = {}
    phases = {}
    for receipt in receipts:
        for entry in receipt["collection_outcomes"]:
            if entry["id"] != "":  # session-level counters can vary by shard
                collection[entry["id"]] = entry["outcome"]
        for entry in receipt["phases"]:
            phases[(entry["id"], entry["phase"])] = entry["outcome"]
    return collection, phases


# Prior art: pytest collection and phase reports supply node IDs, outcomes and skip reasons.
def verdict(before, after, lab, intended, default_collection=()):
    b_col, b = outcome_map(before)
    a_col, a = outcome_map(after)
    labs = {s for result in lab for s in result["collected"]}
    moves = {x["id"]: x["lab"] + "::" + x["id"].split("::", 1)[1]
             for x in intended if x["change"] == "retire-to-lab"}
    rewrites = {x["id"] for x in intended if x["change"] == "rewrite"}
    returned = {x["id"]: x["skip_reason"] for x in intended if x["change"] == "return-to-suite"}
    build_skips = {
        x["id"] for receipt in after for x in receipt["phases"]
        if x["id"] in returned and x["phase"] == "setup" and x["outcome"] == "skipped"
        and f"Skipped: {returned[x['id']]}" in x["detail"]
    }
    affected = moves.keys() | rewrites | build_skips
    unaffected = [dict(id=n, phase=p, before=b.get((n, p)), after=a.get((n, p)))
                  for n, p in sorted(b.keys() | a.keys())
                  if n not in affected and b.get((n, p)) != a.get((n, p))]
    before_ids = {node for receipt in before for node in receipt.get("collected", ())}
    after_ids = {node for receipt in after for node in receipt.get("collected", ())}
    root_ids = set(default_collection)
    returned_missing = sorted(returned.keys() - (before_ids & after_ids & root_ids))
    missing = sorted(n for n, target in moves.items() if target not in labs)
    moved_present = sorted(moves.keys() & (after_ids | root_ids | {n for n, p in a}))
    default_lab_ids = sorted(labs & root_ids)
    rewrite_failures = sorted(n for n in rewrites if a.get((n, "call")) != "passed")
    ok = b_col == a_col and not any((unaffected, missing, moved_present, default_lab_ids,
                                    rewrite_failures, returned_missing))
    return dict(passed=ok, unexpected=unaffected, collection_matches=b_col == a_col,
                missing_lab_ids=missing, retired_present=moved_present, default_lab_ids=default_lab_ids,
                rewrite_failures=rewrite_failures, returned_missing=returned_missing,
                returned_default_collected=sorted(returned.keys() & root_ids), build_product_skips=sorted(build_skips))


def compare(plan):
    groups = {"before": [], "after": [], "lab": []}
    default_collection = []
    for line, shard in plan["lines"].items():
        result = read(directory(line) / "RESULT.json")
        if result["forge_exit"] != 0 or result["inner_timeout_exit"] != 0:
            raise SystemExit(f"GPU line did not complete {line}")
        groups[shard["arm"]].append(read(directory(line) / "outcomes.json"))
        if shard.get("default_collection"):
            default_collection.extend(read(directory(line) / "default_collection.json")["collected"])
    intended = read(ART / "INTENDED_CHANGES.json")
    for row in intended:
        row["id"] = plan["correction"].get(row["id"], row["id"])
    check = verdict(groups["before"], groups["after"], groups["lab"], intended, default_collection)
    write(ART / "G3_GPU_COMPARE.json", check)
    return int(not check["passed"])


def smoke():
    def sample(node, outcome, phase="call", detail=""):
        return dict(phases=[dict(id=node, phase=phase, outcome=outcome, detail=detail)],
                    collection_outcomes=[], collected=[node])
    before = [sample("old::test_keep", "passed"), sample("old::test_move", "failed")]
    after = [sample("old::test_keep", "passed"), sample("old::test_fix", "passed")]
    lab = [dict(collected=["lab::test_move"])]
    changes = [dict(id="old::test_move", change="retire-to-lab", lab="lab"),
               dict(id="old::test_fix", change="rewrite")]
    assert verdict(before, after, lab, changes)["passed"]
    assert not verdict(before, after, [], changes)["passed"]
    assert not verdict(before, [sample("old::test_keep", "failed"), after[1]], lab, changes)["passed"]
    node = "old::test_return"
    reason = "TensorCUDA build product absent: pybind11 headers"
    before.append(sample(node, "passed"))
    changes.append(dict(id=node, change="return-to-suite", skip_reason=reason))
    assert verdict(before, after + [sample(node, "passed")], lab, changes, [node])["passed"]
    assert not verdict(before, after + [sample(node, "passed")], lab, changes)["passed"]
    assert not verdict(before, after + [sample(node, "failed")], lab, changes, [node])["passed"]
    assert not verdict(before, after + [sample(node, "skipped", "setup", "Skipped: other")],
                       lab, changes, [node])["passed"]
    assert verdict(before, after + [sample(node, "skipped", "setup", f"Skipped: {reason}")],
                   lab, changes, [node])["passed"]
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "run", "step", "compare", "smoke"))
    parser.add_argument("line", nargs="?")
    args = parser.parse_args()
    if args.action == "smoke":
        return smoke()
    plan = read(PLAN)
    if args.action in ("stage", "compare"):
        return {"stage": stage, "compare": compare}[args.action](plan)
    return {"run": run, "step": step}[args.action](plan, args.line)


if __name__ == "__main__":
    raise SystemExit(main())
