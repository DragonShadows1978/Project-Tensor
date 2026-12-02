"""Stage and run the registered TV1 GPU shards for TV1-M1."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/tv1merge"
SCRATCH = Path("/tmp/tv1merge_scratch")
COMMAND = Path(__file__).relative_to(ROOT)
PLAN = "artifacts/tv1merge/GPU_PLAN.json"
ENG6 = "tensor_cuda/tests/test_eng6_operand_contracts.py"


def file_set(plan, arm):
    return {path for item in plan["lines"].values() if item["arm"] == arm for path in item["files"]}


# Prior art: TV1 F3 (2026) binds each shard to its plan and uses the TV1 comparator.
# TV1-M1 applies that same verdict to the selected shards and their root inventory.
def setup():
    plan = json.loads((ROOT / PLAN).read_text())
    paths = {arm: Path(path) for arm, path in plan["exports"].items()}
    scripts = paths["after"] / "scripts"
    if not scripts.is_dir():
        scripts = ROOT / "scripts"
    spec = importlib.util.spec_from_file_location("tv1_gpu", scripts / "tv1r2_f1_gpu.py")
    tv1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tv1)
    exported = tv1.load("tv1r2_f1_export")
    if (exported.digest(ROOT / COMMAND) != plan["adapter_sha256"]
            or exported.digest(ARTIFACTS / "PRODUCTS.json") != plan["products_sha256"]
            or exported.digest(ROOT / plan["intended"]) != plan["intended_sha256"]):
        raise SystemExit("TV1-M1 plan input SHA-256 mismatch")
    for name, digest in plan["tool_sha256"].items():
        if exported.digest(scripts / name) != digest:
            raise SystemExit(f"TV1-M1 tool SHA-256 mismatch {name}")
    tv1.REPO = ROOT
    tv1.exports = lambda _: paths
    exported.REPO = ROOT
    exported.PRODUCTS = ARTIFACTS / "PRODUCTS.json"
    load = tv1.load
    judge = load("tv1r2_compare")
    original_verdict = judge.verdict
    scoped = {arm: file_set(plan, arm) for arm in ("before", "after")}
    lab_files = file_set(plan, "lab")

    def verdict(before, after, lab, intended, default_collection, before_default):
        def inventory(nodes, files):
            return [node for node in nodes if node.partition("::")[0] in files]

        return original_verdict(before, after, lab, intended,
                                inventory(default_collection, scoped["after"] | lab_files),
                                inventory(before_default, scoped["before"]))

    judge.verdict = verdict
    tv1.load = lambda name: {"tv1r2_f1_export": exported, "tv1r2_compare": judge}[name]
    binding = tv1.binding

    def bind(info, line, plan_path):
        record = binding(info, line, plan_path)
        record["commit"] = info["before_commit"] if info["lines"][line]["arm"] == "before" else info["commit"]
        return record

    tv1.binding = bind
    return tv1, exported, plan, paths


def private_dir(line):
    return SCRATCH / "gpu" / line


def output_dir(line):
    return ARTIFACTS / "gpu" / line


def forge(line):
    return ["forge-gpu-run", "--min", "480", "--max", "540", "--label", f"tv1merge-{line}", "--",
            "timeout", "500s", "env", f"TMPDIR={private_dir(line)}", "python3", "-B", "-P",
            str(COMMAND), "step", line]


def stage(tv1, plan, paths):
    for arm, path in paths.items():
        tv1.check_export(plan, path, arm)
    rows = []
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", FORGE_GPU_DRY_RUN="1",
               FORGE_GPU_RUN_LOG=str(SCRATCH / "forge.log"))
    for line, shard in plan["lines"].items():
        cmd = forge(line)
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
        rows.append(dict(binding=tv1.binding(plan, line, PLAN), line=line, case=shard, forge_exit=proc.returncode,
                         inner_timeout_exit=None, stdout=proc.stdout, stderr=proc.stderr,
                         log_sha256=tv1.hashlib.sha256((proc.stdout + proc.stderr).encode()).hexdigest(),
                         lead_command=shlex.join(["timeout", "600s", "python3", "-B", "-P", str(COMMAND), "run", line]),
                         forge_command=shlex.join(cmd), step_script=str(COMMAND),
                         write_once_paths=[str(output_dir(line).relative_to(ROOT)), str(private_dir(line))]))
        if proc.returncode != 78 or "forge-gpu-run: DRY RUN " not in proc.stdout:
            break
    source = (ROOT / COMMAND).read_text().splitlines()
    lease = next(index for index, code in enumerate(source, 1) if code.strip().startswith("check = subprocess.run("))
    tv1.write(ARTIFACTS / "GPU_LINES.json",
              dict(plan=PLAN, commit=plan["commit"], patch=None, patch_sha256=None, exports=plan["exports"],
                   lease_check=f"{COMMAND}:{lease}", lines=rows,
                   comparison=f"timeout 30m python3 -B -P {COMMAND} compare"))
    ok = len(rows) == len(plan["lines"]) and all(row["forge_exit"] == 78
                                               and "forge-gpu-run: DRY RUN " in row["stdout"] for row in rows)
    print(f"staged {len(rows)} of {len(plan['lines'])} shards; {sum(row['forge_exit'] == 78 for row in rows)} exit 78")
    return int(not ok)


def run(tv1, exported, plan, paths, line):
    if os.environ.get("FORGE_GPU_DRY_RUN") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("Use dry-run for staging and host for host proof")
    out = output_dir(line)
    if out.exists():
        raise SystemExit(f"CUDA shard output exists {out}")
    tv1.ensure_exports(plan)
    private = private_dir(line)
    private.mkdir(parents=True)
    env = dict(os.environ, FORGE_GPU_RUN_LOG=str(private / "forge.log"), TMPDIR=str(private))
    process = subprocess.run(forge(line), cwd=ROOT, env=env, capture_output=True)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "run.log"
    with log.open("xb") as f:
        f.write(process.stdout + process.stderr)
    marker = out / "step_exit.json"
    inner = tv1.read(marker)["exit"] if marker.exists() else None
    wrapper = private / "forge.log"
    if process.returncode == 124 and wrapper.is_file() and wrapper.read_text().splitlines():
        if wrapper.read_text().splitlines()[-1].split("\t")[-2:] == ["ran", "124"]:
            inner = 124
    tv1.write(out / "RESULT.json", dict(binding=tv1.binding(plan, line, PLAN), forge_exit=process.returncode,
                                       inner_timeout_exit=inner, log_sha256=exported.digest(log),
                                       timed_out=process.returncode == 124))
    return process.returncode


def execute_suite(tv1, exported, plan, paths, line, private, out, host):
    shard = plan["lines"][line]
    arm = "before" if shard["arm"] == "before" else "after"
    export = paths[arm]
    tv1.check_export(plan, export, arm)
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(export / name) for name in ("tensor_cuda", "tc_signal", ".")),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TMPDIR=str(private),
               APA_P1F1_NON_PACKED_MODULE=str(export / exported.NONPACKED),
               TC_SIGNAL_PYBIND11_INCLUDE=str(export / "tensor_cuda/build/_deps/pybind11-src/include"))
    env.pop("PYTEST_ADDOPTS", None)
    for name in ("ENG6_E_RECORD", "ENG6_E_RECORD_MODULE_SHA256", "ENG6_PACKAGE_PARENT"):
        env.pop(name, None)
    overlay = ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc"]
    if host:
        env["CUDA_VISIBLE_DEVICES"] = ""
        shim = private / "shim"
        shim.mkdir()
        identity = f"{export}.export.json"
        overlay += ["--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", str(export), str(export),
                    "--ro-bind", identity, identity, "--bind", str(shim), "/tmp/eng6_shim"]
    else:
        overlay += ["--dev-bind", "/dev", "/dev"]
        for api in (2, 3):
            for batch in (1, 2):
                env.setdefault(f"TC_BWD_R{api}_BP{batch}_FIXTURES",
                               f"/mnt/ForgeRealm/Project-Voice/artifacts/bp{batch}/fixtures")
    overlay += ["--bind", str(out), str(out), "--bind", str(private), str(private), "--chdir", str(export)]
    runner = overlay + [sys.executable, "-B", "-P", str(export / exported.DRIVER)]

    def invoke(name, targets, collect=False, lab=False):
        local_env = dict(env, PYTEST_ADDOPTS="--import-mode=importlib") if lab else env
        result = out / f"{name}.json"
        args = ["--out", str(result), "--basetemp", str(private / name)]
        if collect:
            args.append("--collect")
        proc = subprocess.run(runner + args + targets, env=local_env)
        if not result.is_file() or proc.returncode not in (0, 1, 5):
            return False
        receipt = tv1.read(result)
        return bool(receipt["collection_finished"] and receipt["commit"] ==
                    (plan["before_commit"] if arm == "before" else plan["commit"])
                    and receipt["driver_sha256"] == plan["driver_sha256"])

    lab = shard["arm"] == "lab"
    ok = invoke("outcomes", shard["files"], collect=lab, lab=lab)
    if lab or line == f"{plan['round']}-before-01":
        ok = invoke("default_collection", [], collect=True) and ok
    files = {p.name: exported.digest(p) for p in out.glob("*.json")}
    tv1.write(out / "step_exit.json", dict(exit=int(not ok), binding=tv1.binding(plan, line, PLAN), files=files))
    tv1.check_export(plan, export, arm)
    return int(not ok)


def step(tv1, exported, plan, paths, line):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("TV1-M1 requires a held lease with CUDA visible")
    return execute_suite(tv1, exported, plan, paths, line, private_dir(line), output_dir(line), host=False)


def host(tv1, exported, plan, paths, line):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("Host proof requires CUDA_VISIBLE_DEVICES empty")
    available = int(next(row.split()[1] for row in Path("/proc/meminfo").read_text().splitlines()
                         if row.startswith("MemAvailable:")))
    if available < 12582912:
        raise SystemExit(f"MemAvailable guard {available} KiB")
    private = SCRATCH / "host" / line
    private.mkdir(parents=True)
    return execute_suite(tv1, exported, plan, paths, line, private, private / "receipts", host=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dry-run", "run", "step", "host", "compare"))
    parser.add_argument("line", nargs="?")
    args = parser.parse_args()
    tv1, exported, plan, paths = setup()
    if args.action == "dry-run":
        return stage(tv1, plan, paths)
    if args.action == "compare":
        for arm, path in paths.items():
            tv1.check_export(plan, path, arm)
        args.plan = PLAN
        return tv1.compare_shards(args, ARTIFACTS / "gpu", ARTIFACTS / "GPU_COMPARE.json")
    if args.line not in plan["lines"]:
        parser.error("a registered line is required")
    actions = {"run": run, "step": step, "host": host}
    return actions[args.action](tv1, exported, plan, paths, args.line)


if __name__ == "__main__":
    raise SystemExit(main())
