"""Stage and judge the ENG7-M1 GPU shards with TV1-M1."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
COMMAND = Path(__file__).relative_to(ROOT)
ARTIFACTS = ROOT / "artifacts/eng7merge"
PLAN = "artifacts/eng7merge/GPU_PLAN.json"
SCRATCH = Path("/tmp/eng7merge_scratch")
SOURCE = ROOT / "scripts/tv1merge_gpu.py"
ENG7 = "tensor_cuda/tests/test_eng7_px_visibility.py"
ERRORS = (
    "unexpected", "missing_lab_ids", "retired_present", "default_lab_ids",
    "missing_default", "missing_evidence", "rewrite_failures",
    "rewrites_not_collected", "collection_changes",
)


# Prior art: TV1-M1 and TV1 F3 (Project-Tensor, 2026) supply the bound
# shard tools. ENG7-M1 rebinds their fixed paths and checks the adapter bytes.
def setup():
    plan = json.loads((ROOT / PLAN).read_text())
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != plan["source_adapter_sha256"]:
        raise SystemExit("ENG7-M1 TV1 adapter SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location("tv1merge_gpu", SOURCE)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.ROOT = ROOT
    base.COMMAND = COMMAND
    base.ARTIFACTS = ARTIFACTS
    base.PLAN = PLAN
    base.SCRATCH = SCRATCH
    tools = base.setup()
    return base, tools


# Prior art: TV1's phase-level comparison (2026) and McKeeman (1998).
# The ENG7-M1 order supplies the module, phase and collection exceptions.
def pass_rule(raw, after):
    def is_eng7(node):
        return node.partition("::")[0] == ENG7

    errors = {key: raw[key] for key in ERRORS}
    errors["unexpected"] = [
        row for row in raw["unexpected"] if not is_eng7(row["id"]) or row["before"] is not None
    ]
    errors["collection_changes"] = [node for node in raw["collection_changes"] if node != ENG7]
    ids = sorted(node for receipt in after for node in receipt["collected"] if is_eng7(node))
    phases = defaultdict(dict)
    for receipt in after:
        for row in receipt["phases"]:
            if is_eng7(row["id"]):
                phases[row["id"]][row["phase"]] = row["outcome"]
    expected = dict(setup="passed", call="passed", teardown="passed")
    nonpassing = [node for node in ids if phases[node] != expected]
    return dict(passed=bool(ids) and not nonpassing and not any(errors.values()),
                raw_passed=raw["passed"], raw_error_counts={key: len(raw[key]) for key in ERRORS},
                counts=raw["counts"], after_eng7_ids=len(ids), after_eng7_passing=len(ids)-len(nonpassing),
                after_eng7_nonpassing=nonpassing, errors_outside_allowance=errors)


def step(base, tools, line):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("ENG7-M1 requires a held lease with CUDA visible")
    private = base.private_dir(line)
    private.mkdir(parents=True, exist_ok=True)
    return base.execute_suite(*tools, line, private, base.output_dir(line), host=False)


def compare(base, tools):
    tv1, _, plan, paths = tools
    for arm, path in paths.items():
        tv1.check_export(plan, path, arm)
    raw = ARTIFACTS / "GPU_COMPARE.json"
    tv1.compare_shards(argparse.Namespace(plan=PLAN), ARTIFACTS / "gpu", raw)
    after = [tv1.read(base.output_dir(line) / "outcomes.json")
             for line, shard in plan["lines"].items() if shard["arm"] == "after"]
    result = pass_rule(tv1.read(raw), after)
    tv1.write(ARTIFACTS / "GPU_BAR.json", result)
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dry-run", "run", "step", "host", "compare"))
    parser.add_argument("line", nargs="?")
    args = parser.parse_args()
    if args.action == "dry-run" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("staging requires CUDA_VISIBLE_DEVICES empty")
    base, tools = setup()
    tv1, exported, plan, paths = tools
    if args.action == "dry-run":
        return base.stage(tv1, plan, paths)
    if args.action == "compare":
        return compare(base, tools)
    if args.line not in plan["lines"]:
        parser.error("a registered line is required")
    if args.action == "step":
        return step(base, tools, args.line)
    return getattr(base, args.action)(tv1, exported, plan, paths, args.line)


if __name__ == "__main__":
    raise SystemExit(main())
