"""Replay REV3 P1, P4 and P5 on an exported set of judges."""

import argparse
import copy
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path

F2 = Path("/tmp/tv1r2f2_scratch")
INTENDED = "artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json"
ERRORS = ("unexpected", "missing_lab_ids", "retired_present", "default_lab_ids", "missing_default",
          "missing_evidence", "rewrite_failures", "rewrites_not_collected", "collection_changes")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream)


def module(export, name):
    spec = importlib.util.spec_from_file_location(name, export / "scripts" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


# Prior art: REV3 P4 (2026), constructions on real pytest receipts; McKeeman (1998), differential testing.
def gpu_verdict(gpu, folder, data, intended):
    folder.mkdir()
    before, after, lab, default, baseline = data
    lines = {f"f2-{arm}-01": {"arm": arm} for arm in ("before", "after", "lab")}
    plan = dict(commit=after["commit"], patch="F2", patch_sha256=after["patch_sha256"],
                before_commit=before["commit"], driver_sha256=before["driver_sha256"],
                intended=str(intended), lines=lines)
    path = folder / "plan.json"
    write(path, plan)
    for (line, shard), receipt in zip(lines.items(), (before, after, lab), strict=True):
        target = folder / line
        target.mkdir()
        binding = gpu.binding(plan, line, path)
        assert binding["export"] == receipt["root"]
        files = {"outcomes.json": receipt}
        if shard["arm"] == "before":
            files["default_collection.json"] = baseline
        if shard["arm"] == "lab":
            files["default_collection.json"] = default
        digests = {}
        for name, value in files.items():
            write(target / name, value)
            digests[name] = hashlib.sha256((target / name).read_bytes()).hexdigest()
        write(target / "step_exit.json", dict(exit=0, binding=binding, files=digests))
        write(target / "RESULT.json", dict(forge_exit=0, inner_timeout_exit=0, binding=binding))
    out = folder / "verdict.json"
    code = gpu.compare_shards(argparse.Namespace(plan=str(path)), folder, out)
    result = read(out)
    assert code == int(not result["passed"])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("version", choices=("F2", "F3"))
    parser.add_argument("--g4", type=Path, required=True)
    args = parser.parse_args()
    export, scratch = args.export.resolve(), args.scratch.resolve()
    scratch.mkdir()
    identity = read(Path(str(export) + ".export.json"))
    print("judge", export, identity["commit"], identity["patch"], flush=True)
    candidate = args.version == "F3"
    compare = module(export, "tv1r2_compare")
    gpu = module(export, "tv1r2_f1_gpu")
    g4 = module(export, "tv1r2_f1_g4")
    intended = export / INTENDED
    receipt_paths = [F2 / p for p in ("G3_before_final/result.json", "G3_after_final/result.json",
                     "g4-final/lab/collect.json", "g4-final/root/collect.json", "G3_before_final_default/result.json")]
    result_path = scratch / "P1.json"
    command = [sys.executable, "-B", "-P", str(export / "scripts/tv1r2_compare.py"), "cpu"]
    for flag, path in zip(("--before", "--after", "--lab", "--default-collection", "--before-default"),
                          receipt_paths, strict=True):
        command.extend([flag, str(path)])
    command.extend(["--intended", str(intended), "--out", str(result_path)])
    print("$", shlex.join(command), flush=True)
    code = subprocess.run(command, cwd=export, check=False).returncode
    base = read(result_path)
    print("P1 exit", code)
    assert code == int(not candidate) and base["passed"] == candidate
    expected = {} if candidate else {"missing_default": 686, "missing_evidence": 1}
    assert {k: len(base[k]) for k in ERRORS if base[k]} == expected

    before, after, lab, default, baseline = map(read, receipt_paths)
    root_ids = set(baseline["collected"])
    removed = next(n for n in sorted(root_ids.intersection(default["collected"])) if n.startswith("tensor_cuda/tests/"))
    gone = next(p["id"] for p in before["phases"] if p["phase"] == "call" and p["outcome"] == "passed"
                and p["id"] not in root_ids)
    cut = dict(after, collected=[n for n in after["collected"] if n != gone],
               phases=[p for p in after["phases"] if p["id"] != gone])
    reduced = dict(default, collected=[n for n in default["collected"] if n != removed])
    assert gone in after["collected"] and gone not in default["collected"]
    for case, shard, inventory in (("real", after, default), ("remove-default", after, reduced),
                                   ("drop-shard", cut, default)):
        cpu = compare.verdict([before], [shard], [lab], read(intended), inventory["collected"], baseline["collected"])
        device = gpu_verdict(gpu, scratch / case, (before, shard, lab, inventory, baseline), intended)
        for name, result in (("CPU", cpu), ("GPU-compare", device)):
            counts = {k: len(result[k]) for k in ERRORS if result[k]}
            print("P4", name, case, result["passed"], counts)
            assert result["passed"] == (case == "real" and candidate)
            if case == "remove-default":
                assert removed in result["missing_default"] and removed not in base["missing_default"]
            if case == "drop-shard":
                assert {p["phase"] for p in result["unexpected"] if p["id"] == gone} == {"setup", "call", "teardown"}
        assert all(json.loads(json.dumps(cpu[k])) == device[k] for k in ERRORS)
    print("P4 removed", removed, "dropped", gone)

    # Prior art: REV3 P5 (2026), Build B root-error set subtraction.
    real = read(args.g4)
    real_pass = g4.passed(real)
    bad = copy.deepcopy(real)
    root = bad["root_collection"]
    allowed = {n for n, state in read(export / "artifacts/tv1r2/G4_ROOT_BEFORE_AFTER.json")["before_outcomes"]
               if state == "failed"}
    origin = next(m["origin"] for m in real["moves"] if m["origin"] not in allowed | set(root["failed_ids"]))
    root["failed_ids"].append(origin)
    root["errors"] += 1
    root["origin_errors"].append(origin)
    isolated_pass = g4.passed(bad)
    root["unexpected_errors"].append(origin)
    offlist_pass = g4.passed(bad)
    print("P5 real", real_pass, "isolated off-list origin", isolated_pass, "coherent off-list origin", offlist_pass, origin)
    write(scratch / "P5.json", dict(export=str(export), commit=identity["commit"], patch=identity["patch"],
          receipt=str(args.g4), real=real_pass, isolated=isolated_pass, off_list=offlist_pass, origin=origin))
    assert real_pass == candidate and not isolated_pass and not offlist_pass


if __name__ == "__main__":
    main()
