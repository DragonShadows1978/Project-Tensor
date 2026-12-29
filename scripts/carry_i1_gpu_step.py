if __name__ == "__main__" and __import__("subprocess").run(["forge-gpu-lease-check", "--require-held"]).returncode:
    raise SystemExit("not inside a held forge-gpu-run lease")

# Project-Tensor ENG9-M1 (2026), scripts/eng9m1_gpu_step.py:3-5,53-59,146-182.
# Mutation testing (1978), unverified — lead to check. CARRY-I1 interleaves isolated builds.
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_i1_build import ART, ROOT, ROUND1, TMP, check, floors, now, save, sha
from carry_i1_suite import MARKER, checked_tree, comparisons, read, run_pytest


GPU = ART / "gpu"
WORK = TMP / "device"


def engine(arm):
    rec = check(arm)
    root = checked_tree(arm) if arm in ("B", "E") else Path(rec["source"])
    sys.path.insert(0, str(root / "tensor_cuda"))
    import tensor_cuda as tc
    module = Path(tc._C.__file__).resolve()
    if module != root / rec["module_rel"] or sha(module) != rec["module_sha256"]:
        raise ValueError(f"wrong loaded module {module}")
    if not hasattr(tc, "_spo2") or not hasattr(tc._spo2, "packed_prefill"):
        raise ValueError("packed backend missing")
    margins = tc.PackedRegisteredMargins.load(root_table())
    return tc, margins, rec["module_sha256"]


def root_table():
    return checked_tree("E") / "artifacts/apa_p1d/packed_e_q_table.json"


def worker(name, arm, label):
    spec = read(ART / "GPU_LINES.json")["lines"][name]
    location = WORK / name / label
    task = read(location / "job.json")
    if spec["kind"] == "suite":
        root = checked_tree(arm)
        targets = task["targets"]
        if not all(t.split("::")[0] in spec["files"][arm] for t in targets):
            raise ValueError("K7 caller outside scope")
        result = run_pytest(root, location / "suite", targets, [], True)
    else:
        import numpy as np
        from carry_i1_gpu_rows import compute
        os.environ["TC_APA_SP"] = "1"
        fault = task["fault"]
        if fault and (arm != "M" or spec["mutant"] != fault):
            raise ValueError("unregistered fault")
        if fault:
            os.environ["CARRYI1_MUTANT"] = fault
        tc, margins, digest = engine(arm)
        executed = []
        with tc.no_grad():
            for index in task["indices"]:
                c = spec["cases"][index]
                arrays = compute(tc, margins, c, arm, fault)
                np.savez(location / (c["id"]+".npz"), **arrays)
                executed.append(c["id"])
        result = dict(cases=executed, module_sha256=digest)
    if result["module_sha256"] != spec["module_sha256"][arm]:
        raise ValueError(f"L103 {label}")
    save(location / "worker.json", result)


def child(result, arm, label, task):
    name = result["line"]
    folder = WORK / name / label
    folder.mkdir()
    save(folder / "job.json", task)
    duration = "215s" if result["kind"] == "suite" else "90s"
    cmd = ["timeout", duration, "nice", "-n", "19", "python3", "-B", "-P", str(Path(__file__).resolve()),
           "worker", name, arm, label]
    env = dict(os.environ, TMPDIR=str(folder), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True, errors="replace")
    log = folder / "process.log"
    log.write_text(p.stdout + p.stderr)
    markers = [s.strip() for s in p.stderr.splitlines() if s.startswith(MARKER)]
    summary = dict(arm=arm, label=label, argv=cmd, exit=p.returncode, markers=markers,
                   log=str(log), log_sha256=sha(log))
    result["children"].append(summary)
    if p.returncode:
        summary["error"] = p.stderr[-900:].replace(os.path.expanduser("~"), "$HOME")
        raise RuntimeError(f"{label} exit {p.returncode} {summary['error']}")
    record = read(folder / "worker.json")
    summary["module_sha256"] = record["module_sha256"]
    if record["module_sha256"] != result["module_sha256"][arm]:
        raise ValueError(f"{label} child module mismatch")
    expected = task.get("fault")
    if expected:
        if not markers or set(markers) != {MARKER + expected}:
            raise ValueError(f"{label} wrong or missing marker {markers}")
        for marker in markers:
            print(marker, file=sys.stderr, flush=True)
    elif markers:
        raise ValueError(f"{label} unexpected marker {markers}")
    return record, folder


def matrix(spec, result):
    import numpy as np
    from carry_i1_gpu_rows import judge
    fault = spec["mutant"]
    cells = spec["cases"]
    result["rows"] = []
    for start in range(0, len(cells), 16):
        indices = list(range(start, min(start+16, len(cells))))
        roles = ["B", "E", "H", "M"] if start == 0 else ["M", "H", "E", "B"]
        if fault:
            roles.append("active")
        paths = {}
        for role in roles:
            active = role == "active"
            task = dict(indices=indices, fault=fault if active else None)
            record, paths[role] = child(result, "M" if active else role, f"{start:02d}_{role}", task)
            if record["cases"] != [cells[i]["id"] for i in indices]:
                raise ValueError(f"missing operand {role}")
        for i in indices:
            c = cells[i]
            result["current"] = c["id"]
            packs = {}
            for arm, folder in paths.items():
                with np.load(folder / (c["id"]+".npz"), allow_pickle=False) as arrays:
                    packs[arm] = dict(arrays)
            result["rows"].append(judge(c, packs, fault))
        result.pop("current", None)


def suite(spec, result):
    reg = read(ROUND1 / "EXPECTED_CHANGES.json")
    runs = result["runs"] = {}
    for arm in spec["builds"]:
        floors("K7 " + result["line"] + " " + arm)
        runs[arm], _ = child(result, arm, arm, dict(targets=spec["files"][arm]))
        if not runs[arm]["complete"]:
            raise ValueError(f"incomplete suite {arm}")
    a, b = (dict(runs[key]["outcomes"]) for key in ("B", "E"))
    additions = any(p in spec["files"]["E"] for p in reg["new_files"])
    initial = comparisons(a, b, additions, reg)
    result["initial"] = initial
    reruns = result["reruns"] = {}
    for idx, test in enumerate(initial["differences"]):
        if test.split("::")[0] not in reg["L124"]["eligible_files"]:
            continue
        reruns[test] = []
        for n in range(1, 4):
            pair = {}
            for arm in ("B", "E"):
                floors("K7 retry " + arm)
                rec, _ = child(result, arm, f"retry_{idx}_{n}_{arm}", dict(targets=[test]))
                if not rec["complete"]:
                    raise ValueError(f"incomplete rerun {test}")
                pair[arm] = rec["outcomes"]
            reruns[test].append(pair)
            if set(pair["B"]) == {test} and pair["B"] == pair["E"]:
                b[test] = a[test]
                break
    result["comparison"] = comparisons(a, b, additions, reg)
    if not result["comparison"]["pass"]:
        raise AssertionError("K7 per-ID difference")


def main(name):
    from carry_i1_gpu_line import preflight
    folder = GPU / name
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "RESULT.json"
    if out.exists():
        raise FileExistsError(out)
    result = dict(line=name, start=now(), children=[], verdict="RED")
    try:
        spec = preflight(name)
        result.update(kind=spec["kind"], module_sha256=spec["module_sha256"])
        for variable in ("CARRYI1_MUTANT", "TC_APA_SP_CARRY", "TC_APA_SP_STORAGE", "APA_P1D_SRC",
                         "TC_APA_SPQ1_REFERENCE"):
            if variable in os.environ:
                raise ValueError(f"unexpected {variable}")
        (WORK / name).mkdir(parents=True)
        if spec["kind"] == "suite":
            suite(spec, result)
        else:
            matrix(spec, result)
        result["verdict"] = "PASS"
    except Exception:
        result["error"] = traceback.format_exc().replace(os.path.expanduser("~"), "$HOME")
        print(result["error"], file=sys.stderr)
    finally:
        peaks = [resource.getrusage(who).ru_maxrss * 1024
                 for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
        result.update(end=now(), peak_host_bytes=sum(peaks), parent_peak_bytes=peaks[0],
                      max_child_peak_bytes=peaks[1], peak_method="parent plus largest sequential child high-water RSS")
        save(out, result)
        print(out, result["verdict"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(*sys.argv[2:])
    else:
        raise SystemExit(main(*sys.argv[1:]))
