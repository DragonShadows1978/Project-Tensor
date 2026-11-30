"""Exercise the registered negative controls."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path.cwd()
ART = ROOT / "artifacts/tv1r2"
BUILD = ROOT / "tensor_cuda/build-tv1r2"
REG = ART / "MUTANTS.json"
NATIVE = {
    "sp-flag-bypass", "sp-scalar-bypass", "sp-rank-bypass",
    "sp-dtype-bypass", "sp2-round-down", "sp2-wrong-device-error",
}


# Prior art: DeMillo, Lipton and Sayward (1978), independent single-site mutations.
def python_edit(name, anchor):
    marker = f'print("TV1R2_MUTANT {name}", file=__import__("sys").stderr)'
    edits = {
        "sp2-drop-error-margin": f"{marker}\n        delta=-math.log(epsilon)",
        "margin-understate": f"{marker}\n        return self.entries[f\"{{bulk_bits}}:{{dim}}\"] / 2",
        "missing-receipt-mislabel": f"status=({marker}, 'BLOCKED_MISLABEL')[1]",
        "prediction-missing-hit": f"if complete else ({marker}, 'HIT')[1]",
        "dry-run-imports-torch": f"{anchor}\n        {marker}\n        import torch",
        "greenwash-red": f" or (r.get('numeric_status') == 'RED' and ({marker}, False)[1])",
    }
    return edits[name]


def make_python_arm(scratch, name, spec):
    arm = scratch / name
    arm.mkdir()
    shutil.copytree(ROOT / "tensor_cuda/tests", arm / "tensor_cuda/tests")
    shutil.copytree(ROOT / "tensor_cuda/tensor_cuda", arm / "tensor_cuda/tensor_cuda")
    shutil.copytree(ROOT / "scripts", arm / "scripts")
    nonpacked = arm / "tensor_cuda/build-tv1r2"
    nonpacked.mkdir()
    os.symlink(BUILD / "nonpacked_source", nonpacked / "nonpacked_source")
    path = arm / spec["source"]
    text = path.read_text()
    anchor = spec["anchor"]
    if name == "nonpacked-allocates":
        anchor = '    if _spo2 is None:\n        raise RuntimeError(f"tensor_cuda: {api} is packed APA API; {_PACKED_BUILD_MESSAGE}")'
        replacement = '    if _spo2 is None:\n        zeros((1,))'
    else:
        replacement = python_edit(name, anchor)
    if text.count(anchor) != 1:
        raise ValueError((name, anchor, text.count(anchor)))
    path.write_text(text.replace(anchor, replacement))
    return arm, arm / "tensor_cuda"


def marker_for(name):
    if name == "nonpacked-allocates":
        return "AssertionError: allocated"
    return f"TV1R2_MUTANT {name}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    args.scratch.mkdir()
    by_mutant = defaultdict(list)
    for spec in json.loads(REG.read_text()):
        by_mutant[spec["name"]].append(spec)
    results = []
    for name, specs in by_mutant.items():
        root, pkg = ((ROOT, BUILD / "mutant_source") if name in NATIVE
                     else make_python_arm(args.scratch, name, specs[0]))
        private = args.scratch / name if name not in NATIVE else args.scratch / (name + "-run")
        private.mkdir(exist_ok=True)
        out = private / "pytest.json"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(pkg), str(root))),
                   TMPDIR=str(private), TV1R2_MUTANT=name)
        argv = [sys.executable, "-B", "-P", str(ROOT / "scripts/tv1r2_suite.py"),
                "--out", str(out), "--basetemp", str(private / "tmp")] + [s["id"] for s in specs]
        with (private / "pytest.log").open("xb") as stream:
            process = subprocess.run(argv, env=env, cwd=root, stdout=stream,
                                     stderr=subprocess.STDOUT, timeout=120)
        report = json.loads(out.read_text())
        for spec in specs:
            actual = next((s for s in report["phases"] if s["phase"] == "call" and s["id"] == spec["id"]), {})
            trace = actual.get("captured_stderr", "") + actual.get("detail", "")
            expected = spec["failure"] in actual.get("detail", "")
            reached = marker_for(name) in trace
            status = "killed" if process.returncode == 1 and actual.get("outcome") == "failed" and expected and reached else "failed-gate"
            results.append({**spec, "status": status, "exit": process.returncode, "reached": reached,
                            "expected_assertion": expected, "trace": trace.replace(str(Path.home()), "$HOME")})
        print(name, process.returncode, [r["status"] for r in results[-len(specs):]], flush=True)
    with (ART / "MUTANT_RESULTS.json").open("x") as file:
        json.dump(results, file, indent=2)
    return int(any(r["status"] != "killed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
