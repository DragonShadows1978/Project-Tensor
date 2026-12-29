"""ENG10-F3 single-file mutant copies of the two diagnostic checks and their runs."""
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_suite as suite
from eng10f1_mutants import edit

SCRATCH = Path("/mnt/ForgeRealm/tmp/eng10f3/mutants")
DIAG = "tensor_cuda/tests/test_eng10f3_diag.py"
FILES = {"fix5": "tc_signal/tests/test_fix5_findings.py", "dlpack": "tensor_cuda/tests/test_dlpack.py"}
LINES = "    lines = [Decimal(p) for p in printed]\n"
DUE = {"fix5": "    due = [Decimal(EXIT_DIAG_DEFAULT_S), *(2 * line for line in lines)]\n",
       "dlpack": '    due = [Decimal("5.0"), *(2 * line for line in lines)]\n'}


def mark(name):
    return f'print("ENG10F3_MUTANT_LINE {name}", file=sys.stderr)'


def line_of(text, start):
    found, = [s for s in text.splitlines(keepends=True) if s.strip().startswith(start)]
    return found


# Mutation testing (DeMillo, Lipton, Sayward 1978). ENG9-B L41 (2026) reached-line markers.
def change(name, key, text):
    if name == "mH1":
        return LINES, LINES + (f"    {mark(name)}\n    want = [] if callback_s < 5.0 else [5.0] if callback_s < 10.0 else [5.0, 10.0]\n"
                               "    assert len(lines) == len(want) and all(abs(float(a) - b) < 0.5 for a, b in zip(lines, want)), stderr\n"
                               "    return\n")
    if name == "mH4":
        return DUE[key], f"    {mark(name)}\n" + DUE[key].replace("2 * line", "line + 5")
    start, indent = {"mH2": ("assert line >= due[n]", 8), "mH3": ("assert line < due[n]", 8), "mH5": ("assert len(lines) == want, f", 4)}[name]
    return line_of(text, start), " " * indent + mark(name) + "\n"


ROWS = {"mH1": ["f2_r2"], "mH2": ["early_first"], "mH3": ["first_due_plus_0.6", "second_due_plus_0.6"],
        "mH4": ["below_twice_first"], "mH5": ["missing_second", "extra_third"]}


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def mutant(name, key):
    home = SCRATCH / (name + "_" + key)
    for rel in (DIAG, *FILES.values()):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ec.ROOT / rel, home / rel)
        ec.require(ec.sha(home / rel) == ec.sha(ec.ROOT / rel), "mutant preimage")
    record = edit(home / FILES[key], [change(name, key, (home / FILES[key]).read_text())]) if name != "none" else None
    tree = suite.tree_for("E", suite.F3)
    env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda", TMPDIR=str(home), PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
    argv = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(home),
            "--basetemp", str(home / "pt"), "--tb=short", "-rA", "-k", "test_diag_check", str(home / DIAG)]
    p = subprocess.run(argv, cwd=home, env=env, capture_output=True, text=True, timeout=600, preexec_fn=no_core)
    (home / "pytest.log").write_text(p.stdout + p.stderr)
    failed = sorted(s.split("::", 1)[1].split(" - ")[0] for s in p.stdout.splitlines() if s.startswith("FAILED "))
    data = dict(mutant=name, file=FILES[key], record=record, argv=argv, rc=p.returncode, failed=failed, summary=p.stdout.splitlines()[-1])
    if name == "none":
        return dict(data, verdict="PASS" if p.returncode == 0 and not failed else "FAIL")
    want = [f"test_diag_check[{key}-{row}]" for row in ROWS[name]]
    observed = "failed, want passed" if name == "mH1" else "passed, want failed"
    said = [any(f"AssertionError: {key} {row} " in s and observed in s for s in p.stdout.splitlines()) for row in ROWS[name]]
    marked = p.stdout.count(f"ENG10F3_MUTANT_LINE {name}\n")
    ok = p.returncode == 1 and set(want) <= set(failed) and all(said) and marked and all(f"[{key}-" in f for f in failed)
    return dict(data, killing_rows=want, assertion="row outcome " + observed, marker_lines=marked, verdict="KILLED" if ok else "SURVIVED")


if __name__ == "__main__":
    ec.check_cpu()
    out = {}
    for name in ("none", *ROWS):
        for key in FILES:
            data = out[name + "_" + key] = mutant(name, key)
            ec.write(suite.F3_ART / "mutants" / (name + "_" + key + ".json"), data)
            print(name, key, data["verdict"], data["failed"], data["summary"], flush=True)
    ok = all(d["verdict"] == ("PASS" if n.startswith("none") else "KILLED") for n, d in out.items())
    ec.write(suite.F3_ART / "MUTANTS.json", dict(verdict="PASS" if ok else "FAIL", utc=ec.now(), mutants={
        n: {k: d.get(k) for k in ("verdict", "file", "killing_rows", "failed", "assertion", "marker_lines", "rc")} for n, d in out.items()}))
    sys.exit(0 if ok else 1)
