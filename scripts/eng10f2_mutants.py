"""ENG10-F2 single-file mutant copies and their runs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_suite as suite
from eng10f1_mutants import edit

SCRATCH = Path("/tmp/eng10f2_mutants")
STEP, VERDICT = "scripts/eng10_gpu_step.py", "scripts/eng10_gpu_verdict.py"
ENG1, DLPACK = "tensor_cuda/tests/test_eng1.py", "tensor_cuda/tests/test_dlpack.py"
TOOLS = "tensor_cuda/tests/test_eng10f2_tools.py"


def mark(name):
    return f'print("ENG10F2_MUTANT_LINE {name}", file=sys.stderr)'


# Mutation testing (DeMillo, Lipton, Sayward 1978). ENG9-B L41 (2026) reached-line markers.
TEXT = {
    "mG1": (STEP, '    found = used(name, path.parent)\n    if found:\n'
                  '        refuse(name, "already used, found " + found[0])\n', f"    {mark('mG1')}\n"),
    "mG2": (DLPACK, "_SUBPROC_TIMEOUT = 120\n", f"_SUBPROC_TIMEOUT = 60\n{mark('mG2')}\n"),
    "mG3": (ENG1, '    if os.path.islink(target):\n        return {".": ["link", os.readlink(target)]}\n',
            f"    {mark('mG3')}\n"),
    "mG4": (VERDICT, '''        try:
            data = ec.read(path) if path.is_file() else None
            row = evaluate(name, line, data, hashes, seal)
        except (AttributeError, OSError, ValueError) as exc:
            row = dict(verdict="INVALID", why=type(exc).__name__ + " " + str(exc))
        checked[name] = row
''', f'''        {mark('mG4')}
        data = ec.read(path) if path.is_file() else None
        row = checked[name] = evaluate(name, line, data, hashes, seal)
'''),
}
ROWS = {"mG1": (TOOLS, "used_ticket", "test_step_refuses_a_used_ticket[launch]", "'rc': 0"),
        "mG2": (TOOLS, "stuck_dlpack", "test_stuck_dlpack_hold_reports_its_limit", "TimeoutExpired in place of HOLD LIMIT"),
        "mG3": (ENG1, "root_link", "test_e6_snapshot_root_link[outside_dir]", "E6 followed a root link"),
        "mG4": (TOOLS, "malformed", "test_round_verdict_records_a_malformed_receipt[f2-truncated]", "JSONDecodeError")}


def mutant(name):
    home = SCRATCH / name
    for rel in (ENG1, DLPACK, TOOLS, *suite.f1_scripts()):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ec.ROOT / rel, home / rel)
        ec.require(ec.sha(home / rel) == ec.sha(ec.ROOT / rel), "mutant preimage")
    rel, old, new = TEXT[name]
    record = edit(home / rel, [(old, new)])
    test, select, row, message = ROWS[name]
    tree = suite.tree_for("E", suite.F2)
    env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda", TMPDIR=str(home), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1")
    argv = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(home),
            "--basetemp", str(home / "pt"), "--tb=short", "-rA", "-k", select, str(home / test)]
    p = subprocess.run(argv, cwd=home, env=env, capture_output=True, text=True, timeout=600)
    (home / "pytest.log").write_text(p.stdout + p.stderr)
    failed = sorted(s.split("::", 1)[1].split(" - ")[0] for s in p.stdout.splitlines() if s.startswith("FAILED "))
    marked = f"ENG10F2_MUTANT_LINE {name}" in p.stdout
    ok = p.returncode == 1 and row in failed and marked and message in p.stdout
    data = dict(mutant=name, record=record, argv=argv, rc=p.returncode, killing_row=row, failed=failed, assertion=message,
                marker=marked, summary=p.stdout.splitlines()[-1], verdict="KILLED" if ok else "SURVIVED")
    ec.write(suite.F2_ART / "mutants" / (name + ".json"), data)
    print(name, data["verdict"], failed, data["summary"])
    return data


if __name__ == "__main__":
    ec.check_cpu()
    out = {n: mutant(n) for n in TEXT}
    ok = all(d["verdict"] == "KILLED" for d in out.values())
    ec.write(suite.F2_ART / "MUTANTS.json", dict(verdict="PASS" if ok else "FAIL", utc=ec.now(), mutants={
        n: {k: d[k] for k in ("verdict", "killing_row", "failed", "assertion", "marker", "rc")} for n, d in out.items()}))
    sys.exit(0 if ok else 1)
