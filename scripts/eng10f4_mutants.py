"""ENG10-F4 single-file mutant copies of the count checks and the snapshot, and their runs."""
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

SCRATCH = Path("/mnt/ForgeRealm/tmp/eng10f4/mutants")
ROWS, F2_TOOLS = "tensor_cuda/tests/test_eng10f4_rows.py", "tensor_cuda/tests/test_eng10f2_tools.py"
FILES = {"fix5": "tc_signal/tests/test_fix5_findings.py", "dlpack": "tensor_cuda/tests/test_dlpack.py",
         "eng1": "tensor_cuda/tests/test_eng1.py"}


def mark(name):
    return f'print("ENG10F4_MUTANT_LINE {name}", file=sys.stderr)'


# Mutation testing (DeMillo, Lipton, Sayward 1978). ENG9-B L41 (2026) reached-line markers.
COMPARE = "    want = sum(d < Decimal(repr(callback_s)) for d in due)\n"
LINK = "    link = next((p for p in reversed(below) if os.path.islink(p)), None)\n"
COUNT = {"fix5": ("    want = _diag_count(sleep_s)\n",
                  "    want = 0 if sleep_s < EXIT_DIAG_DEFAULT_S else 1 if sleep_s < 2 * EXIT_DIAG_DEFAULT_S else 2\n"),
         "dlpack": ("    want = _diag_count(deleter_s)\n", "    want = 0 if deleter_s < 5.0 else 1 if deleter_s < 10.0 else 2\n")}
CASES = {
    ("mI1", "fix5"): (COMPARE, "    want = sum(d < callback_s for d in due)\n"),
    ("mI1", "dlpack"): (COMPARE, "    want = sum(d < callback_s for d in due)\n"),
    ("mI2", "fix5"): COUNT["fix5"], ("mI2", "dlpack"): COUNT["dlpack"], ("mI3", "eng1"): (LINK, "    link = None\n")}
KILL = {
    "mI1": (["test_helper_boundary[{key}-one_at_10.8]"], "{key} one_at_10.8 ['5.4'] at 10.8 s failed, want passed"),
    "mI2": (["test_one_count_rule[{key}-5.0]", "test_one_count_rule[{key}-10.0]", "test_one_count_rule[{key}-45.0]"], "counts disagree at"),
    "mI3": (["test_e6_snapshot_linked_path[artifacts-outside_dir]"], "E6 read the outside tree")}
SELECT = "helper_boundary or one_count_rule or e6_snapshot"


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def mutant(name, key):
    home = SCRATCH / (name + "_" + key)
    for rel in (ROWS, F2_TOOLS, *FILES.values()):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ec.ROOT / rel, home / rel)
        ec.require(ec.sha(home / rel) == ec.sha(ec.ROOT / rel), "mutant preimage")
    record = None
    if name != "none":
        old, new = CASES[name, key]
        record = edit(home / FILES[key], [(old, f"    {mark(name)}\n" + new)])
    tree = suite.tree_for("E", suite.F4)
    env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda", TMPDIR=str(home), PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
    argv = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(home),
            "--basetemp", str(home / "pt"), "--tb=short", "-rA", "-k", SELECT, str(home / ROWS), str(home / FILES["eng1"])]
    p = subprocess.run(argv, cwd=home, env=env, capture_output=True, text=True, timeout=900, preexec_fn=no_core)
    (home / "pytest.log").write_text(p.stdout + p.stderr)
    failed = sorted(s.split("::", 1)[1].split(" - ")[0] for s in p.stdout.splitlines() if s.startswith("FAILED "))
    data = dict(mutant=name, file=FILES.get(key), record=record, argv=argv, rc=p.returncode, failed=failed, summary=p.stdout.splitlines()[-1])
    if name == "none":
        return dict(data, verdict="PASS" if p.returncode == 0 and not failed else "FAIL")
    want, message = [k.format(key=key) for k in KILL[name][0]], KILL[name][1].format(key=key)
    said = [s[:300] for s in p.stdout.splitlines() if s.startswith("E ") and message in s]
    marked = p.stdout.count(f"ENG10F4_MUTANT_LINE {name}\n")
    foreign = [f for f in failed if key != "eng1" and f"[{key}-" not in f or key == "eng1" and "e6_snapshot" not in f]
    ok = p.returncode == 1 and set(want) <= set(failed) and said and marked and not foreign
    return dict(data, killing_rows=want, assertion=message, said=said, marker_lines=marked, foreign=foreign, verdict="KILLED" if ok else "SURVIVED")


if __name__ == "__main__":
    ec.check_cpu()
    out = {}
    for name, key in (("none", "all"), *CASES):
        data = out[name + "_" + key] = mutant(name, key)
        ec.write(suite.F4_ART / "mutants" / (name + "_" + key + ".json"), data)
        print(name, key, data["verdict"], data["failed"], data["summary"], flush=True)
    ok = all(d["verdict"] == ("PASS" if n.startswith("none") else "KILLED") for n, d in out.items())
    ec.write(suite.F4_ART / "MUTANTS.json", dict(verdict="PASS" if ok else "FAIL", utc=ec.now(), mutants={
        n: {k: d.get(k) for k in ("verdict", "file", "killing_rows", "failed", "assertion", "marker_lines", "rc")} for n, d in out.items()}))
    sys.exit(0 if ok else 1)
