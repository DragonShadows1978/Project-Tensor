"""ENG10 CPU build, isolated Part D and snapshot checks."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_build as build
import eng10_mutants as mutants

SIZE_ID = "test_e6_snapshot_same_size"
E6_ID = "test_e6_terrain_writes_nothing"


# ENG9-M1 (2026) module provenance. ENG10 also checks hook availability.
def g1():
    rows = {}
    for arm in ("B", "E", "BH", "EH", "M", "S"):
        so = ec.verify(arm)
        rec = ec.build_record(arm)
        build.check_tree(Path(rec["archive"]["root"]), rec)
        if arm in ("E", "EH", "S"):
            build.check_tree(ec.ROOT, rec)
        if arm == "M":
            ec.require(rec["branch_sha256"] == ec.build_record("E")["source_sha256"], "mutant preimage")
        code = f'import {rec["package"]} as p; print(p._C.__file__)'
        if arm != "S":
            code += ('; print(*sorted(s for s in dir(p._spo2) if s.startswith("_p1_test_run") '
                     'or s in {"eb3_run","eb3_run_pitched","eb4_run","eb4_run_pitched","_session_decode",'
                     '"_session_append","packed_append","packed_append_pitched"}))')
        proc = subprocess.run([sys.executable, "-B", "-P", "-c", code], cwd=ec.TMP,
                              env=dict(os.environ, PYTHONPATH=str(so.parents[1]), OPENBLAS_NUM_THREADS="1"),
                              capture_output=True, text=True, timeout=90)
        lines = proc.stdout.splitlines()
        ec.require(proc.returncode == 0 and lines and lines[0] == str(so), f"{arm} import {proc.stderr}")
        names = lines[1].split() if arm != "S" else []
        if arm != "S":
            ec.require(len(names) == (10 if arm in ("BH", "EH") else 8), "bindings " + arm)
        rows[arm] = dict(receipt=os.path.relpath(ec.receipt_dir(arm) / f"BUILD_{arm}.json", ec.ART), module=str(so), module_sha256=ec.sha(so),
                         imported=lines[0], bindings=names, files=len(rec["source_sha256"]))
        print(arm, rows[arm]["module_sha256"], len(names))
    ec.require(ec.build_record("B")["source_sha256"] == ec.build_record("BH")["source_sha256"], "B hooks drift")
    ec.write(ec.RECHECK / "G1.json", dict(verdict="PASS", utc=ec.now(), arms=rows))


def test_env(tree, arm, home):
    pp = (tree / "tensor_cuda", ec.verify(arm).parent, ec.verify("S").parents[1], tree)
    return dict(os.environ, TMPDIR=str(home), PYTHONPATH=os.pathsep.join(map(str, pp)), GIT_OPTIONAL_LOCKS="0",
                PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                TC_SIGNAL_PYBIND11_INCLUDE=ec.PYBIND + "/include")


# ENG1 E6 original status scope (2026). Git porcelain v1 (2005 project).
def status_pair():
    def status(args):
        cmd = ["git", "--no-optional-locks", "status", "--porcelain", "--ignored", *args]
        return subprocess.check_output(cmd, cwd=ec.ROOT, timeout=120, text=True).splitlines()
    ordered = [line for line in status(["--", "artifacts/"]) if not line[3:].startswith("artifacts/eng1/")]
    return dict(ordered=ordered, uall=status(["-uall", "--", "artifacts", ":(exclude)artifacts/eng1"]))


def targets():
    return [k for k in ec.read(ec.ART / "EXPECTED_CHANGES.json")["changes"] if ec.NEW_TEST not in k]


def run_g5(tree, label, mutant=False):
    home = Path(tempfile.mkdtemp(prefix=label + "_", dir=ec.TMP))
    env = test_env(tree, "E", home)
    env["ENG1_CENSUS_DIR"] = str(home)
    ids = targets()
    if mutant:
        source = mutants.size_only(home / "case")
        ids = [str(source) + "::" + SIZE_ID]
    root = home if mutant else tree
    args = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "--basetemp", str(home / "pt"), "--rootdir", str(root), "--junitxml", str(home / "pytest.xml"),
            "--tb=short", *ids]
    rec = dict(label=label, tree=str(tree), module_sha256=ec.sha(ec.verify("E")), argv=args,
               resources=ec.floor(label), start=ec.now(), pythonpath=env["PYTHONPATH"], scratch=str(home))
    git = tree == ec.ROOT and not mutant
    if git:
        before = status_pair()
    proc = subprocess.run(args, cwd=root, env=env, capture_output=True, text=True, timeout=1600)
    if git:
        after = status_pair()
    (home / "pytest.log").write_text(proc.stdout + proc.stderr)
    print(proc.stdout[-1400:], proc.stderr[-400:], flush=True)
    rec.update(end=ec.now(), rc=proc.returncode, rows={})
    if (home / "pytest.xml").exists():
        for t in ET.parse(home / "pytest.xml").iter("testcase"):
            errs = [x for x in t if x.tag in ("failure", "error", "skipped")]
            rec["rows"][t.get("name")] = errs[0].tag if errs else "passed"
    wanted = {node.split("::")[-1] for node in ids}
    ok = set(rec["rows"]) == wanted
    if mutant:
        markers = [s for s in proc.stdout.splitlines() if s.strip().startswith("ENG10_MUTANT_LINE")]
        rec.update(markers=markers, before_sha256=ec.sha(ec.ROOT / ec.D_FILES[2]), after_sha256=ec.sha(source),
                   assertion="E6 missed a same-size rewrite", row=SIZE_ID)
        ok &= (proc.returncode == 1 and rec["rows"].get(SIZE_ID) == "failure"
               and "AssertionError: E6 missed a same-size rewrite" in proc.stdout
               and "ENG10_MUTANT_LINE mC2" in markers)
        rec["verdict"] = "KILLED" if ok else "INVALID"
    else:
        ok &= proc.returncode == 0 and set(rec["rows"].values()) == {"passed"}
        if (home / "e6_record.json").exists():
            log = ec.read(home / "e6_record.json")
            same = log["before"] == log["after"]
            files = log["before"]["stat"]
            rec["e6"] = dict(equal=same, count=len(files), inner_exit=log["returncode"],
                             child_summary=log["tail"].splitlines()[-1:], target=log["before"]["target"],
                             before_digest=ec.digest(files), after_digest=ec.digest(log["after"]["stat"]))
            ok &= bool(files) and same and log["returncode"] == 0
            if git:
                equality = dict(before=before, after=after, git_no_change=before == after,
                                snapshot_no_change=same, **rec["e6"])
                ok &= before == after and equality["git_no_change"] == same
                equality["verdict"] = "PASS" if ok else "FAIL"
                ec.write(ec.RECHECK / ("D_GIT_EQUALITY.json" if ok else home.name + "_GIT_FAIL.json"), equality)
        else:
            ok = False
        rec["verdict"] = "PASS" if ok else "FAIL"
    ec.write(ec.RECHECK / ((label if ok else home.name + "_FAIL") + ".json"), rec)
    print(label, rec["verdict"], str(home))
    if not ok:
        raise SystemExit(1)


def g5():
    b = ec.read(ec.ART / "G5_B.json")["rows"]
    work = ec.read(ec.RECHECK / "G5_WORKTREE.json")
    exported = ec.read(ec.RECHECK / "G5_EXPORT.json")
    checks = {"downstream_red": "bp_kernel_4/reference.npz", "receipt_adversarial": "bp_kernel_4/reference.npz",
              "native_ownership": "ValueError: substring not found", "original_regions": "AssertionError: bp_kernel_1",
              "variant_a_bytes": "5c71662bdf88", "e6_terrain": "assert 128 == 0"}
    for prefix, message in checks.items():
        key, = [n for n in b if n.startswith("test_" + prefix)]
        ec.require(b[key]["verdict"] == "failure" and message in b[key]["message"], key)
        ec.require(work["rows"][key] == exported["rows"][key] == "passed", key)
    ec.require(ec.read(ec.RECHECK / "D_GIT_EQUALITY.json")["verdict"] == "PASS", "R-C3")
    ec.require(ec.read(ec.RECHECK / "mC2.json")["verdict"] == "KILLED", "mC2")
    ec.write(ec.RECHECK / "G5.json", dict(verdict="PASS", base_failures=sorted(b), worktree=work["rows"],
             archive=exported["rows"], trace="../D_PIN_TRACE.json", equality="D_GIT_EQUALITY.json", mutant="mC2.json",
             evidence=["../G5_B.json", "G5_WORKTREE.json", "G5_EXPORT.json"],
             deviation="Full B archive also fails variant-A at the BP1 offset. R-C2 applied to that pin."))


if __name__ == "__main__":
    ec.check_cpu()
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("builds", "worktree", "export", "mC2", "g5"))
    args = p.parse_args()
    if args.task == "builds":
        g1()
    elif args.task == "worktree":
        run_g5(ec.ROOT, "G5_WORKTREE")
    elif args.task == "export":
        run_g5(ec.archive_dir("E", "archive"), "G5_EXPORT")
    elif args.task == "mC2":
        ec.require(ec.read(ec.RECHECK / "G5_WORKTREE.json")["verdict"] == "PASS", "need passing E6")
        run_g5(ec.ROOT, "mC2", True)
    else:
        g5()
