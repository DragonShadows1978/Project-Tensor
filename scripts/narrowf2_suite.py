"""NARROW-F2 K3 and K5 suite chunks (copy of scripts/narrowf1_suite.py, literals changed): production's test suite per test ID on one build, run in a per-arm mirror of this worktree.

  python3 -B -P scripts/narrowf2_suite.py mirror <arm B|E|F|G>
  python3 -B -P scripts/narrowf2_suite.py run <series> <arm B|E|F|G> [--budget <seconds>]
  python3 -B -P scripts/narrowf2_suite.py compare <series 1> <series 2> <out.json>

mirror: /tmp/narrowf2_suite/<arm>/root is a copy of this worktree without .git and tensor_cuda/build-* (no git
writes; the suite's one git-using module, test_eng1.py, sees no repository in either arm), with the arm's engine
sources (src/, include/, tensor_cuda/ of its copied tree under tensor_cuda/build-narrowi1/<arm>/src_root or
tensor_cuda/build-narrowf1/F/src_root or tensor_cuda/build-narrowf2/G/src_root) and module
installed into the mirror's package directory; every overlaid file and the module are sha-checked against the arm's
build receipt (L103). The worktree's package directory is never written.
run: pytest on <mirror>/tensor_cuda/tests and <mirror>/tests with PYTHONPATH=<mirror>/tensor_cuda; options identical
for both arms: -q -p no:cacheprovider -rfE --rootdir --basetemp=/tmp/narrowf2_tmp/pt/<series>_<n> --junitxml
-o junit_logging=all --continue-on-collection-errors; excluded: NARROW-I1's, NARROW-F1's and this round's own test files (test_narrow_i1_*.py, test_narrow_f1_*.py,
test_narrow_f2_*.py).
--budget chunks a run (progress.json keeps the IDs already run; a complete series exits at once).
compare: per test ID outcome (passed, failed, skipped, xfailed, xpassed, error), never logs or timings (L09).
Prior art: pytest's hook API; scripts/eng6_suite.py (this repo), whose report plugin this copies. No other prior art
known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
MIRRORS = "/tmp/narrowf2_suite"
RECEIPT = {"B": "artifacts/narrowi1/build/BUILD_B.json", "E": "artifacts/narrowi1/build/BUILD_E.json",
           "F": "artifacts/narrowf1/build/BUILD_F.json", "G": "artifacts/narrowf2/build/BUILD_G.json"}
MODULE = {"B": "tensor_cuda/build-narrowi1/B/build/module", "E": "tensor_cuda/build-narrowi1/E/build/module",
          "F": "tensor_cuda/build-narrowf1/F/build/module", "G": "tensor_cuda/build-narrowf2/G/build/module"}
EXCLUDE = ["tensor_cuda/tests/test_narrow_i1_refusals.py", "tensor_cuda/tests/test_narrow_i1_models.py",
           "tensor_cuda/tests/test_narrow_f1_refusals.py", "tensor_cuda/tests/test_narrow_f1_models.py",
           "tensor_cuda/tests/test_narrow_f2_refusals.py", "tensor_cuda/tests/test_narrow_f2_models.py",
           "tensor_cuda/tests/test_narrow_f2_row0.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def verify(arm, root, rec):
    bad = {r: h for r, h in rec["sources"].items()
           if not os.path.exists(os.path.join(root, r)) or sha(os.path.join(root, r)) != h}
    so = os.path.join(root, "tensor_cuda", "tensor_cuda", SO)
    mod_ok = os.path.exists(so) and sha(so) == rec["module_sha256"]
    return {"files_checked": len(rec["sources"]), "differing": sorted(bad), "module_ok": mod_ok,
            "ok": not bad and mod_ok}


def mirror(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPT[arm])))
    base = os.path.join(MIRRORS, arm)
    root = os.path.join(base, "root")
    stamp = os.path.join(base, "MIRROR.json")
    if os.path.exists(stamp):
        m = json.load(open(stamp))
        if m.get("module_sha256") == rec["module_sha256"] and verify(arm, root, rec)["ok"]:
            return m
        raise SystemExit(f"REFUSED: {base} exists but does not match {RECEIPT[arm]}; move it aside first")
    os.makedirs(root, exist_ok=True)
    r = subprocess.run(["rsync", "-a", "--exclude=/.git", "--exclude=/tensor_cuda/build-*", "--exclude=/WorkTree",
                        ROOT + "/", root + "/"], timeout=1200)
    if r.returncode != 0:
        raise SystemExit(f"rsync exit {r.returncode}")
    src = rec["source_tree"]
    for rel in rec["sources"]:
        dst = os.path.join(root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(src, rel[len("tensor_cuda/"):]), dst)
    mod = os.path.join(ROOT, MODULE[arm], SO)
    if sha(mod) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {mod} differs from {RECEIPT[arm]}")
    shutil.copy2(mod, os.path.join(root, "tensor_cuda", "tensor_cuda", SO))
    v = verify(arm, root, rec)
    if not v["ok"]:
        raise SystemExit(f"mirror check failed: {v}")
    m = {"arm": arm, "root": root, "made": now(), "module_sha256": rec["module_sha256"],
         "source_map_sha256": rec["source_map_sha256"], "verify": v}
    json.dump(m, open(stamp, "w"), indent=1)
    return m


class Reports:
    def __init__(self, done, budget):
        self.ids, self.collection_errors, self.longrepr = {}, {}, {}
        self.done, self.budget, self.t0 = done, budget, time.monotonic()
        self.deselected, self.stopped, self._session = 0, False, None

    def pytest_sessionstart(self, session):
        self._session = session

    def pytest_collection_modifyitems(self, session, config, items):
        if not self.done:
            return
        drop = [i for i in items if i.nodeid in self.done]
        self.deselected = len(drop)
        if drop:
            config.hook.pytest_deselected(items=drop)
        items[:] = [i for i in items if i.nodeid not in self.done]

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors[report.nodeid] = str(report.longrepr)[-1500:]
        elif report.skipped:
            self.ids[report.nodeid + "::<module skipped>"] = "skipped"

    def pytest_runtest_logreport(self, report):
        cur = self.ids.get(report.nodeid)
        if hasattr(report, "wasxfail"):
            out = "xfailed" if report.skipped else "xpassed"
        elif report.when == "call":
            out = report.outcome
        elif report.failed:
            out = "error"
        elif report.skipped:
            out = "skipped"
        else:
            out = None
        if out is None:
            if cur is None:
                self.ids[report.nodeid] = "pending"
            return
        if cur in (None, "pending", "passed") or out == "error":
            self.ids[report.nodeid] = out
        if out in ("failed", "error"):
            self.longrepr[report.nodeid] = str(report.longrepr)[-800:]

    def pytest_runtest_logfinish(self, nodeid, location):
        if self.budget and time.monotonic() - self.t0 > self.budget and self._session is not None:
            self.stopped = True
            self._session.shouldstop = f"narrowf2 budget {self.budget}s reached"


def run(series, arm, budget):
    d = os.path.join(ROOT, "artifacts/narrowf2/suite", series)
    os.makedirs(d, exist_ok=True)
    prog_path = os.path.join(d, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"arm": arm, "parts": 0, "done": []}
    assert prog["arm"] == arm, (prog["arm"], arm)
    if prog.get("complete"):
        print("series", series, "already complete; nothing to run")
        return 0
    m = mirror(arm)
    root = m["root"]
    pkg = os.path.join(root, "tensor_cuda")
    n = prog["parts"] + 1
    part = os.path.join(d, f"part_{n}")
    os.makedirs(part)
    t0 = now()
    os.environ["PYTHONPATH"] = pkg
    os.environ.setdefault("TMPDIR", "/tmp/narrowf2_tmp")
    sys.path.insert(0, pkg)
    import tensor_cuda as tc
    assert os.path.realpath(tc._C.__file__) == os.path.realpath(os.path.join(pkg, "tensor_cuda", SO)), tc._C.__file__
    import pytest
    args = ["-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + root,
            "--basetemp=/tmp/narrowf2_tmp/pt/" + series + f"_{n}", "--junitxml=" + os.path.join(part, "junit.xml"),
            "-o", "junit_logging=all", "--continue-on-collection-errors"]
    for e in EXCLUDE:
        args += ["--ignore=" + os.path.join(root, e)]
    args += [os.path.join(root, "tensor_cuda/tests"), os.path.join(root, "tests")]
    plugin = Reports(set(prog["done"]), budget)
    os.chdir(root)
    rc = int(pytest.main(args, plugins=[plugin]))
    ran = dict(plugin.ids)
    counts = {}
    for v in ran.values():
        counts[v] = counts.get(v, 0) + 1
    res = {"series": series, "arm": arm, "part": n, "start": t0, "end": now(), "mirror": m, "pytest_exit": rc,
           "budget_stop": plugin.stopped, "deselected_already_run": plugin.deselected, "counts": counts,
           "collection_errors": plugin.collection_errors, "outcomes": ran, "failure_tails": plugin.longrepr,
           "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "TMPDIR", "PYTHONPATH")},
           "verify_after": verify(arm, root, json.load(open(os.path.join(ROOT, RECEIPT[arm]))))}
    json.dump(res, open(os.path.join(part, "result.json"), "w"), indent=1)
    prog["parts"] = n
    prog["done"] = sorted(set(prog["done"]) | {k for k in ran if not k.endswith("::<module skipped>")})
    prog["complete"] = not plugin.stopped
    json.dump(prog, open(prog_path, "w"), indent=1)
    if prog["complete"]:
        merged, colerr = {}, {}
        for k in range(1, n + 1):
            r = json.load(open(os.path.join(d, f"part_{k}", "result.json")))
            merged.update(r["outcomes"])
            colerr.update(r["collection_errors"])
        c = {}
        for v in merged.values():
            c[v] = c.get(v, 0) + 1
        json.dump({"series": series, "arm": arm, "module_sha256": m["module_sha256"], "parts": n, "counts": c,
                   "collection_errors": sorted(colerr), "outcomes": merged},
                  open(os.path.join(d, "outcomes.json"), "w"), indent=1)
    print("series", series, "part", n, "counts", counts, "complete", prog["complete"], "rc", rc,
          "collection errors", len(plugin.collection_errors))
    return 0


def compare(pb, pe, out):
    b = json.load(open(os.path.join(ROOT, "artifacts/narrowf2/suite", pb, "outcomes.json")))
    e = json.load(open(os.path.join(ROOT, "artifacts/narrowf2/suite", pe, "outcomes.json")))
    ids = sorted(set(b["outcomes"]) | set(e["outcomes"]))
    diff = {i: {"B": b["outcomes"].get(i), "E": e["outcomes"].get(i)} for i in ids
            if b["outcomes"].get(i) != e["outcomes"].get(i)}
    res = {"B": pb, "E": pe, "B_counts": b["counts"], "E_counts": e["counts"], "ids": len(ids),
           "B_collection_errors": b["collection_errors"], "E_collection_errors": e["collection_errors"],
           "differences": diff, "verdict": "PASS" if not diff and b["collection_errors"] == e["collection_errors"]
           else "FAIL"}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "differences"}, indent=1), "differences", len(diff))


def main():
    cmd = sys.argv[1]
    if cmd == "mirror":
        print(json.dumps(mirror(sys.argv[2]), indent=1)[:1500])
    elif cmd == "run":
        budget = int(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 0
        sys.exit(run(sys.argv[2], sys.argv[3], budget))
    elif cmd == "compare":
        compare(sys.argv[2], sys.argv[3], sys.argv[4])


if __name__ == "__main__":
    main()
