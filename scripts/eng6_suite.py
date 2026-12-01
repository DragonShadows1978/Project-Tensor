"""ENG6 G4 suite runner: production's test suite (tensor_cuda/tests + tests/) per test ID, for one build.

  python3 -B -P scripts/eng6_suite.py <series> <arm B|EF4> [--budget <seconds>]

ENG6-F1: the worktree's engine is Build EF1, so every run restores EF1 (RESTORE) and sha-checks against BUILD_EF1.json.
ENG6-F2: the worktree's engine is Build EF3 (RESTORE); FILES adds gemm_apa.cu and the package __init__.py, the other
sources that differ between Build B and EF3, so arms E and EF1 (whose suite_src lacks them) are no longer served.
ENG6-F3: the worktree's engine is Build EF4 (RESTORE); FILES adds ops.cpp (EF4 changes it), so arms B and EF4 are served.

Copied from ENG5-F2's scripts/eng5_f2_suite.py (tensor_fork_apa_wt_eng5), paths and arms changed. Before the run it
installs the arm's engine files and module into the worktree (L128; the suite has source-reading tests), each module
checked against its build receipt (L103), and after the run (and on any error) Build E's files and module are put
back and the whole engine tree sha-checked against BUILD_E.json's source map.
  B: artifacts/eng6/suite_src/B/* (git show 7a21f68e:<file>, read-only git) + tensor_cuda/build-eng6/B/module/<so>
  E: artifacts/eng6/suite_src/E/* (this round's final files)          + tensor_cuda/build-eng6/E/module/<so>
pytest options, identical for both builds: -q -p no:cacheprovider -rfE --rootdir --basetemp=/tmp/eng6_tmp/pt/<series>_<n>
--junitxml -o junit_logging=all --continue-on-collection-errors; excluded: this round's own test file and
tensor_cuda/tests/test_terrain_render.py (L40: it writes tracked artifacts/wo*.ppm files; excluded and listed).
--budget: GPU-line chunking (progress.json keeps the IDs already run).

Prior art: pytest's hook API; ENG3/ENG5 suite runners (this repo), whose report plugin this copies. PEP 578 audit hooks
for the L64 read audit (ENG6_READ_AUDIT=1).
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
PKG_PARENT = os.path.join(ROOT, "tensor_cuda")
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
MODULE = os.path.join(PKG_PARENT, "tensor_cuda", SO)
FILES = ["tensor_cuda/src/kernels.cu", "tensor_cuda/src/conv.cu", "tensor_cuda/src/bindings.cpp",
         "tensor_cuda/include/tc/core.h", "tensor_cuda/src/gemm_apa.cu", "tensor_cuda/tensor_cuda/__init__.py",
         "tensor_cuda/src/ops.cpp"]
SRC = {"B": "artifacts/eng6/suite_src/B", "E": "artifacts/eng6/suite_src/E", "EF1": "artifacts/eng6/suite_src/EF1",
       "EF3": "artifacts/eng6/suite_src/EF3", "EF4": "artifacts/eng6/suite_src/EF4"}
RECEIPT = {"B": "artifacts/eng6/build/BUILD_B.json", "E": "artifacts/eng6/build/BUILD_E.json",
           "EF1": "artifacts/eng6/build/BUILD_EF1.json", "EF3": "artifacts/eng6/build/BUILD_EF3.json",
           "EF4": "artifacts/eng6/build/BUILD_EF4.json"}
RESTORE = "EF4"
EXCLUDE = ["tensor_cuda/tests/test_eng6_operand_contracts.py", "tensor_cuda/tests/test_terrain_render.py"]
SKIP_STATUS = ("artifacts/eng6/", "tensor_cuda/build-eng6/", "logs/eng6_", "scripts/eng6_",
               "tensor_cuda/tests/test_eng6_operand_contracts.py", "tensor_cuda/tests/support/eng6_free_inject.c") \
    + tuple(FILES)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def install(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPT[arm])))
    mod = os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "module", SO)
    if sha(mod) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {mod} sha256 differs from {RECEIPT[arm]}")
    got = {}
    for f in FILES:
        src = os.path.join(ROOT, SRC[arm], f.replace("/", "__"))
        dst = os.path.join(ROOT, f)
        shutil.copyfile(src, dst)
        got[f] = sha(dst)
        assert got[f] == rec["sources"][f], (arm, f)
    tmp = MODULE + ".eng6tmp"
    shutil.copyfile(mod, tmp)
    os.replace(tmp, MODULE)
    got["module"] = sha(MODULE)
    assert got["module"] == rec["module_sha256"]
    return got


def l128_check():
    rec = json.load(open(os.path.join(ROOT, RECEIPT[RESTORE])))
    diffs = {f: {"want": h, "got": (sha(os.path.join(ROOT, f)) if os.path.exists(os.path.join(ROOT, f)) else None)}
             for f, h in rec["sources"].items()
             if not os.path.exists(os.path.join(ROOT, f)) or sha(os.path.join(ROOT, f)) != h}
    mod = sha(MODULE)
    return {"files_checked": len(rec["sources"]), "differing": diffs, "module": mod,
            "module_matches": mod == rec["module_sha256"], "ok": not diffs and mod == rec["module_sha256"]}


def git_status():
    r = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "-uall"], capture_output=True, text=True)
    return sorted(l for l in r.stdout.splitlines() if not any(s in l for s in SKIP_STATUS))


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
            self._session.shouldstop = f"eng6 budget {self.budget}s reached"


def main():
    series, arm = sys.argv[1], sys.argv[2]
    budget = int(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 0
    d = os.path.join(ROOT, "artifacts/eng6/g4", series)
    os.makedirs(d, exist_ok=True)
    prog_path = os.path.join(d, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"arm": arm, "parts": 0, "done": []}
    assert prog["arm"] == arm, (prog["arm"], arm)
    if prog.get("complete"):
        print("series", series, "already complete; nothing to run")
        return 0
    n = prog["parts"] + 1
    part = os.path.join(d, f"part_{n}")
    os.makedirs(part)
    before = git_status()
    t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
    audit = {}
    try:
        installed = install(arm)
        os.environ["PYTHONPATH"] = PKG_PARENT
        os.environ.setdefault("TMPDIR", "/tmp/eng6_tmp")
        sys.path.insert(0, PKG_PARENT)
        import tensor_cuda as tc
        assert os.path.realpath(tc._C.__file__) == os.path.realpath(MODULE), tc._C.__file__
        import pytest
        args = ["-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + ROOT,
                "--basetemp=/tmp/eng6_tmp/pt/" + series + f"_{n}", "--junitxml=" + os.path.join(part, "junit.xml"),
                "-o", "junit_logging=all", "--continue-on-collection-errors"]
        for e in EXCLUDE:
            args += ["--ignore=" + os.path.join(ROOT, e)]
        args += [os.path.join(ROOT, "tensor_cuda/tests"), os.path.join(ROOT, "tests")]
        plugin = Reports(set(prog["done"]), budget)
        if os.environ.get("ENG6_READ_AUDIT"):
            def _hook(event, a, _root=os.path.realpath(ROOT) + os.sep):
                if event == "open" and a and isinstance(a[0], (str, bytes)):
                    path = a[0].decode(errors="replace") if isinstance(a[0], bytes) else a[0]
                    mode = a[1] if len(a) > 1 else "r"
                    real = os.path.realpath(path) if not path.startswith("/proc/") else path
                    if not real.startswith(_root):
                        k = (real, "w" if (isinstance(mode, str) and any(c in mode for c in "wax+")) or
                             (isinstance(mode, int) and mode & (os.O_WRONLY | os.O_RDWR)) else "r")
                        audit[k] = audit.get(k, 0) + 1
            sys.addaudithook(_hook)
        os.chdir(ROOT)
        rc = int(pytest.main(args, plugins=[plugin]))
    finally:
        restored = install(RESTORE)
        tree_check = l128_check()
    after = git_status()
    ran = dict(plugin.ids)
    counts = {}
    for v in ran.values():
        counts[v] = counts.get(v, 0) + 1
    res = {"series": series, "arm": arm, "part": n, "start": t0,
           "end": datetime.datetime.now(datetime.timezone.utc).isoformat(), "installed": installed,
           "restored_arm": RESTORE, "restored": restored, "l128_tree_check": tree_check,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "budget_s": budget,
           "stopped_by_budget": plugin.stopped, "deselected_already_run": plugin.deselected, "pytest_args": args,
           "pytest_exit": rc, "counts": counts, "n_ids": len(ran), "collection_errors": plugin.collection_errors,
           "outcomes": ran, "failures": plugin.longrepr, "git_status_before": before, "git_status_after": after,
           "worktree_writes_by_tests": sorted(set(after) - set(before))}
    if os.environ.get("ENG6_READ_AUDIT"):
        res["read_audit_outside_worktree"] = {"note": "this process only; counts per (path, mode)",
                                              "rows": sorted([[p, m, c] for (p, m), c in audit.items()])}
    with open(os.path.join(part, "outcomes.json"), "w") as f:
        json.dump(res, f, indent=1)
    prog["parts"] = n
    prog["done"] = sorted(set(prog["done"]) | {k for k in ran if not k.endswith("::<module skipped>")})
    prog["complete"] = not plugin.stopped
    with open(prog_path, "w") as f:
        json.dump(prog, f)
    merged, coll, writes = {}, {}, []
    for i in range(1, n + 1):
        o = json.load(open(os.path.join(d, f"part_{i}", "outcomes.json")))
        merged.update(o["outcomes"])
        coll.update(o["collection_errors"])
        writes += o["worktree_writes_by_tests"]
    mc = {}
    for v in merged.values():
        mc[v] = mc.get(v, 0) + 1
    with open(os.path.join(d, "outcomes.json"), "w") as f:
        json.dump({"series": series, "arm": arm, "parts": n, "complete": prog["complete"], "counts": mc,
                   "n_ids": len(merged), "collection_errors": coll, "outcomes": merged,
                   "worktree_writes_by_tests": sorted(set(writes))}, f, indent=1)
    print("ENG6 suite", series, arm, "part", n, "exit", rc, counts, "complete", prog["complete"],
          "collection errors", len(plugin.collection_errors), "new worktree writes", res["worktree_writes_by_tests"],
          "l128 ok", tree_check["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
