"""ENG9-A GA4/GA5 suite runner (arms B and E): scripts/eng8m1r2_suite.py with the literals listed in artifacts/eng9a/COPIED_SCRIPTS.json changed (BASE f934e7061, arms B/E, overlay, receipts, scratch, floors). ENG8-M1 r2 text: suite runner (arm P2): scripts/eng8m1_suite.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M4/M5 suite runner: scripts/eng8hf4_suite.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE b966fce66, arm P without overlay, receipts and scratch). ENG8H-F4 text: scripts/eng8hf3_suite.py with the literals in artifacts/eng8m1/r2/copied/eng8hf4_suite.py.diff changed (arm H3, its tree, receipts and scratch). ENG8H-F3 text: scripts/eng8hf2_suite.py with literals changed (arm H). ENG8H-F2 text: scripts/eng8hf1_suite.py with literals changed (arm G). ENG8H-F1 text: scripts/eng8h_suite.py with literals changed (arm F). ENG8-H text: GH6/GH7 suite runner, copied from ENG8-H's scripts/eng8h_suite.py (itself from ENG5's eng5_suite.py) with the
changes listed in artifacts/eng8h/COPIED_SCRIPTS.json: production's test suite (tensor_cuda/tests + tests/) per test ID for one
build, run inside that build's own suite tree instead of the worktree.

  python3 -B -P scripts/eng8h_suite.py tree <B|E>                 build /tmp/eng8h_tree_<arm> if absent, else verify it
  python3 -B -P scripts/eng8h_suite.py run <series> <B|E> [--budget <s>]

- Suite tree /tmp/eng8h_tree_<arm>: `git archive ed595ee10` of tensor_cuda, tests, scripts, tc_signal, pyproject.toml
  and every artifacts/<dir> a test file names (rule in TREE_RULE); arm E overlays this round's files (OVERLAY) from the
  worktree. The arm's receipted module is copied into the tree's package dir (sha256 must equal BUILD_<arm>.json, L103)
  and PYTHONPATH is the tree's tensor_cuda dir, so source-reading tests read the arm's own sources. The tree manifest
  (sha256 of every file before the module copy) is written beside it and re-checked on every run.
- pytest options, identical for both builds: -q -p no:cacheprovider -rfE --rootdir=<tree>
  --basetemp=/tmp/eng8h_pt/<series>_<n> --junitxml -o junit_logging=all --continue-on-collection-errors;
  excluded: tensor_cuda/tests/test_terrain_render.py (L40).
- Floors (L67/L164) before every run: MemAvailable >= 12 GB, /mnt/ForgeRealm >= 25 GB, / >= 20 GB free; a miss waits
  20 min in 60 s steps (ENG8H_FLOOR_ONCE=1, used on the GPU lines: no wait), then writes artifacts/eng8h/STOPPED.txt.
- --budget: GPU-line chunking (progress.json keeps the IDs already run; the next line continues).
- Writes artifacts/eng8h/suite/<series>/part_<n>/outcomes.json and the merged artifacts/eng8h/suite/<series>/outcomes.json.

Prior art: pytest's hook API; ENG3/ENG5 suite runners (this repo), whose report plugin this copies. No other prior art
known to me.
"""
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "f934e7061"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
PATHS = ["tensor_cuda", "tests", "scripts", "tc_signal", "pyproject.toml"]
OVERLAY = ["tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tensor_cuda/tests/test_eng8h_host_guard.py",
           "tensor_cuda/tests/test_eng9a_autograd_state.py", "tensor_cuda/tests/test_eng9a_verdict_import.py"] + sorted(
    "scripts/" + n for n in os.listdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    if n.startswith("eng9a_") and n.endswith(".py"))
FLOORS = {"/mnt/ForgeRealm": 40 * 10 ** 9, "/": 20 * 10 ** 9}
TREE_RULE = "artifacts/<d> is included when a tracked test file (tensor_cuda/tests, tests) names it after 'artifacts'; artifacts/narrowf2 is also always included (scripts/narrowi1_models.py:329 reads artifacts/narrowf2/gpu/<line>/VERDICT.json; ENG8-M1 round 1 M4: six test_g5_model_gpu_fit rows failed without it)"
EXCLUDE = ["tensor_cuda/tests/test_terrain_render.py"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def tree_dir(arm):
    return f"/tmp/eng9a_tree_{arm}"


def artifact_dirs():
    names = git("ls-tree", "--name-only", BASE, "artifacts/").decode().split()
    text = ""
    for f in git("ls-tree", "-r", "--name-only", BASE, "tensor_cuda/tests", "tests").decode().split():
        if f.endswith((".py", ".txt", ".json")):
            text += git("show", f"{BASE}:{f}").decode(errors="replace")
    keep = []
    for n in names:
        d = n.split("/", 1)[1]
        if d == "narrowf2" or re.search(r'(artifacts["\' /,)]+)' + re.escape(d) + r'\b', text) or re.search(r'["\']' + re.escape(d) + r'["\']', text):
            keep.append(n)
    return keep


def manifest(tree):
    rows = {}
    for d, dirs, names in os.walk(tree):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".pytest_cache"))
        for n in sorted(names):
            p = os.path.join(d, n)
            rel = os.path.relpath(p, tree)
            if rel == f"tensor_cuda/tensor_cuda/{SO}" or n.endswith(".pyc") or os.path.islink(p):
                continue
            rows[rel] = sha(p)
    return rows


def build_tree(arm):
    tree = tree_dir(arm)
    arts = artifact_dirs()
    os.makedirs(tree)
    tarfile.open(fileobj=io.BytesIO(git("archive", BASE, *PATHS, *arts))).extractall(tree, filter="data")
    over = []
    if arm == "E":
        for rel in OVERLAY:
            src = os.path.join(ROOT, rel)
            files = [src] if os.path.isfile(src) else [os.path.join(d, n) for d, _, ns in os.walk(src) for n in ns
                                                       if "__pycache__" not in d and not n.endswith((".so", ".pyc"))]
            for f in sorted(files):
                r = os.path.relpath(f, ROOT)
                os.makedirs(os.path.dirname(os.path.join(tree, r)), exist_ok=True)
                shutil.copyfile(f, os.path.join(tree, r))
                over.append(r)
    man = manifest(tree)
    rec = {"arm": arm, "base": BASE, "paths": PATHS, "artifact_dirs": arts, "rule": TREE_RULE, "overlay": over,
           "files": len(man), "manifest_sha256": hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest(),
           "manifest": man}
    out = os.path.join(ROOT, f"artifacts/eng9a/suite/TREE_{arm}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        old = json.load(open(out))
        if old["manifest_sha256"] != rec["manifest_sha256"]:
            raise SystemExit(f"REFUSED: rebuilt tree {arm} differs from the receipted tree manifest")
    else:
        json.dump(rec, open(out, "w"), indent=1)
    return rec


def ensure_tree(arm):
    tree = tree_dir(arm)
    out = os.path.join(ROOT, f"artifacts/eng9a/suite/TREE_{arm}.json")
    if not os.path.isdir(tree):
        build_tree(arm)
    receipt = json.load(open(out))
    want, now = receipt["manifest"], manifest(tree)
    moved = [k for k in want if now.get(k) != want[k]]
    if moved:
        raise SystemExit(f"REFUSED: {tree} differs from TREE_{arm}.json at {moved[:5]} ({len(moved)} files)")
    want = receipt["manifest_sha256"]
    rec = json.load(open(os.path.join(ROOT, f"artifacts/eng9a/build/BUILD_{arm}.json")))
    mod = os.path.join(ROOT, "tensor_cuda/build-eng9a", arm, "module", SO)
    if sha(mod) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {mod} sha256 differs from BUILD_{arm}.json")
    dst = os.path.join(tree, "tensor_cuda/tensor_cuda", SO)
    if not os.path.exists(dst) or sha(dst) != rec["module_sha256"]:
        shutil.copyfile(mod, dst + ".eng8h")
        os.replace(dst + ".eng8h", dst)
    for rel, h in rec["sources"].items():
        if h != sha(os.path.join(tree, rel)):
            raise SystemExit(f"REFUSED: tree {arm} source {rel} differs from the module's build receipt")
    return tree, rec["module_sha256"], want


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
            self._session.shouldstop = f"eng8h budget {self.budget}s reached"


def floors_guard(step):
    for _ in range(1 if os.environ.get("ENG8H_FLOOR_ONCE") else 21):
        with open("/proc/meminfo") as f:
            avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
        miss = [f"MemAvailable {avail} kB < 12 GB"] if avail < 12 * 1024 * 1024 else []
        miss += [f"{p} free < {v} B" for p, v in FLOORS.items() if shutil.disk_usage(p).free < v]
        if not miss:
            return
        if os.environ.get("ENG8H_FLOOR_ONCE"):
            break
        time.sleep(60)
    with open(os.path.join(ROOT, "artifacts/eng9a/STOPPED.txt"), "a") as f:
        f.write(f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} STOP before {step}: {'; '.join(miss)}\n")
    raise SystemExit(f"STOP before {step}: {miss}")


def run(series, arm, budget):
    floors_guard(f"suite {series}")
    d = os.path.join(ROOT, "artifacts/eng9a/suite", series)
    os.makedirs(d, exist_ok=True)
    prog_path = os.path.join(d, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"arm": arm, "parts": 0, "done": []}
    assert prog["arm"] == arm, (prog["arm"], arm)
    if prog.get("complete"):
        print("series", series, "already complete; nothing to run")
        return 0
    n = prog["parts"] + 1
    part = os.path.join(d, f"part_{n}")
    if os.path.isdir(part) and not os.path.exists(os.path.join(part, "outcomes.json")):
        os.rename(part, part + ".incomplete_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    os.makedirs(part)
    tree, module_sha, man_sha = ensure_tree(arm)
    t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pkg_parent = os.path.join(tree, "tensor_cuda")
    os.environ["PYTHONPATH"] = pkg_parent
    os.environ["TMPDIR"] = "/tmp/eng9a_tmp/suite"
    os.makedirs("/tmp/eng9a_tmp/suite", exist_ok=True)
    sys.path.insert(0, pkg_parent)
    import tensor_cuda as tc
    assert os.path.realpath(tc._C.__file__) == os.path.realpath(os.path.join(pkg_parent, "tensor_cuda", SO))
    import pytest
    args = ["-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + tree,
            "--basetemp=/tmp/eng9a_pt/" + series + f"_{n}", "--junitxml=" + os.path.join(part, "junit.xml"),
            "-o", "junit_logging=all", "--continue-on-collection-errors"]
    for e in EXCLUDE:
        args += ["--ignore=" + os.path.join(tree, e)]
    args += [os.path.join(tree, "tensor_cuda/tests"), os.path.join(tree, "tests")]
    plugin = Reports(set(prog["done"]), budget)
    os.chdir(tree)
    before = manifest(tree)
    rc = int(pytest.main(args, plugins=[plugin]))
    after = manifest(tree)
    writes = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    ran = dict(plugin.ids)
    counts = {}
    for v in ran.values():
        counts[v] = counts.get(v, 0) + 1
    res = {"series": series, "arm": arm, "part": n, "start": t0,
           "end": datetime.datetime.now(datetime.timezone.utc).isoformat(), "tree": tree,
           "tree_manifest_sha256": man_sha, "module_sha256": module_sha,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "budget_s": budget,
           "stopped_by_budget": plugin.stopped, "deselected_already_run": plugin.deselected, "pytest_args": args,
           "pytest_exit": rc, "counts": counts, "n_ids": len(ran), "collection_errors": plugin.collection_errors,
           "outcomes": ran, "failures": plugin.longrepr, "tree_writes_by_tests": writes}
    with open(os.path.join(part, "outcomes.json"), "w") as f:
        json.dump(res, f, indent=1)
    prog["parts"] = n
    prog["done"] = sorted(set(prog["done"]) | {k for k in ran if not k.endswith("::<module skipped>")})
    prog["complete"] = not plugin.stopped
    with open(prog_path, "w") as f:
        json.dump(prog, f)
    merged, coll, allw = {}, {}, []
    for i in range(1, n + 1):
        o = json.load(open(os.path.join(d, f"part_{i}", "outcomes.json")))
        merged.update(o["outcomes"])
        coll.update(o["collection_errors"])
        allw += o["tree_writes_by_tests"]
    mc = {}
    for v in merged.values():
        mc[v] = mc.get(v, 0) + 1
    with open(os.path.join(d, "outcomes.json"), "w") as f:
        json.dump({"series": series, "arm": arm, "parts": n, "complete": prog["complete"], "counts": mc,
                   "n_ids": len(merged), "collection_errors": coll, "outcomes": merged,
                   "tree_writes_by_tests": sorted(set(allw))}, f, indent=1)
    print("ENG8H suite", series, arm, "part", n, "exit", rc, counts, "complete", prog["complete"],
          "collection errors", len(plugin.collection_errors), "tree writes", len(writes), flush=True)
    return 0


def main():
    if sys.argv[1] == "tree":
        print(ensure_tree(sys.argv[2]))
        return 0
    budget = int(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 0
    return run(sys.argv[2], sys.argv[3], budget)


if __name__ == "__main__":
    sys.exit(main())
