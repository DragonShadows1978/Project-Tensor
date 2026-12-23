"""ENG9-M1 suite runner: scripts/eng9b_f1_suite.py with the changes listed in artifacts/eng9m1/COPIED_SCRIPTS.json.

  python3 -B -P scripts/eng9m1_suite.py tree <P|BF|B>
  python3 -B -P scripts/eng9m1_suite.py run <series> <P|BF> --lane <cpu99|cpuempty|gpu> [--group core|tcs] [--budget <s>]
                                            [--only <path>...]   (--only last)

P = a587cbb98 with engine P and tc_signal SF; BF = bbb556f72 with engine E and tc_signal SF; B = 903961130 with engine B
and its own tc_signal (the reference child of gf1_values_P and gf8_*_P; no suite series). Trees, basetemps and TMPDIR are
under /mnt/ForgeRealm/tmp/eng9m1_*; receipts under artifacts/eng9m1/suite/.

Prior art: pytest's hook API; ENG9-B's and ENG8's suite runners (this repo). No other prior art known to me.
"""
import datetime
import fnmatch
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
COMMITS = {"P": "a587cbb98", "BF": "bbb556f72", "B": "903961130"}
BUILDS = {"P": ("P", "SF"), "BF": ("E", "SF"), "B": ("B", "TCSIG")}
BUILD_DIRS = {"P": "artifacts/eng9m1/build", "E": "artifacts/eng9b/build", "SF": "artifacts/eng9b_f1/build",
              "B": "artifacts/eng9c/build", "TCSIG": "artifacts/eng9c/build"}
EB = "../tensor_fork_apa_wt_eng9b"
PKGS = {"P": "tensor_cuda/build-eng9m1/P/module", "E": EB + "/tensor_cuda/build-eng9b/E/pkg/tensor_cuda",
        "SF": EB + "/tc_signal/build-eng9b-f1/SF/pkg/tc_signal", "B": "tensor_cuda/build-eng9c/B/module",
        "TCSIG": "tensor_cuda/build-eng9c/tcsig/module"}
TC_SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
TS_SO = "_tc_signal.cpython-312-x86_64-linux-gnu.so"
PATHS = ["tensor_cuda", "tests", "scripts", "tc_signal", "pyproject.toml"]
OVERLAY = []
FLOORS = {"/mnt/ForgeRealm": 25 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9, "/tmp": 15 * 10 ** 9}
TREE_RULE = ("artifacts/<d> is included when a tracked test file (tensor_cuda/tests, tests) names it after "
             "'artifacts'; artifacts/narrowf2 is also always included (ENG8-M1's rule, unchanged)")
EXCLUDE = ["tensor_cuda/tests/test_terrain_render.py"]
GROUPS = {"core": ["tensor_cuda/tests", "tests"], "tcs": ["tc_signal/tests"]}
TARGETS = GROUPS["core"] + GROUPS["tcs"]
PYBIND_INC = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src/include"
REC = os.path.join(ROOT, "artifacts/eng9m1")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def tree_dir(arm):
    return f"/mnt/ForgeRealm/tmp/eng9m1_tree_{arm}"


def artifact_dirs(commit):
    names = git("ls-tree", "--name-only", commit, "artifacts/").decode().split()
    text = ""
    for f in git("ls-tree", "-r", "--name-only", commit, "tensor_cuda/tests", "tests").decode().split():
        if f.endswith((".py", ".txt", ".json")):
            text += git("show", f"{commit}:{f}").decode(errors="replace")
    keep = []
    for n in names:
        d = n.split("/", 1)[1]
        if d == "narrowf2" or re.search(r'(artifacts["\' /,)]+)' + re.escape(d) + r'\b', text) or \
                re.search(r'["\']' + re.escape(d) + r'["\']', text):
            keep.append(n)
    return keep


def manifest(tree):
    rows = {}
    for d, dirs, names in os.walk(tree):
        dirs[:] = sorted(x for x in dirs if x not in ("__pycache__", ".pytest_cache"))
        for n in sorted(names):
            p = os.path.join(d, n)
            rel = os.path.relpath(p, tree)
            if rel in (f"tensor_cuda/tensor_cuda/{TC_SO}", f"tc_signal/tc_signal/{TS_SO}") or n.endswith(".pyc") or \
                    os.path.islink(p):
                continue
            rows[rel] = sha(p)
    return rows


def overlay_files():
    out = []
    for pat in OVERLAY:
        if "*" in pat:
            d = os.path.join(ROOT, os.path.dirname(pat))
            out += sorted(os.path.join(os.path.dirname(pat), n) for n in os.listdir(d)
                          if fnmatch.fnmatch(n, os.path.basename(pat)))
        else:
            out.append(pat)
    return out


def build_tree(arm):
    tree, commit = tree_dir(arm), COMMITS[arm]
    arts = artifact_dirs(commit)
    os.makedirs(tree)
    tarfile.open(fileobj=io.BytesIO(git("archive", commit, *PATHS, *arts))).extractall(tree, filter="data")
    over = []
    if arm == "P":
        for r in overlay_files():
            os.makedirs(os.path.dirname(os.path.join(tree, r)), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, r), os.path.join(tree, r))
            over.append({"path": r, "sha256": sha(os.path.join(ROOT, r))})
    man = manifest(tree)
    rec = {"arm": arm, "commit": git("rev-parse", commit).decode().strip(), "paths": PATHS, "artifact_dirs": arts, "rule": TREE_RULE, "overlay": over,
           "files": len(man), "manifest_sha256": hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest(),
           "manifest": man}
    out = os.path.join(REC, f"suite/TREE_{arm}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        if json.load(open(out))["manifest_sha256"] != rec["manifest_sha256"]:
            raise SystemExit(f"REFUSED: rebuilt tree {arm} differs from the receipted tree manifest")
    else:
        json.dump(rec, open(out, "w"), indent=1)
    return rec


def place(arm, build, pkg, so):
    rec = json.load(open(os.path.join(ROOT, BUILD_DIRS[build], f"BUILD_{build}.json")))
    mod = os.path.join(ROOT, PKGS[build], so)
    if sha(mod) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {mod} differs from BUILD_{build}.json")
    dst = os.path.join(tree_dir(arm), pkg, pkg, so)
    if not os.path.exists(dst) or sha(dst) != rec["module_sha256"]:
        shutil.copyfile(mod, dst + ".eng9m1")
        os.replace(dst + ".eng9m1", dst)
    return rec["module_sha256"]


def ensure_tree(arm):
    tree = tree_dir(arm)
    out = os.path.join(REC, f"suite/TREE_{arm}.json")
    if not os.path.isdir(tree):
        build_tree(arm)
    receipt = json.load(open(out))
    now = manifest(tree)
    moved = [k for k in receipt["manifest"] if now.get(k) != receipt["manifest"][k]]
    if moved:
        raise SystemExit(f"REFUSED: {tree} differs from TREE_{arm}.json at {moved[:5]} ({len(moved)} files)")
    tcb, tsb = BUILDS[arm]
    mods = {"tensor_cuda": place(arm, tcb, "tensor_cuda", TC_SO), "tc_signal": place(arm, tsb, "tc_signal", TS_SO)}
    return tree, mods, receipt["manifest_sha256"]


def l58_excluded(tree):
    hits = set()
    for t in TARGETS:
        for d, _, ns in os.walk(os.path.join(tree, t)):
            for n in ns:
                if n.endswith(".py") and "CUDA_VISIBLE_DEVICES" in open(os.path.join(d, n), errors="replace").read():
                    hits.add(os.path.relpath(os.path.join(d, n), tree))
    support = {os.path.basename(os.path.dirname(h)) for h in hits if not os.path.basename(h).startswith("test_")}
    files = set(h for h in hits if os.path.basename(h).startswith("test_"))
    for t in TARGETS:
        for d, _, ns in os.walk(os.path.join(tree, t)):
            for n in ns:
                if n.startswith("test_") and n.endswith(".py"):
                    txt = open(os.path.join(d, n), errors="replace").read()
                    if any(s in txt for s in support):
                        files.add(os.path.relpath(os.path.join(d, n), tree))
    return sorted(files), sorted(hits)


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
            self._session.shouldstop = f"eng9m1 budget {self.budget}s reached"


def floors_guard(step):
    miss = []
    for _ in range(1 if os.environ.get("ENG9M1_FLOOR_ONCE") else 31):
        with open("/proc/meminfo") as f:
            avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
        miss = [f"MemAvailable {avail} kB < 12 GB"] if avail < 12 * 1024 * 1024 else []
        miss += [f"{p} free < {v} B" for p, v in FLOORS.items() if shutil.disk_usage(p).free < v]
        if not miss:
            return
        if os.environ.get("ENG9M1_FLOOR_ONCE"):
            break
        time.sleep(60)
    with open(os.path.join(REC, "STOPPED.txt"), "a") as f:
        f.write(f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} STOP before {step}: {'; '.join(miss)}\n")
    raise SystemExit(f"STOP before {step}: {miss}")


def run(series, arm, lane, budget, only, group="core"):
    floors_guard(f"suite {series}")
    d = os.path.join(REC, "suite", series)
    os.makedirs(d, exist_ok=True)
    prog_path = os.path.join(d, "progress.json")
    prog = json.load(open(prog_path)) if os.path.exists(prog_path) else {"arm": arm, "lane": lane, "group": group,
                                                                         "parts": 0, "done": []}
    assert prog["arm"] == arm and prog["lane"] == lane and prog.get("group", "core") == group, (prog, arm, lane, group)
    if prog.get("complete"):
        print("series", series, "already complete; nothing to run")
        return 0
    n = prog["parts"] + 1
    part = os.path.join(d, f"part_{n}")
    if os.path.isdir(part) and not os.path.exists(os.path.join(part, "outcomes.json")):
        os.rename(part, part + ".incomplete_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    os.makedirs(part)
    tree, mods, man_sha = ensure_tree(arm)
    t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pp = [os.path.join(tree, "tensor_cuda"), os.path.join(tree, "tc_signal")]
    os.environ["PYTHONPATH"] = os.pathsep.join(pp)
    os.environ["TMPDIR"] = "/mnt/ForgeRealm/tmp/eng9m1_tmp/suite"
    os.environ["TC_SIGNAL_PYBIND11_INCLUDE"] = PYBIND_INC
    os.makedirs("/mnt/ForgeRealm/tmp/eng9m1_pt", exist_ok=True)
    os.makedirs("/mnt/ForgeRealm/tmp/eng9m1_tmp/suite", exist_ok=True)
    for p in reversed(pp):
        sys.path.insert(0, p)
    import tensor_cuda as tc
    assert os.path.realpath(tc._C.__file__) == os.path.realpath(os.path.join(tree, "tensor_cuda/tensor_cuda", TC_SO))
    import pytest
    excl, hits = l58_excluded(tree) if lane == "none" else ([], [])
    args = ["-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + tree,
            "--basetemp=/mnt/ForgeRealm/tmp/eng9m1_pt/" + series + f"_{n}", "--junitxml=" + os.path.join(part, "junit.xml"),
            "-o", "junit_logging=all", "--continue-on-collection-errors"]
    for e in EXCLUDE + excl:
        args += ["--ignore=" + os.path.join(tree, e)]
    if only:
        args += [os.path.join(tree, o) for o in only]
    else:
        args += [os.path.join(tree, t) for t in GROUPS[group]]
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
    res = {"series": series, "arm": arm, "lane": lane, "group": group, "part": n, "start": t0,
           "end": datetime.datetime.now(datetime.timezone.utc).isoformat(), "tree": tree,
           "tree_manifest_sha256": man_sha, "modules": mods,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "budget_s": budget,
           "l58_excluded_files": excl, "l58_hits": hits, "only": only,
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
    merged, coll, allw, fails = {}, {}, [], {}
    for i in range(1, n + 1):
        o = json.load(open(os.path.join(d, f"part_{i}", "outcomes.json")))
        merged.update(o["outcomes"])
        coll.update(o["collection_errors"])
        fails.update(o["failures"])
        allw += o["tree_writes_by_tests"]
    mc = {}
    for v in merged.values():
        mc[v] = mc.get(v, 0) + 1
    with open(os.path.join(d, "outcomes.json"), "w") as f:
        json.dump({"series": series, "arm": arm, "lane": lane, "group": group, "parts": n, "complete": prog["complete"], "counts": mc,
                   "n_ids": len(merged), "modules": mods, "l58_excluded_files": excl, "collection_errors": coll,
                   "outcomes": merged, "failures": fails, "tree_writes_by_tests": sorted(set(allw))}, f, indent=1)
    print("ENG9-M1 suite", series, arm, lane, "part", n, "exit", rc, counts, "complete", prog["complete"],
          "collection errors", len(plugin.collection_errors), "tree writes", len(writes), flush=True)
    return 0


def main():
    if sys.argv[1] == "tree":
        print(ensure_tree(sys.argv[2])[1:])
        return 0
    a = sys.argv
    budget = int(a[a.index("--budget") + 1]) if "--budget" in a else 0
    lane = a[a.index("--lane") + 1]
    only = a[a.index("--only") + 1:] if "--only" in a else []
    group = a[a.index("--group") + 1] if "--group" in a else "core"
    return run(a[2], a[3], lane, budget, only, group)


if __name__ == "__main__":
    sys.exit(main())
