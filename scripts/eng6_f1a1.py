"""ENG6-F1 Amendment 1 helper (orders/ENG6_F1_A1_WRAPPER_ORDER.md): the EF2 tree, its package, m14, the module
comparison, Build B's G1 record and the embedding suite subset.

  python3 -B -P scripts/eng6_f1a1.py tree                 /tmp/eng6_src_EF2 from the worktree (sha-checked against
                                                           BUILD_EF1.json), A1.2's hunk applied, source_F1A1.diff
  python3 -B -P scripts/eng6_f1a1.py pkg                  tensor_cuda/build-eng6/EF2/pkg from the built EF2 tree
  python3 -B -P scripts/eng6_f1a1.py cmpmod               EF2's module against EF1's, byte for byte
  python3 -B -P scripts/eng6_f1a1.py m14                  tensor_cuda/build-eng6/m14_wrapper_uploads_first/pkg: EF2's
                                                           package with MUTANTS.json's m14 hunk (Python only)
  python3 -B -P scripts/eng6_f1a1.py brecord              Build B's G1 record over every row, compared with F1's record
  python3 -B -P scripts/eng6_f1a1.py subset <B|EF2>       the census test IDs on one arm's package, CUDA hidden
  python3 -B -P scripts/eng6_f1a1.py subset_compare

Nothing here writes the worktree's engine tree or package: the lead's F1 GPU lines (g4f) install into and sha-check
that tree against BUILD_EF1.json while they run.

Prior art: ENG6's eng6_mutants.py / eng6_suite.py (this repo), whose tree copy and per-ID report this follows;
mutation testing (DeMillo, Lipton and Sayward, 1978).
"""
import datetime
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "artifacts/eng6")
BUILDS = os.path.join(ROOT, "tensor_cuda/build-eng6")
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
TREE = "/tmp/eng6_src_EF2/tensor_cuda"
INIT = "tensor_cuda/tensor_cuda/__init__.py"
M14 = "m14_wrapper_uploads_first"
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR="/tmp/eng6_tmp")
OLD = '''def embedding(weight, idx):
    if not isinstance(idx, Tensor):
        idx = _C.tensor(np.ascontiguousarray(np.asarray(idx, dtype=np.int64)), "cuda", False)
    return _C.embedding(weight, idx)
'''
NEW = '''def embedding(weight, idx):
    if not isinstance(idx, Tensor):
        host = np.ascontiguousarray(np.asarray(idx, dtype=np.int64))
        if isinstance(weight, Tensor):  # ENG6-F1-A1 (ENG6R-F11); prior art: ENG2-A2's check-before-allocate order
            if len(weight.shape) == 0:
                raise RuntimeError("embedding: weight must have rank >= 1 (got a rank-0 tensor)")
            if weight.shape[0] == 0 and host.size > 0:
                raise RuntimeError(f"embedding: weight has 0 rows (V = 0), so each of idx's {host.size} indices "
                                   "is out of range")
        idx = _C.tensor(host, "cuda", False)
    return _C.embedding(weight, idx)
'''
CENSUS_IDS = [
    "tensor_cuda/tests/test_nn_phase3.py::test_embedding_lookup_and_grad",
    "tensor_cuda/tests/test_integration.py::test_tiny_lm_trains_and_checkpoints",
    "tensor_cuda/tests/test_ext_phase7.py::test_weight_tie_single_update",
]
SOURCE_READERS = ["tensor_cuda/tests/test_apa_p1f1_cpu.py", "tensor_cuda/tests/test_apa_p1f2_cpu.py"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_once(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"REFUSED: {path} exists (write-once)")
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def replace_once(path, old, new, label):
    src = open(path).read()
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"REFUSED: {label} hunk occurs {n} times in {path}")
    open(path, "w").write(src.replace(old, new))


def udiff(a_text, b_text, a_label, b_label):
    return "".join(difflib.unified_diff(a_text.splitlines(True), b_text.splitlines(True), a_label, b_label))


def tree():
    ef1 = json.load(open(os.path.join(A, "build/BUILD_EF1.json")))
    bad = [f for f, h in ef1["sources"].items() if sha(os.path.join(ROOT, f)) != h]
    if bad:
        raise SystemExit(f"REFUSED: worktree engine files differ from BUILD_EF1.json (a g4f line may be running): {bad}")
    if os.path.exists(os.path.dirname(TREE)):
        raise SystemExit(f"REFUSED: {os.path.dirname(TREE)} exists (write-once)")
    os.makedirs(TREE)
    shutil.copy2(os.path.join(ROOT, "tensor_cuda/CMakeLists.txt"), os.path.join(TREE, "CMakeLists.txt"))
    for x in ("src", "include", "tensor_cuda"):
        shutil.copytree(os.path.join(ROOT, "tensor_cuda", x), os.path.join(TREE, x),
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.eng6tmp"))
    copied = {f: sha(os.path.join(TREE, f.split("/", 1)[1])) for f in ef1["sources"]}
    assert copied == ef1["sources"], "copy differs from BUILD_EF1.json"
    dst = os.path.join(TREE, "tensor_cuda/__init__.py")
    before = open(dst).read()
    replace_once(dst, OLD, NEW, "A1.2")
    d = udiff(before, open(dst).read(), "a/" + INIT, "b/" + INIT)
    out = os.path.join(A, "source_F1A1.diff")
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists")
    open(out, "w").write(d)
    print("tree", TREE, "init sha256", sha(dst), "diff", out, sha(out))


def copy_pkg(src_pkg_dir, arm):
    dst = os.path.join(BUILDS, arm, "pkg", "tensor_cuda")
    if os.path.exists(os.path.dirname(dst)):
        raise SystemExit(f"REFUSED: {os.path.dirname(dst)} exists (write-once)")
    shutil.copytree(src_pkg_dir, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def pkg():
    rec = json.load(open(os.path.join(A, "build/BUILD_EF2.json")))
    dst = copy_pkg(os.path.join(TREE, "tensor_cuda"), "EF2")
    assert sha(os.path.join(dst, SO)) == rec["module_sha256"]
    assert sha(os.path.join(dst, "__init__.py")) == rec["sources"][INIT]
    print("pkg", dst, rec["module_sha256"])


def cmpmod():
    a = os.path.join(BUILDS, "EF1/module", SO)
    b = os.path.join(BUILDS, "EF2/module", SO)
    ra, rb = open(a, "rb").read(), open(b, "rb").read()
    first = next((i for i in range(min(len(ra), len(rb))) if ra[i] != rb[i]), None)
    ef1 = json.load(open(os.path.join(A, "build/BUILD_EF1.json")))
    ef2 = json.load(open(os.path.join(A, "build/BUILD_EF2.json")))
    src_diff = sorted(k for k in set(ef1["sources"]) | set(ef2["sources"])
                      if ef1["sources"].get(k) != ef2["sources"].get(k))
    res = {"time": now(), "EF1": {"path": os.path.relpath(a, ROOT), "sha256": sha(a), "bytes": len(ra),
                                  "receipt_sha256": ef1["module_sha256"]},
           "EF2": {"path": os.path.relpath(b, ROOT), "sha256": sha(b), "bytes": len(rb),
                   "receipt_sha256": ef2["module_sha256"]},
           "byte_identical": ra == rb, "first_differing_offset": first if ra != rb else None,
           "source_files_differing_EF1_vs_EF2": src_diff}
    write_once(os.path.join(A, "build/MODULE_COMPARE_F1A1.json"), res)
    print(json.dumps(res, indent=1))


def m14():
    spec = {m["id"]: m for m in json.load(open(os.path.join(A, "MUTANTS.json")))["mutants"]}[M14]
    dst = copy_pkg(os.path.join(BUILDS, "EF2/pkg/tensor_cuda"), M14)
    init = os.path.join(dst, "__init__.py")
    before = open(init).read()
    replace_once(init, spec["old"], spec["new"], M14)
    os.makedirs(os.path.join(A, "mutants"), exist_ok=True)
    dpath = os.path.join(A, "mutants", f"{M14}_source_F1A1.diff")
    if os.path.exists(dpath):
        raise SystemExit(f"REFUSED: {dpath} exists")
    open(dpath, "w").write(udiff(before, open(init).read(), "a/EF2/" + INIT, "b/" + M14 + "/" + INIT))
    ef2 = json.load(open(os.path.join(A, "build/BUILD_EF2.json")))
    rec = {"arm": M14, "time": now(), "kind": "Python-only mutant: EF2's package with one hunk in __init__.py; "
                                              "no native build, the module is EF2's",
           "package": os.path.relpath(dst, ROOT), "module_sha256": sha(os.path.join(dst, SO)),
           "module_equals_EF2": sha(os.path.join(dst, SO)) == ef2["module_sha256"],
           "init_sha256": sha(init), "EF2_init_sha256": ef2["sources"][INIT], "diff": os.path.relpath(dpath, ROOT)}
    write_once(os.path.join(A, f"build/BUILD_{M14}.json"), rec)
    print(json.dumps(rec, indent=1))


def brecord():
    out = os.path.join(A, "g1/B_cpu_probe_F1A1.json")
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists")
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng6_probe.py"),
                    os.path.join(BUILDS, "B/pkg"), out], env=ENV, check=True, timeout=1500)
    new = {r["key"]: r for r in json.load(open(out))["rows"]}
    old = {r["key"]: r for r in json.load(open(os.path.join(A, "g1/B_cpu_probe_F1.json")))["rows"]}
    fields = ("outcome", "exc_type", "message", "result", "values", "cuda_calls", "cuda_calls_incl_operands", "signal")
    diffs = {k: {f: [old[k].get(f), new[k].get(f)] for f in fields if old[k].get(f) != new[k].get(f)}
             for k in old if k in new}
    res = {"time": now(), "old": "artifacts/eng6/g1/B_cpu_probe_F1.json", "new": os.path.relpath(out, ROOT),
           "fields": fields, "rows_old": len(old), "rows_new": len(new), "missing_in_new": sorted(set(old) - set(new)),
           "added_in_new": sorted(set(new) - set(old)), "rows_differing": {k: v for k, v in diffs.items() if v},
           "added_rows": {k: {f: new[k].get(f) for f in fields} for k in sorted(set(new) - set(old))}}
    write_once(os.path.join(A, "g1/B_record_F1_vs_F1A1.json"), res)
    print("B record", len(new), "rows; differing old rows:", len(res["rows_differing"]), "added:", res["added_in_new"])


def subset(arm):
    pkg_parent = os.path.join(BUILDS, arm, "pkg")
    d = os.path.join(A, "g4", f"subset_F1A1_{arm}")
    if os.path.exists(d):
        raise SystemExit(f"REFUSED: {d} exists (write-once)")
    os.makedirs(d)
    junit = os.path.join(d, "junit.xml")
    env = dict(ENV, ENG6_A1_PKG=pkg_parent, APA_P1F1_SRC=os.path.join(pkg_parent, "tensor_cuda"),
               APA_P1F2_SRC=os.path.join(pkg_parent, "tensor_cuda"), PYTHONPATH=pkg_parent)
    args = ["-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + ROOT,
            f"--basetemp=/tmp/eng6_tmp/pt/subset_F1A1_{arm}", "--junitxml=" + junit, "-o", "junit_logging=all"]
    args += [os.path.join(ROOT, t) for t in CENSUS_IDS + SOURCE_READERS]
    t0 = now()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "_pytest", pkg_parent, d] + args,
                       env=env, cwd=ROOT, capture_output=True, text=True, timeout=1500)
    open(os.path.join(d, "stdout.txt"), "w").write(p.stdout)
    open(os.path.join(d, "stderr.txt"), "w").write(p.stderr)
    res = json.load(open(os.path.join(d, "outcomes.json")))
    res.update({"start": t0, "end": now(), "runner_exit": p.returncode,
                "env": {k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "TMPDIR", "APA_P1F1_SRC", "APA_P1F2_SRC",
                                             "PYTHONPATH")}})
    json.dump(res, open(os.path.join(d, "outcomes.json"), "w"), indent=1)
    print(arm, "exit", res["pytest_exit"], res["counts"], "module", res["module_file"], "ok", res["module_ok"])


def _pytest(pkg_parent, d, args):
    sys.path.insert(0, pkg_parent)
    import tensor_cuda as tc
    import pytest
    ids = {}

    class Rep:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.failed or (report.skipped and report.nodeid not in ids):
                out = report.outcome if report.when == "call" else ("error" if report.failed else "skipped")
                if ids.get(report.nodeid) in (None, "passed") or out == "error":
                    ids[report.nodeid] = out

        def pytest_collectreport(self, report):
            if report.failed:
                ids[report.nodeid + "::<collection>"] = "error"

    rc = int(pytest.main(args, plugins=[Rep()]))
    counts = {}
    for v in ids.values():
        counts[v] = counts.get(v, 0) + 1
    mod = sys.modules["tensor_cuda"].__file__
    so = tc._C.__file__
    json.dump({"pkg_parent": pkg_parent, "pytest_args": args, "pytest_exit": rc, "counts": counts, "n_ids": len(ids),
               "outcomes": ids, "module_file": mod, "native_file": so, "native_sha256": sha(so),
               "init_sha256": sha(mod),
               "module_ok": os.path.realpath(mod).startswith(os.path.realpath(pkg_parent) + os.sep) and
               os.path.realpath(so).startswith(os.path.realpath(pkg_parent) + os.sep)},
              open(os.path.join(d, "outcomes.json"), "w"), indent=1)


def subset_compare():
    b = json.load(open(os.path.join(A, "g4/subset_F1A1_B/outcomes.json")))
    e = json.load(open(os.path.join(A, "g4/subset_F1A1_EF2/outcomes.json")))
    keys = sorted(set(b["outcomes"]) | set(e["outcomes"]))
    diff = {k: [b["outcomes"].get(k), e["outcomes"].get(k)] for k in keys
            if b["outcomes"].get(k) != e["outcomes"].get(k)}
    census = {t: {"B": b["outcomes"].get(t), "EF2": e["outcomes"].get(t)} for t in CENSUS_IDS}
    res = {"time": now(), "ids_B": len(b["outcomes"]), "ids_EF2": len(e["outcomes"]), "counts_B": b["counts"],
           "counts_EF2": e["counts"], "census_ids": census, "differences": diff, "identical": not diff,
           "module_ok": {"B": b["module_ok"], "EF2": e["module_ok"]},
           "native_sha256": {"B": b["native_sha256"], "EF2": e["native_sha256"]},
           "init_sha256": {"B": b["init_sha256"], "EF2": e["init_sha256"]}}
    write_once(os.path.join(A, "g4/SUBSET_COMPARE_F1A1.json"), res)
    print(json.dumps({k: res[k] for k in ("ids_B", "ids_EF2", "counts_B", "counts_EF2", "census_ids", "differences",
                                          "identical", "module_ok")}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "_pytest":
        _pytest(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif cmd == "subset":
        subset(sys.argv[2])
    else:
        {"tree": tree, "pkg": pkg, "cmpmod": cmpmod, "m14": m14, "brecord": brecord,
         "subset_compare": subset_compare}[cmd]()
