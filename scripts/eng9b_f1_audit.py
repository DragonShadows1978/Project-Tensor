"""ENG9B-F1 receipts: L08 copies, GBF4, L103 map, L189 clean export, L191 name check, GBF9 write audit.

  python3 -B -P scripts/eng9b_f1_audit.py <copied|gbf4|l103|clean_export|names|gbf9>

Prior art: scripts/eng9b_audit.py (round 1, copied and edited). No other prior art known to me.
"""
import difflib
import fnmatch
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9b_f1_rows as rows  # noqa: E402
import eng9b_f1_suite as suite  # noqa: E402

OUT, SCRATCH, TX3 = rows.OUT, rows.SCRATCH, "7a562b646"
PORTS = ["artifacts/tx3_f1/INT4_CONTRACT.md", "tensor_cuda/tests/test_int4_reference_cpu.py",
         "tensor_cuda/tests/int4_cases.py"]
INT4 = ["tensor_cuda/tests/test_int4_linear.py", "tensor_cuda/tests/int4_reference.py"] + PORTS
TARGETS = ("INT4_CONTRACT.md", "test_int4_reference_cpu.py", "int4_cases.py")
NEW_TESTS = ["tc_signal/tests/test_eng9b_f1_exit.py", "tensor_cuda/tests/test_eng9b_f1_verdict_import.py",
             "tensor_cuda/tests/test_int4_reference_cpu.py"]
PRODUCT = ["tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h", "tc_signal/src/bindings.cpp",
           "tc_signal/src/lstm_bindings.cpp", "tc_signal/src/cuda_guard.h", "tc_signal/tc_signal/__init__.py",
           "tc_signal/tc_signal/_conv_backward.py"]
WRITABLE = PRODUCT + PORTS + ["tc_signal/tests/test_eng9b_exit.py", "tc_signal/tests/test_eng9b_f1_*.py",
                              "tensor_cuda/tests/test_eng9b_f1_verdict_import.py", "scripts/eng9b_f1_*.py",
                              "artifacts/eng9b_f1/*", "tc_signal/build-eng9b-f1/*"]
ROUND1 = ["artifacts/eng9b/*", "artifacts/eng9b_rev1/*", "tc_signal/build-eng9b/*", "tensor_cuda/build-eng9b/*",
          "logs/eng9b_gpu_*.log", "logs/eng9b_rev1_r?.log"]
PATH_RE = re.compile(r"[\w./*-]*[\w*]\.(?:py|md|cuh?|cpp|h|tsv|csv|json|sass|so|sh|make)\b|artifacts/[\w./*-]+")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def dump(name, rec):
    json.dump(rec, open(os.path.join(OUT, name), "w"), indent=1)


def changed(a, b):
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and l[:3] not in ("+++", "---")]


def copied():
    ports = [{"file": f, "source": f"{TX3}:{f}", "sha256_source": hashlib.sha256(git("show", f"{TX3}:{f}")).hexdigest(),
              "sha256_tree": sha(os.path.join(ROOT, f))} for f in INT4]
    scripts = []
    for new in sorted(glob.glob(os.path.join(ROOT, "scripts/eng9b_f1_*.py"))):
        old = new.replace("eng9b_f1_", "eng9b_")
        if os.path.exists(old):
            d = changed(open(old).read(), open(new).read())
            scripts.append({"file": os.path.relpath(new, ROOT), "from": os.path.relpath(old, ROOT), "sha256_from": sha(old),
                            "sha256_new": sha(new), "changed_line_count": len(d), "changed_lines": d})
    ok = all(p["sha256_source"] == p["sha256_tree"] for p in ports)
    dump("COPIED.json", {"verdict": "PASS" if ok else "FAIL", "ports": ports, "scripts": scripts,
                         "probes": "artifacts/eng9b_f1/GBF0.json copies"})
    print("copied", ok, [(s["file"], s["changed_line_count"]) for s in scripts])


def pytest_scope(root, name, files, env):
    base = "/mnt/ForgeRealm/tmp/eng9bf1_pt"
    os.makedirs(base, exist_ok=True)
    junit = os.path.join(SCRATCH, f"{name}.xml")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=SCRATCH, **env)
    assert env["CUDA_VISIBLE_DEVICES"] == "99"
    p = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue", "-p",
                        "CPUWeight=50", "nice", "-n", "19", "timeout", "1500", sys.executable, "-B", "-P", "-m", "pytest",
                        "-q", "-rfEs", "-p", "no:cacheprovider", "--rootdir", root, f"--basetemp={base}/{name}",
                        "--junitxml", junit, *[os.path.join(root, f) for f in files]], cwd=root, env=env,
                       capture_output=True, text=True)
    out = {}
    for c in ET.parse(junit).getroot().iter("testcase"):
        tags = [x.tag for x in c]
        o = "failed" if "failure" in tags else "error" if "error" in tags else "skipped" if "skipped" in tags else "passed"
        out[c.get("classname").replace(".", "/") + ".py::" + c.get("name")] = o
    return p, out


def gbf4():
    tree = suite.ensure_tree("F")[0]
    files = {os.path.relpath(os.path.join(d, n), tree) for d, _, ns in os.walk(tree) for n in ns}
    here = set(git("ls-files").decode().splitlines())
    at_tx3 = set(git("ls-tree", "-r", "--name-only", TX3).decode().splitlines())

    def resolves(p, pool):
        return any(q == p or q.endswith("/" + p) or p.endswith("/") and q.startswith(p) or
                   "*" in p and q.startswith(p.split("*")[0]) for q in pool)

    cites, refs = [], {}
    for f in INT4:
        for i, l in enumerate(open(os.path.join(tree, f)).read().splitlines(), 1):
            for m in PATH_RE.findall(l):
                p = m.rstrip(".")
                if os.path.basename(p) in TARGETS:
                    cites.append({"cite": p, "at": f"{f}:{i}", "resolves": resolves(p, files)})
                elif not resolves(p, files | here):
                    refs.setdefault(p, []).append(f"{f}:{i}")
            for m in re.findall(r"\bint4_cases\b(?!\.py)", l):
                cites.append({"cite": "int4_cases (import)", "at": f"{f}:{i}",
                              "resolves": "tensor_cuda/tests/int4_cases.py" in files})
    out = ["ENG9B-F1 A1-2: paths the int4 files cite that do not exist here (path | present at 7a562b646 | citing "
           "file:line)"]
    out += [f"{p} | {'yes' if resolves(p, at_tx3) else 'no'} | {', '.join(w)}" for p, w in sorted(refs.items())]
    open(os.path.join(OUT, "INT4_HISTORICAL_REFS.txt"), "w").write("\n".join(out) + "\n")
    p, ids = pytest_scope(tree, "gbf4_cpu_test", ["tensor_cuda/tests/test_int4_reference_cpu.py"], {"PYTHONPATH": ""})
    f05 = {}
    for f, fn in (("tc_signal/src/bindings.cpp", "int absent_device_code() noexcept {"),
                  ("tc_signal/src/dlpack_operand.cpp", "bool exit_quiet_absent_device(const PendingState& st) noexcept {")):
        ls = open(os.path.join(tree, f)).read().splitlines()
        i = ls.index(fn)
        f05[f"{f}:{i + 1}"] = ls[i - 2:i]
    checks = {"three ports and the two round-1 files byte-identical to 7a562b646": all(
                  hashlib.sha256(git("show", f"{TX3}:{f}")).hexdigest() == sha(os.path.join(tree, f)) for f in INT4),
              "every F04 citation resolves in F's export": bool(cites) and all(c["resolves"] for c in cites),
              "the new CPU test passes standalone": p.returncode == 0 and ids and set(ids.values()) == {"passed"},
              "F05 citation at both code sites": all(v[0].startswith("// Prior art: ") for v in f05.values())}
    dump("GBF4.json", {"gate": "GBF4", "verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
                       "sha256": {f: sha(os.path.join(tree, f)) for f in INT4}, "citations": cites,
                       "historical_refs": len(refs), "cpu_test": {"exit": p.returncode, "ids": len(ids),
                                                                  "tail": p.stdout[-400:]}, "f05_sites": f05})
    print("GBF4", checks, len(cites), "cites", len(refs), "historical refs", len(ids), "ids")


def l103():
    rec = json.load(open(os.path.join(OUT, "build/BUILD_SF.json")))
    m = {}
    for d in ("tc_signal/src", "tc_signal/tc_signal"):
        for n in sorted(os.listdir(os.path.join(ROOT, d))):
            p = os.path.join(ROOT, d, n)
            if os.path.isfile(p) and not n.endswith((".so", ".pyc")):
                b = os.path.join(rec["source"], d, n)
                m[f"{d}/{n}"] = {"tip": sha(p), "SF_source": sha(b) if os.path.exists(b) else None,
                                 "SF_package": rec["pkg_files"].get(n) if d.endswith("/tc_signal") else None}
    ok = all(v["tip"] == v["SF_source"] and v["SF_package"] in (None, v["tip"]) for v in m.values())
    dump("L103_MAP.json", {"verdict": "PASS" if ok else "FAIL", "SF_module_sha256": rec["module_sha256"], "files": m})
    print("L103", ok, len(m))


def clean_export():
    tree = suite.ensure_tree("F")[0]
    sf, e = rows.package("SF")[0], rows.package("E")[0]
    tcs = [f for f in NEW_TESTS if f.startswith("tc_signal/")]
    core = [f for f in NEW_TESTS if not f.startswith("tc_signal/")]
    W, X, ex = {}, {}, {}
    for g, fs in (("tcs", tcs), ("core", core)):
        a = pytest_scope(ROOT, f"clean_wt_{g}", fs, {"PYTHONPATH": e + os.pathsep + sf})
        b = pytest_scope(tree, f"clean_ex_{g}", fs, {"PYTHONPATH": f"{tree}/tensor_cuda{os.pathsep}{tree}/tc_signal"})
        W.update(a[1])
        X.update(b[1])
        ex[g] = [a[0].returncode, b[0].returncode]
    skips = [f"{f}:{i}: {l.strip()}" for f in NEW_TESTS for i, l in
             enumerate(open(os.path.join(ROOT, f)).read().splitlines(), 1) if "skipif" in l or "pytest.skip" in l]
    ok = W == X and W and set(W.values()) == {"passed"}
    dump("GBF6_CLEAN_EXPORT.json", {
        "gate": "L189", "verdict": "PASS" if ok else "FAIL", "files": NEW_TESTS, "exits_worktree_export": ex,
        "ids_worktree": len(W), "ids_export": len(X), "differences": {k: (W.get(k), X.get(k)) for k in set(W) | set(X)
                                                                        if W.get(k) != X.get(k)},
        "inputs": ["tensor_cuda/tests/support/eng8_fakert.c", "tensor_cuda/tests/int4_reference.py",
                   "tensor_cuda/tests/int4_cases.py", "tc_signal/tests/tcs_producer.py"],
        "skip_when_absent_sites": skips, "outcomes": W})
    print("clean export", ok, len(W), len(X), ex)


def names():
    tree = suite.ensure_tree("F")[0]
    text = json.dumps(json.load(open(os.path.join(OUT, "GPU_LINES.json"))))
    want = set(re.findall(r"scripts/[\w./-]+\.py", text)) | {
        "scripts/eng9b_f1_gpu_child.py", "scripts/eng9b_f1_suite.py", "scripts/eng9b_f1_compare.py",
        "scripts/eng9b_f1_gpu_verdict.py", "scripts/eng9b_f1_gpu_line.py", "tc_signal/tests/test_eng9b_f1_exit.py"}
    out, ok = [], True
    for p in sorted(want):
        a, b = os.path.join(tree, p), os.path.join(ROOT, p)
        good = os.path.exists(a) and sha(a) == sha(b)
        ok &= good
        out.append(f"{'OK ' if good else 'MISSING/DIFFERS'} {p} {sha(b) if os.path.exists(b) else '-'}")
    for arm in ("E", "SE", "SF"):
        p, got = rows.package(arm)
        out.append(f"OK  build {arm} package {os.path.relpath(p, ROOT)} module {got}")
    for p in ("artifacts/eng9b/suite/gpu_tcs_E/outcomes.json",):
        good = os.path.exists(os.path.join(ROOT, p))
        ok &= good
        out.append(f"{'OK ' if good else 'MISSING'} baseline series {p} {sha(os.path.join(ROOT, p)) if good else '-'}")
    out.append("VERDICT " + ("PASS" if ok else "FAIL"))
    open(os.path.join(OUT, "NAME_CHECK.txt"), "w").write("\n".join(out) + "\n")
    print(out[-1])


def gbf9():
    start = os.path.getmtime(os.path.join(OUT, "REPORT_r1_STOP.md"))
    st = git("status", "--porcelain", "--ignored", "--untracked-files=all").decode()
    open(os.path.join(OUT, "GBF9_status.txt"), "w").write(st)
    inside, round1, bad = [], [], []
    for l in st.splitlines():
        code, p = l[:2], l[3:].strip('"')
        cache = p.endswith(".pyc") or "__pycache__" in p
        if cache or any(fnmatch.fnmatch(p, w) for w in WRITABLE):
            inside.append(l)
        elif code in ("??", "!!") and any(fnmatch.fnmatch(p, w) for w in ROUND1) and \
                os.path.getmtime(os.path.join(ROOT, p)) < start:
            round1.append(l)
        else:
            bad.append(l)
    dump("GBF9.json", {"gate": "GBF9", "verdict": "PASS" if not bad else "FAIL", "in_writable_set": len(inside),
                       "round_1_untracked_files_older_than_this_round": len(round1), "outside": bad, "writable_set": WRITABLE,
                       "tracked_changes": [l for l in inside if l[:2] not in ("??", "!!")]})
    print("GBF9", "PASS" if not bad else "FAIL", len(inside), len(round1), bad[:10])


if __name__ == "__main__":
    {"copied": copied, "gbf4": gbf4, "l103": l103, "clean_export": clean_export, "names": names, "gbf9": gbf9}[sys.argv[1]]()
