"""ENG8A-F5 GM4 mutant driver, adapted from scripts/eng8af4_mutants.py: the mutant table is GM4's (mM1), registered in
artifacts/eng8a_f5/MUTANTS.json before any mutant runs.

  python3 -B -P scripts/eng8af5_mutants.py register      write MUTANTS.json (refuses if it exists)
  python3 -B -P scripts/eng8af5_mutants.py build <id>    patch a copy of Build J's tree, add the test-only hook
                                                         (scripts/eng8af5_hook.py, kind J), build, restore
  python3 -B -P scripts/eng8af5_mutants.py cpu <id>      run the killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8af5_mut/src (a copy of /tmp/eng8af5_src_J, Build J's tree); one configured build dir
/tmp/eng8af5_mut/build; the mutant's package under /tmp/eng8af5_mut/<id>/pkg. Every patch is an exact text replacement
whose old text occurs once; the source is restored from Build J's tree after the build and its sha256 re-checked. A kill
needs a registered killing row to fail AND "ENG8_MUTANT_LINE <id>" in that row's captured stderr (the child row's record
"markers").

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/eng8af4_mutants.py (ENG8A-F4, this repo). No other
prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8af5_mut"
SRC_J = "/tmp/eng8af5_src_J"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REG = os.path.join(ROOT, "artifacts/eng8a_f5/MUTANTS.json")
OUT = os.path.join(ROOT, "artifacts/eng8a_f5/MUTANT_RESULTS.json")
RCPT = "artifacts/eng8a_f5/mutants/build"
OPS = "tensor_cuda/src/ops.cpp"
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
ST = "tensor_cuda/tests/test_eng8a_stand_in.py::"
HOLDER = "  auto finite = std::make_shared<NDArray>();\n"
DECIDE = "  if (r.v->grad_fn) *finite = ew_unary(a.data(), U_ISFINITE);\n"

PATCHES = {
    "mM1": (OPS, [(HOLDER, HOLDER + "  " + MARK.format("mM1") + "\n  if (tc::grad_enabled() && a.v && a.v->requires_grad) "
                                                             "*finite = ew_unary(a.data(), U_ISFINITE);\n"),
                  (DECIDE, "")]),
}
REGISTRY = {
    "mM1": {"mutation": "the mask decision reads grad mode separately again (grad_enabled() and the input's requires_grad, "
                        "read before from_op), instead of following from_op's registration",
            "killing_assertions": [
                ST + "test_gm1_hooked_toggle[A1]: assert gm1_mask_taken(f) == f['y_requires_grad'] (fails: from_op reads "
                     "the mode the hook set, on, and registers the backward, while the mutant's separate read saw off and "
                     "took no mask: forward 1 launch / 1 allocation with y.requires_grad True)",
                ST + "test_gm1_hooked_toggle[A0]: assert gm1_mask_taken(f) == f['y_requires_grad'] (fails: the mutant's "
                     "separate read saw on and took the mask, 2 launches / 2 allocations, while from_op reads off and "
                     "registers nothing)"],
            "hook": "applied after the mutation (scripts/eng8af5_hook.py kind J); site A lies between the mutant's read and "
                    "from_op",
            "lane": "CPU"},
}
CPU_ROWS = {m: [a.split(": ")[0] for a in REGISTRY[m]["killing_assertions"]] for m in REGISTRY}
ROW_OF = {"test_gm1_hooked_toggle[A1]": "gm1_A1__0__1", "test_gm1_hooked_toggle[A0]": "gm1_A0__1__1"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def hook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eng8af5_hook_mod", os.path.join(ROOT, "scripts/eng8af5_hook.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists (write-once)")
    for mid, (rel, pairs) in PATCHES.items():
        hook().apply("J", apply(open(os.path.join(SRC_J, rel)).read(), pairs))
    rows = [{"id": m, "file": PATCHES[m][0], **REGISTRY[m],
             "patch": [{"old": o, "new": n} for o, n in PATCHES[m][1]]} for m in REGISTRY]
    json.dump({"written_utc": now(), "rule": "KILLED = a registered killing assertion fails AND that row's captured stderr "
               "holds ENG8_MUTANT_LINE <id>. Killing assertions come from the order (GM4 table: the GM1 hooked-toggle row).",
               "base": "Build J sources /tmp/eng8af5_src_J, plus the test-only hook (scripts/eng8af5_hook.py, kind J)",
               "mutants": rows}, open(REG, "w"), indent=1)
    print("registered", list(REGISTRY))


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_J, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_J, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build J before patching"
    with open(target, "w") as f:
        f.write(hook().apply("J", apply(open(pristine).read(), pairs)))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af5_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", RCPT], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_J": restored, "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, RCPT, f"BUILD_{mid}.json")))
        j = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/build/BUILD_J.json")))
        jh = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/repro/build/BUILD_J_hooked.json")))
        pkg_dir = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg/tensor_cuda"), os.path.join(pkg_dir, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg_dir, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg_dir,
                   differs_from_J=sorted(k for k in b["sources"] if b["sources"][k] != j["sources"].get(k)),
                   differs_from_J_hooked=sorted(k for k in b["sources"] if b["sources"][k] != jh["sources"].get(k)))
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("module_sha256"), out.get("differs_from_J"))


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8af5_tmp",
               CUDA_VISIBLE_DEVICES="99")
    env.pop("ENG8AF5_HOOK", None)
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af5_pt/mut_{mid}", "--rootdir=" + ROOT] +
                       [os.path.join(ROOT, r) for r in CPU_ROWS[mid]], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=500)
    with open(os.path.join(MUT, mid, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    rows = []
    for tid in CPU_ROWS[mid]:
        name = tid.split("::", 1)[1]
        failed = any(l.startswith("FAILED") and name in l for l in p.stdout.splitlines())
        rec_path = os.path.join(rows_dir, ROW_OF[name] + ".json")
        rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
        marker = f"ENG8_MUTANT_LINE {mid}" in rec.get("markers", [])
        fail_line = [l for l in p.stdout.splitlines() if l.startswith("FAILED") and name in l]
        rows.append({"test_id": tid, "failed": failed, "marker_in_row_stderr": marker, "failed_line": fail_line[:1],
                     "forward": rec.get("forward"), "backward": rec.get("backward"), "child_exit": rec.get("child_exit"),
                     "hook_lines": rec.get("hook_lines")})
    killed = [r for r in rows if r["failed"] and r["marker_in_row_stderr"]]
    verdict = "KILLED" if killed else "SURVIVED"
    record(mid, cpu={"rows": rows, "pytest_exit": p.returncode, "pytest_tail": p.stdout[-1500:], "verdict": verdict,
                     "killing_rows": [r["test_id"] for r in killed], "time": now()})
    print(mid, verdict, [(r["test_id"].split("::")[1], r["failed"], r["marker_in_row_stderr"]) for r in rows])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    else:
        {"build": build, "cpu": cpu}[cmd](sys.argv[2])
