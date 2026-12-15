"""ENG8H-F4 GHI5 mutant driver (mutants registered in artifacts/eng8h_f4/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8hf4_mutants.py build mHI1   patch a copy of Build H3's sources, build, restore, package
  python3 -B -P scripts/eng8hf4_mutants.py cpu mHI1     run every scripts/eng8hf4_rows.py row on the mutant and judge
                                                        its registered killing rows (GHI1's assertions)
  python3 -B -P scripts/eng8hf4_mutants.py lint         patch a copy of the GH0 lint (mHI2), run the lint rows on H3's
                                                        tree and judge its killing rows

Engine mutant: /tmp/eng8hf4_mut/src (a copy of /tmp/eng8hf4_src_H3), build dir /tmp/eng8hf4_mut/build, package under
/tmp/eng8hf4_mut/mHI1/pkg. The patch is the exact text replacement registered in MUTANTS.json (its old text occurs
once); the source is restored from H3's tree after the build and its sha256 re-checked. No mutant runs on a GPU.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); the ENG8H-F3 mutant driver (scripts/eng8hf3_mutants.py,
this repo), whose build-patch-restore form this copies. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8hf4_mut"
SRC = "/tmp/eng8hf4_src_H3"
A = os.path.join(ROOT, "artifacts/eng8h_f4")
OUT = os.path.join(A, "MUTANT_RESULTS.json")
REG = json.load(open(os.path.join(A, "MUTANTS.json")))["mutants"]
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
KILLING = {"mHI1": ("R-HI1 class", ["c01_2x0_2x0_fp32", "c02_2x0_2x0_fp16"]),
           "mHI2": (None, ["p_ff_added", "t_ff_comment_backward"])}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"registered": "artifacts/eng8h_f4/MUTANTS.json",
                                                            "mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def apply(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
    return text.replace(old, new)


def build(mid):
    m = REG[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    f = m["file"]
    shutil.copyfile(os.path.join(SRC, f), os.path.join(src_root, f))
    for g in ("tensor_cuda/src/kernels.cu", "tensor_cuda/src/ops.cpp", "tensor_cuda/include/tc/core.h"):
        assert sha(os.path.join(src_root, g)) == sha(os.path.join(SRC, g)), f"mutant tree not at Build H3: {g}"
    path = os.path.join(src_root, f)
    text = apply(open(path).read(), m["old"], m["new"])
    open(path, "w").write(text)
    patched = sha(path)
    try:
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf4_build.py"), mid,
                            os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                            "--receipts", "artifacts/eng8h_f4/mutants/build"], cwd=ROOT, capture_output=True,
                           text=True, timeout=3500)
    finally:
        shutil.copyfile(os.path.join(SRC, f), path)
    restored = sha(path) == sha(os.path.join(SRC, f))
    rec = {"build_exit": p.returncode, "build_tail": p.stdout[-400:] + p.stderr[-400:], "patched_sha256": patched,
           "source_restored_and_checked": restored, "built": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(A, "mutants/build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        if os.path.exists(pkg):
            raise SystemExit(f"{pkg} exists")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8h/H3/pkg/tensor_cuda"),
                        os.path.join(pkg, "tensor_cuda"), ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copy2(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        rec.update(module_sha256=b["module_sha256"], pkg=pkg,
                   pkg_module_sha256=sha(os.path.join(pkg, "tensor_cuda", SO)))
    record(mid, build=rec)
    print(mid, json.dumps(rec)[:400])
    if not restored:
        raise SystemExit("source not restored")


def gate(rows_x, lint_x, dest):
    return subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf4_gates.py"), "ghi1",
                           os.path.join(A, "GHI1_EXPECTED.json"), os.path.join(A, "repro/ROWS_H2.json"), rows_x, lint_x,
                           dest], cwd=ROOT, capture_output=True, text=True, timeout=300)


def cpu(mid):
    pkg = os.path.join(MUT, mid, "pkg")
    d = os.path.join(A, "mutants")
    rows = os.path.join(d, f"ROWS_{mid}.json")
    log = os.path.join(d, f"rows_{mid}.log")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf4_rows.py"), pkg, rows], cwd=ROOT,
                       capture_output=True, text=True, timeout=1800)
    open(log, "w").write(p.stdout + p.stderr)
    g = gate(rows, os.path.join(A, "LINT_ROWS_H3.json"), os.path.join(d, f"GHI1_{mid}.json"))
    G = json.load(open(os.path.join(d, f"GHI1_{mid}.json")))
    R = json.load(open(rows))["rows"]
    grp, names = KILLING[mid]
    judged = []
    for r in G["rows"][grp]:
        if r["row"] in names:
            marker = any(f"ENG8H_MUTANT_LINE {mid}" in s for s in R[r["row"]]["stderr_markers"])
            judged.append({"row": r["row"], "assertion_failed": not r["pass"], "marker": marker,
                           "observed": {k: r.get(k) for k in ("message", "sequence", "work")}})
    killed = bool(judged) and all(j["assertion_failed"] and j["marker"] for j in judged)
    record(mid, cpu={"rows": os.path.relpath(rows, ROOT), "gate": f"artifacts/eng8h_f4/mutants/GHI1_{mid}.json",
                     "gate_verdict": G["verdict"], "failing_rows": G["failing_rows"], "killing_rows": judged,
                     "killed": killed, "ran": now()})
    print(mid, "KILLED" if killed else "SURVIVED", json.dumps(judged)[:600])


def lint():
    mid = "mHI2"
    m = REG[mid]
    d = os.path.join(MUT, mid)
    os.makedirs(d)
    src = os.path.join(ROOT, m["file"])
    dst = os.path.join(d, "eng8h_gh0_lint.py")
    open(dst, "x").write(apply(open(src).read(), m["old"], m["new"]))
    out = os.path.join(A, "mutants/LINT_ROWS_mHI2.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf4_lint_rows.py"), dst, SRC, out],
                       cwd=ROOT, capture_output=True, text=True, timeout=1800)
    open(os.path.join(A, "mutants/lint_rows_mHI2.log"), "w").write(p.stdout + "\n--- stderr\n" + p.stderr)
    g = gate(os.path.join(A, "ROWS_H3.json"), out, os.path.join(A, "mutants/GHI1_mHI2.json"))
    G = json.load(open(os.path.join(A, "mutants/GHI1_mHI2.json")))
    marker = f"ENG8H_MUTANT_LINE {mid}" in p.stderr
    judged = [{"row": r["row"], "assertion_failed": not r["pass"], "marker": marker,
               "observed": r.get("observed", r.get("failures"))}
              for grp, rs in G["rows"].items() for r in rs if r["row"] in KILLING[mid][1]]
    killed = len(judged) == 2 and all(j["assertion_failed"] and j["marker"] for j in judged)
    record(mid, lint={"patched_copy": dst, "patched_sha256": sha(dst), "source_sha256": sha(src),
                      "rows": os.path.relpath(out, ROOT), "gate": "artifacts/eng8h_f4/mutants/GHI1_mHI2.json",
                      "gate_verdict": G["verdict"], "failing_rows": G["failing_rows"], "killing_rows": judged,
                      "killed": killed, "ran": now()})
    print(mid, "KILLED" if killed else "SURVIVED", json.dumps(judged)[:600])


def main():
    os.makedirs(os.path.join(A, "mutants"), exist_ok=True)
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "cpu":
        cpu(sys.argv[2])
    else:
        lint()


if __name__ == "__main__":
    main()
