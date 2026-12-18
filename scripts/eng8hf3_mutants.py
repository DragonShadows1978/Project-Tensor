"""ENG8H-F3 GHH6 mutant driver (mutants registered in artifacts/eng8h_f3/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8hf3_mutants.py build <id>   patch a copy of Build H's sources, build, restore, package
  python3 -B -P scripts/eng8hf3_mutants.py cpu <id>     run every scripts/eng8hf3_rows.py row on the engine mutant and
                                                        judge its registered killing rows (GHH1's assertions)
  python3 -B -P scripts/eng8hf3_mutants.py lint         patch a copy of the GH0 lint (mHH3), run the R-HH6 rows

ENG8HF3_ARM=H2 (A1-4) runs the same on Build H2: /tmp/eng8hf3_mut/H2/, MUTANTS_H2.json, MUTANT_RESULTS_H2.json,
artifacts/eng8h_f3/mutants_H2/, G's rows from repro/ROWS_G_A1.json, the lint rows on H2's tree; mHH4 is A1-2's.
Engine mutants: /tmp/eng8hf3_mut/src (a copy of /tmp/eng8hf3_src_H), one build dir /tmp/eng8hf3_mut/build, each
package under /tmp/eng8hf3_mut/<id>/pkg. Every patch is the exact text replacement registered in MUTANTS.json (its
old text occurs once); the source is restored from Build H's tree after each build and its sha256 re-checked. No
mutant runs on a GPU.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); the ENG8-H / ENG8H-F1 / ENG8H-F2 mutant drivers
(scripts/eng8hf2_mutants.py, this repo), whose build-patch-restore form this copies. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
ARM = os.environ.get("ENG8HF3_ARM", "H")
SFX = "" if ARM == "H" else "_" + ARM
MUT = "/tmp/eng8hf3_mut" + ("" if ARM == "H" else "/" + ARM)
SRC_H = "/tmp/eng8hf3_src_" + ARM
OUT = os.path.join(ROOT, f"artifacts/eng8h_f3/MUTANT_RESULTS{SFX}.json")
REG = json.load(open(os.path.join(ROOT, f"artifacts/eng8h_f3/MUTANTS{SFX}.json")))["mutants"]
ADIR = f"artifacts/eng8h_f3/mutants{SFX}"
RG_PATH = "artifacts/eng8h_f3/repro/" + ("ROWS_G.json" if ARM == "H" else "ROWS_G_A1.json")
CSTDIO = ("#include <atomic>\n", "#include <atomic>\n#include <cstdio>\n")
KILLING = {"mHH1": ("R-HH1", ["r3_01_review_reset_zero_row_profile"]),
           "mHH2": ("R-HH2", ["r3_02_thaw_frozen_parent", "r3_02_consumed_vjp_inactive_edge"]),
           "mHH3": ("R-HH6", ["p_added_pp_column0", "t_pp_column0_backward"]),
           "mHH4": ("A1-2", ["a1_xent_2x0_host_onehot_fp32", "a1_xent_2x0_host_onehot_fp16"])}
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"registered": f"artifacts/eng8h_f3/MUTANTS{SFX}.json",
                                                            "mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def pairs_for(mid):
    m = REG[mid]
    pairs = [(m["old"], m["new"])]
    if mid == "mHH2":
        pairs.append(CSTDIO)
    return m["file"], pairs


def build(mid):
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_H, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    f, pairs = pairs_for(mid)
    shutil.copyfile(os.path.join(SRC_H, f), os.path.join(src_root, f))
    for g in ("tensor_cuda/src/kernels.cu", "tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h",
              "tensor_cuda/src/ops.cpp"):
        assert sha(os.path.join(src_root, g)) == sha(os.path.join(SRC_H, g)), f"mutant tree not at Build H: {g}"
    path = os.path.join(src_root, f)
    patched_text = apply(open(path).read(), pairs)
    open(path, "w").write(patched_text)
    patched = sha(path)
    try:
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_build.py"), mid,
                            os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                            "--receipts", ADIR + "/build"], cwd=ROOT, capture_output=True,
                           text=True, timeout=3500)
    finally:
        shutil.copyfile(os.path.join(SRC_H, f), path)
    restored = sha(path) == sha(os.path.join(SRC_H, f))
    rec = {"build_exit": p.returncode, "build_tail": p.stdout[-400:] + p.stderr[-400:], "patched_sha256": patched,
           "source_restored_and_checked": restored, "built": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, ADIR, "build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        if os.path.exists(pkg):
            raise SystemExit(f"{pkg} exists")
        shutil.copytree(os.path.join(ROOT, f"tensor_cuda/build-eng8h/{ARM}/pkg/tensor_cuda"), os.path.join(pkg, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copy2(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        rec.update(module_sha256=b["module_sha256"], pkg=pkg,
                   pkg_module_sha256=sha(os.path.join(pkg, "tensor_cuda", SO)))
    record(mid, build=rec)
    print(mid, json.dumps(rec)[:400])
    if not restored:
        raise SystemExit("source not restored")


def judge(mid, g, stderr_of):
    fid, names = KILLING[mid]
    judged = []
    for r in g["rows"][fid]:
        if r["row"] in names:
            marker = f"ENG8H_MUTANT_LINE {mid}" in stderr_of(r["row"])
            judged.append({"row": r["row"], "assertion_failed": not r["pass"], "marker_in_row_stderr": marker,
                           "observed": {k: v for k, v in r.items() if k not in ("row", "pass")}})
    killed = any(j["assertion_failed"] and j["marker_in_row_stderr"] for j in judged)
    return judged, killed, [x for x in g["failing_rows"] if x[0] != fid]


def cpu(mid):
    import eng8hf3_gates as gates
    pkg = os.path.join(MUT, mid, "pkg")
    d = os.path.join(ROOT, ADIR, mid)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, "rows.json")
    env = dict(os.environ, ENG8H_STDERR_LOG=os.path.join(d, "stderr.txt"))
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_rows.py"), pkg, out], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=1500)
    RG = json.load(open(os.path.join(ROOT, RG_PATH)))["rows"]
    RX = json.load(open(out))["rows"]
    LX = json.load(open(os.path.join(ROOT, f"artifacts/eng8h_f3/LINT_ROWS_{ARM}.json")))
    g = gates.ghh1(RG, RX, LX)
    judged, killed, other = judge(mid, g, lambda n: RX[n].get("stderr_markers", []))
    record(mid, cpu={"rows_exit": p.returncode, "killing_rows": judged, "other_failing_rows": other,
                     "verdict": "KILLED" if killed else "SURVIVED", "judged": now()})
    print(mid, "KILLED" if killed else "SURVIVED", json.dumps(judged)[:700])


def lint():
    import eng8hf3_gates as gates
    mid = "mHH3"
    d = os.path.join(MUT, mid)
    os.makedirs(d, exist_ok=True)
    src = os.path.join(ROOT, REG[mid]["file"])
    dst = os.path.join(d, "eng8h_gh0_lint_mHH3.py")
    open(dst, "w").write(apply(open(src).read(), [(REG[mid]["old"], REG[mid]["new"])]))
    ad = os.path.join(ROOT, ADIR, "mHH3")
    os.makedirs(ad, exist_ok=True)
    out = os.path.join(ad, "lint_rows.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_lint_rows.py"), dst,
                        "/tmp/eng8hf2_src_G" if ARM == "H" else SRC_H, out], cwd=ROOT, capture_output=True, text=True,
                       timeout=900)
    with open(os.path.join(ad, "stderr.txt"), "w") as f:
        f.write(p.stderr)
    RG = json.load(open(os.path.join(ROOT, RG_PATH)))["rows"]
    RH = json.load(open(os.path.join(ROOT, f"artifacts/eng8h_f3/ROWS_{ARM}.json")))["rows"]
    g = gates.ghh1(RG, RH, json.load(open(out)))
    judged, killed, other = judge(mid, g, lambda n: p.stderr)
    record(mid, lint={"patched_copy": dst, "patched_sha256": sha(dst), "exit": p.returncode, "killing_rows": judged,
                      "other_failing_rows": other, "verdict": "KILLED" if killed else "SURVIVED", "judged": now()})
    print(mid, "KILLED" if killed else "SURVIVED", json.dumps(judged)[:700])


def main():
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "cpu":
        cpu(sys.argv[2])
    elif sys.argv[1] == "lint":
        lint()


if __name__ == "__main__":
    main()
