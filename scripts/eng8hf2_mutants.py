"""ENG8H-F2 GHG6 mutant driver (mutants registered in artifacts/eng8h_f2/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8hf2_mutants.py build <id>   patch a copy of Build G's sources, build, restore, package
  python3 -B -P scripts/eng8hf2_mutants.py cpu <id>     run every scripts/eng8hf2_rows.py row on the engine mutant and
                                                        judge its registered killing rows (GHG1's assertions)
  python3 -B -P scripts/eng8hf2_mutants.py lint         patch a copy of the GH0 lint (mHG7), run the constructed rows

Engine mutants: /tmp/eng8hf2_mut/src (a copy of /tmp/eng8hf2_src_G), one configured build dir /tmp/eng8hf2_mut/build,
each package under /tmp/eng8hf2_mut/<id>/pkg. Every patch is an exact text replacement whose old text occurs once; the
source is restored from Build G's tree after each build and its sha256 re-checked. A kill needs the registered
assertion to fail on the mutant and "ENG8H_MUTANT_LINE <id>" in the killing row's captured stderr. No mutant runs on a
GPU.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); the ENG8-H / ENG8H-F1 mutant drivers
(scripts/eng8h_mutants.py, scripts/eng8hf1_mutants.py, this repo), whose build-patch-restore form this copies. No
other prior art known to me.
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
MUT = "/tmp/eng8hf2_mut"
SRC_G = "/tmp/eng8hf2_src_G"
OUT = os.path.join(ROOT, "artifacts/eng8h_f2/MUTANT_RESULTS.json")
K, A = "tensor_cuda/src/kernels.cu", "tensor_cuda/src/autograd.cpp"
MARK = 'std::fprintf(stderr, "ENG8H_MUTANT_LINE {}\\n")'
BWD_PENDING = ('  DeferredStorageCheck pending("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, '
               '{"dO", &dO}, {"lse", &lse}, {"thr", &thr}},  // ENG8H-F2 R-HG2 R-HG3\n'
               '                               saturating_extent_product({B, H, L}) > 0);\n')
ACC_PENDING = ('  DeferredStorageCheck pending("accumulate_grad", {{"grad", &grad}, {"g", &g}},  // ENG8H-F2 R-HG4\n'
               '                               grad.defined() && grad.numel() > 0);\n')
ACC_REDUCE = '  NDArray gr = reduce_to(g, data.shape);  // handle broadcasting (no-op if equal)\n'
CSTDIO = ('#include <atomic>\n', '#include <atomic>\n#include <cstdio>\n')
PATCHES = {
    "mHG1": (K, [("      if (workspace && std::uncaught_exceptions() > uncaught) workspace->valid_rows = saved;\n",
                  "      if (workspace && std::uncaught_exceptions() > uncaught) " + MARK.format("mHG1") + ";\n")]),
    "mHG2": (K, [(BWD_PENDING, BWD_PENDING.replace("saturating_extent_product({B, H, L}) > 0);",
                                                   "(" + MARK.format("mHG2") + ", true));"))]),
    "mHG3": (K, [(BWD_PENDING, '  if (saturating_extent_product({B, H, L}) > 0) { ' + MARK.format("mHG3") +
                  '; require_cuda_storage("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, '
                  '{"dO", &dO}, {"lse", &lse}, {"thr", &thr}}); }\n')]),
    "mHG4": (A, [(ACC_PENDING + ACC_REDUCE, ACC_REDUCE + "  " + MARK.format("mHG4") + ";\n" + ACC_PENDING), CSTDIO]),
    "mHG5": (A, [("  } catch (...) {\n    for (auto& s : saved_grads) s.first->grad = s.second;\n",
                  "  } catch (const HostStorageRefusal&) {\n    for (auto& s : saved_grads) s.first->grad = s.second;\n"
                  "    for (auto* node : order)\n      if (node->grad_fn) node->grad = NDArray();\n    throw;\n"
                  "  } catch (...) {\n    " + MARK.format("mHG5") + ";\n"), CSTDIO]),
    "mHG6": (A, [("      if (!node->grad_fn || !visited.count(node)) saved_grads.emplace_back(node, node->grad);\n",
                  "      if ((!node->grad_fn || !visited.count(node)) && (node->requires_grad || (" + MARK.format("mHG6") +
                  ", false))) saved_grads.emplace_back(node, node->grad);\n"), CSTDIO]),
}
KILLING = {"mHG1": ("R2-01", ["r2_01_profile_empty_host_q"]), "mHG2": ("R2-03", ["r2_03_bwd_fills_only"]),
           "mHG3": ("R2-04", ["r2_04b_bwd_dk_overflow_host_lse", "r2_04_bwd_dk_overflow"]),
           "mHG4": ("R2-06", ["r2_06_accum_empty_cuda_contribution"]), "mHG5": ("R2-09", ["r2_09_python_vjp_refusal"]),
           "mHG6": ("R2-08", ["r2_08a_frozen_after_construction", "r2_08b_initially_frozen",
                              "r2_08c_attach_frozen_after"])}
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"registered": "artifacts/eng8h_f2/MUTANTS.json",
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


def build(mid):
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_G, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    f, pairs = PATCHES[mid]
    for g in (K, A):
        assert sha(os.path.join(src_root, g)) == sha(os.path.join(SRC_G, g)), f"mutant tree not at Build G: {g}"
    path = os.path.join(src_root, f)
    original = open(path).read()
    open(path, "w").write(apply(original, pairs))
    patched = sha(path)
    try:
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf2_build.py"), mid,
                            os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                            "--receipts", "artifacts/eng8h_f2/mutants/build"], cwd=ROOT, capture_output=True,
                           text=True, timeout=3500)
    finally:
        shutil.copyfile(os.path.join(SRC_G, f), path)
    restored = sha(path) == sha(os.path.join(SRC_G, f))
    rec = {"build_exit": p.returncode, "build_tail": p.stdout[-400:] + p.stderr[-400:], "patched_sha256": patched,
           "source_restored_and_checked": restored, "built": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/mutants/build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        if os.path.exists(pkg):
            raise SystemExit(f"{pkg} exists")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8h/G/pkg/tensor_cuda"), os.path.join(pkg, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copy2(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        rec.update(module_sha256=b["module_sha256"], pkg=pkg,
                   pkg_module_sha256=sha(os.path.join(pkg, "tensor_cuda", SO)))
    record(mid, build=rec)
    print(mid, json.dumps(rec)[:400])
    if not restored:
        raise SystemExit("source not restored")


def cpu(mid):
    import eng8hf2_gates as gates
    pkg = os.path.join(MUT, mid, "pkg")
    out = os.path.join(ROOT, f"artifacts/eng8h_f2/mutants/{mid}/rows.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    env = dict(os.environ, ENG8H_STDERR_LOG=os.path.join(ROOT, f"artifacts/eng8h_f2/mutants/{mid}/stderr.txt"))
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf2_rows.py"), pkg, out], cwd=ROOT,
                       env=env, capture_output=True, text=True, timeout=1500)
    RB = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/repro/ROWS_B.json")))["rows"]
    RE = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/repro/ROWS_E.json")))["rows"]
    RX = json.load(open(out))["rows"]
    LX = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/LINT_ROWS_G.json")))
    g = gates.ghg1(RB, RE, RX, LX)
    fid, names = KILLING[mid]
    judged = []
    for r in g["rows"][fid]:
        if r["row"] in names:
            marker = f"ENG8H_MUTANT_LINE {mid}" in RX[r["row"]].get("stderr_markers", [])
            judged.append({"row": r["row"], "assertion_failed": not r["pass"], "marker_in_row_stderr": marker,
                           "observed": {k: v for k, v in r.items() if k not in ("row", "pass")}})
    killed = any(j["assertion_failed"] and j["marker_in_row_stderr"] for j in judged)
    other_failing = [x for x in g["failing_rows"] if x[0] != fid]
    record(mid, cpu={"rows_exit": p.returncode, "killing_rows": judged, "other_failing_rows": other_failing,
                     "verdict": "KILLED" if killed else "SURVIVED", "judged": now()})
    print(mid, "KILLED" if killed else "SURVIVED", json.dumps(judged)[:600])


def lint():
    mid = "mHG7"
    d = os.path.join(MUT, mid)
    os.makedirs(d, exist_ok=True)
    src = os.path.join(ROOT, "scripts/eng8h_gh0_lint.py")
    dst = os.path.join(d, "eng8h_gh0_lint_mHG7.py")
    text = open(src).read()
    pairs = [("                    key = (rel, fn, norm_line(a))\n                    if key in ALLOW:\n"
              "                        used[key] = used.get(key, 0) + 1\n"
              "                        count, ruling, replaces = ALLOW[key]\n"
              "                        if used[key] > count:\n",
              "                    key = (rel, fn, norm_line(a))\n"
              "                    by_text = {k[2]: v for k, v in ALLOW.items()}\n"
              "                    if norm_line(a) in by_text:\n"
              "                        sys.stderr.write(\"ENG8H_MUTANT_LINE mHG7\\n\")\n"
              "                        used[key] = used.get(key, 0) + 1\n"
              "                        count, ruling, replaces = by_text[norm_line(a)]\n"
              "                        if False:\n")]
    open(dst, "w").write(apply(text, pairs))
    out = os.path.join(ROOT, "artifacts/eng8h_f2/mutants/mHG7/lint_rows.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf2_lint_rows.py"), dst, SRC_G, out],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    with open(os.path.join(ROOT, "artifacts/eng8h_f2/mutants/mHG7/stderr.txt"), "w") as f:
        f.write(p.stderr)
    cases = json.load(open(out))["cases"]
    judged = [{"row": n, "mutant_verdict": cases[n]["verdict"], "fixed_lint_verdict": "FAIL",
               "assertion_failed": cases[n]["verdict"] == "PASS"} for n in ("allowlisted_throw_in_backward",
                                                                           "allowlisted_line_count_exceeded")]
    marker = "ENG8H_MUTANT_LINE mHG7" in p.stderr
    killed = any(j["assertion_failed"] for j in judged) and marker
    record(mid, lint={"patched_copy": dst, "patched_sha256": sha(dst), "exit": p.returncode, "killing_rows": judged,
                      "marker_in_stderr": marker, "stray_throw_verdict_on_mutant": cases["stray_throw_backward"]["verdict"],
                      "verdict": "KILLED" if killed else "SURVIVED", "judged": now()})
    print(mid, "KILLED" if killed else "SURVIVED", judged, marker)


def main():
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "cpu":
        cpu(sys.argv[2])
    elif sys.argv[1] == "lint":
        lint()


if __name__ == "__main__":
    main()
