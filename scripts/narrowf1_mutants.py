"""NARROW-F1 F7 mutants: register, build and run the order's mutants (f1 to f7), each with a NARROWF1 marker.

  python3 -B -P scripts/narrowf1_mutants.py register          # writes artifacts/narrowf1/MUTANTS.json (once)
  python3 -B -P scripts/narrowf1_mutants.py tree <id> ...     # mutated source tree under /tmp/narrowf1_mut/<id>/
  python3 -B -P scripts/narrowf1_mutants.py build <id> ...    # builds a "cpu" mutant's tree (scripts/narrowf1_build.py)
  python3 -B -P scripts/narrowf1_mutants.py run <id> ...      # the killing test file on the mutant, CUDA hidden
  python3 -B -P scripts/narrowf1_mutants.py results           # artifacts/narrowf1/MUTANT_RESULTS.json

Each mutant replaces one exact snippet of Build F's sources (it must occur once). A "cpu" mutant writes `NARROWF1 <id>`
to stderr at the mutated line and is killed when its named test fails and that row's record carries the marker. A
"model" mutant carries `// NARROWF1 <id>` on the mutated line and is killed when its named F2 test fails and that
site's record (the matched source line) carries the marker. f7 is split per device comparison (f7a boundaries, f7b
codebook) and killed by R-F8's CPU rows.
Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/narrowi1_mutants.py (this repo), copied in
shape. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_TREE = os.path.join(ROOT, "tensor_cuda/build-narrowf1/F/src_root/tensor_cuda")
MUT = "/tmp/narrowf1_mut"
ART = os.path.join(ROOT, "artifacts/narrowf1")
REG = os.path.join(ART, "MUTANTS.json")
TR = "tensor_cuda/tests/test_narrow_f1_refusals.py"
TM = "tensor_cuda/tests/test_narrow_f1_models.py"
K, B = "src/kernels.cu", "src/bindings.cpp"


def mk(i):
    return f'fprintf(stderr, "NARROWF1 {i}\\n");'


MSG = ("assert rec['message'] == exp[1] (or the RuntimeError / 0-call assertion before it) fails: the row is no "
       "longer refused with this ruling's message")
RANGE = "assert not bad fails: the site's rows report a signed overflow at REV1B's operands and the sample"
MUTANTS = [
    {"id": "f1", "file": B, "kill": "cpu", "killing_test": f"{TR}::test_f1_row[RF1_sort_rank0]",
     "killing_row": "RF1_sort_rank0",
     "find": '        if (t.shape().empty())  // NARROW-F1 R-F1\n'
             '          throw std::runtime_error("Tensor.sort: t must have rank >= 1 (got a rank-0 tensor); refused");\n',
     "replace": "        " + mk("f1") + "\n",
     "expected_failure": "the rank-0 sort reaches t.shape().back() on an empty shape (REV1B B1's out-of-range read): "
                         "the child does not report the expected refusal (it raises another error, returns or dies)"},
    {"id": "f2", "file": K, "kill": "model", "killing_test": f"{TM}::test_f2_site_in_range[apa_qg_kernel:mid]",
     "killing_row": "apa_qg_kernel:mid",
     "find": "  while (lo < hi) { int mid = lo + (hi - lo) / 2; if (ld<T>(boundaries, mid) < x) lo = mid + 1; "
             "else hi = mid; }\n",
     "replace": "  while (lo < hi) { int mid = (lo + hi) >> 1; if (ld<T>(boundaries, mid) < x) lo = mid + 1; "
                "else hi = mid; }  // NARROWF1 f2\n",
     "expected_failure": RANGE + " (lo + hi = 2415919105 at nb = 1610612736)"},
    {"id": "f3", "file": K, "kill": "model",
     "killing_test": f"{TM}::test_f2_site_in_range[apa_blend_softmax_kernel2#0]",
     "killing_row": "apa_blend_softmax_kernel2#0",
     "find": "    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {\n"
             "      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a; vcount += 1.f;\n",
     "replace": "    for (int j = lo + tid; j < hi; j += nt) {  // NARROWF1 f3\n"
                "      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a; vcount += 1.f;\n",
     "expected_failure": RANGE + " (lo + tid = 2147483648 at S = INT_MAX, lo = S - 1, tid = 2)"},
    {"id": "f4", "file": K, "kill": "model", "killing_test": f"{TM}::test_f2_site_in_range[int4_gemm_fused_kernel:k0]",
     "killing_row": "int4_gemm_fused_kernel:k0",
     "find": "  for (int64_t k0 = 0; k0 < K; k0 += TC_I4_TILE) {\n    // load x[row, k0+tx]\n",
     "replace": "  for (int k0 = 0; k0 < K; k0 += TC_I4_TILE) {  // NARROWF1 f4\n    // load x[row, k0+tx]\n",
     "expected_failure": RANGE + " (k0 = 2147483632 + 16 at K = 2147483646)"},
    {"id": "f5", "file": K, "kill": "cpu", "killing_test": f"{TR}::test_f1_row[RF5_blend_f32_f16]",
     "killing_row": "RF5_blend_f32_f16",
     "find": '  if (rank.dtype != bulk.dtype)  // NARROW-F1 R-F5\n'
             '    throw std::runtime_error("apa_blend_softmax: dtype mismatch");\n',
     "replace": "  " + mk("f5") + "\n",
     "expected_failure": MSG + " (the call reaches the kernel launch: CUDA calls > 0)"},
    {"id": "f6", "file": K, "kill": "cpu", "killing_test": f"{TR}::test_f1_row[RF6_int4_k0_N]",
     "killing_row": "RF6_int4_k0_N",
     "find": '  check_int_value("int4_linear_fused", "M (rows of x)", M);\n'
             '  check_int_value("int4_linear_fused", "N = packed.shape[0]", N);\n'
             '  if (K == 0) return zeros_checked(os, x.dtype, x.device, "int4_linear_fused zero fill");  '
             '// NARROW-F1 R-F6\n',
     "replace": "  " + mk("f6") + "\n"
                '  if (K == 0) return zeros_checked(os, x.dtype, x.device, "int4_linear_fused zero fill");\n'
                '  check_int_value("int4_linear_fused", "M (rows of x)", M);\n'
                '  check_int_value("int4_linear_fused", "N = packed.shape[0]", N);\n',
     "expected_failure": "assert rec['outcome'] == 'raised' fails: the call returns the (0, 2147483648) zero fill "
                         "(REV1B M1)"},
    {"id": "f7a", "file": K, "kill": "cpu",
     "killing_test": "tensor_cuda/tests/test_narrow_f1_refusals.py::test_i1_catalogue[R6b_device_boundaries]",
     "killing_row": "R6b_device_boundaries",
     "find": "  if (boundaries.device.type != rotated.device.type || boundaries.device.index != rotated.device.index ||\n"
             "      codebook.device.type != rotated.device.type || codebook.device.index != rotated.device.index)\n",
     "replace": "  " + mk("f7a") + "\n"
                "  if (codebook.device.type != rotated.device.type || codebook.device.index != rotated.device.index)\n",
     "expected_failure": MSG + " (the codebook-size refusal fires instead of the device refusal)"},
    {"id": "f7b", "file": K, "kill": "cpu",
     "killing_test": "tensor_cuda/tests/test_narrow_f1_refusals.py::test_i1_catalogue[R6b_device_codebook]",
     "killing_row": "R6b_device_codebook",
     "find": "  if (boundaries.device.type != rotated.device.type || boundaries.device.index != rotated.device.index ||\n"
             "      codebook.device.type != rotated.device.type || codebook.device.index != rotated.device.index)\n",
     "replace": "  " + mk("f7b") + "\n"
                "  if (boundaries.device.type != rotated.device.type || boundaries.device.index != rotated.device.index)\n",
     "expected_failure": MSG + " (the codebook-size refusal fires instead of the device refusal)"},
]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists (written once, before any mutant runs)")
    for m in MUTANTS:
        n = open(os.path.join(F_TREE, m["file"])).read().count(m["find"])
        assert n == 1, (m["id"], n)
    rec = {"written": now(), "order": "orders/NARROW_F1_REV1B_FIXES.md (F7, L41, L47, L77)", "base_tree": F_TREE,
           "base_sources": {f: sha(os.path.join(F_TREE, f)) for f in (K, B)},
           "verdict_rule": "killed: the named killing test fails AND the killing row's record carries 'NARROWF1 <id>' "
                           "(cpu: the row's captured stderr; model: the matched source line in the site's record)",
           "f7_split": "the order's f7 ('each R-6(b) device comparison dropped') is f7a and f7b; R-F8 allows a CPU "
                       "row, built from zero-element tensors labelled cuda:0 (no GPU), so neither is a GPU line",
           "mutants": MUTANTS}
    with open(REG, "w") as f:
        json.dump(rec, f, indent=1)
    print("registered", len(MUTANTS), rec["written"])


def get(i):
    return next(m for m in json.load(open(REG))["mutants"] if m["id"] == i)


def tree(i):
    m = get(i)
    t = os.path.join(MUT, i, "src_root", "tensor_cuda")
    if os.path.exists(os.path.join(t, m["file"])):
        return t
    os.makedirs(t, exist_ok=True)
    for x in ("CMakeLists.txt", "src", "include", "tensor_cuda", "tests"):
        s = os.path.join(F_TREE, x)
        (shutil.copytree if os.path.isdir(s) else shutil.copy2)(
            s, os.path.join(t, x), **({"dirs_exist_ok": True, "ignore": shutil.ignore_patterns("*.so", "__pycache__")}
                                      if os.path.isdir(s) else {}))
    p = os.path.join(t, m["file"])
    src = open(p).read()
    assert src.count(m["find"]) == 1, (i, src.count(m["find"]))
    open(p, "w").write(src.replace(m["find"], m["replace"]))
    print(i, "tree", t, sha(p))
    return t


def build(i):
    t = tree(i)
    d = os.path.join(MUT, i)
    if os.path.exists(os.path.join(d, "build", "module")):
        print(i, "already built")
        return
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowf1_build.py"), i, t,
                        os.path.join(d, "build"), os.path.join(ART, "mutants", "build")], cwd=ROOT, timeout=3500)
    print(i, "build exit", r.returncode, flush=True)


def run(i):
    m = get(i)
    t = tree(i)
    d = os.path.join(ART, "mutants", i)
    os.makedirs(d, exist_ok=True)
    test = TR if m["kill"] == "cpu" else TM
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/narrowf1_tmp")
    with open(os.path.join(d, "pytest.log"), "w") as log:
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p",
                            "OOMPolicy=continue", "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/narrowf1_tmp",
                            "--setenv=CUDA_VISIBLE_DEVICES=99", f"--setenv=NARROWF1_PACKAGE_PARENT={t}",
                            f"--setenv=NARROWF1_ARM={i}", f"--setenv=NARROWF1_RECORD_DIR={os.path.join(d, 'rows')}",
                            "nice", "-n", "19", "timeout", "1500", sys.executable, "-B", "-m", "pytest", "-q", "-p",
                            "no:cacheprovider", f"--basetemp=/tmp/narrowf1_tmp/pt/mut_{i}",
                            f"--junitxml={os.path.join(d, 'junit.xml')}", "-rfE", test], cwd=ROOT, stdout=log,
                           stderr=subprocess.STDOUT, env=env, timeout=1600)
    print(i, "pytest exit", r.returncode, flush=True)


def outcomes(xml, test):
    out = {}
    for tc in ET.parse(xml).getroot().iter("testcase"):
        st = "passed"
        for ch in tc:
            if ch.tag in ("failure", "error"):
                st = "failed" if ch.tag == "failure" else "error"
            elif ch.tag == "skipped":
                st = "skipped"
        out[f"{test}::{tc.get('name')}"] = st
    return out


def results():
    reg = json.load(open(REG))
    rows = []
    for m in reg["mutants"]:
        i = m["id"]
        test = TR if m["kill"] == "cpu" else TM
        r = {"id": i, "kill": m["kill"], "killing_test": m["killing_test"], "killing_row": m["killing_row"]}
        brec = os.path.join(ART, "mutants", "build", f"BUILD_{i}.json")
        if os.path.exists(brec):
            r["module_sha256"] = json.load(open(brec))["module_sha256"]
        src = os.path.join(MUT, i, "src_root", "tensor_cuda", m["file"])
        r["mutated_source_sha256"] = sha(src) if os.path.exists(src) else None
        xml = os.path.join(ART, "mutants", i, "junit.xml")
        if not os.path.exists(xml):
            r["verdict"] = "not run"
            rows.append(r)
            continue
        oc = outcomes(xml, test)
        r["tests_run"], r["tests_failed"] = len(oc), sorted(k.split("::", 1)[1] for k, v in oc.items()
                                                            if v in ("failed", "error"))
        if m["kill"] == "cpu":
            rec = os.path.join(ART, "mutants", i, "rows", m["killing_row"] + ".json")
        else:
            rec = os.path.join(ART, "mutants", i, "rows", "".join(c if c.isalnum() or c == "_" else "_"
                                                                 for c in m["killing_row"]) + ".json")
        markers = json.load(open(rec)).get("markers", []) if os.path.exists(rec) else None
        r["killing_row_markers"] = markers
        r["named_test_failed"] = oc.get(m["killing_test"]) in ("failed", "error")
        r["marker_in_killing_row"] = bool(markers and f"NARROWF1 {i}" in markers)
        r["verdict"] = "killed" if r["named_test_failed"] and r["marker_in_killing_row"] else "SURVIVED"
        rows.append(r)
    res = {"written": now(), "mutants_registered": reg["written"], "rows": rows,
           "killed": sum(r["verdict"] == "killed" for r in rows), "mutants": len(rows)}
    with open(os.path.join(ART, "MUTANT_RESULTS.json"), "w") as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print(r["id"], r["verdict"], r["killing_test"].split("::")[-1], r.get("killing_row_markers"),
              len(r.get("tests_failed", [])), "of", r.get("tests_run"))
    print("killed", res["killed"], "/", res["mutants"])


def main():
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    elif cmd in ("tree", "build", "run"):
        for i in sys.argv[2:]:
            {"tree": tree, "build": build, "run": run}[cmd](i)
    elif cmd == "results":
        results()


if __name__ == "__main__":
    main()
