"""NARROW-F2 K6 mutants: register, build and run the order's mutants (g1, g1b, gm1 to gm6), each with a NARROWF2 marker.

  python3 -B -P scripts/narrowf2_mutants.py register          # writes artifacts/narrowf2/MUTANTS.json (once)
  python3 -B -P scripts/narrowf2_mutants.py tree <id> ...     # mutated tree under /tmp/narrowf2_mut/<id>/
  python3 -B -P scripts/narrowf2_mutants.py build <id> ...    # builds a mutant's tree (scripts/narrowf2_build.py)
  python3 -B -P scripts/narrowf2_mutants.py run <id> ...      # the killing test file on the mutant, CUDA hidden
  python3 -B -P scripts/narrowf2_mutants.py results           # artifacts/narrowf2/MUTANT_RESULTS.json

A "kernel" mutant replaces exact snippets of Build G's kernels.cu (each must occur once) in a copy of G's source tree,
with "NARROWF2 <id>" on each mutated line, and its killing test file runs with NARROWF2_PACKAGE_PARENT on that tree. The
"models" mutant gm1 replaces one line of a copy of scripts/narrowi1_models.py (REV2's group_size 1 operands for D8c)
and its killing test file runs with NARROWF2_MODELS_DIR on that copy. Killed: the named test fails and the killing
row's record carries the marker. g1 is also built, for the staged row0 GPU line.
Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/narrowf1_mutants.py (this repo), copied in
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
G_TREE = os.path.join(ROOT, "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda")
MUT = "/tmp/narrowf2_mut"
ART = os.path.join(ROOT, "artifacts/narrowf2")
REG = os.path.join(ART, "MUTANTS.json")
TR = "tensor_cuda/tests/test_narrow_f2_row0.py"
TM = "tensor_cuda/tests/test_narrow_f2_models.py"
K = "src/kernels.cu"
CLAMP = "  row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);  // NARROW-F2 R-G1\n"
BS = '  check_int_value("apa_blend_softmax", "rows (launch grid)", rows);\n'
SK = '  check_int_value("apa_blend_softmax_sink", "rows B * H * L (launch grid)", rows);\n'
D8C = '    "D8c": (*IN, "K", lambda v: intn_ops(K=v, gs=gs_for_k(v)),\n'
LOOP0 = ("    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {\n"
         "      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a; vcount += 1.f;\n")
RANGE = "assert not bad fails: the site's rows leave their registered interval or index range"
MUTANTS = [
    {"id": "g1", "kind": "kernel", "file": K, "build": True,
     "killing_test": f"{TR}::test_k1_rev2_row0[0-apa_blend_softmax]", "killing_record": "k1_rev2_apa_blend_softmax_0",
     "edits": [[BS + CLAMP, BS + '  fprintf(stderr, "NARROWF2 g1\\n");\n'],
               [SK + CLAMP, SK + '  fprintf(stderr, "NARROWF2 g1\\n");\n']],
     "expected_failure": "assert ok fails: without the saturation, row0 = INT64_MAX overflows abs_i + S - Lq + 1 "
                         "(signed overflow event) and the wrapped hi is 0 where exact arithmetic gives 1 (REV2 R2-B1); "
                         "the staged row0 GPU line runs this build as arm g1"},
    {"id": "g1b", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TR}::test_k1_row0_between_2p31_and_bound[0-apa_blend_softmax]",
     "killing_record": "k1_between_apa_blend_softmax_0",
     "edits": [[BS + CLAMP, BS + "  row0 = std::clamp<int64_t>(row0, -2147483648, 2147483648);  // NARROWF2 g1b\n"]],
     "expected_failure": "assert ok fails: at row0 = -2^31 - 1, i_local = INT_MAX - 1, S = INT_MAX, Lq = 1 exact hi "
                         "is 2147483644 but the +-2^31 saturation gives 2147483645"},
    {"id": "gm1", "kind": "models", "file": "scripts/narrowi1_models.py", "build": False,
     "killing_test": f"{TM}::test_k2_model_target_is_first_refusal[D8c]", "killing_record": "k2_model_D8c",
     "edits": [[D8C, '    "D8c": (*IN, "K", lambda v: intn_ops(K=v, gs=1 << 30) if v % (1 << 30) == 0 else '
                     'intn_ops(K=v, gs=1),  # NARROWF2 gm1\n']],
     "expected_failure": "assert m['i_pass'] fails: at K = 4294967295 and 4294967301 with group_size 1, "
                         "G = in_features / group_size refuses before K (REV2 R2-M1)"},
    {"id": "gm2", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TM}::test_k2_model_target_is_first_refusal[D4]", "killing_record": "k2_model_D4",
     "edits": [['"G = K / group_size", K / group_size);', '"G = K / group_size", K);  // NARROWF2 gm2']],
     "expected_failure": "assert m['i_pass'] fails: with group_size 2 the checked value K = 2 * INT_MAX refuses at "
                         "G = INT_MAX (REV2 R2-M1)"},
    {"id": "gm3", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TM}::test_k2_model_target_is_first_refusal[D2]", "killing_record": "k2_model_D2",
     "edits": [['  check_int_value("apa_blend_softmax", "S',
                '  if (S > 2147483647) return bulk;  // NARROWF2 gm3\n  check_int_value("apa_blend_softmax", "S']],
     "expected_failure": "assert m['i_pass'] fails: the return is taken before the S check for every S > INT_MAX "
                         "(REV2 R2-M1)"},
    {"id": "gm4", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TM}::test_k2_site_interval_and_search[apa_blend_softmax_kernel2#0]",
     "killing_record": "k2_site_apa_blend_softmax_kernel2_0",
     "edits": [[LOOP0, LOOP0.replace("(int64_t)lo + tid; j < hi; j += nt) {",
                                     "(int64_t)lo - tid; j < hi; j += nt) {  // NARROWF2 gm4")]],
     "expected_failure": RANGE + " (j = -255 at lo = 0, tid = 255; REV2 R2-T1)"},
    {"id": "gm5", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TM}::test_k2_site_interval_and_search[apa_blend_softmax_kernel2#0]",
     "killing_record": "k2_site_apa_blend_softmax_kernel2_0",
     "edits": [[LOOP0, LOOP0.replace("(int64_t)lo + tid; j < hi; j += nt) {",
                                     "(int64_t)lo + tid; j < lo; j += nt) {  // NARROWF2 gm5")]],
     "expected_failure": RANGE + " (bound lo is not the registered hi; REV2 R2-T1)"},
    {"id": "gm6", "kind": "kernel", "file": K, "build": False,
     "killing_test": f"{TM}::test_k2_site_interval_and_search[apa_qg_kernel:mid]",
     "killing_record": "k2_site_apa_qg_kernel_mid",
     "edits": [["lo = mid + 1; else hi = mid; }\n", "lo = mid; else hi = mid; }  // NARROWF2 gm6\n"]],
     "expected_failure": RANGE + " (lo = mid makes no progress: no convergence within nb.bit_length() steps; "
                                 "REV2 R2-T2)"},
]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def base_file(m):
    return os.path.join(G_TREE, m["file"]) if m["kind"] == "kernel" else os.path.join(ROOT, m["file"])


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists (written once, before any mutant runs)")
    for m in MUTANTS:
        text = open(base_file(m)).read()
        for old, new in m["edits"]:
            assert text.count(old) == 1, (m["id"], text.count(old))
            assert "NARROWF2 " + m["id"] in new, m["id"]
    rec = {"written": now(), "order": "orders/NARROW_F2_REV2_FIXES.md (K6, L41, L47, L77)", "base_tree": G_TREE,
           "base_sources": {K: sha(os.path.join(G_TREE, K)), "scripts/narrowi1_models.py":
                            sha(os.path.join(ROOT, "scripts/narrowi1_models.py"))},
           "verdict_rule": "killed: the named killing test fails AND the killing row's record carries "
                           "'NARROWF2 <id>' (the mutated line, read by the model, or the entry body text)",
           "k2_link": "gm1 to gm6 are REV2's six model substitutions; the same substitutions run in memory as K2's "
                      "test_k2_rev2_substitution_fails_its_model rows",
           "mutants": MUTANTS}
    with open(REG, "w") as f:
        json.dump(rec, f, indent=1)
    print("registered", len(MUTANTS), rec["written"], sha(REG))


def get(i):
    return next(m for m in json.load(open(REG))["mutants"] if m["id"] == i)


def tree(i):
    m = get(i)
    if m["kind"] == "models":
        d = os.path.join(MUT, i, "scripts")
        p = os.path.join(d, "narrowi1_models.py")
        if not os.path.exists(p):
            os.makedirs(d, exist_ok=True)
            shutil.copy2(os.path.join(ROOT, "scripts/narrowf1_models.py"), os.path.join(d, "narrowf1_models.py"))
            text = open(os.path.join(ROOT, m["file"])).read()
            for old, new in m["edits"]:
                assert text.count(old) == 1, (i, text.count(old))
                text = text.replace(old, new)
            open(p, "w").write(text)
        print(i, "models dir", d, sha(p))
        return d
    t = os.path.join(MUT, i, "src_root", "tensor_cuda")
    p = os.path.join(t, m["file"])
    if os.path.exists(p):
        return t
    os.makedirs(t, exist_ok=True)
    for x in ("CMakeLists.txt", "src", "include", "tensor_cuda", "tests"):
        s = os.path.join(G_TREE, x)
        (shutil.copytree if os.path.isdir(s) else shutil.copy2)(
            s, os.path.join(t, x), **({"dirs_exist_ok": True, "ignore": shutil.ignore_patterns("*.so", "__pycache__")}
                                      if os.path.isdir(s) else {}))
    text = open(p).read()
    for old, new in m["edits"]:
        assert text.count(old) == 1, (i, text.count(old))
        text = text.replace(old, new)
    open(p, "w").write(text)
    print(i, "tree", t, sha(p))
    return t


def build(i):
    t = tree(i)
    d = os.path.join(MUT, i)
    if os.path.exists(os.path.join(d, "build", "module")):
        print(i, "already built")
        return
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowf2_build.py"), i, t,
                        os.path.join(d, "build"), os.path.join(ART, "mutants", "build")], cwd=ROOT, timeout=3500)
    print(i, "build exit", r.returncode, flush=True)


def run(i):
    m = get(i)
    t = tree(i)
    d = os.path.join(ART, "mutants", i)
    os.makedirs(d, exist_ok=True)
    test = m["killing_test"].split("::")[0]
    var = "NARROWF2_MODELS_DIR" if m["kind"] == "models" else "NARROWF2_PACKAGE_PARENT"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/narrowf2_tmp")
    with open(os.path.join(d, "pytest.log"), "w") as log:
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p",
                            "OOMPolicy=continue", "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/narrowf2_tmp",
                            "--setenv=CUDA_VISIBLE_DEVICES=99", f"--setenv={var}={t}",
                            f"--setenv=NARROWF2_RECORD_DIR={os.path.join(d, 'rows')}",
                            "nice", "-n", "19", "timeout", "1500", sys.executable, "-B", "-m", "pytest", "-q", "-p",
                            "no:cacheprovider", f"--basetemp=/tmp/narrowf2_tmp/pt/mut_{i}",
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
        test = m["killing_test"].split("::")[0]
        r = {"id": i, "kind": m["kind"], "killing_test": m["killing_test"], "killing_record": m["killing_record"]}
        brec = os.path.join(ART, "mutants", "build", f"BUILD_{i}.json")
        if os.path.exists(brec):
            r["module_sha256"] = json.load(open(brec))["module_sha256"]
        src = (os.path.join(MUT, i, "scripts", "narrowi1_models.py") if m["kind"] == "models"
               else os.path.join(MUT, i, "src_root", "tensor_cuda", m["file"]))
        r["mutated_source_sha256"] = sha(src) if os.path.exists(src) else None
        xml = os.path.join(ART, "mutants", i, "junit.xml")
        if not os.path.exists(xml):
            r["verdict"] = "not run"
            rows.append(r)
            continue
        oc = outcomes(xml, test)
        r["tests_run"] = len(oc)
        r["tests_failed"] = sorted(k.split("::", 1)[1] for k, v in oc.items() if v in ("failed", "error"))
        rec = os.path.join(ART, "mutants", i, "rows", m["killing_record"] + ".json")
        markers = json.load(open(rec)).get("markers", []) if os.path.exists(rec) else None
        r["killing_row_markers"] = markers
        r["named_test_failed"] = oc.get(m["killing_test"]) in ("failed", "error")
        r["marker_in_killing_row"] = bool(markers and f"NARROWF2 {i}" in markers)
        r["verdict"] = "killed" if r["named_test_failed"] and r["marker_in_killing_row"] else "SURVIVED"
        rows.append(r)
    res = {"written": now(), "mutants_registered": reg["written"], "registry_sha256": sha(REG), "rows": rows,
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
