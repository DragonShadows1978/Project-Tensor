"""NARROW-I1 G7 mutants: register, build and run the mutants of the order (n1-n22), each with a mutant-only marker.

  python3 -B -P scripts/narrowi1_mutants.py register          # writes artifacts/narrowi1/MUTANTS.json (refuses to overwrite)
  python3 -B -P scripts/narrowi1_mutants.py build <id> ...    # one build per mutant under /tmp/narrowi1_mut/<id>/
  python3 -B -P scripts/narrowi1_mutants.py run <id> ...      # the G2/G3 test file on the mutant, CUDA hidden
  python3 -B -P scripts/narrowi1_mutants.py results           # artifacts/narrowi1/MUTANT_RESULTS.json

Each mutant replaces one exact snippet of Build E's sources (it must occur once) with the mutated text, which writes
`NARROWI1 <id>` to stderr at the mutated line. A CPU mutant is killed when its named test fails and that row's record
carries the marker. GPU-only kills are staged as GPU lines (artifacts/narrowi1/GPU_LINES.json).
Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); reach markers after the RIP model (Offutt;
unverified, lead to check: "RIP reachability infection propagation Offutt"); scripts/eng6_mutants.py (this repo).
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
E_TREE = os.path.join(ROOT, "tensor_cuda/build-narrowi1/E/src_root/tensor_cuda")
MUT = "/tmp/narrowi1_mut"
ART = os.path.join(ROOT, "artifacts/narrowi1")
REG = os.path.join(ART, "MUTANTS.json")
TEST = "tensor_cuda/tests/test_narrow_i1_refusals.py"
K, B = "src/kernels.cu", "src/bindings.cpp"


def mk(i):
    return f'fprintf(stderr, "NARROWI1 {i}\\n");'


def drop(i, f, line, test, row, why):
    return {"id": i, "file": f, "find": line, "replace": "  " * (line.startswith("        ") + 1) + mk(i) + "\n",
            "kill": "cpu", "killing_test": f"{TEST}::{test}", "killing_row": row, "expected_failure": why}


CV = "  check_int_value("
MSG = ("assert rec['message'] == row['expect'][1] fails (or the RuntimeError / 0-call assertion before it): the "
       "row is no longer refused with this operand's message")
MUTANTS = [
    drop("n1", K, CV + '"apa_quantize_gather", "boundaries.numel()", boundaries.numel());\n',
         "test_g2_refusal[D1]", "D1", MSG + " (the call reaches the kernel launch: CUDA calls > 0)"),
    {"id": "n2", "file": K, "find": CV + '"apa_blend_softmax", "S = bulk.shape[-1]", S);\n'
                                         '  NDArray out(bulk.shape, bulk.dtype, bulk.device);\n',
     "replace": '  NDArray out(bulk.shape, bulk.dtype, bulk.device);\n  ' + mk("n2") + "\n" +
                CV + '"apa_blend_softmax", "S = bulk.shape[-1]", S);\n',
     "kill": "gpu", "killing_test": "GPU line n2 (artifacts/narrowi1/GPU_LINES.json)", "killing_row": "D2 device",
     "expected_failure": "the line's assertion 'device allocation calls (cudaMalloc, cudaMallocAsync) during the "
                         "refused call == 0' fails: the mutant allocates the output before refusing. On the CPU "
                         "the output is host memory, so test_g2_refusal[D2] is expected to pass on this mutant"},
    drop("n3", K, CV + '"apa_blend_softmax", "S = bulk.shape[-1]", S);\n', "test_g2_refusal[D2]", "D2", MSG),
    {"id": "n4", "file": K, "find": CV + '"apa_blend_softmax_sink", "S = bulk.shape[3]", S);\n',
     "replace": "  " + mk("n4") + " if (S > (int64_t)std::numeric_limits<int>::max() + 1) " +
                'check_int_value("apa_blend_softmax_sink", "S = bulk.shape[3]", S);\n',
     "kill": "cpu", "killing_test": f"{TEST}::test_g2_refusal[D3]", "killing_row": "D3",
     "expected_failure": MSG + " (S = INT_MAX + 1 = 2^31 passes the off-by-one bound)"},
    drop("n5", K, CV + '"int4_linear_fused", "M (rows of x)", M);\n', "test_g2_refusal[D6a]", "D6a", MSG),
    drop("n6", K, CV + '"int4_linear_fused", "N = packed.shape[0]", N);\n', "test_g2_refusal[D6b]", "D6b", MSG),
    drop("n7", K, CV + '"int4_linear_fused", "K = x.shape[-1]", K);\n', "test_g2_refusal[D6c]", "D6c", MSG),
    drop("n8", K, CV + '"int4_linear_fused", "G = K / group_size", K / group_size);\n', "test_g2_refusal[D4]", "D4",
         MSG + " (the K check refuses instead, naming K)"),
    drop("n9", K, CV + '"intn_linear_fused", "M (rows of x)", M);\n', "test_g2_refusal[D8a]", "D8a", MSG),
    drop("n10", K, CV + '"intn_linear_fused", "N = packed.shape[0]", N);\n', "test_g2_refusal[D7]", "D7", MSG),
    drop("n11", K, CV + '"intn_linear_fused", "K = in_features", K);\n', "test_g2_refusal[D8c]", "D8c", MSG),
    drop("n12", K, CV + '"intn_linear_fused", "G = in_features / group_size", G);\n', "test_g2_refusal[D8e]", "D8e",
         MSG + " (the K check refuses instead, naming K)"),
    drop("n13", K, CV + '"intn_linear_fused", "bytes = ceil(in_features * bits / 8)", bytes);\n',
         "test_g2_refusal[D8d]", "D8d", MSG + " (the K check refuses instead, naming K = 5726623061)"),
    drop("n14", K, CV + 'where, "M (rows of x)", M);\n', "test_g2_refusal[D10a]", "D10a",
         MSG + " (the existing 0-groups refusal fires instead)"),
    drop("n15", K, CV + 'where, "N (blocks\' output rows)", N);\n', "test_g2_refusal[D10b]", "D10b",
         MSG + " (the existing 0-groups refusal fires instead)"),
    drop("n16", K, CV + 'where, "K = 32 * G", K);\n', "test_g2_refusal[D10c]", "D10c",
         MSG + " (the call reaches the kernel launch)"),
    drop("n17", K, CV + 'where, "G (blocks\' group count)", G);\n', "test_g2_refusal[D10d]", "D10d",
         MSG + " (the K check refuses instead, naming K = 32 * G)"),
    {"id": "n18", "file": K, "find": "  if (v < 0 || v > std::numeric_limits<int>::max())\n"
                                     "    throw std::runtime_error(std::string(entry) + \": \" + what + \" = \" + "
                                     "std::to_string(v) +\n",
     "replace": "  " + mk("n18") + "\n  if (v < 0 || v >= std::numeric_limits<int>::max())\n"
                "    throw std::runtime_error(std::string(entry) + \": \" + what + \" = \" + std::to_string(v) +\n",
     "kill": "cpu", "killing_test": f"{TEST}::test_g3_boundary[D6a_pair_max]", "killing_row": "D6a_pair_max",
     "expected_failure": "assert not (raised and message.startswith(refused_prefix)) fails: M = INT_MAX is refused "
                         "by the shared check_int_value with >= in place of >"},
    drop("n19", B, '        check_int_arg("Tensor.sort", "t.shape[-1]", t.shape().back(), 0);\n',
         "test_g2_refusal[D11]", "D11", "assert rec['outcome'] == 'raised' fails: the 2^32 sort returns an empty "
                                        "(..., 0) result (k narrows to 0)"),
    drop("n20", B, '    check_int_arg("apa_blend_softmax", "Lq", Lq, kIntMin);\n', "test_g2_refusal[D12_bs_Lq]",
         "D12_bs_Lq", MSG + " (Lq narrows to 5 and the call reaches the launch)"),
    {"id": "n21", "file": K, "find": "  if (rank.shape != bulk.shape)  // NARROW-I1 F4 (R-6 a)\n"
                                     "    throw std::runtime_error(\"apa_blend_softmax: rank shape mismatch\");\n",
     "replace": "  " + mk("n21") + "\n", "kill": "cpu", "killing_test": f"{TEST}::test_g2_refusal[R6a_rank]",
     "killing_row": "R6a_rank", "expected_failure": MSG + " (the call reaches the launch)"},
    {"id": "n22", "file": K, "find": "  if (codebook.numel() <= boundaries.numel())\n"
                                     "    throw std::runtime_error(\"apa_quantize_gather: codebook.numel() = \" + "
                                     "std::to_string(codebook.numel()) +\n"
                                     "                             \" is below boundaries.numel() + 1 = \" + "
                                     "std::to_string(boundaries.numel()) +\n"
                                     "                             \" + 1, the entries the kernel reads; refused\");\n",
     "replace": "  " + mk("n22") + "\n", "kill": "cpu", "killing_test": f"{TEST}::test_g2_refusal[R6b_codebook]",
     "killing_row": "R6b_codebook", "expected_failure": MSG + " (the call reaches the launch)"},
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
        n = open(os.path.join(E_TREE, m["file"])).read().count(m["find"])
        assert n == 1, (m["id"], n)
    rec = {"written": now(), "order": "orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md (G7, L41, L47)",
           "base_tree": E_TREE, "base_sources": {f: sha(os.path.join(E_TREE, f)) for f in (K, B)},
           "verdict_rule": "killed: the named killing test fails AND the killing row's captured stderr carries "
                           "'NARROWI1 <id>' (CPU); GPU kills are staged lines whose verdict the lead's run gives",
           "mutants": MUTANTS}
    with open(REG, "w") as f:
        json.dump(rec, f, indent=1)
    print("registered", len(MUTANTS), rec["written"])


def get(i):
    reg = json.load(open(REG))
    return next(m for m in reg["mutants"] if m["id"] == i)


def build(i):
    m = get(i)
    d = os.path.join(MUT, i)
    tree = os.path.join(d, "src_root", "tensor_cuda")
    if os.path.exists(os.path.join(d, "build", "module")):
        print(i, "already built")
        return
    os.makedirs(tree, exist_ok=True)
    for x in ("CMakeLists.txt", "src", "include", "tensor_cuda", "tests"):
        s = os.path.join(E_TREE, x)
        (shutil.copytree if os.path.isdir(s) else shutil.copy2)(s, os.path.join(tree, x),
                                                               **({"dirs_exist_ok": True} if os.path.isdir(s) else {}))
    for so in [n for n in os.listdir(os.path.join(tree, "tensor_cuda")) if n.endswith(".so")]:
        os.remove(os.path.join(tree, "tensor_cuda", so))
    p = os.path.join(tree, m["file"])
    src = open(p).read()
    assert src.count(m["find"]) == 1, (i, src.count(m["find"]))
    open(p, "w").write(src.replace(m["find"], m["replace"]))
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowi1_build.py"), i, tree,
                        os.path.join(d, "build"), os.path.join(ART, "mutants", "build")], cwd=ROOT, timeout=3500)
    print(i, "build exit", r.returncode, flush=True)


def run(i):
    d = os.path.join(ART, "mutants", i)
    os.makedirs(d, exist_ok=True)
    tree = os.path.join(MUT, i, "src_root", "tensor_cuda")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/narrowi1_tmp", NARROWI1_PACKAGE_PARENT=tree,
               NARROWI1_RECORD_DIR=os.path.join(d, "rows"))
    with open(os.path.join(d, "pytest.log"), "w") as log:
        r = subprocess.run(["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p",
                            "OOMPolicy=continue", "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/narrowi1_tmp",
                            "--setenv=CUDA_VISIBLE_DEVICES=99", f"--setenv=NARROWI1_PACKAGE_PARENT={tree}",
                            f"--setenv=NARROWI1_RECORD_DIR={os.path.join(d, 'rows')}", "nice", "-n", "19",
                            "timeout", "1500", sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            f"--basetemp=/tmp/narrowi1_tmp/pt/mut_{i}", f"--junitxml={os.path.join(d, 'junit.xml')}",
                            "-rfE", TEST], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=1600)
    print(i, "pytest exit", r.returncode, flush=True)


def outcomes(xml):
    out = {}
    for tc in ET.parse(xml).getroot().iter("testcase"):
        nid = f"{tc.get('file') or TEST}::{tc.get('name')}"
        nid = f"{TEST}::{tc.get('name')}"
        st = "passed"
        for ch in tc:
            if ch.tag in ("failure", "error"):
                st = "failed" if ch.tag == "failure" else "error"
            elif ch.tag == "skipped":
                st = "skipped"
        out[nid] = st
    return out


def results():
    reg = json.load(open(REG))
    rows = []
    for m in reg["mutants"]:
        i = m["id"]
        brec = os.path.join(ART, "mutants", "build", f"BUILD_{i}.json")
        r = {"id": i, "kill": m["kill"], "killing_test": m["killing_test"], "killing_row": m["killing_row"],
             "built": os.path.exists(brec)}
        if r["built"]:
            r["module_sha256"] = json.load(open(brec))["module_sha256"]
        xml = os.path.join(ART, "mutants", i, "junit.xml")
        if os.path.exists(xml):
            oc = outcomes(xml)
            failed = sorted(k.split("::", 1)[1] for k, v in oc.items() if v in ("failed", "error"))
            r["cpu_tests_failed"] = failed
            r["cpu_tests_run"] = len(oc)
            rowrec = os.path.join(ART, "mutants", i, "rows", m["killing_row"] + ".json")
            markers = json.load(open(rowrec)).get("markers", []) if os.path.exists(rowrec) else None
            r["killing_row_markers"] = markers
            if m["kill"] == "cpu":
                named_failed = oc.get(m["killing_test"]) in ("failed", "error")
                r["named_test_failed"] = named_failed
                r["marker_in_killing_row"] = bool(markers and f"NARROWI1 {i}" in markers)
                r["verdict"] = "killed" if named_failed and r["marker_in_killing_row"] else "SURVIVED"
            else:
                r["verdict"] = "staged (GPU line)"
                r["cpu_named_row_passed_as_expected"] = oc.get(f"{TEST}::test_g2_refusal[D2]") == "passed"
        else:
            r["verdict"] = "not run"
        rows.append(r)
    res = {"written": now(), "mutants_registered": reg["written"], "rows": rows,
           "cpu_killed": sum(r["verdict"] == "killed" for r in rows),
           "cpu_mutants": sum(m["kill"] == "cpu" for m in reg["mutants"]),
           "gpu_staged": sum(r["verdict"].startswith("staged") for r in rows)}
    with open(os.path.join(ART, "MUTANT_RESULTS.json"), "w") as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print(r["id"], r["verdict"], r.get("killing_test", "").split("::")[-1], r.get("killing_row_markers"),
              len(r.get("cpu_tests_failed", [])))
    print("cpu killed", res["cpu_killed"], "/", res["cpu_mutants"], "gpu staged", res["gpu_staged"])


def main():
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    elif cmd == "build":
        for i in sys.argv[2:]:
            build(i)
    elif cmd == "run":
        for i in sys.argv[2:]:
            run(i)
    elif cmd == "results":
        results()


if __name__ == "__main__":
    main()
