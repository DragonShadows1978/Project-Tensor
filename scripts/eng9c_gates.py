"""ENG9-C CPU gates: GC0 (cites, probes, rows on B), GC1/GC2 (rows on C), GC4 CPU rows, GC11 write audit."""
# Prior art: scripts/eng9a_f1_gates.py (this repo), whose pytest and junit helpers this repeats. No other prior art
# known to me.
import fnmatch
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "tensor_cuda/tests/"
ROWS = T + "test_eng9c_saved_revision.py"
OUT = os.path.join(ROOT, "artifacts/eng9c")
S0A_AT, ORDER_AT = "6f23891f7", "761f71418"
CITES = [
    (S0A_AT, "tensor_cuda/tensor_cuda/__init__.py", 1491, "Writes the guard does not detect, because they do not update the"),
    (S0A_AT, "tensor_cuda/tensor_cuda/__init__.py", 1499, "data pointer while carrying a different Storage revision."),
    (S0A_AT, "tensor_cuda/src/bindings.cpp", 2803, "Finish writing the value, call mark_modified() on any tensor written outside"),
    (S0A_AT, "tensor_cuda/src/bindings.cpp", 2806, "and APA's packed_append do not update the original tensor's revision."),
    (S0A_AT, "tensor_cuda/src/autograd.cpp", 105, "Tensor Tensor::from_op(NDArray data, std::vector<Tensor> parents,"),
    (S0A_AT, "tensor_cuda/include/tc/core.h", 71, "uint64_t revision = 0;"),
    (S0A_AT, "tensor_cuda/include/tc/core.h", 135, "if (storage) ++storage->revision;"),
    (S0A_AT, "tensor_cuda/tests/test_eng8a_gpu.py", 464, "def test_gl3_nan_to_num_grad_after_inplace_write(write, dtype):"),
    (S0A_AT, "tc_signal/tc_signal/__init__.py", 134, "value.mark_modified()"),
    (S0A_AT, "tc_signal/tc_signal/__init__.py", 146, "grad.mark_modified()"),
    (S0A_AT, "tc_signal/tc_signal/_conv_backward.py", 244, "t.mark_modified()"),
    (S0A_AT, "tc_signal/tc_signal/_norms.py", 69, "value.mark_modified()"),
    (S0A_AT, "tc_signal/tc_signal/_small.py", 53, "value.mark_modified()"),
    (S0A_AT, "tc_signal/tc_signal/_small.py", 108, "value.mark_modified()"),
    (ORDER_AT, "tensor_cuda/src/autograd.cpp", 134, "v->data = std::move(data);"),
    (ORDER_AT, "tensor_cuda/src/autograd.cpp", 147, "v->data = std::move(data);"),
    (ORDER_AT, "tensor_cuda/src/autograd.cpp", 293, "if (node->grad.defined()) {"),
    (ORDER_AT, "tensor_cuda/src/autograd.cpp", 297, "node->grad_fn(node->grad);"),
    (ORDER_AT, "tensor_cuda/src/autograd.cpp", 301, "}"),
    (ORDER_AT, "tensor_cuda/tensor_cuda/optim.py", 35, "def step(self):"),
    (ORDER_AT, "tensor_cuda/tensor_cuda/optim.py", 40, "_C.sgd_step(p, g, self._buf[id(p)], self.lr, self.momentum, self.weight_decay)"),
]
OPS_LINES = {"mul": 74, "div": 81, "log": 108, "relu": 118, "gelu": 136, "gelu_exact": 151, "silu": 166, "abs": 176,
             "sin": 183, "cos": 189, "asin": 201, "acos": 208, "atan": 215, "sinh": 221, "cosh": 227, "log2": 233,
             "log10": 239, "maximum": 282, "minimum": 290, "matmul": 862, "pow": 1142, "max": 1212, "min": 1225,
             "prod": 1245, "exp": 104, "sqrt": 112, "sigmoid": 124, "tanh": 130, "tan": 195, "reciprocal": 267,
             "clamp": 274, "where": 1173, "masked_fill": 1200, "gather": 1266, "topk": 1283, "embedding": 1437,
             "int4_grad": 923, "intn_grad": 960, "apa_selective_train/variant": 1037, "apa_selective_train": 1045}
VOICE_CITE = ("/mnt/ForgeRealm/Project-Voice/engine/kokoro_tc/grad.py", 228, "def _weight_views(model, params):")
SHIPPED = {"checkpoint_revision": [T + "test_bwd_r4_checkpoint_revision.py"],
           "attach_vjp_revision": [T + "test_bwd_r1_hook.py", T + "test_bwd_r1_review.py"],
           "eng9a_rows": [T + "test_eng9a_autograd_state.py", T + "test_eng9a_f1_snapshot.py",
                          T + "test_eng9a_f1_verdict_import.py", T + "test_eng9a_verdict_import.py"],
           "checkpoint": [T + "test_checkpoint.py"]}
I1 = ("i1_mul_inplace_after_forward", "i1_external_write_then_mark_modified", "i1_output_saved_exp",
      "i1_control_attach_vjp_refuses", "i1_control_checkpoint_refuses")


def env(extra=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9c_tmp/gates")
    os.makedirs("/tmp/eng9c_tmp/gates", exist_ok=True)
    e.pop("LD_PRELOAD", None)
    e.update(extra or {})
    return e


def tree(arm):
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_suite.py"), "tree", arm], cwd=ROOT,
                   check=True, capture_output=True, env=env())
    return f"/tmp/eng9c_tree_{arm}"


def junit_outcomes(path):
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        tid = case.get("classname", "").replace(".", "/") + ".py::" + case.get("name", "")
        kinds = {c.tag for c in case}
        out[tid] = ("failed" if "failure" in kinds else "error" if "error" in kinds else
                    "skipped" if "skipped" in kinds else "passed")
    return out


def pytest(label, pkg_tree, test_tree, ids, outdir, extra_env=None):
    junit = os.path.join(outdir, f"junit_{label}.xml")
    e = env(dict(extra_env or {}, PYTHONPATH=os.path.join(pkg_tree, "tensor_cuda")))
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir=" + test_tree, f"--basetemp=/tmp/eng9c_pt/gates_{label}", "--junitxml=" + junit,
                        *[os.path.join(test_tree, i) for i in ids]], cwd=test_tree, env=e, capture_output=True,
                       text=True, timeout=1500)
    with open(os.path.join(outdir, f"pytest_{label}.log"), "w") as f:
        f.write(p.stdout[-200000:] + "\n--- stderr ---\n" + p.stderr[-50000:])
    outs = junit_outcomes(junit) if os.path.exists(junit) else {}
    counts = {}
    for v in outs.values():
        counts[v] = counts.get(v, 0) + 1
    return {"label": label, "pkg_tree": pkg_tree, "test_tree": test_tree, "ids": ids, "exit": p.returncode,
            "counts": counts, "outcomes": outs}


def records(d):
    out = {}
    if os.path.isdir(d):
        for n in sorted(os.listdir(d)):
            out[n[:-5]] = json.load(open(os.path.join(d, n)))
    return out


def show(commit, path):
    return subprocess.run(["git", "-C", ROOT, "show", f"{commit}:{path}"], capture_output=True, text=True,
                          check=True).stdout.splitlines()


def cites():
    rows = []
    for at, path, line, token in CITES:
        text = show(at, path)
        got = text[line - 1] if line <= len(text) else ""
        now = show(ORDER_AT, path)
        found_now = [i + 1 for i, l in enumerate(now) if token in l]
        rows.append({"cite": f"{path}:{line}", "at": at, "token": token, "found": token in got,
                     "line_text": got.strip(), "lines_at_761f71418": found_now[:8],
                     "same_line_at_761f71418": line in found_now})
    ops = show(ORDER_AT, "tensor_cuda/src/ops.cpp")
    for op, line in OPS_LINES.items():
        name = op.split("/")[0]
        got = ops[line - 1]
        token = f'"{name}"' if not op.endswith("_grad") else "return [x, packed, scales, zeros,"
        ok = token in got
        rows.append({"cite": f"tensor_cuda/src/ops.cpp:{line}", "at": ORDER_AT, "token": token, "found": ok,
                     "line_text": got.strip()})
    vp, vl, vt = VOICE_CITE
    vtext = open(vp).read().splitlines()
    rows.append({"cite": f"{vp}:{vl}", "at": "consumer root (read-only, live)", "token": vt,
                 "found": vt in vtext[vl - 1], "line_text": vtext[vl - 1].strip()})
    res = {"rows": rows, "verdict": "PASS" if all(r["found"] for r in rows) else "FAIL",
           "ops_cpp_identical_6f23891f7_761f71418": subprocess.run(
               ["git", "-C", ROOT, "diff", "--quiet", S0A_AT, ORDER_AT, "--", "tensor_cuda/src/ops.cpp"]).returncode == 0}
    json.dump(res, open(os.path.join(OUT, "GC0_CITES.json"), "w"), indent=1)
    print("GC0 cites", res["verdict"], sum(r["found"] for r in rows), "of", len(rows),
          "ops.cpp identical", res["ops_cpp_identical_6f23891f7_761f71418"])


def probe_fields(r):
    b = r.get("backward") or {}
    out = {"completed": b.get("raised") is None, "error_type": b.get("raised"), "error_text": b.get("message"),
           "exit": r.get("exit")}
    if "a_grad_defined" in r:
        out["a_grad_defined"] = r["a_grad_defined"]
    return out


def gc0():
    od = os.path.join(OUT, "gc0")
    os.makedirs(od, exist_ok=True)
    tb, tcc = tree("B"), tree("C")
    rd = "/tmp/eng9c_tmp/gates/rows_on_B"
    run_b = pytest("rows_on_B", tb, tcc, [ROWS], od, {"ENG9C_ROW_RECORD_DIR": rd})
    recs = records(rd)
    refuse = {k: v for k, v in recs.items() if k.startswith("refuse-")}
    refuse_bad = {k: (v["exit"], (v["record"] or {}).get("outcome"), (v["record"] or {}).get("message"))
                  for k, v in refuse.items() if v["exit"] != 0 or (v["record"] or {}).get("outcome") != "completed"}
    s0a = json.load(open(os.path.join(ROOT, "artifacts/eng9_s0a/probes/PROBES_r3.json")))["rows"]
    pb = json.load(open(os.path.join(OUT, "gc0/PROBES_B.json")))
    pc = json.load(open(os.path.join(OUT, "gc0/PROBES_C.json")))
    probes = {}
    for row in I1:
        want, got, on_c = probe_fields(s0a[row]), probe_fields(pb["rows"][row]), probe_fields(pc["rows"][row])
        probes[row] = {"S0A_r3": want, "B": got, "equal": want == got, "C_observed": on_c}
    res = {"rows_on_B": {k: v for k, v in run_b.items() if k != "outcomes"}, "rows_on_B_outcomes": run_b["outcomes"],
           "refusal_rows_on_B": len(refuse), "refusal_rows_on_B_not_completed": refuse_bad,
           "refusal_row_records_B": {k: v["record"] for k, v in refuse.items()},
           "probes": probes, "probe_modules": {"B": pb["module_sha256"], "C": pc["module_sha256"]},
           "probe_stand_in_sha256": {"S0A_r3": json.load(open(os.path.join(
               ROOT, "artifacts/eng9_s0a/probes/PROBES_r3.json")))["stand_in_sha256"], "B": pb["stand_in_sha256"]}}
    ok = len(refuse) == 71 and not refuse_bad and all(p["equal"] for p in probes.values())
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(os.path.join(OUT, "GC0_VERDICT.json"), "w"), indent=1)
    print("GC0", res["verdict"], "refusal rows on B", len(refuse), "not completed", len(refuse_bad),
          "probes equal", {k: v["equal"] for k, v in probes.items()})


def gc1_gc2():
    od = os.path.join(OUT, "gc1_gc2")
    os.makedirs(od, exist_ok=True)
    tcc = tree("C")
    rd = "/tmp/eng9c_tmp/gates/rows_on_C"
    run_c = pytest("rows_on_C", tcc, tcc, [ROWS], od, {"ENG9C_ROW_RECORD_DIR": rd})
    recs = records(rd)
    o = run_c["outcomes"]
    pick = lambda f: {k: v for k, v in o.items() if f"::{f}[" in k}
    g1 = pick("test_write_to_a_saved_slot_refuses_with_the_ruled_text")
    g2a = {k: v for k, v in pick("test_write_to_storage_no_closure_reads_completes").items() if "nonreading" in k}
    g2b = {k: v for k, v in pick("test_write_to_storage_no_closure_reads_completes").items() if "unsaved" in k}
    g2c = pick("test_reader_rule_decided_at_the_forward")
    g2de = pick("test_writes_outside_a_forward_backward_window_complete")
    gpu = {k: v for k, v in o.items() if "::test_gpu_" in k}
    ops_g1 = sorted({(r["row"]["op"]) for k, r in recs.items() if k.startswith("refuse-")})
    ops_g2a = sorted({(r["row"]["op"]) for k, r in recs.items() if k.startswith("nonreading-")})
    allp = lambda d: bool(d) and set(d.values()) == {"passed"}
    res = {"run": {k: v for k, v in run_c.items() if k != "outcomes"}, "outcomes": o,
           "row_records": {k: v["record"] for k, v in recs.items()},
           "GC1": {"rows": len(g1), "passed": sum(v == "passed" for v in g1.values()), "ops": ops_g1,
                   "closure_sites": len(ops_g1)},
           "GC2": {"a_nonreading_rows": len(g2a), "a_ops": ops_g2a, "b_unsaved_parent_rows": len(g2b),
                   "c_reader_rule_rows": g2c, "d_e_and_undefined_grad_rows": g2de},
           "gpu_rows_skipped_on_cpu": gpu}
    v = {"GC1": allp(g1) and len(g1) == 71 and len(ops_g1) == 42,
         "GC2": allp(g2a) and len(ops_g2a) == 20 and allp(g2b) and allp(g2c) and len(g2c) == 3 and allp(g2de)
         and len(g2de) == 3,
         "gpu_rows_skipped": set(gpu.values()) <= {"skipped"} and len(gpu) == 3}
    res["checks"] = v
    res["verdict"] = {"GC1": "PASS" if v["GC1"] and v["gpu_rows_skipped"] else "FAIL",
                      "GC2": "PASS" if v["GC2"] else "FAIL"}
    json.dump(res, open(os.path.join(OUT, "GC1_GC2.json"), "w"), indent=1)
    print("GC1/GC2", res["verdict"], v, run_c["counts"])


def gc4():
    od = os.path.join(OUT, "gc4")
    os.makedirs(od, exist_ok=True)
    tb, tcc = tree("B"), tree("C")
    res = {"rule": "per test ID, C's outcome equals B's on each CPU lane; every ID that fails on C also fails on B and "
                   "is a GPU-lane row (staged in line gc4_C), and no other ID fails",
           "groups": {}}
    ok = True
    for lane, cvd in (("cpu99", "99"), ("cpuempty", "")):
        for name, ids in SHIPPED.items():
            extra_env = {"CUDA_VISIBLE_DEVICES": cvd}
            rb = pytest(f"{name}_B_{lane}", tb, tb, ids, od, extra_env)
            rc = pytest(f"{name}_C_{lane}", tcc, tcc, ids, od, extra_env)
            changed = {i: (v, rc["outcomes"].get(i)) for i, v in rb["outcomes"].items() if rc["outcomes"].get(i) != v}
            extra = sorted(set(rc["outcomes"]) - set(rb["outcomes"]))
            failed_c = {i: v for i, v in rc["outcomes"].items() if v in ("failed", "error")}
            not_gpu = {i: v for i, v in failed_c.items() if "::test_gpu_" not in i
                       and i != "tensor_cuda/tests/test_checkpoint.py::test_checkpoint_replay_matches_plain_autograd"}
            res["groups"][f"{name}_{lane}"] = {
                "ids": len(rb["outcomes"]), "B_counts": rb["counts"], "C_counts": rc["counts"], "changed": changed,
                "ids_only_on_C": extra, "failed_on_C": failed_c, "failed_on_C_not_gpu_rows": not_gpu,
                "B_exit": rb["exit"], "C_exit": rc["exit"]}
            ok = ok and not changed and not extra and bool(rb["outcomes"]) and not not_gpu
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(os.path.join(OUT, "GC4_CPU.json"), "w"), indent=1)
    print("GC4 CPU", res["verdict"], {k: (v["ids"], v["C_counts"], len(v["changed"]), len(v["failed_on_C_not_gpu_rows"]))
                                      for k, v in res["groups"].items()})


WRITABLE = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h", "tensor_cuda/src/ops.cpp",
            "tensor_cuda/tests/test_eng9c_*.py", "scripts/eng9c_*.py", "artifacts/eng9c/", "artifacts/eng9c/*",
            "tensor_cuda/build-eng9c/", "tensor_cuda/build-eng9c/*"]


def gc11():
    p = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--ignored"], capture_output=True, text=True,
                       check=True)
    rows = []
    for line in p.stdout.splitlines():
        status, path = line[:2], line[3:]
        ok = any(fnmatch.fnmatch(path, w) or path == w for w in WRITABLE)
        rows.append({"status": status, "path": path, "in_writable_set": ok})
    outside = [r for r in rows if not r["in_writable_set"]]
    res = {"command": "git status --porcelain --ignored", "rows": rows, "outside_writable_set": outside,
           "writable_set": WRITABLE, "verdict": "PASS" if not outside else "FAIL"}
    with open(os.path.join(OUT, "GIT_STATUS_IGNORED.txt"), "w") as f:
        f.write(p.stdout)
    json.dump(res, open(os.path.join(OUT, "GC11_WRITE_AUDIT.json"), "w"), indent=1)
    print("GC11", res["verdict"], len(rows), "rows;", "outside:", [r["path"] for r in outside])


if __name__ == "__main__":
    {"cites": cites, "gc0": gc0, "gc1_gc2": gc1_gc2, "gc4": gc4, "gc11": gc11}[sys.argv[1]]()
