"""ENG9-A CPU gates (GA0 to GA3, GA8), each on a suite tree from scripts/eng9a_suite.py, never the live worktree.

  python3 -B -P scripts/eng9a_gates.py ga0     S0-A probe copies on B and E; the eng9a rows (tree E's test file) on
                                               B; S0-A cites re-located at f934e7061 (L99) -> artifacts/eng9a/GA0/
  python3 -B -P scripts/eng9a_gates.py rows    GA1 to GA3 on E: test_eng9a_autograd_state.py with row records, the
                                               callback row, test_checkpoint.py, test_bwd_r4_checkpoint_revision.py,
                                               the ENG8H-F2/F3 rows, the attach_vjp files; the R-F3 cross-run
                                               -> artifacts/eng9a/GA1_GA3/
  python3 -B -P scripts/eng9a_gates.py ga8     git status --porcelain --ignored against the writable set
                                               -> artifacts/eng9a/GA8_WRITE_AUDIT.json
Every pytest child: CUDA_VISIBLE_DEVICES=99, -p no:cacheprovider, --basetemp and TMPDIR under /tmp/eng9a_*.

Prior art: the S0-A probes (copied, L08) and ENG8 gate runners (this repo). No other prior art known to me.
"""
import fnmatch
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "f934e7061"
T = "tensor_cuda/tests/"
F3 = T + "test_eng8h_host_guard.py::test_f3_op_edge_inactive_at_forward_passes_nothing"
CALLBACK = T + "test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane"
CITES = [
    ("tensor_cuda/src/autograd.cpp", 17, "static std::atomic<bool> g_grad_enabled{true};"),
    ("tensor_cuda/src/autograd.cpp", 18, "static thread_local std::optional<bool> callback_grad_mode;"),
    ("tensor_cuda/src/autograd.cpp", 22, "void set_grad_enabled(bool e) {"),
    ("tensor_cuda/src/autograd.cpp", 86, "void Variable::accumulate_grad(const NDArray& g) {"),
    ("tensor_cuda/src/autograd.cpp", 108, "if (grad_enabled())"),
    ("tensor_cuda/src/autograd.cpp", 121, "v->parent_active.push_back(p.v->requires_grad);"),
    ("tensor_cuda/src/autograd.cpp", 228, "top.first->parent_active[top.second - 1] && p->requires_grad"),
    ("tensor_cuda/src/autograd.cpp", 259, "if (seed) v->accumulate_grad(*seed);"),
    ("tensor_cuda/src/autograd.cpp", 260, "else v->accumulate_grad(NDArray::full("),
    ("tensor_cuda/src/ops.cpp", 61, "a.v->accumulate_grad(g);"),
    ("tensor_cuda/src/bindings.cpp", 158, "bool req = grad_enabled() && any_req;"),
    ("tensor_cuda/src/bindings.cpp", 187, "NoGradGuard guard;"),
    ("tensor_cuda/src/bindings.cpp", 213, "bool prev = grad_enabled();"),
    ("tensor_cuda/src/bindings.cpp", 214, "set_grad_enabled(true);"),
    ("tensor_cuda/src/bindings.cpp", 227, "replay_out.backward(g);"),
    ("tensor_cuda/src/bindings.cpp", 235, "if (inputs[i].requires_grad() && replay_inputs[i].grad().defined()) {"),
    ("tensor_cuda/tests/test_eng8h_host_guard.py", 755, 'assert g["x"] is None and g["p"] is not None and g["b"] is not None, rec'),
    ("tensor_cuda/tensor_cuda/__init__.py", 1541, "_C.set_grad_enabled(False)"),
]


def env(extra=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9a_tmp/gates")
    os.makedirs("/tmp/eng9a_tmp/gates", exist_ok=True)
    e.update(extra or {})
    return e


def tree(arm):
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_suite.py"), "tree", arm], cwd=ROOT,
                   check=True, capture_output=True, env=env())
    return f"/tmp/eng9a_tree_{arm}"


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
                        "--rootdir=" + test_tree, f"--basetemp=/tmp/eng9a_pt/gates_{label}", "--junitxml=" + junit,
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


def ga0():
    od = os.path.join(ROOT, "artifacts/eng9a/GA0")
    os.makedirs(od, exist_ok=True)
    tb, te = tree("B"), tree("E")
    probes = {}
    for arm, t in (("B", tb), ("E", te)):
        out = os.path.join(od, f"PROBES_{arm}.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_s0a_run_probes.py"),
                            os.path.join(t, "tensor_cuda"), "/tmp/eng9a_standin/eng8_fakert.so", out], cwd=ROOT,
                           env=env(), capture_output=True, text=True, timeout=900)
        probes[arm] = {"exit": p.returncode, "file": os.path.relpath(out, ROOT)}
    r3 = json.load(open(os.path.join(ROOT, "artifacts/eng9_s0a/probes/PROBES_r3.json")))["rows"]
    pb = json.load(open(os.path.join(od, "PROBES_B.json")))["rows"]
    pe = json.load(open(os.path.join(od, "PROBES_E.json")))["rows"]
    strip = lambda r: {k: v for k, v in r.items() if k != "exit"}
    rows = {k: {"B_equals_S0A_r3": strip(pb[k]) == strip(r3[k]), "B": strip(pb[k]), "E": strip(pe[k])}
            for k in r3 if k.startswith(("i2_", "i3_"))}
    rec_dir = "/tmp/eng9a_tmp/gates/ga0_rows_B"
    run_b = pytest("ga0_rows_on_B", tb, te, [T + "test_eng9a_autograd_state.py"], od,
                   {"ENG9A_ROW_RECORD_DIR": rec_dir})
    cites = []
    for path, line, token in CITES:
        text = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True,
                              check=True).stdout.splitlines()
        got = text[line - 1] if line <= len(text) else ""
        cites.append({"cite": f"{path}:{line}", "token": token, "found": token in got, "line_text": got.strip()})
    base_rows = {k: v for k, v in records(rec_dir).items()}
    res = {"S0A_probes": probes, "S0A_rows_i2_i3": rows,
           "all_B_rows_equal_S0A_r3": all(r["B_equals_S0A_r3"] for r in rows.values()),
           "eng9a_rows_on_B": {k: v for k, v in run_b.items() if k != "outcomes"},
           "eng9a_rows_on_B_outcomes": run_b["outcomes"], "eng9a_row_records_on_B": base_rows,
           "L99_cites_at_f934e7061": cites, "L99_all_found": all(c["found"] for c in cites)}
    gr = lambda r: (base_rows.get(r, {}).get("record") or {})
    frozen_defined = [r for r in ("add", "mul", "matmul_frozen_b", "matmul_frozen_a", "where", "cat",
                                  "nonleaf_no_grad", "nonleaf_setter", "detach_view", "flip_frozen_then_unfrozen",
                                  "flip_active_then_frozen")
                      if any(not want and gr(r).get("grad", {}).get(k) for k, want in
                             dict(add={"a": 0}, mul={"a": 0}, matmul_frozen_b={"b": 0}, matmul_frozen_a={"a": 0},
                                  where={"x": 0}, cat={"a": 0}, nonleaf_no_grad={"c": 0}, nonleaf_setter={"p": 0},
                                  detach_view={"d": 0}, flip_frozen_then_unfrozen={"a": 0},
                                  flip_active_then_frozen={"a": 0})[r].items())]
    res["base_behaviour"] = {
        "frozen_grad_defined_rows_on_B": frozen_defined,
        "cross_thread_read_on_B": gr("thread_no_grad_cross").get("observer"),
        "S0A_cross_thread_read_on_B": pb["i3_no_grad_leaks_across_threads"].get(
            "observer_grad_enabled_while_other_thread_in_no_grad")}
    ok = (res["all_B_rows_equal_S0A_r3"] and res["L99_all_found"] and len(frozen_defined) == 11
          and res["base_behaviour"]["cross_thread_read_on_B"] is False
          and res["base_behaviour"]["S0A_cross_thread_read_on_B"] is False)
    res["verdict"] = "PASS" if ok else "FAIL"
    json.dump(res, open(os.path.join(od, "GA0.json"), "w"), indent=1)
    print("GA0", res["verdict"], "B==r3", res["all_B_rows_equal_S0A_r3"], "cites", res["L99_all_found"],
          "frozen rows defined on B", len(frozen_defined), "cross-thread", res["base_behaviour"])


def rows():
    od = os.path.join(ROOT, "artifacts/eng9a/GA1_GA3")
    os.makedirs(od, exist_ok=True)
    tb, te = tree("B"), tree("E")
    rec_dir = "/tmp/eng9a_tmp/gates/rows_E"
    runs = {}
    runs["eng9a_rows_E"] = pytest("eng9a_rows_E", te, te, [T + "test_eng9a_autograd_state.py"], od,
                                  {"ENG9A_ROW_RECORD_DIR": rec_dir})
    runs["callback_E"] = pytest("callback_E", te, te, [CALLBACK], od)
    runs["checkpoint_E"] = pytest("checkpoint_E", te, te, [T + "test_checkpoint.py",
                                                           T + "test_bwd_r4_checkpoint_revision.py"], od)
    runs["attach_vjp_E"] = pytest("attach_vjp_E", te, te, [T + "test_bwd_r1_hook.py", T + "test_bwd_r1_review.py"], od)
    runs["eng8h_host_guard_E"] = pytest("eng8h_host_guard_E", te, te, [T + "test_eng8h_host_guard.py"], od)
    runs["eng8h_host_guard_B"] = pytest("eng8h_host_guard_B", tb, tb, [T + "test_eng8h_host_guard.py"], od)
    runs["rf3_old_text_on_E"] = pytest("rf3_old_text_on_E", te, tb, [F3], od)
    runs["rf3_new_text_on_B"] = pytest("rf3_new_text_on_B", tb, te, [F3], od)
    recs = records(rec_dir)
    o = lambda k: runs[k]["outcomes"]
    f2 = {k: v for k, v in o("eng8h_host_guard_E").items() if "test_f2_failed_backward_restores_every_leaf_grad" in k}
    f2b = {k: v for k, v in o("eng8h_host_guard_B").items() if "test_f2_failed_backward_restores_every_leaf_grad" in k}
    host_diff = {k: (o("eng8h_host_guard_B").get(k), v) for k, v in o("eng8h_host_guard_E").items()
                 if o("eng8h_host_guard_B").get(k) != v}
    e_rows = o("eng9a_rows_E")
    ga1 = [k for k in e_rows if "test_frozen_operand" in k or "test_gradient_needs" in k]
    ga2 = [k for k in e_rows if "thread" in k or "vjp_leaves" in k]
    res = {"runs": {k: {x: y for x, y in v.items() if x != "outcomes"} for k, v in runs.items()},
           "outcomes": {k: v["outcomes"] for k, v in runs.items()}, "row_records_E": recs,
           "GA1": {"ids": len(ga1), "passed": sum(e_rows[k] == "passed" for k in ga1)},
           "GA2": {"ids": len(ga2), "passed": sum(e_rows[k] == "passed" for k in ga2),
                   "callback_row": o("callback_E")},
           "GA3": {"nested": {k: v for k, v in e_rows.items() if "checkpoint_inside_graph" in k},
                   "checkpoint_files": runs["checkpoint_E"]["counts"]},
           "ENG8H_F2_frozen_rows": {"E": f2, "B": f2b},
           "eng8h_host_guard_B_vs_E_differences": host_diff,
           "RF3": {"new_text_on_E": o("eng8h_host_guard_E").get(F3), "old_text_on_B": o("eng8h_host_guard_B").get(F3),
                   "old_text_on_E": o("rf3_old_text_on_E"), "new_text_on_B": o("rf3_new_text_on_B")}}
    v = {
        "GA1": res["GA1"]["ids"] == 19 and res["GA1"]["passed"] == 19,
        "GA2": res["GA2"]["ids"] == 6 and res["GA2"]["passed"] == 6
        and list(o("callback_E").values()) == ["passed"],
        "GA3": list(res["GA3"]["nested"].values()) == ["passed"]
        and set(runs["checkpoint_E"]["outcomes"].values()) <= {"passed", "skipped"}
        and runs["checkpoint_E"]["counts"].get("passed", 0) > 0,
        "F2_rows_unchanged": f2 == f2b and len(f2) == 2,
        "RF3_cross": res["RF3"]["new_text_on_E"] == "passed" and res["RF3"]["old_text_on_B"] == "passed"
        and list(res["RF3"]["old_text_on_E"].values()) == ["failed"]
        and list(res["RF3"]["new_text_on_B"].values()) == ["failed"],
        "attach_vjp_files_pass": set(o("attach_vjp_E").values()) <= {"passed", "skipped"},
        "host_guard_no_outcome_differences": not host_diff,
    }
    res["checks"] = v
    res["verdict"] = {"GA1": "PASS" if v["GA1"] and v["F2_rows_unchanged"] and v["RF3_cross"] else "FAIL",
                      "GA2": "PASS" if v["GA2"] else "FAIL",
                      "GA3_cpu": "PASS" if v["GA3"] and v["attach_vjp_files_pass"] else "FAIL"}
    json.dump(res, open(os.path.join(od, "GA1_GA3.json"), "w"), indent=1)
    print("GA1-GA3", res["verdict"], v)


WRITABLE = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h", "tensor_cuda/src/bindings.cpp",
            "tensor_cuda/tests/test_eng8h_host_guard.py", "tensor_cuda/tests/test_eng9a_*.py", "scripts/eng9a_*.py",
            "artifacts/eng9a/", "artifacts/eng9a/*", "tensor_cuda/build-eng9a/", "tensor_cuda/build-eng9a/*"]
PREEXISTING = ["tensor_cuda/build-eng9s0a/", "tensor_cuda/build-eng9s0b/"]


def ga8():
    p = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--ignored"], capture_output=True, text=True,
                       check=True)
    rows = []
    for line in p.stdout.splitlines():
        status, path = line[:2], line[3:]
        ok = any(fnmatch.fnmatch(path, w) or path == w for w in WRITABLE)
        pre = path in PREEXISTING
        rows.append({"status": status, "path": path, "in_writable_set": ok, "pre_existing_untracked": pre})
    outside = [r for r in rows if not r["in_writable_set"] and not r["pre_existing_untracked"]]
    res = {"command": "git status --porcelain --ignored", "rows": rows, "outside_writable_set": outside,
           "writable_set": WRITABLE, "pre_existing_at_dispatch": PREEXISTING,
           "verdict": "PASS" if not outside else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a/GA8_WRITE_AUDIT.json"), "w"), indent=1)
    print("GA8", res["verdict"], len(rows), "rows;", "outside:", [r["path"] for r in outside])


if __name__ == "__main__":
    {"ga0": ga0, "rows": rows, "ga8": ga8}[sys.argv[1]]()
