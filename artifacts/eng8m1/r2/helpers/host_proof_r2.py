"""ENG8-M1 r2 L79 host proof (GPU hidden, CUDA_VISIBLE_DEVICES=99) -> artifacts/eng8m1/r2/HOST_PROOF.json.

Adapted from scripts/eng8hf4_host_proof.py (rows gh5_standin, gh5_verdict, xent_standin, xent_verdict, hidden lanes) with arm P
and scripts/eng8m1r2_gpu_verdict.py; suite lines: module check, collection in the P2 suite tree, and the gpu-lane classifier
on constructed series. No GPU, no writes outside artifacts/eng8m1/r2/HOST_PROOF.json and /tmp/eng8m1r2_*."""
import copy
import json
import os
import subprocess
import sys
import tempfile

ROOT = sys.argv[1]
TMP = "/tmp/eng8m1r2_tmp/hp"
os.makedirs(TMP, exist_ok=True)
os.environ["ENG8H_SCRATCH"] = "/tmp/eng8m1r2_hp"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8m1r2_gpu_verdict as V  # noqa: E402
import eng8h_probe as probe  # noqa: E402
import eng8m1r2_classify as C  # noqa: E402

PKG = os.path.join(ROOT, "tensor_cuda/build-eng8h/P/pkg")
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
ns = V.step_lists()
import ast  # noqa: E402
src = ast.parse(open(os.path.join(ROOT, "scripts/eng8m1r2_gpu_step.py")).read())
keep = [n for n in src.body if isinstance(n, ast.Assign) and n.targets[0].id in ("XENT_CHILD",)]
ns2 = {}
exec(compile(ast.Module(body=keep, type_ignores=[]), "step", "exec"), ns2)
XENT_CHILD = ns2["XENT_CHILD"]


def probe_row(key, mode, lane):
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        out = os.path.join(d, "r.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), PKG, out, "--lane", lane,
                            "--modes", mode, "--only", key], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99"))
        return p.returncode, (json.load(open(out))["rows"][0] if p.returncode == 0 else None), p.stderr[-400:]


def xent_child(preload):
    cases = {"class": ns["XENT_CLASS"], "first": ns["XENT_FIRST"], "control": ns["XENT_CONTROL"]}
    p = subprocess.run([sys.executable, "-B", "-P", "-c", XENT_CHILD, PKG, json.dumps(cases)], capture_output=True, text=True,
                       timeout=300, cwd=TMP, env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=preload,
                                                       PYTHONDONTWRITEBYTECODE="1", TC_APA_SP="1"))
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HF4XENT ")]
    return {"child_exit": p.returncode, "record": json.loads(ls[-1][12:]) if ls else None, "stderr_tail": p.stderr[-800:]}


res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99"}, "module": PKG}
# suite lines: module check + collection in the P2 tree + the module check by the line's own preflight
pre = {}
for i in range(1, 7):
    n = f"gpu_P2_{i:02d}"
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8m1r2_gpu_line.py"), "preflight", n], capture_output=True, text=True, cwd=ROOT, timeout=300)
    pre[n] = {"exit": p.returncode, "stdout": p.stdout.strip()[:300], "stderr": p.stderr.strip()[-200:]}
res["suite_lines_preflight_module_check"] = pre
tree = "/tmp/eng8m1r2_tree_P2"
p = subprocess.run([sys.executable, "-B", "-P", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--rootdir=" + tree,
                    "--continue-on-collection-errors", "--ignore=" + os.path.join(tree, "tensor_cuda/tests/test_terrain_render.py"),
                    os.path.join(tree, "tensor_cuda/tests"), os.path.join(tree, "tests")], capture_output=True, text=True, timeout=600, cwd=tree,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONPATH=os.path.join(tree, "tensor_cuda"), TMPDIR=TMP, PYTHONDONTWRITEBYTECODE="1"))
coll = {l.strip() for l in p.stdout.splitlines() if "::" in l and not l.startswith(("ERROR", "FAILED"))}
ser = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/r2/suite/cpu99_P2/outcomes.json")))
ids = {C.norm(k) for k in ser["outcomes"]}
res["suite_lines_collection"] = {"tree": tree, "exit": p.returncode, "collected": len(coll), "series_cpu99_P2_ids": len(ids),
                                 "collected_not_in_series": sorted(coll - ids)[:10], "n_collected_not_in_series": len(coll - ids),
                                 "series_not_collected": len(ids - coll), "series_not_collected_sample": sorted(ids - coll)[:5]}
exp = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/r2/EXPECTED_P2.json")))
# gpu lane of the classifier on constructed series
cons = "/tmp/eng8m1r2_hp/gpu_construct"
os.makedirs(cons, exist_ok=True)
out = {k: v["expect"] for k, v in exp["expected"]["gpu"].items()}
for t, w in list(exp["expected"]["gpu"].items()):
    pass
mk = lambda o: {"complete": True, "parts": 1, "counts": {}, "collection_errors": {k: "x" for k in exp["collection_errors"]["gpu"]}, "outcomes": o}
json.dump(mk(out), open(os.path.join(cons, "outcomes.json"), "w"))
good = C.lane_result(exp, "gpu", cons)
flip = dict(out)
victim = next(k for k, v in out.items() if v == "passed" and "test_eng8h_host_guard" in k)
flip[victim] = "failed"
json.dump(mk(flip), open(os.path.join(cons, "outcomes.json"), "w"))
bad = C.lane_result(exp, "gpu", cons)
res["classify_gpu_lane_constructed"] = {"series": cons, "expected_exact_ids": len(out), "as_expected_verdict": good["verdict"],
                                        "one_flipped_id": victim, "one_flipped_verdict": bad["verdict"],
                                        "flipped_reported": [d["id"] for d in bad["differences"]]}
# gh5 rows
standin, hidden = [], []
for key, mode, want in ns["GH5_ROWS"]:
    rc, row, err = probe_row(key, mode, "standin")
    standin.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
    rc2, row2, _ = probe_row(key, mode, "gpu")
    hidden.append({"key": key, "mode": mode, "probe_exit": rc2, "stopped_at": None if row2 is None else {k: row2.get(k) for k in ("outcome", "message")}})
built = {"rows": standin}
res["gh5_row_table_len"] = len(ns["GH5_ROWS"])
res["gh5_standin"] = V.gh5(built)
res["gh5_gpu_lane_hidden"] = hidden
variants = {}
for name, fn in (("wrong_message", lambda r: r["row"].__setitem__("message", "CUDA error at x")),
                 ("recorded_launch", lambda r: r["row"]["cuda_calls_by_function"].__setitem__("cudaLaunchKernel", 1)),
                 ("moved_revision", lambda r: next(iter(r["row"]["operands_after"].values())).__setitem__("revision", 99))):
    b = copy.deepcopy(built)
    target = next(r for r in b["rows"] if r["row"] and r["row"].get("operands_after"))
    fn(target)
    variants[name] = V.gh5(b)["verdict"]
res["gh5_verdict"] = {"constructed_pass": V.gh5(built)["verdict"], "constructed_fail_variants": variants, "missing_line": V.gh5(None)["verdict"],
                      "self_test_ok": V.gh5(built)["verdict"] == "PASS" and all(v == "FAIL" for v in variants.values())}
eng3, eng5, fake = probe.build_shims()
xs = xent_child(f"{eng3}:{eng5}:{fake}")
res["xent_row_tables"] = {"class": len(ns["XENT_CLASS"]), "first": len(ns["XENT_FIRST"]), "control": len(ns["XENT_CONTROL"])}
res["xent_standin"] = xs
xh = xent_child(f"{eng3}:{eng5}")
res["xent_gpu_lane_hidden"] = {"child_exit": xh["child_exit"], "record_present": xh["record"] is not None, "stderr_tail": xh["stderr_tail"]}
good = {"child_exit": 0, "record": copy.deepcopy(xs["record"])}
for r in good["record"]["control"]:
    r["value"] = r["reference"]
xv = {}
for name, fn in (("wrong_class_message", lambda R: R["class"][0].__setitem__("message", "reduce: out must be a CUDA tensor (got host storage)")),
                 ("class_launch", lambda R: R["class"][3]["cuda_calls_by_function"].__setitem__("cudaLaunchKernel", 1)),
                 ("control_off_1pct", lambda R: R["control"][0].__setitem__("value", R["control"][0]["reference"] * 1.01)),
                 ("control_constant_input", lambda R: R["control"][1]["logits"].__setitem__("distinct", 1)),
                 ("first_row_missing", lambda R: R["first"].pop())):
    b = copy.deepcopy(good)
    fn(b["record"])
    xv[name] = V.xent(b)["verdict"]
res["xent_verdict"] = {"standin_record_as_is": V.xent(xs)["verdict"], "constructed_pass": V.xent(good)["verdict"], "constructed_fail_variants": xv,
                       "missing_line": V.xent(None)["verdict"],
                       "standin_class_and_first_rows_ok": all(r["ok"] for r in V.xent(good)["rows"] if r["group"] != "control"),
                       "self_test_ok": V.xent(good)["verdict"] == "PASS" and all(v == "FAIL" for v in xv.values())}
with open(os.path.join(ROOT, "artifacts/eng8m1/r2/HOST_PROOF.json"), "x") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: (v if k in ("gh5_verdict", "xent_verdict", "classify_gpu_lane_constructed", "suite_lines_collection") else (v.get("verdict") if isinstance(v, dict) else None)) for k, v in res.items() if k not in ("method",)}, indent=1)[:3500])
