"""ENG9A-F1 CPU gates GF0 cites, GF1 to GF3 and GF8, each on suite trees, never the live worktree."""
# Prior art: scripts/eng9a_gates.py (this repo), whose pytest and junit helpers this repeats. No other prior art known
# to me.
import fnmatch
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = "tensor_cuda/tests/"
STATE = T + "test_eng9a_autograd_state.py"
SNAP = T + "test_eng9a_f1_snapshot.py"
FLIP = STATE + "::test_gradient_needs_active_edge_and_requires_grad_at_backward"
MIRROR = FLIP + "[checkpoint_input_frozen_then_unfrozen]"
ALSO = SNAP + "::test_stand_in_flag_change_in_a_running_backward_waits_for_the_next_call[s_mirror_also_used]"
CALLBACK = T + "test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane"
REV1_AT = "ad0920d45"
CITES = [
    ("tensor_cuda/src/autograd.cpp", 102, "if (running_node && !(edge_active(running_node, this) && requires_grad)) return;"),
    ("tensor_cuda/src/autograd.cpp", 229, "std::vector<std::pair<Variable*, size_t>> stack;"),
    ("tensor_cuda/src/autograd.cpp", 237, "top.first->parent_active[top.second - 1] && p->requires_grad"),
    ("tensor_cuda/src/autograd.cpp", 243, "stack.pop_back();"),
    ("tensor_cuda/src/autograd.cpp", 282, "node->grad = NDArray();"),
    ("tensor_cuda/src/bindings.cpp", 209, "for (auto& t : inputs) {"),
    ("tensor_cuda/src/bindings.cpp", 210, "replay_inputs.push_back(Tensor::make(t.data(), t.requires_grad()));"),
    ("tensor_cuda/src/bindings.cpp", 227, "replay_out.backward(g);"),
    ("tensor_cuda/src/bindings.cpp", 235, "if (inputs[i].requires_grad() && replay_inputs[i].grad().defined()) {"),
    ("tensor_cuda/src/bindings.cpp", 236, "inputs[i].v->accumulate_grad(replay_inputs[i].grad());"),
    ("tensor_cuda/include/tc/autograd.h", 38, "void accumulate_grad(const NDArray& g);  // grad += unbroadcast(g, data.shape)"),
    ("tensor_cuda/tests/test_eng9a_autograd_state.py", 151, 'elif row == "checkpoint_input_frozen_after_forward":'),
]
ROUND1 = {"eng9a_rows": [STATE], "callback": [CALLBACK],
          "checkpoint": [T + "test_checkpoint.py", T + "test_bwd_r4_checkpoint_revision.py"],
          "attach_vjp": [T + "test_bwd_r1_hook.py", T + "test_bwd_r1_review.py"],
          "eng8h_host_guard": [T + "test_eng8h_host_guard.py"]}


def env(extra=None):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9af1_tmp/gates")
    os.makedirs("/tmp/eng9af1_tmp/gates", exist_ok=True)
    e.update(extra or {})
    return e


def tree(arm):
    script = "scripts/eng9a_f1_suite.py" if arm == "F" else "scripts/eng9a_suite.py"
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, script), "tree", arm], cwd=ROOT, check=True,
                   capture_output=True, env=env())
    return f"/tmp/eng9af1_tree_{arm}" if arm == "F" else f"/tmp/eng9a_tree_{arm}"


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
                        "--rootdir=" + test_tree, f"--basetemp=/tmp/eng9af1_pt/gates_{label}", "--junitxml=" + junit,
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


def cites():
    rows = []
    for path, line, token in CITES:
        text = subprocess.run(["git", "-C", ROOT, "show", f"{REV1_AT}:{path}"], capture_output=True, text=True,
                              check=True).stdout.splitlines()
        got = text[line - 1] if line <= len(text) else ""
        rows.append({"cite": f"{path}:{line}", "token": token, "found": token in got, "line_text": got.strip()})
    res = {"at": REV1_AT, "rows": rows, "verdict": "PASS" if all(r["found"] for r in rows) else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a_f1/GF0_CITES.json"), "w"), indent=1)
    print("GF0 cites", res["verdict"], sum(r["found"] for r in rows), "of", len(rows))


def rows():
    od = os.path.join(ROOT, "artifacts/eng9a_f1/GF1_GF3")
    os.makedirs(od, exist_ok=True)
    tb, te, tf = tree("B"), tree("E"), tree("F")
    runs, recs = {}, {}
    for arm, t in (("F", tf), ("E", te), ("B", tb)):
        rd = f"/tmp/eng9af1_tmp/gates/rows_{arm}"
        runs[f"snapshot_{arm}"] = pytest(f"snapshot_{arm}", t, tf, [SNAP], od, {"ENG9AF1_ROW_RECORD_DIR": rd})
        recs[f"snapshot_{arm}"] = records(rd)
    rd = "/tmp/eng9af1_tmp/gates/state_F"
    runs["eng9a_rows_F"] = pytest("eng9a_rows_F", tf, tf, [STATE], od, {"ENG9A_ROW_RECORD_DIR": rd})
    recs["eng9a_rows_F"] = records(rd)
    for arm, t in (("B", tb), ("E", te)):
        rd = f"/tmp/eng9af1_tmp/gates/mirror_{arm}"
        runs[f"mirror_on_{arm}"] = pytest(f"mirror_on_{arm}", t, tf, [MIRROR, ALSO], od,
                                          {"ENG9A_ROW_RECORD_DIR": rd, "ENG9AF1_ROW_RECORD_DIR": rd})
        recs[f"mirror_on_{arm}"] = records(rd)
    for k, ids in ROUND1.items():
        if k != "eng9a_rows":
            runs[f"{k}_F"] = pytest(f"{k}_F", tf, tf, ids, od)
    r1 = json.load(open(os.path.join(ROOT, "artifacts/eng9a/GA1_GA3/GA1_GA3.json")))["outcomes"]
    o = lambda k: runs[k]["outcomes"]
    gf3 = {}
    for k in ROUND1:
        e_out = r1[f"{k}_E"]
        f_out = o(f"{k}_F")
        gf3[k] = {"ids_E": len(e_out), "changed": {i: (v, f_out.get(i)) for i, v in e_out.items() if f_out.get(i) != v}}
    snap_f = o("snapshot_F")
    cpu_ids = {i: v for i, v in snap_f.items() if "test_gpu_" not in i}
    gpu_ids = {i: v for i, v in snap_f.items() if "test_gpu_" in i}
    rec_f = recs["snapshot_F"]
    mirror = {arm: {"plain": o(f"mirror_on_{arm}").get(MIRROR), "also_used": o(f"mirror_on_{arm}").get(ALSO),
                    "plain_record": (recs[f"mirror_on_{arm}"].get("checkpoint_input_frozen_then_unfrozen") or {}).get("record"),
                    "also_used_record": (recs[f"mirror_on_{arm}"].get("s_mirror_also_used") or {}).get("record")}
              for arm in ("B", "E")}
    mirror["F"] = {"plain": o("eng9a_rows_F").get(MIRROR), "also_used": snap_f.get(ALSO),
                   "plain_record": (recs["eng9a_rows_F"].get("checkpoint_input_frozen_then_unfrozen") or {}).get("record"),
                   "also_used_record": (rec_f.get("s_mirror_also_used") or {}).get("record")}
    a1_rows = ["h_ckpt_freeze_single_branch", "h_ckpt_thaw_single_branch", "h_vjp_freeze_single_branch",
               "h_vjp_thaw_single_branch", "s_ckpt_freeze_two_branch", "s_ckpt_thaw_two_branch"]
    res = {"runs": {k: {x: y for x, y in v.items() if x != "outcomes"} for k, v in runs.items()},
           "outcomes": {k: v["outcomes"] for k, v in runs.items()}, "row_records": recs,
           "GF1": {"cpu_ids_F": cpu_ids, "gpu_ids_F_skipped_on_cpu": gpu_ids,
                   "values_F": {r: (rec_f.get(r) or {}).get("record", {}) for r in sorted(rec_f)},
                   "A1_4_rows": {r: (rec_f.get(r) or {}).get("record") for r in a1_rows},
                   "E_reference": o("snapshot_E"), "B_reference": o("snapshot_B")},
           "GF2": mirror, "GF3": gf3}
    v = {
        "GF1": len(cpu_ids) == 12 and set(cpu_ids.values()) == {"passed"}
        and set(gpu_ids.values()) <= {"skipped"} and len(gpu_ids) == 6,
        "GF1_A1_4_rows_present": all(rec_f.get(r) for r in a1_rows),
        "GF2": mirror["F"]["plain"] == "passed" and mirror["F"]["also_used"] == "passed"
        and mirror["B"]["plain"] == "failed" and mirror["B"]["also_used"] == "failed"
        and ((mirror["B"]["plain_record"] or {}).get("grad") or {}).get("a") is True
        and ((mirror["F"]["plain_record"] or {}).get("grad") or {}).get("a") is False,
        "GF3": all(not g["changed"] for g in gf3.values()) and all(g["ids_E"] for g in gf3.values()),
        "GF3_round1_rows_all_passed_on_F": all(o("eng9a_rows_F").get(i) == "passed"
                                              for i, w in r1["eng9a_rows_E"].items() if w == "passed"),
    }
    res["checks"] = v
    res["verdict"] = {"GF1": "PASS" if v["GF1"] and v["GF1_A1_4_rows_present"] else "FAIL",
                      "GF2": "PASS" if v["GF2"] else "FAIL",
                      "GF3": "PASS" if v["GF3"] and v["GF3_round1_rows_all_passed_on_F"] else "FAIL"}
    json.dump(res, open(os.path.join(od, "GF1_GF3.json"), "w"), indent=1)
    print("GF1-GF3", res["verdict"], v)


WRITABLE = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h", "tensor_cuda/src/bindings.cpp",
            "tensor_cuda/tests/test_eng9a_autograd_state.py", "tensor_cuda/tests/test_eng9a_f1_*.py",
            "scripts/eng9a_f1_*.py", "artifacts/eng9a_f1/", "artifacts/eng9a_f1/*", "tensor_cuda/build-eng9a-f1/",
            "tensor_cuda/build-eng9a-f1/*"]
PREEXISTING = ["artifacts/eng9a/suite/cpu99_B/part_1/", "artifacts/eng9a/suite/cpu99_E/part_1/",
               "artifacts/eng9a/suite/cpuempty_B/part_1/", "artifacts/eng9a/suite/cpuempty_E/part_1/",
               "tensor_cuda/build-eng9a/", "tensor_cuda/build-eng9s0a/", "tensor_cuda/build-eng9s0b/",
               "artifacts/eng9_s0a/", "artifacts/eng9_s0b/", "artifacts/eng9a/", "logs/eng9a_gpu_"]


DISPATCH = 1797843600


def gf8():
    p = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--ignored"], capture_output=True, text=True,
                       check=True)
    rows = []
    for line in p.stdout.splitlines():
        status, path = line[:2], line[3:]
        ok = any(fnmatch.fnmatch(path, w) or path == w for w in WRITABLE)
        pre = any(path.startswith(x) for x in PREEXISTING)
        rows.append({"status": status, "path": path, "in_writable_set": ok, "pre_existing_untracked": pre})
    outside = [r for r in rows if not r["in_writable_set"] and not r["pre_existing_untracked"]]
    tracked_pre = [r for r in rows if r["pre_existing_untracked"] and r["status"] not in ("??", "!!")]
    touched = []
    for r in rows:
        if not r["pre_existing_untracked"]:
            continue
        full = os.path.join(ROOT, r["path"])
        walk = [(full, [], [""])] if os.path.isfile(full) else os.walk(full)
        for d, _, names in walk:
            for n in names:
                f = os.path.join(d, n) if n else d
                if os.path.isfile(f) and not os.path.islink(f) and os.path.getmtime(f) >= DISPATCH:
                    touched.append(os.path.relpath(f, ROOT))
    res = {"command": "git status --porcelain --ignored", "rows": rows, "outside_writable_set": outside,
           "pre_existing_rows_tracked_and_modified": tracked_pre, "dispatch_epoch": DISPATCH,
           "pre_existing_files_modified_after_dispatch": touched, "writable_set": WRITABLE,
           "pre_existing_at_dispatch": PREEXISTING,
           "verdict": "PASS" if not outside and not tracked_pre and not touched else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a_f1/GF8_WRITE_AUDIT.json"), "w"), indent=1)
    print("GF8", res["verdict"], len(rows), "rows;", "outside:", [r["path"] for r in outside])


if __name__ == "__main__":
    {"cites": cites, "rows": rows, "gf8": gf8}[sys.argv[1]]()
