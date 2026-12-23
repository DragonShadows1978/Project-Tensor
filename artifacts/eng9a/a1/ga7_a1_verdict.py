"""ENG9-A A1-2: re-score GA7 from GA7_MUTANTS.json with A1-1's killing row for mA5 (read-only on the round-1 receipt)."""
import hashlib, json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = os.path.join(ROOT, "artifacts/eng9a/GA7_MUTANTS.json")
A1_ROW = "tensor_cuda/tests/test_eng9a_autograd_state.py::test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged"
r = json.load(open(SRC))
rows = {}
for mid, m in r["mutants"].items():
    if mid == "mA5":
        assert m["supplementary_row"] == A1_ROW
        row, outcome, marker = A1_ROW, m["supplementary_outcome"], m["supplementary_marker"]
        sup = m["supplementary_run"]
        rec_markers = sup["row_markers"].get("callback_no_grad_inside_vjp", {}).get("markers")
        child_exit = sup["row_markers"].get("callback_no_grad_inside_vjp", {}).get("exit")
        mod_ok = sup["module_sha256"] == m["module_sha256"]
        old = {"row": m["killing_row"], "outcome": m["killing_row_outcome"], "marker": m["marker_in_killing_row"],
               "status_under_A1": "GA2 must-pass-unchanged row (passes on E: GA1_GA3/GA1_GA3.json callback_E)"}
    else:
        row, outcome, marker = m["killing_row"], m["killing_row_outcome"], m["marker_in_killing_row"]
        key = next(iter(m["kill_run"]["row_markers"]), None)
        rec_markers = m["kill_run"]["row_markers"].get(key, {}).get("markers")
        child_exit = m["kill_run"]["row_markers"].get(key, {}).get("exit")
        mod_ok = m["module_matches_build"]
        old = None
    rows[mid] = {"what": m["what"], "module_sha256": m["module_sha256"], "module_matches_build": mod_ok,
                 "killing_row": row, "outcome": outcome, "marker_seen": marker, "row_record_markers": rec_markers,
                 "row_child_exit": child_exit, "killed": outcome == "failed" and marker and mod_ok,
                 "round1_registered_row": old}
out = {"amendment": "A1 (orders/ENG9A_A1_MA5_KILL_ROW.md, 25f15716f)", "source": "artifacts/eng9a/GA7_MUTANTS.json",
       "source_sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(), "reruns": "none (every receipt present)",
       "rows": rows, "killed": sum(v["killed"] for v in rows.values()), "of": len(rows),
       "evaluator_source": open(os.path.abspath(__file__)).read()}
out["verdict"] = "PASS" if out["killed"] == out["of"] == 6 else "FAIL"
json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a/GA7_A1_VERDICT.json"), "w"), indent=1)
print(out["verdict"], out["killed"], "of", out["of"], {k: (v["outcome"], v["marker_seen"], v["row_record_markers"]) for k, v in rows.items()})
