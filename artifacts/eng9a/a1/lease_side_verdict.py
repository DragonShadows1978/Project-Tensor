"""ENG9-A A1-3: read LEASE_SIDE.json (every staged line run from its sealed argv under bwrap with no NVIDIA device
nodes) and check each line's plumbing: exit 0 (never 124), RESULT.json produced, the step passed its lease check and
its L103 module checks, and nothing landed in the worktree (the sealed folders are empty mount points)."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
L = json.load(open(os.path.join(ROOT, "artifacts/eng9a/LEASE_SIDE.json")))["rows"]
staged = json.load(open(os.path.join(ROOT, "artifacts/eng9a/GPU_LINES.json")))["lines"]
sha = {a: json.load(open(os.path.join(ROOT, f"artifacts/eng9a/build/BUILD_{a}.json")))["module_sha256"] for a in "BE"}
rows, notes = {}, []
for name, l in staged.items():
    v = L.get(name)
    if v is None:
        rows[name] = {"ok": False, "why": "not run"}
        continue
    sealed_ok = v["sealed_argv"] == l["command"].split(" -- ", 1)[1]
    r = {"exit": v["exit"], "sealed_argv_matches_staged": sealed_ok, "result_json_present": v["result_json_present"],
         "kind": (v["result_summary"] or {}).get("kind")}
    ok = v["exit"] == 0 and v["result_json_present"] and sealed_ok
    if name.startswith("gpu_"):
        r["runner_exit"] = v["result_summary"]["runner_exit"]
        r["suite_tail"] = [x for x in v["stdout_tail"].splitlines() if x.startswith("ENG8H suite")]
        ok = ok and r["runner_exit"] == 0 and bool(r["suite_tail"])
    elif name == "ga3_E":
        r["arms"] = v["ga3_arms"]
        ok = ok and v["ga3_arms"]["E"]["module_sha256"] == sha["E"] and v["ga3_arms"]["B"]["module_sha256"] == sha["B"] \
            and sum(v["ga3_arms"]["E"]["outcome_counts"].values()) > 0
        if not v["ga3_arms"]["B"]["outcome_counts"]:
            notes.append("ga3_E: the B reference arm exits 4 with no outcomes: the step passes "
                         "tensor_cuda/tests/test_eng9a_autograd_state.py, which tree B does not contain "
                         "(scripts/eng9a_gpu_step.py GA3_FILES). GA3's verdict reads arm E only "
                         "(scripts/eng9a_gpu_verdict.py ga3), so it is unaffected; the B reference will be empty.")
    else:
        ch = v["ga6_children"]
        r["children"] = {k: {"exit": c["exit"], "module_sha256_matches": c["module_sha256"] == sha[k[0]]} for k, c in ch.items()}
        ok = ok and set(ch) == {"B", "E", "B2"} and all(x["module_sha256_matches"] for x in r["children"].values())
        r["children_fail_without_device"] = all(c["exit"] == 1 for c in ch.values())
    r["ok"] = bool(ok)
    rows[name] = r
writes = []
for d in ("artifacts/eng9a/gpu", "artifacts/eng9a/suite/gpu_B", "artifacts/eng9a/suite/gpu_E"):
    for base, dirs, files in os.walk(os.path.join(ROOT, d)):
        writes += [os.path.relpath(os.path.join(base, f), ROOT) for f in files]
out = {"source": "artifacts/eng9a/LEASE_SIDE.json", "rows": rows, "files_in_sealed_folders": writes,
       "sealed_folders_note": "artifacts/eng9a/gpu, artifacts/eng9a/suite/gpu_B and gpu_E exist as empty mount points",
       "notes": notes, "verdict": "PASS" if all(r["ok"] for r in rows.values()) and not writes else "FAIL",
       "evaluator_source": open(os.path.abspath(__file__)).read()}
json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a/LEASE_SIDE_VERDICT.json"), "w"), indent=1)
print(out["verdict"], {k: v["ok"] for k, v in rows.items()}, writes, notes)
