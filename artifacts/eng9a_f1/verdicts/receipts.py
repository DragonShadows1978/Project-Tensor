"""ENG9A-F1 receipt evaluators: HOST_PROOF_VERDICT, COPIED_SCRIPTS, L103 tree map, LEAD_RUN_ADDED (run from the worktree root)."""
# Prior art: none beyond reading this round's receipts and sha256 listings; no prior art known to me.
import hashlib
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
A = os.path.join(ROOT, "artifacts/eng9a_f1")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def host_proof():
    r = json.load(open(os.path.join(A, "HOST_PROOF.json")))
    rows = {}
    for x in r["rows"]:
        err = [l for l in x["stderr_tail"].splitlines() if l[:1] != " " and ("Error" in l or "Exception" in l)]
        raised = next((l for l in err if not l.startswith("tc_signal: synchronize() at exit")), None)
        rec = x["record"] or {}
        rows[f"{x['kind']}_{x['arm']}"] = {"exit": x["exit"], "wall_s": x["wall_s"],
                                           "first_unmet_need": None if x["exit"] == 0 else raised,
                                           "frozen": rec.get("frozen"), "params": rec.get("params"),
                                           "module_sha256": (rec.get("module") or {}).get("sha256")}
    g_f, g_b = rows["grapa_F"], rows["grapa_B"]
    ok = (g_f["exit"] == 0 and g_f["params"]["count"] == 338 and g_f["params"]["missing_count"] == 0
          and g_f["frozen"]["grad_defined"] == 0 and g_b["frozen"]["grad_defined"] == 2
          and r["compare_arrays"]["verdict"] == "PASS"
          and all("cudaPointerGetAttributes" in (rows[k]["first_unmet_need"] or "") for k in ("voice_F", "voice_B")))
    out = {"source": "artifacts/eng9a_f1/HOST_PROOF.json", "rows": rows, "compare_arrays": r["compare_arrays"],
           "note": "the script's own first_unmet_need field takes tc_signal's at-exit message; this re-reads the "
                   "traceback's exception line (round 1 Deviation 5, same evaluator rule)",
           "verdict": "PASS" if ok else "FAIL"}
    json.dump(out, open(os.path.join(A, "HOST_PROOF_VERDICT.json"), "w"), indent=1)
    print("HOST_PROOF", out["verdict"])


COPIES = [
    ("scripts/eng9a_build.py", "scripts/eng9a_f1_build.py", "docstring; TMPDIR, receipts dir, STOPPED path, default build dir"),
    ("scripts/eng9a_export.py", "scripts/eng9a_f1_export.py", "docstring; OVERLAY (+bindings.cpp, -test_eng8h_host_guard.py), test glob, dest, commit HEAD, overlay always, receipts dir"),
    ("scripts/eng9a_suite.py", "scripts/eng9a_f1_suite.py", "docstring; OVERLAY (+test_eng9a_f1_*), tree dir, overlay arm F, TREE/BUILD receipt paths, module dir, STOPPED path, series dir, TMPDIR, basetemp"),
    ("scripts/eng9a_compare.py", "scripts/eng9a_f1_compare.py", "docstring; registration path"),
    ("scripts/eng9a_mutants.py", "scripts/eng9a_f1_mutants.py", "docstring; constants and mutants mF1-mF4 (two files); cmd_build over two files; pkg/tree/scratch paths; marker prefix; stderr_tail marker read; cmd_kill rows and receipt path"),
    ("scripts/eng9a_gpu_line.py", "scripts/eng9a_f1_gpu_line.py", "docstring; arms B and F, lines ga3_F, ga6_voice_F, ga6_grapa_F, gpu_F_01..05; preflight per arm; receipt, scratch and log paths; retry rule"),
    ("scripts/eng9a_gpu_step.py", "scripts/eng9a_f1_gpu_step.py", "docstring; lease check guarded by __main__ (import test); GA3 files (+test_eng9a_f1_snapshot.py), receipts and trees per arm, files filtered to those in the tree; R-F8 l19_class/l19_pass in compare_arrays; arms B, F, B2; paths"),
    ("scripts/eng9a_gpu_verdict.py", "scripts/eng9a_f1_gpu_verdict.py", "docstring; required prefixes (+f1 GPU and host rows); arm F; L19 per-array record; compare paths; fixtures (+f1 rows absent, +L19 failure)"),
    ("scripts/eng9a_host_proof.py", "scripts/eng9a_f1_host_proof.py", "docstring; stand-in build, trees per arm, scratch paths, first_unmet_need rule, R-F8 fixture cases, step module name, receipt path"),
    ("scripts/eng9a_lease_side.py", "scripts/eng9a_f1_lease_side.py", "docstring; bin path, GPU_LINES/LEASE_SIDE paths, sealed folders, method field, child arm"),
    ("scripts/eng9a_name_check.py", "scripts/eng9a_f1_name_check.py", "docstring; tree F, names list, receipt path"),
    ("artifacts/eng9a/a1/clean_export.py", "scripts/eng9a_f1_clean_export.py", "docstring; ROOT depth; DST, FILES, PKGROOT; Build F receipt and module; scratch paths; skip cites; receipt path; body wrapped in main() (the round 1 import test imports every scripts/eng9a_*.py)"),
]


def copied():
    rows = []
    os.makedirs(os.path.join(A, "copied"), exist_ok=True)
    for src, dst, what in COPIES:
        d = subprocess.run(["diff", "-u", os.path.join(ROOT, src), os.path.join(ROOT, dst)], capture_output=True,
                           text=True).stdout
        name = os.path.basename(dst) + ".diff"
        open(os.path.join(A, "copied", name), "w").write(d)
        changed = [l for l in d.splitlines()[2:] if l[:1] in "+-"]
        rows.append({"source": src, "copy": dst, "source_sha256": sha(os.path.join(ROOT, src)),
                     "copy_sha256": sha(os.path.join(ROOT, dst)), "changes": what,
                     "changed_lines": {"removed": sum(l[0] == "-" for l in changed),
                                       "added": sum(l[0] == "+" for l in changed)},
                     "diff": f"artifacts/eng9a_f1/copied/{name}"})
    json.dump({"rule": "L08: copied byte for byte (cp), then edited; each copy's full diff against its source is in "
                       "the listed file", "rows": rows}, open(os.path.join(A, "COPIED_SCRIPTS.json"), "w"), indent=1)
    print("COPIED", len(rows))


def tree_map():
    export = "/tmp/eng9af1_src_F/tensor_cuda"
    rows, diff = {}, []
    for root in ("src", "include", "tensor_cuda"):
        for base in (export, os.path.join(ROOT, "tensor_cuda")):
            for d, dirs, names in os.walk(os.path.join(base, root)):
                dirs[:] = sorted(x for x in dirs if x != "__pycache__")
                for n in sorted(names):
                    if n.endswith((".so", ".pyc")):
                        continue
                    rel = "tensor_cuda/" + os.path.relpath(os.path.join(d, n), base)
                    rows.setdefault(rel, {})["F_export" if base == export else "branch_tip_worktree"] = \
                        sha(os.path.join(d, n))
    for k, v in rows.items():
        if v.get("F_export") != v.get("branch_tip_worktree"):
            diff.append(k)
    build = json.load(open(os.path.join(A, "build/BUILD_F.json")))
    out = {"F_module_sha256": build["module_sha256"], "files": len(rows), "differences": diff,
           "build_receipt_sources_equal_export": all(rows.get(k, {}).get("F_export") == v
                                                     for k, v in build["sources"].items()),
           "map": rows, "verdict": "PASS" if not diff else "FAIL"}
    json.dump(out, open(os.path.join(A, "L103_TREE_MAP.json"), "w"), indent=1)
    print("L103", out["verdict"], len(rows), diff[:5], out["build_receipt_sources_equal_export"])


def lead_run_added():
    out = {"rule": "L175: a finding that only moves a case, companion or suite to the lead, with a static witness",
           "rows": [
               {"id": "voice_host_proof_unmet", "moves": "the Voice consumer step's evidence moves to the lead's "
                "ga6_voice_F line", "witness": "HOST_PROOF_VERDICT.json voice_F/voice_B first_unmet_need: "
                "RuntimeError: __dlpack__: cudaPointerGetAttributes failed ... (cudaErrorNoDevice); the stand-in "
                "tests/support/eng8h_fakert.c does not provide cudaPointerGetAttributes (same as round 1)"},
               {"id": "two_branch_values_gpu_only", "moves": "two-branch full-gradient values (A1-4) move to the "
                "lead's ga3_F line", "witness": "a second accumulation on host storage refuses ('accumulate_grad: "
                "grad must be a CUDA tensor (got host storage)', RAIL_PROBE_B_E_F.json f01_leaf_freeze_host on B "
                "and F); the stand-in records the add kernel without running it, so CPU rows show definedness only"},
               {"id": "ga6_grapa_F_runtime_vs_min", "moves": "the lead starts ga6_grapa_F only with a window budget "
                ">= 240 s", "witness": "round 1's ga6_grapa RESULT.json start..end = 195.1 s > the registered --min "
                "180 (L79 run-time basis); the dry run reported budget 540"},
           ]}
    json.dump(out, open(os.path.join(A, "LEAD_RUN_ADDED.json"), "w"), indent=1)
    print("LEAD_RUN_ADDED", len(out["rows"]))


if __name__ == "__main__":
    host_proof()
    copied()
    tree_map()
    lead_run_added()
