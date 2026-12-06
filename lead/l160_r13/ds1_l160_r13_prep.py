"""Write lead/l160_r13: lead L160 summary, H2 comparison, lead G1 scorer rows, the run scripts (scratch path as $LEAD_SCRATCH), held list."""
import filecmp
import json
import os
import re

S = os.path.dirname(os.path.abspath(__file__))
WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
Q = os.path.join(WT, "lead/l160_r13")
R = "/tmp/ds1lead_r13"
O = R + "/out"
L = lambda p: json.load(open(p))
os.makedirs(Q, exist_ok=True)
assert not os.listdir(Q), Q
log = open(os.path.join(S, "ds1_l160_r13.log")).read()
cmp_ = L(O + "/H2_LEAD_VS_SEAT.json")
g1 = L(O + "/G1_SCORER.json")
seat_g1 = L(os.path.join(WT, "artifacts/apa_ds1port_impl/r13_staging/G1.json"))
h1p = R + "/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json"
h1 = L(h1p)
summary = dict(
    commit="952247376",
    seal="6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3",
    environment=dict(nvidia_device_nodes=int(re.search(r"nvidia device nodes: (\d+)", log).group(1)),
                     build_trees="read-only bind", apa2p_worktree="read-only bind (no symlink)",
                     h2_tool="r13_staging/host/h2.py (wraps r11_staging/host/check.py, r13 tri arm plan, 360 lines)"),
    check_seal_before=int(re.search(r"check-seal exit=(\d+)", log).group(1)),
    verify_only=int(re.search(r"verify-only exit=(\d+)", log).group(1)),
    check_seal_after_g1_and_h2=int(re.search(r"check-seal after G1 and H2 exit=(\d+)", log).group(1)),
    g1=dict(exit=int(re.search(r"G1 scorer exit=(\d+)", log).group(1)),
            estimator_cells_exact_r7_and_r12=sum(v["r7_exact"] and v["r12_exact"] for v in g1["estimator"].values()),
            estimator_equal_to_seat=g1["estimator"] == seat_g1["estimator"],
            scorer_cases_equal_to_seat=g1["scorer_cases"] == seat_g1["scorer_cases"],
            scorer_cases={k: (v.get("status") if isinstance(v, dict) else v) for k, v in g1["scorer_cases"].items()}),
    h2_rows_passed=f'{cmp_["lead_passed"]}/{cmp_["lead_rows"]}',
    h2_rows_differing_from_seat=len(cmp_["rows_differing_from_seat"]),
    h1=dict(steps=len(h1["steps"]), steps_passed=sum(s["passed"] for s in h1["steps"]),
            slices=len(h1["slices"]), slices_passed=sum(s["passed"] for s in h1["slices"]),
            compact_rows_equal_pinned="H1 compact rows: 10 equal to the pinned record: True" in log,
            byte_equal_to_r12_lead_H1_logged="H1 receipt byte-equal to r12 lead H1: True" in log,
            byte_equal_to_r12_lead_H1=filecmp.cmp(h1p, "/tmp/ds1lead_r12/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json", shallow=False),
            differs_from_committed_receipt_as_r11="the same 13 slices[].line source coordinates as r10 to r12"),
    outer_exit=int(re.search(r"outer exit=(\d+)", log).group(1)),
)
json.dump(summary, open(os.path.join(Q, "L160_R13_LEAD.json"), "x"), indent=1)
for src, dst in [(O + "/H2_LEAD_VS_SEAT.json", "H2_LEAD_VS_SEAT.json"), (O + "/G1_SCORER.json", "G1_SCORER_LEAD.json")]:
    open(os.path.join(Q, dst), "x").write(open(src).read())
for name in ("ds1_l160_r13.sh", "ds1_l160_r13_inner.sh", "ds1_apply_r13.sh", "ds1r13_held.tsv", "ds1_lead_lines_r13.py", "okt1_k3_gpu.py",
             "ds1_l160_r13_prep.py"):
    text = open(os.path.join(S, name)).read().replace(f"S={S}\n", "S=${LEAD_SCRATCH:?}\n")
    assert S not in text, name
    open(os.path.join(Q, name), "x").write(text)
print(json.dumps({k: summary[k] for k in ("g1", "h2_rows_passed", "h2_rows_differing_from_seat", "h1", "outer_exit")}))
print(sorted(os.listdir(Q)))
