"""Write lead/l160_r12: lead L160 summary, H2 comparison, lead G1 scorer rows, the run scripts (scratch path as $LEAD_SCRATCH), held list."""
import filecmp
import json
import os
import re

S = os.path.dirname(os.path.abspath(__file__))
WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
Q = os.path.join(WT, "lead/l160_r12")
R = "/tmp/ds1lead_r12"
O = R + "/out"
L = lambda p: json.load(open(p))
os.makedirs(Q, exist_ok=False)
log = open(os.path.join(S, "ds1_l160_r12.log")).read()
cmp_ = L(O + "/H2_LEAD_VS_SEAT.json")
g1 = L(O + "/G1_SCORER.json")
seat_g1 = L(os.path.join(WT, "artifacts/apa_ds1port_impl/r12_staging/G1.json"))
h1p = R + "/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json"
h1 = L(h1p)
summary = dict(
    commit="040a15b0d",
    seal="9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a",
    environment=dict(nvidia_device_nodes=int(re.search(r"nvidia device nodes: (\d+)", log).group(1)),
                     build_trees="read-only bind", apa2p_worktree="read-only bind (no symlink)",
                     h2_tool="r12_staging/host/h2.py (wraps r11_staging/host/check.py, r12 arm plan, 240 lines)"),
    check_seal_before=int(re.search(r"check-seal exit=(\d+)", log).group(1)),
    verify_only=int(re.search(r"verify-only exit=(\d+)", log).group(1)),
    check_seal_after_g1_and_h2=int(re.search(r"check-seal after G1 and H2 exit=(\d+)", log).group(1)),
    g1=dict(exit=int(re.search(r"G1 scorer exit=(\d+)", log).group(1)),
            estimator_cells_exact=sum(v["exact"] for v in g1["estimator"].values()),
            estimator_equal_to_seat=g1["estimator"] == seat_g1["estimator"],
            scorer_equal_to_seat=g1["scorer"] == seat_g1["scorer"],
            scorer_cases={k: v.get("status") for k, v in g1["scorer"].items()}),
    h2_rows_passed=f'{cmp_["lead_passed"]}/{cmp_["lead_rows"]}',
    h2_rows_differing_from_seat=len(cmp_["rows_differing_from_seat"]),
    h1=dict(steps=len(h1["steps"]), steps_passed=sum(s["passed"] for s in h1["steps"]),
            slices=len(h1["slices"]), slices_passed=sum(s["passed"] for s in h1["slices"]),
            compact_rows_equal_pinned="H1 compact rows: 10 equal to the pinned record: True" in log,
            equal_to_seat_r12_H1="H1 receipt equal to the seat's r12 H1: True" in log,
            byte_equal_to_r11_lead_H1=filecmp.cmp(h1p, "/tmp/ds1lead_r11/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json", shallow=False),
            differs_from_committed_receipt_as_r11="the same 13 slices[].line source coordinates as r10 and r11"),
    outer_exit=int(re.search(r"outer exit=(\d+)", log).group(1)),
)
json.dump(summary, open(os.path.join(Q, "L160_R12_LEAD.json"), "x"), indent=1)
for src, dst in [(O + "/H2_LEAD_VS_SEAT.json", "H2_LEAD_VS_SEAT.json"), (O + "/G1_SCORER.json", "G1_SCORER_LEAD.json")]:
    open(os.path.join(Q, dst), "x").write(open(src).read())
for name in ("ds1_l160_r12.sh", "ds1_l160_r12_inner.sh", "ds1_apply_r12.sh", "ds1r12_held.tsv", "ds1_lead_lines_r12.py",
             "ds1_l160_r12_prep.py"):
    text = open(os.path.join(S, name)).read().replace(f"S={S}\n", "S=${LEAD_SCRATCH:?}\n")
    assert S not in text, name
    open(os.path.join(Q, name), "x").write(text)
print(json.dumps({k: summary[k] for k in ("g1", "h2_rows_passed", "h2_rows_differing_from_seat", "h1", "outer_exit")}))
print(sorted(os.listdir(Q)))
