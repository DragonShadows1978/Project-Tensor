"""Write lead/l160_r14: lead L160 summary (attempt 2), H2 comparison, lead G1/G2, attempt 1's stop, the run scripts (scratch path as $LEAD_SCRATCH), held list."""
import json
import os
import re

S = os.path.dirname(os.path.abspath(__file__))
WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
Q = os.path.join(WT, "lead/l160_r14")
R = "/tmp/ds1lead_r14b"
O = R + "/out"
L = lambda p: json.load(open(p))
os.makedirs(Q, exist_ok=True)
assert not os.listdir(Q), Q
log = open(os.path.join(S, "ds1_l160_r14b.log")).read()
log1 = open(os.path.join(S, "ds1_l160_r14.log")).read()
cmp_ = L(O + "/H2_LEAD_VS_SEAT.json")
g12 = L(O + "/G1_G2_LEAD.json")
h1 = L(R + "/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json")
num = lambda pat, text=log: int(re.search(pat, text).group(1))
summary = dict(
    commit="d46d4231c",
    seal="abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6",
    attempt1=dict(scratch="/tmp/ds1lead_r14", check_seal=num(r"check-seal exit=(\d+)", log1),
                  verify_only=num(r"verify-only exit=(\d+)", log1), h2_exit=num(r"H2 exit=(\d+)", log1),
                  h2_rows_written=sum(1 for _ in open("/tmp/ds1lead_r14/h2/rows.jsonl")),
                  h2_stop="check.py:75 assert shutil.disk_usage('/tmp').free >= 20_000_000_000 during an outside root-disk spike (11:10-11:22)",
                  h1_exit=num(r"H1 exit=(\d+)", log1)),
    environment=dict(nvidia_device_nodes=num(r"nvidia device nodes: (\d+)"), build_trees="read-only bind",
                     apa2p_worktree="read-only bind (no symlink)",
                     h2_tool="r11_staging/host/check.py with r13_staging/host/h2.planned over the 360 -r14 labels (APPLY_R14.md)"),
    check_seal_before=num(r"check-seal exit=(\d+)"),
    verify_only=num(r"verify-only exit=(\d+)"),
    g1_g2=dict(changed=g12["changed"], other_lines_equal=g12["other_lines_equal"], unexpected=len(g12["unexpected"]),
               only_allowed=g12["only_allowed"], equal_to_seat_G1=g12["equal_to_seat_G1"], g2_pass=g12["g2_pass"]),
    h2_rows_passed=f'{cmp_["lead_passed"]}/{cmp_["lead_rows"]}',
    h2_rows_differing_from_seat=len(cmp_["rows_differing_from_seat"]),
    check_seal_after_g1_and_h2=num(r"check-seal after G1 and H2 exit=(\d+)"),
    h1=dict(steps=len(h1["steps"]), steps_passed=sum(s["passed"] for s in h1["steps"]),
            slices=len(h1["slices"]), slices_passed=sum(s["passed"] for s in h1["slices"]),
            compact_rows_equal_pinned="H1 compact rows: 10 equal to the pinned record: True" in log,
            byte_equal_to_r13_lead_H1="H1 receipt byte-equal to r13 lead H1: True" in log),
    outer_exit=num(r"outer exit=(\d+)"),
)
json.dump(summary, open(os.path.join(Q, "L160_R14_LEAD.json"), "x"), indent=1)
for src, dst in [(O + "/H2_LEAD_VS_SEAT.json", "H2_LEAD_VS_SEAT.json"), (O + "/G1_G2_LEAD.json", "G1_G2_LEAD.json")]:
    open(os.path.join(Q, dst), "x").write(open(src).read())
for name in ("ds1_l160_r14.sh", "ds1_l160_r14_inner.sh", "ds1_l160_r14b.sh", "ds1_l160_r14b_inner.sh", "ds1_apply_r14.sh",
             "ds1r14_held.tsv", "ds1_lead_lines_r14.py", "r14_chain.sh", "r14_watch.py", "ds1_l160_r14_prep.py"):
    text = open(os.path.join(S, name)).read().replace(f"S={S}\n", "S=${LEAD_SCRATCH:?}\n").replace(S, "<lead-scratch>")
    assert S not in text, name
    open(os.path.join(Q, name), "x").write(text)
print(json.dumps({k: summary[k] for k in ("attempt1", "g1_g2", "h2_rows_passed", "h2_rows_differing_from_seat", "h1", "outer_exit")}))
print(sorted(os.listdir(Q)))
