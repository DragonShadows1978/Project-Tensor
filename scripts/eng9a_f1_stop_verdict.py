"""ENG9A-F1 GF0 verdict and R-F5 rail record from artifacts/eng9a_f1/RAIL_PROBE_B_E_F.json."""
# Prior art: none beyond reading recorded probe rows; no prior art known to me.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "artifacts/eng9a_f1")


def main():
    probe = json.load(open(os.path.join(A, "RAIL_PROBE_B_E_F.json")))
    rows = probe["rows"]

    def rec(row, arm):
        r = rows[row][arm]
        return r["record"] if r["exit"] == 0 else None

    def grad(row, arm, k):
        r = rec(row, arm)
        return None if r is None else r["grad"][k]

    def ok(row, arm):
        r = rec(row, arm)
        return r is not None and r["outcome"] == "ok"

    gf0 = {
        "E_leaf_thaw_partial": ok("f01_leaf_thaw_host", "E") and grad("f01_leaf_thaw_host", "E", "a") == [1.0, 2.0],
        "E_leaf_freeze_partial": ok("f01_leaf_freeze_host", "E")
        and grad("f01_leaf_freeze_host", "E", "a") == [10.0, 20.0],
        "E_nonleaf_thaw_retains_grad": ok("f01_nonleaf_thaw_standin", "E")
        and rec("f01_nonleaf_thaw_standin", "E")["defined"] == {"x": False, "p": True, "b": True},
        "B_mirror_leaks_grad": ok("f02_mirror_standin", "B")
        and rec("f02_mirror_standin", "B")["defined"] == {"a": True, "b": True},
    }
    rf5_on_F = {
        "leaf_thaw_no_branch_adds": ok("f01_leaf_thaw_host", "F") and grad("f01_leaf_thaw_host", "F", "a") is None,
        "leaf_freeze_every_branch_adds_standin_defined": ok("f01_leaf_freeze_standin", "F")
        and rec("f01_leaf_freeze_standin", "F")["defined"]["a"] is True,
        "nonleaf_thaw_no_grad": ok("f01_nonleaf_thaw_standin", "F")
        and rec("f01_nonleaf_thaw_standin", "F")["defined"] == {"x": False, "p": False, "b": True},
        "mirror_no_grad": ok("f02_mirror_standin", "F")
        and rec("f02_mirror_standin", "F")["defined"] == {"a": False, "b": True},
        "vjp_route_freeze_in_callback_full": ok("vjp_freeze_then_single_branch_host", "F")
        and grad("vjp_freeze_then_single_branch_host", "F", "a") == [10.0, 20.0],
        "vjp_route_thaw_in_callback_none": ok("vjp_thaw_then_single_branch_host", "F")
        and grad("vjp_thaw_then_single_branch_host", "F", "a") is None,
        "checkpoint_route_thaw_in_callback_none": ok("ckpt_thaw_then_single_branch_host", "F")
        and grad("ckpt_thaw_then_single_branch_host", "F", "a") is None,
        "checkpoint_route_freeze_in_callback_full": ok("ckpt_freeze_then_single_branch_host", "F")
        and grad("ckpt_freeze_then_single_branch_host", "F", "a") == [10.0, 20.0],
    }
    out = {
        "source": "artifacts/eng9a_f1/RAIL_PROBE_B_E_F.json",
        "modules": {k: v["module_sha256"] for k, v in probe["arms"].items()},
        "GF0": {"checks": gf0, "verdict": "PASS" if all(gf0.values()) else "FAIL"},
        "RF5_on_F": rf5_on_F,
        "rail": {
            "hit": not rf5_on_F["checkpoint_route_freeze_in_callback_full"],
            "rule": "order ENG9A_F1_REV1_FIXES.md: Stop and report if R-F5 needs a Python product change or a "
                    "change to any closure",
            "row": "ckpt_freeze_then_single_branch_host",
            "want_under_RF5": [10.0, 20.0],
            "got": {arm: grad("ckpt_freeze_then_single_branch_host", arm, "a") for arm in ("B", "E", "F")},
            "control_row_same_graph_without_checkpoint": {
                arm: grad("vjp_freeze_then_single_branch_host", arm, "a") for arm in ("B", "E", "F")},
            "closure_live_reads": ["tensor_cuda/src/bindings.cpp:210 Tensor::make(t.data(), t.requires_grad())",
                                   "tensor_cuda/src/bindings.cpp:235 inputs[i].requires_grad() && ..."],
        },
    }
    with open(os.path.join(A, "GF0_AND_RAIL_VERDICT.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
