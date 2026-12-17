"""ENG8A-F4 registration of intended per-ID changes (L186), written from the observed after-run of Build I and before
the GL2 compare's verdict: artifacts/eng8a_f4/INTENDED_CHANGES.json, sections gl2_cpu (H vs I, lane 99) and gl3_gpu
(F's T22 vs I, staged GPU lines; carries ENG8A-F3's gk3_gpu registrations and adds this round's IDs).

  python3 -B -P scripts/eng8af4_intended.py

Refuses to overwrite an existing registration.

Prior art: scripts/eng8af3_compare.py's registration format (ENG8A-F3, this repo). No other prior art known to me.
"""
import datetime
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng8a_f4/INTENDED_CHANGES.json")
SI = "tensor_cuda/tests/test_eng8a_stand_in.py::"
GP = "tensor_cuda/tests/test_eng8a_gpu.py::"
RANK = [SI + f"test_gl1_nan_to_num_rank_served[{c}]" for c in ("cpu:9:0", "cuda:10:1", "cuda:8:1", "cuda:9:0", "cuda:9:1")]
META = [SI + f"test_gl1_type_name_refusal[{a}-{c}]" for a in ("chunk_rows", "first_query", "window")
        for c in ("gate", "index", "strsub")]
INPLACE = [GP + f"test_gl3_nan_to_num_grad_after_inplace_write[{w}-{d}]" for w in ("to_finite", "to_inf")
           for d in ("bfloat16", "float16", "float32")]
HIGH = [GP + f"test_gl3_nan_to_num_grad_high_rank[{c}]" for c in ("rank10", "rank9", "rank9_one")]
R_RANK = ("R-L1 (REV4-F02): GL1 rows, nan_to_num's backward is served at rank 9 and 10 (empty, CPU and stand-in CUDA "
          "device; one element) with the gradient's shape and dtype as Build G's, rank 8 control; new rows only (L38)")
R_META = ("R-L2 (REV4-F03): GL1 rows, the named refusal reads the type name from the type's own __name__ slot: a raising "
          "metaclass property at the conversion refusal (index) and at the type gate (gate), and a str-subclass name "
          "(strsub); named TypeError, 0 CUDA calls; new rows only (L38)")
R_INPLACE = ("R-L1 (REV4-F01): GL3 GPU rows, the gradient after an in-place write of +inf over the input, and of 3.0 over "
             "it, equals the incoming gradient where the input was finite at forward time and 0 elsewhere; float32, "
             "float16, bfloat16; new rows only (L38)")
R_HIGH = ("R-L1 (REV4-F02): GL3 GPU rows, rank 9 and 10 values (incoming gradient at finite positions, 0 at NaN/+inf) "
          "and the rank-9 one-element finite row whose gradient is 1, as Build G's; new rows only (L38)")


def main():
    if os.path.exists(OUT):
        raise SystemExit("REFUSED: INTENDED_CHANGES.json exists")
    f3 = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f3/INTENDED_CHANGES.json")))["gk3_gpu"]["changes"]
    carried = [dict(c, ruling="carried from ENG8A-F3 gk3_gpu: " + c["ruling"]) for c in f3]
    rec = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rule": ("A per-ID difference is intended only when its exact ID is listed in the gate's section with kind "
                 "new_id (absent in the baseline) and the new build's outcome equals 'expected'. No existing_changed "
                 "entry is registered: R-L1 keeps H's gradient values for an input not written after the forward and "
                 "restores G's service at rank 9 and above; R-L2 keeps every message for a type whose metaclass does "
                 "not override __name__. Any other difference is a STOP."),
        "gl2_cpu": {
            "baseline": "artifacts/eng8a_f3/suite/cpu99_H/outcomes.json (ENG8A-F3 GK2, Build H, lane 99)",
            "new": "artifacts/eng8a_f4/suite/cpu99_I/outcomes.json (Build I, lane 99)",
            "source": "the observed after-run of I (L186): 23 differences, all absent in H, read 10:08 EST and "
                      "registered here before the compare's verdict",
            "changes": [
                {"kind": "new_id", "test_ids": RANK, "expected": "passed", "ruling": R_RANK},
                {"kind": "new_id", "test_ids": META, "expected": "passed", "ruling": R_META},
                {"kind": "new_id", "test_ids": INPLACE, "expected": "skipped",
                 "ruling": R_INPLACE + "; skipped with the GPU hidden (pytestmark)"},
                {"kind": "new_id", "test_ids": HIGH, "expected": "skipped",
                 "ruling": R_HIGH + "; skipped with the GPU hidden (pytestmark)"}]},
        "gl3_gpu": {
            "baseline": "artifacts/eng8a_f1/suite/gpu_F/outcomes.json (Build F, T22)",
            "new": "artifacts/eng8a_f4/suite/gpu_I/outcomes.json (Build I, staged lines gpu_I_*)",
            "source": "registered before any GPU line runs: ENG8A-F3's gk3_gpu registrations (F2's 59 IDs and F3's 11) "
                      "plus this round's 23",
            "changes": carried + [
                {"kind": "new_id", "test_ids": RANK + META, "expected": "skipped",
                 "ruling": "this round's GL1 stand-in rows (R-L1, R-L2); skip with a GPU visible"},
                {"kind": "new_id", "test_ids": INPLACE, "expected": "passed", "ruling": R_INPLACE},
                {"kind": "new_id", "test_ids": HIGH, "expected": "passed", "ruling": R_HIGH}]}}
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=1)
    print("registered", rec["written_utc"], "gl2_cpu", sum(len(c["test_ids"]) for c in rec["gl2_cpu"]["changes"]),
          "gl3_gpu", sum(len(c["test_ids"]) for c in rec["gl3_gpu"]["changes"]))


if __name__ == "__main__":
    main()
