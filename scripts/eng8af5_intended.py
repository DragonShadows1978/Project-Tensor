"""ENG8A-F5 registration of intended per-ID changes (L186), written from the observed after-run of Build J and before the
GM2 compare's verdict: artifacts/eng8a_f5/INTENDED_CHANGES.json, sections gm2_cpu (I vs J, lane 99) and gm3_gpu (F's T22
vs J, staged GPU lines; carries ENG8A-F4's gl3_gpu registrations and adds this round's IDs).

  python3 -B -P scripts/eng8af5_intended.py

Refuses to overwrite an existing registration.

Prior art: scripts/eng8af4_intended.py's registration format (ENG8A-F4, this repo). No other prior art known to me.
"""
import datetime
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng8a_f5/INTENDED_CHANGES.json")
SI = "tensor_cuda/tests/test_eng8a_stand_in.py::"
HOOKED = [SI + f"test_gm1_hooked_toggle[{h}]" for h in ("A0", "A1", "B0", "B1")]
DECIDE = [SI + f"test_gm1_one_decision[{m}-{r}]" for m in ("off", "on") for r in ("grad", "nograd")]
R_HOOKED = ("R-M1 (REV5-F01): GM1 hooked-toggle rows; on the test-only hooked build a grad-mode toggle at site A (before "
            "from_op) or B (after it) never leaves a registered backward without a mask, nor a mask without one; on a build "
            "without the hook grad mode is unchanged by the call and the row skips; new rows only (L38)")
R_DECIDE = ("R-M1 (REV5-F01), R-L1: GM1 rows, grad mode on/off x input requiring grad or not: one mask and a backward that "
            "runs exactly when the backward is registered (mode on and the input requires grad), else no mask (1 launch, "
            "1 allocation, as Build I); new rows only (L38)")


def main():
    if os.path.exists(OUT):
        raise SystemExit("REFUSED: INTENDED_CHANGES.json exists")
    f4 = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/INTENDED_CHANGES.json")))["gl3_gpu"]["changes"]
    carried = [dict(c, ruling="carried from ENG8A-F4 gl3_gpu: " + c["ruling"]) for c in f4]
    rec = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "rule": ("A per-ID difference is intended only when its exact ID is listed in the gate's section with kind "
                 "new_id (absent in the baseline) and the new build's outcome equals 'expected'. No existing_changed "
                 "entry is registered: R-M4 allows no result or message change on an input Build I handled correctly. "
                 "Any other difference is a STOP."),
        "gm2_cpu": {
            "baseline": "artifacts/eng8a_f4/suite/cpu99_I/outcomes.json (ENG8A-F4 GL2, Build I, lane 99)",
            "new": "artifacts/eng8a_f5/suite/cpu99_J/outcomes.json (Build J, lane 99)",
            "source": "the observed after-run of J (L186): 8 differences, all absent in I, read 16:45:48 UTC and "
                      "registered here before the compare's verdict",
            "changes": [
                {"kind": "new_id", "test_ids": HOOKED, "expected": "skipped",
                 "ruling": R_HOOKED + "; Build J carries no hook, so these skip in its suite"},
                {"kind": "new_id", "test_ids": DECIDE, "expected": "passed", "ruling": R_DECIDE}]},
        "gm3_gpu": {
            "baseline": "artifacts/eng8a_f1/suite/gpu_F/outcomes.json (Build F, T22)",
            "new": "artifacts/eng8a_f5/suite/gpu_J/outcomes.json (Build J, staged lines gpu_J_*)",
            "source": "registered before any GPU line runs: ENG8A-F4's gl3_gpu registrations (F3's 70 and F4's 23) plus "
                      "this round's 8",
            "changes": carried + [
                {"kind": "new_id", "test_ids": HOOKED + DECIDE, "expected": "skipped",
                 "ruling": "this round's GM1 stand-in rows (R-M1); skip with a GPU visible (pytestmark)"}]}}
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=1)
    print("registered", rec["written_utc"], "gm2_cpu", sum(len(c["test_ids"]) for c in rec["gm2_cpu"]["changes"]),
          "gm3_gpu", sum(len(c["test_ids"]) for c in rec["gm3_gpu"]["changes"]))


if __name__ == "__main__":
    main()
