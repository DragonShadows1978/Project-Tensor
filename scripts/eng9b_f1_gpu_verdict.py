"""ENG9B-F1 GPU verdict (the lead runs it after the staged lines): GBF8.

  python3 -B -P scripts/eng9b_f1_gpu_verdict.py                  -> artifacts/eng9b_f1/GPU_VERDICT.json
  python3 -B -P scripts/eng9b_f1_gpu_verdict.py --root <dir>     the same rules on receipts under <dir> (fixtures)

Per test ID, series gpu_tcs_F against round 1's gpu_tcs_E (scripts/eng9b_f1_compare.py, lane gpu, group tcs); the six
exit-message tests present and passed on both; every run line's RESULT.json, runner exit, child exit and module sha256.

Prior art: scripts/eng9b_gpu_verdict.py (round 1, copied and edited). No other prior art known to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9b_f1_compare  # noqa: E402

EXIT_TESTS = {
    "test_fix2_findings.py:155": "tc_signal/tests/test_fix2_findings.py::test_n1_atexit_hook_logs_instead_of_raising",
    "test_fix7_findings.py:292": "tc_signal/tests/test_fix7_findings.py::"
                                 "test_fix7_v701_exit_hook_closes_and_waits_without_a_visible_gpu",
    "test_fix7_findings.py:303": "tc_signal/tests/test_fix7_findings.py::"
                                 "test_fix7_v701_exit_hook_closes_when_synchronize_raises_anything",
    "test_fix7_findings.py:356": "tc_signal/tests/test_fix7_findings.py::"
                                 "test_fix7_sweep_i_exit_close_step_raising_after_the_close_is_logged_and_skips_nothing",
    "test_fix7_findings.py:545": "tc_signal/tests/test_fix7_findings.py::"
                                 "test_fix7_v701_exit_reports_a_failure_whose_message_could_not_be_allocated",
    "test_fix8_findings.py:458": "tc_signal/tests/test_fix8_findings.py::"
                                 "test_fix8_v802_report_the_hook_wrote_is_not_repeated"}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def gbf8(root):
    checks = []

    def c(name, ok, **ev):
        checks.append(dict(check=name, ok=bool(ok), **ev))

    sha = {a: load(os.path.join(root, d, f"BUILD_{a}.json"))["module_sha256"]
           for a, d in (("E", "artifacts/eng9b/build"), ("SE", "artifacts/eng9b/build"), ("SF", "artifacts/eng9b_f1/build"))}
    e = load(os.path.join(root, "artifacts/eng9b/suite/gpu_tcs_E/outcomes.json"))
    f = load(os.path.join(root, "artifacts/eng9b_f1/suite/gpu_tcs_F/outcomes.json"))
    c("round 1 series gpu_tcs_E outcomes present", e is not None)
    c("series gpu_tcs_F outcomes present", f is not None)
    if e is None or f is None:
        return {"gate": "GBF8", "verdict": "FAIL", "checks": checks}
    lines = sorted(load(os.path.join(root, "artifacts/eng9b_f1/GPU_LINES.json"))["lines"])
    for name in lines[:max(f["parts"], 1)]:
        r = load(os.path.join(root, "artifacts/eng9b_f1/gpu", name, "RESULT.json"))
        c(f"{name}: RESULT.json present", r is not None)
        if r is None:
            continue
        c(f"{name}: runner exit 0, no timeout", r["runner_exit"] == 0 and not r["runner_timeout_420s"], exit=r["runner_exit"])
        c(f"{name}: child exit 0", r["child"]["exit"] == 0, child=r["child"])
        c(f"{name}: module sha256 as registered", r["modules"] == {"E": sha["E"], "SF": sha["SF"]}, got=r["modules"])
    c("gpu_tcs_E modules are engine E and SE", e["modules"] == {"tensor_cuda": sha["E"], "tc_signal": sha["SE"]}, got=e["modules"])
    c("gpu_tcs_F modules are engine E and SF", f["modules"] == {"tensor_cuda": sha["E"], "tc_signal": sha["SF"]}, got=f["modules"])
    cmp = eng9b_f1_compare.compare(e, f, "gpu", load(os.path.join(root, "artifacts/eng9b_f1/EXPECTED_CHANGES.json")), ("tcs",))
    c("per test ID: no difference outside the registered new IDs", cmp["verdict"] == "PASS",
      unexpected=cmp["unexpected_differences"], messages=cmp["failure_message_differences"], missing_new=cmp["registered_new_missing_on_F"], complete=cmp["complete"])
    for cite, t in EXIT_TESTS.items():
        ids = sorted(k for k in e["outcomes"] if k == t or k.startswith(t + "["))
        got = {k[len(t):] or "-": (e["outcomes"][k], f["outcomes"].get(k)) for k in ids}
        c(f"exit-message test {cite} passed on SE and SF", ids and all(v == ("passed", "passed") for v in got.values()), ids=got)
    return {"gate": "GBF8", "verdict": "PASS" if all(x["ok"] for x in checks) else "FAIL", "checks": checks, "compare": cmp}


def main():
    root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else ROOT
    out = gbf8(root)
    json.dump(out, open(os.path.join(root, "artifacts/eng9b_f1/GPU_VERDICT.json"), "w"), indent=1)
    print("GPU verdict GBF8", out["verdict"], [x["check"] for x in out["checks"] if not x["ok"]])
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
