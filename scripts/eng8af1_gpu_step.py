"""ENG8A-F1 GPU step: the command each staged line runs inside its forge-gpu-run lease (artifacts/eng8a_f1/GPU_LINES.json).

  python3 -B -P scripts/eng8af1_gpu_step.py <line>

First statement: `forge-gpu-lease-check --require-held` (refuses on a non-zero exit) before the engine is imported. Then it
refuses if artifacts/eng8a_f1/gpu/<line>/ exists, creates it, refuses a package whose module sha256 differs from its build
receipt (L103), and runs the line's rows, each in its own pytest child (-s), capturing stdout/stderr and markers per row,
or one budgeted part of the GPU suite series gpu_F. RESULT.json holds per-row exits and the verdict inputs.

Prior art: scripts/eng8a_gpu_step.py (ENG8-A; ENG5/ENG6 GPU steps, this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GPU_TEST = "tensor_cuda/tests/test_eng8a_gpu.py"
GF4 = ([f"test_gf4_f01_extreme_first_query[{f}-{w}]" for f in (2 ** 63 - 1, 2 ** 63 - 4, -2 ** 63) for w in (0, 3)] +
       [f"test_gf4_f02_causal_rows_from_query[{lq}-{d}]" for lq in (1, 4) for d in ("float32", "bfloat16")] +
       ["test_gf4_rf5_causal_pv_autograd", "test_gf4_rf5_masked_sdpa_autograd",
        "test_gf4_cpp_causal_pv_first_bounds[smallest]", "test_gf4_cpp_causal_pv_first_bounds[largest]"])
GA4 = ["test_ga4_band_mask_future_inf[float32]", "test_ga4_band_mask_future_inf[bfloat16]",
       "test_ga4_causal_and_mask_inside_window[float32]", "test_ga4_causal_and_mask_inside_window[bfloat16]",
       "test_ga4_finite_negative_mask_stays_visible[float32]", "test_ga4_finite_negative_mask_stays_visible[bfloat16]"]
GA4_REC = [f"test_ga4_finite_v_record[{c}-{d}]" for d in ("float32", "bfloat16") for c in ("band", "causal_mask", "negative")]
GA5 = ["test_ga5_causal_pv_rows[0]", "test_ga5_causal_pv_rows[3]", "test_ga5_causal_pv_finite_v_is_matmul",
       "test_ga5_bottom_right_equals_private_causal_pv", "test_ga5_autograd_matches_composed_reference"]
MUT_ROWS = {"mF2": ["test_gf4_f02_causal_rows_from_query[1-float32]", "test_gf4_f02_causal_rows_from_query[1-bfloat16]"],
            "mF6": ["test_gf4_rf5_causal_pv_autograd", "test_gf4_rf5_masked_sdpa_autograd"]}
LINES = {"gf4_F": ("F", GF4), "gf4_E": ("E", GF4), "ga45_F": ("F", GA4 + GA4_REC + GA5),
         "mut_mF2": ("mF2", MUT_ROWS["mF2"]), "mut_mF6": ("mF6", MUT_ROWS["mF6"])}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    if arm == "E":
        rec = json.load(open(os.path.join(ROOT, "artifacts/eng8a/build/BUILD_E.json")))
        return os.path.join(ROOT, "tensor_cuda/build-eng8a/E/pkg"), rec["module_sha256"]
    if arm == "F":
        rec = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/build/BUILD_F.json")))
        return os.path.join(ROOT, "tensor_cuda/build-eng8a/F/pkg"), rec["module_sha256"]
    res = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/MUTANT_RESULTS.json")))["mutants"][arm]["pkg"]
    if sha(os.path.join(res["pkg"], "tensor_cuda", os.path.basename(res["patched_file"]))) != res["patched_sha256"]:
        raise SystemExit(f"REFUSED: mutant {arm} patched file differs from its receipt")
    return res["pkg"], res["module_sha256"]


def pytest_rows(pkg, rows, out, line):
    recs = []
    os.makedirs("/tmp/eng8af1_tmp/gpu", exist_ok=True)
    for r in rows:
        env = dict(os.environ, PYTHONPATH=pkg, TMPDIR="/tmp/eng8af1_tmp/gpu", PYTHONDONTWRITEBYTECODE="1",
                   ENG8A_ROW_RECORD_DIR=os.path.join(out, "records"))
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "--no-header",
                            f"--basetemp=/tmp/eng8af1_pt/gpu_{line}_{len(recs)}", "--rootdir=" + ROOT,
                            os.path.join(ROOT, GPU_TEST) + "::" + r], cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=240)
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        recs.append({"row": r, "exit": p.returncode, "passed": p.returncode == 0 and " passed" in tail,
                     "skipped": " skipped" in tail and " passed" not in tail, "summary": tail,
                     "markers": sorted({l.strip() for l in p.stderr.splitlines() + p.stdout.splitlines()
                                        if "ENG8_MUTANT_LINE" in l}),
                     "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-800:]})
    return recs


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8a_f1/gpu", line)
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists (write-once)")
    os.makedirs(out)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    if line.startswith("gpu_F_"):
        fb = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/build/BUILD_F.json")))
        mod = os.path.join(ROOT, "tensor_cuda/build-eng8a/F/module", SO)
        if sha(mod) != fb["module_sha256"]:
            raise SystemExit("REFUSED (L103): Build F module differs from its receipt")
        rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af1_suite.py"), "run", "gpu_F",
                             "F", "--budget", "360"], cwd=ROOT, timeout=480).returncode
        res.update(kind="GF6 suite part", series="gpu_F", module_sha256=fb["module_sha256"], runner_exit=rc)
    else:
        arm, rows = LINES[line]
        pkg, want = pkg_for(arm)
        got = sha(os.path.join(pkg, "tensor_cuda", SO))
        if got != want:
            raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {want}")
        res.update(kind=line.split("_")[0], arm=arm, pkg=pkg, module_sha256=got, rows=pytest_rows(pkg, rows, out, line))
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8AF1 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
