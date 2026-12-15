"""ENG8A-F5 L79 host proof and L48 post-device drive for the staged lines (gm3_J, gpu_J_<n>), GPU hidden. Reuses
scripts/eng8af4_host_proof.py's child, host engine and helper rows unchanged (imported, read-only).

  python3 -B -P scripts/eng8af5_host_proof.py      -> artifacts/eng8a_f5/HOST_PROOF.json

Rows:
- step rows: each gm3_J row, called directly from tensor_cuda/tests/test_eng8a_gpu.py in a child under the runtime
  stand-in with Tensor.nan_to_num and Tensor.fill_ wrapped to assert their preconditions before the call, on Build I's and
  on Build J's package; each stops at its first GPU-only result (the stand-in runs no kernels), which is recorded.
- host_rows: the 12 gm3_J rows end to end on ENG8A-F4's numpy reverse-mode engine under the forward-mask rule (Builds I and
  J) and under the backward-read, identity and rank-limited rules: every post-device assertion executes on constructed
  results.
- helper rows: the test module's bits(), informative() and dyadic() on constructed arrays.
- verdict rows: scripts/eng8af5_gpu_verdict.py on a constructed passing set and a constructed failing set.
The gpu_J_<n> lines' post-device code is the suite plugin and compare, driven by GM2's cpu99_J run and by the verdict rows.

Prior art: scripts/eng8af4_host_proof.py (ENG8A-F4, this repo); reverse-mode accumulation (Linnainmaa, 1970) for the host
engine. No other prior art known to me.
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af5_tmp/host_proof"
STANDIN_SRC = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
_spec = importlib.util.spec_from_file_location("eng8af4_host_proof_mod", os.path.join(ROOT, "scripts/eng8af4_host_proof.py"))
HP4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HP4)
_STEP = {}
_src = open(os.path.join(ROOT, "scripts/eng8af5_gpu_step.py")).read()
exec(_src[_src.index("NTN = ["):_src.index("RECEIPT = {")], {}, _STEP)
ROWS = _STEP["LINES"]["gm3_J"][1]
PKG = {"I": os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg"), "J": os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg")}


def build_standin():
    os.makedirs(TMP, exist_ok=True)
    so = os.path.join(TMP, "fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", so, STANDIN_SRC], check=True,
                   timeout=120)
    return so


def step_rows(so):
    out = []
    test = os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py")
    for arm, pkg in PKG.items():
        for row in ROWS:
            env = dict(os.environ, LD_PRELOAD=so, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP)
            env.pop("ENG8A_ROW_RECORD_DIR", None)
            env.pop("ENG8AF5_HOOK", None)
            p = subprocess.run([sys.executable, "-B", "-P", "-c", HP4.CHILD, pkg, test, row,
                                json.dumps(HP4.params_of(row))], env=env, capture_output=True, text=True, timeout=300)
            lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4HP ")]
            rec = json.loads(lines[-1][10:]) if lines else {"row": row, "child_error": p.returncode,
                                                            "stderr_tail": p.stderr[-1200:]}
            rec["line"], rec["arm"] = "gm3_J", arm
            rec["entries_ok"] = bool(rec.get("entries")) and all(e["preconditions_hold"] for e in rec["entries"])
            out.append(rec)
            print(arm, row, rec.get("entries_ok"), (rec.get("stop") or {}).get("message", "")[:90], flush=True)
    return out


def verdict_rows():
    rows = {}
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/INTENDED_CHANGES.json")))["gm3_gpu"]["changes"]
    rec_names = HP4_NAMES()
    for kind in ("passing", "failing"):
        ok = kind == "passing"
        d = os.path.join(TMP, "verdict_" + kind + "_" + str(os.getpid()))
        gpu, igpu = os.path.join(d, "gpu"), os.path.join(d, "igpu")
        vals = np.array([0.25, -0.5, 0.0, 1.5, 0.0, 2.0], np.float32)
        for base, line, passing in ((gpu, "gm3_J", ok), (igpu, "gl3_I", True)):
            os.makedirs(os.path.join(base, line, "records"), exist_ok=True)
            rs = [{"row": r, "exit": 0 if passing else 1, "passed": passing, "skipped": False, "markers": []} for r in ROWS]
            json.dump({"line": line, "rows": rs}, open(os.path.join(base, line, "RESULT.json"), "w"))
            for n in rec_names:
                a = vals if (base == igpu or ok) else vals * 2
                np.save(os.path.join(base, line, "records", n + ".npy"), a)
        base = {"tensor_cuda/tests/test_x.py::a": "passed"}
        new = dict(base)
        for c in intended:
            for t in c["test_ids"]:
                new[t] = c["expected"]
        if not ok:
            new["tensor_cuda/tests/test_x.py::a"] = "failed"
        sf = {"complete": True, "counts": {}, "collection_errors": {}, "outcomes": base}
        sj = {"complete": True, "counts": {}, "collection_errors": {}, "outcomes": new}
        json.dump(sf, open(os.path.join(d, "sf.json"), "w"))
        json.dump(sj, open(os.path.join(d, "sj.json"), "w"))
        out = os.path.join(d, "GPU_VERDICT.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af5_gpu_verdict.py"), "--gpu-dir",
                            gpu, "--i-gpu-dir", igpu, "--suite-f", os.path.join(d, "sf.json"), "--suite-j",
                            os.path.join(d, "sj.json"), "--out", out], capture_output=True, text=True, timeout=300)
        v = json.load(open(out)) if os.path.exists(out) else {}
        got = {k: x.get("verdict") for k, x in v.items() if k != "inputs"}
        want = ({"GM3_rows_J": "PASS", "GM3_records_J_vs_I": "PASS", "GM3_suite": "PASS"} if ok else
                {"GM3_rows_J": "FAIL", "GM3_records_J_vs_I": "FAIL", "GM3_suite": "STOP"})
        rows[kind] = {"exit": p.returncode, "verdicts": got, "expected": want, "as_expected": got == want,
                      "stderr_tail": p.stderr[-600:]}
    return rows


def HP4_NAMES():
    src = open(os.path.join(ROOT, "scripts/eng8af5_gpu_verdict.py")).read()
    ns = {}
    exec(src[src.index("DTYPES = ("):src.index("GM3_ROWS =")], {}, ns)
    return ns["RECS"]


def main():
    so = build_standin()
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99", "stand_in": STANDIN_SRC}, "rows": ROWS}
    res["step_rows"] = step_rows(so)
    hr = HP4.host_rows()
    hr["rows"] = {k: v for k, v in hr["rows"].items() if k.split(":", 1)[1] in ROWS}
    hr["expected"] = {k: v for k, v in hr["expected"].items() if k.split(":", 1)[1] in ROWS}
    hr["not_as_expected"] = {k: hr["rows"][k]["outcome"] for k, v in hr["expected"].items() if hr["rows"][k]["outcome"] != v}
    hr["as_expected"] = not hr["not_as_expected"] and len(hr["rows"]) == 4 * len(ROWS)
    hr["rules"]["forward_mask"] = "Builds I and J"
    res["host_rows"] = hr
    res["helper_rows"] = HP4.helper_rows()
    res["verdict_rows"] = verdict_rows()
    res["summary"] = {"step_rows": len(res["step_rows"]),
                      "entries_ok": sum(1 for r in res["step_rows"] if r.get("entries_ok")),
                      "child_errors": [r["row"] for r in res["step_rows"] if "child_error" in r],
                      "host_rows": len(hr["rows"]), "host_rows_ok": hr["as_expected"],
                      "helpers_ok": res["helper_rows"]["all_ok"],
                      "verdict_driver_ok": all(v["as_expected"] for v in res["verdict_rows"].values())}
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
