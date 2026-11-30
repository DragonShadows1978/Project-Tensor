"""ENG6 A1.2 CPU check: a no-grad edit of a host index after the forward reaches the backward's saved index.

  python3 -B -P scripts/eng6_a1_cpu_e3.py <out.json> <arm> [<arm> ...]      (each arm in its own child, CUDA hidden)

Prior art: no prior art known to me beyond PyTorch's saved-tensor version counter, which refuses such an edit instead.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def child(pkg_parent):
    sys.path.insert(0, pkg_parent)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import numpy as np
    import tensor_cuda as tc
    import eng6_gpu_verdict as v
    C = tc._C
    out = {"module": os.path.realpath(C.__file__), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    idx = C.tensor((np.arange(v.N_G3, dtype=np.int64) % v.V_G3).reshape(v.N_G3, 1), "cpu", False)
    src = C.tensor(np.array([[v.V_G3 + 1000]], np.int64), "cpu", False)
    for label, ctx in (("write_rows_grad_on", None), ("write_rows_no_grad", tc.no_grad)):
        try:
            if ctx:
                with ctx():
                    C.write_rows(idx, src, v.N_G3 // 2)
            else:
                C.write_rows(idx, src, v.N_G3 // 2)
            out[label] = "returned"
        except Exception as e:  # noqa: BLE001
            out[label] = f"{type(e).__name__}: {e}"
    try:
        tc.embedding(C.tensor(np.ones((v.V_G3, 8), np.float32), "cpu", True), idx)
        out["forward_row8_host"] = "returned"
    except Exception as e:  # noqa: BLE001
        out["forward_row8_host"] = f"{type(e).__name__}: {e}"
    steps, recs = v.edit_index_selftest(pkg_parent)
    out["rows"] = recs
    out["edited_backward_refused_by_E3"] = v.g3_rules({v.BACKWARD_ROW: recs["edited"]})["backward_refused"]["ok"]
    print("ENG6A1 " + json.dumps(out), flush=True)


def main():
    out_path, arms = sys.argv[1], sys.argv[2:]
    if os.path.exists(out_path):
        raise SystemExit(f"REFUSED: {out_path} exists")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR="/tmp/eng6_tmp")
    res = {"order": "orders/ENG6_A1_G3_BACKWARD_ROW.md A1.2", "operands": {
        "w": "float32 [50, 0], requires_grad true (trained operand; row 0 so the host forward launches no gather)",
        "idx": "int64 [17, 1], no grad (edited at flat position 8 to 1050 under tc.no_grad() after the forward)"},
        "arms": {}}
    for arm in arms:
        pkg = os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "pkg")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", pkg], env=env,
                           capture_output=True, text=True, timeout=120)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG6A1 ")]
        rec = json.loads(lines[-1][7:]) if lines else {"outcome": "child_died"}
        rec.update(returncode=p.returncode, stderr_tail=p.stderr[-600:],
                   mutant_markers=sorted({l.strip() for l in p.stderr.splitlines() if "ENG6_MUTANT_LINE" in l}))
        res["arms"][arm] = rec
        print(arm, "rc", p.returncode, "edited:", (rec.get("rows") or {}).get("edited", {}).get("outcome"),
              (rec.get("rows") or {}).get("edited", {}).get("message", ""), rec.get("mutant_markers"))
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main()
