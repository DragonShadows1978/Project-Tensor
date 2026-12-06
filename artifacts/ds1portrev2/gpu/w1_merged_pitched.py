"""DS1PORTREV2 witness w1: DS1's pitched entries on the merged packed build (49f53e558 sources, build-ds1merge)."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODULE = ROOT / "tensor_cuda/build-ds1merge/products/packed/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
MODULE_SHA256 = "4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21"
PKG = ROOT / "tensor_cuda"
PKG_SHA256 = {"tensor_cuda/__init__.py": "dfc92989060935567861926293f967451a4aee54fff80f443cc5c7c3c0178e66",
              "tensor_cuda/apa_packed.py": "0577524ce09d4387cf6c34fc5f4e6e45cb832ef26bb1681b33613034d86ae0b7"}
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts/ds1portrev2/gpu/w1"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    lease = subprocess.run(["forge-gpu-lease-check", "--require-held"], capture_output=True, text=True)
    (OUT / "lease.txt").write_text(f"rc={lease.returncode}\n{lease.stdout}{lease.stderr}")
    if lease.returncode != 0:
        raise SystemExit(f"refused: forge-gpu-lease-check --require-held rc={lease.returncode}")
    if sha(MODULE) != MODULE_SHA256:
        raise SystemExit(f"refused: module {MODULE} sha256 {sha(MODULE)} != {MODULE_SHA256}")
    for rel, want in PKG_SHA256.items():
        if sha(PKG / rel) != want:
            raise SystemExit(f"refused: package file {rel} sha256 differs")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(PKG), str(MODULE.parent)]
    import numpy as np
    import tensor_cuda as tc
    if Path(tc._C.__file__).resolve() != MODULE.resolve() or tc._spo2 is None:
        raise SystemExit(f"refused: imported {tc._C.__file__} (spo2 {tc._spo2 is not None})")
    rng = np.random.default_rng(20261205)
    bits = lambda t: np.ascontiguousarray(t.numpy()).view(np.uint32).copy()
    cuda = lambda a, dt="bfloat16": tc.tensor(np.ascontiguousarray(a, dtype=np.float32), dtype=dt, device="cuda")
    stats0 = tc._C._storage_free_stats()
    rec = {"module": str(MODULE), "module_sha256": MODULE_SHA256, "storage_free_stats_before": stats0, "cells": []}
    for B, H, KVH, S, cap in [(1, 4, 2, 65, 70), (2, 8, 2, 600, 640)]:
        D = 128
        q = cuda(rng.standard_normal((B, H, 1, D)))
        kn = rng.standard_normal((B, KVH, cap, D)).astype(np.float32)
        vn = rng.standard_normal((B, KVH, cap, D)).astype(np.float32)
        kn[:, :, S:] = 3.0e4
        vn[:, :, S:] = 3.0e4
        kc, vc = cuda(kn[:, :, :S]), cuda(vn[:, :, :S])
        kp, vp = cuda(np.where(np.arange(cap)[None, None, :, None] < S, 0.0, kn)), cuda(vn)
        seed, rows = cuda(kn[:, :, :1]), cuda(kn[:, :, 1:S])
        wc = tc.ApaSpq1Workspace(kc, cap, fmt="tq4")
        wp = tc.ApaSpq1Workspace(seed, cap, fmt="tq4")
        wp.append_pitched(kp, rows=rows, S=S, k_row_stride=cap * D, valid_rows=S)
        cell = {"B": B, "H": H, "KVH": KVH, "S": S, "capacity": cap}
        cell["k_prefix_equal"] = bool(np.array_equal(bits(kp)[:, :, :S], bits(kc)))
        cell["k_tail_untouched"] = bool(np.array_equal(bits(kp)[:, :, S:], bits(cuda(kn))[:, :, S:]))
        cell["codes_equal"] = bool(np.array_equal(wc.codes.numpy()[:, :, :S], wp.codes.numpy()[:, :, :S]))
        cell["scales_equal"] = bool(np.array_equal(bits(wc.scales)[:, :, :S], bits(wp.scales)[:, :, :S]))
        kw = dict(S=S, valid_rows=S, k_row_stride=cap * D, v_row_stride=cap * D)
        vi, vs = tc.apa_eb2b_quantize(vp)
        vic, vsc = tc.apa_eb2b_quantize(vc)
        for carry in ("partition", "row"):
            c3 = tc.apa_eb3(q, kc, vc, wc, 0.125, 8.1, carry=carry)
            p3 = tc.apa_eb3_pitched(q, kp, vp, wp, 0.125, 8.1, carry=carry, **kw)
            c4 = tc.apa_eb4(q, kc, vc, vic, vsc, wc, 0.125, 8.1, 0.05, carry=carry)
            p4 = tc.apa_eb4_pitched(q, kp, vp, vi, vs, wp, 0.125, 8.1, 0.05, carry=carry,
                                    vi_row_stride=cap * D, vs_row_stride=cap, **kw)
            cell[f"eb3_{carry}_bitwise"] = bool(np.array_equal(bits(c3), bits(p3)))
            cell[f"eb4_{carry}_bitwise"] = bool(np.array_equal(bits(c4), bits(p4)))
            cell[f"eb3_{carry}_finite"] = bool(np.all(np.isfinite(p3.numpy())))
            cell[f"eb4_{carry}_finite"] = bool(np.all(np.isfinite(p4.numpy())))
        native = tc._spo2
        snap = lambda: ([bits(t).tobytes() for t in (kp, wp.codes, wp.scales)], [t.revision for t in (kp, wp.codes, wp.scales)])
        extra = cuda(kn[:, :, S - 1:S])
        refusals = {}
        for name, call in [
                ("valid_rows_omitted", lambda: native.packed_append_pitched(kp, wp.codes, wp.scales, wp.rotation, wp.boundaries,
                                                                            S - 1, rows=extra, S=S, k_row_stride=cap * D)),
                ("tq_false", lambda: native.packed_append_pitched(kp, wp.codes, wp.scales, wp.rotation, wp.boundaries,
                                                                  S - 1, rows=extra, S=S, k_row_stride=cap * D, valid_rows=S, tq=False)),
                ("no_rows_positional", lambda: native.packed_append_pitched(kp, wp.codes, wp.scales, wp.rotation, wp.scales,
                                                                            wp.boundaries, S - 1, True))]:
            before = snap()
            try:
                call()
            except (RuntimeError, TypeError) as e:
                refusals[name] = {"type": type(e).__name__, "message": str(e).splitlines()[0], "unchanged": snap() == before}
            else:
                refusals[name] = {"type": "accepted", "unchanged": snap() == before}
        cell["refusals"] = refusals
        rec["cells"].append(cell)
    tc.synchronize()
    rec["storage_free_stats_after"] = tc._C._storage_free_stats()
    want = {"valid_rows_omitted": ("RuntimeError", "packed workspace valid_rows=-1 must equal S="),
            "tq_false": ("RuntimeError", "apa_ds1: pitched append requires TQ4 bf16 D128"),
            "no_rows_positional": ("TypeError", "packed_append_pitched(): incompatible function arguments.")}
    ok = rec["storage_free_stats_after"] == stats0
    for cell in rec["cells"]:
        ok = ok and all(v for k, v in cell.items() if isinstance(v, bool))
        for name, (typ, msg) in want.items():
            r = cell["refusals"][name]
            ok = ok and r["type"] == typ and r["message"].startswith(msg) and r["unchanged"]
    rec["verdict"] = "PASS" if ok else "FAIL"
    (OUT / "w1.json").write_text(json.dumps(rec, indent=1, sort_keys=True))
    print(json.dumps({"verdict": rec["verdict"], "out": str(OUT)}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
