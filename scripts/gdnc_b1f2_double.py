"""Measure the sealed B1 faults on the float64 chunk reference."""
# Mutation testing (1978), seeded faults. Unverified — lead to check "mutation testing 1978".
# ENG-GDNC-D1 and D1-F1 (2026), equations and metric. B1 draws and patches, B1-F1 selection.
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path.cwd()

ART = ROOT / "artifacts/gdnc_b1_f2"
EXPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPORT))
from gdnc_b1f2_reference import TESTS, draws, digest, ref, sha, save, cache, key, SHAPES

BARS = dict(out=3e-4, dq=1e-3, dk=1e-3, dv=1e-3, da=2e-3, db=2e-3)
REFERENCE = TESTS / "gdnc_reference.py"
SOURCE = REFERENCE.read_text()
PATCH = "scripts/gdnc_b1f2_mutate.py"
FAULTS = {
    "mK1": ("37", [(104, "B * F", "B * D")]),
    "mK2": ("39-43", [(162, ", ds)", ", ds)\n        if i: ds = np.zeros_like(ds)")]),
    "mK3": ("44-46", [(28, "np.repeat(_unit(q), rep, 2)", "_unit(q)[:, :, np.arange(v.shape[2]) % q.shape[2]]"),
                        (29, "np.repeat(_unit(k), rep, 2)", "_unit(k)[:, :, np.arange(v.shape[2]) % k.shape[2]]")]),
    "mK4": ("47", [(38, "dbeta * beta * (1 - beta)", "dbeta")]),
    "mK5": ("49-50", [(133, "_T(M)", "M")]),
    "mK6": ("51-57", [(123, "@ (w * U)", "@ (w * U)\n        if save: entries[-1] = state")]),
    "mK7": ("58-73", [(99, "g.cumsum(-1)", "g.astype(np.float32).cumsum(-1, dtype=np.float32).astype(np.float64)"),
                      (101, "p[..., :, None] - p[..., None, :]", "(p[..., :, None] - p[..., None, :]).astype(np.float32).astype(np.float64)")]),
}


def double(edits):
    lines = SOURCE.splitlines(keepends=True)
    for n, before, after in edits:
        assert lines[n-1].count(before) == 1
        lines[n-1] = lines[n-1].replace(before, after)
    module = SimpleNamespace()
    exec(compile("".join(lines), str(REFERENCE), "exec"), vars(module))
    return module


def run(module, xs, shape):
    B, H, _, K, V = shape
    state = np.zeros((B, H, K, V), dtype=np.float64)
    *raw, dy = (x.astype(np.float64) for x in xs)
    out, _, saved = module.chunked_forward(*raw, state, 128, save=True)
    grads = module.chunked_backward(*raw, state, dy, np.zeros_like(state), 128, saved=saved)
    return (out, *grads[:5])


def ratios(got, expected):
    row = {}
    for (name, bar), x, y in zip(BARS.items(), got, expected, strict=True):
        assert x.dtype == y.dtype == np.float64 and x.shape == y.shape
        assert np.isfinite(x).all() and np.isfinite(y).all()
        row[name] = float(np.max(np.abs(x-y)) / max(np.max(np.abs(y)), 1e-30) / bar)
    return row


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
    pins = json.loads((ART / "REFERENCES.json").read_text())
    for path, h in pins["source"].items():
        assert sha(TESTS / path) == sha(ROOT / "tensor_cuda/tests" / path) == h
    assert sha(EXPORT / "gdnc_b1f2_reference.py") == sha(ROOT / "scripts/gdnc_b1f2_reference.py")
    original = {"mK1":(1,2,0,"out"),"mK2":(3,129,0,"dv"),"mK3":(4,1,0,"out"),
                "mK4":(0,7,0,"db"),"mK5":(1,7,0,"dv"),"mK6":(3,257,0,"dk"),"mK7":(5,128,0,None)}
    result = dict(order_time=subprocess.check_output(["git","--no-optional-locks","log","-1","--format=%cI","a804796d7"],text=True).strip(),
                  script_sha256=sha(__file__), patch_sha256=sha(ROOT / PATCH), references=pins["source"],
                  draws="scripts/gdnc_b1f2_reference.py:49-65, B1 and X1 fp32 inputs widened to float64",
                  reference="chunked_forward and chunked_backward with saved entries, C=128, zero start and terminal adjoint",
                  metric="max(abs(mutant-ref))/max(max(abs(ref)),1e-30)/bar over the entire tensor",
                  bars=BARS, minimum=10, rows={}, chosen={})
    for fault, (patch, edits) in FAULTS.items():
        reg = original[fault]
        cases = [reg[:3]]
        trials = result["rows"][fault] = []
        for case in cases:
            xs = draws(case)
            shape = SHAPES[case[0]]
            path = cache(case)
            assert sha(path) == pins["rows"][key(case)]["sha256"]
            with np.load(path, allow_pickle=False) as data:
                assert str(data["inputs"]) == digest(xs)
            expected = run(ref, xs, shape)
            null = ratios(run(double([]), xs, shape), expected)
            values = ratios(run(double(edits), xs, shape), expected)
            target = reg[3]
            if fault == "mK2" and values[target] < 10:
                target = max(("dk","dv","da","db"), key=values.get)
            elif target is None or values[target] < 10:
                target = max(values, key=values.get)
            trials.append(dict(case=case, shape=shape, inputs=digest(xs), patch=f"{PATCH}:{patch}",
                               reference=[f"tensor_cuda/tests/gdnc_reference.py:{n}" for n,_,_ in edits],
                               original=reg[3], null=null, ratios=values, candidate=target))
            print(fault, case, target, values, flush=True)
            if any(null.values()):
                break
            if values[target] >= 10:
                result["chosen"][fault] = [*case, target]
                break
        if fault not in result["chosen"]:
            break
    result["verdict"] = "PASS" if result["chosen"].keys() == FAULTS.keys() else "RED"
    result["date"] = subprocess.check_output(["date"], text=True).strip()
    save(ART / "DOUBLES.json", result)
    print(result["date"], result["verdict"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
