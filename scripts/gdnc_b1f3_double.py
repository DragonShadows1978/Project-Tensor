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

ART = ROOT / "artifacts/gdnc_b1_f3"
EXPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPORT))
from gdnc_b1f3_reference import TESTS, draws, digest, ref, sha, save, cache, key, SHAPES

BARS = dict(out=3e-4, dq=1e-3, dk=1e-3, dv=1e-3, da=2e-3, db=2e-3)
REFERENCE = TESTS / "gdnc_reference.py"
SOURCE = REFERENCE.read_text()
PATCH = "scripts/gdnc_b1f3_mutate.py"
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
    "mK8": ("74-82", [(144, "dD = ", "dD0 = "),
                     (145, "dD[..., -1, :]", "dD = dD0.copy()\n    dD[..., -1, :]"),
                     (147, "dp[..., ::-1].cumsum(-1)[..., ::-1]",
                      "gate32(r, dy, Q, K, entry, dv, w, U, ds, D, dD0)")]),
}
# GDNC-B1-F2 (2026), sum128 shuffle tree and reverse scan. Local NumPy fault.
def lanes(x):
    a=np.zeros((*x.shape[:-1],128),dtype='f')
    for i in range(0,x.shape[-1],128):
        block=x[...,i:i+128]
        a[...,:block.shape[-1]]+=block.astype('f')
    return a


def blocksum(a):
    a=a.reshape(*a.shape[:-1],4,32)
    for d in (16,8,4,2,1):
        a=a[...,:d]+a[...,d:2*d]
    x=a[...,0]
    return (x[...,0]+x[...,1])+(x[...,2]+x[...,3])


def gate32(r,dy,Q,K,entry,dv,w,U,ds,D,dD):
    ratio=np.tril(D*dD,-1).astype('f')
    n=D.shape[-1]
    rows=lanes(r*(dy*(Q@entry)-dv*(K@entry)))
    rows[...,:n]+=ratio-ratio.swapaxes(-1,-2)
    tail=blocksum(lanes(w*U*(K@ds)))
    tail[...,-1]=0
    dp=blocksum(rows)-tail
    end=blocksum(lanes((entry*ds).reshape(*entry.shape[:-2],-1)))*r[...,-1,0].astype('f')
    end+=blocksum(lanes(tail))
    for i in reversed(range(n)):
        end+=dp[...,i]
        dp[...,i]=end
    return dp.astype('d')


def double(edits):
    lines = SOURCE.splitlines(keepends=True)
    for n, before, after in edits:
        assert lines[n-1].count(before) == 1
        lines[n-1] = lines[n-1].replace(before, after)
    module = SimpleNamespace(gate32=gate32)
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
    assert sha(EXPORT / "gdnc_b1f3_reference.py") == sha(ROOT / "scripts/gdnc_b1f3_reference.py")
    original = {"mK1":(1,2,0,"out"),"mK2":(3,129,0,"dv"),"mK3":(4,1,0,"out"),
                "mK4":(0,7,0,"db"),"mK5":(1,7,0,"dv"),"mK6":(3,257,0,"dk"),"mK7":(5,128,0,"out")}
    result = dict(order_time=subprocess.check_output(["git","--no-optional-locks","log","-1","--format=%cI","7a0a0c23b"],text=True).strip(),
                  script_sha256=sha(__file__), patch_sha256=sha(ROOT / PATCH), references=pins["source"],
                  draws="scripts/gdnc_b1f3_reference.py:52-73, B1, X1 and Y fp32 inputs widened to float64",
                  reference="chunked_forward and chunked_backward with saved entries, C=128, zero start and terminal adjoint",
                  metric="max(abs(mutant-ref))/max(max(abs(ref)),1e-30)/bar over the entire tensor",
                  bars=BARS, minimum=10, rows={}, chosen={})
    for fault, (patch, edits) in FAULTS.items():
        reg = original.get(fault,(11,128,0,"da"))
        cases = [reg[:3]]
        if fault=="mK8":
            result["mK8_method"]=("Y1 through Y8, L 128 then 257 and seed 0 then 1 within L. First da >=10, else largest >=3. "
                "C=128. Round each complete product or pair from float64 to fp32, exclude diagonal, subtract per lane, "
                "shuffle 16/8/4/2/1 then (0+1)+(2+3), tail correction and descending scan in fp32. "
                "Reference factors, solves, matmuls and final chain stay float64. Does not reproduce CUDA FMA contraction, "
                "device exp, underflow mode, or earlier fp32 operand rounding inside products.")
            cases=[(i,n,z) for i in range(11,19) for n in (128,257) for z in (0,1)]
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
            elif fault!="mK8" and (target is None or values[target] < 10):
                target = max(values, key=values.get)
            trials.append(dict(case=case, shape=shape, inputs=digest(xs), patch=f"{PATCH}:{patch}",
                               reference=[f"tensor_cuda/tests/gdnc_reference.py:{n}" for n in (range(142,148) if fault=="mK8" else [x[0] for x in edits])],
                               original=reg[3], null=null, ratios=values, candidate=target))
            print(fault, case, target, values, flush=True)
            if any(null.values()):
                break
            if values[target] >= 10:
                result["chosen"][fault] = [*case, target]
                break
        if fault=="mK8" and fault not in result["chosen"] and len(trials)==len(cases) and not any(null.values()):
            best=max(trials,key=lambda t:t["ratios"]["da"])
            if best["ratios"]["da"]>=3:
                result["fallback"]=3
                result["chosen"][fault]=[*best["case"],"da"]
        if fault not in result["chosen"]:
            break
    result["verdict"] = "PASS" if result["chosen"].keys() == FAULTS.keys() else "RED"
    result["date"] = subprocess.check_output(["date"], text=True).strip()
    save(ART / "DOUBLES.json", result)
    print(result["date"], result["verdict"])
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
