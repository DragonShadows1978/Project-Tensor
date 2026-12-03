"""Run the registered A04 legacy and mixed-score witnesses."""
import hashlib
import json
from pathlib import Path

DTYPES = ("float32", "float16", "bfloat16")
ROUTES = ("legacy", "legacy-sink")
ZERO_IDS = {f"{route}_{dtype}" for route in ROUTES for dtype in DTYPES}
LENGTHS = (1, 9, 12, 64)
BASE = 63
CUT = 31


# IEEE 754 (2008), sign and magnitude encoding. ENG7 checks complete saved PX1 arrays.
def all_sentinel_zero(arm, line, folder):
    import numpy as np
    if arm != "P" or line not in ZERO_IDS:
        raise ValueError("unregistered all-sentinel operand")
    dtype = line.rsplit("_", 1)[1]
    word = np.dtype("uint32" if dtype == "float32" else "uint16")
    magnitude = np.iinfo(word).max >> 1
    tags = {"base": BASE, "rerun": BASE, "suffix": BASE}
    tags.update({f"plus{k}": BASE + k for k in LENGTHS})
    if {p.name for p in folder.glob("*.npy")} != {f"{t}_out.npy" for t in tags}:
        raise ValueError("incomplete or unexpected saved arrays")
    arrays = {}
    records = {}
    for tag, n in tags.items():
        path = folder / f"{tag}_out.npy"
        values = np.load(path, allow_pickle=False)
        if values.shape != (n, 2, 64) or values.dtype != word:
            raise ValueError(f"wrong shape or integer word type: {path}")
        arrays[tag] = values
        with path.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        records[tag] = dict(words=values.size, nonzero_or_nan=int(np.count_nonzero(values & magnitude)),
                            negative_zeros=int(np.count_nonzero(values == magnitude + 1)), sha256=digest)
    equal = np.array_equal(arrays["base"], arrays["rerun"])
    passed = equal and all(r["nonzero_or_nan"] == 0 for r in records.values())
    return dict(verdict="ALL_SENTINEL_ZERO" if passed else "BLOCKER", self_pair_equal=equal, arrays=records)


# PX1-R1 (2026), fixed-shape suffix perturbation. ENG7 mixes ordinary visible logits with sentinel keys.
def mixed_workload(w, route, dtype):
    np = w.np
    rng = np.random.default_rng(81031)
    count = BASE + max(LENGTHS)
    logits = rng.uniform(-2, 2, size=(1, 2, count, count)).astype(np.float32)
    future = np.triu(np.ones((count, count), dtype=bool), 1)
    logits[:, :, future] = -10000
    values = rng.standard_normal((1, 2, count, 64), dtype=np.float32)
    values[:, :, :CUT + 1, 0] = 0
    values[:, :, CUT + 1:, 0] = 32000 if dtype == "float16" else 2.0**110
    sinks = w.tensor(np.zeros(2, dtype=np.float32), dtype)

    def run(n, changed):
        scores = w.tensor(logits[:, :, :n, :n], dtype)
        v = values[:, :, :n].copy()
        if changed:
            v[:, :, CUT + 1:] *= -1
        if route == "legacy-sink":
            weights = w.tc.apa_blend_softmax_sink(scores, scores, sinks, 1., Lq=0)
        else:
            weights = w.tc.apa_blend_softmax(scores, scores, 1., Lq=0)
        return {"out": w.output(w.tc.matmul(weights, w.tensor(v, dtype)))}
    return run


def execute(w, arm, line, mixed, folder):
    route, dtype = w.reg.LINES[line]
    if line not in ZERO_IDS or (not mixed and arm != "P"):
        raise ValueError("wrong A04 oracle")
    if json.loads((w.reg.ART / "gpu/positive_float32/result.json").read_text())["verdict"] != "CONTROL_DETECTED":
        raise RuntimeError("positive control required")
    folder.mkdir(parents=True, exist_ok=False)
    with w.tc.no_grad():
        run = mixed_workload(w, route, dtype) if mixed else w.workload(route, dtype, BASE, CUT)
        saved = {tag: w.save(folder, tag, run(n, changed))["out"] for tag, n, changed in
                 [("base", BASE, False), ("rerun", BASE, False), ("suffix", BASE, True),
                  *((f"plus{k}", BASE + k, False) for k in LENGTHS)]}
    if mixed:
        self_pair = w.compare(saved["base"], saved["rerun"], BASE, dtype)
        content = w.compare(saved["base"], saved["suffix"], CUT + 1, dtype)
        length = {k: w.compare(saved["base"], saved[f"plus{k}"], BASE, dtype) for k in LENGTHS}
        verdict = ("NONDETERMINISTIC" if self_pair["differing_words"] else
                   "BLOCKER" if content["differing_words"] else "NO_CONTENT_DIFFERENCE")
        report = dict(verdict=verdict, self_pair=self_pair, content=content, length=length)
    else:
        report = all_sentinel_zero(arm, line, folder)
    report.update(arm=arm, line=line, mixed=mixed, module_sha256=w.reg.PIN, base=BASE, cut=CUT)
    (folder / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
