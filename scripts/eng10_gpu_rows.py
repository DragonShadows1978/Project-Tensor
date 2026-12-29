if __name__ == "__main__":
    if __import__("subprocess").run(["forge-gpu-lease-check", "--require-held"]).returncode:
        raise SystemExit(3)

import argparse
import base64
import math
import os
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec

S = 273
KEYS = (260, 269)
SCALE = 1 / math.sqrt(128)
PUBLIC = "ApaDecodeSession.decode"
NATIVE = "_session_decode"
A_MUTANTS = {"mE1": ("bulk_copy",), "mE2": ("bulk_swap",), "mE3": ("bulk_stats",),
             "mE4": ("bulk_copy", "bulk_swap", "bulk_stats")}
B_MUTANTS = {"mA1": ("compact_tq",), "mA2": ("pitched_kv", "session"), "mA3": ("compact_refused",)}
REFUSAL = "packed TQ preparation shape"
REVISION = "checkpoint: saved input slot 1 was modified after the checkpointed forward"
WIDTH = {"float32": 4, "bfloat16": 2, "uint8": 1}
BF16 = {"q", "k", "v", "rows", "v_rows", "prefill"}


def engine(arm):
    path = ec.verify(arm)
    sys.path.insert(0, str(path.parents[1]))
    import tensor_cuda as tc
    ec.require(Path(tc._C.__file__).resolve() == path, "engine import drift")
    ec.require(Path(tc.__file__).resolve().parent == path.parent, "package import drift")
    return tc


def dtype(key):
    return "bfloat16" if key in BF16 else "uint8" if key in ("codes", "vi") else "float32"


def varied(array, name):
    import numpy as np
    ec.require(array.size > 1 and np.any(array != 0) and np.any(array != array.flat[0]), "L19 " + name)


def tensors(tc, arrays, device):
    out = {}
    for k, v in arrays.items():
        if v.size:
            varied(v, k)
        else:
            ec.require(k == "rows" and v.shape == (1, 2, 0, 128), "unexpected empty operand")
        out[k] = tc.tensor(v, dtype=dtype(k), device=device)
        ec.require(tuple(out[k].shape) == v.shape and out[k].dtype == dtype(k), "operand " + k)
    return out


# NumPy views (2006), IEEE 754 (2019), TensorCUDA bindings.cpp:122 (2026) exact BF16 widening.
def words(t):
    import numpy as np
    a = np.ascontiguousarray(t.numpy())
    ec.require(tuple(t.shape) == a.shape, "host shape")
    if t.dtype == "bfloat16":
        ec.require(a.dtype == np.float32, "BF16 widening")
        u = a.view(np.uint32)
        ec.require(not np.any(u & 65535), "inexact BF16 widening")
        return (u >> 16).astype(np.uint16)
    ec.require(t.dtype in WIDTH and a.dtype == np.dtype(t.dtype), "host dtype")
    return a.view("u" + str(WIDTH[t.dtype]))


def record(t, array=None):
    if array is None:
        array = words(t)
    varied(array, t.dtype)
    ec.require(array.itemsize == WIDTH[t.dtype] and tuple(t.shape) == array.shape, "storage width/shape")
    return dict(dtype=t.dtype, shape=list(t.shape), bits=base64.b64encode(array.tobytes()).decode("ascii"))


# APA-P1 (2026) poisoned key controls. ENG10 spans both lanes of each load and a separate KV group.
def a_cases(hooks=False, mutant=None):
    entries = ec.read(ec.ART / "A_CENSUS.json")["entries"]
    cases = {}
    for r in entries:
        if r["hook_build"] != hooks:
            continue
        entry = r["entry"]
        session = entry in (NATIVE, PUBLIC)
        for site, variants in r["variants"].items():
            for variant in variants if variants is not None else [0]:
                cap = S + 7 if r["pitched"] and variant != 2 else S
                for carry in (["row"] if hooks or session else ["partition", "row"]):
                    for force in ([False, True] if site == "bulk_stats" else [False]):
                        if mutant:
                            if (site not in A_MUTANTS[mutant] or r["pitched"] or force or carry != "partition"
                                    or variant not in (0, 6)):
                                continue
                        tag = f"{entry}/v{variant}/{carry}/force{int(force)}"
                        for source in (["raw", "prepare"] if r["raw"] else ["prepare"]):
                            kinds = ["+Inf", "-Inf", "NaN"] if source == "raw" else ["K+Inf"]
                            if mutant and source != "raw":
                                continue
                            if mutant:
                                kinds = ["-Inf" if mutant == "mE4" else "+Inf"]
                            for key, poison in [(None, "clean"), *((j, p) for j in KEYS for p in kinds)]:
                                prefix = tag + "/" + source
                                name = prefix + "/" + poison + ("" if key is None else f"@{key}")
                                cases[name] = dict(entry=entry, site=site, variant=variant, carry=carry,
                                                   force=force, capacity=cap, pitched=r["pitched"], source=source,
                                                   key=key, poison=poison, clean=prefix + "/clean")
    ec.require(cases, "empty G2 cases")
    return cases


def a_arrays(case):
    import numpy as np
    cap, key, poison = case["capacity"], case["key"], case["poison"]
    rng = np.random.default_rng(1010 + cap)
    q = rng.integers(1, 17, (1, 4, 1, 128)).astype(np.float32) / 32
    q[:, (0, 3)] *= -1
    k = rng.integers(1, 32, (1, 2, cap, 128)).astype(np.float32) / 64
    vi = rng.integers(-70, 71, k.shape, dtype=np.int8)
    vs = rng.integers(1, 4, k.shape[:3]).astype(np.float32) / 64
    v = vi.astype(np.float32) * vs[..., None]
    codes = rng.choice(np.array([0xab, 0xbc, 0xcd, 0xde], np.uint8), (1, 2, cap, 64))
    scales = rng.integers(10, 25, k.shape[:3]).astype(np.float32) / 8
    rotation = np.stack([np.eye(128, dtype=np.float32)] * 2)
    cb = (np.arange(16, dtype=np.float32) - 7.5) / 32
    if key is not None:
        if poison == "K+Inf":
            k[0, 0, key, 13] = np.inf
        else:
            scales[0, 0, key] = float(poison)
    return dict(q=q, k=k, v=v, vi=vi.view(np.uint8), vs=vs, codes=codes, scales=scales,
                rotation=rotation, cb=cb, bnd=(cb[:-1] + cb[1:]) * .5)


def decode(tc, case, t):
    entry, variant, cap = case["entry"], case["variant"], case["capacity"]
    q, k, v, vi, vs = (t[key] for key in ("q", "k", "v", "vi", "vs"))
    packed = tuple(t[key] for key in ("codes", "scales", "rotation", "cb"))
    pitch = cap * 128
    if entry == NATIVE:
        return tc._spo2._session_decode(q, k, v, *packed, S, False)
    if entry.startswith("_p1_test_run"):
        func, branch = entry.split(".")
        extra = (S, pitch, pitch, pitch, cap, S) if case["pitched"] else ()
        return getattr(tc._spo2, func)(branch == "mixed", q, k, v, vi, vs, packed, SCALE, 8.1, .5,
                                       case["force"], variant, *extra)[0]
    kw = dict(carry=case["carry"])
    if case["pitched"]:
        kw.update(S=S, valid_rows=S, k_row_stride=pitch, v_row_stride=pitch)
    if entry.startswith("eb4_"):
        func = tc.apa_eb4_pitched if case["pitched"] else tc.apa_eb4
        if case["pitched"]:
            kw.update(vi_row_stride=pitch, vs_row_stride=cap)
        return func(q, k, v, vi, vs, packed, SCALE, 8.1, .5, force_bf16=case["force"], **kw)
    func = tc.apa_eb3_pitched if case["pitched"] else tc.apa_eb3
    return func(q, k, v, packed, SCALE, 8.1, variant=variant, **kw)


def prepare(tc, case, t, ar, device):
    op = tc._spo2
    k, v, codes, sc, rot, bnd = (t[key] for key in ("k", "v", "codes", "scales", "rotation", "bnd"))
    if not case["pitched"]:
        rotated, norms = op.packed_prepare(k, rot, 0)
        op.packed_append(k, codes, sc, rotated, norms, bnd, 0, True)
        return
    rows = tensors(tc, {key: ar[key][:, :, :S] for key in ("k", "v")}, device)
    if case["entry"] == NATIVE:
        op._session_append(k, v, codes, sc, rot, bnd, 0, rows["k"], rows["v"])
    else:
        op.packed_append_pitched(k, codes, sc, rot, bnd, 0, rows=rows["k"], S=S,
                                 k_row_stride=case["capacity"] * 128, valid_rows=S, v=v, v_rows=rows["v"])


def session_rows(tc, ar, start, end, device):
    return tuple(tensors(tc, {key: ar[key][:, :, start:end] for key in ("k", "v")}, device).values())


def g2(tc, case):
    import numpy as np
    ar = a_arrays(case)
    t = tensors(tc, ar, "cuda")
    if case["entry"] == PUBLIC:
        session = tc.ApaDecodeSession(case["capacity"], batch=1, heads=4, kv_heads=2, scale=SCALE)
        session.seed_prefill(*session_rows(tc, ar, 0, 256, "cuda"))
        session.append(*session_rows(tc, ar, 256, S, "cuda"))
        ec.require(session.visible_rows == S, "session visible rows")
        scales = session._workspace[1]
        out = session.decode(t["q"])
    else:
        if case["source"] == "prepare":
            prepare(tc, case, t, ar, "cuda")
        scales = t["scales"]
        out = decode(tc, case, t)
    tc.synchronize()
    sc = scales.numpy()[:, :, :S]
    varied(sc[np.isfinite(sc)], "finite stored scales")
    bad = np.argwhere(~np.isfinite(sc)).tolist()
    key = case["key"]
    ec.require(bad == ([] if key is None else [[0, 0, key]]), "stored norm location")
    kind = "clean"
    if key is not None:
        n = sc[0, 0, key]
        kind = "NaN" if np.isnan(n) else "-Inf" if np.signbit(n) else "+Inf"
    ec.require(kind == ("NaN" if case["poison"] == "K+Inf" else case["poison"]), "stored norm kind")
    return dict(norm=kind, bad=bad, output=record(out))


# BWD-R4 (2026), PyTorch saved versions (2019). ENG10 explicit input slots for every written dtype.
def b_cases(mutant=None):
    cases = {}
    for name in ("compact_tq", "compact_int4", "compact_noop", "compact_refused", "pitched_k",
                 "pitched_kv", "pitched_prefill_kv", "pitched_prefill_only", "pitched_noop",
                 "pitched_refused", "session", "session_refused"):
        if mutant and name not in B_MUTANTS[mutant]:
            continue
        family = name.split("_")[0]
        entry = dict(compact="packed_append", pitched="packed_append_pitched", session="_session_append")[family]
        refused = name.endswith("refused")
        n = 0 if name.endswith(("noop", "only")) else 3
        with_v = family == "session" or name.endswith("kv") or name == "pitched_refused"
        prefill = "prefill" in name
        written = []
        if not refused:
            if n:
                written.extend(["codes", "scales"])
                if with_v:
                    written.append("v")
            if family != "compact" and (n or prefill):
                written.append("k")
        cases[name] = dict(entry=entry, n=n, start=2, with_v=with_v, prefill=prefill,
                           tq=name != "compact_int4", refused=refused, written=sorted(written))
    return cases


def b_arrays(case):
    import numpy as np
    n, start = case["n"], case["start"]
    compact = case["entry"] == "packed_append"
    cap = n + start if compact else 9
    rng = np.random.default_rng(1011)
    def values(size):
        return rng.integers(-48, 49, size=(1, 2, size, 128)).astype(np.float32) / 32
    a = dict(k=values(cap), codes=rng.integers(1, 255, (1, 2, 9, 64), dtype=np.uint8),
             scales=rng.integers(4, 33, (1, 2, 9)).astype(np.float32) / 8,
             bnd=np.arange(-7, 7 if case["refused"] else 8, dtype=np.float32) / 32)
    if compact:
        a.update(rotated=values(n or 1) / 8,
                 norms=rng.integers(64, 96, (1, 2, n or 1, 1)).astype(np.float32) / 8)
    else:
        a.update(rows=values(n), rotation=np.stack([np.eye(128, dtype=np.float32)] * 2))
        if case["with_v"]:
            a.update(v=values(cap), v_rows=values(n))
        if case["prefill"]:
            a["prefill"] = values(start)
    return a


def append(tc, case, t):
    op = tc._spo2
    start, visible = case["start"], case["start"] + case["n"]
    k, codes, sc, bnd = (t[key] for key in ("k", "codes", "scales", "bnd"))
    if case["entry"] == "packed_append":
        op.packed_append(k, codes, sc, t["rotated"], t["norms"], bnd, start, case["tq"])
    elif case["entry"] == "_session_append":
        op._session_append(k, t["v"], codes, sc, t["rotation"], bnd, start, t["rows"], t["v_rows"])
    else:
        op.packed_append_pitched(k, codes, sc, t["rotation"], bnd, start, rows=t["rows"],
                                 S=visible, k_row_stride=k.shape[2] * 128, valid_rows=visible,
                                 prefill=t.get("prefill"), v=t.get("v"), v_rows=t.get("v_rows"))


def checkpoint(tc, operand, device):
    leaf = tc.tensor([.25, -.5, 2., 3.], device=device, requires_grad=True)
    result = tc.checkpoint(lambda x, saved: (x * x).sum(), leaf, operand)
    return result, leaf


def replay(result, leaf):
    try:
        result.backward()
    except RuntimeError as exc:
        ec.require(str(exc) == REVISION and leaf.grad is None, "unexpected checkpoint refusal " + str(exc))
        return dict(error=str(exc))
    return dict(grad=record(leaf.grad))


def g3(tc, case):
    import numpy as np
    t = tensors(tc, b_arrays(case), "cuda")
    before = {k: int(v.revision) for k, v in t.items()}
    old = {k: words(v) for k, v in t.items() if math.prod(v.shape)}
    saved = {key: checkpoint(tc, t[key], "cuda") for key in case["written"]}
    error = None
    try:
        append(tc, case, t)
    except RuntimeError as exc:
        error = str(exc)
    tc.synchronize()
    after = {k: int(v.revision) for k, v in t.items()}
    changed, outputs = {}, {}
    for key, a in old.items():
        b = words(t[key])
        ec.require(a.shape == b.shape and a.dtype == b.dtype, "append storage")
        varied(a, key)
        varied(b, key)
        changed[key] = int(np.count_nonzero(a != b))
        if key in case["written"]:
            lo = 0 if key == "k" and case["prefill"] else case["start"]
            hi = case["start"] + case["n"]
            ec.require(np.array_equal(a[:, :, :lo], b[:, :, :lo]) and
                       np.array_equal(a[:, :, hi:], b[:, :, hi:]), "write outside append " + key)
            outputs[key] = record(t[key], b)
    checkpoints = {key: replay(*pair) for key, pair in saved.items()}
    tc.synchronize()
    return dict(before=before, after=after, error=error, changed_elements=changed, outputs=outputs,
                checkpoints=checkpoints, empty=sorted(t.keys() - old.keys()))


# ENG9-M1 round-robin (2026), Python perf_counter_ns (2018) and synchronized decode batches.
def timing_arrays(size):
    import numpy as np
    rng = np.random.default_rng(1012 + size)
    return {name: rng.standard_normal(shape, dtype=np.float32)
            for name, shape in (("q", (1, 16, 1, 128)), ("k", (1, 8, size, 128)), ("v", (1, 8, size, 128)))}


def timing_slots():
    return [label for order in (("B1", "E", "B2"), ("B2", "E", "B1"), ("E", "B1", "B2"),
                                ("B2", "B1", "E")) for label in order]


def g9(tc, size):
    import numpy as np
    t = tensors(tc, timing_arrays(size), "cuda")
    session = tc.ApaDecodeSession(size, batch=1, heads=16, kv_heads=8, scale=SCALE)
    session.seed_prefill(t["k"], t["v"])
    ec.require(session.visible_rows == size, "session timing shape")
    for _ in range(25):
        out = session.decode(t["q"])
    tc.synchronize()
    batches, reps = [], 100
    for _ in range(9):
        begin = time.perf_counter_ns()
        for _ in range(reps):
            out = session.decode(t["q"])
        tc.synchronize()
        batches.append(time.perf_counter_ns() - begin)
    a = out.numpy()
    varied(a, "session decode")
    ec.require(np.isfinite(a).all() and a.shape == (1, 16, 1, 128) and out.dtype == "bfloat16",
               "invalid timing output")
    return dict(size=size, warmup=25, repeats=reps, batch_ns=batches, output=record(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=("G2", "G3", "G9"))
    p.add_argument("arm", choices=("B", "E", "M", "BH", "EH"))
    p.add_argument("dest", type=Path)
    p.add_argument("--size", type=int, choices=(4096, 32768))
    args = p.parse_args()
    mutant = os.getenv("ENG10_MUTANT")
    ec.require(mutant is None or (args.arm == "M" and mutant in (*A_MUTANTS, *B_MUTANTS)), "mutant selection")
    tc = engine(args.arm)
    if args.gate == "G2":
        data = {n: g2(tc, c) for n, c in a_cases(args.arm in ("BH", "EH"), mutant).items()}
    elif args.gate == "G3":
        data = {n: g3(tc, c) for n, c in b_cases(mutant).items()}
    else:
        data = g9(tc, args.size)
    ec.write(args.dest, dict(arm=args.arm, gate=args.gate, mutant=mutant, rows=data,
                             module_sha256=ec.sha(tc._C.__file__),
                             peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))


if __name__ == "__main__":
    main()
