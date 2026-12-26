"""CARRY-I1 K4/K5/K8 operand construction, device calls and row checks."""
# Project-Tensor (2026) PF2 scripts/apa_pf2f1_reference.py:238-246,320-343,
# PX1 and CARRY-S0 for causal slices, raw diagnostics and witnesses.
# Thinking Machines Lab (2025) batch invariance, BLASST (2025, arXiv 2512.12087)
# inclusive threshold, Flash-Decoding (2023) split KV, NumPy (2020) unsigned views.
# External sources unverified — lead to check. Local paired arms and mass control.
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tensor_cuda/tests"))
from carry_i1_reference import CHUNK, VISIBLE, refine_mask


SELECTOR = "TC_APA_SP_CARRY"
RULES = {"A": "split", "B": "row", "C": "partition"}
SPLITS = ("decode", "first", "last")
FAULTS = {"mB1": "lane", "mC1": "lane", "mC2": "lane", "mC3": "seq", "mC4": "mass"}
UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
BACKEND = "spq4_packed_r2_tq4_partition"
EQ = {64: 1.010646104812622, 128: 0.8716110587120056}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def case(n, d, g, vd, sinks, kind="seeded"):
    kv = 2 if kind == "mass" else 1
    order = "seq" if d == 64 and (g in (4, 8) or max(d, vd) <= 64) else "lane"
    key = f"{kind}_n{n}_d{d}_g{g}_v{vd}_s{int(sinks)}"
    return dict(id=key, kind=kind, n=n, D=d, VD=vd, KV=kv, H=g*kv, G=g, sinks=sinks, order=order,
                epsilon=1.0 if kind == "px1" else .01, causal=True,
                calls={"decode": [1, n], "first": [2, n + 1], "last": [CHUNK, n]})


def batches():
    out = {}
    for n in VISIBLE:
        out[f"K45_{n}"] = [case(n, d, g, vd, s)
                           for d, g, vd, s in itertools.product((64, 128), (1, 2, 4, 8), (64, 128), (False, True))]
    special = dict(px1=case(2049, 64, 1, 64, False, "px1"),
                   mass=case(4096, 64, 1, 64, False, "mass"),
                   seq=case(2049, 64, 1, 64, True, "seq"),
                   lane=case(2049, 128, 2, 128, False, "lane"))
    out["K45_witness"] = list(special.values())
    for mutant, name in FAULTS.items():
        out["K8_" + mutant] = [special[name]]
    return out


def operands(c):
    n, d, vd, kv, h = (c[k] for k in ("n", "D", "VD", "KV", "H"))
    rng = np.random.default_rng([20261226, n, d, vd, kv, h])
    q = rng.standard_normal((1, h, CHUNK + 1, d), dtype=np.float32) * 3
    k = rng.standard_normal((1, kv, n + 1, d), dtype=np.float32)
    v = rng.standard_normal((1, kv, n + 1, vd), dtype=np.float32)
    sinks = np.linspace(-1, 1, h, dtype=np.float32) if c["sinks"] else None
    if c["kind"] == "seeded":
        q[..., 0] = 14
        k[:, :, :2] = 0
        k[:, :, 0, 0] = 12
        k[:, :, 1, 0] = -12
        k[:, :, 2048::2048] = 0
        k[:, :, n, 0] = 32
    else:
        q.fill(0)
        q[..., 0] = 8
        k.fill(0)
        if c["kind"] == "mass":
            k[:, :, :2048, 0] = 1
            k[:, :, 2049:, 0] = -32
            v[:, 0, :2048] = 1
            v[:, 0, 2048:] = 0
        elif c["kind"] == "px1":
            k[:, :, 0, 0] = 3
            v.fill(0)
            v[:, :, 2048, 0] = 1
            v[:, :, 0, 1] = 1
        else:
            k[:, :, :2, 0] = 32
    return q, k, v, sinks


def slices(c, data):
    q, k, v, sinks = data
    for split, (length, keys) in c["calls"].items():
        start = {"decode": CHUNK-1, "first": CHUNK-1, "last": 0}[split]
        parts = (q[:, :, start:start+length], k[:, :, :keys], v[:, :, :keys], sinks)
        yield split, tuple(None if a is None else np.ascontiguousarray(a) for a in parts)


def raw_px1(data):
    q, k, v, sinks = data
    k = k.copy()
    k[:, :, 2048, 0] = 2
    n = k.shape[2]
    codes = np.full((1, 1, n, 32), 0x88, np.uint8)
    codes[0, 0, 0, 0] = 0x89
    norms = k[..., 0].copy()
    rotation = np.eye(64, dtype=np.float32)[None]
    table = np.arange(-8, 8, dtype=np.float32)
    return (q, k, v, sinks), (codes, norms, rotation, table)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def first_diff(a, b):
    require(a.dtype == b.dtype and a.shape == b.shape and a.size,
            f"shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    dt = UINT[a.itemsize]
    indices = np.flatnonzero(a.view(dt) != b.view(dt))
    if not len(indices):
        return None
    row, key = divmod(int(indices[0]), a.shape[-1])
    return dict(row=row, key=key, left=int(a.view(dt).flat[indices[0]]),
                right=int(b.view(dt).flat[indices[0]]))


def equal(a, b, label):
    diff = first_diff(a, b)
    require(diff is None, f"{label} first difference {diff}")


def informative(c, split, out, mask, label):
    length, keys = c["calls"][split]
    head = (1, c["H"], length)
    require(out.shape == (*head, c["VD"]) and out.dtype == np.float32 and out.size, f"{label} output geometry")
    require(np.isfinite(out).all() and np.any(out != out.flat[0]), f"{label} invalid or constant output")
    require(mask.shape == (*head, keys) and mask.dtype == np.uint8 and mask.size, f"{label} mask geometry")
    require(np.all(mask <= 1), f"{label} nonbinary mask")
    counts = []
    for row, bits in enumerate(mask.reshape(-1, keys)):
        n = keys - length + row % length + 1
        pop = int(bits[:n].sum())
        if bits[n:].any():
            bad = n + int(np.flatnonzero(bits[n:])[0])
            raise AssertionError(f"{label} causal tail row={row} key={bad}")
        require(0 < pop < n, f"{label} vacuous mask row={row} selected={pop} visible={n}")
        counts.append(pop)
    return counts


def target(mask, split, n):
    return mask[:, :, -1 if split == "last" else 0, :n]


def route(c, split, rule, delta):
    length = c["calls"][split][0]
    if length == 1:
        backend = "spq4_packed_r2_tq4_row" if rule == "row" else BACKEND
    else:
        backend = "spq_packed_prefill_tq4_partition" if rule == "partition" else "spq_packed_prefill_tq4_row"
    return dict(storage="packed", backend=backend, l=length, delta=delta, e_q=EQ[c["D"]], fallback_reason=None)


def set_rule(arm):
    if arm == "A":
        os.environ.pop(SELECTOR, None)
    else:
        os.environ[SELECTOR] = RULES[arm]


def data_to_device(tc, data):
    return tuple(None if a is None else tc.tensor(a, device="cuda", dtype=str(a.dtype)) for a in data)


def outputs(result):
    return tuple(x.numpy() for x in result)


def compute(tc, margins, c, build, fault):
    data = operands(c)
    scale = float(np.float32(1 / math.sqrt(c["D"])))
    delta = tc.apa_packed.derive_delta(c["epsilon"], EQ[c["D"]])
    arrays, routes, quant, packed, invalid = {}, {}, {}, {}, []
    order = ("A",) if build == "B" else ("A", "B", "C")
    if fault:
        order = ("B",) if fault == "mB1" else ("C",)
    for idx, (split, host) in enumerate(slices(c, data)):
        set_rule("A")
        q, k, v, sinks = data_to_device(tc, host)
        keys = tc.quantize_sp2_keys(k, 4)
        quant[split] = tc.apa_packed.last_route("quantize")
        require(quant[split] == dict(storage="packed", backend=BACKEND, source="default", fallback_reason=None,
                                     bulk_bits=4), f"{build} quantize {quant[split]}")
        store = keys._packed_tuple()
        buffers = tuple(t.numpy() for t in store)
        prefix = (buffers[0][:, :, :c["n"]], buffers[1][:, :, :c["n"]], *buffers[2:])
        if idx == 0:
            initial = prefix
        for a, b in zip(prefix, initial, strict=True):
            equal(a, b, f"{build} {split} packed prefix")
        packed[split] = [digest(a) for a in prefix]
        args = (q, k, v, store, scale, delta, True, sinks)
        if build == "H":
            for mode in ("row", "partition"):
                key = mode + "_" + split
                api = tc._spo2.packed_run if split == "decode" else tc._spo2.packed_prefill
                dumped = api(*args, True, fmt="tq4", carry=mode, dump=True)
                arrays[key+"_out"], arrays[key+"_mask"], arrays[key+"_bulk"] = outputs(dumped[:3])
            continue
        for arm in order[idx:] + order[:idx]:
            set_rule(arm)
            key = arm + "_" + split
            kwargs = dict(bulk_bits=4, margins=margins, is_causal=True, sinks=sinks)
            result = tc.apa_selective_attention_sp(q, k, keys, v, scale, c["epsilon"], diagnostics=True, **kwargs)
            arrays[key+"_out"], arrays[key+"_mask"] = outputs(result)
            routes[key] = tc.apa_packed.last_route()
            require(routes[key] == route(c, split, RULES[arm], delta), f"{build} {key} route {routes[key]}")
            if not fault:
                plain = tc.apa_selective_attention_sp(q, k, keys, v, scale, c["epsilon"], **kwargs)
                arrays[key+"_plain"] = plain.numpy()
                require(tc.apa_packed.last_route() == routes[key], f"{key} diagnostics route")
        set_rule("A")
        if not fault:
            key = "raw_" + split
            arrays[key+"_out"], arrays[key+"_mask"] = outputs(tc._spo2.packed_prefill(*args, True, fmt="tq4"))
            arrays[key+"_plain"] = tc._spo2.packed_prefill(*args, False, fmt="tq4").numpy()
            if build == "E" and split == "first" and c["kind"] == "px1":
                for bad in ("", "split", "ROW", " partition"):
                    try:
                        tc._spo2.packed_prefill(*args, True, fmt="tq4", carry=bad)
                    except ValueError as exc:
                        require("carry" in str(exc) and "partition" in str(exc) and "row" in str(exc), str(exc))
                        invalid.append(bad)
                    else:
                        raise AssertionError(f"native carry accepted {bad!r}")
    if c["kind"] == "px1":
        for split, host in slices(c, data):
            exact, table = raw_px1(host)
            q, k, v, sinks = data_to_device(tc, exact)
            args = (q, k, v, data_to_device(tc, table), scale, 1.0, True, sinks, True)
            api = tc._spo2.packed_run if split == "decode" else tc._spo2.packed_prefill
            key = "px1_" + split
            raw = api(*args, fmt="tq4", dump=True) if build == "H" else api(*args, fmt="tq4")
            arrays[key+"_out"], arrays[key+"_mask"] = outputs(raw[:2])
            if build == "H":
                arrays[key+"_bulk"] = raw[2].numpy()
    arrays["meta"] = np.array(json.dumps(dict(delta=delta, routes=routes, quant=quant, packed=packed, invalid=invalid,
                                               inputs=[digest(x) for x in data if x is not None]), sort_keys=True))
    return arrays


def bulk_check(c, split, data, key, mode, delta):
    bulk = data[key + "_bulk"]
    mask = data[key + "_mask"]
    length, keys = c["calls"][split]
    valid = np.arange(keys) < np.arange(keys-length+1, keys+1)[:, None]
    require(bulk.dtype == np.float32 and bulk.shape == mask.shape, f"{key} bulk geometry")
    require(np.isfinite(bulk[..., valid]).all() and np.isnan(bulk[..., ~valid]).all(), f"{key} bulk domain")
    want = refine_mask(bulk, delta, mode).astype(np.uint8)
    equal(mask, want, key + " oracle")
    return int(valid.sum()) * c["H"]


def px1_check(c, packs):
    samples = {}
    for build, data in packs.items():
        for split in SPLITS:
            key = "px1_" + split
            out, mask = data[key+"_out"], data[key+"_mask"]
            informative(c, split, out, mask, build+" "+key)
            bits = target(mask, split, c["n"])
            indices = np.flatnonzero(bits).tolist()
            require(indices == ([0, 2048] if split == "decode" else [0]), f"raw {key} {indices[:4]}")
            if build == "H":
                bulk_check(c, split, data, key, "split", 1.0)
                scores = target(data[key+"_bulk"], split, c["n"])
                require(scores.flat[0] == 3 and not np.count_nonzero(scores[..., 1:]), f"{key} bulk fixture")
            else:
                for field in ("_out", "_mask"):
                    equal(data[key+field], packs["E"][key+field], f"{build} raw PX1 {key}{field}")
        samples[build] = [float(data["px1_"+s+"_out"][0, 0, -1 if s == "last" else 0, 0]) for s in SPLITS]
        require(samples[build][0] > samples[build][1] > 0, f"raw PX1 value {samples[build]}")
    return samples


def checked_arrays(c, packs):
    populations = {}
    for build, data in packs.items():
        for field in sorted(k for k in data if k.endswith("_mask")):
            key = field[:-5]
            split = key.rsplit("_", 1)[1]
            label = f"{c['id']} {build} {key}"
            mask, out = data[field], data[key+"_out"]
            counts = informative(c, split, out, mask, label)
            populations[build+"_"+key] = [len(counts), min(counts), max(counts), sum(counts)]
            if key+"_plain" in data:
                plain = data[key+"_plain"]
                require(plain.dtype == np.float32 and plain.size and np.isfinite(plain).all()
                        and np.any(plain != plain.flat[0]), f"{label} invalid plain output")
                equal(out, plain, label + " diagnostics on/off")
    return populations


def fault_check(c, mutant, e, m):
    arm = "B" if mutant == "mB1" else "C"
    label = mutant + "_" + arm
    target_split = "last" if mutant == "mC2" else "first"
    n = c["n"]
    if mutant == "mC4":
        for split in SPLITS:
            key = "C_" + split + "_mask"
            equal(e[key], m[key], label + " " + key)
        clean, changed = (v["C_first_out"][0, 0, 0] for v in (e, m))
        require(np.all(clean >= .5) and np.all(changed < .5),
                f"mC4 measured limit E_min={clean.min()} mutant_max={changed.max()}")
        return dict(id=mutant, arm=arm, split="first", p=n-1, e_min=float(clean.min()),
                    mutant_max=float(changed.max()), killed=True)
    baseline = arm + "_decode_mask"
    check = arm + "_" + target_split + "_mask"
    if mutant == "mB1":
        equal(e[check], m[check], label + " unchanged prefill")
    else:
        equal(e[baseline], m[baseline], label + " unchanged decode")
    differences = {}
    for split in ("first", "last"):
        left = target(m[baseline], "decode", n)
        right = target(m[arm+"_"+split+"_mask"], split, n)
        differences[split] = first_diff(left, right)
    first = differences[target_split]
    expected = n-CHUNK if mutant == "mC2" else 2048
    require(first and first["key"] == expected, f"{label} named split did not kill {differences}")
    if mutant == "mC2":
        require(differences["first"] is None, f"{label} first control")
    if mutant == "mB1":
        require(differences["last"] is not None, f"{label} last control")
    if mutant == "mC3":
        require(c["order"] == "seq", "mC3 sequential launcher")
    return dict(id=mutant, arm=arm, split=target_split, p=n-1, differences=differences, killed=True)


def judge(c, packs, mutant=None):
    meta = {b: json.loads(str(v["meta"])) for b, v in packs.items()}
    e, hooks = packs["E"], packs["H"]
    n = c["n"]
    pops = checked_arrays(c, packs)
    for build, desc in meta.items():
        for key in ("delta", "quant", "packed", "inputs"):
            require(desc[key] == meta["E"][key], f"{build} {key} differs")
        if build in ("B", "M"):
            for key, record in desc["routes"].items():
                require(record == meta["E"]["routes"][key], f"{build} route {key}")
    checks = {"K5_B_E": 0, "K5_raw": 0, "silent_M_E": 0, "oracle_bits": 0,
              "split_B": 0, "split_C": 0, "short_A": 0, "hook_bulk": 0}
    for build in ("B", "M"):
        for key, a in packs[build].items():
            if key == "meta":
                continue
            equal(a, e[key], f"{build} E {key}")
            kind = "silent_M_E" if build == "M" else ("K5_raw" if key.startswith("raw_") else "K5_B_E")
            checks[kind] += a.size
    for split in SPLITS:
        suffix = "_" + split + "_mask"
        for mode in ("row", "partition"):
            hook_key = mode + "_" + split
            checks["oracle_bits"] += bulk_check(c, split, hooks, hook_key, mode, meta["E"]["delta"])
        for arm in RULES:
            local = arm == "C" or (arm == "A" and split == "decode")
            mode = "partition" if local else "row"
            equal(e[arm+suffix], hooks[mode+suffix], f"{arm} {split} device vs hook oracle")
        equal(e["raw"+suffix], hooks["row"+suffix], f"raw default {split} hook oracle")
        if split != "decode":
            for field in ("out", "mask", "plain"):
                equal(e[f"raw_{split}_{field}"], e[f"A_{split}_{field}"], f"{split} public raw default {field}")
    for mode in ("row", "partition"):
        for split in ("first", "last"):
            x = target(hooks[mode+"_decode_bulk"], "decode", n)
            y = target(hooks[mode+"_"+split+"_bulk"], split, n)
            equal(x, y, f"{mode} {split} valid bulk")
            checks["hook_bulk"] += x.size
    for arm in RULES:
        if arm == "A" and n > 2048:
            continue
        x = target(e[arm+"_decode_mask"], "decode", n)
        for split in ("first", "last"):
            y = target(e[arm+"_"+split+"_mask"], split, n)
            equal(x, y, f"{arm} decode vs {split}")
            checks["short_A" if arm == "A" else "split_"+arm] += x.size
    result = dict(case=c, checks=checks, populations=pops, delta=meta["E"]["delta"],
                  routes=meta["E"]["routes"], quant=meta["E"]["quant"],
                  input_sha256=meta["E"]["inputs"], prefix_sha256=meta["E"]["packed"]["decode"],
                  masks={k: digest(v) for k, v in e.items() if k.endswith("_mask")})
    if c["kind"] == "px1":
        result["raw_px1"] = px1_check(c, packs)
        result["invalid_native"] = meta["E"]["invalid"]
        require(result["invalid_native"] == ["", "split", "ROW", " partition"], "native controls")
        result["split_A"] = {}
        x = target(e["A_decode_mask"], "decode", n)
        for split in ("first", "last"):
            y = target(e["A_"+split+"_mask"], split, n)
            diff = first_diff(x, y)
            require(diff == dict(row=0, key=2048, left=1, right=0), f"public PX1 {split} {diff}")
            result["split_A"][split] = diff
    if c["kind"] == "mass":
        minimum = float(e["C_first_out"][0, 0, 0].min())
        require(minimum >= .5, f"mass control {minimum}")
        result["mass_minimum"] = minimum
    if mutant:
        result["fault"] = fault_check(c, mutant, e, packs["active"])
    return result
