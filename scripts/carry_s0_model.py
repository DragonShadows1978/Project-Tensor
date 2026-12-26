"""CARRY-S0, finite causal selection on captured D128 queries and keys."""

import argparse
import ast
from collections import Counter
from decimal import Decimal, localcontext
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/carry_s0"
TMP = ROOT / "scratch/carry_s0"
PKG = ROOT / "tensor_cuda/tensor_cuda"
TEST = ROOT / "tensor_cuda/tests"
TREE = ROOT.parent
SP = TREE / "tensor_fork_apa_wt_spq3/artifacts/apa_spq3/captures"
MX = TREE / "tensor_fork_apa_wt_mx4cap/artifacts/apa_mx4cap"
INPUT = {"SPQ3": SP, "MX4CAP": MX}
M1, M4 = "Qwen3-1.7B", "Qwen3-4B"
SETS = {
    "sp17": ("SPQ3", M1, 8192, [0, 5, 11, 16, 22, 27]),
    "sp4": ("SPQ3", M4, 8192, [0, 7, 14, 21, 28, 35]),
    "mx17": ("MX4CAP", f"gpu/G2u/{M1}", 32768, [0, 5, 11, 16, 22, 27]),
    "mx4partial": ("MX4CAP", f"gpu/G4u_S32768/{M4}", 32768, [0]),
    "mx4short": ("MX4CAP", f"gpu/G4u_S24576/{M4}", 24576, [0, 7, 14, 21, 28, 35]),
}
F = np.float32
SCALE = F(1 / math.sqrt(128))
PART = 2048
EPS = 0.01
TABLE = ROOT / "artifacts/apa_p1d/packed_e_q_table.json"
MEM_FLOOR_KIB = 12 * 1024**2
LIMIT_BYTES = 3_500_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def available():
    line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    value = int(line.split()[1])
    require(value >= MEM_FLOOR_KIB, f"STOP {line}")
    return value


def guard():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "99", "CUDA_VISIBLE_DEVICES must be 99")
    require(Path(os.environ["TMPDIR"]).resolve() == TMP, "wrong scratch")
    require(sys.dont_write_bytecode and os.getpriority(os.PRIO_PROCESS, 0) == 19, "use nice -n 19 python3 -B")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"set {key}=1")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = min([LIMIT_BYTES] + [x for x in (soft, hard) if x != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return available()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


# NIST FIPS 180-4 (2015), SHA-256. Project-Tensor SPQ3, MX4CAP (2026), BF16 files.
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read(path):
    return json.loads(path.read_text())


def header(path):
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        require(version in ((1, 0), (2, 0)), f"unsupported npy {version}")
        parse = getattr(np.lib.format, f"read_array_header_{version[0]}_0")
        shape, order, dtype = parse(stream)
        need = stream.tell() + math.prod(shape) * dtype.itemsize
    require(need == path.stat().st_size and not dtype.hasobject, f"size or dtype {path}")
    return dict(shape=list(shape), dtype=dtype.str, fortran=order)


def data_dir(code):
    family, directory = SETS[code][:2]
    return INPUT[family] / directory


def load_npy(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


def expand(bits):
    return np.left_shift(bits.astype(np.uint32), 16).view(F)


def inspect_array(array):
    lo, hi = math.inf, -math.inf
    require(array.dtype in (np.uint16, np.int64, np.int32), str(array.dtype))
    for row in ([array] if array.ndim == 1 else array):
        vals = expand(row) if array.dtype == np.uint16 else row
        require(np.isfinite(vals).all(), "nonfinite capture")
        lo, hi = min(lo, float(vals.min())), max(hi, float(vals.max()))
    require((lo != 0 or hi != 0) and lo < hi, f"zero or constant capture {lo} {hi}")
    return dict(min=lo, max=hi, finite=True, nonzero=True, nonconstant=True)


def inventory():
    files, manifests, group = {}, {}, {}
    for name, base in INPUT.items():
        for m in sorted(base.rglob("manifest.json")):
            manifests[m.parent] = read(m)
            files[f"{name}/{m.relative_to(base)}"] = dict(bytes=m.stat().st_size, sha256=sha(m))
        for p in sorted(base.rglob("*.npy")):
            rec = dict(**header(p), bytes=p.stat().st_size, sha256=sha(p))
            manifest = manifests.get(p.parent, {})
            ref = manifest.get("files", {}).get(p.name, {})
            pin = ref.get("sha256")
            if p.name == "token_ids.npy":
                pin = pin or manifest.get("token_ids_sha256")
            rec["manifest_match"] = None if pin is None else rec["sha256"] == pin
            if ref:
                rec["manifest_shape_bytes"] = (ref.get("bytes") == rec["bytes"] and
                                               ref.get("shape") == rec["shape"])
            files[f"{name}/{p.relative_to(base)}"] = rec
    for code, (family, directory, length, layers) in SETS.items():
        available()
        base = data_dir(code)
        model = base.name
        manifest = manifests.get(base)
        if manifest:
            require(manifest["model"] == model and manifest["S"] == length and
                    manifest["layers"] == layers, f"manifest {code}")
        else:
            require(code == "mx4partial", f"missing manifest {code}")
        group[code] = dict(directory=f"{family}/{directory}", model=model,
                           length=length, layers=layers, manifested=bool(manifest))
        for filename in ["token_ids.npy"] + [f"L{i:02d}_{s}.npy" for i in layers for s in "qk"]:
            rec = files[f"{family}/{directory}/{filename}"]
            require(rec["manifest_match"] is not False, f"digest {code}/{filename}")
            if filename.startswith("L"):
                h = 8 if filename.endswith("_k.npy") else (16 if model == M1 else 32)
                require(rec["shape"] == [h, length, 128] and rec["dtype"] == "<u2" and
                        not rec["fortran"], f"geometry {code}/{filename}")
                if manifest:
                    require(rec["manifest_match"] and rec["manifest_shape_bytes"], f"manifest {code}/{filename}")
            rec["checks"] = inspect_array(load_npy(base / filename))
            rec["used_by"] = code
    checks = []
    for left, right in [("sp17", "mx17"), ("sp4", "mx4short"), ("mx4short", "mx4partial"),
                        ("sp4", "mx4partial"), ("mx17", "mx4partial")]:
        n = SETS[left][2]
        a, b = (load_npy(data_dir(x) / "token_ids.npy").ravel() for x in [left, right])
        require(a.size == n and b.size == SETS[right][2], "tokens")
        item = dict(left=left, right=right, length=n, token_ids_equal=bool(np.array_equal(a, b[:n])))
        if data_dir(left).name == data_dir(right).name:
            for s in "qk":
                a, b = (load_npy(data_dir(x) / f"L00_{s}.npy") for x in [left, right])
                item[f"L00_{s}_prefix_mismatches"] = sum(int(np.count_nonzero(x != y[:n])) for x, y in zip(a, b))
        checks.append(item)
    result = dict(roots={k: str(v) for k, v in INPUT.items()}, groups=group, files=files,
                  prefix_checks=checks, manifest_mismatches=[k for k, r in files.items()
                  if r.get("manifest_match") is False or r.get("manifest_shape_bytes") is False],
                  peak_kib=rss())
    write_new(ART / "OPERANDS.json", result)
    print(json.dumps(dict(n_files=len(files), n_used=sum("used_by" in x for x in files.values()),
                          checks=checks, mismatches=result["manifest_mismatches"], peak_kib=rss())))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Project-Tensor SP1/1.1, SP2, PF2 (2026) CPU references. MX4CAP (2026) AST isolation.
def references():
    global ref, split, delta, eq, book, bounds, rotations
    ref = load_module("apa_sp1_reference", TEST / "apa_sp1_reference.py")
    split = load_module("apa_sp1_1_reference", TEST / "apa_sp1_1_reference.py")
    require(split.PART_KEYS == PART, "partition width")
    packed = load_module("carry_packed", PKG / "apa_packed.py")
    margin = packed.PackedRegisteredMargins.load(TABLE)
    eq = margin.lookup(4, 128, "float32", SCALE)
    delta = F(packed.derive_delta(EPS, eq))
    require(eq == 0.8716110587120056 and delta == 6.348392486572266, "margin drift")
    path = PKG / "quant.py"
    names = {"_beta_pdf", "build_codebook", "_rotation"}
    tree = ast.parse(path.read_text())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    env = dict(math=math, np=np, _ROT_CACHE={}, _CODEBOOK_CACHE={})
    exec(compile(tree, str(path), "exec"), env)
    book = env["build_codebook"](128, 4)
    bounds = F(.5) * (book[1:] + book[:-1])
    rotations = np.stack([env["_rotation"](128, h * 1337 + 42) for h in range(8)])


def bits(x):
    return f"0x{int(F(x).view(np.uint32)):08x}"


def raw_digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


# TurboQuant (2025, 2504.19874), APA-SPQ1/PF2 (2026) prepare and packed r2 order.
def rotate(x, rotation):
    out = np.empty_like(x)
    for start in range(0, len(x), 512):
        block = x[start:start + 512]
        out[start:start + len(block)] = split.cuda_bulk(block, rotation, 1, wcoop=False)
    return out


def prepare(k, rotation):
    ss = np.zeros(len(k), F)
    for d in range(128):
        ss += k[:, d] * k[:, d]
    norm = np.sqrt(ss)
    require(np.isfinite(norm).all(), "key norms")
    unit = k / (norm[:, None] + F(1e-12))
    z = rotate(unit, rotation)
    ix = np.searchsorted(bounds, z, side="left").astype(np.uint8)
    packed = ix[:, ::2] | (ix[:, 1::2] << 4)
    decoded = np.empty_like(ix)
    decoded[:, ::2], decoded[:, 1::2] = packed & 15, packed >> 4
    require(np.array_equal(ix, decoded), "nibble order")
    return book[decoded], norm, raw_digest(packed)


# IEEE 754 (2008), Project-Tensor SP1.1 (2026) cuda_bulk on corresponding row pairs.
def pair_scores(q, c, norm, ii, jj):
    acc = np.zeros((len(ii), 32), F)
    for d in range(0, 128, 32):
        acc = split.fma32(q[ii, d:d+32], c[jj, d:d+32], acc)
    for off in (16, 8, 4, 2, 1):
        acc[:, :off] += acc[:, off:2*off]
    return acc[:, 0] * norm[jj] * SCALE


def full_scores(q, c, norm):
    return (split.cuda_bulk(q, c, 1, wcoop=True) * norm) * SCALE


# BLASST (2025, 2512.12087), Flash-Decoding (2023), SP1.1 (2026) inclusive masks.
def masks(scores, limits):
    return (split.partition_mask(scores, delta, lengths=limits),
            ref.prefix_mask(scores, delta, lengths=limits))


# Numerical stability of dot products (2002), adaptive precision predicates (1997).
# Unverified, lead to check "gamma_n dot product", "adaptive precision predicates".
# CARRY-S0 (2026) prefix and threshold candidate filter. No prior art known to me for this pairing.
def filtered(q, c, norm, c64, n64, key_bound, limits, stats):
    q64 = q.astype(np.float64)
    scores = ((q64 @ c64.T) * n64 * float(SCALE)).astype(F)
    magnitude = np.maximum(float(delta), np.linalg.norm(q64, axis=1) * key_bound)
    band = (magnitude * 2.0**-18).astype(F)[:, None]
    require(np.isfinite(scores).all() and np.max(magnitude) < 2.0**30, "score domain")
    local = np.empty_like(scores)
    for j0 in range(0, scores.shape[1], PART):
        sl = slice(j0, j0+PART)
        np.maximum.accumulate(scores[:, sl], axis=1, out=local[:, sl])
    close = np.abs(scores - (local - delta)) <= band
    if scores.shape[1] > PART:
        carry = np.maximum.accumulate(local[:, PART-1::PART], axis=1)
        for i, j0 in enumerate(range(PART, scores.shape[1], PART)):
            sl = slice(j0, j0+PART)
            threshold = np.maximum(local[:, sl], carry[:, i:i+1]) - delta
            close[:, sl] |= np.abs(scores[:, sl] - threshold) <= band
    close &= np.arange(scores.shape[1]) < limits[:, None]
    rows = close.any(axis=1)
    stats["threshold_candidates"] += int(np.count_nonzero(close))
    stats["candidate_rows"] += int(np.count_nonzero(rows))
    if rows.any():
        needed = (scores >= local - band) & rows[:, None]
        needed |= close
        needed &= np.arange(scores.shape[1]) < limits[:, None]
        ii, jj = np.nonzero(needed)
        stats["ordered_pairs"] += len(ii)
        for start in range(0, len(ii), 8192):
            x, y = ii[start:start+8192], jj[start:start+8192]
            exact = pair_scores(q, c, norm, x, y)
            require(np.all(np.abs(scores[x, y] - exact) <= band[x, 0] * F(0.25)), "score bound")
            scores[x, y] = exact
    return masks(scores, limits)


# PX1-R1 (Project-Tensor 2026, ed32d4dba) exact-arithmetic witness.
def witness():
    bulk = np.zeros(2049, F)
    bulk[0] = 3
    p, r = split.partition_mask(bulk, 1), ref.prefix_mask(bulk, 1)
    pp, rr = [np.flatnonzero(v).tolist() for v in (p, r)]
    with localcontext() as ctx:
        ctx.prec = 45
        result = []
        for mask in (p, r):
            term = Decimal(2 if mask[-1] else 0).exp()
            result.append(str(term / (Decimal(3).exp() + 2047 + term)))
    return dict(cite="ed32d4dba:artifacts/px1/LEAK.md:35", position=2048, calls=[[1,2049],[2,2050]],
                visible=2049, delta=1, bulk="3 then 2048 zeros", exact="3, 2047 zeros, 2",
                v="1 only at key 2048", partition_keys=pp, row_keys=rr, xor_keys=np.flatnonzero(p ^ r).tolist(),
                partition_output=result[0], row_output=result[1],
                passed=pp == [0, 2048] and rr == [0] and
                abs(float(result[0]) - .00356189) < 1e-8 and abs(float(result[1]) - .000483539) < 1e-9)


def operands(code, layer, inv):
    result, names = [], {}
    folder = inv["groups"][code]["directory"]
    for role in "qk":
        name = f"L{layer:02d}_{role}.npy"
        path = data_dir(code) / name
        expected = inv["files"][f"{folder}/{name}"]
        require(expected["sha256"] == sha(path), f"changed {path}")
        bits_ = load_npy(path)
        require(inspect_array(bits_) == expected["checks"], f"array {path}")
        names[role] = expected["sha256"]
        result.append(bits_)
    return result[0], result[1], names


def verify_row(q, c, norm, p, r, position, check):
    n = position + 1
    s = full_scores(q, c[:n], norm[:n])
    a, b = masks(s, np.full(len(q), n))
    check["rows"] += len(q)
    check["visible_pairs"] += len(q) * n
    check["partition_xor"] += int(np.count_nonzero(p[:, :n] != a))
    check["row_xor"] += int(np.count_nonzero(r[:, :n] != b))
    check["positions"].append(position)


def key_example(q, c, norm, p, r, pos, kh):
    ix = np.argwhere(p != r)
    if not len(ix):
        return None
    g, j = map(int, ix[0])
    n = j + 1
    s = full_scores(q[g:g+1], c[:n], norm[:n])[0]
    pm, rm = s[j//PART*PART:].max(), s.max()
    require(s[j] >= pm - delta and s[j] < rm - delta, "first difference replay")
    return dict(kv_head=kh, q_head=kh*len(q)+g, position=pos, key=j, bulk=float(s[j]),
                partition_max=float(pm), row_max=float(rm), partition_threshold=float(pm-delta),
                row_threshold=float(rm-delta))


# SPQ4/EB3 (Project-Tensor 2026) headwise decisions and separate KV union.
def one_head(qbits, kbits, kh, n, literal=False):
    group = len(qbits)
    rotation = rotations[kh]
    c, norm, c_hash = prepare(expand(kbits[:n]), rotation)
    q = expand(qbits[:, :n]).transpose(1, 0, 2).reshape(-1, 128)
    qr = rotate(q, rotation)
    require(np.isfinite(qr).all(), "query rotation")
    c64, n64 = c.astype(np.float64), norm.astype(np.float64)
    bound = float(np.max(np.linalg.norm(c64, axis=1) * n64)) * float(SCALE)
    out = np.empty((n, 3*(group+1)), np.int32)
    stats = Counter(ordered_pairs=0, candidate_rows=0, threshold_candidates=0)
    check = dict(rows=0, visible_pairs=0, partition_xor=0, row_xor=0, positions=[])
    audit = {0, 1, 254, 255, 256, 2046, 2047, 2048, 2049, 4095, 4096, n//2+kh, n-1}
    hashes = [hashlib.sha256(), hashlib.sha256()]
    first = None
    step = (4 if literal else 128) // group
    for start in range(0, n, step):
        stop = min(start+step, n)
        tile = qr[start*group:stop*group]
        limits = np.arange(start+1, stop+1).repeat(group)
        if literal:
            p, r = masks(full_scores(tile, c[:stop], norm[:stop]), limits)
        else:
            p, r = filtered(tile, c, norm, c64[:stop], n64[:stop], bound, limits, stats)
        require(not (r & ~p).any(), "row not subset")
        require(not p[np.arange(stop)[None, :] >= limits[:, None]].any(), "causal suffix")
        for digest, data in zip(hashes, (p, r)):
            buf = np.packbits(data, axis=1, bitorder="little")
            digest.update(np.pad(buf, ((0, 0), (0, (n+7)//8 - buf.shape[1]))))
        P, R = (m.reshape(-1, group, stop) for m in (p, r))
        for pos in sorted(i for i in audit if start <= i < stop):
            i = pos - start
            verify_row(tile[i*group:(i+1)*group], c, norm, P[i], R[i], pos, check)
        u, v = P.any(axis=1), R.any(axis=1)
        for a, data in enumerate((u, v, u ^ v)):
            out[start:stop, a] = np.count_nonzero(data, axis=1)
        for a, data in enumerate((P, R, P ^ R)):
            out[start:stop, 3+a::3] = np.count_nonzero(data, axis=2)
        if first is None and np.any(out[start:stop, 5::3]):
            i = int(np.flatnonzero(np.any(out[start:stop, 5::3], axis=1))[0])
            first = key_example(tile[i*group:(i+1)*group], c, norm, P[i], R[i], start+i, kh)
    stats["visible_pairs"] = n*(n+1)//2*group
    require(np.array_equal(out[:, 0::3] - out[:, 1::3], out[:, 2::3]), "XOR counts")
    return out, dict(kv_head=kh, q_heads=list(range(kh*group, (kh+1)*group)), filter=dict(stats),
                     packed_sha256=c_hash, norm_sha256=raw_digest(norm), rotated_query_sha256=raw_digest(qr),
                     partition_mask_sha256=hashes[0].hexdigest(), row_mask_sha256=hashes[1].hexdigest(),
                     direct_check=check, first_difference=first)


def progress_code(code, layer):
    return f"{code}_L{layer:02d}"


def record_path(code, layer, suffix):
    return TMP / (progress_code(code, layer) + suffix)


def inputs_digest():
    paths = [PKG / "quant.py", PKG / "apa_packed.py", TEST / "apa_sp1_reference.py",
             TEST / "apa_sp1_1_reference.py", TABLE, ART / "OPERANDS.json", Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def historical(code, layer, inputs, full):
    if not code.startswith("sp"):
        return None
    file = ROOT / "artifacts/apa_p1pf2/gpu/G2/RESULT.json"
    for record in read(file)["units"]:
        if record["unit"] != f"{data_dir(code).name}:{layer}":
            continue
        scales = record["scale"] == float(SCALE) and record["routes"]["packed"]["delta"] == float(delta)
        pins = all(record["files_sha256"][name] == value for name, value in inputs.items())
        count = record["pf_a1"]["refined_packed"]
        return dict(receipt=str(file.relative_to(ROOT)), sha256=sha(file), unit=record["unit"],
                    matched_inputs=pins, matched_scale_delta=scales, historical_packed=count,
                    measured_packed=full, difference=full-count, passed=pins and scales and full == count)
    return None


def run_layer(code, layer, inv, digests, literal):
    available_kib = available()
    tic = time.monotonic()
    n = SETS[code][2]
    file = record_path(code, layer, ".json")
    counts = record_path(code, layer, ".npy")
    require(not file.exists() and not counts.exists(), f"existing result {code} {layer}")
    q, k, inputs = operands(code, layer, inv)
    group = len(q)//len(k)
    require(len(k) == 8 and group in (2,4) and q.shape[1:] == k.shape[1:] == (n,128), "GQA")
    out = np.empty((len(k), n, 3*(group+1)), np.int32)
    records = []
    for h in range(len(k)):
        t = time.monotonic()
        out[h], info = one_head(q[h*group:(h+1)*group], k[h], h, n, literal)
        info["seconds"] = time.monotonic() - t
        records.append(info)
        print(progress_code(code, layer), h, f"{info['seconds']:.2f} s", "rss KiB", rss(),
              "row", int(out[h,:,4::3].sum()), "different", int(np.count_nonzero(out[h, PART:, 5::3])),
              flush=True)
    with counts.open("xb") as f:
        np.save(f, out, allow_pickle=False)
    check = early(out)
    hist = historical(code, layer, inputs, int(out[:, :, 4::3].sum()))
    ok = (check["passed"] and all(r["direct_check"]["partition_xor"] == r["direct_check"]["row_xor"] == 0
                                 for r in records))
    meta = dict(code=code, model=data_dir(code).name, length=n, layer=layer, group=group, input_sha256=inputs,
                source_sha256=digests, counts_sha256=sha(counts), literal=literal, heads=records,
                historical_g2=hist, self_check=check, reference_checks_passed=ok,
                available_kib=available_kib, peak_kib=rss(), seconds=time.monotonic()-tic)
    write_new(file, meta)
    print(progress_code(code, layer), json.dumps(dict(early=check, historical=hist,
          summary=summary(out), peak_kib=rss(), elapsed=meta["seconds"])), flush=True)
    require(ok, f"reference failure {file}")


def early(out):
    z = out[:, :PART, :]
    entries, positions, width = z.shape
    heads = entries * (width//3 - 1)
    return dict(visible_min=1, visible_max=PART, q_rows=positions*heads,
                kv_rows=positions*entries, valid_pairs=positions*(positions+1)//2*heads,
                partition=int(z[:, :, 3::3].sum()), row=int(z[:, :, 4::3].sum()),
                changed_q_rows=int(np.count_nonzero(z[:, :, 5::3])), changed_kv_unions=int(np.count_nonzero(z[:, :, 2])),
                xor_keys=int(z[:, :, 5::3].sum()), passed=bool(positions == PART and not z[:, :, 2::3].any()))


# Empirical inverse CDF (NumPy 2020, quantile type 1, 1996). CARRY-S0 pooled counts.
def metrics(triples):
    a = triples.reshape(-1, 3)
    count = len(a)
    changes = int(np.count_nonzero(a[:, 2]))
    p, r, x = map(int, a.sum(axis=0, dtype=np.int64))
    require(p-r == x and r >= count, "mask totals")
    return dict(n=count, changed=changes, fraction=changes / count, partition_sum=p, row_sum=r,
                xor_sum=x, partition_mean=p/count, row_mean=r/count, xor_mean=x/count,
                xor_p95=int(np.quantile(a[:, 2], .95, method="inverted_cdf")), xor_max=int(a[:, 2].max()))


def summary(out):
    z = out[:, PART:, :]
    qchanges = z[:, :, 5::3] > 0
    changed_kv = qchanges.any(axis=-1)
    global_changed = changed_kv.any(axis=0)
    return dict(q=metrics(z[:, :, 3:]), kv_union=metrics(z[:, :, :3]),
                kv_any=dict(n=changed_kv.size, changed=int(changed_kv.sum()), fraction=float(changed_kv.mean())),
                position_any=dict(n=global_changed.size, changed=int(global_changed.sum()),
                                  fraction=float(global_changed.mean())))


def collect(code, layer, digests):
    meta = read(record_path(code, layer, ".json"))
    file = record_path(code, layer, ".npy")
    require(meta["source_sha256"] == digests and sha(file) == meta["counts_sha256"], f"receipt drift {code} {layer}")
    out = load_npy(file)
    require(out.shape == (8, SETS[code][2], 3*(meta["group"]+1)), "shape drift")
    require(early(out) == meta["self_check"], "early drift")
    meta["post"] = summary(out)
    for h, entry in enumerate(meta["heads"]):
        entry["post"] = summary(out[h:h+1])
    return meta, out


def pooled_early(items):
    fields = ("q_rows", "kv_rows", "valid_pairs", "partition", "row", "changed_q_rows",
              "changed_kv_unions", "xor_keys")
    return dict(visible_min=1, visible_max=PART, passed=all(x["passed"] for x in items),
                **{k: sum(x[k] for x in items) for k in fields})


def main_report(digests):
    meta, short, hist = [], [], []
    totals, direct = Counter(), Counter()
    groups = {}
    by_layer = {}
    for code, (_, _, size, layers) in SETS.items():
        chunks = []
        for layer in layers:
            item, out = collect(code, layer, digests)
            by_layer[progress_code(code, layer)] = item["post"]
            chunks.append(out[:, PART:, :])
            short.append(item["self_check"])
            if item["historical_g2"]:
                hist.append(item["historical_g2"])
            for h in item["heads"]:
                totals.update(h["filter"])
                direct.update({k: v for k,v in h["direct_check"].items() if k != "positions"})
            meta.append(item)
        merged = np.concatenate(chunks)
        groups[code] = dict(model=data_dir(code).name, length=size, layers=layers,
                            q=metrics(merged[:,:,3:]), kv_union=metrics(merged[:,:,:3]))
    p = witness()
    control = read(ART / "REFERENCE_CHECK.json")
    ok = (all(x["reference_checks_passed"] for x in meta) and p["passed"] and control["passed"]
          and all(x["passed"] for x in hist) and len(hist) == 4)
    return dict(order="CARRY-S0", base="0e3fecfe0", evidence="CPU NumPy model, no device execution",
                scope="Ordered packed TQ4 r2 vs PF2. Same finite q,k and causal prefix. No quality or speed inference.",
                python=sys.version.split()[0], numpy=np.__version__, inputs=digests, epsilon=EPS, e_q=eq,
                delta=float(delta), delta_f32_bits=bits(delta), scale=float(SCALE), scale_f32_bits=bits(SCALE),
                keys_per_partition=PART, codebook_sha256=raw_digest(book), rotation_sha256=raw_digest(rotations),
                boundaries_sha256=raw_digest(bounds), rotations_seeds=[h*1337+42 for h in range(8)],
                references=["tensor_cuda/tensor_cuda/quant.py:24-75", "tensor_cuda/tensor_cuda/apa_packed.py:64-70,136-157,440-456,521-549",
                            "tensor_cuda/tests/apa_sp1_1_reference.py:9-16,56-82", "tensor_cuda/tests/apa_sp1_reference.py:29-34",
                            "tensor_cuda/src/apa_spo/packed.cuh:8-22,117-128,154-182,213-220",
                            "tensor_cuda/src/apa_spo/packed_prefill.cuh:55-71,110-133", "scripts/apa_p1pf2_gpu.py:50"],
                positions="Zero-based p. Visible keys 0..p. Post statistics and rows only p>=2048. S<=2048 self_check separately.",
                terminology={"q":"An individual query head at p. Actual selector and ordered r2 refine work.",
                             "kv_union":"Set union across GQA query heads of one KV at p. Counts unique selected keys.",
                             "kv_any":"At least one query mask changed in a KV group, even if the union did not.",
                             "position_any":"At least one query mask changed at p across heads in the indicated scope.",
                             "xor":"Cardinality of literal Boolean symmetric difference. Row subset also checked.",
                             "p95":"Nearest rank, ceil(0.95 n), unconditional including zeros.",
                             "mask_hash":"Per KV, positions 0..N-1 then q heads ascending, little-bit pack over N keys, zero causal suffix.",
                             "filter":"FP64 score screening plus ordered replay of possible maxima and threshold candidates. DESIGN.md.",
                             "direct_check":"Full CPU reference lane scores of audited rows before comparing both masks."},
                schema="Each block row = [p, union_P, union_R, union_xor, then P,R,xor for each q_head in listed order]. P partition, R row.",
                reference_check=dict(path="artifacts/carry_s0/REFERENCE_CHECK.json", sha256=sha(ART/"REFERENCE_CHECK.json"),
                                     passed=control["passed"]), self_check=pooled_early(short), px1=p,
                filter_totals=dict(totals), direct_check=dict(direct), historical_g2=hist,
                passed=ok, layers=len(meta), groups=groups, by_layer=by_layer,
                max_layer_peak_kib=max(x["peak_kib"] for x in meta), minimum_pre_layer_available_kib=min(x["available_kib"] for x in meta),
                elapsed_layer_seconds=sum(x["seconds"] for x in meta), layer_meta=meta)


def emit(digests):
    report = main_report(digests)
    file = ART / "CPU_MODEL.json"
    with file.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, allow_nan=False, indent=2)[:-2])
        stream.write(',\n  "blocks": [\n')
        first = True
        for item in report["layer_meta"]:
            code, layer = item["code"], item["layer"]
            out = load_npy(record_path(code, layer, ".npy"))
            for h, entry in enumerate(item["heads"]):
                if not first:
                    stream.write(',\n')
                first = False
                group = dict(code=code, model=item["model"], length=item["length"], layer=layer,
                             kv_head=h, q_heads=entry["q_heads"], n=len(out[h])-PART)
                stream.write(json.dumps(group)[:-1] + ', "rows": [\n')
                for i in range(PART, len(out[h])):
                    if i > PART:
                        stream.write(',\n')
                    stream.write(json.dumps([i] + out[h, i].tolist(), separators=(',', ':')))
                stream.write('\n]}')
        stream.write('\n  ]\n}\n')
    print(json.dumps({key: value for key,value in report.items() if key not in ("layer_meta", "by_layer")}))
    print(file.name, file.stat().st_size, sha(file), "peak_kib", rss())
    require(report["passed"], "check CPU_MODEL.json")



def reference_check(inv):
    record = dict(available_kib=available(), px1=witness(), eq=eq, delta=float(delta), scale=float(SCALE), rows=[])
    for code, layer, kh, n in [("sp17", 11, 2, 2051), ("sp4", 0, 6, 2051)]:
        available()
        q, k, pins = operands(code, layer, inv)
        g = len(q)//len(k)
        results = []
        for mode in [False, True]:
            tic = time.monotonic()
            counts, row = one_head(q[kh*g:(kh+1)*g], k[kh], kh, n, literal=mode)
            row.update(literal=mode, seconds=time.monotonic()-tic)
            results.append((counts, row))
        same = np.array_equal(results[0][0], results[1][0]) and all(
            results[0][1][key] == results[1][1][key] for key in ("partition_mask_sha256", "row_mask_sha256"))
        record["rows"].append(dict(code=code, layer=layer, kh=kh, n=n, sha256=pins,
                                   results=[r[1] for r in results], identical=same))
    record["peak_kib"] = rss()
    record["passed"] = all(x["identical"] for x in record["rows"]) and record["px1"]["passed"]
    write_new(ART / "REFERENCE_CHECK.json", record)
    print(json.dumps(record))
    require(record["passed"], "reference check")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["inventory", "reference", "score", "report"])
    parser.add_argument("--set", dest="code", choices=SETS)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--literal", action="store_true")
    args = parser.parse_args()
    print("MemAvailable KiB", guard(), flush=True)
    if args.action == "inventory":
        inventory()
        return
    references()
    digests = inputs_digest()
    if args.action == "report":
        emit(digests)
        return
    inv = read(ART / "OPERANDS.json")
    if args.action == "reference":
        reference_check(inv)
        return
    require(args.code is not None, "choose one set")
    for layer in args.layers or SETS[args.code][3]:
        require(layer in SETS[args.code][3], f"layer {layer}")
        run_layer(args.code, layer, inv, digests, args.literal)


if __name__ == "__main__":
    main()
