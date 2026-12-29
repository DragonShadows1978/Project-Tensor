"""CARRY-S0 exhaustive ordered NumPy replay of CPU_MODEL.json."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
from pathlib import Path
import time

import numpy as np

import carry_s0_model as m
import carry_s0_verify as v


M, N = 64, 128
CPU = m.ART / "CPU_MODEL.json"
FILE = m.ART / "ORDERED_REPLAY.json"
PINS = ("packed_sha256", "norm_sha256", "rotated_query_sha256", "partition_mask_sha256", "row_mask_sha256")


# TurboQuant (2025), Project-Tensor SPQ1 and PF2 (2026) prepare, strict cut points and code order.
def prepare(k, rot):
    ss = np.zeros(len(k), np.float32)
    for col in k.T:
        np.add(ss, np.multiply(col, col), out=ss)
    n = np.sqrt(ss)
    z = m.rotate(k / (n + m.F(1e-12))[:, None], rot)
    idx = np.zeros(z.shape, np.uint8)
    for edge in m.bounds:
        idx += z > edge
    codes = idx[:, 0::2] + 16 * idx[:, 1::2]
    return m.book[idx], n, m.raw_digest(codes)


# Project-Tensor SP1.1 (2026) fma32 and cuda_bulk. NumPy (2020), IEEE 754 (2008).
# GotoBLAS matrix multiplication (2008) packing and cache blocking. CARRY-S0 lane layout.
def layout(z):
    return z.T.reshape(4, 32, -1).astype(np.float64, order="C")


def scores(x, k, norm, work, acc):
    out = np.empty((M, len(norm)), m.F)
    for j in range(0, len(norm), N):
        y = k[:, :, None, j:j+N]
        acc.fill(0)
        for i in range(4):
            np.multiply(x[i], y[i], out=work)
            np.add(work, acc, out=acc, dtype=np.float64)
        for off in (16, 8, 4, 2, 1):
            acc[:off] += acc[off:2*off]
        out[:, j:j+N] = (acc[0] * norm[j:j+N]) * m.SCALE
    return out


# BLASST (2025, 2512.12087), Flash-Decoding (2023), APA-SP1/1.1 (2026) inclusive prefix.
def select(b, valid, reset, ties, p0, kh, g):
    h, w = b.shape
    if reset:
        t = np.empty_like(b)
        for j in range(0, w, 2048):
            sl = slice(j, j+2048)
            np.maximum.accumulate(b[:, sl], axis=1, out=t[:, sl])
    else:
        t = np.maximum.accumulate(b, axis=1)
    t -= m.delta
    equal = (b == t) & valid
    n = int(np.count_nonzero(equal))
    if n:
        phase = "early" if p0 < 2048 else "post"
        ties[phase] += n
        if phase + "_example" not in ties:
            i, j = map(int, np.unravel_index(np.argmax(equal), (h, w)))
            ties[phase + "_example"] = dict(position=p0+i//g, key=j, q_head=kh*g+i%g,
                                             bulk=float(b[i,j]), threshold=float(t[i,j]))
    return (b >= t) & valid


# SPQ4 (2026) GQA grouping, NIST FIPS 180-4 (2015) SHA-256. CARRY-S0 (2026) receipt layout.
def replay(qbits, kbits, kh, claim):
    started = time.monotonic()
    n, g = len(kbits), len(qbits)
    m.require(n % N == 0 and n*g % M == 0 and M % g == 0, "tiles")
    rot = m.rotations[kh]
    c, norm, codes = prepare(m.expand(kbits), rot)
    q = m.rotate(m.expand(qbits).transpose(1, 0, 2).reshape(-1, 128), rot)
    m.require(np.isfinite(q).all() and np.isfinite(norm).all(), "operands")
    hashes = [hashlib.sha256(), hashlib.sha256()]
    ties = [dict(early=0, post=0), dict(early=0, post=0)]
    counts = np.empty((n, 3*(g+1)), np.int32)
    work = np.empty((32, M, N), np.float64)
    acc = np.empty(work.shape, m.F)
    k = layout(c)
    columns = np.arange(n)
    step = M // g
    audit = {0, 1, 254, 255, 256, n-1, n//2 + kh}
    audit.update(j+i for j in range(2048, n, 2048) for i in (-1, 0, 1))
    tested = wrong = invalid = early = 0
    for pos in range(0, n, step):
        end = pos+step
        stop = ((end+N-1)//N)*N
        b = scores(layout(q[g*pos:g*end])[:, :, :, None], k, norm[:stop], work, acc)
        m.require(np.isfinite(b).all(), "nonfinite score")
        for p in (p for p in audit if pos <= p < end):
            direct = m.full_scores(q[p*g:(p+1)*g], c[:p+1], norm[:p+1])
            tiled = b[(p-pos)*g:(p-pos+1)*g,:p+1]
            wrong += int(np.count_nonzero(direct.view("u4") != tiled.view("u4")))
            tested += direct.size
        valid = columns[None, :stop] <= np.arange(pos, end).repeat(g)[:, None]
        p = select(b, valid, True, ties[0], pos, kh, g)
        r = select(b, valid, False, ties[1], pos, kh, g)
        invalid += int(np.count_nonzero(r & ~p))
        if pos < 2048:
            early += int(np.count_nonzero(p ^ r))
        for mask, digest in zip((p, r), hashes):
            pack = np.zeros((M,n//8), np.uint8)
            pack[:, :stop//8] = np.packbits(mask, axis=1, bitorder="little")
            digest.update(pack)
        a = p.reshape(step,g,stop)
        b_ = r.reshape(step,g,stop)
        u, v_ = a.any(axis=1), b_.any(axis=1)
        for t, (union, member) in enumerate(((u,a),(v_,b_),(u^v_,a^b_))):
            counts[pos:end, t] = union.sum(axis=-1)
            counts[pos:end, 3+t::3] = member.sum(axis=-1)
    pins = dict(zip(PINS, [codes, m.raw_digest(norm), m.raw_digest(q), *(h.hexdigest() for h in hashes)]))
    matches = {name:pins[name] == claim[name] for name in PINS}
    ok = all(matches.values()) and not (invalid or wrong or early)
    record = dict(kv_head=kh, q_heads=list(range(kh*g,(kh+1)*g)), n=n, visible_pairs=n*(n+1)//2*g,
                  tested_score_bits=tested, differing_score_bits=wrong, row_outside_partition=invalid,
                  early_xor=early, partition_ties=ties[0], row_ties=ties[1],
                  hashes=pins, matches=matches, passed=ok, seconds=time.monotonic()-started)
    return counts, record


def path(meta):
    return m.TMP / ("ordered_" + m.progress_code(meta["code"],meta["layer"]) + ".json")


def layer(meta, inv, pins):
    start = time.monotonic()
    avail = m.available()
    code, lid, n, g = (meta[x] for x in ["code","layer","length","group"])
    m.require(not path(meta).exists(), "existing replay")
    q, k, sha = m.operands(code, lid, inv)
    m.require(sha == meta["input_sha256"], "input mismatch")
    m.require(q.shape == (8*g,n,128) and k.shape == (8,n,128), "shapes")
    out = np.empty((8,n,3*(g+1)), np.int32)
    heads = []
    def run(h):
        return replay(q[h*g:(h+1)*g], k[h], h, meta["heads"][h])
    # Python concurrent.futures (2011), paired CPU workers. SPQ4 (2026) KV grouping.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for h, (rows, r) in enumerate(pool.map(run, range(8))):
            out[h] = rows
            heads.append(r)
            print(code, lid, h, round(r["seconds"],2), r["passed"], m.rss(), flush=True)
    buf = io.BytesIO()
    np.save(buf, out, allow_pickle=False)
    digest = hashlib.sha256(buf.getbuffer()).hexdigest()
    same = digest == meta["counts_sha256"]
    early = m.early(out)
    post = m.summary(out)
    agree = early == meta["self_check"] and post == meta["post"]
    ok = same and agree and all(x["passed"] for x in heads)
    result = dict(code=code, layer=lid, length=n, group=g, input_sha256=sha, sources=pins,
                  heads=heads, counts_sha256=digest, counts_match=same, summaries_match=agree,
                  early=early, post=post, minimum_start_kib=avail, peak_kib=m.rss(),
                  seconds=time.monotonic()-start, passed=ok)
    m.write_new(path(meta), result)
    print(m.progress_code(code,lid), round(result["seconds"],2), ok, flush=True)
    m.require(ok, "ordered comparison")


def finish(meta, pins):
    layers = [m.read(path(item)) for item in meta]
    for claim, run in zip(meta, layers):
        m.require(pins == run["sources"], "source pins")
        for name in ("code", "layer", "length", "group", "input_sha256"):
            m.require(claim[name] == run[name], "layer identity")
    heads = [h for layer in layers for h in layer["heads"]]
    ties = {f"{mode}_{phase}":sum(h[mode+"_ties"][phase] for h in heads)
            for mode in ("partition","row") for phase in ("early","post")}
    totals = {key:sum(h[key] for h in heads) for key in
              ("visible_pairs","tested_score_bits","differing_score_bits","row_outside_partition","early_xor")}
    totals.update(layers=len(layers),kv_heads=len(heads),threshold_equalities=ties,
                  mask_digests_checked=2*len(heads), elapsed_seconds=sum(x["seconds"] for x in layers),
                  max_layer_peak_kib=max(x["peak_kib"] for x in layers),
                  minimum_start_kib=min(x["minimum_start_kib"] for x in layers))
    result = dict(order="CARRY-S0", method="Exhaustive tiled CPU replay. No candidate screening. Package SP1.1 fma32 dtypes and lane order. Score bit checks count compared fp32 words at audit positions.",
                  sizes=[M,N], cpu_workers=2, sources=pins, totals=totals, passed=all(x["passed"] for x in layers), layers=layers)
    m.write_new(FILE,result)
    print(totals, result["passed"])
    m.require(result["passed"], "ordered replay")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", dest="code", choices=m.SETS)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    print("MemAvailable KiB",m.guard(),flush=True)
    m.references()
    with CPU.open() as stream:
        info = v.header(stream)
    m.require(info["inputs"] == m.inputs_digest(), "receipt input drift")
    pins = dict(receipt=m.sha(CPU), replay=m.sha(Path(__file__)), verifier=m.sha(Path(v.__file__)),
                model=m.sha(Path(m.__file__)))
    m.require(pins["receipt"] == m.read(m.ART/"VALIDATION.json")["sha256"], "receipt drift")
    if args.finish:
        finish(info["layer_meta"],pins)
        return
    inv = m.read(m.ART/"OPERANDS.json")
    m.require(args.code is not None, "choose --set")
    want = args.layers or m.SETS[args.code][3]
    m.require(set(want) <= set(m.SETS[args.code][3]), "unknown layer")
    for item in info["layer_meta"]:
        if item["code"] == args.code and item["layer"] in want:
            layer(item,inv,pins)


if __name__ == "__main__":
    main()
