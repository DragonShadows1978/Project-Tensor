"""CARRY-S0 streaming checks of the saved position rows."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import resource
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/carry_s0"
TMP = ROOT / "scratch/carry_s0"
FILE = ART / "CPU_MODEL.json"


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def header(stream):
    lines = []
    for line in stream:
        if line == '  "blocks": [\n':
            break
        lines.append(line)
    return json.loads("".join(lines) + '"blocks":[]}')


def block(stream, last):
    lines = [next(stream)]
    check(lines[0].startswith('{"code":'), "block header")
    for line in stream:
        if line.startswith(']}'):
            check(line == ("]}\n" if last else "]},\n"), "block separator")
            return json.loads("".join(lines) + "]}")
        lines.append(line)
    raise ValueError("incomplete block")


# Empirical inverse CDF (quantile type 1, 1996). Histogram check of CARRY-S0 counts.
def audit(data, claim):
    rows = data.reshape(-1, 3)
    n = len(rows)
    p, r, x = map(int, rows.sum(axis=0, dtype=np.int64))
    hist = np.bincount(rows[:, 2])
    rank = (95*n + 99)//100
    p95 = int(np.searchsorted(hist.cumsum(), rank))
    changed = n - int(hist[0])
    measured = dict(n=n, changed=changed, fraction=changed/n, partition_sum=p, row_sum=r, xor_sum=x,
                    partition_mean=p/n, row_mean=r/n, xor_mean=x/n, xor_p95=p95, xor_max=len(hist)-1)
    check(measured == claim, (measured, claim))


def event(data, claim):
    check(dict(n=int(data.size), changed=int(data.sum()), fraction=float(data.mean())) == claim, claim)


def compare(data, claim):
    audit(data[:, :, :3], claim["kv_union"])
    audit(data[:, :, 3:], claim["q"])
    flags = data[:, :, 5::3].any(axis=2)
    event(flags, claim["kv_any"])
    event(flags.any(axis=0), claim["position_any"])


# Project-Tensor SP1/1.1 and SPQ4 (2026), subset and group-union invariants.
def verify_block(stream, meta, head, last, scratch):
    unit = block(stream, last)
    kh = head["kv_head"]
    g = meta["group"]
    for name in ["code", "model", "layer", "length"]:
        check(unit[name] == meta[name], name)
    check(unit["q_heads"] == head["q_heads"] == list(range(g*kh, g*(kh+1))) and kh == unit["kv_head"], "GQA")
    n = meta["length"] - 2048
    a = np.asarray(unit["rows"])
    check(a.dtype.kind == "i" and a.shape == (n, 1+3*(g+1)) and n == unit["n"], "shape/type")
    check(np.array_equal(a[:, 0], np.arange(2048, meta["length"])), "positions")
    m = a[:, 1:]
    s = a[:, :1] + 1
    p, r, x = m[:, 0::3], m[:, 1::3], m[:, 2::3]
    check(np.array_equal(p-r, x), "containment counts")
    check(np.all((r >= 1) & (p <= s) & (p >= (s+2047)//2048) & (x >= 0) & (x <= s-2048)), "key bounds")
    for t in (p, r):
        check(np.all(t[:, 0] >= t[:, 1:].max(axis=1)), "union low")
        check(np.all(t[:, 0] <= t[:, 1:].sum(axis=1)), "union high")
    check(np.all(x[:, 0] <= x[:, 1:].sum(axis=1)), "union xor")
    compare(m[None], head["post"])
    if scratch is not None:
        check(np.array_equal(m, scratch[kh, 2048:]), "saved vs scratch")
    return m.astype(np.int32)


def layer_stats(z):
    a = z[:, :, 3:].reshape(-1, 3)
    p, r, x = map(int, a.sum(axis=0, dtype=np.int64))
    return dict(n=len(a), partition=p, row=r, xor=x, changed=int(np.count_nonzero(a[:, 2])),
                partition_mean=p/len(a), row_mean=r/len(a), xor_mean=x/len(a),
                avoided_fraction=x/p, work_ratio=p/r)


def verify(stream, report, use_scratch):
    meta = report["layer_meta"]
    check(report["passed"] and report["layers"] == len(meta) == 25, "complete")
    check(len(report["historical_g2"]) == 4 and all(h["passed"] for h in report["historical_g2"]), "G2 parity")
    for path, sha in report["inputs"].items():
        check(digest(ROOT / path) == sha, path)
    for row in report["historical_g2"]:
        check(digest(ROOT / row["receipt"]) == row["sha256"], "G2 digest")
    sets, groups = defaultdict(list), {}
    early, post, pairs, blocks = 0, 0, 0, 0
    prefix, shared, boundary = {}, [], {}
    for i, item in enumerate(meta):
        code, layer, length = item["code"], item["layer"], item["length"]
        label = f"{code}_L{layer:02d}"
        check(item["reference_checks_passed"] and item["self_check"]["passed"], label)
        path = TMP / (label + ".npy")
        scratch = None
        if use_scratch:
            check(digest(path) == item["counts_sha256"], "scratch digest")
            scratch = np.load(path, mmap_mode="r", allow_pickle=False)
            before = scratch[:, :2048]
            check(not before[:, :, 2::3].any(), "early mask counts")
            for kind, offset in [("partition", 3), ("row", 4)]:
                check(int(before[:, :, offset::3].sum()) == item["self_check"][kind], "early totals")
        check([r["kv_head"] for r in item["heads"]] == list(range(8)), "KV index")
        z = np.stack([verify_block(stream, item, head, i == len(meta)-1 and h == 7, scratch)
                      for h, head in enumerate(item["heads"])])
        check(item["post"] == report["by_layer"][label], "layer index")
        compare(z, item["post"])
        blocks += 8
        post += 8*(length-2048)
        early += 8*2048*item["group"]
        pairs += 8*item["group"]*length*(length+1)//2
        sets[code].append((layer, z))
        if layer == 0:
            prefix[code] = z
        boundary[label] = dict(at_2048=int(z[:, 0, 5::3].sum()), heads=item["group"]*8,
                               at_last=layer_stats(z[:, -1:]))
    check(stream.read() == '  ]\n}\n', "file end")
    check(early == report["self_check"]["q_rows"] and pairs == report["filter_totals"]["visible_pairs"], "denominators")
    for code, items in sets.items():
        claim = report["groups"][code]
        check([l for l, _ in items] == claim["layers"], "layers")
        all_ = np.concatenate([z for _, z in items])
        audit(all_[:, :, :3], claim["kv_union"])
        audit(all_[:, :, 3:], claim["q"])
        engaged = [z for layer, z in items if layer > 0]
        groups[code] = dict(all_layers=layer_stats(all_), layer0_excluded=layer_stats(np.concatenate(engaged)) if engaged else None)
    for left, right in [("sp17", "mx17"), ("sp4", "mx4short"), ("sp4", "mx4partial"), ("mx4short", "mx4partial")]:
        a = prefix[left]
        b = prefix[right][:, :a.shape[1]]
        mismatches = int(np.count_nonzero(np.any(a != b, axis=2)))
        if left != "sp4":
            check(mismatches == 0, "equal input prefix")
        shared.append(dict(left=left, right=right, layer=0, kv_position_rows=a.shape[0]*a.shape[1],
                           differing_count_rows=mismatches))
    return dict(passed=True, scratch_crosscheck=use_scratch, sha256=digest(FILE), blocks=blocks,
                post_kv_rows=post, post_q_rows=sum(t["all_layers"]["n"] for t in groups.values()),
                early_q_rows=early, visible_pairs=pairs, groups=groups, layer0_prefixes=shared, boundaries=boundary,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "99" and sys.dont_write_bytecode, "CPU only")
    check(os.getpriority(os.PRIO_PROCESS, 0) == 19 and Path(os.environ["TMPDIR"]).resolve() == TMP, "environment")
    free = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    check(int(free.split()[1]) >= 12*1024**2, free)
    with FILE.open(encoding="utf-8") as stream:
        report = header(stream)
        result = verify(stream, report, "--scratch" in sys.argv)
    if "--receipt" in sys.argv:
        with (ART / "VALIDATION.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k != "boundaries"}))


if __name__ == "__main__":
    main()
