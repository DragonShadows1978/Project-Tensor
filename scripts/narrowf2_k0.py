"""NARROW-F2 K0: re-find every REV2 cite and the lead's L99 readings at 249624df3 by exact line and text match.

  python3 -B -P scripts/narrowf2_k0.py <out.json>

Each cite is (finding, file, first line, last line, regex). A cite matches when its regex is found on a line inside the
cited range of `git show 249624df3:<file>`; otherwise the nearest matching line within 60 is recorded as "moved", or
"not found". Build B's file is read from its copied tree (not a git path).
Prior art: scripts/narrowf1_f0.py (this repo), copied in shape with a line range per cite. No other prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = "249624df3"
K, B = "tensor_cuda/src/kernels.cu", "tensor_cuda/src/bindings.cpp"
BK = "tensor_cuda/build-narrowi1/B/src_root/tensor_cuda/src/kernels.cu"
MI, MF = "scripts/narrowi1_models.py", "scripts/narrowf1_models.py"
TI, TF = "tensor_cuda/tests/test_narrow_i1_models.py", "tensor_cuda/tests/test_narrow_f1_models.py"
CITES = [
    ("R2-B1", K, 4399, 4399, r'int64_t valid_hi = \(int64_t\)S - Lq \+ abs_i \+ 1;'),
    ("R2-B1", K, 4397, 4401, r'int64_t abs_i = row0 \+ i_local;'),
    ("R2-B1", K, 4397, 4401, r'hi = \(int\)\(valid_hi < 0 \? 0 : \(valid_hi > S \? S : valid_hi\)\);'),
    ("R2-B1", K, 4537, 4541, r'int64_t abs_i = row0 \+ i_local;'),
    ("R2-B1", K, 4537, 4541, r'int64_t valid_hi = \(int64_t\)S - Lq \+ abs_i \+ 1;'),
    ("R2-B1", K, 4455, 4459, r'if \(j < lo \|\| j >= hi\) \{ st<T>\(orow, j, 0\.0f\); continue; \}'),
    ("R2-B1", K, 4622, 4626, r'if \(j < lo \|\| j >= hi\) \{ st<T>\(orow, j, 0\.0f\); continue; \}'),
    ("R2-B1", B, 2658, 2675, r'check_int_arg\("apa_blend_softmax", "Lq", Lq, kIntMin\);'),
    ("R2-B1", B, 2658, 2675, r'check_int_arg\("apa_blend_softmax", "window", window, kIntMin\);'),
    ("R2-B1", B, 2658, 2675, r'check_int_arg\("apa_blend_softmax_sink", "Lq", Lq, kIntMin\);'),
    ("R2-B1", B, 2658, 2675, r'check_int_arg\("apa_blend_softmax_sink", "window", window, kIntMin\);'),
    ("R2-B1", BK, 4379, 4380, r'int64_t valid_hi = \(int64_t\)S - Lq \+ abs_i \+ 1;'),
    ("R2-B1", BK, 4510, 4511, r'int64_t valid_hi = \(int64_t\)S - Lq \+ abs_i \+ 1;'),
    ("R2-M1", MI, 216, 216, r'if mid in REACH_REQUIRED and not r\["reaches_own_check"\]:'),
    ("R2-M1", MI, 181, 181, r'^REACH_REQUIRED = \{"D8d"\}'),
    ("R2-M1", MI, 54, 72, r'^def checks\(src, signature, entry_arg, with_pos=False\):'),
    ("R2-M1", MI, 159, 172, r'"D4": \(\*I4, "G", lambda v: int4_ops\(K=v, gs=1\)'),
    ("R2-M1", MI, 159, 172, r'"D8c": \(\*IN, "K", lambda v: intn_ops\(K=v, gs=1 << 30\)'),
    ("R2-M1", MI, 202, 221, r'if differs and not \(own is not None and refuses\(own\) and unc\):'),
    ("R2-M1", TI, 27, 32, r'assert m\["i_pass"\] and not bad, bad'),
    ("R2-M1", K, 5366, 5366, r'check_int_value\("intn_linear_fused", "G = in_features / group_size", G\);'),
    ("R2-M1", K, 5368, 5368, r'check_int_value\("intn_linear_fused", "K = in_features", K\);'),
    ("R2-T1", MF, 245, 245, r'"in_range": not events\}\)'),
    ("R2-T1", MF, 208, 245, r'bnd = hi if bound == "hi" else S'),
    ("R2-T1", TF, 45, 56, r'assert mine and all\(r\["match_ok"\] for r in mine\)'),
    ("R2-T2", MF, 196, 196, r'lo = inc\.convert\(inc\.eval\("mid \+ 1"\), "int", "lo = mid \+ 1"\)\.v'),
    ("R2-T2", MF, 173, 204, r'while lo < hi and steps < 80:'),
    ("R2-T2", TF, 77, 79, r'equals_reference_where_defined'),
    ("R2-T2", K, 2134, 2134, r'if \(ld<T>\(boundaries, mid\) < x\) lo = mid \+ 1; else hi = mid;'),
    ("R2-N1", MI, 10, 10, r'artifacts/narrowi1/gpu/<line>/VERDICT\.json'),
    ("R2-N1", MI, 231, 236, r'"artifacts/narrowf1/gpu"'),
    ("R2-N1", TI, 35, 38, r'assert g\["status"\] in \("provisional", "reproduced"\), g'),
    ("L99", K, 4397, 4400, r'row0 \+ i_local'),
    ("L99", K, 4397, 4400, r'\(int64_t\)S - Lq \+ abs_i \+ 1'),
    ("L99", K, 4537, 4540, r'row0 \+ i_local'),
    ("L99", K, 4537, 4540, r'\(int64_t\)S - Lq \+ abs_i \+ 1'),
    ("L99", B, 2658, 2678, r'check_int_arg\("apa_blend_softmax", "Lq"'),
]


def lines_of(f, cache):
    if f not in cache:
        if f == BK:
            cache[f] = open(os.path.join(ROOT, f)).read().split("\n")
        else:
            cache[f] = subprocess.run(["git", "-C", ROOT, "show", f"{REV}:{f}"], capture_output=True, text=True,
                                      check=True, timeout=120).stdout.split("\n")
    return cache[f]


def main():
    cache, rows = {}, []
    for fid, f, a, b, rx in CITES:
        lines = lines_of(f, cache)
        r = re.compile(rx)
        hit = [ln for ln in range(a, b + 1) if ln <= len(lines) and r.search(lines[ln - 1])]
        row = {"finding": fid, "file": f, "lines": [a, b], "regex": rx}
        if hit:
            row.update({"status": "found at the cited line", "found_line": hit[0], "text": lines[hit[0] - 1].strip()})
        else:
            near = [ln for ln in range(max(1, a - 60), min(len(lines), b + 60) + 1) if r.search(lines[ln - 1])]
            if near:
                best = min(near, key=lambda ln: min(abs(ln - a), abs(ln - b)))
                row.update({"status": "moved", "found_line": best, "found_text": lines[best - 1].strip()})
            else:
                row["status"] = "not found"
        rows.append(row)
    res = {"revision": REV, "build_b_file": BK, "cites": rows,
           "counts": {s: sum(r["status"] == s for r in rows) for s in ("found at the cited line", "moved",
                                                                       "not found")}}
    res["verdict"] = "PASS" if res["counts"]["not found"] == 0 else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print(res["counts"], res["verdict"])
    for r in rows:
        if r["status"] != "found at the cited line":
            print(r)


if __name__ == "__main__":
    main()
