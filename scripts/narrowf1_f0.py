"""NARROW-F1 F0: re-find every REV1B cite and the lead's L99 readings at bd6367061 by exact line and text match.

  python3 -B -P scripts/narrowf1_f0.py <out.json>

Each cite is (finding, file, line, regex). A cite matches when its regex is found on that line of `git show
bd6367061:<file>`; otherwise the nearest line within 60 that matches is recorded as "moved", or "not found".
Prior art: no prior art known to me.
"""
import json
import re
import subprocess
import sys

ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
REV = "bd6367061"
K, B = "tensor_cuda/src/kernels.cu", "tensor_cuda/src/bindings.cpp"
MO, RO = "scripts/narrowi1_models.py", "scripts/narrowi1_rows.py"
CITES = [
    ("B1", B, 2055, r'check_int_arg\("Tensor\.sort", "t\.shape\[-1\]", t\.shape\(\)\.back\(\), 0\)'),
    ("B1", B, 2056, r'ops::topk\(t, t\.shape\(\)\.back\(\), descending\)'),
    ("B1", B, 1314, r'^Tensor tensor_empty\('),
    ("B1", "tensor_cuda/include/tc/core.h", 47, r'^using Shape = std::vector<int64_t>;'),
    ("B1", K, 4471, r'if \(rank\.shape != bulk\.shape\)'),
    ("B1", K, 4474, r'int64_t S = bulk\.shape\[nd-1\];'),
    ("B2", K, 2132, r'int mid = \(lo \+ hi\) >> 1;'),
    ("B2", K, 2157, r'int nb = \(int\)boundaries\.numel\(\);'),
    ("B2", K, 678, r'ld<__half>\(const __half\* p, int64_t i\)'),
    ("B3", K, 4397, r'hi = \(int\)\(valid_hi < 0 \? 0 : \(valid_hi > S \? S : valid_hi\)\);'),
    ("B3", K, 4398, r'lo = \(window > 0\) \? \(int\)\(\(hi - window\) < 0 \? 0 : \(hi - window\)\) : 0;'),
    ("B3", K, 4403, r'for \(int j = lo \+ tid; j < hi; j \+= nt\)'),
    ("B3", K, 4407, r'for \(int j = tid; j < S; j \+= nt\)'),
    ("B3", K, 4532, r'hi = \(int\)\(valid_hi < 0'),
    ("B3", K, 4533, r'lo = \(window > 0\)'),
    ("B3", K, 4538, r'for \(int j = lo \+ tid; j < hi; j \+= nt\)'),
    ("B3", K, 4543, r'for \(int j = tid; j < S; j \+= nt\)'),
    ("B4", K, 4790, r'#define TC_I4_TILE 16'),
    ("B4", K, 4800, r'for \(int k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)'),
    ("B4", K, 4802, r'int kx = k0 \+ threadIdx\.x;'),
    ("B4", K, 4806, r'int kw = k0 \+ threadIdx\.y;'),
    ("B4", K, 4910, r'if \(M == 1 && \(group_size % 8\) == 0 && \(K % 8\) == 0\)'),
    ("B4", K, 4945, r'int4_gemm_fused_kernel<T><<<grid, block>>>'),
    ("B4", K, 5280, r'for \(int k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)'),
    ("B4", K, 5398, r'intn_gemm_fused_kernel<T><<<grid, block>>>'),
    ("B5", K, 4497, r'static_cast<T\*>\(bulk\.data_ptr\(\)\), static_cast<T\*>\(rank\.data_ptr\(\)\)'),
    ("B5", K, 4494, r'DISPATCH_FLOAT\(bulk\.dtype, T,'),
    ("B5", K, 4635, r'if \(bulk\.dtype != rank\.dtype \|\| bulk\.dtype != sinks\.dtype\)'),
    ("B5", B, 2656, r'm\.def\("apa_blend_softmax", \[\]\(Tensor& bulk, Tensor& rank'),
    ("M1", K, 4894, r'if \(K == 0\) return zeros_checked\(os, x\.dtype, x\.device, "int4_linear_fused zero fill"\);'),
    ("M1", K, 4897, r'check_int_value\("int4_linear_fused", "M \(rows of x\)", M\);'),
    ("M1", K, 4898, r'check_int_value\("int4_linear_fused", "N = packed\.shape\[0\]", N\);'),
    ("M1", "tensor_cuda/src/matmul.cu", 73, r'^NDArray zeros_checked\('),
    ("T1", MO, 181, r'if differs and first is None:'),
    ("T1", MO, 46, r'^def helper_bound\(src\):'),
    ("T2", MO, 143, r'"D8d": \(\*IN, "bytes", lambda v: intn_ops\(K=k_for_bytes3\(v\), gs=4, bits=3\)'),
    ("T2", K, 5176, r'if \(\(K % group_size\) != 0\)'),
    ("T3", MO, 139, r'"D8a": \(\*IN, "M", lambda v: intn_ops\(M=v\)'),
    ("T3", K, 2550, r'constexpr int64_t kMaxGridY = 65535;'),
    ("T4", RO, 51, r'^def qg\(nr, nb, nc, dt=F16, dtb=None, dtc=None\):'),
    ("T4", K, 2145, r'if \(boundaries\.device\.type != rotated\.device\.type \|\| boundaries\.device\.index'),
    ("T4", K, 2146, r'codebook\.device\.type != rotated\.device\.type \|\| codebook\.device\.index'),
    ("N1", RO, 245, r'return f, \[\(\[1, 2, 4, 64\], "bfloat16"\), \(\[1, 1, 8, 64\], "bfloat16"\), \(\[1, 1, 8, 64\], "bfloat16"\)\]'),
    ("L99", B, 2055, r't\.shape\(\)\.back\(\)'),
    ("L99", B, 2056, r't\.shape\(\)\.back\(\)'),
    ("L99", K, 2132, r'int mid = \(lo \+ hi\) >> 1'),
    ("L99", K, 4471, r'rank\.shape != bulk\.shape'),
    ("L99", K, 4494, r'DISPATCH_FLOAT\(bulk\.dtype, T,'),
    ("L99", K, 4503, r'static_cast<T\*>\(out\.data_ptr\(\)\), \(int\)S'),
    ("L99", K, 4894, r'if \(K == 0\) return zeros_checked'),
    ("L99", K, 4897, r'"M \(rows of x\)"'),
    ("L99", K, 4898, r'"N = packed\.shape\[0\]"'),
]


def main():
    cache, rows = {}, []
    for fid, f, line, rx in CITES:
        if f not in cache:
            cache[f] = subprocess.run(["git", "-C", ROOT, "show", f"{REV}:{f}"], capture_output=True, text=True,
                                      check=True, timeout=120).stdout.split("\n")
        lines = cache[f]
        r = re.compile(rx)
        text = lines[line - 1] if line <= len(lines) else ""
        row = {"finding": fid, "file": f, "line": line, "regex": rx, "text": text.strip()}
        if r.search(text):
            row["status"] = "found at the cited line"
        else:
            near = [ln for ln in range(max(1, line - 60), min(len(lines), line + 60) + 1) if r.search(lines[ln - 1])]
            if near:
                best = min(near, key=lambda ln: abs(ln - line))
                row.update({"status": "moved", "found_line": best, "found_text": lines[best - 1].strip()})
            else:
                row["status"] = "not found"
        rows.append(row)
    res = {"revision": REV, "cites": rows, "counts": {s: sum(r["status"] == s for r in rows) for s in
                                                      ("found at the cited line", "moved", "not found")}}
    res["verdict"] = "PASS" if res["counts"]["not found"] == 0 else "FAIL"
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    print(res["counts"], res["verdict"])
    for r in rows:
        if r["status"] != "found at the cited line":
            print(r)


if __name__ == "__main__":
    main()
