"""ENG6-F2 F01 scanner: host-side narrowings to a 32-bit (or narrower) integer type in <tree>/src/*.cu and *.cpp.

  python3 -B -P scripts/eng6_narrowscan.py <tensor_cuda source tree> <dir with g++ -Wconversion logs> <out.json>

Explicit: C-style and static_cast casts to int, unsigned, int32_t, uint32_t, short, uint16_t, int16_t (device blocks
skipped as in eng6_divscan.py). Implicit: every g++ -Wconversion warning "conversion from <64-bit integer> to <32-bit
or narrower integer>" on the host translation of each .cu (nvcc -cuda) and on each .cpp, keeping only lines inside
the scanned files (included .cuh headers are listed apart). Each site records file, line, kind, the cast operand (for
explicit casts), the enclosing host function and the source line.

Prior art: compiler-driven narrowing detection (GCC -Wconversion; Clang -Wshorten-64-to-32); CERT C INT31-C. The
scanner reuses eng6_divscan.py's lexing (no prior art known to me for the merge itself).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eng6_divscan import blank, take_operand  # noqa: E402

NARROW_T = r"(?:const\s+)?(?:int|unsigned|unsigned\s+int|int32_t|uint32_t|short|unsigned\s+short|int16_t|uint16_t)"
CAST = re.compile(r"\(\s*" + NARROW_T + r"\s*\)|static_cast\s*<\s*" + NARROW_T + r"\s*>")
WIDE = r"(?:long int|long unsigned int|int64_t|uint64_t|size_t|long long int|long long unsigned int|ptrdiff_t)"
WARN = re.compile(r"^(src/[\w/]+\.(?:cu|cuh|cpp|h)):(\d+):(\d+): warning: conversion from [^\n]*?" + WIDE +
                  r"[^\n]*? to .(int|unsigned int|short int|short unsigned int|int32_t|uint32_t)")


def host_mask(s):
    """Per character: True where the text is host code (outside __global__ / __device__-only bodies)."""
    mask = bytearray(len(s))
    stack, last_sep, func = [], 0, [None]
    funcs = [None] * len(s)
    for i, c in enumerate(s):
        if c == ";":
            last_sep = i + 1
        elif c == "{":
            hdr = s[last_sep:i]
            dev = ("__global__" in hdr) or ("__device__" in hdr and "__host__" not in hdr)
            parent = stack[-1] if stack else False
            if not stack and re.search(r"\)\s*(const\s*)?(noexcept\s*)?$", hdr.strip()):
                func[0] = " ".join(hdr.split())[-140:]
            elif re.search(r"\)\s*(const\s*)?(noexcept\s*)?$", hdr.strip()) and not re.search(
                    r"\b(if|for|while|switch|catch)\s*\(", hdr.split("\n")[-1]):
                func[0] = " ".join(hdr.split())[-140:]
            stack.append(parent or dev)
            last_sep = i + 1
        elif c == "}":
            if stack:
                stack.pop()
            last_sep = i + 1
        mask[i] = 0 if (stack and stack[-1]) else 1
        funcs[i] = func[0]
    return mask, funcs


def scan_explicit(path, rel):
    raw = open(path, encoding="utf-8", errors="replace").read()
    s = blank(raw)
    lines = raw.split("\n")
    starts = [0] + [m.end() for m in re.finditer("\n", s)]
    mask, funcs = host_mask(s)

    def lineno(pos):
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    out = []
    for m in CAST.finditer(s):
        if not mask[m.start()]:
            continue
        operand, _ = take_operand(s, m.end())
        ln = lineno(m.start())
        out.append({"file": rel, "line": ln, "col": m.start() - starts[ln - 1] + 1, "kind": "explicit",
                    "cast": " ".join(m.group(0).split()), "operand": " ".join(operand.split())[:160],
                    "function": funcs[m.start()], "text": lines[ln - 1].strip()[:220]})
    return out


def scan_warnings(wdir, tree):
    seen, out = set(), []
    for name in sorted(os.listdir(wdir)):
        if not name.endswith((".wconv.txt", ".cppw.txt")):
            continue
        for line in open(os.path.join(wdir, name), encoding="utf-8", errors="replace"):
            m = WARN.match(line)
            if not m:
                continue
            f, ln, col = m.group(1), int(m.group(2)), int(m.group(3))
            key = (f, ln, col)
            if key in seen:
                continue
            seen.add(key)
            src = open(os.path.join(tree, f), encoding="utf-8", errors="replace").read().split("\n")
            out.append({"file": "tensor_cuda/" + f, "line": ln, "col": col, "kind": "implicit",
                        "to": m.group(4), "warning": line.strip()[len(m.group(0)) - 40:][:200],
                        "text": src[ln - 1].strip()[:220],
                        "in_scanned_files": f.endswith((".cu", ".cpp")) and f.count("/") == 1})
    return out


def main():
    tree, wdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    src = os.path.join(tree, "src")
    sites = []
    for name in sorted(os.listdir(src)):
        if name.endswith((".cu", ".cpp")):
            sites += scan_explicit(os.path.join(src, name), "tensor_cuda/src/" + name)
    sites += scan_warnings(wdir, tree)
    for r in sites:
        r["id"] = f"{r['file'].split('src/', 1)[1]}:{r['line']}:{r['col']}"
    with open(out, "w") as f:
        json.dump({"tree": tree, "warnings_dir": wdir, "n_sites": len(sites),
                   "n_explicit": sum(r["kind"] == "explicit" for r in sites),
                   "n_implicit": sum(r["kind"] == "implicit" for r in sites), "sites": sites}, f, indent=1)
    print("sites", len(sites), "explicit", sum(r["kind"] == "explicit" for r in sites),
          "implicit", sum(r["kind"] == "implicit" for r in sites),
          "implicit in included headers", sum(r["kind"] == "implicit" and not r["in_scanned_files"] for r in sites))


if __name__ == "__main__":
    main()
