"""ENG6-F2 F01 scanner: host-side narrowings to a 32-bit (or narrower) integer type in <tree>/src/*.cu and *.cpp.

  python3 -B -P scripts/eng6_narrowscan.py <tensor_cuda source tree> <dir with g++ -Wconversion logs> <out.json>

Explicit: C-style and static_cast casts to int, unsigned, int32_t, uint32_t, short, uint16_t, int16_t (device blocks
skipped as in eng6_divscan.py). Implicit: every g++ -Wconversion warning "conversion from <64-bit integer> to <32-bit
or narrower integer>" on the host translation of each .cu (nvcc -cuda) and on each .cpp, keeping only lines inside
the scanned files (included .cuh headers are listed apart). Each site records file, line, kind, the cast operand (for
explicit casts), the enclosing host function and the source line.

ENG6-F3 (census extension): with --f3 <eng6_ubsanops.py output>, the output also carries the ceiling and product
sites GCC's UBSan instrumentation reports (scripts/eng6_ubsanops.py) and a lexical product scan of host code (binary
`*` and `*=` between operands, the enclosing function's declarations giving operand types) whose lines GCC did not
report, each with the rule that puts it outside (pointer declarator or dereference, unsigned or floating arithmetic,
compile-time constants) or none.

Prior art: compiler-driven narrowing detection (GCC -Wconversion; Clang -Wshorten-64-to-32); CERT C INT31-C. The
scanner reuses eng6_divscan.py's lexing (no prior art known to me for the merge itself).
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eng6_divscan import blank, take_left, take_operand  # noqa: E402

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


TYPES = (r"(?:int64_t|int32_t|uint32_t|uint64_t|size_t|ptrdiff_t|long\s+long|unsigned\s+long\s+long|unsigned\s+long|"
         r"long|unsigned\s+int|unsigned|int|auto|float|double|bool)")
DECL = re.compile(r"^\s*(?:(?:static|constexpr|const|register|inline)\s+)*(?P<t>" + TYPES + r")\s+(?P<rest>[A-Za-z_].*)$",
                  re.S)
PARAM = re.compile(r"(?:const\s+)?(?P<t>" + TYPES + r")\s*&?\s*(?P<n>[A-Za-z_]\w*)\s*(?:=[^,]*)?$")
TYPENAME = re.compile(r"(const\s+)?(unsigned\s+)?(char|void|float|double|int|long|half|__half|__nv_bfloat16|T|NDArray|"
                      r"Shape|uint8_t|int64_t|int8_t|uint16_t|uint32_t|int32_t|size_t|bool|auto|[A-Z]\w*|\w+_t|"
                      r"\w+::\w+|return|const)")


def split_top(text):
    out, d, cur = [], 0, []
    for ch in text:
        if ch in "([{<":
            d += 1
        elif ch in ")]}>":
            d -= 1
        if ch == "," and d == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def declarations(text):
    env = {}
    hm = re.match(r"[^{]*?\((.*?)\)\s*(const\s*)?(noexcept\s*)?(->\s*[\w:<>]+\s*)?\{", text, re.S)
    if hm:
        for prm in split_top(hm.group(1)):
            pm = PARAM.search(prm.strip())
            if pm:
                env[pm.group("n")] = " ".join(pm.group("t").split())
    for chunk in re.split(r"[;{}]", text):
        mm = DECL.match(chunk)
        if mm and not re.match(r"\s*(return|if|while|for)\b", chunk):
            for d in split_top(mm.group("rest")):
                nm = re.match(r"\s*([A-Za-z_]\w*)", d)
                if nm:
                    env[nm.group(1)] = " ".join(mm.group("t").split())
    return env


def function_spans(s):
    out, stack, last_sep = [], [], 0
    for i, c in enumerate(s):
        if c == ";":
            last_sep = i + 1
        elif c == "{":
            hdr = s[last_sep:i]
            if all(k[0] in ("ns", "type") for k in stack):
                kind = "ns" if re.search(r"\bnamespace\b|extern\s*\"", hdr) else (
                    "type" if re.search(r"\b(struct|class|union|enum)\b[^()]*$", hdr) else (
                        "fn" if re.search(r"\)\s*(const\s*)?(noexcept\s*)?(override\s*)?(->\s*[\w:<>]+\s*)?$",
                                          hdr.strip()) else "other"))
            else:
                kind = "blk"
            stack.append((kind, last_sep))
            last_sep = i + 1
        elif c == "}":
            if stack:
                k, st = stack.pop()
                if k == "fn":
                    out.append((st, i))
            last_sep = i + 1
    return out


def outside_rule(lhs, rhs, types):
    l, r = lhs.strip(), rhs.strip()
    if TYPENAME.fullmatch(l) or l.endswith(("long", "*")):
        return "pointer declarator or dereference (not a multiplication)"
    if "double" in l or "float" in l or any(t in ("float", "double") for t in types) or re.fullmatch(r"\d+\.\d*f?", l):
        return "floating-point arithmetic"
    if (any("size_t" in t or "unsigned" in t for t in types) or "size_t" in l or "sizeof" in r or "dtype_size" in r
            or "unsigned long long" in l):
        return "unsigned arithmetic (size_t or unsigned long long): no signed overflow"
    if re.fullmatch(r"[\dA-Z_kx]+\w*", l) and re.fullmatch(r"[\dA-Z_kx][\w]*\)?;?", r):
        return "compile-time constant operands"
    return ""


def scan_products(path, rel, reported):
    raw = open(path, encoding="utf-8", errors="replace").read()
    s = blank(raw)
    lines = raw.split("\n")
    mask, _ = host_mask(s)
    spans = function_spans(s)
    out = []
    for m in re.finditer(r"\*(?![/*])", s):
        p = m.start()
        if not mask[p] or (p and s[p - 1] == "/"):
            continue
        nxt = s[p + 1:p + 2]
        lhs = take_left(s, p)
        if not lhs or not re.search(r"[\w\)\]]$", lhs) or nxt in ")>,&*":
            continue
        ln = s.count("\n", 0, p) + 1
        if (rel, ln) in reported:
            continue
        f = next((a for a, b in spans if a <= p <= b), None)
        if f is None:
            continue
        env = declarations(s[f:p])
        rhs, _ = take_operand(s, p + (2 if nxt == "=" else 1))
        types = sorted({env[i] for o in (lhs, rhs) for i in re.findall(r"[A-Za-z_]\w*", o) if i in env})
        out.append({"file": rel, "line": ln, "lhs": " ".join(lhs.split())[-60:], "rhs": " ".join(rhs.split())[:60],
                    "types": types, "why": outside_rule(lhs, rhs, types), "text": lines[ln - 1].strip()[:200]})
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
    if "--f3" in sys.argv:
        ops = json.load(open(sys.argv[sys.argv.index("--f3") + 1]))
        reported = {(r["file"].split("src/", 1)[1], r["line"]) for r in ops["sites"]}
        lex = []
        for name in sorted(os.listdir(src)):
            if name.endswith((".cu", ".cpp")):
                lex += scan_products(os.path.join(src, name), name, reported)
        with open(out, "w") as f:
            json.dump({"tree": tree, "warnings_dir": wdir, "ubsan_ops": sys.argv[sys.argv.index("--f3") + 1],
                       "n_narrowing": len(sites), "n_ubsan": len(ops["sites"]), "n_lexical_only": len(lex),
                       "narrowing_sites": sites, "ubsan_sites": ops["sites"], "lexical_only_sites": lex}, f, indent=1)
        print("narrowing", len(sites), "ubsan", len(ops["sites"]), "lexical only", len(lex),
              "lexical only without an outside rule", sum(not r["why"] for r in lex))
        return
    with open(out, "w") as f:
        json.dump({"tree": tree, "warnings_dir": wdir, "n_sites": len(sites),
                   "n_explicit": sum(r["kind"] == "explicit" for r in sites),
                   "n_implicit": sum(r["kind"] == "implicit" for r in sites), "sites": sites}, f, indent=1)
    print("sites", len(sites), "explicit", sum(r["kind"] == "explicit" for r in sites),
          "implicit", sum(r["kind"] == "implicit" for r in sites),
          "implicit in included headers", sum(r["kind"] == "implicit" and not r["in_scanned_files"] for r in sites))


if __name__ == "__main__":
    main()
