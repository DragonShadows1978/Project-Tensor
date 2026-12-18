"""NARROW-S0 scan: ENG6's narrowing scanner (byte-identical copy in eng6_copy/) run on this base, headers included.

  python3 -B -P artifacts/narrow_s0/narrows0_scan.py <tensor_cuda tree> <wconv log dir> <out.json>

Adds to the copied scanner, without editing it: explicit casts in src/*.cuh, src/apa_spo/*.cuh, include/tc/*.h and
tests/support/*.c; the WARN pattern widened to include/ paths; the enclosing function of each implicit site from the
log's "In function" line; a source-type reading per site; a role per site.
Prior art: GCC -Wconversion; CERT C INT31-C; ENG6-F2's scanner (eng6:scripts/eng6_narrowscan.py). No prior art known
to me for the wrapper.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "eng6_copy"))
import eng6_narrowscan as ns  # noqa: E402
from eng6_divscan import blank  # noqa: E402

ns.WARN = re.compile(ns.WARN.pattern.replace(r"^(src/", r"^((?:src|include)/", 1))
INFN = re.compile(r"^((?:src|include)/[\w/]+\.(?:cu|cuh|cpp|h)): In (?:member )?function ‘(.*)’:")


def implicit_functions(wdir):
    out = {}
    for name in sorted(os.listdir(wdir)):
        if not name.endswith((".wconv.txt", ".cppw.txt")):
            continue
        cur = {}
        for line in open(os.path.join(wdir, name), encoding="utf-8", errors="replace"):
            m = INFN.match(line)
            if m:
                cur[m.group(1)] = m.group(2)
                continue
            m = ns.WARN.match(line)
            if m:
                key = (m.group(1), int(m.group(2)), int(m.group(3)))
                out.setdefault(key, cur.get(m.group(1)))
                fm = re.search(r"conversion from ‘([^’]*)’(?: \{aka ‘([^’]*)’\})?", line)
                out[key + ("from",)] = (fm.group(2) or fm.group(1)) if fm else None
    return out


def source_type(row, env_cache, tree):
    if row["kind"] == "implicit":
        return row.get("from_type") or "64-bit (from the warning)"
    op = row.get("operand") or ""
    if re.search(r"\.shape\s*\[|shape\(\)\s*\[|\bshape\[", op) or "numel()" in op or "extent" in op:
        return "int64_t (operand extent or element count)"
    if re.search(r"\.size\(\)", op):
        return "size_t (container size)"
    path = os.path.join(os.path.dirname(tree), row["file"])
    key = path
    if key not in env_cache:
        raw = open(path, encoding="utf-8", errors="replace").read()
        env_cache[key] = (blank(raw), ns.function_spans(blank(raw)))
    s, spans = env_cache[key]
    lines = s.split("\n")
    pos = sum(len(l) + 1 for l in lines[:row["line"] - 1]) + row["col"] - 1
    f = next((a for a, b in spans if a <= pos <= b), None)
    if f is None:
        return "unknown"
    env = ns.declarations(s[f:pos])
    types = sorted({env[i] for i in re.findall(r"[A-Za-z_]\w*", op) if i in env})
    return " / ".join(types) if types else "unknown (no declaration found in the enclosing function)"


def role(f):
    if f.startswith("tensor_cuda/tests/"):
        return "harness"
    if f.endswith("bwd_selftest.cpp"):
        return "test (in-module self-test)"
    if f.endswith((".cuh", ".h")):
        return "header"
    return "product"


def main():
    tree, wdir, out = (os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3])
    src = os.path.join(tree, "src")
    sites = []
    for name in sorted(os.listdir(src)):
        if name.endswith((".cu", ".cpp")):
            sites += ns.scan_explicit(os.path.join(src, name), "tensor_cuda/src/" + name)
    hdrs = sorted([("src", n) for n in os.listdir(src) if n.endswith(".cuh")] +
                  [("src/apa_spo", n) for n in os.listdir(os.path.join(src, "apa_spo")) if n.endswith(".cuh")] +
                  [("include/tc", n) for n in os.listdir(os.path.join(tree, "include/tc")) if n.endswith(".h")] +
                  [("tests/support", n) for n in os.listdir(os.path.join(tree, "tests/support")) if n.endswith(".c")])
    for d, n in hdrs:
        sites += ns.scan_explicit(os.path.join(tree, d, n), f"tensor_cuda/{d}/{n}")
    imp = ns.scan_warnings(wdir, tree)
    fn = implicit_functions(wdir)
    for r in imp:
        k = (r["file"][len("tensor_cuda/"):], r["line"], r["col"])
        r["function"] = fn.get(k)
        r["from_type"] = fn.get(k + ("from",))
    sites += imp
    cache = {}
    for r in sites:
        r["id"] = f"{r['file'][len('tensor_cuda/'):]}:{r['line']}:{r['col']}"
        r["role"] = role(r["file"])
        r["to_type"] = r.get("to") or r.get("cast", "").strip("()").replace("static_cast<", "").rstrip(">").strip()
        r["source_type"] = source_type(r, cache, tree)
    n_hdr_exp = sum(r["kind"] == "explicit" and r["role"] in ("header", "harness") for r in sites)
    with open(out, "w") as f:
        json.dump({"tree": tree, "warnings_dir": wdir, "n_sites": len(sites),
                   "n_explicit": sum(r["kind"] == "explicit" for r in sites),
                   "n_implicit": sum(r["kind"] == "implicit" for r in sites),
                   "n_explicit_in_headers_or_harness": n_hdr_exp, "sites": sites}, f, indent=1)
    roles = {}
    for r in sites:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    print("sites", len(sites), "explicit", sum(r["kind"] == "explicit" for r in sites), "implicit",
          sum(r["kind"] == "implicit" for r in sites), "explicit in headers/harness", n_hdr_exp, "roles", roles)


if __name__ == "__main__":
    main()
