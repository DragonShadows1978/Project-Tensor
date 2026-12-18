"""NARROW-F1 operand census over the entries NARROW-I1 touches: last-axis and fixed-axis shape reads with the rank
guard that precedes each (R-F1), early returns ahead of the M/N refusals (R-F6), the gather/blend/tile index loops
(R-F2 to R-F4), in-repo callers and the consumer sites (grep only).

  python3 -B -P scripts/narrowf1_opcensus.py <tensor_cuda tree> <out.json>

Prior art: no prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

ENTRIES = [
    ("src/kernels.cu", "NDArray apa_quantize_gather("),
    ("src/kernels.cu", "NDArray apa_blend_softmax(const NDArray& bulk"),
    ("src/kernels.cu", "NDArray apa_blend_softmax_sink("),
    ("src/kernels.cu", "static int64_t validate_int4_weight("),
    ("src/kernels.cu", "static void validate_int4_x("),
    ("src/kernels.cu", "NDArray int4_linear_fused("),
    ("src/kernels.cu", "static inline void validate_intn_weight("),
    ("src/kernels.cu", "NDArray intn_linear_fused("),
    ("src/kernels.cu", "static inline void validate_mxfp4_weight("),
    ("src/kernels.cu", "static inline void validate_mxfp4_expert_weight("),
    ("src/kernels.cu", "static NDArray mxfp4_linear_launch("),
    ("src/kernels.cu", "NDArray mxfp4_linear(const NDArray& x"),
    ("src/kernels.cu", "NDArray mxfp4_linear_expert(const NDArray& x"),
    ("src/gemm_apa.cu", "SbShape validate(const NDArray& q"),
    ("src/gemm_apa.cu", "void validate_cached_k(const NDArray& k"),
    ("src/gemm_apa.cu", "NDArray apa_gemm_selective_attention("),
    ("src/gemm_apa.cu", "apa_gemm_selective_debug(const NDArray& q"),
    ("src/bindings.cpp", '.def("sort", [](Tensor& t, bool descending)'),
    ("src/bindings.cpp", 'm.def("apa_quantize_gather", [](Tensor& r'),
    ("src/bindings.cpp", 'm.def("apa_blend_softmax", [](Tensor& bulk'),
    ("src/bindings.cpp", 'm.def("apa_blend_softmax_sink", [](Tensor& bulk'),
    ("src/bindings.cpp", 'm.def("apa_gemm_selective_attention",'),
    ("src/bindings.cpp", 'm.def("apa_gemm_selective_attention_cached",'),
    ("src/bindings.cpp", 'm.def("apa_gemm_selective_debug",'),
]
READ = re.compile(r"\b(\w+)(?:\.data\(\))?\.shape(?:\(\))?(?:\.back\(\)|\[\s*([^\]]+?)\s*\])")
GUARD = re.compile(r"\b(\w+)\.(?:ndim\(\)\s*(?:!=|<|==|<=)\s*\d|shape\(\)\.empty\(\)|shape\.empty\(\))")
LOOPS = [("apa_qg_kernel", r"int mid = [^;]+;"),
         ("apa_blend_softmax_kernel2", r"for \((?:int|int64_t) j = [^;]+; j < \w+; j \+= nt\)"),
         ("apa_blend_softmax_sink_kernel", r"for \((?:int|int64_t) j = [^;]+; j < \w+; j \+= nt\)"),
         ("int4_gemm_fused_kernel", r"for \((?:int|int64_t) k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)|int k[xw] = [^;]+;"),
         ("intn_gemm_fused_kernel", r"for \((?:int|int64_t) k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)|int k[xw] = [^;]+;"),
         ("mxfp4_gemm_kernel", r"for \((?:int|int64_t) k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)|int k[xw] = [^;]+;")]
CALLERS = r"apa_quantize_gather|apa_blend_softmax|int4_linear_fused|intn_linear_fused|mxfp4_linear|" \
          r"apa_gemm_selective_attention|apa_gemm_selective_debug|\.sort\("
ENTRY_NAMES = re.compile(r"\b(apa_quantize_gather|apa_blend_softmax(_sink)?|int4_linear_fused|intn_linear_fused|"
                         r"mxfp4_linear(_expert)?|apa_gemm_selective_attention(_cached)?|apa_gemm_selective_debug)\b")
CONSUMER_ROOTS = ["/mnt/ForgeRealm/GraftRepository/core", "/mnt/ForgeRealm/GRAPA-Native-LLM",
                  "/mnt/ForgeRealm/Project-Voice/engine"]


def span(src, sig):
    i = src.index(sig)
    j = src.index("{", i)
    depth, k = 0, j
    while True:
        c = src[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i, k
        k += 1


def lineno(src, pos):
    return src.count("\n", 0, pos) + 1


def grep(argv):
    r = subprocess.run(["/usr/bin/grep"] + argv, capture_output=True, text=True, timeout=300)
    return r.returncode, r.stdout.splitlines()


def main():
    tree, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    srcs = {}
    entries = []
    for f, sig in ENTRIES:
        src = srcs.setdefault(f, open(os.path.join(tree, f)).read())
        a, b = span(src, sig)
        body = src[a:b]
        reads, guards = [], []
        for m in GUARD.finditer(body):
            guards.append({"operand": m.group(1), "line": lineno(src, a + m.start()),
                           "text": src.split("\n")[lineno(src, a + m.start()) - 1].strip()})
        for m in READ.finditer(body):
            ln = lineno(src, a + m.start())
            op = m.group(1)
            prior = [g for g in guards if g["line"] <= ln and g["operand"] == op]
            reads.append({"operand": op, "index": m.group(2) or "back()", "line": ln,
                          "text": src.split("\n")[ln - 1].strip(), "rank_guard_before": prior[:1]})
        rets = [{"line": lineno(src, a + m.start()), "text": src.split("\n")[lineno(src, a + m.start()) - 1].strip()}
                for m in re.finditer(r"\breturn\b", body)]
        mn = [lineno(src, a + m.start()) for m in re.finditer(r'check_int_value\([^,]+, "[MN][ (=]', body)]
        entries.append({"file": f, "signature": sig, "first_line": lineno(src, a), "last_line": lineno(src, b),
                        "shape_reads": reads, "rank_guards": guards, "returns": rets, "mn_check_lines": mn,
                        "returns_before_mn_checks": [r for r in rets if mn and r["line"] < min(mn)]})
    kern = srcs.setdefault("src/kernels.cu", open(os.path.join(tree, "src/kernels.cu")).read())
    loops = []
    for name, rx in LOOPS:
        a, b = span(kern, "__global__ void " + name + "(") if name != "apa_qg_kernel" else \
            span(kern, "__global__ void apa_qg_kernel(")
        for m in re.finditer(rx, kern[a:b]):
            loops.append({"kernel": name, "line": lineno(kern, a + m.start()), "text": m.group(0)})
    rc, l82 = grep(["-n", r"shape().back()\|shape\[nd-1\]\|(lo + hi)\|k0 +\|K == 0",
                    os.path.join(tree, "src/kernels.cu"), os.path.join(tree, "src/bindings.cpp")])
    rc_pkg, pkg = grep(["-rn", "-E", CALLERS, os.path.join(tree, "tensor_cuda"), "--include=*.py"])
    cons = {}
    for root in CONSUMER_ROOTS:
        rcc, hits = grep(["-rn", "-E", CALLERS, root, "--include=*.py", "--exclude-dir=__pycache__",
                          "--exclude-dir=.git", "--exclude-dir=WorkTree", "--exclude-dir=artifacts", "--exclude-dir=Fork"])
        cons[root] = {"grep_rc": rcc, "hits": [h for h in hits if ENTRY_NAMES.search(h)],
                      "sort_hits_count": sum(".sort(" in h for h in hits)}
    res = {"tree": tree, "entries": entries, "index_loops": loops, "l82_grep": {"rc": rc, "hits": l82},
           "package_callers": {"rc": rc_pkg, "hits": pkg}, "consumer_sites": cons}
    json.dump(res, open(out, "w"), indent=1)
    for e in entries:
        un = [(r["operand"], r["index"], r["line"]) for r in e["shape_reads"] if not r["rank_guard_before"]]
        print(e["signature"][:45], "reads", len(e["shape_reads"]), "unguarded", un, "returns<MN",
              [r["line"] for r in e["returns_before_mn_checks"]])
    for lp in loops:
        print(lp)
    print("l82", rc, len(l82), "pkg", len(pkg), {k: len(v["hits"]) for k, v in cons.items()})


if __name__ == "__main__":
    main()
