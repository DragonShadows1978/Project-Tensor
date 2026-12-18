"""ENG8-A GA7 text rows (F01, F02, F04, F06) on Build B's and Build E's source trees.

  python3 -B -P scripts/eng8a_ga7.py <B tree> <E tree>      -> artifacts/eng8a/GA7_TEXT.json
F01: core.h's SB2 paragraph no longer says "gathered" or "skinny BF16 GEMM batches". F06: gemm_apa_refine.cuh cites
Harris (2007) and Luitjens (2014). F04: gemm_apa.cu holds static_assert(kThreads % 32 == 0, ...) next to kThreads = 256.
F02: the routing statement and the budget's value are B's with only the two names changed (token compare).
The F04 compile-fail row is mutant mA10's build (MUTANT_RESULTS.json).

Prior art: no prior art known to me beyond grep-style checks.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(tree, rel):
    return open(os.path.join(tree, rel)).read()


def toks(s):
    return re.findall(r"[A-Za-z_]\w*|\d+\w*|\S", s)


def main():
    b, e = sys.argv[1], sys.argv[2]
    rows = {}
    for arm, t in (("B", b), ("E", e)):
        core = read(t, "tensor_cuda/include/tc/core.h")
        para = core[core.index("// APAMQ-SB1 speed path."):core.index("NDArray apa_gemm_selective_attention(")]
        refine = read(t, "tensor_cuda/src/gemm_apa_refine.cuh")
        gemm = read(t, "tensor_cuda/src/gemm_apa.cu")
        rows[arm] = {
            "F01_gathered_or_skinny_in_SB2_doc": bool(re.search(r"gathered|skinny BF16 GEMM", para)),
            "F06_harris_2007": "Harris" in refine and "2007" in refine,
            "F06_luitjens_2014": "Luitjens" in refine and "2014" in refine,
            "F04_static_assert": bool(re.search(r"static_assert\(kThreads % 32 == 0", gemm)),
            "F04_kThreads_256": "constexpr int kThreads = 256;" in gemm,
        }
    gb, ge = read(b, "tensor_cuda/src/gemm_apa.cu"), read(e, "tensor_cuda/src/gemm_apa.cu")
    pick = lambda s, a, z: s[s.index(a):s.index(z, s.index(a))]
    rb = pick(gb, "const int capacity = compact_capacity(chunk_valid, zthr);", "int64_t matrix_elems")
    re_ = pick(ge, "const int capacity = compact_capacity(chunk_valid, zthr);", "int64_t matrix_elems")
    renamed = rb.replace("kSparseGatherBudget", "kDenseRoutingBudget").replace("gather_bytes", "routing_bytes")
    vb = re.search(r"kSparseGatherBudget = ([^;]+);", gb).group(1)
    ve = re.search(r"kDenseRoutingBudget = ([^;]+);", ge).group(1)
    f02 = {"routing_tokens_equal_after_rename": toks(renamed) == toks(re_), "budget_value_B": vb, "budget_value_E": ve,
           "budget_value_equal": vb == ve, "old_name_absent_in_E": "kSparseGatherBudget" not in ge}
    e_ok = (not rows["E"]["F01_gathered_or_skinny_in_SB2_doc"] and rows["E"]["F06_harris_2007"] and
            rows["E"]["F06_luitjens_2014"] and rows["E"]["F04_static_assert"] and rows["E"]["F04_kThreads_256"] and
            all(f02[k] for k in ("routing_tokens_equal_after_rename", "budget_value_equal", "old_name_absent_in_E")))
    res = {"rows": rows, "F02": f02, "B_shows_items_live": rows["B"]["F01_gathered_or_skinny_in_SB2_doc"] and
           not rows["B"]["F04_static_assert"] and not rows["B"]["F06_luitjens_2014"], "verdict": "PASS" if e_ok else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng8a/GA7_TEXT.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
