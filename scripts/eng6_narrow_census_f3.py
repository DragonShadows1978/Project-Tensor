"""ENG6-F3 census: NARROW_CENSUS_F3.json over the pre-F3 tree (EF3, reviewed by ENG6-REV3), fixes cited in EF4.

  python3 -B -P scripts/eng6_narrow_census_f3.py <narrowscan --f3 output> <EF4 tensor_cuda tree> <out.json>

Three patterns (orders/ENG6_F3_REVIEW3_HARDENING.md, census extension):
  narrowing   F2's pattern (scripts/eng6_narrowscan.py): each EF3 site is mapped to its pre-F2 line (difflib over the
              two trees) and carries NARROW_CENSUS_F2's class; F2's defects are now guarded by F2's refusal; the four
              rows ENG6-REV3 reclassified become defects of F3 (their downstream ceiling).
  ceiling     a signed addition or subtraction that feeds a host division (x + k - 1) / k, from GCC's UBSan points
              (scripts/eng6_ubsanops.py), 32- or 64-bit.
  product     every signed host multiplication from GCC's UBSan points, 32-bit (re-multiplication after narrowing) or
              64-bit (unchecked extent products).
Lexical product sites that GCC did not report (macro lines, unsigned or constant operands, pointer declarators) are
listed with a class too. Included .cuh headers stay outside the registered glob (ENG-NARROW-RESIDUALS).
Bound used for cannot_overflow: one allocation is below 2^39 bytes; an NDArray constructor refuses a shape whose
nonzero extents' byte product overflows int64 (kernels.cu, "nonzero extents count next to zero"), so a product of any
subset of a constructed array's extents fits int64; reshape views are not constructed and are not covered by it.

Prior art: no prior art known to me for the table itself; the classes are the order's (as Z1's DIV_CENSUS.json).
"""
import difflib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F1A1 = "/tmp/eng6_f3/f1a1_tree/tensor_cuda/src"
EF3 = "/tmp/eng6_f3/ef3_tree/tensor_cuda/src"
G, C, D = "guarded", "cannot_overflow", "defect"
NBLK = "(n + k - 1) / k over the element count n of a buffer the launch covers (allocated, below 2^39 elements)"
INTS = "both operands are int (each below 2^31): the int64 product is below 2^62"
REV3_RECLASS = {("kernels.cu", 6454): "fused_sdpa_noncausal: Lq <= INT_MAX, but (Lq + 63) / 64 overflows int",
                ("kernels.cu", 8344): "apa_int4_sdpa_noncausal: Lq <= INT_MAX, but (Lq + 63) / 64 overflows int",
                ("kernels.cu", 8120): "apa_selective_int4: S <= INT_MAX, but (S + 2047) / 2048 and the wave layout's "
                                      "ceilings overflow int",
                ("kernels.cu", 4247): "apa_selective_bwd_bk3_cuda: S, L <= INT_MAX, but ((KY ? S : L) + 15) / 16 "
                                      "overflows int",
                ("kernels.cu", 4248): "as :4247"}
REV3_COLS = {8120: [17], 4247: [56], 4248: [40]}
FIX = {
    "int4_layout": "const int raw = (int)ceil_div_nonneg(S, num_parts);",
    "int4_fixed": "num_parts = (int)ceil_div_nonneg(S, part_keys);",
    "int4_wanted": "const int wanted = rows > 0 ? (int)ceil_div_nonneg(TC_APA_SM_COUNT, rows) : 1;",
    "int4_keys": "check_int_value(entry, \"split-K partition width ceil(ceil(S / parts) / 128) * 128\", keys64);",
    "splitk": "int num_parts = checked_split_parts(entry, \"split-K part count ceil(S / 2048)\", ceil_div_nonneg(S, part_keys));",
    "splitk_rows": "const NDArray* sinks, float scale, float zthr, bool is_causal, const char* entry, int rows,",
    "rows_attn": "check_int_value(\"apa_selective_attention\", \"rows B * H * L\", rows64);",
    "rows_sink": "check_int_value(\"apa_selective_attention_sink\", \"rows B * H * L\", rows64);",
    "rows_train": "check_int_value(\"apa_selective_fwd_train\", \"rows B * H * L\", rows64);",
    "rows_bwd": "check_int_value(\"apa_selective_bwd\", \"rows B * H * L\", rows64);",
    "bk2": "const int kv_rows=(int)check_kv_rows(\"apa_selective_bwd_bk2\", B, KVH, S);",
    "bk3": "bk3::backward<KY,DT><<<dim3((unsigned)ceil_div_nonneg(KY?S:L,16),B*(KY?KVH:H)),128>>>(",
    "intn": "const int64_t kb = checked_extent_mul(where, \"packed bits K * bits\", K, bits);",
    "intn_add": "if (__builtin_add_overflow(kb, (int64_t)7, &r))",
    "kvpack": "int64_t rows = checked_extent_product(\"kv_int4_pack\", \"rows B * KV * S\", {B, KV, S});",
    "axis": "outer = numel_of(Shape(shape.begin(), shape.begin() + axis));",
    "axis_inner": "inner = numel_of(Shape(shape.begin() + axis + 1, shape.end()));",
    "qtile": "const int num_qtiles = (int)ceil_div_nonneg(Lq, qtile::kTQ);",
    "int4_rows": "const int64_t rows64 = saturating_extent_product({B64, H64, L64});",
    "int4_split": "checked_split_parts(\"apa_selective_int4\", \"split-K part count\", layout.split_parts);",
    "conv": "if (__builtin_mul_overflow((int64_t)d.C * kh, (int64_t)kw, &ckk))",
    "flatten": "if (__builtin_mul_overflow(merged, a.shape()[d], &merged))",
}
FIX_FILE = {"conv": "conv.cu", "flatten": "ops.cpp"}

K = {
    664: (C, NBLK), 792: (C, "4 * i with i an element index below the array's element count"), 801: (C, "as :792"),
    2895: (D, "apa_int4_fixed_partition_layout: (S + 2047) / 2048 in int overflows for S > 2^31 - 2048", "int4_fixed"),
    2903: (D, "apa_int4_wave_partition_layout: (56 + rows - 1) / rows in int overflows for rows > 2^31 - 56 "
              "(apa_int4_decode_plan admits rows up to 2^31 - 1)", "int4_wanted"),
    2907: (D, "wave layout: (S + parts - 1) / parts in int", "int4_layout"),
    2908: (D, "wave layout: ((raw + 127) / 128) * 128 in int (raw + 127 and the product overflow near 2^31)",
           "int4_keys"),
    2909: (D, "wave layout: (S + part_keys - 1) / part_keys in int", "int4_fixed"),
    2959: (C, "S >= 1 here (apa_int4_stats_partition_keys_override returns 0 unless S >= 1), so S - 1 >= 0"),
    2989: (G, "callers pass rows > 0 with B * H * L <= INT_MAX checked in int64 first, so every partial product is "
              "<= rows (removed in EF4: rows is passed in)", "splitk_rows"),
    2994: (D, "apa_selective_splitk_dispatch: (S + 2047) / 2048 in int overflows for S > 2^31 - 2048; a part count "
              "above 65535 also exceeds the grid y limit (ENG6R3-F01)", "splitk"),
    3001: (C, "rows <= 2^31, num_parts <= 2^20, VD <= 512: below 2^60"), 3002: (C, "as :3001"),
    3003: (C, "as :3001"),
    3058: (D, "apa_selective_attention: int rows = B * H * L re-multiplied in int; B * H overflows when L = 0 "
              "(ENG6R3-F02)", "rows_attn"),
    3374: (D, "apa_selective_attention_sink: as :3058", "rows_sink"),
    3748: (D, "apa_selective_fwd_train: as :3058", "rows_train"),
    3800: (D, "apa_selective_bwd: as :3058", "rows_bwd"),
    3963: (G, "apa_selective_bwd_bk1_cuda's only caller apa_selective_bwd_variant refuses every extent <= 0 and "
              "B * H * L > 2147483647 first (ops.cpp:1450-1452)"),
    4309: (D, "apa_selective_bwd_bk3_cuda: ((KY ? S : L) + 15) / 16 in int overflows for S or L > 2^31 - 16 "
              "(ENG6R3-F01's :4295 site)", "bk3"),
    4671: (G, "out(bulk.shape) is constructed first (kernels.cu:4670): B * H * L is a product of a subset of its "
              "extents"),
    4783: (C, "a zero factor gives 0; with both nonzero, packed [N, K / 2] is allocated, so N * K <= 2 * its bytes "
              "(PRODUCT_CENSUS_F2)"),
    4933: (C, "the GEMV launch runs only with M, N, K > 0, so packed [N, K / 2] is allocated: N below 2^39"),
    4934: (C, "as :4933"), 4961: (C, "as :4933 (M: x is allocated and non-empty)"), 4962: (C, "as :4961"),
    4963: (C, "as :4961"),
    5155: (G, "w8a16_matmul refuses M, N, K > INT_MAX first (NARROW_CENSUS_F2 row 5102)"),
    5179: (D, "intn_packed_bytes: K * bits + 7 unchecked; K is admitted up to the validator's checks "
              "(ENG6R3-F03)", "intn"),
    5260: (C, "as :4783 (intn packed [N, bytes] allocated when both are nonzero)"),
    5376: (C, "as :4933 (intn GEMV)"), 5377: (C, "as :4933"), 5403: (C, "as :4961"), 5404: (C, "as :4961"),
    5405: (C, "as :4961"), 5627: (C, "as :4933 (mxfp4 GEMV)"), 5628: (C, "as :4933"), 5653: (C, "as :4961"),
    5654: (C, "as :4961"), 5655: (C, "as :4961"),
    5786: (D, "kv_int4_pack: rows = B * KV * S unchecked; a zero-extent view with B * KV above 2^63 overflows "
              "(ENG6R3-F03)", "kvpack"),
    5799: (C, "rows * (D / 2) is the element count of packed, constructed just before"),
    5826: (G, "out({B, KV, n, D}) is constructed first (kernels.cu:5825)"),
    5828: (G, "B * KV, kernel argument; out({B, KV, n, D}) constructed first and the launch runs only when total > 0"),
    6188: (D, "axis_split: outer *= shape[d] unchecked; a zero-extent view overflows (ENG6R3-F03)", "axis"),
    6189: (D, "axis_split: inner *= shape[d], as :6188", "axis_inner"),
    6202: (G, "reduce_arg constructs out(os) first; outer * inner is a product of its extents"),
    6209: (G, "cumsum_nd constructs out(a.shape) first; outer * inner is a product of a subset of its extents"),
    6578: (C, "fused_sdpa_noncausal: k must be [B, H, Lk, D] with Lk > 0 and D > 0, so B * H is bounded by k's "
              "element count; Lq > 0 makes q non-empty and Lq = 0 gives 0"),
    7389: (G, "apa_selective_int4_splitk_dispatch's caller returns at rows64 == 0 and refuses rows64 > INT_MAX "
              "first, so every partial product is <= rows64"),
    7398: (C, "rows <= 2^31 and parts <= 2^24: below 2^55; EF4 also refuses parts > 65535 before allocation",
           "int4_split"),
    7400: (C, "as :7398"), 7402: (C, "as :7398 times VD <= 512"), 7406: (C, "as :7398"), 7408: (C, "as :7398"),
    7413: (C, INTS),
    8162: (D, "qtile_launch_sdpa (fused_sdpa_noncausal): (Lq + 63) / 64 in int overflows for Lq > 2^31 - 64 "
              "(ENG6R3-F01)", "qtile"),
    8163: (C, "B * H * num_qtiles <= B * H * Lq = rows64 <= INT_MAX"),
    8182: (G, "the workspace's codes [batch, kv_heads, capacity, (D + 1) / 2] were constructed at its creation"),
    8183: (G, "nrows64 <= capacity (the caller refuses S > capacity first), so vectors <= the codes' rows"),
    8184: (G, "as :8183"),
    8237: (D, "apa_selective_attention_int4_impl: rows64 = B64 * H64 * L64 unchecked; q view [2, 2^62, 0, 2] "
              "overflows (ENG6R3-F03)", "int4_rows"),
    8238: (C, "k is [B, KVH, S, D] with KVH, S, D > 0: B * KVH * S is bounded by k's element count"),
    8283: (C, "nkeys64 bounded by k's element count (:8238)"),
    8367: (C, "D <= TC_APA_MAXD (512) at workspace creation"),
    8420: (C, "rows <= INT_MAX and parts <= 2^24: below 2^55"),
    8468: (C, "apa_int4_sdpa_noncausal: k is [B, H, Lk, D] with Lk > 0 and D > 0, as :6578"),
    8469: (C, "k's element count bounds B * H * Lk"), 8503: (C, "nkeys64 bounded by k's element count"),
    8512: (D, "apa_int4_sdpa_noncausal: (Lq + 63) / 64 in int (ENG6R3-F01)", "qtile"),
    8513: (C, "B * H * num_qtiles <= rows64 <= INT_MAX"),
    8567: (C, "pack grid (nkeys64 + 3) / 4, nkeys64 bounded by k's element count"),
    8974: (C, "out.numel() of a constructed array times the element size: its byte count"),
    8975: (G, "formed only when nbytes > 0 (every extent >= 1), bounded by the cache's byte count (BWD-F2 R7)"),
    9029: (C, "as :8974"), 9031: (G, "as :8975"),
    9697: (G, "apa_sp refuses every extent <= 0 and B > INT_MAX / H / L first (NARROW_CENSUS_F2 row 9553)"),
    9879: (C, "evaluated only after B, H, L > 0 in the same condition (short-circuit): q non-empty, products fit"),
    9885: (C, "L <= INT_MAX (checked at :9879), int64 sum"),
    9889: (G, "B * H * L <= 2147483647 checked at :9879"),
    9893: (G, "(L + 15) / 16 in int64 with L <= INT_MAX; B * H <= 65535 checked at :9879"),
}
KOP = {("kernels.cu", 4309, "MUL"): (G, "grid y B * (KY ? KVH : H) <= B * H <= B * H * L <= INT_MAX with L >= 1 "
                                         "(apa_selective_bwd_variant, ops.cpp:1450-1452)")}
K4085 = {0: "bk2", 875: "bk2", 884: "bk2", 2730: "bk2", 2739: "bk2"}
OTHER = {
    "bindings.cpp": {1255: (G, "from_dlpack: checked_numel runs first (bindings.cpp:1242); with numel > 0 every "
                               "extent is >= 1 and each partial product is <= numel")},
    "conv.cu": {27: (C, NBLK), 152: (C, "2 * ph with |ph| < 2^31"), 153: (C, "as :152"),
                171: (D, "im2col: (int64_t)C * kh * kw with caller-supplied kh, kw up to 2^31 - 1 overflows int64 "
                         "(ENG6R3-F03)", "conv")},
    "dda.cu": {248: (C, NBLK)},
    "gemm_apa.cu": {110: (C, "validate() refuses every extent <= 0 first (gemm_apa.cu:88-90): q and k are non-empty "
                             "and these are products of their extents"), 111: (C, "as :110"), 112: (C, "as :110"),
                    196: (C, INTS), 197: (C, INTS), 198: (C, INTS), 437: (C, INTS), 438: (C, NBLK),
                    457: (C, "n <= kRefinePairChunk (262144)"), 501: (C, INTS), 502: (C, INTS), 503: (C, INTS),
                    723: (C, NBLK),
                    732: (G, "s.rows = B * H * L <= INT_MAX validated (gemm_apa.cu:114-116), lc <= L, L >= 1"),
                    733: (G, "s.group * lc <= M <= INT_MAX validated (gemm_apa.cu:114-116)"), 748: (C, INTS),
                    749: (C, NBLK), 766: (C, NBLK), 786: (C, NBLK), 830: (C, INTS), 831: (C, NBLK)},
    "matmul.cu": {141: (G, "extent > INT_MAX / batch is refused first (matmul.cu:135)"),
                  206: (C, "the plan refuses M, N, K > INT_MAX first (matmul.cu:114)")},
    "ops.cpp": {739: (C, INTS), 740: (C, INTS), 836: (C, "k, n <= INT_MAX by the matmul plan"),
                1313: (D, "flatten: merged *= extent unchecked; a zero-extent view [2^40, 2^30, 0] flattened over its "
                          "first two axes overflows (the census's product pattern)", "flatten"),
                1451: (C, "as kernels.cu:9879 (short-circuit after every extent > 0)")},
    "paint_bake.cu": {365: (C, NBLK), 442: (C, NBLK)},
    "paint_inpaint.cu": {186: (C, "a subtraction, not a ceiling: an extent (>= 0) minus 1"), 193: (C, NBLK)},
    "paint_raster.cu": {347: (C, NBLK), 395: (C, NBLK), 414: (C, INTS), 422: (C, NBLK), 463: (C, NBLK)},
    "terrain.cu": {2097: (C, NBLK), 2204: (C, INTS), 2207: (C, NBLK)},
    "terrain_objects.cu": {427: (C, INTS), 431: (C, NBLK)},
}
LEX = {("kernels.cu", 4091): (G, "bk1 launch B * H * L: as :3963 (GCC reports it at the DISPATCH_FLOAT line :4085)"),
       ("kernels.cu", 4099): (D, "bk2 launch B * KVH * S in int: the variant bounds B * H * L and S, not B * KVH * S "
                                 "(GCC reports it at :4085)", "bk2"),
       ("kernels.cu", 5833): (G, "as :5828"),
       ("kernels.cu", 8164): (C, "as :8163"),
       ("kernels.cu", 8424): (C, "as :8420"), ("kernels.cu", 8426): (C, "as :8420"),
       ("terrain_objects.cu", 428): (C, INTS),
       ("gemm_apa.cu", 655): ("outside: not a signed integer multiplication (pointer declarator, dereference, unsigned "
                              "size_t or compile-time constant operands)", "floating: the chain starts at (double)full.B"),
       ("kernels.cu", 9699): ("outside: not a signed integer multiplication (pointer declarator, dereference, unsigned "
                              "size_t or compile-time constant operands)", "dereference *selected after if (selected)")}


def ef4_lines(tree, fname, anchor):
    lines = open(os.path.join(tree, "src", fname)).read().split("\n")
    return [i + 1 for i, l in enumerate(lines) if anchor in l]


def main():
    scan = json.load(open(sys.argv[1]))
    ef4 = sys.argv[2]
    f2 = json.load(open(os.path.join(ROOT, "artifacts/eng6/NARROW_CENSUS_F2.json")))
    f2rows = {}
    for r in f2["rows"]:
        f, ln = r["site"].split("src/")[1].split(":")
        f2rows.setdefault((f, int(ln)), []).append(r)
    maps = {}

    def to_f1a1(f, ln):
        if f not in maps:
            a = open(os.path.join(F1A1, f)).read().split("\n")
            b = open(os.path.join(EF3, f)).read().split("\n")
            m = {}
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        m[j1 + k + 1] = i1 + k + 1
            maps[f] = m
        return maps[f].get(ln)

    def fixrow(cls, why, key):
        row = {"class": cls, "check_or_reason": why}
        if key:
            anchor = FIX[key]
            row["fixed_in_EF4"] = {"anchor": anchor, "ef4_lines": ef4_lines(ef4, FIX_FILE.get(key, "kernels.cu"),
                                                                            anchor)}
        return row

    rows = []
    for s in scan["narrowing_sites"]:
        f = s["file"].split("src/", 1)[1]
        base = {"pattern": "narrowing", "site": f"tensor_cuda/src/{f}:{s['line']}", "col": s["col"],
                "kind": s["kind"], "text": s["text"]}
        if s["kind"] == "implicit" and not s["in_scanned_files"]:
            rows.append(dict(base, **{"class": "outside the registered glob: an included .cuh header",
                                      "check_or_reason": "ENG-NARROW-RESIDUALS"}))
            continue
        o = to_f1a1(f, s["line"])
        prev = [r for r in f2rows.get((f, o), []) if r["col"] == s["col"]] or f2rows.get((f, o), [])
        if not prev:
            rows.append(dict(base, **{"class": "UNCLASSIFIED", "check_or_reason": "no F2 row"}))
            continue
        p = prev[0]
        row = dict(base, f2_site=p["site"])
        if (f, o) in REV3_RECLASS and s["col"] in REV3_COLS.get(o, [s["col"]]):
            row.update(fixrow(D, "ENG6R3-F01 reclassification: " + REV3_RECLASS[(f, o)], {
                6454: "qtile", 8344: "qtile", 8120: "int4_fixed", 4247: "bk3", 4248: "bk3"}[o]))
            row["f2_class"] = p["class"]
        elif p["class"] == D:
            row.update({"class": G, "check_or_reason": "F2 defect, guarded since EF3 by " +
                        str((p.get("fixed_in_EF3") or {}).get("refusal"))})
        else:
            row.update({"class": p["class"], "check_or_reason": p["check_or_reason"]})
        rows.append(row)
    for s in scan["ubsan_sites"]:
        f = s["file"].split("src/", 1)[1]
        base = {"pattern": s["pattern"], "site": f"tensor_cuda/src/{f}:{s['line']}", "col": s["col"], "op": s["op"],
                "width": s["width"], "types": s["types"], "operands": s["operands"], "text": s["text"]}
        if not s["in_scanned_files"]:
            rows.append(dict(base, **{"class": "outside the registered glob: an included .cuh header",
                                      "check_or_reason": "ENG-NARROW-RESIDUALS"}))
            continue
        if f == "kernels.cu" and s["line"] == 4085:
            if K4085.get(s["col"]) == "bk2":
                c = (D, "bk2 launch grid B * KVH * S in int (DISPATCH_FLOAT line; the source launch is :4099)", "bk2")
            else:
                c = (G, "bk1 launch grid B * H * L in int (DISPATCH_FLOAT line; source :4091): as :3963")
        elif (f, s["line"], s["op"]) in KOP:
            c = KOP[(f, s["line"], s["op"])]
        else:
            c = (K if f == "kernels.cu" else OTHER.get(f, {})).get(s["line"], ("UNCLASSIFIED", ""))
        rows.append(dict(base, **fixrow(c[0], c[1], c[2] if len(c) > 2 else None)))
    for s in scan["lexical_only_sites"]:
        f = s["file"]
        base = {"pattern": "product (lexical only)", "site": f"tensor_cuda/src/{f}:{s['line']}",
                "operands": [s["lhs"], s["rhs"]], "types": s["types"], "text": s["text"]}
        c = LEX.get((f, s["line"])) or (("outside: not a signed integer multiplication (pointer declarator, "
                                         "dereference, unsigned size_t or compile-time constant operands)", s["why"])
                                        if s["why"] else ("UNCLASSIFIED", ""))
        rows.append(dict(base, **fixrow(c[0], c[1], c[2] if len(c) > 2 else None)))
    counts = {}
    for r in rows:
        k = f"{r['pattern']}/{r['class']}"
        counts[k] = counts.get(k, 0) + 1
    defects = [r for r in rows if r["class"] == D]
    unfixed = [r["site"] for r in defects if not (r.get("fixed_in_EF4") or {}).get("ef4_lines")]
    out = {"tree": "pre-F3 tree (EF3, HEAD 986ecdb47 product 16dc96c2b, reviewed by ENG6-REV3); line numbers are that "
                   "tree's; fixes cite EF4 (this round's worktree)",
           "scanner": "scripts/eng6_narrowscan.py --f3 (F2's narrowing scan, a lexical product scan) merged with "
                      "scripts/eng6_ubsanops.py (GCC -fsanitize=signed-integer-overflow instrumentation points, "
                      "-fdump-tree-ubsan-lineno, -O0, on the host translation of every .cu and .cpp)",
           "definition": __doc__.split("\n\n")[1].replace("\n", " "),
           "n_rows": len(rows), "counts_per_pattern_and_class": dict(sorted(counts.items())),
           "unclassified": sum(r["class"] == "UNCLASSIFIED" for r in rows),
           "defect_sites": sorted({r["site"] for r in defects}), "defects_without_an_EF4_fix": unfixed,
           "rows": rows}
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    print("rows", len(rows), "unclassified", out["unclassified"], "defect sites", len(out["defect_sites"]),
          "without fix", unfixed)
    for k, v in sorted(counts.items()):
        print(" ", k, v)


if __name__ == "__main__":
    main()
