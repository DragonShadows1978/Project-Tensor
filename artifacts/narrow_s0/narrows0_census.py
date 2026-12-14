"""NARROW-S0 census: classify every site of narrows0_scan.py's scan of production main 6b5c257a5.

  python3 -B -P artifacts/narrow_s0/narrows0_census.py <repo> <scan json> <lineage json> <out json>

Classes (orders/NARROW_S0_SURVEY.md): defect_reachable, guarded_upstream, harmless, unclassified. ENG6-F2/F3 rows are
carried through LINEAGE.json; their ENG6 class maps to an S0 class unless a rule below overrides it. Every other site
takes its class from RULES (file, first line, last line, optional column). Line numbers are this base's.
Prior art: CERT C INT31-C (range check before a narrowing conversion); GCC -Wconversion; ENG6-F2's class table
(eng6:scripts/eng6_narrow_census.py). No prior art known to me for the rule table itself.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import narrows0_lineage as lin  # noqa: E402

DR, GU, HM, UC = "defect_reachable", "guarded_upstream", "harmless", "unclassified"
GIB = 1 << 30
FIT_BYTES = 11 * GIB
INT_MAX = (1 << 31) - 1

APA_EB3 = ("apa_eb3_run (also ApaDecodeSession via apa_session_decode, eb3.cuh:1173-1182): eb3.cuh:924 refuses every "
           "q/k/v extent > INT_MAX; :943 D = VD = 128; :945 2 <= H/KVH <= 8; :946 B*H <= INT_MAX/4; :947 and :988 "
           "S + 2047 <= INT_MAX (both paths); :951 apa_spq1_buffer_check refuses capacity > INT_MAX "
           "(packed_launcher.cuh:147). Each narrowed value is one of these or bounded by them (B*KVH <= B*H).")
APA_EB4 = ("apa_eb4_run: eb4.cuh:689 refuses every q/k/v extent > INT_MAX; :707 D = VD = 128; :710 H/KVH in {2,4,8}; "
           ":711 and :744 1 <= S <= 65536 and B*H <= INT_MAX/4; :717 apa_spq1_buffer_check (capacity <= INT_MAX, "
           "packed_launcher.cuh:147); NB = ceil(S/64) <= 1024.")
CORE = ("apa_spq1_core: apa_spq1_core_check (launcher.cuh:145-203) runs first: :167 every q/k/kq/v extent in "
        "[1, INT_MAX]; :177 S + 2047 <= INT_MAX; :179 cap <= TC_APA_MAXD and B <= INT_MAX/H/L (so B*H*L <= INT_MAX).")
PREFILL = ("apa_spq_prefill_run: packed_prefill.cuh:199 extents <= INT_MAX; :204 capacity <= INT_MAX "
           "(packed_launcher.cuh:147); :220 every extent in [1, INT_MAX]; :232 cap <= TC_APA_MAXD and B <= INT_MAX/H/L.")
SPQ4 = ("apa_spq4_tc: spq4.cuh:369 extents <= INT_MAX; :377 positive; :385 S >= 1 and B*H <= INT_MAX/4; :386 "
        "S + 2047 <= INT_MAX; :388 capacity <= INT_MAX (packed_launcher.cuh:147).")
SPQ6 = ("apa_spq6_tq4_tc: spq6.cuh:196 extents <= INT_MAX; :204 positive; :212 S >= 1 and B*H <= INT_MAX/4; :213 "
        "S + 2047 <= INT_MAX; :216 capacity <= INT_MAX (packed_launcher.cuh:147).")
SP2 = "apa_sp2 diagnostics: apa_sp2.cuh:64-66 every q/kq extent in [1, 32768]; :69 B*H*L <= INT_MAX; k.shape == kq.shape."
FP = "not a narrowing: the scanner's lexer reads `sizeof(T)` or a declaration's parameter type as a cast"
SHMEM = ("bounded by the GEMV branch's shared-memory guard: the branch launches only when K * sizeof(T) <= 96 KiB, so "
         "K <= 49152 and G = K / group_size <= K")
BLOCKS = ("(n + 255) / 256 (or a larger block) over the element count n of an allocated buffer: a value above INT_MAX "
          "needs n >= 2^39 - 255 elements (>= 512 GiB at one byte each); device memory bound, not a code check")

RULES = [
    # ---- residual: kernel or library arguments (ENG6-F2 class 'outside: kernel or library arguments only')
    ("kernels.cu", 2141, 2141, None, DR, "apa_quantize_gather: nb = (int)boundaries.numel() with no range check; "
     "a boundaries operand of 2^31 elements narrows nb to -2^31, the binary search never runs and every output takes "
     "codebook[0]", {"defect": "D1"}),
    ("kernels.cu", 4478, 4478, 60, GU, "Lchunk = bulk.shape[nd-2] divides rows = numel / S, so Lchunk <= rows, and "
     "rows is refused above INT_MAX at kernels.cu:4469 (zero-element inputs return at :4467)", {}),
    ("kernels.cu", 4483, 4483, 60, GU, "as kernels.cu:4478:60", {}),
    ("kernels.cu", 4478, 4478, 46, DR, "apa_blend_softmax: S = bulk.shape[-1] is never range-checked (only rows, "
     ":4469); S >= 2^31 narrows the kernel's row stride and loop bound", {"defect": "D2"}),
    ("kernels.cu", 4483, 4483, 46, DR, "as kernels.cu:4478:46 (the BOUNDED=false instantiation, Lq <= 0)",
     {"defect": "D2"}),
    ("kernels.cu", 4634, 4634, 13, GU, "H divides rows = B*H*L, refused above INT_MAX at kernels.cu:4625 (rows == 0 "
     "makes no launch)", {}),
    ("kernels.cu", 4634, 4634, 21, GU, "L, as kernels.cu:4634:13", {}),
    ("kernels.cu", 4639, 4639, 13, GU, "as kernels.cu:4634:13", {}),
    ("kernels.cu", 4639, 4639, 21, GU, "as kernels.cu:4634:13", {}),
    ("kernels.cu", 4634, 4634, 29, DR, "apa_blend_softmax_sink: S = bulk.shape[3] is never range-checked (only "
     "rows, :4625)", {"defect": "D3"}),
    ("kernels.cu", 4639, 4639, 29, DR, "as kernels.cu:4634:29 (BOUNDED=false)", {"defect": "D3"}),
    ("kernels.cu", 4874, 4874, None, DR, "int4_linear_fused: G = (int)(K / group_size) feeds the tile kernel's "
     "scale index; K is only checked for int64 overflow (kernels.cu:4703)", {"defect": "D4"}),
    ("kernels.cu", 4902, 4902, 46, DR, "int4_linear_fused GEMV: (int)N; only the grid (N + 7) / 8 is checked "
     "(kernels.cu:4885)", {"defect": "D5"}),
    ("kernels.cu", 4902, 4902, 54, HM, SHMEM, {}),
    ("kernels.cu", 4903, 4903, None, HM, SHMEM, {}),
    ("kernels.cu", 4922, 4922, 42, DR, "int4_linear_fused tile: (int)M; only (M + 15) / 16 is checked (:4914)",
     {"defect": "D6"}),
    ("kernels.cu", 4922, 4922, 50, DR, "int4_linear_fused tile: (int)N; only (N + 15) / 16 is checked (:4913)",
     {"defect": "D6"}),
    ("kernels.cu", 4922, 4922, 58, DR, "int4_linear_fused tile: (int)K; K is checked for int64 overflow only "
     "(:4703)", {"defect": "D6"}),
    ("kernels.cu", 5113, 5114, None, GU, "w8a16_matmul refuses M, N, K > INT_MAX at kernels.cu:5097-5099 before "
     "any allocation; K / 32 <= K", {}),
    ("kernels.cu", 5349, 5349, 46, DR, "intn_linear_fused GEMV: (int)N; only (N + 7) / 8 is checked (:5333)",
     {"defect": "D7"}),
    ("kernels.cu", 5349, 5349, 54, HM, SHMEM, {}),
    ("kernels.cu", 5349, 5349, 62, HM, SHMEM + "; bytes = ceil(K * bits / 8) <= K", {}),
    ("kernels.cu", 5350, 5350, None, HM, SHMEM, {}),
    ("kernels.cu", 5369, 5369, 42, DR, "intn_linear_fused tile: (int)M; only (M + 15) / 16 is checked (:5361)",
     {"defect": "D8"}),
    ("kernels.cu", 5369, 5369, 50, DR, "intn_linear_fused tile: (int)N; only (N + 15) / 16 is checked (:5360)",
     {"defect": "D8"}),
    ("kernels.cu", 5369, 5369, 58, DR, "intn_linear_fused tile: (int)K = in_features; K > 0 and K * bits + 7 "
     "without int64 overflow are the only checks (kernels.cu:5131-5135, :5147-5148)", {"defect": "D8"}),
    ("kernels.cu", 5369, 5369, 66, DR, "intn_linear_fused tile: (int)bytes = ceil(K * bits / 8)", {"defect": "D8"}),
    ("kernels.cu", 5370, 5370, None, DR, "intn_linear_fused tile: (int)G = K / group_size", {"defect": "D8"}),
    ("kernels.cu", 5599, 5599, 46, DR, "mxfp4_linear(_expert) GEMV: (int)N; only (N + 7) / 8 is checked (:5584)",
     {"defect": "D9"}),
    ("kernels.cu", 5599, 5599, 54, HM, SHMEM, {}),
    ("kernels.cu", 5599, 5599, 62, HM, SHMEM + " (G = K / 32)", {}),
    ("kernels.cu", 5619, 5619, 42, DR, "mxfp4 tile: (int)M; only (M + 15) / 16 is checked (:5611)", {"defect": "D10"}),
    ("kernels.cu", 5619, 5619, 50, DR, "mxfp4 tile: (int)N; only (N + 15) / 16 is checked (:5610)", {"defect": "D10"}),
    ("kernels.cu", 5619, 5619, 58, DR, "mxfp4 tile: (int)K = 32 * G, checked for int64 overflow only (:5568)",
     {"defect": "D10"}),
    ("kernels.cu", 5619, 5619, 66, DR, "mxfp4 tile: (int)G = blocks.shape[1]", {"defect": "D10"}),
    ("kernels.cu", 8153, 8154, None, GU, "apa_int4_append_workspace's two callers bound every value first: "
     "apa_int4_workspace_create refuses capacity outside [S, INT_MAX] and D > 512 (kernels.cu:8314-8318); "
     "apa_selective_attention_int4_impl refuses S, D > INT_MAX (:8199-8206) and S > capacity (:8227-8228); valid_rows "
     "<= S and nrows = S - valid_rows <= S", {}),
    ("matmul.cu", 220, 239, None, GU, "matmul_operand_plan refuses M, N, K > INT_MAX (matmul.cu:115-117) and a batch "
     "product > INT_MAX (:136-138) before the allocation; ld values are K or N", {}),
    ("paint_bake.cu", 356, 372, None, GU, "view.shape[0] and view.shape[2] are refused above INT_MAX at "
     "paint_bake.cu:315-318", {}),
    ("paint_bake.cu", 437, 488, None, GU, "view_colors.shape[0] and .shape[2] are refused above INT_MAX at "
     "paint_bake.cu:401-404", {}),
    ("terrain_objects.cu", 388, 388, None, GU, "objects.size() <= 16 is enforced at terrain_objects.cu:366-369", {}),
    ("bindings.cpp", 2046, 2046, None, DR, "Tensor.sort passes t.shape().back() (int64) to ops::topk(int k): a last "
     "extent of 2^31 narrows k to -2^31 (refused with a misleading message, kernels.cu:6233); 2^32 narrows k to 0 and "
     "the call returns an empty (..., 0) result with no error", {"defect": "D11"}),
    ("ops.cpp", 837, 837, None, GU, "backward_gemm.run takes int n, m, k, ldb and batches; matmul_operand_plan "
     "refuses M, N, K > INT_MAX (matmul.cu:115-117) and batch > INT_MAX (:136-138) and the caller throws on every "
     "issue (ops.cpp:806-816)", {}),
    # ---- scalar arguments ENG6 placed outside as 'not an extent'
    ("bindings.cpp", 2540, 2653, None, DR, "public scalar argument (int64 from Python) narrowed to int with no "
     "check: Lq = 2^32 + 5 reaches the engine as 5, window likewise. Not an operand extent: whether scalar arguments "
     "are in the fix round's scope is a lead ruling (R-2)", {"defect": "D12", "lead_ruling": "R-2"}),
    # ---- new product sites (rounds after ENG6-F2)
    ("kernels.cu", 2539, 2539, None, GU, "checked_split_parts refuses parts > 65535 on the line above "
     "(kernels.cu:2536-2538)", {}),
    ("kernels.cu", 2924, 2924, None, HM, "ceil(S / 2048) with S an int: at most 2^20", {}),
    ("kernels.cu", 2932, 2932, None, HM, "ceil(TC_APA_SM_COUNT / rows) <= TC_APA_SM_COUNT", {}),
    ("kernels.cu", 2936, 2936, None, HM, "ceil(S / num_parts) <= S, an int", {}),
    ("kernels.cu", 2939, 2939, None, GU, "keys64 is refused above INT_MAX on the line above (kernels.cu:2938)", {}),
    ("kernels.cu", 2940, 2940, None, HM, "ceil(S / part_keys) <= S, an int", {}),
    ("kernels.cu", 3087, 3087, None, GU, "rows64 > INT_MAX returns the empty result (VD == 0) or is refused at "
     "kernels.cu:3082-3085", {}),
    ("kernels.cu", 3404, 3404, None, GU, "as kernels.cu:3087 (apa_selective_attention_sink, :3399-3402)", {}),
    ("kernels.cu", 3779, 3779, None, GU, "rows64 refused above INT_MAX at kernels.cu:3775", {}),
    ("kernels.cu", 3832, 3832, None, GU, "rows64 refused above INT_MAX at kernels.cu:3828-3831 (all-empty gradients return first)",
     {}),
    ("kernels.cu", 4107, 4107, None, GU, "check_kv_rows refuses B*KVH*S > INT_MAX before returning "
     "(kernels.cu:145-149)", {}),
    ("kernels.cu", 4342, 4342, None, HM, "ceil(S or L / 16) of an int extent (S, L <= INT_MAX, ops.cpp:1454-1455) "
     "fits unsigned", {}),
    ("kernels.cu", 8121, 8121, None, HM, "ceil(Lq / 64) with Lq an int", {}),
    ("kernels.cu", 8471, 8471, None, HM, "ceil(Lq / 64) with Lq an int", {}),
    ("kernels.cu", 8378, 8378, None, GU, "rows and sequence refused outside [1, INT_MAX] at kernels.cu:8374-8376",
     {}),
    ("matmul.cu", 286, 286, None, HM, "min(65535, ...) <= 65535", {}),
    ("matmul.cu", 304, 304, None, HM, "min(65535, ...) <= 65535", {}),
    ("matmul.cu", 293, 293, None, HM, FP, {"false_positive": True}),
    ("matmul.cu", 310, 310, None, HM, "clamped to [0, keys] with keys = plan.k <= INT_MAX", {}),
    ("matmul.cu", 303, 303, None, GU, "plan.k and plan.n are refused above INT_MAX by matmul_operand_plan "
     "(matmul.cu:115-117) before causal_pv_typed runs (causal_pv returns matmul on any plan issue, matmul.cu:357-359)", {}),
    ("matmul.cu", 348, 351, None, GU, "masked_nonfinite_keys returns {} on any plan issue (matmul.cu:346-347), so "
     "k, n <= INT_MAX (:115-117) and 1 <= k - m + 1 <= k", {}),
    ("gemm_apa.cu", 705, 705, None, HM, "moved by ENG7 from ENG6-F2's gemm_apa.cu:746 (same text): matrix_elems = "
     "cs.rows * cs.S <= s.rows * S <= INT_MAX (gemm_apa.cu:116-117)", {"moved_from": "gemm_apa.cu:746"}),
    # ---- ENG6-F3 reclassified sites: the narrowing itself is range-checked; F3 fixed the ceilings
    ("kernels.cu", 6543, 6543, None, GU, "Lq64 refused above INT_MAX at kernels.cu:6536-6538; ENG6-F3 moved the "
     "q-tile ceiling to int64 (kernels.cu:8121)", {}),
    ("kernels.cu", 8211, 8211, 17, GU, "S64 refused above INT_MAX at kernels.cu:8199-8206; ENG6-F3's ceilings "
     "(kernels.cu:2924-2940)", {}),
    ("kernels.cu", 8435, 8435, None, GU, "Lq64 refused above INT_MAX at kernels.cu:8429-8431; ENG6-F3's ceiling "
     "(:8471)", {}),
    ("kernels.cu", 4328, 4329, None, GU, "apa_selective_bwd_bk3_cuda's only caller apa_selective_bwd_variant refuses "
     "B*H*L > 2147483647, S > 2147483647 and every extent <= 0 first (ops.cpp:1454-1459); ENG6-F3's grid ceiling "
     "(kernels.cu:4342)", {}),
    # ---- included headers (ENG6-F2 class 'outside the registered glob')
    ("include/tc/core.h", 129, 129, None, HM, "rank (shape.size()), not an operand extent", {}),
    ("include/tc/ops.h", 339, 339, None, HM, FP, {"false_positive": True}),
    ("apa_sp1_1.cuh", 162, 162, None, GU, "rows and num_parts are int parameters of "
     "apa_selective_sp_splitk_dispatch; its only caller apa_sp (kernels.cu:9661) passes rows = (int)(B*H*L) after "
     "kernels.cu:9638-9641 and :9651 refuse every extent > INT_MAX and B > INT_MAX/H/L; num_parts = ceil(S / 2048) >= 1", {}),
    ("apa_spo/eb3.cuh", 155, 165, None, HM, FP, {"false_positive": True}),
    ("apa_spo/eb3.cuh", 836, 858, None, HM, FP, {"false_positive": True}),
    ("apa_spo/eb3.cuh", 878, 912, None, HM, FP, {"false_positive": True}),
    ("apa_spo/eb3.cuh", 913, 913, None, HM, "compile-time element count of the VARIANTS table", {}),
    ("apa_spo/eb3.cuh", 920, 1158, None, GU, APA_EB3, {}),
    ("apa_spo/eb3.cuh", 1187, 1220, None, HM, "cudaFuncAttributes sizes (shared/local bytes of a compiled kernel), "
     "bounded by the device's per-kernel limits; not operand extents", {}),
    ("apa_spo/eb4.cuh", 685, 855, None, GU, APA_EB4, {}),
    ("apa_spo/eb4.cuh", 869, 900, None, HM, "cudaFuncAttributes sizes, as eb3.cuh:1193", {}),
    ("apa_spo/launcher.cuh", 145, 204, None, GU, CORE, {}),
    ("apa_spo/launcher.cuh", 205, 330, None, GU, CORE, {}),
    ("apa_spo/packed_launcher.cuh", 149, 163, None, GU, "apa_spq1_rotate: packed_launcher.cuh:153 positive "
     "extents <= INT_MAX; :154 B*H <= INT_MAX; :156 D in {64, 128}", {}),
    ("apa_spo/packed_launcher.cuh", 165, 186, None, GU, "apa_spq1_prepare: packed_launcher.cuh:169 positive "
     "extents <= INT_MAX; :180 B*KV*N <= INT_MAX before the narrowing at :181", {}),
    ("apa_spo/packed_launcher.cuh", 188, 216, None, GU, "apa_spq1_prepare_pitched_impl: packed_launcher.cuh:192 "
     "positive extents <= INT_MAX; :196 D = 128; :197 apa_ds1::visible (S <= capacity <= INT_MAX, :28); :202 B*KV*N "
     "<= INT_MAX", {}),
    ("apa_spo/packed_launcher.cuh", 222, 252, None, GU, "apa_spq1_pack: packed_launcher.cuh:226-228 positive "
     "extents <= INT_MAX; :229 rank-4 K and capacity <= INT_MAX (:135, :147); :230 B*KV <= INT_MAX; :240-241 "
     "pack grid <= INT_MAX", {}),
    ("apa_spo/packed_launcher.cuh", 314, 317, None, HM, FP, {"false_positive": True}),
    ("apa_spo/packed_launcher.cuh", 254, 332, None, GU, "apa_spq1_pack_pitched_impl: packed_launcher.cuh:257-259 "
     "positive extents <= INT_MAX; :260 capacity <= INT_MAX; :262 B*KV <= INT_MAX; :289 D = 128; :290 "
     "apa_ds1::visible (S <= INT_MAX - 255); :301 B*KV*N <= INT_MAX; :303 pack grid <= INT_MAX", {}),
    ("apa_spo/packed_launcher.cuh", 350, 362, None, GU, "apa_spq1_run: packed_launcher.cuh:352 q/k/v extents <= "
     "INT_MAX (k.shape[1] = KVH)", {}),
    ("apa_spo/packed_launcher.cuh", 367, 392, None, GU, "apa_spq1_int4_stats: packed_launcher.cuh:378-379 every q, "
     "codes, scales extent in [1, INT_MAX]; :383 B*H <= INT_MAX", {}),
    ("apa_spo/packed_prefill.cuh", 194, 275, None, GU, PREFILL, {}),
    ("apa_spo/spq4.cuh", 366, 460, None, GU, SPQ4, {}),
    ("apa_spo/spq6.cuh", 193, 300, None, GU, SPQ6, {}),
    ("apa_sp2.cuh", 74, 105, None, GU, SP2, {}),
    ("apa_spo/eb2b.cuh", 106, 123, None, GU, "apa_eb2b_values: eb2b.cuh:112 positive extents <= INT_MAX; :113 "
     "numel(v)/8 + 127 <= INT_MAX", {}),
    ("apa_spo/eb2b.cuh", 125, 136, None, GU, "apa_eb2b_quantize: eb2b.cuh:129 refuses numel(v)/128 > INT_MAX", {}),
    ("apa_spo/eb2b.cuh", 146, 240, None, GU, "apa_eb2b_run: eb2b.cuh:151 q/k/v extents <= INT_MAX; :166-167 B*H <= "
     "INT_MAX/4; :169-170 S <= 65536, 2 <= H/KVH <= 8; :178 capacity <= INT_MAX (packed_launcher.cuh:147)", {}),
    ("tests/support/eng6_free_inject.c", 1, 200, None, HM, FP, {"false_positive": True}),
]

ENG6_MAP = {"guarded": GU, "cannot_overflow": HM, "defect": GU}


def rule_for(site):
    f = site["file"].split("tensor_cuda/", 1)[1]
    f = f[4:] if f.startswith("src/") else f
    for rf, lo, hi, col, cls, why, extra in RULES:
        if rf == f and lo <= site["line"] <= hi and (col is None or col == site["col"]):
            return cls, why, extra
    return None


def remap_citations(text, default_file, maps, start_index):
    """Append this base's line to each file:line citation of an ENG6 reason (citations at chain index start_index)."""
    def one(fname, ln):
        key = "tensor_cuda/src/" + fname
        if key not in maps:
            return None
        cur = ln
        for m in maps[key][start_index:]:
            cur = m.get(cur)
            if cur is None:
                return None
        return cur

    out = []
    for m in re.finditer(r"(?:(\w+\.(?:cu|cpp|cuh)))?:(\d+)(?:-(\d+))?", text):
        fname = m.group(1) or default_file
        a = one(fname, int(m.group(2)))
        b = one(fname, int(m.group(3))) if m.group(3) else None
        tag = f"{fname}:{m.group(2)}" + (f"-{m.group(3)}" if m.group(3) else "")
        out.append({"eng6_cite": tag, "base_line": a, "base_line_end": b})
    return out


def main():
    repo, scanp, linp, outp = sys.argv[1:5]
    scan = json.load(open(scanp))["sites"]
    L = json.load(open(linp))
    base_lin = {r["id"]: r for r in L["base_sites"]}
    f2_by_base = {r["base_id"]: r for r in L["f2_rows"] if r.get("base_id")}
    files = sorted({r["f2_site"].rsplit(":", 1)[0] for r in L["f2_rows"]})
    maps = {}
    for f in files:
        snaps = [lin.show(repo, c, f) for c, _ in lin.CHAIN]
        maps[f] = [lin.lmap(snaps[i], snaps[i + 1]) for i in range(len(lin.CHAIN) - 1)]
    anchors_src = {}
    rows = []
    for s in scan:
        f2 = f2_by_base.get(s["id"])
        r = rule_for(s)
        eng6_cls = None
        if f2:
            eng6_cls = f2.get("f3_class", f2["f2_class"])
        if r:
            cls, why, extra = r
            basis = "S0 rule (this base)"
        elif f2 and eng6_cls in ENG6_MAP:
            cls = ENG6_MAP[eng6_cls]
            reason = f2.get("f3_reason") or f2["f2_reason"]
            why = "carried from ENG6 (" + eng6_cls + "): " + reason
            extra = {}
            start = 0 if (f2.get("f3_reason") in (None, f2["f2_reason"])) else 1
            cites = remap_citations(reason, f2["f2_site"].split("src/", 1)[1].split(":")[0], maps, start)
            if cites:
                extra["citations_at_base"] = cites
            m = re.search(r"guarded since EF3 by (.*)$", reason)
            if m:
                anchor = m.group(1).strip()
                fn = f2["f2_site"].split("src/", 1)[1].split(":")[0]
                if fn not in anchors_src:
                    anchors_src[fn] = open(os.path.join(repo, "tensor_cuda/src", fn)).read().split("\n")
                hits = [i + 1 for i, l in enumerate(anchors_src[fn]) if anchor in l]
                extra["eng6_fix_anchor"] = anchor
                extra["eng6_fix_at_base"] = [f"{fn}:{h}" for h in hits]
                if not hits:
                    cls, why = UC, why + " -- ANCHOR NOT FOUND AT THIS BASE"
            basis = "ENG6 class carried"
        elif f2 and "not an operand extent" in (eng6_cls or ""):
            cls, why, extra, basis = HM, "carried from ENG6 (not an extent): " + (f2.get("f3_reason") or
                                                                                 f2["f2_reason"]), {}, "ENG6 class carried"
        elif f2 and "already 32-bit" in (eng6_cls or ""):
            cls, why, extra, basis = GU, "carried from ENG6 (operand already int, checked at its caller): " + (
                f2.get("f3_reason") or f2["f2_reason"]), {}, "ENG6 class carried"
        else:
            cls, why, extra, basis = UC, "no rule and no carried ENG6 class", {}, "none"
        bl = base_lin[s["id"]]
        row = {"site": f"{s['file']}:{s['line']}", "col": s["col"], "id": s["id"], "kind": s["kind"],
               "role": s["role"], "expression": s.get("operand") if s["kind"] == "explicit" else s["text"],
               "text": s["text"], "function": s.get("function"), "source_type": s["source_type"],
               "target_type": s["to_type"], "class": cls, "reason": why, "basis": basis,
               "eng6_f2_site": f2["f2_site"] if f2 else None, "eng6_class": eng6_cls,
               "line_introduced_in": bl["line_introduced_in"], "in_eng6_f2_census": bl["in_f2"]}
        row.update(extra)
        rows.append(row)
    counts, per_file, per_role = {}, {}, {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
        per_file.setdefault(r["site"].rsplit(":", 1)[0], {}).setdefault(r["class"], 0)
        per_file[r["site"].rsplit(":", 1)[0]][r["class"]] += 1
        per_role[r["role"]] = per_role.get(r["role"], 0) + 1
    unmatched_rules = [x[:4] for x in RULES if not any(rule_for_hit(x, r) for r in rows)]
    out = {"base": "production main 6b5c257a5 (worktree HEAD f37f9ca21 adds only orders/)",
           "scanner": "artifacts/narrow_s0/narrows0_scan.py: ENG6's eng6_narrowscan.py (byte-identical copy in "
                      "eng6_copy/) plus explicit casts in headers and test-support C; GCC -Wconversion logs in wconv/",
           "classes": {DR: "a public entry accepts an operand whose extent changes the narrowed value",
                       GU: "a refusal or check stops every such operand first (cited)",
                       HM: "bounded by construction (bound cited), or not a narrowing of an operand value",
                       UC: "could not decide"},
           "n_sites": len(rows), "counts_per_class": counts, "counts_per_file": per_file, "counts_per_role": per_role,
           "rules_without_a_site": unmatched_rules, "rows": rows}
    json.dump(out, open(outp, "w"), indent=1)
    print("sites", len(rows), counts, "roles", per_role, "rules without a site", len(unmatched_rules))


def rule_for_hit(rule, row):
    rf, lo, hi, col, *_ = rule
    f = row["site"].split("tensor_cuda/", 1)[1].rsplit(":", 1)[0]
    f = f[4:] if f.startswith("src/") else f
    ln = int(row["site"].rsplit(":", 1)[1])
    return rf == f and lo <= ln <= hi and (col is None or col == row["col"])


if __name__ == "__main__":
    main()
