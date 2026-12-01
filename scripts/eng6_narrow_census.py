"""ENG6-F2 F01 census: classify every site of scripts/eng6_narrowscan.py's scan of the pre-F2 tree (F1-A1) into
NARROW_CENSUS_F2.json.

  python3 -B -P scripts/eng6_narrow_census.py artifacts/eng6/f2/narrow_scan_F1A1.json artifacts/eng6/NARROW_CENSUS_F2.json

In the definition (orders/ENG6_F2_REVIEW2_FIXES.md F01): a host-side narrowing to a 32-bit type of an operand extent,
or of a value computed from extents, that feeds a host division, a host modulo or a launch dimension; classes guarded
(the check that runs first), cannot_overflow (the reason), defect (fixed here; the EF3 site of the refusal). Outside:
not an extent, an operand already 32-bit, kernel or library arguments only, included headers. Bound used for
cannot_overflow: a single allocation is below 2^39 bytes (this device has 12 GiB, the host 64 GiB). Line numbers are
the pre-F2 tree's (F1-A1, the reviewed tree); fixes cite EF3's lines.

Prior art: no prior art known to me for the table itself; the classes are the order's (as Z1's DIV_CENSUS.json).
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G, C, D = "guarded", "cannot_overflow", "defect"
NX = "outside: the narrowed value is not an operand extent or computed from one"
ARG = "outside: the narrowed extent feeds only kernel or library arguments (no host division, modulo or launch dimension)"
I32 = "outside: the operand is already 32-bit (narrowed at its caller; see that row)"
HDR = "outside the registered glob (tensor_cuda/src/*.cu and *.cpp): an included .cuh header"
NBLK = ("(n + 255) / 256 with n the element count of a buffer the launched kernel covers: below 2^31 for every n below "
        "2^39")
GRID256 = "(count + 255) / 256 (or a larger block) over the element count of an allocated buffer: below 2^31"

K = {
    93: (NX, "rank loop index"), 286: (NX, "cudaError_t code"), 291: (NX, "cudaError_t code"), 525: (NX, "cudaError_t code"),
    634: (C, NBLK), 919: (G, "fill_grid_blocks refuses blocks > 2^31-1 first (kernels.cu:887-889, P1T-FIX5)"),
    708: (NX, "host float16 conversion bits"), 710: (NX, "host float16 conversion bits"),
    712: (NX, "host float16 conversion exponent"), 713: (NX, "host float16 conversion bits"),
    717: (NX, "host float16 conversion bits"), 720: (NX, "host float16 conversion bits"),
    724: (NX, "host float16 conversion bits"), 729: (NX, "host float16 conversion bits"),
    737: (NX, "host float16 conversion bits"), 748: (NX, "host bfloat16 conversion bits"),
    752: (NX, "host bfloat16 conversion bits"),
    1054: (NX, "axis index"), 1113: (NX, "ranks"), 1185: (NX, "ranks"), 1305: (NX, "rank"), 1380: (NX, "rank"),
    1574: (NX, "rank"), 1691: (NX, "rank"), 1726: (NX, "rank"), 1752: (NX, "rank"),
    1536: (D, "reduce: (unsigned)out_n as grid.x; out_n can exceed 2^32 (wraps) or 2^31-1"),
    1537: (D, "reduce: as :1536"), 1538: (D, "reduce: as :1536"), 1539: (D, "reduce: as :1536"),
    2088: (ARG, "boundaries.numel() passed to apa_qg_kernel only"), 2905: (NX, "an environment value, bounded by S"),
    2984: (I32, "rows and num_parts are int parameters (apa_selective_attention, fixed at its :3014 rows)"),
    3014: (D, "apa_selective_attention: q extents narrowed to int feed H / KVH and the launch grid rows = B * H * L"),
    3015: (D, "apa_selective_attention: S narrowed"), 3016: (D, "apa_selective_attention: VD narrowed"),
    3018: (D, "apa_selective_attention: KVH narrowed feeds H / KVH"),
    3320: (D, "apa_selective_attention_sink: as :3014"), 3321: (D, "as :3015"), 3322: (D, "as :3016"),
    3323: (D, "apa_selective_attention_sink: as :3018"),
    3696: (D, "apa_selective_fwd_train: as :3014"), 3697: (D, "as :3015"), 3698: (D, "as :3016"),
    3699: (D, "apa_selective_fwd_train: as :3018"),
    3742: (D, "apa_selective_bwd: as :3014"), 3743: (D, "as :3015"), 3744: (D, "as :3016"),
    3745: (D, "apa_selective_bwd: as :3018"),
    3908: (G, "apa_selective_bwd_bk1_cuda's only caller apa_selective_bwd_variant refuses every extent <= 0, "
              "B * H * L > 2147483647 and S > 2147483647 in int64 first (ops.cpp:1450-1452)"),
    3909: (G, "as :3908"), 4025: (G, "apa_selective_bwd_bk2_cuda: as :3908"), 4026: (G, "as :3908"),
    4247: (G, "apa_selective_bwd_bk3_cuda: as :3908 (B * KVH <= B * H <= B * H * L)"), 4248: (G, "as :4247"),
    4466: (D, "apa_blend_softmax: (int)rows as grid.x, rows = numel / S up to 2^38"),
    4471: (D, "apa_blend_softmax: as :4466"), 4468: (ARG, "(int)S, (int)Lchunk kernel arguments"),
    4473: (ARG, "as :4468"),
    4628: (D, "apa_blend_softmax_sink: (int)rows as grid.x, rows = B * H * L"), 4633: (D, "as :4628"),
    4631: (ARG, "(int)H, (int)L, (int)S kernel arguments"), 4636: (ARG, "as :4631"),
    4872: (ARG, "G = K / group_size is divided in int64 first; the narrowed G is a kernel argument"),
    4883: (D, "int4_linear_fused GEMV grid (N + 7) / 8 narrowed; N can exceed 2^34 under the bound"),
    4899: (ARG, "kernel arguments"), 4900: (ARG, "kernel argument"),
    4910: (D, "int4_linear_fused tile grid (N + 15) / 16 narrowed"), 4911: (D, "tile grid (M + 15) / 16 narrowed"),
    4917: (ARG, "kernel arguments"),
    5102: (G, "w8a16_matmul refuses M, N, K > INT_MAX first (kernels.cu:5092-5094)"), 5103: (G, "as :5102"),
    5108: (ARG, "kernel arguments"), 5109: (ARG, "kernel argument"),
    5323: (D, "intn_linear_fused GEMV grid (N + 7) / 8 narrowed"), 5338: (ARG, "kernel arguments"),
    5339: (ARG, "kernel argument"), 5349: (D, "intn_linear_fused tile grid (N + 15) / 16 narrowed"),
    5350: (D, "intn tile grid (M + 15) / 16 narrowed"), 5356: (ARG, "kernel arguments"), 5357: (ARG, "kernel arguments"),
    5571: (D, "mxfp4_linear(_expert) GEMV grid (N + 7) / 8 narrowed"), 5585: (ARG, "kernel arguments"),
    5596: (D, "mxfp4 tile grid (N + 15) / 16 narrowed"), 5597: (D, "mxfp4 tile grid (M + 15) / 16 narrowed"),
    5603: (ARG, "kernel arguments"),
    6054: (NX, "rank"), 6096: (NX, "rank"), 6261: (NX, "rank"),
    6239: (D, "argmax_last_axis: (unsigned)outer as grid.x, outer = numel / N up to 2^38"),
    6453: (G, "fused_sdpa_noncausal refuses rows64, Lq64, Lk64 > INT_MAX and D outside [1, 128] first "
              "(kernels.cu:6439-6449)"),
    6454: (G, "as :6453"), 6455: (G, "as :6453"), 6456: (G, "as :6453"),
    7288: (I32, "rows and layout parts are int (apa_selective_attention_int4_impl, guarded at :8107-8114)"),
    7318: (I32, "as :7288"),
    8034: (G, "blocks <= rows64 <= INT_MAX (fused_sdpa_noncausal / apa_int4_sdpa_noncausal refusals)"),
    8058: (G, "blocks64 <= UINT_MAX refused first (kernels.cu:8053-8054)"), 8062: (ARG, "kernel arguments"),
    8063: (ARG, "kernel arguments"),
    8119: (G, "apa_selective_int4 refuses every extent and rows64 > INT_MAX first (kernels.cu:8107-8115)"),
    8120: (G, "as :8119"), 8121: (G, "as :8119"), 8122: (G, "as :8119 (cap64 <= TC_APA_MAXD)"),
    8141: (G, "workspace capacity <= INT_MAX refused at its creation (kernels.cu:8226)"),
    8156: (G, "pack_blocks64 <= UINT_MAX refused first (kernels.cu:8152-8153)"),
    8171: (G, "rows64 <= INT_MAX (:8114)"), 8180: (G, "as :8171"), 8189: (G, "as :8171"),
    8287: (G, "rows and sequence <= INT_MAX refused first (kernels.cu:8283-8285)"),
    8344: (G, "apa_int4_sdpa_noncausal refuses rows64, Lq64, Lk64 > INT_MAX first (kernels.cu:8338-8340)"),
    8345: (G, "as :8344"), 8346: (G, "as :8344 (D <= 128)"),
    8373: (D, "apa_int4_sdpa_noncausal pack grid (unsigned)((B * H * Lk + 3) / 4) can exceed 2^32 under the bound"),
    8386: (G, "blocks <= rows64 <= INT_MAX (:8338)"), 8411: (G, "as :8386"), 8421: (G, "as :8386"),
    8438: (D, "apa_int4_sdpa_noncausal pack grid, as :8373"), 8445: (G, "rows64 <= INT_MAX (:8338)"),
    8452: (G, "as :8445"),
    8567: (D, "causal_softmax: (int)rows as grid.x, rows = numel / S up to 2^38"),
    8588: (D, "rms_norm: (int)rows as grid.x, rows = numel / D up to 2^38"), 8864: (NX, "rank comparison"),
    9408: (D, "gated_delta_step (ENG6R2-F01): B, H narrowed before H % Hk and the grid"),
    9409: (D, "gated_delta_step: Dk, Dv narrowed before Dk % 32, Dv % 4 and grid.x = Dv / 4"),
    9410: (D, "gated_delta_step: Hk narrowed before Hk == 0 and H % Hk"),
    9413: (D, "gated_delta_step: (int)v.shape[1] compared after narrowing"),
    9553: (G, "apa_sp refuses every extent <= 0 or > INT_MAX and B > INT_MAX / H / L first (kernels.cu:9543-9555)"),
    9559: (G, "as :9553"), 9565: (G, "as :9553"), 9576: (G, "as :9553"),
    9751: (G, "bp_kernel_4 refuses B * H * L > 2147483647, S > 2147483647, B * H > 65535 first (kernels.cu:9741)"),
    9755: (G, "as :9751"),
}
OTHER = {
    "bindings.cpp": {752: (NX, "DLDeviceType enum"), 1190: (NX, "DLDeviceType enum"), 1314: (NX, "rank"),
                     2537: (NX, "Lq and window: caller scalars, not operand extents; no division or launch"),
                     2549: (NX, "as :2537"), 2571: (NX, "as :2537"), 2641: (NX, "as :2537"), 2650: (NX, "as :2537"),
                     3028: (NX, "not a cast: a function declaration"),
                     2046: (ARG, "Tensor.sort: the last extent narrowed to topk's int k (output shape and kernel "
                                 "argument; no division or launch). Residual: wrong for a last extent > INT_MAX")},
    "conv.cu": {25: (C, NBLK), 131: (D, "make_dims: N, C, H, W narrowed before floor_div by the stride and the output "
                                        "shape"),
                154: (D, "make_dims: OH narrowed (padding can make it exceed INT_MAX)"), 155: (D, "make_dims: OW, as :154")},
    "dda.cu": {248: (C, GRID256)},
    "gemm_apa.cu": {58: (NX, "cublasStatus_t code"),
                    119: (G, "validate() refuses every extent and rows, M, batches, Spad, full_lq > INT_MAX first "
                             "(gemm_apa.cu:114-116)"),
                    120: (G, "as :119"), 121: (G, "as :119"),
                    153: (D, "quantize rows (int)(numel / D): guarded on validate()'s path (rows * S <= INT_MAX, "
                             "gemm_apa.cu:117); apa_gemm_selective_quantize_k's path refused only D <= 0, so rows and D "
                             "could exceed INT_MAX under the bound"),
                    154: (D, "quantize D, as :153"), 339: (G, "clamped to [0, S] with S <= INT_MAX (validate)"),
                    341: (I32, "hi - lo of two ints"), 438: (C, "(n * D + 255) / 256 over the gathered [cap, D] buffer"),
                    657: (NX, "a double budget quotient, clamped to [1, L]"),
                    667: (G, "raw >= INT_MAX returns INT_MAX first (gemm_apa.cu:665)"), 719: (C, GRID256),
                    746: (C, GRID256), 763: (C, GRID256), 782: (C, GRID256), 827: (C, GRID256)},
    "matmul.cu": {219: (ARG, "cuBLAS ld arguments (matmul.cu:135 also refuses extent > INT_MAX / batch)"),
                  224: (ARG, "cuBLAS dims"), 226: (ARG, "cuBLAS ld"), 227: (ARG, "cuBLAS ld and batch"),
                  230: (ARG, "cuBLAS dims"), 231: (ARG, "cuBLAS ld"), 232: (ARG, "cuBLAS ld and batch"),
                  236: (ARG, "cuBLAS dims"), 237: (ARG, "cuBLAS ld"), 238: (ARG, "cuBLAS ld and batch"),
                  249: (NX, "cublasStatus_t code")},
    "ops.cpp": {1040: (NX, "rank"), 1271: (NX, "rank"),
                837: (ARG, "backward_gemm.run's int parameters (cuBLAS); matmul_operand_plan bounds them")},
    "paint_bake.cu": {356: (ARG, "channels: a kernel argument and a switch over 1..4"),
                      437: (ARG, "as :356"), 369: (G, "blocks64 <= UINT_MAX refused first (paint_bake.cu:365-367)"),
                      372: (ARG, "kernel arguments"), 459: (G, "blocks64 <= UINT_MAX refused first (paint_bake.cu:446-448)"),
                      464: (ARG, "views: kernel argument"), 470: (ARG, "as :464"), 476: (ARG, "as :464"),
                      482: (ARG, "as :464"), 488: (ARG, "as :464")},
    "paint_inpaint.cu": {198: (G, "blocks64 <= UINT_MAX refused first (paint_inpaint.cu:195-197)")},
    "paint_raster.cu": {348: (C, "pixel_count of an int64 buffer, threads >= 32 (validate_launch_threads): below 2^31"),
                        396: (C, "as :348"), 423: (C, "face_count of an int64 [F, 3] buffer / threads >= 32"),
                        447: (G, "winner extents > INT_MAX refused first (paint_raster.cu:442-446)"),
                        448: (G, "as :447"), 464: (C, "pixel_count of the int64 winner buffer / threads >= 32")},
    "terrain.cu": {2097: (C, GRID256), 2207: (C, GRID256)},
    "terrain_objects.cu": {388: (ARG, "a host vector's size passed to the kernel"), 431: (C, GRID256)},
}
FIXED_AT = {
    ("kernels.cu", 1536): 'check_int_value("reduce", "output element count (launch grid)", out_n);',
    ("kernels.cu", 3014): 'check_attention_int_extents("apa_selective_attention", q, k, v);',
    ("kernels.cu", 3320): 'check_attention_int_extents("apa_selective_attention_sink", q, k, v);',
    ("kernels.cu", 3696): 'check_attention_int_extents("apa_selective_fwd_train", q, k, v);',
    ("kernels.cu", 3742): 'check_attention_int_extents("apa_selective_bwd", q, k, v);',
    ("kernels.cu", 4466): 'check_int_value("apa_blend_softmax", "rows (launch grid)", rows);',
    ("kernels.cu", 4628): 'check_int_value("apa_blend_softmax_sink", "rows B * H * L (launch grid)", rows);',
    ("kernels.cu", 4883): 'check_int_value("int4_linear_fused", "launch grid (N + 7) / 8"',
    ("kernels.cu", 4910): 'check_int_value("int4_linear_fused", "launch grid (N + 15) / 16"',
    ("kernels.cu", 5323): 'check_int_value("intn_linear_fused", "launch grid (N + 7) / 8"',
    ("kernels.cu", 5349): 'check_int_value("intn_linear_fused", "launch grid (N + 15) / 16"',
    ("kernels.cu", 5571): 'check_int_value(where, "launch grid (N + 7) / 8"',
    ("kernels.cu", 5596): 'check_int_value(where, "launch grid (N + 15) / 16"',
    ("kernels.cu", 6239): 'check_int_value("argmax_last_axis", "rows (launch grid)", outer);',
    ("kernels.cu", 8373): 'check_int_value("apa_int4_sdpa_noncausal", "pack launch grid", pack_blocks);',
    ("kernels.cu", 8567): 'check_int_value("causal_softmax", "rows (launch grid)", scores.numel() / S);',
    ("kernels.cu", 8588): 'check_int_value("rms_norm", "rows (launch grid)", x.numel() / D);',
    ("kernels.cu", 9408): 'for (int d = 0; d < 4; ++d) check_int_extent("gated_delta_step", "state", state.shape, d);',
    ("conv.cu", 131): 'exceeds 2147483647, the range conv/pool computes in int; refused");',
    ("conv.cu", 154): 'if (oh > std::numeric_limits<int>::max() || ow > std::numeric_limits<int>::max())',
    ("gemm_apa.cu", 153): 'if (k.shape[3] > std::numeric_limits<int>::max() || k.numel() / k.shape[3] > std::numeric_limits<int>::max())',
}
ALIAS = {3015: 3014, 3016: 3014, 3018: 3014, 3321: 3320, 3322: 3320, 3323: 3320, 3697: 3696, 3698: 3696, 3699: 3696,
         3743: 3742, 3744: 3742, 3745: 3742, 4471: 4466, 4633: 4628, 4911: 4910, 5350: 5349, 5597: 5596, 8438: 8373,
         9409: 9408, 9410: 9408, 9413: 9408, 1537: 1536, 1538: 1536, 1539: 1536}
ROWS_G1 = {("kernels.cu", 9408): ["gated_delta_step-f2_H_intmin_Hk_minus1", "gated_delta_step-f2_q_heads_2pow32",
                                  "gated_delta_step-f2_q_heads_2pow32_minus1", "gated_delta_step-f2_state_Dv_2pow32_plus4"],
           ("kernels.cu", 3014): ["apa_selective_attention-f2_q_heads_2pow32", "apa_selective_attention-f2_rows_2pow32_VD0"],
           ("kernels.cu", 3320): ["apa_selective_attention_sink-f2_q_heads_2pow32"],
           ("kernels.cu", 3696): ["apa_selective_fwd_train-f2_q_heads_2pow32", "apa_selective_fwd_train-f2_rows_2pow32"],
           ("kernels.cu", 3742): ["apa_selective_bwd-f2_q_heads_2pow32"],
           ("kernels.cu", 4628): ["apa_blend_softmax_sink-f2_rows_over_int_empty"],
           ("kernels.cu", 6239): ["argmax_last_axis-f2_rows_2pow31_heavy"],
           ("kernels.cu", 8588): ["rms_norm-f2_rows_2pow31_heavy"],
           ("conv.cu", 131): ["im2col-f2_H_2pow32_plus4", "max_pool2d-f2_W_2pow32_plus4"],
           ("conv.cu", 154): ["im2col-f2_OH_2pow32_plus1"]}


def ef3_line(fname, anchor):
    lines = open(os.path.join(ROOT, "artifacts/eng6/suite_src/EF3", "tensor_cuda__src__" + fname)).read().split("\n")
    hits = [i + 1 for i, l in enumerate(lines) if anchor in l]
    return hits


def main():
    scan = json.load(open(sys.argv[1]))
    rows, counts, unclassified = [], {}, 0
    for s in scan["sites"]:
        f = s["file"].split("src/", 1)[1]
        if s["kind"] == "implicit" and not s["in_scanned_files"]:
            cls, why = HDR, "listed as a residual for the lead (not in the registered glob)"
        elif f == "kernels.cu":
            cls, why = K.get(s["line"], ("UNCLASSIFIED", ""))
        else:
            cls, why = OTHER.get(f, {}).get(s["line"], ("UNCLASSIFIED", ""))
        if cls == "UNCLASSIFIED":
            unclassified += 1
        row = {"site": f"tensor_cuda/src/{f}:{s['line']}", "col": s["col"], "kind": s["kind"],
               "narrowing": s.get("cast") or ("implicit to " + s.get("to", "")), "operand": s.get("operand"),
               "text": s["text"], "class": cls, "check_or_reason": why}
        if cls == D:
            key = (f, ALIAS.get(s["line"], s["line"]) if f == "kernels.cu" else
                   {("conv.cu", 155): 154, ("gemm_apa.cu", 154): 153}.get((f, s["line"]), s["line"]))
            anchor = FIXED_AT.get(key)
            row["fixed_in_EF3"] = {"refusal": anchor, "ef3_lines": ef3_line(f, anchor) if anchor else []}
            row["g1_rows"] = ROWS_G1.get(key, [])
        rows.append(row)
        counts[cls] = counts.get(cls, 0) + 1
    defect_sites = sorted({r["site"] for r in rows if r["class"] == D}, key=lambda x: (x.split(":")[0], int(x.split(":")[1])))
    no_fix = [r["site"] for r in rows if r["class"] == D and not r["fixed_in_EF3"]["ef3_lines"]]
    out = {"tree": "pre-F2 tree (F1-A1, reviewed by ENG6-REV2); line numbers are that tree's; fixes cite EF3",
           "scanner": "scripts/eng6_narrowscan.py: explicit casts in host code plus GCC -Wconversion on the host "
                      "translation (nvcc -cuda) of every .cu and on every .cpp (logs: artifacts/eng6/f2/wconv/)",
           "definition": __doc__.split("\n\n")[1].replace("\n", " "),
           "n_sites": len(rows), "counts_per_class": counts, "unclassified": unclassified,
           "defect_lines": defect_sites, "defects_without_an_EF3_refusal": no_fix,
           "residuals_outside_definition": [
               "kernel and library arguments narrowed from extents (class 'outside: ... kernel or library arguments'): "
               "a value above INT_MAX there is a wrong argument, not covered by F01's definition",
               "Tensor.sort (bindings.cpp:2046): a last extent above INT_MAX narrows topk's k",
               "included .cuh headers (apa_sp2.cuh, apa_spo/*.cuh): 63 implicit narrowings of extents, listed, not "
               "classified or fixed (outside the registered glob)"],
           "rows": rows}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("sites", len(rows), counts, "unclassified", unclassified, "defect lines", len(defect_sites),
          "without refusal", no_fix)


if __name__ == "__main__":
    main()
