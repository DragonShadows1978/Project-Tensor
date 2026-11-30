"""ENG6 Z1 census: classify every site of scripts/eng6_divscan.py's scan of Build B (7a21f68e) into DIV_CENSUS.json.

  python3 -B -P scripts/eng6_census.py artifacts/eng6/div_scan_B.json artifacts/eng6/DIV_CENSUS.json

In the order's definition (host integer division or modulo whose divisor is an operand extent, a product of extents,
a value computed from them, or a caller-supplied layout integer such as group_size, group, stride, thread count):
class guarded / cannot_be_zero / defect with the check or reason. Outside the definition (compile-time constant,
literal, floating-point division, element size): listed with the reason. Line numbers are Build B's.

Prior art: no prior art known to me for this table; the classes are the order's.
"""
import json
import sys

G, C, D = "guarded", "cannot_be_zero", "defect"
OUT_CONST, OUT_FLOAT, OUT_ESIZE = "outside: compile-time constant divisor", "outside: floating-point division", \
    "outside: divisor is an element size (dtype_size >= 1)"
K = "kernels.cu:"
ROWS = {
    "bindings.cpp:1259": (OUT_ESIZE, "isz = dtype_size(dt) >= 1 for every DType the import accepts"),
    "bindings.cpp:1296": (OUT_ESIZE, "isz = dtype_size(dt) >= 1"),
    "bindings.cpp:1814": (OUT_FLOAT, "divisor is the literal 1e6"),
    "bindings.cpp:2076": (OUT_FLOAT, "Tensor.__truediv__: 1.0 / s, a double scalar"),
    "conv.cu:25": (OUT_CONST, "kT = 256 (conv.cu:24)"),
    "conv.cu:139": (D, "make_dims' floor_div by the caller's stride sh / sw: a zero stride divides by zero before "
                       "any check (im2col, col2im, avg_pool2d, avg_pool2d backward, max_pool2d all call make_dims)"),
    "conv.cu:140": (D, "the same floor_div modulo by sh / sw"),
    "dda.cu:248": (OUT_CONST, "constexpr threads = 256 (dda.cu:247)"),
    "gemm_apa.cu:92": (G, "`KVH <= 0 ||` short-circuits before `H % KVH` in the same condition (gemm_apa.cu:91-92)"),
    "gemm_apa.cu:111": (G, "validate() refused KVH <= 0 at gemm_apa.cu:91-93"),
    "gemm_apa.cu:117": (G, "`rows > 0 &&` in the same condition"),
    "gemm_apa.cu:119": (G, "validate() refused KVH <= 0 at gemm_apa.cu:91-93"),
    "gemm_apa.cu:153": (G, "quantize's callers run after validate() (D <= 0 refused, gemm_apa.cu:91) or "
                           "apa_gemm_selective_quantize_k's k.shape[3] <= 0 refusal (gemm_apa.cu:673-677)"),
    "gemm_apa.cu:438": (OUT_CONST, "kThreads = 256 (gemm_apa.cu:27)"),
    "gemm_apa.cu:457": (OUT_CONST, "kThreads = 256"),
    "gemm_apa.cu:657": (OUT_FLOAT, "double kChunkTransientBudget / bytes_per_query_position, guarded by > 0.0"),
    "gemm_apa.cu:719": (OUT_CONST, "kThreads = 256"),
    "gemm_apa.cu:746": (OUT_CONST, "kThreads = 256"),
    "gemm_apa.cu:763": (OUT_CONST, "kThreads = 256"),
    "gemm_apa.cu:782": (OUT_CONST, "kThreads = 256"),
    "gemm_apa.cu:827": (OUT_CONST, "kThreads = 256"),
    K + "572": (OUT_ESIZE, "bytes = dtype_size(dtype_) >= 1"),
    K + "611": (OUT_CONST, "kT = 256 (kernels.cu:610)"),
    K + "865": (OUT_CONST, "kT = 256"),
    K + "1043": (G, "known == 0 refused at kernels.cu:1040-1041 (reshape -1 inference)"),
    K + "1047": (G, "known == 0 refused at kernels.cu:1040-1041"),
    K + "2812": (OUT_CONST, "part_keys = TC_APA_SPLITK_PART_KEYS = 2048 (kernels.cu:2428)"),
    K + "2820": (G, "`rows > 0 ?` ternary in the same expression"),
    K + "2824": (G, "num_parts = min(max(wanted, 1), S); both callers of the layout refuse S <= 0 first "
                    "(apa_selective_int4: kernels.cu:7928-7930; apa_int4_decode_plan: kernels.cu:8122-8124)"),
    K + "2826": (C, "part_keys = ceil(raw / 128) * 128 with raw >= 1 (S >= 1, line above) is >= 128"),
    K + "2876": (G, "`override_keys > 0` at kernels.cu:2874"),
    K + "2911": (OUT_CONST, "part_keys = TC_APA_SPLITK_PART_KEYS = 2048"),
    K + "2967": (G, "`(KVH > 0) ?` ternary"),
    K + "3272": (G, "`(KVH > 0) ?` ternary"),
    K + "3647": (G, "`(KVH>0)?` ternary"),
    K + "3693": (G, "`(KVH>0)?` ternary"),
    K + "3857": (G, "apa_selective_bwd_bk1_cuda's only caller, apa_selective_bwd_variant, refuses KVH <= 0 "
                    "(ops.cpp:1450); bindings.cpp:62 only declares it"),
    K + "3974": (G, "apa_selective_bwd_bk2_cuda's only caller, apa_selective_bwd_variant, refuses KVH <= 0 "
                    "(ops.cpp:1450)"),
    K + "4401": (G, "`(S > 0 ? S : 1)`"),
    K + "4407": (G, "`S == 0 || bulk.numel() == 0` returns first (kernels.cu:4406)"),
    K + "4639": (D, "int4_dequant: K / group_size with group_size unchecked (0 divides by zero)"),
    K + "4780": (D, "int4_linear_fused: x.numel() / K with K = x.shape[-1] = 2 * packed.shape[1] = 0 admitted"),
    K + "4781": (D, "int4_linear_fused: K / group_size with group_size unchecked"),
    K + "4795": (OUT_CONST, "warps = threads / 32 = 8 (threads = 256, kernels.cu:4794)"),
    K + "4822": (OUT_CONST, "TC_I4_TILE = 16 (kernels.cu:4674)"),
    K + "4823": (OUT_CONST, "TC_I4_TILE = 16"),
    K + "4992": (OUT_CONST, "kW8Group = 32 (kernels.cu:4859)"),
    K + "4998": (OUT_CONST, "kW8Group = 32"),
    K + "5003": (G, "K <= 0 refused at kernels.cu:4992-4994 (w8a16_matmul)"),
    K + "5014": (OUT_CONST, "kW8TileN = 64"),
    K + "5015": (OUT_CONST, "kW8TileM = 64"),
    K + "5021": (OUT_CONST, "kW8Group = 32"),
    K + "5051": (G, "validate_intn_weight: group_size <= 0 refused at kernels.cu:5047-5048"),
    K + "5064": (G, "group_size <= 0 refused at kernels.cu:5047-5048"),
    K + "5116": (G, "intn_dequant calls validate_intn_weight first (kernels.cu:5113)"),
    K + "5224": (G, "intn_linear_fused calls validate_intn_weight first (kernels.cu:5222): K <= 0 refused"),
    K + "5226": (G, "validate_intn_weight at kernels.cu:5222: group_size <= 0 refused"),
    K + "5235": (OUT_CONST, "warps = 8"),
    K + "5261": (OUT_CONST, "TC_I4_TILE = 16"),
    K + "5262": (OUT_CONST, "TC_I4_TILE = 16"),
    K + "5471": (D, "mxfp4_linear_launch: x.numel() / K with K = 32 * G and G = blocks.shape[1] = 0 admitted by "
                    "validate_mxfp4_weight / validate_mxfp4_expert_weight (mxfp4_linear, mxfp4_linear_expert)"),
    K + "5480": (OUT_CONST, "warps = 8"),
    K + "5505": (OUT_CONST, "TC_I4_TILE = 16"),
    K + "5506": (OUT_CONST, "TC_I4_TILE = 16"),
    K + "5630": (D, "kv_int4_pack: D % group with the caller's group unchecked (0 divides by zero)"),
    K + "5632": (D, "kv_int4_pack: D / group"),
    K + "5670": (D, "kv_int4_unpack: D / group with group unchecked"),
    K + "5688": (D, "embedding_forward: weight.numel() / V with V = weight.shape[0] = 0 (EMBED-V0-DIV)"),
    K + "5706": (D, "embedding_backward: numel_of(weight_shape) / V"),
    K + "5991": (G, "`S == 0 || k == 0 || a.numel() == 0` returns first (kernels.cu:5990, topk)"),
    K + "6071": (G, "N <= 0 refused at kernels.cu:6070 (argmax_last_axis)"),
    K + "7869": (OUT_CONST, "qtile::kTQ = 64 (kernels.cu:7445)"),
    K + "7934": (G, "KVH64 <= 0 refused at kernels.cu:7928-7930"),
    K + "7960": (G, "KVH64 <= 0 refused (kernels.cu:7928-7930) and KVH64 > INT_MAX refused (kernels.cu:7952), so "
                    "(int)KVH64 >= 1"),
    K + "8115": (OUT_FLOAT, "float value / (float)repeats"),
    K + "8188": (OUT_FLOAT, "1.0 / (double)Lk64"),
    K + "8211": (OUT_CONST, "warps_per_block = threads / 32 = 4 (constexpr threads = 128)"),
    K + "8218": (OUT_CONST, "qtile::kTQ = 64"),
    K + "8276": (OUT_CONST, "warps_per_block = 4"),
    K + "8404": (G, "`S == 0 || scores.numel() == 0` returns first (kernels.cu:8403)"),
    K + "8424": (G, "`D == 0 || x.numel() == 0` returns first (kernels.cu:8423)"),
    K + "8429": (OUT_FLOAT, "1.0f / (float)D"),
    K + "8504": (G, "`if (n)`: n > 0 gives Ls >= 1 and Ls > CAP is refused (kernels.cu:8494-8495), so CAP >= 1"),
    K + "9252": (D, "gated_delta_step: H % Hk with Hk = (int)q.shape[1] = 0 reached when v.shape[1] == H"),
    K + "9383": (G, "every extent <= 0 refused at kernels.cu:9376-9378 (apa_sp)"),
    K + "9388": (G, "every extent <= 0 refused at kernels.cu:9376-9378"),
    K + "9410": (G, "every extent <= 0 refused at kernels.cu:9376-9378"),
    K + "9575": (G, "`KVH<=0 ||` short-circuits before `H%KVH` in the same condition"),
    "matmul.cu:135": (C, "p.batch starts at 1 on this branch (no zero leading extent) and is multiplied only by "
                         "extents >= 1 (matmul.cu:131-140)"),
    "ops.cpp:1090": (OUT_FLOAT, "1.0 / (double)cnt"),
    "ops.cpp:1450": (G, "`KVH<=0 ||` short-circuits before `H%KVH` in the same condition"),
    "paint_bake.cu:365": (G, "validate_launch_threads(threads) at paint_bake.cu:353 refuses threads < 32"),
    "paint_bake.cu:442": (G, "validate_launch_threads(threads) at paint_bake.cu:435"),
    "paint_inpaint.cu:194": (G, "validate_launch_threads at paint_inpaint.cu:184 (threads >= 32, so "
                                "warps_per_block >= 1)"),
    "paint_raster.cu:86": (G, "height and width must be positive (refused above, paint_raster.cu:79-80)"),
    "paint_raster.cu:347": (G, "unpack_winners' callers pass threads validated at paint_raster.cu:384 or 256 "
                               "(paint_raster.cu:429)"),
    "paint_raster.cu:395": (G, "validate_launch_threads at paint_raster.cu:384"),
    "paint_raster.cu:422": (G, "validate_launch_threads(face_threads) at paint_raster.cu:412"),
    "paint_raster.cu:463": (G, "validate_launch_threads(pixel_threads) at paint_raster.cu:456"),
    "terrain.cu:2097": (OUT_CONST, "constexpr threads = 256"),
    "terrain.cu:2207": (OUT_CONST, "constexpr threads = 256"),
    "terrain_objects.cu:431": (OUT_CONST, "constexpr threads = 256"),
}
FIXES = {
    "conv.cu:139": "make_dims refuses sh == 0 or sw == 0 before floor_div: '<entry>: stride (sh, sw) = (..) must be "
                   "nonzero'; Build B's sibling path refuses (the oh/ow <= 0 refusal, conv.cu:145-150)",
    "conv.cu:140": "same fix as conv.cu:139",
    K + "4639": "Q1 validator (validate_int4_weight) runs first: group_size <= 0 refused",
    K + "4780": "Q1 validator: K = 2 * packed.shape[1] == 0 refused ('in_features must be > 0'); M is then x.numel() "
                "/ K with K >= 1",
    K + "4781": "Q1 validator: group_size <= 0 refused",
    K + "5471": "mxfp4_linear_launch: M is the product of x.shape[:-1] (no division); M == 0 or N == 0 returns the "
                "empty result first (Build B's own sibling return, kernels.cu:5476); K == 0 with a non-empty output "
                "is refused naming the entry and blocks",
    K + "5630": "kv_int4_pack refuses group == 0 first, naming the entry and group; Build B's sibling path refuses "
                "('D must be even and divisible by group', kernels.cu:5631)",
    K + "5632": "same fix as kernels.cu:5630",
    K + "5670": "kv_int4_unpack refuses group == 0 first; Build B's sibling path refuses ('slice out of range', "
                "kernels.cu:5668-5669)",
    K + "5688": "E1: row is the product of weight.shape[1:]; V == 0 with non-empty idx refused; V == 0 with empty "
                "idx returns the empty result (Build B's sibling: empty idx with V > 0 returns the empty result, "
                "kernels.cu:5693-5700)",
    K + "5706": "embedding_backward: row is the product of weight_shape[1:] (no division)",
    K + "9252": "gated_delta_step refuses q.shape[1] == 0 (Hk == 0) before the modulo, naming the entry and q; "
                "Build B's sibling path refuses ('head mismatch', kernels.cu:9252-9253)",
}


def main():
    scan = json.load(open(sys.argv[1]))
    rows, missing = [], []
    for s in scan["sites"]:
        key = f"{s['file'].split('/')[-1]}:{s['line']}"
        if s["literal"]:
            cls, why = "outside: literal divisor", f"divisor `{s['divisor']}`"
        elif key in ROWS:
            cls, why = ROWS[key]
        else:
            missing.append(s["id"])
            cls, why = "UNCLASSIFIED", ""
        r = {"site": f"{s['file']}:{s['line']}", "col": s["col"], "op": s["op"], "dividend": s["dividend"],
             "divisor": s["divisor"], "text": s["text"], "class": cls, "check_or_reason": why}
        if cls == D:
            r["fix"] = FIXES[key]
        rows.append(r)
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    inside = [r for r in rows if r["class"] in (G, C, D)]
    out = {"tree": "Build B (production main 7a21f68e), tensor_cuda/src/*.cu and *.cpp; line numbers are Build B's",
           "scanner": "scripts/eng6_divscan.py (host-side `/`, `%`, `/=`, `%=`; comments, strings, raw strings and "
                      "preprocessor lines blanked; __global__ / __device__-only bodies skipped)",
           "starter_greps": "L82: 73 + 11 lines at 7a21f68e (artifacts/eng6/L99_readings.txt); every host-side hit "
                            "is a scanned site",
           "n_sites": len(rows), "counts_per_class": counts,
           "in_definition": {k: v for k, v in counts.items() if k in (G, C, D)},
           "unclassified": missing,
           "defects": [r for r in rows if r["class"] == D],
           "rows": rows}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("sites", len(rows), "in definition", len(inside), counts, "unclassified", missing)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
