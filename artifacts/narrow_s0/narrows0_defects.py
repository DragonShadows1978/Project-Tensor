"""NARROW-S0 producing paths: smallest operand per defect_reachable site, its device bytes, the narrowed value before and
after (Python integers), and one L55 example per class.

  python3 -B -P artifacts/narrow_s0/narrows0_defects.py <NARROW_CENSUS.json> <out json>

Fit rule (an assumption, lead to check against the device's free memory): a GPU witness is possible when the operands
plus the entry's own outputs total at most 11 GiB on the 12 GB device. Host rows run in the 12 G scope (L114), so a
host-operand refusal row is possible up to the same 11 GiB.
Prior art: two's-complement modular narrowing (ISO C++20 [conv.integral]; implementation-defined before C++20, modular
on GCC). No prior art known to me for the table.
"""
import json
import sys

GIB = 1 << 30
FIT = 11 * GIB


def i32(v):
    return ((v + (1 << 31)) % (1 << 32)) - (1 << 31)


def u32(v):
    return v % (1 << 32)


def case(did, entry, binding, sites, operand, value, after, tensors, effect, eng6, consumers, note=""):
    total = sum(b for _, b in tensors)
    return {"id": did, "entry": entry, "public_binding": binding, "sites": sites, "smallest_operand": operand,
            "narrowed_value_before": value, "narrowed_value_after": after,
            "device_tensors": [{"tensor": n, "bytes": b, "GiB": round(b / GIB, 3)} for n, b in tensors],
            "total_GiB": round(total / GIB, 3), "gpu_witness_fits_12GB": total <= FIT,
            "witness": ("GPU line" if total <= FIT else "CPU arithmetic model (operands exceed the 12 GB device)"),
            "effect_on_current_build": effect, "eng6_refusal_stops_it": eng6, "consumers": consumers, "note": note}


def main():
    census = json.load(open(sys.argv[1]))
    T31, T32 = 1 << 31, 1 << 32
    none_consumer = "no call in Voice engine or GRM; GRAPA product code does not call it (grep, product paths)"
    D = [
        case("D1", "apa_quantize_gather", "bindings.cpp:2353", ["kernels.cu:2141:12"],
             "boundaries fp16 [2^31] (4 GiB), codebook fp16 [2^31 + 1], rotated fp16 [1]", T31, i32(T31),
             [("boundaries [2^31] fp16", T31 * 2), ("codebook [2^31+1] fp16", (T31 + 1) * 2), ("rotated+out", 4)],
             "nb < 0: the binary search never runs and every element maps to codebook[0]; returns normally",
             "no (apa_quantize_gather has no range check)",
             "GRAPA grapa/codebooks.py:80 passes boundaries of (1 << bits) - 1 entries; far below 2^31"),
        case("D2", "apa_blend_softmax", "bindings.cpp:2640", ["kernels.cu:4478:46", "kernels.cu:4483:46"],
             "bulk fp16 [1, 2^31], rank fp16 [1, 2^31] (same shape as bulk in a faithful call)", T31, i32(T31),
             [("bulk", T31 * 2), ("rank", T31 * 2), ("out", T31 * 2)],
             "S < 0: the row loops never run, the output is never written (uninitialised memory returned); "
             "S = 2^32 + s narrows to s and the kernel reads a stride-s row",
             "no (only rows is checked, kernels.cu:4469)", none_consumer + "; GRAPA grapa/attention.py:16 names it "
             "in a comment only",
             "rank's shape is not validated against bulk (a separate defect, not a narrowing): a 1-element rank "
             "would let a GPU line run in 8 GiB, but only by relying on that second defect. A refusal placed before "
             "the output allocation lets the fixed build's witness run with bulk + rank = 8 GiB on the GPU."),
        case("D3", "apa_blend_softmax_sink", "bindings.cpp:2648", ["kernels.cu:4634:29", "kernels.cu:4639:29"],
             "bulk and rank fp16 [1, 1, 1, 2^31] (rank shape enforced equal, kernels.cu:4617), sinks fp16 [1]", T31,
             i32(T31), [("bulk", T31 * 2), ("rank", T31 * 2), ("out", T31 * 2), ("sinks", 2)],
             "as D2", "no (only rows = B*H*L, kernels.cu:4625)", none_consumer,
             "With the refusal before the output allocation, the fixed build's witness needs bulk + rank = 8 GiB."),
        case("D4", "int4_linear_fused (tile path)", "bindings.cpp:2362", ["kernels.cu:4874:11"],
             "group_size 1, K = 2^31: x fp16 [1, 2^31], packed [1, 2^30], scales fp16 [1, 2^31]", T31, i32(T31),
             [("x", T31 * 2), ("packed", T31 // 2), ("scales", T31 * 2), ("out", 2)],
             "G < 0 in the tile kernel's scale index; at this size K's own wrap (D6) already empties the k loop, "
             "so a G-only effect needs K >= 2^32 (CPU model)",
             "no (K is checked for int64 overflow only, kernels.cu:4703)", none_consumer),
        case("D5", "int4_linear_fused (GEMV path, M = 1)", "bindings.cpp:2362", ["kernels.cu:4902:46"],
             "N = 2^31, K = 8, group_size 8: packed [2^31, 4], scales fp16 [2^31, 1], out fp16 [1, 2^31]", T31,
             i32(T31), [("packed", T31 * 4), ("scales", T31 * 2), ("out", T31 * 2), ("x", 16)],
             "N < 0: every warp returns at n >= N; out is never written",
             "no (only the grid (N + 7) / 8 is checked, kernels.cu:4885)", none_consumer),
        case("D6a", "int4_linear_fused (tile path) M", "bindings.cpp:2362", ["kernels.cu:4922:42"],
             "M = 2^31, K = 2: x fp16 [2^31, 2], out fp16 [2^31, 1]", T31, i32(T31),
             [("x", T31 * 2 * 2), ("out", T31 * 2), ("packed+scales", 4)],
             "row < M is never true: out is never written", "no (only (M + 15) / 16, kernels.cu:4914)", none_consumer),
        case("D6b", "int4_linear_fused (tile path) N", "bindings.cpp:2362", ["kernels.cu:4922:50"],
             "N = 2^31, K = 2, group_size 2 (not a multiple of 8, so the tile path): packed [2^31, 1], scales fp16 "
             "[2^31, 1], out fp16 [1, 2^31]", T31, i32(T31),
             [("packed", T31), ("scales", T31 * 2), ("out", T31 * 2), ("x", 4)],
             "col < N is never true: out is never written", "no (only (N + 15) / 16, kernels.cu:4913)",
             none_consumer, "10 GiB: inside the 11 GiB rule but tight; lead to check free memory on the device"),
        case("D6c", "int4_linear_fused (tile path) K", "bindings.cpp:2362", ["kernels.cu:4922:58"],
             "K = 2^31, group_size 2^30 (G = 2), M = N = 1: x fp16 [1, 2^31], packed [1, 2^30], scales fp16 [1, 2]",
             T31, i32(T31), [("x", T31 * 2), ("packed", T31 // 2), ("scales", 4), ("out", 2)],
             "the k loop never runs: out = 0 instead of x . dequant(W)",
             "no (K is checked for int64 overflow only, kernels.cu:4703)", none_consumer),
        case("D7", "intn_linear_fused (GEMV path)", "bindings.cpp:2372", ["kernels.cu:5349:46"],
             "N = 2^31, in_features K = 1, bits 2, group_size 1: packed [2^31, 1], scales fp16 [2^31, 1], out fp16 "
             "[1, 2^31]", T31, i32(T31), [("packed", T31), ("scales", T31 * 2), ("out", T31 * 2), ("x", 2)],
             "every warp returns at n >= N: out is never written", "no (only (N + 7) / 8, kernels.cu:5333)",
             none_consumer, "10 GiB: tight, lead to check"),
        case("D8a", "intn_linear_fused (tile path) M", "bindings.cpp:2372", ["kernels.cu:5369:42"],
             "M = 2^31, K = 1, bits 2, group_size 1, N = 1: x fp16 [2^31, 1], out fp16 [2^31, 1]", T31, i32(T31),
             [("x", T31 * 2), ("out", T31 * 2), ("packed+scales", 4)],
             "row < M is never true: out is never written", "no (only (M + 15) / 16, kernels.cu:5361)", none_consumer),
        case("D8b", "intn_linear_fused (tile path) N", "bindings.cpp:2372", ["kernels.cu:5369:50"],
             "N = 2^31 with M = 2, K = 1: out fp16 [2, 2^31], packed [2^31, 1], scales fp16 [2^31, 1]", T31, i32(T31),
             [("out", T31 * 2 * 2), ("packed", T31), ("scales", T31 * 2)],
             "col < N is never true: out is never written", "no (only (N + 15) / 16, kernels.cu:5360)", none_consumer),
        case("D8c", "intn_linear_fused (tile path) K", "bindings.cpp:2372", ["kernels.cu:5369:58"],
             "K = 2^31, bits 2, group_size 2^30 (G = 2), M = N = 1: x fp16 [1, 2^31], packed [1, 2^29]", T31,
             i32(T31), [("x", T31 * 2), ("packed", T31 // 4), ("scales", 4), ("out", 2)],
             "the k loop never runs: out = 0", "no (kernels.cu:5131-5135 check only int64 overflow)", none_consumer),
        case("D8d", "intn_linear_fused (tile path) bytes", "bindings.cpp:2372", ["kernels.cu:5369:66"],
             "bytes = ceil(K * 3 / 8) = 2^31 at K = 5726623062 (bits 3): x fp16 [1, K]", T31, i32(T31),
             [("x", 5726623062 * 2), ("packed", T31)],
             "wrong packed row stride; masked at this size by K's own wrap (D8c)", "no", none_consumer),
        case("D8e", "intn_linear_fused (tile path) G", "bindings.cpp:2372", ["kernels.cu:5370:27"],
             "group_size 1, K = 2^31: scales fp16 [1, 2^31], x fp16 [1, 2^31], packed [1, 2^29]", T31, i32(T31),
             [("x", T31 * 2), ("scales", T31 * 2), ("packed", T31 // 4), ("out", 2)],
             "G < 0 in the scale index; masked at this size by K's wrap (D8c); a G-only effect needs K >= 2^32",
             "no", none_consumer),
        case("D9", "mxfp4_linear / mxfp4_linear_expert (GEMV path)", "bindings.cpp:2376, :2378", ["kernels.cu:5599:46"],
             "N = 2^31, G = 1 (K = 32): blocks [2^31, 1, 16], scales [2^31, 1], out fp16 [1, 2^31]", T31, i32(T31),
             [("blocks", T31 * 16), ("scales", T31), ("out", T31 * 2)],
             "out never written", "no (only (N + 7) / 8, kernels.cu:5584)", none_consumer),
        case("D10a", "mxfp4 (tile path) M", "bindings.cpp:2376, :2378", ["kernels.cu:5619:42"],
             "M = 2^31, K = 32: x fp16 [2^31, 32]", T31, i32(T31), [("x", T31 * 32 * 2), ("out", T31 * 2)],
             "out never written", "no (only (M + 15) / 16, kernels.cu:5611)", none_consumer),
        case("D10b", "mxfp4 (tile path) N", "bindings.cpp:2376, :2378", ["kernels.cu:5619:50"],
             "N = 2^31, G = 1, M = 2: blocks [2^31, 1, 16]", T31, i32(T31),
             [("blocks", T31 * 16), ("scales", T31), ("out", T31 * 2 * 2)],
             "out never written", "no (only (N + 15) / 16, kernels.cu:5610)", none_consumer),
        case("D10c", "mxfp4 (tile path) K", "bindings.cpp:2376, :2378", ["kernels.cu:5619:58"],
             "G = 2^26 (K = 2^31), M = N = 1: blocks [1, 2^26, 16], scales [1, 2^26], x fp16 [1, 2^31]", T31,
             i32(T31), [("blocks", (1 << 26) * 16), ("scales", 1 << 26), ("x", T31 * 2), ("out", 2)],
             "the k loop never runs: out = 0", "no (kernels.cu:5568 checks only int64 overflow of 32 * G)",
             none_consumer),
        case("D10d", "mxfp4 (tile path) G", "bindings.cpp:2376, :2378", ["kernels.cu:5619:66"],
             "G = 2^31: blocks [1, 2^31, 16], x fp16 [1, 2^36]", T31, i32(T31),
             [("blocks", T31 * 16), ("x", (1 << 36) * 2)], "masked by K's wrap", "no", none_consumer),
        case("D11", "Tensor.sort", "bindings.cpp:2045-2046", ["bindings.cpp:2046:46"],
             "a tensor whose last extent is 2^32 (k narrows to 0); 2^31 narrows k to -2^31", T32, i32(T32),
             [("input uint8 [2^32] (dtype not checked before the k == 0 return)", T32)],
             "last extent 2^32: returns empty values and indices of shape (0,) with no error; last extent 2^31: "
             "refused with 'topk: selected index k=-2147483648 out of range' (kernels.cu:6233-6235), a refusal "
             "naming a k the caller never passed",
             "no (topk_nd's k range check sees the narrowed k)",
             "no Tensor.sort call found in Voice, GRAPA or GRM product code: every `.sort(` hit is numpy or a list",
             "The k == 0 return precedes any dispatch or launch (kernels.cu:6239), so a host tensor of 4 GiB shows "
             "the wrong result on the CPU; lead to check that a 2^32-element host uint8 tensor can be built through "
             "the public API."),
        case("D12", "apa_gemm_selective_attention, _cached, _debug, apa_blend_softmax, apa_blend_softmax_sink "
             "(scalar Lq and window)", "bindings.cpp:2534, :2545, :2569, :2640, :2648",
             ["bindings.cpp:2540:24", "bindings.cpp:2540:39", "bindings.cpp:2552:24", "bindings.cpp:2552:39",
              "bindings.cpp:2574:9", "bindings.cpp:2574:24", "bindings.cpp:2644:47", "bindings.cpp:2644:62",
              "bindings.cpp:2653:49", "bindings.cpp:2653:64"],
             "Lq = 2^32 + 5 (narrows to 5) or Lq = 2^31 (narrows to -2^31, the legacy Lq <= 0 path); any small "
             "operands", T32 + 5, i32(T32 + 5), [("small q/k/v or bulk/rank", 4096)],
             "the call runs with a different causal geometry and returns normally (no error)",
             "no (the narrowing happens in the binding, before the engine)", "no consumer passes Lq or window "
             "near 2^31 (GRAPA product code does not call these entries)",
             "Scalar argument, not an operand extent: lead ruling R-2. A refusal in the binding runs before any "
             "device work, so the fixed build's witness is a CPU row."),
    ]
    examples = {
        "defect_reachable": {"site": "kernels.cu:2141:12", "expression": "(int)boundaries.numel()",
                             "operand": "boundaries [2^31]", "before": 1 << 31, "after": i32(1 << 31),
                             "stopped_by": "nothing"},
        "guarded_upstream": {"site": "kernels.cu:3078:13", "expression": "(int)k.shape[1]",
                             "operand": "k.shape[1] = 2^31", "before": 1 << 31, "after": i32(1 << 31),
                             "stopped_by": "check_attention_int_extents at kernels.cu:3073 refuses k.shape[1] > "
                                           "INT_MAX first, so the narrowing never sees it"},
        "harmless": {"site": "kernels.cu:686:37", "expression": "static_cast<int>((n + 255) / 256)",
                     "operand": "n = 12 * 2^30 (every byte of the 12 GB device as one-byte elements)",
                     "before": (12 * GIB + 255) // 256, "after": i32((12 * GIB + 255) // 256),
                     "bound": "a change needs n >= 2^39 - 255 = %d elements" % ((1 << 39) - 255),
                     "at_bound_before": ((1 << 39) - 255 + 255) // 256,
                     "at_bound_after": i32(((1 << 39) - 255 + 255) // 256)},
        "unclassified": "none (0 sites)",
    }
    gpu = [d["id"] for d in D if d["gpu_witness_fits_12GB"]]
    out = {"fit_rule_bytes": FIT, "defects": D, "gpu_witness_possible": gpu,
           "cpu_model_only": [d["id"] for d in D if not d["gpu_witness_fits_12GB"]], "l55_examples": examples,
           "census_counts": census["counts_per_class"]}
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    for d in D:
        print(d["id"], d["total_GiB"], d["gpu_witness_fits_12GB"], d["narrowed_value_before"], "->",
              d["narrowed_value_after"])
    print("L55", json.dumps(examples))


if __name__ == "__main__":
    main()
