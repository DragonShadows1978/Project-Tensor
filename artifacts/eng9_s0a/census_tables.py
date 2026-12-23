"""ENG9 S0-A engine-side tables (in-place entries, grad-mode reads), each cite checked against the base sources."""
# Prior art: no prior art known to me (token check of file:line cites).
import json
import subprocess
import sys

ROOT, CALLERS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
B, K, P, O, A, F = ("tensor_cuda/src/bindings.cpp", "tensor_cuda/src/kernels.cu",
                    "tensor_cuda/src/apa_spo/packed_launcher.cuh", "tensor_cuda/src/ops.cpp",
                    "tensor_cuda/src/autograd.cpp", "tensor_cuda/tensor_cuda/functional.py")

# (entry, binding cite, implementation cite, storage written, revision bump cite or None, note)
INPLACE = [
    ("Tensor.fill_", (B, 1951, '"fill_"'), (K, 997, "void fill_("), "self", (K, 1033, "a.mark_modified()"), ""),
    ("Tensor.mark_modified", (B, 1973, '"mark_modified"'), (B, 1976, "mark_modified()"), "none (marker)",
     (B, 1976, "mark_modified()"), "the documented contract for external writes"),
    ("write_rows", (B, 2126, '"write_rows"'), (K, 8927, "void write_rows("), "buf", (K, 8985, "buf.mark_modified()"),
     "refused while grad mode is on (ops.cpp:486)"),
    ("sgd_step", (B, 2688, '"sgd_step"'), (K, 6179, "void sgd_step("), "param, momentum buf",
     (K, 6190, "param.mark_modified()"), "buf bumped at 6191"),
    ("adam_step", (B, 2691, '"adam_step"'), (K, 6193, "void adam_step("), "param, m, v",
     (K, 6208, "param.mark_modified()"), "m, v bumped at 6209-6210"),
    ("rmsprop_step", (B, 2695, '"rmsprop_step"'), (K, 2151, "void rmsprop_step("), "param, sq",
     (K, 2162, "param.mark_modified()"), "sq at 2163"),
    ("lion_step", (B, 2698, '"lion_step"'), (K, 2120, "void lion_step("), "param, m", (K, 2131, "param.mark_modified()"),
     "m at 2132"),
    ("radam_step", (B, 2701, '"radam_step"'), (K, 2134, "void radam_step("), "param, m, v",
     (K, 2147, "param.mark_modified()"), "m, v at 2148-2149"),
    ("adagrad_step", (B, 2706, '"adagrad_step"'), (K, 2165, "void adagrad_step("), "param, acc",
     (K, 2176, "param.mark_modified()"), "acc at 2177"),
    ("scale_", (B, 2709, '"scale_"'), (K, 2179, "void scale_("), "t", (K, 2187, "param.mark_modified()"),
     "optim.py GradScaler and clip_grad_norm_ call it on .grad"),
    ("axpy_", (B, 2710, '"axpy_"'), (K, 6133, "void axpy_("), "p", (K, 6177, "if (bytes) param.mark_modified()"), ""),
    ("_spo2.packed_append_pitched", (B, 3089, '"packed_append_pitched"'), (P, 346, "void apa_spq1_pack_pitched("),
     "k (rows), v (rows), codes, sc", (P, 343, "k.mark_modified()"),
     "codes and sc are written but not bumped; v bumped at 344"),
    ("_spo2.packed_append", (B, 3097, '"packed_append"'), (P, 230, "void apa_spq1_pack("), "codes, sc", None,
     "no bump (documented gap: checkpoint and attach_vjp docstrings)"),
    ("_spo2._session_append", (B, 3177, '"_session_append"'), (P, 353, "void apa_session_append("),
     "k, v, codes, scales", (P, 343, "k.mark_modified()"), "through the pitched impl; codes and scales not bumped"),
    ("Tensor.__dlpack__ (export)", (B, 1926, '"__dlpack__"'), (B, 1926, '"__dlpack__"'),
     "any, by the consumer library", None, "foreign writes do not bump; caller must call mark_modified()"),
    ("Tensor.data_ptr", (B, 1943, '"data_ptr"'), (B, 1948, "data_ptr()"), "any, by raw pointer", None,
     "raw writes do not bump; caller must call mark_modified()"),
    ("_from_dlpack_capsule (import)", (B, 2818, '"_from_dlpack_capsule"'), (B, 2818, '"_from_dlpack_capsule"'),
     "the producer's memory", None, "a re-import of an engine tensor gets its own Storage and revision"),
]
NOT_INPLACE = [
    ("splice_rows / evict_rows / export_* / swap_row_pairs_with_rope / evict_row_pairs / arena_row_pair_transaction",
     (O, 492, "Tensor splice_rows("), "return fresh Tensors (Tensor::make); refused under grad mode"),
    ("terrain_render (objects overlay)", (O, 438, "terrain_render_objects_overlay("),
     "writes its own fresh outputs only"),
    ("kv_int4_pack", (B, 2436, '"kv_int4_pack"'), "scales_out is a fresh local in the binding"),
    ("gated_delta_step", (B, 2404, '"gated_delta_step"'), "functional: returns (out, new_state)"),
    ("ApaInt4Workspace (reset, _rewind, int4_workspace attention)", (B, 2101, '"reset"'),
     "writes workspace-internal NDArrays that have no Tensor handle"),
]
GRADMODE_CPP = [
    ((A, 17, "g_grad_enabled{true}"), "the global mode (std::atomic<bool>)", "state"),
    ((A, 18, "callback_grad_mode"), "thread-local override, set only inside a VJP callback", "state"),
    ((A, 20, "callback_grad_mode.value_or(g_grad_enabled.load())"), "grad_enabled(): the one accessor", "accessor"),
    ((A, 23, "if (callback_grad_mode) callback_grad_mode = e;"), "set_grad_enabled(): override or global", "setter"),
    ((A, 108, "if (grad_enabled())"), "Tensor::from_op: registers the backward or not", "decision (single read)"),
    ((A, 152, "if (!grad_enabled() || !any_active) return value;"),
     "Tensor::attach_vjp: first read; from_op (108) reads again via 157", "decision read twice (152, then 108)"),
    ((B, 158, "bool req = grad_enabled() && any_req;"),
     "checkpoint_py: path choice; from_op (108) reads again via 198 after fn ran under NoGradGuard",
     "decision read twice (158, then 108)"),
    ((B, 187, "NoGradGuard guard;"), "checkpoint_py forward: sets and restores the GLOBAL mode around fn",
     "global write (cross-thread)"),
    ((B, 213, "bool prev = grad_enabled();"), "checkpoint backward replay: save", "read"),
    ((B, 214, "set_grad_enabled(true);"), "checkpoint backward replay: sets the GLOBAL mode on during replay",
     "global write (cross-thread)"),
    ((B, 2751, '"is_grad_enabled"'), "Python export", "accessor"),
    ((B, 2752, '"set_grad_enabled"'), "Python export", "setter"),
    (("tensor_cuda/include/tc/autograd.h", 100, "prev(grad_enabled())"), "NoGradGuard: save/set/restore", "global write"),
    (("tensor_cuda/src/bwd_selftest.cpp", 34, "grad_enabled()"), "SelfTestGradGuard: save/set/restore",
     "global write"),
] + [((O, n, "if (tc::grad_enabled())"), "inference-only refusal (no backward registered)", "decision (single read)")
     for n in (486, 494, 503, 522, 531, 543, 560, 587, 613, 638)]
GRADMODE_PY = [
    ((F, 167, "tc.is_grad_enabled() and weights.requires_grad"),
     "_causal_pv: per-group read inside the loop, then tc.cat/tc.matmul from_op read again",
     "decision read more than once"),
    ((F, 194, "grad = tc.is_grad_enabled() and weights.requires_grad"),
     "_pv_hiding: one read, then each op's from_op", "decision read twice"),
    ((F, 313, "not tc.is_grad_enabled()"), "SDPA fused non-causal route (backward throws)", "path read"),
    ((F, 324, "and not tc.is_grad_enabled()):"), "SDPA fused causal softmax route (backward throws)", "path read"),
    ((F, 345, 'hasattr(tc, "causal_softmax") and not tc.is_grad_enabled()'), "SDPA fused row softmax route",
     "path read"),
    (("tensor_cuda/tensor_cuda/__init__.py", 1540, "prev = _C.is_grad_enabled()"), "no_grad(): save/set/restore",
     "global write"),
    (("tc_signal/tc_signal/__init__.py", 62, "tc.is_grad_enabled()"),
     "_grad_context: route choice, then attach_vjp reads twice more (152, 108)", "decision read three times"),
]


def check(cite):
    path, line, token = cite
    text = open(f"{ROOT}/{path}").read().splitlines()
    ok = 0 < line <= len(text) and token in text[line - 1]
    return {"cite": f"{path}:{line}", "token": token, "ok": ok, "text": text[line - 1].strip()[:160] if ok else None}


callers = json.load(open(CALLERS))
role_counts = {k: v for k, v in callers["counts"].items()}
inplace = [{"entry": e, "binding": check(b), "implementation": check(i), "writes": w,
            "revision_bump": check(r) if r else None, "note": n} for e, b, i, w, r, n in INPLACE]
not_inplace = [{"entry": e, "cite": check(c), "why_not": n} for e, c, n in NOT_INPLACE]
cpp = [{"cite": check(c), "what": w, "class": k} for c, w, k in GRADMODE_CPP]
py = [{"cite": check(c), "what": w, "class": k} for c, w, k in GRADMODE_PY]
allcites = [r["binding"] for r in inplace] + [r["implementation"] for r in inplace] + \
    [r["revision_bump"] for r in inplace if r["revision_bump"]] + [r["cite"] for r in not_inplace] + \
    [r["cite"] for r in cpp] + [r["cite"] for r in py]
bad = [c for c in allcites if not c["ok"]]
grep = subprocess.run(["grep", "-rn", r"grad_enabled\|NoGradGuard\|GradGuard", f"{ROOT}/tensor_cuda/src",
                       f"{ROOT}/tensor_cuda/include"], capture_output=True, text=True)
out = {"base": "6f23891f7", "cites_checked": len(allcites), "cites_failed": bad,
       "item1_inplace_entries": inplace, "item1_not_inplace": not_inplace,
       "item1_caller_counts_by_root_and_role": {k: v for k, v in role_counts.items() if k.startswith("inplace.")},
       "item3_cpp_reads": cpp, "item3_py_product_reads": py,
       "item3_caller_counts_by_root_and_role": {k: v for k, v in role_counts.items()
                                                if k.startswith("gradmode.") or k == "threads"},
       "item3_raw_grep_cpp_hits": len(grep.stdout.splitlines()),
       "item2_caller_counts_by_root_and_role": {k: v for k, v in role_counts.items() if k.startswith("grad.")}}
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps({"cites_checked": len(allcites), "cites_failed": bad, "raw_cpp_grep": out["item3_raw_grep_cpp_hits"]},
                 indent=1))
