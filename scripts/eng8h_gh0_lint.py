"""ENG8-H GH0 lint: every launch, cuBLAS (GEMM/Matmul), cub device-library and tensor-copy statement in the engine
sources of a tree is directly preceded by a require_cuda_storage guard whose operand list covers every tensor whose
storage the statement receives (X.data_ptr(), X->data_ptr(), data_ptr() of this, and the hand-mapped computed
pointers in MAP); no guard sits inside a launch argument list; and every added or changed product line against the
base commit is a guard statement, the helper, or a listed declaration change.

Usage (worktree root): python3 -B -P scripts/eng8h_gh0_lint.py <tree root holding tensor_cuda/> <base tree root> <out.json>

"Directly preceded": the statement before it (comments and blank lines skipped) is the guard call, or a guard call
whose `if (<cond>)` prefix repeats the guarded statement's own `if (<cond>)` prefix, or (an if / else-if chain whose
every branch is one launch) the guard directly precedes the chain. A launch in a macro body is checked inside the macro.
Statements in the files the order excludes (survey 1.4: packed .cuh under apa_spo/, paint, terrain, dda) are rows with
status excluded_by_order.

Prior art: grep-style call-site inventories (ENG3/ENG5/S0 censuses, this repo); lint-by-form checks such as
clang-tidy's AST matchers (unverified for this use -- lead to check); no prior art known to me for the guard-adjacency
rule itself.
"""
import json
import os
import re
import subprocess
import sys

EXCLUDED = ("tensor_cuda/src/apa_spo/", "tensor_cuda/src/paint_", "tensor_cuda/src/terrain", "tensor_cuda/src/dda.cu")
GUARD = "require_cuda_storage("
STMT_RES = [
    ("launch", re.compile(r"<<<")),
    ("cublas", re.compile(r"\bcublas(?:Sgemm\w*|Gemm\w*|LtMatmul)\s*\(")),
    ("cub", re.compile(r"\bcub::Device\w+::\w+\s*\(")),
    ("copy", re.compile(r"\bcuda(?:Memcpy|Memset)\w*\s*\(")),
]
# Computed pointers mapped by hand to the tensors whose storage they point into (file, pointer) -> tensors;
# an empty list means an engine-internal buffer that is not tensor storage.
MAP = {
    ("kernels.cu", "ip"): ["idx"],
    ("kernels.cu", "bad"): [],
    ("kernels.cu", "frac_ptr"): [],
    ("kernels.cu", "rec->dev"): [], ("kernels.cu", "rec.dev"): [], ("kernels.cu", "rec.host"): [],
    ("kernels.cu", "qtile::g_refine_dev"): [],
    ("kernels.cu", "blocks_ptr"): ["blocks"], ("kernels.cu", "scales_ptr"): ["scales"],
    ("kernels.cu", "src"): [],
    ("kernels.cu", "dst"): [],
    ("gemm_apa.cu", "row_ends"): ["ends"], ("gemm_apa.cu", "total"): ["ends"], ("gemm_apa.cu", "counts"): ["x.counts"],
    ("gemm_apa.cu", "host_counters"): [],
    ("matmul.cu", "ap"): ["a"], ("matmul.cu", "bp"): ["b"], ("matmul.cu", "cp"): ["out"],
    ("matmul.cu", "host.data"): [],
}
# Statements whose guard is not adjacent, mapped by hand: (file, statement head regex) -> (guard file, guard line
# regex, reason).
HAND = {
    ("ops.cpp", r"cublasGemmEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                    "BackwardGemm::run receives raw pointers; its one caller matmul_backward guards a, b "
                                    "and out directly before backward_gemm(device).run(...)"),
    ("ops.cpp", r"cublasGemmStridedBatchedEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                                 "as cublasGemmEx (same run(), batched branch)"),
}
INTERNAL_COPY = {  # copies of engine-internal device buffers or of host buffers into a tensor (no tensor storage)
    "kernels.cu": [r"cudaMemsetAsync\(rec->dev", r"cudaMemcpy\(rec\.host", r"cudaMemcpy\(rec\.host \+ 2",
                   r"cudaMemsetAsync\(rec\.dev", r"cudaMemcpy\(&refined", r"cudaMemset\(qtile::g_refine_dev"],
}
DECL_CHANGES = [  # the only non-guard product lines (L35 deviation, listed in the report)
    ("tensor_cuda/src/kernels.cu", "const char* where, const NDArray& blocks, const NDArray& scales) {"),
    ("tensor_cuda/src/kernels.cu", '"mxfp4_linear", blocks, scales);'),
    ("tensor_cuda/src/kernels.cu", '"mxfp4_linear_expert", blocks, scales);'),
]


def strip(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)
    text = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), text)
    return re.sub(r'"(?:[^"\\\n]|\\.)*"', lambda m: '"' + " " * (len(m.group(0)) - 2) + '"', text)


def stmt_end(t, i):
    depth = 0
    while i < len(t):
        c = t[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if c == "}" and depth < 0:
                return i
        elif c == ";" and depth <= 0:
            return i
        i += 1
    return i


def stmt_start(t, p):
    j, depth = p - 1, 0
    while j >= 0:
        c = t[j]
        if c in ")]":
            depth += 1
        elif c in "([":
            if depth > 0:
                depth -= 1
        elif c in ";{}" and depth == 0:
            break
        j -= 1
    s = j + 1
    while s < len(t) and t[s] in " \t\n\\":
        s += 1
    return s


def prev_stmt(t, s):
    j = s - 1
    while j >= 0 and t[j] in " \t\n\\":
        j -= 1
    if j < 0 or t[j] not in ";}":
        return None, j
    end = j
    k = stmt_start(t, j)
    return t[k:end + 1], k


def strip_if(head):
    head = re.sub(r"^\s*#define\s+\w+\([^)]*\)\s*\\?\s*", "", head)
    m = re.match(r"\s*(?:else\s+)?if\s*\(", head)
    if not m:
        return None, head
    d, i = 1, m.end()
    while i < len(head) and d:
        d += {"(": 1, ")": -1}.get(head[i], 0)
        i += 1
    return re.sub(r"\s+", "", head[m.start():i]).replace("elseif", "if"), head[i:]


def chain_start(t, s):
    """First statement of a block that opens an if / else-if / else branch: the position of the chain's first `if`."""
    j = s - 1
    while j >= 0 and t[j] in " \t\n":
        j -= 1
    if j < 0 or t[j] != "{":
        return None
    while True:
        k = j - 1
        while k >= 0 and t[k] in " \t\n":
            k -= 1
        if t[k - 3:k + 1] == "else":
            head = k - 3
        elif t[k] == ")":
            d, m = 0, k
            while m >= 0:
                d += {")": 1, "(": -1}.get(t[m], 0)
                if d == 0:
                    break
                m -= 1
            m -= 1
            while m >= 0 and t[m] in " \t\n":
                m -= 1
            if t[m - 1:m + 1] != "if":
                return None
            head = m - 1
            n = head - 1
            while n >= 0 and t[n] in " \t\n":
                n -= 1
            if t[n - 3:n + 1] == "else":
                head = n - 3
            else:
                return head
        else:
            return None
        n = head - 1
        while n >= 0 and t[n] in " \t\n":
            n -= 1
        if t[n] != "}":
            return None
        d, m = 0, n
        while m >= 0:
            d += {"}": 1, "{": -1}.get(t[m], 0)
            if d == 0:
                break
            m -= 1
        j = m


def guard_ops(g):
    body = g[g.index(GUARD) + len(GUARD):]
    return [(m.group(1), m.group(2).strip()) for m in re.finditer(r'\{\s*"([^"]+)"\s*,\s*([^{}]+?)\s*\}', body)]


def operands(stmt, fname):
    found = []
    for m in re.finditer(r"([A-Za-z_][\w]*(?:(?:\.|->)[A-Za-z_]\w*)*)?\s*(\.|->)?\s*data_ptr\(\)", stmt):
        found.append("this" if m.group(1) is None else m.group(1))
    for (f, ptr), tensors in MAP.items():
        if f == fname and re.search(r"(?<![\w.>])" + re.escape(ptr) + r"(?![\w(])", stmt):
            found += tensors
    return sorted(set(found))


def covers(gops, op):
    for name, expr in gops:
        e = expr.replace(" ", "")
        if op == "this" and ("this" in e):
            return True
        if e in ("&" + op, op) or e.endswith("?&" + op + ":nullptr") or e.endswith("?" + op + ":nullptr"):
            return True
        if op.startswith("workspace.") and e == "&workspace->" + op.split(".", 1)[1]:
            return True
    return False


def lint_file(root, rel):
    raw = open(os.path.join(root, rel)).read()
    t = strip(raw)
    fname = os.path.basename(rel)
    rows = []
    for kind, rx in STMT_RES:
        for m in rx.finditer(t):
            p = m.start()
            if kind == "copy" and re.match(r"cudaMemcpyKind|cudaMemcpyHostToDevice|cudaMemcpyDeviceTo|cudaMemcpyDefault",
                                           t[p:p + 30]):
                continue
            line = t.count("\n", 0, p) + 1
            s = stmt_start(t, p)
            e = stmt_end(t, p)
            stmt = t[s:e]
            row = {"site": f"{rel}:{line}", "kind": kind, "statement_line": t.count("\n", 0, s) + 1,
                   "statement": re.sub(r"\s+", " ", raw[s:e])[:240]}
            if rel.startswith(EXCLUDED):
                row["status"] = "excluded_by_order"
                rows.append(row)
                continue
            ops = operands(stmt, fname)
            row["operands"] = ops
            if kind == "launch" and GUARD in stmt[stmt.find(">>>"):]:
                row["status"] = "FAIL_guard_in_argument_list"
                rows.append(row)
                continue
            if kind == "copy" and any(re.search(x, raw[s:e]) for x in INTERNAL_COPY.get(fname, [])):
                row["status"] = "internal_buffer_no_tensor"
                rows.append(row)
                continue
            hand = next((v for (f, rxh), v in HAND.items() if f == fname and re.search(rxh, stmt)), None)
            if hand:
                gm = re.search(hand[1], raw)
                gline = raw.count("\n", 0, gm.start()) + 1 if gm else None
                row.update(status="hand_mapped" if gm else "FAIL_hand_map_missing", guard_line=gline, reason=hand[2])
                rows.append(row)
                continue
            cond, rest = strip_if(stmt)
            guard_text, gpos = prev_stmt(t, s)
            ok_place = False
            gtxt = gstart = None
            if guard_text is not None:
                gcond, grest = strip_if(guard_text)
                if GUARD in grest.split("(")[0] + "(" and grest.strip().startswith(GUARD) and (gcond is None or gcond == cond):
                    ok_place, gtxt, gstart = True, raw[gpos:gpos + len(guard_text)], gpos
            if not ok_place and cond is not None:
                k = s
                while True:
                    pt, pk = prev_stmt(t, k)
                    if pt is None:
                        break
                    pc, pr = strip_if(pt)
                    if pr.strip().startswith(GUARD) and pc is None:
                        ok_place, gtxt, gstart = True, raw[pk:pk + len(pt)], pk
                        break
                    if pc is not None and "<<<" in pr and GUARD not in pr:
                        k = pk
                        continue
                    break
                if not ok_place and stmt.strip().startswith("else"):
                    pass
            if not ok_place:
                k = s
                while True:
                    pt, pk = prev_stmt(t, k)
                    if pt is None:
                        break
                    pc, pr = strip_if(pt)
                    if pr.strip().startswith(GUARD) and pc is None:
                        ok_place, gtxt, gstart = True, raw[pk:pk + len(pt)], pk
                        break
                    if (pc is not None or pt.strip().startswith("else")) and "<<<" in pt and GUARD not in pt:
                        k = pk
                        continue
                    break
            if not ok_place:
                k = chain_start(t, s)
                if k is not None:
                    pt, pk = prev_stmt(t, k)
                    if pt is not None:
                        pc, pr = strip_if(pt)
                        if pr.strip().startswith(GUARD) and pc is None:
                            ok_place, gtxt, gstart = True, raw[pk:pk + len(pt)], pk
            if not ok_place:
                row["status"] = "FAIL_no_adjacent_guard"
                rows.append(row)
                continue
            gops = guard_ops(gtxt)
            row["guard_line"] = raw.count("\n", 0, gstart + t[gstart:gstart + len(gtxt)].index(GUARD)) + 1  # ENG8H-F1 R-HF6
            row["guard_operands"] = [n for n, _ in gops]
            missing = [o for o in ops if not covers(gops, o)]
            row["status"] = "guarded" if not missing else "FAIL_operand_not_covered"
            if missing:
                row["missing"] = missing
            rows.append(row)
    return rows


def diff_lint(root, base):
    out = []
    for d in ("tensor_cuda/src", "tensor_cuda/include"):
        for dp, _, names in os.walk(os.path.join(root, d)):
            for n in sorted(names):
                rel = os.path.relpath(os.path.join(dp, n), root)
                b = os.path.join(base, rel)
                p = subprocess.run(["diff", "-U0", b if os.path.exists(b) else "/dev/null", os.path.join(root, rel)],
                                   capture_output=True, text=True)
                if p.returncode == 0:
                    continue
                removed = [l[1:] for l in p.stdout.splitlines() if l.startswith("-") and not l.startswith("---")]
                added = [l[1:] for l in p.stdout.splitlines() if l.startswith("+") and not l.startswith("+++")]
                rem_pool = list(removed)
                for a in added:
                    cls = None
                    a_code = re.sub(r"\s*// ENG8H-F1( R-HF\d+)+\s*$", "", a)
                    if a not in HELPER_LINES and re.sub(r"\s+", " ", a_code).strip() in F1_LINES:
                        out.append({"file": rel, "line": a[:200],
                                    "class": "f1_" + F1_LINES[re.sub(r"\s+", " ", a_code).strip()]})
                        continue
                    if a_code != a and GUARD in a_code and re.fullmatch(
                            r"\s*(?:tc::)?require_cuda_storage\((?:[^;]|;(?!\s*$))*\);\s*", a_code):
                        out.append({"file": rel, "line": a[:200], "class": "f1_hoisted_guard_statement"})
                        continue
                    if rel == "tensor_cuda/include/tc/core.h" and ("ENG8-H R-H1" in a or "void require_cuda_storage(" in a):
                        cls = "helper_declaration"
                    elif rel == "tensor_cuda/src/kernels.cu" and a in HELPER_LINES:
                        cls = "helper_definition"
                    elif GUARD in a:
                        base_line = re.sub(r'\s*(?:if\s*\([^;]*?\)\s*)?require_cuda_storage\((?:[^;]|;(?!\s*(?:$|\\)))*?\);\s*',
                                           " ", a, count=1)
                        stripped = re.sub(r"\s+", " ", base_line).strip(" \\")
                        match = next((r for r in rem_pool if re.sub(r"\s+", " ", r).strip(" \\") == stripped), None)
                        if match is not None:
                            rem_pool.remove(match)
                            cls = "guard_inserted_in_existing_line"
                        elif stripped == "":
                            cls = "guard_statement"
                    elif any(rel == f and frag in a for f, frag in DECL_CHANGES):
                        idx = next((i for i, r in enumerate(rem_pool)
                                    if r.replace(", const NDArray& blocks, const NDArray& scales", "")
                                    .replace(", blocks, scales", "") ==
                                    a.replace(", const NDArray& blocks, const NDArray& scales", "")
                                    .replace(", blocks, scales", "")), None)
                        if idx is not None:
                            rem_pool.pop(idx)
                        cls = "declaration_change_listed"
                    elif rel == "tensor_cuda/include/tc/core.h" and ("ENG8-H R-H1" in a or "void require_cuda_storage(" in a):
                        cls = "helper_declaration"
                    elif rel == "tensor_cuda/src/kernels.cu" and a in HELPER_LINES:
                        cls = "helper_definition"
                    out.append({"file": rel, "line": a[:200], "class": cls or "FAIL_unclassified"})
                for r in rem_pool:
                    out.append({"file": rel, "removed": r[:200], "class": "FAIL_removed_without_counterpart"})
    return out


F1_LINES = {  # ENG8H-F1 product lines other than guard statements, by ruling (orders/ENG8H_F1_REV1_FIXES.md)
    "#include <stdexcept>": "R-HF4_helper_declaration",
    "struct HostStorageRefusal : std::runtime_error {": "R-HF4_helper_declaration",
    "using std::runtime_error::runtime_error;": "R-HF4_helper_declaration",
    "};": "R-HF4_helper_declaration",
    'throw HostStorageRefusal(std::string(primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");':
        "R-HF4_helper_definition",
    "if (grad.defined() && grad.numel() > 0 && g.numel() > 0 && g.device.is_cuda() &&": "R-HF2_R-HF3_hoist_condition",
    "(g.shape == data.shape || (g.ndim() <= TC_MAX_DIMS && (g.dtype == DType::Float32 || g.dtype == DType::Float16 ||":
        "R-HF2_R-HF3_hoist_condition",
    "g.dtype == DType::BFloat16))))": "R-HF2_R-HF3_hoist_condition",
    'require_cuda_storage("accumulate_grad", {{"grad", &grad}, {"g", &g}});': "R-HF2_R-HF3_hoisted_guard",
    "std::vector<std::pair<Variable*, NDArray>> leaf_grads;": "R-HF4_leaf_snapshot",
    "for (auto* node : order)": "R-HF4_leaf_snapshot_or_rollback",
    "if (!node->grad_fn) leaf_grads.emplace_back(node, node->grad);": "R-HF4_leaf_snapshot",
    "} catch (const HostStorageRefusal&) {": "R-HF4_rollback",
    "for (auto& leaf : leaf_grads) leaf.first->grad = leaf.second;": "R-HF4_rollback",
    "if (node->grad_fn) node->grad = NDArray();": "R-HF4_rollback",
    "throw;": "R-HF4_rollback",
    "if (q.device.is_cuda() && (numel_of({(int64_t)B,(int64_t)KVH,(int64_t)S,(int64_t)D}) > 0 ||":
        "R-HF3_hoist_condition",
    "numel_of({(int64_t)B,(int64_t)KVH,(int64_t)S,(int64_t)VD}) > 0))": "R-HF3_hoist_condition",
    'require_cuda_storage("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}});':
        "R-HF3_hoisted_guard",
    'if (dev_idx && row == 0) require_cuda_storage("embedding_fwd", {{"idx", &idx}});': "R-HF2_R-HF3_hoisted_guard",
    "if (dev_idx && row != 0)": "R-HF2_R-HF3_hoist_condition",
    'DISPATCH_FLOAT(weight.dtype, T, { require_cuda_storage("embedding_fwd", {{"weight", &weight}, {"idx", &idx}, {"out", &out}}); });':
        "R-HF2_R-HF3_dispatch_wrapped_guard",
    "if (other.numel() > 0)": "R-HF2_hoist_condition",
    'DISPATCH_FLOAT(other.dtype, T, { require_cuda_storage("axpy_", {{"param", &param}, {"other", &other}}); });':
        "R-HF2_dispatch_wrapped_guard",
    "if (workspace && profile_append_rows > 0)": "R-HF1_hoist_condition",
    'require_cuda_storage("apa_int4_profile", {{"q", &q}, {"k", &k}, {"v", &v}, {"workspace.codes", &workspace->codes}, {"workspace.scales", &workspace->scales}});':
        "R-HF1_hoisted_guard",
    "if (a.device().is_cuda() && a.data().numel() > 0 &&": "R-HF3_hoist_condition",
    "(a.dtype() == DType::Float32 || a.dtype() == DType::Float16 || a.dtype() == DType::BFloat16))":
        "R-HF3_hoist_condition",
    'tc::require_cuda_storage("where", {{"c", &mask.data()}});': "R-HF3_hoisted_guard",
    "const NDArray& lg = logits.data();": "R-HF3_hoist_condition",
    "if (lg.device.is_cuda() && lg.ndim() >= 1 && lg.ndim() <= TC_MAX_DIMS &&": "R-HF3_hoist_condition",
    "(lg.dtype == DType::Float32 || lg.dtype == DType::Float16 || lg.dtype == DType::BFloat16)) {":
        "R-HF3_hoist_condition",
    "const int64_t rows = numel_of(Shape(lg.shape.begin(), lg.shape.end() - 1));": "R-HF3_hoist_condition",
    'if (rows > 0 && (lg.shape.back() <= 1 || rows <= INT_MAX)) tc::require_cuda_storage("ew_binary", {{"a", &onehot.data()}});':
        "R-HF3_hoisted_guard",
    "}": "R-HF3_hoist_condition",
}
HELPER_LINES = {
    "// ENG8-H R-H1. Prior art: PyTorch ATen device checks (TensorIterator, check_same_device; unverified -- lead to check),",
    "// refuse before the device step and name the operand. Ours: the placement directly before each CUDA call that receives",
    "// tensor storage, with empty operands unchecked.",
    '      throw HostStorageRefusal(std::string(primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");',
    "void require_cuda_storage(const char* primitive, std::initializer_list<std::pair<const char*, const NDArray*>> operands) {",
    "  for (const auto& op : operands)",
    "    if (op.second && op.second->numel() > 0 && !op.second->device.is_cuda())",
    '      throw std::runtime_error(std::string(primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");',
    "}",
}


def main():
    root, base, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    rows = []
    for dp, _, names in os.walk(os.path.join(root, "tensor_cuda", "src")):
        for n in sorted(names):
            if n.endswith((".cu", ".cpp", ".cuh")):
                rows += lint_file(root, os.path.relpath(os.path.join(dp, n), root))
    diff = diff_lint(root, base)
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    dcounts = {}
    for d in diff:
        dcounts[d["class"]] = dcounts.get(d["class"], 0) + 1
    fails = [r for r in rows if r["status"].startswith("FAIL")] + [d for d in diff if d["class"].startswith("FAIL")]
    res = {"tree": root, "base_tree": base, "rule": __doc__, "statement_rows": len(rows), "status_counts": counts,
           "launch_statements": sum(1 for r in rows if r["kind"] == "launch"),
           "diff_line_classes": dcounts, "verdict": "PASS" if not fails else "FAIL", "failures": fails,
           "computed_pointer_map": {f"{f}:{p}": v for (f, p), v in MAP.items()},
           "hand_mapped": {f"{f}:{r}": v for (f, r), v in HAND.items()}, "rows": rows, "diff_lines": diff}
    json.dump(res, open(out, "w"), indent=1)
    print(res["verdict"], json.dumps(counts), json.dumps(dcounts), "launch rows", res["launch_statements"])
    for f in fails[:60]:
        print(" ", json.dumps(f)[:300])


if __name__ == "__main__":
    main()
