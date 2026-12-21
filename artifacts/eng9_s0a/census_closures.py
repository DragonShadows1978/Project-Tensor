"""ENG9 S0-A closure census: every Tensor::from_op / GradFn closure in tensor_cuda/src, its captures, the storage its
backward reads, and the operands it accumulates into (with or without a requires_grad / active check)."""
# Prior art: no prior art known to me (regular-expression source census).
import json
import re
import subprocess
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2]
FILES = ["tensor_cuda/src/ops.cpp", "tensor_cuda/src/autograd.cpp", "tensor_cuda/src/bindings.cpp"]

# Manual classification of non-Tensor captures, checked by reading each defining line (recorded in "def_line").
FRESH = {"mxk", "mnk", "pk", "lse", "thr", "argmax", "finite"}
NONSTORAGE = {"in_shape", "kshape", "ax", "d", "start", "sizes", "dims", "inv", "axis", "dim", "dt", "src", "xs", "kh",
              "kw", "sh", "sw", "ph", "pw", "lo", "hi", "s", "p", "alpha", "trans_b", "scale", "is_causal",
              "variant", "wshape", "wdt", "group_size", "bits", "in_features", "revisions", "fn", "state"}


def lineno(text, pos):
    return text.count("\n", 0, pos) + 1


def match_brace(text, i, open_c="{", close_c="}"):
    depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return j
        elif c == '"':
            j += 1
            while text[j] != '"':
                j += 2 if text[j] == "\\" else 1
        j += 1
    raise ValueError("unbalanced")


def enclosing_function(text, pos):
    starts = [m.start() for m in re.finditer(r"^(?:static )?(?:Tensor|GradFn|std::tuple<[^\n]*>|Tensor) [\w:]+\(",
                                             text[:pos], re.M)]
    return starts[-1] if starts else 0


rows = []
for rel in FILES:
    text = open(f"{ROOT}/{rel}").read()
    # closures: lambdas passed to from_op, and GradFn factories returning a lambda
    for m in re.finditer(r"(?<![\w:])(?:Tensor::)?from_op\(|return \[([^\]]*)\]\(\s*const NDArray& g\)", text):
        if text[m.start() - 7:m.start()] == "Tensor " or "Tensor Tensor::from_op" in text[m.start() - 15:m.end()]:
            continue
        if m.group(0).startswith("return ["):
            cap_start = text.index("[", m.start())
            op = re.search(r"static GradFn (\w+)\(", text[:m.start()][::-1][::-1][enclosing_function(text, m.start()):])
            op = op.group(1) if op else "?"
            kind = "GradFn factory"
        else:
            call_end = match_brace(text, m.end() - 1, "(", ")")
            call = text[m.start():call_end + 1]
            opm = re.search(r'"(\w+)"', call)
            op = opm.group(1) if opm else ("state->name" if "state->name" in call else "?")
            lam = re.search(r"\[([^\]]*)\]\s*\(const NDArray&", call)
            kind = "from_op lambda" if lam else "from_op with GradFn factory call"
            if not lam:
                rows.append({"file": rel, "line": lineno(text, m.start()), "op": op, "kind": kind,
                             "call": " ".join(call.split())[:200]})
                continue
            cap_start = m.start() + lam.start()
        cap_end = text.index("]", cap_start)
        caps = [c.strip() for c in text[cap_start + 1:cap_end].split(",") if c.strip()]
        body_open = text.index("{", cap_end)
        body_end = match_brace(text, body_open)
        body = text[body_open:body_end + 1]
        fn_text = text[enclosing_function(text, m.start()):m.start()]
        params = re.findall(r"const Tensor& (\w+)", fn_text.split("{")[0]) + \
            re.findall(r"std::vector<Tensor> (\w+)", fn_text.split("{")[0]) + \
            re.findall(r"const std::vector<Tensor>& (\w+)", fn_text.split("{")[0])
        cap_rows = []
        for c in caps:
            name = c.split("=")[0].strip()
            entry = {"capture": c}
            if "=" in c:
                entry["def_line"] = c
            dm = re.search(r"NDArray (?:[\w, ]*\b)?" + re.escape(name) + r"\s*(?:=|;|\()", fn_text)
            if dm:
                entry["def_line"] = fn_text[dm.start():fn_text.index("\n", dm.start())].strip()
            reads = len(re.findall(r"\b" + re.escape(name) + r"\b", body))
            if name in params:
                entry["class"] = "operand or aux Tensor (live handle)"
                entry["data_reads_in_backward"] = len(re.findall(r"\b" + re.escape(name) + r"(?:\[i\])?\.data\(\)", body))
            elif name in NONSTORAGE:
                entry["class"] = "metadata / scalar / host state"
            elif name in FRESH:
                entry["class"] = "fresh forward-derived storage (no user handle)"
                entry["reads_in_backward"] = reads
            elif name == "out" or name == "saved_value":
                entry["class"] = "output storage (user handle: the result Tensor)"
                entry["reads_in_backward"] = reads
            elif ("def_line" in entry and ".data()" in entry["def_line"]) or \
                    re.search(r"\b" + re.escape(name) + r" = \w+\.data\(\)", fn_text):
                entry["class"] = "alias of an input Tensor's storage (user handle)"
                entry["reads_in_backward"] = reads
            elif name == "idx" and "idx_nd" in fn_text:
                entry["class"] = "storage returned to the user as a Tensor (topk indices)"
                entry["reads_in_backward"] = reads
            else:
                entry["class"] = "UNCLASSIFIED"
            cap_rows.append(entry)
        acc = re.findall(r"(\w+(?:\[i\])?)\.v->accumulate_grad\(", body)
        guarded = bool(re.search(r"requires_grad\(\)|active\[", body))
        rows.append({"file": rel, "line": lineno(text, m.start()), "op": op, "kind": kind,
                     "body_lines": [lineno(text, body_open), lineno(text, body_end)],
                     "captures": cap_rows, "accumulates_into": acc,
                     "accumulate_guarded_by_requires_grad_or_active": guarded,
                     "throws_only": "throw std::runtime_error" in body and not acc})

summary = {"closures": len(rows),
           "throws_only (inference-only ops, no gradient)": sum(1 for r in rows if r.get("throws_only")),
           "accumulating closures": sum(1 for r in rows if r.get("accumulates_into")),
           "accumulating closures with a requires_grad/active check":
               sum(1 for r in rows if r.get("accumulates_into") and r["accumulate_guarded_by_requires_grad_or_active"]),
           "accumulate_grad call sites inside closures": sum(len(r.get("accumulates_into", [])) for r in rows),
           "closures reading user-reachable storage at backward": 0, "UNCLASSIFIED captures": 0}
for r in rows:
    user = False
    for c in r.get("captures", []):
        if c["class"] == "UNCLASSIFIED":
            summary["UNCLASSIFIED captures"] += 1
        if (c["class"].startswith("operand") and c.get("data_reads_in_backward")) or \
                (c["class"] not in ("metadata / scalar / host state", "fresh forward-derived storage (no user handle)")
                 and not c["class"].startswith("operand") and c.get("reads_in_backward")):
            user = True
    r["reads_user_reachable_storage_at_backward"] = user
    summary["closures reading user-reachable storage at backward"] += user
grep = subprocess.run(["grep", "-n", "accumulate_grad"] + [f"{ROOT}/{f}" for f in
                      ["tensor_cuda/src/ops.cpp", "tensor_cuda/src/autograd.cpp", "tensor_cuda/src/bindings.cpp"]],
                      capture_output=True, text=True)
json.dump({"base": "6f23891f7", "summary": summary, "closures": rows,
           "L82_grep_accumulate_grad_lines": len(grep.stdout.splitlines())}, open(OUT, "w"), indent=1)
print(json.dumps(summary, indent=1))
