"""ENG9-C GC3 census: every from_op closure, the storages its body reads, its declared saved slots, and the misses."""
# Prior art: a token-level reaching-definitions pass (Aho, Sethi and Ullman, 1986, dataflow analysis) over C++ text
# with regular expressions; S0-A's census_closures.py (this repo). No other prior art known to me.
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = re.compile(r"\s*(?:\.|->)\s*(?:shape|dtype|device|ndim\(\)|numel\(\)|defined\(\))\b")
FRESH_RULES = {"lse", "thr", "mxk", "mnk", "pk", "argmax", "finite"}
GUARDED = {"attach_vjp": "own revision check (autograd.cpp check_revisions; R-S6)",
           "checkpoint": "own revision check (bindings.cpp checkpoint; R-S6)"}


def strip_comments(s):
    out, i, n = [], 0, len(s)
    while i < n:
        if s.startswith("//", i):
            j = s.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif s.startswith("/*", i):
            j = s.find("*/", i) + 2
            out.append(re.sub(r"[^\n]", " ", s[i:j]))
            i = j
        elif s[i] == '"':
            j = i + 1
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
            out.append(s[i:j + 1])
            i = j + 1
        else:
            out.append(s[i])
            i += 1
    return "".join(out)


def match(s, i, open_c, close_c):
    depth = 0
    j = i
    while j < len(s):
        c = s[j]
        if c == '"':
            j += 1
            while s[j] != '"':
                j += 2 if s[j] == "\\" else 1
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    raise ValueError("unbalanced")


def split_args(s):
    out, depth, cur, j = [], 0, [], 0
    while j < len(s):
        c = s[j]
        if c == '"':
            k = j + 1
            while s[k] != '"':
                k += 2 if s[k] == "\\" else 1
            cur.append(s[j:k + 1])
            j = k + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        j += 1
    if "".join(cur).strip():
        out.append("".join(cur).strip())
    return out


def line_of(text, pos):
    return text.count("\n", 0, pos) + 1


def enclosing_function_start(s, pos):
    starts = [m.start() for m in re.finditer(r"\n(?:static )?(?:Tensor|GradFn|std::tuple<[^\n]*>|py::object|Tensor\s+\w+::\w+)[^\n;]*\([^;{]*\)\s*\{", s[:pos])]
    return starts[-1] if starts else 0


def statements(body):
    parts, depth, cur = [], 0, []
    for c in body:
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        if (c == ";" or c in "{}") and depth <= 0:
            if "".join(cur).strip():
                parts.append("".join(cur).strip())
            cur = []
            depth = max(depth, 0)
        else:
            cur.append(c)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def storage_refs(expr, tensors, arrays):
    refs = set()
    for m in re.finditer(r"\b(\w+)(?:\[\w+\])?\s*\.\s*data\(\)", expr):
        name = m.group(1)
        if name in tensors and not META.match(expr, m.end()):
            refs.add(("tensor", name))
    for m in re.finditer(r"(?<![\w.>])(\w+)\b(?!\s*\()", expr):
        name = m.group(1)
        if name in arrays and not META.match(expr, m.end()):
            refs.add(("array", name))
    for m in re.finditer(r"(?<![\w.>])(\w+)\s*->", expr):
        if m.group(1) in arrays:
            refs.add(("array", m.group(1)))
    return refs


def closure_reads(body, tensors, arrays):
    local = {}
    per_target = {}
    for st in statements(body):
        while True:
            km = re.match(r"(?:else\b\s*)?(?:if|for|while)\b\s*\(", st)
            if km:
                st = st[match(st, km.end() - 1, "(", ")") + 1:].strip()
            elif st.startswith("else"):
                st = st[4:].strip()
            else:
                break
        acc = re.match(r"([\w\[\]]+)\.v->accumulate_grad\((.*)\)\s*$", st, re.S)
        refs = storage_refs(st, tensors, set(arrays) | set(local))
        flat = set()
        for kind, name in refs:
            if kind == "array" and name in local:
                flat |= local[name]
            else:
                flat.add((kind, name))
        if acc:
            target = re.sub(r"\[\w+\]", "", acc.group(1))
            per_target.setdefault(target, set()).update(flat)
            continue
        asg = re.match(r"(?:(?:const\s+)?(?:auto|NDArray|std::\w+<[^=]*>)\s*&?\s+)?(\w+)\s*=(?!=)(.*)$", st, re.S)
        if asg and not st.startswith("return"):
            name = asg.group(1)
            local[name] = (local.get(name, set()) if name in local else set()) | flat - {("array", name)}
            if ("array", name) in flat and name in local:
                local[name] |= local[name]
    return per_target


def classify_array(fn_text, name, out_name, tensors_in_fn):
    m = re.search(r"\b(?:NDArray|auto)\s+(?:[\w\s,]*?\b)?" + re.escape(name) + r"\s*=\s*([^;]+);", fn_text)
    if name == out_name:
        return ("output", None)
    if name in FRESH_RULES:
        return ("fresh", None)
    if not m:
        m = re.search(r",\s*" + re.escape(name) + r"\s*=\s*([^,;]+)[,;]", fn_text)
    if m:
        rhs = split_args(m.group(1))[0].strip()
        d = re.fullmatch(r"(\w+)\.data\(\)", rhs)
        if d:
            return ("alias", d.group(1))
        if re.fullmatch(r"\w+", rhs):
            if re.search(r"Tensor::make\(\s*" + re.escape(rhs) + r"\b", fn_text):
                return ("returned_to_caller", rhs)
            return classify_array(fn_text, rhs, out_name, tensors_in_fn)
        if rhs.startswith("std::get<0>(r)"):
            return ("output", None)
    return ("fresh", None)


def parse_slots(arg, parents):
    slots = []
    for m in re.finditer(r"saved_(input|output|aux)\(", arg):
        close = match(arg, m.end() - 1, "(", ")")
        parts = split_args(arg[m.end():close])
        kind = m.group(1)
        readers = sorted(int(x) for x in re.findall(r"\d+", parts[-1]))
        if kind == "input":
            slots.append({"label": f"input {parts[0]}", "expr": parts[1], "readers": readers})
        elif kind == "output":
            slots.append({"label": "output", "expr": parts[0], "readers": readers})
        else:
            slots.append({"label": "aux " + parts[0].strip('"'), "expr": parts[1], "readers": readers})
    return slots


def census_file(path, rel):
    raw = open(path).read()
    s = strip_comments(raw)
    rows = []
    for m in re.finditer(r"(?<![\w:])(?:Tensor::)?from_op\(", s):
        if s[max(0, m.start() - 8):m.start()].endswith("Tensor "):
            continue
        start = m.end() - 1
        close = match(s, start, "(", ")")
        args = split_args(s[start + 1:close])
        if len(args) < 4:
            continue
        fn_start = enclosing_function_start(s, m.start())
        brace = s.find("{", fn_start)
        fn_text = s[fn_start:match(s, brace, "{", "}") + 1] if fn_start else s[:close]
        op = args[2].strip('"') if args[2].startswith('"') else args[2]
        parents_expr = args[1]
        parents = [p.strip() for p in parents_expr.strip("{}").split(",")] if parents_expr.startswith("{") else [parents_expr]
        grad = args[3]
        factory = None
        fm = re.match(r"(\w+)\(", grad)
        if fm and not grad.startswith("["):
            factory = fm.group(1)
            fdef = re.search(r"static GradFn " + factory + r"\(([^)]*)\)\s*\{", s)
            fbody_start = fdef.end() - 1
            fbody = s[fbody_start:match(s, fbody_start, "{", "}")]
            lam = re.search(r"return\s*\[([^\]]*)\]\s*\(", fbody)
            captures = [c.strip() for c in lam.group(1).split(",")]
            bstart = fbody.index("{", lam.end())
            body = fbody[bstart + 1:match(fbody, bstart, "{", "}")]
            fparams = fdef.group(1)
            tensor_names = set(re.findall(r"const Tensor&\s+(\w+)", fparams))
            array_names = set()
            alias_of = {}
        else:
            lam = re.match(r"\[([^\]]*)\]\s*\(", grad)
            captures = [c.strip() for c in lam.group(1).split(",")] if lam and lam.group(1).strip() else []
            bstart = grad.index("{", lam.end()) if lam else 0
            body = grad[bstart + 1:match(grad, bstart, "{", "}")] if lam else ""
            tensor_names, array_names, alias_of = set(), set(), {}
            for c in captures:
                name = c.split("=")[0].strip()
                if re.search(r"(?:const\s+)?(?:Tensor&|std::vector<Tensor>&)\s+" + re.escape(name) + r"\b", fn_text) \
                        or re.search(r"Tensor\s+" + re.escape(name) + r"\b", fn_text) and not re.search(
                            r"NDArray\s+[\w\s,]*\b" + re.escape(name) + r"\b", fn_text):
                    tensor_names.add(name)
                elif name in ("state", "inputs", "saved_value", "s", "p", "alpha", "trans_b", "lo", "hi", "axis",
                              "dims", "d", "sizes", "inv", "src", "xs", "kh", "kw", "sh", "sw", "ph", "pw", "dim",
                              "dt", "in_shape", "kshape", "ax", "wshape", "wdt", "start", "scale", "is_causal",
                              "variant", "group_size", "bits", "in_features", "nan", "pinf", "ninf", "ts"):
                    if name == "ts":
                        tensor_names.add(name)
                    continue
                else:
                    array_names.add(name)
        out_name = args[0]
        throws_only = bool(re.fullmatch(r"\s*throw [^;]*;\s*", re.sub(r'"(?:[^"\\]|\\.)*"', '""', body))) if body else False
        reads = closure_reads(body, tensor_names, array_names) if body and not throws_only else {}
        accumulates = sorted(reads)
        storages = {}
        for target, refs in reads.items():
            for kind, name in refs:
                if kind == "tensor":
                    if name in parents or name == "ts":
                        idx = parents.index(name) if name in parents else None
                        label = f"input {idx}" if idx is not None else "input *"
                    else:
                        label = ("aux", name)
                    src = name + ".data()" if label[0] == "aux" else name
                else:
                    cls, base = classify_array(fn_text, name, out_name, tensor_names)
                    if cls == "fresh":
                        continue
                    if cls == "output":
                        label, src = "output", out_name
                    elif base in parents:
                        label, src = f"input {parents.index(base)}", name
                    else:
                        label, src = None, name
                        alias_src = base
                        lm = None
                        label = ("aux", alias_src)
                storages.setdefault(str(label), {"label": label, "via": set(), "readers": set()})
                storages[str(label)]["via"].add(src)
                tpos = parents.index(target) if target in parents else ("*" if target == "ts" else target)
                storages[str(label)]["readers"].add(tpos)
        declared = parse_slots(args[4], parents) if len(args) > 4 else []
        misses, extras, reader_misses, reader_extras = [], [], [], []
        dmap = {}
        for d in declared:
            dmap[d["label"]] = d
        found = {}
        for key, st in storages.items():
            lab = st["label"]
            if isinstance(lab, tuple):
                cands = [d for d in declared if d["label"].startswith("aux ") and d["expr"].replace(" ", "") in st["via"]]
                lab_txt = cands[0]["label"] if cands else f"aux <{lab[1]}>"
            else:
                lab_txt = lab
            found[lab_txt] = {"via": sorted(st["via"]), "readers": sorted(st["readers"], key=str)}
        for lab, st in found.items():
            if op in GUARDED:
                continue
            if lab not in dmap:
                misses.append(lab)
                continue
            want = set(st["readers"])
            got = set(dmap[lab]["readers"])
            if want - got:
                reader_misses.append({"slot": lab, "missing_readers": sorted(want - got, key=str)})
            if got - want:
                reader_extras.append({"slot": lab, "extra_readers": sorted(got - want, key=str)})
        for lab in dmap:
            if lab not in found:
                extras.append(lab)
        rows.append({"file": rel, "line": line_of(raw, m.start()), "op": op, "parents": parents,
                     "factory": factory, "captures": captures, "captured_tensors": sorted(tensor_names),
                     "captured_arrays": sorted(array_names), "throws_only": throws_only,
                     "accumulates_into": accumulates, "storages_read": found, "declared_slots": declared,
                     "guarded_by": GUARDED.get(op if op in GUARDED else ("attach_vjp" if "state->name" in op else ""),
                                               None),
                     "misses": misses, "reader_misses": reader_misses, "extras": extras,
                     "reader_extras": reader_extras})
    for r in rows:
        if "state->name" in r["op"]:
            r["op"] = "attach_vjp"
            r["guarded_by"] = GUARDED["attach_vjp"]
            r["misses"], r["reader_misses"] = [], []
    return rows


def data_assignments(tree):
    out = []
    pat = re.compile(r"(->|\.)\s*data\s*=(?!=)|\bdata\(\)\s*=(?!=)|data\(\)\.(?:storage|shape|offset|dtype|device)\s*=(?!=)|"
                     r"std::swap\([^;]*data")
    for sub in ("src", "include"):
        for d, _, names in os.walk(os.path.join(tree, sub)):
            for n in sorted(names):
                p = os.path.join(d, n)
                if not n.endswith((".cpp", ".cu", ".h", ".cuh")):
                    continue
                text = strip_comments(open(p, errors="replace").read())
                for i, line in enumerate(text.splitlines(), 1):
                    if pat.search(line) and "dl.data" not in line and "dl->data" not in line:
                        out.append({"file": os.path.relpath(p, tree), "line": i, "text": line.strip(),
                                    "variable_data": bool(re.search(r"\bv->data\s*=|\bdata\(\)\s*=|\.v->data\s*=",
                                                                    line))})
    return out


def revision_writes(tree):
    out = []
    pat = re.compile(r"revision\s*(=(?!=)|\+\+|\+=|-=|--)|(\+\+|--)\s*[\w>.\-]*revision\b")
    for sub in ("src", "include"):
        for d, _, names in os.walk(os.path.join(tree, sub)):
            for n in sorted(names):
                p = os.path.join(d, n)
                if not n.endswith((".cpp", ".cu", ".h", ".cuh")):
                    continue
                text = strip_comments(open(p, errors="replace").read())
                for i, line in enumerate(text.splitlines(), 1):
                    if pat.search(line):
                        out.append({"file": os.path.relpath(p, tree), "line": i, "text": line.strip()})
    return out


def run(tree, label):
    files = ["src/ops.cpp", "src/autograd.cpp", "src/bindings.cpp"]
    rows = []
    for f in files:
        rows += census_file(os.path.join(tree, f), "tensor_cuda/" + f)
    reading = [r for r in rows if r["storages_read"] and not r["guarded_by"]]
    non_reading = [r for r in rows if r["accumulates_into"] and not r["storages_read"] and not r["guarded_by"]]
    throwing = [r for r in rows if r["throws_only"]]
    rec = {"label": label, "tree": tree,
           "files_sha256": {f: hashlib.sha256(open(os.path.join(tree, f), "rb").read()).hexdigest() for f in files},
           "n_from_op_calls": len(rows), "n_reading_unguarded_calls": len(reading),
           "n_reading_unguarded_closures": len({(r["factory"] or (r["file"], r["line"])) for r in reading}),
           "n_non_reading_accumulating": len(non_reading), "n_throw_only": len(throwing),
           "guarded": [{"op": r["op"], "line": r["line"], "by": r["guarded_by"]} for r in rows if r["guarded_by"]],
           "closures_with_misses": [f"{r['op']}@{r['file']}:{r['line']}" for r in rows
                                    if r["misses"] or r["reader_misses"]],
           "misses_total": sum(len(r["misses"]) + len(r["reader_misses"]) for r in rows),
           "slot_misses_total": sum(len(r["misses"]) for r in rows),
           "reader_misses_total": sum(len(r["reader_misses"]) for r in rows),
           "extras_total": sum(len(r["extras"]) for r in rows),
           "reader_extras": [{"op": r["op"], "line": r["line"], "extra": r["reader_extras"]} for r in rows
                             if r["reader_extras"]],
           "summary": [{"op": r["op"], "line": r["line"], "factory": r["factory"],
                        "reads": {k: v["readers"] for k, v in r["storages_read"].items()},
                        "declared": {d["label"]: d["readers"] for d in r["declared_slots"]},
                        "misses": r["misses"], "reader_misses": r["reader_misses"], "extras": r["extras"]}
                       for r in rows if r["storages_read"] or r["declared_slots"]],
           "non_reading_ops": [f"{r['op']}:{r['line']}" for r in non_reading],
           "variable_data_assignments": data_assignments(tree), "storage_revision_writes": revision_writes(tree),
           "rows": rows}
    return rec


def arithmetic_unchanged(base_ops, c_ops):
    def strip_slots(text):
        t = strip_comments(text)
        out, i = [], 0
        for m in re.finditer(r",\s*\{\s*saved_(?:input|output|aux)\(", t):
            if m.start() < i:
                continue
            close = match(t, m.end() - len(m.group(0)) + m.group(0).index("{"), "{", "}")
            out.append(t[i:m.start()])
            i = close + 1
        out.append(t[i:])
        return re.sub(r"\s+", "", "".join(out))
    a, b = strip_slots(open(base_ops).read()), strip_slots(open(c_ops).read())
    return {"base_sha256_without_slots": hashlib.sha256(a.encode()).hexdigest(),
            "c_sha256_without_slots": hashlib.sha256(b.encode()).hexdigest(), "equal": a == b}


def main():
    c_tree, b_tree, out = sys.argv[1], sys.argv[2], sys.argv[3]
    c = run(c_tree, "C")
    b = run(b_tree, "B")
    ident = arithmetic_unchanged(os.path.join(b_tree, "src/ops.cpp"), os.path.join(c_tree, "src/ops.cpp"))
    data_ok = [a for a in c["variable_data_assignments"]]
    rev_ok = all(re.search(r"\+\+\s*storage->revision", w["text"]) or "s.revision = s.data.revision()" in w["text"]
                 or "uint64_t revision = 0" in w["text"] or "value_revision" in w["text"]
                 or "source_revision" in w["text"] or "revisions" in w["text"]
                 for w in c["storage_revision_writes"])
    verdict = {
        "C_misses": c["misses_total"], "B_misses": b["misses_total"],
        "C_reading_unguarded_closures": c["n_reading_unguarded_closures"],
        "B_calls_with_misses": len(b["closures_with_misses"]),
        "B_closures_with_misses": len({r["factory"] or (r["file"], r["line"]) for r in b["rows"]
                                       if r["misses"] or r["reader_misses"]}),
        "B_slot_misses": b["misses_total"],
        "C_counts": {k: c[k] for k in ("n_from_op_calls", "n_reading_unguarded_calls", "n_reading_unguarded_closures",
                                       "n_non_reading_accumulating", "n_throw_only", "extras_total")},
        "closure_text_unchanged_apart_from_slot_lists": ident["equal"],
        "variable_data_assignments_C": [f"{a['file']}:{a['line']}" for a in data_ok if a["variable_data"]],
        "other_data_member_assignments_C": [f"{a['file']}:{a['line']} {a['text']}" for a in data_ok
                                            if not a["variable_data"]],
        "storage_revision_writes_only_increment": rev_ok,
    }
    verdict["verdict"] = "PASS" if c["misses_total"] == 0 and ident["equal"] else "FAIL"
    res = {"verdict": verdict, "arithmetic_identity": ident, "C": c, "B": b}
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=sorted)
    print(json.dumps(verdict, indent=1))
    for r in c["summary"]:
        print(r["op"], r["line"], "reads", r["reads"], "declared", r["declared"], "M", r["misses"], r["reader_misses"],
              "X", r["extras"])


if __name__ == "__main__":
    main()
