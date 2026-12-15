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
from bisect import bisect_left, bisect_right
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
HAND = {
    ("ops.cpp", r"cublasGemmEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                    "BackwardGemm::run receives raw pointers; its one caller matmul_backward guards a, b "
                                    "and out directly before backward_gemm(device).run(...)"),
    ("ops.cpp", r"cublasGemmStridedBatchedEx\("): ("ops.cpp", r'require_cuda_storage\("matmul backward"',
                                                 "as cublasGemmEx (same run(), batched branch)"),
}
INTERNAL_COPY = {
    "kernels.cu": [r"cudaMemsetAsync\(rec->dev", r"cudaMemcpy\(rec\.host", r"cudaMemcpy\(rec\.host \+ 2",
                   r"cudaMemsetAsync\(rec\.dev", r"cudaMemcpy\(&refined", r"cudaMemset\(qtile::g_refine_dev"],
}

class LexicalRefusal(ValueError):
    def __init__(self, construct, line):
        super().__init__(construct)
        self.line = line


# ENG8H-F6 R-HK1. C++11 [lex.phases], [lex.comment], [lex.string]: token order and raw delimiters.
# GNU CPP 14.2 (2024), Initial processing: CR, LF and CRLF. This lint refuses CR and counts LF.
LEX_TOKEN = re.compile(
    r"""(?P<raw>(?:u8|[uUL])?R")|(?P<line>//)|(?P<block>/\*)|(?P<quote>["'])"""
    r"|(?:[0-9]|\.[0-9])(?:[eEpP][+-]|[\w.]|'\w)*|[^\W\d]\w*|[ \t\v\f]+|%:|[\s\S]"
)
RAW_DELIMITER = re.compile(r"[\x21-\x27\x2a-\x5b\x5d-\x7e]{0,16}\(")
LEXICAL_FAILURE = "FAIL_lexical_refusal"

# ENG8H-F7 R-HL1. ISO C++11 [lex.phases], [lex.charset], [lex.digraph]; trigraphs removed in C++17.
# GNU CPP 14.2 (2024), Initial processing: whitespace before spliced LF. MISRA C (1998): restricted subset.
BAD_LINE_END = re.compile(r"\r|\\[ \t]+\n")
SPLICE = re.compile(r"\\\n")
TRIGRAPH = re.compile(r"\?(?=\?[=/'()!<>-])")
BAD_CODE = re.compile(
    r"(?P<non_ascii>[^\x20-\x7e\t\n])|(?P<dollar>\$)|"
    r"(?P<digraph>(?=<%|%>|<:(?!:)|:>|%:).)|(?P<backslash>\\)"
)
CODE_REASON = {
    "non_ascii": "non-ASCII or non-printable byte outside a comment or literal",
    "dollar": "dollar sign outside a comment or literal",
    "digraph": "digraph outside a comment or literal",
    "backslash": "backslash not before LF outside a comment or literal",
}
CONSTRUCT = {
    "line": "line comment", "block": "block comment", "raw": "raw string literal",
    '"': "string literal", "'": "character literal",
}

# ENG8H-F8B R-HM1. ISO C++17 [lex.phases], [cpp.pre], [cpp.include], GNU CPP 14 (2024).
CONTROL_BYTE = re.compile(r"[\x00\v\f]")
CONTROL_REASON = {"\0": "NUL byte", "\v": "vertical tab byte", "\f": "form feed byte"}
JOINED_SPLICE = re.compile(r"(?<![ \t])\\\n")
PP_SPACE = re.compile(r"(?:[ \t]|/\*.*?\*/)*", re.S)
PP_NAME = re.compile(r"[A-Za-z_]\w*", re.ASCII)
DIRECTIVES = frozenset((
    "if", "ifdef", "ifndef", "elif", "elifdef", "elifndef", "else", "endif",
    "include", "include_next", "define", "undef", "line", "error", "warning", "pragma",
))
LITERAL_PREFIXES = frozenset(("R", "u8", "u", "U", "L", "u8R", "uR", "UR", "LR"))
ANGLE_HEADER = re.compile(r"<[^>\n]*>")


def directive_problem(text, hash_pos):
    start = PP_SPACE.match(text, hash_pos + 1).end()
    if start == len(text) or text[start] == "\n" or text.startswith("//", start):
        return None
    name = PP_NAME.match(text, start)
    if not name or name[0] not in DIRECTIVES:
        return "invalid preprocessor directive"
    operand = PP_SPACE.match(text, name.end()).end()
    if name[0] in ("include", "include_next"):
        header = ANGLE_HEADER.match(text, operand)
        if header and ("//" in header[0] or "/*" in header[0]):
            return "comment opener in angle-bracket include header"
    if name[0] in ("define", "undef"):
        prefix = PP_NAME.match(text, operand)
        if prefix and prefix[0] in LITERAL_PREFIXES:
            return f"literal prefix {prefix[0]}"
    return None


def quoted_end(text, opening):
    quote = text[opening]
    end = opening + 1
    escaped = False
    while end < len(text) and text[end] != "\n":
        char = text[end]
        if char == quote and not escaped:
            return end + 1, True
        escaped = char == "\\" and not escaped
        end += 1
    return end, False


def spliced_source(text):
    parts, splices = [], []
    end = 0
    for match in SPLICE.finditer(text):
        parts.append(text[end:match.start()])
        splices.append(match.start() - 2 * len(splices))
        end = match.end()
    if not splices:
        return text, splices
    parts.append(text[end:])
    return "".join(parts), splices


def strip(text):
    return source_views(text)[0]


def source_views(text, keep_conditions=False):
    def refuse(construct, offset):
        raise LexicalRefusal(construct, text.count("\n", 0, offset) + 1)

    event = BAD_LINE_END.search(text)
    if event:
        refuse("CR byte" if event[0] == "\r" else "backslash-whitespace-LF splice", event.start())

    control = CONTROL_BYTE.search(text)
    if control:
        refuse(CONTROL_REASON[control[0]], control.start())
    joined = JOINED_SPLICE.search(text)
    if joined:
        refuse("not preceded by space or tab", joined.start())

    logical, splices = spliced_source(text)
    masked = list(text)
    condition_chars = ["" if char in " \t\n" else char for char in text] if keep_conditions else None
    spaced_chars = list(text) if keep_conditions else None
    directive_offsets = []
    pos, logical_start = 0, 0
    at_start, directive = True, False
    directive_construct = None

    def check_splices(end):
        first = bisect_left(splices, logical_start)
        if first == len(splices) or splices[first] > end:
            return
        offset = splices[first] + 2 * first
        if not directive:
            refuse("backslash-LF splice outside a preprocessor directive", offset)
        if directive_construct:
            refuse(f"backslash-LF splice in a directive containing a {directive_construct}", offset)

    while pos < len(logical):
        token = LEX_TOKEN.match(logical, pos)
        kind, head, end = token.lastgroup, token[0], token.end()
        start = pos + 2 * bisect_right(splices, pos)
        problem = None
        if kind == "line":
            end = logical.find("\n", end)
            if end == -1:
                end = len(logical)
        elif kind == "block":
            closing = logical.find("*/", end)
            if closing == -1:
                problem, end = "unterminated block comment", len(logical)
            else:
                end = closing + 2
        elif kind == "raw":
            delimiter = RAW_DELIMITER.match(logical, end)
            tail = ")" + delimiter[0][:-1] + '"' if delimiter else None
            closing = logical.find(tail, delimiter.end()) if delimiter else -1
            if closing == -1:
                problem, end = "unterminated raw string literal", len(logical)
            else:
                end = closing + len(tail)
        elif kind == "quote":
            end, closed = quoted_end(logical, pos)
            if not closed:
                problem = f"unterminated {CONSTRUCT[head]}"
        elif not head.isspace():
            if at_start and head == "#":
                first = bisect_left(splices, logical_start)
                if first < len(splices) and splices[first] <= pos:
                    refuse("splice outside a preprocessor directive", splices[first] + 2 * first)
                problem = directive_problem(logical, pos)
                directive = True
                directive_offsets.append(start)
            at_start = False

        finish = end + 2 * bisect_left(splices, end)
        if kind in ("line", "block", "raw"):
            directive_construct = directive_construct or CONSTRUCT[kind]
        if kind:
            first = bisect_right(splices, pos)
            if first < len(splices) and splices[first] < end + (kind == "line" or bool(problem)):
                if kind == "quote" or not directive:
                    refuse(f"backslash-LF splice inside a {CONSTRUCT[head if kind == 'quote' else kind]}",
                           splices[first] + 2 * first)
        else:
            bad = BAD_CODE.search(logical, pos, end + 2)
            if bad and bad.start() < end:
                offset = bad.start() + 2 * bisect_right(splices, bad.start())
                reason = CODE_REASON[bad.lastgroup]
                if bad[0] == "\ufeff":
                    reason = "UTF-8 byte order mark outside a comment or literal"
                refuse(reason, offset)
            trigraph = TRIGRAPH.search(text, start, finish + 2)
            if trigraph and trigraph.start() < finish:
                refuse("trigraph outside a comment or literal", trigraph.start())
        if problem:
            refuse(problem, start)

        if kind in ("raw", "quote"):
            opening = token.end() + 2 * bisect_left(splices, token.end())
            masked[opening:finish - 1] = re.sub(r"[^\n]", " ", text[opening:finish - 1])
            if condition_chars is not None:
                condition_chars[start:finish] = text[start:finish]
            at_start = False
        elif kind in ("line", "block"):
            masked[start:finish] = re.sub(r"[^\n]", " ", text[start:finish])
            if condition_chars is not None:
                condition_chars[start:finish] = [""] * (finish - start)
                spaced_chars[start:finish] = masked[start:finish]
        elif head == "\n":
            check_splices(pos)
            logical_start = end
            at_start, directive, directive_construct = True, False, None
        pos = end
    check_splices(len(logical))
    return "".join(masked), (condition_chars, spaced_chars), directive_offsets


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


# ENG8H-F7 R-HL2. No prior art known to me for mask-aligned literal-preserving condition equality.
def strip_if(head, condition_chars=None, offset=0):
    define = re.match(r"^\s*#define\s+\w+\([^)]*\)\s*\\?\s*", head)
    start = define.end() if define else 0
    m = re.compile(r"\s*(?:else\s+)?(if)\s*\(").match(head, start)
    if not m:
        return None, head[start:]
    d, i = 1, m.end()
    while i < len(head) and d:
        d += {"(": 1, ")": -1}.get(head[i], 0)
        i += 1
    if condition_chars is None:
        condition = re.sub(r"\s+", "", head[m.start(1):i])
    else:
        compact, spaced = condition_chars
        condition = ("".join(compact[offset + m.start(1):offset + i]),
                     " ".join("".join(spaced[offset + m.end():offset + i - 1]).split()),
                     head[start:i])
    return condition, head[i:]


# ENG8H-F8B R-HM6/R-HM7. ISO C++17 [stmt.if], [expr.ass], [lex.digraph].
# No prior art known to me for these restrictions on guard-placement credit.
CONDITION_WRITE = re.compile(r"\+\+|--|(?:<<|>>)=|(?<![=!<>])=(?!=)|\b(?:and_eq|or_eq|xor_eq)\b")


def same_condition(guard, call):
    if call is None:
        return False
    gcompact, gspaced, ghead = guard
    compact, spaced, head = call
    return (gcompact == compact
            and gspaced == spaced
            and not any(re.match(r"\s*else\b", part) for part in (ghead, head))
            and not any(CONDITION_WRITE.search(part) for part in (ghead, head)))


# ENG8H-F8B R-HM3. ISO C++17 [cpp.cond]. No prior art known to me for this guard barrier.
def directive_between(offsets, left, right):
    start, end = sorted((left, right))
    return bisect_right(offsets, start) < bisect_left(offsets, end)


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
    raw = open(os.path.join(root, rel), encoding="utf-8", errors="surrogateescape", newline="").read()  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
    try:
        t, condition_chars, directive_offsets = source_views(raw, keep_conditions=True)
    except LexicalRefusal as exc:
        return [{"site": f"{rel}:{exc.line}", "kind": "file", "status": LEXICAL_FAILURE, "reason": str(exc)}]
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
                status = "hand_mapped" if gm else "FAIL_hand_map_missing"
                if gm and directive_between(directive_offsets, gm.start(), p):
                    status = "FAIL_no_adjacent_guard"
                row.update(status=status, guard_line=gline, reason=hand[2])
                rows.append(row)
                continue
            cond, rest = strip_if(stmt, condition_chars, s)
            guard_text, gpos = prev_stmt(t, s)
            ok_place = False
            gtxt = gstart = None
            if guard_text is not None:
                gcond, grest = strip_if(guard_text, condition_chars, gpos)
                if grest.strip().startswith(GUARD) and (gcond is None or same_condition(gcond, cond)):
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
            if ok_place:
                guard_pos = gstart + t[gstart:gstart + len(gtxt)].index(GUARD)
                ok_place = not directive_between(directive_offsets, guard_pos, p)
            if not ok_place:
                row["status"] = "FAIL_no_adjacent_guard"
                rows.append(row)
                continue
            gops = guard_ops(gtxt)
            row["guard_line"] = raw.count("\n", 0, guard_pos) + 1  # ENG8H-F1 R-HF6
            row["guard_operands"] = [n for n, _ in gops]
            missing = [o for o in ops if not covers(gops, o)]
            row["status"] = "guarded" if not missing else "FAIL_operand_not_covered"
            if missing:
                row["missing"] = missing
            rows.append(row)
    return rows


TAG_RE = re.compile(r"\s*// ENG8H-F[12](?: R-H[FG]\d+)+\s*$")


def norm_line(a):
    return re.sub(r"\s+", " ", TAG_RE.sub("", a)).strip()


def blank_preprocessor(t):
    out, cont = [], False
    for ln in t.split("\n"):
        if cont or ln.lstrip().startswith("#"):
            cont = ln.rstrip().endswith("\\")
            out.append(" " * len(ln))
        else:
            out.append(ln)
    return "\n".join(out)


def function_of_lines(raw):
    """ENG8H-F2 R-HG7: for each 1-based line, the outermost enclosing function (or type / file scope)."""
    t = blank_preprocessor(strip(raw))
    stack, line, names, last = [], 1, {1: "<file scope>"}, 0

    def scope():
        fn = next((n for k, n in stack if k == "fn"), None)
        if fn:
            return fn
        ty = [n for k, n in stack if k == "type"]
        return "<type " + "::".join(ty) + ">" if ty else "<file scope>"

    for i, c in enumerate(t):
        if c == "\n":
            line += 1
            names[line] = scope()
        elif c in ";":
            last = i + 1
        elif c == "{":
            head = re.sub(r"\s+", " ", t[last:i]).strip()
            if any(k == "fn" for k, _ in stack):
                kind, name = "block", None
            elif re.search(r"\bnamespace\b", head) or re.match(r'extern\s+"', head):
                kind, name = "ns", None
            elif re.search(r"\b(?:struct|class|union|enum)\s+(\w+)[^()]*$", head):
                kind, name = "type", re.search(r"\b(?:struct|class|union|enum)\s+(\w+)[^()]*$", head).group(1)
            elif "(" in head and "=" not in head.split("(")[0]:
                m = re.search(r"((?:~?\w+::)*~?\w+)\s*\($", head[:head.index("(") + 1])
                kind, name = "fn", (m.group(1) if m else head[:60])
                ty = [n for k, n in stack if k == "type"]
                if ty and "::" not in name:
                    name = "::".join(ty) + "::" + name
            else:
                kind, name = "block", None
            stack.append((kind, name))
            last = i + 1
        elif c == "}":
            if stack:
                stack.pop()
            last = i + 1
    return names


# ENG8H-F3 R-HH6 / ENG8H-F8B R-HM2. GNU diffutils 3.10 (2023), unified hunk headers and binary detection.
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)


def diff_body(diff_text):
    old_left = new_left = 0
    new_line = None
    for ln in diff_text.split("\n"):  # ENG8H-F4 R-HI3; prior art: Python's str.splitlines line-boundary set vs split("\n")
        m = HUNK_HEADER.match(ln)
        if m:
            old_left = int(m.group(1)) if m.group(1) is not None else 1
            new_line = int(m.group(2))
            new_left = int(m.group(3)) if m.group(3) is not None else 1
            continue
        if ln.startswith("+") and new_left > 0:
            yield "+", new_line, ln[1:]
            new_line += 1
            new_left -= 1
        elif ln.startswith("-") and old_left > 0:
            yield "-", None, ln[1:]
            old_left -= 1
        elif ln.startswith(" ") and old_left > 0 and new_left > 0:
            new_line += 1
            old_left -= 1
            new_left -= 1


def added_lines_with_lines(diff_text):
    return [(n, t) for k, n, t in diff_body(diff_text) if k == "+"]


def removed_lines(diff_text):
    return [t for k, _, t in diff_body(diff_text) if k == "-"]


def diff_lint(root, base):
    out = []
    for d in ("tensor_cuda/src", "tensor_cuda/include"):
        for dp, _, names in os.walk(os.path.join(root, d)):
            for n in sorted(names):
                rel = os.path.relpath(os.path.join(dp, n), root)
                b, current = os.path.join(base, rel), os.path.join(root, rel)
                b = b if os.path.exists(b) else "/dev/null"
                p = subprocess.run(["diff", "-U0", b, current], capture_output=True)
                diff_text = p.stdout.decode(errors="surrogateescape")  # ENG8H-F4 R-HI3
                has_hunk = HUNK_HEADER.search(diff_text)
                if not has_hunk:
                    with open(b, "rb") as before, open(current, "rb") as after:
                        if before.read() == after.read():
                            continue
                try:
                    fnmap = function_of_lines(open(os.path.join(root, rel), encoding="utf-8", errors="surrogateescape", newline="").read())  # ENG8H-F5 R-HJ1, PEP 278 (2002), GNU diffutils
                except LexicalRefusal as exc:
                    out.append({"file": rel, "function": "<file scope>", "line_number": exc.line,
                                "class": LEXICAL_FAILURE, "reason": str(exc)})
                    continue
                if not has_hunk:
                    out.append({"file": rel, "function": "<file scope>", "class": "FAIL_no_unified_diff"})
                    continue
                removed = removed_lines(diff_text)
                rem_pool = list(removed)
                used = {}
                for lineno, a in added_lines_with_lines(diff_text):  # ENG8H-F2 R-HG7
                    fn = fnmap.get(lineno, "<file scope>")
                    key = (rel, fn, norm_line(a))
                    if key in ALLOW:
                        used[key] = used.get(key, 0) + 1
                        count, ruling, replaces = ALLOW[key]
                        if used[key] > count:
                            out.append({"file": rel, "function": fn, "line": a[:200], "class": "FAIL_count_exceeded"})
                            continue
                        if replaces is not None:
                            match = next((r for r in rem_pool if norm_line(r) == replaces), None)
                            if match is None:
                                out.append({"file": rel, "function": fn, "line": a[:200],
                                            "class": "FAIL_replaced_line_missing"})
                                continue
                            rem_pool.remove(match)
                        out.append({"file": rel, "function": fn, "line": a[:200], "class": "allowed_" + ruling})
                        continue
                    a_code = TAG_RE.sub("", a)
                    cls = None
                    if a_code != a and GUARD in a_code and re.fullmatch(
                            r"\s*(?:tc::)?require_cuda_storage\((?:[^;]|;(?!\s*$))*\);\s*", a_code):
                        cls = "tagged_guard_statement"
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
                    out.append({"file": rel, "function": fn, "line": a[:200], "class": cls or "FAIL_unclassified"})
                for r in rem_pool:
                    out.append({"file": rel, "removed": r[:200], "class": "FAIL_removed_without_counterpart"})
    return out


ALLOW = {  # ENG8H-F2 R-HG7
    ('tensor_cuda/include/tc/core.h', '<file scope>',
     '#include <stdexcept>'): (1, 'ENG8H-F1_R-HF4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<file scope>',
     'struct HostStorageRefusal : std::runtime_error {'): (1, 'ENG8H-F1_R-HF4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type HostStorageRefusal>',
     'using std::runtime_error::runtime_error;'): (1, 'ENG8H-F1_R-HF4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type HostStorageRefusal>',
     '};'): (1, 'ENG8H-F1_R-HF4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<file scope>',
     'void require_cuda_storage(const char* primitive, std::initializer_list<std::pair<const char*, const NDArray*>> operands);'): (1, 'ENG8-H_R-H1_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<file scope>',
     "// Runs require_cuda_storage(primitive, operands) at the scope's first require_cuda_storage call."): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<file scope>',
     'class DeferredStorageCheck {'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'public:'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'DeferredStorageCheck(const char* primitive, std::initializer_list<std::pair<const char*, const NDArray*>> operands,'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'bool armed, bool include_empty = false);'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     '~DeferredStorageCheck();'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'DeferredStorageCheck(const DeferredStorageCheck&) = delete;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'DeferredStorageCheck& operator=(const DeferredStorageCheck&) = delete;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'const char* primitive;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'std::vector<std::pair<const char*, const NDArray*>> operands;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'bool include_empty;'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     'DeferredStorageCheck* previous = nullptr;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/include/tc/core.h', '<type DeferredStorageCheck>',
     '};'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_declaration', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     '#include <exception>'): (1, 'ENG8H-F2_R-HG1_include', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     '// ENG8-H R-H1. Prior art: PyTorch ATen device checks (TensorIterator, check_same_device; unverified -- lead to check),'): (1, 'ENG8-H_R-H1_helper_prior_art', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     '// refuse before the device step and name the operand. Ours: the placement directly before each CUDA call that receives'): (1, 'ENG8-H_R-H1_helper_prior_art', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     '// tensor storage, with empty operands unchecked.'): (1, 'ENG8-H_R-H1_helper_prior_art', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     '// ENG8H-F2 R-HG3 R-HG4. Prior art: scope guards / RAII (Stroustrup; Alexandrescu and Marginean, 2000) for the'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_prior_art', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     "// thread-local arm and disarm. Ours: running a check at the scope's first guarded CUDA call."): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_prior_art', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'static thread_local DeferredStorageCheck* t_deferred_storage_check = nullptr;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'DeferredStorageCheck::DeferredStorageCheck(const char* primitive_,'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'std::initializer_list<std::pair<const char*, const NDArray*>> operands_,'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'bool armed, bool include_empty_)'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     ': primitive(primitive_), operands(operands_), include_empty(include_empty_) {'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::DeferredStorageCheck',
     'if (armed) {'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::DeferredStorageCheck',
     'previous = t_deferred_storage_check;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::DeferredStorageCheck',
     't_deferred_storage_check = this;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::DeferredStorageCheck',
     '}'): (2, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'DeferredStorageCheck::~DeferredStorageCheck() {'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::~DeferredStorageCheck',
     'if (t_deferred_storage_check == this) t_deferred_storage_check = previous;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'DeferredStorageCheck::~DeferredStorageCheck',
     '}'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'void require_cuda_storage(const char* primitive, std::initializer_list<std::pair<const char*, const NDArray*>> operands) {'): (1, 'ENG8-H_R-H1_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'while (DeferredStorageCheck* d = t_deferred_storage_check) {'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     't_deferred_storage_check = d->previous;'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'for (const auto& op : d->operands)'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'if (op.second && op.second->numel() > 0 && !op.second->device.is_cuda())'): (1, 'ENG8-H_R-H1_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     "// ENG8H-F4 R-HI1. Prior art: PyTorch c10 device checks (TORCH_CHECK on a tensor's device; unverified -- lead to"): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     '// check). Ours: an empty operand refused by this one deferred check.'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'if (op.second && (op.second->numel() > 0 || d->include_empty) && !op.second->device.is_cuda())'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'throw HostStorageRefusal(std::string(d->primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");'): (1, 'ENG8H-F2_R-HG3_R-HG4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     '}'): (2, 'ENG8-H_R-H1_and_ENG8H-F2_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'for (const auto& op : operands)'): (1, 'ENG8-H_R-H1_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'require_cuda_storage',
     'throw HostStorageRefusal(std::string(primitive) + ": " + op.first + " must be a CUDA tensor (got host storage)");'): (1, 'ENG8H-F1_R-HF4_helper_definition', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_bwd',
     'DeferredStorageCheck pending("apa_selective_bwd", {{"q", &q}, {"k", &k}, {"kq", &kq}, {"v", &v}, {"dO", &dO}, {"lse", &lse}, {"thr", &thr}},'): (1, 'ENG8H-F2_R-HG2_R-HG3_deferred_check', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_bwd',
     'saturating_extent_product({B, H, L}) > 0);'): (1, 'ENG8H-F2_R-HG2_R-HG3_deferred_check', None),
    ('tensor_cuda/src/kernels.cu', '<file scope>',
     'const char* where, const NDArray& blocks, const NDArray& scales) {'): (1, 'ENG8-H_declaration_change_listed', 'const char* where) {'),
    ('tensor_cuda/src/kernels.cu', 'mxfp4_linear',
     '"mxfp4_linear", blocks, scales);'): (1, 'ENG8-H_declaration_change_listed', '"mxfp4_linear");'),
    ('tensor_cuda/src/kernels.cu', 'mxfp4_linear_expert',
     '"mxfp4_linear_expert", blocks, scales);'): (1, 'ENG8-H_declaration_change_listed', '"mxfp4_linear_expert");'),
    ('tensor_cuda/src/kernels.cu', 'embedding_forward',
     'if (dev_idx && row == 0) require_cuda_storage("embedding_fwd", {{"idx", &idx}});'): (1, 'ENG8H-F1_R-HF2_R-HF3_hoisted_guard', None),
    ('tensor_cuda/src/kernels.cu', 'embedding_forward',
     'if (dev_idx && row != 0)'): (1, 'ENG8H-F1_R-HF2_R-HF3_hoist_condition', None),
    ('tensor_cuda/src/kernels.cu', 'embedding_forward',
     'DISPATCH_FLOAT(weight.dtype, T, { require_cuda_storage("embedding_fwd", {{"weight", &weight}, {"idx", &idx}, {"out", &out}}); });'): (1, 'ENG8H-F1_R-HF2_R-HF3_dispatch_wrapped_guard', None),
    ('tensor_cuda/src/kernels.cu', 'axpy_',
     'if (other.numel() > 0)'): (1, 'ENG8H-F1_R-HF2_hoist_condition', None),
    ('tensor_cuda/src/kernels.cu', 'axpy_',
     'DISPATCH_FLOAT(other.dtype, T, { require_cuda_storage("axpy_", {{"param", &param}, {"other", &other}}); });'): (1, 'ENG8H-F1_R-HF2_dispatch_wrapped_guard', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     '// ENG8H-F2 R-HG1. Prior art: scope guards (Alexandrescu and Marginean, 2000); exception safety, the strong'): (1, 'ENG8H-F2_R-HG1_prior_art', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     '// guarantee for the rewound field (Abrahams, 1998). Ours: which field is restored.'): (1, 'ENG8H-F2_R-HG1_prior_art', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     'struct ValidRowsRestore {'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     'ApaInt4Workspace* workspace;'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     'int64_t saved;'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     'int uncaught = std::uncaught_exceptions();'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     '~ValidRowsRestore() {'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     'if (workspace && std::uncaught_exceptions() > uncaught) workspace->valid_rows = saved;'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     '}'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile',
     '} restore{workspace, workspace ? workspace->valid_rows : 0};'): (1, 'ENG8H-F2_R-HG1_restore', None),
    ('tensor_cuda/src/ops.cpp', 'masked_fill',
     'if (a.device().is_cuda() && a.data().numel() > 0 &&'): (1, 'ENG8H-F1_R-HF3_hoist_condition', None),
    ('tensor_cuda/src/ops.cpp', 'masked_fill',
     '(a.dtype() == DType::Float32 || a.dtype() == DType::Float16 || a.dtype() == DType::BFloat16))'): (1, 'ENG8H-F1_R-HF3_hoist_condition', None),
    ('tensor_cuda/src/ops.cpp', 'masked_fill',
     'tc::require_cuda_storage("where", {{"c", &mask.data()}});'): (1, 'ENG8H-F1_R-HF3_hoisted_guard', None),
    ('tensor_cuda/src/ops.cpp', 'cross_entropy',
     'const NDArray& lg = logits.data();'): (1, 'ENG8H-F1_R-HF3_hoist_condition', None),
    ('tensor_cuda/src/ops.cpp', 'cross_entropy',
     'tc::DeferredStorageCheck pending("ew_binary", {{"a", &onehot.data()}},'): (1, 'ENG8H-F2_R-HG2_R-HG3_deferred_check', None),
    ('tensor_cuda/src/ops.cpp', 'cross_entropy',
     'lg.device.is_cuda(), true); // ENG8H-F4 R-HI1'): (1, 'ENG8H-F4_R-HI1_deferred_check_include_empty', None),
    ('tensor_cuda/src/autograd.cpp', 'Variable::accumulate_grad',
     'DeferredStorageCheck pending("accumulate_grad", {{"grad", &grad}, {"g", &g}},'): (1, 'ENG8H-F2_R-HG4_deferred_check', None),
    ('tensor_cuda/src/autograd.cpp', 'Variable::accumulate_grad',
     'grad.defined() && grad.numel() > 0);'): (1, 'ENG8H-F2_R-HG4_deferred_check', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     '// ENG8H-F2 R-HG5. Prior art: exception safety, the strong guarantee (Abrahams, 1998); snapshot and restore on'): (1, 'ENG8H-F2_R-HG5_prior_art', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     '// unwind. Ours: the snapshot set.'): (1, 'ENG8H-F2_R-HG5_prior_art', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'std::vector<std::pair<Variable*, NDArray>> saved_grads;'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     '{'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'std::unordered_set<Variable*> reached{v.get()};'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'std::vector<Variable*> todo{v.get()};'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'while (!todo.empty()) {'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'Variable* node = todo.back();'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'todo.pop_back();'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'if (!node->grad_fn || !visited.count(node)) saved_grads.emplace_back(node, node->grad);'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'for (const auto& p : node->parents)'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'if (p && reached.insert(p.get()).second) todo.push_back(p.get());'): (1, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     '}'): (2, 'ENG8H-F2_R-HG5_snapshot', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl',
     'for (auto& s : saved_grads) s.first->grad = s.second;'): (1, 'ENG8H-F2_R-HG5_restore', None),
    # ENG8H-F3 A1-1
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', "// ENG8H-F3 R-HH2. Prior art: PyTorch autograd fixes a node's next edges at forward (collect_next_edges;"): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', '// unverified -- lead to check).'): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', 'if (p.v) {'): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', 'v->parents.push_back(p.v);'): (1, 'ENG8H-F3_R-HH2_edge_flag', 'if (p.v && p.v->requires_grad) v->parents.push_back(p.v);'),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', 'v->parent_active.push_back(p.v->requires_grad); // ENG8H-F3 R-HH2'): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::from_op', '}'): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
    ('tensor_cuda/src/autograd.cpp', 'Tensor::backward_impl', 'if (p && top.first->parent_active[top.second - 1] && p->requires_grad && !visited.count(p)) {'): (1, 'ENG8H-F3_R-HH2_edge_flag', 'if (p && p->requires_grad && !visited.count(p)) {'),
    ('tensor_cuda/src/kernels.cu', 'apa_selective_attention_int4_profile', 'workspace->valid_rows = std::min(restore.saved, k.shape[2] - profile_append_rows); // ENG8H-F3 R-HH1; prior art: none known to me'): (1, 'ENG8H-F3_R-HH1_rewind', 'workspace->valid_rows = k.shape[2] - profile_append_rows;'),
    ('tensor_cuda/include/tc/autograd.h', '<type Variable>', 'std::vector<bool> parent_active; // ENG8H-F3 R-HH2'): (1, 'ENG8H-F3_R-HH2_edge_flag', None),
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
