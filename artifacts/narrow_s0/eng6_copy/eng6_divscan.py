"""ENG6 Z1 scanner: list every host-side `/`, `%`, `/=`, `%=` operator in <tree>/src/*.cu and *.cpp.

  python3 -B -P scripts/eng6_divscan.py <tensor_cuda source tree> <out.json>

Comments, string and character literals are blanked first (newlines kept). A brace block is device code when the
text between the previous `;`/`{`/`}` and the `{` carries `__global__`, or `__device__` without `__host__`; device
blocks and everything nested in them are skipped. `__host__ __device__` bodies are kept (they run on the host too).
Each site records file, line, column, operator, the enclosing host function's header, the divisor's text, the dividend's
text and the source line. Literal divisors (a nonzero integer or float literal, sizeof) are marked `literal`.

Prior art: no prior art known to me for this exact scanner; the lexing (comment/string blanking, brace matching) is
standard compiler-front-end practice (e.g. Aho, Sethi and Ullman, 1986).
"""
import json
import os
import re
import sys

IDENT = re.compile(r"[A-Za-z_]\w*")


def blank(src):
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        bol = i == 0 or src[i - 1] == "\n"
        if bol and src[i:i + 200].lstrip(" \t").startswith("#"):
            j = i
            while True:
                j = src.find("\n", j)
                if j < 0:
                    j = n
                    break
                if src[j - 1] != "\\":
                    break
                j += 1
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
            continue
        m = re.match(r'R"([^(\s]*)\(', src[i:i + 40]) if c == "R" and not (i and (src[i - 1].isalnum() or
                                                                                  src[i - 1] == "_")) else None
        if m:
            end = src.find(")" + m.group(1) + '"', i + m.end())
            j = n if end < 0 else end + len(m.group(1)) + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            out.append('"' + " " * (j - i - 1) + '"')
            i = j + 1
        elif c == "'" and not (i > 0 and (src[i - 1].isalnum())):
            j = i + 1
            while j < n and src[j] != "'":
                j += 2 if src[j] == "\\" else 1
            out.append("'" + " " * (j - i - 1) + "'")
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def take_operand(s, i):
    """Return the operand text starting at s[i] (after spaces): a primary/postfix expression or a parenthesized cast."""
    n = len(s)
    while i < n and s[i] in " \t\n":
        i += 1
    start = i

    def balanced(j, o, c):
        d = 0
        while j < n:
            if s[j] == o:
                d += 1
            elif s[j] == c:
                d -= 1
                if d == 0:
                    return j + 1
            j += 1
        return n

    if i < n and s[i] in "-+!~*&":
        i += 1
        while i < n and s[i] in " \t":
            i += 1
    if i < n and s[i] == "(":
        j = balanced(i, "(", ")")
        inner = s[i + 1:j - 1].strip()
        k = j
        while k < n and s[k] in " \t":
            k += 1
        if re.fullmatch(r"(const\s+)?(unsigned\s+)?[A-Za-z_][\w:]*\s*\**", inner) and k < n and (
                s[k].isalnum() or s[k] in "_("):
            return s[start:k] + take_operand(s, k)[0], start
        i = j
    else:
        m = re.match(r"(sizeof|static_cast<[^>]*>|\(\w+\))?\s*", s[i:])
        i += m.end()
        m = re.match(r"[0-9][\w.]*|[A-Za-z_][\w]*(::[A-Za-z_]\w*)*", s[i:])
        if not m:
            return s[start:start + 20].split("\n")[0], start
        i += m.end()
    while i < n:
        if s[i] == "(":
            i = balanced(i, "(", ")")
        elif s[i] == "[":
            i = balanced(i, "[", "]")
        elif s.startswith(".", i) and i + 1 < n and (s[i + 1].isalpha() or s[i + 1] == "_"):
            m = IDENT.match(s, i + 1)
            i = m.end()
        elif s.startswith("->", i):
            m = IDENT.match(s, i + 2)
            i = m.end() if m else i + 2
        else:
            break
    return s[start:i], start


def take_left(s, i):
    j = i - 1
    while j >= 0 and s[j] in " \t\n":
        j -= 1
    end = j + 1
    depth = 0
    while j >= 0:
        c = s[j]
        if c in ")]":
            depth += 1
        elif c in "([":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and not (c.isalnum() or c in "_.>:" or (c == "-" and j + 1 < len(s) and s[j + 1] == ">")):
            break
        j -= 1
    return s[j + 1:end].strip()


LITERAL = re.compile(r"^\(?\s*(\d[\d.]*[uUlLfF]*|0[xX][0-9a-fA-F]+[uUlL]*|\d+\.\d*f?|sizeof\s*\(.*\))\s*\)?$")


def scan(path, rel):
    raw = open(path, encoding="utf-8", errors="replace").read()
    s = blank(raw)
    lines = raw.split("\n")
    line_starts = [0]
    for m in re.finditer("\n", s):
        line_starts.append(m.end())

    def lineno(pos):
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    stack, sites, last_sep = [], [], 0
    func_hdr = [None]
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in ";":
            last_sep = i + 1
        elif c == "{":
            hdr = s[last_sep:i]
            dev = ("__global__" in hdr) or ("__device__" in hdr and "__host__" not in hdr)
            parent_dev = stack[-1][0] if stack else False
            is_func = bool(re.search(r"\)\s*(const\s*)?(noexcept\s*)?(override\s*)?(->\s*[\w:<>]+\s*)?$", hdr.strip()))
            if not stack or all(k[1] in ("ns", "type") for k in stack):
                kind = "ns" if re.search(r"\bnamespace\b|extern\s*\"", hdr) else (
                    "type" if re.search(r"\b(struct|class|union|enum)\b[^()]*$", hdr) else "fn")
            else:
                kind = "blk"
            if kind == "fn" and is_func:
                func_hdr[0] = " ".join(hdr.split())[-160:]
            stack.append((parent_dev or dev, kind))
            last_sep = i + 1
        elif c == "}":
            if stack:
                stack.pop()
            last_sep = i + 1
        elif c in "/%" and not (stack and stack[-1][0]):
            nxt = s[i + 1] if i + 1 < n else ""
            prv = s[i - 1] if i else ""
            if c == "/" and nxt in "/*":
                i += 1
                continue
            if prv == "<" and c == "%":
                i += 1
                continue
            in_fn = any(k[1] in ("fn", "blk") for k in stack)
            if in_fn or True:
                op = c + ("=" if nxt == "=" else "")
                rhs, _ = take_operand(s, i + len(op))
                lhs = take_left(s, i)
                ln = lineno(i)
                if not (lhs == "" and op in "/%"):
                    sites.append({"file": rel, "line": ln, "col": i - line_starts[ln - 1] + 1, "op": op,
                                  "dividend": lhs[-80:], "divisor": " ".join(rhs.split())[:120],
                                  "literal": bool(LITERAL.match(rhs.strip())),
                                  "scope": "host" if in_fn else "file-scope",
                                  "function": func_hdr[0], "text": lines[ln - 1].strip()[:200]})
            i += len(c) + (1 if nxt == "=" else 0)
            continue
        i += 1
    return sites


def main():
    tree, out = sys.argv[1], sys.argv[2]
    src = os.path.join(tree, "src")
    sites = []
    for name in sorted(os.listdir(src)):
        if name.endswith((".cu", ".cpp")):
            sites += scan(os.path.join(src, name), "tensor_cuda/src/" + name)
    for k, r in enumerate(sites):
        r["id"] = f"{r['file'].split('/')[-1]}:{r['line']}:{r['col']}"
    with open(out, "w") as f:
        json.dump({"tree": tree, "n_sites": len(sites), "n_literal": sum(r["literal"] for r in sites),
                   "sites": sites}, f, indent=1)
    print("sites", len(sites), "literal", sum(r["literal"] for r in sites),
          "non-literal", sum(not r["literal"] for r in sites))


if __name__ == "__main__":
    main()
