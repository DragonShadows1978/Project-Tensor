"""NARROW-F3 L3: exact model of the 12 blend loop counters read from a tree (usage: <tensor_cuda tree> <out.json>)."""
# Prior art: C17 6.3.1.1, 6.3.1.3 and 6.3.1.8 (integer conversions), 6.5 (signed overflow); CERT C INT31-C, INT32-C;
# interval arithmetic (Moore, 1966) for the proof rows. No prior art known to me for the segment check itself.
import json
import os
import re
import sys

INT_MAX = (1 << 31) - 1
NT = 256
KERNELS = ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel")
INTERVALS = [("lo", "hi"), ("0", "S"), ("lo", "hi"), ("0", "S"), ("0", "S"), ("0", "S")]
MASK_LOOP = 4
TYPES = {"int": (32, True), "unsigned": (32, False), "int64_t": (64, True)}
ALIASES = {"unsigned int": "unsigned", "uint32_t": "unsigned", "int32_t": "int", "long long": "int64_t"}
LOOP = re.compile(r"for \(([A-Za-z_][\w ]*?) j = ([^;]+); ([^;]+); j \+= nt\)")
MASK = re.compile(r"if \(([^{}]*\bj\b[^{}]*)\) \{ st<T>\(orow, j, 0\.0f\); continue; \}")
MARK = re.compile(r"NARROWF3 \w+")
S_SAMPLE = [1, 2, 3, 255, 256, 257, 511, 512, 513, 1000, 4096, 65536, 1 << 30, INT_MAX - 256, INT_MAX - 255,
            INT_MAX - 254, INT_MAX - 2, INT_MAX - 1, INT_MAX]
DOMAIN = {"S": (0, INT_MAX), "lo": (0, INT_MAX - 1), "hi": (0, INT_MAX), "tid": (0, NT - 1), "nt": (NT, NT)}


def norm(t):
    t = " ".join(t.split())
    return ALIASES.get(t, t)


def rng(t):
    w, s = TYPES[t]
    return (-(1 << (w - 1)), (1 << (w - 1)) - 1) if s else (0, (1 << w) - 1)


def wrap(v, t):
    w, s = TYPES[t]
    m = v % (1 << w)
    return m - (1 << w) if s and m >= 1 << (w - 1) else m


def common(a, b):
    if a == b:
        return a
    if "int64_t" in (a, b):
        return "int64_t"
    return "unsigned"


TOK = re.compile(r"\s*(?:(\d+)|(unsigned int|[A-Za-z_]\w*)|(\|\||&&|<=|>=|==|!=|[-+*<>()]))")


def tokens(s):
    out, i, s = [], 0, s.strip()
    while i < len(s):
        m = TOK.match(s, i)
        if not m or m.end() == i:
            raise ValueError(f"cannot tokenize {s!r} at {i}")
        out.append(m.group(1) or m.group(2) or m.group(3))
        i = m.end()
    return out


LEVELS = [("||",), ("&&",), ("<", "<=", ">", ">=", "==", "!="), ("+", "-"), ("*",)]


def parse(expr):
    t, pos = tokens(expr), [0]

    def peek():
        return t[pos[0]] if pos[0] < len(t) else None

    def level(lv):
        if lv == len(LEVELS):
            return unary()
        left = level(lv + 1)
        while peek() in LEVELS[lv]:
            op = t[pos[0]]
            pos[0] += 1
            left = ("bin", op, left, level(lv + 1))
        return left

    def unary():
        tok = peek()
        if tok == "(" and pos[0] + 2 < len(t) and norm(t[pos[0] + 1]) in TYPES and t[pos[0] + 2] == ")":
            ty = norm(t[pos[0] + 1])
            pos[0] += 3
            return ("cast", ty, unary())
        if tok == "(":
            pos[0] += 1
            e = level(0)
            if peek() != ")":
                raise ValueError(f"missing ) in {expr!r}")
            pos[0] += 1
            return e
        if tok == "-":
            pos[0] += 1
            return ("neg", unary())
        pos[0] += 1
        if tok is None:
            raise ValueError(f"unexpected end of {expr!r}")
        if tok.isdigit():
            return ("num", int(tok))
        return ("id", tok)

    e = level(0)
    if pos[0] != len(t):
        raise ValueError(f"trailing tokens in {expr!r}")
    return e


def has_j(n):
    if n[0] == "id":
        return n[1] == "j"
    if n[0] == "num":
        return False
    return any(has_j(c) for c in n[1:] if isinstance(c, tuple))


def cast_chain_of_j(n):
    while n[0] == "cast":
        n = n[2]
    return n == ("id", "j")


def casts_on_j(n):
    out = []
    while n[0] == "cast":
        out.append(n[1])
        n = n[2]
    return out


def comparisons(n, out):
    if n[0] == "bin" and n[1] in ("||", "&&"):
        return comparisons(n[2], out) and comparisons(n[3], out)
    if n[0] == "bin" and n[1] in LEVELS[2]:
        jl, jr = has_j(n[2]), has_j(n[3])
        if jl == jr:
            return False
        side, other = (n[2], n[3]) if jl else (n[3], n[2])
        if not cast_chain_of_j(side) or not affine(other):
            return False
        out.append({"node": n, "j_side": side, "other": other, "j_left": jl})
        return True
    return False


def grammar_ok(n):
    out = []
    return comparisons(n, out), out


def ids(n, out):
    if n[0] == "id":
        out.add(n[1])
    for c in n[1:]:
        if isinstance(c, tuple):
            ids(c, out)
    return out


def affine(n):
    if n[0] in ("num", "id"):
        return True
    if n[0] in ("cast", "neg"):
        return affine(n[-1])
    return n[0] == "bin" and n[1] in ("+", "-") and affine(n[2]) and affine(n[3])


class Ev:
    def __init__(self, env):
        self.env, self.events = env, []

    def conv(self, v, t, where):
        lo, hi = rng(t)
        if not lo <= v[0] <= hi:
            self.events.append({"event": "unsigned wrap" if not TYPES[t][1] else "out-of-range conversion",
                                "where": where, "value": v[0], "to": t})
            return wrap(v[0], t), t
        return v[0], t

    def arith(self, r, t, op):
        lo, hi = rng(t)
        if not lo <= r <= hi:
            self.events.append({"event": "signed overflow" if TYPES[t][1] else "unsigned wrap", "where": op,
                                "exact": r, "type": t})
            return wrap(r, t), t
        return r, t

    def ev(self, n):
        k = n[0]
        if k == "num":
            return n[1], "int"
        if k == "id":
            if n[1] not in self.env:
                raise KeyError(f"unknown identifier {n[1]}")
            return self.env[n[1]]
        if k == "cast":
            return self.conv(self.ev(n[2]), n[1], f"cast to {n[1]}")
        if k == "neg":
            v = self.ev(n[1])
            return self.arith(-v[0], v[1], "unary -")
        op = n[1]
        if op == "||":
            return (1, "int") if self.ev(n[2])[0] else ((1 if self.ev(n[3])[0] else 0), "int")
        if op == "&&":
            return (0, "int") if not self.ev(n[2])[0] else ((1 if self.ev(n[3])[0] else 0), "int")
        a, b = self.ev(n[2]), self.ev(n[3])
        t = common(a[1], b[1])
        a, b = self.conv(a, t, "operand of " + op), self.conv(b, t, "operand of " + op)
        if op in LEVELS[2]:
            r = {"<": a[0] < b[0], "<=": a[0] <= b[0], ">": a[0] > b[0], ">=": a[0] >= b[0], "==": a[0] == b[0],
                 "!=": a[0] != b[0]}[op]
            return int(r), "int"
        r = {"+": a[0] + b[0], "-": a[0] - b[0], "*": a[0] * b[0]}[op]
        return self.arith(r, t, op)


class Iv:
    def __init__(self, env):
        self.env, self.events = env, []

    def conv(self, v, t, where):
        lo, hi = rng(t)
        if not (lo <= v[0] and v[1] <= hi):
            self.events.append({"event": "conversion not exact over the domain", "where": where, "interval": v[:2],
                                "to": t})
        return max(v[0], lo), min(v[1], hi), t

    def ev(self, n):
        k = n[0]
        if k == "num":
            return n[1], n[1], "int"
        if k == "id":
            if n[1] not in self.env:
                raise KeyError(f"unknown identifier {n[1]}")
            return self.env[n[1]]
        if k == "cast":
            return self.conv(self.ev(n[2]), n[1], f"cast to {n[1]}")
        if k == "neg":
            a = self.ev(n[1])
            return self.conv((-a[1], -a[0], a[2]), a[2], "unary -")
        op = n[1]
        if op in ("||", "&&"):
            self.ev(n[2])
            self.ev(n[3])
            return 0, 1, "int"
        a, b = self.ev(n[2]), self.ev(n[3])
        t = common(a[2], b[2])
        a, b = self.conv(a, t, "operand of " + op), self.conv(b, t, "operand of " + op)
        if op in LEVELS[2]:
            return 0, 1, "int"
        if op == "+":
            r = (a[0] + b[0], a[1] + b[1], t)
        elif op == "-":
            r = (a[0] - b[1], a[1] - b[0], t)
        else:
            ps = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
            r = (min(ps), max(ps), t)
        return self.conv(r, t, "result of " + op)


def kernel_body(src, name):
    i = src.index("__global__ void " + name + "(")
    j = src.index("{", i)
    depth, k = 0, j
    while True:
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return j, k
        k += 1


def line_at(src, pos):
    n = src.count("\n", 0, pos)
    return n + 1, src.split("\n")[n].strip()


def extract(src, kernel):
    a, b = kernel_body(src, kernel)
    body = src[a:b]
    loops = []
    for m in LOOP.finditer(body):
        ln, text = line_at(src, a + m.start())
        loops.append({"decl_text": m.group(1), "decl": norm(m.group(1)), "init": m.group(2).strip(),
                      "cond": m.group(3).strip(), "line": ln, "source_line": text,
                      "markers": MARK.findall(text)})
    masks = []
    for m in MASK.finditer(body):
        ln, text = line_at(src, a + m.start())
        masks.append({"expr": m.group(1).strip(), "line": ln, "source_line": text, "markers": MARK.findall(text)})
    return loops, masks


def prepared(loop, mask):
    p = {"ok": True, "why": []}
    if loop["decl"] not in TYPES:
        p["ok"] = False
        p["why"].append(f"declared type {loop['decl_text']!r} not modelled")
    try:
        p["init"], p["cond"] = parse(loop["init"]), parse(loop["cond"])
        p["mask"] = parse(mask["expr"]) if mask else None
    except (ValueError, KeyError) as e:
        p["ok"] = False
        p["why"].append(str(e))
        return p
    if not affine(p["init"]) or has_j(p["init"]):
        p["ok"] = False
        p["why"].append("start expression outside the affine grammar")
    for name in ("cond", "mask"):
        if p.get(name) is None:
            continue
        good, comps = grammar_ok(p[name])
        p[name + "_comparisons"] = comps
        if not good:
            p["ok"] = False
            p["why"].append(f"{name} outside the comparison grammar (casts of j against j-free affine bounds)")
    return p


def typed_env(S, lo, hi, tid):
    return {"S": (S, "int"), "lo": (lo, "int"), "hi": (hi, "int"), "tid": (tid, "int"), "nt": (NT, "int")}


def check_points(p, decl, j0, K, env):
    pts = {0, K}
    if K:
        pts.add(K - 1)
    thr = {1 << 31, 1 << 32}
    for name in ("cond", "mask"):
        for c in p.get(name + "_comparisons", []):
            ev = Ev(env)
            try:
                v = ev.ev(c["other"])[0]
            except KeyError:
                continue
            thr |= {v - 1, v, v + 1}
    for x in thr:
        if x <= j0:
            continue
        k = -(-(x - j0) // NT)
        for kk in (k - 1, k):
            if 0 <= kk <= K:
                pts.add(kk)
    return sorted(pts)


def run_thread(p, loop, S, lo, hi, tid, a, b):
    env = typed_env(S, lo, hi, tid)
    decl = loop["decl"]
    ev = Ev(env)
    j0 = ev.conv(ev.ev(p["init"]), decl, f"assignment to {decl} j")[0]
    events = list(ev.events)
    first = a + tid
    K = max(0, -(-(b - first) // NT))
    row = {"S": S, "lo": lo, "hi": hi, "tid": tid, "expected_first": first, "j_first": j0, "visits": K}
    if j0 != first:
        events.append({"event": "start differs from the registered interval", "j_first": j0, "expected": first})
    step_t = common(decl, "int")
    top = min(rng(decl)[1], rng(step_t)[1])
    last = j0 + K * NT
    row["max_counter"] = last
    if last > top:
        kw = (top - j0) // NT + 1
        events.append({"event": "signed overflow" if TYPES[step_t][1] else "unsigned wrap", "where": "j += nt",
                       "step": kw, "exact": j0 + kw * NT, "type": step_t})
    if not events:
        for k in check_points(p, decl, j0, K, env):
            jv = j0 + k * NT
            e2 = Ev(dict(env, j=(jv, decl)))
            c = e2.ev(p["cond"])[0]
            if e2.events:
                events.extend(dict(x, j=jv) for x in e2.events)
                break
            if bool(c) != (k < K):
                events.append({"event": "condition differs from exact arithmetic", "j": jv, "k": k,
                               "condition": bool(c), "exact": k < K})
                break
            if p.get("mask") is not None and k < K:
                e3 = Ev(dict(env, j=(jv, decl)))
                mv = e3.ev(p["mask"])[0]
                if e3.events or bool(mv) != (jv < lo or jv >= hi):
                    events.append({"event": "mask differs from exact arithmetic", "j": jv, "mask": bool(mv),
                                   "exact": jv < lo or jv >= hi, "mask_events": e3.events})
                    break
            if k < K and not 0 <= jv < S:
                events.append({"event": "index outside [0, S)", "j": jv, "S": S})
                break
    row["events"] = events
    row["ok"] = not events
    return row


def states(S, bounded):
    if not bounded:
        pairs = [(0, S)]
    else:
        pairs = [(0, S), (0, 0), (S - 1, S), (0, S - 1), (S // 2, S), (S // 3, S // 2 + 1), (max(S - 256, 0), S),
                 (max(S - 257, 0), S - 1), (max(S - 2, 0), S - 1)]
    out = []
    for lo, hi in pairs:
        if 0 <= hi <= S and 0 <= lo and (lo <= hi - 1 or lo == 0):
            out.append((lo, hi))
    return sorted(set(out))


def proofs(p, loop, idx):
    decl = loop["decl"]
    env = {k: (v[0], v[1], "int") for k, v in DOMAIN.items()}
    iv = Iv(env)
    init = iv.conv(iv.ev(p["init"]), decl, f"assignment to {decl} j")
    b_max = INT_MAX
    jmax = max(init[1], b_max - 1 + NT)
    step_t = common(decl, "int")
    top = min(rng(decl)[1], rng(step_t)[1])
    rows = [{"proof": "P1 the start converts exactly into the counter type over the whole domain",
             "interval": [init[0], init[1]], "events": iv.events, "holds": not iv.events and init[0] >= 0},
            {"proof": "P2 the largest counter value computed (max(start), bound_max - 1 + nt) fits the counter and "
                      "step types", "value": jmax, "type_max": top, "holds": jmax <= top}]
    for name in ("cond", "mask"):
        if p.get(name) is None:
            continue
        iv2 = Iv(dict(env, j=(0, jmax, decl)))
        iv2.ev(p[name])
        rows.append({"proof": f"P3 every conversion in the {name} is exact for j in [0, {jmax}] over the domain",
                     "events": iv2.events, "holds": not iv2.events})
    rows.append({"proof": "P4 start and bounds are affine (with P1-P3 they evaluate exactly; the sample's states span "
                          "the affine space of (lo, hi, S, tid))", "holds": affine(p["init"]) and all(
                              affine(c["other"]) for nm in ("cond", "mask") for c in p.get(nm + "_comparisons", []))})
    return rows


def affine_rank(pts):
    m = [[1.0] + [float(x) for x in q] for q in pts]
    rank, cols = 0, len(m[0]) if m else 0
    for c in range(cols):
        piv = next((r for r in range(rank, len(m)) if abs(m[r][c]) > 1e-9), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        for r in range(len(m)):
            if r != rank and abs(m[r][c]) > 1e-9:
                f = m[r][c] / m[rank][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[rank])]
        rank += 1
    return rank


def run(src, tids=range(NT)):
    res = {"kernels": {}, "domain": {k: list(v) for k, v in DOMAIN.items()}, "S_sample": S_SAMPLE}
    for kernel in KERNELS:
        loops, masks = extract(src, kernel)
        kres = {"loops_found": len(loops), "masks_found": len(masks), "sites": []}
        if len(loops) != 6 or len(masks) != 1:
            kres["pass"] = False
            kres["why"] = "expected 6 loops and 1 store mask in the kernel"
            kres["loops"] = loops
            res["kernels"][kernel] = kres
            continue
        for idx, loop in enumerate(loops):
            mask = masks[0] if idx == MASK_LOOP else None
            p = prepared(loop, mask)
            site = {"site": f"{kernel}#{idx}", "line": loop["line"], "source_line": loop["source_line"],
                    "declared": loop["decl_text"], "init": loop["init"], "cond": loop["cond"],
                    "mask": mask["expr"] if mask else None, "mask_line": mask["line"] if mask else None,
                    "interval": list(INTERVALS[idx]), "markers": sorted(set(loop["markers"] + (mask["markers"]
                                                                                              if mask else [])))}
            if not p["ok"]:
                site.update({"parsed": False, "why": p["why"], "pass": False, "rows_failing": None})
                kres["sites"].append(site)
                continue
            bounded = INTERVALS[idx][0] == "lo" or idx == MASK_LOOP
            used = set()
            for e in [p["init"]] + [c["other"] for nm in ("cond", "mask") for c in p.get(nm + "_comparisons", [])]:
                ids(e, used)
            used = sorted(used & {"lo", "hi", "S", "tid"})
            rows, bad, pts = [], [], set()
            for S in S_SAMPLE:
                for lo, hi in states(S, bounded):
                    vals = {"lo": lo, "hi": hi, "0": 0, "S": S}
                    a, b = vals[INTERVALS[idx][0]], vals[INTERVALS[idx][1]]
                    st = [run_thread(p, loop, S, lo, hi, tid, a, b) for tid in tids]
                    for tid in (0, 2, NT - 1):
                        pts.add(tuple({"lo": lo, "hi": hi, "S": S, "tid": tid}[v] for v in used))
                    ok = all(r["ok"] for r in st)
                    summary = {"S": S, "lo": lo, "hi": hi, "interval": [a, b], "threads": len(st), "ok": ok,
                               "union_equals_interval": ok and len(st) == NT,
                               "max_counter": max(r["max_counter"] for r in st)}
                    if not ok:
                        summary["failing_threads"] = [r for r in st if not r["ok"]][:4]
                        bad.append(summary)
                    rows.append(summary)
            pr = proofs(p, loop, idx)
            rank = affine_rank(sorted(pts))
            site.update({"parsed": True, "states": len(rows), "rows": rows, "rows_failing": len(bad),
                         "failing": bad[:10], "proofs": pr, "variables": used, "sample_affine_rank": rank,
                         "sample_spans_affine_space": rank == len(used) + 1,
                         "pass": not bad and all(x["holds"] for x in pr) and rank == len(used) + 1})
            kres["sites"].append(site)
        kres["pass"] = all(s["pass"] for s in kres["sites"])
        res["kernels"][kernel] = kres
    res["pass"] = all(k["pass"] for k in res["kernels"].values())
    return res


def site(res, name):
    k, i = name.split("#")
    ks = res["kernels"][k]
    return next((s for s in ks.get("sites", []) if s["site"] == name), None)


def main():
    tree, out = sys.argv[1], sys.argv[2]
    src = open(os.path.join(tree, "src", "kernels.cu")).read()
    res = run(src)
    res["tree"] = os.path.abspath(tree)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for k, kr in res["kernels"].items():
        for s in kr.get("sites", []):
            print(s["site"], "PASS" if s["pass"] else "FAIL", s["declared"], "|", s["init"], "|", s["cond"], "|",
                  s.get("mask"), "states", s.get("states"), "failing", s.get("rows_failing"),
                  [x["holds"] for x in s.get("proofs", [])])
        if "why" in kr:
            print(k, "FAIL", kr["why"])
    print("pass", res["pass"])


if __name__ == "__main__":
    main()
