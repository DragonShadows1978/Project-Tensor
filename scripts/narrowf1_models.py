"""NARROW-F1 F2: CPU arithmetic models of the gather midpoint (R-F2), the blend column loops (R-F3) and the int4/intn
tile counters (R-F4), evaluated from a tree's kernels.cu text with C's integer rules.

  python3 -B -P scripts/narrowf1_models.py <tensor_cuda tree> <out.json>

Each site is found by text match inside its kernel and must match (a missing or extra match is a row failure). The
matched expressions are parsed and evaluated with C's types (int, unsigned int, int64_t; the usual arithmetic
conversions; truncating division; arithmetic right shift); every signed result outside its type, every unsigned wrap
and every out-of-range conversion is an event. A row is in range when its evaluation has no event. Reference: exact
integer arithmetic (L69, the int64 reference model). Sample: 2^31 - 1, 2^31 - 2, INT_MAX - 255, INT_MAX - 16 and
REV1B's operands. Each row records the matched source line, so a mutant's marker comment is visible in its row.
NARROW-F2 R-G3: each blend loop's start and bound are parsed from the source and evaluated (an unknown identifier is a
FAIL); every index must lie in [0, S), and per state the union over the block's 256 threads must equal the loop's
registered interval (BLEND_INTERVALS). R-G4: the gather's two update expressions are parsed from the source and
evaluated; every probe must stay in [0, nb), converge within nb.bit_length() steps (the binary-search bound) and end at
the search's expected index, on three paths (all boundaries below x, none, and a split) and nb in {1, 2, 3} as well.
Prior art: C17 6.3.1.8 usual arithmetic conversions and 6.5 signed overflow; CERT C INT32-C; Bloch (2006) for the
midpoint; no prior art known to me for the evaluator itself.
"""
import json
import os
import re
import sys

INT_MAX = (1 << 31) - 1
SAMPLE = [INT_MAX, INT_MAX - 1, INT_MAX - 255, INT_MAX - 16]
RANGE = {"int": (-(1 << 31), INT_MAX), "unsigned": (0, (1 << 32) - 1), "int64_t": (-(1 << 63), (1 << 63) - 1)}
WIDTH = {"int": 32, "unsigned": 32, "int64_t": 64}
BLOCK = 256
TILE_THREADS = 16


class Val:
    __slots__ = ("v", "t")

    def __init__(self, v, t):
        self.v, self.t = v, t


def wrap(v, t):
    w = WIDTH[t]
    m = v % (1 << w)
    return m - (1 << w) if t != "unsigned" and m >= 1 << (w - 1) else m


class Evaluator:
    TOK = re.compile(r"\s*(?:(\d+)|([A-Za-z_][\w.]*)|(>>|<<|[-+*/%&|()]))")

    def __init__(self, env):
        self.env, self.events = env, []

    def tokens(self, s):
        out, i = [], 0
        s = s.strip()
        while i < len(s):
            m = self.TOK.match(s, i)
            if not m or m.end() == i:
                raise ValueError(f"cannot tokenize {s!r} at {i}")
            out.append(m.group(1) or m.group(2) or m.group(3))
            i = m.end()
        return out

    def eval(self, expr):
        self.t, self.i = self.tokens(expr), 0
        v = self.parse(0)
        if self.i != len(self.t):
            raise ValueError(f"trailing tokens in {expr!r}")
        return v

    LEVELS = [("|",), ("&",), (">>", "<<"), ("+", "-"), ("*", "/", "%")]

    def parse(self, lvl):
        if lvl == len(self.LEVELS):
            return self.unary()
        left = self.parse(lvl + 1)
        while self.i < len(self.t) and self.t[self.i] in self.LEVELS[lvl]:
            op = self.t[self.i]
            self.i += 1
            left = self.binop(op, left, self.parse(lvl + 1))
        return left

    def unary(self):
        tok = self.t[self.i]
        if tok == "(" and self.i + 2 < len(self.t) and self.t[self.i + 1] in RANGE and self.t[self.i + 2] == ")":
            t = self.t[self.i + 1]
            self.i += 3
            return self.convert(self.unary(), t, "cast")
        if tok == "(":
            self.i += 1
            v = self.parse(0)
            assert self.t[self.i] == ")"
            self.i += 1
            return v
        if tok == "-":
            self.i += 1
            v = self.unary()
            return self.result(-v.v, v.t, "unary -")
        self.i += 1
        if tok.isdigit():
            return Val(int(tok), "int")
        if tok not in self.env:
            raise KeyError(f"unknown identifier {tok}")
        return self.env[tok]

    def common(self, a, b):
        if "int64_t" in (a, b):
            return "int64_t"
        return "unsigned" if "unsigned" in (a, b) else "int"

    def convert(self, x, t, why):
        lo, hi = RANGE[t]
        if not lo <= x.v <= hi:
            self.events.append({"event": "out-of-range conversion" if t != "unsigned" else "unsigned wrap",
                                "where": why, "value": x.v, "to": t, "result": wrap(x.v, t)})
            return Val(wrap(x.v, t), t)
        return Val(x.v, t)

    def result(self, r, t, op):
        lo, hi = RANGE[t]
        if not lo <= r <= hi:
            self.events.append({"event": "signed overflow" if t != "unsigned" else "unsigned wrap", "where": op,
                                "exact": r, "type": t, "wrapped": wrap(r, t)})
            return Val(wrap(r, t), t)
        return Val(r, t)

    def binop(self, op, a, b):
        if op in (">>", "<<"):
            t = a.t
            r = a.v >> b.v if op == ">>" else a.v << b.v
            return self.result(r, t, op)
        t = self.common(a.t, b.t)
        a, b = self.convert(a, t, "operand of " + op), self.convert(b, t, "operand of " + op)
        if op == "+":
            r = a.v + b.v
        elif op == "-":
            r = a.v - b.v
        elif op == "*":
            r = a.v * b.v
        elif op in ("/", "%"):
            q = abs(a.v) // abs(b.v) * (1 if (a.v >= 0) == (b.v >= 0) else -1)
            r = q if op == "/" else a.v - q * b.v
        elif op == "&":
            r = a.v & b.v
        else:
            r = a.v | b.v
        return self.result(r, t, op)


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


def line_of(src, pos):
    n = src.count("\n", 0, pos)
    return n + 1, src.split("\n")[n]


def find(src, kernel, rx, want):
    a, b = kernel_body(src, kernel)
    ms = list(re.finditer(rx, src[a:b]))
    out = []
    for m in ms:
        ln, text = line_of(src, a + m.start())
        out.append({"m": m, "line": ln, "source_line": text.strip()})
    return out, len(ms) == want


def gather_rows(src):
    hits, ok = find(src, "apa_qg_kernel", r"\bint lo = 0, hi = nb;", 1)
    mids, ok2 = find(src, "apa_qg_kernel", r"\bint mid = ([^;]+);", 1)
    upd, ok3 = find(src, "apa_qg_kernel", r"if \(ld<T>\(boundaries, mid\) < x\) lo = ([^;]+); else hi = ([^;]+);", 1)
    rows = []
    if not (ok and ok2 and ok3):
        return [{"site": "apa_qg_kernel:mid", "match_ok": False, "matches": [h["line"] for h in mids + upd],
                 "in_range": False, "events": [{"event": "target expression not matched"}]}]
    expr, ln, text = mids[0]["m"].group(1), mids[0]["line"], mids[0]["source_line"]
    lo_expr, hi_expr = upd[0]["m"].group(1), upd[0]["m"].group(2)
    cases = [(nb, path) for nb in SAMPLE + [1610612736, 1, 2, 3] for path in ("right", "left", "split")]
    for nb, path in cases:
        target = {"right": nb, "left": 0, "split": nb // 3 + 1}[path]
        cap = nb.bit_length()
        lo, hi, events, steps, first = 0, nb, [], 0, None
        identical, probes_ok = True, True
        while lo < hi and steps <= cap:
            ev = Evaluator({"lo": Val(lo, "int"), "hi": Val(hi, "int")})
            mid = ev.convert(ev.eval(expr), "int", "assignment to int mid")
            ref = (lo + hi) // 2
            if ev.events:
                events.extend(dict(e, lo=lo, hi=hi, step=steps) for e in ev.events)
                first = first or {"lo": lo, "hi": hi, "sum": lo + hi, "mid_evaluated": mid.v, "reference": ref}
                break
            identical &= mid.v == ref
            probes_ok &= 0 <= mid.v < nb
            if not 0 <= mid.v < nb:
                events.append({"event": "probe outside [0, nb)", "mid": mid.v, "nb": nb, "step": steps})
                break
            inc = Evaluator({"mid": mid, "lo": Val(lo, "int"), "hi": Val(hi, "int")})
            if mid.v < target:
                lo = inc.convert(inc.eval(lo_expr), "int", "lo = " + lo_expr).v
            else:
                hi = inc.convert(inc.eval(hi_expr), "int", "hi = " + hi_expr).v
            events.extend(inc.events)
            steps += 1
        converged = lo >= hi and steps <= cap
        if not events and not converged:
            events.append({"event": "search does not converge within the step cap", "cap": cap, "lo": lo, "hi": hi})
        if not events and lo != target:
            events.append({"event": "search ends at the wrong index", "lo": lo, "expected": target})
        rows.append({"site": "apa_qg_kernel:mid", "match_ok": True, "line": ln, "source_line": text,
                     "update_line": upd[0]["source_line"], "expression": expr, "update_lo": lo_expr,
                     "update_hi": hi_expr, "nb": nb, "path": path, "expected_index": target, "final_lo": lo,
                     "step_cap": cap, "rev1b_operand": nb == 1610612736 and path != "split", "steps": steps,
                     "events": events, "first_overflow": first, "converged": converged,
                     "equals_reference_where_defined": identical,
                     "in_range": not events and identical and probes_ok and converged and lo == target})
    return rows


BLEND_LOOP = r"for \((int|int64_t|unsigned) j = ([^;]+); j < ([^;]+); j \+= nt\)"
BLEND_INTERVALS = [("lo", "hi"), ("0", "S"), ("lo", "hi"), ("0", "S"), ("0", "S"), ("0", "S")]
# NARROW-F3 A1-1
REV2_SUBS_U = {
    "gm4_blend_lo_minus_tid": ("for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {\n      float a = "
                               "fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;",
                               "for (unsigned j = (unsigned)lo - tid; j < (unsigned)hi; j += nt) {  // NARROWF2 gm4\n"
                               "      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;"),
    "gm5_blend_bound_lo": ("for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {\n      float a = "
                           "fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;",
                           "for (unsigned j = (unsigned)lo + tid; j < (unsigned)lo; j += nt) {  // NARROWF2 gm5\n"
                           "      float a = fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;"),
}


def eval_or_none(expr, env):
    ev = Evaluator(dict(env))
    try:
        v = ev.eval(expr)
    except (KeyError, ValueError, IndexError, AssertionError) as e:
        return None, [{"event": "expression not understood", "expression": expr, "error": str(e)}]
    return v, ev.events


def interval_row(kernel, idx, h, decl, init, bound, S, lo, hi):
    a, b = {"lo": lo, "hi": hi, "0": 0, "S": S}[BLEND_INTERVALS[idx][0]], \
        {"lo": lo, "hi": hi, "0": 0, "S": S}[BLEND_INTERVALS[idx][1]]
    env = {"lo": Val(lo, "int"), "hi": Val(hi, "int"), "S": Val(S, "int"), "nt": Val(BLOCK, "int")}
    events = []
    bv, bev = eval_or_none(bound, env)
    events += bev
    starts = []
    for tid in range(BLOCK):
        ev = Evaluator(dict(env, tid=Val(tid, "int")))
        try:
            j0 = ev.convert(ev.eval(init), decl, f"assignment to {decl} j").v
        except (KeyError, ValueError, IndexError, AssertionError) as e:
            events.append({"event": "expression not understood", "expression": init, "error": str(e)})
            break
        events += ev.events
        starts.append(j0)
    lo_seen = hi_seen = None
    if not events and bv is not None:
        bnd = bv.v
        for tid, j0 in enumerate(starts):
            if j0 >= bnd:
                continue
            jl = j0 + (bnd - 1 - j0) // BLOCK * BLOCK
            lo_seen = j0 if lo_seen is None else min(lo_seen, j0)
            hi_seen = jl if hi_seen is None else max(hi_seen, jl)
            if j0 < 0 or jl >= S:
                events.append({"event": "index outside [0, S)", "tid": tid, "j_first": j0, "j_last": jl, "S": S})
                break
        if not events:
            first_by_res = {}
            for j0 in starts:
                if j0 < bnd:
                    first_by_res[j0 % BLOCK] = min(first_by_res.get(j0 % BLOCK, j0), j0)
            covered = bnd == b and all(j0 >= a for j0 in starts if j0 < bnd) and all(
                first_by_res.get(x % BLOCK, b) <= x for x in range(a, min(b, a + BLOCK)))
            if not covered:
                events.append({"event": "loop interval differs from the registered interval", "expected": [a, b],
                               "bound_evaluated": bnd, "min_start": min(starts), "max_start": max(starts)})
    return {"site": f"{kernel}#{idx}", "match_ok": True, "kind": "interval", "line": h["line"],
            "source_line": h["source_line"], "declared": decl, "init": init, "bound": bound, "S": S, "hi": hi,
            "lo": lo, "expected_interval": [a, b], "index_min": lo_seen, "index_max": hi_seen,
            "rev1b_operand": False, "events": events, "in_range": not events}


def blend_rows(src, kernel):
    hits, ok = find(src, kernel, BLEND_LOOP, 6)
    if not ok:
        return [{"site": f"{kernel}#all", "match_ok": False, "matches": [h["line"] for h in hits],
                 "in_range": False, "events": [{"event": "target expression match count != 6"}]}]
    rows = []
    for idx, h in enumerate(hits):
        decl, init, bound = h["m"].group(1), h["m"].group(2), h["m"].group(3)
        states = []
        for S in SAMPLE:
            if bound == "hi":
                for lo, tid in ((S - 1, 2), (S - 1, BLOCK - 1), (0, BLOCK - 1)):
                    states.append((S, S, lo, tid, S == INT_MAX and lo == S - 1 and tid == 2))
            else:
                for tid in (0, BLOCK - 1):
                    states.append((S, S, 0, tid, S == INT_MAX and tid == 0))
        for S, hi, lo, tid, rev in states:
            env = {"lo": Val(lo, "int"), "hi": Val(hi, "int"), "S": Val(S, "int"), "tid": Val(tid, "int"),
                   "nt": Val(BLOCK, "int")}
            ev = Evaluator(env)
            j0 = ev.convert(ev.eval(init), decl, f"assignment to {decl} j")
            bv, bev = eval_or_none(bound, env)
            events = list(ev.events) + bev
            bnd = bv.v if bv is not None else None
            jlast = None
            if not events and j0.v < bnd:
                jlast = j0.v + (bnd - 1 - j0.v) // BLOCK * BLOCK
                if j0.v < 0 or jlast >= S:
                    events.append({"event": "index outside [0, S)", "j_first": j0.v, "j_last": jlast, "S": S})
                inc = Evaluator({"j": Val(jlast, decl), "nt": Val(BLOCK, "int")})
                nxt = inc.convert(inc.eval("j + nt"), decl, f"j += nt in {decl}")
                events.extend(inc.events)
                if not inc.events and nxt.v < bnd:
                    events.append({"event": "loop does not terminate at the bound", "next": nxt.v})
            rows.append({"site": f"{kernel}#{idx}", "match_ok": True, "line": h["line"], "source_line": h["source_line"],
                         "declared": decl, "init": init, "bound": bound, "S": S, "hi": hi, "lo": lo, "tid": tid,
                         "rev1b_operand": rev, "j_first": j0.v, "j_last": jlast, "events": events,
                         "in_range": not events})
        for S in SAMPLE:
            for lo, hi in ((S - 1, S), (0, S), (0, S // 2), (S // 3, S // 2 + 1), (S, S)):
                rows.append(interval_row(kernel, idx, h, decl, init, bound, S, lo, hi))
    return rows


def tile_rows(src, kernel, rev1b_K, info_only=False):
    tile = int(re.search(r"#define TC_I4_TILE (\d+)", src).group(1))
    loop, ok1 = find(src, kernel, r"for \((int|int64_t) k0 = 0; k0 < K; k0 \+= TC_I4_TILE\)", 1)
    kx, ok2 = find(src, kernel, r"\bint kx = ([^;]+);", 1)
    kw, ok3 = find(src, kernel, r"\bint kw = ([^;]+);", 1)
    if not (ok1 and ok2 and ok3):
        return [{"site": f"{kernel}:k0", "match_ok": False, "in_range": False, "info_only": info_only,
                 "events": [{"event": "target expression not matched"}]}]
    decl = loop[0]["m"].group(1)
    rows = []
    for K in SAMPLE + [rev1b_K]:
        k0last = (K - 1) // tile * tile
        inc = Evaluator({"k0": Val(k0last, decl), "TC_I4_TILE": Val(tile, "int")})
        nxt = inc.convert(inc.eval("k0 + TC_I4_TILE"), decl, f"k0 += TC_I4_TILE in {decl}")
        ev = list(inc.events)
        if not inc.events and nxt.v < K:
            ev.append({"event": "loop does not terminate at K", "next": nxt.v})
        rows.append({"site": f"{kernel}:k0", "match_ok": True, "line": loop[0]["line"],
                     "source_line": loop[0]["source_line"], "declared": decl, "K": K, "k0_last": k0last,
                     "rev1b_operand": K == rev1b_K, "events": ev, "in_range": not ev, "info_only": info_only})
        for name, h, thr in (("kx", kx[0], "threadIdx.x"), ("kw", kw[0], "threadIdx.y")):
            e = Evaluator({"k0": Val(k0last, decl), thr: Val(tile - 1, "unsigned")})
            v = e.convert(e.eval(h["m"].group(1)), "int", f"assignment to int {name}")
            ok = not e.events and v.v == k0last + tile - 1
            rows.append({"site": f"{kernel}:{name}", "match_ok": True, "line": h["line"],
                         "source_line": h["source_line"], "expression": h["m"].group(1), "K": K, "k0": k0last,
                         "value": v.v, "reference": k0last + tile - 1, "rev1b_operand": K == rev1b_K,
                         "events": e.events, "in_range": ok, "info_only": info_only})
    return rows


def run(src):
    rows = gather_rows(src)
    for k in ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel"):
        rows += blend_rows(src, k)
    rows += tile_rows(src, "int4_gemm_fused_kernel", 2147483646)
    rows += tile_rows(src, "intn_gemm_fused_kernel", 2147483647)
    rows += tile_rows(src, "mxfp4_gemm_kernel", 2147483616, info_only=True)
    return rows


def summary(rows):
    gated = [r for r in rows if not r.get("info_only")]
    sites = {}
    for r in gated:
        s = sites.setdefault(r["site"], {"rows": 0, "out_of_range": 0, "rev1b_out_of_range": 0, "match_ok": True,
                                         "source_line": r.get("source_line")})
        s["rows"] += 1
        s["out_of_range"] += not r["in_range"]
        s["rev1b_out_of_range"] += bool(r.get("rev1b_operand")) and not r["in_range"]
        s["match_ok"] &= r["match_ok"]
    return sites


def main():
    tree, out = sys.argv[1], sys.argv[2]
    src = open(os.path.join(tree, "src", "kernels.cu")).read()
    rows = run(src)
    sites = summary(rows)
    res = {"tree": os.path.abspath(tree), "sample": SAMPLE, "rows": rows, "sites": sites,
           "all_gated_in_range": all(r["in_range"] for r in rows if not r.get("info_only")),
           "every_overflow_site_has_rev1b_overflow": all(s["rev1b_out_of_range"] > 0 for k, s in sites.items()
                                                         if not k.endswith((":kx", ":kw")))}
    json.dump(res, open(out, "w"), indent=1)
    for k, s in sites.items():
        print(k, s)
    print("all_gated_in_range", res["all_gated_in_range"], "every_overflow_site_has_rev1b_overflow",
          res["every_overflow_site_has_rev1b_overflow"])


if __name__ == "__main__":
    main()
