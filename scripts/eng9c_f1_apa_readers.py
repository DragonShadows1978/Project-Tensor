"""ENG9C-F1 APA reader census: per bp_kernel_2 variant, the storages each backward kernel reads and the gradient each read feeds."""
# Prior art: forward taint propagation over structured code (Denning and Denning, 1977, information-flow certification;
# reaching definitions, Aho, Sethi and Ullman, 1986), applied here to C++ text; dV = P^T dO is the standard attention
# backward (Dao et al., FlashAttention, 2022, as the kernels cite it). No other prior art known to me.
import copy
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng9c_f1_census import match, split_args, strip_comments  # noqa: E402

CANON = {"dout": "dO", "thr_in": "thr"}
OUT_ARG = {"scores": 2, "outer": 3, "wmma::fill_fragment": 0, "wmma::store_matrix_sync": 0,
           "wmma::load_matrix_sync": 0, "wmma::mma_sync": 0}
OVERWRITES = {"wmma::fill_fragment", "wmma::store_matrix_sync"}
DECL = re.compile(r"(?:(?:__shared__|__align__\(\d+\)|const|constexpr)\s+)*(?:unsigned|float|int64_t|int|bool|T|BF|CF|AF|BR|BC)"
                  r"(?:\s*(\*)\s*|\s+)(?=[A-Za-z_])")
SLOT = {"q": "input 0", "k": "input 1", "kq": "aux kq", "v": "input 2", "out": "output"}
TERMS = {"dq": ("dQ", 0), "dk": ("dK", 1), "dv": ("dV", 2)}
OPS, CU = "tensor_cuda/src/ops.cpp", "tensor_cuda/src/kernels.cu"


class Kernel:
    def __init__(self, text, raw, name, env, namespace=None):
        base = text.index("namespace " + namespace + " {\nusing") if namespace else 0
        m = re.compile(r"__global__ void " + name + r"\s*\(").search(text, base)
        self.s, self.env, self.name = text, env, name
        self.head_line = raw.count("\n", 0, m.start()) + 1
        close = match(text, m.end() - 1, "(", ")")
        self.state = {}
        for p in split_args(text[m.end():close]):
            p = p.split("=")[0].strip()
            pn = re.search(r"(\w+)$", p).group(1)
            self.state[pn] = {"ptr": "*" in p, "alias": {CANON.get(pn, pn)} if "*" in p else set(), "taint": set()}
        self.sinks = {}
        brace = text.index("{", close)
        self.body = self.parse(brace + 1, match(text, brace, "{", "}"))
        self.run(self.body, self.state, set())

    def line(self, pos):
        return self.s.count("\n", 0, pos) + 1

    def parse(self, i, end):
        nodes = []
        while True:
            while i < end and (self.s[i].isspace() or self.s[i] == ";"):
                i += 1
            if i >= end:
                return nodes
            node, i = self.one(i, end)
            nodes.append(node)

    def one(self, i, end):
        s = self.s
        while s[i].isspace():
            i += 1
        if s[i] == "#":
            return ("nop",), s.index("\n", i)
        if s[i] == "{":
            j = match(s, i, "{", "}")
            return ("block", self.parse(i + 1, j)), j + 1
        m = re.compile(r"if\s*(constexpr)?\s*\(").match(s, i)
        if m:
            j = match(s, m.end() - 1, "(", ")")
            then, k = self.one(j + 1, end)
            m2 = re.compile(r"\s*else\b").match(s, k)
            other = ("nop",)
            if m2:
                other, k = self.one(m2.end(), end)
            return ("if", bool(m.group(1)), (m.end(), j), then, other), k
        m = re.compile(r"for\s*\(").match(s, i)
        if m:
            j = match(s, m.end() - 1, "(", ")")
            a = s.index(";", m.end())
            b = s.index(";", a + 1)
            body, k = self.one(j + 1, end)
            return ("for", (m.end(), a), (a + 1, b), body), k
        j, depth = i, 0
        while s[j] != ";" or depth:
            depth += s[j] in "([{"
            depth -= s[j] in ")]}"
            j += 1
        return ("stmt", (i, j)), j + 1

    def choose(self, a, b):
        t = self.s[a:b]

        def pick(m):
            keep, drop = (m.group(2), m.group(3)) if self.env[m.group(1)] else (m.group(3), m.group(2))
            i = m.group(0).index(keep, len(m.group(1)) + 1) if keep != drop else 0
            return " " * i + keep + " " * (len(m.group(0)) - i - len(keep))
        return re.sub(r"\b(KEY|DENSE|WRITE_KV)\s*\?\s*(\w+)\s*:\s*(\w+)(?=\s*[,)])", pick, t)

    def reads(self, text, pos, state):
        out = set()
        for m in re.finditer(r"(?<![\w.])(?<!::)[A-Za-z_]\w*", text):
            v = state.get(m.group(0))
            if not v:
                continue
            if v["ptr"]:
                out |= {(p, self.line(pos + m.start())) for p in v["alias"]}
            else:
                out |= v["taint"]
        return out

    def aliases(self, text, state):
        return {p for m in re.finditer(r"[A-Za-z_]\w*", text) if (v := state.get(m.group(0))) and v["ptr"]
                for p in v["alias"]}

    def write(self, name, taint, state, strong):
        v = state[name]
        if v["ptr"]:
            for p in v["alias"]:
                self.sinks.setdefault(p, set()).update(taint)
        else:
            v["taint"] = set(taint) if strong else v["taint"] | taint

    def stmt(self, a, b, state, ctx):
        text = self.choose(a, b)
        m = DECL.match(text)
        if m:
            off = m.end()
            for part in split_args(text[m.end():]):
                pos = a + text.index(part, off)
                off = text.index(part, off) + len(part)
                pm = re.match(r"(\w+)((?:\[[^\]]*\])*)\s*(?:=(.*))?$", part, re.S)
                name, rhs = pm.group(1), pm.group(3) or ""
                rpos = pos + (pm.start(3) if pm.group(3) else 0)
                if m.group(1):
                    state[name] = {"ptr": True, "alias": self.aliases(rhs, state), "taint": set()}
                else:
                    state[name] = {"ptr": False, "alias": set(), "taint": self.reads(rhs, rpos, state) | ctx}
            return
        m = re.match(r"([\w:]+)(?:<\w+>)?\s*\(", text)
        if m and m.group(1) in OUT_ARG:
            args = split_args(text[m.end():match(text, m.end() - 1, "(", ")")])
            k = OUT_ARG[m.group(1)]
            target = re.match(r"\w+", args[k]).group(0)
            taint, off = set(ctx), m.end()
            for i, arg in enumerate(args):
                p = text.index(arg, off)
                off = p + len(arg)
                if i != k:
                    taint |= self.reads(arg, a + p, state)
            return self.write(target, taint, state, m.group(1) in OVERWRITES)
        if m and m.group(1) in ("atomicAdd", "st"):
            args = split_args(text[m.end():match(text, m.end() - 1, "(", ")")])
            target = re.match(r"&?(\w+)", args[0]).group(1)
            last = args[-1]
            return self.write(target, self.reads(last, a + text.rindex(last), state) | ctx, state, False)
        if m and m.group(1) == "__syncthreads":
            return
        m = re.match(r"\(?\s*(\w+)\s*\)?\s*((?:\[.*?\])*)\s*([+*]?=)(?!=)(.*)$", text, re.S)
        if not m or m.group(1) not in state:
            raise SystemExit(f"{self.name}:{self.line(a)}: statement not understood: {text!r}")
        taint = self.reads(m.group(4), a + m.start(4), state) | self.reads(m.group(2), a + m.start(2), state) | ctx
        self.write(m.group(1), taint, state, m.group(3) == "=" and not m.group(2))

    def run(self, nodes, state, ctx):
        for n in nodes if isinstance(nodes, list) else [nodes]:
            if n[0] == "stmt":
                self.stmt(*n[1], state, ctx)
            elif n[0] == "block":
                self.scoped(n[1], state, ctx)
            elif n[0] == "if":
                cond = self.s[n[2][0]:n[2][1]].strip()
                if n[1]:
                    val = self.env[cond.lstrip("!")] != cond.startswith("!")
                    self.scoped(n[3] if val else n[4], state, ctx)
                    continue
                c = ctx | self.reads(cond, n[2][0], state)
                other = copy.deepcopy(state)
                self.scoped(n[3], state, c)
                if n[3][0] == "stmt" and re.match(r"wmma::store_matrix_sync\(scratch\+col,", self.s[n[3][1][0]:n[3][1][1]]) \
                        and re.fullmatch(r"col<V?D", cond):
                    continue
                self.scoped(n[4], other, c)
                self.join(state, other)
            elif n[0] == "for":
                inner = dict(state)
                self.stmt(*n[1], inner, ctx)
                if re.fullmatch(r"\s*int (\w+)=0;\1<[1-9]\d*", self.s[n[1][0]:n[2][1]]):
                    self.scoped(n[3], inner, ctx)
                while True:
                    before = copy.deepcopy(inner)
                    self.scoped(n[3], inner, ctx | self.reads(self.s[n[2][0]:n[2][1]], n[2][0], inner))
                    self.join(inner, before)
                    if inner == before:
                        break

    def scoped(self, nodes, state, ctx):
        inner = dict(state)
        self.run(nodes, inner, ctx)

    @staticmethod
    def join(state, other):
        for k in state:
            if k in other:
                state[k]["taint"] |= other[k]["taint"]


def where(text, token, path, start=0):
    i = text.find(token, start)
    if i < 0:
        raise SystemExit(f"{path}: token not found: {token}")
    return f"{path}:{text.count(chr(10), 0, i) + 1}"


def census(cu_raw, ops_raw):
    cu, ops = strip_comments(cu_raw), strip_comments(ops_raw)
    setter = ops[ops.index("void bp_kernel_2_set_variant"):]
    accepted = re.findall(r'v!="(\w+)"', setter[:setter.index("throw")])
    dispatch = {
        "a": (ops, OPS, "auto d = tc::apa_selective_bwd(qd, kd, kqd, vd, g, lse, thr,", [("apa_selective_bwd_kernel", {}, None)]),
        "b": (cu, CU, 'if (variant=="b") launch(tag, std::true_type{}, std::false_type{});',
              [("apa_selective_bwd_bk1_kernel", {"WRITE_KV": True, "OUTPUT_DOT": False}, None)]),
        "d": (cu, CU, "else launch(tag, std::true_type{}, std::true_type{});",
              [("apa_selective_bwd_bk1_kernel", {"WRITE_KV": True, "OUTPUT_DOT": True}, None)]),
        "f": (cu, CU, 'if (variant=="f") launch(tag,std::true_type{});',
              [("apa_selective_bwd_bk1_kernel", {"WRITE_KV": False, "OUTPUT_DOT": True}, None),
               ("apa_selective_bwd_bk2_kv_kernel", {}, None)]),
        "f_pass_a": (cu, CU, "else launch(tag,std::false_type{});",
                     [("apa_selective_bwd_bk1_kernel", {"WRITE_KV": False, "OUTPUT_DOT": False}, None),
                      ("apa_selective_bwd_bk2_kv_kernel", {}, None)]),
        "g1": (cu, CU, 'if(variant=="g1") launch(std::false_type{}); else launch(std::true_type{});',
               [("backward", {"KEY": False, "DENSE": False}, "bk3"), ("backward", {"KEY": True, "DENSE": False}, "bk3")]),
        "g2": (cu, CU, 'if(variant=="g1") launch(std::false_type{}); else launch(std::true_type{});',
               [("backward", {"KEY": False, "DENSE": True}, "bk3"), ("backward", {"KEY": True, "DENSE": True}, "bk3")]),
    }
    if sorted(accepted) != sorted(dispatch):
        raise SystemExit(f"accepted variants {accepted} differ from the dispatch table {sorted(dispatch)}")
    res = {}
    for var in accepted:
        text, path, token, kernels = dispatch[var]
        feeds = {t: {} for t in TERMS}
        rowdot, launched = set(), []
        for name, env, ns in kernels:
            k = Kernel(cu, cu_raw, name, env, ns)
            launched.append({"kernel": (ns + "::" if ns else "") + name, "template": env, "at": f"{CU}:{k.head_line}"})
            rowdot |= {(p, ln) for p, ln in k.sinks.get("saved_rowdot", set())}
            for t in TERMS:
                got = k.sinks.get(t, set())
                if any(p == "rowdot" for p, _ in got):
                    got = {x for x in got if x[0] != "rowdot"} | rowdot
                for p, ln in got:
                    feeds[t].setdefault(p, set()).add(ln)
        reads = {}
        for s in SLOT:
            terms = {TERMS[t][0]: [f"{CU}:{ln}" for ln in sorted(feeds[t][s])] for t in TERMS if s in feeds[t]}
            reads[s] = terms
        res[var] = {
            "dispatch": where(text, token, path), "kernels": launched,
            "storages_read": {s + ("d" if s != "out" else ""): t for s, t in reads.items() if t},
            "fresh_or_upstream_inputs": {TERMS[t][0]: sorted(p for p in feeds[t] if p not in SLOT) for t in TERMS},
            "declares": {SLOT[s]: sorted(TERMS[t][1] for t in TERMS if TERMS[t][0] in terms)
                         for s, terms in reads.items() if terms},
            "reads_out": bool(reads["out"])}
    return accepted, res


PLANTS = {
    "bk1_dV_scaled_by_dov": ("if constexpr (WRITE_KV) atomicAdd(&dvj[d], p * dOsh[d]);",
                             "if constexpr (WRITE_KV) atomicAdd(&dvj[d], p * dOsh[d] * dov);", ["b", "d"], {"v"}),
    "a_dV_uses_dscore": ("atomicAdd(&dvj[d], (T)(p * dOsh[d]));", "atomicAdd(&dvj[d], (T)(dscore * dOsh[d]));", ["a"], {"v"}),
    "kv_dV_uses_ds": ("av[d]+=prob*ld<T>(doi,d);", "av[d]+=ds*ld<T>(doi,d);", ["f"], {"v", "out"}),
    "g_dV_uses_bulkds": ("if(col<VD) outer(prob,dos,col,accumv[n]);", "if(col<VD) outer(bulkds,dos,col,accumv[n]);",
                         ["g1", "g2"], {"v", "out"}),
}


def main():
    tree, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    cu_raw = open(os.path.join(tree, "src/kernels.cu")).read()
    ops_raw = open(os.path.join(tree, "src/ops.cpp")).read()
    accepted, res = census(cu_raw, ops_raw)
    plants = {}
    for name, (old, new, variants, want) in PLANTS.items():
        if cu_raw.count(old) != 1:
            raise SystemExit(f"plant target not found once: {old}")
        _, r = census(cu_raw.replace(old, new), ops_raw)
        got = {v: sorted(s for s, terms in r[v]["storages_read"].items() if "dV" in terms) for v in variants}
        plants[name] = {"variants": variants, "want_dV_reads": sorted(want), "dV_reads": got,
                        "ok": all({s if s == "out" else s[:-1] for s in g} >= want for g in got.values())}
    rec = {"written_before": "any product edit of ENG9C-F1 (ops.cpp sha256 below is Build C's)",
           "method": __doc__, "sources": {"src/kernels.cu": hashlib.sha256(cu_raw.encode()).hexdigest(),
                                          "src/ops.cpp": hashlib.sha256(ops_raw.encode()).hexdigest()},
           "accepted_variants_at": where(strip_comments(ops_raw), 'if (v!="a"', OPS), "accepted_variants": accepted,
           "assumption": "in bk3::backward, 'if(col<D|VD) store_matrix_sync(scratch+col,...)' over n=0..1 is taken as a full "
                         "overwrite of the scratch columns the next loop reads: col is a multiple of 16 below 128 over "
                         "the four warps and two fragments, so every column d below D (accum) or VD (accumv) lies in a "
                         "stored 16-column block, and the next loop reads only d below D (dq, dk) or VD (dv)",
           "not_caller_writable": "lse and thr are allocated by the forward and never returned; dO is the upstream gradient",
           "variants": res, "planted_defects": plants,
           "dV_reads_vd_or_out_in_some_variant": sorted(v for v, r in res.items() for s in ("vd", "out")
                                                        if "dV" in r["storages_read"].get(s, {}))}
    rec["verdict"] = "PASS" if all(p["ok"] for p in plants.values()) else "FAIL"
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    for v, r in res.items():
        print(v, r["dispatch"], r["declares"], {s: {t: [x.split(":")[1] for x in l] for t, l in d.items()}
                                                for s, d in r["storages_read"].items()})
    print(json.dumps(plants), rec["dV_reads_vd_or_out_in_some_variant"], rec["verdict"])


if __name__ == "__main__":
    main()
