"""ENG8A-F5 R-M2 census: every read or write of grad mode or of a requires_grad flag in tensor_cuda/src/ and
tensor_cuda/include/ at Build J (the worktree), each hit classified by a rule keyed on file, line range and text; an
unclassified hit or a rule that matches nothing refuses the census. Build I's nan_to_num site is located in HEAD's
ops.cpp. Package hits (tensor_cuda/tensor_cuda/*.py) are listed separately: outside R-M2's root.

  python3 -B -P scripts/eng8af5_grad_census.py      -> artifacts/eng8a_f5/GRAD_MODE_CENSUS.json

Prior art: grep-based call-site censuses (ENG8A-F3/F4 CLEANUP_CENSUS, this repo). No other prior art known to me.
"""
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAT = re.compile(r"grad_enabled|requires_grad|NoGradGuard|GradGuard")
ROOTS = ("tensor_cuda/src", "tensor_cuda/include")
SPLIT = "split decision coupled to from_op's registration (R-M1 class)"
TWO = "two reads, path choice only: every state the registered closure captures is taken on the path that calls from_op"
GUARD = "single-read guard: inference-only refusal, the op registers no backward (Tensor::make(..., false) or in place)"
EXCL = "excluded by R-M2 (from_op or attach_vjp, the registration decision itself)"
RULES = [
    ("tensor_cuda/src/ops.cpp", "if (tc::grad_enabled())", GUARD, "unchanged"),
    ("tensor_cuda/src/ops.cpp", "is_grad_enabled", "comment, not a read", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "g_grad_enabled", "the global mode and its accessors (autograd.cpp:16-25)", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "bool grad_enabled() {", "the global mode and its accessors", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "void set_grad_enabled(bool e) {", "the global mode and its accessors", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "Tensor Tensor::make(NDArray data, bool requires_grad)", "leaf constructor: sets the flag", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "v->requires_grad = requires_grad;", "leaf constructor: sets the flag", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "if (grad_enabled())", EXCL + ": Tensor::from_op's one read", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "for (auto& p : parents) if (p.v && p.v->requires_grad) { req = true;", EXCL + ": from_op", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "v->requires_grad = req;", EXCL + ": from_op", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "if (p.v && p.v->requires_grad) v->parents.push_back", EXCL + ": from_op", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "value.requires_grad() ||", EXCL + ": attach_vjp's value check", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "state->active.push_back(input.requires_grad());", EXCL + ": attach_vjp", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "any_active |= input.requires_grad();", EXCL + ": attach_vjp", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "if (!grad_enabled() || !any_active) return value;", EXCL + ": attach_vjp (its state is "
     "attached only when from_op registered: `if (result.v->grad_fn) result.v->attached_vjp = ...`)", "unchanged"),
    ("tensor_cuda/src/autograd.cpp", "if (p && p->requires_grad && !visited.count(p))", "backward traversal (backward time)", "unchanged"),
    ("tensor_cuda/src/bwd_selftest.cpp", "SelfTestGradGuard", "self-test entry: sets and restores the mode, no decision", "unchanged"),
    ("tensor_cuda/src/bwd_selftest.cpp", "const bool previous = grad_enabled();", "self-test entry: sets and restores the mode", "unchanged"),
    ("tensor_cuda/src/bwd_selftest.cpp", ".requires_grad())", "self-test check of attach_vjp's result", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "bool requires_grad) {", "tensor_from_numpy argument (leaf flag)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "return Tensor::make(nd, requires_grad);", "tensor_from_numpy (leaf flag)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "any_req = any_req || t.requires_grad();", "checkpoint_py: " + TWO, "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "bool req = grad_enabled() && any_req;", "checkpoint_py: " + TWO, "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "NoGradGuard guard;", "checkpoint_py forward: fn runs under a set/restore guard, no decision", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "replay_inputs.push_back(Tensor::make(t.data(), t.requires_grad()));", "checkpoint backward closure (backward time)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "bool prev = grad_enabled();", "checkpoint backward closure (backward time)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "set_grad_enabled(true);", "checkpoint backward closure (backward time)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "set_grad_enabled(prev);", "checkpoint backward closure (backward time)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "if (inputs[i].requires_grad() && replay_inputs[i].grad().defined())", "checkpoint backward closure (backward time)", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", '.def_property("requires_grad",', "Python property accessor", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "return t.requires_grad();", "Python property accessor", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", "t.set_requires_grad(r);", "Python property accessor", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", 'py::arg("requires_grad") = false', "binding argument default", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", 'm.def("is_grad_enabled", &grad_enabled);', "module export of the mode", "unchanged"),
    ("tensor_cuda/src/bindings.cpp", 'm.def("set_grad_enabled", &set_grad_enabled);', "module export of the mode", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "bool requires_grad = false;", "Variable field", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "static Tensor make(NDArray data, bool requires_grad);", "declaration", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "bool requires_grad() const", "accessor", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "void set_requires_grad(bool r)", "accessor", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "// Global no_grad flag", "comment, not a read", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "bool grad_enabled();", "declaration", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "void set_grad_enabled(bool enabled);", "declaration", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "struct NoGradGuard {", "NoGradGuard: sets and restores the mode, no decision", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "NoGradGuard() : prev(grad_enabled())", "NoGradGuard: sets and restores the mode", "unchanged"),
    ("tensor_cuda/include/tc/autograd.h", "~NoGradGuard() { set_grad_enabled(prev); }", "NoGradGuard: sets and restores the mode", "unchanged"),
]


def enclosing(lines, i):
    for j in range(i, -1, -1):
        s = lines[j]
        if s and not s[0].isspace() and not s.startswith(("//", "}", "#", "{")) and "(" in s:
            names = re.findall(r"([A-Za-z_][A-Za-z0-9_:]*)\(", s)
            if names:
                return names[0] if names[0] not in ("std::tuple",) else names[-1]
    return None


def hits(text_of):
    out = []
    for rel, text in text_of.items():
        lines = text.splitlines()
        for i, line in enumerate(lines):
            if PAT.search(line):
                out.append({"file": rel, "line": i + 1, "text": line.strip(), "function": enclosing(lines, i)})
    return out


def main():
    files = subprocess.run(["git", "-C", ROOT, "ls-files", *ROOTS], capture_output=True, text=True,
                           check=True).stdout.split()
    text_of = {f: open(os.path.join(ROOT, f), errors="replace").read() for f in files}
    rows, used = [], set()
    for h in hits(text_of):
        match = [k for k, r in enumerate(RULES) if r[0] == h["file"] and r[1] in h["text"]]
        if len(match) != 1:
            raise SystemExit(f"REFUSED: {len(match)} rules for {h}")
        used.add(match[0])
        h.update({"class": RULES[match[0]][2], "status": RULES[match[0]][3]})
        rows.append(h)
    unused = [RULES[k][:2] for k in range(len(RULES)) if k not in used]
    if unused:
        raise SystemExit(f"REFUSED: rules matching nothing: {unused}")
    ops_i = subprocess.run(["git", "-C", ROOT, "show", "HEAD:tensor_cuda/src/ops.cpp"], capture_output=True, text=True,
                           check=True).stdout.splitlines()
    site_i = [i + 1 for i, l in enumerate(ops_i) if "if (tc::grad_enabled() && a.v && a.v->requires_grad) finite =" in l]
    ops_j = text_of["tensor_cuda/src/ops.cpp"].splitlines()
    j_lo = next(i for i, l in enumerate(ops_j) if l.startswith("Tensor nan_to_num("))
    j_hi = next(i for i in range(j_lo, len(ops_j)) if ops_j[i] == "}")
    j_reads = [r for r in rows if r["file"] == "tensor_cuda/src/ops.cpp" and j_lo < r["line"] <= j_hi + 1]
    pkg = subprocess.run(["git", "-C", ROOT, "ls-files", "tensor_cuda/tensor_cuda"], capture_output=True, text=True,
                         check=True).stdout.split()
    pkg_hits = []
    for f in pkg:
        if f.endswith(".py"):
            for i, line in enumerate(open(os.path.join(ROOT, f)).read().splitlines()):
                if "is_grad_enabled" in line:
                    pkg_hits.append({"file": f, "line": i + 1, "text": line.strip()})
    forward_splits = [{
        "op": "tc::ops::nan_to_num", "build_I_locator": f"tensor_cuda/src/ops.cpp:{site_i[0]} (HEAD = Build I)",
        "class": SPLIT, "status": "fixed this round (R-M1)",
        "build_J": f"tensor_cuda/src/ops.cpp:{j_lo + 1}-{j_hi + 1}: no grad-mode or requires_grad read inside "
                   f"nan_to_num ({len(j_reads)} hits); the mask follows `if (r.v->grad_fn)` after from_op",
        "build_J_hits_inside": j_reads}]
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    out = {"scope": "R-M2: forwards in tensor_cuda/src/ (and the headers in tensor_cuda/include/) that read grad_enabled() "
                    "or a parent's requires_grad themselves, besides from_op and attach_vjp, and couple that read to what "
                    "from_op registers",
           "method": "git ls-files of tensor_cuda/src and tensor_cuda/include at the worktree (Build J's sources); regex "
                     + PAT.pattern + "; every hit classified by exactly one rule; every rule used",
           "split_decisions": forward_splits,
           "split_decisions_fixed": ["tc::ops::nan_to_num"],
           "split_decisions_open": [],
           "checkpoint_note": ("bindings.cpp checkpoint_py reads requires_grad and grad mode (req) and then calls from_op, "
                               "which reads the mode again. The two reads only choose the path: when req is false fn runs "
                               "directly and from_op is not called; when req is true fn, inputs and revisions are taken "
                               "unconditionally before from_op, so a backward from_op registers always has its state. A "
                               "toggle between the reads gives either fn's own graph (off->on) or no backward (on->off). "
                               "Listed, unchanged."),
           "single_read_guards": sorted({(r["function"], r["line"]) for r in rows if r["class"] == GUARD}),
           "hit_counts_by_class": counts, "hits": rows,
           "outside_root_package_hits": {
               "note": ("tensor_cuda/tensor_cuda is outside R-M2's root (tensor_cuda/src/). functional.py:167 (_causal_pv) "
                        "and :194 (_pv_hiding) read is_grad_enabled() and weights.requires_grad to choose a gradient-routing "
                        "composition (weights.detach() slices / tc.where) before the native ops' from_op reads the mode "
                        "again; a native-thread toggle between them changes which rows route a gradient. Listed for the "
                        "lead; not changed (functional.py is not in this round's writable set)."),
               "hits": pkg_hits}}
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/GRAD_MODE_CENSUS.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(len(rows), "hits", counts, "nan_to_num I site", site_i, "J hits inside", len(j_reads), "package", len(pkg_hits))
    print("guards", out["single_read_guards"])


if __name__ == "__main__":
    main()
