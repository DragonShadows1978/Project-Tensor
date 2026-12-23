"""ENG9A-F1 R-F7 lean pass: apply the comment removals, or check base parses the same with and without them."""
# Prior art: comment stripping by the compiler's own preprocessor (g++ -fpreprocessed -E) and Python's tokenize and
# ast modules; scripts/eng9a_lean.py (this repo). No other prior art known to me.
import ast
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "d2c43534d"
HDR = "tensor_cuda/include/tc/autograd.h"
TST = "tensor_cuda/tests/test_eng9a_autograd_state.py"
OLD_DOC = '''"""ENG9-A rows: an operand receives a gradient only if its edge was active at the forward and it requires grad at backward;
grad mode is per thread and starts enabled on every thread.

Stand-in rows run each case in a child interpreter on this package with the GPU hidden and tests/support/eng8h_fakert.c
preloaded; ENG9A_ROW_RECORD_DIR, when set, receives each row as <row>.json with the child's ENG9A_MUTANT_LINE markers.
GPU-lane rows run the frozen cases in this process with a visible GPU and check the trained siblings' values.

Prior art: LD_PRELOAD interposition (this repo's ENG8 stand-in); barrier-forced thread interleavings (ordinary practice;
CHESS, Musuvathi et al., 2008, is related and not used; unverified -- lead to check).
"""
'''
NEW_DOC = '''"""ENG9-A rows: gradients of frozen and flipped operands, and per-thread grad mode."""
# Prior art: LD_PRELOAD interposition (this repo's ENG8 stand-in); barrier-forced thread interleavings (ordinary practice;
# CHESS, Musuvathi et al., 2008, is related and not used; unverified -- lead to check).
'''
REMOVALS = {
    HDR: [
        ("// grad_fn receives the gradient flowing into this node's output.\n", ""),
        ("// Undefined NDArrays represent frozen slots and structural zeros.\n", ""),
        ("  NDArray grad;                 // accumulated; undefined until first contribution\n", "  NDArray grad;\n"),
        ("  GradFn grad_fn;               // null for leaves\n", "  GradFn grad_fn;\n"),
        ("  std::vector<VarPtr> parents;  // inputs that this node depends on\n", "  std::vector<VarPtr> parents;\n"),
        ("  void accumulate_grad(const NDArray& g);  // grad += unbroadcast(g, data.shape)\n",
         "  void accumulate_grad(const NDArray& g);\n"),
        ("  // Build an op output with its backward closure and parents.\n", ""),
        ("  // Borrowed GC edge, available only when this wrapper owns the native node.\n", ""),
        ("  void backward();                 // seed grad = ones, run engine\n", "  void backward();\n"),
    ],
    TST: [(OLD_DOC, NEW_DOC)],
}


def strip_cpp(text):
    p = subprocess.run(["g++", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++", "-"], input=text.encode(),
                       capture_output=True, check=True)
    return re.sub(r"\s+", " ", p.stdout.decode()).strip()


def strip_py(text):
    tree = ast.parse(text)
    doc = ast.get_docstring(tree, clean=False)
    if doc is not None:
        tree.body = tree.body[1:]
    toks = [t.string for t in tokenize.generate_tokens(io.StringIO(ast.unparse(tree) + "\n").readline)
            if t.type not in (tokenize.COMMENT, tokenize.NL)]
    return " ".join(toks), doc


def removed(path, text):
    for old, new in REMOVALS[path]:
        if text.count(old) != 1:
            raise SystemExit(f"{path}: removal not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def main():
    if sys.argv[1] == "apply":
        for path in REMOVALS:
            full = os.path.join(ROOT, path)
            text = open(full).read()
            open(full, "w").write(removed(path, text))
        print("applied")
        return
    rows = {}
    for path in REMOVALS:
        base = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, check=True).stdout.decode()
        lean = removed(path, base)
        if path.endswith(".py"):
            (a, da), (b, db) = strip_py(base), strip_py(lean)
            extra = {"docstring_lines_base": da.count("\n") + 1, "docstring_lines_lean": db.count("\n") + 1,
                     "prior_art_kept": all(s in lean for s in ("LD_PRELOAD interposition", "CHESS, Musuvathi"))}
        else:
            a, b = strip_cpp(base), strip_cpp(lean)
            extra = {"prior_art_lines_base": sum("Prior art" in l for l in base.splitlines()),
                     "prior_art_lines_lean": sum("Prior art" in l for l in lean.splitlines()),
                     "order_tags_kept": lean.count("ENG8H-F3 R-HH2") == base.count("ENG8H-F3 R-HH2")}
        rows[path] = {"base_sha256": hashlib.sha256(base.encode()).hexdigest(),
                      "lean_base_sha256": hashlib.sha256(lean.encode()).hexdigest(),
                      "comment_free_tokens_equal": a == b, "removals": len(REMOVALS[path]),
                      "base_lines": base.count("\n"), "lean_base_lines": lean.count("\n"),
                      "stripped_sha256": hashlib.sha256(a.encode()).hexdigest(), **extra}
    ok = all(r["comment_free_tokens_equal"] for r in rows.values()) and rows[TST]["prior_art_kept"] \
        and rows[TST]["docstring_lines_lean"] == 1 and rows[HDR]["order_tags_kept"] \
        and rows[HDR]["prior_art_lines_lean"] == rows[HDR]["prior_art_lines_base"]
    out = {"method": "C++: g++ -fpreprocessed -dD -E -P token stream; Python: ast without the module docstring, "
                     "unparsed and tokenized without comments", "base": BASE, "files": rows,
           "verdict": "PASS" if ok else "FAIL"}
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a_f1"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a_f1/GF5_LEAN_CHECK.json"), "w"), indent=1)
    print(json.dumps({k: v["comment_free_tokens_equal"] for k, v in rows.items()}), out["verdict"])


if __name__ == "__main__":
    main()
