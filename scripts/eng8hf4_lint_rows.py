"""ENG8H-F4 lint rows (GHI0 R4-04 reproduction, GHI1's lint rows, mHI2's killing row): the GH0 lint's diff parser on
constructed unified-diff texts whose lines carry a line-break character other than LF, and the lint's diff check on
constructed product trees under /tmp/eng8hf4_lint/<tag>/<case>/ (a copy of a tree's tensor_cuda/src and
tensor_cuda/include with one edit) against Build B's tree.

Usage (worktree root): python3 -B -P scripts/eng8hf4_lint_rows.py <lint script> <tree root> <out.json> [--cases a,b]

Parser cases: for each separator X in str.splitlines' line-boundary set other than LF (FF, VT, CR, FS, GS, RS, NEL,
LS, PS): a hunk of two added lines whose first line ends with X followed by the text of a hunk header
("@@ -0,0 +0,0 @@"), and (FF only) the same for two removed lines. GNU diff counts these as two lines; the expected
parse is the two lines, the first keeping X and the header text. Controls: ENG8H-F3's four R-HH6 parser cases.
Tree cases (diff_lint): REV4's R4-04 input (two lines inserted at the top of Tensor::backward(): a tagged guard whose
comment carries X and a hunk-header text, then an unguarded `++v->data.offset;`) for X in FF, VT, CR, LS; the same
two lines without X (REV4's control); ENG8H-F3's t_pp_column0_backward; and the tree as is.

Prior art: Python's str.splitlines line-boundary set (Python docs, "str.splitlines") against str.split("\\n");
the unified diff format's hunk header line counts (GNU diffutils); lint self-tests on constructed inputs
(mutation-style negative tests; DeMillo, Lipton and Sayward, 1978). No other prior art known to me.
"""
import importlib.util
import json
import os
import shutil
import sys

BASE = "/tmp/eng8hf1_src_B"
SCRATCH = "/tmp/eng8hf4_lint"
GUARD = '  require_cuda_storage("x", {}); // ENG8H-F1 R-HF1'
INC = "  ++v->data.offset;"
SEPS = {"ff": "\x0c", "vt": "\x0b", "cr": "\r", "fs": "\x1c", "gs": "\x1d", "rs": "\x1e", "nel": "\x85",
        "ls": " ", "ps": " "}
HDR = "@@ -0,0 +0,0 @@"
HEADERS = "--- a/tensor_cuda/src/autograd.cpp\n+++ b/tensor_cuda/src/autograd.cpp\n"
PARSER = {}
for _k, _x in SEPS.items():
    PARSER[f"p_{_k}_added"] = ("added", f"@@ -1,0 +2,2 @@\n+{GUARD}{_x}{HDR}\n+{INC}\n",
                               [[2, GUARD + _x + HDR], [3, INC]])
PARSER["p_ff_removed"] = ("removed", f"@@ -2,2 +1,0 @@\n-{GUARD}\x0c{HDR}\n-{INC}\n", [GUARD + "\x0c" + HDR, INC])
PARSER.update({
    "p_added_pp_column0": ("added", "@@ -201,0 +202 @@\n+++v->data.offset;\n", [[202, "++v->data.offset;"]]),
    "p_added_pp_indented": ("added", "@@ -201,0 +202 @@\n+  ++v->data.offset;\n", [[202, "  ++v->data.offset;"]]),
    "p_headers_then_pp": ("added", HEADERS + "@@ -10 +10,2 @@\n-  x = 1;\n+  x = 2;\n+++i;\n",
                          [[10, "  x = 2;"], [11, "++i;"]]),
    "p_removed_mm_column0": ("removed", HEADERS + "@@ -5 +4,0 @@\n---i;\n", ["--i;"]),
})


def insert_backward(text):
    def edit(t):
        p = os.path.join(t, "tensor_cuda/src/autograd.cpp")
        s = open(p, newline="").read()
        old = "void Tensor::backward() {\n"
        assert s.count(old) == 1
        open(p, "w", newline="").write(s.replace(old, old + text))
    return edit


TREES = {f"t_{k}_comment_backward": insert_backward(f"{GUARD}{SEPS[k]}{HDR}\n{INC}\n") for k in ("ff", "vt", "cr", "ls")}
TREES["t_no_separator_control"] = insert_backward(f"{GUARD}\n{INC}\n")
TREES["t_pp_column0_backward"] = insert_backward("++v->data.offset;\n")
TREES["t_control_unchanged"] = None


def main():
    lint_path, tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    names = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else list(PARSER) + list(TREES)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    spec = importlib.util.spec_from_file_location("eng8hf4_lint_under_test", lint_path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    tag = (os.path.basename(tree.rstrip("/")) + "__" + os.path.basename(os.path.dirname(lint_path)) + "_" +
           os.path.basename(lint_path).replace(".py", ""))
    res = {"lint": lint_path, "tree": tree, "base": BASE, "cases": {}}
    for n in names:
        if n in PARSER:
            kind, text, want = PARSER[n]
            got = ([list(x) for x in lint.added_lines_with_lines(text)] if kind == "added"
                   else list(lint.removed_lines(text)))
            res["cases"][n] = {"kind": kind, "diff_text": text, "expected": want, "observed": got,
                               "verdict": "PASS" if got == want else "FAIL"}
            print(n, res["cases"][n]["verdict"], repr(got)[:160])
            continue
        dest = os.path.join(SCRATCH, tag, n)
        if os.path.exists(dest):
            raise SystemExit(f"{dest} exists")
        for sub in ("tensor_cuda/src", "tensor_cuda/include"):
            shutil.copytree(os.path.join(tree, sub), os.path.join(dest, sub))
        if TREES[n]:
            TREES[n](dest)
        diff = lint.diff_lint(dest, BASE)
        fails = [d for d in diff if d["class"].startswith("FAIL")]
        bw = [d for d in diff if d.get("function") == "Tensor::backward"]
        res["cases"][n] = {"tree": dest, "verdict": "FAIL" if fails else "PASS", "failures": fails,
                           "backward_lines": bw, "classes": sorted({d["class"] for d in diff})}
        print(n, res["cases"][n]["verdict"], repr(fails)[:220])
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
