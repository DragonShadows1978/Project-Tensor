"""ENG8H-F3 lint rows (GHH0 R3-06 reproduction, GHH1 R-HH6 row, mHH3's killing row): the GH0 lint's diff parser on
constructed unified-diff texts, and the lint's diff check on constructed product trees under /tmp/eng8hf3_lint/<tag>/<case>/
(a copy of a tree's tensor_cuda/src and tensor_cuda/include with one edit) against Build B's tree.

Usage (worktree root): python3 -B -P scripts/eng8hf3_lint_rows.py <lint script> <tree root> <out.json> [--cases a,b]
       [--set f2]   (--set f2: scripts/eng8hf2_lint_rows.py's four tree cases, GHG1's R2-11 rows, instead of these)

Parser cases (added_lines_with_lines, and the removed-line list diff_lint uses):
- p_added_pp_column0: R3-06's hunk, an added line whose text is `++v->data.offset;` (diff line `+++v->data.offset;`);
- p_added_pp_indented: the indented control;
- p_headers_then_pp: a diff -U0 text with its `---`/`+++` file headers, one changed line, and an added `++i;` line;
- p_removed_mm_column0: a removed line whose text is `--i;` (diff line `---i;`) after the file headers.
Tree cases (diff_lint):
- t_pp_column0_backward: R3-06's input, an unindented `++v->data.offset;` added just inside Tensor::backward();
- t_control_unchanged: the tree as is.

Prior art: lint self-tests on constructed inputs (mutation-style negative tests; DeMillo, Lipton and Sayward, 1978);
the unified diff format's hunk header line counts (GNU diffutils). No other prior art known to me.
"""
import importlib.util
import json
import os
import shutil
import sys

BASE = "/tmp/eng8hf1_src_B"
SCRATCH = "/tmp/eng8hf3_lint"
HEADERS = "--- a/tensor_cuda/src/autograd.cpp\n+++ b/tensor_cuda/src/autograd.cpp\n"
PARSER = {
    "p_added_pp_column0": ("added", "@@ -201,0 +202 @@\n+++v->data.offset;\n", [[202, "++v->data.offset;"]]),
    "p_added_pp_indented": ("added", "@@ -201,0 +202 @@\n+  ++v->data.offset;\n", [[202, "  ++v->data.offset;"]]),
    "p_headers_then_pp": ("added", HEADERS + "@@ -10 +10,2 @@\n-  x = 1;\n+  x = 2;\n+++i;\n",
                          [[10, "  x = 2;"], [11, "++i;"]]),
    "p_removed_mm_column0": ("removed", HEADERS + "@@ -5 +4,0 @@\n---i;\n", ["--i;"]),
}


def g_removed(diff_text):
    return [l[1:] for l in diff_text.splitlines() if l.startswith("-") and not l.startswith("---")]


def edit_pp(t):
    p = os.path.join(t, "tensor_cuda/src/autograd.cpp")
    s = open(p).read()
    old = "void Tensor::backward() {\n"
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, old + "++v->data.offset;\n"))


TREES = {"t_pp_column0_backward": edit_pp, "t_control_unchanged": None}


def main():
    lint_path, tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    if "--set" in sys.argv and sys.argv[sys.argv.index("--set") + 1] == "f2":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import eng8hf2_lint_rows as f2l
        PARSER.clear()
        TREES.clear()
        TREES.update(f2l.CASES)
    names = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else list(PARSER) + list(TREES)
    spec = importlib.util.spec_from_file_location("eng8hf3_lint_under_test", lint_path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    tag = (os.path.basename(tree.rstrip("/")) + "__" + os.path.basename(os.path.dirname(lint_path)) + "_" +
           os.path.basename(lint_path).replace(".py", ""))
    if "--set" in sys.argv:
        tag += "__" + sys.argv[sys.argv.index("--set") + 1]
    res = {"lint": lint_path, "tree": tree, "base": BASE, "cases": {}}
    for n in names:
        if n in PARSER:
            kind, text, want = PARSER[n]
            if kind == "added":
                got = [list(x) for x in lint.added_lines_with_lines(text)]
            else:
                fn = getattr(lint, "removed_lines", None)
                got = list(fn(text)) if fn else g_removed(text)
            res["cases"][n] = {"kind": kind, "diff_text": text, "expected": want, "observed": got,
                               "parser": "removed_lines" if kind == "removed" and hasattr(lint, "removed_lines")
                               else ("diff_lint's inline removed-line rule" if kind == "removed"
                                     else "added_lines_with_lines"),
                               "verdict": "PASS" if got == want else "FAIL"}
            print(n, res["cases"][n]["verdict"], got)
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
        res["cases"][n] = {"tree": dest, "verdict": "FAIL" if fails else "PASS", "failures": fails,
                           "classes": sorted({d["class"] for d in diff})}
        print(n, res["cases"][n]["verdict"], json.dumps(fails)[:300])
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
