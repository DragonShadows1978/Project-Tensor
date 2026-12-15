"""ENG8H-F2 lint rows (GHG0 R2-11 reproduction, GHG1 R2-11 row, mHG7's killing row): constructed product trees under
/tmp/eng8hf2_lint/<case>/ (a copy of a tree's tensor_cuda/src and tensor_cuda/include with one edit), linted with
a given copy of the GH0 lint against Build B's tree (diff_lint).

Usage (worktree root): python3 -B -P scripts/eng8hf2_lint_rows.py <lint script> <tree root> <out.json> [--cases a,b]

Cases:
- stray_throw_backward: R2-11's input, a standalone `throw;` added just inside Tensor::backward() (autograd.cpp);
- allowlisted_throw_in_backward: a stray throw statement whose text is allowlisted for kernels.cu's
  require_cuda_storage, added just inside Tensor::backward() (autograd.cpp): allowed by text, not by file or function;
- allowlisted_line_count_exceeded: one more `todo.pop_back();` inside Tensor::backward_impl;
- control_unchanged: the tree as is.

Prior art: lint self-tests on constructed inputs (mutation-style negative tests; DeMillo, Lipton and Sayward, 1978).
No other prior art known to me.
"""
import importlib.util
import json
import os
import shutil
import sys

BASE = "/tmp/eng8hf1_src_B"
SCRATCH = "/tmp/eng8hf2_lint"


def edit_stray_throw(t):
    p = os.path.join(t, "tensor_cuda/src/autograd.cpp")
    s = open(p).read()
    old = "void Tensor::backward() {\n"
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, old + "  throw;\n"))


def edit_allowlisted_throw(t):
    p = os.path.join(t, "tensor_cuda/src/autograd.cpp")
    s = open(p).read()
    old = "void Tensor::backward() {\n"
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, old + '  throw HostStorageRefusal(std::string(primitive) + ": " + op.first + '
                                             '" must be a CUDA tensor (got host storage)");\n'))


def edit_count(t):
    p = os.path.join(t, "tensor_cuda/src/autograd.cpp")
    s = open(p).read()
    old = "      todo.pop_back();\n"
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, old + "      todo.pop_back();\n"))


CASES = {"stray_throw_backward": edit_stray_throw, "allowlisted_throw_in_backward": edit_allowlisted_throw,
         "allowlisted_line_count_exceeded": edit_count, "control_unchanged": None}


def main():
    lint_path, tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
    names = sys.argv[sys.argv.index("--cases") + 1].split(",") if "--cases" in sys.argv else list(CASES)
    spec = importlib.util.spec_from_file_location("eng8hf2_lint_under_test", lint_path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    tag = os.path.basename(tree.rstrip("/")) + "__" + os.path.basename(lint_path).replace(".py", "")
    res = {"lint": lint_path, "tree": tree, "base": BASE, "cases": {}}
    for n in names:
        dest = os.path.join(SCRATCH, tag, n)
        if os.path.exists(dest):
            raise SystemExit(f"{dest} exists")
        for sub in ("tensor_cuda/src", "tensor_cuda/include"):
            shutil.copytree(os.path.join(tree, sub), os.path.join(dest, sub))
        if CASES[n]:
            CASES[n](dest)
        diff = lint.diff_lint(dest, BASE)
        fails = [d for d in diff if d["class"].startswith("FAIL")]
        res["cases"][n] = {"tree": dest, "verdict": "FAIL" if fails else "PASS", "failures": fails,
                           "classes": sorted({d["class"] for d in diff})}
        print(n, res["cases"][n]["verdict"], json.dumps(fails)[:300])
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
