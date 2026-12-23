"""ENG9-A lean pass: remove what/why comments from autograd.cpp/autograd.h and check the base parses the same without them.

  python3 -B -P scripts/eng9a_lean.py apply   rewrite the worktree files (comment removals only)
  python3 -B -P scripts/eng9a_lean.py check   base f934e7061 vs base-with-removals: comment-free token streams equal
                                              -> artifacts/eng9a/LEAN_PARSE_CHECK.json

Prior art: comment stripping by the compiler's own preprocessor (g++ -fpreprocessed -E); no other prior art known to me.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "f934e7061"
CPP = "tensor_cuda/src/autograd.cpp"
HDR = "tensor_cuda/include/tc/autograd.h"
REMOVALS = {
    CPP: [
        ("// autograd.cpp: Tensor construction and the reverse-mode backward engine.\n\n", ""),
        ("    // Checkpoint replay may traverse on the owning thread.\n", ""),
        ("// Compare half-open allocation ranges by subtraction to avoid end-address\n// overflow. No specific prior art known to me for this TensorCUDA check.\n",
         "// No specific prior art known to me for this TensorCUDA check.\n"),
        ("  NDArray gr = reduce_to(g, data.shape);  // handle broadcasting (no-op if equal)\n",
         "  NDArray gr = reduce_to(g, data.shape);\n"),
        ("        // Move the only callback owner into this invocation. Unwinding,\n        // including a stale save or a Python exception, releases it too.\n", ""),
        ("  // CPython GC must subtract precisely the reference owned by this node.\n  // A native alias or descendant may still execute it, so treat the edge\n  // as an external root until there is one owning wrapper.\n", ""),
        ("  // Post-order DFS over the dependency DAG (parents), iterative to avoid deep\n  // recursion. order ends with the root; we process it reversed (root first).\n", ""),
        ("  // Prior art: Abrahams (1998), exception safety. Preflight one-shot nodes\n  // before seeding, and roll back temporary gradients if execution throws.\n",
         "  // Prior art: Abrahams (1998), exception safety.\n"),
        ("      // Free the temporary after its last use. Leaves retain their gradients.\n", ""),
    ],
    HDR: [
        ("// autograd.h: reverse-mode automatic differentiation.\n//\n// Mirrors the reference Python design (each op output stores a `_backward`\n"
         "// closure and its parents), but with a cycle-free ownership model:\n//\n"
         "//   * A Variable owns its data/grad NDArrays, a list of parent Variables\n"
         "//     (shared_ptr, forming a DAG: outputs -> inputs), and a grad_fn closure.\n"
         "//   * grad_fn takes the output gradient as an argument (it does NOT capture the\n"
         "//     output Variable), so closures only ever capture inputs / saved tensors.\n"
         "//     That keeps the graph an acyclic shared_ptr DAG with no leaks.\n"
         "//   * Tensor is a thin value-semantics handle around shared_ptr<Variable>.\n\n", ""),
        ("  // Render-only derived state.  Entries are level-specific so an A/B switch\n"
         "  // does not rebuild either field; Storage::revision invalidates both after a\n"
         "  // source mutation.  Mutable because terrain_render is logically const with\n"
         "  // respect to the material tensor's public value.\n", ""),
        ("  // accessors\n", ""),
        ("// Global no_grad flag (mirrors is_grad_enabled / no_grad).\n", ""),
    ],
}


def strip(text):
    p = subprocess.run(["g++", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++", "-"], input=text.encode(),
                       capture_output=True, check=True)
    return re.sub(r"\s+", " ", p.stdout.decode()).strip()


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
        a, b = strip(base), strip(lean)
        rows[path] = {"base_sha256": hashlib.sha256(base.encode()).hexdigest(),
                      "lean_base_sha256": hashlib.sha256(lean.encode()).hexdigest(),
                      "comment_free_tokens_equal": a == b, "removals": len(REMOVALS[path]),
                      "base_lines": base.count("\n"), "lean_base_lines": lean.count("\n"),
                      "stripped_sha256": hashlib.sha256(a.encode()).hexdigest()}
    out = {"method": __doc__, "base": BASE, "files": rows, "verdict": "PASS" if all(r["comment_free_tokens_equal"]
                                                                                    for r in rows.values()) else "FAIL"}
    json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a/LEAN_PARSE_CHECK.json"), "w"), indent=1)
    print(json.dumps({k: v["comment_free_tokens_equal"] for k, v in rows.items()}), out["verdict"])


if __name__ == "__main__":
    main()
