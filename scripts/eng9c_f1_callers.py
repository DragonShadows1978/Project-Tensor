"""ENG9C-F1 operand census: every caller of apa_selective_train and bp_kernel_2_set_variant, with the variant it sets and D's effect."""
# Prior art: none known to me (a grep listing with a hand classification of each hit).
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERN = r"apa_selective_train|bp_kernel_2_set_variant"
CONSUMERS = ["/mnt/ForgeRealm/Project-Voice/engine", "/mnt/ForgeRealm/GRAPA-Native-LLM", "/mnt/ForgeRealm/GraftRepository/core"]
SKIP = ["WorkTree", "Fork", "artifacts", ".git", "__pycache__", "logs"]
EFFECT = {
    "tensor_cuda/tests/test_apa_value_dim.py:58": "forward and backward with q, k, v active and no write in between: no "
                                                  "slot differs from its recorded revision on C or D; outcome unchanged",
    "tests/test_bp_kernel_2.py:144": "source-text pin of the default from_op call against a stored baseline; the "
                                      "module is skipped on B and C; pins no refusal",
    "tests/test_bp_kernel_3.py:118": "source-text pin of the default from_op call against a stored baseline; fails "
                                      "on B and C (baseline/kernels.cu absent from the tree); pins no refusal",
    "tensor_cuda/tests/test_eng9c_saved_revision.py": "this round's file: the variant rows build with f (R-C2); the new "
                                                      "GCF1 rows fail on C where the order says D changes the outcome",
}


def grep(root, extra):
    p = subprocess.run(["grep", "-rnE", PATTERN, *extra, root], capture_output=True, text=True, timeout=600)
    return p.returncode, [line.split(":", 2) for line in p.stdout.splitlines()]


def main():
    tests, product = [], []
    for sub in ("tensor_cuda/tests", "tc_signal/tests", "tests"):
        rc, hits = grep(os.path.join(ROOT, sub), ["--include=*.py"])
        for path, num, text in hits:
            rel = os.path.relpath(path, ROOT)
            effect = EFFECT.get(f"{rel}:{num}") or EFFECT.get(rel)
            tests.append({"hit": f"{rel}:{num}", "effect_of_D": effect, "pins_a_refusal_D_removes": False if effect else None})
    for sub in ("tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tc_signal/src", "tc_signal/tc_signal"):
        rc, hits = grep(os.path.join(ROOT, sub), ["--exclude=*.so", "--exclude-dir=__pycache__"])
        product += [f"{os.path.relpath(p, ROOT)}:{n}" for p, n, _ in hits]
    consumers = {}
    for root in CONSUMERS:
        rc, hits = grep(root, ["--include=*.py"] + [f"--exclude-dir={d}" for d in SKIP])
        rows = []
        for path, num, text in hits:
            m = re.search(r"bp_kernel_2_set_variant\(\s*['\"](\w+)['\"]", text)
            role = "test" if "/tests/" in path else "script" if "/scripts/" in path else "product"
            rows.append({"at": f"{path}:{num}", "role": role,
                         "kind": "sets a variant" if "bp_kernel_2_set_variant" in text else "names apa_selective_train",
                         "variant_literal": m.group(1) if m else None})
        lits = sorted({r["variant_literal"] for r in rows if r["variant_literal"]})
        consumers[root] = {"grep_exit": rc, "hits": len(rows), "per_role": {
            r: sum(x["role"] == r for x in rows) for r in ("product", "script", "test")}, "variant_literals": lits, "rows": rows}
    res = {"pattern": PATTERN, "consumer_exclude_dirs": SKIP, "tests": tests, "product_hits": product, "consumers": consumers,
           "unclassified_tests": [t["hit"] for t in tests if not t["effect_of_D"]]}
    res["verdict"] = "PASS" if not res["unclassified_tests"] else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng9c_f1/OPERAND_CENSUS.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(res["verdict"], "tests", [t["hit"] for t in tests], "unclassified", res["unclassified_tests"])
    print({k: (v["hits"], v["per_role"], v["variant_literals"]) for k, v in consumers.items()})
    print([r["at"] for v in consumers.values() for r in v["rows"] if r["role"] == "product"])


if __name__ == "__main__":
    main()
