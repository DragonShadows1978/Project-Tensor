"""Verify the amendment's exports, finite host words and staged gate identities."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eng7_lines as reg


def generic_gemm(tree):
    text = (tree / "tensor_cuda/src/matmul.cu").read_bytes()
    start = text.index(b"NDArray matmul(const NDArray& a, const NDArray& b, float alpha, bool trans_b)")
    return hashlib.sha256(text[start:text.index(b"\n}", start) + 2]).hexdigest()


def main():
    builds = {arm: reg.check(arm) for arm in reg.ARMS}
    p = builds["P"]
    if any(reg.sha(reg.ROOT / path) != digest for path, digest in p["sources"].items()):
        raise ValueError("workspace differs from the gated P sources")
    code = {}
    for arm, build in builds.items():
        tree = Path(build["export"])
        diff = [path for path, digest in p["sources"].items() if build["sources"].get(path) != digest]
        if set(build["sources"]) != set(p["sources"]):
            raise ValueError("unequal source set")
        code[arm] = dict(files_checked=len(build["sources"]), module_sha256=build["module_sha256"],
                        patch_sha256=build["patch_sha256"], source_differences_from_P=diff,
                        generic_gemm_sha256=generic_gemm(tree))
    if len({v["generic_gemm_sha256"] for v in code.values()}) != 1:
        raise ValueError("generic GEMM body drift")
    r2m = json.loads((reg.ART / "r2/BUILD_M02.json").read_text())
    if r2m["sources"] != builds["M02"]["sources"]:
        raise ValueError("M02 differs from the original A02 bypass")
    generic = ("tensor_cuda/src/ops.cpp", "tensor_cuda/tensor_cuda/__init__.py")
    if any(build["sources"][path] != p["sources"][path] for build in builds.values() for path in generic):
        raise ValueError("generic Tensor matmul wrapper or backward drift")

    manifest = json.loads((reg.R / "GPU_LINES.json").read_text())
    staged = {row["line"]:row for row in manifest["lines"]}
    registered = reg.lines()
    if (list(registered) != list(staged) or len(staged) != len(manifest["lines"]) or
            list(staged)[0] != "eng7-positive_float32" or any(row["dry_run_exit"] != 78 for row in staged.values())):
        raise ValueError("invalid dry manifest")
    for key, desc in registered.items():
        if any(staged[key][k] != v for k,v in desc.items()):
            raise ValueError(key)
    a02 = json.loads((reg.R / "A02_HOST.json").read_text())
    finite = {}
    root = reg.TMP / "r3/a02_host"
    for key, result in a02["arms"]["P"]["lines"].items():
        for arm, exp in (("P", "NO_CONTENT_DIFFERENCE"), ("M02","BLOCKER")):
            k = "eng7-" + ("" if arm == "P" else "M02-") + key
            if staged[k]["expected"] != exp or a02["arms"][arm]["lines"][key]["verdict"] != exp:
                raise ValueError(k)
        files = {}
        for name in result["array_sha256"]:
            if name.startswith("suffix"):
                continue
            a,b = [np.load(root / arm / key / name, allow_pickle=False) for arm in ("B","P")]
            if np.all(a == a.flat[0]) or a.dtype != b.dtype or not np.array_equal(a,b):
                raise ValueError((key, name))
            files[name] = int(a.size)
        finite[key] = files
    source = {p:reg.sha(reg.ROOT / "scripts" / p) for p in ("eng7_lines.py", "eng7_step.py", "eng7_a02.py",
              "eng7_a04.py", "eng7_suite.py", "eng7_a02_cpu.py", "eng7_a04_cpu.py", "eng7_verify.py")}
    result = dict(builds=code, generic_tensor_wrapper_and_backward={path:p["sources"][path] for path in generic},
                  M02_sources_equal_r2_M02=True, P_matches_worktree=True, manifest_sha256=reg.sha(reg.R / "GPU_LINES.json"),
                  verified_dry_lines=len(staged), dry_by_kind=Counter(v["kind"] for v in staged.values()),
                  finite_host_B_P_word_counts=finite, harness_sha256=source)
    with (reg.R / "SOURCE_CHECKS.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print("Verified", len(code), "builds,", len(staged), "dry lines,", sum(sum(x.values()) for x in finite.values()), "paired finite host words")


if __name__ == "__main__":
    main()
