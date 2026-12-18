"""ENG8A-F5 GM5 source-map comparison: Build J's receipted source map against Build I's, the hooked copies' and the mutant's,
the worktree's engine sources against Build J's map, and the hook's absence from Build J (its sources and its module
bytes) with its presence in the hooked and mutant modules as the control. Modules are read from the packages the rows ran
(each sha256-checked against its build receipt).

  python3 -B -P scripts/eng8af5_source_map.py      -> artifacts/eng8a_f5/SOURCE_MAP_COMPARE.json

Prior art: content-hash manifests (reproducible-builds practice); ENG8A-F4's build receipts (this repo). No other prior art
known to me.
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = {"I": "artifacts/eng8a_f4/build/BUILD_I.json", "J": "artifacts/eng8a_f5/build/BUILD_J.json",
       "I_hooked": "artifacts/eng8a_f5/repro/build/BUILD_I_hooked.json",
       "J_hooked": "artifacts/eng8a_f5/repro/build/BUILD_J_hooked.json", "mM1": "artifacts/eng8a_f5/mutants/build/BUILD_mM1.json"}
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
MOD = {"I": os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg/tensor_cuda", SO),
       "J": os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg/tensor_cuda", SO),
       "I_hooked": "/tmp/eng8af5_repro/I_hooked/pkg/tensor_cuda/" + SO, "J_hooked": "/tmp/eng8af5_repro/J_hooked/pkg/tensor_cuda/" + SO,
       "mM1": "/tmp/eng8af5_mut/mM1/pkg/tensor_cuda/" + SO}
NEEDLES = (b"ENG8AF5_HOOK", b"eng8af5_hook", b"ENG8_MUTANT_LINE mM1")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def diff(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def main():
    r = {k: json.load(open(os.path.join(ROOT, v))) for k, v in REC.items()}
    for k, v in r.items():
        assert sha(MOD[k]) == v["module_sha256"], k
    work = {k: sha(os.path.join(ROOT, k)) for k in r["J"]["sources"] if os.path.exists(os.path.join(ROOT, k))}
    j_src = os.path.join(r["J"]["source_tree"], "src", "ops.cpp")
    text = open(os.path.join(ROOT, "tensor_cuda/src/ops.cpp"), "rb").read() + open(j_src, "rb").read()
    blob = {k: open(MOD[k], "rb").read() for k in r}
    out = {
        "modules": {k: {"module_sha256": v["module_sha256"], "source_map_sha256": v["source_map_sha256"],
                        "receipt": REC[k], "package_module": MOD[k]} for k, v in r.items()},
        "J_vs_I_files_differing": diff(r["J"]["sources"], r["I"]["sources"]),
        "J_hooked_vs_J_files_differing": diff(r["J_hooked"]["sources"], r["J"]["sources"]),
        "I_hooked_vs_I_files_differing": diff(r["I_hooked"]["sources"], r["I"]["sources"]),
        "mM1_vs_J_files_differing": diff(r["mM1"]["sources"], r["J"]["sources"]),
        "worktree_vs_J_map": {"files": len(work), "differing": diff(work, r["J"]["sources"])},
        "hook_in_J_sources": {n.decode(): n.lower() in text.lower() for n in NEEDLES[:2]},
        "needles_in_module_bytes": {k: {n.decode(): n in b for n in NEEDLES} for k, b in blob.items()},
    }
    ok = (out["J_vs_I_files_differing"] == ["tensor_cuda/src/ops.cpp"]
          and out["J_hooked_vs_J_files_differing"] == ["tensor_cuda/src/ops.cpp"]
          and out["I_hooked_vs_I_files_differing"] == ["tensor_cuda/src/ops.cpp"]
          and out["mM1_vs_J_files_differing"] == ["tensor_cuda/src/ops.cpp"]
          and not out["worktree_vs_J_map"]["differing"] and len(work) == len(r["J"]["sources"])
          and not any(out["hook_in_J_sources"].values())
          and not any(out["needles_in_module_bytes"]["J"].values())
          and all(out["needles_in_module_bytes"][k]["ENG8AF5_HOOK"] for k in ("I_hooked", "J_hooked", "mM1"))
          and out["needles_in_module_bytes"]["mM1"]["ENG8_MUTANT_LINE mM1"])
    out["verdict"] = "PASS" if ok else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/SOURCE_MAP_COMPARE.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "modules"}, indent=1))


if __name__ == "__main__":
    main()
