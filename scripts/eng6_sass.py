"""ENG6-F1 F10 receipt: global loads and atomics per embedding kernel in a built module's SASS (cuobjdump -sass).

  python3 -B -P scripts/eng6_sass.py <out.json> <arm> [<arm> ...]

For each arm (tensor_cuda/build-eng6/<arm>/module/<so>) and each embed_fwd_kernel / embed_bwd_kernel instantiation:
every LDG line, every ATOM/RED line, and the count of 64-bit global loads (the int64 index is the kernel's only 64-bit
global operand read outside the bad-index record).

Prior art: cuobjdump (NVIDIA CUDA binary utilities); no prior art known to me for the table itself.
"""
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def kernels(arm):
    mod = os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "module", SO)
    sass = subprocess.run(["/usr/local/cuda-12.6/bin/cuobjdump", "-sass", mod], capture_output=True, text=True, timeout=600).stdout
    lines = sass.splitlines()
    starts = [i for i, l in enumerate(lines) if "Function : " in l and re.search(r"embed_(fwd|bwd)_kernel", l)]
    res = {}
    for s in starts:
        e = s + 1
        while e < len(lines) and "Function : " not in lines[e]:
            e += 1
        name = re.search(r"(embed_(?:fwd|bwd)_kernelI\w+?E)", lines[s]).group(1)
        body = [l.strip() for l in lines[s:e]]
        ldg = [re.sub(r"\s*/\* 0x[0-9a-f]+ \*/", "", l) for l in body if re.search(r"\bLDG\.", l)]
        atom = [re.sub(r"\s*/\* 0x[0-9a-f]+ \*/", "", l) for l in body if re.search(r"\b(ATOM|ATOMG|RED)\.", l)]
        res[name] = {"ldg": ldg, "atomics": atom, "n_ldg": len(ldg),
                     "n_ldg_64_plain": sum(1 for l in ldg if re.search(r"LDG\.E\.64 ", l)),
                     "n_ldg_strong_sys": sum(1 for l in ldg if "STRONG.SYS" in l)}
    with open(mod, "rb") as f:
        return {"module": os.path.relpath(mod, ROOT), "module_sha256": hashlib.sha256(f.read()).hexdigest(),
                "kernels": res}


def main():
    out = {a: kernels(a) for a in sys.argv[2:]}
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for a, r in out.items():
        for k, v in sorted(r["kernels"].items()):
            print(a, k, "LDG", v["n_ldg"], "LDG.E.64 (plain)", v["n_ldg_64_plain"], "STRONG.SYS", v["n_ldg_strong_sys"],
                  "atomics", len(v["atomics"]))


if __name__ == "__main__":
    main()
