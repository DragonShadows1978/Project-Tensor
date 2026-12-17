"""NARROW-F2 K4 (copy of scripts/narrowf1_sass.py, literals changed): per-function SASS of two modules (cuobjdump -sass),
compared text for text after normalising build-keyed internal names.

  python3 -B -P scripts/narrowf2_sass.py <module A> <module B> <out.json>

Functions are keyed by their mangled name (demangled with c++filt for the report); a function's text is its SASS lines
after the "Function :" header. nvcc's build-keyed tag in internal-linkage names (`__nv_static_NN__<8 hex>_`,
`_GLOBAL__N__<8 hex>_`, and `_cu_<8 hex>_<digits>` where nvcc keys it per build) is replaced by KEY in names and text (L09); every other token is compared. Reported: functions only in A or only in B, and functions whose SASS differs.
Prior art: cuobjdump (NVIDIA CUDA Toolkit); per-function SASS comparison as in this repo's ENG rounds (R9). No other
prior art known to me.
"""
import hashlib
import json
import re
import subprocess
import sys

KEYED = re.compile(r"(__nv_static_\d+__|_GLOBAL__N__)[0-9a-f]{8}_")
KEYED2 = re.compile(r"(_cu_)[0-9a-f]{8}_\d+")

CUOBJDUMP = "/usr/local/cuda-12.6/bin/cuobjdump"


def functions(module):
    out = subprocess.run([CUOBJDUMP, "-sass", module], capture_output=True, text=True, timeout=900, check=True).stdout
    out = KEYED2.sub(lambda m: m.group(1) + "KEY_N", KEYED.sub(lambda m: m.group(1) + "KEY_", out))
    funcs, cur, buf = {}, None, []
    for line in out.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            if cur:
                funcs.setdefault(cur, []).append("\n".join(buf))
            cur, buf = m.group(1), []
        elif cur:
            buf.append(line.rstrip())
    if cur:
        funcs.setdefault(cur, []).append("\n".join(buf))
    return {k: hashlib.sha256("\n\x00\n".join(v).encode()).hexdigest() for k, v in funcs.items()}


def demangle(names):
    if not names:
        return {}
    r = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, timeout=120)
    return dict(zip(names, r.stdout.splitlines()))


def main():
    a, b, out = sys.argv[1:4]
    fa, fb = functions(a), functions(b)
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    diff = sorted(k for k in set(fa) & set(fb) if fa[k] != fb[k])
    dm = demangle(only_a + only_b + diff)
    res = {"module_a": a, "module_b": b, "functions_a": len(fa), "functions_b": len(fb),
           "identical": sum(fa[k] == fb[k] for k in set(fa) & set(fb)),
           "normalisation": [KEYED.pattern + " -> <prefix>KEY_", KEYED2.pattern + " -> _cu_KEY_N"], "function_sha256_a": fa, "function_sha256_b": fb, "only_a": [dm.get(k, k) for k in only_a],
           "only_b": [dm.get(k, k) for k in only_b], "differing": [dm.get(k, k) for k in diff]}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("differing", "function_sha256_a", "function_sha256_b")}, indent=1))
    for d in res["differing"]:
        print("  differs:", d)


if __name__ == "__main__":
    main()
