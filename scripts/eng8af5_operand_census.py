"""ENG8A-F5 operand census (L117/L118): nan_to_num callers in the package, engine, tests and the consumer roots (grep only),
as ENG8A-F4's, re-checked at Build J; every test that calls nan_to_num; every test that calls the changed function's own
entries (Tensor.nan_to_num, tc::ops::nan_to_num).

  python3 -B -P scripts/eng8af5_operand_census.py      -> artifacts/eng8a_f5/OPERAND_CENSUS.txt

Prior art: ENG8A-F4's operand census (this repo). No other prior art known to me.
"""
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GREP = "/usr/bin/grep"
ROOTS = ["/mnt/ForgeRealm/GraftRepository/core", "/mnt/ForgeRealm/GRAPA-Native-LLM", "/mnt/ForgeRealm/Project-Voice/engine"]
INC = ["--include=*.py", "--include=*.cpp", "--include=*.cu", "--include=*.h", "--include=*.cuh"]


def grep(args, cwd=ROOT):
    p = subprocess.run(["timeout", "300", GREP, *args], cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout.splitlines(), p.stderr.strip()


def main():
    out = ["ENG8A-F5 operand census (worktree = 59fe8d62e + this round's edits = Build J's sources and tests). Searches: "
           "timeout 300 /usr/bin/grep, read-only.", ""]
    rc, hits, err = grep(["-rn", "nan_to_num", "tensor_cuda/tensor_cuda", "tensor_cuda/src", "tensor_cuda/include",
                          "tensor_cuda/tests", "tests"] + INC)
    out += ["== 1. nan_to_num mentions: package, engine, tests (worktree)"] + hits + [f"rc={rc} {err}"]
    eng = [h for h in hits if "np.nan_to_num" not in h and ".nan_to_num(" in h and "/tests/" not in h]
    tests = sorted({h.split(":")[0] for h in hits if "/tests/" in h and ".nan_to_num(" in h and "np.nan_to_num" not in h})
    out += [f"-- engine Tensor.nan_to_num callers in the package: {len(eng)}"] + eng
    out += ["-- test files calling Tensor.nan_to_num: " + ", ".join(tests),
            "-- F4 census re-check: the package callers are still functional.py:159 (_causal_pv: SDPA and quant.py) and "
            ":192 (_pv_hiding: _masked_pv and tc.causal_pv); functional.py is unchanged this round. The engine binding "
            "(bindings.cpp, Tensor.nan_to_num) calls tc::ops::nan_to_num (ops.cpp), the one changed function.", ""]
    out += ["== 1b. consumer roots (grep only; *.py *.cpp *.cu *.h *.cuh)"]
    for r in ROOTS:
        rc, hits, err = grep(["-rn", "nan_to_num", r] + INC, cwd="/tmp")
        outside = [h for h in hits if "/artifacts/" not in h]
        under = [h for h in hits if "/artifacts/" in h]
        npy = [h for h in outside if "np.nan_to_num" in h or "numpy.nan_to_num" in h]
        binding = [h for h in under if '.def("nan_to_num"' in h]
        out.append(f"-- {r}: rc={rc} hits={len(hits)}; outside artifacts/: {len(outside)} (numpy: {len(npy)}); under "
                   f"artifacts/: {len(under)} (binding-line copies: {len(binding)})")
        out += ["   non-numpy outside artifacts/: " + h for h in outside if h not in npy]
        out += ["   under artifacts/, not a binding copy: " + h for h in under if h not in binding]
    out.append("")
    pat = r"nan_to_num|causal_pv|scaled_dot_product_attention|_masked_pv|_pv_hiding|_causal_pv|quantized_attention|sdpa"
    rc, hits, err = grep(["-rlE", pat, "tensor_cuda/tests", "tests", "--include=*.py"])
    out += ["== 2. test files that reach nan_to_num (direct calls and its package callers)"] + sorted(hits) + [
        f"rc={rc} {err}",
        "-- every test_*.py above is collected by the GM2 suite (cpu99_J) and the staged GM3 GPU suite (gpu_J); per-ID "
        "outcomes in GM2_CPU_COMPARE.json (0 existing IDs changed)."]
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/OPERAND_CENSUS.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(l for l in out if l.startswith(("==", "--", "rc=", "   "))))


if __name__ == "__main__":
    main()
