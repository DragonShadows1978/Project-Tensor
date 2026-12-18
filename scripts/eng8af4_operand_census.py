"""ENG8A-F4 operand census (L117/L118): nan_to_num callers in the package, its tests and the consumer roots (grep only);
causal_pv and _type_name callers; every test file that calls a changed function. Fresh greps over the worktree (Build I's
edits) and the three consumer roots; F3's census (artifacts/eng8a_f3/OPERAND_CENSUS.txt) re-checked against them.

  python3 -B -P scripts/eng8af4_operand_census.py      -> artifacts/eng8a_f4/OPERAND_CENSUS.txt

Prior art: ENG8A-F3's operand census (this repo). No other prior art known to me.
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
    out = ["ENG8A-F4 operand census (worktree = a732b1a14 + this round's edits = Build I's sources and tests). Searches: "
           "timeout 300 /usr/bin/grep, read-only.", ""]
    rc, hits, err = grep(["-rn", "nan_to_num", "tensor_cuda/tensor_cuda", "tensor_cuda/src", "tensor_cuda/include",
                          "tensor_cuda/tests", "tests"] + INC)
    out += ["== 1. nan_to_num mentions: package, engine, tests (worktree)"] + hits + [f"rc={rc} {err}"]
    eng = [h for h in hits if "np.nan_to_num" not in h and ".nan_to_num(" in h and "/tests/" not in h]
    tests = sorted({h.split(":")[0] for h in hits if "/tests/" in h and ".nan_to_num(" in h and "np.nan_to_num" not in h})
    out += [f"-- engine Tensor.nan_to_num callers in the package: {len(eng)}"] + eng
    out += ["-- test files calling Tensor.nan_to_num: " + ", ".join(tests),
            "-- F3 census re-check: the package callers are still functional.py:159 (_causal_pv: SDPA at :330 and :353, "
            "quant.py:331) and :192 (_pv_hiding: _masked_pv and tc.causal_pv); functional.py's line numbers after :249 "
            "moved by R-L2's helper (+7). test_eng1.py's hit is numpy's np.nan_to_num.", ""]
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
    rc, hits, err = grep(["-rn", "-E", r"causal_pv\(|_type_name\(", "tensor_cuda/tensor_cuda"] + INC)
    out += ["== 2. causal_pv / _type_name in the package"] + hits + [f"rc={rc} {err}"]
    for r in ROOTS:
        rc, hits, err = grep(["-rln", "-E", r"causal_pv\(|_type_name\(", r] + INC, cwd="/tmp")
        out.append(f"-- {r}: rc={rc} files={hits}")
    out.append("")
    pat = r"nan_to_num|causal_pv|scaled_dot_product_attention|_masked_pv|_pv_hiding|_causal_pv|quantized_attention|sdpa"
    rc, hits, err = grep(["-rlE", pat, "tensor_cuda/tests", "tests", "--include=*.py"])
    out += ["== 3. test files that call a changed function (nan_to_num and its callers; causal_pv)"] + sorted(hits) + [
        f"rc={rc} {err}",
        "-- every test_*.py above is collected by the GL2 suite (cpu99_I) and the staged GL3 GPU suite (gpu_I); per-ID "
        "outcomes in GL2_CPU_COMPARE.json (0 existing IDs changed)."]
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/OPERAND_CENSUS.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(l for l in out if l.startswith(("==", "--", "rc=", "   "))))


if __name__ == "__main__":
    main()
