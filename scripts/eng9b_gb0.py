"""ENG9-B GB0: re-locate every cite of the order at b64eeb39d (git show; pattern at the cited lines, else the nearest
line holding it), and the L01 preflight (tool versions and a no-op each).

  python3 -B -P scripts/eng9b_gb0.py      -> artifacts/eng9b/GB0.json, artifacts/eng9b/PREFLIGHT_L01.txt

Prior art: none (a grep of cited lines); no prior art known to me.
"""
import datetime
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "b64eeb39d"
CITES = [
    ("tensor_cuda/src/gemm_apa.cu", 107, 107, "row0 + L > full_lq"),
    ("tensor_cuda/src/gemm_apa.cu", 678, 678, "chunk_row0 = row0 + q0"),
    ("tensor_cuda/tests/test_int4_linear.py", 5, 7, "bit-exactly"),
    ("tensor_cuda/tests/test_int4_linear.py", 66, 66, "diff.max() < 1e-2"),
    ("tensor_cuda/tensor_cuda/nn.py", 610, 610, "NDArray::reshape does not infer -1"),
    ("tc_signal/tc_signal/__init__.py", 311, 314, "C.synchronize()"),
    ("tc_signal/tc_signal/__init__.py", 332, 334, "synchronize() at exit failed"),
    ("tc_signal/src/dlpack_operand.cpp", 1537, 1542, "cudaGetDevice(&cur)"),
    ("tc_signal/src/dlpack_operand.cpp", 1537, 1542, "rep.query_failed = true"),
    ("tc_signal/src/dlpack_operand.cpp", 2155, 2160, "cudaPeekAtLastError()"),
    ("tc_signal/tests/test_fix2_findings.py", 155, 155, "synchronize() at exit failed"),
    ("tc_signal/tests/test_fix7_findings.py", 292, 292, "synchronize() at exit failed"),
    ("tc_signal/tests/test_fix7_findings.py", 303, 303, "synchronize() at exit failed"),
    ("tc_signal/tests/test_fix7_findings.py", 356, 356, "synchronize() at exit failed"),
    ("tc_signal/tests/test_fix7_findings.py", 545, 545, "synchronize() at exit failed"),
    ("tc_signal/tests/test_fix8_findings.py", 458, 458, "synchronize() at exit failed"),
    ("tensor_cuda/src/bindings.cpp", 2549, 2549, 'm.def("apa_gemm_selective_attention"'),
    ("tensor_cuda/src/bindings.cpp", 2562, 2575, 'apa_gemm_selective_attention_cached'),
    ("tensor_cuda/src/bindings.cpp", 2588, 2588, 'm.def("apa_gemm_selective_debug"'),
    ("tensor_cuda/src/kernels.cu", 4795, 4795, "float w = (float)q * scale + zero"),
    ("tensor_cuda/src/kernels.cu", 4862, 4862, "int4_dequant_t_kernel<T><<<"),
]
TOOLS = [["/usr/local/cuda-12.6/bin/nvcc", "--version"], ["gcc", "--version"], ["cmake", "--version"],
         ["strace", "--version"], ["bwrap", "--version"], ["python3", "--version"], ["git", "--version"]]


def main():
    rows = []
    for path, a, b, pat in CITES:
        text = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:{path}"], capture_output=True, text=True,
                              check=True).stdout.splitlines()
        at = [i + 1 for i in range(a - 1, min(b, len(text))) if pat in text[i]]
        hits = [i + 1 for i, l in enumerate(text) if pat in l]
        rows.append({"file": path, "cited": f"{a}-{b}" if a != b else str(a), "pattern": pat, "found_at_cite": bool(at),
                     "lines_at_cite": at, "all_lines_with_pattern": hits[:12],
                     "text": [text[i - 1] for i in (at or hits[:1])]})
    rec = {"gate": "GB0", "base": BASE, "base_commit": subprocess.run(["git", "-C", ROOT, "rev-parse", BASE],
                                                                      capture_output=True, text=True).stdout.strip(),
           "rows": rows, "relocated": sum(r["found_at_cite"] for r in rows), "of": len(rows),
           "not_at_cite": [r for r in rows if not r["found_at_cite"]]}
    json.dump(rec, open(os.path.join(ROOT, "artifacts/eng9b/GB0.json"), "w"), indent=1)
    out = [f"ENG9-B preflight (L01), {datetime.datetime.now().astimezone().isoformat()}",
           "HEAD " + subprocess.run(["git", "-C", ROOT, "rev-parse", "--short=9", "HEAD"], capture_output=True,
                                    text=True).stdout.strip()]
    for t in TOOLS:
        p = subprocess.run(t, capture_output=True, text=True)
        ls = (p.stdout + p.stderr).strip().splitlines()
        out.append(f"$ {' '.join(t)} -> rc {p.returncode}: " + (ls[0] if ls[0] == ls[-1] else f"{ls[0]} | {ls[-1]}"))
    noop = "/tmp/eng9b_scratch/noop.c"
    open(noop, "w").write("int main(void){int x=1;return x-1;}\n")
    for t in (["gcc", "-fsanitize=signed-integer-overflow", "-o", "/tmp/eng9b_scratch/noop_ub", noop],
              ["/tmp/eng9b_scratch/noop_ub"], ["strace", "-f", "-o", "/tmp/eng9b_scratch/noop.strace", "true"],
              ["cmake", "-E", "true"]):
        p = subprocess.run(t, capture_output=True, text=True)
        out.append(f"no-op $ {' '.join(t)} -> rc {p.returncode}")
    ldd = subprocess.run(["ldd", "/tmp/eng9b_scratch/noop_ub"], capture_output=True, text=True).stdout
    out.append("UBSan runtime: " + "; ".join(l.strip() for l in ldd.splitlines() if "ubsan" in l))
    nv = subprocess.run(["/usr/local/cuda-12.6/bin/nvcc", "-x", "cu", "-E", "-o", "/dev/null", noop],
                        capture_output=True, text=True)
    out.append(f"no-op $ nvcc -x cu -E (preprocess only) -> rc {nv.returncode}")
    out.append("stand-in no-op row: artifacts/eng9b/rows/ROWS_E.json "
               "apa_gemm_selective_attention:i1:ctl_one_L1 (refused, 0 CUDA calls)")
    open(os.path.join(ROOT, "artifacts/eng9b/PREFLIGHT_L01.txt"), "w").write("\n".join(out) + "\n")
    print("GB0 relocated", rec["relocated"], "of", rec["of"])
    print("\n".join(out))


if __name__ == "__main__":
    main()
