"""ENG8 S0 item-3 census: every CUDA runtime call site in the engine sources at 6b5c257a5, classified by what happens
to the thread's last-error slot when the call fails. Writes artifacts/eng8_s0/SLOT_CENSUS.json.

Usage (worktree root): python3 -B -P artifacts/eng8_s0/scripts/eng8s0_slot_census.py /tmp/eng8s0_src/tensor_cuda

Classes (a static text rule over the call's line and the three lines after it; every 'assigned' site is listed for
reading):
- raises_slot_kept: the failure raises through check_cuda_status, a local raise helper (check_cuda, pv_check,
  check_backward_cuda, validate_cuda_memset, event_check / check lambdas) or an inline `!= cudaSuccess ... throw`,
  and nothing in the window consumes the slot.
- raises_consumes: the window holds raise_cuda_failure, throw_after_consuming or throw_cuda_report_after_consuming.
- consumes_no_raise: the window holds cudaGetLastError() or a note_* recorder (the failure is recorded, not raised).
- ignored: the call's return value is discarded and nothing in the window reads it (a failure stays in the slot).
- assigned: the return goes to a variable; the census lists the site for reading.
Kernel launches (<<<) and cuBLAS calls are counted separately; launches are read by the slot check after them.

Prior art: ENG5's STATUS_CENSUS (this repo, 2026-11-23: checked / checked_after / unchecked_harmless /
unchecked_result), whose call-token scan this follows; the classes here are new (they ask about the slot, not the
status). No other prior art known to me.
"""
import collections
import json
import os
import re
import sys

SKIP = {"cudaGetErrorString", "cudaGetErrorName", "cudaGetLastError", "cudaPeekAtLastError"}
CALL = re.compile(r"\b(cuda[A-Z]\w*)\s*\(")
RAISE_HELPERS = re.compile(r"\b(check_cuda_status|check_cuda|pv_check|check_backward_cuda|validate_cuda_memset|"
                           r"event_check|check)\s*\(")
CONSUME_RAISE = re.compile(r"raise_cuda_failure|throw_after_consuming|throw_cuda_report_after_consuming")
CONSUME = re.compile(r"cudaGetLastError\s*\(|note_storage_free_failure|note_core_unraisable")


def classify(lines, i, name, col):
    line = lines[i]
    window = "\n".join(lines[i:i + 4])
    before = line[:col]
    if CONSUME_RAISE.search(window):
        return "raises_consumes"
    helper = None
    for m in RAISE_HELPERS.finditer(before):
        helper = m.group(1)
    if helper is None and i > 0:
        prev = lines[i - 1].rstrip()
        m = None
        for m in RAISE_HELPERS.finditer(prev):
            pass
        if m and prev.endswith(("(", ",")):
            helper = m.group(1)
    inline_raise = re.search(r"!=\s*cudaSuccess", window) and "throw" in window
    if helper or inline_raise:
        if CONSUME.search(window):
            return "raises_then_consumes_in_window"
        return "raises_slot_kept"
    if CONSUME.search(window):
        return "consumes_no_raise"
    stripped = before.strip()
    if re.search(r"=\s*$", stripped) or re.search(r"\b(auto|cudaError_t|const cudaError_t)\s+\w+\s*=\s*$", stripped):
        return "assigned"
    if stripped.endswith(("return", "(void)", "if (", "if(", "&&", "||", "?", ":")) or "if" in stripped.split():
        return "assigned"
    return "ignored"


def main():
    src = sys.argv[1]
    out_rows, counts = [], collections.Counter()
    launches, cublas = collections.Counter(), collections.Counter()
    for d, _, names in os.walk(os.path.join(src, "src")):
        for n in sorted(names):
            if not n.endswith((".cu", ".cpp", ".cuh", ".h")):
                continue
            p = os.path.join(d, n)
            rel = os.path.relpath(p, os.path.dirname(src))
            lines = open(p).read().split("\n")
            for i, l in enumerate(lines):
                code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', l.split("//", 1)[0])
                launches[rel] += code.count("<<<")
                cublas[rel] += len(re.findall(r"\bcublas\w*\s*\(", code))
                for m in CALL.finditer(code):
                    name = m.group(1)
                    if name in SKIP:
                        continue
                    if re.match(r"\s*(void|bool|int|static|inline|NDArray|std::)", code) and code.rstrip().endswith("{"):
                        continue  # a definition, not a call
                    cls = classify(lines, i, name, m.start())
                    counts[cls] += 1
                    out_rows.append({"site": f"{rel}:{i + 1}", "call": name, "class": cls, "text": l.strip()[:200]})
    res = {"source": src, "method": __doc__, "counts": dict(counts), "kernel_launch_tokens": dict(launches),
           "kernel_launch_total": sum(launches.values()), "cublas_call_tokens_total": sum(cublas.values()),
           "rows": out_rows}
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "SLOT_CENSUS.json"), "w"),
              indent=1)
    print(json.dumps(res["counts"]), "launch tokens", res["kernel_launch_total"], "cublas tokens",
          res["cublas_call_tokens_total"])


if __name__ == "__main__":
    main()
