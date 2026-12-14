"""ENG8 S0 item-1 census writer: artifacts/eng8_s0/CENSUS_ITEM1.json.

Usage (worktree root): python3 -B -P artifacts/eng8_s0/scripts/eng8s0_census.py

Joins, per public callable bound at 6b5c257a5: its binding line (eng5_census.binding_lines on the base sources), its
static class (eng8s0_catalogue: ENG5's classes plus the rows added at this base), and the measured host row of
probe/BASE_host_probe.json (every tensor operand on the host, CUDA hidden, ENG3 + ENG5 call counters). A row is
"reaches_cuda_with_host_operand" when the host row made a launch, copy, fill, allocation or cuBLAS call. ENG5's Build B
host rows (eng5 worktree, boundary/B_cpu_probe.json at 54efb92ce) are joined for the change since ENG5. Callers are
counted per role (L90) by grep.

Prior art: ENG5's eng5_census.py (this repo; its binding parser is imported unchanged) and ENG3's census classes;
grep call-site inventories. No other prior art known to me.
"""
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "artifacts", "eng8_s0")
sys.path.insert(0, HERE)
import eng5_census as e5c  # noqa: E402
import eng8s0_catalogue as cat  # noqa: E402

E5_PROBE = ("/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng5/artifacts/eng5/"
            "boundary/B_cpu_probe.json")
CONSUMERS = ["/mnt/ForgeRealm/Project-Voice/engine", "/mnt/ForgeRealm/GRAPA-Native-LLM",
             "/mnt/ForgeRealm/GraftRepository"]
WORK = ("cudaLaunchKernel", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync",
        "cudaMalloc", "cudaMallocAsync")


def reaches(calls):
    return sorted(k for k in calls if k in WORK or (k.startswith("cublas") and k not in (
        "cublasGetStatusName", "cublasGetStatusString")))


def rg(args, cwd=ROOT):
    p = subprocess.run(["rg", "-n", "--no-heading"] + args, capture_output=True, text=True, cwd=cwd, timeout=600)
    if p.returncode not in (0, 1):
        raise SystemExit(f"rg failed rc={p.returncode}: {p.stderr[-500:]}")
    return [l for l in p.stdout.splitlines() if l.strip()]


def main():
    bl = e5c.binding_lines(e5c.B_SRC)
    probe = {r["key"]: r for r in json.load(open(os.path.join(OUT, "probe", "BASE_host_probe.json")))["rows"]
             if r["mode"] == "host"}
    e5 = {r["key"]: r for r in json.load(open(E5_PROBE))["rows"] if r["mode"] == "host"}
    entries, counts, measured = [], collections.Counter(), collections.Counter()
    changed = []
    for key, row in sorted(cat.ROWS.items()):
        rec = {"entry": key, "binding_at_base": bl.get(key, ["(no binding line: " + row["note"] + ")"]),
               "operands": row["ops"], "static_class": row["cls"], "note": row["note"],
               "added_at_this_base": key in cat.ADDED}
        if row["alias_of"]:
            rec["alias_of"] = row["alias_of"]
        h = probe.get(key)
        if h:
            calls = h.get("cuda_calls_by_function", {})
            rec["host_row"] = {"outcome": h["outcome"], "message": h.get("message"), "exc_type": h.get("exc_type"),
                               "cuda_calls": h.get("cuda_calls"), "calls": calls}
            r = reaches(calls)
            rec["measured"] = ("reaches_cuda_with_host_operand" if r else
                               "cuda_api_without_operand_work" if h.get("cuda_calls") else
                               "no_cuda_call")
            rec["work_calls"] = r
        else:
            rec["measured"] = "not_probed (no call builder: " + row["note"] + ")"
        p5 = e5.get(key)
        if p5:
            r5 = reaches(p5.get("cuda_calls_by_function", {}))
            rec["eng5_build_B_host_row"] = {"outcome": p5["outcome"], "cuda_calls": p5.get("cuda_calls"),
                                            "reached": bool(r5), "message": (p5.get("message") or "")[:300]}
            if h and bool(r5) != bool(rec["work_calls"]):
                changed.append({"entry": key, "eng5_B_reached": bool(r5), "base_reached": bool(rec["work_calls"]),
                                "base_message": (h.get("message") or "")[:300]})
        counts[row["cls"]] += 1
        measured[rec["measured"].split(" ")[0]] += 1
        entries.append(rec)
    compute_reach = [r["entry"] for r in entries if r["measured"] == "reaches_cuda_with_host_operand"]
    static_compute_not_reaching = [
        {"entry": r["entry"], "measured": r["measured"], "message": (r.get("host_row") or {}).get("message")}
        for r in entries if r["static_class"] == cat.COMP and r["measured"] != "reaches_cuda_with_host_operand"]
    # ------------------------------------------------------------- callers per role (L90)
    py_pkg = rg([r"_C\.\w+\(|_spo2\.\w+\(", "tensor_cuda/tensor_cuda"])
    py_host = rg([r"device\s*=\s*['\"]cpu['\"]|['\"]cpu['\"]\s*\)|_core_to\(", "tensor_cuda/tensor_cuda",
                  "tc_signal/tc_signal"])
    tcs = rg([r"\btc\.\w+\(", "tc_signal/tc_signal"])
    tests_host = rg(["-l", r"['\"]cpu['\"]", "tensor_cuda/tests"])
    consumer = {}
    for root in CONSUMERS:
        files = rg(["-l", "--type", "py", r"^\s*(import tensor_cuda|from tensor_cuda|import tensor_cuda as)", root])
        files = [f.split(":", 1)[0] if ":" in f and not f.startswith("/") else f for f in files]
        hits = []
        if files:
            hits = rg([r"(tc|tensor_cuda|_C)\.(tensor|empty|zeros|ones|full|from_numpy)\([^#]*['\"]cpu['\"]|"
                       r"device\s*=\s*['\"]cpu['\"]"] + files)
        consumer[root.replace("/mnt/ForgeRealm/", "")] = {"files_importing_tensor_cuda": len(files),
                                                         "device_cpu_sites_in_those_files": hits}
    out = {
        "order": "orders/ENG8_S0_BACKLOG_SURVEY.md item 1 (L55, L81, L89, L90)",
        "base": "6b5c257a5 (git archive into /tmp/eng8s0_src; module tensor_cuda/build-eng8s0/B, see build/BUILD_B.json)",
        "method": __doc__,
        "instrument_limits": "the two counters wrap the module's imported runtime and cuBLAS symbols as of ENG5; three "
                             "imports at this base are not wrapped (cudaMemcpy2DAsync, cudaMemcpyAsync, "
                             "cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags), so a host row reaching only "
                             "those would read as no work call; GPU hidden, so a launch fails at the launch (no "
                             "kernel runs and no host memory is written)",
        "static_class_counts": dict(counts),
        "measured_counts": dict(measured),
        "entries_total": len(entries),
        "compute_reaching_cuda_with_host_operand": compute_reach,
        "compute_reaching_count": len(compute_reach),
        "static_compute_not_reaching": static_compute_not_reaching,
        "changed_since_eng5_build_B": changed,
        "role_counts": {
            "product_python_package_calls_into_C_or_spo2": len(py_pkg),
            "product_python_host_device_sites": len(py_host),
            "product_tc_signal_calls_into_tensor_cuda": len(tcs),
            "test_files_with_cpu_literals": len(tests_host),
            "consumer_files_importing_tensor_cuda": {k: v["files_importing_tensor_cuda"] for k, v in consumer.items()},
            "consumer_device_cpu_sites_in_tc_files": {k: len(v["device_cpu_sites_in_those_files"])
                                                      for k, v in consumer.items()},
            "harness_scripts": sorted(os.listdir(HERE)),
        },
        "product_python_host_device_sites": py_host,
        "test_files_with_cpu_literals": tests_host,
        "consumer_sites": consumer,
        "entries": entries,
    }
    json.dump(out, open(os.path.join(OUT, "CENSUS_ITEM1.json"), "w"), indent=1)
    print("static", dict(counts))
    print("measured", dict(measured))
    print("reaching", len(compute_reach))
    print("changed since ENG5 B", len(changed))
    print("roles", json.dumps(out["role_counts"], default=str)[:900])


if __name__ == "__main__":
    main()
