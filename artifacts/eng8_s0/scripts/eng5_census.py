"""ENG5 H1 census writer: artifacts/eng5/CENSUS.json.

Usage: python3 -B -P scripts/eng5_census.py   (worktree root; reads Build B's sources at /tmp/eng5_src_B, this tree's
sources, the catalogue scripts/eng5_catalogue.py and the CPU probe receipts artifacts/eng5/boundary/*_cpu_probe.json)

Per public callable: module/class, name, Build B file:line of its binding, operands, H1 class, and for compute the
CUDA call the host operand reached on Build B (measured: the counter's per-function delta and Build B's error on the
host row, CPU, CUDA hidden) and the ENG5 guard site (file:line in this tree). Product callers (package Python,
tc_signal Python, C++ callers of guarded functions), consumer sites (grep of the two consumer roots, read-only) and
the existing tests that call compute entries with host operands are listed with counts per role (L90).

Prior art: grep/regex call-site inventory as ENG3's eng3_census.py and ENG4's eng4_census.py (this repo); no other
prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "artifacts", "eng8_s0", "scripts"))
import eng5_catalogue as cat  # noqa: E402

B_SRC = "/tmp/eng8s0_src/tensor_cuda"
E_SRC = os.path.join(ROOT, "tensor_cuda")


def binding_lines(src):
    lines = open(os.path.join(src, "src", "bindings.cpp")).read().split("\n")
    spo2 = next(i for i, l in enumerate(lines) if l.startswith("PYBIND11_MODULE(_tensor_cuda_spo2"))
    out, cls = {}, None
    pat = re.compile(r'(m\.def|\.def|\.def_property_readonly|\.def_property|m\.add_object|m\.attr)\(\s*"([^"]+)"')
    for i, l in enumerate(lines):
        c = re.search(r"py::class_<(\w+)", l)
        if c:
            cls = c.group(1)
        for m in pat.finditer(l):
            name = m.group(2)
            if i > spo2:
                key = "S." + name
            elif m.group(1) in ("m.def", "m.add_object", "m.attr"):
                key = "C." + name
            else:
                key = ("T." if cls == "Tensor" else "W.") + name
            out.setdefault(key, []).append(f"tensor_cuda/src/bindings.cpp:{i + 1}")
    sl = open(os.path.join(src, "src", "bwd_selftest.cpp")).read().split("\n")
    for i, l in enumerate(sl):
        m = re.search(r'module\.def\("([^"]+)"', l)
        if m:
            out.setdefault("C." + m.group(1), []).append(f"tensor_cuda/src/bwd_selftest.cpp:{i + 1}")
    init = open(os.path.join(src, "tensor_cuda", "__init__.py")).read().split("\n")
    for i, l in enumerate(init):
        m = re.match(r"\s*_C\.(\w+)\s*=", l)
        if m:
            out.setdefault("C." + m.group(1), []).append(f"tensor_cuda/tensor_cuda/__init__.py:{i + 1} (Python alias)")
    return out


def guard_sites():
    sites = {}
    for fn in sorted(os.listdir(os.path.join(E_SRC, "src"))):
        if not fn.endswith((".cu", ".cpp")):
            continue
        for i, l in enumerate(open(os.path.join(E_SRC, "src", fn)).read().split("\n")):
            for m in re.finditer(r'(?:require_cuda_operands|guard_vectors|GuardEntryName en)\(\s*"([^"]+)"', l):
                sites.setdefault(m.group(1), []).append(f"tensor_cuda/src/{fn}:{i + 1}")
    return sites


def grep(pattern, paths, cwd):
    r = subprocess.run(["rg", "-n", "--no-heading", "-e", pattern] + paths, capture_output=True, text=True, cwd=cwd,
                       timeout=300)
    return [l for l in r.stdout.splitlines() if l.strip()]


def main():
    bl = binding_lines(B_SRC)
    gs = guard_sites()
    bprobe = {(r["mode"], r["key"]): r for r in
              json.load(open(os.path.join(ROOT, "artifacts/eng5/boundary/B_cpu_probe.json")))["rows"]}
    eprobe = {(r["mode"], r["key"]): r for r in
              json.load(open(os.path.join(ROOT, "artifacts/eng5/boundary/E_cpu_probe.json")))["rows"]}
    entries = []
    for key, row in sorted(cat.ROWS.items()):
        name = key.split(".", 1)[1]
        rec = {"entry": key, "module": {"C": "_tensor_cuda", "T": "_tensor_cuda.Tensor",
                                        "W": "_tensor_cuda.ApaInt4Workspace", "S": "_tensor_cuda_spo2"}[key[0]],
               "binding_B": bl.get(key, ["(no binding line: " + row["note"] + ")"]), "operands": row["ops"],
               "class": row["cls"], "note": row["note"], "empty_rule": row["empty_rule"]}
        if row["alias_of"]:
            rec["alias_of"] = row["alias_of"]
        hb, he = bprobe.get(("host", key)), eprobe.get(("host", key))
        if hb:
            rec["build_B_host_row"] = {"outcome": hb["outcome"], "message": hb.get("message"),
                                       "cuda_calls": hb["cuda_calls"], "calls": hb.get("cuda_calls_by_function")}
        if he:
            rec["build_E_host_row"] = {"outcome": he["outcome"], "message": he.get("message"),
                                       "cuda_calls": he["cuda_calls"]}
        if row["cls"] == cat.COMP:
            cite = None
            if hb and hb["cuda_calls"] > 0:
                cite = ("measured on Build B (CPU, CUDA hidden): the host-operand call reached " +
                        ", ".join(f"{k} x{v}" for k, v in sorted(hb["cuda_calls_by_function"].items())) +
                        f"; Build B's error: {hb.get('message')}")
            elif hb:
                cite = ("Build B raised before any CUDA call on the catalogue's shapes (" + str(hb.get("message")) +
                        "); its compute path is the kernel launch of the function the binding calls (static reading)")
            rec["cuda_call_reached_on_B"] = cite
            gname = {"T.__neg__": "__neg__", "T.sort": "sort", "T.pow": "pow", "T.__pow__": "__pow__",
                     "C._apa_int4_profile_stages": "_apa_int4_profile_stages"}.get(key, name)
            rec["guard_sites_E"] = gs.get(gname, []) + ([] if gname == name else gs.get(name, []))
        elif row["cls"] == cat.REF:
            rec["refusal_cite"] = row["note"]
        entries.append(rec)
    counts = {}
    for r in entries:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    # ------------------------------------------------------------------- callers
    py_pkg = grep(r"_C\.\w+\(|_spo2\.\w+\(", ["tensor_cuda/tensor_cuda"], ROOT)
    py_host = grep(r"device\s*=\s*['\"]cpu['\"]|_core_to\(", ["tensor_cuda/tensor_cuda", "tc_signal/tc_signal"], ROOT)
    tcs = grep(r"\btc\.\w+\(", ["tc_signal/tc_signal"], ROOT)
    cpp_callers = grep(r"\b(ew_binary|reduce_to|tc::matmul|int4_dequant|intn_dequant|apa_selective_fwd_train|"
                       r"apa_selective_bwd|export_rope_rows|export_rows)\(", ["tensor_cuda/src"], ROOT)
    consumer = {}
    for root in ("/mnt/ForgeRealm/Project-Voice/engine", "/mnt/ForgeRealm/GRAPA-Native-LLM"):
        hits = grep(r"device\s*=\s*['\"]cpu['\"]", ["--type", "py", root], ROOT)
        tc_files = grep(r"import tensor_cuda|from tensor_cuda|tensor_cuda as tc", ["--type", "py", "-l", root], ROOT)
        consumer[root.replace("/mnt/ForgeRealm/", "")] = {
            "device_cpu_sites": hits,
            "files_importing_tensor_cuda": len(tc_files),
            "verdict": "no site builds a TensorCUDA tensor on the host or moves one there: the device='cpu' sites are a "
                       "torch stand-in (GRAPA scripts/bp_census_1_cpu.py and its artifacts/ copies) and a faster-whisper "
                       "model (Voice kokoro_tc/tools/max0_decode.py); TensorCUDA tensors there take the default "
                       "device 'cuda' or an input's device -> not found"}
    tests = json.load(open(os.path.join(ROOT, "artifacts/eng5/INTENDED_CHANGES.json")))
    out = {
        "order": "orders/ENG5_HOST_GUARD_AND_STATUS.md (H1, L55, L81, L89, L90)",
        "base": "54efb92ce (Build B sources: git archive into /tmp/eng5_src_B)",
        "eng3_census_cited": "ENG3 artifacts/eng3/HOST_CENSUS.json at 2478a4d: 172 compute entries, 14 with a device "
                             "check one call down (static reading, not measured) -- cited only for its count (L81)",
        "method": __doc__,
        "class_counts": counts,
        "entries_total": len(entries),
        "role_counts": {
            "product_python_package_calls_into_C_or_spo2": len(py_pkg),
            "product_python_host_device_sites": len(py_host),
            "product_tc_signal_calls_into_tensor_cuda": len(tcs),
            "product_cpp_call_sites_of_guarded_functions": len(cpp_callers),
            "consumer_device_cpu_sites": {k: len(v["device_cpu_sites"]) for k, v in consumer.items()},
            "consumer_files_importing_tensor_cuda": {k: v["files_importing_tensor_cuda"] for k, v in consumer.items()},
            "test_ids_calling_compute_with_host_operands": sum(len(c["test_ids"]) for c in tests["changes"]),
            "harness_scripts": sorted(f for f in os.listdir(os.path.join(ROOT, "scripts")) if f.startswith("eng5_")),
        },
        "product_callers": {
            "verdict": "no product caller passes a host operand into a compute entry by construction: package wrappers "
                       "forward the caller's tensors; tensors they create use device='cuda' by default or an input's "
                       "device (x.device / like.device / p.device / k.device); tc_signal calls tc.empty with its "
                       "input's device and tc.cat on its own outputs; the C++ callers pass operands they received "
                       "(autograd's accumulate_grad and reduce_to are guarded under the entry 'backward') -> no H1 RED",
            "python_package_host_device_sites": py_host,
            "python_package_calls": py_pkg,
            "tc_signal_calls": tcs,
            "cpp_callers": cpp_callers,
        },
        "consumer_sites": consumer,
        "tests_with_host_operands_into_compute": tests["changes"],
        "tests_with_host_operands_unchanged": tests["unchanged_but_checked"],
        "L55_witnesses": {
            cat.NO: "T.reshape: operand a; ops::reshape -> NDArray::reshape (metadata only); Build B host row: ok, 0 CUDA calls",
            cat.HOST: "T.astype: operand a; ops::cast -> NDArray::astype host cast (ENG3 E2/E3); Build B host row: ok, 0 CUDA calls",
            cat.REF: "C.dda_raycast: operands grid, origins, directions; dda.cu:229-231 'dda_raycast: CUDA tensors required'; "
                     "Build B host row: raised, 0 CUDA calls",
            cat.COMP: "T.relu: operand a; ops::relu -> tc::ew_unary -> unary_kernel launch; Build B host row: "
                      "cudaLaunchKernel (+ push/pop configuration), then 'CUDA error at ew_unary'; Build E: refused, 0 calls",
        },
        "entries": entries,
    }
    json.dump(out, open(os.path.join(ROOT, "artifacts/eng5/CENSUS.json"), "w"), indent=1)
    print(json.dumps(counts), json.dumps(out["role_counts"], default=str)[:600])
    missing = [e["entry"] for e in entries if e["class"] == cat.COMP and not e.get("guard_sites_E")]
    print("compute entries without a guard site found:", missing)


if __name__ == "__main__":
    main()
