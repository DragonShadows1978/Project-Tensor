"""ENG8A-F1 GF7 mutant driver (mutants registered in artifacts/eng8a_f1/MUTANTS.json before any of them runs).

  python3 -B -P scripts/eng8af1_mutants.py register      write MUTANTS.json (refuses if it exists)
  python3 -B -P scripts/eng8af1_mutants.py build <id>    C++ mutants: patch a copy of Build F's sources, build, restore
  python3 -B -P scripts/eng8af1_mutants.py pkg <id>      Python mutants: Build F's package with the patched functional.py
  python3 -B -P scripts/eng8af1_mutants.py cpu <id>      run the CPU killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8af1_mut/src (a copy of /tmp/eng8af1_src_F, Build F's tree); one configured build dir
/tmp/eng8af1_mut/build; each mutant's package under /tmp/eng8af1_mut/<id>/pkg. Every patch is an exact text replacement
whose old text occurs once; the source is restored from Build F's tree after each build and its sha256 re-checked. A kill
needs a registered killing row to fail AND "ENG8_MUTANT_LINE <id>" in that row's captured stderr (a child row's record
"markers", or the pytest report's captured stderr for an in-process row).

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/eng8a_mutants.py (ENG8-A; ENG5/ENG6 drivers,
this repo). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8af1_mut"
SRC_F = "/tmp/eng8af1_src_F"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REG = os.path.join(ROOT, "artifacts/eng8a_f1/MUTANTS.json")
OUT = os.path.join(ROOT, "artifacts/eng8a_f1/MUTANT_RESULTS.json")
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
PYMARK = 'import sys as _eng8_sys; _eng8_sys.stderr.write("ENG8_MUTANT_LINE {}\\n")'
ST = "tensor_cuda/tests/test_eng8a_stand_in.py::"
GPU = "tensor_cuda/tests/test_eng8a_gpu.py::"
RANGE = ('    for name, arg in (("first_query", first_query), ("window", window)):\n'
         '        if not -2 ** 63 <= int(arg) < 2 ** 63:\n'
         '            raise OverflowError(f"causal_pv: {name} must fit a signed 64-bit integer (got {int(arg)})")\n')

PATCHES = {
    "mF1": ("tensor_cuda/tensor_cuda/functional.py", [
        ("    first = min(max(int(first_query), -chunk_rows - 1), keys)\n"
         "    return np.clip(first + np.arange(rows) % chunk_rows + 1, 0, keys)\n",
         "    " + PYMARK.format("mF1") + "\n"
         "    return np.clip(int(first_query) + np.arange(rows) % chunk_rows + 1, 0, keys)\n")]),
    "mF2": ("tensor_cuda/tensor_cuda/functional.py", [
        ("    L, S = query_rows, weights.shape[-1]\n",
         "    " + PYMARK.format("mF2") + "\n    L, S = weights.shape[-2], weights.shape[-1]\n")]),
    "mF3": ("tensor_cuda/src/bwd_selftest.cpp", [
        ("  } catch (const std::exception& e) {\n    cudaGetLastError();\n",
         "  } catch (const std::exception& e) {\n    " + MARK.format("mF3") + "\n"),
        ("#include <cstdlib>\n", "#include <cstdlib>\n#include <cstdio>\n")]),
    "mF4": ("tensor_cuda/src/kernels.cu", [
        ("    if (start_ && cudaEventDestroy(start_) != cudaSuccess) cudaGetLastError();\n",
         "    " + MARK.format("mF4") + "\n    if (start_) cudaEventDestroy(start_);\n")]),
    "mF5": ("tensor_cuda/tensor_cuda/functional.py", [
        (RANGE, ""),
        ("    keys = tc._C._nonfinite_value_keys(weights, value)\n    if not keys:\n        return tc.matmul(weights, value)\n"
         "    S = weights.shape[-1]\n",
         "    keys = tc._C._nonfinite_value_keys(weights, value)\n    " + PYMARK.format("mF5") + "\n" + RANGE +
         "    if not keys:\n        return tc.matmul(weights, value)\n    S = weights.shape[-1]\n")]),
    "mF6": ("tensor_cuda/tensor_cuda/functional.py", [
        ("        group_weights = tc.where(select, weights, weights.detach()) if grad else weights\n",
         "        " + PYMARK.format("mF6") + "\n        group_weights = weights\n")]),
    "mF7": ("tensor_cuda/src/ops.cpp", [
        ("    if (workspace_ && cudaFree(workspace_) != cudaSuccess) cudaGetLastError();\n",
         "    " + MARK.format("mF7") + "\n    if (workspace_) cudaFree(workspace_);\n")]),
}
REGISTRY = {
    "mF1": {"mutation": "_causal_hi computes int(first_query) + np.arange(rows) % chunk_rows + 1 in int64 before the clamp "
                        "(Build E's form)",
            "killing_assertions": [ST + "test_gf3_causal_hi_exact[1-1]: F._causal_hi(2**63 - 1, 2, 1, 1) == [1, 1] (the "
                                   "grid's first wrapping first_query for chunk_rows 1 is 2**63 - 1)",
                                   ST + "test_gf3_causal_pv_hidden_bounds[9223372036854775807]: hi == hi_reference through "
                                   "tc.causal_pv at first_query 2**63 - 1"], "lane": "CPU"},
    "mF2": {"mutation": "_masked_pv takes L from weights.shape[-2] again",
            "killing_assertions": [GPU + "test_gf4_f02_causal_rows_from_query[1-float32]: all 4 rows non-finite",
                                   GPU + "test_gf4_f02_causal_rows_from_query[1-bfloat16]: all 4 rows non-finite"],
            "added_cpu_assertion": ST + "test_f02_sdpa_causal_rows_from_query[1]: the hidden pattern _masked_pv builds "
                                        "under SDPA with a 1-row query is all False (added; the GPU rows stay registered)",
            "lane": "GPU (staged mut_mF2) + added CPU row"},
    "mF3": {"mutation": "bwd_selftest check(): the consume before returning a failed record removed",
            "killing_assertions": [ST + "test_gf1_slot_clean[gf1_bwd_report_alloc]: slot_after == 0 and the next upload + a + a "
                                        "succeeds"],
            "prediction": "recorded before the run: the gf1_bwd_getdevice and gf1_bwd_driver_version rows do NOT kill mF3 "
                          "(current_cuda_device consumes itself under R-F3; has_cuda_device raises outside check()); only a "
                          "failure whose raiser cannot consume (a bad_alloc while building the report) reaches check() "
                          "with the slot set", "lane": "CPU"},
    "mF4": {"mutation": "~ApaDfStageTimer: the consume after a failed cudaEventDestroy(start_) removed",
            "killing_assertions": [ST + "test_gf1_slot_clean[gf1_timer_unwind]: slot_after == 0"], "lane": "CPU"},
    "mF5": {"mutation": "causal_pv: the signed 64-bit range refusal moved after the non-finite scan",
            "killing_assertions": [ST + "test_gf2_refusal_before_cuda[gf2_fq_2p63]: counts.calls == 0 (fails with calls > 0)"],
            "lane": "CPU"},
    "mF6": {"mutation": "_pv_hiding uses weights for every pattern (no tc.where detach)",
            "killing_assertions": [GPU + "test_gf4_rf5_causal_pv_autograd: weights gradient bitwise equal to the composed "
                                         "reference",
                                   GPU + "test_gf4_rf5_masked_sdpa_autograd: query gradient bitwise equal"],
            "lane": "GPU (staged mut_mF6)"},
    "mF7": {"mutation": "~BackwardGemm: the consume after a failed cudaFree(workspace_) removed",
            "killing_assertions": [ST + "test_gf1_slot_clean[gf1_bwdgemm_free]: slot_after == 0"], "lane": "CPU"},
}
CPU_ROWS = {m: [a.split(": ")[0] for a in REGISTRY[m]["killing_assertions"] if a.startswith(ST)] +
               ([REGISTRY[m]["added_cpu_assertion"].split(": ")[0]] if "added_cpu_assertion" in REGISTRY[m] else [])
            for m in REGISTRY}
ROW_OF = {"test_gf1_slot_clean[gf1_bwd_report_alloc]": "gf1_bwd_report_alloc",
          "test_gf1_slot_clean[gf1_timer_unwind]": "gf1_timer_unwind",
          "test_gf1_slot_clean[gf1_bwdgemm_free]": "gf1_bwdgemm_free",
          "test_gf2_refusal_before_cuda[gf2_fq_2p63]": "gf2_fq_2p63",
          "test_gf3_causal_pv_hidden_bounds[9223372036854775807]": "gf3_hidden_9223372036854775807",
          "test_f02_sdpa_causal_rows_from_query[1]": "f02_sdpa_lq1"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists (write-once)")
    for mid, (rel, pairs) in PATCHES.items():
        apply(open(os.path.join(SRC_F, rel)).read(), pairs)
    rows = [{"id": m, "file": PATCHES[m][0], **REGISTRY[m],
             "patch": [{"old": o, "new": n} for o, n in PATCHES[m][1]]} for m in REGISTRY]
    json.dump({"written_utc": now(), "rule": "KILLED = a registered killing assertion fails AND that row's captured stderr "
               "holds ENG8_MUTANT_LINE <id>. Killing assertions come from the order (GF7 table); added ones are listed as "
               "added. GPU-only kills are staged lines (mut_mF2, mut_mF6).", "base": "Build F sources /tmp/eng8af1_src_F",
               "mutants": rows}, open(REG, "w"), indent=1)
    print("registered", list(REGISTRY))


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_F, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_F, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build F before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af1_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8a_f1/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_F": restored, "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/mutants/build", f"BUILD_{mid}.json")))
        pkg_dir = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/F/pkg/tensor_cuda"), os.path.join(pkg_dir, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg_dir, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg_dir)
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("module_sha256"))


def pkg(mid):
    rel, pairs = PATCHES[mid]
    dst = os.path.join(MUT, mid, "pkg")
    shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/F/pkg/tensor_cuda"), os.path.join(dst, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = os.path.join(dst, "tensor_cuda", os.path.basename(rel))
    with open(target, "w") as f:
        f.write(apply(open(os.path.join(ROOT, "tensor_cuda/build-eng8a/F/pkg/tensor_cuda", os.path.basename(rel))).read(),
                      pairs))
    fb = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/build/BUILD_F.json")))
    assert sha(os.path.join(dst, "tensor_cuda", SO)) == fb["module_sha256"]
    record(mid, pkg={"pkg": dst, "patched_file": rel, "patched_sha256": sha(target), "module_sha256": fb["module_sha256"],
                     "time": now()})
    print(mid, "pkg", dst)


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8af1_tmp",
               CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af1_pt/mut_{mid}", "--rootdir=" + ROOT] +
                       [os.path.join(ROOT, r) for r in CPU_ROWS[mid]], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=1500)
    with open(os.path.join(MUT, mid, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    rows = []
    for tid in CPU_ROWS[mid]:
        name = tid.split("::", 1)[1]
        failed = any(l.startswith("FAILED") and name in l for l in p.stdout.splitlines())
        rec_path = os.path.join(rows_dir, ROW_OF.get(name, "-") + ".json")
        rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
        if rec:
            marker = f"ENG8_MUTANT_LINE {mid}" in rec.get("markers", [])
        else:
            section = p.stdout.split(f"_ {name} _", 1)[-1].split("\n___", 1)[0] if f"_ {name} _" in p.stdout else ""
            marker = f"ENG8_MUTANT_LINE {mid}" in section
        rows.append({"test_id": tid, "failed": failed, "marker_in_row_stderr": marker, "call": rec.get("call"),
                     "capture": rec.get("capture")})
    killed = [r for r in rows if r["failed"] and r["marker_in_row_stderr"]]
    verdict = "KILLED" if killed else "SURVIVED"
    record(mid, cpu={"rows": rows, "pytest_exit": p.returncode, "pytest_tail": p.stdout[-1500:], "verdict": verdict,
                     "killing_rows": [r["test_id"] for r in killed], "time": now()})
    print(mid, verdict, [(r["test_id"].split("::")[1], r["failed"], r["marker_in_row_stderr"]) for r in rows])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    else:
        {"build": build, "pkg": pkg, "cpu": cpu}[cmd](sys.argv[2])
