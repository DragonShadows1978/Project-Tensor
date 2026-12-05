"""ENG6 G5 mutants (artifacts/eng6/MUTANTS.json, written before any mutant ran).

  python3 -B -P scripts/eng6_mutants.py build <id>     copy Build E's engine tree to /tmp/eng6_src_<id>, replace the one
                                                       hunk (exactly one occurrence, else refuse), build it with
                                                       scripts/eng6_build.py, and make tensor_cuda/build-eng6/<id>/pkg
  python3 -B -P scripts/eng6_mutants.py cpu <id>       (CPU mutants) probe the rows of the named assertions, then run
                                                       those tests against the record; writes
                                                       artifacts/eng6/mutants/<id>.json
ENG6-F1: mutants are Build EF1 (the worktree's tree) with one hunk; m13 and the control EF1_ubsan (no hunk) are built
with --ubsan; the record passed to the tests is bound to the arm's module sha256 (F08). ENG6-F2: the worktree's tree is
Build EF3; m15, m16 (--ubsan, control EF3_ubsan) and m17 are EF3 with one hunk. ENG6-F3: the worktree's tree is Build
EF4; m18 and m19 (--ubsan, control EF4_ubsan) are EF4 with one hunk.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); ENG5's eng5_mutants.py (this repo), whose layout this
follows.
"""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = json.load(open(os.path.join(ROOT, "artifacts/eng6/MUTANTS.json")))
MUT = {m["id"]: m for m in SPEC["mutants"]}
OUT = os.path.join(ROOT, "artifacts/eng6/mutants")
CPU_TESTS = {
    "m01_group_size_unchecked": [f"test_g1_refusal[{e}-q05_group_size_zero]" for e in
                                 ("int4_dequant", "int4_linear", "int4_linear_fused")],
    "m02_scales_shape_unchecked": [f"test_g1_refusal[{e}-{c}]" for e in ("int4_dequant", "int4_linear",
                                                                         "int4_linear_fused")
                                   for c in ("q08_scales_shape_undersized", "q08b_scales_shape_rows")],
    "m03_idx_dtype_unchecked": ["test_g1_refusal[embedding-e02_idx_uint8]", "test_g1_refusal[embedding-e02b_idx_float32]"],
    "m04_row_by_division": ["test_g1_empty[embedding-e04_V0_empty_idx]", "test_g1_empty[embedding-e04b_V0_empty_idx_2d]",
                            "test_g1_refusal[embedding-e03_V0_nonempty_idx]"],
    "m08_one_div_fix_reverted": ["test_g1_refusal[kv_int4_pack-z_group_zero]"],
    "m13_extent_product_unchecked": [f"test_g1_overflow_refused[{k}]" for k in (
        "embedding-f09_huge_zero_view", "embedding_backward-f09_huge_zero_view_refused_by_forward",
        "mxfp4_linear-f09_huge_zero_view",
        "mxfp4_linear_expert-f09_huge_zero_view", "int4_linear_fused-f09_huge_zero_view")],
    "m10_fused_k0_unwritten": ["test_g1_zero_filled[int4_linear_fused-q06_K_zero]",
                               "test_g1_zero_filled[int4_linear_fused-q06c_K_zero_x_rank3]"],
}
CPU_TESTS["m15_narrow_before_check"] = [f"test_g1_refusal[gated_delta_step-f2_{k}]" for k in (
    "H_intmin_Hk_minus1", "q_heads_2pow32", "q_heads_2pow32_minus1", "state_Dv_2pow32_plus4")]
CPU_TESTS["m16_k_product_unchecked"] = [f"test_g1_refusal[{e}-f2_K_overflow]" for e in
                                        ("int4_dequant", "int4_linear", "int4_linear_fused")]
CONTROL_TESTS = {"EF3_ubsan": CPU_TESTS["m16_k_product_unchecked"] + CPU_TESTS["m15_narrow_before_check"] + [
    f"test_g1_refusal[{k}-f2_K_overflow]" for k in ("mxfp4_linear", "mxfp4_linear_expert")] + [
    "test_g1_refusal[kv_int4_unpack-f2_D_overflow]"]}
CPU_TESTS["m18_ceil_int32"] = [f"test_g1_refusal[{e}-f3_splitk_S_2147481601]" for e in
                               ("apa_selective_attention", "apa_selective_attention_sink")]
CPU_TESTS["m19_product_unchecked"] = ["test_g1_refusal[intn_dequant-f3_K_bits_overflow]"]
CONTROL_TESTS["EF4_ubsan"] = CPU_TESTS["m18_ceil_int32"] + CPU_TESTS["m19_product_unchecked"] + [
    "test_g1_refusal[intn_dequant-f3_K_bits_plus7_overflow]", "test_g1_refusal[im2col-f3_C_kh_kw_overflow]",
    "test_g1_refusal[mxfp4_linear_expert-f3_expert_offset_overflow]",
    "test_g1_refusal[apa_int4_decode_plan-f3_wave_rows_intmax_S_intmax]"] + [
    f"test_g1_value[apa_int4_decode_plan-f3_{k}]" for k in ("fixed_S_intmax", "wave_S_intmax")] + [
    f"test_g1_empty_same_as_b[{e}-f3_rows_L0_BH_2pow32]" for e in
    ("apa_selective_attention", "apa_selective_attention_sink")] + [
    f"test_g1_admitted_unchanged[{e}-f3_rows_L0_BH_2pow32]" for e in
    ("apa_selective_fwd_train", "apa_selective_bwd")] + [
    "test_g1_raises[argmax-f3_axis_split_zero_view]", "test_g1_raises[cumsum-f3_axis_split_zero_view]",
    "test_g1_raises[flatten-f3_merged_zero_view]", "test_g1_admitted_unchanged[kv_int4_pack-f3_rows_zero_view]",
    "test_g1_admitted_unchanged[apa_selective_attention_int4-f3_rows64_zero_view]"]
CONTROL_TESTS["EF1_ubsan"] = CPU_TESTS["m13_extent_product_unchecked"] + [
    f"test_g1_empty_same_as_b[{k}]" for k in (
        "embedding-f09_empty_huge_view", "embedding_backward-f09_empty_huge_view", "mxfp4_linear-f09_empty_huge_view",
        "mxfp4_linear_expert-f09_empty_huge_view", "int4_linear_fused-f09_empty_huge_view")]


def tree(mid):
    return f"/tmp/eng6_src_{mid}/tensor_cuda"


def build(mid):
    m = MUT[mid] if mid in MUT else {"control": True}
    t = tree(mid)
    if os.path.exists(os.path.dirname(t)):
        raise SystemExit(f"REFUSED: {os.path.dirname(t)} exists (write-once)")
    os.makedirs(t)
    for x in ("CMakeLists.txt",):
        shutil.copy2(os.path.join(ROOT, "tensor_cuda", x), os.path.join(t, x))
    for x in ("src", "include", "tensor_cuda"):
        shutil.copytree(os.path.join(ROOT, "tensor_cuda", x), os.path.join(t, x),
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.eng6tmp"))
    if not m.get("control"):
        p = os.path.join(t, SPEC["file"].split(" ")[0].split("tensor_cuda/", 1)[1])
        src = open(p).read()
        n = src.count(m["old"])
        if n != 1:
            raise SystemExit(f"REFUSED: hunk of {mid} occurs {n} times")
        open(p, "w").write(src.replace(m["old"], m["new"]))
    flags = ["--ubsan"] if (m.get("build_flags") == "--ubsan" or mid in CONTROL_TESTS) else []
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng6_build.py"), mid, t] + flags)
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    pkg = os.path.join(ROOT, "tensor_cuda/build-eng6", mid, "pkg", "tensor_cuda")
    shutil.copytree(os.path.join(t, "tensor_cuda"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
    print("pkg", pkg)


def cpu(mid):
    os.makedirs(OUT, exist_ok=True)
    tests = CPU_TESTS.get(mid) or CONTROL_TESTS[mid]
    keys = sorted({t.split("[", 1)[1].rstrip("]") for t in tests})
    pkg_parent = os.path.join(ROOT, "tensor_cuda/build-eng6", mid, "pkg")
    rec = os.path.join(OUT, f"{mid}_rows.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR="/tmp/eng6_tmp")
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng6_probe.py"), pkg_parent, rec] + keys,
                   env=env, check=True, timeout=600)
    junit = os.path.join(OUT, f"{mid}.xml")
    ids = ["tensor_cuda/tests/test_eng6_operand_contracts.py::" + t for t in tests]
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE",
                        f"--basetemp=/tmp/eng6_tmp/pt_{mid}", f"--junitxml={junit}"] + ids,
                       env=dict(env, ENG6_E_RECORD=rec, ENG6_PACKAGE_PARENT=pkg_parent,
                                ENG6_E_RECORD_MODULE_SHA256=json.load(open(os.path.join(
                                    ROOT, f"artifacts/eng6/build/BUILD_{mid}.json")))["module_sha256"]), cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    rows = {r["key"]: r for r in json.load(open(rec))["rows"]}
    marker = "ENG6_MUTANT_LINE " + mid.split("_")[0]
    res = {"mutant": mid, "named_tests": tests, "pytest_exit": p.returncode,
           "summary": p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "",
           "failed_named_tests": [t for t in tests if f"{t} " in p.stdout or f"::{t}" in p.stdout],
           "marker_per_row": {k: marker in rows[k].get("mutant_markers", []) for k in keys},
           "rows": rows}
    res["killed"] = p.returncode != 0 and len(res["failed_named_tests"]) == len(tests)
    res["ubsan_reports_per_row"] = {k: "runtime error: signed integer overflow" in rows[k].get("stderr_tail", "")
                                    for k in keys}
    if mid in CONTROL_TESTS:
        res["control_passed"] = p.returncode == 0 and not res["failed_named_tests"]
    out = os.path.join(OUT, f"{mid}.json")
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists (write-once)")
    json.dump(res, open(out, "w"), indent=1)
    print(mid, "control passed" if res.get("control_passed") else ("killed" if res["killed"] else "NOT KILLED"),
          res["summary"], res["marker_per_row"], res["ubsan_reports_per_row"])


if __name__ == "__main__":
    {"build": build, "cpu": cpu}[sys.argv[1]](sys.argv[2])
