"""ENG6 G5 mutants (artifacts/eng6/MUTANTS.json, written before any mutant ran).

  python3 -B -P scripts/eng6_mutants.py build <id>     copy Build E's engine tree to /tmp/eng6_src_<id>, replace the one
                                                       hunk (exactly one occurrence, else refuse), build it with
                                                       scripts/eng6_build.py, and make tensor_cuda/build-eng6/<id>/pkg
  python3 -B -P scripts/eng6_mutants.py cpu <id>       (CPU mutants) probe the rows of the named assertions, then run
                                                       those tests against the record; writes
                                                       artifacts/eng6/mutants/<id>.json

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
}


def tree(mid):
    return f"/tmp/eng6_src_{mid}/tensor_cuda"


def build(mid):
    m = MUT[mid]
    t = tree(mid)
    if os.path.exists(os.path.dirname(t)):
        raise SystemExit(f"REFUSED: {os.path.dirname(t)} exists (write-once)")
    os.makedirs(t)
    for x in ("CMakeLists.txt",):
        shutil.copy2(os.path.join(ROOT, "tensor_cuda", x), os.path.join(t, x))
    for x in ("src", "include", "tensor_cuda"):
        shutil.copytree(os.path.join(ROOT, "tensor_cuda", x), os.path.join(t, x),
                        ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.eng6tmp"))
    p = os.path.join(t, SPEC["file"].split(" ")[0].split("tensor_cuda/", 1)[1])
    src = open(p).read()
    n = src.count(m["old"])
    if n != 1:
        raise SystemExit(f"REFUSED: hunk of {mid} occurs {n} times")
    open(p, "w").write(src.replace(m["old"], m["new"]))
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng6_build.py"), mid, t])
    if r.returncode != 0:
        raise SystemExit(r.returncode)
    pkg = os.path.join(ROOT, "tensor_cuda/build-eng6", mid, "pkg", "tensor_cuda")
    shutil.copytree(os.path.join(t, "tensor_cuda"), pkg, ignore=shutil.ignore_patterns("__pycache__"))
    print("pkg", pkg)


def cpu(mid):
    os.makedirs(OUT, exist_ok=True)
    tests = CPU_TESTS[mid]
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
                       env=dict(env, ENG6_E_RECORD=rec, ENG6_PACKAGE_PARENT=pkg_parent), cwd=ROOT,
                       capture_output=True, text=True, timeout=600)
    rows = {r["key"]: r for r in json.load(open(rec))["rows"]}
    marker = "ENG6_MUTANT_LINE " + mid.split("_")[0]
    res = {"mutant": mid, "named_tests": tests, "pytest_exit": p.returncode,
           "summary": p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "",
           "failed_named_tests": [t for t in tests if f"{t} " in p.stdout or f"::{t}" in p.stdout],
           "marker_per_row": {k: marker in rows[k].get("mutant_markers", []) for k in keys},
           "rows": rows}
    res["killed"] = p.returncode != 0 and len(res["failed_named_tests"]) == len(tests)
    json.dump(res, open(os.path.join(OUT, f"{mid}.json"), "w"), indent=1)
    print(mid, "killed" if res["killed"] else "NOT KILLED", res["summary"], res["marker_per_row"])


if __name__ == "__main__":
    {"build": build, "cpu": cpu}[sys.argv[1]](sys.argv[2])
