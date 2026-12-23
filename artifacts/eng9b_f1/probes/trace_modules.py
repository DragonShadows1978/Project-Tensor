"""ENG9B-F1 L118: the test_fix6/7/8 host trace modules, their source strings unchanged, compile against this tree's
dlpack_operand.cpp and call synchronize() without arguments (stub CUDA symbols, no device). Prior art: those tests."""
import ast
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = "/mnt/ForgeRealm/tmp/eng9bf1_tmp/trace"
PYB = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src/include"
os.makedirs(D, exist_ok=True)
inc = subprocess.run(["python3-config", "--includes"], capture_output=True, text=True, check=True).stdout.split()
suf = subprocess.run(["python3-config", "--extension-suffix"], capture_output=True, text=True, check=True).stdout.strip()
out = {}
for n in (6, 7, 8):
    tree = ast.parse(open(f"{ROOT}/tc_signal/tests/test_fix{n}_findings.py").read())
    src = [c.value for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, str) and
           'm.def("synchronize", &tcs::synchronize_and_release_all)' in c.value and "PYBIND11_MODULE" in c.value]
    assert len(src) == 1, (n, len(src))
    name = re.search(r"PYBIND11_MODULE\((\w+)", src[0]).group(1)
    cpp = f"{D}/{name}.cpp"
    open(cpp, "w").write(src[0])
    r = subprocess.run(["g++", "-std=c++17", "-O1", "-shared", "-fPIC", cpp, f"-I{ROOT}/tc_signal/src",
                        f"-I{ROOT}/tc_signal/include", f"-I{PYB}", "-I/usr/local/cuda-12.6/include", *inc, "-pthread", "-o",
                        f"{D}/{name}{suf}"], capture_output=True, text=True, timeout=300)
    p = subprocess.run([sys.executable, "-B", "-c", f"import {name} as n; print('RET', n.synchronize())"],
                       env=dict(os.environ, PYTHONPATH=D), capture_output=True, text=True, timeout=60)
    out[f"test_fix{n}_findings.py"] = {"module": name, "compile_rc": r.returncode, "compile_err": r.stderr[-400:],
                                       "call_rc": p.returncode, "call_out": p.stdout.strip(), "call_err": p.stderr[-300:]}
ok = all(v["compile_rc"] == 0 and v["call_out"] == "RET None" for v in out.values())
json.dump({"verdict": "PASS" if ok else "FAIL", "modules": out}, open(f"{ROOT}/artifacts/eng9b_f1/TRACE_MODULES.json", "w"),
          indent=1)
print("trace modules", ok, out)
