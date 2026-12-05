import json
from pathlib import Path
import sys

arm = sys.argv[1]
r = json.loads((Path("/tmp/ds1t1_scratch") / arm / "outcomes.json").read_text())
test_module = "tensor_cuda/tests/test_apa_ds1_pitched.py"
r9 = "tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_"
want = "CUDA device required" if arm == "G1_PACKED" else "packed TensorCUDA build required"
assert r["collection_finished"] and r["exit"] in (0, 1), r["exit"]
assert r["engine"] == "/tmp/ds1t1_scratch/after/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so", r["engine"]
skips = [c for c in r["collection_outcomes"] if c["id"] == test_module]
assert len(skips) == 1 and skips[0]["outcome"] == "skipped" and skips[0]["reason"] == f"Skipped: {want}", skips
assert not any(node.startswith(test_module) for node in r["collected"])
phases = [p for p in r["phases"] if p["id"].startswith(r9)]
ids = {p["id"] for p in phases}
assert len(ids) == 2, phases
for node in sorted(ids):
    outcomes = {p["phase"]: p["outcome"] for p in phases if p["id"] == node}
    assert outcomes == dict(setup="passed", call="passed", teardown="passed"), outcomes
    print(node, outcomes)
print(test_module, skips[0]["reason"])
print(arm, "PASS")
