import json
from pathlib import Path

scratch = Path("/tmp/ds1t1r2_scratch")
receipts = Path("artifacts/ds1t1/r2")
r2 = Path("artifacts/ds1merge/r2")
allowed = "tensor_cuda/tests/test_apa_ds1_pitched.py"
r9 = "tensor_cuda/tests/test_apa_p1f1_cpu.py::test_r9_"


def read(path):
    return json.loads(path.read_text())


verdict = read(receipts / "G2B_COMPARE.json")
assert int((receipts / "G2B_COMPARE.exit").read_text()) == int(not verdict["passed"])
for key, value in verdict.items():
    if not isinstance(value, list):
        continue
    if key == "unexpected":
        assert all(e["id"] == allowed or e["id"].startswith(allowed + "::") for e in value), (key, value)
    elif key == "collection_changes":
        assert all(v == allowed or v.startswith(allowed + "::") for v in value), (key, value)
    else:
        assert value == [], (key, value)
    print(f"{key}={value}")
for old, new in (("CPU_BEFORE", "G2B_CPU"), ("DEFAULT_BEFORE", "G2B_DEFAULT")):
    before = read(r2 / (old + ".json"))
    after = read(scratch / new / "outcomes.json")
    assert after["collection_finished"] and after["exit"] == before["exit"], (after["exit"], before["exit"])
    assert not any(n == allowed or n.startswith(allowed + "::") for n in before["collected"])
    assert all(e["id"] != allowed for e in before["collection_outcomes"])
    assert not any(n.startswith(allowed + "::") for n in after["collected"])
    skips = [e for e in after["collection_outcomes"] if e["id"] == allowed]
    assert [(e["outcome"], e["reason"]) for e in skips] == [("skipped", "Skipped: CUDA device required")], skips
    print(new, "exit", after["exit"], "|", allowed, skips[0]["outcome"], skips[0]["reason"])
    if new == "G2B_CPU":
        assert after["engine"] == "/tmp/ds1t1r2_after/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
        phases = sorted((p["id"], p["phase"], p["outcome"], p["reason"]) for p in after["phases"] if p["id"].startswith(r9))
        prior = sorted((p["id"], p["phase"], p["outcome"], p["reason"]) for p in before["phases"] if p["id"].startswith(r9))
        assert phases == prior and len({p[0] for p in phases}) == 2, (phases, prior)
        assert all(o == "passed" for i, _, o, _ in phases if i.endswith("before_allocating")), phases
        print("engine", after["engine"])
        for row in phases:
            print(*row)
print("counts", verdict["counts"])
print("G2 PASS under the registered DS1PORT-T1 pass rule")
