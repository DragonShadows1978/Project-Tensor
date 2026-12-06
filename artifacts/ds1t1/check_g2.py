import json
from pathlib import Path

scratch = Path("/tmp/ds1t1_scratch")
receipts = Path("artifacts/ds1t1")
r2 = Path("artifacts/ds1merge/r2")

def read(path):
    return json.loads(path.read_text())

verdict = read(receipts / "G2_COMPARE.json")
assert int((receipts / "G2_COMPARE.exit").read_text()) == int(not verdict["passed"])
allowed = "tensor_cuda/tests/test_apa_ds1_pitched.py"
for key, value in verdict.items():
    if not isinstance(value, list):
        continue
    if key == "unexpected":
        assert all(e["id"] == allowed for e in value), (key, value)
    elif key == "collection_changes":
        assert value == [allowed], (key, value)
    else:
        assert value == [], (key, value)
    print(f"{key}={value}")
for old, new in (("CPU_BEFORE", "G2_CPU"), ("DEFAULT_BEFORE", "G2_DEFAULT")):
    before = read(r2 / (old + ".json"))
    after = read(scratch / new / "outcomes.json")
    assert after["collection_finished"] and allowed not in before["collected"]
    assert all(e["id"] != allowed for e in before["collection_outcomes"])
    assert allowed not in after["collected"] and not any(n.startswith(allowed + "::") for n in after["collected"])
    skips = [e for e in after["collection_outcomes"] if e["id"] == allowed]
    assert [(e["outcome"], e["reason"]) for e in skips] == [("skipped", "Skipped: CUDA device required")], skips
    assert after["exit"] == before["exit"]
    print(new, skips[0]["reason"])
print("G2 PASS under the registered DS1PORT-T1 comparator rule")
