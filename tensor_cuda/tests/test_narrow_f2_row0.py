"""NARROW-F2 K1: the exact row0 model (scripts/narrowf2_row0_model.py) on the tree under test, and on Build F's source.

NARROWF2_PACKAGE_PARENT names the tree (its src/kernels.cu is read); without it the worktree's tensor_cuda/ is used.
NARROWF2_RECORD_DIR, when set, receives each row's record with the NARROWF2 markers of the entry and kernel bodies.
Prior art: CERT C INT32-C; saturating arithmetic (C23 ckd_add, GCC/Clang __builtin_add_overflow).
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowf2_row0_model as m  # noqa: E402

TREE = os.environ.get("NARROWF2_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")
F_SRC = os.path.join(ROOT, "tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu")
ENTRIES = sorted(m.ENTRIES)
BETWEEN = [(-(1 << 31) - 1, m.INT_MAX, 1, m.INT_MAX - 1, 0), (-(1 << 32) + 4, m.INT_MAX, 1, m.INT_MAX - 1, 0)]


def record(name, res, entry, payload):
    d = os.environ.get("NARROWF2_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + ".json"), "w") as f:
            json.dump({"row": name, "markers": res["entries"][entry]["markers"], "payload": payload}, f, indent=1,
                      default=str)


@pytest.fixture(scope="module")
def res():
    with open(os.path.join(TREE, "src", "kernels.cu")) as f:
        return m.run(f.read())


@pytest.mark.parametrize("entry", ENTRIES)
def test_k1_exact_over_sample_and_proofs(entry, res):
    e = res["entries"][entry]
    record(f"k1_exact_{entry}", res, entry, {"failing": e["rows_failing"], "proofs": e["proofs"]})
    assert e["host"]["understood"] and e["kernel"]["matched"], (e["host"], e["kernel"])
    assert e["rows_failing"] == 0, e["rows_recorded"][:3]
    assert all(p["holds"] for p in e["proofs"]), e["proofs"]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("case", range(len(m.REV2)))
def test_k1_rev2_row0(entry, case, res):
    ok, got = m.check(res, entry, *m.REV2[case])
    record(f"k1_rev2_{entry}_{case}", res, entry, got)
    assert ok, got


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("case", range(len(BETWEEN)))
def test_k1_row0_between_2p31_and_bound(entry, case, res):
    ok, got = m.check(res, entry, *BETWEEN[case])
    record(f"k1_between_{entry}_{case}", res, entry, got)
    assert ok, got


@pytest.mark.parametrize("entry", ENTRIES)
def test_k1_build_f_fails_at_rev2_row0(entry):
    if not os.path.exists(F_SRC):
        pytest.skip("Build F's copied tree is absent")
    with open(F_SRC) as f:
        rf = m.run(f.read())
    e = rf["entries"][entry]
    assert not e["pass"] and not e["host"]["clamps"], e["host"]
    for case in range(3):
        ok, got = m.check(rf, entry, *m.REV2[case])
        assert not ok and got["model"]["events"], got
