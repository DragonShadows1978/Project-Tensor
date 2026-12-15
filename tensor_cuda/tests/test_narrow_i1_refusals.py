"""NARROW-I1 G2/G3: refusals of narrowed extents and scalars, and their INT_MAX / INT_MAX + 1 boundary pairs, through
the public Python API with host operands, CUDA hidden (CUDA_VISIBLE_DEVICES=99) and ENG3's CUDA call counter preloaded.
Each row runs in its own child (scripts/narrowi1_probe.py; rows in scripts/narrowi1_rows.py).

NARROWI1_PACKAGE_PARENT names the package under test (a build's copied tree); NARROWI1_RECORD_DIR, when set, receives
one JSON record per row (mutant runs read the markers from it).
Prior art: LD_PRELOAD + dlsym(RTLD_NEXT) call counting (ENG3's counter, this repo); boundary-value analysis (Myers,
1979); mutation testing (DeMillo, Lipton and Sayward, 1978).
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowi1_probe as probe  # noqa: E402
import narrowi1_rows as rows  # noqa: E402

PKG_PARENT = os.environ.get("NARROWI1_PACKAGE_PARENT")
pytestmark = pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") != "99" or not PKG_PARENT,
                                reason="NARROW-I1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWI1_PACKAGE_PARENT")
REFUSE = sorted(k for k, r in rows.ROWS.items() if r["group"] in ("G2", "G2+"))
BOUNDARY = sorted(k for k, r in rows.ROWS.items() if r["group"] == "G3")


@pytest.fixture(scope="session")
def counter():
    return probe.build_counter()


def run(key, counter):
    rec = probe.run_row(os.path.abspath(PKG_PARENT), key, counter)
    d = os.environ.get("NARROWI1_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, key + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


@pytest.mark.parametrize("key", REFUSE)
def test_g2_refusal(key, counter):
    rec, row = run(key, counter), rows.ROWS[key]
    assert rec["outcome"] == "raised" and rec.get("exc_type") == "RuntimeError", rec
    assert rec["message"] == row["expect"][1], rec["message"]
    assert rec["message"].startswith(row["entry"] + ": "), rec["message"]
    assert rec["cuda_calls"] == 0, rec


@pytest.mark.parametrize("key", BOUNDARY)
def test_g3_boundary(key, counter):
    rec, row = run(key, counter), rows.ROWS[key]
    if row["expect"][0] == "refuse":
        assert rec["outcome"] == "raised" and rec.get("exc_type") == "RuntimeError", rec
        assert rec["message"] == row["expect"][1] and rec["cuda_calls"] == 0, rec
        return
    _, refused_prefix, next_prefix = row["expect"]
    assert not (rec["outcome"] == "raised" and rec["message"].startswith(refused_prefix)), rec["message"]
    reached = rec["cuda_calls"] >= 1 or rec["outcome"] == "returned" or bool(
        next_prefix and rec.get("message", "").startswith(next_prefix))
    assert reached, rec
