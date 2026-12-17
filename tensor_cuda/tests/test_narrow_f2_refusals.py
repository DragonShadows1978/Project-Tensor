"""NARROW-F2 K3 (copy of test_narrow_f1_refusals.py, literals changed; probe scripts/narrowf2_probe.py): the R-F1, R-F5 and R-F6 rows (scripts/narrowf1_rows.py), and NARROW-I1's catalogue with R-F8's device
rows (scripts/narrowi1_rows.py), through the public Python API with host operands, CUDA hidden and ENG3's CUDA call
counter preloaded; one child per row.

NARROWF1_PACKAGE_PARENT names the package under test; NARROWF1_ARM (F, E, B or a mutant id; default F) selects the
expectation (E and B take each row's expect_old; rank-0 rows are not run on them); NARROWF1_RECORD_DIR, when set,
receives one JSON record per row.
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
import narrowf2_probe as probe  # noqa: E402
import narrowf1_rows as f1rows  # noqa: E402
import narrowi1_rows as i1rows  # noqa: E402

PKG_PARENT = os.environ.get("NARROWF1_PACKAGE_PARENT")
ARM = os.environ.get("NARROWF1_ARM", "F")
pytestmark = pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES") != "99" or not PKG_PARENT,
                                reason="NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT")


@pytest.fixture(scope="session")
def counter():
    return probe.build_counter()


def run(key, counter):
    rec = probe.run_row(os.path.abspath(PKG_PARENT), key, counter, ARM)
    d = os.environ.get("NARROWF1_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, key + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


def check(rec, exp):
    if exp[0] == "refuse":
        assert rec["outcome"] == "raised" and rec.get("exc_type") == "RuntimeError", rec
        assert rec["message"] == exp[1], rec["message"]
        assert rec["cuda_calls"] == 0, rec
    elif exp[0] == "returns":
        res = rec["result"][0] if rec["outcome"] == "returned" else {}
        assert rec["outcome"] == "returned" and res.get("shape") == list(exp[1]), rec
        assert rec["cuda_calls"] == 0, rec
        assert not exp[2] or res.get("numel", 1) == 0 or res.get("all_zero") is True, rec
    else:
        _, refused_prefix, next_prefix = exp
        assert not (rec["outcome"] == "raised" and rec["message"].startswith(refused_prefix)), rec["message"]
        assert rec["cuda_calls"] >= 1 or rec["outcome"] == "returned" or bool(
            next_prefix and rec.get("message", "").startswith(next_prefix)), rec


@pytest.mark.parametrize("key", list(f1rows.ROWS))
def test_f1_row(key, counter):
    rec = run(key, counter)
    if rec["verdict"] == "NOT RUN":
        pytest.skip(rec["verdict_reason"])
    check(rec, probe.expectation(f1rows.ROWS[key], ARM))


@pytest.mark.parametrize("key", list(i1rows.ROWS))
def test_i1_catalogue(key, counter):
    check(run(key, counter), i1rows.ROWS[key]["expect"])
