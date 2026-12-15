"""NARROW-I1 G5: the CPU arithmetic models (scripts/narrowi1_models.py) against the source of the tree under test.

NARROWI1_PACKAGE_PARENT names the tree (its src/kernels.cu is read); without it the worktree's tensor_cuda/ is used.
(i) is asserted for every model; (ii) fails only on a GPU-line verdict the model does not reproduce, and is reported
provisional until the lead's lines run.
Prior art: two's-complement modular narrowing (ISO C++20 [conv.integral]); CERT C INT31-C.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowi1_models as models  # noqa: E402

TREE = os.environ.get("NARROWI1_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")


@pytest.fixture(scope="module")
def src():
    with open(os.path.join(TREE, "src", "kernels.cu")) as f:
        return f.read()


@pytest.mark.parametrize("mid", models.REGISTERED + ["D6c", "D8c", "D10c", "D6b", "D7", "D8a"])
def test_g5_model_refusal_predicate(mid, src):
    m = models.run_model(src, mid)
    assert m["check_label"] is not None, (mid, m["checks_in_order"])
    bad = [r for r in m["rows"] if "violation" in r]
    assert m["i_pass"] and not bad, bad


@pytest.mark.parametrize("mid", sorted(models.GPU_FIT))
def test_g5_model_gpu_fit(mid):
    g = models.gpu_compare(mid)
    assert g["status"] in ("provisional", "reproduced"), g
