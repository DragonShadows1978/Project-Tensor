"""NARROW-I1 G5: the CPU arithmetic models (scripts/narrowi1_models.py) against the source of the tree under test.

NARROWI1_PACKAGE_PARENT names the tree (its src/kernels.cu is read); without it the worktree's tensor_cuda/ is used.
(i) is asserted for every model; (ii) fails only on a GPU-line verdict the model does not reproduce, and is reported
provisional until the lead's lines run.
Prior art: two's-complement modular narrowing (ISO C++20 [conv.integral]); CERT C INT31-C.
"""
import json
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
# NARROW-F3 A1-2
def test_g5_model_gpu_fit(mid):
    g = models.gpu_compare(mid)
    with open(os.path.join(ROOT, "artifacts/narrowf3/G5_II.json")) as f:
        rec = {r["case"]: r for r in json.load(f)["rows"]}[mid]
    assert g["status"] == rec["status"], (g, rec)
    assert g.get("observed_B_effect") == rec["observed_effect"], (g, rec)
    assert g["predicted_B_effect"] == rec["predicted_effect"], (g, rec)


T1_MUTATIONS = {
    "D8d_value_0": ("D8d", '/ 8)", bytes);', '/ 8)", 0);'),
    "D2_if_false": ("D2", 'check_int_value("apa_blend_softmax", "S', 'if (false) check_int_value("apa_blend_softmax", "S'),
    "D2_if_false_split": ("D2", '  check_int_value("apa_blend_softmax", "S',
                          '  if (false)\n    check_int_value("apa_blend_softmax", "S'),
}


@pytest.mark.parametrize("name", sorted(T1_MUTATIONS))
def test_g5_t1_in_memory_mutation_caught(name, src):
    mid, orig, mut = T1_MUTATIONS[name]
    assert src.count(orig) == 1, (name, src.count(orig))
    m = models.run_model(src.replace(orig, mut), mid)
    assert not m["i_pass"], m


def test_g5_t2_d8d_inputs_reach_the_bytes_check(src):
    m = models.run_model(src, "D8d")
    for r in m["rows"]:
        ops = r["operands"]
        assert ops["K"] % ops["group_size"] == 0 and r["reaches_own_check"], r
        assert ops["bytes"] == r["value"] and r["own_check_refuses"] == (r["value"] > models.INT_MAX), r


@pytest.mark.parametrize("mid", ["D6a", "D8a", "D10a"])
def test_g5_t3_grid_y_limit_predicts_invalid_launch(mid, src):
    m = models.run_model(src, mid)
    for r in m["rows"]:
        gy = (r["operands"]["M"] + models.TILE - 1) // models.TILE
        assert gy > models.GRID_Y_MAX and r["effect_on_B"] == "invalid launch", r
