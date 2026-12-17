"""NARROW-F1 F2: the arithmetic models (scripts/narrowf1_models.py) of the gather midpoint, the blend column loops and the
int4/intn tile counters, read from the tree under test, and Build B's forms on REV1B's operands.

NARROWF1_PACKAGE_PARENT names the tree (its src/kernels.cu is read); without it the worktree's tensor_cuda/ is used.
NARROWF1_RECORD_DIR, when set, receives each site's rows (mutant runs read the marker from the matched source line).
Prior art: C17 6.3.1.8 and 6.5 (conversions, signed overflow); CERT C INT32-C; Bloch (2006) for the midpoint.
"""
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowf1_models as models  # noqa: E402

TREE = os.environ.get("NARROWF1_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")
B_SRC = os.path.join(ROOT, "tensor_cuda/build-narrowi1/B/src_root/tensor_cuda/src/kernels.cu")
SITES = (["apa_qg_kernel:mid"] + [f"{k}#{i}" for k in ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel")
                                  for i in range(6)]
         + [f"{k}:{v}" for k in ("int4_gemm_fused_kernel", "intn_gemm_fused_kernel") for v in ("k0", "kx", "kw")])
OVERFLOW_SITES = [s for s in SITES if not s.endswith((":kx", ":kw"))]


def load(path):
    with open(path) as f:
        return models.run(f.read())


@pytest.fixture(scope="module")
def rows():
    return load(os.path.join(TREE, "src", "kernels.cu"))


@pytest.fixture(scope="module")
def b_rows():
    if not os.path.exists(B_SRC):
        pytest.skip("Build B's copied tree is absent")
    return load(B_SRC)


@pytest.mark.parametrize("site", SITES)
def test_f2_site_in_range(site, rows):
    mine = [r for r in rows if r["site"] == site]
    d = os.environ.get("NARROWF1_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, re.sub(r"[^\w]", "_", site) + ".json"), "w") as f:
            json.dump({"site": site, "rows": mine, "markers": sorted({m for r in mine for m in re.findall(
                r"NARROWF1 f\w+", r.get("source_line", ""))})}, f, indent=1)
    assert mine and all(r["match_ok"] for r in mine), (site, [r for r in rows if not r["match_ok"]][:3])
    bad = [r for r in mine if not r["in_range"]]
    assert not bad, bad[:3]


@pytest.mark.parametrize("site", OVERFLOW_SITES)
def test_f2_build_b_overflows_on_rev1b_operands(site, b_rows):
    mine = [r for r in b_rows if r["site"] == site and r.get("rev1b_operand")]
    assert mine and any(not r["in_range"] for r in mine), mine


def test_f2_rev1b_recorded_values(b_rows):
    g = next(r for r in b_rows if r["site"] == "apa_qg_kernel:mid" and r["rev1b_operand"] and r["path"] == "right")
    assert g["first_overflow"]["sum"] == 2415919105 and g["first_overflow"]["mid_evaluated"] == -939524096, g
    j = next(r for r in b_rows if r["site"] == "apa_blend_softmax_kernel2#0" and r["rev1b_operand"])
    assert j["events"][0]["exact"] == 2147483648 and (j["lo"], j["tid"]) == (2147483646, 2), j
    u = next(r for r in b_rows if r["site"] == "apa_blend_softmax_kernel2#1" and r["rev1b_operand"])
    assert u["j_last"] == 2147483392 and u["events"][0]["exact"] == 2147483648, u
    for k, K in (("int4_gemm_fused_kernel:k0", 2147483646), ("intn_gemm_fused_kernel:k0", 2147483647)):
        t = next(r for r in b_rows if r["site"] == k and r["K"] == K)
        assert t["k0_last"] == 2147483632 and t["events"][0]["exact"] == 2147483648, t


def test_f2_midpoint_equals_reference_where_build_b_is_defined(rows):
    g = [r for r in rows if r["site"] == "apa_qg_kernel:mid"]
    assert g and all(r["equals_reference_where_defined"] for r in g), g
