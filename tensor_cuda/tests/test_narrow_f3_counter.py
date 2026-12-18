"""NARROW-F3 L3: the exact model of the 12 blend loop counters on the tree under test (NARROWF3_PACKAGE_PARENT)."""
# Prior art: CERT C INT31-C, INT32-C; C17 6.3.1.8 and 6.5; mutation testing (DeMillo, Lipton and Sayward, 1978).
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowf3_counter_model as m  # noqa: E402

TREE = os.environ.get("NARROWF3_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")
B_SRC = os.path.join(ROOT, "tensor_cuda/build-narrowi1/B/src_root/tensor_cuda/src/kernels.cu")
SITES = [f"{k}#{i}" for k in m.KERNELS for i in range(6)]
BOUNDED = [s for s in SITES if s.endswith(("#0", "#2", "#4"))]


def record(name, s, payload):
    d = os.environ.get("NARROWF3_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, re.sub(r"[^\w]", "_", name) + ".json"), "w") as f:
            json.dump({"row": name, "markers": (s or {}).get("markers", []), "payload": payload}, f, indent=1,
                      default=str)


@pytest.fixture(scope="module")
def res():
    with open(os.path.join(TREE, "src", "kernels.cu")) as f:
        return m.run(f.read())


def rows_at(s, pred):
    return [r for r in s.get("rows", []) if pred(r)]


@pytest.mark.parametrize("kernel", m.KERNELS)
def test_l3_twelve_loops_and_masks_found(kernel, res):
    k = res["kernels"][kernel]
    assert k["loops_found"] == 6 and k["masks_found"] == 1, k


@pytest.mark.parametrize("site", SITES)
def test_l3_site_exact_and_proofs(site, res):
    s = m.site(res, site)
    record(f"l3_site_{site}", s, {k: v for k, v in (s or {}).items() if k != "rows"})
    assert s is not None and s["parsed"], s
    assert s["rows_failing"] == 0, s["failing"][:2]
    assert all(p["holds"] for p in s["proofs"]), s["proofs"]
    assert s["sample_spans_affine_space"], s
    assert all(r["union_equals_interval"] for r in s["rows"]), [r for r in s["rows"] if not r["union_equals_interval"]][:2]


@pytest.mark.parametrize("site", SITES)
def test_l3_kill_row_s_int_max(site, res):
    s = m.site(res, site)
    mine = rows_at(s or {}, lambda r: r["S"] == m.INT_MAX)
    record(f"l3_int_max_{site}", s, mine)
    assert s is not None and s["parsed"] and mine, s
    assert all(r["ok"] for r in mine), [r for r in mine if not r["ok"]][:2]


@pytest.mark.parametrize("site", BOUNDED)
def test_l3_kill_row_lo0_hiS(site, res):
    s = m.site(res, site)
    mine = rows_at(s or {}, lambda r: r["S"] == m.INT_MAX and r["lo"] == 0 and r["hi"] == r["S"])
    record(f"l3_lo0_hiS_{site}", s, mine)
    assert s is not None and s["parsed"] and len(mine) == 1, s
    assert mine[0]["ok"] and mine[0]["union_equals_interval"], mine


@pytest.mark.parametrize("site", ["apa_blend_softmax_kernel2#0", "apa_blend_softmax_kernel2#1"])
def test_l3_build_b_int_counter_fails_at_int_max(site):
    if not os.path.exists(B_SRC):
        pytest.skip("Build B's copied tree is absent")
    with open(B_SRC) as f:
        rb = m.run(f.read())
    s = m.site(rb, site)
    bad = rows_at(s, lambda r: r["S"] == m.INT_MAX and not r["ok"])
    assert s["declared"] == "int" and bad, s["declared"]
