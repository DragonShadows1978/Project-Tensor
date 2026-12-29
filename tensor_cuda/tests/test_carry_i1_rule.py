"""CARRY-I1 K3 split, boundary, captured membership and equality rows."""
# Project-Tensor PX1 and CARRY-S0 DESIGN.md (2026), exact example and SPQ3 witnesses.
# TurboQuant (2025, arXiv 2504.19874) rotated codes, IEEE 754 (2008) binary32.
# Thinking Machines Lab (2025), batch invariance. External sources unverified — lead to check.
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from carry_i1_reference import CHUNK, VISIBLE, refine_mask


ROOT = Path(__file__).resolve().parents[2]
CAPTURES = Path("/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/"
                "tensor_fork_apa_wt_spq3/artifacts/apa_spq3/captures")
OPERANDS_SHA = "7e89cbd04e4c319b4612127dcb0b98e4b70fe0749d2fdf796b51ea3852bcb673"


def record(**values):
    print("CARRYI1_K3", json.dumps(values, sort_keys=True))


@pytest.mark.parametrize("visible", VISIBLE)
@pytest.mark.parametrize("rule", ["row", "partition"])
def test_call_split(rule, visible):
    rng = np.random.default_rng(20261226 + visible)
    scores = rng.standard_normal((CHUNK + 1, visible + 1), dtype=np.float32)
    scores[-2, -1] = 100
    delta = np.float32(1)
    decode = refine_mask(scores[-2:-1, :visible], delta, rule)
    first = refine_mask(scores[-2:], delta, rule)
    last = refine_mask(scores[:-1, :visible], delta, rule)
    for mask in (decode, first, last):
        for i, row in enumerate(mask):
            n = mask.shape[-1] - len(mask) + i + 1
            assert row[:n].any() and not row[:n].all() and not row[n:].any()
    np.testing.assert_array_equal(decode[0], first[0, :visible])
    np.testing.assert_array_equal(decode[0], last[-1])
    record(row="call_split", rule=rule, visible=visible, chunk=CHUNK, selected=int(decode.sum()))


def test_split_all_short_prefixes():
    scores = np.random.default_rng(20261226).standard_normal((2048, 2048), dtype=np.float32)
    split = refine_mask(scores, 1, "split")
    for rule in ("row", "partition"):
        np.testing.assert_array_equal(split, refine_mask(scores, 1, rule))
    for n in range(1, 2049):
        assert not split[n-1, n:].any()
        for rule in ("split", "row", "partition"):
            actual = refine_mask(scores[n-1:n, :n], 1, rule)
            np.testing.assert_array_equal(split[n-1, :n], actual[0])
    record(row="short", lengths=2048, selected=int(split.sum()))


def test_px1():
    scores = np.zeros((2, 2050), np.float32)
    scores[:, 0] = 3
    dec = refine_mask(scores[:1, :2049], 1, "split")
    pre = refine_mask(scores, 1, "split")
    np.testing.assert_array_equal(np.flatnonzero(dec[0]), [0, 2048])
    np.testing.assert_array_equal(np.flatnonzero(pre[0]), [0])
    for rule, expected in (("row", pre[0, :2049]), ("partition", dec[0])):
        np.testing.assert_array_equal(refine_mask(scores, 1, rule)[0, :2049], expected)
        np.testing.assert_array_equal(refine_mask(scores[:1, :2049], 1, rule)[0], expected)
    record(row="PX1", decode=[0, 2048], first=[0], delta=1)


# Project-Tensor (2026) scripts/carry_s0_model.py:196-215,226-248,260-261,328-340.
@pytest.mark.parametrize("layer,kv,head,p,j", [(0, 6, 25, 2048, 2048), (7, 0, 1, 2328, 1889)],
                         ids=["SP4-L00", "SP4-L07-tie"])
def test_captured(monkeypatch, layer, kv, head, p, j):
    if not CAPTURES.exists():
        pytest.skip(f"SPQ3 capture folder absent at {CAPTURES}")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import carry_s0_model as model
    inv = ROOT / "artifacts/carry_s0/OPERANDS.json"
    assert model.sha(inv) == OPERANDS_SHA
    inventory = model.read(inv)
    assert str(CAPTURES) == inventory["roots"]["SPQ3"]
    monkeypatch.setitem(model.INPUT, "SPQ3", CAPTURES)
    for name in ("apa_sp1_reference", "apa_sp1_1_reference", "carry_packed"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name))
    model.references()
    q, k, pins = model.operands("sp4", layer, inventory)
    assert q.shape == (32, 8192, 128) and k.shape == (8, 8192, 128) and head // 4 == kv
    rotation = model.rotations[kv]
    codes, norm, packed_sha = model.prepare(model.expand(k[kv, :p+1]), rotation)
    query = model.rotate(model.expand(q[head, p:p+1]), rotation)
    scores = model.full_scores(query, codes, norm)
    assert np.isfinite(scores).all() and scores.shape == (1, p+1)
    r = refine_mask(scores, model.delta, "row")
    part = refine_mask(scores, model.delta, "partition")
    b = scores[0, j]
    rt = scores[0, :j+1].max() - model.delta
    pt = scores[0, (j//2048)*2048:j+1].max() - model.delta
    assert 0 < r.sum() <= part.sum() < p + 1
    if layer == 0:
        assert b == np.float32(6.3901372)
        assert pt <= b < rt and part[0, j] and not r[0, j]
    else:
        assert pt == b == rt == np.float32(4.1968631744)
        assert part[0, j] and r[0, j]
    record(row="SP4", layer=layer, kv=kv, head=head, p=p, j=j, sha256=pins, packed_sha256=packed_sha,
           bulk=float(b), row_threshold=float(rt), partition_threshold=float(pt), delta=float(model.delta),
           partition=bool(part[0, j]), whole_row=bool(r[0, j]))
