"""CARRY-PROM-REV1 F01 and F02 host refusal precedence."""
# Project-Tensor APA-P1-D and CARRY-I1 (2026) recording package and dispatch fixtures.
# xUnit Test Patterns (2007), test spies, unverified — lead to check. F1 pins exact refusals.
from unittest.mock import Mock

import pytest

import test_apa_p1d_policy as policy
from test_carry_i1_dispatch import select, setup_call


REASON = "bulk_bits=2: packed storage covers 4-bit bulk only"
DENSE = "TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)"
OFF = "apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)"


@pytest.mark.parametrize("carry", [None, "partition", "row"])
def test_reason(monkeypatch, carry):
    ns = policy.make_package(monkeypatch)
    select(monkeypatch, carry)
    guard = Mock(wraps=ns.packed._check_dense_carry)
    monkeypatch.setattr(ns.packed, "_check_dense_carry", guard)
    assert ns.packed.packed_ineligible_reason(policy.keys(), 2) == REASON
    guard.assert_not_called()
    assert ns.rec.calls == []


@pytest.mark.parametrize("carry", [None, "partition", "row"])
def test_explicit_packed(monkeypatch, carry):
    ns = policy.make_package(monkeypatch)
    select(monkeypatch, carry)
    with pytest.raises(ValueError) as exc:
        ns.sp2.quantize_sp2_keys(policy.keys(), 2, storage="packed")
    assert exc.type is ValueError
    assert str(exc.value) == f"apa_sp2: storage='packed' cannot be honoured: {REASON}"
    assert ns.rec.calls == []


@pytest.mark.parametrize("carry", ["partition", "row"])
@pytest.mark.parametrize("storage", [None, "packed"])
def test_dense_fallback(monkeypatch, carry, storage):
    ns = policy.make_package(monkeypatch)
    select(monkeypatch, carry)
    if storage is None:
        monkeypatch.delenv("TC_APA_SP_STORAGE", raising=False)
    else:
        monkeypatch.setenv("TC_APA_SP_STORAGE", storage)
    with pytest.raises(ValueError) as exc:
        ns.sp2.quantize_sp2_keys(policy.keys(), 2)
    assert exc.type is ValueError
    assert str(exc.value) == DENSE
    assert ns.rec.calls == []


@pytest.mark.parametrize("carry", ["partition", "row"])
@pytest.mark.parametrize("enabled", [False, True])
def test_dense_switch(monkeypatch, tmp_path, carry, enabled):
    ns, call, _ = setup_call(monkeypatch, tmp_path, "dense", 1)
    select(monkeypatch, carry)
    if not enabled:
        monkeypatch.delenv("TC_APA_SP")
    expected = ValueError if enabled else RuntimeError
    with pytest.raises(expected) as exc:
        call()
    assert exc.type is expected
    assert str(exc.value) == (DENSE if enabled else OFF)
    assert ns.rec.calls == []
