"""ENG6 G1 (orders/ENG6_OPERAND_CONTRACTS.md): int4 and embedding operand refusals, zero-extent division fixes and
admitted-metadata rows, through the public Python API with host operands, CUDA hidden, ENG3's CUDA call counter
preloaded. Each row runs in its own child (scripts/eng6_probe.py, rows in scripts/eng6_rows.py).

Build B's rows are this round's record artifacts/eng6/g1/B_cpu_probe.json (the same probe on Build B, CUDA hidden).
Named assertions for the mutants: artifacts/eng6/MUTANTS.json.

Prior art: LD_PRELOAD + dlsym(RTLD_NEXT) call counting (ENG3's counter, this repo); differential testing of two builds
(McKeeman, 1998, unverified -- lead to check); mutation testing (DeMillo, Lipton and Sayward, 1978).
"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PKG_PARENT = os.environ.get("ENG6_PACKAGE_PARENT", os.path.dirname(HERE))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)
import eng6_rows as rows  # noqa: E402

CPU_LANE = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
pytestmark = pytest.mark.skipif(not CPU_LANE, reason="ENG6 G1 runs with CUDA hidden (L58)")
B_RECORD = os.path.join(ROOT, "artifacts", "eng6", "g1", "B_cpu_probe.json")
REFUSE = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "refuse")
EMPTY = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "empty")
SAME = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "same_as_B")


@pytest.fixture(scope="session")
def e_rows(tmp_path_factory):
    if os.environ.get("ENG6_E_RECORD"):
        with open(os.environ["ENG6_E_RECORD"]) as f:
            return {r["key"]: r for r in json.load(f)["rows"]}
    out = tmp_path_factory.mktemp("eng6_probe") / "E_rows.json"
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(SCRIPTS, "eng6_probe.py"),
                        os.path.abspath(PKG_PARENT), str(out)], capture_output=True, text=True, timeout=1500)
    assert p.returncode == 0, p.stderr[-3000:]
    with open(out) as f:
        return {r["key"]: r for r in json.load(f)["rows"]}


@pytest.fixture(scope="session")
def b_rows():
    with open(B_RECORD) as f:
        return {r["key"]: r for r in json.load(f)["rows"]}


@pytest.mark.parametrize("key", REFUSE)
def test_g1_refusal(key, e_rows, b_rows):
    row, e = rows.ROWS[key], e_rows[key]
    msg = e.get("message", "")
    assert e["outcome"] == "raised" and e.get("exc_type") == "RuntimeError", (key, e)
    assert msg.startswith(row["entry"] + ":"), msg
    for s in row["expect"][1]:
        assert s in msg, (s, msg)
    assert e["cuda_calls"] == 0, (key, e)
    if "sibling" in row:
        assert b_rows[row["sibling"]]["cuda_calls"] == e["cuda_calls"], (key, b_rows[row["sibling"]], e)


@pytest.mark.parametrize("key", EMPTY)
def test_g1_empty(key, e_rows, b_rows):
    row, e = rows.ROWS[key], e_rows[key]
    _, shape, sibling = row["expect"]
    assert e["outcome"] == "returned", (key, e)
    assert e["result"]["shape"] == shape and e["result"]["device"] == "cpu", (key, e)
    sib = b_rows[sibling]
    assert sib["outcome"] == "returned" and sib["cuda_calls"] == e["cuda_calls"], (key, sib, e)


@pytest.mark.parametrize("key", SAME)
def test_g1_admitted_unchanged(key, e_rows, b_rows):
    e, b = e_rows[key], b_rows[key]
    for k in ("outcome", "exc_type", "message", "result", "cuda_calls"):
        assert e.get(k) == b.get(k), (key, k, b.get(k), e.get(k))


def test_g1_build_b_record_complete(b_rows):
    assert set(b_rows) == set(rows.ROWS)


def test_g1_storage_free_stats_entry():
    code = ("import sys, json; sys.path.insert(0, %r); import tensor_cuda as tc\n"
            "print(json.dumps(dict(tc._C._storage_free_stats())))" % os.path.abspath(PKG_PARENT))
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == {"failures": 0, "last_error": None}
