"""ENG6 G1 (orders/ENG6_OPERAND_CONTRACTS.md): int4 and embedding operand refusals, zero-extent division fixes and
admitted-metadata rows, through the public Python API with host operands, CUDA hidden, ENG3's CUDA call counter
preloaded. Each row runs in its own child (scripts/eng6_probe.py, rows in scripts/eng6_rows.py).

Build B's rows are ENG6-F3's record artifacts/eng6/g1/B_cpu_probe_F3.json (the same probe on Build B, CUDA hidden).
Named assertions for the mutants: artifacts/eng6/MUTANTS.json. A precomputed record (ENG6_E_RECORD) is used only when
its module sha256 equals ENG6_E_RECORD_MODULE_SHA256 and the module under ENG6_PACKAGE_PARENT.

Prior art: LD_PRELOAD + dlsym(RTLD_NEXT) call counting (ENG3's counter, this repo); differential testing of two builds
(McKeeman, 1998, unverified -- lead to check); mutation testing (DeMillo, Lipton and Sayward, 1978).
"""
import hashlib
import json
import os
import re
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
B_RECORD = os.path.join(ROOT, "artifacts", "eng6", "g1", "B_cpu_probe_F3.json")
REFUSE = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "refuse")
EMPTY = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "empty")
SAME = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "same_as_B")
EMPTY_SAME = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "empty_same_as_B")
ZEROS = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "zeros")
EMPTY_NO_CALLS = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "empty_no_calls")
OVERFLOW = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] in ("overflow", "overflow_same_as_B"))
VALUE = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "value")
RAISES = sorted(k for k, r in rows.ROWS.items() if r["expect"][0] == "raises")
OVERFLOW_TEXT = "byte size overflows int64"


def module_sha(pkg_parent):
    d = os.path.join(pkg_parent, "tensor_cuda")
    so = [n for n in os.listdir(d) if n.startswith("_tensor_cuda") and n.endswith(".so")]
    assert len(so) == 1, (d, so)
    with open(os.path.join(d, so[0]), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@pytest.fixture(scope="session")
def e_rows(tmp_path_factory):
    if os.environ.get("ENG6_E_RECORD"):
        with open(os.environ["ENG6_E_RECORD"]) as f:
            rec = json.load(f)
        want = os.environ.get("ENG6_E_RECORD_MODULE_SHA256")
        assert want and rec.get("module_sha256") == want == module_sha(os.path.abspath(PKG_PARENT)), (
            "ENG6_E_RECORD not bound to the expected module", rec.get("module_sha256"), want)
        return {r["key"]: r for r in rec["rows"]}
    out = tmp_path_factory.mktemp("eng6_probe") / "E_rows.json"
    shim = tmp_path_factory.mktemp("eng6_shim")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(SCRIPTS, "eng6_probe.py"),
                        os.path.abspath(PKG_PARENT), str(out), "--shim-dir", str(shim)], capture_output=True,
                       text=True, timeout=1500)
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
    _, shape, sibling, dtype = row["expect"]
    assert e["outcome"] == "returned", (key, e)
    assert e["result"]["shape"] == shape and e["result"]["device"] == "cpu", (key, e)
    assert e["result"]["dtype"] == dtype, (key, e)
    sib = b_rows[sibling]
    assert sib["outcome"] == "returned" and sib["cuda_calls"] == e["cuda_calls"], (key, sib, e)


@pytest.mark.parametrize("key", EMPTY_SAME)
def test_g1_empty_same_as_b(key, e_rows, b_rows):
    row, e, b = rows.ROWS[key], e_rows[key], b_rows[key]
    _, shape, dtype = row["expect"]
    assert e["outcome"] == "returned", (key, e)
    assert e["result"] == {"shape": shape, "dtype": dtype, "device": "cpu"}, (key, e)
    assert e.get("values", {}).get("nbytes") == 0, (key, e)
    for k in ("outcome", "exc_type", "message", "result", "cuda_calls"):
        assert e.get(k) == b.get(k), (key, k, b.get(k), e.get(k))


@pytest.mark.parametrize("key", ZEROS)
def test_g1_zero_filled(key, e_rows, b_rows):
    row, e = rows.ROWS[key], e_rows[key]
    _, shape, dtype, two_stage = row["expect"]
    n = 1
    for d in shape:
        n *= d
    want = {"shape": shape, "dtype": dtype, "device": "cpu"}
    assert e["outcome"] == "returned" and e["result"] == want, (key, e)
    assert e["values"]["nbytes"] == n * 4 and e["values"]["all_zero"] is True, (key, e)
    assert e["cuda_calls"] == 0, (key, e)
    t = e_rows[two_stage]
    assert t["outcome"] == "returned" and t["result"] == want and t["values"] == e["values"], (key, t, e)
    assert b_rows[two_stage]["values"] == e["values"], (key, b_rows[two_stage], e)


@pytest.mark.parametrize("key", EMPTY_NO_CALLS)
def test_g1_empty_no_calls(key, e_rows):
    row, e = rows.ROWS[key], e_rows[key]
    _, shape, dtype = row["expect"]
    assert e["outcome"] == "returned" and e["result"] == {"shape": shape, "dtype": dtype, "device": "cpu"}, (key, e)
    assert e.get("values", {}).get("nbytes") == 0 and e["cuda_calls"] == 0, (key, e)


HOST_LAUNCH = {  # ENG8-H R-H6 (A1-2): Build B's recorded host launch; Build E refuses at the same step
    "apa_selective_attention-f3_splitk_parts_65535_admitted", "apa_selective_attention_sink-f3_splitk_parts_65535_admitted",
    "avg_pool2d-admitted", "col2im-admitted", "embedding-admitted", "embedding-admitted_rank1_weight",
    "fused_sdpa_noncausal-f3_Lq_intmax_heavy", "gated_delta_step-admitted", "im2col-admitted", "int4_dequant-admitted",
    "int4_dequant-admitted_gs_eq_K", "int4_dequant-admitted_symmetric", "int4_linear-admitted",
    "int4_linear-admitted_gs_eq_K", "int4_linear-admitted_symmetric", "int4_linear_fused-admitted",
    "int4_linear_fused-admitted_gs_eq_K", "int4_linear_fused-admitted_symmetric", "kv_int4_pack-admitted",
    "kv_int4_unpack-admitted", "max_pool2d-admitted", "mxfp4_linear-admitted"}


def _guard_at_b_step(e, b):
    m = re.match(r"CUDA error at (.+?): ", b.get("message") or "")
    return bool(m) and type(e.get("cuda_calls")) is int and e["cuda_calls"] == 0 and bool(  # ENG8H-F1 R-HF8
        re.fullmatch(re.escape(m.group(1)) + r"\w*: \S+ must be a CUDA tensor \(got host storage\)", e.get("message") or ""))


@pytest.mark.parametrize("key", SAME)
def test_g1_admitted_unchanged(key, e_rows, b_rows):
    e, b = e_rows[key], b_rows[key]
    guarded = key in HOST_LAUNCH and _guard_at_b_step(e, b)  # ENG8-H R-H6
    for k in ("outcome", "exc_type", "message", "result", "cuda_calls"):
        if guarded and k in ("message", "cuda_calls"):  # ENG8-H R-H6
            continue
        assert e.get(k) == b.get(k), (key, k, b.get(k), e.get(k))


def test_g1_build_b_record_complete(b_rows):
    assert set(b_rows) == set(rows.ROWS)


def test_g1_storage_free_stats_entry():
    code = ("import sys, json; sys.path.insert(0, %r); import tensor_cuda as tc\n"
            "print(json.dumps(dict(tc._C._storage_free_stats())))" % os.path.abspath(PKG_PARENT))
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == {"failures": 0, "last_error": None}


@pytest.mark.parametrize("key", OVERFLOW)
def test_g1_overflow_refused(key, e_rows, b_rows):
    row, e = rows.ROWS[key], e_rows[key]
    assert e["outcome"] == "raised" and e.get("exc_type") == "OverflowError", (key, e)
    assert OVERFLOW_TEXT in e.get("message", "") and e["cuda_calls"] == 0, (key, e)
    if row["expect"][0] == "overflow_same_as_B":
        b = b_rows[key]
        for k in ("outcome", "exc_type", "message", "result", "cuda_calls"):
            assert e.get(k) == b.get(k), (key, k, b.get(k), e.get(k))


@pytest.mark.parametrize("key", VALUE)
def test_g1_value(key, e_rows):
    row, e = rows.ROWS[key], e_rows[key]
    assert e["outcome"] == "returned" and e.get("value") == row["expect"][1], (key, e)
    assert e["cuda_calls"] == 0, (key, e)


@pytest.mark.parametrize("key", RAISES)
def test_g1_raises(key, e_rows):
    row, e = rows.ROWS[key], e_rows[key]
    _, exc_type, subs = row["expect"]
    assert e["outcome"] == "raised" and e.get("exc_type") == exc_type, (key, e)
    for s in subs:
        assert s in e.get("message", ""), (s, e)
    assert e["cuda_calls"] == 0, (key, e)
