"""Historical pytest cases from tensor_cuda/tests/test_apa_p1f2_cpu.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import dataclasses
import hashlib
import importlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import types
from types import MappingProxyType
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("APA_P1F2_SRC", ROOT / "tensor_cuda/tensor_cuda"))
PINNED = ROOT / "artifacts/apa_p1d/packed_e_q_table.json"
BASE_TREE = Path(os.environ.get("APA_P1F2_BASE_TREE", "/tmp/apap1f2_treeF0"))
NVCC = Path("/usr/local/cuda-12.6/bin/nvcc")
INT_MAX = 2**31 - 1
_COUNTER = itertools.count()


class FakeTensor:
    def __init__(self, shape, dtype="float32", device="cuda:0", tag="tensor"):
        self.shape, self.dtype, self.device, self.tag = tuple(shape), dtype, device, tag
        self.revision = 0

    @property
    def ndim(self):
        return len(self.shape)


def make_package(monkeypatch):
    calls = []
    name = f"tcp1f2_{next(_COUNTER)}"
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(SRC)]
    quant = types.ModuleType(name + ".quant")

    def _tables(D, bits, H, rot, device):
        calls.append(("tables", D, bits, H))
        return ("R", "CB", "BND")

    def _quantize_keys(k, *tables):
        calls.append(("quantize_dense", k.shape))
        return FakeTensor(k.shape, k.dtype, k.device, tag="dense_kq")
    quant._tables, quant._quantize_keys = _tables, _quantize_keys

    class FakeWorkspace:
        def __init__(self, k, capacity, *, fmt):
            calls.append(("allocate", tuple(k.shape), capacity, fmt))
            B, H, S, D = k.shape
            self.fmt, self.capacity, self.valid_rows = fmt, capacity, 0
            self.codes = FakeTensor((B, H, capacity, D // 2), "uint8", k.device, "codes")
            self.scales = FakeTensor((B, H, capacity), "float32", k.device, "norms")
            self.rotation = FakeTensor((H, D, D))
            self.codebook = FakeTensor((16,))
            self.boundaries = FakeTensor((15,))
            self.append(k)

        @property
        def packed(self):
            return (self.codes, self.scales, self.rotation, self.codebook)

        def append(self, k):
            calls.append(("append", self.valid_rows, k.shape[2]))
            self.valid_rows = k.shape[2]

    class FakeSpo2:
        def packed_append(self, *args):
            raise AssertionError("unused")

        def packed_run(self, *args, **kwargs):
            calls.append(("packed_run", args, kwargs))
            return ("packed_out", "packed_mask") if args[8] else "packed_out"

        def packed_prefill(self, *args, **kwargs):
            # Recording test double (Meszaros, xUnit Test Patterns, 2007).
            calls.append(("packed_prefill", args, kwargs))
            return ("packed_prefill_out", "packed_mask") if args[8] else "packed_prefill_out"

    class FakeC:
        def apa_selective_attention_sp_epsilon(self, *args):
            calls.append(("dense_epsilon", args))
            return "dense_out"

    cmod = FakeC()
    pkg._C, pkg._spo2, pkg.quant, pkg.ApaSpq1Workspace = cmod, FakeSpo2(), quant, FakeWorkspace
    monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, name + ".quant", quant)
    monkeypatch.setitem(sys.modules, name + "._C", cmod)
    sp2 = importlib.import_module(name + ".apa_sp2")
    packed = importlib.import_module(name + ".apa_packed")
    return types.SimpleNamespace(sp2=sp2, packed=packed, calls=calls)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv("TC_APA_SP_STORAGE", raising=False)
    monkeypatch.setenv("TC_APA_SP", "1")
    return make_package(monkeypatch)


def kinds(env, kind):
    return [c for c in env.calls if c[0] == kind]


def device_calls(env):
    return [c for c in env.calls if c[0] in ("packed_run", "dense_epsilon")]


def pinned(env):
    return env.packed.PackedRegisteredMargins.load(PINNED)


def decode(env, D=128, S=257, G=2, KV=2, B=1):
    k = FakeTensor((B, KV, S, D))
    p = env.sp2.quantize_sp2_keys(k, 4)
    return FakeTensor((B, KV * G, 1, D)), k, p, FakeTensor((B, KV, S, D))


def attend(env, margins, D=128, **kw):
    q, k, p, v = decode(env, D=D)
    return env.sp2.apa_selective_attention_sp(q, k, p, v, 1 / math.sqrt(D), .01, bulk_bits=4, margins=margins, **kw)


def hand_built(env):
    P = env.packed
    pins = dict(P.PACKED_PINNED_ENTRIES)
    other = dict(pins, **{"4:64": 0.0})
    return {
        "wrong_sha_pinned_entries": P.PackedRegisteredMargins("0" * 64, MappingProxyType(pins)),
        "pinned_sha_zero_entries": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            {"4:64": 0.0, "4:128": 0.0})),
        "pinned_sha_one_entry_changed": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(other)),
        "pinned_sha_one_ulp_off": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            dict(pins, **{"4:128": float(np.nextafter(pins["4:128"], 0.0))}))),
        "pinned_sha_extra_key": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            dict(pins, **{"2:64": 0.0}))),
        "pinned_sha_missing_key": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            {"4:64": pins["4:64"]})),
        "pinned_sha_float32_values": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            {k: np.float32(v) for k, v in pins.items()})),
        "pinned_sha_string_values": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, MappingProxyType(
            {k: repr(v) for k, v in pins.items()})),
        "pinned_sha_not_a_mapping": P.PackedRegisteredMargins(P.PACKED_TABLE_SHA256, None),
    }


def region_source():
    text = (SRC / "__init__.py").read_text()
    return text[text.index("# APA_SPO2_D1_BEGIN binding"):text.index("# APA_SPO2_D1_END binding")]


def exec_region(monkeypatch):
    """The real ApaSpq1Workspace from __init__.py's packed region, with recording fakes (F1's method)."""
    calls = []
    name = f"tcf2_{next(_COUNTER)}"
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(SRC)]
    quant = types.ModuleType(name + ".quant")
    quant._tables = lambda D, bits, H, rot, device: (FakeTensor((H, D, D)), FakeTensor((16,)), FakeTensor((15,)))
    monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, name + ".quant", quant)

    def zeros(shape, dtype="float32", device=None):
        calls.append(("zeros", tuple(shape), dtype))
        return FakeTensor(shape, dtype, device)

    class Spo2:
        def __getattr__(self, attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return lambda *a, **kw: calls.append((attr, a, kw)) or ("rot", "norms")
    spec = importlib.util.spec_from_file_location(f"apa_packed_f2_{next(_COUNTER)}", SRC / "apa_packed.py")
    ap = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ap)
    ns = {"__name__": name, "__package__": name, "_C": types.SimpleNamespace(__file__="unused"), "zeros": zeros,
          "__all__": [], "apa_packed": ap, "__fake_spo2__": Spo2()}
    src = region_source().replace("_spo2 = _spo2_load(_C.__file__)", "_spo2 = __fake_spo2__")
    exec(compile(src, str(SRC / "__init__.py"), "exec"), ns)
    return ns, calls


R6_PROBE = """// R6 probe: ops.h + the eb2b.cuh definition (via kernels.cu, its include context),
// then the address of tc::apa_eb2b_run with no target type (ambiguous iff two overloads).
#include "tc/ops.h"
#include "kernels.cu"
static auto apa_p1f2_r6_probe = &tc::apa_eb2b_run;
"""


def r6_compile(tree, tmp_path):
    probe = tmp_path / "r6_probe.cu"
    probe.write_text(R6_PROBE)
    cmd = ["timeout", "600s", str(NVCC), "-std=c++17", "-arch=sm_89", "-fdevice-syntax-only", "-Xcompiler",
           "-fsyntax-only", "-DTC_APA_PACKED=1", "-DTC_APA_EB2B=1", "-DTC_APA_EB3=1", "-DTC_APA_EB4=1",
           "-DAPA_EB2B_MUTANT=0", "-DAPA_FXTC1_VARIANT_DEFAULT=2", f"-I{tree}/tensor_cuda/include",
           f"-I{tree}/tensor_cuda/src", "-c", str(probe), "-o", str(tmp_path / "probe.o")]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)


def sass_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("apa_p1f1_sass")


def block(name, body):
    return f"\t\tFunction : {name}\n{body}\t\t..........\n"


def test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after(tmp_path):
    assert NVCC.exists(), "nvcc 12.6 is the probe's compiler"
    assert (BASE_TREE / "tensor_cuda/include/tc/ops.h").exists(), f"stage the base tree at {BASE_TREE} (git archive)"
    (tmp_path / "base").mkdir()
    (tmp_path / "after").mkdir()
    base = r6_compile(BASE_TREE, tmp_path / "base")
    assert base.returncode != 0 and 'cannot deduce "auto" type' in base.stdout + base.stderr, \
        (base.returncode, (base.stdout + base.stderr)[-2000:])
    after = r6_compile(ROOT, tmp_path / "after")
    assert after.returncode == 0, (after.stdout + after.stderr)[-2000:]
