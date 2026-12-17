"""NARROW-F2 K2: the updated models (R-G2 to R-G4) on the tree under test, and REV2's six substitutions, each of which
must make its model fail.

NARROWF2_PACKAGE_PARENT names the tree (its src/kernels.cu is read); without it the worktree's tensor_cuda/ is used.
NARROWF2_MODELS_DIR names the directory holding narrowi1_models.py and narrowf1_models.py (default: scripts/).
NARROWF2_RECORD_DIR, when set, receives one record per row with the NARROWF2 markers on the lines it read.
Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); CERT C INT31-C and INT32-C; Bloch (2006).
"""
import importlib.util
import json
import os
import re
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TREE = os.environ.get("NARROWF2_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")
MDIR = os.environ.get("NARROWF2_MODELS_DIR") or os.path.join(ROOT, "scripts")
MARK = re.compile(r"NARROWF2 \w+")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MDIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


I1 = load("narrowi1_models")
F1 = load("narrowf1_models")
I1_TEXT = open(os.path.join(MDIR, "narrowi1_models.py")).read()
MIDS = I1.REGISTERED + ["D6c", "D8c", "D10c", "D6b", "D7", "D8a"]
SITES = ["apa_qg_kernel:mid"] + [f"{k}#{i}" for k in ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel")
                                 for i in range(6)]


def record(name, markers, payload):
    d = os.environ.get("NARROWF2_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, re.sub(r"[^\w]", "_", name) + ".json"), "w") as f:
            json.dump({"row": name, "markers": sorted(set(markers)), "payload": payload}, f, indent=1, default=str)


@pytest.fixture(scope="module")
def src():
    with open(os.path.join(TREE, "src", "kernels.cu")) as f:
        return f.read()


@pytest.fixture(scope="module")
def f1rows(src):
    return F1.run(src)


def i1_markers(src, mid):
    entry = I1.body(src, I1.MODELS[mid][0])
    line = next((ln for ln in I1_TEXT.split("\n") if ln.strip().startswith(f'"{mid}":')), "")
    return MARK.findall(entry) + MARK.findall(line)


@pytest.mark.parametrize("mid", MIDS)
def test_k2_model_target_is_first_refusal(mid, src):
    m = I1.run_model(src, mid)
    record(f"k2_model_{mid}", i1_markers(src, mid), m)
    bad = [r for r in m["rows"] if "violation" in r]
    assert m["i_pass"] and not bad and m["reached_refusing_rows"] >= 1, bad or m
    for r in m["rows"]:
        if "skipped" in r:
            assert r["reaches_own_check"] is False, r
        elif r["differs"]:
            assert r["target_is_first_refusal"] and r["refused_by"] == m["check_label"], r


@pytest.mark.parametrize("mid", ["D4", "D6c", "D8c", "D8e"])
def test_k2_k_and_g_rows_use_group_size_above_one(mid, src):
    m = I1.run_model(src, mid)
    live = [r for r in m["rows"] if "skipped" not in r and r["differs"]]
    assert live and all(r["operands"]["group_size"] > 1 for r in live), live


@pytest.mark.parametrize("site", SITES)
def test_k2_site_interval_and_search(site, f1rows):
    mine = [r for r in f1rows if r["site"] == site]
    marks = [x for r in mine for x in MARK.findall(r.get("source_line", "") + r.get("update_line", ""))]
    record(f"k2_site_{site}", marks, mine[:40] + [r for r in mine if not r["in_range"]][:20])
    assert mine and all(r["match_ok"] for r in mine), [r for r in mine if not r["match_ok"]][:3]
    bad = [r for r in mine if not r["in_range"]]
    assert not bad, bad[:3]
    if site.startswith("apa_qg"):
        assert all(r["converged"] and r["final_lo"] == r["expected_index"] for r in mine)
    else:
        assert any(r.get("kind") == "interval" for r in mine)


D2 = '  check_int_value("apa_blend_softmax", "S'
SUBS = {
    "gm1_D8c_group_size_1": ("models", "D8c",
                             '    "D8c": (*IN, "K", lambda v: intn_ops(K=v, gs=gs_for_k(v)),\n',
                             '    "D8c": (*IN, "K", lambda v: intn_ops(K=v, gs=1 << 30) if v % (1 << 30) == 0 else '
                             'intn_ops(K=v, gs=1),  # NARROWF2 gm1\n'),
    "gm2_D4_checks_K": ("kernel", "D4", '"G = K / group_size", K / group_size);',
                        '"G = K / group_size", K);  // NARROWF2 gm2'),
    "gm3_D2_returns_bulk": ("kernel", "D2", D2, '  if (S > 2147483647) return bulk;  // NARROWF2 gm3\n' + D2),
    "gm4_blend_lo_minus_tid": ("kernel", "apa_blend_softmax_kernel2#0",
                               "for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {\n      float a = fabsf(ld<T>(brow, "
                               "j)); sum += a; sumsq += a*a;",
                               "for (int64_t j = (int64_t)lo - tid; j < hi; j += nt) {  // NARROWF2 gm4\n      float a = "
                               "fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;"),
    "gm5_blend_bound_lo": ("kernel", "apa_blend_softmax_kernel2#0",
                           "for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {\n      float a = fabsf(ld<T>(brow, "
                           "j)); sum += a; sumsq += a*a;",
                           "for (int64_t j = (int64_t)lo + tid; j < lo; j += nt) {  // NARROWF2 gm5\n      float a = "
                           "fabsf(ld<T>(brow, j)); sum += a; sumsq += a*a;"),
    "gm6_gather_lo_mid": ("kernel", "apa_qg_kernel:mid", "lo = mid + 1; else hi = mid; }\n",
                          "lo = mid; else hi = mid; }  // NARROWF2 gm6\n"),
}


@pytest.mark.parametrize("name", sorted(SUBS))
def test_k2_rev2_substitution_fails_its_model(name, src):
    kind, target, old, new = SUBS[name]
    marker = "NARROWF2 " + name.split("_")[0]
    if kind == "models":
        assert I1_TEXT.count(old) == 1, (name, I1_TEXT.count(old))
        mod = types.ModuleType("narrowi1_models_" + name)
        mod.__file__ = os.path.join(MDIR, "narrowi1_models.py")
        exec(compile(I1_TEXT.replace(old, new), mod.__file__, "exec"), mod.__dict__)
        res = mod.run_model(src, target)
        failed = not res["i_pass"]
        payload = {"substituted_line": new.strip(), "model": res}
    else:
        assert src.count(old) == 1, (name, src.count(old))
        code = src.replace(old, new)
        if target.startswith("D"):
            res = I1.run_model(code, target)
            failed = not res["i_pass"]
            payload = {"substituted_line": new.strip(), "model": res}
        else:
            rows = [r for r in F1.run(code) if r["site"] == target]
            failed = any(not r["in_range"] for r in rows)
            payload = {"substituted_line": new.strip(), "failing_rows": [r for r in rows if not r["in_range"]][:5]}
    record(f"k2_sub_{name}", MARK.findall(new), payload)
    assert marker in new and failed, payload
