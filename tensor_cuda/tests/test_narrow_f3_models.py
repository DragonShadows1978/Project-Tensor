"""NARROW-F3 A1-1: NARROW-F2's models on Build F2 (G)'s and arm U's sources, and REV2's gm4/gm5 in both counter forms."""
# Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); CERT C INT31-C, INT32-C.
import importlib.util
import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import narrowf1_models as F1  # noqa: E402
import narrowi1_models as I1  # noqa: E402

TREES = {"G": os.path.join(ROOT, "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda"),
         "U": os.environ.get("NARROWF3_PACKAGE_PARENT") or os.path.join(ROOT, "tensor_cuda")}
MIDS = I1.REGISTERED + ["D6c", "D8c", "D10c", "D6b", "D7", "D8a"]
SITES = (["apa_qg_kernel:mid"] + [f"{k}#{i}" for k in ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel")
                                  for i in range(6)]
         + [f"{k}:{v}" for k in ("int4_gemm_fused_kernel", "intn_gemm_fused_kernel") for v in ("k0", "kx", "kw")])
GM = ["gm4_blend_lo_minus_tid", "gm5_blend_bound_lo"]


def src_of(arm):
    with open(os.path.join(TREES[arm], "src", "kernels.cu")) as f:
        return f.read()


G_SRC = os.path.join(ROOT, "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda/src/kernels.cu")


def skip_if_arm_absent(arm):
    if arm == "G" and not os.path.exists(G_SRC):
        pytest.skip("Build G's copied tree is absent")


def g_form_subs():
    spec = importlib.util.spec_from_file_location("test_narrow_f2_models_subs", os.path.join(HERE,
                                                                                           "test_narrow_f2_models.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {k: (v[2], v[3]) for k, v in mod.SUBS.items() if k in GM}


def record(name, payload, markers=()):
    d = os.environ.get("NARROWF3_RECORD_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, re.sub(r"[^\w]", "_", name) + ".json"), "w") as f:
            json.dump({"row": name, "markers": sorted(set(markers)), "payload": payload}, f, indent=1, default=str)


@pytest.fixture(scope="module")
def rows():
    cache = {}

    def get(arm):
        if arm not in cache:
            cache[arm] = F1.run(src_of(arm))
        return cache[arm]
    return get


@pytest.mark.parametrize("arm", sorted(TREES))
@pytest.mark.parametrize("site", SITES)
def test_a1_f2_models_site_in_range(site, arm, rows):
    skip_if_arm_absent(arm)
    all_rows = rows(arm)
    mine = [r for r in all_rows if r["site"] == site]
    record(f"a1_site_{arm}_{site}", {"rows": len(mine), "declared": sorted({r.get("declared") for r in mine} - {None}),
                                     "bad": [r for r in mine if not r["in_range"]][:3]})
    assert mine and all(r["match_ok"] for r in mine), [r for r in all_rows if not r["match_ok"]][:2]
    assert all(r["in_range"] for r in mine), [r for r in mine if not r["in_range"]][:2]


@pytest.mark.parametrize("arm", sorted(TREES))
@pytest.mark.parametrize("mid", MIDS)
def test_a1_f2_i1_models_target_is_first_refusal(mid, arm):
    skip_if_arm_absent(arm)
    m = I1.run_model(src_of(arm), mid)
    assert m["i_pass"] and m["reached_refusing_rows"] >= 1, [r for r in m["rows"] if "violation" in r][:2]


@pytest.mark.parametrize("arm", sorted(TREES))
@pytest.mark.parametrize("name", GM)
def test_a1_rev2_substitution_fails_on_each_form(name, arm):
    skip_if_arm_absent(arm)
    if arm == "U" and not os.environ.get("NARROWF3_PACKAGE_PARENT"):
        pytest.skip("arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)")
    old, new = (g_form_subs() if arm == "G" else F1.REV2_SUBS_U)[name]
    src = src_of(arm)
    assert src.count(old) == 1, (arm, name, src.count(old))
    bad = [r for r in F1.run(src.replace(old, new)) if r["site"] == "apa_blend_softmax_kernel2#0" and not r["in_range"]]
    marker = "NARROWF2 " + name.split("_")[0]
    record(f"a1_sub_{arm}_{name}", {"substituted_line": new.split(chr(10))[0].strip(), "failing_rows": bad[:3]},
           re.findall(r"NARROWF2 \w+", new))
    assert marker in new and bad, (arm, name)
