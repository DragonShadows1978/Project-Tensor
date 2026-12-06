"""REV2 CPU probes: binding surface of the packed and non-packed after builds (no GPU, no allocation on CUDA)."""
import hashlib
import inspect
import json
import os
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
arm = sys.argv[1]
import tensor_cuda as tc

out = {"arm": arm, "module": tc._C.__file__,
       "module_sha256": hashlib.sha256(open(tc._C.__file__, "rb").read()).hexdigest(),
       "spo2_loaded": tc._spo2 is not None}


def attempt(fn):
    try:
        r = fn()
    except BaseException as e:
        return {"type": type(e).__name__, "message": str(e).splitlines()[0] if str(e) else ""}
    return {"type": "accepted", "value": repr(r)[:200]}


names = ["apa_eb3_pitched", "apa_eb4_pitched", "apa_eb3", "apa_eb4", "ApaSpq1Workspace"]
out["public"] = {n: {"present": hasattr(tc, n), "in_all": n in tc.__all__} for n in names}

if arm == "nonpacked":
    out["stub_calls"] = {
        "apa_eb3_pitched(None,S=1,valid_rows=1)": attempt(lambda: tc.apa_eb3_pitched(None, S=1, valid_rows=1)),
        "apa_eb4_pitched(None,S=1,valid_rows=1)": attempt(lambda: tc.apa_eb4_pitched(None, S=1, valid_rows=1)),
        "apa_eb3_pitched()": attempt(lambda: tc.apa_eb3_pitched()),
        "apa_eb4_pitched(1,2,3,k=4)": attempt(lambda: tc.apa_eb4_pitched(1, 2, 3, k=4)),
        "apa_eb3(None)": attempt(lambda: tc.apa_eb3(None)),
    }
    out["stub_names"] = {n: getattr(tc, n).__name__ for n in ("apa_eb3_pitched", "apa_eb4_pitched")}
else:
    sp = tc._spo2
    doc = sp.packed_append_pitched.__doc__
    out["packed_append_pitched_doc"] = doc.strip().splitlines()
    out["packed_append_pitched_overloaded"] = "Overloaded function" in doc
    for n in ("packed_prepare_pitched", "eb3_run_pitched", "eb4_run_pitched", "packed_append", "packed_prepare"):
        out[n + "_doc0"] = getattr(sp, n).__doc__.strip().splitlines()[0]
    out["has_p1_test_run_pitched"] = hasattr(sp, "_p1_test_run_pitched")
    # main's ENG6/ENG7 entries in the merged _C
    out["main_entries"] = {n: hasattr(tc._C, n) for n in ("_storage_free_stats", "_masked_nonfinite_keys")}
    out["storage_free_stats"] = tc._C._storage_free_stats()
    k = tc.zeros([1, 1, 70, 128], dtype="bfloat16", device="cpu")
    codes = tc.zeros([1, 1, 70, 64], dtype="uint8", device="cpu")
    sc = tc.zeros([1, 1, 70], dtype="float32", device="cpu")
    rot = tc.zeros([1, 128, 128], dtype="float32", device="cpu")
    norms = tc.zeros([1, 1, 6, 1], dtype="float32", device="cpu")
    bnd = tc.zeros([15], dtype="float32", device="cpu")
    rows = tc.zeros([1, 1, 1, 128], dtype="bfloat16", device="cpu")
    revs = lambda: [t.revision for t in (k, codes, sc)]
    r0 = revs()
    out["calls"] = {
        # the DS1-era no-rows overload (A6.3 dropped it): positional norms + tq
        "no_rows_form(k,codes,sc,rot,norms,bnd,64,True)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, norms, bnd, 64, True)),
        "no_rows_form_with_pitch(k,...,64,True,S=70,k_row_stride=70*128,valid_rows=70)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, norms, bnd, 64, True, S=70,
                                                     k_row_stride=70 * 128, valid_rows=70)),
        # rows overload, CPU operands: the first engine check refuses before any CUDA call
        "rows_form_cpu(valid_rows omitted)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, bnd, 64, rows=rows, S=65,
                                                     k_row_stride=70 * 128)),
        "rows_form_cpu(tq=False)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, bnd, 64, rows=rows, S=65,
                                                     k_row_stride=70 * 128, valid_rows=65, tq=False)),
        "rows_form(k_row_stride omitted)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, bnd, 64, rows=rows, S=65, valid_rows=65)),
        "rows_form(norms passed as 6th positional)":
            attempt(lambda: sp.packed_append_pitched(k, codes, sc, rot, norms, bnd, 64, rows=rows, S=65,
                                                     k_row_stride=70 * 128, valid_rows=65)),
        "compact packed_append cpu (unchanged entry)":
            attempt(lambda: sp.packed_append(k, codes, sc, rot, norms, bnd, 64, True)),
    }
    out["revisions_unchanged"] = revs() == r0
    sig = inspect.signature(tc.ApaSpq1Workspace.append_pitched)
    out["append_pitched_signature"] = str(sig)
    out["eb3_pitched_signature"] = str(inspect.signature(tc.apa_eb3_pitched))
    out["eb4_pitched_signature"] = str(inspect.signature(tc.apa_eb4_pitched))
print(json.dumps(out, indent=1, sort_keys=True))
