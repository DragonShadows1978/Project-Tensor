"""ENG9-B GPU verdict (the lead runs it after the staged lines): GB3, GB4 with mT1, GB8.

  python3 -B -P scripts/eng9b_gpu_verdict.py                  -> artifacts/eng9b/GPU_VERDICT.json
  python3 -B -P scripts/eng9b_gpu_verdict.py --root <dir>     the same rules on receipts under <dir> (fixtures)

GB3: E refuses row0 = 2^63-1 on every entry with the exact message; every in-range row ran on B and E; per output,
dtype and shape equal, then bitwise equal on same-width unsigned views; inputs nonzero and non-constant, and each
row's largest output nonzero and non-constant (L19). GB4: E_ported 3 passed; MT1_base 3 passed with the mT1 marker;
MT1_ported at least one failed with the marker; B_base 3 passed; E's int4_dequant equals D1 bitwise and is nonzero
and non-constant. GB8: scripts/eng9b_compare.py on series gpu_B+gpu_tcs_B and gpu_E+gpu_tcs_E, lane gpu. Every child's module sha256
must equal its build receipt (L103); a missing RESULT.json is a FAIL.

Prior art: ENG8-A/ENG8-H/ENG8-M1 GPU verdict scripts (this repo). No other prior art known to me.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9b_compare  # noqa: E402

MSG = " invalid bottom-right causal Lq/row0 bounds"
ENTRIES = ("apa_gemm_selective_attention", "apa_gemm_selective_attention_cached", "apa_gemm_selective_debug")
UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def receipt_sha(root, arm):
    return json.load(open(os.path.join(root, "artifacts/eng9b/build", f"BUILD_{arm}.json")))["module_sha256"]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def gb3(root):
    d = os.path.join(root, "artifacts/eng9b/gpu/gb3")
    res = load(os.path.join(d, "RESULT.json"))
    checks = []

    def c(name, ok, **ev):
        checks.append(dict(check=name, ok=bool(ok), **ev))

    if res is None:
        c("RESULT.json present", False)
        return {"gate": "GB3", "verdict": "FAIL", "checks": checks}
    kids = {}
    for arm in ("B", "E"):
        ch = res["children"][arm]
        c(f"{arm} child exit 0", ch["exit"] == 0, exit=ch["exit"], stderr=ch["stderr_tail"][-300:])
        c(f"{arm} module sha256 equals BUILD_{arm}.json", ch["module_sha256"] == receipt_sha(root, arm),
          got=ch["module_sha256"])
        kids[arm] = load(os.path.join(d, arm, "CHILD.json"))
        c(f"{arm} CHILD.json present", kids[arm] is not None)
    if not all(kids.values()):
        return {"gate": "GB3", "verdict": "FAIL", "checks": checks}
    B, E = kids["B"]["rows"], kids["E"]["rows"]
    for e in ENTRIES:
        r = E.get(f"{e}:refusal", {})
        c(f"E refuses {e} row0=2^63-1 on the device with the exact message",
          r.get("outcome") == "raised" and r.get("message") == e.replace("_cached", "") + MSG, row=r)
    for name in sorted(k for k in E if not k.endswith(":refusal")):
        b, x = B.get(name, {}), E[name]
        ok_run = b.get("outcome") == "ok" and x.get("outcome") == "ok"
        c(f"{name}: ran on B and E", ok_run, B=b.get("message"), E=x.get("message"))
        if not ok_run:
            continue
        c(f"{name}: inputs nonzero and non-constant (L19)",
          all(s["nonzero"] > 0 and s["distinct"] > 1 for s in x["inputs"].values()) and b["inputs"] == x["inputs"])
        big = max(x["outputs"], key=lambda s: np.prod(s["shape"]) if s["shape"] else 1)
        c(f"{name}: largest output nonzero and non-constant (L19)", big["nonzero"] > 0 and big["distinct"] > 1,
          output=big["file"], nonzero=big["nonzero"], distinct=big["distinct"])
        for ob, ox in zip(b["outputs"], x["outputs"]):
            same_meta = ob["dtype"] == ox["dtype"] and ob["shape"] == ox["shape"]
            eq, nd = False, None
            if same_meta:
                ab = np.load(os.path.join(d, "B", ob["file"]))
                ax = np.load(os.path.join(d, "E", ox["file"]))
                u = UINT[ab.dtype.itemsize]
                nd = int(np.count_nonzero(ab.reshape(-1).view(u) != ax.reshape(-1).view(u)))
                eq = nd == 0
            c(f"{name} {ox['file']}: dtype/shape equal, bitwise equal", same_meta and eq, dtype=ox["dtype"],
              shape=ox["shape"], differing=nd)
        c(f"{name}: same number of outputs", len(b["outputs"]) == len(x["outputs"]))
    return {"gate": "GB3", "verdict": "PASS" if checks and all(x["ok"] for x in checks) else "FAIL", "checks": checks}


def gb4(root):
    d = os.path.join(root, "artifacts/eng9b/gpu/gb4")
    res = load(os.path.join(d, "RESULT.json"))
    checks = []

    def c(name, ok, **ev):
        checks.append(dict(check=name, ok=bool(ok), **ev))

    if res is None:
        c("RESULT.json present", False)
        return {"gate": "GB4", "verdict": "FAIL", "checks": checks, "mutant": {"mutant": "mT1", "verdict": "UNRUN"}}
    R = res["rows"]
    for name, row in R.items():
        c(f"{name}: module sha256 equals BUILD_{row['arm']}.json", row["module_sha256"] == receipt_sha(root, row["arm"]))
    passed3 = lambda r: r["exit"] == 0 and any("3 passed" in s for s in r["summary"]) and not r["failed_ids"]
    c("E_ported: ported test_int4_linear.py passes on E (3 passed)", passed3(R["E_ported"]), summary=R["E_ported"]["summary"])
    c("E_ported: no mutant marker", not R["E_ported"]["markers"])
    c("B_base: base file passes on B (control)", passed3(R["B_base"]), summary=R["B_base"]["summary"])
    surv = passed3(R["MT1_base"]) and "ENG9B_MUTANT_LINE mT1" in R["MT1_base"]["markers"]
    killed = (R["MT1_ported"]["exit"] != 0 and len(R["MT1_ported"]["failed_ids"]) >= 1 and
              "ENG9B_MUTANT_LINE mT1" in R["MT1_ported"]["markers"])
    c("MT1_base: mT1 survives the base file (3 passed, marker seen)", surv, summary=R["MT1_base"]["summary"],
      markers=R["MT1_base"]["markers"])
    c("MT1_ported: mT1 killed by the ported file (failed, marker seen)", killed, failed=R["MT1_ported"]["failed_ids"],
      markers=R["MT1_ported"]["markers"])
    for arm in ("E", "MT1"):
        ch = res["int4_children"][arm]
        c(f"int4 child {arm}: exit 0 and module sha256 equals its receipt",
          ch["exit"] == 0 and ch["module_sha256"] == receipt_sha(root, arm), exit=ch["exit"])
    ie = load(os.path.join(d, "int4_E", "CHILD.json"))
    im = load(os.path.join(d, "int4_MT1", "CHILD.json"))
    c("E int4_dequant output nonzero and non-constant (L19)", ie is not None and ie["output"]["nonzero"] > 0 and
      ie["output"]["distinct"] > 1, output=(ie or {}).get("output"))
    c("E int4_dequant equals D1 bitwise", ie is not None and ie["mismatches_vs_d1"] == 0,
      mismatches=(ie or {}).get("mismatches_vs_d1"), vs_base=(ie or {}).get("mismatches_vs_base_reference"))
    mut = {"mutant": "mT1", "killing_row": "GB4 MT1_ported (ported test_int4_linear.py on Build MT1)",
           "survives_base_file": surv, "killed_by_ported_file": killed,
           "mismatches_vs_d1_on_MT1": (im or {}).get("mismatches_vs_d1"),
           "verdict": "KILLED" if surv and killed else "NOT KILLED"}
    return {"gate": "GB4", "verdict": "PASS" if all(x["ok"] for x in checks) else "FAIL", "checks": checks,
            "mutant": mut}


def gb8(root):
    s = os.path.join(root, "artifacts/eng9b/suite")
    need = ["gpu_B", "gpu_tcs_B", "gpu_E", "gpu_tcs_E"]
    if not all(os.path.exists(os.path.join(s, n, "outcomes.json")) for n in need):
        return {"gate": "GB8", "verdict": "FAIL", "reason": "series outcomes missing"}
    b, e = eng9b_compare.merged("gpu_B+gpu_tcs_B", s), eng9b_compare.merged("gpu_E+gpu_tcs_E", s)
    exp = json.load(open(os.path.join(root, "artifacts/eng9b/EXPECTED_CHANGES.json")))
    rec = eng9b_compare.compare(b, e, "gpu", exp)
    for arm, o in (("B", b), ("E", e)):
        want = {"tensor_cuda": receipt_sha(root, "B" if arm == "B" else "E"),
                "tc_signal": receipt_sha(root, "SB" if arm == "B" else "SE")}
        if o.get("modules") != want:
            rec["verdict"] = "FAIL"
            rec.setdefault("module_mismatch", {})[arm] = {"got": o.get("modules"), "want": want}
    return dict(rec, gate="GB8")


def main():
    root = sys.argv[sys.argv.index("--root") + 1] if "--root" in sys.argv else ROOT
    out = {"GB3": gb3(root), "GB4": gb4(root), "GB8": gb8(root)}
    out["verdict"] = "PASS" if all(out[g]["verdict"] == "PASS" for g in ("GB3", "GB4", "GB8")) else "FAIL"
    path = os.path.join(root, "artifacts/eng9b/GPU_VERDICT.json")
    json.dump(out, open(path, "w"), indent=1)
    print("GPU verdict", out["verdict"], {g: out[g]["verdict"] for g in ("GB3", "GB4", "GB8")},
          "mT1", out["GB4"].get("mutant", {}).get("verdict"))
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
