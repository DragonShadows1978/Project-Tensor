"""ENG6-F3 GU: run ENG6-REV3's probe (artifacts/eng6/f3/probe_f2_overflow_witnesses.py, unchanged) on two arms.

  python3 -B -P scripts/eng6_gu.py <release arm> <ubsan arm> <out.json>

The probe file is loaded as a module after its sha256 is checked against PROBE_SHA256; its REL_PKG and UBSAN_PKG
globals are pointed at tensor_cuda/build-eng6/<arm>/pkg and its main() runs unchanged (its output keys keep the names
"ef3_rel" and "ef3_ubsan"; the receipt records which arm filled each slot). Build B's outcome per witness comes from the
probe's own run_one on tensor_cuda/build-eng6/B/pkg. Requires CUDA_VISIBLE_DEVICES set and empty.

Prior art: differential testing of two builds (McKeeman, 1998; unverified -- lead to check); GCC UBSan
(-fsanitize=signed-integer-overflow, GCC 4.9, 2014).
"""
import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = os.path.join(ROOT, "artifacts/eng6/f3/probe_f2_overflow_witnesses.py")
PROBE_SHA256 = "579b828ce6020ecd59c0dfb6cdfe0f409c1cbf5592f25278be53fe040498607e"
UB = "runtime error:"


def pkg(arm):
    return os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "pkg")


def module_sha(arm):
    d = os.path.join(pkg(arm), "tensor_cuda")
    so = [n for n in os.listdir(d) if n.startswith("_tensor_cuda") and n.endswith(".so")]
    assert len(so) == 1, so
    return hashlib.sha256(open(os.path.join(d, so[0]), "rb").read()).hexdigest()


def outcome(r):
    if "skipped" in r:
        return "skipped"
    if UB in r.get("stderr", ""):
        return "ubsan_report"
    if r["returncode"] != 0:
        return "child_died"
    out = r["stdout"]
    if out.startswith("RAISED RuntimeError: CUDA error at") or "no CUDA-capable device" in out:
        return "admitted_reaches_device"
    if out.startswith("RAISED "):
        return "refused"
    if out.startswith(("RETURNED", "OK")):
        return "returned"
    return "returned" if out == "" else "other"


def main():
    rel, ub, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be set and empty")
    if os.path.exists(out_path):
        raise SystemExit(f"REFUSED: {out_path} exists (write-once)")
    sha = hashlib.sha256(open(PROBE, "rb").read()).hexdigest()
    if sha != PROBE_SHA256:
        raise SystemExit(f"REFUSED: probe sha256 {sha} != {PROBE_SHA256}")
    spec = importlib.util.spec_from_file_location("eng6rev3_probe1", PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REL_PKG, mod.UBSAN_PKG = pkg(rel), pkg(ub)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mod.main()
    res = json.loads(buf.getvalue())
    b = {name: mod.run_one(pkg("B"), name, snip) for name, snip in mod.CASES.items()}
    rows = {}
    for name, r in res.items():
        rows[name] = {"B": outcome(b[name]), "rel": outcome(r["ef3_rel"]), "ubsan": outcome(r["ef3_ubsan"]),
                      "B_stdout": b[name].get("stdout"), "rel_stdout": r["ef3_rel"].get("stdout"),
                      "ubsan_stdout": r["ef3_ubsan"].get("stdout"), "ubsan_stderr": r["ef3_ubsan"].get("stderr")}
        ends_ok = rows[name]["ubsan"] in ("refused", "admitted_reaches_device") or (
            rows[name]["ubsan"] == "returned" and rows[name]["ubsan_stdout"] == rows[name]["B_stdout"])
        rows[name]["ends_in_refusal_device_or_B_result"] = ends_ok
    n_ub = sum(UB in r["ef3_ubsan"].get("stderr", "") for r in res.values())
    n_ub_rel = sum(UB in r["ef3_rel"].get("stderr", "") for r in res.values())
    rec = {"probe": os.path.relpath(PROBE, ROOT), "probe_sha256": sha, "start": start,
           "end": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "slots": {"ef3_rel": rel, "ef3_ubsan": ub},
           "module_sha256": {rel: module_sha(rel), ub: module_sha(ub), "B": module_sha("B")},
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "ubsan_reports_in_ubsan_slot": n_ub, "ubsan_reports_in_rel_slot": n_ub_rel,
           "witnesses": len(res), "summary": rows, "probe_output_verbatim": res,
           "B_run_one_verbatim": b}
    with open(out_path, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(res, indent=2))
    print("GU", rel, ub, "ubsan reports", n_ub, "witnesses", len(res),
          "not ending in refusal/device/B result:",
          [k for k, v in rows.items() if not v["ends_in_refusal_device_or_B_result"]])


if __name__ == "__main__":
    main()
