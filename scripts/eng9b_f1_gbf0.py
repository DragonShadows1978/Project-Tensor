"""ENG9B-F1 GBF0 and L01: tool preflight, cite re-location, and REV1's probes on Build SE against their recorded output.

  python3 -B -P scripts/eng9b_f1_gbf0.py     -> artifacts/eng9b_f1/{PREFLIGHT_L01.txt,GBF0.json,probes/}

Prior art: ENG9B-REV1's probes (copied); no other prior art known to me.
"""
import datetime
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b_f1")
SRC = os.path.join(ROOT, "artifacts/eng9b_rev1/probes")
DST = os.path.join(OUT, "probes")
OLD, SCRATCH = "/tmp/eng9brev1_scratch", "/mnt/ForgeRealm/tmp/eng9bf1_probe"
INC = "/usr/local/cuda-12.6/include"
MODULES = {"SB": ("tc_signal", "_tc_signal"), "SE": ("tc_signal", "_tc_signal"), "E": ("tensor_cuda", "_tensor_cuda")}
CITES = [("tc_signal/src/dlpack_operand.cpp", 2180, "g_in_exit_runner.load"),
         ("tc_signal/src/dlpack_operand.cpp", 2109, "g_in_exit_runner.load"),
         ("tc_signal/src/dlpack_operand.cpp", 2194, "exit_quiet_absent_device(st)"),
         ("tc_signal/src/dlpack_operand.cpp", 2115, "st.prior_error != code"),
         ("tc_signal/src/dlpack_operand.cpp", 2107, "exit_quiet_absent_device"),
         ("tc_signal/src/bindings.cpp", 483, "exit_runner_window(true)"),
         ("tc_signal/src/bindings.cpp", 466, "absent_device_code()"),
         ("tc_signal/src/bindings.cpp", 470, "return e;"), ("tc_signal/src/bindings.cpp", 473, "return e;"),
         ("tc_signal/src/bindings.cpp", 693, "_conv_backward_config"), ("tc_signal/src/bindings.cpp", 716, "cublas_config"),
         ("tc_signal/src/bindings.cpp", 730, "build_info"), ("tc_signal/src/lstm_bindings.cpp", 280, "lstm_cublas_config"),
         ("tc_signal/tc_signal/_conv_backward.py", 125, "_current_cuda_device"),
         ("tc_signal/src/cuda_guard.h", 57, "throw_after_consuming"),
         ("tensor_cuda/tests/test_int4_linear.py", 9, "INT4_CONTRACT.md"),
         ("tensor_cuda/tests/int4_reference.py", 78, "test_int4_reference_cpu.py")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def preflight():
    out = [f"ENG9B-F1 preflight (L01), {datetime.datetime.now().astimezone().isoformat()}",
           "HEAD " + git("rev-parse", "HEAD").decode().strip()]
    for t in (["gcc", "--version"], ["cmake", "--version"], ["/usr/local/cuda-12.6/bin/nvcc", "--version"],
              ["bwrap", "--version"], ["python3", "--version"]):
        p = subprocess.run(t, capture_output=True, text=True)
        ls = (p.stdout + p.stderr).strip().splitlines()
        out.append(f"$ {' '.join(t)} -> rc {p.returncode}: {ls[0]}" + (f" | {ls[-1]}" if len(ls) > 1 else ""))
    noop = os.path.join(SCRATCH, "noop.c")
    open(noop, "w").write("int main(void){return 0;}\n")
    so = os.path.join(SCRATCH, "eng8_fakert.so")
    ok = True
    for t in (["gcc", "-o", noop[:-2], noop], [noop[:-2]], ["cmake", "-E", "true"],
              ["/usr/local/cuda-12.6/bin/nvcc", "-x", "cu", "-E", "-o", "/dev/null", noop],
              ["gcc", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", so,
               os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")]):
        p = subprocess.run(t, capture_output=True, text=True)
        ok &= p.returncode == 0
        out.append(f"no-op $ {' '.join(t)} -> rc {p.returncode}")
    child = ("import ctypes; L=ctypes.CDLL(None); n=ctypes.c_int(0); "
             "print(L.cudaGetDeviceCount(ctypes.byref(n)), n.value, L.cudaPeekAtLastError())")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", child], env=dict(os.environ, LD_PRELOAD=so), text=True,
                       capture_output=True)
    ok &= p.stdout.split() == ["0", "2", "0"]
    out.append(f"no-op row through the stand-in (cudaGetDeviceCount rc, n, slot) -> rc {p.returncode}: {p.stdout.strip()}")
    open(os.path.join(OUT, "PREFLIGHT_L01.txt"), "w").write("\n".join(out) + "\n")
    return ok


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "99"
    os.makedirs(DST, exist_ok=True)
    os.makedirs(SCRATCH, exist_ok=True)
    pre = preflight()
    mods = {}
    for arm, (pkg, so) in MODULES.items():
        rec = json.load(open(os.path.join(ROOT, f"artifacts/eng9b/build/BUILD_{arm}.json")))
        got = sha(os.path.join(ROOT, rec["pkg"], pkg, so + ".cpython-312-x86_64-linux-gnu.so"))
        mods[arm] = {"sha256": got, "receipt": rec["module_sha256"], "equal": got == rec["module_sha256"]}
    if not all(m["equal"] for m in mods.values()):
        raise SystemExit(f"REFUSED (L103): {mods}")
    cites = []
    for f, line, pat in CITES:
        text = git("show", f"eb59f90f8:{f}").decode().splitlines()
        cites.append({"file": f, "line": line, "pattern": pat, "at_cite": pat in text[line - 1],
                      "lines_with_pattern": [i for i, l in enumerate(text, 1) if pat in l][:12]})
    copies, got = [], {}
    for n in sorted(os.listdir(SRC)):
        shutil.copyfile(os.path.join(SRC, n), os.path.join(DST, n))
        copies.append({"file": n, "sha256_source": sha(os.path.join(SRC, n)), "sha256_copy": sha(os.path.join(DST, n))})
    for n in ("probe_tcs_exit", "probe_p4_all"):
        text = open(os.path.join(DST, n + ".py")).read()
        new = text.replace(OLD, SCRATCH)
        p = os.path.join(DST, n + "_adapted.py")
        open(p, "w").write(new)
        diff = [l for l in difflib.unified_diff(text.splitlines(), new.splitlines(), lineterm="", n=0)
                if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        r = subprocess.run([sys.executable, "-B", "-P", p], capture_output=True, text=True, timeout=600, cwd=SCRATCH)
        if r.returncode:
            raise SystemExit(f"{n} exit {r.returncode}: {r.stderr[-2000:]}")
        got[n] = json.loads(r.stdout)
        json.dump(got[n], open(os.path.join(DST, n + "_SE_gbf0.json"), "w"), indent=1)
        copies.append({"file": n + "_adapted.py", "changed_lines": diff, "sha256": sha(p)})
    want = {n: json.load(open(os.path.join(SRC, n + ".json"))) for n in got}
    a, b = got["probe_tcs_exit"], got["probe_p4_all"]
    checks = {
        "p2a_daemon returns None": "DAEMON_SYNC_RETURNED_NONE" in a["p2a_daemon"]["stdout"],
        "p2b_reentrant returns None": "PUBLIC_SYNC_DURING_EXIT_RETURNED=None" in a["p2b_reentrant"]["stdout"],
        "slot_clobber_witness quiet with slot 1": '"slot_before_exit": 1' in b["slot_clobber_witness"]["stdout"] and
            b["slot_clobber_witness"]["stderr"] == "",
        "p3b_slot_dirty slot_after 100": json.loads(a["p3b_slot_dirty"]["stdout"])["slot_after"] == 100,
        "p3a_entries quiet after a failed entry": all(
            r["stdout"].startswith("RAISED") and r["stderr"] == "" for r in a["p3a_entries"].values()),
        "p3c_conv_bwd quiet after a failed entry": "CONV1D_BWD_RAISED" in a["p3c_conv_bwd"]["stdout"] and
            a["p3c_conv_bwd"]["stderr"] == ""}
    equal = {n: {k: got[n].get(k) == v for k, v in want[n].items()} for n in want}
    rec = {"gate": "GBF0", "verdict": "PASS" if all(checks.values()) and pre else "FAIL", "preflight_ok": pre,
           "modules": mods, "cites_at_eb59f90f8": cites, "copies": copies, "checks": checks,
           "record_equal_to_REV1_json": equal}
    json.dump(rec, open(os.path.join(OUT, "GBF0.json"), "w"), indent=1)
    print("GBF0", rec["verdict"], checks, equal, "cites off:", [c for c in cites if not c["at_cite"]])


if __name__ == "__main__":
    main()
