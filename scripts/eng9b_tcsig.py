"""ENG9-B GB6: tc_signal's exit guard with CUDA hidden, on builds SB, SE, MS1 and MS2, one child per row.

  python3 -B -P scripts/eng9b_tcsig.py run <arm> [<arm>...]   -> artifacts/eng9b/tcsig/ROWS_<arm>.json
  python3 -B -P scripts/eng9b_tcsig.py verdict                -> artifacts/eng9b/GB6.json, MUTANTS_S.json

Rows: import_only (import, exit), inject (cuda:current_device armed, exit), public (synchronize() called, exit).

Prior art: CUDA Runtime error model (cudaGetDeviceCount -> cudaErrorNoDevice); CPython atexit; P1T-FIX2 N1 and its
test_fix2_findings.py child pattern (this repo). No other prior art known to me.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
SO = "_tc_signal.cpython-312-x86_64-linux-gnu.so"
LINE = "tc_signal: synchronize() at exit failed (RuntimeError"
CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import tc_signal as ts
from tc_signal import _tc_signal as _C
mode = sys.argv[2]
res = {"module": _C.__file__}
if mode == "inject":
    res["armed"] = int(_C._test_inject(["cuda:current_device"]))
elif mode == "public":
    try:
        ts.synchronize()
        res["raised"] = False
    except RuntimeError as e:
        res["raised"], res["msg"] = True, str(e)
print("RESULT " + json.dumps(res), flush=True)
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg(arm):
    rec = json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))
    p = os.path.join(ROOT, rec["pkg"])
    got = sha(os.path.join(p, "tc_signal", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {arm} module {got} != {rec['module_sha256']}")
    return p, got


def row(arm, mode):
    p, got = pkg(arm)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng9b_tmp")
    env.pop("LD_PRELOAD", None)
    r = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, p, mode], capture_output=True, text=True, timeout=120,
                       env=env)
    ls = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    return {"arm": arm, "mode": mode, "module_sha256": got, "returncode": r.returncode,
            "result": json.loads(ls[-1][7:]) if ls else None, "stderr": r.stderr,
            "line_printed": LINE in r.stderr, "tc_signal_lines": [l for l in r.stderr.splitlines() if "tc_signal" in l],
            "markers": sorted({l.strip() for l in r.stderr.splitlines() if "ENG9B_MUTANT_LINE" in l})}


def run(arms):
    os.makedirs(os.path.join(OUT, "tcsig"), exist_ok=True)
    for arm in arms:
        rows = {m: row(arm, m) for m in ("import_only", "inject", "public")}
        json.dump({"arm": arm, "CUDA_VISIBLE_DEVICES": "99", "rows": rows},
                  open(os.path.join(OUT, "tcsig", f"ROWS_{arm}.json"), "w"), indent=1)
        print(arm, {m: (r["returncode"], r["line_printed"], r["markers"]) for m, r in rows.items()}, flush=True)


def verdict():
    L = {a: json.load(open(os.path.join(OUT, "tcsig", f"ROWS_{a}.json")))["rows"] for a in ("SB", "SE", "MS1", "MS2")}
    B, E = L["SB"], L["SE"]
    checks = []

    def c(name, ok, **ev):
        checks.append(dict(check=name, ok=bool(ok), **ev))

    c("E import-only: rc 0 and no tc_signal line on stderr", E["import_only"]["returncode"] == 0 and
      not E["import_only"]["tc_signal_lines"], stderr=E["import_only"]["stderr"])
    c("B import-only: the exit line is printed (the defect)", B["import_only"]["line_printed"] and
      "cudaErrorNoDevice" in B["import_only"]["stderr"], lines=B["import_only"]["tc_signal_lines"])
    c("E injected exit error: the exit line is printed with the injected error", E["inject"]["line_printed"] and
      "cudaErrorLaunchFailure" in E["inject"]["stderr"] and E["inject"]["result"]["armed"] != 0,
      lines=E["inject"]["tc_signal_lines"])
    c("B injected exit error: the exit line is printed", B["inject"]["line_printed"], lines=B["inject"]["tc_signal_lines"])
    c("E public synchronize() with CUDA hidden raises (cudaErrorNoDevice)", E["public"]["result"]["raised"] is True and
      "cudaErrorNoDevice" in E["public"]["result"]["msg"], result=E["public"]["result"])
    c("E public row: the exit line is still printed (a device was asked for)", E["public"]["line_printed"],
      lines=E["public"]["tc_signal_lines"])
    c("B public synchronize() raises", B["public"]["result"]["raised"] is True, result=B["public"]["result"])
    for a in ("SB", "SE"):
        for m, r in L[a].items():
            c(f"{a} {m}: child rc 0, result present", r["returncode"] == 0 and r["result"] is not None,
              rc=r["returncode"])
    gb6 = {"gate": "GB6", "verdict": "PASS" if all(x["ok"] for x in checks) else "FAIL", "checks": checks,
           "modules": {a: L[a]["import_only"]["module_sha256"] for a in L}}
    json.dump(gb6, open(os.path.join(OUT, "GB6.json"), "w"), indent=1)
    s1, s2 = L["MS1"]["inject"], L["MS2"]["public"]
    m = [{"mutant": "mS1", "killing_row": "GB6 injected-error row (cuda:current_device armed, CUDA hidden)",
          "marker_seen": "ENG9B_MUTANT_LINE mS1" in s1["markers"], "line_printed_on_mutant": s1["line_printed"],
          "killed": not s1["line_printed"], "module_sha256": s1["module_sha256"]},
         {"mutant": "mS2", "killing_row": "GB6 public synchronize() with CUDA hidden",
          "marker_seen": "ENG9B_MUTANT_LINE mS2" in s2["markers"], "mutant_result": s2["result"],
          "killed": not (s2["result"] or {}).get("raised", False), "module_sha256": s2["module_sha256"]}]
    for x in m:
        x["verdict"] = "KILLED" if x["killed"] and x["marker_seen"] else "SURVIVED"
    json.dump({"mutants": m}, open(os.path.join(OUT, "MUTANTS_S.json"), "w"), indent=1)
    print("GB6", gb6["verdict"], [x["check"] for x in checks if not x["ok"]], [(x["mutant"], x["verdict"]) for x in m])


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "verdict":
        verdict()
