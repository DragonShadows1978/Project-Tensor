"""ENG9B-F1 GBF1, GBF2, GBF3 and GBF5 rows and the mutant kills on tc_signal builds, CUDA hidden, one child per row.

  python3 -B -P scripts/eng9b_f1_rows.py run <SB|SE|SF|MF1|MF2|MF3>...   -> artifacts/eng9b_f1/rows/ROWS_<arm>.json
  python3 -B -P scripts/eng9b_f1_rows.py verdict                         -> GBF1/2/3/5.json, MUTANTS.json

The children are tc_signal/tests/test_eng9b_f1_exit.py's and, for GBF5, scripts/eng9b_tcsig.py's, unchanged.

Prior art: scripts/eng9b_tcsig.py (round 1); LD_PRELOAD interposition (ENG8-A). No other prior art known to me.
"""
import hashlib
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b_f1")
SCRATCH = "/mnt/ForgeRealm/tmp/eng9bf1_tmp"
SO = "_tc_signal.cpython-312-x86_64-linux-gnu.so"
MARK = "ENG9BF1_MUTANT_LINE"
DEFECT_ROUTES = ("_conv_backward_config", "cublas_config", "build_info", "lstm_cublas_config", "py:conv1d_backward",
                 "py:conv_transpose1d_backward")


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def package(arm):
    base = "artifacts/eng9b/build" if arm in ("SB", "SE", "E") else "artifacts/eng9b_f1/build"
    rec = json.load(open(os.path.join(ROOT, base, f"BUILD_{arm}.json")))
    so = SO if arm != "E" else SO.replace("_tc_signal", "_tensor_cuda")
    p = os.path.join(ROOT, rec["pkg"])
    got = hashlib.sha256(open(os.path.join(p, rec["package"], so), "rb").read()).hexdigest()
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {arm} {got} != {rec['module_sha256']}")
    return p, got


def rows(T, R1, arm):
    pkg, got = package(arm)
    engine = package("E")[0]
    fake = T.build_fakert(SCRATCH)

    def row(script, *args, **kw):
        r, res = T.child(script, *args, pkg=pkg, **kw)
        return {"args": args, "rc": r.returncode, "result": res, "stdout": r.stdout, "stderr": r.stderr,
                "line": T.LINE in r.stderr, "runner_line": T.RUNNER_LINE in r.stderr,
                "markers": [l for l in r.stderr.splitlines() if l.startswith(MARK)]}

    out = {f"public:{w}:{n}": row(T.PUBLIC_IN_WINDOW, w, n) for w in ("daemon", "reentrant")
           for n in ("before_release", "after_release")}
    out.update({f"exit:{h}": row(T.EXIT_ONLY, h) for h in ("plain", "interrupted")})
    out.update({f"exit:replaced:{k}": row(T.EXIT_ONLY, "replaced", k) for k in ("RuntimeError", "MemoryError")})
    for before in (0, T.INVALID_VALUE, T.INSUFFICIENT_DRIVER, T.NO_DEVICE):
        out[f"slot:exit:{before}"] = row(T.SLOT, "exit", before, T.NO_DEVICE, preload=fake)
    for count in (T.NO_DEVICE, T.INSUFFICIENT_DRIVER):
        out[f"slot:noop_hook:{count}"] = row(T.SLOT, "noop_hook", 0, count, preload=fake)
    for n in T.ROUTE_NAMES:
        kw = {"path": (engine,), "preload": fake} if n.startswith("py:") else {}
        out[f"route:{n}"] = row(T.ROUTE, n, T.TESTS_DIR, **kw)
    for m in ("import_only", "inject", "public"):
        out[f"gb6:{m}"] = row(R1.CHILD.replace("sys.path.insert(0, sys.argv[1])\n", ""), "-", m)
    return {"arm": arm, "module_sha256": got, "rows": out}


def run(arms):
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "99"
    T = load("tc_signal/tests/test_eng9b_f1_exit.py", "eng9b_f1_exit_rows")
    R1 = load("scripts/eng9b_tcsig.py", "eng9b_tcsig_rows")
    os.makedirs(os.path.join(OUT, "rows"), exist_ok=True)
    for arm in arms:
        rec = rows(T, R1, arm)
        json.dump(rec, open(os.path.join(OUT, "rows", f"ROWS_{arm}.json"), "w"), indent=1)
        print(arm, len(rec["rows"]), "rows", rec["module_sha256"], flush=True)


def get(arm):
    return json.load(open(os.path.join(OUT, "rows", f"ROWS_{arm}.json")))


def raised(r):
    return r["result"].get("raised") is True and "cudaErrorNoDevice" in r["result"].get("msg", "")


def quiet(r):
    return "tc_signal" not in r["stderr"]


def finish(gate, checks, arms):
    rec = {"gate": gate, "verdict": "PASS" if all(c["ok"] for c in checks) else "FAIL",
           "modules": {a: v["module_sha256"] for a, v in arms.items()}, "checks": checks}
    json.dump(rec, open(os.path.join(OUT, gate + ".json"), "w"), indent=1)
    print(gate, rec["verdict"], len(checks), "checks", [c["check"] for c in checks if not c["ok"]])


def verdict():
    A = {a: get(a) for a in ("SB", "SE", "SF", "MF1", "MF2", "MF3")}
    B, E, F = (A[a]["rows"] for a in ("SB", "SE", "SF"))
    g = {k: [] for k in ("GBF1", "GBF2", "GBF3", "GBF5")}

    def c(gate, name, ok, **ev):
        g[gate].append(dict(check=name, ok=bool(ok), **ev))

    for k in (k for k in F if k.startswith("public:")):
        c("GBF1", f"SF {k} raises naming the absent device", raised(F[k]), result=F[k]["result"])
        c("GBF1", f"(witness) SE {k} returned None", E[k]["result"].get("returned") == "None", result=E[k]["result"])
        if ":daemon:" in k:
            c("GBF1", f"SF {k} ran in the window (main waited for it)", "ORDERED true" in F[k]["stdout"])
        if k.endswith("after_release"):
            c("GBF1", f"SF {k}: the runner's own release stayed quiet", not F[k]["line"], stderr=F[k]["stderr"])
    for k in ("exit:plain", "exit:interrupted", "gb6:import_only"):
        c("GBF1", f"SF {k}: the exit runner is quiet",
          not F[k]["line"] and not F[k]["runner_line"] and "CUDA" not in F[k]["stderr"], stderr=F[k]["stderr"])
    for k in ("RuntimeError", "MemoryError"):
        c("GBF1", f"SF a replaced C.synchronize is called and its {k} logged",
          f"at exit failed ({k}: injected)" in F[f"exit:replaced:{k}"]["stderr"])
    k = "slot:exit:1"
    c("GBF2", "SF pre-existing cudaErrorInvalidValue: the exit prints its line naming it",
      F[k]["line"] and "cudaErrorInvalidValue" in F[k]["stderr"], stderr=F[k]["stderr"])
    c("GBF2", "(witness) SE is quiet on the same row", quiet(E[k]), result=E[k]["result"])
    c("GBF2", "SF pre-existing cudaErrorInsufficientDriver replaced by the probe: not quiet", F["slot:exit:35"]["line"],
      stderr=F["slot:exit:35"]["stderr"])
    for k in ("slot:exit:0", "slot:exit:100"):
        c("GBF2", f"SF {k}: quiet", quiet(F[k]), stderr=F[k]["stderr"])
    for k in ("slot:noop_hook:100", "slot:noop_hook:35"):
        c("GBF2", f"SF {k}: a clean slot stays clean", F[k]["result"] == {"before": 0, "after": 0}, result=F[k]["result"])
    c("GBF2", "(witness) SE leaves 100 in the clean slot", E["slot:noop_hook:100"]["result"]["after"] == 100)
    for k in (k for k in F if k.startswith("route:")):
        plan = k.endswith("_plan")
        msg = F[k]["result"].get("msg", "")
        c("GBF3", f"SF {k}: the exit is not quiet", F[k]["line"] and "cudaErrorNoDevice" in F[k]["stderr"],
          result=F[k]["result"])
        c("GBF3", f"SF {k}: " + ("no device call to fail" if plan else "the call failed with no device"),
          plan or "NoDevice" in msg or "cudaError 100" in msg)
        c("GBF3", f"(witness) SE {k}: " + ("quiet" if k[6:] in DEFECT_ROUTES else "not quiet"),
          E[k]["line"] != (k[6:] in DEFECT_ROUTES))
    c("GBF5", "SF import-only: nothing from tc_signal", quiet(F["gb6:import_only"]), stderr=F["gb6:import_only"]["stderr"])
    c("GBF5", "SB import-only: the line (round 1's defect row)", B["gb6:import_only"]["line"])
    c("GBF5", "SF injected exit error: the line names cudaErrorLaunchFailure", F["gb6:inject"]["line"] and
      "cudaErrorLaunchFailure" in F["gb6:inject"]["stderr"] and F["gb6:inject"]["result"]["armed"] != 0)
    c("GBF5", "SF public synchronize() raises cudaErrorNoDevice", raised(F["gb6:public"]))
    c("GBF5", "SF public row: the exit line is still printed", F["gb6:public"]["line"])
    c("GBF5", "SB injected and public rows as round 1", B["gb6:inject"]["line"] and raised(B["gb6:public"]))
    for gate, checks in g.items():
        finish(gate, checks, {a: A[a] for a in ("SB", "SE", "SF")})
    m = []
    for name, arm, k, killed, assertion in (
            ("mBF1", "MF1", "public:daemon:before_release", lambda r: r["result"].get("returned") == "None",
             "GBF1 daemon row: public synchronize() returns None"),
            ("mBF2", "MF2", "slot:exit:1", quiet_but_marker, "GBF2 pre-existing error row: the exit is quiet"),
            ("mBF3", "MF3", "route:_conv_backward_config", lambda r: not r["line"],
             "GBF3 _conv_backward_config row: the exit is quiet")):
        r = A[arm]["rows"][k]
        seen = f"{MARK} {name}" in r["markers"]
        m.append({"mutant": name, "build": arm, "module_sha256": A[arm]["module_sha256"], "killing_row": k,
                  "killing_assertion": assertion, "result": r["result"], "stderr": r["stderr"], "marker_seen": seen,
                  "SF_row_ok": not killed(F[k]), "verdict": "KILLED" if killed(r) and seen else "SURVIVED"})
    json.dump({"gate": "GBF7", "verdict": "PASS" if all(x["verdict"] == "KILLED" and x["SF_row_ok"] for x in m) else "FAIL",
               "mutants": m}, open(os.path.join(OUT, "MUTANTS.json"), "w"), indent=1)
    print("GBF7", [(x["mutant"], x["verdict"], x["marker_seen"], x["SF_row_ok"]) for x in m])


def quiet_but_marker(r):
    return not r["line"] and all(l.startswith(MARK) for l in r["stderr"].splitlines())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    elif sys.argv[1] == "verdict":
        verdict()
