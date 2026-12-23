"""ENG9B-F1 R-B3 census: every tc_signal binding and Python function that reaches a CUDA or cuBLAS call, and its mark.

  python3 -B -P scripts/eng9b_f1_routes.py     -> artifacts/eng9b_f1/DEVICE_ROUTES.json

Prior art: a source census checked against the live module's attributes; no prior art known to me.
"""
import ast
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9b_f1_rows as rows  # noqa: E402

SRC = ["tc_signal/src/bindings.cpp", "tc_signal/src/lstm_bindings.cpp", "tc_signal/src/m4_bindings.cpp"]
UNITS = SRC + ["tc_signal/src/" + n for n in ("dlpack_operand.cpp", "cuda_guard.h", "conv.cu", "conv_backward.cu",
                                               "lstm.cu", "norms.cu", "small_ops.cu")]
RAW = {"_exit_close_admission": "raw_exit_close_admission", "_exit_hook_runner": "raw_exit_hook_runner",
       "_exit_report_written": "raw_exit_report_written"}
CALL = re.compile(r"\b(cuda(?!GetError)[A-Z]\w*|cublas[A-Z]\w*)\s*\(|<<<")
NOT_DEVICE = {
    "_conv_backward_scratch": "host geometry and integer limits only",
    "_exit_close_admission": "closes admission and waits for host callbacks",
    "_exit_report_written": "clears a host flag",
    "_mark_device_requested": "is the mark itself",
    "_test_inject": "arms host flags", "_test_injection_armed": "reads host flags",
    "m4_tuning": "returns compile-time constants", "pending_stats": "reads host counters",
    "_exit_hook_runner": "the exit runner: its device-count probe and its release are not a request for device work "
                         "(R-B1); marking here would make every no-device exit loud",
    "_exit_synchronize": "the exit runner's own release (R-B1, A1-3); not a request for device work"}
PROBES = {"_conv_backward_scratch": "C._conv_backward_scratch(False, [1, 1, 4], [1, 1, 2], [1, 1, 3], (1, 0, 0, 0, 1, 1))",
          "_exit_close_admission": "C._exit_close_admission(None)", "_exit_report_written": "C._exit_report_written()",
          "_mark_device_requested": "C._mark_device_requested()", "_test_inject": "C._test_inject(['clear'])",
          "_test_injection_armed": "C._test_injection_armed()", "m4_tuning": "C.m4_tuning()",
          "pending_stats": "C.pending_stats()"}
PROBE = r'''
import atexit, ctypes, json
import tc_signal as ts
from tc_signal import _tc_signal as C
atexit.unregister(C._exit_hook_runner)
L = ctypes.CDLL(None); L.eng8_calls.restype = ctypes.c_ulong
out = {}
for name, expr in %r.items():
    n = L.eng8_calls(); eval(expr); out[name] = L.eng8_calls() - n
n = L.eng8_calls(); C.synchronize(); out['(control) synchronize'] = L.eng8_calls() - n
print(json.dumps({'calls': out, 'names': sorted(k for k in dir(C) if callable(getattr(C, k)) and not k.startswith('__'))}))
'''


def strip(text):
    return re.sub(r"//[^\n]*", lambda m: " " * len(m.group()), text)


def block(text, start):
    i = text.index("{", start)
    depth = 0
    for j in range(i, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if depth == 0:
            return text[i:j + 1]
    raise ValueError(start)


def functions(files):
    out = {}
    for f in files:
        t = strip(open(os.path.join(ROOT, f)).read())
        for m in re.finditer(r"^[A-Za-z_][\w:<>,&\* ]*?[ \*&](\w+)\(([^;{}]*)\)( const)?( noexcept)?\s*(:[^;{}]*)?\{", t, re.M):
            out.setdefault(m.group(1), []).append((f, t.count("\n", 0, m.start(1)) + 1, block(t, m.end() - 1)))
        for m in re.finditer(r"^  (?:explicit |~)?(DeviceGuard|QuietDeviceGuard|StrictGemm)\([^;]*?\)[^;{]*\{", t, re.M):
            out.setdefault(m.group(1), []).append((f, t.count("\n", 0, m.start(1)) + 1, block(t, m.end() - 1)))
    return out


def reach(body, F, seen, where):
    hits = []
    for m in CALL.finditer(body):
        hits.append((m.group(1) or "kernel launch <<<>>>") + " in " + where)
    for n in set(re.findall(r"\b(\w+)\b(?=\s*[\(\{]|\s+\w+[\(\{])", body)) & set(F):
        if n in seen:
            continue
        seen.add(n)
        for f, line, b in F[n]:
            hits += reach(b, F, seen, f"{n} ({f}:{line})")
    return hits


def main():
    F = functions(UNITS)
    marks = {"mark_device_requested();", "drain_completed();"}
    routes, unmarked = [], []
    for f in SRC:
        t = strip(open(os.path.join(ROOT, f)).read())
        line = lambda pos: t.count("\n", 0, pos) + 1
        for m in re.finditer(r'm\.def\(\s*"(\w+)",|m\.add_object\("(\w+)"', t):
            name = m.group(1) or m.group(2)
            if name in RAW:
                body, entry = F[RAW[name]][0][2], RAW[name]
                f0, l0 = F[RAW[name]][0][:2]
            else:
                ref = re.match(r'm\.def\(\s*"\w+",\s*&(\w+)\)', t[m.start():])
                entry = ref.group(1) if ref else None
                f0, l0 = f, line(m.start())
                body = F[entry][0][2] if ref else block(t, t.index("(", t.index("[", m.end()) + 1))
            calls = sorted(set(reach(body, F, set(), "binding body")))
            site = None
            hit = next((k for k in marks if k in body), None)
            if hit:
                first = min((x.start() for x in re.finditer(r"\bcuda[A-Z]\w*\(|cublas_config\(device|build_info\(\);|"
                                                             r"conv_backward_config\(device", body)), default=len(body))
                assert body.index(hit) < first, name
                base_f, base_l = F[entry][0][:2] if entry else (f0, l0)
                site = {"mark": hit, "in": entry or "binding body", "first_statement": body[1:].strip().startswith(hit),
                        "near": f"{base_f}:{base_l}"}
            else:
                for g in re.findall(r"\b(\w+)\(", body):
                    if g in F and any(b[1:].strip().startswith(tuple(marks)) for _, _, b in F[g] if _):
                        fn, ln, b = next(x for x in F[g] if x[2][1:].strip().startswith(tuple(marks)))
                        site = {"mark": b[1:].strip().split("\n")[0], "in": g, "first_statement": True, "near": f"{fn}:{ln}"}
                        break
                if name == "synchronize":
                    fn, ln, b = F["release_all"][0]
                    assert "if (!exit_release) mark_device_requested();" in b.split("PendingState& st")[0]
                    site = {"mark": "if (!exit_release) mark_device_requested();", "in": "release_all(false)",
                            "first_statement": True, "near": f"{fn}:{ln}"}
            r = {"route": name, "kind": "binding", "defined": f"{f}:{line(m.start())}",
                 "device_route": name not in NOT_DEVICE, "marking_site": site if name not in NOT_DEVICE else None,
                 "cuda_calls_reached": len(calls), "cuda_call_evidence": calls[:6]}
            if name in NOT_DEVICE:
                r["reason"] = NOT_DEVICE[name]
            elif site is None or not calls:
                unmarked.append(name)
            routes.append(r)
    py = []
    d = os.path.join(ROOT, "tc_signal/tc_signal")
    for n in sorted(os.listdir(d)):
        if not n.endswith(".py"):
            continue
        for node in ast.walk(ast.parse(open(os.path.join(d, n)).read())):
            if not isinstance(node, ast.FunctionDef):
                continue
            own = sorted({x.attr for x in ast.walk(node) if isinstance(x, ast.Attribute) and
                          isinstance(x.value, ast.Name) and x.value.id in ("_C", "C")})
            ct = sorted({x.attr for x in ast.walk(node) if isinstance(x, ast.Attribute) and x.attr.startswith("cuda")})
            names = {x.id for x in ast.walk(node) if isinstance(x, ast.Name)}
            helper = "_device" in names and n == "_conv_backward.py"
            if own or ct or helper:
                r = {"function": f"tc_signal/tc_signal/{n}:{node.lineno} {node.name}", "bindings": own}
                if ct:
                    text = ast.get_source_segment(open(os.path.join(d, n)).read(), node)
                    assert text.index("_C._mark_device_requested()") < text.index("runtime.cudaGetDevice")
                    r["ctypes_calls"], r["marking_site"] = ct, "_C._mark_device_requested() before the ctypes call"
                py.append(r)
    sf = rows.package("SF")[0]
    T = rows.load("tc_signal/tests/test_eng9b_f1_exit.py", "eng9b_f1_exit_routes")
    env = dict(os.environ, PYTHONPATH=sf, LD_PRELOAD=T.build_fakert(rows.SCRATCH), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", PROBE % PROBES], env=env, capture_output=True, text=True,
                       timeout=120)
    live = json.loads(p.stdout)
    names = sorted(r["route"] for r in routes)
    device = {r["route"] for r in routes if r["device_route"]}
    tested = set(T.ROUTE_NAMES)
    checks = {"source names equal the live module's callables": names == live["names"],
              "every device route has a mark and a CUDA call": not unmarked,
              "every device route has a GBF3 row": device == {n for n in tested if not n.startswith("py:")},
              "ctypes calls in Python only in _current_cuda_device": [x["function"].split()[-1] for x in py
                                                                       if "ctypes_calls" in x] == ["_current_cuda_device"],
              "not-device bindings make 0 runtime calls (stand-in)": all(live["calls"][n] == 0 for n in PROBES),
              "control synchronize makes runtime calls": live["calls"]["(control) synchronize"] > 0}
    rec = {"rule": "R-B3", "verdict": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
           "device_routes": len(device), "bindings": len(routes), "routes": routes, "python_functions": py,
           "python_ctypes_routes": ["conv1d_backward", "conv_transpose1d_backward"],
           "judged_not_tc_signal_device_calls": {
               "_default_allocator (tensor_cuda.empty) and producers' __dlpack__ / .numpy()":
                   "the calls belong to tensor_cuda or the producer; every tc_signal path reaches them after a *_plan binding, "
                   "which has already marked"},
           "evidence_note": "cuda_call_evidence is a name-based reach over tc_signal/src (it over-counts shared names)",
           "stand_in_calls": live["calls"], "unmarked": unmarked}
    json.dump(rec, open(os.path.join(ROOT, "artifacts/eng9b_f1/DEVICE_ROUTES.json"), "w"), indent=1)
    print("DEVICE_ROUTES", rec["verdict"], checks, "unmarked", unmarked)
    for r in routes:
        print(r["route"], "|", r["marking_site"] and (r["marking_site"]["in"], r["marking_site"]["near"]), "|",
              r["cuda_calls_reached"], r["cuda_call_evidence"][:1])
    if names != live["names"]:
        print(set(names) ^ set(live["names"]))


if __name__ == "__main__":
    main()
