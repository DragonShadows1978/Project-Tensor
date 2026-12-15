"""ENG8A-F4 GL0 CPU reproduction: REV4-F02 (rank-9 empty nan_to_num backward) and REV4-F03 (raising metaclass
__name__ in causal_pv's named refusal), each in its own child interpreter on one build's package, GPU hidden (99).

  python3 -B -P scripts/eng8af4_gl0.py <out.json> <arm> [<arm> ...]     arms: G, H, I (tensor_cuda/build-eng8a/<arm>/pkg)

Each record carries the observed signal the review receipt names: the forward/backward shapes or the rank error text
(REV4 empty.py), and the exception type, text, cause and context (REV4 index2.py).

Prior art: the REV4 probes (artifacts/eng8a_rev4/REPORT.md, empty.py and index2.py), whose cases this repeats; PEP 357
(operator.index). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import json, os, sys
assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
rec = {"module": os.path.realpath(tc._C.__file__), "rank": [], "metaclass": []}
for rank in (8, 9, 10):
    r = {"rank": rank}
    try:
        x = tc.ones([0] + [1] * (rank - 1), device="cpu", requires_grad=True)
        y = x.nan_to_num()
        r["forward_shape"] = list(y.shape)
        y.backward()
        r["backward"] = "ok"
        r["grad_shape"] = list(x.grad.shape)
        r["grad_dtype"] = str(x.grad.numpy().dtype)
    except Exception as e:
        r["backward"] = "raised"
        r["exc_type"] = type(e).__name__
        r["message"] = str(e)
    rec["rank"].append(r)

class Meta(type):
    @property
    def __name__(cls):
        raise RuntimeError("name lookup failed")

class BadName(np.int64, metaclass=Meta):
    __index__ = None

class BadGate(metaclass=Meta):
    pass

w = tc.ones(8, 6, device="cpu")
v = tc.ones(6, 1, device="cpu")
for label, kind in (("BadName", BadName), ("BadGate", BadGate)):
    for name in ("chunk_rows", "first_query", "window"):
        args = dict(chunk_rows=4, first_query=1, window=0)
        args[name] = kind(4) if kind is BadName else kind()
        r = {"case": label, "arg": name}
        try:
            tc.causal_pv(w, v, **args)
            r["outcome"] = "returned"
        except BaseException as e:
            r.update(outcome="raised", exc_type=type(e).__name__, message=str(e),
                     cause=None if e.__cause__ is None else type(e.__cause__).__name__,
                     cause_message=None if e.__cause__ is None else str(e.__cause__),
                     context=None if e.__context__ is None else type(e.__context__).__name__)
        rec["metaclass"].append(r)
print("ENG8AF4GL0 " + json.dumps(rec), flush=True)
'''


def run(arm):
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TMPDIR="/tmp/eng8af4_tmp", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg], env=env, capture_output=True, text=True,
                       timeout=300, cwd="/tmp/eng8af4_tmp")
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4GL0 ")]
    rec = json.loads(lines[-1][11:]) if lines else {"child_error": p.returncode, "stderr_tail": p.stderr[-3000:]}
    rec["child_exit"] = p.returncode
    return rec


def main():
    out, arms = sys.argv[1], sys.argv[2:]
    res = {a: run(a) for a in arms}
    with open(os.path.join(ROOT, out), "w") as f:
        json.dump(res, f, indent=1)
    for a, r in res.items():
        print("==", a, r.get("module"), "exit", r["child_exit"])
        for x in r.get("rank", []):
            print("  rank", x["rank"], x.get("backward"), x.get("grad_shape") or x.get("message"))
        for x in r.get("metaclass", []):
            print("  ", x["case"], x["arg"], x.get("exc_type"), x.get("message"), "cause", x.get("cause"),
                  "context", x.get("context"))
        if "child_error" in r:
            print(r["stderr_tail"])


if __name__ == "__main__":
    main()
