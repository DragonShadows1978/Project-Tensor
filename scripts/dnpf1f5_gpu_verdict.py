"""Verify sealed GPU returns or constructed post-device fixtures."""
# Project-Tensor ENG-DNPF1-F4 (2026): byte comparisons and process-exit verdicts.
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1f5_gpu_line import ART, GPU, MANIFEST, TMP, preflight, read, save
from dnpf1f5_gpu_rows import NAMES, draws, identity, key, require, selected


def target(arm, n):
    return dict(tokens=n, contract=True, inputs_unchanged=True,
                compared_with_E=arm=="Epp", compared_with_chain=arm=="Epp")


def verify(name, spec, result):
    require(result["line"]==name and result["status"]=="COMPLETE" and result["host"] is False, "incomplete")
    require(result["modules"]==spec["module_sha256"], "module mismatch")
    todo = selected(name)
    for arm in spec["builds"]:
        data = result[arm]
        require(data["module"]==spec["module_sha256"][arm] and not data["markers"] and not data["host"], "pin or marker")
        require(set(data["rows"])=={key(c) for c in todo}, "coverage")
        for c in todo:
            require(data["rows"][key(c)]==target(arm,c[2]), f"{name} {arm} {key(c)}")


def line_argv(spec, name, path, line):
    require(line["line"]==name and line["argv"]==[*spec["argv"][:-1],str(path)], "forge argv")


def verify_run(name, spec, path, line):
    line_argv(spec, name, path, line)
    require(line["forge_exit"]==0, f"forge exit {line['forge_exit']}")
    result_path = path/"RESULT.json"
    verify(name,spec,read(result_path))
    return dict(line=name,verdict="PASS",receipt=str(result_path))


def live(name):
    spec = preflight(name)
    path = GPU/name
    line = read(GPU/(name+".json"))
    if line["forge_exit"]==75:
        line_argv(spec, name, path, line)
        require(not (path/"RESULT.json").exists(), "lease-busy attempt produced RESULT.json")
        path = GPU/(name+"_r2")
        line = read(GPU/(path.name+".json"))
    return verify_run(name, spec, path, line)


class Array:
    def __init__(self,x):
        self.x = x
        self.shape = x.shape

    def data_ptr(self):
        return self.x.__array_interface__["data"][0]

    def numpy(self):
        return self.x

    def slice(self, axis, start, length):
        return Array(self.x.take(range(start, start+length), axis=axis))

    def reshape(self, shape):
        return Array(self.x.reshape(shape))


def flip_bit(x):
    changed = x.copy()
    changed.view(np.uint32).flat[0] ^= np.uint32(1)
    return changed


def fixtures(name, spec):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="99", "CPU fixture visibility")
    folder = Path(tempfile.mkdtemp(prefix="f5_fixtures_", dir=TMP))
    baseline = folder/"baseline.npy"
    c = selected(name)[0]
    xs = draws(*c)
    out, state = (np.ones_like(xs[i]) for i in (2,7))
    step = (out[:, 0], state)
    receipt = []

    def run_fixture(label, fn, rejection=None):
        try:
            result = fn()
        except ValueError as exc:
            require(str(exc)==rejection, f"{label}: {exc}")
            receipt.append(dict(case=label, expected="RED", actual="RED", reason=str(exc)))
            return None
        require(rejection is None, f"{label}: negative control accepted")
        receipt.append(dict(case=label, expected="PASS", actual="PASS"))
        return result

    def row(arm, prefill=(out,state), chained=step, mutate=None):
        def call(*args):
            if mutate is not None:
                args[mutate].x.view(np.uint32).flat[0] ^= np.uint32(1)
            return [Array(x.copy()) for x in prefill]

        tc = SimpleNamespace(gated_delta_prefill=call,
                             gated_delta_step=lambda *args: [Array(x.copy()) for x in chained])
        return identity(tc, [Array(x.copy()) for x in xs], c[2], baseline, arm)

    e = row("E")
    epp = run_fixture("equal arrays", lambda: row("Epp"))
    for label, i in (("out", 0), ("new_state", 1)):
        mismatch = [out, state]
        mismatch[i] = flip_bit(mismatch[i])
        run_fixture(f"Epp prefill vs E: {label} one bit", lambda: row("Epp", prefill=mismatch),
                    f"E vs Epp: {label} mismatch")
        mismatch = list(step)
        mismatch[i] = flip_bit(mismatch[i])
        run_fixture(f"Epp prefill vs chain: {label} one bit", lambda: row("Epp", chained=mismatch),
                    f"P1 step: {label} mismatch")
    for i, operand in enumerate(NAMES):
        run_fixture(f"prefill changes {operand} by one bit", lambda: row("Epp", mutate=i),
                    f"prefill changed {[operand]}")

    result = dict(line=name, modules=spec["module_sha256"], host=False, status="COMPLETE", verdict="PASS")
    for arm, data in (("E", e), ("Epp", epp)):
        result[arm] = dict(rows={key(case): dict(data, tokens=case[2]) for case in selected(name)},
                           markers=[], module=spec["module_sha256"][arm], host=False)
    save(folder/"RESULT.json", result)
    line = dict(line=name, argv=[*spec["argv"][:-1], str(folder)], forge_exit=0)
    run_fixture("PASS result at exit 0", lambda: verify_run(name, spec, folder, line))
    run_fixture("PASS result at exit 124", lambda: verify_run(name, spec, folder, dict(line, forge_exit=124)),
                "forge exit 124")
    save(ART/"VERDICT_FIXTURES.json", dict(verdict="PASS", cases=receipt, count=len(receipt),
                                          fixture_dir=str(folder), timeout_result_status=result["verdict"]))
    print("fixture checks",len(receipt))


if __name__ == "__main__":
    action,*args=sys.argv[1:]
    lines = read(MANIFEST)["lines"]
    if action=="fixtures":
        fixtures("G5", preflight("G5"))
    else:
        require(action in ("all", "check") and (action=="all" or len(args)==1), "verdict command")
        failed = False
        for name in lines if action=="all" else args:
            try:
                verdict = live(name)
            except Exception as exc:
                verdict = dict(line=name,verdict="RED",reason=str(exc))
                failed = True
            print(verdict)
            dest = GPU/(name+"_VERDICT.json")
            if not dest.exists():
                save(dest,verdict)
        raise SystemExit(int(failed))
