"""ENG10-F3 K3 lateness of the exit-wait diagnostic lines on the no-device route."""
from decimal import Decimal
import importlib.util
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_suite as suite

RUNS, CALLBACK_S, LINES = 20, 12.0, 2
FIX5 = "tc_signal/tests/test_fix5_findings.py"


def load(tree):
    import torch
    real, torch.cuda.is_available = torch.cuda.is_available, lambda: True
    try:
        spec = importlib.util.spec_from_file_location("eng10f3_fix5", tree / FIX5)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        torch.cuda.is_available = real
    return module


def lateness(printed):
    lines = [Decimal(p) for p in printed]
    due = [Decimal(5), *(2 * line for line in lines)]
    return [[str(d), str(line), str(line - d)] for d, line in zip(due, lines)]


def main():
    ec.check_cpu()
    tree = suite.tree_for("E", suite.F3)
    module = load(tree)
    os.nice(19 - os.getpriority(os.PRIO_PROCESS, 0))
    env = module._env(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(
        map(str, (tree / "tensor_cuda", tree / "tc_signal", tree))))
    runs = []
    for n in range(RUNS):
        load0 = os.getloadavg()
        r, res = module._run(module._EXIT_SCRIPT, "immediate_nogpu", repr(CALLBACK_S), str(LINES), env=env)
        printed = module._DIAG_RE.findall(r.stderr)
        try:
            module._check_diag_lines(printed, CALLBACK_S, r.stderr)
            check = "passed"
        except AssertionError as exc:
            check = str(exc).splitlines()[0]
        runs.append(dict(run=n + 1, rc=r.returncode, result=res is not None, load_start=load0, load_end=os.getloadavg(),
                         due_printed_late_s=lateness(printed), check=check))
        print(n + 1, r.returncode, round(load0[0], 1), runs[-1]["due_printed_late_s"], check, flush=True)
    late = [[float(x[2]) for x in r["due_printed_late_s"][k:k + 1]] for r in runs for k in range(LINES)]
    first, second = sum(late[::2], []), sum(late[1::2], [])
    loads = [r[k][0] for r in runs for k in ("load_start", "load_end")]
    ec.write(suite.F3_ART / "K3.json", dict(
        verdict="RECORDED", bar=None, utc=ec.now(), route="tc_signal immediate_nogpu census script, CUDA_VISIBLE_DEVICES empty",
        script=str(tree / FIX5), script_sha256=ec.sha(tree / FIX5), modules=ec.read(suite.F3_ART / "SUITE_EXPORT_E.json")["modules"],
        callback_s=CALLBACK_S, nice=os.getpriority(os.PRIO_PROCESS, 0), cpus=os.cpu_count(), runs=runs,
        lines=len(first) + len(second), first_line_late_s=[min(first), max(first)], later_line_late_s=[min(second), max(second)],
        load1=[min(loads), max(loads)], findings=[r["run"] for r in runs if any(float(x[2]) >= 0.5 for x in r["due_printed_late_s"])],
        resolution="One printed decimal, 0.05 s on the first line and 0.15 s on the second"))
    print("K3", [min(first), max(first)], [min(second), max(second)], [min(loads), max(loads)])


if __name__ == "__main__":
    main()
