"""ENG10-F3 rows of the exit-wait diagnostic checks."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

TREE = Path(os.path.abspath(__file__)).parents[2]
FILES = {"fix5": TREE / "tc_signal/tests/test_fix5_findings.py", "dlpack": TREE / "tensor_cuda/tests/test_dlpack.py"}
FIRST_S, LATE_S = 5.0, 0.5
PASS, FAIL = "passed", "failed"
ROWS = {
    "f2_r2": ([5.4, 10.9], 12.0, PASS), "on_time": ([5.0, 10.0], 12.0, PASS), "late_then_on_time": ([5.4, 10.7], 12.0, PASS),
    "one_line": ([5.0], 5.5, PASS), "no_line": ([], 0.1, PASS), "latest_accepted": ([5.4, 11.2], 12.0, PASS),
    "early_first": ([4.8], 5.5, FAIL), "early_first_of_two": ([4.8, 9.6], 12.0, FAIL), "below_twice_first": ([5.4, 10.4], 12.0, FAIL),
    "first_due_plus_0.6": ([5.6, 11.2], 12.0, FAIL), "second_due_plus_0.6": ([5.0, 10.6], 12.0, FAIL),
    "first_due_plus_0.5": ([5.5], 5.5, FAIL), "second_due_plus_0.5": ([5.4, 11.3], 12.0, FAIL), "just_below_twice": ([5.4, 10.6], 12.0, FAIL),
    "missing_second": ([5.2], 12.0, FAIL), "missing_both": ([], 12.0, FAIL), "missing_first": ([], 5.5, FAIL),
    "extra_third": ([5.0, 10.0, 20.0], 12.0, FAIL), "extra_second": ([5.0, 10.0], 5.5, FAIL), "any_line": ([5.0], 0.1, FAIL),
    "any_early_line": ([0.1], 0.1, FAIL)}
COUNT = {0.1: 0, 5.5: 1, 12.0: 2}
SIGNAL_LINE = ("tc_signal: 1 DLPack producer callback(s) (deleter, capsule destructor or __dlpack__) admitted on other threads "
               "before interpreter exit still running after %.1f s; interpreter exit waits for them (no new one is admitted)\n")
CORE_LINE = ("tensor_cuda: 1 DLPack release(s) admitted before exit still running after %.1f s; interpreter exit waits for them "
             "(no new release is admitted)\n")


@pytest.fixture(scope="module")
def modules():
    import torch
    out = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        for name, path in FILES.items():
            spec = importlib.util.spec_from_file_location("eng10f3_" + name, path)
            out[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(out[name])
    return out


def fix5_case(module, monkeypatch, printed, callback_s, seen):
    stats = dict(releases_in_flight=0, callbacks_in_flight=0, release_admission_closed=True, exit_hook_calls=1, lifecycle_lock_failures=0)
    r = SimpleNamespace(returncode=0, stdout="DELETER finished\nFINALIZING True\n", stderr="".join(SIGNAL_LINE % s for s in printed))

    def run(script, path, sleep, lines, **kw):
        seen.append([float(sleep), int(lines)])
        return r, dict(after_hook=dict(calls=1, done=1, finalizing=False, stats=stats))
    monkeypatch.setattr(module, "_run", run)
    module._census("deferred", callback_s)


def dlpack_case(module, monkeypatch, printed, callback_s, seen):
    late = callback_s > FIRST_S
    stats = dict(released=1, in_flight=0, closing=True, shutdown_still_in_flight=0, shutdown_in_flight_at_close=1,
                 shutdown_wait_us=callback_s * 1e6, shutdown_timeouts=int(late), shutdown_diagnostics=COUNT[callback_s])
    r = SimpleNamespace(returncode=0, stdout="FINAL finalizing=True\n",
                        stderr="".join(CORE_LINE % s for s in printed) + "finished after\ninterpreter exit continues\n" * late)

    def run(mode, sleep, lines):
        seen.append([float(sleep), int(lines)])
        return r, dict(knob_s=5.0, before_hook=dict(stats=dict(in_flight=1)), after_hook=dict(
            stats=stats, deleter_done=[True, False], deleter_calls=[1, 0], finalizing=False))
    monkeypatch.setattr(module, "_run_n5", run)
    module.test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit(callback_s)


CASE = {"fix5": fix5_case, "dlpack": dlpack_case}


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize("name", FILES)
def test_diag_check(modules, monkeypatch, record_property, name, row):
    printed, callback_s, want = ROWS[row]
    seen, outcome, message = [], PASS, None
    try:
        CASE[name](modules[name], monkeypatch, printed, callback_s, seen)
    except AssertionError as exc:
        outcome, message = FAIL, str(exc)
    record_property("observed", json.dumps(dict(file=os.path.relpath(FILES[name], TREE), printed=printed, callback_s=callback_s,
                                                script_arguments=seen, outcome=outcome, message=message)))
    assert seen == [[callback_s, COUNT[callback_s]]]
    assert outcome == want, f"{name} {row} {printed} at {callback_s} s {outcome}, want {want}. {message}"


def cases(module, name):
    tests = ([module.test_fix5_v501_immediate_refusal_deleter_in_flight_at_exit, module.test_fix5_v501_deferred_release_in_flight_at_exit]
             if name == "fix5" else [module.test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit])
    for test in tests:
        mark, = test.pytestmark
        yield from ((test.__name__, value) for value in mark.args[1])


# Interval doubling of the due times (Moore 1966, unverified here, lead to check).
def due_ranges(callback_s):
    low = high = FIRST_S
    out = [[low, high]]
    while low < callback_s:
        low, high = 2 * low, 2 * (high + LATE_S)
        out.append([low, high])
    return out


@pytest.mark.parametrize("name", FILES)
def test_line_count_is_fixed_under_the_bound(modules, monkeypatch, record_property, name):
    rows = []
    for test, callback_s in cases(modules[name], name):
        seen, ranges = [], due_ranges(callback_s)
        with pytest.raises(AssertionError):
            CASE[name](modules[name], monkeypatch, [0.1], callback_s, seen)
        before = [r for r in ranges if r[1] + LATE_S <= callback_s]
        after = [r for r in ranges if r[0] >= callback_s]
        rows.append(dict(test=test, callback_s=callback_s, due_ranges_s=ranges, latest_line_s=[r[1] + LATE_S for r in before],
                         lines=len(before), lines_argument=seen[0][1], fixed=len(before) + len(after) == len(ranges), moved=None))
    record_property("observed", json.dumps(rows))
    assert [r["callback_s"] for r in rows] == [0.1, 5.5, 12.0] * (len(rows) // 3) and rows
    assert all(r["fixed"] and r["lines"] == r["lines_argument"] for r in rows), rows
