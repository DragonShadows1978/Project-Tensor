"""ENG10-F4 callback-length boundary, count rule and f4 verdict rows."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

TREE = Path(os.path.abspath(__file__)).parents[2]
FILES = {"fix5": TREE / "tc_signal/tests/test_fix5_findings.py", "dlpack": TREE / "tensor_cuda/tests/test_dlpack.py"}
PASS, FAIL = "passed", "failed"
HELPER = {
    "one_at_10.8": (["5.4"], 10.8, PASS), "one_at_10.4": (["5.2"], 10.4, PASS), "one_at_10.0": (["5.0"], 10.0, PASS),
    "two_at_10.8": (["5.4", "10.8"], 10.8, FAIL), "two_at_10.4": (["5.2", "10.4"], 10.4, FAIL),
    "none_at_5.0": ([], 5.0, PASS), "one_at_5.0": (["5.0"], 5.0, FAIL), "two_at_10.0": (["5.0", "10.0"], 10.0, FAIL)}
RULE = {0.1: 0, 4.99: 0, 5.0: 0, 5.01: 1, 5.5: 1, 9.99: 1, 10.0: 1, 10.01: 2, 12.0: 2, 19.99: 2, 20.0: 2, 20.01: 3, 45.0: 4}
NOMINAL = ["5.0", "10.0", "20.0", "40.0", "80.0"]
SIGNAL_LINE = "producer callback(s) (deleter, capsule destructor or __dlpack__) admitted on other threads before interpreter exit"
CORE_LINE = "DLPack release(s) admitted before exit"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def modules():
    import torch
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        return {name: load("eng10f4_" + name, path) for name, path in FILES.items()}


def outcome(call, *args):
    try:
        call(*args)
        return PASS, None
    except AssertionError as exc:
        return FAIL, str(exc).splitlines()[0]


@pytest.mark.parametrize("row", HELPER)
@pytest.mark.parametrize("name", FILES)
def test_helper_boundary(modules, record_property, name, row):
    printed, callback_s, want = HELPER[row]
    got, message = outcome(modules[name]._check_diag_lines, printed, callback_s, "")
    record_property("observed", json.dumps(dict(file=os.path.relpath(FILES[name], TREE), printed=printed, callback_s=callback_s,
                                                outcome=got, message=message)))
    assert got == want, f"{name} {row} {printed} at {callback_s} s {got}, want {want}. {message}"


def fix5_run(module, monkeypatch, callback_s, printed, counter, seen):
    stats = dict(releases_in_flight=0, callbacks_in_flight=0, release_admission_closed=True, exit_hook_calls=1, lifecycle_lock_failures=0)
    stderr = "".join(f"tc_signal: 1 DLPack {SIGNAL_LINE} still running after {s} s\n" for s in printed)

    def run(script, path, sleep, lines, **kw):
        seen.append([sleep, int(lines)])
        return (SimpleNamespace(returncode=0, stdout="DELETER finished\nFINALIZING True\n", stderr=stderr),
                dict(after_hook=dict(calls=1, done=1, finalizing=False, stats=stats)))
    monkeypatch.setattr(module, "_run", run)
    return outcome(module._census, "deferred", callback_s)


def dlpack_run(module, monkeypatch, callback_s, printed, counter, seen):
    stats = dict(released=1, in_flight=0, closing=True, shutdown_still_in_flight=0, shutdown_in_flight_at_close=1,
                 shutdown_wait_us=callback_s * 1e6, shutdown_timeouts=min(counter, 1), shutdown_diagnostics=counter)
    stderr = "".join(f"tensor_cuda: 1 {CORE_LINE} still running after {s} s\n" for s in printed)

    def run(mode, sleep, lines):
        seen.append([sleep, int(lines)])
        return (SimpleNamespace(returncode=0, stdout="FINAL finalizing=True\n",
                                stderr=stderr + "finished after\ninterpreter exit continues\n" * bool(printed)),
                dict(knob_s=5.0, before_hook=dict(stats=dict(in_flight=1)), after_hook=dict(
                    stats=stats, deleter_done=[True, False], deleter_calls=[1, 0], finalizing=False)))
    monkeypatch.setattr(module, "_run_n5", run)
    return outcome(module.test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit, callback_s)


RUN = {"fix5": fix5_run, "dlpack": dlpack_run}


@pytest.mark.parametrize("callback_s", RULE)
@pytest.mark.parametrize("name", FILES)
def test_one_count_rule(modules, monkeypatch, record_property, name, callback_s):
    module, count, seen, called = modules[name], RULE[callback_s], [], []
    check = module._check_diag_lines
    helper = [k for k in range(len(NOMINAL) + 1) if outcome(check, NOMINAL[:k], callback_s, "")[0] == PASS]
    monkeypatch.setattr(module, "_check_diag_lines", lambda *a: called.append(a[1]) or check(*a))
    result = RUN[name](module, monkeypatch, callback_s, NOMINAL[:count], count, seen)
    branch = "helper" if called else "no line"
    counters = [k for k in range(len(NOMINAL) + 1)
                if RUN[name](module, monkeypatch, callback_s, NOMINAL[:count], k, [])[0] == PASS] if name == "dlpack" else None
    row = dict(file=os.path.relpath(FILES[name], TREE), callback_s=callback_s, rule=module._diag_count(callback_s), sleep_argument=seen[0][0],
               lines_argument=seen[0][1], branch=branch, helper=helper, counters_accepted=counters, outcome=result[0], message=result[1])
    record_property("observed", json.dumps(row))
    assert row["rule"] == row["lines_argument"] == count and helper == [count], f"counts disagree at {callback_s} s, want {count} {row}"
    assert branch == ("helper" if count else "no line") and result[0] == PASS and counters in (None, [count]), row


f2 = load("eng10f4_f2_tools", TREE / "tensor_cuda/tests/test_eng10f2_tools.py")
round_verdict = pytest.fixture(params=["f4"])(f2.round_verdict.__wrapped__)
test_round_verdict_records_a_malformed_receipt = f2.test_round_verdict_records_a_malformed_receipt
test_round_verdict_compares_with_an_existing_verdict = f2.test_round_verdict_compares_with_an_existing_verdict
