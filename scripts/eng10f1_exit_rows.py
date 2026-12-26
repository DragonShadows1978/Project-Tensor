"""ENG10-F1 repeated CPU runs of the held exit-hook tests."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec

SIGNAL = "tc_signal/tests/test_fix{}_findings.py::test_fix{}_"
FAMILY = {
    SIGNAL.format(5, 5): (
        "v501_immediate_refusal_deleter_in_flight_at_exit", "v501_deferred_release_in_flight_at_exit",
        "v501_immediate_refusal_with_no_visible_gpu", "v501_capsule_destructor_in_flight_at_exit",
        "v501_producer_dlpack_callback_in_flight_at_exit_and_late_capsule_drop_is_kept",
        "v501_throwing_cpp_deleter_in_flight_at_exit_is_contained_once",
        "v501_synchronize_does_not_wait_for_a_release_running_on_another_thread",
        "v501_exit_hook_inside_its_own_deleter_does_not_wait_for_itself",
        "v501_exit_hook_inside_its_own_producer_callback_does_not_wait_and_later_drops_are_kept",
        "v502_one_shot_query_failure_is_recorded_and_reported_once",
        "sweep_d_failed_event_record_is_recorded_and_reported_once"),
    SIGNAL.format(6, 6): (
        "exit_hook_still_waits_for_an_admitted_callback_on_another_thread",
        "v601_release_started_after_synchronize_began_is_not_waited_for",
        "v601_synchronize_does_not_wait_for_a_release_blocked_on_a_caller_held_lock",
        "sweep_g_keyword_conversion_at_exit_is_refused_not_run"),
    SIGNAL.format(7, 7): (
        "v701_exit_hook_closes_and_waits_whatever_the_knob_holds",
        "v701_exit_hook_closes_and_waits_without_a_visible_gpu",
        "v701_exit_hook_closes_when_synchronize_raises_anything",
        "v701_keyboardinterrupt_at_the_hooks_first_bytecode_is_covered_by_the_runner",
        "v701_hook_whose_module_lost_C_is_covered_by_the_runner",
        "v701_exit_hook_closes_when_stderr_is_gone_or_raises",
        "sweep_i_exit_close_step_raising_after_the_close_is_logged_and_skips_nothing",
        "l1_exit_wait_polling_fallback_is_diagnosed", "l1_device_wait_of_exit_is_diagnosed"),
    "tensor_cuda/tests/test_dlpack.py::test_": (
        "fix2_n5_in_flight_foreign_release_completes_before_finalization",
        "fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit",
        "fix5_sweep_c_core_exit_wait_on_a_non_main_thread_never_aborts",
        "fix6_v602_argument_method_on_a_daemon_thread_at_exit_is_never_run",
        "fix6_sweep_g_core_keyword_conversion_at_exit_is_refused_not_run",
        "fix7_v701_core_exit_hook_closes_and_waits_whatever_the_knob_holds",
        "fix7_v701_core_keyboardinterrupt_at_the_hooks_first_bytecode_is_covered_by_the_runner",
        "fix7_v701_core_hook_whose_module_lost_C_is_covered_by_the_runner",
        "fix7_v701_core_exit_hook_closes_when_stderr_is_gone_or_raises",
        "fix7_sweep_i_core_exit_close_retries_a_failed_lifecycle_lock_instead_of_skipping_the_close",
        "fix7_l1_core_lock_retry_wait_is_diagnosed_like_the_exit_wait"),
}
NOT_HELD = ("exit_hook_inside_its_own", "v601_", "sweep_g_keyword", "v502_", "sweep_d_", "device_wait")
NODES = tuple(head + name for head, names in FAMILY.items() for name in names)
COUNTERS = ("exit_in_flight_at_close", "exit_hook_calls", "releases_in_flight",
            "in_flight_at_close", "shutdown_calls", "in_flight")


def held(node):
    return any(node.startswith(n) for n in NODES) and not any(n in node for n in NOT_HELD)


def counters(result):
    found = defaultdict(list)
    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k in COUNTERS and type(v) in (int, bool):
                    found[k].append(int(v))
                walk(v)
    walk(result)
    return dict(found)


# pytest hooks (2004), subprocess (PEP 324, 2003). ENG10-F1 per-run records.
class Recorder:
    def __init__(self):
        self.runs = []
        self.node = None

    def pytest_runtest_protocol(self, item):
        self.node = dict(id=item.nodeid, start_load1=os.getloadavg()[0], nice=os.nice(0), children=[], outcome=None)

    def pytest_runtest_logreport(self, report):
        if report.when == "call" or report.outcome != "passed":
            self.node["outcome"] = report.outcome if report.when == "call" else report.when + " " + report.outcome
            if report.outcome != "passed":
                self.node["why"] = str(report.longrepr)[-1500:].replace(str(Path.home()), "$HOME")
        if report.when == "teardown":
            self.node["end_load1"] = os.getloadavg()[0]
            self.runs.append(self.node)

    def wrap(self, run):
        def recorded(argv, *args, **kw):
            began = time.monotonic()
            pin = os.environ.get("ENG10F1_PIN")
            p = run(["taskset", "-c", pin, *argv] if pin and argv[1:2] == ["-c"] else argv, *args, **kw)
            if self.node is None or len(argv) < 3 or argv[1] != "-c":
                return p
            def text(fd):
                return os.pread(fd, os.fstat(fd).st_size, 0).decode(errors="replace")
            own = kw.get("env", {}).get("RESULT_FD")
            out = (text(int(own)) if own else "") or p.stdout
            err = text(kw["stderr"].fileno()) if hasattr(kw.get("stderr"), "fileno") else p.stderr
            lines = [s[s.index("RESULT ") + 7:] for s in out.splitlines() if "RESULT {" in s]
            row = dict(rc=p.returncode, seconds=round(time.monotonic() - began, 3), result_lines=len(lines), parsed=0,
                       reports="RESULT " in argv[2],
                       device=kw["env"].get("CUDA_VISIBLE_DEVICES"), hold_limit="HOLD LIMIT" in err,
                       markers=sorted({s for s in err.splitlines() if s.startswith("ENG10F1_MUTANT_LINE ")}))
            for line in lines:
                try:
                    row["counters"] = counters(json.loads(line))
                    row["parsed"] += 1
                except ValueError:
                    pass
            self.node["children"].append(row)
            return p
        return recorded


def session(tree, out, nodes, home):
    ec.check_cpu()
    for rel in ("tensor_cuda", "tc_signal"):
        sys.path.insert(0, str(tree / rel))
    os.environ.update(PYTHONPATH=os.pathsep.join(str(tree / p) for p in ("tensor_cuda", "tc_signal", ".")),
                      PYTHONDONTWRITEBYTECODE="1", TC_SIGNAL_PYBIND11_INCLUDE=ec.PYBIND + "/include",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.chdir(tree)
    import pytest
    import torch
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    log = Recorder()
    subprocess.run = log.wrap(subprocess.run)
    rc = int(pytest.main(["-q", "-p", "no:cacheprovider", "--tb=short", "--rootdir", str(tree), "--basetemp",
                          str(home / "pt"), *nodes], plugins=[log]))
    import tensor_cuda as tc
    import tc_signal as ts
    ec.write(out, dict(tree=str(tree), rc=rc, runs=log.runs, end=ec.now(),
                       modules=dict(E=ec.sha(tc._C.__file__), S=ec.sha(ts._C.__file__))))


def summary(rounds):
    ids = defaultdict(list)
    for n, data in enumerate(rounds):
        for run in data["runs"]:
            ids[run["id"]].append(dict(run, round=n))
    loads = [run[k] for rows in ids.values() for run in rows for k in ("start_load1", "end_load1")]
    children = [c for rows in ids.values() for run in rows for c in run["children"]]
    return dict(ids={k: dict(runs=len(v), passes=sum(r["outcome"] == "passed" for r in v)) for k, v in ids.items()},
                runs=sum(map(len, ids.values())), passes=sum(r["outcome"] == "passed" for v in ids.values() for r in v),
                load1=[min(loads), max(loads)], children=len(children), reporting=sum(c["reports"] for c in children),
                result_lines=sum(c["result_lines"] for c in children), parsed=sum(c["parsed"] for c in children),
                hold_limits=sum(c["hold_limit"] for c in children))


# ENG10-F1 L44. The stored summary is recomputed from the persisted runs.
def validate(data, count, nodes):
    s = summary(data["rounds"])
    ec.require(s == data["summary"], "stored summary disagrees with its runs")
    ec.require(len(data["rounds"]) == count and set(s["ids"]) == set(nodes), "round or ID coverage")
    ec.require(all(v["runs"] == v["passes"] == count for v in s["ids"].values()), "a run did not pass")
    ec.require(s["reporting"] > 0 and s["reporting"] == s["result_lines"] == s["parsed"] and not s["hold_limits"],
               "a RESULT line did not parse")
    for r in data["rounds"]:
        ec.require(r["modules"] == data["modules"], "module drift")
        for run in r["runs"]:
            ec.require(run["nice"] == 19 and run["children"], "niceness or child coverage " + run["id"])
            ec.require(all(c["rc"] == 0 and c["reports"] == ("counters" in c) for c in run["children"]), "child " + run["id"])
            ec.require(not held(run["id"]) or "exit_in_flight_at_close" in run["children"][0]["counters"],
                       "no close counters " + run["id"])


def expand(tree, home, nodes):
    path = home / "collect.txt"
    code = ("import sys, torch, pytest; torch.cuda.is_available = lambda: True; torch.cuda.device_count = lambda: 1; "
            "sys.exit(pytest.main(['--collect-only', '-q', '-p', 'no:cacheprovider', '--rootdir', '.', *sys.argv[1:]]))")
    env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda:{tree}/tc_signal:{tree}", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", code, *nodes], cwd=tree, env=env, capture_output=True,
                       text=True, timeout=300)
    path.write_text(p.stdout + p.stderr)
    ec.require(p.returncode == 0, "collection " + str(path))
    return [s for s in p.stdout.splitlines() if "::" in s]


def launch(tree, out, nodes, prefix=("nice", "-n", "19"), limit=590):
    home = out.parent / (out.stem + "_scratch")
    home.mkdir(parents=True)
    ids = home / "ids.json"
    ec.write(ids, list(nodes))
    argv = [*prefix, sys.executable, "-B", "-P", os.path.abspath(__file__), "session", "--tree", str(tree),
            "--out", str(out), "--ids", str(ids)]
    with (home / "log.txt").open("x") as log:
        rc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=limit).returncode
    ec.require(out.is_file(), f"no record, rc {rc}, {home / 'log.txt'}")
    return ec.read(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("session", "collect", "round"))
    p.add_argument("--tree", type=Path, default=ec.TMP / "suite_E_f1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ids", type=Path)
    a = p.parse_args()
    ec.check_cpu()
    if a.action == "session":
        home = a.out.parent / (a.out.stem + "_scratch")
        session(a.tree, a.out, ec.read(a.ids), home)
    elif a.action == "collect":
        a.out.parent.mkdir(parents=True, exist_ok=True)
        ec.write(a.out, expand(a.tree, a.out.parent, NODES))
        print(len(ec.read(a.out)), "IDs", os.path.abspath(a.out))
    else:
        d = launch(a.tree, a.out, ec.read(a.ids))
        s = summary([d])
        print({k: s[k] for k in ("runs", "passes", "load1", "children", "parsed", "hold_limits")}, os.path.abspath(a.out))
