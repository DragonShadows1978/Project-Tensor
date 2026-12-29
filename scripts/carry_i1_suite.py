"""CARRY-I1 clean exports, per-ID pytest outcomes and comparisons."""
# Project-Tensor ENG9-M1 and ENG9-B F1 (2026), archive contents and per-ID outcomes.
# pytest (2004) report hooks. External source unverified — lead to check.
# CARRY-I1 uses exact additions, paired coverage and the registered L124 exception.
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_i1_build import ART, ENTRY, ROOT, ROUND, ROUND1, TMP, PRODUCT, PYBIND, archive, check, floors, new_files, now, save, sha


DISPATCH = "tensor_cuda/tests/test_carry_i1_dispatch.py"
RULE = "tensor_cuda/tests/test_carry_i1_rule.py"
MARKER = "CARRYI1_MUTANT_LINE "
MUTANTS = {"mS1": ("packed-unset-1", "native packed arguments"),
           "mS2": ("test_each_call_and_enable_precedence", "dense storage refusal must precede quantization"),
           "mB1": ("packed-row-1", "native packed arguments")}


def read(path):
    return json.loads(Path(path).read_text())


def label(arm):
    return arm + ("_f1" if ROUND and arm == "E" else "_r1")


def receipt(kind, arm, tail=""):
    return (ART if arm == "E" else ROUND1) / f"{kind}_{label(arm)}{tail}.json"


def tree(arm):
    return Path(read(receipt("TREE", arm))["path"])


def export(arm, suffix=""):
    assert arm in (("E",) if ROUND else ("B", "E"))
    build = check(arm)
    name = "suite_" + label(arm) + suffix
    dst = TMP / name
    prior = read(ROOT / "artifacts/eng9m1/suite/TREE_P.json")
    paths = ["tensor_cuda", "tests", "scripts", "tc_signal", "pyproject.toml",
             *prior["artifact_dirs"], "artifacts/carry_s0", "artifacts/apa_sp4g", "artifacts/bp_kernel_3", "orders"]
    additions = [*PRODUCT, *([ENTRY] if ROUND else []), *new_files()] if arm == "E" else []
    base = [subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()] if ROUND else []
    info = archive(dst, name, paths, additions, *base)
    if ROUND:
        info["product_change"] = {ENTRY: info["overlay"][ENTRY]}
    shutil.copyfile(build["module"], dst / build["module_rel"])
    check(arm, dst, changed=product_change(info))
    info.update(module_sha256=build["module_sha256"], arm=arm,
                module=str(dst / build["module_rel"]), source_matches_build=True)
    save(receipt("TREE", arm), info)
    print(dst, arm, info["tar_sha256"], build["module_sha256"])


def product_change(info):
    return {p: pin["after"] for p, pin in info.get("product_change", {}).items()}


def checked_tree(arm):
    info = read(receipt("TREE", arm))
    root = Path(info["path"])
    check(arm, root, changed=product_change(info))
    for p, pin in info["overlay"].items():
        if sha(root / p) != pin["after"] or sha(ROOT / p) != pin["after"]:
            raise ValueError(f"overlay mismatch {root / p}")
    return root


class Reports:
    def __init__(self):
        self.ids = {}
        self.collected = []
        self.reasons = {}

    def pytest_collection_finish(self, session):
        self.collected = [t.nodeid for t in session.items]

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            item = report.nodeid + ("::<collection error>" if report.failed else "::<module skipped>")
            self.ids[item] = "error" if report.failed else "skipped"
            self.reasons[item] = str(report.longrepr).splitlines()[-1][-300:]

    def pytest_runtest_logreport(self, report):
        if hasattr(report, "wasxfail"):
            outcome = "xfailed" if report.skipped else "xpassed"
        elif report.failed and report.when != "call":
            outcome = "error"
        elif report.when == "call" or report.skipped:
            outcome = report.outcome
        else:
            return
        self.ids[report.nodeid] = outcome

    def finish(self, rc):
        missing = set(self.collected).difference(self.ids)
        complete = (rc in (0, 1) and self.ids and not missing and len(self.collected) == len(set(self.collected)))
        return dict(pytest_exit=rc, complete=bool(complete), collected_count=len(self.collected),
                    missing=sorted(missing), counts=dict(collections.Counter(self.ids.values())),
                    outcomes=self.ids, collection_details=self.reasons)


def run_pytest(root, temp, targets, ignore, with_engine, detail=False):
    if temp.exists():
        raise FileExistsError(temp)
    temp.mkdir(parents=True)
    work = temp / "tmp"
    work.mkdir()
    os.environ["TMPDIR"] = str(work)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TC_SIGNAL_PYBIND11_INCLUDE"] = PYBIND + "/include"
    os.chdir(root)
    paths = [str(root / "tensor_cuda"), str(root / "tc_signal"), str(root)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    module = None
    if with_engine:
        import tensor_cuda as tc
        p = Path(tc._C.__file__).resolve()
        if p.parent != root / "tensor_cuda/tensor_cuda":
            raise ValueError(f"wrong package {p}")
        module = sha(p)
    import pytest
    plugin = Reports()
    args = ["-q", "-p", "no:cacheprovider", "--rootdir=" + str(root), "--basetemp=" + str(temp / "base"),
            "--continue-on-collection-errors", "--disable-warnings", "--tb=short" if detail else "--tb=line"]
    if detail:
        args += ["-s"]
    args.extend("--ignore=" + str(root / name) for name in ignore)
    args.extend(targets)
    sys.argv = [sys.argv[0]]
    rc = int(pytest.main(args, plugins=[plugin]))
    report = plugin.finish(rc)
    report.update(cwd=str(root), module_sha256=module, tmp=str(work), args=args)
    return report


def comparisons(b, e, additions, registration):
    old = set(b)
    after = set(e)
    added = after - old
    expected = set(registration["only_new_ids"]) if additions else set()
    allowed_skip = set(registration["capture_ids"])
    bad_new = {k: e[k] for k in sorted(added & expected)
               if e[k] != "passed" and not (k in allowed_skip and e[k] == "skipped")}
    changes = {k: [b[k], e[k]] for k in sorted(old & after) if b[k] != e[k]}
    result = dict(base_count=len(old), after_count=len(after), additional_ids=sorted(added),
                  unexpected_additions=sorted(added - expected), absent_new=sorted(expected - added),
                  lost=sorted(old-after), bad_new=bad_new, differences=changes)
    result["pass"] = bool(old) and not any(result[k] for k in
                                          ("unexpected_additions", "absent_new", "lost", "bad_new", "differences"))
    return result


def cpu_worker(name, mode, arm, path, targets):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("visibility must be 99")
    if mode in ("core", "signal", "clean", "retry"):
        root = checked_tree(arm)
    else:
        root = ROOT
    guard = read(ROUND1 / "L58_GUARD.json")
    ignore = [guard["terrain"], *guard["excluded"]]
    if mode == "core":
        targets = ["tensor_cuda/tests", "tests"]
    elif mode == "signal":
        targets = ["tc_signal/tests"]
    if mode == "mutant":
        os.environ["APA_P1D_SRC"] = str(Path(check("M")["source"]) / "tensor_cuda/tensor_cuda")
    if mode == "control":
        os.environ["APA_P1D_SRC"] = str(Path(check("B")["source"]) / "tensor_cuda/tensor_cuda")
    rep = run_pytest(root, TMP / "pytest" / name, targets, ignore, root != ROOT,
                     detail=mode in ("local", "clean", "mutant", "control"))
    if root != ROOT and rep["module_sha256"] != check(arm)["module_sha256"]:
        raise ValueError(f"loaded module mismatch {arm}")
    save(path, rep)


def run_cpu(name, mode, arm, targets=(), mutant=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise ValueError("invalid CPU visibility")
    fl = floors("pytest " + name)
    scratch = TMP / "runs" / name
    scratch.mkdir(parents=True)
    path = scratch / "outcomes.json"
    log = scratch / "pytest.log"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for key in ("APA_P1D_SRC", "CARRYI1_MUTANT", "TC_APA_SP_CARRY"):
        if key in env:
            raise ValueError(f"unexpected {key}")
    if mutant:
        env["CARRYI1_MUTANT"] = mutant
    cmd = ["timeout", "1550s", "nice", "-n", "19", "python3", "-B", "-P", str(Path(__file__).resolve()),
           "worker", name, mode, arm, str(path), *targets]
    start = now()
    with log.open("x") as stream:
        task = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    rep = read(path) if path.exists() else dict(complete=False, counts={}, outcomes={})
    rep.update(command=cmd, start=start, end=now(), floors=fl, worker_exit=task.returncode,
               log=str(log), log_sha256=sha(log), arm=arm, mode=mode, visibility="99")
    if mode in ("local", "clean", "mutant", "control"):
        lines = log.read_text(errors="replace").splitlines()
        rep["rows"] = [json.loads(l.split(prefix, 1)[1]) for l in lines
                       for prefix in ("CARRYI1_K2 ", "CARRYI1_K3 ") if prefix in l and l.split(prefix, 1)[1].startswith("{")]
        rep["storage_rows"] = [json.loads(l.split("CARRYI1_STORAGE ", 1)[1]) for l in lines
                               if "CARRYI1_STORAGE " in l and l.split("CARRYI1_STORAGE ", 1)[1].startswith("{")]
    output = ART / (name + ".json")
    save(output, rep)
    print(output, rep.get("pytest_exit"), rep["counts"], "complete", rep["complete"], flush=True)
    if task.returncode or not rep["complete"]:
        raise RuntimeError(f"incomplete run {name} exit {task.returncode} see {log}")
    return rep


def unit(name, mode, arm, targets):
    rep = run_cpu(name, mode, arm, targets)
    ids = read(ROUND1 / "EXPECTED_CHANGES.json")
    expected = {i for i in ids["only_new_ids"] if i.split("::")[0] in targets}
    if set(rep["outcomes"]) != expected or any(v != "passed" and not (v == "skipped" and i in ids["capture_ids"])
                                               for i, v in rep["outcomes"].items()):
        raise SystemExit(f"RED {name} see {rep['log']}")


def kill(mutant):
    case, why = MUTANTS[mutant]
    target = DISPATCH + "::" + (case if case.startswith("test_") else "test_dispatch[" + case + "]")
    if read(ART / "K2.json")["outcomes"].get(target) != "passed":
        raise ValueError(f"mutant control did not pass {target}")
    rec = run_cpu("K8_" + mutant, "mutant", "M", [target], mutant)
    log = Path(rec["log"]).read_text()
    marker = MARKER + mutant
    hit = marker in log and why in log and rec["outcomes"] == {target: "failed"} and rec["pytest_exit"] == 1
    if mutant == "mS2":
        row = rec["storage_rows"][-1]
        hit = hit and row["selector"] == "partition" and any(call[0] == "dense_epsilon" for call in row["calls"])
    return dict(id=mutant, target=target, marker=marker, marker_count=log.count(marker),
                reason=why, reason_seen=why in log, killed=hit, receipt="K8_" + mutant + ".json")


def compare_suites():
    reg = read(ROUND1 / "EXPECTED_CHANGES.json")
    suites = {a: [read(receipt("K6", a, "_" + k)) for k in ("core", "signal")] for a in "BE"}
    if not all(s["complete"] for pair in suites.values() for s in pair):
        raise ValueError("incomplete suite")
    b, e = (dict(pair[0]["outcomes"], **pair[1]["outcomes"]) for pair in suites.values())
    report = comparisons(b, e, True, reg)
    per_id = {k: [b.get(k), e.get(k)] for k in sorted({*b, *e})}
    retries = {}
    for test in report["differences"]:
        if test.split("::")[0] not in reg["L124"]["eligible_files"]:
            continue
        key = hashlib.sha256(test.encode()).hexdigest()[:12]
        retries[test] = []
        for n in range(1, 4):
            pair = [run_cpu(f"K6_{a}_{key}_{n}", "retry", a, [test])["outcomes"] for a in "BE"]
            retries[test].append(pair)
            if set(pair[0]) == {test} and pair[0] == pair[1]:
                e[test] = b[test]
                break
    final = comparisons(b, e, True, reg)
    result = dict(initial=report, retries=retries, final=final, verdict="PASS" if final["pass"] else "RED",
                  suite_counts={a: [s["counts"] for s in pair] for a, pair in suites.items()},
                  scope="Exact per-ID parity on admitted CPU suites, including baseline failures and module skips.")
    if ROUND:
        result["per_id"] = per_id
    save(ART / "K6.json", result)
    print(ART / "K6.json", result["verdict"], result["suite_counts"], len(final["differences"]))
    if not final["pass"]:
        raise SystemExit(1)


def main(args):
    action, *args = args
    if action == "worker":
        cpu_worker(*args[:4], args[4:])
    elif action == "export":
        export(*args)
    elif action == "suite":
        arm, group = args
        run_cpu(f"K6_{label(arm)}_{group}", group, arm)
    elif action == "compare":
        compare_suites()
    elif action == "K2":
        unit("K2", "local", "E", [DISPATCH])
    elif action == "K3":
        unit("K3", "local", "E", [RULE])
    elif action == "control":
        targets = [d for d in read(ART / "EXPECTED_CHANGES.json")["only_new_ids"]
                   if "::test_dispatch[" in d and any(s in d for s in ("-unset-", "-empty-", "-split-"))]
        rep = run_cpu("K2_B", "control", "B", targets)
        if len(rep["rows"]) != 12 or rep["counts"] != {"passed": 12}:
            raise SystemExit("RED B controls")
    elif action == "clean":
        unit("K6_CLEAN_EXPORT", "clean", "E", [DISPATCH, RULE])
    elif action == "mutants":
        rows = [kill(m) for m in MUTANTS]
        ok = all(r["killed"] for r in rows)
        save(ART / "K8_CPU.json", dict(rows=rows, verdict="PASS" if ok else "RED"))
        if not ok:
            raise SystemExit("RED mutant")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1:])
