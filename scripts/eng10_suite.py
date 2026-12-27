"""ENG10 per-test CPU and leased suite comparisons."""
if __name__ == "__main__" and __import__("sys").argv[1:2] == ["gpu"]:
    if __import__("subprocess").run(["forge-gpu-lease-check", "--require-held"]).returncode:
        raise SystemExit(3)

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
from eng10_build import check_tree
from eng10_cpu import test_env

TERRAIN = "tensor_cuda/tests/test_terrain_render.py"
SELECTOR = "tensor_cuda/tests/test_selector_accuracy.py"
PARTS = ("core1", "core2", "dlpack", "terrain_parent", "core3", "signal1", "signal2", "signal3", "signal4")
ALLOWED = {"passed", "failed", "skipped", "xfailed", "xpassed", "error", "collection_error"}


# ENG9-M1 suite placement (2026), separate copies for module-free G5 and native subprocess imports.
def suite_export(arm):
    ec.check_cpu()
    src = ec.read(ec.receipt_dir(arm) / f"EXPORT_{arm}.json")
    original = Path(src["root"])
    tar = original.with_suffix(".tar")
    ec.require(ec.sha(tar) == src["archive_sha256"], "git archive drift")
    dest = ec.archive_dir(arm, "suite")
    dest.mkdir()
    subprocess.run(["tar", "-xf", tar, "-C", dest], check=True, timeout=900)
    for rel, record in src["overlay"].items():
        ec.require(ec.sha(original / rel) == record["tip"], "overlay drift")
        shutil.copyfile(original / rel, dest / rel)
    native = {}
    for key in (arm, "S"):
        rec = ec.build_record(key)
        check_tree(dest, rec)
        so = ec.verify(key)
        path = dest / rec["package"] / rec["package"] / so.name
        ec.require(not path.exists(), "native binary in tracked tree")
        shutil.copyfile(so, path)
        ec.require(ec.sha(path) == rec["module_sha256"], "module placement failure")
        native[key] = str(path)
    ec.write(ec.receipt_dir(arm) / f"SUITE_EXPORT_{arm}.json",
             dict(src, root=str(dest), binaries=native, clean_tree=str(original), prepared=ec.now()))
    print("suite archive", dest, native)


F1 = "f1_"
F1_ART = ec.ROOT / "artifacts/eng10_f1"
F1_TESTS = ("tensor_cuda/tests/test_eng1.py", "tensor_cuda/tests/test_dlpack.py", ec.NEW_TEST,
            "tensor_cuda/tests/test_eng10f1_tools.py",
            *(f"tc_signal/tests/test_fix{n}_findings.py" for n in (5, 6, 7)))
F2 = "f2_"
F2_ART = ec.ROOT / "artifacts/eng10_f2"
F3 = "f3_"
F3_ART = ec.ROOT / "artifacts/eng10_f3"
F3_TESTS = (*F1_TESTS, "tensor_cuda/tests/test_eng10f2_tools.py", "tensor_cuda/tests/test_eng10f3_diag.py")
F4 = "f4_"
F4_ART = ec.ROOT / "artifacts/eng10_f4"
ROUNDS = {F1: dict(art=F1_ART, tests=F1_TESTS, root=ec.TMP / "suite_E_f1", tar=Path("/tmp")),
          F2: dict(art=F2_ART, tests=(*F1_TESTS, "tensor_cuda/tests/test_eng10f2_tools.py"),
                   root=Path("/mnt/ForgeRealm/tmp/eng10f2/suite_E_f2"), tar=Path("/mnt/ForgeRealm/tmp/eng10f2")),
          F3: dict(art=F3_ART, tests=F3_TESTS,
                   root=Path("/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3"), tar=Path("/mnt/ForgeRealm/tmp/eng10f3")),
          F4: dict(art=F4_ART, tests=(*F3_TESTS, "tensor_cuda/tests/test_eng10f4_rows.py"),
                   root=Path("/mnt/ForgeRealm/tmp/eng10f4/suite_E_f4"), tar=Path("/mnt/ForgeRealm/tmp/eng10f4"))}


def round_of(name):
    return next((p for p in ROUNDS if name.startswith(p)), "")


def bare(group):
    return group.removeprefix(round_of(group))


def art_for(name):
    return ROUNDS[round_of(name)]["art"] if round_of(name) else ec.ART


def f1_scripts():
    return sorted("scripts/" + p.name for p in (ec.ROOT / "scripts").glob("eng10*.py"))


# Git archive (2005), ENG9-M1 (2026) suite placement. ENG10-F1 overlays its tests and scripts on the tip.
def round_export(prefix):
    ec.check_cpu()
    place = ROUNDS[prefix]
    tip = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=ec.ROOT, text=True).strip()
    dest = place["root"]
    ec.require(ec.floor(prefix + "export", build=True, art=place["art"]), "resources")
    dest.parent.mkdir(parents=True, exist_ok=True)
    ec.require(shutil.disk_usage(dest.parent).free >= 12 * 1024**3, "export disk floor")
    dest.mkdir()
    scratch = tempfile.TemporaryDirectory(prefix="eng10_tar_", dir=place["tar"])
    tar = Path(scratch.name) / "tip.tar"
    argv = ["git", "--no-optional-locks", "archive", "--format=tar", "-o", str(tar), tip]
    subprocess.run(argv, cwd=ec.ROOT, check=True, timeout=900)
    subprocess.run(["tar", "-xf", tar, "-C", dest], check=True, timeout=900)
    archive = ec.sha(tar)
    scratch.cleanup()
    overlay = {}
    for rel in (*place["tests"], *f1_scripts()):
        old = ec.sha(dest / rel) if (dest / rel).exists() else None
        shutil.copyfile(ec.ROOT / rel, dest / rel)
        if ec.sha(dest / rel) != old:
            overlay[rel] = dict(base=old, tip=ec.sha(dest / rel))
    native = {}
    for key in ("E", "S"):
        rec, so = ec.build_record(key), ec.verify(key)
        check_tree(dest, rec)
        path = dest / rec["package"] / rec["package"] / so.name
        ec.require(not path.exists(), "native binary in tracked tree")
        shutil.copyfile(so, path)
        ec.require(ec.sha(path) == rec["module_sha256"], "module placement failure")
        native[key] = str(path)
    ec.write(place["art"] / "SUITE_EXPORT_E.json", dict(
        argv=argv, tip=tip, base=ec.BASE, arm="E", archive_sha256=archive, root=str(dest), overlay=overlay,
        binaries=native, modules={k: ec.sha(p) for k, p in native.items()}, prepared=ec.now()))
    print(prefix, "suite export", dest, "overlay", len(overlay))


def export_record(arm, group=""):
    if arm == "E" and round_of(group):
        return ec.read(art_for(group) / "SUITE_EXPORT_E.json")
    return ec.read(ec.receipt_dir(arm) / f"SUITE_EXPORT_{arm}.json")


def tree_for(arm, group=""):
    record = export_record(arm, group)
    tree = Path(record["root"])
    ec.require(not (tree / ".git").exists() and record["base"] == ec.BASE, "unexpected suite root")
    check_tree(tree, ec.build_record(arm))
    check_tree(tree, ec.build_record("S"))
    for key in (arm, "S"):
        ec.require(ec.sha(record["binaries"][key]) == ec.sha(ec.verify(key)), "suite module drift " + key)
    for rel, data in record["overlay"].items():
        ec.require(ec.sha(tree / rel) == data["tip"], "export drift " + rel)
    return tree


# ENG9-M1 (2026) junit timings. ENG10 whole-file partitions keep each test in one lease.
def partition(path):
    name = Path(path).name
    if path.startswith("tc_signal/"):
        if name < "test_fix5":
            return "signal1"
        if name < "test_fix7":
            return "signal2"
        if name == "test_fix7_findings.py":
            return "signal3"
        return "signal4"
    if path == "tensor_cuda/tests/test_eng1.py":
        return "terrain_parent"
    if path == "tensor_cuda/tests/test_dlpack.py":
        return "dlpack"
    if path.startswith("tests/") or name >= "test_eng":
        return "core3"
    return "core1" if name < "test_apa_pidv" else "core2"


def files(tree, group, gpu=False):
    if round_of(group) and bare(group) == "changed":
        tests = ROUNDS[round_of(group)]["tests"]
        return [p for p in tests if not p.startswith("tc_signal/") and "dlpack" not in p]
    group = bare(group)
    all_files = sorted(os.path.relpath(p, tree) for root in ec.ROOTS for p in (tree / root).rglob("*.py")
                       if p.name.startswith("test_") or p.name.endswith("_test.py"))
    if group == "changed":
        return [*ec.D_FILES, ec.NEW_TEST]
    if gpu:
        ec.require(group in PARTS, "unknown GPU partition")
        return [p for p in all_files if p != TERRAIN and partition(p) == group]
    ec.require(group in ("core", "signal"), "unknown CPU group")
    excluded = set(ec.read(ec.ART / "EXPECTED_CHANGES.json")["cpu_exclusions"])
    return [p for p in all_files if p != TERRAIN and p not in excluded
            and p.startswith("tc_signal/") == (group == "signal")]


# pytest hook protocol (pytest, 2004), ENG9-M1 reports (2026). ENG10 records missing calls separately.
class PerID:
    def __init__(self):
        self.ids = {}
        self.selected = []
        self.errors = {}
        self.collected = set()

    def pytest_collection_finish(self, session):
        self.selected = [i.nodeid for i in session.items]

    def pytest_collectreport(self, report):
        if report.nodeid.endswith(".py"):
            self.collected.add(report.nodeid)
        if report.failed:
            self.ids[report.nodeid + "::<collection>"] = "collection_error"
            self.errors[report.nodeid] = str(report.longrepr).splitlines()[-1].replace(str(Path.home()), "$HOME")[:500]
        elif report.skipped:
            self.ids[report.nodeid + "::<module skipped>"] = "skipped"

    def pytest_runtest_logreport(self, report):
        if hasattr(report, "wasxfail"):
            verdict = "xfailed" if report.skipped else "xpassed"
        elif report.when == "call":
            verdict = report.outcome
        elif report.failed:
            verdict = "error"
        elif report.skipped:
            verdict = "skipped"
        else:
            return
        if report.nodeid not in self.ids or verdict == "error":
            self.ids[report.nodeid] = verdict


def completed(rc, log, targets, only=None):
    missing = set(log.selected) - log.ids.keys()
    ran = {only} <= log.ids.keys() if only else {t.split("::")[0] for t in targets} <= log.collected
    return bool(rc in (0, 1) and log.selected and not missing and len(log.selected) == len(set(log.selected))
                and set(log.errors) <= {SELECTOR} and set(log.ids.values()) <= ALLOWED and ran)


def run_suite(arm, group, dest, worktree=False, gpu=False, only=None):
    if not gpu:
        ec.check_cpu()
    tree = ec.ROOT if worktree else tree_for(arm, group)
    targets = files(tree, group, gpu)
    if only:
        ec.require(only.split("::")[0] in targets, "unregistered re-run")
        targets = [only]
    ec.require(targets and TERRAIN not in targets, "empty or forbidden suite")
    home = Path(tempfile.mkdtemp(prefix=f"pytest_{arm}_{group}_", dir=ec.TMP if gpu else os.environ["TMPDIR"]))
    resources = ec.floor(f"suite {arm} {group}", art=art_for(group))
    env = test_env(tree, arm, home)
    if not worktree:
        env["PYTHONPATH"] = os.pathsep.join(map(str, (tree / "tensor_cuda", tree / "tc_signal", tree)))
        native = export_record(arm, group)["binaries"]
    else:
        native = {arm: str(ec.verify(arm))}
    os.environ.update({k: env[k] for k in ("TMPDIR", "PYTHONPATH", "GIT_OPTIONAL_LOCKS", "PYTHONDONTWRITEBYTECODE",
                                           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TC_SIGNAL_PYBIND11_INCLUDE")})
    sys.path[:0] = env["PYTHONPATH"].split(os.pathsep)
    os.chdir(tree)
    import tensor_cuda as tc
    import pytest
    ec.require(Path(tc._C.__file__).resolve() == Path(native[arm]), "wrong engine module")
    ec.require(Path(tc.__file__).resolve() == tree / "tensor_cuda/tensor_cuda/__init__.py", "wrong Python package")
    modules = {arm: ec.sha(tc._C.__file__)}
    if bare(group).startswith("signal"):
        import tc_signal as ts
        ec.require(Path(ts._C.__file__).resolve() == Path(native["S"]), "wrong signal dependency")
        modules["S"] = ec.sha(ts._C.__file__)
    args = ["-q", "-p", "no:cacheprovider", "--rootdir", str(tree), "--basetemp", str(home / "pt"),
            "--junitxml", str(home / "junit.xml"), "--continue-on-collection-errors", "--tb=short",
            "--ignore=" + str(tree / TERRAIN), *targets]
    log = PerID()
    t0 = ec.now()
    rc = int(pytest.main(args, plugins=[log]))
    missing = sorted(set(log.selected) - log.ids.keys())
    duplicate = [k for k, n in Counter(log.selected).items() if n != 1]
    empty = sorted(log.collected - {node.split("::")[0] for node in log.ids})
    valid = completed(rc, log, targets, only)
    data = dict(lane="gpu" if gpu else "cpu99", arm=arm, group=group, tree=str(tree), modules=modules,
                start=t0, end=ec.now(), pytest_rc=rc, pytest_args=args, resources=resources, scratch=str(home),
                targets=targets, collected=sorted(log.collected), zero_tests=empty, selected=len(log.selected), counts=dict(Counter(log.ids.values())),
                ids=log.ids, missing=missing, duplicate=duplicate, collection_errors=log.errors, complete=valid)
    ec.write(dest, data)
    print("ENG10 suite", arm, group, data["counts"], "missing", len(missing), "complete", valid, flush=True)
    return 0 if valid else 1


def cpu_receipt(arm, group):
    return f"{arm}_{group}_r2" if arm == "B" or group == "core" else f"{arm}_{group}"


def launch(arm, group, worktree=False, only=None, name=None):
    ec.check_cpu()
    target = ec.ART / "suite" / ((name or cpu_receipt(arm, group)) + ".json")
    ec.require(not target.exists(), f"sealed {target}")
    logdir = Path(tempfile.mkdtemp(prefix="log_" + target.stem + "_", dir=ec.TMP))
    argv = [sys.executable, "-B", "-P", os.path.abspath(__file__), "worker", arm, group, "--out", str(target)]
    if only:
        argv += ["--only", only]
    if worktree:
        argv += ["--worktree"]
    path = logdir / "suite.log"
    print("Running", arm, group, str(path), flush=True)
    with path.open("x") as log:
        p = subprocess.run(argv, cwd=ec.ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=1660)
    print(path.read_text(errors="replace")[-680:], flush=True)
    ec.require(p.returncode == 0, f"suite incomplete {path}")
    return ec.read(target)


def merged(parts):
    ids = {}
    for d in parts:
        ec.require(d["complete"] and d["ids"] and not d["missing"] and not d["duplicate"], "incomplete suite")
        ec.require(not (ids.keys() & d["ids"].keys()), "duplicate suite IDs")
        ids.update(d["ids"])
    return ids


def differences(b, e, expected):
    diff = {n: [b.get(n), e.get(n)] for n in sorted(b.keys() | e.keys()) if b.get(n) != e.get(n)}
    bad = {k: [b.get(k), e.get(k)] for k in sorted(diff.keys() | expected.keys()) if diff.get(k) != expected.get(k)}
    return dict(changes=diff, unexpected=bad, counts={a: dict(Counter(d.values())) for a, d in (("B", b), ("E", e))})


def compare_cpu():
    ec.check_cpu()
    rule = ec.read(ec.ART / "EXPECTED_CHANGES.json")
    ids = {}
    empty = {}
    for arm in ("B", "E"):
        parts = [ec.read(ec.ART / "suite" / (cpu_receipt(arm, g) + ".json")) for g in ("core", "signal")]
        for part in parts:
            ec.require(part["targets"] == files(tree_for(arm), part["group"]), "CPU file coverage")
            ec.require(part["modules"][arm] == ec.sha(ec.verify(arm)), "CPU module provenance")
        ids[arm] = merged(parts)
        empty[arm] = sorted(p for part in parts for p in part["zero_tests"])
    ec.require(empty["B"] == empty["E"], "zero-test file drift")
    results = differences(ids["B"], ids["E"], rule["changes"])
    results.update(expectation_sha256=ec.sha(ec.ART / "EXPECTED_CHANGES.json"), reruns={},
                   zero_tests=empty, receipts=[f"suite/{cpu_receipt(a, g)}.json" for a in ("B", "E") for g in ("core", "signal")])
    for node in list(results["unexpected"]):
        if node.partition("::")[0] not in rule["timing"]["files"] or node in rule["changes"]:
            continue
        group = "signal" if node.startswith("tc_signal/") else "core"
        series = results["reruns"][node] = []
        for n in range(1, rule["timing"]["max_pairs"] + 1):
            stem = "rerun_" + ec.digest(node)[:12] + "_" + str(n)
            pair = [launch(a, group, only=node, name=stem + "_" + a)["ids"][node] for a in ("B", "E")]
            series.append(dict(stem=stem, pair=pair))
            if pair[0] == pair[1]:
                results["unexpected"].pop(node)
                break
    results["verdict"] = "FAIL" if results["unexpected"] else "PASS"
    ec.write(ec.ART / "G6.json", results)
    print(results["verdict"], results["counts"], len(results["unexpected"]))


def clean_export():
    archive = ec.read(ec.ART / "suite/E_core_r2.json")
    work = ec.read(ec.ART / "suite/E_changed.json")
    ec.require(work["complete"] and archive["complete"], "incomplete worktree or export")
    wanted = [*ec.D_FILES, ec.NEW_TEST]
    subset = {n: v for n, v in archive["ids"].items() if n.split("::")[0] in wanted}
    compare = differences(work["ids"], subset, {})
    changed = ec.read(ec.ART / "EXPECTED_CHANGES.json")["changes"]
    for node in changed:
        ec.require(work["ids"].get(node) == subset.get(node) == "passed", "required pass " + node)
    ec.write(ec.ART / "G6_CLEAN_EXPORT.json", dict(
        verdict="PASS" if not compare["changes"] else "FAIL", files=wanted, worktree=work["tree"],
        export=archive["tree"], module_sha256=archive["modules"]["E"], existing_and_new=len(subset),
        no_new_absence_skip=True, worktree_counts=work["counts"], export_counts=dict(Counter(subset.values())),
        differences=compare["changes"], required={n: subset[n] for n in changed},
        evidence=["suite/E_core_r2.json", "suite/E_changed.json", "recheck/EXPORT_E.json"]))
    print(len(subset), "worktree/archive differences", len(compare["changes"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("run", "worker", "gpu", "compare", "clean", "prepare", "f1-export", "f2-export", "f3-export",
                                    "f4-export"))
    p.add_argument("arm", nargs="?", choices=("B", "E"))
    p.add_argument("group", nargs="?")
    p.add_argument("--worktree", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--only")
    a = p.parse_args()
    if a.kind == "prepare":
        suite_export(a.arm)
    elif a.kind in ("f1-export", "f2-export", "f3-export", "f4-export"):
        round_export(a.kind[:2] + "_")
    elif a.kind == "compare":
        compare_cpu()
    elif a.kind == "clean":
        clean_export()
    elif a.kind == "run":
        launch(a.arm, a.group, worktree=a.worktree)
    else:
        sys.exit(run_suite(a.arm, a.group, a.out, a.worktree, a.kind == "gpu", a.only))
