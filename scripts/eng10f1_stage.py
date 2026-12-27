"""ENG10-F1 gate receipts, host-side staging evidence and write audit."""
import argparse
from collections import Counter
from copy import deepcopy
import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_cpu as cpu
import eng10_gpu_line as lines
import eng10_gpu_step as step
import eng10_gpu_verdict as verdict
import eng10_suite as suite
import eng10f1_exit_rows as rows

ROUND, ART = suite.F1, suite.F1_ART
PY = [sys.executable, "-B", "-P"]
TOOLS = "tensor_cuda/tests/test_eng10f1_tools.py"
ENG1 = ec.D_FILES[2]
SIZE_ID = ENG1 + "::test_e6_snapshot_same_size"
WRITABLE = ("scripts/eng10_gpu_step.py", "scripts/eng10_suite.py", "scripts/eng10_gpu_line.py",
            "scripts/eng10_gpu_verdict.py", "scripts/eng10f1_", "tensor_cuda/tests/test_eng1.py",
            "tc_signal/tests/test_fix5_findings.py", "tc_signal/tests/test_fix6_findings.py",
            "tc_signal/tests/test_fix7_findings.py", "tensor_cuda/tests/test_dlpack.py",
            "tensor_cuda/tests/test_eng10_verdict_import.py", "tensor_cuda/tests/test_eng10f1_", "artifacts/eng10_f1/")


def select(prefix):
    global ROUND, ART
    ROUND, ART = prefix, suite.art_for(prefix)


def home(text):
    return text.replace(str(Path.home()), "$HOME")


def tools():
    log = Path(tempfile.mkdtemp(prefix="tools_", dir=os.environ["TMPDIR"])) / "forge.log"
    commands = {
        "python3": ["python3", "--version"], "python3 no-op": ["python3", "-c", "pass"],
        "pytest": ["python3", "-m", "pytest", "--version"], "cmake": ["cmake", "--version"], "gcc": ["gcc", "--version"],
        "cmake no-op": ["cmake", "-E", "true"], "gcc no-op": ["gcc", "-xc", "-fsyntax-only", "/dev/null"],
        "nvcc": [ec.NVCC, "--version"], "nvcc no-op": [ec.NVCC, "--dryrun", "-x", "cu", "-c", "/dev/null", "-o", "/dev/null"],
        "forge-gpu-run": ["forge-gpu-run", "--status"], "bwrap": ["bwrap", "--version"],
        "bwrap no-op": ["bwrap", "--ro-bind", "/", "/", "true"], "taskset": ["taskset", "--version"]}
    out = {}
    for name, argv in commands.items():
        p = subprocess.run(argv, capture_output=True, text=True, timeout=120, env=dict(os.environ, FORGE_GPU_RUN_LOG=str(log)))
        out[name] = dict(argv=argv, rc=p.returncode, output=home(p.stdout + p.stderr).splitlines()[:4])
    ok = all(r["rc"] == 0 for r in out.values())
    ec.write(ART / "L01.json", dict(verdict="PASS" if ok else "FAIL", utc=ec.now(), tools=out))
    print("L01", ok, {k: r["rc"] for k, r in out.items() if r["rc"]})


def run_ids(tree, label, ids, git=False):
    scratch = Path(tempfile.mkdtemp(prefix=ROUND + label + "_", dir=os.environ["TMPDIR"]))
    env = cpu.test_env(tree, "E", scratch)
    if tree != ec.ROOT:
        env["PYTHONPATH"] = os.pathsep.join(map(str, (tree / "tensor_cuda", tree / "tc_signal", tree)))
    env["ENG1_CENSUS_DIR"] = str(scratch)
    argv = [*PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", str(scratch / "pt"), "--rootdir", str(tree),
            "--junitxml", str(scratch / "pytest.xml"), "--tb=short", *ids]
    data = dict(label=label, tree=str(tree), argv=argv, resources=ec.floor(label), start=ec.now(), scratch=str(scratch))
    before = cpu.status_pair() if git else None
    p = subprocess.run(argv, cwd=tree, env=env, capture_output=True, text=True, timeout=1600)
    if git:
        data["git"] = dict(before=before, after=cpu.status_pair())
    (scratch / "pytest.log").write_text(p.stdout + p.stderr)
    data.update(end=ec.now(), rc=p.returncode, rows={})
    for t in ET.parse(scratch / "pytest.xml").iter("testcase"):
        bad = [x.tag for x in t if x.tag in ("failure", "error", "skipped")]
        data["rows"][t.get("classname").replace(".", "/") + ".py::" + t.get("name")] = bad[0] if bad else "passed"
    return data, scratch


# ENG10 D_GIT_EQUALITY (2026) row on the F1 snapshot.
def git_equality():
    node = ENG1 + "::test_e6_terrain_writes_nothing"
    data, scratch = run_ids(ec.ROOT, "git_equality", [node], git=True)
    log = ec.read(scratch / "e6_record.json")
    git, same = data["git"], log["before"] == log["after"]
    ok = data["rc"] == 0 and git["before"] == git["after"] and same and bool(log["before"]["stat"])
    ec.write(ART / "D_GIT_EQUALITY.json", dict(
        verdict="PASS" if ok else "FAIL", rows=data["rows"], git_no_change=git["before"] == git["after"], snapshot_no_change=same,
        entries=len(log["before"]["stat"]), links=sum(v[0] == "link" for v in log["before"]["stat"].values()),
        git_lines={k: len(v) for k, v in git["before"].items()}, before_digest=ec.digest(log["before"]["stat"]),
        after_digest=ec.digest(log["after"]["stat"]), inner_exit=log["returncode"], argv=data["argv"], start=data["start"],
        end=data["end"], scratch=str(scratch)))
    print("git equality", ok)


def worker(name, group, only=None):
    target = ART / "suite" / (name + ".json")
    argv = [*PY, "scripts/eng10_suite.py", "worker", "E", group, "--out", str(target)] + (["--only", only] if only else [])
    log = Path(tempfile.mkdtemp(prefix=ROUND + name + "_", dir=os.environ["TMPDIR"])) / "suite.log"
    with log.open("x") as f:
        rc = subprocess.run(argv, cwd=ec.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=1660).returncode
    ec.require(target.is_file(), "no suite record " + str(log))
    print(name, rc, ec.read(target)["counts"], ec.read(target)["complete"], flush=True)
    return dict(argv=argv, rc=rc, receipt=os.path.relpath(target, ART)), ec.read(target)


def h3():
    one, a = worker("E_only_one", "f1_core", SIZE_ID)
    gone, b = worker("E_only_missing", "f1_core", ENG1 + "::test_absent")
    full, c = worker("E_signal", "f1_signal")
    ref = ec.read(ec.ART / "suite/E_signal.json")
    checks = {"one ID completes": one["rc"] == 0 and a["complete"] is True and a["ids"] == {SIZE_ID: "passed"},
              "missing ID incomplete": gone["rc"] == 1 and b["complete"] is False and not b["ids"],
              "full part unchanged": full["rc"] == 0 and c["complete"] is ref["complete"] is True and c["ids"] == ref["ids"]}
    ec.write(ART / "H3.json", dict(verdict="PASS" if all(checks.values()) else "FAIL", checks=checks, runs=[one, gone, full],
             part="signal, CPU", ids=len(ref["ids"]), counts=c["counts"], reference="artifacts/eng10/suite/E_signal.json"))
    print("H3", checks)


def h5():
    ref = ec.read(ec.ART / "suite/E_core_r2.json")["ids"]
    expected = ec.read(ART / "EXPECTED_CHANGES.json")["changes"]
    _, export = worker("E_f1_changed", "f1_changed")
    target = ART / "suite/E_f1_changed_worktree.json"
    with (Path(tempfile.mkdtemp(prefix="f1_work_", dir=ec.TMP)) / "suite.log").open("x") as f:
        rc = subprocess.run([*PY, "scripts/eng10_suite.py", "worker", "E", "f1_changed", "--worktree", "--out", str(target)],
                            cwd=ec.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=1660).returncode
    work = ec.read(target)
    base = {k: v for k, v in ref.items() if k.split("::")[0] in export["targets"]}
    diff = suite.differences(base, export["ids"], expected)
    both = suite.differences(work["ids"], export["ids"], {})
    ok = export["complete"] and work["complete"] and rc == 0 and not diff["unexpected"] and not both["changes"]
    ec.write(ART / "H5.json", dict(verdict="PASS" if ok else "FAIL", reference="artifacts/eng10/suite/E_core_r2.json",
             reference_ids=len(base), ids=len(export["ids"]), files=export["targets"], changes=diff["changes"],
             unexpected=diff["unexpected"], counts=diff["counts"], modules=export["modules"],
             expectation_sha256=ec.sha(ART / "EXPECTED_CHANGES.json"),
             exit_window_files="No CPU receipt in ENG10 (cpu_exclusions). Their CPU part is the H4 family."))
    ec.write(ART / "H5_CLEAN_EXPORT.json", dict(verdict="PASS" if ok else "FAIL", worktree=work["tree"], export=export["tree"],
             worktree_counts=work["counts"], export_counts=export["counts"], differences=both["changes"], files=export["targets"],
             new_absence_skips=[], exit_window_files="H4 runs them from the same export",
             evidence=["suite/E_f1_changed.json", "suite/E_f1_changed_worktree.json", "SUITE_EXPORT_E.json"]))
    print("H5", ok, diff["unexpected"], both["changes"])


def h1_h2():
    ids = ec.read(ART / "suite/E_f1_changed.json")["ids"]
    log = {k: v for k, v in ids.items() if k.startswith(TOOLS + "::test_step")}
    ec.write(ART / "H1.json", dict(verdict="PASS" if len(log) == 7 and set(log.values()) == {"passed"} else "FAIL", rows=log,
             receipt="suite/E_f1_changed.json", lease="stand-in forge-gpu-lease-check first on PATH, exit 0 or 1",
             engine="a tensor_cuda first on PYTHONPATH that raises on import"))
    snap = {k: v for k, v in ids.items() if "test_e6_snapshot" in k}
    git = ec.read(ART / "D_GIT_EQUALITY.json")["verdict"]
    ok = len(snap) == 6 and set(snap.values()) == {"passed"} and git == "PASS"
    ec.write(ART / "H2.json", dict(verdict="PASS" if ok else "FAIL", rows=snap, git_equality=git,
             receipts=["suite/E_f1_changed.json", "D_GIT_EQUALITY.json"]))
    print("H1", len(log), "H2", ok)


def h4(source, count):
    nodes = ec.read(ART / "H4_IDS.json")["ids"]
    data = dict(utc=ec.now(), count=count, nice=19, tree=str(ec.TMP / "suite_E_f1"),
                rounds=[ec.read(source / f"round_{n:02d}.json") for n in range(1, count + 1)])
    data.update(modules=data["rounds"][0]["modules"], summary=rows.summary(data["rounds"]))
    rows.validate(data, count, nodes)
    data["verdict"] = "PASS"
    path = ART / "H4.json"
    with path.open("x") as f:
        json.dump(data, f, separators=(",", ":"))
    s = data["summary"]
    print("H4 PASS", len(s["ids"]), {k: s[k] for k in ("runs", "passes", "load1", "children", "parsed", "hold_limits")})


# ENG9-B host preparation (2026). ENG10-F1 collects each part at its real targets.
COLLECT = """
import json, sys, pytest, torch
torch.cuda.is_available = lambda: True
class Log:
    def pytest_collection_finish(self, session):
        print("COLLECTED " + json.dumps([i.nodeid for i in session.items]))
sys.exit(pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "--rootdir", ".", *sys.argv[1:]], plugins=[Log()]))
"""


def host_proof():
    expected = ec.read(ART / "EXPECTED_CHANGES.json")
    out, cache = {}, {}
    for name, spec in lines.round_specs(ROUND).items():
        arm, group = spec["arm"], spec["group"]
        tree = suite.tree_for(arm, group)
        targets = suite.files(tree, group, True)
        if (arm, group) not in cache:
            resources = ec.floor(name, art=ART)
            env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda:{tree}/tc_signal:{tree}", PYTHONDONTWRITEBYTECODE="1",
                       OPENBLAS_NUM_THREADS="1", TC_SIGNAL_PYBIND11_INCLUDE=ec.PYBIND + "/include")
            p = subprocess.run([*PY, "-c", COLLECT, *targets], cwd=tree, env=env, capture_output=True, text=True, timeout=300)
            found, = [s for s in p.stdout.splitlines() if s.startswith("COLLECTED ")]
            ref = ec.read(ec.ART / "gpu" / f"g7_{arm}_{suite.bare(group)}" / "RESULT.json")
            want = set(ref["runs"][0]["payload"]["ids"])
            if arm == "E" and suite.bare(group) == "terrain_parent":
                want |= set(expected["terrain_parent"])
            ids = json.loads(found[len("COLLECTED "):])
            ec.require(p.returncode == 0 and set(ids) == want and len(ids) == len(want), "collection drift " + name)
            cache[arm, group] = dict(targets=targets, ids=len(ids), ids_sha256=ec.digest(sorted(ids)), resources=resources,
                                     equals="ENG10 G7 ID set plus the registered additions")
        out[name] = dict(arm=arm, group=group, tree=str(tree), **cache[arm, group],
                         schedule=step.schedule(spec), first_need="held GPU lease before suite imports")
        print(name, cache[arm, group]["ids"], flush=True)
    ec.write(ART / "HOST_PROOF.json", dict(verdict="PASS", plan_sha256=ec.sha(lines.plan_path(ROUND)), lines=out,
             limit="Collection only, CUDA_VISIBLE_DEVICES=99. torch.cuda.is_available is patched in the collecting process."))


def names():
    plan = lines.definition(ROUND + "E_signal2_r1")[0]
    export = Path(ec.read(ART / "SUITE_EXPORT_E.json")["root"])
    found = ["ENG10-" + ROUND[:-1].upper() + " L191", "E " + str(export)]
    ec.require(plan["files"] == lines.round_hashes(ROUND), "exported paths")
    for rel, digest in plan["files"].items():
        ec.require(ec.sha(export / rel) == digest, "exported file " + rel)
        found.append("PASS " + digest + " " + str(export / rel))
    for tool in ("timeout", "nice", "python3", "forge-gpu-run", "forge-gpu-lease-check"):
        ec.require(shutil.which(tool), "missing " + tool)
        found.append("PASS executable " + home(shutil.which(tool)))
    for name, line in plan["lines"].items():
        ec.require(shlex.split(line["command"]) == line["argv"], "argv " + name)
        for arg in [*line["argv"], *shlex.split(line["launch"]), *shlex.split(plan["verdict"])]:
            ec.require("/" not in arg or arg in plan["files"], "name " + arg)
        found.append("PASS " + name + " command, launch and verdict paths")
    with (ART / "NAME_CHECK.txt").open("x") as f:
        f.write("\n".join(found) + "\n")
    print(found[-1])


# ENG9-B bubblewrap boundary (2026), as ENG10 LEASE_SIDE.
def lease_side():
    ec.require(not os.getenv("FORGE_GPU_LEASE"), "unexpected lease")
    base = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--chdir", str(ec.ROOT), "--"]
    probe = base + [*PY, "-c", "import glob, os; assert not glob.glob('/dev/nvidia*') and os.environ['CUDA_VISIBLE_DEVICES']=='99'"]
    smoke = subprocess.run(probe, capture_output=True, text=True, timeout=30)
    out = {}
    if smoke.returncode == 0:
        for name, spec in ec.read(lines.plan_path(ROUND))["lines"].items():
            p = subprocess.run(base + spec["inner"], cwd=ec.ROOT, capture_output=True, text=True, timeout=60)
            ok = p.returncode == 3 and "forge-gpu-lease-check" in p.stderr and not lines.result_path(name).exists()
            out[name] = dict(argv=spec["inner"], rc=p.returncode, stderr=home(p.stderr.strip()), refused_before_import=ok)
    ok = len(out) == 8 and all(r["refused_before_import"] for r in out.values())
    ec.write(ART / "LEASE_SIDE.json", dict(
        plan_sha256=ec.sha(lines.plan_path(ROUND)), probe=probe, device_nodes_absent=smoke.returncode == 0,
        first_unmet=smoke.stderr.strip() or "held forge-gpu-run lease", rows=out,
        verdict="PASS" if ok else ("FAIL" if out else "UNAVAILABLE"), method="Sealed inner argv, real lease checker."))
    print("lease side", ok, len(out))


def hand(name, spec, modules, seal, ids):
    tree = suite.tree_for(spec["arm"], spec["group"])
    targets = suite.files(tree, spec["group"], True)
    used = {a: modules[a] for a in spec["builds"]}
    want = [spec["arm"], "S"] if "signal" in spec["group"] else [spec["arm"]]
    payload = dict(arm=spec["arm"], group=spec["group"], lane="gpu", tree=str(tree), targets=targets, collected=targets,
                   modules={k: modules[k] for k in want}, complete=True, pytest_rc=int("failed" in ids.values()), missing=[],
                   duplicate=[], collection_errors={}, zero_tests=[], selected=len(ids), ids=dict(ids), counts=dict(Counter(ids.values())))
    return dict(line=name, gate="G7", modules=used, plan_sha256=seal, complete=True, lease_checked=True, peak_host_bytes=1,
                preflight=dict(line=name, modules=used, export_checked=True, plan_sha256=seal),
                runs=[dict(label=spec["group"], arm=spec["arm"], rc=0, markers=[], payload=payload)])


# The step and the verdict run on a scratch copy of the round's receipts, the suite worker replaced.
def end_to_end(plan, payloads, expect, more=None):
    scratch = Path(tempfile.mkdtemp(prefix=ROUND + "fixture_", dir=os.environ["TMPDIR"])).resolve()
    for n in ("EXPECTED_CHANGES.json", "SUITE_EXPORT_E.json"):
        shutil.copyfile(ART / n, scratch / n)
    real = ec.TMP, step.worker
    ec.TMP, suite.ROUNDS[ROUND]["art"] = scratch, scratch
    try:
        step.worker = lambda spec, where, index, label, arm, limit: dict(
            label=label, arm=arm, rc=0, markers=[], payload=payloads[spec["launch"].split()[-1]])
        for name in plan["lines"]:
            ticket = lines.preflight(name)
            bad = scratch / "bad" / name / "preflight.json"
            ec.write(bad, dict(ticket, modules={}))
            ec.write(scratch / name / "preflight.json", ticket)
            os.environ["ENG10_PREFLIGHT"] = str(bad)
            try:
                got = step.main(name)
            except SystemExit as exc:
                got = str(exc)
            want = ("eng10_gpu_step: no valid ENG10_PREFLIGHT ticket (pre-lease evidence mismatch), launch this line with: "
                    "python3 -B -P scripts/eng10_gpu_line.py run " + name)
            expect(name, "step refuses changed ticket evidence", want, got)
            os.environ["ENG10_PREFLIGHT"] = str(scratch / name / "preflight.json")
            expect(name, "step accepts its launcher ticket", 0, step.main(name))
        expect("verdict", "main on eight passing receipts", 0, verdict.round_main(ROUND))
        lines.result_path(ROUND + "E_dlpack_r2").rename(scratch / "aside.json")
        expect("verdict", "main with one receipt missing", 1, verdict.round_main(ROUND))
        if more:
            more(scratch, expect)
    finally:
        ec.TMP, step.worker = real
        suite.ROUNDS[ROUND]["art"] = ART
        os.environ.pop("ENG10_PREFLIGHT")


# ENG9-B L191 (2026) handmade receipts.
def fixture_cases(more=None):
    plan, seal = ec.read(lines.plan_path(ROUND)), ec.sha(lines.plan_path(ROUND))
    expected, reference = ec.read(ART / "EXPECTED_CHANGES.json"), verdict.f1_reference()
    b = ec.read(ec.ART / "gpu/g7_B_terrain_parent/RESULT.json")["runs"][0]["payload"]["ids"]
    e = {**b, **{k: v[1] for k, v in expected["terrain_parent"].items()}}
    cases, payloads = [], {}

    def expect(line, fixture, want, got, why=None):
        cases.append(dict(line=line, fixture=fixture, expected=want, actual=got, why=why))
    for name, spec in plan["lines"].items():
        part = suite.bare(spec["group"])
        ids = (b if spec["arm"] == "B" else e) if part == "terrain_parent" else dict.fromkeys(reference[part], "passed")
        data = hand(name, spec, plan["modules"], seal, ids)
        payloads[name] = data["runs"][0]["payload"]
        wrong, short, other = deepcopy(data), deepcopy(data), deepcopy(data)
        wrong["modules"][spec["arm"]] = "0" * 64
        short["runs"][0]["payload"]["complete"] = False
        other["plan_sha256"] = "0" * 64
        for label, record, want in (("valid", data, "COMPLETE"), ("missing receipt", None, "INVALID"),
                                    ("wrong module sha256", wrong, "INVALID"), ("incomplete suite", short, "INVALID"),
                                    ("another plan", other, "INVALID")):
            got = verdict.evaluate(name, spec, record, plan["modules"], seal)
            expect(name, label, want, got["verdict"], got.get("why"))

    def bar(label, want, change=None, drop=None):
        p = deepcopy(payloads)
        if change:
            line, node, value = change
            if value is None:
                p[line]["ids"].pop(node)
            else:
                p[line]["ids"][node] = value
        if drop:
            p.pop(drop)
        expect("bar", label, want, verdict.round_verdict(ROUND, p, expected, reference)["verdict"])
    bar("all pass", "PASS")
    for part in ("signal2", "signal3", "dlpack"):
        node = next(iter(reference[part]))
        bar(part + " changed-file ID fails in run 2 only", "FAIL", (f"{ROUND}E_{part}_r2", node, "failed"))
        bar(part + " ID absent in run 1", "FAIL", (f"{ROUND}E_{part}_r1", node, None))
    bar("known ENG10 failure still fails", "FAIL", (ROUND + "E_signal3_r1", next(iter(expected["previously_failing_on_E"])), "failed"))
    bar("terrain_parent E regression", "FAIL", (ROUND + "g7_E_terrain_parent", SIZE_ID, "failed"))
    bar("missing line", "INVALID", drop=ROUND + "E_dlpack_r2")
    run = dict(id="x", start_load1=1.0, end_load1=2.0, nice=19, outcome="passed",
               children=[dict(rc=0, reports=True, result_lines=1, parsed=1, hold_limit=False, counters={})])
    end_to_end(plan, payloads, expect, more)
    good = dict(rounds=[dict(runs=[run], modules={})] * 2, modules={})
    good["summary"] = rows.summary(good["rounds"])

    def h4_case(label, want, edit):
        data = deepcopy(good)
        edit(data)
        try:
            rows.validate(data, 2, ["x"])
            expect("H4", label, want, "PASS")
        except ValueError as exc:
            expect("H4", label, want, "REFUSED", str(exc))
    h4_case("valid", "PASS", lambda d: None)
    h4_case("stored passes disagree with runs", "REFUSED", lambda d: d["summary"]["ids"]["x"].update(passes=1))
    h4_case("stored load range disagrees with runs", "REFUSED", lambda d: d["summary"].update(load1=[0.0, 2.0]))

    def failing(d):
        d["rounds"][1]["runs"][0]["outcome"] = "failed"
        d["summary"] = rows.summary(d["rounds"])
    h4_case("one failed run", "REFUSED", failing)

    def unparsed(d):
        d["rounds"][1]["runs"][0]["children"][0]["parsed"] = 0
        d["summary"] = rows.summary(d["rounds"])
    h4_case("one unparsed RESULT line", "REFUSED", unparsed)
    return cases, seal


def fixtures():
    cases, seal = fixture_cases()
    ok = all(c["expected"] == c["actual"] for c in cases)
    ec.write(ART / "VERDICT_FIXTURES.json", dict(verdict="PASS" if ok else "FAIL", plan_sha256=seal, cases=cases,
             scope="Handmade in memory, no GPU result"))
    print("fixtures", ok, len(cases), [c for c in cases if c["expected"] != c["actual"]])


def h6():
    out = {n: ec.read(ART / "gpu_dry" / (n + ".json")) for n in lines.round_specs(ROUND)}
    checks = {n: ec.read(ART / n)["verdict"] for n in ("HOST_PROOF.json", "LEASE_SIDE.json", "VERDICT_FIXTURES.json")}
    seal = ec.sha(lines.plan_path(ROUND))
    ok = (len(out) == 8 and all(d["exit"] == 78 and d["verdict"] == "PASS" and d["preflight"]["plan_sha256"] == seal
                                for d in out.values()) and set(checks.values()) == {"PASS"})
    ec.write(ART / "H6.json", dict(verdict="PASS" if ok else "FAIL", plan_sha256=seal, evidence=checks,
             exits={n: [d["exit"], d["dry_run"].get("budget")] for n, d in out.items()}, name_check="NAME_CHECK.txt"))
    print("H6", ok, seal)


def h7():
    argv = ["git", "--no-optional-locks", "status", "--porcelain", "--ignored", "-uall"]
    found = subprocess.check_output(argv, cwd=ec.ROOT, text=True, timeout=120).splitlines()
    start = datetime.datetime.fromisoformat(ec.read(ART / "H0.json")["utc"]).timestamp()
    before = {s: (ec.ROOT / s[3:]).stat().st_mtime for s in found if not s[3:].startswith(WRITABLE)}
    before = {s: t for s, t in before.items() if t < start}
    found = [s for s in found if s not in before]
    outside = [s for s in found if not s[3:].startswith(WRITABLE)]
    size = sum(p.stat().st_size for p in ART.rglob("*") if p.is_file())
    product = subprocess.check_output(["git", "--no-optional-locks", "diff", "--name-only", "HEAD", "--", "tensor_cuda/src",
                                       "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tc_signal/src", "tc_signal/include",
                                       "tc_signal/tc_signal", "artifacts/eng10", "docs", "orders"], cwd=ec.ROOT, text=True)
    needle = [str(Path.home()), Path.home().name]
    texts = [p for p in ART.rglob("*") if p.is_file()] + [ec.ROOT / s[3:] for s in found if not s[3:].startswith("artifacts/")]
    private = [str(p) for p in texts if any(n in p.read_text(errors="replace") for n in needle)]
    ok = not outside and size < 20 * 2**20 and not product and not private
    ec.write(ART / "H7.json", dict(verdict="PASS" if ok else "FAIL", argv=argv, written=found, outside=outside,
             older_than_H0=before,
             receipt_bytes=size, product_diff=product.splitlines(), private_paths=private))
    print("H7", ok, len(found), outside, private, size)


if __name__ == "__main__":
    ec.check_cpu()
    gates = dict(tools=tools, git=git_equality, h3=h3, h5=h5, h12=h1_h2, host=host_proof, names=names, lease=lease_side,
                 fixtures=fixtures, h6=h6, h7=h7)
    p = argparse.ArgumentParser()
    p.add_argument("gate", choices=[*gates, "h4"])
    p.add_argument("--source", type=Path)
    p.add_argument("--count", type=int, default=20)
    a = p.parse_args()
    if a.gate == "h4":
        h4(a.source, a.count)
    else:
        gates[a.gate]()
