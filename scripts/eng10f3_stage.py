"""ENG10-F3 gate receipts, staging evidence and write audit."""
from copy import deepcopy
import datetime
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_suite as suite
import eng10f1_stage as base
import eng10f2_stage as f2

ART, F2_ART = suite.F3_ART, suite.F2_ART
DIAG, TOOLS = "tensor_cuda/tests/test_eng10f3_diag.py", f2.TOOLS
FIX5, DLPACK = "tc_signal/tests/test_fix5_findings.py", "tensor_cuda/tests/test_dlpack.py"
MUTANTS = [m + "_" + k for m in ("mH1", "mH2", "mH3", "mH4", "mH5") for k in ("fix5", "dlpack")]
WRITABLE = (FIX5, DLPACK, TOOLS, "scripts/eng10_gpu_verdict.py", "scripts/eng10_gpu_line.py", "scripts/eng10_suite.py",
            "scripts/eng10_common.py", "scripts/eng10f2_stage.py", "scripts/eng10f3_", ec.NEW_TEST, "tensor_cuda/tests/test_eng10f3_",
            "artifacts/eng10_f3/")


def rows_module():
    spec = importlib.util.spec_from_file_location("eng10f3_diag", ec.ROOT / DIAG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diag = rows_module()
NEW = {"K1": {f"{DIAG}::test_diag_check[{n}-{r}]": r for n in diag.FILES for r in diag.ROWS},
       "K2": {f"{DIAG}::test_line_count_is_fixed_under_the_bound[{n}]": n for n in diag.FILES}}
F3_ROWS = [f"{TOOLS}::test_round_verdict_records_a_malformed_receipt[f3-{k}]" for k in ("truncated", "empty", "list", "bytes")]
F3_ROWS.append(TOOLS + "::test_round_verdict_compares_with_an_existing_verdict[f3]")


def disk():
    free = {p: shutil.disk_usage(p).free for p in ("/", "/mnt/ForgeRealm/tmp")}
    ec.require(free["/"] >= 40 * 1024**3 and free["/mnt/ForgeRealm/tmp"] >= 10 * 1024**3, "disk stop line " + str(free))


def register():
    old = ec.read(F2_ART / "EXPECTED_CHANGES.json")
    added = [*NEW["K1"], *NEW["K2"], *F3_ROWS]
    ec.write(ART / "EXPECTED_CHANGES.json", dict(
        utc=ec.now(), registered_before="any run of an edited test or script",
        reference="artifacts/eng10_f2/suite/E_f2_changed.json and f2_dlpack_cpu.json per test ID (K4), ENG10 G7 E per test ID "
                  "(GPU repeats), B against E (terrain_parent pair)",
        changes={k: [None, "passed"] for k in added}, terrain_parent=old["terrain_parent"], changed_files=old["changed_files"],
        previously_failing_on_E=old["previously_failing_on_E"],
        changed_file_rule="No test ID is added, renamed or removed in changed_files. Every ID of a changed file passes in "
                          "both GPU repeats.",
        fix5_cpu="test_fix5_findings.py skips as a module without a CUDA device. It has no F2 K5 receipt, so the F2 export runs too.",
        moved_parameters=[], default="All other IDs keep their reference outcome."))
    print("registered", len(added), ec.sha(ART / "EXPECTED_CHANGES.json"))


def suite_run(name, *extra):
    target = ART / "suite" / (name + ".json")
    argv = [*base.PY, "scripts/eng10_suite.py", "worker", "E", "f3_changed", *extra, "--out", str(target)]
    log = Path(tempfile.mkdtemp(prefix=name + "_", dir=os.environ["TMPDIR"])) / "suite.log"
    with log.open("x") as f:
        rc = subprocess.run(argv, cwd=ec.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=1660).returncode
    ec.require(target.is_file(), "no suite record " + str(log))
    data = ec.read(target)
    print(name, rc, data["counts"], data["complete"], flush=True)


def file_run(name, tree, target):
    data, _ = base.run_ids(tree, name, [target])
    ec.write(ART / "suite" / (name + ".json"), data)
    print(name, data["rc"], len(data["rows"]), flush=True)


def k4():
    expected = ec.read(ART / "EXPECTED_CHANGES.json")["changes"]
    ref = ec.read(F2_ART / "suite/E_f2_changed.json")
    export, work = (ec.read(ART / "suite" / (n + ".json")) for n in ("E_f3_changed", "E_f3_changed_worktree"))
    diff = suite.differences(ref["ids"], export["ids"], expected)
    both = suite.differences(work["ids"], export["ids"], {})

    def ids(name):
        return ec.read(ART / "suite" / (name + ".json"))["rows"]
    dlpack = dict(reference=ec.read(F2_ART / "suite/f2_dlpack_cpu.json")["rows"], export=ids("dlpack_export"), worktree=ids("dlpack_worktree"))
    fix5 = dict(reference=ids("fix5_f2_export"), export=ids("fix5_export"), worktree=ids("fix5_worktree"))
    pairs = {f"{label} {arm}": suite.differences(d["reference"], d[arm], {}) for label, d in (("dlpack", dlpack), ("fix5", fix5))
             for arm in ("export", "worktree")}
    skips = sorted(k for k, v in export["ids"].items() if v == "skipped" and ref["ids"].get(k) != "skipped")
    ok = (export["complete"] and work["complete"] and not diff["unexpected"] and not both["changes"] and not skips
          and len(dlpack["export"]) == 257 and fix5["export"] and not any(p["changes"] for p in pairs.values()))
    ec.write(ART / "K4.json", dict(
        verdict="PASS" if ok else "FAIL", reference="artifacts/eng10_f2/suite/E_f2_changed.json", files=[*export["targets"], DLPACK, FIX5],
        reference_ids=len(ref["ids"]), ids=len(export["ids"]), counts=diff["counts"], changes=diff["changes"],
        unexpected=diff["unexpected"], new_skips=skips, modules=export["modules"], expectation_sha256=ec.sha(ART / "EXPECTED_CHANGES.json"),
        dlpack_and_fix5={k: dict(counts=v["counts"], changes=v["changes"]) for k, v in pairs.items()}, fix5_rows=fix5["export"]))
    ec.write(ART / "K4_CLEAN_EXPORT.json", dict(
        verdict="PASS" if ok else "FAIL", worktree=work["tree"], export=export["tree"], worktree_counts=work["counts"],
        export_counts=export["counts"], differences=both["changes"],
        dlpack_differences=suite.differences(dlpack["worktree"], dlpack["export"], {})["changes"],
        fix5_differences=suite.differences(fix5["worktree"], fix5["export"], {})["changes"],
        files=[*export["targets"], DLPACK, FIX5], new_absence_skips=skips,
        evidence=sorted("suite/" + p.name for p in (ART / "suite").glob("*.json")) + ["SUITE_EXPORT_E.json"]))
    print("K4", ok, diff["unexpected"], both["changes"], {k: v["changes"] for k, v in pairs.items()})


def observed():
    receipt = ec.read(ART / "suite/E_f3_changed.json")
    out = {}
    for case in ET.parse(Path(receipt["scratch"]) / "junit.xml").iter("testcase"):
        seen = [p.get("value") for p in case.iter("property") if p.get("name") == "observed"]
        node = case.get("classname").replace(".", "/") + ".py::" + case.get("name")
        out[node] = dict(outcome=receipt["ids"][node], observed=json.loads(seen[-1]) if seen else None)
    return out


# R-H1 in hundredths of a second, apart from the checks under test.
def allowed(printed, callback_s):
    due, count = 500, 0
    for index, value in enumerate(round(100 * s) for s in printed):
        count += due < 100 * callback_s
        if not due - (15 if index else 5) <= value < due + 50:
            return False
        due = 2 * value
    return count == len(printed) and due >= 100 * callback_s


def k1_ok(node, seen):
    printed, callback_s, want = diag.ROWS[NEW["K1"][node]]
    want_line = want == "passed" and seen["message"] is None or want == "failed" and (
        "diagnostic line" in seen["message"] or callback_s < 5 and "still running after" in seen["message"])
    return (seen["printed"] == printed and seen["callback_s"] == callback_s and seen["outcome"] == want
            and (want == "passed") == allowed(printed, callback_s) and bool(want_line))


def k2_ok(seen):
    good = []
    for r in seen:
        low, high, count, fixed = 500, 500, 0, True
        while low < 100 * r["callback_s"]:
            fixed &= high + 50 <= 100 * r["callback_s"]
            low, high, count = 2 * low, 2 * (high + 50), count + 1
        good.append(fixed and r["fixed"] and r["moved"] is None and count == r["lines"] == r["lines_argument"])
    return bool(good) and all(good)


def summary(gate, rows):
    ok = {k: v["outcome"] == "passed" and (k1_ok(k, v["observed"]) if gate == "K1" else k2_ok(v["observed"])) for k, v in rows.items()}
    return {k: "PASS" if v else "FAIL" for k, v in ok.items()}


def validate(gate, data):
    ec.require(data["rows"].keys() == NEW[gate].keys(), "missing or surplus row")
    ec.require(data["row_verdicts"] == summary(gate, data["rows"]), "stored summary disagrees with its rows")
    want = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    ec.require(data["verdict"] == want, "stored verdict disagrees with its rows")


def gate_rows(gate):
    rows = observed()
    keep = {k: rows[k] for k in NEW[gate]}
    data = dict(utc=ec.now(), receipt="suite/E_f3_changed.json", rows=keep, row_verdicts=summary(gate, keep))
    data["verdict"] = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    validate(gate, data)
    return data


def k12():
    for gate in NEW:
        data = gate_rows(gate)
        ec.write(ART / (gate + ".json"), data)
        print(gate, data["verdict"], len(data["rows"]))


# ENG9-B L191 (2026) handmade receipts. ENG10-F2 replays an earlier plan with its recorded preflights.
def fixtures():
    out, seals = {}, {}
    real = lines.preflight
    for prefix in (suite.F2, suite.F3):
        base.select(prefix)
        if prefix == suite.F2:
            lines.preflight = lambda name: ec.read(F2_ART / "gpu_dry" / (name + ".json"))["preflight"]
        try:
            out[prefix], seals[prefix] = base.fixture_cases(f2.verdict_rows(prefix))
        finally:
            lines.preflight = real
    record = {(c["line"], c["fixture"]): c["actual"] for c in ec.read(F2_ART / "VERDICT_FIXTURES.json")["cases"] if c["line"] not in f2.NEW}
    replay = {(c["line"], c["fixture"]): c["actual"] for c in out[suite.F2]}
    renamed = {(c["line"].replace("f3_", "f2_"), c["fixture"]):
               c["actual"].replace(" run f3_", " run f2_") if isinstance(c["actual"], str) else c["actual"] for c in out[suite.F3]}
    same = {p: [list(k) for k in record.keys() | rows.keys() if rows.get(k) != record.get(k)]
            for p, rows in (("f2", replay), ("f3", renamed))}
    tampered = []
    for gate in NEW:
        good, node = gate_rows(gate), next(iter(NEW[gate]))
        for label in ("stored row verdict", "stored gate verdict", "row observation"):
            data = deepcopy(good)
            if label == "stored row verdict":
                data["row_verdicts"][node] = "FAIL"
            elif label == "stored gate verdict":
                data["verdict"] = "FAIL"
            elif gate == "K1":
                data["rows"][node]["observed"]["outcome"] = "failed"
            else:
                data["rows"][node]["observed"][-1]["lines"] = 1
            try:
                validate(gate, data)
                got = "PASS"
            except ValueError as exc:
                got = "REFUSED " + str(exc)
            tampered.append(dict(line=gate, fixture=label + " disagrees", expected="REFUSED", actual=got.split()[0], why=got))
    cases = [*out[suite.F3], *tampered]
    wrong = [c for c in [*cases, *out[suite.F2]] if c["expected"] != c["actual"]]
    ok = not wrong and not any(same.values()) and bool(record)
    ec.write(ART / "VERDICT_FIXTURES.json", dict(
        verdict="PASS" if ok else "FAIL", plan_sha256=seals[suite.F3], cases=cases, f2_replay=out[suite.F2],
        f2_plan_sha256=seals[suite.F2], f2_recorded_cases=len(record), f2_recorded_differences=same,
        f2_preflight="Recorded gpu_dry preflights. The superseded F2 plan refuses a live preflight because the scripts changed.",
        scope="Handmade in memory, no GPU result"))
    print("fixtures", ok, len(cases), len(out[suite.F2]), same, wrong)


def k5():
    out = {n: ec.read(ART / "gpu_dry" / (n + ".json")) for n in lines.f3_specs()}
    checks = {n: ec.read(ART / n)["verdict"] for n in ("HOST_PROOF.json", "LEASE_SIDE.json", "VERDICT_FIXTURES.json")}
    seal = ec.sha(lines.F3_PLAN)
    budgets = {n: [d["dry_run"].get(k) for k in ("min", "max", "margin", "budget")] for n, d in out.items()}
    ok = (len(out) == 8 and all(d["exit"] == 78 and d["verdict"] == "PASS" and d["preflight"]["plan_sha256"] == seal for d in out.values())
          and set(checks.values()) == {"PASS"} and all(b[:3] == [540, 600, 60] and b[3] >= 540 for b in budgets.values())
          and (ART / "NAME_CHECK.txt").is_file())
    ec.write(ART / "K5.json", dict(verdict="PASS" if ok else "FAIL", plan_sha256=seal, evidence=checks, exits={n: d["exit"] for n, d in out.items()},
             min_max_margin_budget=budgets, inner_timeout_s={n: s["timeout"] for n, s in lines.f3_specs().items()}, name_check="NAME_CHECK.txt"))
    print("K5", ok, seal, budgets)


def k6():
    argv = ["git", "--no-optional-locks", "status", "--porcelain", "--ignored", "-uall"]
    found = subprocess.check_output(argv, cwd=ec.ROOT, text=True, timeout=120).splitlines()
    start = datetime.datetime.fromisoformat(ec.read(ART / "K0.json")["utc"]).timestamp()
    older = {s for s in found if not s[3:].startswith(WRITABLE) and (ec.ROOT / s[3:]).stat().st_mtime < start}
    found = [s for s in found if s not in older]
    outside = [s for s in found if not s[3:].startswith(WRITABLE)]
    size = sum(p.stat().st_size for p in ART.rglob("*") if p.is_file())
    product = subprocess.check_output(["git", "--no-optional-locks", "diff", "--name-only", "HEAD", "--", "tensor_cuda/src",
                                       "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tc_signal/src", "tc_signal/include",
                                       "tc_signal/tc_signal", "artifacts/eng10", "artifacts/eng10_f1", "artifacts/eng10_f2", "docs",
                                       "orders"], cwd=ec.ROOT, text=True)
    texts = [p for p in ART.rglob("*") if p.is_file()] + [ec.ROOT / s[3:] for s in found if not s[3:].startswith("artifacts/")]
    private = [str(p) for p in texts if any(n in p.read_text(errors="replace") for n in (str(Path.home()), Path.home().name))]
    mutants = ec.read(ART / "MUTANTS.json")["mutants"]
    killed = [m for m in MUTANTS if mutants[m]["verdict"] == "KILLED"]
    ok = not outside and size < 20 * 2**20 and not product and not private and killed == MUTANTS
    ec.write(ART / "K6.json", dict(verdict="PASS" if ok else "FAIL", argv=argv, written=found, outside=outside, older_than_K0=sorted(older),
             receipt_bytes=size, product_diff=product.splitlines(), private_paths=private, mutants_killed=killed))
    print("K6", ok, len(found), outside, private, size)


if __name__ == "__main__":
    ec.check_cpu()
    disk()
    base.select(suite.F3)
    gates = dict(tools=base.tools, register=register, export=lambda: suite_run("E_f3_changed"),
                 worktree=lambda: suite_run("E_f3_changed_worktree", "--worktree"),
                 dlpack=lambda: file_run("dlpack_export", suite.tree_for("E", suite.F3), DLPACK),
                 dlpack_worktree=lambda: file_run("dlpack_worktree", ec.ROOT, DLPACK),
                 fix5=lambda: [file_run("fix5_" + n, t, FIX5) for n, t in (("f2_export", suite.tree_for("E", suite.F2)),
                                                                           ("export", suite.tree_for("E", suite.F3)), ("worktree", ec.ROOT))],
                 host=base.host_proof, names=base.names, lease=base.lease_side, fixtures=fixtures, k4=k4, k12=k12, k5=k5, k6=k6)
    for gate in sys.argv[1:]:
        gates[gate]()
