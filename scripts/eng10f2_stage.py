"""ENG10-F2 gate receipts, staging evidence and write audit."""
from copy import deepcopy
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_gpu_verdict as verdict
import eng10_suite as suite
import eng10f1_stage as base

ART, F1_ART = suite.F2_ART, suite.F1_ART
ENG1, TOOLS = base.ENG1, "tensor_cuda/tests/test_eng10f2_tools.py"
DLPACK = "tensor_cuda/tests/test_dlpack.py"
LAUNCH = "python3 -B -P scripts/eng10_gpu_line.py run f2_E_signal3_r1"
FOUND = dict(launch="launch.json", lease_started="lease_started.json", result="RESULT.json", worker_result="data_0.json",
             line_result="a result for this line")
NEW = {
    "K1": [f"{TOOLS}::test_step_refuses_a_used_ticket[{k}]" for k in FOUND]
    + [TOOLS + "::test_step_accepts_a_fresh_ticket", TOOLS + "::test_step_refuses_a_failed_preflight_in_one_line"],
    "K2": [TOOLS + "::test_stuck_dlpack_hold_reports_its_limit", TOOLS + "::test_dlpack_held_timeouts_outlast_the_hold"],
    "K3": [f"{ENG1}::test_e6_snapshot_root_link[{k}]" for k in ("outside_dir", "eng1_outside_dir", "dangling")],
    "K4": [f"{TOOLS}::test_round_verdict_records_a_malformed_receipt[{r}-{k}]" for r in ("f1", "f2")
           for k in ("truncated", "empty", "list", "bytes")]
    + [f"{TOOLS}::test_round_verdict_compares_with_an_existing_verdict[{r}]" for r in ("f1", "f2")]}
WRITABLE = ("scripts/eng10_gpu_step.py", "scripts/eng10_gpu_verdict.py", "scripts/eng10_gpu_line.py", "scripts/eng10_suite.py",
            "scripts/eng10_common.py", "scripts/eng10f1_stage.py", "scripts/eng10f2_", "tensor_cuda/tests/test_dlpack.py",
            "tensor_cuda/tests/test_eng1.py", "tensor_cuda/tests/test_eng10f1_tools.py",
            "tensor_cuda/tests/test_eng10_verdict_import.py", "tensor_cuda/tests/test_eng10f2_", "artifacts/eng10_f2/")


def register():
    old = ec.read(F1_ART / "EXPECTED_CHANGES.json")
    added = {k: [None, "passed"] for rows in NEW.values() for k in rows}
    ec.write(ART / "EXPECTED_CHANGES.json", dict(
        utc=ec.now(), registered_before="any run of an edited test or script",
        reference="artifacts/eng10_f1/suite/E_f1_changed.json per test ID (K5), ENG10 G7 E per test ID (GPU repeats), "
                  "B against E (terrain_parent pair)",
        changes=added, terrain_parent={**old["terrain_parent"], **{k: [None, "passed"] for k in NEW["K3"]}},
        changed_files=old["changed_files"], previously_failing_on_E=old["previously_failing_on_E"],
        changed_file_rule="No test ID is added, renamed or removed in changed_files. Every ID of a changed file passes in "
                          "both GPU repeats.",
        dlpack_cpu="test_dlpack.py has no F1 H5 receipt. Its CPU outcomes per test ID from the F2 export equal those from "
                   "the F1 export, no exceptions.",
        default="All other IDs keep their reference outcome."))
    print("registered", len(added), ec.sha(ART / "EXPECTED_CHANGES.json"))


def suite_run(name, *extra):
    target = ART / "suite" / (name + ".json")
    argv = [*base.PY, "scripts/eng10_suite.py", "worker", "E", "f2_changed", *extra, "--out", str(target)]
    log = Path(tempfile.mkdtemp(prefix=name + "_", dir=os.environ["TMPDIR"])) / "suite.log"
    with log.open("x") as f:
        rc = subprocess.run(argv, cwd=ec.ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=1660).returncode
    ec.require(target.is_file(), "no suite record " + str(log))
    data = ec.read(target)
    print(name, rc, data["counts"], data["complete"], flush=True)


def dlpack_run(prefix):
    data, _ = base.run_ids(suite.tree_for("E", prefix), prefix + "dlpack_cpu", [DLPACK])
    ec.write(ART / "suite" / (prefix + "dlpack_cpu.json"), data)
    print(prefix, "dlpack", data["rc"], len(data["rows"]))


def k5():
    expected = ec.read(ART / "EXPECTED_CHANGES.json")["changes"]
    ref = ec.read(F1_ART / "suite/E_f1_changed.json")
    export, work = (ec.read(ART / "suite" / (n + ".json")) for n in ("E_f2_changed", "E_f2_changed_worktree"))
    diff = suite.differences(ref["ids"], export["ids"], expected)
    both = suite.differences(work["ids"], export["ids"], {})
    dlpack = {p: ec.read(ART / "suite" / (p + "dlpack_cpu.json"))["rows"] for p in (suite.F1, suite.F2)}
    pair = suite.differences(dlpack[suite.F1], dlpack[suite.F2], {})
    ok = (export["complete"] and work["complete"] and not diff["unexpected"] and not both["changes"]
          and bool(dlpack[suite.F2]) and not pair["changes"])
    ec.write(ART / "K5.json", dict(
        verdict="PASS" if ok else "FAIL", reference="artifacts/eng10_f1/suite/E_f1_changed.json", files=export["targets"],
        reference_ids=len(ref["ids"]), ids=len(export["ids"]), counts=diff["counts"], changes=diff["changes"],
        unexpected=diff["unexpected"], modules=export["modules"], expectation_sha256=ec.sha(ART / "EXPECTED_CHANGES.json"),
        dlpack_cpu=dict(files=["suite/f1_dlpack_cpu.json", "suite/f2_dlpack_cpu.json"], ids=len(dlpack[suite.F2]),
                        counts=pair["counts"], changes=pair["changes"])))
    ec.write(ART / "K5_CLEAN_EXPORT.json", dict(
        verdict="PASS" if ok else "FAIL", worktree=work["tree"], export=export["tree"], worktree_counts=work["counts"],
        export_counts=export["counts"], differences=both["changes"], files=export["targets"], new_absence_skips=[],
        evidence=["suite/E_f2_changed.json", "suite/E_f2_changed_worktree.json", "SUITE_EXPORT_E.json"]))
    print("K5", ok, diff["unexpected"], both["changes"], pair["counts"], pair["changes"])


def observed():
    receipt = ec.read(ART / "suite/E_f2_changed.json")
    out = {}
    for case in ET.parse(Path(receipt["scratch"]) / "junit.xml").iter("testcase"):
        seen = [p.get("value") for p in case.iter("property") if p.get("name") == "observed"]
        node = case.get("classname").replace(".", "/") + ".py::" + case.get("name")
        out[node] = dict(outcome=receipt["ids"][node], observed=json.loads(seen[-1]) if seen else None)
    return out


def refused(seen, reason):
    return (seen["rc"] == 1 and len(seen["stderr"]) == 2 and seen["stderr"][0] == "LEASE CHECKED"
            and f"no valid ENG10_PREFLIGHT ticket ({reason})" in seen["stderr"][1] and seen["stderr"][1].endswith(LAUNCH)
            and seen["before"] == seen["after"])


def row_ok(node, row):
    seen, name = row["observed"], node.split("::")[1]
    test, _, case = name.rstrip("]").partition("[")
    if row["outcome"] != "passed":
        return False
    if test == "test_step_refuses_a_used_ticket":
        return refused(seen, "already used, found " + FOUND[case])
    if test == "test_step_refuses_a_failed_preflight_in_one_line":
        return refused(seen, "preflight L103 export drift")
    if test == "test_step_accepts_a_fresh_ticket":
        return (seen["rc"] == 0 and seen["stderr"] == ["LEASE CHECKED"] and "lead/lease_started.json" in seen["after"]
                and "art/gpu/f2_E_signal3_r1/RESULT.json" in seen["after"])
    if test == "test_stuck_dlpack_hold_reports_its_limit":
        return (seen["failure"] == "AssertionError" and "HOLD LIMIT: closed was not met within 60 s" in seen["message"]
                and seen["hold_limit_s"] == 60 < seen["timeout_s"])
    if test == "test_dlpack_held_timeouts_outlast_the_hold":
        return (len(seen["scripts"]) == 3 and {r["script"] for r in seen["rows"]} == set(seen["scripts"])
                and all(r["timeout_s"] > r["hold_limit_s"] + r["other_steps_s"] for r in seen["rows"]))
    if test == "test_e6_snapshot_root_link":
        links = [["link", "TREE/other"]] * (1 if case == "dangling" else 2) + [["link", "elsewhere"]]
        return seen["stat"] == [{".": k} for k in links]
    if test == "test_round_verdict_records_a_malformed_receipt":
        last, = seen
        (path, _, checked), = last["files"]
        return (last["rc"] == 1 and path.startswith("GPU_CHECK_")
                and checked[case.split("-")[0] + "_E_dlpack_r1"]["verdict"] == "INVALID")
    if test == "test_round_verdict_compares_with_an_existing_verdict":
        return [r["rc"] for r in seen] == [0, 0, "Invalid existing verdict differs"]
    return seen is None


def summary(rows):
    return {k: "PASS" if row_ok(k, v) else "FAIL" for k, v in rows.items()}


def validate(gate, data):
    ec.require(data["row_verdicts"] == summary(data["rows"]), "stored summary disagrees with its rows")
    ec.require(set(NEW[gate]) <= data["rows"].keys(), "missing row")
    want = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    ec.require(data["verdict"] == want, "stored verdict disagrees with its rows")


def gate_rows(gate):
    rows = observed()
    keep = {k: rows[k] for k in NEW[gate]}
    if gate == "K3":
        keep.update({k: v for k, v in rows.items() if "::test_e6_snapshot" in k})
    if gate == "K1":
        keep.update({k: v for k, v in rows.items() if k.startswith(base.TOOLS + "::test_step")})
    data = dict(utc=ec.now(), receipt="suite/E_f2_changed.json", rows=keep, row_verdicts=summary(keep))
    data["verdict"] = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    validate(gate, data)
    return data


def k123():
    for gate in ("K1", "K2", "K3"):
        data = gate_rows(gate)
        if gate == "K3":
            data["git_equality"] = ec.read(ART / "D_GIT_EQUALITY.json")["verdict"]
            ec.require(data["git_equality"] == "PASS", "git equality")
        ec.write(ART / (gate + ".json"), data)
        print(gate, data["verdict"], len(data["rows"]))


# ENG9-B L191 (2026) handmade receipts, on the verdict's own plan.
def verdict_rows(prefix):
    def more(scratch, expect):
        path, target = lines.result_path(prefix + "E_dlpack_r2"), scratch / "GPU_VERDICT.json"
        path.write_bytes((scratch / "aside.json").read_bytes())
        expect("verdict", "re-run agrees with the existing verdict", 0, verdict.round_main(prefix))
        text = target.read_text()
        target.write_text(json.dumps(dict(json.loads(text), bar=dict(verdict="FAIL"))))
        try:
            got = verdict.round_main(prefix)
        except ValueError as exc:
            got = str(exc)
        expect("verdict", "re-run disagrees with the existing verdict", "existing verdict differs", got)
        target.write_text(text)
        whole = json.loads(path.read_text())
        listed = deepcopy(whole)
        listed["runs"][0]["payload"]["ids"] = []
        for label, body in (("truncated", path.read_text()[:200]), ("empty", ""), ("list", "[]"),
                            ("ids as a list", json.dumps(listed)), ("null", "null")):
            path.write_text(body)
            for p in scratch.glob("GPU_CHECK_*.json"):
                p.rename(scratch / ("earlier_" + p.name))
            rc = verdict.round_main(prefix)
            added = [ec.read(p)["lines"][path.parent.name] for p in scratch.glob("GPU_CHECK_*.json")]
            expect("verdict", "malformed receipt " + label, [1, ["INVALID"]], [rc, [r["verdict"] for r in added]],
                   [r["why"] for r in added])
    return more


def fixtures():
    out, seals = {}, {}
    real = lines.preflight
    for prefix in (suite.F1, suite.F2):
        base.select(prefix)
        if prefix == suite.F1:
            lines.preflight = lambda name: ec.read(F1_ART / "gpu_dry" / (name + ".json"))["preflight"]
        try:
            out[prefix], seals[prefix] = base.fixture_cases(verdict_rows(prefix))
        finally:
            lines.preflight = real
    old = {(c["line"], c["fixture"]): c["actual"] for c in ec.read(F1_ART / "VERDICT_FIXTURES.json")["cases"]}
    replay = {(c["line"], c["fixture"]): c["actual"] for c in out[suite.F1]}
    renamed = {(c["line"].replace("f2_", "f1_"), c["fixture"]):
               c["actual"].replace(" run f2_", " run f1_") if isinstance(c["actual"], str) else c["actual"]
               for c in out[suite.F2]}
    same = {p: [list(k) for k, v in old.items() if rows.get(k) != v] for p, rows in (("f1", replay), ("f2", renamed))}
    tampered = []
    for gate in NEW:
        good = gate_rows(gate)
        node = NEW[gate][0]
        for label in ("stored row verdict", "stored gate verdict", "row observation"):
            data = deepcopy(good)
            if label == "stored row verdict":
                data["row_verdicts"][node] = "FAIL"
            elif label == "stored gate verdict":
                data["verdict"] = "FAIL"
            else:
                data["rows"][node]["outcome"] = "failed"
            try:
                validate(gate, data)
                got = "PASS"
            except ValueError as exc:
                got = "REFUSED " + str(exc)
            tampered.append(dict(line=gate, fixture=label + " disagrees", expected="REFUSED", actual=got.split()[0], why=got))
    cases = [*out[suite.F2], *tampered]
    ok = all(c["expected"] == c["actual"] for c in [*cases, *out[suite.F1]]) and not any(same.values()) and len(old) == 73
    ec.write(ART / "VERDICT_FIXTURES.json", dict(
        verdict="PASS" if ok else "FAIL", plan_sha256=seals[suite.F2], cases=cases, f1_replay=out[suite.F1],
        f1_plan_sha256=seals[suite.F1], f1_recorded_cases=len(old), f1_recorded_differences=same,
        f1_preflight="Recorded gpu_dry preflights. The superseded F1 plan refuses a live preflight because the scripts changed.",
        scope="Handmade in memory, no GPU result"))
    print("fixtures", ok, len(cases), len(out[suite.F1]), same, [c for c in [*cases, *out[suite.F1]] if c["expected"] != c["actual"]])


def k4():
    data, fix = gate_rows("K4"), ec.read(ART / "VERDICT_FIXTURES.json")
    data["fixtures"] = dict(verdict=fix["verdict"], f1_recorded_cases=fix["f1_recorded_cases"],
                            f1_recorded_differences=fix["f1_recorded_differences"])
    ec.require(fix["verdict"] == "PASS" and not any(fix["f1_recorded_differences"].values()), "verdict fixtures")
    ec.write(ART / "K4.json", data)
    print("K4", data["verdict"], len(data["rows"]))


def k6():
    out = {n: ec.read(ART / "gpu_dry" / (n + ".json")) for n in lines.f2_specs()}
    checks = {n: ec.read(ART / n)["verdict"] for n in ("HOST_PROOF.json", "LEASE_SIDE.json", "VERDICT_FIXTURES.json")}
    seal = ec.sha(lines.F2_PLAN)
    ok = (len(out) == 8 and all(d["exit"] == 78 and d["verdict"] == "PASS" and d["preflight"]["plan_sha256"] == seal
                                for d in out.values()) and set(checks.values()) == {"PASS"}
          and (ART / "NAME_CHECK.txt").is_file())
    ec.write(ART / "K6.json", dict(verdict="PASS" if ok else "FAIL", plan_sha256=seal, evidence=checks,
             exits={n: [d["exit"], d["dry_run"].get("budget")] for n, d in out.items()}, name_check="NAME_CHECK.txt"))
    print("K6", ok, seal)


def k7():
    argv = ["git", "--no-optional-locks", "status", "--porcelain", "--ignored", "-uall"]
    found = subprocess.check_output(argv, cwd=ec.ROOT, text=True, timeout=120).splitlines()
    start = datetime.datetime.fromisoformat(ec.read(ART / "K0.json")["utc"]).timestamp()
    older = {s for s in found if not s[3:].startswith(WRITABLE) and (ec.ROOT / s[3:]).stat().st_mtime < start}
    found = [s for s in found if s not in older]
    outside = [s for s in found if not s[3:].startswith(WRITABLE)]
    size = sum(p.stat().st_size for p in ART.rglob("*") if p.is_file())
    product = subprocess.check_output(["git", "--no-optional-locks", "diff", "--name-only", "HEAD", "--", "tensor_cuda/src",
                                       "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tc_signal", "artifacts/eng10",
                                       "artifacts/eng10_f1", "docs", "orders"], cwd=ec.ROOT, text=True)
    texts = [p for p in ART.rglob("*") if p.is_file()] + [ec.ROOT / s[3:] for s in found if not s[3:].startswith("artifacts/")]
    private = [str(p) for p in texts if any(n in p.read_text(errors="replace") for n in (str(Path.home()), Path.home().name))]
    ok = not outside and size < 20 * 2**20 and not product and not private
    ec.write(ART / "K7.json", dict(verdict="PASS" if ok else "FAIL", argv=argv, written=found, outside=outside,
             older_than_K0=sorted(older), receipt_bytes=size, product_diff=product.splitlines(), private_paths=private))
    print("K7", ok, len(found), outside, private, size)


if __name__ == "__main__":
    ec.check_cpu()
    base.select(suite.F2)
    gates = dict(tools=base.tools, register=register, git=base.git_equality, k5=k5, k123=k123,
                 export=lambda: suite_run("E_f2_changed"),
                 worktree=lambda: suite_run("E_f2_changed_worktree", "--worktree"),
                 dlpack1=lambda: dlpack_run(suite.F1), dlpack2=lambda: dlpack_run(suite.F2), host=base.host_proof,
                 names=base.names, lease=base.lease_side, fixtures=fixtures, k4=k4, k6=k6, k7=k7)
    for gate in sys.argv[1:]:
        gates[gate]()
