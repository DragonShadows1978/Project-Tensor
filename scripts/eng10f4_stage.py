"""ENG10-F4 gate receipts, staging evidence and write audit."""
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
import eng10f4_mutants as mutants

ART, F3_ART = suite.F4_ART, suite.F3_ART
ROWS, DIAG, ENG1 = mutants.ROWS, "tensor_cuda/tests/test_eng10f3_diag.py", mutants.FILES["eng1"]
FIX5, DLPACK = mutants.FILES["fix5"], mutants.FILES["dlpack"]
WRITABLE = (FIX5, DLPACK, ENG1, DIAG, "scripts/eng10_gpu_verdict.py", "scripts/eng10_gpu_line.py", "scripts/eng10_suite.py",
            "scripts/eng10_common.py", "scripts/eng10f3_stage.py", "scripts/eng10f4_", ec.NEW_TEST, "tensor_cuda/tests/test_eng10f4_",
            "artifacts/eng10_f4/")
LINKED = ("artifacts", "eng1")


def rows_module():
    spec = importlib.util.spec_from_file_location("eng10f4_rows", ec.ROOT / ROWS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table = rows_module()
NEW = {"K1": [f"{ROWS}::test_helper_boundary[{n}-{r}]" for n in table.FILES for r in table.HELPER],
       "K2": [f"{ROWS}::test_one_count_rule[{n}-{s}]" for n in table.FILES for s in table.RULE],
       "K3": [f"{ENG1}::test_e6_snapshot_linked_path[{k}-{h}]" for k in LINKED for h in ("outside_dir", "dangling")]
       + [ENG1 + "::test_e6_snapshot_regular_subpath"]}
F4_ROWS = [f"{ROWS}::test_round_verdict_records_a_malformed_receipt[f4-{k}]" for k in ("truncated", "empty", "list", "bytes")]
F4_ROWS.append(ROWS + "::test_round_verdict_compares_with_an_existing_verdict[f4]")


def disk():
    free = {p: shutil.disk_usage(p).free for p in ("/", "/mnt/ForgeRealm/tmp")}
    ec.require(free["/"] >= 40 * 1024**3 and free["/mnt/ForgeRealm/tmp"] >= 10 * 1024**3, "disk stop line " + str(free))


def register():
    old = ec.read(F3_ART / "EXPECTED_CHANGES.json")
    added = [*NEW["K1"], *NEW["K2"], *NEW["K3"], *F4_ROWS]
    ec.write(ART / "EXPECTED_CHANGES.json", dict(
        utc=ec.now(), registered_before="any run of an edited test or script",
        reference="artifacts/eng10_f3/suite/E_f3_changed.json, dlpack_export.json and fix5_export.json per test ID (K4), ENG10 G7 E "
                  "per test ID (GPU repeats), B against E (terrain_parent pair)",
        changes={k: [None, "passed"] for k in added},
        terrain_parent={**old["terrain_parent"], **{k: [None, "passed"] for k in NEW["K3"]}},
        changed_files=old["changed_files"], previously_failing_on_E=old["previously_failing_on_E"],
        changed_file_rule="No test ID is added, renamed or removed in changed_files. Every ID of a changed file passes in "
                          "both GPU repeats.",
        fix5_cpu="test_fix5_findings.py skips as a module without a CUDA device.",
        moved_parameters=[], default="All other IDs keep their reference outcome."))
    print("registered", len(added), ec.sha(ART / "EXPECTED_CHANGES.json"))


def suite_run(name, *extra):
    target = ART / "suite" / (name + ".json")
    argv = [*base.PY, "scripts/eng10_suite.py", "worker", "E", "f4_changed", *extra, "--out", str(target)]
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
    ref = ec.read(F3_ART / "suite/E_f3_changed.json")
    export, work = (ec.read(ART / "suite" / (n + ".json")) for n in ("E_f4_changed", "E_f4_changed_worktree"))
    diff = suite.differences(ref["ids"], export["ids"], expected)
    both = suite.differences(work["ids"], export["ids"], {})
    pairs, runs = {}, {}
    for label in ("dlpack", "fix5"):
        runs[label] = dict(reference=ec.read(F3_ART / "suite" / (label + "_export.json"))["rows"],
                           **{a: ec.read(ART / "suite" / f"{label}_{a}.json")["rows"] for a in ("export", "worktree")})
        for arm in ("export", "worktree"):
            pairs[f"{label} {arm}"] = suite.differences(runs[label]["reference"], runs[label][arm], {})
    skips = sorted(k for k, v in export["ids"].items() if v == "skipped" and ref["ids"].get(k) != "skipped")
    ok = (export["complete"] and work["complete"] and not diff["unexpected"] and not both["changes"] and not skips
          and len(runs["dlpack"]["export"]) == 257 and runs["fix5"]["export"] and not any(p["changes"] for p in pairs.values()))
    files = [*export["targets"], DLPACK, FIX5]
    ec.write(ART / "K4.json", dict(
        verdict="PASS" if ok else "FAIL", reference="artifacts/eng10_f3/suite/E_f3_changed.json, dlpack_export.json, fix5_export.json",
        files=files, reference_ids=len(ref["ids"]), ids=len(export["ids"]), counts=diff["counts"], changes=diff["changes"],
        unexpected=diff["unexpected"], new_skips=skips, modules=export["modules"], expectation_sha256=ec.sha(ART / "EXPECTED_CHANGES.json"),
        dlpack_and_fix5={k: dict(counts=v["counts"], changes=v["changes"]) for k, v in pairs.items()}, fix5_rows=runs["fix5"]["export"]))
    ec.write(ART / "K4_CLEAN_EXPORT.json", dict(
        verdict="PASS" if ok else "FAIL", worktree=work["tree"], export=export["tree"], worktree_counts=work["counts"],
        export_counts=export["counts"], differences=both["changes"],
        dlpack_differences=suite.differences(runs["dlpack"]["worktree"], runs["dlpack"]["export"], {})["changes"],
        fix5_differences=suite.differences(runs["fix5"]["worktree"], runs["fix5"]["export"], {})["changes"],
        files=files, new_absence_skips=skips,
        evidence=sorted("suite/" + p.name for p in (ART / "suite").glob("*.json")) + ["SUITE_EXPORT_E.json"]))
    print("K4", ok, len(diff["changes"]), diff["unexpected"], both["changes"], {k: v["changes"] for k, v in pairs.items()})


def observed():
    receipt = ec.read(ART / "suite/E_f4_changed.json")
    out = {}
    for case in ET.parse(Path(receipt["scratch"]) / "junit.xml").iter("testcase"):
        seen = [p.get("value") for p in case.iter("property") if p.get("name") == "observed"]
        node = case.get("classname").replace(".", "/") + ".py::" + case.get("name")
        out[node] = dict(outcome=receipt["ids"][node], observed=json.loads(seen[-1]) if seen else None)
    return out


# R-I1 and R-I2 in hundredths of a second, apart from the checks under test.
def due_before(callback_s, printed=None):
    due, count = 500, 0
    values = printed if printed is not None else [5 * 2**n for n in range(12)]
    for value in [*values, None]:
        count += due < round(100 * callback_s)
        if value is None:
            break
        due = 2 * round(100 * float(value))
    return count


def k1_ok(node, seen):
    if node.startswith(DIAG):
        return seen == ec.read(F3_ART / "K1.json")["rows"][node]["observed"]
    printed, callback_s, want = table.HELPER[node.rstrip("]").split("-", 1)[1]]
    count = due_before(callback_s, printed)
    said = None if want == "passed" else f"{len(printed)} diagnostic lines, {count} due before {callback_s} s"
    return (seen["printed"] == printed and seen["callback_s"] == callback_s and seen["outcome"] == want and seen["message"] == said
            and (want == "passed") == (len(printed) == count))


def k2_ok(node, seen):
    callback_s = float(node.rstrip("]").rsplit("-", 1)[1])
    count = due_before(callback_s)
    return (seen["callback_s"] == callback_s and seen["rule"] == seen["lines_argument"] == count and seen["helper"] == [count]
            and seen["sleep_argument"] == repr(callback_s) and seen["branch"] == ("helper" if count else "no line")
            and seen["outcome"] == "passed" and seen["counters_accepted"] == ([count] if seen["file"] == DLPACK else None))


def k3_ok(node, seen):
    if node.endswith("test_e6_snapshot_regular_subpath"):
        return sorted(seen["stat"]) == ["deep/inner.bin", "dir_link"] and sorted(seen["ordered"]) == ["top.bin"]
    if "linked_path" not in node:
        return True
    link, held = node.rstrip("]").split("[")[1].split("-")
    held = held == "outside_dir"
    where = dict(artifacts="../..", eng1="..")[link]
    want = [["link", "TREE/other"]] * (1 + held) + [["link", "elsewhere"]]
    return (seen["held"] == held and bool(seen["control_reads"]) == held and seen["reads"] == [[]] * len(want)
            and seen["stat"] == [{where: k} for k in want]
            and seen["ordered"] == [{".": k} if link == "artifacts" else {"eng1": k} if not held or k[1] == "elsewhere" else {} for k in want])


CHECK = {"K1": k1_ok, "K2": k2_ok, "K3": k3_ok}


def summary(gate, rows):
    return {k: "PASS" if v["outcome"] == "passed" and CHECK[gate](k, v["observed"]) else "FAIL" for k, v in rows.items()}


def required(gate):
    if gate == "K1":
        return {*NEW["K1"], *ec.read(F3_ART / "K1.json")["rows"]}
    if gate == "K3":
        return {*NEW["K3"], *(k for k in ec.read(F3_ART / "suite/E_f3_changed.json")["ids"] if "::test_e6_" in k)}
    return set(NEW[gate])


def validate(gate, data):
    ec.require(data["rows"].keys() == required(gate), "missing or surplus row")
    ec.require(data["row_verdicts"] == summary(gate, data["rows"]), "stored summary disagrees with its rows")
    want = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    ec.require(data["verdict"] == want, "stored verdict disagrees with its rows")


def gate_rows(gate):
    rows = observed()
    keep = {k: rows[k] for k in sorted(required(gate))}
    data = dict(utc=ec.now(), receipt="suite/E_f4_changed.json", rows=keep, row_verdicts=summary(gate, keep))
    data["verdict"] = "PASS" if set(data["row_verdicts"].values()) == {"PASS"} else "FAIL"
    validate(gate, data)
    return data


def k123():
    for gate in NEW:
        data = gate_rows(gate)
        ec.write(ART / (gate + ".json"), data)
        print(gate, data["verdict"], len(data["rows"]), len(NEW[gate]))


TAMPER = {"K1": ("outcome", "failed"), "K2": ("lines_argument", 9), "K3": ("reads", [[["open", "outside.bin"]]])}


# ENG9-B L191 (2026) handmade receipts. An earlier plan replays with its recorded preflights.
def fixtures():
    out, seals = {}, {}
    real = lines.preflight
    for prefix in (suite.F3, suite.F4):
        base.select(prefix)
        if prefix == suite.F3:
            lines.preflight = lambda name: ec.read(F3_ART / "gpu_dry" / (name + ".json"))["preflight"]
        try:
            out[prefix], seals[prefix] = base.fixture_cases(f2.verdict_rows(prefix))
        finally:
            lines.preflight = real
    record = {(c["line"], c["fixture"]): c["actual"] for c in ec.read(F3_ART / "VERDICT_FIXTURES.json")["cases"] if c["line"] not in ("K1", "K2")}
    replay = {(c["line"], c["fixture"]): c["actual"] for c in out[suite.F3]}
    renamed = {(c["line"].replace("f4_", "f3_"), c["fixture"]):
               c["actual"].replace(" run f4_", " run f3_") if isinstance(c["actual"], str) else c["actual"] for c in out[suite.F4]}
    same = {p: [list(k) for k in record.keys() | rows.keys() if rows.get(k) != record.get(k)]
            for p, rows in (("f3", replay), ("f4", renamed))}
    tampered = []
    for gate in NEW:
        good, node = gate_rows(gate), NEW[gate][0]
        for label in ("stored row verdict", "stored gate verdict", "row observation"):
            data = deepcopy(good)
            if label == "stored row verdict":
                data["row_verdicts"][node] = "FAIL"
            elif label == "stored gate verdict":
                data["verdict"] = "FAIL"
            else:
                key, value = TAMPER[gate]
                data["rows"][node]["observed"][key] = value
            try:
                validate(gate, data)
                got = "PASS"
            except ValueError as exc:
                got = "REFUSED " + str(exc)
            tampered.append(dict(line=gate, fixture=label + " disagrees", expected="REFUSED", actual=got.split()[0], why=got))
    cases = [*out[suite.F4], *tampered]
    wrong = [c for c in [*cases, *out[suite.F3]] if c["expected"] != c["actual"]]
    ok = not wrong and not any(same.values()) and bool(record)
    ec.write(ART / "VERDICT_FIXTURES.json", dict(
        verdict="PASS" if ok else "FAIL", plan_sha256=seals[suite.F4], cases=cases, f3_replay=out[suite.F3],
        f3_plan_sha256=seals[suite.F3], f3_recorded_cases=len(record), f3_recorded_differences=same,
        f3_preflight="Recorded gpu_dry preflights. The superseded F3 plan refuses a live preflight because the scripts changed.",
        scope="Handmade in memory, no GPU result"))
    print("fixtures", ok, len(cases), len(out[suite.F3]), len(record), same, wrong)


def k5():
    out = {n: ec.read(ART / "gpu_dry" / (n + ".json")) for n in lines.f4_specs()}
    checks = {n: ec.read(ART / n)["verdict"] for n in ("HOST_PROOF.json", "LEASE_SIDE.json", "VERDICT_FIXTURES.json")}
    seal, old = ec.sha(lines.F4_PLAN), ec.read(lines.F3_PLAN)["lines"]
    budgets = {n: [d["dry_run"].get(k) for k in ("min", "max", "margin", "budget")] for n, d in out.items()}
    same = json.loads(json.dumps(old).replace("f3_", "f4_")) == ec.read(lines.F4_PLAN)["lines"]
    ok = (len(out) == 8 and all(d["exit"] == 78 and d["verdict"] == "PASS" and d["preflight"]["plan_sha256"] == seal for d in out.values())
          and set(checks.values()) == {"PASS"} and all(b[:3] == [540, 600, 60] and b[3] >= 540 for b in budgets.values())
          and same and (ART / "NAME_CHECK.txt").is_file())
    ec.write(ART / "K5.json", dict(verdict="PASS" if ok else "FAIL", plan_sha256=seal, evidence=checks, exits={n: d["exit"] for n, d in out.items()},
             lines_equal_f3_after_renaming=same, min_max_margin_budget=budgets,
             inner_timeout_s={n: s["timeout"] for n, s in lines.f4_specs().items()}, name_check="NAME_CHECK.txt"))
    print("K5", ok, seal, same, budgets)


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
                                       "tc_signal/tc_signal", *(f"artifacts/eng10{s}" for s in ("", "_f1", "_f2", "_f3", "_rev3")), "docs",
                                       "orders"], cwd=ec.ROOT, text=True)
    texts = [p for p in ART.rglob("*") if p.is_file()] + [ec.ROOT / s[3:] for s in found if not s[3:].startswith("artifacts/")]
    private = [str(p) for p in texts if any(n in p.read_text(errors="replace") for n in (str(Path.home()), Path.home().name))]
    verdicts = {n: d["verdict"] for n, d in ec.read(ART / "MUTANTS.json")["mutants"].items() if not n.startswith("none")}
    killed = len(verdicts) == len(mutants.CASES) and set(verdicts.values()) == {"KILLED"}
    ok = not outside and size < 20 * 2**20 and not product and not private and killed
    ec.write(ART / "K6.json", dict(verdict="PASS" if ok else "FAIL", argv=argv, written=found, outside=outside, older_than_K0=sorted(older),
             receipt_bytes=size, product_diff=product.splitlines(), private_paths=private, mutants=verdicts))
    print("K6", ok, len(found), outside, private, size)


if __name__ == "__main__":
    ec.check_cpu()
    disk()
    base.select(suite.F4)
    gates = dict(tools=base.tools, register=register, export=lambda: suite_run("E_f4_changed"),
                 worktree=lambda: suite_run("E_f4_changed_worktree", "--worktree"),
                 dlpack=lambda: file_run("dlpack_export", suite.tree_for("E", suite.F4), DLPACK),
                 dlpack_worktree=lambda: file_run("dlpack_worktree", ec.ROOT, DLPACK),
                 fix5=lambda: [file_run("fix5_" + n, t, FIX5) for n, t in (("export", suite.tree_for("E", suite.F4)), ("worktree", ec.ROOT))],
                 host=base.host_proof, names=base.names, lease=base.lease_side, fixtures=fixtures, k4=k4, k123=k123, k5=k5, k6=k6)
    for gate in sys.argv[1:]:
        gates[gate]()
