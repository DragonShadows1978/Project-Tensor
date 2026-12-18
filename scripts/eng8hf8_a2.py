import os
from pathlib import Path
import re
import runpy
import sys

G = runpy.run_path("scripts/eng8hf8_gates.py")
g = G["fixtures"].__globals__
ART, TMP, FIXED, REVIEW, SOURCE = (g[name] for name in ("ART", "TMP", "FIXED", "REVIEW", "SOURCE"))
BASELINE = TMP / "baseline.py"
g["BASELINE"] = BASELINE
g["REVIEW_REFUSALS"]["boundary/bytes_after"] = "NUL byte"
fixture, write_pair, read, sha, write_json = (g[name] for name in
                                             ("fixture", "write_pair", "read", "sha", "write_json"))
F7 = runpy.run_path("scripts/eng8hf7_gates.py")


def receipt(stem, data, passed):
    return G["receipt"](f"{stem}_A2.json", data, passed)


def conditional_cases():
    cases = {
        "edges/else_if": (REVIEW / "edges/else_if", G["NO_GUARD"]),
        "edges/op_gap": (REVIEW / "edges/op_gap", G["NO_GUARD"]),
        "edges/else_guard": (REVIEW / "edges/else_guard", "guarded"),
    }
    forms = {
        "increment": (b"n++", b"n++", G["NO_GUARD"]),
        "decrement": (b"n--", b"n--", G["NO_GUARD"]),
        "assignment": (b"n = 1", b"n = 1", G["NO_GUARD"]),
        "compound_assignment": (b"n += 1", b"n += 1", G["NO_GUARD"]),
        "operator_spacing": (b"a & &b", b"a&&b", G["NO_GUARD"]),
        "and_control": (b"a && b", b"a && b", "guarded"),
        "equality_control": (b"mode == 1", b"mode == 1", "guarded"),
        "method_control": (b"param.numel() > 0", b"param.numel() > 0", "guarded"),
    }
    head = G["FUNCTION"].replace(b"char mode)", b"char mode, int n, bool a, bool b)")
    for name, (guard_if, call_if, status) in forms.items():
        call = b"if (" + call_if + b") " + G["COPY"] + b"}\n"
        guard = b"if (" + guard_if + b") " + G["GUARD"]
        key = f"conditions/{name}"
        cases[key] = (write_pair(key, head + call, head + guard + call), status)
    for name, (pair, status) in cases.items():
        if status == "guarded":
            yield name, G["check_control"](name, pair)
            continue
        actual = fixture(FIXED, "GHM1", name, pair)
        passed = (actual["verdict"] == "FAIL" and actual["rows"] is not None
                  and [(row["site"], row["status"]) for row in actual["rows"]] == [(f"{SOURCE}:3", status)]
                  and [row["class"] for row in actual["diff_lines"]] == ["guard_statement"])
        yield name, {"actual": actual, "expected_class": status, "line": 3, "passed": passed}


def fixtures():
    save = g["receipt"]

    def merge(_name, data, _passed):
        data["cases"].update(conditional_cases())
        return receipt("GHM1_ROWS", data, all(row["passed"] for row in data["cases"].values()))

    g["receipt"] = merge
    try:
        return G["fixtures"]()
    finally:
        g["receipt"] = save


# McKeeman (1998), differential testing. The case universe and operands are from ENG8H-REV8.
def sweep():
    cases = {}
    for group in ("edges", "boundary", "clauses"):
        for prior in sorted((REVIEW / group).glob("*/F7.json")):
            name = f"{group}/{prior.parent.name}"
            actual = fixture(FIXED, "SWEEP_REV8", name, prior.parent)
            cases[name] = {"reference_verdict": read(prior)["verdict"], "actual": actual}
    write_json(TMP / "sweep_observations.json", cases)
    return len(cases) == 79 and all(case["actual"]["run"]["exit"] == 0 for case in cases.values())


def tree():
    previous = Path("artifacts/eng8h_f7/GH0_LINT_H3.json")
    baseline = read(previous)
    destination = ART / "GH0_LINT_H3_A2.json"
    executed = G["cli"](FIXED, baseline["tree"], baseline["base_tree"], destination)
    if executed["exit"] != 0:
        return receipt("GHM2_TREE", {"whole_tree": {"run": executed}}, False)
    actual = read(destination)
    prior_tree = read(Path("artifacts/eng8h_f7/GHL2_TREE.json"))
    locations = read(Path("artifacts/eng8h_f6/GHK2_DIFF_LOCATIONS.json"))["files"]
    rows = F7["row_comparisons"](baseline, actual, locations)
    for comparison in rows.values():
        comparison["f8_count"] = comparison.pop("f7_count")
        comparison["f7_count"] = comparison.pop("f6_count")
        for row in comparison["differences"]:
            row["f8"] = row.pop("f7")
            row["f7"] = row.pop("f6")
    data = {"whole_tree": {"run": executed, "f7_verdict": baseline["verdict"], "f8_verdict": actual["verdict"],
                           "f7_sha256": sha(previous), "f8_sha256": sha(destination), "rows": rows}}
    if actual["verdict"] != baseline["verdict"] or any(not item["equal"] for item in rows.values()):
        return receipt("GHM2_TREE", data, False)
    lint = F7["load_lint"](FIXED)
    diff_locations = F7["compare_diff_locations"](lint, baseline, actual)
    data["diff_locations"] = diff_locations
    if diff_locations != prior_tree["diff_locations"] or not diff_locations["equal"] or diff_locations["rows"] != 247:
        return receipt("GHM2_TREE", data, False)

    parser, cases = F7["replay_f4"](lint)
    data.update(f4_parser_cases=parser, f4_tree_cases=cases, pytest=[])
    if (len(parser) != 14 or len(cases) != 7
            or any(case["verdict"] != case["f4_verdict"] for case in [*parser.values(), *cases.values()])):
        return receipt("GHM2_TREE", data, False)

    pkg = "tensor_cuda/build-eng8h/H3/pkg"
    node = "tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded"
    for lane, visibility in (("99", "99"), ("empty", "")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visibility, "PYTHONPATH": pkg}
        command = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   "--basetemp", TMP / f"pytest_{lane}", node]
        executed = G["run"](command, env=env, seconds=120)
        passed = executed["exit"] == 0 and bool(re.search(r"^1 passed\b", executed["stdout"], re.M))
        data["pytest"].append({**executed, "CUDA_VISIBLE_DEVICES": visibility, "PYTHONPATH": pkg, "passed": passed})
    return receipt("GHM2_TREE", data, all(lane["passed"] for lane in data["pytest"]))


PATCHES = {
    "mHM1": ('    control = CONTROL_BYTE.search(text)\n    if control:\n        refuse(CONTROL_REASON[control[0]], control.start())\n', ""),
    "mHM2": ('    joined = JOINED_SPLICE.search(text)\n    if joined:\n        refuse("not preceded by space or tab", joined.start())\n', ""),
    "mHM3": ('    if name[0] in ("define", "undef"):', '    if name[0] == "undef":'),
    "mHM4": ('                    out.append({"file": rel, "function": "<file scope>", "class": "FAIL_no_unified_diff"})\n', ""),
    "mHM5": ('    start, end = sorted((left, right))\n    return bisect_right(offsets, start) < bisect_left(offsets, end)', '    return False'),
    "mHM6": (r'            and not any(re.match(r"\s*else\b", part) for part in (ghead, head))' + "\n", ""),
    "mHM7": ("            and not any(CONDITION_WRITE.search(part) for part in (ghead, head)))",
             "            )"),
    "mHM7b": ('            and gspaced == spaced\n', ""),
}
MUTANT_ROOT = Path("/tmp/eng8hf8_mut/A2")
REPLACEMENTS = {
    "mHM1": {"case": "clause/ff", "line": 2},
    "mHM3": {"case": "clause/define_R", "line": 2},
    "mHM5": {"case": "directive/if_else_isolated", "line": 6},
}


def match_row(case, rule):
    channel = rule["channel"]
    for row in case[channel] or []:
        got = row["status"] if channel == "rows" else row["class"]
        desired_line = rule.get("line")
        line_match = desired_line is None or row.get("site") == f"{SOURCE}:{desired_line}"
        if got == rule["class"] and line_match:
            return row
    return None


def exercise(rule, path, suite):
    name = rule["case"]
    pair = REVIEW / name if (REVIEW / name / "F7.json").is_file() else TMP / "fixtures" / name
    return fixture(path, suite, name, pair)


def prepare_variant(name, root):
    text = F7["replace_once"](FIXED.read_text(), *PATCHES[name])
    compile(text, str(FIXED), "exec")
    path = root / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(text)
    return path


def directive_control():
    name = REPLACEMENTS["mHM5"]["case"]
    head = G["FUNCTION"] + b"#if USE_FIRST\n(void)mode;\n"
    tail = b"#else\n" + G["COPY"] + b"#endif\n}\n"
    pair = write_pair(name, head + tail, head + G["GUARD"] + tail)
    rule = {**REPLACEMENTS["mHM5"], "class": G["NO_GUARD"], "channel": "rows"}
    before = fixture(BASELINE, "GHM1_isolation_baseline", name, pair)
    actual = fixture(FIXED, "GHM1_isolation", name, pair)
    passed = (before["verdict"] == "PASS" and before["rows"][0]["status"] == "guarded"
              and actual["verdict"] == "FAIL" and match_row(actual, rule) is not None)
    return receipt("GHM1_ISOLATION", {"cases": {name: {"baseline": before, "actual": actual, "passed": passed}}},
                   passed)


def isolation():
    fixed = read(ART / "GHM1_ROWS_A2.json")["cases"]
    fixed.update(read(ART / "GHM1_ISOLATION_A2.json")["cases"])
    rules = {**read(ART / "MUTANTS.json")["mutants"], **read(ART / "MUTANTS_A1.json")["mutants"]}
    rules["mHM7"].update(case="conditions/increment", line=3)
    rules["mHM7b"] = {"mutation": "Remove the whitespace-collapse comparison", "case": "conditions/operator_spacing",
                     "channel": "rows", "class": G["NO_GUARD"], "line": 3}
    for name, rule in rules.items():
        path = prepare_variant(name, TMP / "preflight_registered")
        actual = exercise(rule, path, f"isolation_registered/{name}")
        if actual["verdict"] == "FAIL" and name in REPLACEMENTS:
            rule["overlap"] = {"original_case": rule["case"], "one_rule_disabled": actual}
            rule.update(REPLACEMENTS[name])
            actual = exercise(rule, path, f"isolation_registered/{name}")
        observed = fixed[rule["case"]]["actual"]
        present = match_row(observed, rule)
        isolated = (observed["verdict"] == "FAIL" and present is not None and actual["run"]["exit"] == 0
                    and actual["verdict"] == "PASS" and match_row(actual, rule) is None)
        rule["isolation"] = {"passed": isolated, "fixed_row": present, "one_rule_disabled": actual,
                             "variant_sha256": sha(path)}
    all_pass = all(rule["isolation"]["passed"] for rule in rules.values())
    write_json(ART / "MUTANTS_A2.json", {"mutants": rules, "fixed_sha256": sha(FIXED), "preflight_passed": all_pass,
                                        "mutant_directory": str(MUTANT_ROOT),
                                        "kill": read(ART / "MUTANTS.json")["kill"]})
    return all_pass


# DeMillo, Lipton and Sayward (1978), seeded defects. The orders supply the eight mutations.
def mutants():
    for gate in ("GHM0_REPRO", "GHM1_ROWS", "GHM1_ISOLATION", "GHM2_TREE", "SWEEP_REV8"):
        if read(ART / f"{gate}_A2.json")["verdict"] != "PASS":
            return False
    path = ART / "MUTANTS_A2.json"
    registration = read(path)
    if not registration["preflight_passed"] or registration["fixed_sha256"] != sha(FIXED):
        return False
    cases = {}
    for name, rule in registration["mutants"].items():
        variant = prepare_variant(name, MUTANT_ROOT)
        actual = exercise(rule, variant, f"GHM3/{name}")
        killed = (actual["run"]["exit"] == 0 and match_row(actual, rule) is None
                  and sha(variant) == rule["isolation"]["variant_sha256"])
        cases[name] = {"case": rule["case"], "killed": killed, "actual": actual, "variant_sha256": sha(variant)}
    return receipt("MUTANT_RESULTS", {"registration_sha256": sha(path), "cases": cases},
                   all(case["killed"] for case in cases.values()))


if __name__ == "__main__":
    action = {"fixtures": fixtures, "sweep": sweep, "tree": tree, "directive_control": directive_control,
              "isolation": isolation, "mutants": mutants}
    sys.exit(0 if action[sys.argv[1]]() else 1)
