import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ART = Path("artifacts/eng8h_f7")
TMP = Path(os.environ["TMPDIR"])
FIXED = Path("scripts/eng8h_gh0_lint.py")
BASELINE = Path("/tmp/eng8hf7_scratch/before.py")
REVIEW = Path("/tmp/eng8hrev7_scratch")
SOURCE = Path("tensor_cuda/src/kernels.cu")
REFUSAL = "FAIL_lexical_refusal"
PRIMARY = {
    "edges1/mode_A": "PASS",
    "splice1/continued": "PASS",
    "splice1/gnu": "PASS",
    "matrix1/combining": "PASS",
    "edges1/raw_directive": "FAIL",
    "edges1/bom": "FAIL",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(name, data, passed):
    verdict = "PASS" if passed else "FAIL"
    write_json(ART / name, {"verdict": verdict, **data})
    print(verdict, ART / name, flush=True)
    return passed


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def run(argv, *, env=None, timeout=90):
    result = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)
    return {"argv": [str(arg) for arg in argv], "exit": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def cli(lint, root, base, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    return {**run([sys.executable, "-B", "-P", lint, root, base, target]), "receipt": str(target)}


def fixture(lint, suite, name, pair):
    base, root = pair / "base", pair / "new"
    executed = cli(lint, root, base, TMP / "runs" / suite / f"{name}.json")
    actual = read(Path(executed["receipt"]))
    return {"run": executed, "sha256": {arm: sha(pair / arm / SOURCE) for arm in ("base", "new")},
            "verdict": actual["verdict"], "rows": actual["rows"], "diff_lines": actual["diff_lines"]}


def review_pair(name):
    origin = REVIEW / name
    target = TMP / "fixtures" / name
    for arm in ("base", "new"):
        data = (origin / arm / SOURCE).read_bytes()
        write_source(target, arm, data)
    return target


def write_source(pair, arm, data):
    path = pair / arm / SOURCE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    with path.open("xb") as stream:
        stream.write(data)


# McKeeman (1998), Differential Testing for Software: paired comparison. ENG8H-F7 supplies the cases.
def repro():
    cases = {}
    for index, (name, verdict) in enumerate(PRIMARY.items(), 1):
        recorded = read(REVIEW / name / "F6.json")
        actual = fixture(BASELINE, "GHL0", name, review_pair(name))
        passed = (actual["run"]["exit"] == 0 and verdict == recorded["verdict"] == actual["verdict"]
                  and all(actual[key] == recorded[key] for key in ("rows", "diff_lines")))
        cases[name] = {"finding": f"R7-{index:02d}", "review_receipt": str(REVIEW / name / "F6.json"),
                       "expected_verdict": verdict, "actual": actual, "passed": passed}
    return receipt("GHL0_REPRO.json", {"cases": cases}, all(case["passed"] for case in cases.values()))


REVIEW_REFUSALS = {
    "splice1/continued": (1, "directive containing a line comment"),
    "splice1/split": (1, "directive containing a line comment"),
    "splice1/outside": (1, "directive containing a line comment"),
    "splice1/gnu": (1, "backslash-whitespace-LF splice"),
    "edges1/miss_block": (2, "directive containing a line comment"),
    "edges1/miss_str": (2, "directive containing a line comment"),
    "edges1/miss_char": (2, "directive containing a line comment"),
    "edges1/miss_raw": (2, "directive containing a line comment"),
    "matrix1/unclosed": (1, "unterminated block comment"),
    "matrix1/combining": (1, "non-ASCII"),
    "matrix1/dollar": (1, "dollar sign"),
    "edges1/gnu_space": (2, "backslash-whitespace-LF splice"),
    "edges1/combining": (1, "non-ASCII"),
    "edges1/dollar": (1, "dollar sign"),
    "edges1/raw_directive": (2, "directive containing a raw string literal"),
    "edges1/bom": (1, "UTF-8 byte order mark"),
}
SPLICE = bytes((92, 10))
FUNCTION = b"void axpy_(NDArray& param, NDArray& upd, size_t bytes, char mode) {\n"
GUARD = b'require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});\n'
COPY = b"cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);\n"
EXTRA_REFUSALS = {
    "cr": (b"// Windows line end\r\n", "CR byte"),
    "space_tab_lf": (b'"x\\ \t\n";\n', "backslash-whitespace-LF splice"),
    "line_comment": (b"// " + SPLICE + b"tail\n", "inside a line comment"),
    "block_comment": (b"/* " + SPLICE + b"tail */\n", "inside a block comment"),
    "string": (b'"x' + SPLICE + b'y";\n', "inside a string literal"),
    "character": (b"'" + SPLICE + b"x';\n", "inside a character literal"),
    "raw": (b'R"(x' + SPLICE + b'y)";\n', "inside a raw string literal"),
    "directive_comment_before": (b"#define X /* comment */ " + SPLICE + b"1\n", "directive containing a block comment"),
    "directive_comment_after": (b"#define X " + SPLICE + b"1 // comment\n", "directive containing a line comment"),
    "directive_raw_after": (b"#define X " + SPLICE + b'R"(x)"\n', "directive containing a raw string literal"),
    "directive_raw_split": (b"#define X R" + SPLICE + b'"(x)"\n', "directive containing a raw string literal"),
    "directive_string_splice": (b'#define X "a' + SPLICE + b'b"\n', "inside a string literal"),
    "outside_splice": (b"int " + SPLICE + b"x;\n", "outside a preprocessor directive"),
    "unclosed_block": (b"/* bad\n", "unterminated block comment"),
    "unclosed_string": (b'"bad\n', "unterminated string literal"),
    "unclosed_character": (b"'x\n", "unterminated character literal"),
    "unclosed_raw": (b'R"d(bad\n', "unterminated raw string literal"),
    "control_byte": (b"int\x0bx;\n", "non-printable byte"),
    "invalid_utf8": (b"int \xff;\n", "non-ASCII"),
    "ucn": (br"int name\u00E9;" + b"\n", "backslash not before LF"),
    "stray_backslash": (b"int x \\ 1;\n", "backslash not before LF"),
    **{f"trigraph_{i}": (b"??" + bytes([char]) + b"\n", "trigraph")
       for i, char in enumerate(b"=/'()!<>-", 1)},
    **{f"digraph_{i}": (token + b"\n", "digraph")
       for i, token in enumerate((b"<%", b"%>", b"<:", b":>", b"%:"), 1)},
}
CONTROLS = {
    "ordinary_directive": (b"#define NOTE(X) do { " + SPLICE + b'  if (X) throw Error("not supported"); '
                           + SPLICE + b"} while (0)\n"),
    "non_ascii_comment": "// café → λ $ ??= <: \\u03bb\n".encode(),
    "non_ascii_string": 'const auto note = "café → λ $ ??= <: \\u03bb";\n'.encode(),
    "raw_outside": b'const auto note = u8R"txt(" // /* $ ??= <: )txt";\n',
    "template_lesser_scope": b"Box<::ns::T> value;\n",
}


def constructed_pair(name, prefix=b"", guard=GUARD, copy=COPY, *, unchanged=False):
    pair = TMP / "fixtures" / name
    base_guard = guard if unchanged else b""
    write_source(pair, "base", prefix + FUNCTION + base_guard + copy + b"}\n")
    write_source(pair, "new", prefix + FUNCTION + guard + copy + b"}\n")
    return pair


def refusal_matches(case, line, reason):
    if case["run"]["exit"] != 0 or case["verdict"] != "FAIL" or len(case["rows"]) != 1:
        return False
    row = case["rows"][0]
    if (row["status"] != REFUSAL or row["site"] != f"{SOURCE}:{line}" or row["kind"] != "file"
            or reason not in row["reason"]):
        return False
    changed = case["sha256"]["base"] != case["sha256"]["new"]
    expected = [{"file": str(SOURCE), "function": "<file scope>", "line_number": line,
                 "class": REFUSAL, "reason": row["reason"]}] if changed else []
    return case["diff_lines"] == expected


def copy_matches(case, status):
    return (case["run"]["exit"] == 0 and case["verdict"] == ("PASS" if status == "guarded" else "FAIL")
            and len(case["rows"]) == 1 and case["rows"][0]["status"] == status
            and case["rows"][0]["site"] == f"{SOURCE}:3"
            and (status != "guarded" or case["rows"][0]["guard_line"] == 2))


def fixtures():
    cases = {}
    for name, (line, reason) in REVIEW_REFUSALS.items():
        result = fixture(FIXED, "GHL1", name, review_pair(name))
        cases[name] = {"actual": result, "expected": {"line": line, "reason_contains": reason, "class": REFUSAL},
                       "passed": refusal_matches(result, line, reason)}
    for name, (prefix, reason) in EXTRA_REFUSALS.items():
        name = f"subset/{name}"
        pair = constructed_pair(name, b"// preface\n" + prefix)
        result = fixture(FIXED, "GHL1", name, pair)
        cases[name] = {"actual": result, "expected": {"line": 2, "reason_contains": reason, "class": REFUSAL},
                       "passed": refusal_matches(result, 2, reason)}
    for name, status in (("edges1/mode_A", "FAIL_no_adjacent_guard"), ("edges1/mode_B", "guarded")):
        result = fixture(FIXED, "GHL1", name, review_pair(name))
        cases[name] = {"actual": result, "expected": {"line": 3, "class": status},
                       "passed": copy_matches(result, status)}
    condition_pairs = {
        "ordinary_string_parentheses": (br'x == "a)\\\"" ', br'x == "a)\\\"b" ', "FAIL_no_adjacent_guard"),
        "raw_parentheses": (b'x == R"d(x); /* )d"', b'x == R"d(x); /* )d"', "guarded"),
        "literal_whitespace": (b'x == "A B"', b'x == "AB"', "FAIL_no_adjacent_guard"),
        "condition_comments": (b"mode /* note */ == 'B'", b"mode=='B'/* other */", "guarded"),
    }
    for name, (guard_condition, copy_condition, status) in condition_pairs.items():
        unchanged = name == "raw_parentheses"
        name = f"conditions/{name}"
        pair = constructed_pair(name, guard=b"if (" + guard_condition + b") " + GUARD,
                                copy=b"if (" + copy_condition + b") " + COPY, unchanged=unchanged)
        result = fixture(FIXED, "GHL1", name, pair)
        cases[name] = {"actual": result, "expected": {"line": 3, "class": status},
                       "passed": copy_matches(result, status)}

    for name, prefix in CONTROLS.items():
        name = f"accept/{name}"
        pair = constructed_pair(name, prefix)
        before = fixture(BASELINE, "GHL1_baseline", name, pair)
        after = fixture(FIXED, "GHL1", name, pair)
        same = all(before[field] == after[field] for field in ("verdict", "rows", "diff_lines"))
        passed = before["run"]["exit"] == after["run"]["exit"] == 0 and same and after["verdict"] == "PASS"
        cases[name] = {"baseline": before, "actual": after, "same_rows_and_verdict": same, "passed": passed}
    return receipt("GHL1_ROWS.json", {"cases": cases}, all(case["passed"] for case in cases.values()))


def load_lint(path):
    spec = importlib.util.spec_from_file_location("eng8hf7_checked_lint", path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    return lint


def compare_diff_locations(lint, baseline, actual):
    recorded = read(Path("artifacts/eng8h_f6/GHK2_DIFF_LOCATIONS.json"))
    files = {}
    differences = []
    for rel, old in recorded["files"].items():
        before = Path(baseline["base_tree"]) / rel
        after = Path(baseline["tree"]) / rel
        raw_diff = run(["diff", "-U0", before if before.exists() else "/dev/null", after], timeout=20)
        observed = [list(pair) for pair in lint.added_lines_with_lines(raw_diff["stdout"])]
        expected = old["f6"]
        row_text = [row["line"] for row in actual["diff_lines"] if row["file"] == rel and "line" in row]
        equal = raw_diff["exit"] == 1 and observed == expected and row_text == [line[:200] for _, line in observed]
        files[rel] = {"equal": equal, "lines": observed, "expected_count": len(expected)}
        if not equal:
            for prior, current in itertools.zip_longest(expected, observed):
                if prior != current:
                    differences.append({"file": rel, "f6": prior, "f7": current})
    return {"rows": sum(len(info["lines"]) for info in files.values()), "files": files, "differences": differences,
            "equal": all(case["equal"] for case in files.values())}


def row_comparisons(baseline, actual, locations):
    result = {}
    for field in ("rows", "diff_lines"):
        differences = []
        offsets = {}
        for i, (old, new) in enumerate(itertools.zip_longest(baseline[field], actual[field]), 1):
            row = old or new
            if field == "rows":
                rel, line = row["site"].rsplit(":", 1)
                line = int(line)
            else:
                rel = row["file"]
                idx = offsets.get(rel, 0)
                offsets[rel] = idx + 1
                additions = locations[rel]["f6"] if rel in locations else []
                line = row.get("line_number", additions[idx][0] if idx < len(additions) else None)
            if old != new:
                source = Path(actual["tree"]) / rel
                content = source.read_bytes().decode(errors="surrogateescape").split("\n")
                differences.append({"ordinal": i, "file": rel, "line_number": line,
                                    "source_line": content[line - 1] if line and line <= len(content) else row.get("line"),
                                    "f6": old, "f7": new})
        result[field] = {"f6_count": len(baseline[field]), "f7_count": len(actual[field]),
                         "equal": not differences, "differences": differences}
    return result


def replay_f4(lint):
    prior = read(Path("artifacts/eng8h_f4/LINT_ROWS_H3.json"))
    parser, tree = {}, {}
    for name, case in prior["cases"].items():
        kind = case.get("kind")
        if kind:
            if kind == "added":
                observed = [list(pair) for pair in lint.added_lines_with_lines(case["diff_text"])]
            else:
                assert kind == "removed", kind
                observed = lint.removed_lines(case["diff_text"])
            verdict = "PASS" if observed == case["expected"] else "FAIL"
            parser[name] = {"f4_verdict": case["verdict"], "verdict": verdict, "observed": observed,
                            "same_rows": observed == case["observed"]}
        else:
            rows = lint.diff_lint(case["tree"], prior["base"])
            failures = [row for row in rows if row["class"].startswith("FAIL")]
            tree[name] = {"f4_verdict": case["verdict"], "verdict": "FAIL" if failures else "PASS",
                          "failures": failures, "same_failures": failures == case["failures"]}
    return parser, tree


def tree():
    previous = Path("artifacts/eng8h_f6/GH0_LINT_H3.json")
    baseline = read(previous)
    destination = ART / previous.name
    executed = cli(FIXED, baseline["tree"], baseline["base_tree"], destination)
    if executed["exit"] != 0:
        return receipt("GHL2_TREE.json", {"whole_tree": {"run": executed}}, False)
    actual = read(destination)
    locations = read(Path("artifacts/eng8h_f6/GHK2_DIFF_LOCATIONS.json"))["files"]
    rows = row_comparisons(baseline, actual, locations)
    data = {"whole_tree": {"run": executed, "f6_verdict": baseline["verdict"], "f7_verdict": actual["verdict"],
                           "f6_sha256": sha(previous), "f7_sha256": sha(destination), "rows": rows}}
    if actual["verdict"] != baseline["verdict"] or any(not item["equal"] for item in rows.values()):
        return receipt("GHL2_TREE.json", data, False)

    lint = load_lint(FIXED)
    diff_locations = compare_diff_locations(lint, baseline, actual)
    data["diff_locations"] = diff_locations
    if not diff_locations["equal"] or diff_locations["rows"] != 247:
        return receipt("GHL2_TREE.json", data, False)

    parser, cases = replay_f4(lint)
    data.update(f4_parser_cases=parser, f4_tree_cases=cases, pytest=[])
    if (len(parser) != 14 or len(cases) != 7
            or any(c["verdict"] != c["f4_verdict"] for c in [*parser.values(), *cases.values()])):
        return receipt("GHL2_TREE.json", data, False)

    pkg = "tensor_cuda/build-eng8h/H3/pkg"
    node = "tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded"
    for lane, visibility in (("99", "99"), ("empty", "")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visibility, "PYTHONPATH": pkg}
        command = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   "--basetemp", TMP / f"pytest_{lane}", node]
        executed = run(command, env=env, timeout=120)
        passed = executed["exit"] == 0 and bool(re.search(r"^1 passed\b", executed["stdout"], re.M))
        data["pytest"].append({**executed, "CUDA_VISIBLE_DEVICES": visibility, "PYTHONPATH": pkg, "passed": passed})
    return receipt("GHL2_TREE.json", data, all(lane["passed"] for lane in data["pytest"]))


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one mutation site for {before!r}")
    return text.replace(before, after, 1)


# DeMillo, Lipton and Sayward (1978), Hints on Test Data Selection: seeded defects. ENG8H-F7 supplies the targets.
def mutants():
    for name in ("GHL0_REPRO.json", "GHL1_ROWS.json", "GHL2_TREE.json"):
        if read(ART / name)["verdict"] != "PASS":
            raise ValueError(f"{name} must pass before GHL3")
    registration = read(ART / "MUTANTS.json")
    fixed = read(ART / "GHL1_ROWS.json")["cases"]
    source = FIXED.read_text()
    changes = {
        "mHL1": [(r'(?P<non_ascii>[^\x20-\x7e\t\n])|', "")],
        "mHL2": [('if directive_construct:', 'if directive_construct == "raw string literal":')],
        "mHL3": [(r'BAD_LINE_END = re.compile(r"\r|\\[ \t]+\n")', r'BAD_LINE_END = re.compile(r"\r")')],
        "mHL4": [("strip_if(stmt, condition_chars, s)", "strip_if(stmt)"),
                 ("strip_if(guard_text, condition_chars, gpos)", "strip_if(guard_text)")],
    }
    output = Path(registration["copy_root"])
    output.mkdir(exist_ok=False)
    cases = {}
    for spec in registration["mutants"]:
        mutant_id, case = spec["id"], spec["killing_case"]
        patched = source
        for old, new in changes[mutant_id]:
            patched = replace_once(patched, old, new)
        mutant = output / f"{mutant_id}.py"
        with mutant.open("x") as stream:
            stream.write(patched)
        result = fixture(mutant, "GHL3", case, TMP / "fixtures" / case)
        if mutant_id == "mHL4":
            survived = copy_matches(result, "FAIL_no_adjacent_guard")
        else:
            survived = refusal_matches(result, *REVIEW_REFUSALS[case])
        killed = fixed[case]["passed"] and result["run"]["exit"] == 0 and not survived
        cases[mutant_id] = {**spec, "path": str(mutant), "sha256": sha(mutant),
                            "fixed_passed": fixed[case]["passed"], "actual": result, "killed": killed}
    return receipt("MUTANT_RESULTS.json", {"cases": cases}, all(case["killed"] for case in cases.values()))


if __name__ == "__main__":
    sys.exit(0 if globals()[sys.argv[1]]() else 1)
