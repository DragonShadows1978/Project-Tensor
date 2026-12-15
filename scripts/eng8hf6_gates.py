import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ART = Path("artifacts/eng8h_f6")
F4 = Path("artifacts/eng8h_f4")
F5 = Path("artifacts/eng8h_f5")
TMP = Path(os.environ["TMPDIR"])
REFERENCE = Path("/tmp/eng8hf6_scratch/lint_f8968f372.py")
FIXED = Path("scripts/eng8h_gh0_lint.py")
SOURCE = Path("tensor_cuda/src/kernels.cu")
HEADER = Path("tensor_cuda/include/tc/example.h")
NODE = "tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded"
PKG = "tensor_cuda/build-eng8h/H3/pkg"
REFUSAL = "FAIL_lexical_refusal"
GUARD = b'  require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});'
COPY = b'  cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);'
FUNCTION = b'void axpy_(NDArray& param, NDArray& upd, size_t bytes) {\n'
REVIEWS = {
    "R6-01": ("rev6", "scope_cr", "PASS", 2),
    "R6-02": ("rev6", "bare_call", "PASS", 2),
    "R6-03": ("rev6", "comment_crlf", "PASS", 1),
    "R6-04": ("rev6", "chain_crlf", "FAIL", 1),
    "REV5": ("rev5", "cr", "FAIL", 2),
}
LITERALS = {
    "ordinary_slashes": b'"//"',
    "raw_quote_slashes": b'R"doc(" // raw)doc"',
    "character_quote": b"""'"'""",
}
EXTRA_LITERALS = {f"raw_{prefix.decode()}": prefix + LITERALS["raw_quote_slashes"]
                  for prefix in (b"u8", b"u", b"U", b"L")}
EXTRA_LITERALS.update(escaped_string=br'"\"/*//"', escaped_character=br"'\''")
SPLICE = b"\\" + b"\n"
REFUSED_CASES = {
    "comment_splice": ("backslash-LF splice outside a preprocessor directive", 2),
    "unterminated_string": ("unterminated string literal", 2),
    "unterminated_block": ("unterminated block comment", 2),
    "unterminated_character": ("unterminated character literal", 2),
    "unterminated_raw": ("unterminated raw string literal", 2),
    "unchanged_cr": ("CR byte", 2),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def receipt(name, data, passed):
    verdict = "PASS" if passed else "FAIL"
    with (ART / name).open("x") as stream:
        json.dump({"verdict": verdict, **data}, stream, indent=2)
        stream.write("\n")
    print(verdict, ART / name, flush=True)
    return passed


def load_lint(path):
    spec = importlib.util.spec_from_file_location("eng8hf6_checked_lint", path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    return lint


def review_dir(key):
    review, name, _, _ = REVIEWS[key]
    return Path(f"/tmp/eng8h{review}_scratch") / name


def fixture_dir(key):
    return TMP / "fixtures" / key


def write_source(root, arm, rel, data):
    path = root / arm / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def prepare():
    for key in REVIEWS:
        for arm in ("base", "new"):
            write_source(fixture_dir(key), arm, SOURCE, (review_dir(key) / arm / SOURCE).read_bytes())

    def pair(key, data, rel=SOURCE, base=None):
        write_source(fixture_dir(key), "base", rel, data if base is None else base)
        write_source(fixture_dir(key), "new", rel, data)

    for name, literal in (LITERALS | EXTRA_LITERALS).items():
        for key, marker in ((name, literal), (name + "_spaces", b" " * len(literal))):
            pair(key, FUNCTION + b"  (void)(" + marker + b");" + GUARD + COPY + b"\n}\n")
    pair("comment_splice", FUNCTION + b"  // before guard " + SPLICE + GUARD + b"\n" + COPY + b"\n}\n")
    pair("continued_define", b"#define THREE() " + SPLICE + b"  one(); " + SPLICE + b"  two();\n"
         + FUNCTION + GUARD + b"\n" + COPY + b"\n}\n")
    pair("unterminated_string", FUNCTION + b'  "open\n}\n')
    pair("unterminated_block", FUNCTION + b"  /* open\n}\n")
    pair("unterminated_character", FUNCTION + b"  'x\n}\n")
    pair("unterminated_raw", FUNCTION + b'  u8R"doc(open\n}\n')
    pair("unchanged_cr", FUNCTION + b"  // CR\r here\n}\n")
    pair("header_only", b"// header\n/* open\n", HEADER, b"// header\n")


def cli(lint, old, new, destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-B", "-P", str(lint), str(new), str(old), str(destination)]
    run = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    return {"argv": cmd, "exit": run.returncode, "stdout": run.stdout, "stderr": run.stderr,
            "receipt": str(destination)}


def fixture(lint, suite, key):
    root = fixture_dir(key)
    rel = HEADER if key == "header_only" else SOURCE
    paths = [root / arm / rel for arm in ("base", "new")]
    raw_diff = subprocess.run(["diff", "-U0", *paths], capture_output=True, timeout=10)
    if raw_diff.returncode not in (0, 1):
        raw_diff.check_returncode()
    run = cli(lint, root / "base", root / "new", TMP / "runs" / suite / (key + ".json"))
    data = read(Path(run["receipt"]))
    return {"exit": run["exit"], "receipt": run["receipt"], "sha256": {str(p): sha(p) for p in paths},
            "gnu_diff": raw_diff.stdout.decode(), "verdict": data["verdict"],
            "statements": data["rows"], "diff_rows": data["diff_lines"], "failures": data["failures"]}


def literal_names(cases):
    return [key for name in cases for key in (name, name + "_spaces")]


def reproduce():
    prepare()
    cases = {key: fixture(REFERENCE, "GHK0", key)
             for key in [*REVIEWS, *literal_names(LITERALS), "continued_define"]}
    checks = {"live_matches_reference": sha(REFERENCE) == sha(FIXED)}
    for key in REVIEWS:
        case = cases[key]
        checks[key] = case["exit"] == 0 and case["verdict"] == REVIEWS[key][2]
        if key != "REV5":
            review = read(review_dir(key) / "F5.json")
            checks[key] &= all((case["verdict"] == review["verdict"], case["statements"] == review["rows"],
                                case["diff_rows"] == review["diff_lines"], case["failures"] == review["failures"]))
    return receipt("GHK0_REPRO.json", {"reference": "f8968f372", "sha256": sha(REFERENCE),
                                     "checks": checks, "cases": cases}, all(checks.values()))


def refuses(case, construct, line, expected_paths, rel=SOURCE):
    statements = [r for r in case["statements"] if r["status"] == REFUSAL]
    diff_rows = [r for r in case["diff_rows"] if r["class"] == REFUSAL]
    actual_paths = {name for name, rows in (("statement", statements), ("diff", diff_rows)) if rows}
    return (case["exit"] == 0 and case["verdict"] == "FAIL" and actual_paths == set(expected_paths)
            and all(r["site"] == f"{rel}:{line}" and r["reason"] == construct for r in statements)
            and all(r["file"] == str(rel) and r["line_number"] == line and r["reason"] == construct
                    for r in diff_rows))


def has_copy_parity(actual, spaces):
    rows = actual["statements"]
    return (actual["exit"] == spaces["exit"] == 0 and actual["verdict"] == spaces["verdict"] == "PASS"
            and len(rows) == 1 and rows[0]["kind"] == "copy" and rows[0]["status"] == "guarded"
            and rows == spaces["statements"])


def check_fixtures():
    literals = LITERALS | EXTRA_LITERALS
    cases = {key: fixture(FIXED, "GHK1", key)
             for key in [*REVIEWS, *literal_names(literals), *REFUSED_CASES, "continued_define", "header_only"]}
    checks = {key: refuses(cases[key], "CR byte", details[3], ("statement", "diff"))
              for key, details in REVIEWS.items()}
    for key in literals:
        checks[key] = has_copy_parity(cases[key], cases[key + "_spaces"])
    for key, (construct, line) in REFUSED_CASES.items():
        checks[key] = refuses(cases[key], construct, line, ("statement",))
    checks["header_only"] = refuses(cases["header_only"], "unterminated block comment", 2, ("diff",), HEADER)
    baseline = read(ART / "GHK0_REPRO.json")["cases"]["continued_define"]
    define = cases["continued_define"]
    checks["continued_define"] = (define["exit"] == 0 and define["verdict"] == baseline["verdict"] == "PASS"
                                  and not define["failures"] and define["statements"] == baseline["statements"]
                                  and define["diff_rows"] == baseline["diff_rows"])
    lint = load_lint(FIXED)
    source = '/* a\nb */ u8R"tag(a\nb)tag" \'"\' 1\'000 // tail'
    expected = '    \n     u8R"     \n     " \' \' 1\'000        '
    masked = lint.strip(source)
    checks["mask_offsets"] = masked == expected
    return receipt("GHK1_ROWS.json", {"checks": checks, "cases": cases,
                                      "mask_offsets": {"input": source, "expected": expected, "actual": masked}},
                   all(checks.values()))


def source_line(root, row, ordinal):
    if "site" in row:
        rel, _, number = row["site"].rpartition(":")
        line = int(number)
    elif "file" in row:
        rel = row["file"]
        line = row.get("line_number")
        if line is None:
            path = Path(root) / rel
            candidates = [(i, text) for i, text in enumerate(path.read_bytes().decode().split("\n"), 1)
                          if text.startswith(row.get("line", "\0"))]
            return {"ordinal": ordinal, "file": rel, "source_candidates": candidates, "row": row}
    else:
        return {"ordinal": ordinal, "row": row}
    lines = (Path(root) / rel).read_bytes().decode().split("\n")
    return {"ordinal": ordinal, "file": rel, "line_number": line, "source_line": lines[line - 1], "row": row}


def replay_f4():
    lint = load_lint(FIXED)
    prior = read(F4 / "LINT_ROWS_H3.json")
    parser, tree = {}, {}
    for name, case in prior["cases"].items():
        if "kind" in case:
            if case["kind"] == "added":
                observed = [list(row) for row in lint.added_lines_with_lines(case["diff_text"])]
            else:
                assert case["kind"] == "removed", case["kind"]
                observed = lint.removed_lines(case["diff_text"])
            verdict = "PASS" if observed == case["expected"] else "FAIL"
            parser[name] = {"verdict": verdict, "f4_verdict": case["verdict"], "observed": observed,
                            "same_rows": observed == case["observed"]}
        else:
            rows = lint.diff_lint(case["tree"], prior["base"])
            failures = [r for r in rows if r["class"].startswith("FAIL")]
            tree[name] = {"tree": case["tree"], "verdict": "FAIL" if failures else "PASS",
                          "f4_verdict": case["verdict"], "failures": failures,
                          "same_failures": failures == case["failures"]}
    return parser, tree


def check_h3():
    prior = read(F5 / "GH0_LINT_H3.json")
    destination = ART / "GH0_LINT_H3.json"
    run = cli(FIXED, prior["base_tree"], prior["tree"], destination)
    actual = read(destination)
    comparisons = {}
    for key in ("rows", "diff_lines"):
        diffs = []
        for i, (before, after) in enumerate(itertools.zip_longest(prior[key], actual[key]), 1):
            if before != after:
                diffs.append({"f5": source_line(prior["tree"], before, i) if before else None,
                              "f6": source_line(prior["tree"], after, i) if after else None})
        comparisons[key] = {"f5_count": len(prior[key]), "f6_count": len(actual[key]),
                            "equal": not diffs, "differences": diffs}
    data = {"whole_tree": {"run": run, "f5_verdict": prior["verdict"], "f6_verdict": actual["verdict"],
                           "comparisons": comparisons, "f5_receipt_sha256": sha(F5 / destination.name),
                           "f6_receipt_sha256": sha(destination)}}
    if (run["exit"] != 0 or prior["verdict"] != actual["verdict"]
            or any(not c["equal"] for c in comparisons.values())):
        return receipt("GHK2_TREE.json", data, False)

    parser, tree = replay_f4()
    data.update(f4_parser_cases=parser, f4_tree_cases=tree, pytest=[])
    replay_passed = (len(parser) == 14 and len(tree) == 7
                     and all(c["verdict"] == c["f4_verdict"] for c in [*parser.values(), *tree.values()]))
    if not replay_passed:
        return receipt("GHK2_TREE.json", data, False)

    for lane, visible in (("99", "99"), ("empty", "")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible, "PYTHONPATH": PKG}
        cmd = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--basetemp", str(TMP / f"pytest_{lane}"), NODE]
        run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        data["pytest"].append({"argv": cmd, "CUDA_VISIBLE_DEVICES": visible, "PYTHONPATH": PKG,
                               "exit": run.returncode, "stdout": run.stdout, "stderr": run.stderr,
                               "passed": run.returncode == 0 and bool(re.search(r"^1 passed\b", run.stdout, re.M))})
    return receipt("GHK2_TREE.json", data, all(run["passed"] for run in data["pytest"]))


def check_diff_locations():
    old = read(F5 / "GH0_LINT_H3.json")
    new = read(ART / "GH0_LINT_H3.json")
    before, after = load_lint(REFERENCE), load_lint(FIXED)
    files = dict.fromkeys(row["file"] for row in old["diff_lines"])
    cases = {}
    for rel in files:
        base = Path(old["base_tree"]) / rel
        source = Path(old["tree"]) / rel
        diff = subprocess.run(["diff", "-U0", base if base.exists() else "/dev/null", source],
                              capture_output=True, timeout=10)
        if diff.returncode != 1:
            raise RuntimeError(f"Expected a changed file at {source}: diff exit {diff.returncode}")
        text = diff.stdout.decode()
        old_added = before.added_lines_with_lines(text)
        new_added = after.added_lines_with_lines(text)
        old_rows = [r for r in old["diff_lines"] if r["file"] == rel]
        new_rows = [r for r in new["diff_lines"] if r["file"] == rel]
        cases[rel] = {
            "f5": old_added,
            "f6": new_added,
            "equal": (old_added == new_added and old_rows == new_rows
                      and [r.get("line") for r in old_rows] == [line[:200] for _, line in old_added]),
        }
    return receipt("GHK2_DIFF_LOCATIONS.json", {"files": cases, "rows": len(old["diff_lines"])},
                   bool(cases) and all(case["equal"] for case in cases.values()))


def replace_once(text, original, replacement):
    if text.count(original) != 1:
        raise ValueError(f"Expected one mutation site: {original!r}")
    return text.replace(original, replacement, 1)


def check_mutants():
    for gate in ("GHK0_REPRO.json", "GHK1_ROWS.json", "GHK2_TREE.json", "GHK2_DIFF_LOCATIONS.json"):
        if read(ART / gate)["verdict"] != "PASS":
            raise ValueError(f"{gate} must pass before GHK3")
    registered = read(ART / "MUTANTS.json")
    fixed = read(ART / "GHK1_ROWS.json")["cases"]
    source = FIXED.read_text()
    raw_start = source.index('        elif kind == "raw":')
    quote_start = source.index('        elif kind == "quote":', raw_start)
    other_start = source.index("        elif not head.isspace():", quote_start)
    ordinary = source[quote_start:other_start].replace("quoted_end(text, pos)", "quoted_end(text, token.end() - 1)")
    ordinary = ordinary.replace('kind == "quote"', 'kind in ("raw", "quote")')
    ordinary = ordinary.replace("if head ==", "if head[-1] ==")
    mutations = {
        "mHK1": ("R6-01", replace_once(source, 'raise LexicalRefusal("CR byte", line)', "continue")),
        "mHK2": ("comment_splice", replace_once(
            source, 'raise LexicalRefusal("backslash-LF splice outside a preprocessor directive", line)', "pass")),
        "mHK3": ("ordinary_slashes", replace_once(
            source, "def strip(text):\n", "def strip(text):\n"
            + r'    text = re.sub(r"//[^\n]*", lambda m: " " * len(m[0]), text)' + "\n")),
        "mHK4": ("raw_quote_slashes", source[:raw_start] + ordinary + source[other_start:]),
    }
    results = []
    for spec in registered["mutants"]:
        name = spec["id"]
        key, code = mutations[name]
        path = Path(registered["copy_root"]) / name / FIXED.name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(code)
        actual = fixture(path, name, key)
        counterpart = fixed.get(key + "_spaces")
        if counterpart is not None:
            killed = has_copy_parity(fixed[key], counterpart) and not has_copy_parity(actual, counterpart)
        else:
            construct = "CR byte" if name == "mHK1" else REFUSED_CASES[key][0]
            killed = (any(r.get("reason") == construct for r in fixed[key]["failures"])
                      and all(r.get("reason") != construct for r in actual["failures"]))
            if name == "mHK1":
                killed &= actual["verdict"] == "PASS"
        results.append({**spec, "copy": str(path), "sha256": sha(path), "case": key,
                        "result": "KILLED" if actual["exit"] == 0 and killed else "SURVIVED",
                        "fixed": fixed[key], "observed": actual, "space_counterpart": counterpart})
    return receipt("MUTANT_RESULTS.json", {"results": results}, all(r["result"] == "KILLED" for r in results))


if __name__ == "__main__":
    gates = {"repro": reproduce, "fixtures": check_fixtures, "h3": check_h3,
             "diff-locations": check_diff_locations, "mutants": check_mutants}
    sys.exit(0 if gates[sys.argv[1]]() else 1)
