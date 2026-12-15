import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ART = Path("artifacts/eng8h_f5")
F4 = Path("artifacts/eng8h_f4")
SCRATCH = Path(os.environ["TMPDIR"])
REVIEW = Path("/tmp/eng8hrev5_scratch")
BASELINE = SCRATCH / "lint_7e04bb67e.py"
FIXED = Path("scripts/eng8h_gh0_lint.py")
MUTANT = Path("/tmp/eng8hf5_mut/eng8h_gh0_lint.py")
REFERENCE = "7e04bb67ebd70ad76221ac711295c16c746bffe2"
KERNELS = Path("tensor_cuda/src/kernels.cu")
STATEMENT = Path("tensor_cuda/src/statement.cu")
CONDITIONAL = "  if (other.numel() > 0)"
NODE = "tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded"
STATEMENT_CALL = b"  cudaMemcpy(dst.data_ptr(), src.data_ptr(), n, cudaMemcpyDeviceToDevice);\n"


def load_lint(path):
    spec = importlib.util.spec_from_file_location("eng8hf5_checked_lint", path)
    lint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint)
    return lint


def read_json(path):
    return json.loads(path.read_text())


def receipt(name, data, verdict):
    destination = ART / name
    with destination.open("x") as stream:
        json.dump({"verdict": "PASS" if verdict else "FAIL", **data}, stream, indent=2)
        stream.write("\n")
    print(f"{'PASS' if verdict else 'FAIL'} {destination}", flush=True)
    return verdict


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diff_text(old, new):
    result = subprocess.run(["diff", "-U0", str(old), str(new)], capture_output=True, timeout=10)
    if result.returncode != 1:
        raise RuntimeError(f"Expected one diff, got exit {result.returncode}: {result.stderr!r}")
    return result.stdout.decode()


def put_fixture(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def fixture(lint, root):
    old, new = root / "base", root / "new"
    raw_diff = diff_text(old / KERNELS, new / KERNELS)
    rows = lint.diff_lint(new, old)
    return {
        "fixture": str(root),
        "sha256": {str(p): sha256(p) for p in (old / KERNELS, new / KERNELS)},
        "gnu_diff": raw_diff,
        "gnu_diff_added": lint.added_lines_with_lines(raw_diff),
        "rows": rows,
        "failures": [r for r in rows if r["class"].startswith("FAIL")],
    }


def rejects_conditional(case):
    return case["failures"] == [
        {"file": str(KERNELS), "function": "other_op", "line": CONDITIONAL, "class": "FAIL_unclassified"}
    ]


def statement_case(lint, name):
    root = SCRATCH / "statement_r1" / name
    old, new = root / "base", root / "new"
    raw_diff = diff_text(old / STATEMENT, new / STATEMENT)
    lines = re.findall(r"^@@ -\d+,0 \+(\d+) @@\n\+  cudaMemcpy\(", raw_diff, flags=re.M)
    return {"fixture": str(root), "gnu_diff": raw_diff,
            "gnu_diff_call_lines": [int(line) for line in lines],
            "rows": lint.lint_file(new, str(STATEMENT))}


def statement_line_matches(case):
    lines = case["gnu_diff_call_lines"]
    rows = case["rows"]
    return (
        lines == [3] and len(rows) == 1 and rows[0]["kind"] == "copy"
        and rows[0]["site"] == f"{STATEMENT}:3" and rows[0]["statement_line"] == 3
    )


def reproduce():
    lint = load_lint(BASELINE)
    cases = {name: fixture(lint, REVIEW / name) for name in ("cr", "space", "ff")}
    for name, comment in (("lf", b"  // before call\n"), ("cr", b"  // before\r call\n")):
        root = SCRATCH / "statement_r1" / name
        prefix = b"void statement_control() {\n" + comment
        put_fixture(root / "base" / STATEMENT, prefix + b"}\n")
        put_fixture(root / "new" / STATEMENT, prefix + STATEMENT_CALL + b"}\n")
    bare = cases["cr"]
    source_matches = FIXED.read_bytes() == BASELINE.read_bytes()
    actual = [r["class"] for r in bare["rows"]]
    return receipt("GHJ0_REPRO.json", {
        "reference": REFERENCE,
        "sha256": sha256(BASELINE),
        "worktree_matches_reference": source_matches,
        "fixture_cases": cases,
        "statement_cases": {name: statement_case(lint, name) for name in ("lf", "cr")},
    }, source_matches and not bare["failures"] and [n for n, _ in bare["gnu_diff_added"]] == [2, 5]
        and actual == ["tagged_guard_statement", "allowed_ENG8H-F1_R-HF2_hoist_condition"])


def row_fields(rows, crlf=False):
    return [
        (r.get("function"), r["class"], r["line"].removesuffix("\r") if crlf else r["line"])
        for r in rows
    ]


def check_fixtures():
    lint = load_lint(FIXED)
    before = read_json(ART / "GHJ0_REPRO.json")
    cases = {name: fixture(lint, REVIEW / name) for name in ("cr", "space", "ff")}
    checks = {"bare_cr_rejects_other_op": rejects_conditional(cases["cr"])}
    for name in ("space", "ff"):
        checks[f"{name}_equals_reference_and_rejects_other_op"] = (
            row_fields(cases[name]["rows"]) == row_fields(before["fixture_cases"][name]["rows"])
            and rejects_conditional(cases[name])
        )
    for name in ("cr", "space"):
        crlf_root = SCRATCH / f"{name}_crlf"
        for arm in ("base", "new"):
            data = (REVIEW / name / arm / KERNELS).read_bytes()
            put_fixture(crlf_root / arm / KERNELS, data.replace(b"\n", b"\r\n"))
        pair = fixture(lint, crlf_root)
        cases[f"{name}_crlf"] = pair
        lf = cases[name]
        checks[f"{name}_crlf_maps_same_additions"] = (
            len(lf["rows"]) == len(pair["rows"]) == 2
            and all(r["line"].endswith("\r") for r in pair["rows"])
            and [(n, t.removesuffix("\r")) for n, t in pair["gnu_diff_added"]] == lf["gnu_diff_added"]
            and row_fields(pair["rows"], crlf=True) == row_fields(lf["rows"])
        )
    statements = {name: statement_case(lint, name) for name in ("lf", "cr")}
    checks["statement_cr_agrees_with_gnu_diff"] = statement_line_matches(statements["cr"])
    checks["statement_lf_equals_reference"] = (
        statement_line_matches(statements["lf"])
        and statements["lf"]["rows"] == before["statement_cases"]["lf"]["rows"]
    )
    return receipt("GHJ1_ROWS.json", {"checks": checks, "fixture_cases": cases, "statement_cases": statements},
                   all(checks.values()))


def replay_f4(lint):
    prior = read_json(F4 / "LINT_ROWS_H3.json")
    parser, tree = {}, {}
    for name, case in prior["cases"].items():
        expected = case["verdict"]
        if "kind" in case:
            if case["kind"] == "added":
                observed = [list(row) for row in lint.added_lines_with_lines(case["diff_text"])]
            elif case["kind"] == "removed":
                observed = lint.removed_lines(case["diff_text"])
            else:
                raise ValueError(case["kind"])
            verdict = "PASS" if observed == case["expected"] else "FAIL"
            parser[name] = {"verdict": verdict, "f4_verdict": expected, "observed": observed,
                            "f4_observed": case["observed"], "same_rows": observed == case["observed"]}
        else:
            rows = lint.diff_lint(case["tree"], prior["base"])
            failures = [r for r in rows if r["class"].startswith("FAIL")]
            tree[name] = {"tree": case["tree"], "verdict": "FAIL" if failures else "PASS",
                          "f4_verdict": expected, "failures": failures,
                          "same_failures": failures == case["failures"],
                          "same_classes": sorted({r["class"] for r in rows}) == case["classes"]}
    return parser, tree


def check_h3():
    lint = load_lint(FIXED)
    old = read_json(F4 / "GH0_LINT_H3.json")
    raw_receipt = ART / "GH0_LINT_H3.json"
    if raw_receipt.exists():
        raise FileExistsError(raw_receipt)
    cli = [sys.executable, "-B", "-P", str(FIXED), old["tree"], old["base_tree"], str(raw_receipt)]
    process = subprocess.run(cli, capture_output=True, text=True, timeout=90)
    new = read_json(raw_receipt)

    def diff_fields(data):
        return [(r["file"], r.get("function"), r["class"], r.get("line", r.get("removed")))
                for r in data["diff_lines"]]

    parser, tree = replay_f4(lint)
    pytest_runs = []
    for lane, visible in (("99", "99"), ("empty", "")):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible, "PYTHONPATH": "tensor_cuda/build-eng8h/H3/pkg"}
        cmd = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--basetemp", str(SCRATCH / f"pytest_{lane}"), NODE]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        pytest_runs.append({
            "argv": cmd, "CUDA_VISIBLE_DEVICES": visible, "PYTHONPATH": env["PYTHONPATH"],
            "exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
            "passed": result.returncode == 0 and bool(re.search(r"^1 passed\b", result.stdout, flags=re.M)),
        })
    whole_tree = {
        "argv": cli, "exit": process.returncode, "stdout": process.stdout, "stderr": process.stderr,
        "f4_verdict": old["verdict"], "f5_verdict": new["verdict"],
        "same_diff_rows": diff_fields(new) == diff_fields(old),
        "same_statement_rows": new["rows"] == old["rows"],
        "same_receipt": new == old,
        "diff_rows": len(new["diff_lines"]), "statement_rows": len(new["rows"]),
    }
    passed = (
        process.returncode == 0 and new["verdict"] == old["verdict"] == "PASS"
        and whole_tree["same_diff_rows"] and whole_tree["same_statement_rows"]
        and len(parser) == 14 and len(tree) == 7
        and all(c["verdict"] == c["f4_verdict"] for c in [*parser.values(), *tree.values()])
        and all(run["passed"] for run in pytest_runs)
    )
    return receipt("GHJ2_TREE.json", {"whole_tree": whole_tree,
                                     "f4_parser_cases": parser, "f4_tree_cases": tree,
                                     "pytest": pytest_runs}, passed)


def check_mutant():
    registry = read_json(ART / "MUTANTS.json")
    before = BASELINE.read_bytes().splitlines(keepends=True)
    lines = FIXED.read_bytes().splitlines(keepends=True)
    if [i for i, (old, new) in enumerate(zip(before, lines, strict=True)) if old != new] != [201, 405]:
        raise ValueError("Expected only R-HJ1 source-read changes")
    lines[405] = before[405]
    put_fixture(MUTANT, b"".join(lines))
    mutant = fixture(load_lint(MUTANT), REVIEW / "cr")
    fixed = read_json(ART / "GHJ1_ROWS.json")["fixture_cases"]["cr"]
    killed = rejects_conditional(fixed) and not rejects_conditional(mutant) and not mutant["failures"]
    return receipt("MUTANT_RESULTS.json", {"mutant": registry["mutants"][0], "sha256": sha256(MUTANT),
                                           "result": "KILLED" if killed else "SURVIVED",
                                           "fixed": fixed, "observed": mutant}, killed)


if __name__ == "__main__":
    gates = {"repro": reproduce, "fixtures": check_fixtures, "h3": check_h3, "mutant": check_mutant}
    sys.exit(0 if gates[sys.argv[1]]() else 1)
