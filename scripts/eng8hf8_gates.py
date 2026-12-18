import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ART = Path("artifacts/eng8h_f8")
TMP = Path(os.environ["TMPDIR"])
BASELINE = Path("/tmp/eng8hf8_tmp/baseline.py")
FIXED = Path("scripts/eng8h_gh0_lint.py")
REVIEW = Path("/tmp/eng8hrev8_scratch")
SOURCE = Path("tensor_cuda/src/kernels.cu")
REFUSAL = "FAIL_lexical_refusal"
NO_HUNK = "FAIL_no_unified_diff"
NO_GUARD = "FAIL_no_adjacent_guard"
PRIMARY = (
    "edges/raw_gap", "boundary/macro_split", "boundary/bytes_after", "clauses/s_str",
    "clauses/intro", "clauses/hdr_dollar", "boundary/vt_dollar",
)
REVIEW_REFUSALS = {
    "edges/raw_gap": "literal prefix R",
    "boundary/macro_split": "not preceded by space or tab",
    "boundary/bytes_after": "form feed byte",
    "clauses/s_str": "not preceded by space or tab",
    "clauses/intro": "invalid preprocessor directive",
    "clauses/hdr_dollar": "comment opener in angle-bracket include header",
    "boundary/vt_dollar": "vertical tab byte",
    "edges/raw_comment": "literal prefix R",
    "clauses/s_char": "not preceded by space or tab",
    "edges/prefix": "not preceded by space or tab",
    "clauses/hash_join": "not preceded by space or tab",
    "clauses/pre_hash": "splice outside a preprocessor directive",
    "clauses/hdr_unicode": "comment opener in angle-bracket include header",
    "boundary/ff_dollar": "form feed byte",
}
FUNCTION = b"void axpy_(NDArray& param, NDArray& upd, size_t bytes, char mode) {\n"
GUARD = b'require_cuda_storage("axpy_", {{"param", &param}, {"upd", &upd}});\n'
COPY = b"cudaMemcpy(param.data_ptr(), upd.data_ptr(), bytes, cudaMemcpyDeviceToDevice);\n"
SPLICE = b"\\\n"
PREFIXES = ("R", "u8", "u", "U", "L", "u8R", "uR", "UR", "LR")
REFUSAL_PREFIXES = {
    "nul": (b"// NUL\0\n", "NUL byte"),
    "vt": (b"// VT\v\n", "vertical tab byte"),
    "ff": (b"// FF\f\n", "form feed byte"),
    "splice": (b"#define X hel" + SPLICE + b"lo\n", "not preceded by space or tab"),
    "invalid_directive": (b"  # \t+\n", "invalid preprocessor directive"),
    "header_line_open": (b"# include <sys//types.h>\n", "comment opener in angle-bracket include header"),
    "header_block_open": (b"# include /* spaces */ <sys/*types.h>\n", "comment opener in angle-bracket include header"),
    **{f"{directive}_{prefix}": (f"# {directive} /* spaces */ {prefix}\n".encode(), f"literal prefix {prefix}")
       for directive in ("define", "undef") for prefix in PREFIXES},
}
ORDINARY_MACRO = (b"#define NOTE(X) do { " + SPLICE + b'  if (X) throw Error("not supported"); '
                  + SPLICE + b"} while (0)\n")
CONTROL_PREFIXES = {
    "continued_define": b"#define NOTE(x) do { " + SPLICE + b"  work(x); " + SPLICE + b"} while (0)\n",
    "system_include": b"#include <sys/types.h>\n",
    "f7_ordinary_directive": ORDINARY_MACRO,
    "f7_non_ascii_comment": "// café → λ $ ??= <: \\u03bb\n".encode(),
    "f7_non_ascii_string": 'const auto note = "café → λ $ ??= <: \\u03bb";\n'.encode(),
    "f7_raw_outside": b'const auto note = u8R"txt(" // /* $ ??= <: )txt";\n',
    "f7_template_lesser_scope": b"Box<::ns::T> value;\n",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def receipt(name, data, passed):
    verdict = "PASS" if passed else "FAIL"
    write_json(ART / name, {"verdict": verdict, **data})
    print(verdict, ART / name, flush=True)
    return passed


def run(argv, *, env=None, seconds=90):
    result = subprocess.run(argv, env=env, capture_output=True, text=True, errors="surrogateescape", timeout=seconds)
    return {"argv": [str(arg) for arg in argv], "exit": result.returncode,
            "stdout": result.stdout, "stderr": result.stderr}


def cli(lint, root, base, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    return {**run([sys.executable, "-B", "-P", lint, root, base, target]), "receipt": str(target)}


def fixture(lint, suite, name, pair):
    base, root = pair / "base", pair / "new"
    command = cli(lint, root, base, TMP / "runs" / suite / f"{name}.json")
    actual = read(Path(command["receipt"])) if command["exit"] == 0 else {}
    return {
        "run": command,
        "sha256": {arm: sha(pair / arm / SOURCE) for arm in ("base", "new")},
        **{key: actual.get(key) for key in ("verdict", "rows", "diff_lines")},
    }


def write_pair(name, base, new):
    pair = TMP / "fixtures" / name
    for arm, data in (("base", base), ("new", new)):
        path = pair / arm / SOURCE
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return pair


def constructed_pair(name, prefix):
    return write_pair(name, prefix + FUNCTION + COPY + b"}\n", prefix + FUNCTION + GUARD + COPY + b"}\n")


# McKeeman (1998), Differential Testing for Software: compare paired results. ENG8H-REV8 supplies the source pairs.
def repro():
    cases = {}
    for index, name in enumerate(PRIMARY, 1):
        prior = REVIEW / name / "F7.json"
        recorded = read(prior)
        actual = fixture(BASELINE, "GHM0", name, REVIEW / name)
        passed = (actual["run"]["exit"] == 0 and recorded["verdict"] == actual["verdict"] == "PASS"
                  and all(actual[key] == recorded[key] for key in ("rows", "diff_lines")))
        cases[name] = {"finding": f"R8-{index:02d}", "review_receipt": str(prior), "actual": actual, "passed": passed}
    return receipt("GHM0_REPRO.json", {"baseline_sha256": sha(BASELINE), "cases": cases},
                   all(case["passed"] for case in cases.values()))


def check_refusal(name, pair, line, reason):
    actual = fixture(FIXED, "GHM1", name, pair)
    statement = {"site": f"{SOURCE}:{line}", "kind": "file", "status": REFUSAL, "reason": reason}
    diff = {"file": str(SOURCE), "function": "<file scope>", "line_number": line, "class": REFUSAL, "reason": reason}
    passed = actual["verdict"] == "FAIL" and actual["rows"] == [statement] and actual["diff_lines"] == [diff]
    return {"actual": actual, "expected_rows": [statement, diff], "passed": passed}


def check_control(name, pair):
    before = fixture(BASELINE, "GHM1_baseline", name, pair)
    after = fixture(FIXED, "GHM1", name, pair)
    same = all(before[field] == after[field] for field in ("verdict", "rows", "diff_lines"))
    passed = same and after["verdict"] == "PASS"
    return {"baseline": before, "actual": after, "same_complete_rows": same, "passed": passed}


def fixtures():
    cases = {}
    for name, reason in REVIEW_REFUSALS.items():
        cases[name] = check_refusal(name, REVIEW / name, 1, reason)
    for name, (prefix, reason) in REFUSAL_PREFIXES.items():
        name = f"clause/{name}"
        cases[name] = check_refusal(name, constructed_pair(name, b"// preface\n" + prefix), 2, reason)

    name = "clause/binary_diff"
    pair = write_pair(name, b"// binary base\0\n" + FUNCTION + COPY + b"}\n",
                      FUNCTION + GUARD + COPY + b"++bytes;\n}\n")
    actual = fixture(FIXED, "GHM1", name, pair)
    binary = run(["diff", "-U0", pair / "base" / SOURCE, pair / "new" / SOURCE])
    expected = {"file": str(SOURCE), "function": "<file scope>", "class": NO_HUNK}
    cases[name] = {"actual": actual, "diff": binary, "expected_diff_row": expected,
                   "passed": (binary["exit"] == 1 and "Binary files " in binary["stdout"]
                              and actual["verdict"] == "FAIL" and actual["diff_lines"] == [expected])}

    for name, before, between, call_line in (
        ("directive/if_else", b"#if USE_FIRST\n", b"#else\n", 5),
        ("directive/before_ifdef", b"", b"#ifdef USE_COPY\n", 4),
    ):
        base = FUNCTION + before + between + COPY + b"#endif\n}\n"
        new = FUNCTION + before + GUARD + between + COPY + b"#endif\n}\n"
        pair = write_pair(name, base, new)
        actual = fixture(FIXED, "GHM1", name, pair)
        passed = actual["verdict"] == "FAIL" and any(
            row["status"] == NO_GUARD and row["site"] == f"{SOURCE}:{call_line}" for row in actual["rows"])
        cases[name] = {"actual": actual, "expected_class": NO_GUARD, "line": call_line, "passed": passed}

    name = "accept/same_if_branch"
    start = FUNCTION + b"#if USE_COPY\n(void)mode;\n"
    end = COPY + b"#endif\n}\n"
    cases[name] = check_control(name, write_pair(name, start + end, start + GUARD + end))
    for name, prefix in CONTROL_PREFIXES.items():
        name = f"accept/{name}"
        cases[name] = check_control(name, constructed_pair(name, prefix))
    return receipt("GHM1_ROWS.json", {"cases": cases}, all(case["passed"] for case in cases.values()))


if __name__ == "__main__":
    sys.exit(0 if {"repro": repro, "fixtures": fixtures}[sys.argv[1]]() else 1)
