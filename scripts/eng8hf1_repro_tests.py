"""ENG8H-F1 GHF0 reproductions of the lab and test findings H09-H12, and (with --check) the strictness rows that
GHF9's mHF7 / mHF8 are killed by.

Usage (worktree root): python3 -B -P scripts/eng8hf1_repro_tests.py <tests dir> <out.json> [--lint-table GH0_LINT.json
    --source-rev <git rev>]

- H10 / R-HF7: test_bwdf2_fixes.py's verdict() (taken from <tests dir> by its source, executed without importing the
  engine) on a constructed spurious-refusal record for a 'preflight' row whose test ID is not registered in
  artifacts/eng8h/INTENDED_CHANGES.json. The finding reproduces when that record is accepted (verdict None).
- H11 / R-HF8: test_eng6_operand_contracts.py's _guard_at_b_step() / the rebased comparison on a constructed late
  refusal (cuda_calls equal to Build B's recorded count) and on a record without a count; reproduces when accepted.
- H12: artifacts/eng8h/GH_CPU_GATES.json's GH4 rows include no scale_ row.
- H09: each guarded row of a GH0 lint table checked against the source at --source-rev: the recorded guard line must
  hold a require_cuda_storage call and no other guard call may sit between it and the statement.

Prior art: extracting a function by its source (Python's ast module) to run it without its module's imports; no other
prior art known to me.
"""
import ast
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["test_bwdf2_fixes.py", "test_bwdf3_fixes.py", "test_bwdf4_hardening.py", "test_bwdf1_copy_ops.py"]
TEST_OF = {"test_bwdf2_fixes.py": "test_cpu_k1_row", "test_bwdf3_fixes.py": "test_cpu_p1_row",
           "test_bwdf4_hardening.py": "test_cpu_g1_row"}


def functions(path, names, extra_globals=None):
    tree = ast.parse(open(path).read())
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and (
        (isinstance(n, ast.FunctionDef) and n.name in names) or
        (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)))]
    g = {"re": re, "__name__": "eng8hf1_extract"}
    g.update(extra_globals or {})
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), g)
    return g


def preflight_rows(tests):
    out = []
    for f in FILES:
        src = open(os.path.join(tests, f)).read()
        for m in re.finditer(r'\(\s*"([^"]+)",\s*"[^"]*",\s*"preflight"', src):
            out.append((f, m.group(1)))
    return out


def main():
    tests, dest = os.path.abspath(sys.argv[1]), sys.argv[2]
    res = {"tests_dir": tests}
    reg = json.load(open(os.path.join(ROOT, "artifacts/eng8h/INTENDED_CHANGES.json")))
    registered = set(reg["changes"][0]["ids_affected_on_E"])
    pre = preflight_rows(tests)
    rids = [r for _, r in pre]
    res["preflight_rows"] = [{"file": f, "rid": r,
                              "registered": any(i.endswith(f"[{r}]") and f in i for i in registered)} for f, r in pre]
    res["preflight_rid_duplicates"] = sorted({r for r in rids if rids.count(r) > 1})
    g = functions(os.path.join(tests, "test_bwdf2_fixes.py"), {"verdict", "REBASED_ROWS"})
    verdict = g["verdict"]
    unreg = [x for x in res["preflight_rows"] if not x["registered"]]
    h10 = []
    for x in unreg:
        src = open(os.path.join(tests, x["file"])).read()
        m = re.search(r'\(\s*"' + re.escape(x["rid"]) + r'",\s*"[^"]*",\s*"preflight",\s*(?:"(?:[^"\\]|\\.)*",\s*){2}\[\s*"([^"]+)"',
                      src)
        if not m:
            continue
        want = m.group(1)
        op = want[len("CUDA error at "):] if want.startswith("CUDA error at ") else want
        row = (x["rid"], "", "preflight", "", "", [want], {}, None)
        rec = {"raised": "RuntimeError", "message": f"{op}: a must be a CUDA tensor (got host storage)", "calls": 0,
               "by_function": {}}
        v = verdict(row, rec)
        h10.append({"file": x["file"], "rid": x["rid"], "want": want, "constructed_message": rec["message"],
                    "verdict": v, "accepted": v is None})
    res["H10"] = {"rows": h10, "accepted": [r["rid"] for r in h10 if r["accepted"]],
                  "reproduced": any(r["accepted"] for r in h10)}
    if registered:
        x = next(i for i in registered if "f12-axpy-leading-one-other" in i)
        row = ("f12-axpy-leading-one-other", "", "preflight", "", "", ["CUDA error at ew_scalar"], {}, None)
        rec = {"raised": "RuntimeError", "message": "axpy_: other must be a CUDA tensor (got host storage)", "calls": 0,
               "by_function": {}}
        res["H10_registered_control"] = {"id": x, "verdict": verdict(row, rec)}

    e6 = os.path.join(tests, "test_eng6_operand_contracts.py")
    g6 = functions(e6, {"_guard_at_b_step", "HOST_LAUNCH", "_refused_before_any_call", "GUARD_CALL_KEYS"})
    brec = {r["key"]: r for r in json.load(open(os.path.join(ROOT, "artifacts/eng6/g1/B_cpu_probe_F3.json")))["rows"]}
    h11 = []
    for key in sorted(g6["HOST_LAUNCH"]):
        b = brec[key]
        m = re.match(r"CUDA error at (.+?): ", b.get("message") or "")
        msg = f"{m.group(1)}: x must be a CUDA tensor (got host storage)"
        late = {"outcome": "raised", "exc_type": "RuntimeError", "message": msg, "cuda_calls": b.get("cuda_calls", 0)}
        missing = {"outcome": "raised", "exc_type": "RuntimeError", "message": msg}
        fn = g6.get("_refused_before_any_call") or g6["_guard_at_b_step"]
        h11.append({"key": key, "B_cuda_calls": b.get("cuda_calls"), "late_accepted": bool(fn(late, b)),
                    "missing_count_accepted": bool(fn(missing, b)),
                    "zero_call_refusal_accepted": bool(fn(dict(late, cuda_calls=0), b))})
    res["H11"] = {"function": "_refused_before_any_call" if "_refused_before_any_call" in g6 else "_guard_at_b_step",
                  "rows": h11, "late_accepted": [r["key"] for r in h11 if r["late_accepted"]],
                  "missing_count_accepted": [r["key"] for r in h11 if r["missing_count_accepted"]],
                  "reproduced": any(r["late_accepted"] or r["missing_count_accepted"] for r in h11)}

    gates = json.load(open(os.path.join(ROOT, "artifacts/eng8h/GH_CPU_GATES.json")))
    gh4 = [r["row"] for r in gates["GH4"]["rows"]]
    res["H12"] = {"GH4_rows": gh4, "scale_rows": [r for r in gh4 if r.startswith("C.scale_")],
                  "reproduced": not any(r.startswith("C.scale_") for r in gh4)}

    if "--lint-table" in sys.argv:
        table = json.load(open(sys.argv[sys.argv.index("--lint-table") + 1]))
        rev = sys.argv[sys.argv.index("--source-rev") + 1]
        cache, bad = {}, []
        for r in table["rows"]:
            if r.get("status") != "guarded":
                continue
            rel, sline = r["site"].rsplit(":", 1)[0], r["statement_line"]
            if rel not in cache and rev.startswith("tree:"):
                cache[rel] = open(os.path.join(rev[5:], rel)).read().split("\n")
            if rel not in cache:
                cache[rel] = subprocess.run(["git", "-C", ROOT, "show", f"{rev}:{rel}"], capture_output=True, text=True,
                                            check=True).stdout.split("\n")
            lines = cache[rel]
            g = r["guard_line"]
            ok = "require_cuda_storage(" in lines[g - 1]
            between = [i + 1 for i in range(g, sline) if "require_cuda_storage(" in lines[i]]
            if not ok or between:
                actual = max(i + 1 for i in range(0, sline) if "require_cuda_storage(" in lines[i])
                bad.append({"site": r["site"], "statement_line": sline, "recorded_guard_line": g, "actual_guard_line": actual,
                            "recorded_line_holds_guard": ok, "guards_between": between})
        res["H09"] = {"rev": rev, "guarded_rows": sum(1 for r in table["rows"] if r.get("status") == "guarded"),
                      "mislocated": bad, "count": len(bad), "reproduced": bool(bad)}
    json.dump(res, open(dest, "w"), indent=1)
    print(json.dumps({k: (v.get("reproduced") if isinstance(v, dict) else None) for k, v in res.items()
                      if k in ("H09", "H10", "H11", "H12")}),
          "H09 count", res.get("H09", {}).get("count"), "dups", res["preflight_rid_duplicates"])


if __name__ == "__main__":
    main()
