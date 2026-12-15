"""NARROW-F3 R-L1 host check: every staged line has a branch in the cases module's prepare (usage: see main)."""
# Prior art: none known to me.
import ast
import json
import re
import sys

MARK = re.compile(r"NARROWF3 \w+")
SUITE = re.compile(r"^(g4|u4)_[A-Za-z]+_\d+$")


def branches(path):
    tree = ast.parse(open(path).read(), path)
    fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "prepare"), None)
    if fn is None:
        return None
    names = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            continue
        t = node.test
        if not (isinstance(t.left, ast.Name) and t.left.id == "line" and len(t.ops) == 1):
            continue
        cmp_ = t.comparators[0]
        if isinstance(t.ops[0], ast.Eq) and isinstance(cmp_, ast.Constant) and isinstance(cmp_.value, str):
            names.add(cmp_.value)
        elif isinstance(t.ops[0], ast.In) and isinstance(cmp_, (ast.Tuple, ast.List, ast.Set)):
            names |= {e.value for e in cmp_.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)}
    return names


def check(lines, cases_path):
    have = branches(cases_path)
    marks = sorted(set(MARK.findall(open(cases_path).read())))
    rows = []
    for ln in lines:
        if SUITE.match(ln):
            rows.append({"line": ln, "kind": "suite chunk (runs the suite, no case)", "ok": True})
            continue
        ok = have is not None and ln in have
        rows.append({"line": ln, "kind": "case line", "has_case": ok, "ok": ok, "cases_markers": marks})
    return {"cases_module": cases_path, "prepare_found": have is not None, "branches": sorted(have or []),
            "rows": rows, "missing": [r["line"] for r in rows if not r["ok"]],
            "ok": have is not None and all(r["ok"] for r in rows)}


def staged_lines(gpu_lines_json):
    return [x["line"] for x in json.load(open(gpu_lines_json))["lines"]]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: narrowf3_case_check.py <GPU_LINES.json | line,line,...> <cases.py> <out.json>")
    src, cases_path, out = sys.argv[1:]
    lines = staged_lines(src) if src.endswith(".json") else [x for x in src.split(",") if x]
    res = check(lines, cases_path)
    res["lines_source"] = src
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for r in res["rows"]:
        print(r["line"], "ok" if r["ok"] else "NO CASE")
    print("ok", res["ok"])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
