"""Record, from the test file's AST, module-level statements and each test's calls up to its first engine entry."""

import ast
import json
from pathlib import Path
import sys

ENGINE = ("tc.apa_eb3", "tc.apa_eb3_pitched", "tc.apa_eb4", "tc.apa_eb4_pitched")
GATES = ("pytest.skip", "pytest.xfail", "pytest.importorskip", "pytest.mark.skip", "pytest.mark.skipif",
         "pytest.mark.xfail", "pytest.fail", "pytest.exit")


def name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else None


def calls(stmt):
    out = []

    class V(ast.NodeVisitor):
        def visit_Call(self, node):
            for child in [node.func, *node.args, *[k.value for k in node.keywords]]:
                self.visit(child)
            out.append((node.lineno, node.col_offset, ast.unparse(node.func)))

    V().visit(stmt)
    return out


def main():
    path = Path(sys.argv[1])
    tree = ast.parse(path.read_text())
    record = {"file": str(path), "module_level": [], "fixtures": [], "tests": {}}
    for stmt in tree.body:
        entry = {"line": stmt.lineno, "kind": type(stmt).__name__, "source": ast.unparse(stmt).splitlines()[0]}
        if isinstance(stmt, ast.FunctionDef):
            decos = [ast.unparse(d) for d in stmt.decorator_list]
            entry["decorators"] = decos
            entry["gating_decorators"] = [d for d in decos if d.startswith(GATES)]
            if any(d.startswith("pytest.fixture") for d in decos):
                record["fixtures"].append({"name": stmt.name, "line": stmt.lineno, "decorators": decos,
                                           "body": [ast.unparse(s) for s in stmt.body]})
            if stmt.name.startswith("test_"):
                seq, first, gates = [], None, []
                for line, col, fn in sorted(c for s in stmt.body for c in calls(s)):
                    seq.append(f"{line}: {fn}")
                    if fn.startswith(GATES):
                        gates.append(f"{line}: {fn}")
                    if fn in ENGINE and first is None:
                        first = f"{line}: {fn}"
                        break
                control = [f"{n.lineno}: {type(n).__name__}" for s in stmt.body for n in ast.walk(s)
                           if isinstance(n, (ast.Return, ast.Raise)) and (first is None or n.lineno < int(first.split(":")[0]))]
                record["tests"][stmt.name] = {"line": stmt.lineno, "params": stmt.args.args and [a.arg for a in stmt.args.args],
                                              "decorators": decos, "gating_decorators": entry["gating_decorators"],
                                              "calls_up_to_first_eb_entry": seq, "first_eb_entry": first,
                                              "skip_or_xfail_calls_before_it": gates, "return_or_raise_before_it": control}
        if isinstance(stmt, ast.If):
            entry["gate_calls"] = [f"{l}: {fn}" for l, _, fn in calls(stmt) if fn.startswith(GATES)]
        record["module_level"].append(entry)
    gates = [e for e in record["module_level"] if e.get("gate_calls")]
    record["module_level_gates"] = gates
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
