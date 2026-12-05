"""Write each lab file from the baseline origin module: its preamble and its moved test functions."""
import ast
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

BASE = "7a21f68e"
RETURNED = {"tensor_cuda/tests/test_apa_sp3.py::test_compiled_d96_flag_device_and_scalar_guards"}


def blob(path):
    return subprocess.run(["git", "show", f"{BASE}:{path}"], capture_output=True, text=True, check=True).stdout


def span(lines, node):
    start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
    return "\n".join(lines[start - 1:node.end_lineno])


def main(intended):
    plan = defaultdict(lambda: defaultdict(set))
    for row in json.loads(Path(intended).read_text()):
        if row["change"] != "retire-to-lab":
            continue
        origin, name = row["id"].split("::", 1)
        name = name.split("[", 1)[0]
        if f"{origin}::{name}" not in RETURNED:
            plan[row["lab"]][origin].add(name)
    for lab, origins in sorted(plan.items()):
        (origin, names), = origins.items()
        source = blob(origin)
        lines = source.split("\n")
        tree = ast.parse(source)
        depth = len(Path(lab).parts) - 1
        preamble, moved, ranges = [], [], []
        for node in tree.body:
            if isinstance(node, ast.Expr) and node is tree.body[0] and isinstance(node.value, ast.Constant):
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                if node.name in names:
                    moved.append(span(lines, node))
                continue
            start = min([d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno])
            block = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            if ranges and start <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], node.end_lineno)
                ranges[-1][2] = ranges[-1][2] or block
            else:
                ranges.append([start, node.end_lineno, block])
        prior_block = False
        for start, end, block in ranges:
            text = "\n".join(lines[start - 1:end]).replace("Path(__file__).resolve().parents[2]",
                                                         f"Path(__file__).resolve().parents[{depth}]")
            if preamble and (block or prior_block):
                text = "\n\n" + text
            preamble.append(text)
            prior_block = block
        assert len(moved) == len(names), (lab, names)
        head = [f'"""Historical pytest cases from {origin} at {BASE}."""',
                "import sys",
                "from pathlib import Path",
                "",
                f"sys.path.insert(0, str(Path(__file__).resolve().parents[{depth}] / '{Path(origin).parent}'))"]
        body = "\n".join(head) + "\n" + "\n".join(preamble) + "\n\n\n" + "\n\n\n".join(moved) + "\n"
        ast.parse(body)
        Path(lab).write_text(body)
        print(lab, origin, len(preamble), sorted(names))


if __name__ == "__main__":
    main(sys.argv[1])
