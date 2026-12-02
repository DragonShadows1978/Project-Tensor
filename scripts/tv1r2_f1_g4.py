"""Check moved and returned functions against the baseline, and default and lab collection, on an export."""

import argparse
import ast
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys


BASELINE = None
GUARD = "if not (Path(PYBIND11_INCLUDE) / 'pybind11/pybind11.h').is_file():"


def blob(path):
    return (BASELINE / path).read_text()


def top(source):
    nodes = {}
    for index, node in enumerate(ast.parse(source).body):
        key = getattr(node, "name", None) or f"{type(node).__name__}#{index}:{ast.dump(node)[:80]}"
        nodes[key] = ast.dump(node)
    return nodes


def func(source, name):
    return next((n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name), None)


def collect(export, private, targets, importlib_mode):
    out = private / "collect.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(private), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join((str(export / "tensor_cuda"), str(export / "tc_signal"), str(export))))
    if importlib_mode:
        env["PYTEST_ADDOPTS"] = "--import-mode=importlib"
    private.mkdir()
    command = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(private),
               str(private), "--chdir", str(export), sys.executable, "-B", "-P",
               str(export / "scripts/tv1r2_suite.py"), "--out", str(out), "--basetemp", str(private / "bt"),
               "--collect"] + targets
    with (private / "pytest.log").open("xb") as stream:
        code = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=1700).returncode
    return code, json.loads(out.read_text())


# Prior art: REV3 P5 (2026), Build B collection set difference; McKeeman (1998), differential testing.
def allowed_root_errors():
    path = Path(__file__).resolve().parents[1] / "artifacts/tv1r2/G4_ROOT_BEFORE_AFTER.json"
    return {node for node, state in json.loads(path.read_text())["before_outcomes"] if state == "failed"}


# Prior art: Python ast module (2.6, 2008) for structural identity of moved code.
def passed(result):
    root = result["root_collection"]
    return bool("failed_ids" in root and root["errors"] == len(root["failed_ids"]) and result["moves"] and result["returned"] and root["collected"]
                and root["exit"] in (0, 1) and not root["unexpected_errors"] and not (set(root["origin_errors"]) - allowed_root_errors())
                and result["origin_collection"]["exit"] == 0 and not result["origin_collection"]["missing"] and not result["origin_collection"]["errors"]
                and all(m["lab_ast_equal"] and (not m["in_production"] or m["production_allowed"])
                        for m in result["moves"])
                and all(r["present"] and r["ast_equal"] for r in result["returned"])
                and not result["lab_collection"]["exit"] and not result["lab_collection"]["missing"]
                and not root["lab_ids_in_root"] and not root["moved_ids_in_root"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--intended", default="artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json")
    args = parser.parse_args()
    global BASELINE
    BASELINE = args.baseline.resolve()
    baseline_commit = json.loads(Path(f"{BASELINE}.export.json").read_text())["commit"]
    if baseline_commit != "7a21f68e4509134ca301b625756552aabedeed85":
        raise SystemExit("G4 requires Build B")
    export = args.export.resolve()
    record = json.loads(Path(f"{export}.export.json").read_text())
    intended = json.loads((export / args.intended).read_text())
    args.scratch.mkdir()
    moved = defaultdict(set)
    labs = {}
    for row in intended:
        if row["change"] == "retire-to-lab":
            origin, name = row["id"].split("::", 1)
            moved[origin].add(name.split("[", 1)[0])
            labs[(origin, name.split("[", 1)[0])] = row["lab"]
    narrowed = {row["id"] for row in intended if row["change"] == "parametrize-narrowed"}
    moves = []
    for (origin, name), lab in sorted(labs.items()):
        base = func(blob(origin), name)
        lab_node = func((export / lab).read_text(), name)
        prod_node = func((export / origin).read_text(), name)
        moves.append(dict(origin=origin, name=name, lab=lab,
                          lab_ast_equal=lab_node is not None and ast.dump(lab_node) == ast.dump(base),
                          in_production=prod_node is not None,
                          production_allowed=f"{origin}::{name}" in narrowed))
    returned = []
    for row in intended:
        if row["change"] != "return-to-suite":
            continue
        origin, name = row["id"].split("::", 1)
        name = name.split("[", 1)[0]
        if any(r["origin"] == origin and r["name"] == name for r in returned):
            continue
        returned.append(dict(origin=origin, name=name, present=func((export / origin).read_text(), name) is not None,
                             ast_equal=ast.dump(func((export / origin).read_text(), name)) == ast.dump(func(blob(origin), name))))
    guards = {}
    for origin in sorted({r["origin"] for r in returned}):
        text = (export / origin).read_text()
        lines = text.split("\n")
        stripped = []
        skip_next = False
        for line in lines:
            if skip_next:
                skip_next = False
                continue
            if line.strip() == GUARD:
                skip_next = True
                continue
            stripped.append(line)
        guards[origin] = dict(guard_lines=text.count(GUARD), without_guard_top_level_changes=sorted(
            k for k, v in top("\n".join(stripped)).items() if top(blob(origin)).get(k) != v))
    files = sorted({r["id"].split("::", 1)[0] for r in intended if "::" in r["id"]} | set(moved))
    top_level = {}
    for origin in files:
        if not origin.startswith(("tensor_cuda/tests/", "tc_signal/tests/")):
            continue
        before, after = top(blob(origin)), top((export / origin).read_text())
        top_level[origin] = dict(removed=sorted(before.keys() - after.keys()), added=sorted(after.keys() - before.keys()),
                                 changed=sorted(k for k in before.keys() & after.keys() if before[k] != after[k]))
    lab_files = sorted({lab for lab in labs.values()})
    lab_code, lab_collect = collect(export, args.scratch / "lab", lab_files, True)
    root_code, root_collect = collect(export, args.scratch / "root", [], False)
    origins = sorted(moved)
    origin_code, origin_collect = collect(export, args.scratch / "origins", origins, False)
    origin_ids = {node.partition("::")[0] for node in origin_collect["collected"]}
    allowed = allowed_root_errors()
    errors = {c["id"] for c in root_collect["collection_outcomes"] if c["outcome"] == "failed"}
    lab_ids = set(lab_collect["collected"])
    root_ids = set(root_collect["collected"])
    expected_lab = {row["lab"] + "::" + row["id"].split("::", 1)[1] for row in intended if row["change"] == "retire-to-lab"}
    moved_ids = {row["id"] for row in intended if row["change"] == "retire-to-lab"}
    result = dict(
        export=str(export), commit=record["commit"], patch=record["patch"],
        baseline=str(BASELINE), baseline_commit=baseline_commit,
        moves=moves, returned=returned, returned_guards=guards, top_level=top_level,
        lab_collection=dict(exit=lab_code, collected=len(lab_ids), missing=sorted(expected_lab - lab_ids),
                            extra=sorted(lab_ids - expected_lab), errors=lab_collect["collection_outcomes"]),
        origin_collection=dict(exit=origin_code, missing=sorted(set(origins) - origin_ids),
                               errors=[c for c in origin_collect["collection_outcomes"] if c["outcome"] == "failed"]),
        root_collection=dict(origin_errors=sorted((errors & set(origins)) - allowed), unexpected_errors=sorted(errors - allowed), failed_ids=sorted(errors), exit=root_code, collected=len(root_ids),
                             lab_ids_in_root=sorted(i for i in root_ids if "lab_test_" in i),
                             moved_ids_in_root=sorted(moved_ids & root_ids),
                             errors=len([c for c in root_collect["collection_outcomes"] if c["outcome"] == "failed"])),
    )
    result["passed"] = passed(result)
    with args.out.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(dict(passed=result["passed"], lab=result["lab_collection"]["collected"],
                          lab_missing=len(result["lab_collection"]["missing"]),
                          root=result["root_collection"]["collected"],
                          moved_in_root=len(result["root_collection"]["moved_ids_in_root"]))))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
