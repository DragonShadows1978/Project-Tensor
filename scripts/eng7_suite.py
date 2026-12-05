"""Run the production pytest IDs against one exported engine."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("gate", choices=("G1", "G4"))
    parser.add_argument("--node")
    parser.add_argument("--gpu", action="store_true")
    return parser.parse_args(argv)


def lease_command():
    pin = json.loads((HERE / "PINS_A3.json").read_text())["tools"]["forge-gpu-lease-check"]
    value = pin["path"]
    checker = Path.home() / value.removeprefix("$HOME/") if value.startswith("$HOME/") else Path(value)
    if not checker.is_absolute() or not os.access(checker, os.X_OK):
        raise ValueError(f"invalid absolute lease checker: {checker}")
    with checker.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != pin["sha256"]:
            raise ValueError(f"lease checker pin mismatch: {checker}")
    return [sys.executable, str(checker), "--require-held"]


def prepare(args):
    rec = json.loads(args.receipt.read_text())
    tree, module = Path(rec["export"]), Path(rec["module"])
    with module.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != rec["module_sha256"]:
            raise ValueError("export module pin mismatch")
    progress = args.out / "progress.json"
    merged = json.loads(progress.read_text()) if args.gpu and progress.exists() else {}
    part = merged.get("parts", 0) + 1
    test = "tensor_cuda/tests/test_eng7_px_visibility.py"
    selection = ([test + ("::" + args.node if args.node else "")] if args.gate == "G1" else
                 ["--ignore=" + test, "--ignore=tensor_cuda/tests/test_eng6_operand_contracts.py",
                  "tensor_cuda/tests", "tests"])
    argv = ["-q", "-p", "no:cacheprovider", "--continue-on-collection-errors", "--tb=short",
            "--rootdir=" + str(tree), "--basetemp=" + str(args.out / (f"pytest_{part}" if args.gpu else "pytest")), *selection]
    return rec, tree, module, progress, merged, part, argv


def main():
    args = arguments()
    if args.gpu:
        subprocess.run(lease_command(), check=True)
    elif os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU gate requires hidden CUDA devices")
    rec, tree, module, progress, merged, part, argv = prepare(args)
    os.chdir(tree)
    sys.path.insert(0, str(tree / "tensor_cuda"))
    sys.path.insert(0, str(tree / "scripts"))
    os.environ["PYTHONPATH"] = str(tree / "tensor_cuda")
    import tensor_cuda as tc
    if Path(tc._C.__file__).resolve() != module:
        raise ValueError("suite loaded wrong engine")
    import pytest
    from eng6_suite import Reports
    # pytest (2004), ENG6 (2026) per-node phase/outcome hooks. ENG7 gates an isolated archive.
    args.out.mkdir(parents=True, exist_ok=args.gpu)
    if merged.get("complete"):
        return 0
    done = set(merged.get("ids", {}))
    report = Reports(done, 300 if args.gpu else 0)
    rc = int(pytest.main(argv, plugins=[report]))
    unexpected = {}
    for name, expected in rec["sources"].items():
        with (tree / name).open("rb") as src:
            actual = hashlib.file_digest(src, "sha256").hexdigest()
        if actual != expected:
            unexpected[name] = actual
    receipt = dict(arm=rec["arm"], gate=args.gate, argv=argv, export=str(tree),
                   pytest_exit=rc, module_sha256=rec["module_sha256"], sources=rec["sources"],
                   patch_sha256=rec["patch_sha256"], source_drift=unexpected,
                   ids=report.ids, collection_errors=report.collection_errors, failures=report.longrepr)
    if args.gpu:
        ids = {**merged.get("ids", {}), **report.ids}
        merged = dict(ids=ids, collection_errors={**merged.get("collection_errors", {}), **report.collection_errors},
                      parts=part, complete=not report.stopped and rc in (0, 1, 5) and bool(ids),
                      module_sha256=rec["module_sha256"], patch_sha256=rec["patch_sha256"])
        receipt["stopped_by_budget"] = report.stopped
        (args.out / f"part_{part}.json").write_text(json.dumps(receipt, indent=2) + "\n")
        progress.write_text(json.dumps(merged, indent=2) + "\n")
        return 1 if unexpected else 75 if report.stopped else int(not merged["complete"])
    (args.out / "outcomes.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return rc if args.gate == "G1" or rc not in (0, 1) or unexpected or not report.ids else 0


if __name__ == "__main__":
    sys.exit(main())
