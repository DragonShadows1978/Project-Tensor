"""Record pytest outcomes and input reads."""

import argparse
import json
import os
from pathlib import Path
import sys

import pytest


def reason(report):
    longrepr = report.longrepr
    if isinstance(longrepr, tuple):
        return str(longrepr[2])
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None:
        return crash.message
    return str(longrepr).strip().splitlines()[-1] if longrepr else ""


def build_products(root):
    pybind = os.environ.get("TC_SIGNAL_PYBIND11_INCLUDE", str(root / "tensor_cuda/build/_deps/pybind11-src/include"))
    nonpacked = os.environ.get("APA_P1F1_NON_PACKED_MODULE", "")
    products = {}
    protocol = root / "artifacts/apa_sp3/protocol_amendment.json"
    if protocol.is_file():
        spec = json.loads(protocol.read_bytes())
        products["PROTOCOL-2 Hugging Face inputs"] = all(Path(k).parent.exists() for k in spec["input_sha256"])
        products["MiniCPM3-4B Hugging Face snapshot"] = Path(spec["model"]["snapshot"]).exists()
    return {**products, "pybind11 headers": (Path(pybind) / "pybind11/pybind11.h").is_file(),
            "non-packed module": bool(nonpacked) and Path(nonpacked).is_file()}


# Prior art: pytest/JUnit reporting and Python PEP 578 (2019), phase reports
# and open hooks. TV1R2 adds node-scoped provenance and collection receipts.
class Receipt:
    def __init__(self, root, trace_opens):
        self.root = root
        self.active = "session"
        self.items = []
        self.collection_finished = False
        self.phases = []
        self.collection = []
        self.reads = set()
        self.trace_opens = trace_opens

    def audit(self, event, args):
        if event != "open":
            return
        path, mode, flags = args
        if isinstance(path, int) or flags & os.O_ACCMODE == os.O_WRONLY:
            return
        path = os.path.abspath(os.fsdecode(path))
        if self.trace_opens == "all" or path.startswith(("/mnt/", str(self.root) + "/")):
            self.reads.add((self.active, path))

    @pytest.hookimpl(wrapper=True)
    def pytest_make_collect_report(self, collector):
        prior, self.active = self.active, "collect:" + collector.nodeid
        try:
            return (yield)
        finally:
            self.active = prior

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item):
        prior, self.active = self.active, item.nodeid
        try:
            return (yield)
        finally:
            self.active = prior

    def pytest_collection_finish(self, session):
        self.collection_finished = True
        self.items = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed or report.skipped:
            self.collection.append({"id": report.nodeid, "outcome": report.outcome,
                                    "detail": report.longreprtext, "reason": reason(report)})

    def pytest_runtest_logreport(self, report):
        phase = {"id": report.nodeid, "phase": report.when, "outcome": report.outcome,
                 "detail": report.longreprtext if report.failed or report.skipped else "",
                 "reason": reason(report) if report.failed or report.skipped else ""}
        if os.environ.get("TV1R2_MUTANT"):
            phase["captured_stderr"] = report.capstderr
        self.phases.append(phase)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--basetemp", required=True)
    parser.add_argument("--opens", choices=("off", "repo", "all"), default="off")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--ignore", action="append", default=[])
    parser.add_argument("--plugin", action="append", default=[])
    parser.add_argument("targets", nargs="*")
    args = parser.parse_args()
    receipt = Receipt(Path.cwd(), args.opens)
    if args.opens != "off":
        sys.addaudithook(receipt.audit)
    command = ["-p", "no:cacheprovider", "--basetemp", args.basetemp, "--continue-on-collection-errors", "-q"]
    if args.collect:
        command += ["--collect-only"]
    for path in args.ignore:
        command += ["--ignore", path]
    for name in args.plugin:
        command += ["-p", name]
    command += args.targets
    code = pytest.main(command, plugins=[receipt])
    result = {"exit": int(code), "root": str(Path.cwd()), "build_products": build_products(Path.cwd()),
              "collection_finished": receipt.collection_finished, "collected": receipt.items, "collection_outcomes": receipt.collection,
              "phases": receipt.phases, "read_attempts": sorted(receipt.reads)}
    engine = sys.modules.get("tensor_cuda")
    if engine is not None and hasattr(engine, "_C"):
        result["engine"] = engine._C.__file__
    identity = Path(str(Path.cwd()) + ".export.json")
    if identity.is_file():
        metadata = json.loads(identity.read_bytes())
        result["commit"] = metadata["commit"]
        result["patch_sha256"] = (metadata.get("patch") or {}).get("sha256")
        result["driver_sha256"] = metadata.get("driver_sha256")
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
