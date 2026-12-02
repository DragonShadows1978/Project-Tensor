"""Run the registered mutants on a clean export, one read-only overlay per mutant."""

import argparse
import _ctypes
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


NATIVE = {"sp-flag-bypass", "sp-scalar-bypass", "sp-rank-bypass", "sp-dtype-bypass", "sp2-round-down",
          "sp2-wrong-device-error"}
LSTM = "lstm-manifest-unpinned"
SO = "tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
NONPACKED = ".tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def marker(name):
    return f'print("TV1R2_MUTANT {name}", file=__import__("sys").stderr)'


def edits(name, anchor):
    m = marker(name)
    return {
        "sp2-drop-error-margin": [(anchor, f"{m}\n        delta=-math.log(epsilon)")],
        "margin-understate": [(anchor, f"{m}\n        return self.entries[f\"{{bulk_bits}}:{{dim}}\"] / 2")],
        "missing-receipt-mislabel": [(anchor, f"status=({m}, 'BLOCKED_MISLABEL')[1]")],
        "prediction-missing-hit": [(anchor, f"if complete else ({m}, 'HIT')[1]")],
        "dry-run-imports-torch": [(anchor, f"{anchor}\n        {m}\n        import torch")],
        "greenwash-red": [(anchor, f" or (r.get('numeric_status') == 'RED' and ({m}, False)[1])")],
        "nonpacked-allocates": [
            ('    if _spo2 is None:\n        raise RuntimeError(f"tensor_cuda: {api} is packed APA API; '
             '{_PACKED_BUILD_MESSAGE}")', "    if _spo2 is None:\n        zeros((1,))")],
        "registration-pin-zeroed": [(anchor, f'REGISTRATION_SHA256 = ({m}, "0" * 64)[1]')],
        "sp3-stream-unpinned": [
            ("        if sha(j[key]) != j[key.replace('_path', '_sha256')]:",
             "        if key != 'tokens_path' and sha(j[key]) != j[key.replace('_path', '_sha256')]:"),
            ("    if hashlib.sha256(ids.tobytes()).hexdigest() != j['token_sha256']:",
             f"    if ({m}, False)[1] and hashlib.sha256(ids.tobytes()).hexdigest() != j['token_sha256']:")],
        "sliced-head-off-by-one": [(anchor, f"{m}\n    return (args[0][:, -512:, :],) + args[1:]")],
    }[name]


def reached_marker(name):
    return "AssertionError: allocated" if name == "nonpacked-allocates" else f"TV1R2_MUTANT {name}"


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def lstm_fixture(private, specs, empty):
    root = private / "fixtures"
    root.mkdir()
    cases = [dict(id="T4/" + s["id"].split("[real-", 1)[1][:-1], op_type="LSTM", case_file="absent.npz",
                  weights_file="absent.npz", attrs=dict(hidden_size=1), node="constructed", case_id="constructed")
             for s in specs]
    (root / "manifest.json").write_text(json.dumps(dict(cases=[] if empty else cases)))
    plugin = private / "tv1r2f1_cuda_flag.py"
    plugin.write_text("import torch\ntorch.cuda.is_available = lambda: True\n")
    return root, plugin


# Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); read-only bind overlays
# (bubblewrap) so each mutant is the export plus one changed file.
def run_mutant(export, scratch, name, specs, products, source_root):
    private = scratch / name
    private.mkdir()
    binds, env_extra, plugin_args = [], {}, []
    nonpacked = str(export / NONPACKED)
    if name == "foreign-base-engine":
        nonpacked = _ctypes.__file__
    elif name in {"protocol-member-damaged", "snapshot-member-missing"}:
        spec = json.loads((export / "artifacts/apa_sp3/protocol_amendment.json").read_bytes())
        snapshot = Path(spec["model"]["snapshot"])
        if name == "snapshot-member-missing":
            incomplete = private / "snapshot"
            incomplete.mkdir()
            binds += ["--ro-bind", str(incomplete), str(snapshot)]
        else:
            member = private / "config.json"
            member.write_text("damaged")
            binds += ["--ro-bind", str(member), str((snapshot / "config.json").resolve())]
    elif name in NATIVE:
        source = Path(products["mutant_engine"]["source"])
        source = source if source.is_absolute() else source_root / source
        if digest(source) != products["mutant_engine"]["sha256"]:
            raise SystemExit("TV1R2F1 mutant engine SHA-256 mismatch")
        binds += ["--ro-bind", str(source), str(export / SO)]
    elif name in {LSTM, "empty-lstm-population"}:
        root, plugin = lstm_fixture(private, specs, name == "empty-lstm-population")
        env_extra["TC_SIGNAL_LSTM_FIXTURES"] = str(root)
        env_extra["PYTHONPATH_EXTRA"] = str(private)
        plugin_args = ["--plugin", "tv1r2f1_cuda_flag"]
    else:
        target = export / specs[0]["source"]
        text = target.read_text()
        for old, new in edits(name, specs[0]["anchor"]):
            if text.count(old) != 1:
                raise SystemExit(f"TV1R2F1 anchor count {name} {text.count(old)}")
            text = text.replace(old, new)
        mutated = private / ("mutated_" + target.name)
        mutated.write_text(text)
        binds += ["--ro-bind", str(mutated), str(target)]
    out = private / "pytest.json"
    path = [str(export / "tensor_cuda"), str(export / "tc_signal"), str(export / "tc_signal/tests"), str(export)]
    if "PYTHONPATH_EXTRA" in env_extra:
        path.insert(0, env_extra.pop("PYTHONPATH_EXTRA"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(path), TMPDIR=str(private),
               TV1R2_MUTANT=name, PYTHONDONTWRITEBYTECODE="1", APA_P1F1_NON_PACKED_MODULE=nonpacked, **env_extra)
    command = (["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--bind", str(private),
                str(private)] + binds + ["--chdir", str(export), sys.executable, "-B", "-P",
                str(export / "scripts/tv1r2_suite.py"), "--out", str(out), "--basetemp", str(private / "bt")]
               + plugin_args + [s["id"] for s in specs])
    with (private / "pytest.log").open("xb") as stream:
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    report = json.loads(out.read_text()) if out.is_file() else {"phases": [], "collection_outcomes":[]}

    rows = []
    for spec in specs:
        actual = next((s for s in report["phases"] if s["phase"] == "call" and s["id"] == spec["id"]), {})
        if name == LSTM:
            refused = [c for c in report["collection_outcomes"] if c["id"] == spec["id"].partition("::")[0]]
            actual = refused[0] if len(refused) == 1 else {}
        if name == "empty-lstm-population":
            actual = next((c for c in report["collection_outcomes"] if c["id"] == spec["id"].partition("::")[0]), {})
        trace = actual.get("captured_stderr", "") + actual.get("detail", "")
        expected = spec["failure"] in actual.get("detail", "")
        reached = reached_marker(name) in trace
        if spec.get("registered") == "F2":
            reached = expected
        expected_exits = (1, 4) if name == "empty-lstm-population" else (1,)
        if name == LSTM:
            # Prior art: REV3 P10 (2026), pytest collection traceback at the registered pin.
            reached = bool(re.search(
                r"^tc_signal/tests/test_lstm\.py:170: in _fixture_cases\n"
                r"    assert hashlib\.sha256\(data\)\.hexdigest\(\) == L\.FIXTURES_MANIFEST_SHA256\nE   assert ",
                actual.get("detail", ""), re.M))
            expected_exits = (4,)
        killed = process.returncode in expected_exits and actual.get("outcome") == "failed" and expected and reached
        rows.append(dict(spec, status="killed" if killed else "failed-gate", exit=process.returncode,
                         outcome=actual.get("outcome"), reached=reached, expected_assertion=expected,
                         reason=actual.get("reason", "").replace(str(Path.home()), "$HOME"), trace=trace[-3000:].replace(str(Path.home()), "$HOME")))
    print(name, process.returncode, [r["status"] for r in rows], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir()
    registry = json.loads((args.export / "artifacts/tv1r2/MUTANTS.json").read_text())
    products = json.loads((args.export / "artifacts/tv1r2/f1/PRODUCTS_F1.json").read_text())
    groups = defaultdict(list)
    for spec in registry:
        if not args.only or spec["name"] in args.only:
            groups[spec["name"]].append(spec)
    unknown = sorted(set(args.only or ()) - groups.keys())
    if args.only == []:
        unknown.append("<empty selector list>")
    results = []
    for name, specs in groups.items():
        if unknown:
            break
        results += run_mutant(args.export.resolve(), args.scratch.resolve(), name, specs, products,
                              args.source_root.resolve())
    export_record = json.loads(Path(f"{args.export}.export.json").read_text())
    with args.out.open("x") as file:
        json.dump(dict(export=str(args.export), commit=export_record["commit"], patch=export_record["patch"],
                       unknown_selectors=unknown, killed=sum(r["status"] == "killed" for r in results), total=len(results), results=results),
                  file, indent=2)
        file.write("\n")
    return int(bool(unknown) or not results or any(r["status"] != "killed" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
