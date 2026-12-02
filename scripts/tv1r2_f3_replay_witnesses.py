"""Replay the F2 controls and verify each outcome on the exported judges."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

F2_SCRATCH = Path("/tmp/tv1r2f2_scratch")
ALIAS = "/tmp/tv1rev2_e2768ea55"


def run(command, code, markers=()):
    command = list(map(str, command))
    print("$", shlex.join(command), flush=True)
    proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    print(proc.stdout, end="")
    print("exit", proc.returncode, flush=True)
    assert proc.returncode == code and all(text in proc.stdout for text in markers), (code, markers)
    return proc.stdout


# Prior art: F2 GJ (2026) private bind replays; differential testing (McKeeman, 1998).
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    x, baseline, scratch = args.export.resolve(), args.baseline.resolve(), args.scratch.resolve()
    plan = args.plan.resolve()
    record = json.loads(Path(f"{x}.export.json").read_bytes())
    print("judge", x, record["commit"], record["patch"], flush=True)
    witness = x / "artifacts/tv1r2/f2/review_witnesses"
    scratch.mkdir()
    overlay = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--ro-bind", x, ALIAS,
               "--ro-bind", f"{x}.export.json", ALIAS + ".export.json", "--ro-bind", baseline, "/tmp/tv1rev2_7a21f68e",
               "--chdir", x, "--setenv", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1"]
    py = [sys.executable, "-B", "-P"]
    cases = [
        ("gates.py", 1, ["ordinary ID missing from default: False", "no lab evidence: False",
         "missing rewrite: False listed missing: True", "rewrite teardown failed: False",
         "returned diagnostic skipped for wrong product: False", "unregistered failure replacing registered reason: False",
         "tracked file flags: 0", "external control flags: 1", "system non-runtime data flags: 1",
         "split file operation flags: 1", "missing tracked file .gitignore"]),
        ("fixtures.py", 1, ["AssertionError: missing PROTOCOL-2 member: missing"]),
        ("r9.sh", 1, ["PyInit__tensor_cuda", "1 failed"]),
        ("provenance.sh", 1, []),
        ("diagnostics.py", 0, ["all 16 shim entries in detail: True in reason: True",
         "G1 unknown mutant exit: 1 total: 0 killed: 0", "distinct input file failures normalize equally: False"]),
        ("collection.sh", 0, ["production exit=0", "lab exit=0", "absent exit=0", "collected 3 collection errors 0",
         "Skipped: external pinned fixture absent: PROTOCOL-2 Hugging Face inputs",
         "Skipped: external pinned fixture absent: MiniCPM3-4B Hugging Face snapshot",
         "Skipped: TensorCUDA build product absent: non-packed module"]),
        ("individual.py", 0, ["AssertionError: missing PROTOCOL-2 member: missing", "AssertionError: missing snapshot member:",
         "AssertionError: present manifest has no LSTM cases", "LSTM pytest exit: 2",
         "scoped pair with both inventories passed=True", "removed default ID passed=False", "absent lab evidence passed=False",
         "missing rewrite passed=False", "teardown failure passed=False", "wrong product passed=False",
         "registered R9 absent product passed=True", "registered exception passed=True", "unrelated failure passed=False"])
    ]
    for name, code, markers in cases:
        private = scratch / name
        private.mkdir()
        if name == "individual.py":
            cmd = py + [F2_SCRATCH / name, "after", x, witness]
        else:
            cmd = (py if name.endswith(".py") else ["bash"]) + [witness / "probes" / name]
        run(overlay + ["--bind", private, private, "--setenv", "TMPDIR", private] + cmd, code, markers)
        if name == "provenance.sh":
            [out] = private.glob("provenance.*/result.json")
            result = json.loads(out.read_bytes())
            print("empty plan", result["passed"], len(result["runs"]))
            assert result["passed"] is False and result["runs"] == []

    sys.path.insert(0, str(x / "scripts"))
    import tv1r2_f1_audit as audit
    import tv1r2_f1_g4 as g4
    raw = json.loads((x / "artifacts/tv1r2/f2/GJ_G4_PRE_F2.json").read_bytes())
    print("historical incomplete G4 receipt", g4.passed(raw))
    assert not g4.passed(raw)
    private = scratch / "split-cwd-control"
    private.mkdir()
    shutil.copyfile(F2_SCRATCH / "split-cwd-control/strace.log", private / "strace.log")
    actual = audit.classify(x, record, private)
    print("split cwd", json.dumps(actual, sort_keys=True))
    assert actual == json.loads((F2_SCRATCH / "split-cwd-control/result.json").read_bytes())

    source = x / "tensor_cuda/tests/test_apa_sp2.py"
    changed = scratch / "changed.py"
    changed.write_bytes(source.read_bytes() + b"# review-only content drift control\n")
    check = ("import json,sys; from pathlib import Path; x=Path(sys.argv[1]); sys.path.insert(0,str(x/'scripts')); "
             "import tv1r2_f1_gpu as g; g.check_export(json.loads(Path(sys.argv[2]).read_bytes()),x,'after')")
    cmd = py + ["-c", check, x, plan]
    run(overlay + cmd, 0)
    run(overlay + ["--ro-bind", changed, source] + cmd, 1, ["tracked blob mismatch tensor_cuda/tests/test_apa_sp2.py"])
    print("GJ PASS")


if __name__ == "__main__":
    main()
