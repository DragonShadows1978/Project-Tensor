"""ENG10-F4 K0 census at the start commit."""
import ast
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec

ART = ec.ROOT / "artifacts/eng10_f4"
FIX5, DLPACK = "tc_signal/tests/test_fix5_findings.py", "tensor_cuda/tests/test_dlpack.py"
ENG1 = "tensor_cuda/tests/test_eng1.py"
FILES = (FIX5, DLPACK, ENG1)
NODE = "test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit"
COMPARE = "want = sum(d < callback_s for d in due)"
CITES = [
    ("F1 fix5 comparison", FIX5, 277, COMPARE), ("F1 dlpack comparison", DLPACK, 1307, COMPARE),
    ("F2 fix5 count", FIX5, 282, "want = 0 if sleep_s < EXIT_DIAG_DEFAULT_S else 1 if sleep_s < 2 * EXIT_DIAG_DEFAULT_S else 2"),
    ("F2 dlpack count", DLPACK, 1313, "want = 0 if deleter_s < 5.0 else 1 if deleter_s < 10.0 else 2"),
    ("F2 dlpack LINES read", DLPACK, 1153, "SLEEP, LINES = (float(sys.argv[2]), int(sys.argv[3]))"),
    ("F2 dlpack LINES use", DLPACK, 1189, ">= LINES"), ("F2 dlpack branch", DLPACK, 1326, 'if deleter_s > res["knob_s"]:'),
    ("F2 dlpack counter", DLPACK, 1328, 'after["shutdown_diagnostics"] == want'),
    ("F3 outer link", ENG1, 843, "if os.path.islink(target):"), ("F3 outer link row", ENG1, 844, '{".": ["link", os.readlink(target)]}'),
    ("F3 subpath walk", ENG1, 868, "_e6_files(target, False)"),
    *((f"_census caller {n}", FIX5, n, "_census(") for n in (310, 321, 330, 335, 343))]
RULED = {"_check_diag_lines": 'grep -rn "_check_diag_lines" tc_signal/tests tensor_cuda/tests scripts',
         "_census": 'grep -rnw "_census" tc_signal/tests',
         "e6_snapshot": r'grep -rn "e6_snapshot\|_e6_files" tensor_cuda/tests scripts tests'}
NAMES = r"\b(_check_diag_lines|_census|e6_snapshot|_e6_files|LINES)\b"
TIMING = r"perf_counter|monotonic|time\.time\(\)|sleep\(|timeout="


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ec.ROOT, text=True, timeout=120)


def load(rel):
    import torch
    real, torch.cuda.is_available = torch.cuda.is_available, lambda: True
    try:
        spec = importlib.util.spec_from_file_location("eng10f4_k0_" + Path(rel).stem, ec.ROOT / rel)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        torch.cuda.is_available = real
    return module


def outcome(call, *args):
    try:
        call(*args)
        return "passed"
    except AssertionError as exc:
        return "failed, " + str(exc).splitlines()[0]


def findings():
    fix5, dlpack, eng1 = map(load, FILES)
    out = {}
    for name, module in (("fix5", fix5), ("dlpack", dlpack)):
        out["F1 " + name] = [[p, s, outcome(module._check_diag_lines, p, s, "")]
                             for p, s in ((["5.4"], 10.8), (["5.4", "10.8"], 10.8), (["5.2"], 10.4), (["5.2", "10.4"], 10.4))]
    seen = []

    def stop(*args, **kw):
        seen.append(args)
        raise AssertionError("captured")
    fix5._run, dlpack._run_n5 = stop, stop
    for s in (5.0, 10.0, 20.01, 45.0):
        outcome(fix5._census, "immediate", s)
        outcome(getattr(dlpack, NODE), s)
        nominal = [k for k in range(6) if outcome(fix5._check_diag_lines, [str(5.0 * 2**n) for n in range(k)], s, "") == "passed"]
        out[f"F2 at {s} s"] = dict(fix5_lines=seen[-2][3], dlpack_lines=seen[-1][2], helper_count=nominal)
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as home:
        for link in ("artifacts", "artifacts/eng1"):
            root = Path(home) / link.replace("/", "_")
            inner = root / "outside" / os.path.relpath("artifacts/eng1/sub", link)
            inner.mkdir(parents=True)
            (inner / "outside.bin").write_bytes(b"left")
            (root / link).parent.mkdir(exist_ok=True)
            (root / link).symlink_to(root / "outside")
            out["F3 linked " + link] = sorted(eng1.e6_snapshot(root / "artifacts/eng1/sub")["stat"])
    shown = {"F1": all(rows[0][2].startswith("failed") and rows[1][2] == "passed" and rows[2][2].startswith("failed")
                       and rows[3][2] == "passed" for k, rows in out.items() if k.startswith("F1")),
             "F2": all(v["helper_count"] != [int(v["fix5_lines"])] and v["fix5_lines"] == v["dlpack_lines"]
                       for k, v in out.items() if k.startswith("F2")),
             "F3": all(v == ["outside.bin"] for k, v in out.items() if k.startswith("F3"))}
    return out, shown


def want_uses(rel, names):
    text = (ec.ROOT / rel).read_text()
    rows, lines = [], text.splitlines()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            rows += [f"{rel}:{n}:{node.name}:{lines[n - 1].strip()[:200]}" for n in range(node.lineno, node.end_lineno + 1)
                     if re.search(r"\bwant\b", lines[n - 1])]
    return rows


def main():
    ec.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "99" and os.environ["TMPDIR"].startswith("/mnt/ForgeRealm/tmp/eng10f4"), "CPU seat")
    head = git("rev-parse", "HEAD").strip()
    ec.require(not git("diff", "--name-only", "HEAD", "--", "scripts", "tensor_cuda", "tc_signal"), "an edited file before K0")
    source = {p: (ec.ROOT / p).read_text().splitlines() for p in FILES}
    cites = {n: dict(cite=f"{p}:{k}", text=source[p][k - 1].strip()[:200], found=t in source[p][k - 1]) for n, p, k, t in CITES}
    ruled = {}
    for name, command in RULED.items():
        p = subprocess.run(["bash", "-c", "command " + command + " --exclude=eng10f4_k0.py --exclude-dir=__pycache__"], cwd=ec.ROOT,
                           capture_output=True, text=True, timeout=120)
        ruled[name] = dict(command=command, rc=p.returncode, hits=[s[:240] for s in p.stdout.splitlines()])
    readers = {}
    for root in ("tc_signal/tests", "tensor_cuda/tests", "tests", "scripts", "artifacts/eng10_f3/suite"):
        for p in sorted((ec.ROOT / root).rglob("*")):
            if p.suffix not in (".py", ".json", ".sh") or p.name == "eng10f4_k0.py":
                continue
            hits = [f"{n}:{s.strip()[:200]}" for n, s in enumerate(p.read_text(errors="replace").splitlines(), 1) if re.search(NAMES, s)]
            if hits:
                readers[os.path.relpath(p, ec.ROOT)] = hits
    want = want_uses(FIX5, ("_check_diag_lines", "_census")) + want_uses(DLPACK, ("_check_diag_lines", NODE))
    timing = [f"{p}:{n}:{s.rstrip()[:240]}" for p in FILES for n, s in enumerate(source[p], 1) if re.search(TIMING, s)]
    counts = {p: sum(s.startswith(p) for s in timing) for p in FILES}
    with (ART / "L124_CENSUS.txt").open("x") as f:
        f.write(f"# grep -nE '{TIMING}' at {head}\n# {counts}\n# load {os.getloadavg()}\n" + "\n".join(timing) + "\n")
    cuda = [f"{p}:{n}:{s.strip()[:200]}" for p in FILES for n, s in enumerate(source[p], 1) if "CUDA_VISIBLE_DEVICES" in s]
    found, shown = findings()
    checks = {"cites": all(c["found"] for c in cites.values()), "ruled commands": all(r["rc"] == 0 for r in ruled.values()),
              "suite group files": [k for k in readers if k.startswith("artifacts/")] == [], "findings": shown}
    ok = checks["cites"] and checks["ruled commands"] and all(shown.values())
    ec.write(ART / "K0.json", dict(
        verdict="PASS" if ok else "FAIL", utc=ec.now(), head=head, checks=checks, cites=cites, ruled=ruled, readers=readers, want_uses=want,
        findings_at_start=found, l124=dict(receipt="L124_CENSUS.txt", counts=counts), cuda_visible_devices=cuda, load=os.getloadavg()))
    print("K0", ok, checks, {k: len(v["hits"]) for k, v in ruled.items()}, counts, len(cuda), len(want), {k: len(v) for k, v in readers.items()})
    print(found)


if __name__ == "__main__":
    main()
