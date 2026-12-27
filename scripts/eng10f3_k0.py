"""ENG10-F3 K0 census at the start commit."""
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec

ART = ec.ROOT / "artifacts/eng10_f3"
FIX5, DLPACK = "tc_signal/tests/test_fix5_findings.py", "tensor_cuda/tests/test_dlpack.py"
OPERAND, HEADER, BINDINGS = "tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h", "tensor_cuda/src/bindings.cpp"
NODE = "test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit"
FIXED = "all(abs(a - b) < 0.5 for a, b in zip(lines, want))"
CITES = [
    ("fix5 _census", FIX5, 267, "def _census(path, sleep_s, env=None):"), ("fix5 want", FIX5, 268, "[5.0, 10.0]"),
    ("fix5 printed lines", FIX5, 282, "_DIAG_RE.findall(r.stderr)"), ("fix5 fixed instants", FIX5, 286, FIXED),
    ("fix5 _DIAG_RE", FIX5, 67, "_DIAG_RE = "), ("dlpack test", DLPACK, 1298, "def " + NODE), ("dlpack want", DLPACK, 1299, "[5.0, 10.0]"),
    ("dlpack count argument", DLPACK, 1300, "str(len(want))"), ("dlpack printed lines", DLPACK, 1311, "_DIAG_RE.findall(r.stderr)"),
    ("dlpack fixed instants", DLPACK, 1313, FIXED), ("dlpack _DIAG_RE", DLPACK, 1283, "_DIAG_RE = "),
    ("signal schedule", OPERAND, 298, "const auto waited = now - t0;"), ("signal schedule next", OPERAND, 299, "next = now + (waited > tick ? waited : tick);"),
    ("signal poll schedule", OPERAND, 321, "const auto waited = now - t0;"), ("signal poll next", OPERAND, 322, "next = now + (waited > tick ? waited : tick);"),
    ("signal device schedule", OPERAND, 1155, "const auto waited = now - s.t0;"), ("signal device next", OPERAND, 1157, "s.next = now + (waited > tick ? waited : tick);"),
    ("core lock schedule", BINDINGS, 1053, "next = now + (waited > tick ? waited : tick);"),
    ("core schedule", BINDINGS, 1108, "const auto tick = "), ("core schedule next", BINDINGS, 1109, "next = now + (waited > tick ? waited : tick);"),
    ("signal contract", HEADER, 241, "After `first_diag_s` seconds it writes"), ("signal contract doubling", HEADER, 242, "each time the time waited has doubled"),
    ("core contract", BINDINGS, 990, "each later one"), ("core contract doubling", BINDINGS, 991, "when the time waited has doubled since the previous one")]
TIMING = r"perf_counter|monotonic|time\.time\(\)|sleep\(|timeout="


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ec.ROOT, text=True, timeout=120)


def grep(head, pattern, *paths, fixed=True):
    p = subprocess.run(["git", "--no-optional-locks", "grep", "-n", "-F" if fixed else "-E", "-e", pattern, head, "--", *paths],
                       cwd=ec.ROOT, capture_output=True, text=True, timeout=120)
    ec.require(p.returncode in (0, 1), p.stderr)
    return [s.removeprefix(head + ":")[:300] for s in p.stdout.splitlines()]


def main():
    ec.check_cpu()
    head = git("rev-parse", "HEAD").strip()
    ec.require(not git("diff", "--name-only", "HEAD", "--", FIX5, DLPACK), "a changed test file was edited before K0")
    source = {p: git("show", f"{head}:{p}").splitlines() for p in (FIX5, DLPACK, OPERAND, HEADER, BINDINGS)}
    cites = {name: dict(cite=f"{path}:{line}", text=source[path][line - 1].strip()[:300], found=text in source[path][line - 1])
             for name, path, line, text in CITES}
    tracked = ("scripts", "tensor_cuda/tests", "tc_signal/tests", "artifacts/eng10_f2/suite")
    census = r"(^|[^A-Za-z0-9_])_census\("
    readers = {"_census(": grep(head, census, "tc_signal/tests", fixed=False),
               "_DIAG_RE": grep(head, "_DIAG_RE", "tc_signal/tests", "tensor_cuda/tests", "scripts"),
               "_census( as a substring of other names": sorted(
                   set(grep(head, "_census(", "tc_signal/tests")) - set(grep(head, census, "tc_signal/tests", fixed=False))),
               "_census( and _DIAG_RE elsewhere": [s for t in (census, "_DIAG_RE") for s in grep(head, t, *tracked, fixed=False)
                                                   if not s.startswith((FIX5, DLPACK))]}
    files = [p for root in ("scripts", "tensor_cuda/tests", "artifacts/eng10_f2") for p in sorted((ec.ROOT / root).rglob("*"))
             if p.is_file() and p.suffix in (".py", ".json", ".txt", ".sh", ".md") and p.name != "eng10f3_k0.py"]
    node = {os.path.relpath(p, ec.ROOT): n for p in files if (n := p.read_text(errors="replace").count(NODE))}
    ids = {}
    for name in ("f1_dlpack_cpu", "f2_dlpack_cpu"):
        rows = ec.read(ec.ROOT / "artifacts/eng10_f2/suite" / (name + ".json"))["rows"]
        ids[name] = {k: v for k, v in rows.items() if NODE in k}
    production = {}
    for path, line, start in ((FIX5, 248, 286), (DLPACK, 1276, 1313)):
        text = git("show", f"{ec.BASE}:{path}").splitlines()[line - 1].strip()
        production[f"{path}:{line}"] = dict(text=text, equals_start_line=start, same=text == source[path][start - 1].strip())
    timing = grep(head, TIMING, FIX5, DLPACK, fixed=False)
    counts = {p: sum(s.startswith(p) for s in timing) for p in (FIX5, DLPACK)}
    with (ART / "L124_CENSUS.txt").open("x") as f:
        f.write(f"# git grep -n -E '{TIMING}' {head} -- {FIX5} {DLPACK}\n# {counts}\n" + "\n".join(timing) + "\n")
    failing = (ec.ROOT / "artifacts/eng10_f2/lead_run/f2_E_signal2_r2.stdout_0.txt").read_text()
    printed = re.findall(r"^E\s.*still running after (\d+\.\d) s", failing, re.M)
    cuda = grep(head, "CUDA_VISIBLE_DEVICES", FIX5, DLPACK)
    checks = {"cites": all(c["found"] for c in cites.values()), "_census 6": len(readers["_census("]) == 6,
              "_DIAG_RE 5": len(readers["_DIAG_RE"]) == 5,
              "no reader elsewhere": not readers["_census( and _DIAG_RE elsewhere"], "node files 5": len(node) == 5,
              "production main carries both checks": all(p["same"] for p in production.values()),
              "L124 24 and 51": list(counts.values()) == [24, 51], "F2 failing lines": printed[:2] == ["5.4", "10.9"]}
    ec.write(ART / "K0.json", dict(
        verdict="PASS" if all(checks.values()) else "FAIL", utc=ec.now(), head=head, checks=checks, cites=cites, readers=readers,
        node=NODE, node_files=node, node_ids=ids, production_main=ec.BASE, production=production,
        l124=dict(receipt="L124_CENSUS.txt", counts=counts), cuda_visible_devices=cuda, f2_r2_printed=printed,
        load=os.getloadavg()))
    print("K0", checks)


if __name__ == "__main__":
    main()
