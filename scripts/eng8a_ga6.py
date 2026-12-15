"""ENG8-A GA6: write-confinement audit of tensor_cuda/tests/test_eng6_operand_contracts.py (survey 6.3, order L46).

  python3 -B -P scripts/eng8a_ga6.py <label> <tree> [--direct]

Runs the test file from <tree> (a suite tree, or a mutant tree) under `strace -f` with a fresh --basetemp and TMPDIR
under /tmp/eng8a_ga6/<label>/, CUDA_VISIBLE_DEVICES empty (the ENG6 module skips itself otherwise and its probe refuses;
the GPU stays hidden). --direct runs scripts/eng6_probe.py itself with no --shim-dir (its default) on two rows instead.
Writes are attributed to the traced process tree by path: every openat/open/creat with a write or create flag, mkdir,
mkdirat, rename, renameat, renameat2 (both paths). Allowed: the run's --basetemp and TMPDIR, and /dev/. Relative paths
resolve against the run's cwd (TMPDIR); any chdir is listed. write(2, ...) lines holding ENG8_MUTANT_LINE are listed
as markers. Result: artifacts/eng8a/ga6/<label>.json.

Prior art: strace(1) syscall tracing; ENG5's L64 read audit (PEP 578 hooks, this repo). No other prior art known.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND")
CALL = re.compile(r'^(\d+)\s+(openat|open|creat|mkdir|mkdirat|rename|renameat|renameat2|chdir|write)\((.*)\)\s+=\s+(-?\d+)')


def strings(args):
    return re.findall(r'"((?:[^"\\]|\\.)*)"', args)


def main():
    label, tree = sys.argv[1], os.path.abspath(sys.argv[2])
    base = f"/tmp/eng8a_ga6/{label}"
    reparse = "--reparse" in sys.argv
    if not reparse:
        os.makedirs(base)
    bt, tmp = os.path.join(base, "basetemp"), os.path.join(base, "tmpdir")
    if not reparse:
        os.makedirs(tmp)
    log = os.path.join(base, "strace.log")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.path.join(tree, "tensor_cuda"))
    trace = "openat,open,creat,mkdir,mkdirat,rename,renameat,renameat2,chdir,write"
    if "--direct" in sys.argv:
        cmd = [sys.executable, "-B", "-P", os.path.join(tree, "scripts/eng6_probe.py"), os.path.join(tree, "tensor_cuda"),
               os.path.join(tmp, "direct_rows.json"), "apa_int4_decode_plan-f3_fixed_S_intmax", "apa_int4_decode_plan-f3_wave_S_intmax"]
    else:
        cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp=" + bt,
               "--rootdir=" + tree, os.path.join(tree, "tensor_cuda/tests/test_eng6_operand_contracts.py")]
    if reparse:
        prev = json.load(open(os.path.join(ROOT, f"artifacts/eng8a/ga6/{label}.json")))
        p = subprocess.CompletedProcess(cmd, prev["exit"], prev["pytest_tail"], prev["stderr_tail"])
    else:
        p = subprocess.run(["strace", "-f", "-qq", "-s", "256", "-e", "trace=" + trace, "-o", log] + cmd, cwd=tmp,
                           env=env, capture_output=True, text=True, timeout=1700)
    writes, chdirs, markers = [], [], []
    for line in open(log, errors="replace"):
        m = CALL.match(line)
        if not m:
            continue
        pid, call, args, ret = m.group(1), m.group(2), m.group(3), int(m.group(4))
        if call == "write":
            if "ENG8_MUTANT_LINE" in args:
                markers.append(line.strip()[:200])
            continue
        if ret < 0:
            continue
        s = strings(args)
        if call == "chdir":
            chdirs.append(line.strip())
            continue
        if call in ("openat", "open") and not any(f in args for f in WRITE_FLAGS):
            continue
        for path in (s if call.startswith("rename") else s[:1]):
            full = os.path.normpath(path if path.startswith("/") else os.path.join(tmp, path))
            writes.append({"pid": int(pid), "call": call, "path": full})
    allowed = (bt + os.sep, tmp + os.sep, "/dev/")
    outside = sorted({w["path"] for w in writes if not (w["path"] + os.sep).startswith(allowed)
                      and w["path"] not in (bt, tmp)})
    disk = [o for o in outside if not o.startswith(("/proc/", "/dev/"))]
    res = {"label": label, "tree": tree, "command": cmd, "cwd": tmp, "basetemp": bt, "TMPDIR": tmp,
           "trace": trace, "exit": p.returncode, "pytest_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-800:],
           "write_events": len(writes), "outside_allowed": outside, "outside_allowed_on_disk": disk,
           "pseudo_fs_rule": "writes under /proc/ (thread names) and /dev/ are kernel interfaces, not files; listed above", "chdir": chdirs, "markers": markers,
           "strace_log": log, "reparsed": reparse, "verdict": "CONFINED" if not disk else "WRITES_OUTSIDE"}
    os.makedirs(os.path.join(ROOT, "artifacts/eng8a/ga6"), exist_ok=True)
    with open(os.path.join(ROOT, f"artifacts/eng8a/ga6/{label}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(label, res["verdict"], "exit", p.returncode, "writes", len(writes), "outside on disk", disk[:8], "markers",
          len(markers))


if __name__ == "__main__":
    main()
