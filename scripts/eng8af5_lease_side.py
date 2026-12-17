"""ENG8A-F5 copy of scripts/eng8af4_lease_side.py (paths moved to artifacts/eng8a_f5 and /tmp/eng8af5_tmp; sealed suite dir gpu_J; a tmpfs over /tmp/eng8af5_pt too, so no pytest basetemp a staged line writes is left behind). ENG8A-F4 copy of scripts/eng8af3_lease_side.py (paths moved to artifacts/eng8a_f4 and /tmp/eng8af4_tmp; sealed suite dir gpu_I). ENG8A-F3 copy of scripts/eng8af2_lease_side.py (paths moved to artifacts/eng8a_f3 and /tmp/eng8af3_tmp; sealed suite dir gpu_H). ENG8A-F2 copy of scripts/eng8af1_lease_side.py (paths moved to artifacts/eng8a_f2 and /tmp/eng8af2_tmp). ENG8A-F1 copy of scripts/eng8a_lease_side.py (paths moved to artifacts/eng8a_f2 and /tmp/eng8af2_tmp; listed in
artifacts/eng8a_f2/COPIED_SCRIPTS.json). ENG8-A L79 lease side: run a staged line's sealed argv (the part after `forge-gpu-run --`) from the worktree root
under `bwrap --dev-bind / / --dev /dev` (no NVIDIA device nodes), with a host-only forge-gpu-lease-check stand-in first
on PATH (exit 0 only when no /dev/nvidia* node is visible, else 1), and tmpfs mounts over the line's sealed output
folders so nothing lands in the worktree. CUDA_VISIBLE_DEVICES stays 99 (L58), so pytest GPU rows skip and engine
CUDA calls fail with no device; the run shows the step's own plumbing (lease check, write-once dir, L103 module check,
row children, RESULT.json) end to end.

  python3 -B -P scripts/eng8af2_lease_side.py <line> [<line> ...]   -> artifacts/eng8a_f2/LEASE_SIDE.json (merged)

Prior art: bubblewrap (bwrap) namespaces; ENG5/ENG6 lease-side runs (this repo). No other prior art known to me.
"""
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = "/tmp/eng8af5_tmp/leasebin"
CHECK = "#!/bin/sh\nfor n in /dev/nvidia*; do [ -e \"$n\" ] && { echo 'GPU visible: refusing' >&2; exit 1; }; done\nexit 0\n"


def main():
    os.makedirs(BIN, exist_ok=True)
    with open(os.path.join(BIN, "forge-gpu-lease-check"), "w") as f:
        f.write(CHECK)
    os.chmod(os.path.join(BIN, "forge-gpu-lease-check"), 0o755)
    lines = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/GPU_LINES.json")))["lines"]
    out_path = os.path.join(ROOT, "artifacts/eng8a_f5/LEASE_SIDE.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"method": __doc__, "rows": {}}
    for name in sys.argv[1:]:
        argv = lines[name]["command"].split(" -- ", 1)[1]
        sealed = ["artifacts/eng8a_f5/gpu"] + (["artifacts/eng8a_f5/suite/gpu_J"] if name.startswith("gpu_") else [])
        for s in sealed:
            os.makedirs(os.path.join(ROOT, s), exist_ok=True)
        cmd = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev", "--chdir", ROOT]
        for s in sealed:
            cmd += ["--tmpfs", os.path.join(ROOT, s)]
        os.makedirs("/tmp/eng8af5_pt", exist_ok=True)
        cmd += ["--tmpfs", "/tmp/eng8af5_pt"]
        shell = f"{argv}; rc=$?; cat artifacts/eng8a_f5/gpu/{name}/RESULT.json 2>/dev/null; exit $rc"
        env = dict(os.environ, PATH=BIN + os.pathsep + os.environ["PATH"], CUDA_VISIBLE_DEVICES="99",
                   PYTHONDONTWRITEBYTECODE="1")
        t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
        p = subprocess.run(cmd + ["sh", "-c", shell], env=env, capture_output=True, text=True, timeout=620)
        text = p.stdout
        i = text.find('{\n "line"')
        result = None
        if i >= 0:
            try:
                result = json.loads(text[i:])
            except ValueError:
                result = None
        rows = (result or {}).get("rows") or []
        res["rows"][name] = {
            "sealed_argv": argv, "bwrap": cmd, "PATH_first": BIN, "exit": p.returncode, "timeout_exit_124": p.returncode == 124,
            "start": t0, "result_json_present": result is not None,
            "result_summary": None if result is None else {k: result.get(k) for k in
                                                          ("kind", "module_sha256", "runner_exit", "exit", "CUDA_VISIBLE_DEVICES")},
            "row_exits": {r["row"]: r["exit"] for r in rows},
            "nvidia_nodes_inside": "absent (--dev /dev)", "stdout_tail": text[-1200:], "stderr_tail": p.stderr[-800:],
            "worktree_writes": "none: tmpfs over " + ", ".join(sealed) + " and /tmp/eng8af5_pt"}
        print(name, "exit", p.returncode, "result", result is not None, flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
