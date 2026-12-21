"""ENG9-A lease side: scripts/eng8m1r2_lease_side.py with the literals listed in artifacts/eng9a/COPIED_SCRIPTS.json changed (receipts, scratch, sealed folders per line, the ga6 child summaries). ENG8-M1 r2 text: lease side (arm P2): scripts/eng8m1_lease_side.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M5 lease side: scripts/eng8hf4_lease_side.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (lines, receipts, scratch). ENG8H-F4 text: (Build H3; scripts/eng8hf3_h2_lease_side.py with the literals in artifacts/eng8m1/r2/copied/eng8m1r2_lease_side.py.diff changed). ENG8H-F3 A1-4 text: scripts/eng8hf3_lease_side.py with lines, arms and receipt names changed to H2. ENG8H-F3 text: L79 lease side (scripts/eng8hf2_lease_side.py with the literals in artifacts/eng8h_f3/copied/eng8hf3_h2_lease_side.py.diff changed; ENG8H-F2 text: scripts/eng8hf1_lease_side.py with literals changed; ENG8H-F1 text: scripts/eng8h_lease_side.py with literals changed): run a staged line's sealed argv (the part after `forge-gpu-run --`) from the worktree root
under `bwrap --dev-bind / / --dev /dev` (no NVIDIA device nodes), with a host-only forge-gpu-lease-check stand-in first
on PATH (exit 0 only when no /dev/nvidia* node is visible, else 1), and tmpfs mounts over the line's sealed output
folders so nothing lands in the worktree. CUDA_VISIBLE_DEVICES stays 99 (L58), so pytest GPU rows skip and engine
CUDA calls fail with no device; the run shows the step's own plumbing (lease check, write-once dir, L103 module check,
row children, RESULT.json) end to end.

  python3 -B -P scripts/eng9a_lease_side.py <line> [<line> ...]     -> artifacts/eng9a/LEASE_SIDE.json (merged)

Prior art: bubblewrap (bwrap) namespaces; ENG5/ENG6 lease-side runs (this repo). No other prior art known to me.
"""
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = "/tmp/eng9a_tmp/leasebin"
CHECK = "#!/bin/sh\nfor n in /dev/nvidia*; do [ -e \"$n\" ] && { echo 'GPU visible: refusing' >&2; exit 1; }; done\nexit 0\n"


def main():
    os.makedirs(BIN, exist_ok=True)
    with open(os.path.join(BIN, "forge-gpu-lease-check"), "w") as f:
        f.write(CHECK)
    os.chmod(os.path.join(BIN, "forge-gpu-lease-check"), 0o755)
    lines = json.load(open(os.path.join(ROOT, "artifacts/eng9a/GPU_LINES.json")))["lines"]
    out_path = os.path.join(ROOT, "artifacts/eng9a/LEASE_SIDE.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"method": __doc__, "rows": {}}
    for name in sys.argv[1:]:
        argv = lines[name]["command"].split(" -- ", 1)[1]
        sealed = ["artifacts/eng9a/gpu"] + (
            [f"artifacts/eng9a/suite/gpu_{name[4]}"] if name.startswith("gpu_") else [])
        for s in sealed:
            os.makedirs(os.path.join(ROOT, s), exist_ok=True)
        cmd = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev", "--chdir", ROOT]
        for s in sealed:
            cmd += ["--tmpfs", os.path.join(ROOT, s)]
        shell = f"{argv}; rc=$?; cat artifacts/eng9a/gpu/{name}/RESULT.json 2>/dev/null; exit $rc"
        env = dict(os.environ, PATH=BIN + os.pathsep + os.environ["PATH"], CUDA_VISIBLE_DEVICES="99",
                   PYTHONDONTWRITEBYTECODE="1")
        t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
        p = subprocess.run(cmd + ["sh", "-c", shell], env=env, capture_output=True, text=True, timeout=560)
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
                                                          ("kind", "module_sha256", "runner_exit", "exit", "CUDA_VISIBLE_DEVICES",
                                                           "series")},
            "row_exits": {(f"{r['key']} {r['mode']}" if "key" in r else r.get("row")): r.get("exit", r.get("probe_exit"))
                          for r in rows},
            "xent_child_exit": (result or {}).get("child_exit"), "xent_stderr_tail": ((result or {}).get("stderr_tail") or "")[-300:],
            "row_messages": {f"{r['key']} {r['mode']}": (r.get("row") or {}).get("message") for r in rows if "key" in r},
            "ga6_children": {k: {"exit": v.get("exit"), "module_sha256": v.get("module_sha256"),
                                 "stderr_tail": (v.get("stderr_tail") or "")[-300:]}
                             for k, v in ((result or {}).get("children") or {}).items()},
            "ga3_arms": {k: {"pytest_exit": v.get("pytest_exit"), "module_sha256": v.get("module_sha256"),
                             "outcome_counts": {o: list((v.get("outcomes") or {}).values()).count(o)
                                                for o in set((v.get("outcomes") or {}).values())}}
                         for k, v in ((result or {}).get("arms") or {}).items()},
            "nvidia_nodes_inside": "absent (--dev /dev)", "stdout_tail": text[-1200:], "stderr_tail": p.stderr[-800:],
            "worktree_writes": "none: tmpfs over " + ", ".join(sealed)}
        print(name, "exit", p.returncode, "result", result is not None, flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
