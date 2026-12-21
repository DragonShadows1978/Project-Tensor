"""ENG9-C L79 lease side: scripts/eng9a_f1_lease_side.py with this round's lines, receipts, scratch and sealed folders."""
# Prior art: bubblewrap (bwrap) namespaces; ENG5/ENG6/ENG9-A lease-side runs (this repo). No other prior art known to me.
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = "/tmp/eng9c_tmp/leasebin"
CHECK = "#!/bin/sh\nfor n in /dev/nvidia*; do [ -e \"$n\" ] && { echo 'GPU visible: refusing' >&2; exit 1; }; done\nexit 0\n"


def main():
    os.makedirs(BIN, exist_ok=True)
    with open(os.path.join(BIN, "forge-gpu-lease-check"), "w") as f:
        f.write(CHECK)
    os.chmod(os.path.join(BIN, "forge-gpu-lease-check"), 0o755)
    lines = json.load(open(os.path.join(ROOT, "artifacts/eng9c/GPU_LINES.json")))["lines"]
    out_path = os.path.join(ROOT, "artifacts/eng9c/LEASE_SIDE.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"method": __doc__, "rows": {}}
    for name in sys.argv[1:]:
        argv = lines[name]["command"].split(" -- ", 1)[1]
        sealed = ["artifacts/eng9c/gpu"] + (
            [f"artifacts/eng9c/suite/gpu_{name[4]}"] if name.startswith("gpu_") else [])
        for s in sealed:
            os.makedirs(os.path.join(ROOT, s), exist_ok=True)
        cmd = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev", "--chdir", ROOT]
        for s in sealed:
            cmd += ["--tmpfs", os.path.join(ROOT, s)]
        shell = f"{argv}; rc=$?; cat artifacts/eng9c/gpu/{name}/RESULT.json 2>/dev/null; exit $rc"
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
        res["method"] = __doc__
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
            "gc7_gc8_children": {k: {"exit": v.get("exit"), "module_sha256": v.get("module_sha256"), "arm": v.get("arm"),
                                 "stderr_tail": (v.get("stderr_tail") or "")[-300:]}
                             for k, v in ((result or {}).get("children") or {}).items()},
            "gc4_arms": {k: {"pytest_exit": v.get("pytest_exit"), "module_sha256": v.get("module_sha256"),
                             "outcome_counts": {o: list((v.get("outcomes") or {}).values()).count(o)
                                                for o in set((v.get("outcomes") or {}).values())}}
                         for k, v in ((result or {}).get("arms") or {}).items()},
            "nvidia_nodes_inside": "absent (--dev /dev)", "stdout_tail": text[-1200:], "stderr_tail": p.stderr[-800:],
            "gc9": None if not result or "processes" not in result else {
                "quiet_gate": {k: v for k, v in result["quiet_gate"].items() if k != "checks"},
                "processes": len(result["processes"]), "exits": sorted({p["exit"] for p in result["processes"]}),
                "complete": result.get("complete"), "median_C_over_B": result.get("median_C_over_B"),
                "median_B2_over_B1": result.get("median_B2_over_B1")},
            "worktree_writes": "none: tmpfs over " + ", ".join(sealed)}
        print(name, "exit", p.returncode, "result", result is not None, flush=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
