"""ENG9B-F1 L79 lease side: each staged line's sealed argv with the NVIDIA device nodes absent and
CUDA_VISIBLE_DEVICES=99, a host-only forge-gpu-lease-check first on PATH, and tmpfs over its output folders.

  python3 -B -P scripts/eng9b_f1_lease_side.py <line> [<line> ...]     -> artifacts/eng9b_f1/LEASE_SIDE.json (merged)

Prior art: bubblewrap (bwrap) namespaces; scripts/eng9b_lease_side.py (round 1, copied and edited). No other prior art
known to me.
"""
import datetime
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = "/mnt/ForgeRealm/tmp/eng9bf1_tmp/leasebin"
CHECK = "#!/bin/sh\nfor n in /dev/nvidia*; do [ -e \"$n\" ] && { echo 'GPU visible: refusing' >&2; exit 1; }; done\nexit 0\n"


def summarize(r):
    return {"result_summary": {k: r.get(k) for k in ("kind", "series", "modules", "runner_exit", "runner_timeout_420s",
                                                     "CUDA_VISIBLE_DEVICES", "child")}}


def main():
    os.makedirs(BIN, exist_ok=True)
    with open(os.path.join(BIN, "forge-gpu-lease-check"), "w") as f:
        f.write(CHECK)
    os.chmod(os.path.join(BIN, "forge-gpu-lease-check"), 0o755)
    lines = json.load(open(os.path.join(ROOT, "artifacts/eng9b_f1/GPU_LINES.json")))["lines"]
    out_path = os.path.join(ROOT, "artifacts/eng9b_f1/LEASE_SIDE.json")
    res = json.load(open(out_path)) if os.path.exists(out_path) else {"method": __doc__, "rows": {}}
    for name in sys.argv[1:]:
        argv = lines[name]["command"].split(" -- ", 1)[1]
        sealed = ["artifacts/eng9b_f1/gpu", f"artifacts/eng9b_f1/suite/{lines[name]['series']}"]
        for s in sealed:
            os.makedirs(os.path.join(ROOT, s), exist_ok=True)
        cmd = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev", "--chdir", ROOT]
        for s in sealed:
            cmd += ["--tmpfs", os.path.join(ROOT, s)]
        shell = f"{argv}; rc=$?; cat artifacts/eng9b_f1/gpu/{name}/RESULT.json 2>/dev/null; exit $rc"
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
        res["rows"][name] = dict(summarize(result or {}), sealed_argv=argv, bwrap=cmd, PATH_first=BIN,
                                 exit=p.returncode, timeout_exit_124=p.returncode == 124, start=t0,
                                 end=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                 result_json_present=result is not None, nvidia_nodes_inside="absent (--dev /dev)",
                                 stdout_tail=text[-1200:], stderr_tail=p.stderr[-800:],
                                 worktree_writes="none: tmpfs over " + ", ".join(sealed))
        print(name, "exit", p.returncode, "result", result is not None, flush=True)
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
