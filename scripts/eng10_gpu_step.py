if __name__ == "__main__":
    if __import__("subprocess").run(["forge-gpu-lease-check", "--require-held"]).returncode:
        raise SystemExit(3)

import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_gpu_rows as rows


def schedule(spec):
    if spec["gate"] == "G9":
        return [(label, label[0]) for label in rows.timing_slots()]
    if spec["gate"] == "G7":
        return [(spec["group"], spec["arm"])]
    return [(arm, arm) for arm in spec["builds"]]


# ENG9-B lease-side receipts (2026). Isolated native imports per arm, exact L41 stderr markers.
def worker(spec, home, index, label, arm, limit):
    dest = home / f"data_{index}.json"
    log = home / f"stdout_{index}.log"
    err = home / f"stderr_{index}.log"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    base = [sys.executable, "-B", "-P"]
    if spec["gate"] == "G7":
        argv = base + [str(ec.ROOT / "scripts/eng10_suite.py"), "gpu", arm, label, "--out", str(dest)]
    else:
        env.update(TC_APA_SP="1", APA_FXTC1_VARIANT="2")
        if spec["gate"] == "G8":
            env["ENG10_MUTANT"] = spec["mutant"]
        argv = base + [str(ec.ROOT / "scripts/eng10_gpu_rows.py"), spec.get("row_gate", spec["gate"]), arm, str(dest)]
        if spec["gate"] == "G9":
            argv += ["--size", str(spec["size"])]
    started = ec.now()
    with log.open("x") as stdout, err.open("x") as stderr:
        proc = subprocess.run(argv, cwd=ec.ROOT, env=env, stdout=stdout, stderr=stderr, timeout=limit)
    marks = [s for s in err.read_text(errors="replace").splitlines() if s.startswith("ENG10_MUTANT_LINE ")]
    row = dict(label=label, arm=arm, argv=argv, rc=proc.returncode, start=started, end=ec.now(),
               markers=marks, stdout=str(log), stderr=str(err))
    if dest.is_file():
        row["payload"] = ec.read(dest)
    if proc.returncode or not dest.is_file():
        row["first_unmet"] = (err.read_text(errors="replace")[-900:] or "worker receipt missing or incomplete").replace(
            str(Path.home()), "$HOME")
    return row


# Linux getrusage (4.3BSD, 1986), ENG10 serial children and conservative sum of high-water marks.
def memory():
    peaks = [resource.getrusage(who).ru_maxrss * 1024 for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return dict(peak_host_bytes=sum(peaks), self_peak_bytes=peaks[0], largest_child_peak_bytes=peaks[1],
                peak_method="getrusage RSS self plus max waited child, summed high-water marks")


def refuse(name, reason):
    raise SystemExit(f"eng10_gpu_step: no valid ENG10_PREFLIGHT ticket ({reason}), launch this line with: "
                     f"python3 -B -P scripts/eng10_gpu_line.py run {name}")


def used(name, home):
    found = [n for n in ("launch.json", "lease_started.json", "RESULT.json") if os.path.lexists(home / n)]
    found += sorted(p.name for p in home.glob("data_*.json"))
    return found + (["a result for this line"] if os.path.lexists(lines.result_path(name)) else [])


def lead_ticket(name):
    if not os.environ.get("ENG10_PREFLIGHT"):
        refuse(name, "not set")
    path = Path(os.environ["ENG10_PREFLIGHT"]).resolve()
    if not path.is_relative_to(ec.TMP) or path.name != "preflight.json":
        refuse(name, "not a lead preflight path")
    try:
        ticket = ec.read(path)
    except (OSError, ValueError) as exc:
        refuse(name, type(exc).__name__)
    if not isinstance(ticket, dict) or ticket.get("line") != name:
        refuse(name, "not for this line")
    found = used(name, path.parent)
    if found:
        refuse(name, "already used, found " + found[0])
    return path.parent, ticket


def main(name):
    home, ticket = lead_ticket(name)
    try:
        pre = lines.preflight(name)
    except (KeyError, OSError, ValueError) as exc:
        refuse(name, "preflight " + " ".join(str(exc).split()).replace(str(Path.home()), "$HOME"))
    spec = lines.definition(name)[1]
    if not all(k in ticket and ticket[k] == v for k, v in pre.items() if k != "utc"):
        refuse(name, "pre-lease evidence mismatch")
    try:
        ec.write(home / "lease_started.json", dict(line=name, utc=ec.now()))
    except FileExistsError:
        refuse(name, "already used, found lease_started.json")
    start = time.monotonic()
    result = dict(line=name, gate=spec["gate"], modules=pre["modules"], plan_sha256=pre["plan_sha256"],
                  preflight=ticket, lease_checked=True, started=ec.now(), runs=[], complete=False)
    try:
        if spec["gate"] == "G9":
            samples = ticket["quiet_samples"]
            result.update(load_start=lines.load_snapshot(), quiet=samples[-1]["quiet"])
            result["quiet"] &= result["load_start"]["quiet"]
        for index, (label, arm) in enumerate(schedule(spec)):
            limit = spec["timeout"] - 8 - (time.monotonic() - start)
            ec.require(limit > 0, "inner timeout budget")
            run = worker(spec, home, index, label, arm, limit)
            result["runs"].append(run)
            ec.require(not run.get("first_unmet") and run["rc"] == 0, str(run.get("first_unmet", "worker error")))
        result["complete"] = True
    except Exception as exc:
        result["first_unmet"] = f"{type(exc).__name__} {exc}".replace(str(Path.home()), "$HOME")
    if spec["gate"] == "G9":
        result.update(load_end=lines.load_snapshot())
    result.update(ended=ec.now(), **memory())
    out = lines.result_path(name)
    ec.write(out, result)
    print(name, "complete", result["complete"], "result", os.path.abspath(out), result.get("first_unmet", ""))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
