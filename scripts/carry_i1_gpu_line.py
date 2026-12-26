"""Stage, preflight and dispatch the registered CARRY-I1 lines."""
# Project-Tensor ENG9-M1 (2026), scripts/eng9m1_gpu_line.py:24-205.
# FIPS 180-4 (2015), SHA-256. External source unverified — lead to check.
# CARRY-I1 binds every line to its engines, archive overlays and argv.
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_i1_build import ART, ROOT, ROUND, ROUND1, TMP, check, new_files, now, save, sha
from carry_i1_gpu_rows import batches
from carry_i1_suite import DISPATCH, RULE, checked_tree, read, receipt


MANIFEST = ART / "GPU_LINES.json"
STEP = "scripts/carry_i1_gpu_step.py"
SCRIPT = "scripts/carry_i1_gpu_line.py"
VERDICT = "scripts/carry_i1_gpu_verdict.py"
REGISTRATION = ROUND1 / "EXPECTED_CHANGES.json"
SUFFIX = "_f1" if ROUND else ""
ENV = ["env", "CARRY_I1_ROUND=f1"] if ROUND else []
PYTHON = shlex.join([*ENV, "python3", "-B", "-P"])
DENSE = [f"{DISPATCH}::test_dispatch[dense-{v}-{n}]" for v in ("row", "partition", "invalid") for n in (1, 3)]


def suite_parts():
    names = sorted("tensor_cuda/tests/" + p.name for p in (ROOT/"tensor_cuda/tests").glob("test_apa_*.py"))
    groups = (("ds1", "int4", "ld", "mf1"), ("mf2_1",), ("mf2_2",), ("mf2_mask", "mf2_rule", "om"),
              ("p1", "pf2"), ("phase", "pidv", "selective", "tiled", "value"), ("sp1", "sp2", "sp3"),
              ("sp4", "spd"))
    parts = {}
    for i, prefixes in enumerate(groups, 1):
        files = [p for p in names if Path(p).stem.removeprefix("test_apa_").startswith(prefixes)]
        if not files:
            raise ValueError("empty K7 group")
        parts[f"K7_{i:02d}"] = {"B": files, "E": files + ([DISPATCH, RULE] if i == 5 else [])}
    if sorted(f for part in parts.values() for f in part["B"]) != names:
        raise ValueError("K7 coverage mismatch")
    return parts


def definitions():
    lines = {}
    for name, cases in batches().items():
        fault = name[3:] if name.startswith("K8_") else None
        lines[name + SUFFIX] = dict(kind="mutant" if fault else "identity", cases=cases, mutant=fault,
                           builds=["B", "E", "H", "M"], min=180, timeout=115,
                           basis="ENG10 G2/G3 row budget, two interleaved blocks at most")
    for name, files in suite_parts().items():
        lines[name + SUFFIX] = dict(kind="suite", files=files, builds=["B", "E"], min=480, timeout=450,
                           basis="ENG10 G7 parts, paired APA test groups")
        if ROUND and DISPATCH in files["E"]:
            lines[name + SUFFIX]["required_pass"] = DENSE
    for name, spec in lines.items():
        spec["max"] = 540
        spec["margin"] = 60
        spec["argv"] = ["forge-gpu-run", "--min", str(spec["min"]), "--max", "540",
                        "--label", f"carryi1{ROUND}-" + name, "--", "timeout", str(spec["timeout"]) + "s",
                        "nice", "-n", "19", *ENV, "python3", "-B", "-P", STEP, name]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"timeout 620s nice -n 19 {PYTHON} {SCRIPT} run {name}"
        spec["preflight"] = f"timeout 90s nice -n 19 {PYTHON} {SCRIPT} preflight {name}"
        spec["verdict"] = f"timeout 90s nice -n 19 {PYTHON} {VERDICT} check {name}"
    return lines


def module_pins(spec):
    return {arm: read(ROUND1 / f"BUILD_{arm}.json")["module_sha256"] for arm in spec["builds"]}


def exports():
    return {arm: dict(path=str(checked_tree(arm)), receipt_sha256=sha(receipt("TREE", arm))) for arm in ("B", "E")}


def stage():
    lines = definitions()
    for spec in lines.values():
        spec["module_sha256"] = module_pins(spec)
    data = dict(order=list(lines), cwd=".", lines=lines, created_utc=now(),
                expected_changes_sha256=sha(REGISTRATION),
                script_sha256={p: sha(ROOT / p) for p in new_files()},
                run="Use each lead field from the worktree root. It preflights before issuing the sealed forge argv.",
                after_all=f"timeout 90s nice -n 19 {PYTHON} {VERDICT} all",
                retry="Only on forge exit 75 with no RESULT.json. Never rerun a recorded result or a timeout.",
                limits="Lead MemoryMax=14G. No RLIMIT_AS. Expected host peak under 4 GiB, ENG10 0.48-1.14 GB.",
                evidence="GPU unrun until the lead obtains the card. Stop on a RED control.")
    if ROUND:
        data["exports"] = exports()
    save(MANIFEST, data)
    print(MANIFEST, len(lines))


def preflight(name, check_new=True):
    registered = read(MANIFEST)
    spec = registered["lines"][name]
    actual = definitions()[name]
    actual["module_sha256"] = module_pins(actual)
    if actual != spec or registered["expected_changes_sha256"] != sha(REGISTRATION):
        raise ValueError("changed line or registration")
    if {p: sha(ROOT / p) for p in new_files()} != registered["script_sha256"]:
        raise ValueError("changed script or test")
    if ROUND and registered["exports"] != exports():
        raise ValueError("changed export")
    if check_new and (ART / "gpu" / name / "RESULT.json").exists():
        raise FileExistsError(ART / "gpu" / name / "RESULT.json")
    for arm in spec["builds"]:
        record = check(arm)
        if arm in ("B", "E"):
            checked_tree(arm)
        if record["module_sha256"] != spec["module_sha256"][arm]:
            raise ValueError(f"L103 mismatch {arm}")
    if not (spec["min"] <= spec["max"]-spec["margin"] and spec["timeout"] < spec["min"]):
        raise ValueError("line budget")
    return spec


def dry(name):
    spec = preflight(name)
    log = TMP / f"forge_dry_{name}.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log))
    proc = subprocess.run(spec["argv"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    output = (proc.stdout + proc.stderr).replace(os.path.expanduser("~"), "$HOME")
    dry_data = next((json.loads(s.split("DRY RUN", 1)[1]) for s in output.splitlines() if "DRY RUN" in s), {})
    ok = (proc.returncode == 78 and dry_data.get("budget") == 540 and dry_data.get("min") == spec["min"]
          and dry_data.get("max") == 540 and dry_data.get("argv") == spec["argv"][spec["argv"].index("--")+1:]
          and dry_data.get("would_start") and not log.exists())
    row = dict(line=name, time=now(), cwd=str(ROOT), argv=spec["argv"], command=spec["command"], exit=proc.returncode,
               FORGE_GPU_DRY_RUN="1", dry_run_json=dry_data, output=output, log_present=log.exists(),
               preflight=spec["module_sha256"], verdict="PASS" if ok else "RED")
    folder = ART / "gpu_dry"
    folder.mkdir(exist_ok=True)
    save(folder / (name+".json"), row)
    print(name, proc.returncode, row["verdict"], flush=True)
    return row


def run(name):
    spec = preflight(name)
    out = ART / "gpu" / name
    out.mkdir(parents=True, exist_ok=True)
    previous = sorted(out.glob("LINE_RUN_*.json"))
    if previous and read(previous[-1])["forge_exit"] != 75:
        raise RuntimeError("retry refused")
    attempt = f"{len(previous)+1:02d}"
    log = out / f"forge_{attempt}.log"
    with log.open("x") as stream:
        p = subprocess.run(spec["argv"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    rec = dict(line=name, forge_exit=p.returncode, time=now(), argv=spec["argv"], module_sha256=spec["module_sha256"],
               result_present=(out / "RESULT.json").is_file(), log_sha256=sha(log))
    save(out / f"LINE_RUN_{attempt}.json", rec)
    print(out, p.returncode)
    return p.returncode or (0 if rec["result_present"] else 1)


def main(cmd, *args):
    if cmd == "stage":
        stage()
    elif cmd == "preflight":
        print(json.dumps(preflight(*args)["module_sha256"]))
    elif cmd == "dry":
        rows = [dry(n) for n in read(MANIFEST)["order"]]
        save(ART / "DRY_RUNS.json", {r["line"]: dict(exit=r["exit"], verdict=r["verdict"]) for r in rows})
        return int(any(r["verdict"] != "PASS" for r in rows))
    elif cmd == "run":
        return run(*args)
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
