"""Seal, preflight and dispatch ENG10 lead lines."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
from eng10_build import check_tree
import eng10_gpu_rows as rows
import eng10_suite as suite

PLAN = ec.ART / "GPU_LINES.json"
EXPECTED = "3673cd7ce943717bab1bc9b00f395a7f500d3b3268f46b7ef26327695c8ac13f"
F1_PLAN = suite.F1_ART / "GPU_LINES.json"
F2_PLAN = suite.F2_ART / "GPU_LINES.json"
F3_PLAN = suite.F3_ART / "GPU_LINES.json"
F4_PLAN = suite.F4_ART / "GPU_LINES.json"
PLANS = {"": PLAN, suite.F1: F1_PLAN, suite.F2: F2_PLAN, suite.F3: F3_PLAN, suite.F4: F4_PLAN}
BUDGET = {suite.F3: dict(lo=540, hi=600), suite.F4: dict(lo=540, hi=600)}
ESTIMATE = {suite.F3: "F2 lead runs of these parts took 30.2 to 406.7 s and peaked at 0.48 to 1.14 GB of host memory.",
            suite.F4: "F3 lead runs of these parts took 39.3 to 321.0 s and peaked at 0.48 to 1.14 GB of host memory."}


def make_line(name, gate, arms, lo=None, hi=540, **kw):
    lo = lo or (480 if gate in ("G7", "G9") else 180)
    inner = ["timeout", str(lo - 20) + "s", "nice", "-n", "19", "python3", "-B", "-P",
             "scripts/eng10_gpu_step.py", name]
    argv = ["forge-gpu-run", "--min", str(lo), "--max", str(hi), "--margin", "60",
            "--label", "eng10-" + name, "--", *inner]
    return dict(gate=gate, builds=arms, min=lo, max=hi, margin=60, timeout=lo - 20,
                argv=argv, command=shlex.join(argv), inner=inner,
                launch="python3 -B -P scripts/eng10_gpu_line.py run " + name, **kw)


# ENG9-B (2026) GW3 dry runs and ENG9-M1 (2026) suite parts. ENG10 checks the exact argv and modules.
def specs():
    lines = {}
    def add(name, gate, arms, **kw):
        lines[name] = make_line(name, gate, arms, **kw)
    add("g2", "G2", ["B", "E", "M"], hooks=False)
    add("g2_hooks", "G2", ["BH", "EH"], hooks=True)
    add("g3", "G3", ["B", "E", "M"])
    for name in (*rows.A_MUTANTS, *rows.B_MUTANTS):
        add(name, "G8", ["M"], mutant=name, row_gate="G2" if name in rows.A_MUTANTS else "G3")
    for part in suite.PARTS:
        for arm in ("B", "E"):
            add("g7_" + arm + "_" + part, "G7", [arm, "S"], group=part, arm=arm)
    for size in (4096, 32768):
        add("g9_" + str(size), "G9", ["B", "E"], size=size)
    return lines


def round_specs(prefix):
    rows = [(prefix + "g7_" + arm + "_terrain_parent", arm, "terrain_parent") for arm in ("B", "E")]
    rows += [(f"{prefix}E_{part}_r{n}", "E", part) for part in ("signal2", "signal3", "dlpack") for n in (1, 2)]
    budget = BUDGET.get(prefix, {})
    return {name: make_line(name, "G7", [arm, "S"], group=prefix + part, arm=arm, **budget) for name, arm, part in rows}


def f1_specs():
    return round_specs(suite.F1)


def f2_specs():
    return round_specs(suite.F2)


def f3_specs():
    return round_specs(suite.F3)


def f4_specs():
    return round_specs(suite.F4)


def plan_path(name):
    return PLANS[suite.round_of(name)]


def round_hashes(prefix):
    record = suite.export_record("E", prefix)
    source = Path(record["root"])
    hashes = {rel: ec.sha(source / rel) for rel in (*suite.ROUNDS[prefix]["tests"], *suite.f1_scripts(), *ec.PRODUCT)}
    ec.require(all(ec.sha(ec.ROOT / k) == v for k, v in hashes.items()), "source/export mismatch")
    return hashes


def round_stage(prefix):
    ec.check_cpu()
    check_tree(ec.ROOT, ec.build_record("E"))
    modules = {arm: ec.sha(ec.verify(arm)) for arm in ("B", "E", "S")}
    art, plan = suite.art_for(prefix), plan_path(prefix)
    record = art / "SUITE_EXPORT_E.json"
    ec.require(modules["E"] == ec.read(record)["modules"]["E"] and modules["S"] == ec.read(record)["modules"]["S"],
               "round export modules")
    data = dict(base=ec.BASE, tip=ec.read(record)["tip"], utc=ec.now(), cwd="worktree root", modules=modules,
                files=round_hashes(prefix), suite_export_sha256=ec.sha(record),
                expectation_sha256=ec.sha(art / "EXPECTED_CHANGES.json"),
                leader="Use launch for each line in order, one at a time with an available GPU.",
                retry="75 only before lease with no RESULT.json. Completed lines are write-once.",
                estimate=ESTIMATE.get(prefix, "ENG10 lead runs of these parts took 162 to 278 s and peaked under 1.2 GB of host memory."),
                verdict="python3 -B -P scripts/eng10_gpu_verdict.py " + prefix[:-1], lines=round_specs(prefix))
    ec.write(plan, data)
    print("sealed", len(data["lines"]), ec.sha(plan))


def round_definition(name):
    p, art = ec.read(plan_path(name)), suite.art_for(name)
    ec.require(p["base"] == ec.BASE and p["lines"] == round_specs(suite.round_of(name)), "line registration drift")
    ec.require(p["expectation_sha256"] == ec.sha(art / "EXPECTED_CHANGES.json"), "outcome registration drift")
    ec.require(p["suite_export_sha256"] == ec.sha(art / "SUITE_EXPORT_E.json"), "suite export drift")
    return p, p["lines"][name]


def export_hashes():
    source = Path(ec.read(ec.RECHECK / "EXPORT_E.json")["root"])
    paths = (*ec.scripts(), *ec.PRODUCT, *ec.D_FILES, ec.NEW_TEST)
    hashes = {rel: ec.sha(source / rel) for rel in paths}
    ec.require(all(ec.sha(ec.ROOT / k) == v for k, v in hashes.items()), "source/export mismatch")
    return hashes


def stage():
    ec.check_cpu()
    check_tree(ec.ROOT, ec.build_record("E"))
    modules = {arm: ec.sha(ec.verify(arm)) for arm in ("B", "E", "BH", "EH", "M", "S")}
    ec.require(ec.sha(ec.ART / "EXPECTED_CHANGES.json") == EXPECTED, "registration drift")
    data = dict(base=ec.BASE, utc=ec.now(), cwd="worktree root", modules=modules, files=export_hashes(),
                expectation_sha256=EXPECTED, census={k: ec.sha(ec.ART / (k + "_CENSUS.json")) for k in ("A", "B")},
                leader="Use launch for each line in order, one at a time with an available GPU and no ambient mutant.",
                retry="75 only before lease with no RESULT.json. Completed lines are write-once.",
                estimate="ENG9-B GB3/GB4 under 120 s. ENG9-M1 GPU partitions under 480 s. Expected host peak under 4 GiB.",
                verdict="python3 -B -P scripts/eng10_gpu_verdict.py", lines=specs())
    ec.write(PLAN, data)
    print("sealed", len(data["lines"]), ec.sha(PLAN))


def definition(name):
    if suite.round_of(name):
        return round_definition(name)
    p = ec.read(PLAN)
    ec.require(p["base"] == ec.BASE and p["lines"] == specs(), "line registration drift")
    ec.require(p["expectation_sha256"] == ec.sha(ec.ART / "EXPECTED_CHANGES.json") == EXPECTED,
               "outcome registration drift")
    ec.require(all(ec.sha(ec.ART / (c + "_CENSUS.json")) == h for c, h in p["census"].items()), "census drift")
    return p, p["lines"][name]


def result_path(name):
    return suite.art_for(name) / "gpu" / name / "RESULT.json"


def preflight(name):
    plan, line = definition(name)
    ec.require(Path.cwd().resolve() == ec.ROOT and not result_path(name).exists(), "cwd or existing result")
    ec.require("ENG10_MUTANT" not in os.environ, "ambient ENG10_MUTANT")
    ec.require(line["min"] <= line["max"] - line["margin"], "inadmissible budget")
    check_tree(ec.ROOT, ec.build_record("E"))
    prefix = suite.round_of(name)
    ec.require((round_hashes(prefix) if prefix else export_hashes()) == plan["files"], "L103 export drift")
    modules = {}
    for arm in line["builds"]:
        rec = ec.build_record(arm)
        check_tree(Path(rec["archive"]["root"]), rec)
        modules[arm] = ec.sha(ec.verify(arm))
        ec.require(modules[arm] == plan["modules"][arm], "sealed module mismatch " + arm)
    if line["gate"] == "G7":
        tree = suite.tree_for(line["arm"], line["group"])
        ec.require(suite.files(tree, line["group"], True), "empty G7 group")
    return dict(line=name, utc=ec.now(), modules=modules, plan_sha256=ec.sha(plan_path(name)),
                cwd=os.path.abspath(os.getcwd()), export_checked=True)


# ENG10 L170 (2026) quiet rule over Linux procfs (1992). Record only the two requested shims.
def load_snapshot():
    shims = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            comm = (p / "comm").read_text().strip()
            argv = (p / "cmdline").read_bytes().split(b"\0")[:4]
        except (OSError, UnicodeError):
            continue
        names = {comm, *(os.path.basename(os.fsdecode(a)) for a in argv)}
        for n in ("codex-shim.sh", "agy-shim.sh"):
            if n in names:
                shims.append([int(p.name), n])
    load = os.getloadavg()[0]
    return dict(utc=ec.now(), load1=load, seats=sorted(shims), quiet=not shims and load <= 12)


def quiet_gate():
    samples = []
    for attempt in range(31):
        samples.append(load_snapshot())
        if samples[-1]["quiet"] or attempt == 30:
            break
        time.sleep(60)
    return samples


def dry(name):
    ec.check_cpu()
    pre = preflight(name)
    line = definition(name)[1]
    home = Path(tempfile.mkdtemp(prefix="dry_" + name + "_", dir=ec.TMP))
    log = home / "forge.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log), TMPDIR=str(home))
    p = subprocess.run(line["argv"], cwd=ec.ROOT, env=env, capture_output=True, text=True, timeout=60)
    output = (p.stdout + p.stderr).replace(str(Path.home()), "$HOME").splitlines()
    prefix = "forge-gpu-run: DRY RUN "
    msgs = [json.loads(s[len(prefix):]) for s in output if s.startswith(prefix)]
    msg = msgs[0] if len(msgs) == 1 else {}
    valid = (p.returncode == 78 and not log.exists() and msg.get("argv") == line["inner"]
             and msg.get("label") == "eng10-" + name and msg.get("would_start") is True
             and msg.get("self_leasing") is False and msg.get("budget", 0) >= line["min"]
             and all(msg.get(k) == line[k] for k in ("min", "max", "margin")))
    data = dict(name=name, command=line["command"], preflight=pre, exit=p.returncode,
                dry_run=msg, lease_record=log.exists(), stdout_stderr=output, verdict="PASS" if valid else "FAIL")
    ec.write(suite.art_for(name) / "gpu_dry" / (name + ".json"), data)
    print(name, p.returncode, msg.get("budget"), data["verdict"], flush=True)
    return valid


def run(name):
    pre = preflight(name)
    line = definition(name)[1]
    ec.require(os.getenv("FORGE_GPU_DRY_RUN", "") in ("", "0"), "use dry for a rehearsal")
    ec.require(os.getenv("CUDA_VISIBLE_DEVICES") not in ("", "99", "-1"), "lead GPU environment required")
    if line["gate"] == "G9":
        samples = quiet_gate()
        pre = preflight(name)
        pre["quiet_samples"] = samples
    if line["gate"] == "G7":
        pre["resources"] = ec.floor(name, art=suite.art_for(name))
    home = Path(tempfile.mkdtemp(prefix="lead_" + name + "_", dir=ec.TMP))
    ticket = home / "preflight.json"
    ec.write(ticket, pre)
    env = dict(os.environ, ENG10_PREFLIGHT=str(ticket), TMPDIR=str(home), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(line["argv"], cwd=ec.ROOT, env=env)
    exists = result_path(name).is_file()
    retry = proc.returncode == 75 and not exists and not (home / "lease_started.json").exists()
    ec.write(home / "launch.json", dict(rc=proc.returncode, result=exists, retry_allowed=retry))
    print(name, "exit", proc.returncode, "retry_allowed", retry, str(home))
    return proc.returncode if proc.returncode else (0 if exists else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("stage", "stage-f1", "stage-f2", "stage-f3", "stage-f4", "dry", "preflight", "run"))
    p.add_argument("name", nargs="?", choices=[*specs(), *f1_specs(), *f2_specs(), *f3_specs(), *f4_specs(), "all", "f1", "f2", "f3", "f4"])
    args = p.parse_args()
    if args.action == "stage":
        stage()
    elif args.action in ("stage-f1", "stage-f2", "stage-f3", "stage-f4"):
        round_stage(args.action[-2:] + "_")
    elif args.action == "dry":
        groups = {"all": specs, "f1": f1_specs, "f2": f2_specs, "f3": f3_specs, "f4": f4_specs}
        names = list(groups[args.name]()) if args.name in groups else [args.name]
        checks = [dry(n) for n in names]
        sys.exit(0 if all(checks) else 1)
    elif args.action == "preflight":
        print(json.dumps(preflight(args.name), indent=1))
    else:
        sys.exit(run(args.name))
