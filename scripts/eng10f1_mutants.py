"""ENG10-F1 mutant copies, one native tc_signal mutant build and their runs."""
import argparse
from collections import Counter
import functools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
from eng10_build import check_tree, manifest
import eng10f1_exit_rows as rows

ART = ec.ROOT / "artifacts/eng10_f1"
SCRATCH = Path("/tmp/eng10f1_mutants")
STEP, SUITE = "scripts/eng10_gpu_step.py", "scripts/eng10_suite.py"
ENG1, TOOLS = "tensor_cuda/tests/test_eng1.py", "tensor_cuda/tests/test_eng10f1_tools.py"
OPERAND = "tc_signal/src/dlpack_operand.cpp"
FIX = tuple(f"tc_signal/tests/test_fix{n}_findings.py" for n in (5, 6, 7))


def mark(name):
    return f'print("ENG10F1_MUTANT_LINE {name}", file=sys.stderr)'


# Mutation testing (DeMillo, Lipton, Sayward 1978). ENG9-B L41 (2026) reached-line markers.
TEXT = {
    "mF2": (STEP, [("    home, ticket = lead_ticket(name)\n",
                    f"    {mark('mF2')}\n    import tensor_cuda\n    home, ticket = lead_ticket(name)\n")]),
    "mF3a": (ENG1, [('                    files[os.path.relpath(path, target)] = ["link", os.readlink(path)]\n',
                     f"                    {mark('mF3a')}\n")]),
    "mF3b": (ENG1, [('                    files[os.path.relpath(path, target)] = ["link", os.readlink(path)]\n'
                     "                    continue\n",
                     f"                    {mark('mF3b')}\n"
                     "                    if path.is_dir():\n"
                     "                        files.update({f'{os.path.relpath(path, target)}/{k}': v\n"
                     "                                      for k, v in _e6_files(path.resolve(), False).items()})\n"
                     "                        continue\n"
                     "                    if not path.exists():\n"
                     "                        continue\n")]),
    "mF4": (SUITE, [("def completed(rc, log, targets, only=None):\n",
                     f"def completed(rc, log, targets, only=None):\n    if only:\n        {mark('mF4')}\n"
                     "        return True\n")]),
}
ROWS = {"mF2": (TOOLS, "step_without_ticket", "the step imported the engine"),
        "mF3a": (ENG1, "e6_snapshot", "E6 missed a link change"),
        "mF3b": (ENG1, "e6_snapshot", "E6 missed a link change"),
        "mF4": (TOOLS, "suite_completeness", "[true, {}]")}
KILL = {"mF2": "test_step_without_ticket_refuses", "mF3a": "test_e6_snapshot_sees_link_change[dangling_link_added]",
        "mF3b": "test_e6_snapshot_sees_link_change[dir_link_retarget]", "mF4": "test_suite_completeness[missing]"}
NATIVE = [
    ("WaitOutcome wait_for_other_threads(double first_diag_s) {\n",
     """bool eng10f1_active(const char* id) {
  const char* value = std::getenv("ENG10F1_MUTANT");
  if (value == nullptr || std::strcmp(value, id) != 0) return false;
  prctl(PR_SET_DUMPABLE, 0);
  std::fprintf(stderr, "ENG10F1_MUTANT_LINE %s\\n", id);
  return true;
}

WaitOutcome wait_for_other_threads(double first_diag_s) {
"""),
    ("  w.running_at_start = others_running(lc, w.own);\n",
     "  w.running_at_start = others_running(lc, w.own);\n  if (eng10f1_active(\"mX1\")) return w;\n"
     "  eng10f1_active(\"control\");\n"),
    ("ExitClose exit_close_and_wait(double first_diag_s) {\n  Lifecycle& lc = lifecycle();\n"
     "  lc.closing.store(true, std::memory_order_seq_cst);",
     "ExitClose exit_close_and_wait(double first_diag_s) {\n  Lifecycle& lc = lifecycle();\n"
     "  if (eng10f1_active(\"mX2\")) return ExitClose{};\n"
     "  if (!eng10f1_active(\"mX2_wait_kept\")) lc.closing.store(true, std::memory_order_seq_cst);"),
]
WINDOW = [("def hold(*conditions):\n",
           "def hold(*conditions):\n    print('ENG10F1_MUTANT_LINE mX3', file=sys.__stderr__, flush=True)\n"
           "    time.sleep(0.6)\n    return\n")]


def edit(path, changes):
    text, before, lines = path.read_text(), ec.sha(path), []
    for old, new in changes:
        ec.require(text.count(old) == 1, f"non-unique anchor {old}")
        lines.append(dict(line=text[:text.index(old)].count("\n") + 1, old=old, new=new))
        text = text.replace(old, new)
    path.write_text(text)
    return dict(file=str(path), before_sha256=before, after_sha256=ec.sha(path), changes=lines)


def copy_tools(home):
    for rel in (ENG1, TOOLS, *(os.path.relpath(p, ec.ROOT) for p in (ec.ROOT / "scripts").glob("eng10*.py"))):
        (home / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ec.ROOT / rel, home / rel)


def text_mutant(name):
    home = SCRATCH / name
    copy_tools(home)
    rel, changes = TEXT[name]
    ec.require(ec.sha(home / rel) == ec.sha(ec.ROOT / rel), "mutant preimage")
    record = edit(home / rel, changes)
    test, select, message = ROWS[name]
    tree = ec.TMP / "suite_E_f1"
    env = dict(os.environ, PYTHONPATH=f"{tree}/tensor_cuda", TMPDIR=str(home), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1")
    argv = [sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(home),
            "--basetemp", str(home / "pt"), "--tb=short", "-rA", "-k", select, str(home / test)]
    p = subprocess.run(argv, cwd=home, env=env, capture_output=True, text=True, timeout=600)
    (home / "pytest.log").write_text(p.stdout + p.stderr)
    failed = sorted(s.split("::", 1)[1].split(" - ")[0] for s in p.stdout.splitlines() if s.startswith("FAILED "))
    marked = f"ENG10F1_MUTANT_LINE {name}" in p.stdout
    ok = p.returncode == 1 and KILL[name] in failed and marked and message in p.stdout
    ec.write(ART / "mutants" / (name + ".json"), dict(
        mutant=name, record=record, argv=argv, rc=p.returncode, killing_row=KILL[name], failed=failed,
        assertion=message, marker=marked, summary=p.stdout.splitlines()[-1], verdict="KILLED" if ok else "SURVIVED"))
    print(name, "KILLED" if ok else "SURVIVED", failed, p.stdout.splitlines()[-1])
    return ok


def native_build():
    ec.check_cpu()
    home = SCRATCH / "native"
    source = home / "tc_signal"
    home.mkdir(parents=True)
    for rel in ("src", "include", "tc_signal"):
        shutil.copytree(ec.ROOT / "tc_signal" / rel, source / rel, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    shutil.copyfile(ec.ROOT / "tc_signal/CMakeLists.txt", source / "CMakeLists.txt")
    check_tree(home, ec.build_record("S"))
    record = edit(home / OPERAND, NATIVE)
    text = (home / OPERAND).read_text()
    includes = "".join(f"#include <{h}>\n" for h in ("cstdio", "cstdlib", "cstring", "sys/prctl.h"))
    (home / OPERAND).write_text(includes + text)
    record.update(after_sha256=ec.sha(home / OPERAND), prepended=includes)
    env = dict(os.environ, CUDACXX=ec.NVCC, TMPDIR=str(home))
    configure = ["cmake", "-S", str(source), "-B", str(home / "objects"), "-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_CUDA_COMPILER=" + ec.NVCC,
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-DFETCHCONTENT_SOURCE_DIR_PYBIND11=" + ec.PYBIND]
    phases = []
    for cmd in (configure, ["cmake", "--build", str(home / "objects"), "-j", "4"]):
        argv = ["timeout", "1500", "nice", "-n", "19", *cmd]
        resources = ec.floor("mutant build", build=True)
        with (home / f"build_{len(phases)}.log").open("x") as log:
            rc = subprocess.run(argv, env=env, cwd=home, stdout=log, stderr=subprocess.STDOUT).returncode
        phases.append(dict(argv=argv, rc=rc, resources=resources))
        ec.require(rc == 0, "mutant build " + log.name)
    module = source / "tc_signal" / ("_tc_signal" + sysconfig.get_config_var("EXT_SUFFIX"))
    changed = {k for k, v in manifest(home, "tc_signal").items() if ec.build_record("S")["source_sha256"].get(k) != v}
    ec.require(changed == {OPERAND}, "mutant scope")
    ec.write(ART / "mutants/BUILD_native.json", dict(record=record, phases=phases, module=str(module),
             module_sha256=ec.sha(module), changed=sorted(changed), base_module_sha256=ec.sha(ec.verify("S"))))
    print("native mutant", module, ec.sha(module))


BUSY = "import os, sys\nwhile os.getppid() == int(sys.argv[1]):\n    sum(range(20000))\n"


def competed(run, cpu, count):
    os.environ["ENG10F1_PIN"] = str(cpu)
    argv = ["taskset", "-c", str(cpu), sys.executable, "-c", BUSY, str(os.getpid())]
    busy = [subprocess.Popen(argv) for _ in range(count)]
    try:
        return run()
    finally:
        for p in busy:
            p.terminate()
            p.wait()


def exit_tree(name):
    dest = SCRATCH / ("tree_" + name)
    if dest.exists():
        return dest
    export = ec.TMP / "suite_E_f1"
    dest.mkdir(parents=True)
    for rel in ("tensor_cuda", "tc_signal"):
        shutil.copytree(export / rel, dest / rel)
    if name == "native":
        build = ec.read(ART / "mutants/BUILD_native.json")
        ec.require(ec.sha(build["module"]) == build["module_sha256"], "mutant module drift")
        shutil.copyfile(build["module"], dest / "tc_signal/tc_signal" / Path(build["module"]).name)
    elif name == "window":
        ec.write(ART / "mutants/EDITS_mX3.json", [edit(dest / rel, WINDOW) for rel in FIX])
    return dest


# ENG9-B L41 (2026). A kill needs the marker in every child and no pass in any run.
def table():
    held = ec.read(ART / "H4_IDS.json")["held"]
    out = {n: ec.read(ART / "mutants" / (n + ".json")) for n in TEXT}
    out = {n: dict(verdict=d["verdict"], killing_row=d["killing_row"], failed=d["failed"], marker=d["marker"])
           for n, d in out.items()}
    for name, count in (("mX1", 5), ("mX2", 5), ("control", 1), ("mX2_wait_kept", 1), ("mX3", 5), ("held_competed", 5)):
        data = [ec.read(SCRATCH / "runs" / f"{name}_{n}.json") for n in range(1, count + 1)]
        s = rows.summary(data)
        children = [c for d in data for run in d["runs"] for c in run["children"]]
        want = [] if name == "held_competed" else ["ENG10F1_MUTANT_LINE " + name]
        marked = all(c["markers"] == want for c in children) and len(children) == s["runs"] > 0
        nodes = set(s["ids"])
        ok = marked and all(v["runs"] == count for v in s["ids"].values()) and {
            "mX1": nodes == set(held) and s["passes"] == 0, "mX2": nodes == set(held) and s["passes"] == 0,
            "control": nodes == set(held) and s["passes"] == s["runs"],
            "mX2_wait_kept": s["passes"] == 0 and s["hold_limits"] == s["runs"],
            "mX3": s["passes"] < s["runs"], "held_competed": s["passes"] == s["runs"]}[name]
        control = name in ("control", "held_competed")
        why = Counter(next((x[4:].strip() for x in run["why"].splitlines() if x.startswith("E ") and (
            "HOLD LIMIT" in x or "rc=" in x or "assert (" in x)), "other") for d in data for run in d["runs"] if "why" in run)
        out[name] = dict(verdict=("PASS" if ok else "FAIL") if control else ("KILLED" if ok else "SURVIVED"), marker=marked,
                         rounds=count, ids=len(nodes), runs=s["runs"], passes=s["passes"], hold_limits=s["hold_limits"],
                         load1=s["load1"], child_rc=dict(Counter(str(c["rc"]) for c in children)), messages=dict(why),
                         modules=data[0]["modules"], receipt=f"mutants/RUNS_{name}.json")
        ec.write(ART / "mutants" / f"RUNS_{name}.json", dict(rounds=[dict(d, runs=[
            {k: v for k, v in run.items() if k != "why"} for run in d["runs"]]) for d in data], summary=s))
    ok = all(d["verdict"] in ("KILLED", "PASS") for d in out.values())
    ec.write(ART / "MUTANTS.json", dict(verdict="PASS" if ok else "FAIL", mutants=out))
    for name, d in out.items():
        print(name, {k: v for k, v in d.items() if k in ("verdict", "ids", "runs", "passes", "child_rc", "messages", "hold_limits")})


if __name__ == "__main__":
    ec.check_cpu()
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("text", "build", "exit", "table"))
    p.add_argument("name", nargs="?")
    p.add_argument("--tree", choices=("native", "window", "plain"))
    p.add_argument("--round", type=int)
    p.add_argument("--ids", type=Path)
    p.add_argument("--cpu", type=int, default=5)
    p.add_argument("--competitors", type=int, default=0)
    a = p.parse_args()
    if a.action == "text":
        sys.exit(0 if all([text_mutant(n) for n in ([a.name] if a.name else TEXT)]) else 1)
    elif a.action == "build":
        native_build()
    elif a.action == "table":
        table()
    else:
        tree = ec.TMP / "suite_E_f1" if a.tree == "plain" else exit_tree(a.tree)
        if a.tree == "native":
            os.environ["ENG10F1_MUTANT"] = a.name
        out = SCRATCH / "runs" / f"{a.name}_{a.round}.json"
        run = functools.partial(rows.launch, tree, out, ec.read(a.ids))
        d = competed(run, a.cpu, a.competitors) if a.competitors else run()
        s = rows.summary([d])
        print(a.name, a.round, {k: s[k] for k in ("runs", "passes", "load1", "children", "parsed", "hold_limits")})
