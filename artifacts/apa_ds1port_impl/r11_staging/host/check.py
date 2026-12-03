import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HOST = Path(__file__).resolve().parent
ROOT = Path.cwd()
ART = ROOT / "artifacts/apa_ds1port_impl"
PYTEST_STEPS = {"suite", "tickets", "status"}
P1F1_TEST = 'tensor_cuda/tests/test_apa_p1f1_cpu.py'
P1F1_NODE = P1F1_TEST + '::test_r9_non_packed_module_raises_clear_error_before_allocating'
TICKET_FILES = ["tensor_cuda/tests/test_apa_p1_" + suffix + ".py"
                for suffix in ("tickets", "early_counter", "exact_tie")]
STATUS_FILES = ["tensor_cuda/tests/test_eng5s_status_checks.py"]
BUILD_PATH = ROOT / "tensor_cuda/build-ds1port"


def read(path):
    return json.loads(path.read_text())


def journal(path):
    return [json.loads(row) for row in path.read_text().splitlines()] if path.exists() else []


def planned(line):
    step = line["step"]
    roles = ("FLASH", "SP", "SP-tk8")
    if step == "speed":
        order = list(itertools.permutations(roles))[(int(line["key"].split("/")[-1]) - 1) % 6]
        arms = [("B" if role == "FLASH" else "P", role) for role in order]
    elif step == "copy":
        arms = list(itertools.product(("B", "P"), roles[1:]))
    elif step == "copy-memory":
        arms = [("B", "SP-tk8")]
    elif step == "sptk8-memory":
        arms = [(line["key"].split("/")[-1], "SP-tk8")]
    elif step == "compact-timing" and int(line["key"].split("/")[-1]) % 2 == 0:
        arms = [("P", ""), ("B", "")]
    elif step == "tickets":
        arms = [("B_hooks", ""), ("P_hooks", "")]
    elif step in ("prefix", "recovery"):
        arms = [("P", "")]
    else:
        arms = [("B", ""), (line["mutant"] or "P", "")]
    return arms


def selected(rows, arm, targets):
    return [row for row in rows if arm in row["copies"] and not row["relative"]
            and any(target.startswith(reader) for target in targets for reader in row["readers"])]


def bind_argv(rows):
    if not rows:
        return []
    forge = Path("/mnt/ForgeRealm")
    argv = ["bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev"]
    if any(not Path(row["target"]).exists() for row in rows):
        argv += ["--tmpfs", str(forge)]
        for stem in ("Project-Tensor", "GraftRepository", "Project-Voice"):
            directory = str(forge / stem)
            argv += ["--ro-bind", directory, directory]
        argv += ["--bind", str(ROOT), str(ROOT)]
    return argv


def check_line(label, line, args, manifest, input_rows, catalogues, builds):
    assert shutil.disk_usage("/tmp").free >= 20_000_000_000
    step = line["step"]
    full = True
    trace = args.scratch / "trace" / label
    trace.mkdir()
    gpu = args.scratch / ("mutants" if line["mutant"] else "base")
    out = gpu / Path(line["out"]).name
    argv = line["argv"][line["argv"].index("--") + 1:]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
               PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(HOST), DS1PORT_HOST_ONLY="1",
               DS1PORT_HOST_TRACE=str(trace), PATH=str(HOST) + os.pathsep + os.environ["PATH"],
               TMPDIR=str(args.scratch), HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", DS1PORT_HOST_RUN_LIST="all" if full else "first")
    env.pop("DS1PORT_ARM", None)
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    # Bubblewrap (2016), as in the Project-Tensor A7 host proof (2026).
    command = ["bwrap", "--die-with-parent", "--bind", "/", "/", "--dev", "/dev",
               "--ro-bind", str(args.live), str(args.live), "--ro-bind", str(ROOT), str(ROOT),
               "--ro-bind", str(args.live / "tensor_cuda/build-ds1port"), str(BUILD_PATH),
               *(["--ro-bind", str(args.live / "tensor_cuda/build-ds1port/r11_staged/MD6"), str(BUILD_PATH / "MD6")]
                 if args.variant == "r11" else []),
               "--bind", str(gpu), str(ART / "gpu"), "--chdir", str(ROOT), "--", *argv]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    (trace / "outer.log").write_text(result.stdout + result.stderr)
    launches = journal(trace / "launches.jsonl")
    completed = journal(trace / "results.jsonl")
    arms = planned(line)
    workers = []
    for (arm, role), event in zip(arms, completed):
        cwd = ROOT / Path(builds[arm]["module"]).parents[2]
        tail = ["-B", "-P", str(ROOT / "scripts/apa_ds1port_step.py"), step, "--key", line["key"],
                "--role", role, "--worker", "--out", str(ROOT / line["out"])]
        prefix = []
        proof = dict(passed=event["no_device"], stop=event["stop"])
        if step in PYTEST_STEPS:
            if step == "suite":
                shard = manifest["suite"][line["key"]]
                targets = [shard["file"]]
                expected = shard["ids"]
            else:
                targets = (["tensor_cuda/tests/test_apa_p1_early_counter.py"]
                           if step == "tickets" else STATUS_FILES)
                files = TICKET_FILES if step == "tickets" else STATUS_FILES
                expected = [node for file in files for node in catalogues[arm[0]] if node.startswith(file + "::")]
            rows = selected(input_rows, arm, targets)
            if targets == [P1F1_TEST]:
                prefix = ["bwrap", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
                          "--ro-bind", str(ROOT / P1F1_TEST), str(cwd / P1F1_TEST), "--"]
            else:
                prefix = bind_argv(rows)
                if rows:
                    for row in rows:
                        prefix += ["--ro-bind", str(ROOT / row["copies"][arm]), row["target"]]
                    prefix += ["--"]
            receipt = out / (arm + "-suite.json")
            actual = read(receipt) if receipt.is_file() else {}
            matched = (bool(expected) and actual.get("ids") == expected
                       and not actual.get("collection") and actual.get("exit") in {0, 1})
            skipped = event["collection_skip"] and step == "suite"
            if targets == [P1F1_TEST] and P1F1_NODE in expected:
                module = str(ROOT / builds["P_nonpacked"]["module"]) if arm == "P" else None
                call = actual.get("phases", {}).get(P1F1_NODE, {}).get("call")
                want = (dict(outcome="passed") if arm == "P" else
                        dict(outcome="skipped", reason="Skipped: TensorCUDA build product absent: non-packed module"))
                matched = (matched and event["non_packed_module"] == module and call == want
                           and actual.get("exit") == event["exit"] == 0)
            proof = dict(passed=matched or skipped, nested=bool(prefix), expected_ids=len(expected),
                         collected_ids=len(actual.get("ids", [])), collection=actual.get("collection"),
                         collection_exit=actual.get("exit"), ids_match=matched,
                         stop=("pytest collection" if matched else "Skipped: no CUDA device" if skipped else event["stop"]))
        command_match = (arm == event["arm"] and str(cwd) == event["cwd"]
                         and event["argv"] == [*prefix, shutil.which("python3"), *tail])
        workers.append(dict(**event, proof=proof, command_match=command_match))

    outer = read(out / "exit.json") if (out / "exit.json").is_file() else {}
    receipt_match = (outer.get("line") == label and outer.get("arms") == [list(pair) for pair in arms]
                     and outer.get("exit") == result.returncode)
    expected_launches = len(arms) if full else 1
    passed = (len(launches) == len(workers) == len(completed) == expected_launches
              and all(w["command_match"] and w["proof"]["passed"] for w in workers)
              and receipt_match and not result.stderr and (label != "suite-045-01" or result.returncode == 0))
    return dict(line=label, step=step, argv=argv, out=line["out"], passed=passed, workers=workers,
                launched=len(launches), outer_exit=result.returncode, outer_stderr=result.stderr,
                outer_receipt=outer, worker_scope="all" if full else "first")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("r9", "r10", "r11"))
    parser.add_argument("live", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    assert args.scratch.is_relative_to("/tmp") and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert ROOT.is_relative_to("/tmp") and args.live != ROOT
    assert (args.live / "artifacts/apa_ds1port_impl/STAGED_MANIFEST.sha256").is_file()
    manifest = read(ART / "STAGED_MANIFEST.json")
    digest = (ART / "STAGED_MANIFEST.sha256").read_text().split()[0]
    input_rows = list(read(ART / "TEST_READS_A5.json").values())
    catalogues = {arm: read(ART / f"G8_NATIVE_{arm}.json")["ids"] for arm in ("B", "P")}
    builds = {p.stem.removeprefix("BUILD_"): read(p) for p in ART.glob("BUILD_*.json")}
    lines = [(label, line) for label, line in manifest["lines"].items()
             if not line.get("not_runnable") and (args.only is None or label in args.only)]
    assert lines and (args.only is None or len(lines) == len(args.only))
    for child in ("trace", "base", "mutants"):
        (args.scratch / child).mkdir(parents=True)
    for label in manifest["base_ok"]:
        line = manifest["lines"][label]
        folder = args.scratch / "mutants" / Path(line["out"]).name
        folder.mkdir()
        (folder / "exit.json").write_text(json.dumps(dict(line=label, exit=line["expected_live"],
                                                         host_prerequisite=True)) + "\n")

    def check(item):
        label, line = item
        return check_line(label, line, args, manifest, input_rows, catalogues, builds)

    rows = []
    summary = defaultdict(Counter)
    with (args.scratch / "rows.jsonl").open("x") as output, ThreadPoolExecutor(max_workers=args.jobs) as executor:
        for row in executor.map(check, lines):
            rows.append(row)
            summary[row["step"]]["passed" if row["passed"] else "failed"] += 1
            output.write(json.dumps(row) + "\n")
            output.flush()
    receipt = dict(variant=args.variant, seal=digest, scratch=str(args.scratch),
                   summary=summary, rows=rows, mutant_prerequisites=len(manifest["base_ok"]))
    (args.scratch / "H2.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
