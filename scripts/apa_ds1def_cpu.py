"""Run registered CPU comparators, dry-run lines and capture receipts."""
from collections import Counter
import itertools
import json
import math
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys

from apa_ds1def_common import ART, CUDA, DS1, HARNESS, PROD, R15, ROOT, TMP, host_env, put, rails, read, sha, speed_cell
from apa_ds1def_compare import compare_suite


SUITE_LANES = {"g7-suites": ["tensor_cuda/tests", "tc_signal/tests"], "g7-root": ["--collect-only"]}
SESSION_TEST = "tensor_cuda/tests/test_apa_ds1def_host.py"


def env_for(arm, temp):
    build = read(ART / f"BUILD_{arm}.json")
    native = ROOT / build["module"]
    tree = native.parents[2]
    assert sha(native) == build["module_sha256"]
    assert sha(ROOT / build["signal"]) == build["signal_sha256"]
    env = host_env()
    env.pop("LD_PRELOAD", None)
    env.update(PYTHONPATH=os.pathsep.join(map(str, [tree / "tensor_cuda", tree / "tc_signal", tree])),
               TMPDIR=str(temp), DS1DEF_MODULE=str(native), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               APA_P1F1_NON_PACKED_MODULE=str(ROOT / read(ART / "BUILD_B_nopacked.json")["module"]))
    return env, tree


def limit_address_space():
    resource.setrlimit(resource.RLIMIT_AS, (8_000_000_000, 8_000_000_000))


def pytest_command(arm, group, arguments):
    name = f"{group}-{arm}"
    temp = TMP / name
    temp.mkdir()
    env, cwd = env_for(arm, temp)
    result = ART / f"{name}.json"
    log = ART / f"{name}.log"
    cmd = ["timeout", "1790s", "nice", "-n", "19", sys.executable, "-B", "-P",
           str(HARNESS.parent / "apa_ds1def_pytest.py"), str(result),
           "-c", "pyproject.toml", "--basetemp", str(temp / "pytest"), *arguments]
    rails(memory=True)
    with log.open("x") as f:
        print(shlex.join(cmd), file=f, flush=True)
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                              preexec_fn=limit_address_space)
        print("exit=", proc.returncode, sep="", file=f)
    print(name, proc.returncode, flush=True)
    return proc.returncode, read(result)


def host_checks():
    from apa_ds1def_step import check_seal
    reg = check_seal()
    source = ROOT / SESSION_TEST
    target = TMP / "host-tests" / source.name
    target.parent.mkdir()
    shutil.copyfile(source, target)
    assert sha(target) == reg["scripts"][SESSION_TEST]
    outcomes = {}
    for arm in ("B", "P"):
        rc, data = pytest_command(arm, "g1-refusals", [str(target), "-k", "test_existing_"])
        assert rc == 0 and [n.split("::", 1)[1] for n in data["ids"]] == [
            n.split("::", 1)[1] for n in reg["tests"]["host"]["G1"]], data
        outcomes[arm] = data
    b, p = outcomes["B"], outcomes["P"]
    for record in (b, p):
        record["ids"] = [node.split("::", 1)[1] for node in record["ids"]]
        record["phases"] = {key.split("::", 1)[1]: value for key, value in record["phases"].items()}
    verdict = compare_suite(b, p)
    put(ART / "G1_CPU_COMPARE.json", verdict)
    assert not verdict["differences"]
    rc, data = pytest_command("P", "g3-refusals", [SESSION_TEST, "-k", "not test_existing_"])
    assert rc == 0 and [n.split("::", 1)[1] for n in data["ids"]] == [
        n.split("::", 1)[1] for n in reg["tests"]["host"]["G3"]], data
    put(ART / "G3_CPU_SUMMARY.json", dict(ids=data["ids"], phases=data["phases"], exit=rc,
        zero_before_host_refusals=True, current_device_query_refusal_calls=1,
        positive_control_minimum_calls=1, caller_preload=False))


def is_session_id(node):
    return node.startswith(SESSION_TEST + "::")


def existing(record):
    return dict(record, ids=[node for node in record["ids"] if not is_session_id(node)],
                phases={node: phases for node, phases in record["phases"].items() if not is_session_id(node)})


def catalogue():
    lanes = {}
    for name, args in SUITE_LANES.items():
        arms = {}
        for arm in ("B", "P"):
            argv = list(dict.fromkeys(["--collect-only", *args]))
            rc, result = pytest_command(arm, f"catalogue-{name}", argv)
            assert rc in (0, 2) and result["ids"] and not result["phases"], (name, arm, rc)
            arms[arm] = result
        b, p = arms["B"], arms["P"]
        added = [node for node in p["ids"] if is_session_id(node)]
        assert added and not any(is_session_id(node) for node in b["ids"])
        comparison = compare_suite(b, existing(p))
        lanes[name] = dict(argv=argv, arms=arms, comparison=comparison, p_only=added)
    put(ART / "G0_CPU_CATALOGUE.json", lanes)
    assert all(not lane["comparison"]["differences"] for lane in lanes.values()), {
        name: lane["comparison"] for name, lane in lanes.items()}


def suite():
    from apa_ds1def_step import check_seal
    catalogues = check_seal()["tests"]["G7"]["cpu_catalogues"]
    for name, args in SUITE_LANES.items():
        data = {}
        for arm in ("B", "P"):
            rc, result = pytest_command(arm, name, args)
            assert rc in (0, 1, 2) and result["ids"], (name, arm, rc)
            data[arm] = result
        verdict = compare_suite(data["B"], existing(data["P"]))
        verdict["catalogue_matches"] = {arm: record["ids"] == catalogues[name][arm]
                                        for arm, record in data.items()}
        p_only = [node for node in data["P"]["ids"] if is_session_id(node)]
        verdict["p_only"] = p_only
        verdict["p_only_passed"] = (
            all(data["P"]["phases"].get(node) == {phase: {"outcome": "passed"}
                                                 for phase in ("setup", "call", "teardown")}
                for node in p_only) if "--collect-only" not in args else None)
        verdict["exit_codes"] = [data[a]["exit"] for a in ("B", "P")]
        verdict["phase_counts"] = {a: dict(Counter(t["outcome"] for x in record["phases"].values()
                                                   for t in x.values())) for a, record in data.items()}
        put(ART / (name + "-comparison.json"), verdict)
        assert not verdict["differences"] and all(verdict["catalogue_matches"].values()), verdict
        assert verdict["p_only_passed"] is not False, verdict


def dry():
    from apa_ds1def_step import check_seal
    manifest = check_seal()
    log = ART / "G0_DRY_RUN.log"
    env = dict(host_env(), FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(TMP / "forge.log"))
    receipts = {}
    with log.open("x") as f:
        for label, row in manifest["lines"].items():
            rails()
            out = ROOT / row["out"]
            assert not out.exists(), out
            cmd = ["timeout", "30s", *row["argv"]]
            res = subprocess.run(cmd, env=env, cwd=ROOT, text=True, capture_output=True, timeout=35)
            print(shlex.join(cmd), res.stdout, res.stderr, f"exit={res.returncode}", sep="\n", file=f, flush=True)
            marker = "forge-gpu-run: DRY RUN "
            fields = [json.loads(line.removeprefix(marker))
                      for line in (res.stdout + res.stderr).splitlines() if line.startswith(marker)]
            valid_budget = len(fields) == 1 and fields[0]["budget"] >= fields[0]["min"] == row["limit_s"]
            receipts[label] = dict(exit=res.returncode, stdout=res.stdout, stderr=res.stderr,
                                    no_live_output=not out.exists(), argv=row["argv"], dry=fields,
                                    valid_budget=valid_budget)
            if res.returncode != row["expected_dry"] or out.exists() or not valid_budget:
                break
    put(ART / "G0_DRY_RUN.json", receipts)
    assert len(receipts) == len(manifest["lines"]) and all(
        r["exit"] == 78 and r["no_live_output"] and r["valid_budget"] for r in receipts.values())


# DS1 M4 (2026), per-function SASS text and a pinned normalizer. PTXAS relative
# instruction offsets and opcode/control words are compared as printed.
PATH_HASH = re.compile(r"(?<=__)[0-9a-fA-F]{8}(?=_[0-9]+_[A-Za-z0-9_]+_cu_[0-9a-fA-F]{8})")
TU_ID = re.compile(r"(_(?:11_gemm_apa|15_paint_raster)_cu_[0-9a-f]{8}_\d{3})")


def sass_symbol(line, rewritten):
    line, n = PATH_HASH.subn("<path>", line)
    rewritten["path_hash"] += n
    line, n = TU_ID.subn(lambda m: m[0].rsplit("_", 2)[0] + "_<tu>", line)
    rewritten["tu_id"] += n
    return line


def sass_functions(path, rewritten):
    functions = {}
    with path.open() as f:
        sm, name, lines = None, None, []

        def finish():
            if name is None:
                return
            key = f"{sm}/{name}"
            assert key not in functions and lines, key
            opcodes = ("\n".join(lines) + "\n").encode()
            functions[key] = __import__("hashlib").sha256(opcodes).hexdigest()

        for line in f:
            if "arch = " in line:
                finish()
                sm, name, lines = line.strip().split()[-1], None, []
            elif "Function :" in line:
                finish()
                name = sass_symbol(line.split("Function :", 1)[1].strip(), rewritten)
                lines = []
            elif name is not None:
                clean = line.strip()
                if clean.startswith("/*") or clean.startswith(".headerflags"):
                    lines.append(sass_symbol(clean, rewritten))
        finish()
    return functions


def census():
    summary = {}
    for arm in ("B", "P"):
        record = read(ART / f"BUILD_{arm}.json")
        module = ROOT / record["module"]
        assert sha(module) == record["module_sha256"]
        path = ART / f"R9_{arm}.sass"
        cmd = ["timeout", "600s", str(CUDA / "bin/cuobjdump"), "-sass", str(module)]
        with path.open("x") as f:
            subprocess.run(cmd, env=host_env(), stdout=f, check=True)
        rewrite = Counter()
        funcs = sass_functions(path, rewrite)
        assert funcs, arm
        summary[arm] = dict(command=cmd, exit=0, module=record["module_sha256"],
                            dump_sha256=sha(path), functions=funcs, rewrites=dict(rewrite))
    before, patched = (summary[arm]["functions"] for arm in ("B", "P"))
    removed, added = sorted(before.keys() - patched.keys()), sorted(patched.keys() - before.keys())
    changed = sorted(k for k in before.keys() & patched.keys() if before[k] != patched[k])
    patch = (ART / "PRODUCT_FROM_B.patch").read_text().splitlines()
    hunks = {}
    for line in patch:
        if line.startswith("+++ b/"):
            name = line[6:]
        elif line.startswith("@@ "):
            hunks.setdefault(name, []).append(line)
    assert set(hunks) == set(PROD)
    result = dict(builds=summary, added=added, removed=removed, changed=changed,
                  equal=len(before.keys() & patched.keys())-len(changed), host_hunks=hunks,
                  selected_g6="timing" if (added or removed or changed) else "census",
                  normalization=dict(path_hash=PATH_HASH.pattern, tu_id=TU_ID.pattern,
                                     retained="all relative instruction offsets and opcode and control words"),
                  host_note="Legacy bindings retain their original bodies. EB3 shares its launcher with the session, with session-only runtime branches. Pitched SPQ1 uses a session-only specialization for asynchronous scratch and the native session device check.")
    put(ART / "R9_FINAL.json", result)
    print(f"R9 {result['equal']} functions equal, {len(changed)} changed, {len(added)} added, {len(removed)} removed")
    assert result["selected_g6"] == "census", {k: result[k] for k in ("changed", "added", "removed")}


def scorer():
    from apa_ds1def_score import score
    from apa_ds1def_common import CELLS

    synthetic = TMP / "synthetic-speed"
    synthetic.mkdir()
    consumers = [(cell["model"], cell["start"], cell["capacity"]) for cell in read(ART / "VRAM_CHECK.json")["cells"]]
    for model, s, capacity in [(*cell, None) for cell in CELLS] + consumers:
        name = speed_cell(model, s, capacity).replace("/", "-")
        for i, roles in enumerate(list(itertools.permutations(("FLASH", "SESSION", "SP"))) * 2, 1):
            d = synthetic / f"speed-{name}-{i:02d}"
            d.mkdir()
            put(d / "exit.json", dict(exit=0, arms=[("P" if r == "SESSION" else "B", r) for r in roles]))
            for role, value in (("FLASH", 10.), ("SESSION", 15.), ("SP", 11.)):
                put(d / f"{role}-block.json", dict(ms_per_token=value, warmup=8, steps=64,
                    attention_ms=[1.] * 32, device="fixture", token_sha256="fixture",
                    cache_capacity=capacity or s+104))
    syn = score(synthetic, consumer_cells=consumers, check_capacity=True)
    assert all(r["status"] == "pass" and r["ratios"][0] == 1.5 and r["upper95"][0] == 1.5
               for r in syn.values())
    reference = read(R15 / "SPEED_R15.json")
    rescore = score(DS1 / "artifacts/apa_ds1port_impl/gpu", suffix="-r15",
                    roles=("FLASH", "SP", "SP-tk8"))
    assert json.loads(json.dumps(rescore)) == reference
    put(ART / "G0_SCORER_SYNTH.json", dict(synthetic=syn, r15=rescore,
                                           r15_sha256=sha(R15 / "SPEED_R15.json")))


def gpu_receipts(action):
    from apa_ds1def_step import check_seal
    from apa_ds1def_score import compact_tri_score, score

    manifest = check_seal()
    out = ART / "gpu"
    if action == "quality":
        result = {}
        for model in sorted({m for m, _ in manifest["speed"]["cells"]}):
            rows = [read(out / f"quality-{model}-{w:02d}" / "quality.json")
                    for w in manifest["quality"]["window_indices"]]
            pair = {}
            for label in ("session", "floor"):
                metrics = {k: sum(w[label][k] for w in rows) for k in rows[0][label]}
                n = metrics["n"]
                assert n == 2560 and all(w[label]["n"] == 256 for w in rows)
                pair[label] = dict(kl=metrics["kl_sum"]/n, top1=metrics["top1_equal"]/n,
                                   dppl_percent=100 * math.expm1((metrics["nll_sum"]-metrics["nll_ref_sum"])/n))
            ratio = pair["session"]["kl"]/pair["floor"]["kl"]
            result[model] = dict(ratio=ratio, **pair, status="pass" if ratio <= 1.5 else "fail")
    elif action == "speed":
        result = score(out, consumer_cells=manifest["speed"]["consumer_cells"], check_capacity=True)
        for cell, report in result.items():
            name = cell.replace("/", "-")
            dirs = [out / f"speed-{name}-{i+1:02d}" for i in range(12)]
            if report["status"] != "unscored":
                report["nonquiet_blocks"] = sum(not read(d / "exit.json")["quiet"] for d in dirs)
                report["prefill_ms"] = {r: [read(d / f"{r}-block.json")["prefill_ms"] for d in dirs]
                                        for r in manifest["speed"]["roles"]}
                report["peak"] = {r: [read(d / f"{r}-block.json")["peak"] for d in dirs]
                                   for r in manifest["speed"]["roles"]}
    elif action in ("cost-null", "cost"):
        result = compact_tri_score(out, null=action=="cost-null")
    elif action == "gpu-suite":
        result = {}
        for key in manifest["suite"]:
            files = [out / f"suite-{a}-{key}" / f"{a}-suite.json" for a in ("B", "P")]
            result[key] = compare_suite(*(read(f) for f in files))
        put(ART / "GPU_SUITE_COMPARISON.json", result)
        assert not any(v["differences"] for v in result.values())
        return
    else:
        raise ValueError(action)
    put(ART / f"GPU_{action.upper()}_SCORE.json", result)
    assert all(row["status"] == "pass" for row in result.values())


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    action = sys.argv[1]
    runners = dict(dry=dry, host=host_checks, suite=suite, catalogue=catalogue, census=census, scorer=scorer)
    if action in runners:
        runners[action]()
    else:
        gpu_receipts(action)


if __name__ == "__main__":
    main()
