"""Freeze the G0 manifest and exact argv without running a gate."""
import ast
import itertools
from math import ceil
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys

from apa_ds1def_common import (ARMS, ART, BASE, CELLS, DS1, HARNESS, NEW_BUILDS, PROD, REUSED,
                              R1_ART, ROLES, ROOT, WINDOWS, build_root, put, rails, read, sha)


R15_ARTEFACT = DS1 / "artifacts/apa_ds1port_impl"
TOKEN_SHA = "4cb80dd90a8c4c00537924059001b86f72f7e97b407c2dff3fab076683927b7f"
HOST_TEST = "tensor_cuda/tests/test_apa_ds1def_host.py"
REFUSALS = {
    "construction": [
        "ValueError: capacity and geometry must be integers",
        "ValueError: capacity and geometry must be positive",
        "ValueError: requires 2 <= H/KVH <= 8 and divisible heads",
        "ValueError: capacity or geometry exceeds native range",
        "ValueError: device must be cuda or cuda:<ordinal>",
        "RuntimeError: requires a packed EB3 build",
        "ValueError: current CUDA device differs from session device",
    ],
    "common_first": [
        "RuntimeError: requires the creating producer thread",
        "ValueError: already seeded / seed_prefill must succeed first",
    ],
    "common_operands": [
        "TypeError: operands must be TensorCUDA tensors",
        "ValueError: operand geometry mismatch",
        "ValueError: K/V row counts must match and be positive / decode requires L=1",
        "ValueError: operands must be bfloat16",
        "ValueError: operands must be on the session CUDA device",
    ],
    "append_tail": [
        "ValueError: append exceeds capacity",
        "ValueError: stale append generation",
        "ValueError: stale storage binding or revision",
        "ValueError: append source overlaps cache storage",
        "Existing native descriptor checks before current-device query",
        "ValueError: current CUDA device differs from session device",
    ],
    "decode_tail": [
        "ValueError: stale append generation",
        "ValueError: stale storage binding or revision",
        "ValueError: query must be 8-byte aligned",
        "Existing native descriptor checks before current-device query",
        "ValueError: current CUDA device differs from session device",
    ],
}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, timeout=90)


def copy_artifact():
    t = runpy.run_path(str(HARNESS / "apa_ab1_tuning.py"))
    from transformers import AutoTokenizer
    import numpy as np
    import pyarrow.parquet as pq

    fixture = Path(t["WIKITEXT_TEST"])
    assert sha(fixture) == t["WIKITEXT_TEST_SHA256"]
    docs = pq.read_table(fixture).column("text").to_pylist()
    text = "".join(docs)
    ids, input_hashes, model_shapes = [], {}, {}
    for label, model in t["MODELS"].items():
        snapshot = Path(model)
        input_hashes[label] = {f.name: sha(f) for f in sorted(snapshot.iterdir()) if f.is_file()}
        revision = snapshot.name
        cfg = read(snapshot / "config.json")
        model_shapes[label] = {k: cfg[k] for k in ("num_attention_heads", "num_key_value_heads",
                                                   "head_dim", "num_hidden_layers", "vocab_size")}
        model_shapes[label]["revision"] = revision
        tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        ids.append(np.asarray(tok(text, add_special_tokens=False)["input_ids"], dtype=np.int32))
    assert len(ids[0]) > 32768 and np.array_equal(*ids)
    dest = ART / "inputs"
    dest.mkdir()
    target = dest / "tokens_test.npy"
    with target.open("xb") as handle:
        np.save(handle, ids[0], allow_pickle=False)
    assert sha(target) == TOKEN_SHA, sha(target)
    put(ART / "FIXTURES.json", dict(dataset=t["WIKITEXT_TEST_SHA256"], model_files=input_hashes,
                                    model_shapes=model_shapes, tokens=TOKEN_SHA, n_tokens=ids[0].size))


def patch_product(rev, name):
    assert set(git("ls-files", "--", *PROD).decode().splitlines()) == set(PROD)
    target = ART / name
    with target.open("xb") as f:
        f.write(git("diff", "--no-ext-diff", "--binary", rev, "--", *PROD))
    return sha(target)


def build_plan():
    plan = ART / "BUILD_PLAN.json"
    patch = patch_product("HEAD", "PRODUCT.patch")
    cumulative = patch_product(BASE, "PRODUCT_FROM_B.patch")
    assert not git("diff", "--name-only", "HEAD", "--", "tensor_cuda/tests", "tc_signal/tests")
    build_inputs = ["scripts/apa_ds1def_build.py", "scripts/apa_ds1def_common.py"]
    build_inputs += [f"scripts/apa_ds1def_harness/{name}" for name in
                     ("BUILD.py", "cuda_trace.cpp", "apa_ab1_interop.cpp", "host_operands.cpp")]
    put(plan, dict(head=git("rev-parse", "HEAD").decode().strip(), base=BASE,
                   patch_sha256=patch, cumulative_patch_sha256=cumulative,
                   product_sha256={path: sha(ROOT / path) for path in PROD},
                   build_scripts={path: sha(ROOT / path) for path in build_inputs},
                   new_builds=NEW_BUILDS, reused=REUSED))
    with (ART / "BUILD_PLAN.sha256").open("x") as f:
        f.write(f"{sha(plan)}  {plan.name}\n")
    prior = read(R1_ART / "G0_SOURCES.json")
    checks = {}
    for arm in REUSED:
        source = R1_ART / prior["source_maps"][arm]
        record = read(source)
        assert record["commit"] == BASE
        files = {record[k]: record[f"{k}_sha256"] for k in ("module", "interop", "signal") if record[k]}
        if record["host_sha256"]:
            host, = (build_root(arm) / "host").glob("_ds1def_host*.so")
            files[str(host.relative_to(ROOT))] = record["host_sha256"]
        checks[arm] = {"round1_map": str(source.relative_to(ROOT)), "map_sha256": sha(source), "modules": {}}
        for filename, expected in files.items():
            actual = sha(ROOT / filename)
            assert actual == expected, (arm, filename, expected, actual)
            checks[arm]["modules"][filename] = dict(expected_sha256=expected, actual_sha256=actual)
        put(ART / f"BUILD_{arm}.json", record)
    put(ART / "G0_BASELINE_SHA256.json", checks)


def tests(cpu_catalogues, text_readers):
    tree = ast.parse((ROOT / HOST_TEST).read_text())
    ids = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                                and getattr(n.targets[0], "id", "") == "FLAG_IDS"))
    host = {
        "G1": [f"{HOST_TEST}::test_existing_flag_off[{e}-{state}]" for e in ids for state in ("unset", "0")],
        "G3": [f"{HOST_TEST}::test_constructor_order[{case}]"
               for case in ("type", "positive", "gqa", "range", "device")] +
              [f"{HOST_TEST}::test_session_order[{case}]"
               for case in ("owner", "append-unseeded", "decode-unseeded", "duplicate-seed",
                            "type", "rank", "query-length", "row-count", "dtype", "device")],
    }
    return dict(host=host, source_readers=text_readers, G7=dict(cpu_catalogues=cpu_catalogues, root_collection=True,
                suites=["tensor_cuda/tests", "tc_signal/tests"], scope_additions=[HOST_TEST],
                expected_parity="exact IDs, collection and phases under the DS1 comparator"))


def reseal_rails():
    manifest = read(ART / "STAGED_MANIFEST.json")
    estimates = read(ART / "a1/ESTIMATES.json")["lines"]
    assert manifest["lines"].keys() == estimates.keys()
    for label, row in manifest["lines"].items():
        argv = row["argv"]
        timeout_arg = argv.index("--") + 2
        registered = int(argv[timeout_arg].removesuffix("s"))
        assert argv[timeout_arg - 1] == "timeout" and registered == row["limit_s"]
        # Project-Tensor L79 / Forge GPU Window GW3 (2026) supplies the admission rails.
        # A1 supplies the formula. No prior art known to me for its exact constants.
        limit = max(registered, ceil(2 * estimates[label]["est"]) + 60)
        row["limit_s"] = limit
        argv[timeout_arg] = f"{limit}s"
        argv[argv.index("--min") + 1] = str(limit)
        argv[argv.index("--max") + 1] = str(limit + 40)

    script = Path(__file__).resolve()
    manifest["scripts"][str(script.relative_to(ROOT))] = sha(script)
    manifest["head"] = git("rev-parse", "HEAD").decode().strip()
    output = Path(os.environ["TMPDIR"]) / "STAGED_MANIFEST.json"
    put(output, manifest)
    digest = sha(output)
    with output.with_suffix(".sha256").open("x") as f:
        f.write(f"{digest}  {output.name}\n")
    print(f"re-sealed {len(manifest['lines'])} staged lines {digest}")


def reseal_suite():
    from apa_ds1def_cpu import env_for

    scratch = Path(os.environ["TMPDIR"])
    manifest = read(scratch / "STAGED_MANIFEST_A1.json")
    suite = read(R15_ARTEFACT / "STAGED_MANIFEST.json")["suite"]
    assert manifest["suite"] == suite
    keys = ("046-01", "054-01", "057-01", "058-01", "059-01", "059-02", "061-01", "062-01",
            "062-02", "063-01", "063-02", "064-01", "066-01", "067-01", "069-01", "070-01")
    files = dict.fromkeys(suite[key]["file"] for key in keys)
    collected = {}
    for arm in ("B", "P"):
        arm_scratch = scratch / f"catalogue-{arm}"
        arm_scratch.mkdir()
        env, export = env_for(arm, arm_scratch)
        env["XDG_CACHE_HOME"] = str(arm_scratch / "cache")
        for file in files:
            rails()
            target = arm_scratch / Path(file).with_suffix(".json").name
            argv = [sys.executable, "-B", "-P", str(ROOT / "scripts/apa_ds1def_pytest.py"), str(target),
                    "--collect-only", "-c", "pyproject.toml", "--basetemp", str(target.with_suffix("")), file]
            subprocess.run(argv, cwd=export, env=env, check=True, timeout=300)
            result = read(target)
            assert result["exit"] == 0 and not result["collection"] and not result["phases"], (arm, file)
            if arm == "B":
                tree = ast.parse((export / file).read_text())
                functions = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
                collected[file] = result["ids"], functions
            else:
                assert result["ids"] == collected[file][0], f"A2 B/P collection differs: {file}"

    # DS1 r15 Shard (2026) supplies the full-file and ordered slice IDs. A2 supplies the CPU membership filter.
    # No prior art known to me for the A2-specific selection rule.
    for key in keys:
        shard = suite[key]
        ids, functions = collected[shard["file"]]
        current = set(ids)
        assert len(current) == len(ids) and current <= set(shard["full_file_ids"]), key
        for nodeid in set(shard["full_file_ids"]) - current:
            function, parameter, _ = nodeid.split("::", 1)[1].partition("[")
            assert function not in functions or parameter, f"A2 missing unparametrized function: {nodeid}"
        for field in ("full_file_ids", "ids"):
            shard[field] = [nodeid for nodeid in shard[field] if nodeid in current]
        assert shard["ids"], f"A2 STOP: empty suite shard {key}"

    manifest["suite"] = suite
    script = Path(__file__).resolve()
    manifest["scripts"][str(script.relative_to(ROOT))] = sha(script)
    manifest["head"] = git("rev-parse", "HEAD").decode().strip()
    output = scratch / "STAGED_MANIFEST.json"
    put(output, manifest)
    digest = sha(output)
    with output.with_suffix(".sha256").open("x") as f:
        f.write(f"{digest}  {output.name}\n")
    print(f"re-sealed {len(manifest['lines'])} staged lines {digest}")


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    if sys.argv[1:] == ["r2-a2"]:
        rails()
        reseal_suite()
        return
    if sys.argv[1:] == ["r2-a1"]:
        rails()
        reseal_rails()
        return
    rails(memory=True)
    if sys.argv[1:] == ["build-plan"]:
        build_plan()
        return
    if not (ART / "FIXTURES.json").exists():
        copy_artifact()
    ds1 = read(R15_ARTEFACT / "STAGED_MANIFEST.json")
    cpu_catalogues = {name: lane["ids"] for name, lane in read(ART / "G0_CPU_CATALOGUE.json").items()}
    g6 = read(ART / "R9_FINAL.json")["selected_g6"]
    routes = read(ART / "G1_ROUTES.json")
    copy_coverage = read(ART / "G4_COPY_COVERAGE.json")
    readers = read(ART / "SOURCE_READERS.json")
    lines = {}

    def add(step, key, runs, *, label=None, rail=(90, 85), controls=(), exits=None):
        label = label or (step + "-" + key.replace("/", "-"))
        assert label not in lines
        output = str((ART / "gpu" / label).relative_to(ROOT))
        minimum, limit = rail
        argv = ["forge-gpu-run", "--min", str(minimum), "--max", "540", "--label", "ds1def-" + label,
                "--", "timeout", f"{limit}s", "python3", "-B", "-P", "scripts/apa_ds1def_step.py",
                step, key, output]
        lines[label] = dict(step=step, key=key, out=output, argv=argv, limit_s=limit, expected_live=0,
                            expected_dry=78, runs=runs, worker_exits=exits or [0] * len(runs), controls=controls)

    for i in range(1, 4):
        add("identity", f"{i:02d}", [("B", "legacy"), ("P", "legacy")], rail=(410, 480))
    for key in [f"{i:02d}" for i in range(1, 11)] + ["distinct", "nonfinite"]:
        add("pitch", key, [("B", "reference"), ("P", "compact"), ("P", "session")])
    for arm in ("MD1", "MD4", "MD5"):
        add("mutant", arm, [("B", "reference"), (arm, "session")], label="pitch-" + arm.lower(),
            exits=[0, 1], controls=("pitch-distinct", *[f"pitch-{i:02d}" for i in range(1, 11)]))
    contracts = {
        "02": ["tensor_cuda/tests/test_eng5s_status_checks.py"],
        "03": ["tensor_cuda/tests/test_apa_p1_tickets.py", "tensor_cuda/tests/test_apa_p1_exact_tie.py"],
        "04": ["tensor_cuda/tests/test_apa_p1_early_counter.py"],
    }
    add("contract", "01", [("P", "lifecycle")], rail=(180, 175))
    add("contract", "02", [("B", "legacy"), ("P", "legacy")], rail=(380, 470))
    add("contract", "03", [("B_hooks", "legacy"), ("P_hooks", "legacy")], rail=(370, 450))
    add("contract", "04", [("B_hooks", "legacy"), ("P_hooks", "legacy")], rail=(370, 450))

    for model, s in CELLS:
        add("pitch", f"{model}/{s}", [("B", "SP"), ("P", "SP"), ("P", "SESSION")], rail=(480, 500))
        add("copy", f"{model}/{s}", [("B", "SP"), ("P", "SESSION")], rail=(460, 480))
        for block in range(12):
            roles = list(itertools.permutations(ROLES))[block % 6]
            add("speed", f"{model}/{s}/{block+1:02d}", [("P" if r == "SESSION" else "B", r) for r in roles],
                rail=(480, 500), controls=(f"copy-{model}-{s}",))
    add("mutant", "MD7", [("MD7", "SESSION")], label="copy-md7", rail=(460, 480), exits=[1],
        controls=tuple(f"copy-{model}-{s}" for model, s in CELLS))
    for model in ("q17", "q4"):
        for w in WINDOWS:
            add("pitch", f"{model}/{w:02d}", [("B", "SP"), ("P", "SP"), ("P", "SESSION")], rail=(480, 500))
            add("quality", f"{model}/{w:02d}",
                [("B", "SP"), ("P", "SESSION"), ("P", "FLASH"), ("P", "F32"), ("P", "metrics")],
                rail=(480, 500), controls=(f"pitch-{model}-{w:02d}",))
    if g6 == "timing":
        for cell in ds1["compact_timing"]["repeats"]:
            for i in range(36):
                add("cost", f"{cell}/{i+1:02d}", ds1["compact_timing"]["tri_arm_orders"][i % 6],
                    rail=(480, 500))
    for key in ds1["suite"]:
        for build in ("B", "P"):
            add("suite", f"{build}/{key}", [(build, "pytest")], rail=(450, 470))

    patch_sha = read(ART / "BUILD_PLAN.json")["patch_sha256"]
    files = [*HARNESS.rglob("*"), *(ROOT / "scripts").glob("apa_ds1def_*.py"), ROOT / HOST_TEST]
    pins = ("BUILD_PLAN.json", "G0_BASELINE_SHA256.json", "G0_CPU_CATALOGUE.json", "G1_ROUTES.json",
            "G4_COPY_COVERAGE.json", "R9_FINAL.json", "SOURCE_READERS.json", "FIXTURES.json")
    manifest = dict(head=git("rev-parse", "HEAD").decode().strip(), base=BASE, builds=ARMS,
                    auxiliaries=("B_hooks", "P_hooks", "B_nopacked"), product_files=PROD,
                    patch_sha256=patch_sha, tokens_sha256=TOKEN_SHA,
                    receipt_pins={name: sha(ART / name) for name in pins},
                    scripts={str(p.relative_to(ROOT)): sha(p) for p in sorted(files)
                             if p.is_file() and p.suffix in (".py", ".c", ".cpp")},
                    cuda_visible_devices_cpu="", seed=20261130, bootstrap_draws=50000,
                    legacy_guards=12, refusal_messages_prefixed="ApaDecodeSession: ",
                    refusal_order=REFUSALS, two_device=dict(status="unscored", reason="one device, A5.4"),
                    quality=dict(max_kl_floor_ratio=1.5, window_indices=WINDOWS, per_window=256),
                    speed=dict(roles=ROLES, upper95_strictly_under=2.0, match_1p10_report=True,
                               cells=CELLS, known_nonfit=("q4", 32768), block_orders=list(itertools.permutations(ROLES))*2),
                    selected_g6=g6, compact_timing=ds1["compact_timing"], sass_normalizations=[
                        "fatbin container headers and build identifiers outside functions",
                        "internal-linkage namespace hash keyed to build path",
                        "absolute function addresses outside relative instruction offsets",
                    ],
                    tests=tests(cpu_catalogues, readers), suite=ds1["suite"], contracts=contracts,
                    identity_routes=routes, copy_coverage=copy_coverage, lines=lines)
    output = ART / "STAGED_MANIFEST.json"
    put(output, manifest)
    with (ART / "STAGED_MANIFEST.sha256").open("x") as f:
        f.write(f"{sha(output)}  {output.name}\n")
    with (ART / "STAGED_LINES.tsv").open("x") as f:
        print("line\tdry_exit\tworker_exits\tjudge_exit\targv", file=f)
        for label, row in lines.items():
            print(label, row["expected_dry"], ",".join(map(str, row["worker_exits"])),
                  row["expected_live"], shlex.join(row["argv"]), sep="\t", file=f)
    print(f"sealed {len(lines)} staged lines {sha(output)}")


if __name__ == "__main__":
    main()
