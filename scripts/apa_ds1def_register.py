"""Register F1 build inputs and derive the staged lines from the T16 seal."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
from difflib import unified_diff
from math import ceil
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from apa_ds1def_common import (ART, BASE, F1_RUN1, HARNESS, MODELS, NEW_BUILDS, PROD, REUSED, R1_ART,
                              R2_ART, ROOT, build_root, put, rails, read, sha, speed_cell)

HOST_TEST = "tensor_cuda/tests/test_apa_ds1def_host.py"
R2_SEAL = "15845d06f9f481fbb32e205af9d0415d8a5c46707448bb3d0d8d47b348c70988"
F1_RUN1_SEAL = "f86ff3db1e2053c5adde8fc71423d6316592a2b317398ed5117d9d6bcaa01aad"
F1_R2_SEAL = "f6878c654fcdebd83edb5da62bf73f80129b7ef686df9c58a6014c2df54dbc19"
RULING = "orders/APA_DS1DEF_F1_RULING1.md"
RESUME_FILES = ("tensor_cuda/src/apa_spo/packed_launcher.cuh", HOST_TEST)
CONSUMER_REQUESTS = [("q17", 2048, 32768), ("q17", 8192, 32768),
                     ("q4", 2048, 16384), ("q4", 8192, 16384)]


def revision(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT, timeout=90)


def old_manifest():
    source = R2_ART / "STAGED_MANIFEST.json"
    assert sha(source) == R2_SEAL
    return read(source)


def record_sha(path):
    with path.with_suffix(".sha256").open("x") as out:
        print(sha(path), path.name, file=out)


def patch_product(rev, name):
    tracked = revision("ls-files", "--", *PROD).decode().splitlines()
    assert set(tracked) == set(PROD)
    target = ART / name
    with target.open("xb") as f:
        f.write(revision("diff", "--no-ext-diff", "--binary", rev, "--", *PROD))
    record_sha(target)
    return sha(target)


def build_plan():
    changed_tests = revision("diff", "--name-only", "HEAD", "--",
                             "tensor_cuda/tests", "tc_signal/tests").decode().splitlines()
    assert changed_tests == [HOST_TEST], changed_tests
    head = revision("rev-parse", "HEAD").decode().strip()
    prior_path = F1_RUN1 / "STAGED_MANIFEST.json"
    assert sha(prior_path) == F1_RUN1_SEAL
    prior_f1 = read(prior_path)
    assert revision("diff", "--name-status", prior_f1["head"], head).decode().splitlines() == [f"A\t{RULING}"]
    prior_p = F1_RUN1 / "BUILD_P.json"
    assert sha(prior_p) == prior_f1["receipt_pins"][prior_p.name]
    previous = read(prior_p)
    resume_patch = ART / "ALLOCATOR.patch"
    with resume_patch.open("x") as output:
        for path in PROD:
            before = build_root("P") / "export" / path
            assert sha(before) == previous["source_sha256"][path], path
            after = ROOT / path
            if path in RESUME_FILES:
                assert sha(before) != sha(after), path
                output.writelines(unified_diff(before.read_text().splitlines(keepends=True),
                                               after.read_text().splitlines(keepends=True),
                                               fromfile=f"a/{path}", tofile=f"b/{path}"))
            else:
                assert sha(before) == sha(after), path
    record_sha(resume_patch)
    patch = patch_product("HEAD", "PRODUCT.patch")
    cumulative = patch_product(BASE, "PRODUCT_FROM_B.patch")
    build_inputs = ["scripts/apa_ds1def_build.py", "scripts/apa_ds1def_common.py"]
    build_inputs += [f"scripts/apa_ds1def_harness/{name}" for name in
                     ("BUILD.py", "cuda_trace.cpp", "apa_ab1_interop.cpp")]
    plan = ART / "BUILD_PLAN.json"
    put(plan, dict(head=head, base=BASE, prior_head=prior_f1["head"], prior_seal=F1_RUN1_SEAL,
                   ruling=RULING, ruling_sha256=sha(ROOT / RULING),
                   patch_sha256=patch, cumulative_patch_sha256=cumulative,
                   resume_sha256=sha(resume_patch), resume_files=RESUME_FILES,
                   prior_build_maps={f"BUILD_{arm}.json": prior_f1["receipt_pins"][f"BUILD_{arm}.json"]
                                     for arm in NEW_BUILDS},
                   product_sha256={path: sha(ROOT / path) for path in PROD},
                   build_scripts={path: sha(ROOT / path) for path in build_inputs},
                   new_builds=NEW_BUILDS, reused=REUSED))
    record_sha(plan)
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
        with (ART / f"BUILD_{arm}.json").open("xb") as target:
            target.write(source.read_bytes())
    put(ART / "G0_BASELINE_SHA256.json", checks)


def copy_pins(manifest):
    for name in ("FIXTURES.json", "G1_ROUTES.json", "G4_COPY_COVERAGE.json", "SOURCE_READERS.json"):
        source = R2_ART / name
        assert sha(source) == manifest["receipt_pins"][name]
        shutil.copyfile(source, ART / name)

    token_name = "inputs/tokens_test.npy"
    assert sha(R2_ART / token_name) == manifest["tokens_sha256"]
    (ART / token_name).parent.mkdir()
    shutil.copyfile(R2_ART / token_name, ART / token_name)


def capacity_plan():
    score_path = R2_ART / "GPU_SPEED_SCORE.json"
    fixtures_path = R2_ART / "FIXTURES.json"
    scores, fixtures = read(score_path), read(fixtures_path)
    rows = []
    # RTX 4070 SUPER 12 GB specification. Use decimal bytes as the fit ceiling.
    gpu_bytes = 12_000_000_000
    for model, length, requested in CONSUMER_REQUESTS:
        config = fixtures["model_shapes"][MODELS[model]]
        kv, d, nl = (config[k] for k in ("num_key_value_heads", "head_dim", "num_hidden_layers"))
        assert d == 128
        roles = scores[speed_cell(model, length)]["peak"]
        assert all(len(samples) == 12 for samples in roles.values())
        prior_peak = {role: max(x["peak_bytes"] for x in samples) for role, samples in roles.items()}
        old_capacity = length + 104
        cache_bytes = kv * 4 * d
        packed_bytes = kv * (d // 2 + 4)
        # DS1DEF DESIGN (2026), BF16/TQ4 ledger. Ours: capacity increment plus one handoff layer.
        row_bytes = {"FLASH": nl * cache_bytes,
                     "SP": nl * cache_bytes + (nl - 1) * packed_bytes,
                     "SESSION": nl * cache_bytes + (nl - 1) * packed_bytes}
        capacity = requested
        candidates = []
        while capacity >= old_capacity:
            extra = {role: stride * (capacity - old_capacity) for role, stride in row_bytes.items()}
            handoff = capacity * (cache_bytes + packed_bytes)
            projected = {role: prior_peak[role] + extra[role] + (handoff if role == "SESSION" else 0)
                         for role in roles}
            fits = max(projected.values()) <= gpu_bytes
            candidates.append(dict(capacity=capacity, increment_bytes=extra, one_session_layer_bytes=handoff,
                                   projected_bytes=projected, fits=fits))
            if fits:
                break
            capacity //= 2
        assert candidates and candidates[-1]["fits"], (model, length, requested, candidates)
        rows.append(dict(model=model, start=length, old_capacity=old_capacity, requested=requested,
                         capacity=capacity, measured_peak_bytes=prior_peak, bytes_per_row=row_bytes,
                         candidates=candidates,
                         reason=("requested capacity fits" if capacity == requested
                                 else "larger capacity exceeded the conservative device ceiling")))
    put(ART / "VRAM_CHECK.json", dict(gpu="NVIDIA GeForce RTX 4070 SUPER", ceiling_bytes=gpu_bytes,
        ceiling_basis="NVIDIA 12 GB hardware specification interpreted as decimal bytes",
        peak_source=str(score_path.relative_to(ROOT)), peak_sha256=sha(score_path),
        geometry_source=str(fixtures_path.relative_to(ROOT)), geometry_sha256=sha(fixtures_path),
        method="Per-role max of 12 NVML own-PID peaks, plus cache growth for every layer and a full "
               "additional SESSION handoff layer. Peak fields have one decode sample per block. "
               "This is a fit estimate and allocator reservation can differ in the new runs.",
        cells=rows))


def wall_estimates(manifest):
    logs = ROOT / "lead/ds1def_gpu/lines"
    lease_log = Path("/tmp/forge-gpu-run.log")
    lease_ends = defaultdict(list)
    for line in lease_log.read_text().splitlines():
        row = line.split("\t")
        if len(row) == 9 and row[1] == str(ROOT) and row[2].startswith("ds1def-") and row[7] == "ran":
            lease_ends[row[2][7:]].append((datetime.fromisoformat(row[0]).timestamp(), int(row[8])))

    results = {}
    for label, row in manifest["lines"].items():
        exit_file = R2_ART / "gpu" / label / "exit.json"
        prior = read(exit_file)
        assert prior["exit"] == row["expected_live"] and prior["arms"] == row["runs"]
        finish = exit_file.stat().st_mtime
        completed = [(end, rc) for end, rc in lease_ends[label] if 0 <= end - finish < 15 and rc == prior["exit"]]
        assert len(completed) == 1, (label, finish, completed)
        end, _ = completed[0]
        attempts = []
        for log in logs.glob(f"{label}.attempt*.log"):
            started = int(subprocess.check_output(["stat", "-c", "%W", log], timeout=10))
            if 0 < started <= finish and end - started <= row["limit_s"] + 15:
                attempts.append((started, log))
        assert attempts, (label, finish, end)
        start, log = max(attempts)
        results[label] = dict(est=max(1, ceil(end - start)), attempt_log=str(log.relative_to(ROOT)),
                              exit_receipt=str(exit_file.relative_to(ROOT)), start_unix_floor=start,
                              exit_unix=finish, lease_end_unix=end)
    return results


def checked_suite(prior, catalogues):
    census = read(ROOT / "lead/ds1def_gpu/SUITE_CENSUS.json")
    original = read(ROOT.parent / "tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")["suite"]
    assert original.keys() == prior["suite"].keys()
    touched = {original[key]["file"] for key in original if original[key] != prior["suite"][key]}
    collections = {}
    for arm, ids in catalogues["g7-suites"].items():
        by_file = defaultdict(list)
        for node in ids:
            by_file[node.split("::", 1)[0]].append(node)
        collections[arm] = {file: by_file[file] for file in touched}
    assert collections["B"] == collections["P"]
    result = {}
    for key, shard in original.items():
        file = shard["file"]
        if file in touched:
            ids = collections["B"][file]
            assert ids and set(ids) <= set(shard["full_file_ids"])
            full = set(ids)
            result[key] = dict(shard, full_file_ids=[x for x in shard["full_file_ids"] if x in full],
                               ids=[x for x in shard["ids"] if x in full])
        else:
            result[key] = shard
        assert result[key]["ids"] and result[key] == prior["suite"][key], key
    removed = sum(len(original[k]["ids"]) - len(result[k]["ids"]) for k in result)
    assert removed == 50 and len(touched) == 13
    put(ART / "GPU_SUITE_DERIVATION.json", dict(shards=len(result), removed=removed, touched=sorted(touched),
        catalogue=collections, lead_census_sha256=sha(ROOT / "lead/ds1def_gpu/SUITE_CENSUS.json"),
        current_source_and_parametrization=True))
    return result


def rederive_lines(prior, consumer_cells):
    estimates = wall_estimates(prior)
    rows = {label: deepcopy(row) for label, row in prior["lines"].items()}
    for model, length, capacity in consumer_cells:
        for block in range(1, 13):
            old = f"speed-{model}-{length}-{block:02d}"
            key = f"{speed_cell(model, length, capacity)}/{block:02d}"
            label = f"speed-{key.replace('/', '-')}"
            row = deepcopy(rows[old])
            row["key"] = key
            row["argv"][row["argv"].index("--label") + 1] = "ds1def-" + label
            row["argv"][-2] = key
            rows[label] = row
            estimates[label] = dict(estimates[old], matching_t16_line=old)
    for label, row in rows.items():
        assert estimates[label]["est"] > 0
        argv = row["argv"]
        # Forge GPU Window GW3 / L79 (2026), taken: admission rails. F1 pins the T16 estimator and margin.
        limit = max(row["limit_s"], 2 * estimates[label]["est"] + 60)
        estimates[label].update(registered=row["limit_s"], limit_s=limit)
        row["limit_s"] = limit
        argv[argv.index("--") + 2] = f"{limit}s"
        argv[argv.index("--min") + 1] = str(limit)
        argv[argv.index("--max") + 1] = str(limit + 40)
        row["out"] = str((ART / "gpu" / label).relative_to(ROOT))
        argv[-1] = row["out"]
        if row["step"] == "speed":
            _, length, design, *_ = row["key"].split("/")
            row["cache_capacity"] = int(design[1:]) if design.startswith("c") else int(length) + 104
    assert len(rows) == len(prior["lines"]) + 48
    changed = Counter(rows[key]["step"] for key in prior["lines"] if estimates[key]["registered"] != rows[key]["limit_s"])
    totals = dict(sum_est=sum(x["est"] for x in estimates.values()), sum_limit=sum(x["limit_s"] for x in estimates.values()),
                  maximum=max(estimates, key=lambda key: estimates[key]["limit_s"]), changed_existing_by_step=changed)
    put(ART / "ESTIMATES.json", dict(lines=estimates, totals=totals))
    return rows


def seal():
    prior = old_manifest()
    manifest = deepcopy(prior)
    plan = read(ART / "BUILD_PLAN.json")
    g6 = read(ART / "R9_FINAL.json")["selected_g6"]
    assert g6 == "census", g6
    cats = read(ART / "G0_CPU_CATALOGUE.json")
    catalogues = {name: {arm: rec["ids"] for arm, rec in lane["arms"].items()} for name, lane in cats.items()}
    session_ids = [node for node in catalogues["g7-suites"]["P"] if node.startswith(HOST_TEST + "::")]
    assert session_ids and not any(node.startswith(HOST_TEST + "::") for node in catalogues["g7-suites"]["B"])
    groups = {"G1": [], "G3": []}
    for node in session_ids:
        groups["G1" if "::test_existing_" in node else "G3"].append(node)
    manifest["tests"]["host"] = groups
    manifest["tests"]["G7"]["cpu_catalogues"] = catalogues
    manifest["tests"]["G7"]["expected_parity"] = "Exact existing outcomes; every P-only session test passes."
    manifest["suite"] = checked_suite(prior, catalogues)
    manifest["head"], manifest["patch_sha256"] = plan["head"], plan["patch_sha256"]
    manifest["product_files"] = PROD
    refusals = manifest["refusal_order"]
    refusals["construction"].insert(5, "ValueError: scale must be float32(1/sqrt(128))")
    for name in ("append_tail", "decode_tail"):
        refusals[name].remove("ValueError: stale append generation")
    manifest["selected_g6"] = g6
    cells = [(cell["model"], cell["start"], cell["capacity"]) for cell in read(ART / "VRAM_CHECK.json")["cells"]]
    manifest["speed"]["consumer_cells"] = cells
    manifest["lines"] = rederive_lines(prior, cells)

    for file in ("FIXTURES.json", "G1_ROUTES.json", "G4_COPY_COVERAGE.json", "SOURCE_READERS.json"):
        assert sha(ART / file) == prior["receipt_pins"][file], file
    pins = [*prior["receipt_pins"], "ESTIMATES.json", "VRAM_CHECK.json", "GPU_SUITE_DERIVATION.json",
            "MUTANT_REGISTRATION.json", "FIXTURE_SEED.json", "INSTRUMENT_BUILD.json"]
    pins.extend(f"BUILD_{arm}.json" for arm in (*REUSED, *NEW_BUILDS))
    pins.extend(("BUILD_PLAN.json", "ALLOCATOR.patch"))
    manifest["receipt_pins"] = {name: sha(ART / name) for name in pins}
    files = [*HARNESS.rglob("*"), *(ROOT / "scripts").glob("apa_ds1def_*.py"), ROOT / HOST_TEST]
    manifest["scripts"] = {str(path.relative_to(ROOT)): sha(path) for path in sorted(files)
                           if path.is_file() and path.suffix in (".py", ".c", ".cpp")}
    amendment_path = F1_RUN1 / "STAGED_AMENDMENT_04.json"
    amendment = read(amendment_path)
    assert amendment["original_manifest_sha256"] == F1_RUN1_SEAL
    for name, hashes in amendment["script_sha256"].items():
        assert manifest["scripts"][name] == hashes["after"]
        manifest["scripts"][name] = hashes["before"]
    output = ART / "STAGED_MANIFEST.json"
    put(output, manifest)
    record_sha(output)
    amendment["original_manifest_sha256"] = sha(output)
    amendment["rebinds"] = dict(file=str(amendment_path.relative_to(ROOT)),
                                from_manifest_sha256=F1_RUN1_SEAL, by="APA-DS1DEF-F1-R1")
    put(ART / "STAGED_AMENDMENT_05.json", amendment)
    with (ART / "STAGED_LINES.tsv").open("x") as f:
        print("line\tdry_exit\tworker_exits\tjudge_exit\targv", file=f)
        for label, row in manifest["lines"].items():
            print(label, row["expected_dry"], ",".join(map(str, row["worker_exits"])),
                  row["expected_live"], shlex.join(row["argv"]), sep="\t", file=f)
    print(f"sealed {len(manifest['lines'])} staged lines {sha(output)}")


def seal_a3(source, output_dir):
    assert sha(source) == F1_R2_SEAL
    manifest = read(source)
    labels = ["speed-q17-8192-c32768-12"]
    labels.extend(f"speed-q4-{length}-c16384-{block:02d}"
                  for length in (2048, 8192) for block in range(1, 13))
    # APA-DS1DEF-I1 R2 A1 / Forge GPU Window GW3 (2026): four-rail layout. A3 pins the rows and limit.
    limit = 1100
    for label in labels:
        row = manifest["lines"][label]
        argv = row["argv"]
        row["limit_s"] = limit
        argv[argv.index("--") + 2] = f"{limit}s"
        argv[argv.index("--min") + 1] = str(limit)
        argv[argv.index("--max") + 1] = str(limit + 40)
    manifest["head"] = revision("rev-parse", "HEAD").decode().strip()
    register = Path(__file__).resolve()
    manifest["scripts"][str(register.relative_to(ROOT))] = sha(register)
    output = output_dir / "STAGED_MANIFEST.json"
    put(output, manifest)
    record_sha(output)
    print(f"sealed {len(manifest['lines'])} staged lines {sha(output)}")


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    rails()
    command = sys.argv[1:] or ["seal"]
    if command == ["build-plan"]:
        copy_pins(old_manifest())
        build_plan()
    elif command == ["capacity-plan"]:
        capacity_plan()
    elif len(command) == 3 and command[0] == "seal-a3":
        seal_a3(Path(command[1]), Path(command[2]))
    else:
        assert command == ["seal"]
        seal()
