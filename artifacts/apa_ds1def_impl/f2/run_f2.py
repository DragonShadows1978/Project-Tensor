import hashlib
import json
import os
from collections import Counter
from difflib import unified_diff
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

ART = Path(__file__).resolve().parent
ROOT = ART.parents[2]
TMP = Path("/tmp/ds1def_f2_scratch")
DEST = ROOT / "tensor_cuda/build-ds1def/r4/P"
EXPORT = DEST / "export"
CMAKE = DEST / "cmake"
F1 = ROOT / "artifacts/apa_ds1def_impl/f1/r2"
F1_EXPORT = ROOT / "tensor_cuda/build-ds1def/r3/P/export"
F1_COMMIT = "a3b0a3ac067edbaf597bdd5a6057ca92d913e6ec"
ORDER = "ce4d391b5eeed5dc69c34c09376d04569965d3f9"
F1_MAP = F1 / "BUILD_P.json"
NONPACKED_MAP = ROOT / "artifacts/apa_ds1def_impl/BUILD_B_nopacked.json"
F1_REG = F1 / "MUTANT_REGISTRATION.json"
F1_SEAL = F1 / "STAGED_MANIFEST.json"
F1_GPU = (F1_SEAL, F1_SEAL.with_suffix(".sha256"), F1 / "STAGED_AMENDMENT_06.json",
          F1 / "GPU_SPEED_SCORE.json", F1 / "GPU_QUALITY_SCORE.json", F1 / "GPU_SUITE_COMPARISON.json")

sys.path.insert(0, str(ROOT / "scripts"))
import apa_ds1def_cpu as r9
import apa_ds1def_mutants as mutations
from apa_ds1def_common import CUDA, PYBIND, host_env, put, read, sha

SOURCE = mutations.SOURCE
HEADER = mutations.HEADER
TEST = mutations.SESSION_TEST
TARGETS = (TEST, HEADER)
ENV = host_env()
ENV.pop("LD_PRELOAD", None)
ENV.update(TMPDIR=str(TMP))
F2_MUTATIONS = (
    ("X4", "if heads % kv_heads or not 2 <= heads // kv_heads <= 8:",
     "if not 2 <= heads // kv_heads <= 8:", "test_constructor[gqa-divisibility]"),
    ("X6", "if q.data_ptr() % 8:", "if q.data_ptr() % 16:", "test_query_alignment_boundary"),
    ("X9", '''        try:
            scale_bits = struct.pack("!f", scale)
        except (TypeError, ValueError, OverflowError, struct.error):
            scale_bits = None
        if scale_bits != _SCALE_F32:
            raise ValueError("ApaDecodeSession: scale must be float32(1/sqrt(128))")
        if _spo2 is None or not hasattr(_spo2, "_session_decode"):
            raise RuntimeError("ApaDecodeSession: requires a packed EB3 build")
''', '''        if _spo2 is None or not hasattr(_spo2, "_session_decode"):
            raise RuntimeError("ApaDecodeSession: requires a packed EB3 build")
        try:
            scale_bits = struct.pack("!f", scale)
        except (TypeError, ValueError, OverflowError, struct.error):
            scale_bits = None
        if scale_bits != _SCALE_F32:
            raise ValueError("ApaDecodeSession: scale must be float32(1/sqrt(128))")
''', "test_constructor[unpacked-wrong-scale]"),
)
CPP = ["cpp", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++"]
OBJDUMP = ["objdump", "-d", "--no-show-raw-insn"]


def rails(*, memory=False):
    for attempt in range(31):
        free = shutil.disk_usage(ROOT).free
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        print(f"workspace_free_bytes={free} MemAvailable_kib={available}", flush=True)
        if free < 40 * 1024**3:
            raise RuntimeError("disk stop: workspace free space is below 40 GiB")
        if not memory or available >= 12 * 1024**2:
            return {"workspace_free_bytes": free, "MemAvailable_kib": available}
        if attempt < 30:
            time.sleep(60)
    raise RuntimeError("memory stop: MemAvailable stayed below 12 GiB for 30 minutes")


def command(argv, log, *, cwd=ROOT, env=ENV, limit=300, output=None):
    argv = ["timeout", f"{limit}s", *map(str, argv)]
    print(f"cwd={cwd}\n{shlex.join(argv)}", file=log, flush=True)
    if output is None:
        execution = subprocess.run(argv, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
    else:
        with output.open("xb") as stream:
            execution = subprocess.run(argv, env=env, cwd=cwd, stdout=stream, stderr=log)
    print(f"exit={execution.returncode}", file=log, flush=True)
    return {"argv": argv, "cwd": str(cwd), "exit": execution.returncode}


def digest(path):
    if path.is_symlink():
        return hashlib.sha256(os.readlink(path).encode()).hexdigest()
    return sha(path)


def baseline_source(path):
    return subprocess.check_output(["git", "--no-optional-locks", "show", f"{F1_COMMIT}:{path}"], cwd=ROOT, env=ENV)


def registration():
    earlier = read(F1_REG)
    prior_results = read(F1 / "MUTANTS.json")
    assert [(row["name"], row["killer"]) for row in earlier["mutants"]] == [
        (row["name"], row["killer"]) for row in prior_results["mutants"] if row["killed"]]
    assert [(name, old, new, TEST + "::" + killer) for name, old, new, killer in
            (*mutations.MUTATIONS, *mutations.NATIVE_MUTATIONS)] == [
        (row["name"], row["before"], row["after"], row["killer"]) for row in earlier["mutants"]]
    assert sha(F1_MAP) == read(F1_SEAL)["receipt_pins"]["BUILD_P.json"]
    plan = {
        "order": ORDER, "f1_commit": F1_COMMIT,
        "baseline": "all 99 exported P session test IDs pass without caller LD_PRELOAD, no skipped IDs",
        "kill_rule": "exit 1 at the named test for all mutants; X4, X6 and X9 must show the predicted failure",
        "prior_registration_sha256": sha(F1_REG), "patch_sha256": sha(ART / "PRODUCT.patch"),
        "source_map_f1_sha256": sha(F1_MAP), "nonpacked_map_sha256": sha(NONPACKED_MAP),
        "driver_sha256": sha(Path(__file__)), "scorer_sha256": sha(ROOT / "scripts/apa_ds1def_mutants.py"),
        "r9_sha256": sha(ROOT / "scripts/apa_ds1def_cpu.py"),
        "gpu_receipt_pins": {str(path.relative_to(ROOT)): sha(path) for path in F1_GPU},
        "edited_sources": {path: sha(ROOT / path) for path in TARGETS},
        "sources": {path: sha(ROOT / path) for path in (SOURCE, HEADER)},
        "new_failure_messages": {
            "X4": "ApaDecodeSession: cudaGetDevice failed:",
            "X6": "ApaDecodeSession: query must be 8-byte aligned",
            "X9": "ApaDecodeSession: requires a packed EB3 build",
        },
        "token_command": CPP,
        "host_normalization": "GNU objdump section and symbol records. Ignore leading section/symbol/instruction "
                              "addresses and resolved absolute destination addresses. For a symbol-resolved RIP "
                              "reference ignore the address displacement, retaining the symbol and its offset. "
                              "Normalize the two exact P build roots and R9 generated CUDA symbol IDs. Preserve "
                              "all other instruction text, constants, symbol-relative offsets and block order.",
        "sass_normalization": {"path_hash": r9.PATH_HASH.pattern, "tu_id": r9.TU_ID.pattern},
        "mutants": [],
    }
    assert sha(ROOT / SOURCE) == earlier["sources"][SOURCE]
    specs = [(row["name"], row["source"], row["before"], row["after"], row["killer"])
             for row in earlier["mutants"]]
    specs += [(name, SOURCE, old, new, TEST + "::" + killer) for name, old, new, killer in F2_MUTATIONS]
    for name, path, old, new, killer in specs:
        source = (ROOT / path).read_text()
        mutant = mutations.changed(source, old, new)
        if path == SOURCE:
            compile(mutant, SOURCE, "exec")
        plan["mutants"].append({
            "name": name, "source": path, "before": old, "after": new, "killer": killer,
            "mutant_sha256": hashlib.sha256(mutant.encode()).hexdigest(),
            "diff": "".join(unified_diff(source.splitlines(keepends=True), mutant.splitlines(keepends=True),
                                         fromfile="a/" + path, tofile="b/" + path)),
        })
    put(ART / "MUTANT_REGISTRATION.json", plan)
    registration_path = ART / "MUTANT_REGISTRATION.json"
    with (ART / "MUTANT_REGISTRATION.sha256").open("x") as stream:
        print(f"{sha(registration_path)}  {registration_path.name}", file=stream)


def registered():
    filename = ART / "MUTANT_REGISTRATION.json"
    assert (ART / "MUTANT_REGISTRATION.sha256").read_text().split() == [sha(filename), filename.name]
    plan = read(filename)
    assert all(sha(ROOT / path) == pin for path, pin in plan["edited_sources"].items())
    assert sha(ART / "PRODUCT.patch") == plan["patch_sha256"]
    assert sha(Path(__file__)) == plan["driver_sha256"]
    assert sha(F1_MAP) == plan["source_map_f1_sha256"]
    assert sha(ROOT / "scripts/apa_ds1def_mutants.py") == plan["scorer_sha256"]
    assert sha(ROOT / "scripts/apa_ds1def_cpu.py") == plan["r9_sha256"]
    return plan


def tokens():
    registered()
    f1 = TMP / "packed_launcher.f1.cuh"
    f1.write_bytes(baseline_source(HEADER))
    before, after = f1.read_bytes(), (ROOT / HEADER).read_bytes()
    line_count = [len(arm.splitlines()) for arm in (before, after)]
    line_changes = [i for i, (left, right) in enumerate(zip(before.splitlines(), after.splitlines()), 1)
                    if left != right]
    outputs = [TMP / f"packed_launcher.{arm}.cpp" for arm in ("f1", "f2")]
    with (ART / "G-F2c.log").open("x") as log:
        executions = [command([*CPP, path], log, output=output)
                      for path, output in zip((f1, ROOT / HEADER), outputs)]
    canonical = [b"\n".join(line for line in path.read_bytes().splitlines() if line.strip()) for path in outputs]
    passed = (all(row["exit"] == 0 for row in executions) and canonical[0] and canonical[0] == canonical[1]
              and line_count[0] == line_count[1] and line_changes == [101]
              and before.splitlines()[100].strip().startswith(b"//") and after.splitlines()[100] == b"")
    put(ART / "G-F2c.json", dict(commands=executions, lines=line_count, changed_raw_lines=line_changes,
                                preprocessed_nonblank_lines=len(canonical[0].splitlines()),
                                preprocessed_sha256=[hashlib.sha256(arm).hexdigest() for arm in canonical],
                                exit=0 if passed else 1))
    assert passed, "G-F2c mismatch"
    print(f"G-F2c PASS: {line_count[0]} physical lines in both files")


def build():
    plan = registered()
    assert read(ART / "G-F2c.json")["exit"] == 0
    preflight = rails(memory=True)
    f1 = read(F1_MAP)
    assert sha(ROOT / f1["module"]) == f1["module_sha256"]
    assert not DEST.exists()
    DEST.mkdir(parents=True)
    source_map = {}
    for path, pinned in f1["source_sha256"].items():
        if not path.startswith("tensor_cuda/"):
            continue
        original = F1_EXPORT / path
        assert digest(original) == pinned, path
        if path in TARGETS:
            assert original.read_bytes() == baseline_source(path), path
            original = ROOT / path
            pinned = plan["edited_sources"][path]
        target = EXPORT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target, follow_symlinks=False)
        assert digest(target) == pinned, path
        source_map[path] = pinned

    with (ART / "BUILD_P.log").open("x") as log:
        configure = command(["nice", "-n", "19", "prlimit", "--as=15032385536", "--",
                             "cmake", "-S", EXPORT / "tensor_cuda", "-B", CMAKE, "-G", "Unix Makefiles",
                             "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_BUILD_TYPE=Release",
                             f"-DCMAKE_CUDA_COMPILER={CUDA / 'bin/nvcc'}", f"-DCUDAToolkit_ROOT={CUDA}",
                             "-DPython_EXECUTABLE=/usr/bin/python3", f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYBIND}",
                             "-DCMAKE_CUDA_FLAGS=", "-DCMAKE_CXX_FLAGS=", "-DTC_APA_PACKED=TRUE"], log, limit=600)
        assert configure["exit"] == 0, configure
        rails(memory=True)
        compile_module = command(["nice", "-n", "19", "/usr/bin/time", "-v", "prlimit", "--as=15032385536",
                                  "--", "cmake", "--build", CMAKE, "-j", "1"], log, limit=3599)
        assert compile_module["exit"] == 0, compile_module
        rails()

    module = EXPORT / "tensor_cuda/tensor_cuda" / Path(f1["module"]).name
    assert module.is_file()
    assert {path: digest(EXPORT / path) for path in source_map} == source_map
    put(ART / "BUILD_P.json", {
        "arm": "P", "commit": F1_COMMIT, "order": ORDER, "module": str(module.relative_to(ROOT)),
        "module_sha256": sha(module), "patch_sha256": plan["patch_sha256"],
        "f1_pin": {"record": str(F1_MAP.relative_to(ROOT)), "record_sha256": sha(F1_MAP),
                   "module": f1["module"], "module_sha256": f1["module_sha256"]},
        "source_sha256": source_map, "export_sha256_before_and_after_match": True,
        "packed": True, "hooks": False, "cuda": "12.6", "arch": 89,
        "preflight": preflight, "configure": configure, "compile": compile_module,
        "memory_control": "one compiler job; RLIMIT_AS=14 GiB per process; host cgroup has no MemoryMax",
    })
    print("r4 P built:", module, sha(module))


def checked_module(record):
    module = ROOT / record["module"]
    assert sha(module) == record["module_sha256"]
    return module


def plain():
    registered()
    module = checked_module(read(ART / "BUILD_P.json"))
    env = dict(ENV, PYTHONPATH=str(module.parent.parent))
    with (ART / "G-F2a.log").open("x") as log:
        print(f"CUDA_VISIBLE_DEVICES={ENV['CUDA_VISIBLE_DEVICES']!r} "
              f"caller_LD_PRELOAD={'LD_PRELOAD' in env} PYTHONPATH={env['PYTHONPATH']}", file=log)
        execution = command(["/usr/bin/python3", "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                             "--basetemp", TMP / "plain-pytest", "-rs", "tests/test_apa_ds1def_host.py"],
                            log, cwd=module.parent.parent, env=env)
    output = (ART / "G-F2a.log").read_text()
    passed = execution["exit"] == 0 and bool(re.search(r"\b99 passed in ", output)) and "skipped" not in output
    put(ART / "G-F2a.json", dict(execution=execution, passed=99 if passed else None,
                                caller_preload=False, module_sha256=sha(module), exit=0 if passed else 1))
    assert passed, "G-F2a did not pass all 99 tests with zero skips"
    print(re.search(r"^.*99 passed in .*$", output, re.MULTILINE)[0])


def mutation_gate():
    plan = registered()
    assert read(ART / "G-F2a.json")["exit"] == 0
    mutations.ART = ART
    mutations.TMP = TMP
    mutations.host_env = lambda: ENV.copy()
    mutations.rails = rails
    mutations.score()
    result = read(ART / "MUTANTS.json")
    for name, message in plan["new_failure_messages"].items():
        row, = [row for row in result["mutants"] if row["name"] == name]
        assert message in (ART / row["log"]).read_text(), name
    f1 = read(NONPACKED_MAP)
    assert sha(NONPACKED_MAP) == plan["nonpacked_map_sha256"] and not f1["packed"]
    unpacked = checked_module(f1)
    packed = checked_module(read(ART / "BUILD_P.json"))
    stage = TMP / "nonpacked"
    stage.mkdir()
    pristine = (EXPORT / SOURCE).read_text()
    x9 = next(row for row in plan["mutants"] if row["name"] == "X9")
    executions = {}
    for arm, source, expected in (
        ("plain", pristine, 0), ("X9", mutations.changed(pristine, x9["before"], x9["after"]), 1),
    ):
        temp = stage / arm
        temp.mkdir()
        package = temp / "tensor_cuda"
        package.mkdir()
        for entry in packed.parent.iterdir():
            if entry.name == "apa_decode_session.py":
                (package / entry.name).write_text(source)
            elif entry == packed:
                (package / entry.name).symlink_to(unpacked)
            elif entry.name != "__pycache__":
                (package / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
        (temp / "tests").symlink_to(packed.parent.parent / "tests", target_is_directory=True)
        with (ART / f"NONPACKED_{arm}_module.log").open("x") as log:
            env = dict(ENV, PYTHONPATH=str(temp))
            verification = command([
                "/usr/bin/python3", "-B", "-P", "-c",
                "from pathlib import Path; import sys; import tensor_cuda as tc; "
                "assert Path(tc._C.__file__).resolve() == Path(sys.argv[1]).resolve(); "
                "assert tc._spo2 is None; print(tc._C.__file__, 'has no packed initializer')", unpacked,
            ], log, cwd=EXPORT, env=env)
            assert verification["exit"] == 0
        execution = mutations.run_case(EXPORT, temp, temp, x9["killer"], ART / f"NONPACKED_{arm}.log")
        assert execution["exit"] == expected, execution
        if expected:
            assert plan["new_failure_messages"]["X9"] in (ART / execution["log"]).read_text()
        executions[arm] = {"module_check": verification, "test": execution}
    put(ART / "G-F2b.json", {"mutants": len(result["mutants"]), "native_nonpacked": executions,
                             "native_nonpacked_sha256": sha(unpacked), "exit": 0})
    print("X9 real non-packed module: baseline exit 0, mutant exit 1")


def host_blocks(path, rewrites):
    blocks = {}
    section = None
    key = None
    build_roots = (str(DEST), str(F1_EXPORT.parent))
    with path.open() as stream:
        for line in stream:
            line = line.strip()
            if match := re.fullmatch(r"Disassembly of section (.+):", line):
                section, key = match[1], None
                assert section not in blocks, section
                blocks[section] = {}
            elif section and (match := re.fullmatch(r"[0-9a-f]+ <(.+)>:", line)):
                name = r9.sass_symbol(match[1], rewrites)
                occurrence = len(blocks[section])
                key = f"{occurrence:06}/{name}"
                blocks[section][key] = []
                rewrites["symbol_address"] += 1
            elif section and line:
                if key is None:
                    key = "000000/<section entry>"
                    blocks[section][key] = []
                for root in build_roots:
                    rewrites["build_path"] += line.count(root)
                    line = line.replace(root, "<P>")
                line, n = re.subn(r"^[0-9a-f]+:\s*", "", line)
                rewrites["instruction_address"] += n
                if re.search(r"#\s*[0-9a-f]+ <[^>]+>", line):
                    line, n = re.subn(r"-?0x[0-9a-f]+(?=\(%rip\))", "<rip>", line)
                    rewrites["rip_displacement"] += n
                line, n = re.subn(r"(?<!\S)[0-9a-f]+ (?=<[^>]+>)", "", line)
                rewrites["resolved_address"] += n
                blocks[section][key].append(r9.sass_symbol(line, rewrites))
    assert blocks and all(section_blocks for section_blocks in blocks.values())
    return blocks


def compare_maps(left, right):
    return {"removed": sorted(left.keys() - right.keys()), "added": sorted(right.keys() - left.keys()),
            "differing": sorted(key for key in left.keys() & right.keys() if left[key] != right[key]),
            "equal": sum(left[key] == right[key] for key in left.keys() & right.keys())}


def binaries():
    plan = registered()
    assert read(ART / "G-F2b.json")["exit"] == 0
    assert all(sha(ROOT / path) == pin for path, pin in plan["gpu_receipt_pins"].items())
    records = {"f1": read(F1_MAP), "f2": read(ART / "BUILD_P.json")}
    reports, hosts = {}, {}
    with (ART / "G-F2d.log").open("x") as log:
        for arm, record in records.items():
            module = checked_module(record)
            sass_path, host_path = (TMP / f"{arm}.{ext}" for ext in ("sass", "objdump"))
            sass_cmd = command([CUDA / "bin/cuobjdump", "-sass", module], log, limit=600, output=sass_path)
            host_cmd = command([*OBJDUMP, module], log, limit=600, output=host_path)
            assert sass_cmd["exit"] == host_cmd["exit"] == 0, (sass_cmd, host_cmd)
            sass_rewrites, host_rewrites = Counter(), Counter()
            functions = r9.sass_functions(sass_path, sass_rewrites)
            assert functions and all(key.startswith("sm_89/") for key in functions)
            if arm == "f1":
                historical = read(F1 / "R9_FINAL.json")["builds"]["P"]["functions"]
                assert functions == historical, "fresh F1 SASS differs from its R9 receipt"
            hosts[arm] = host_blocks(host_path, host_rewrites)
            host_hashes = {
                section: {key: hashlib.sha256("\n".join(lines).encode()).hexdigest()
                          for key, lines in blocks.items()}
                for section, blocks in hosts[arm].items()
            }
            reports[arm] = {"module_sha256": sha(module),
                            "sass": dict(sass_cmd, functions=functions, rewrites=sass_rewrites,
                                         raw_path=str(sass_path), raw_sha256=sha(sass_path)),
                            "host": dict(host_cmd, sections=host_hashes, rewrites=host_rewrites,
                                         raw_path=str(host_path), raw_sha256=sha(host_path))}

    before, after = reports["f1"], reports["f2"]
    sass = compare_maps(before["sass"]["functions"], after["sass"]["functions"])
    a, b = before["host"]["sections"], after["host"]["sections"]
    section_names = compare_maps({key: None for key in a}, {key: None for key in b})
    host = {section: compare_maps(a.get(section, {}), b.get(section, {})) for section in sorted(a.keys() | b.keys())}
    with (ART / "G-F2d-host.diff").open("x") as delta:
        for section, result in host.items():
            for key in sorted(result["differing"] + result["removed"] + result["added"]):
                delta.writelines(line + "\n" for line in unified_diff(
                    hosts["f1"].get(section, {}).get(key, []), hosts["f2"].get(section, {}).get(key, []),
                    fromfile=f"f1/{section}/{key}", tofile=f"f2/{section}/{key}", lineterm=""))
    passed = not any(result[k] for result in (sass, section_names, *host.values())
                     for k in ("removed", "added", "differing"))
    put(ART / "G-F2d.json", dict(arms=reports, sass=sass, host_sections=section_names, host_blocks=host,
                                f1_gpu_receipt_pins=plan["gpu_receipt_pins"], exit=0 if passed else 1))
    print(f"G-F2d {'PASS' if passed else 'RED'}: SASS equal={sass['equal']}, "
          f"host sections={section_names['equal']}, equal host blocks={sum(r['equal'] for r in host.values())}")
    assert passed, "G-F2d differences: see gate receipt and host diff"


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert TMP.is_dir()
    {"register": registration, "tokens": tokens, "build": build, "plain": plain,
     "mutants": mutation_gate, "binaries": binaries}[sys.argv[1]]()
