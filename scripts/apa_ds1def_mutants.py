"""Freeze and score F1 mutations against isolated copies of P."""
from difflib import unified_diff
import hashlib
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from apa_ds1def_common import ART, ROOT, TMP, host_env, put, rails, read, sha
from apa_ds1def_cpu import SESSION_TEST, limit_address_space

SOURCE = "tensor_cuda/tensor_cuda/apa_decode_session.py"
HEADER = "tensor_cuda/src/apa_spo/packed_launcher.cuh"
OOM_TEST = "test_session_allocator_oom_retry"

# DeMillo, Lipton and Sayward (1978), mutation testing. Taken: a single fault
# per run and passing control. Ours: REV1's exact fault list and named tests.
MUTATIONS = [
    ("M1", "or batch * kv_heads * visible_capacity > _MAX_INT):", "or False):", "test_constructor[range-grid]"),
    ("M2", "                or batch * heads > _MAX_INT // 4\n", "", "test_constructor[range-query]"),
    ("M3", "                or visible_capacity > _MAX_INT - 2047\n", "", "test_constructor[range-visible]"),
    ("M4", "visible_capacity = min(", "visible_capacity = max(", "test_constructor[capacity]"),
    ("M5", "if rows > self.visible_capacity - start:", "if False:", "test_session[over-capacity]"),
    ("M6", "        self._check_binding()\n        for src", "        for src", "test_session[append-stale]"),
    ("M7", 'raise ValueError("ApaDecodeSession: append source overlaps cache storage")', "pass", "test_session[overlap]"),
    ("M8", "if q.data_ptr() % 8:", "if False:", "test_session[alignment]"),
    ("M9", "_spo2._session_decode(q, *self._kv,", "_spo2._session_decode(q, *self._kv[::-1],", "test_session[decode-args]"),
    ("M10", "self._publish(start + rows, generation + 1)", "self._publish(start, generation + 1)", "test_session[publish]"),
    ("M11", 'raise TypeError("ApaDecodeSession: sessions cannot be copied or serialized")',
     "return object.__reduce_ex__(self, protocol)", "test_session[pickle]"),
    ("M12", "2 <= heads // kv_heads <= 8", "2 <= heads // kv_heads <= 9", "test_constructor[gqa-nine]"),
    ("M13", "        self._check_owner()\n        if not self.visible_rows",
     "        if not self.visible_rows", "test_session[owner]"),
    ("U1", 'if _spo2 is None or not hasattr(_spo2, "_session_decode"):', "if False:", "test_constructor[unpacked]"),
    ("U2", "if scale_bits != _SCALE_F32:", "if False:", "test_constructor[scale-neighbor]"),
    ("U3", "if index > _MAX_INT:", "if False:", "test_constructor[device-ordinal]"),
]
NATIVE_MUTATIONS = [
    ("U4", "     status=cudaMallocAsync(&a.storage->ptr,bytes,0);\n", "", OOM_TEST),
    ("U5", '     check_cuda_status(cudaStreamSynchronize(0),"ApaDecodeSession (cudaMallocAsync OOM retry)",'
     '"cudaStreamSynchronize (drain)");\n', "", OOM_TEST),
]


def changed(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def register():
    sources = {path: (ROOT / path).read_text() for path in (SOURCE, HEADER)}
    rows = []
    for path, mutations in ((SOURCE, MUTATIONS), (HEADER, NATIVE_MUTATIONS)):
        source = sources[path]
        for name, old, new, killer in mutations:
            mutated = changed(source, old, new)
            if path == SOURCE:
                compile(mutated, SOURCE, "exec")
            diff = list(unified_diff(source.splitlines(keepends=True), mutated.splitlines(keepends=True),
                                     fromfile="a/" + path, tofile="b/" + path))
            assert sum(line.startswith("+") and not line.startswith("+++") for line in diff) <= 1
            assert sum(line.startswith("-") and not line.startswith("---") for line in diff) == 1
            rows.append(dict(name=name, source=path, before=old, after=new, diff="".join(diff),
                             killer=SESSION_TEST + "::" + killer,
                             mutant_sha256=hashlib.sha256(mutated.encode()).hexdigest()))
    put(ART / "MUTANT_REGISTRATION.json", dict(sources={path: sha(ROOT / path) for path in sources},
        baseline="all session-file test IDs pass on exported P", kill_rule="named single test fails (pytest exit 1)",
        added={"U1": "packed build refusal without a REV1 witness",
               "U2": "new scale refusal", "U3": "native ordinal limit subclause of the device refusal",
               "U4": "drop session allocator retry", "U5": "drop session allocator drain check"},
        retained_native_witnesses="REV1 Probes 2, 3 and 7 plus existing native descriptor tests; wrong current "
                                  "device is exercised through the real session entry in test_constructor.",
        removed="unreachable stale-generation comparison removed under F1.4", mutants=rows))


def package_snapshot(package, target, source):
    target.mkdir()
    for entry in package.iterdir():
        if entry.name == "apa_decode_session.py":
            (target / entry.name).write_text(source)
        elif entry.name != "__pycache__":
            (target / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (target.parent / "tests").symlink_to(package.parent / "tests", target_is_directory=True)


def run_case(tree, temp, package_parent, target, log):
    env = host_env()
    env.pop("LD_PRELOAD", None)
    env.update(PYTHONPATH=str(package_parent), TMPDIR=str(temp), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    cmd = ["timeout", "300s", "nice", "-n", "19", sys.executable, "-B", "-P", "-m", "pytest",
           "-q", "-p", "no:cacheprovider", "--basetemp", str(temp / "pytest"), target]
    with log.open("x") as out:
        print(shlex.join(cmd), file=out, flush=True)
        proc = subprocess.run(cmd, env=env, cwd=tree, stdout=out, stderr=subprocess.STDOUT,
                              preexec_fn=limit_address_space)
        print(f"exit={proc.returncode}", file=out)
    return dict(command=cmd, cwd=str(tree.relative_to(ROOT) if tree.is_relative_to(ROOT) else tree),
                exit=proc.returncode, log=log.name)


def score():
    registration = read(ART / "MUTANT_REGISTRATION.json")
    build = read(ART / "BUILD_P.json")
    module = ROOT / build["module"]
    assert sha(module) == build["module_sha256"]
    package = module.parent
    tree = module.parents[2]
    sources = registration["sources"]
    assert {path: sha(tree / path) for path in sources} == sources
    scratch = TMP / "mutants"
    scratch.mkdir()
    baseline = run_case(tree, scratch, package.parent, SESSION_TEST, ART / "MUTANT_BASELINE.log")
    verdict = dict(registration_sha256=sha(ART / "MUTANT_REGISTRATION.json"), baseline=baseline,
                   native_module_sha256=build["module_sha256"], mutants=[])
    if baseline["exit"] == 0:
        for row in registration["mutants"]:
            rails()
            temp = scratch / row["name"]
            temp.mkdir()
            source = tree / row["source"]
            mutated = changed(source.read_text(), row["before"], row["after"])
            if row["source"] == HEADER:
                stage = temp
                target = stage / HEADER
                target.parent.mkdir(parents=True)
                target.write_text(mutated)
                test = stage / SESSION_TEST
                test.parent.mkdir(parents=True)
                shutil.copyfile(tree / SESSION_TEST, test)
                assert sha(test) == sha(tree / SESSION_TEST)
            else:
                stage = tree
                package_snapshot(package, temp / "tensor_cuda", mutated)
                target = temp / "tensor_cuda" / source.name
            assert sha(target) == row["mutant_sha256"]
            execution = run_case(stage, temp, temp, row["killer"], ART / f"MUTANT_{row['name']}.log")
            output = (ART / execution["log"]).read_text()
            execution["killed"] = execution["exit"] == 1 and row["killer"] in output
            if row["source"] == HEADER:
                execution["killed"] &= "AssertionError: ordered OOM recovery steps" in output
            verdict["mutants"].append(dict(row, **execution))
            if not execution["killed"]:
                break
    verdict["export_source_sha256_after"] = {path: sha(tree / path) for path in sources}
    write_path = ART / "MUTANTS.json"
    put(write_path, verdict)
    assert verdict["export_source_sha256_after"] == sources
    assert len(verdict["mutants"]) == len(registration["mutants"]) and all(x["killed"] for x in verdict["mutants"])
    print(f"{len(verdict['mutants'])} registered mutants killed")


if __name__ == "__main__":
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    {"register": register, "score": score}[sys.argv[1]]()
