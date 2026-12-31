"""Clean archive suite comparisons from JUnit test IDs."""
# Project-Tensor CARRY-I1 (2026), exports and workers. pytest (2004) JUnit XML.
# Local outcome comparison and L124 retries. Unverified — lead to check.
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_m0f3_build import ART, BASE, E3_COMMIT, E3_SHA, ROOT, TMP, PRODUCT, PYBIND, archive, check, floors, new_files, now, save, sha

SLOT = "tensor_cuda/tests/test_gdnc_m0f3_slot.py"
M0 = "tensor_cuda/tests/test_gdnc_m0_memory_stats.py"


def read(path):
    return json.loads(Path(path).read_text())


def arm_of(name):
    return dict(E3="E3", E4="E4", E4g="E4", MU="MU")[name]


def export(name):
    arm = arm_of(name)
    build = check(arm)
    dst = TMP / ("suite_" + name)
    paths = ["tensor_cuda"]
    if name in ("E3", "E4"):
        prior = read(ROOT / "artifacts/eng9m1/suite/TREE_P.json")
        paths += ["tests", "scripts", "tc_signal", "pyproject.toml", "tensor_gpu_v2",
                  *prior["artifact_dirs"], "artifacts/carry_s0", "artifacts/apa_sp4g", "artifacts/bp_kernel_3", "orders"]
    additions = [] if arm == "E3" else [*PRODUCT, *(p for p in new_files() if len(paths) > 1 or p.startswith("tensor_cuda/"))]
    info = archive(dst, dst.name, paths, additions, E3_COMMIT if arm == "E3" else BASE)
    if arm == "MU":
        shutil.copyfile(Path(build["source"]) / PRODUCT[0], dst / PRODUCT[0])
    shutil.copyfile(build["module"], dst / build["module_rel"])
    check(arm, dst)
    info.update(module_sha256=build["module_sha256"], arm=arm, source_matches_build=True)
    save(ART / f"TREE_{name}.json", info)
    print(dst, arm, info["tar_sha256"], build["module_sha256"], flush=True)


def checked_tree(name):
    info = read(ART / f"TREE_{name}.json")
    root = Path(info["path"])
    check(arm_of(name), root)
    for p, pin in info["overlay"].items():
        if p not in PRODUCT and sha(root / p) != pin["after"]:
            raise ValueError(f"overlay mismatch {root / p}")
    return root


class Reports:
    def pytest_collection_finish(self, session):
        self.items = [item.nodeid for item in session.items]
        for item in session.items:
            item.user_properties.append(("gdnc_m0f3_id", item.nodeid))


def protect(event, args):
    if event in ("os.putenv", "os.unsetenv") and args[0] == b"CUDA_VISIBLE_DEVICES":
        if event == "os.unsetenv" or args[1] != b"99":
            raise RuntimeError("L58 visibility change refused")
    if event == "subprocess.Popen" and args[3] is not None and args[3].get("CUDA_VISIBLE_DEVICES") != "99":
        raise RuntimeError("L58 child visibility change refused")


def worker(name, folder, *targets):
    root, temp = checked_tree(name), Path(folder)
    work = temp / "tmp"
    work.mkdir()
    os.environ["TMPDIR"] = str(work)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TC_SIGNAL_PYBIND11_INCLUDE"] = PYBIND + "/include"
    os.chdir(root)
    paths = [str(root / "tensor_cuda"), str(root / "tc_signal"), str(root)]
    sys.path[:0] = paths
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    import tensor_cuda as tc
    module = Path(tc._C.__file__).resolve()
    if module.parent != root / "tensor_cuda/tensor_cuda" or sha(module) != check(arm_of(name))["module_sha256"]:
        raise ValueError(f"wrong package {module}")
    import pytest
    plugin = Reports()
    args = ["-q", "-p", "no:cacheprovider", "--rootdir=" + str(root), "--basetemp=" + str(temp / "base"),
            "--continue-on-collection-errors", "--disable-warnings", "--tb=line",
            "--junitxml=" + str(temp / "suite.xml")]
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "99":
        sys.addaudithook(protect)
    args.extend(targets)
    sys.argv = [sys.argv[0]]
    if os.environ.get("GDNC_HOST")=="1" and name == "E4g":
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("proof requires absent devices")
        args.append("--collect-only")
    rc = int(pytest.main(args, plugins=[plugin]))
    save(temp / "collection.json", plugin.items)
    return rc


def outcomes(path):
    result = {}
    for case in ET.parse(path).iter("testcase"):
        prop = case.find("./properties/property[@name='gdnc_m0f3_id']")
        key = prop.get("value") if prop is not None else case.get("classname", "") + "::" + case.get("name")
        state = next((label for tag, label in (("error","error"), ("failure","failed"), ("skipped","skipped"))
                      if case.find(tag) is not None), "passed")
        if key in result and state != "error":
            raise ValueError(f"duplicate {key}")
        result[key] = state
    return result


def run(name, folder, targets, gpu=False, extra=None):
    folder.mkdir(parents=True)
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise ValueError("invalid CPU visibility")
    fl = floors("pytest " + name, folder)
    log = folder / "pytest.log"
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", **(extra or {}))
    cmd = ["timeout", f"{gpu}s" if gpu else "1550s", "nice", "-n", "19",
           "python3", "-B", "-P", str(Path(__file__).resolve()), "worker", name, str(folder), *targets]
    load, start = os.getloadavg(), now()
    with log.open("x") as stream:
        task = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    xml = folder / "suite.xml"
    ids = outcomes(xml) if xml.exists() else {}
    collected = read(folder / "collection.json") if (folder / "collection.json").exists() else []
    missing = sorted(set(collected) - set(ids))
    rep = dict(command=cmd, start=start, end=now(), floors=fl, pytest_exit=task.returncode, load=load,
               log=str(log), log_sha256=sha(log), xml=str(xml), xml_sha256=sha(xml) if xml.exists() else None,
               arm=name, nice=os.nice(0), collected=len(collected), missing=missing, outcomes=ids,
               counts=dict(Counter(ids.values())), complete=bool(collected and not missing and task.returncode in (0, 1)))
    save(folder / "run.json", rep)
    print(folder, task.returncode, rep["counts"], "complete", rep["complete"], len(missing), flush=True)
    return rep


def comparisons(left, right, folder, null=False, gpu=False):
    b, e = left["outcomes"], right["outcomes"]
    new = [] if null else [SLOT]
    extra = sorted(set(e) - set(b))
    unexpected = [k for k in extra if k.split("::")[0] not in new]
    diffs = {k: [b[k], e.get(k)] for k in b if b[k] != e.get(k)}
    retries = {}
    remaining = dict(diffs)
    for idx, (key, pair) in enumerate(diffs.items()):
        if "passed" not in pair or not {"failed", "error"}.intersection(pair):
            continue
        arm = (left, right)[pair.index("passed") ^ 1]["arm"]
        retries[key] = []
        for attempt in range(3):
            row = run(arm, folder / f"retry_{idx}_{attempt}", [key], gpu)
            retries[key].append(row)
            if row["complete"] and row["outcomes"] == {key:"passed"}:
                remaining.pop(key)
                break
    ok = bool(b and left["complete"] and right["complete"] and not unexpected and not remaining)
    return dict(base_count=len(b), after_count=len(e), additional_ids=extra, unexpected=unexpected,
                differences=diffs, retries=retries, unresolved=remaining, verdict="PASS" if ok else "RED")


def rows(name, folder):
    records = folder.with_name(folder.name + "_rows")
    records.mkdir(parents=True)
    row = run(name, folder, [M0, SLOT], extra=dict(GDNC_M0F3_ROW_DIR=str(records)))
    row["rows"] = {p.stem: read(p) for p in sorted(records.glob("*.json"))}
    return row


def cpu(name):
    folder = TMP / "pytest" / name
    if name == "T1":
        row = rows("E4g", folder)
        skipped = [k for k, v in row["outcomes"].items() if v != "passed"]
        row["verdict"] = "PASS" if (row["complete"] and row["pytest_exit"] == 0 and len(row["rows"]) == 15
                                    and skipped == [SLOT + "::test_pool_counters_follow_an_allocation"]) else "RED"
        save(ART / "T1.json", row)
    elif name == "M":
        row = rows("MU", folder)
        want = {k for k in row["outcomes"] if "::test_failed_call_leaves_a_clean_slot[" in k}
        failed = {k for k, v in row["outcomes"].items() if v == "failed"}
        hit = {k: r for k, r in row["rows"].items() if not k.endswith("-none-0")}
        row["rows_marked"] = sum(set(r["markers"]) == {check("MU")["mutation"]["marker"]} for r in hit.values())
        row["rows_with_stale_slot"] = sum(r["call"]["slot"] == 1 for r in hit.values())
        row["rows_with_later_failure"] = sum(r["after"]["outcome"] != "ok" for r in hit.values())
        row["killed"] = sorted(failed)
        row["mutation"] = check("MU")["mutation"]
        row["module_sha256"] = check("MU")["module_sha256"]
        ok = row["complete"] and failed == want and len(hit) == len(want) == row["rows_marked"] == row["rows_with_stale_slot"] == 13
        row["verdict"] = "PASS" if ok else "RED"
        save(ART / "MUTANT.json", row)
    else:
        row = run(name, folder, ["tensor_cuda/tests", "tests"])
        save(ART / f"S1_{name}.json", row)
        row["verdict"] = "PASS" if row["complete"] else "RED"
        if name == "E4" and row["complete"]:
            row = comparisons(read(ART / "S1_E3.json"), row, folder)
            save(ART / "S1.json", row)
    print(name, row["verdict"], flush=True)
    return int(row["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(dict(worker=worker, cpu=cpu, export=export)[sys.argv[1]](*sys.argv[2:]))
