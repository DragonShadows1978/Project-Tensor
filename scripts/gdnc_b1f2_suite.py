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
from gdnc_b1f2_build import ART, ROOT, TMP, PRODUCT, PYBIND, archive, check, floors, now, save, sha

REG = ART / "EXPECTED_CHANGES.json"


def read(path):
    return json.loads(Path(path).read_text())


def export(name):
    arm = ("B" if name.startswith("B") else "E2")
    build = check(arm)
    dst = TMP / ("suite_" + name)
    prior = read(ROOT / "artifacts/eng9m1/suite/TREE_P.json")
    paths = ["tensor_cuda", "tests", "scripts", "tc_signal", "pyproject.toml", "tensor_gpu_v2",
             *prior["artifact_dirs"], "artifacts/carry_s0", "artifacts/apa_sp4g", "artifacts/bp_kernel_3", "orders"]
    additions = [*read(REG)["changed"], *read(REG)["new_files"]] if arm == "E2" else []
    info = archive(dst, dst.name, paths, additions, build["archive"]["base"])
    shutil.copyfile(build["module"], dst / build["module_rel"])
    check(arm, dst)
    info.update(module_sha256=build["module_sha256"], arm=arm, source_matches_build=True)
    save(ART / f"TREE_{name}.json", info)
    print(dst, arm, info["tar_sha256"], build["module_sha256"], flush=True)


def checked_tree(name):
    info = read(ART / f"TREE_{name}.json")
    root = Path(info["path"])
    check(("B" if name.startswith("B") else "E2"), root)
    for p, pin in info["overlay"].items():
        if sha(root / p) != pin["after"] or sha(ROOT / p) != pin["after"]:
            raise ValueError(f"overlay mismatch {root / p}")
    return root


class Reports:
    def pytest_collection_finish(self, session):
        self.items = [item.nodeid for item in session.items]
        for item in session.items:
            item.user_properties.append(("gdnc_b1f2_id", item.nodeid))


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
    if module.parent != root / "tensor_cuda/tensor_cuda" or sha(module) != check(("B" if name.startswith("B") else "E2"))["module_sha256"]:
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
    if os.environ.get("GDNC_HOST")=="1" and name in ("Bg","E2g"):
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("proof requires absent devices")
        save(temp/"dispatch.json",dict(args=args,module_sha256=sha(module),root=str(root)))
        return 0
    rc = int(pytest.main(args, plugins=[plugin]))
    save(temp / "collection.json", plugin.items)
    return rc


def outcomes(path):
    result = {}
    for case in ET.parse(path).iter("testcase"):
        prop = case.find("./properties/property[@name='gdnc_b1f2_id']")
        key = prop.get("value") if prop is not None else case.get("classname", "") + "::" + case.get("name")
        state = next((label for tag, label in (("error","error"), ("failure","failed"), ("skipped","skipped"))
                      if case.find(tag) is not None), "passed")
        if key in result and state != "error":
            raise ValueError(f"duplicate {key}")
        result[key] = state
    return result


def run(name, folder, targets, gpu=False):
    folder.mkdir(parents=True)
    if not gpu and os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise ValueError("invalid CPU visibility")
    fl = floors("pytest " + name, folder)
    log = folder / "pytest.log"
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = ["timeout", "110s" if gpu else "1550s", "nice", "-n", "0" if gpu else "19",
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
    new = [] if null else read(REG)["new_files"]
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


def cpu(name):
    if name == "T1":
        row = run("E2t3", TMP / "pytest" / "T1_3", read(REG)["new_tests"])
        row["verdict"] = "PASS" if row["complete"] and row["pytest_exit"]==0 and set(row["outcomes"].values())=={"passed"} else "RED"
        save(ART / "T1.json", row)
        return int(row["verdict"] != "PASS")
    row = run(name, TMP / "pytest" / name, ["tensor_cuda/tests", "tests"])
    save(ART / f"S1_{name}.json", row)
    if not row["complete"]:
        return 1
    if name == "E2":
        result = comparisons(read(ART / "S1_B.json"), row, TMP / "pytest" / name)
        save(ART / "S1.json", result)
        print(result["verdict"], len(result["unresolved"]), flush=True)
        return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(dict(worker=worker, cpu=cpu, export=export)[sys.argv[1]](*sys.argv[2:]))
