"""Seal, dry-run, dispatch, execute and verify line G of ENG-GDNC-M0-F3."""
# Project-Tensor ENG-GDNC-B1-F3 (2026), sealed argv, host proof and verdict fixtures. FIPS 180-4 (2015), SHA-256.
# Local byte comparison of one chunked row on two modules. Unverified — lead to check.
import copy
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_m0f3_build import ART, ROOT, TMP, check, floors, now, save, sha
from gdnc_m0f3_suite import SLOT, checked_tree, read, run as pytest_run

LINE = ART / "GPU_LINE.json"
GPU = TMP / "gpu"
HERE = "scripts/gdnc_m0f3_line.py"
HOST = os.environ.get("GDNC_HOST") == "1"
FILES = ["tensor_cuda/tests/test_gdnc_m0_memory_stats.py", SLOT, "tensor_cuda/tests/test_gdnc_b1_refusals.py",
         "tensor_cuda/tests/test_gated_delta_step.py", "tensor_cuda/tests/test_dnpf1_prefill.py"]
POOL = SLOT + "::test_pool_counters_follow_an_allocation"
ROW = dict(shape=[1, 16, 16, 128, 128], L=386, seed=0)
LEAVES = ("out", "dq", "dk", "dv", "da", "db")


def require(value, label):
    if not value:
        raise ValueError(label)


def absent():
    return os.environ.get("CUDA_VISIBLE_DEVICES") == "99" and not list(Path("/dev").glob("nvidia*"))


def definition():
    proof = ART / "HOST_PROOF.json"
    if proof.exists():
        row = read(proof)
        require(row["verdict"] == "PASS", "host proof")
        minimum = row["minimum"]
    else:
        require(HOST, "host proof missing")
        minimum = 120
    argv = ["forge-gpu-run", "--min", str(minimum), "--max", "600", "--margin", "120", "--label", "gdnc_m0f3-G", "--",
            "timeout", f"{minimum - 10}s", "nice", "-n", "19", "python3", "-B", "-P", HERE, "step", str(GPU / "G")]
    prefix = f"TMPDIR={TMP} timeout {{}}s nice -n 19 python3 -B -P {HERE} "
    return dict(line="G", min=minimum, max=600, margin=120, timeout=minimum - 10, argv=argv, command=shlex.join(argv),
                module_sha256={a: check(a)["module_sha256"] for a in ("E3", "E4")}, files=FILES, row=ROW,
                lead=prefix.format(1300) + "run", verdict=prefix.format(90) + "verdict",
                sources={p: sha(ROOT / p) for p in ("scripts/gdnc_m0f3_line.py", "scripts/gdnc_m0f3_suite.py",
                                                    "scripts/gdnc_m0f3_build.py", "tensor_cuda/src/kernels.cu", *FILES)})


def preflight():
    spec = definition()
    if LINE.exists():
        require({k: v for k, v in read(LINE).items() if k in spec} == spec, "changed line, module or source")
    else:
        require(HOST, "line not sealed")
    root = checked_tree("E4g")
    require(all(sha(root / p) == spec["sources"][p] for p in FILES), "test tree")
    require(spec["min"] >= 120 and spec["timeout"] < spec["min"] <= spec["max"] - spec["margin"], "budget")
    return spec


def stage():
    spec = definition()
    save(LINE, dict(spec, cwd=str(ROOT), TMPDIR=str(TMP), created=now(),
         run="From the worktree root: the lead command, then the verdict command.",
         retry="Only exit 75 without RESULT.json: the lead command repeats the same argv once with the output path suffixed _r2.",
         evidence="Staged only. No GPU measurements."))


def dry():
    spec = preflight()
    log = TMP / "forge_dry_G.log"
    p = subprocess.run(spec["argv"], cwd=ROOT, env=dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log)),
                       capture_output=True, text=True, timeout=60)
    text = (p.stdout + p.stderr).replace(os.path.expanduser("~"), "$HOME")
    data = next((json.loads(s.split("DRY RUN", 1)[1]) for s in text.splitlines() if "DRY RUN" in s), {})
    ok = (p.returncode == 78 and data.get("argv") == spec["argv"][spec["argv"].index("--") + 1:]
          and data.get("budget", 0) >= spec["min"] == data.get("min") and data.get("max") == 600 and not log.exists())
    save(ART / "DRY_RUN.json", dict(verdict="PASS" if ok else "RED", time=now(), argv=spec["argv"], exit=p.returncode,
                                    FORGE_GPU_DRY_RUN="1", report=data, output=text))
    print("dry", p.returncode, ok)
    return not ok


def lead():
    spec = preflight()
    require(not HOST and os.environ.get("CUDA_VISIBLE_DEVICES") != "99", "lead only")
    GPU.mkdir(exist_ok=True)
    for suffix in ("", "_r2"):
        out = GPU / ("G" + suffix)
        argv = [*spec["argv"][:-1], str(out)]
        p = subprocess.run(argv, cwd=ROOT, env=dict(os.environ, FORGE_GPU_RUN_LOG=str(GPU / (out.name + ".forge.log"))))
        save(GPU / (out.name + ".json"), dict(argv=argv, forge_exit=p.returncode, end=now()))
        if p.returncode != 75 or out.exists():
            return p.returncode
    return 75


def op(arm, folder):
    require(absent() if HOST else os.environ.get("CUDA_VISIBLE_DEVICES") != "99", "visibility")
    build = check(arm)
    sys.path[:0] = [str(Path(build["source"]) / "tensor_cuda"), str(checked_tree("E4g") / "tensor_cuda/tests")]
    import numpy as np
    import tensor_cuda as tc
    from test_gdnc_reference import draw
    module = Path(tc._C.__file__).resolve()
    require(module == (Path(build["source"]) / build["module_rel"]).resolve() and sha(module) == build["module_sha256"], "module")
    xs, (w, _), _ = draw(ROW["seed"], ROW["shape"], ROW["L"], False)
    ts = [tc.tensor(x.astype("f"), device="cpu" if HOST else "cuda", requires_grad=i < 5) for i, x in enumerate((*xs[:7], w))]
    row = dict(arm=arm, host=HOST, module_sha256=sha(module), shapes=[list(t.shape) for t in ts])
    if not HOST:
        y = tc.gated_delta_chunked(*ts[:7])
        (y * ts[7]).sum().backward()
        arrays = [t.numpy() for t in (y, *(t.grad for t in ts[:5]))]
        row["leaves"] = {k: dict(shape=list(a.shape), dtype=str(a.dtype), finite=bool(np.isfinite(a).all()),
                                 nonzero=bool(a.any())) for k, a in zip(LEAVES, arrays, strict=True)}
        with open(Path(folder) / (arm + ".npz"), "xb") as f:
            np.savez(f, **dict(zip(LEAVES, arrays)))
    save(Path(folder) / (arm + ".json"), row)


def step(directory):
    if HOST:
        require(absent(), "device nodes present")
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") != "99"
                and subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode == 0, "held lease required")
    spec = preflight()
    require(Path(directory) in (GPU / "G", GPU / "G_r2"), "output path")
    folder = Path(os.environ["GDNC_PROOF"]) if HOST else Path(directory)
    require(folder.resolve().is_relative_to(TMP), "output outside scratch")
    folder.mkdir(parents=True)
    start = time.monotonic()
    result = dict(line="G", host=HOST, start=now(), modules=spec["module_sha256"], status="RED")
    try:
        result["suite"] = pytest_run("E4g", folder / "pytest", FILES, spec["timeout"] - 30)
        if HOST:
            result["collected"] = read(folder / "pytest/collection.json")
        for arm in ("E3", "E4"):
            p = subprocess.run(["timeout", "60s", "nice", "-n", "0", "python3", "-B", "-P", str(ROOT / HERE), "op", arm, str(folder)],
                               cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                               capture_output=True, text=True)
            (folder / (arm + ".log")).write_text(p.stdout + p.stderr)
            require(p.returncode == 0, f"op {arm} exit {p.returncode} {p.stderr[-800:]}")
            result[arm] = read(folder / (arm + ".json"))
        if not HOST:
            import numpy as np
            with np.load(folder / "E3.npz") as a, np.load(folder / "E4.npz") as b:
                result["bitwise"] = {k: a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes()
                                     for k in LEAVES}
        result["status"] = "PREPARED" if HOST else "COMPLETE"
    except Exception:
        result["error"] = traceback.format_exc().replace(os.path.expanduser("~"), "$HOME")
        print(result["error"], file=sys.stderr)
    result.update(end=now(), seconds=time.monotonic() - start)
    save(folder / "RESULT.json", result)
    return int(result["status"] == "RED")


def verify(spec, result):
    require(result["line"] == "G" and result["status"] == "COMPLETE" and result["host"] is False, "incomplete")
    require(result["modules"] == spec["module_sha256"], "modules")
    suite = result["suite"]
    require(suite["complete"] and suite["pytest_exit"] == 0 and suite["arm"] == "E4g", "suite")
    wanted = set(read(ART / "HOST_PROOF.json")["collected"])
    require(set(suite["outcomes"]) == wanted, "test IDs")
    for key, state in suite["outcomes"].items():
        rows = key.startswith(SLOT) and key != POOL
        require(state == ("skipped" if rows else "passed"), f"{key} {state}")
    for arm in ("E3", "E4"):
        row = result[arm]
        require(row["module_sha256"] == spec["module_sha256"][arm] and not row["host"], "op module")
        require(set(row["leaves"]) == set(LEAVES) and all(v["finite"] and v["nonzero"] and v["dtype"] == "float32"
                for v in row["leaves"].values()), "leaves")
    require(result["bitwise"] == dict.fromkeys(LEAVES, True), "bitwise")


def verdict():
    spec = preflight()
    row = dict(line="G", time=now())
    out = GPU / "G"
    try:
        report = read(GPU / "G.json")
        if report["forge_exit"] == 75:
            out, report = GPU / "G_r2", read(GPU / "G_r2.json")
        require(report["forge_exit"] == 0 and report["argv"] == [*spec["argv"][:-1], str(out)], "forge exit or argv")
        result = read(out / "RESULT.json")
        verify(spec, result)
        row.update(verdict="PASS", counts=result["suite"]["counts"], bitwise=result["bitwise"], receipt=str(out / "RESULT.json"))
    except Exception as exc:
        row.update(verdict="RED", error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(row))
    save((out if out.exists() else GPU) / "VERDICT.json", row)
    return int(row["verdict"] != "PASS")


def fixture():
    spec = preflight()
    ids = read(ART / "HOST_PROOF.json")["collected"]
    states = {k: "skipped" if k.startswith(SLOT) and k != POOL else "passed" for k in ids}
    leaf = dict(shape=[1], dtype="float32", finite=True, nonzero=True)
    good = dict(line="G", host=False, status="COMPLETE", modules=dict(spec["module_sha256"]),
                suite=dict(complete=True, pytest_exit=0, arm="E4g", outcomes=states), bitwise=dict.fromkeys(LEAVES, True),
                **{a: dict(host=False, module_sha256=h, leaves={k: dict(leaf) for k in LEAVES}) for a, h in spec["module_sha256"].items()})
    verify(spec, good)

    def edit(path, value):
        bad = copy.deepcopy(good)
        node = bad
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        return bad
    cases = dict(pool_test_skipped=edit(("suite", "outcomes", POOL), "skipped"),
                 test_failed=edit(("suite", "outcomes", next(k for k, v in states.items() if v == "passed")), "failed"),
                 test_missing=edit(("suite", "outcomes"), dict(list(states.items())[1:])),
                 suite_incomplete=edit(("suite", "complete"), False), wrong_module=edit(("E3", "module_sha256"), "0"),
                 one_leaf_differs=edit(("bitwise", "da"), False), zero_gradient=edit(("E4", "leaves", "dq", "nonzero"), False))
    rows = {}
    for name, bad in cases.items():
        try:
            verify(spec, bad)
            rows[name] = None
        except ValueError as exc:
            rows[name] = str(exc)
    ok = all(rows.values())
    save(ART / "VERDICT_FIXTURE.json", dict(verdict="PASS" if ok else "RED", constructed_return="accepted", rejected=rows,
                                            scope="Constructed returns only, no device execution."))
    print("fixture", ok, len(rows))
    return not ok


def proof(target):
    require(HOST and absent(), "CPU only, device nodes absent")
    spec = preflight()
    inner = spec["argv"][spec["argv"].index("--") + 1:]
    folder = TMP / ("proof_" + target)
    start = time.monotonic()
    p = subprocess.run(inner, cwd=ROOT, env=dict(os.environ, GDNC_PROOF=str(folder)), capture_output=True, text=True)
    seconds = time.monotonic() - start
    result = read(folder / "RESULT.json") if (folder / "RESULT.json").exists() else {}
    minimum = max(120, 30 * math.ceil(3 * seconds / 30))
    ok = (p.returncode == 0 and result.get("status") == "PREPARED" and result["suite"]["pytest_exit"] == 0
          and all(any(k.startswith(f + "::") for k in result["collected"]) for f in FILES)
          and all(result[a]["shapes"][0] == [1, 386, 16, 128] for a in ("E3", "E4")) and minimum <= 480)
    save(ART / (target + ".json"), dict(verdict="PASS" if ok else "RED", time=now(), inner_argv=inner, exit=p.returncode,
         device_nodes=[], CUDA_VISIBLE_DEVICES="99", seconds=seconds, triple=3 * seconds, minimum=minimum, status=result.get("status"),
         collected=result.get("collected"), op={a: result.get(a) for a in ("E3", "E4")}, sealed=LINE.exists(),
         stderr=p.stderr[-1500:].replace(os.path.expanduser("~"), "$HOME")))
    print(target, p.returncode, round(seconds, 2), minimum, ok)
    return not ok


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    raise SystemExit(int(dict(stage=stage, dry=dry, run=lead, op=op, step=step, verdict=verdict, fixture=fixture,
                              proof=proof)[action](*args) or 0))
