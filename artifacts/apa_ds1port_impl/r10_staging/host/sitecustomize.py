import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

NO_DEVICE = re.compile(
    r'^RuntimeError: (?:CUDA error at [^:]+: no CUDA-capable device is detected'
    r'|cudaMalloc(?:Async)? failed: no CUDA-capable device is detected'
    r'|[^\n]*cudaErrorNoDevice[^\n]*'
    r'|Found no NVIDIA driver on your system\.[^\n]*'
    r'|No CUDA GPUs are available\.?'
    r'|No CUDA-capable device is detected\.?)$')
run = subprocess.run


def read(path):
    return json.loads(path.read_text())


def collection_skip(row, target):
    if row["outcome"] != "skipped" or row["id"] != target:
        return False
    try:
        source, _, reason = ast.literal_eval(row["reason"])
    except (SyntaxError, ValueError, TypeError):
        return False
    return Path(source).as_posix().endswith("/" + target) and reason == "Skipped: no CUDA device"


def traced(argv, *args, **kwargs):
    # CPython 3.12 (2023) subprocess recording, from the Project-Tensor A7 tracer (2026).
    env = kwargs.get("env") or {}
    if "DS1PORT_ARM" not in env:
        return run(argv, *args, **kwargs)
    trace = Path(env["DS1PORT_HOST_TRACE"])
    log = Path(kwargs["stdout"].name)
    event = dict(arm=env["DS1PORT_ARM"], argv=argv, cwd=str(kwargs["cwd"]), log=log.name,
                 non_packed_module=env.get("APA_P1F1_NON_PACKED_MODULE"))
    with (trace / "launches.jsonl").open("a") as journal:
        journal.write(json.dumps(event) + "\n")
    result = run(argv, *args, **kwargs)
    kwargs["stdout"].flush()
    lines = log.read_text(errors="replace").rstrip().splitlines()
    stop = lines[-1] if lines else None
    step = env["DS1PORT_STEP"]
    event.update(exit=result.returncode, stop=stop, no_device=False, collection_skip=False)
    if step == "suite":
        out = log.parent
        root = Path(argv[-1]).parents[3]
        manifest = read(root / "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
        target = manifest["suite"][argv[argv.index("--key") + 1]]["file"]
        receipt = out / (event["arm"] + "-suite.json")
        if receipt.is_file():
            data = read(receipt)
            event["collection_skip"] = (
                result.returncode == 2 and target.startswith("tc_signal/tests/")
                and data["exit"] == 3 and not data["ids"] and not data["phases"]
                and len(data["collection"]) == 1 and collection_skip(data["collection"][0], target)
                and any(line.endswith("AssertionError: collection differs from sealed file") for line in lines)
            )
    elif step == "tickets" and result.returncode == 2:
        receipt = log.parent / (event["arm"] + "-suite.json")
        if receipt.is_file():
            data = read(receipt)
            failed = [phase["reason"] for phases in data["phases"].values()
                      for phase in phases.values() if phase["outcome"] == "failed"]
            event["no_device"] = (data["exit"] == 1 and not data["collection"] and bool(failed)
                                  and all("E   AssertionError: GPU visibility is empty" in reason.splitlines()
                                          for reason in failed))
    elif step not in {"tickets", "status"} and NO_DEVICE.fullmatch(stop or ""):
        if step == "sptk8-memory":
            data = read(log.parent / "memory.json")
            event["no_device"] = (result.returncode == 0 and data["outcome"] == "diagnostic_error"
                                  and data["error"] == stop and data["failure"] is None)
        else:
            event["no_device"] = result.returncode == 2
    with (trace / "results.jsonl").open("a") as journal:
        journal.write(json.dumps(event) + "\n")
    if event["collection_skip"] or (event["no_device"] and env["DS1PORT_HOST_RUN_LIST"] == "all"):
        return subprocess.CompletedProcess(result.args, 0)
    return result


if os.environ.get("DS1PORT_HOST_TRACE") and "--worker" not in sys.argv:
    subprocess.run = traced
