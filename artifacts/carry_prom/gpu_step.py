if __import__("subprocess").run(["forge-gpu-lease-check", "--require-held"]).returncode:
    raise SystemExit("held forge-gpu-run lease required")

# Project-Tensor (2026) CARRY-I1 K45 slices, ENG10 pytest parity and peak accounting.
# CARRY-PROM compares unset and C, retaining the split PX1 counterexample.
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_line import PLAN, ROOT, check, require, sha


def identity(tc, root, name, spec):
    import numpy as np
    import carry_i1_gpu_rows as rows
    cases = rows.batches()[name]
    require([c["id"] for c in cases] == spec["ids"], "K45 batch drift")
    os.environ["TC_APA_SP"] = "1"
    margins = tc.PackedRegisteredMargins.load(root / "artifacts/apa_p1d/packed_e_q_table.json")
    records = []
    with tc.no_grad():
        for c in cases:
            n = c["n"]
            scale = float(np.float32(1 / math.sqrt(c["D"])))
            delta = tc.apa_packed.derive_delta(c["epsilon"], rows.EQ[c["D"]])
            entry = dict(id=c["id"], routes={}, hashes={}, populations={})
            masks = {}
            for split, host in rows.slices(c, rows.operands(c)):
                q, k, v, sinks = rows.data_to_device(tc, host)
                keys = tc.quantize_sp2_keys(k, 4)
                require(tc.apa_packed.last_route("quantize") == dict(storage="packed", source="default",
                        backend=rows.BACKEND, bulk_bits=4, fallback_reason=None), "quantize route")
                prefix = tuple(x.numpy() for x in keys._packed_tuple())
                prefix = (prefix[0][:, :, :n], prefix[1][:, :, :n], *prefix[2:])
                hashes = [rows.digest(x) for x in prefix]
                require(entry.setdefault("prefix", hashes) == hashes, "packed prefix mismatch")
                kwargs = dict(bulk_bits=4, margins=margins, is_causal=True, sinks=sinks)
                modes = [None, "partition"] + (["split"] if c["kind"] == "px1" else [])
                for mode in modes:
                    key = str(mode) + "_" + split
                    if mode is not None:
                        os.environ[rows.SELECTOR] = mode
                    try:
                        args = q, k, keys, v, scale, c["epsilon"]
                        out, mask = rows.outputs(tc.apa_selective_attention_sp(*args, diagnostics=True, **kwargs))
                        route = tc.apa_packed.last_route()
                        require(route == rows.route(c, split, mode or "partition", delta), key + " route")
                        plain = tc.apa_selective_attention_sp(*args, **kwargs).numpy()
                        require(route == tc.apa_packed.last_route(), key + " plain route")
                    finally:
                        os.environ.pop(rows.SELECTOR, None)
                    entry["populations"][key] = rows.informative(c, split, out, mask, key)
                    rows.equal(out, plain, key + " diagnostics")
                    entry["routes"][key] = route
                    entry["hashes"][key] = [rows.digest(out), rows.digest(mask)]
                    masks[key] = rows.target(mask, split, n)
                    if mode is None:
                        default = out, mask
                        if c["kind"] == "mass" and split == "first":
                            require(float(out[0, 0, 0].min()) >= .5, "mass")
                    elif mode == "partition":
                        rows.equal(default[0], out, key + " output")
                        rows.equal(default[1], mask, key + " mask")
            for split in ("first", "last"):
                rows.equal(masks["None_decode"], masks["None_" + split], c["id"] + " " + split)
                if c["kind"] == "px1":
                    require(rows.first_diff(masks["split_decode"], masks["split_" + split]) ==
                            dict(row=0, key=2048, left=1, right=0), "PX1 split")
            records.append(entry)
    return records


def suite(root, name, spec, home, plan, report):
    if name.startswith("signal"):
        import tc_signal
        require(Path(tc_signal._C.__file__).resolve() == (root / plan["signal"]).resolve(), "signal import")
    from carry_i1_suite import run_pytest
    result = run_pytest(root, home / "pytest", spec["targets"], ["tensor_cuda/tests/test_terrain_render.py"], True)
    report["suite"] = result
    require(result["complete"] and result["pytest_exit"] == 0, "pytest result " + str(result["counts"]))
    ids = result["outcomes"]
    if "parity" in spec:
        require(hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest() == spec["parity"],
                "ENG10 per-ID mismatch")
    for file in spec.get("required", []):
        checks = [v for key, v in ids.items() if key.startswith(file + "::")]
        require(checks and set(checks) == {"passed"}, "required packed cases " + file)
    return result


def main(name):
    plan, spec, root, engine = check(name, False)
    require(sha(PLAN) == os.environ["CARRYPROM_PLAN_SHA256"], "plan changed")
    dest = Path(os.environ["CARRYPROM_RESULTS"]) / name
    dest.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix=name + "_", dir=os.environ["TMPDIR"]))
    os.environ.setdefault("TC_SIGNAL_PYBIND11_INCLUDE", "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src/include")
    paths = [str(root / p) for p in ("tensor_cuda", "tc_signal", "scripts", ".")]
    sys.path[:0] = paths
    os.environ.update(PYTHONPATH=os.pathsep.join(paths), TMPDIR=str(home))
    os.chdir(root)
    report = dict(name=name, plan=sha(PLAN), engine=sha(engine), complete=False)
    try:
        import tensor_cuda as tc
        require(Path(tc._C.__file__).resolve() == engine.resolve(), "wrong loaded engine")
        require(tc._spo2 is not None, "packed module required")
        if name.startswith("K45"):
            report["cases"] = identity(tc, root, name, spec)
        else:
            report["suite"] = suite(root, name, spec, home, plan, report)
        report["complete"] = True
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        report["peak_host_bytes"] = 1024 * sum(resource.getrusage(k).ru_maxrss for k in
                                               (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
        with (dest / "RESULT.json").open("x") as f:
            f.write(json.dumps(report, indent=1).replace(str(Path.home()), "$HOME") + "\n")


main(sys.argv[1])
