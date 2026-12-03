"""Execute one leased line and retain its comparison and source provenance."""
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eng7_a04 as a04
import eng7_a02 as a02
import eng7_lines as reg


def lease():
    subprocess.run(["forge-gpu-lease-check", "--require-held"], check=True)


def setup(arm, key):
    import numpy as np
    rec = reg.check(arm)
    tree = Path(rec["export"])
    os.chdir(tree)
    w = reg.load("eng7_bound_witness", tree / "scripts/px1_witness.py")
    w.np = np
    os.environ.update(TC_ATTN_QTILE="0", TC_APA_SELECTIVE_PATH="0",
                      TC_APAMQ_DF_V2="0", TC_APAMQ_DF_V3="0", TC_APAMQ_DF_V4="0")
    w.tc = w.engine()
    w.memcpy = ctypes.CDLL("libcudart.so.12").cudaMemcpy
    w.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    w.memcpy.restype = ctypes.c_int
    return w


def finite_fixture(w, route, dtype, n, sign):
    np = w.np
    rng = np.random.default_rng(81031)
    if sign:
        dim = 96 if route == "bk4" else 64
        q = w.tensor(np.zeros((1, 2, n, dim), np.float32), dtype)
        v = np.zeros((1, 2, n, dim), np.float32)
        v[:, :, 0] = -0.
        v[:, :, 1:] = -1.
        v = w.tensor(v, dtype)
        if route == "bk4":
            result = w.tc._C.apa_selective_fwd_train_variant(q, q, q, v, 1., 1., True, "h")[0]
        else:
            from tensor_cuda import functional
            result = functional.scaled_dot_product_attention(q, q, v, is_causal=True)
        return {"out": w.output(result)}
    if route.startswith("legacy"):
        shape = (1, 2, n, n)
        bulk, rank = [w.tensor(rng.uniform(-4, 4, shape).astype(np.float32), dtype) for _ in range(2)]
        v = w.tensor(rng.standard_normal((1, 2, n, 64), dtype=np.float32), dtype)
        if route == "legacy-sink":
            sink = w.tensor(np.array([0., 1.], np.float32), dtype)
            weights = w.tc.apa_blend_softmax_sink(bulk, rank, sink, 1., Lq=0)
        else:
            weights = w.tc.apa_blend_softmax(bulk, rank, 1., Lq=0)
        return {"weights": w.raw(weights), "out": w.output(w.tc.matmul(weights, v))}
    if route == "encoder-causal":
        np.random.seed(81031)
        model = w.tc.nn.TransformerEncoderLayer(64, 2, 128)
        model.eval()
        x = w.tensor(rng.standard_normal((1, n, 64), dtype=np.float32), dtype)
        return {"out": w.raw(model(x, is_causal=False))}
    return w.workload(route, dtype, n, n // 2)(n, False)


def sample(arm, key, kind, dest):
    w = setup(arm, key)
    route, dtype = w.reg.LINES[key]
    dest.mkdir(parents=True, exist_ok=False)
    with w.tc.no_grad():
        if kind == "scan":
            data = a02.timing(w, arm, dtype)
        elif kind == "cost":
            base = 1015 if route in ("sdpa", "causal-softmax") else 515 if route == "gemm-dense" else 63
            run = w.workload(route, dtype, base, min(31, base - 2))
            run(base, False)
            samples = []
            for _ in range(3):
                start = time.perf_counter_ns()
                run(base, False)
                samples.append(time.perf_counter_ns() - start)
            data = dict(ns=samples, base=base, metric="paired workload wall time including uploads and output copy")
        else:
            arrays = {}
            counters = {}
            for n in ((2,) if kind == "sign" else (523, 531) if route == "gemm-dense" else (37, 74)):
                if route == "gemm":
                    w.tc.apa_gemm_selective_stats(True)
                for op, words in finite_fixture(w, route, dtype, n, kind == "sign").items():
                    file = w.save(dest, str(n), {op: words})[op]
                    arrays[file.name] = reg.sha(file)
                if route == "gemm":
                    stats = list(w.tc.apa_gemm_selective_stats(True))
                    counters[n] = stats
                    if not (0 < stats[0] < stats[1] and stats[2:] == [0, 0]):
                        raise ValueError(f"below-cap operand failed census: {stats}")
            data = dict(arrays=arrays, sb2_counters=counters)
    (dest / "sample.json").write_text(json.dumps(data, indent=2) + "\n")


def pair(desc, folder):
    import numpy as np
    kind, key = desc["kind"], desc["operand"]
    arms = ("B", "P", "P", "B") if kind in ("cost", "scan") else ("B", "P")
    records = []
    for i, arm in enumerate(arms):
        dest = folder / f"{i}_{arm}"
        subprocess.run([sys.executable, "-B", "-P", __file__, "sample", arm, key, kind, str(dest)], check=True)
        records.append(json.loads((dest / "sample.json").read_text()))
    if kind == "scan":
        return a02.timing_report(records)
    if kind == "cost":
        b = statistics.median(records[0]["ns"] + records[3]["ns"])
        p = statistics.median(records[1]["ns"] + records[2]["ns"])
        return dict(verdict="MEASURE", records=records, B_median_ns=b, P_median_ns=p, change_percent=100*(p/b-1))
    if not records[0]["arrays"] or records[0]["arrays"].keys() != records[1]["arrays"].keys():
        raise ValueError("different or empty operand sets")
    details = {}
    valid = True
    route = key.rsplit("_", 1)[0]
    allow_sign = route in ("bk4", "gemm", "gemm-dense")
    for name in records[0]["arrays"]:
        a, b = [np.load(folder / label / name, allow_pickle=False) for label in ("0_B", "1_P")]
        if a.shape != b.shape or a.dtype != b.dtype or not a.size:
            raise ValueError("shape/word mismatch")
        signbit = (np.iinfo(a.dtype).max + 1) // 2
        zero = (a & (signbit - 1) == 0) & (b & (signbit - 1) == 0)
        diff = a != b
        zero_signs = int(np.count_nonzero(diff & zero))
        other = int(np.count_nonzero(diff & ~zero))
        valid &= not other and (allow_sign or not zero_signs)
        entry = dict(words=a.size, changed=int(diff.sum()), zero_signs=zero_signs, other=other)
        if zero_signs:
            np.save(folder / (name + ".zero_sign_indices.npy"), np.flatnonzero(diff & zero), allow_pickle=False)
        if kind == "sign":
            entry.update(row0_words_B=np.unique(a[0]).tolist(), row0_words_P=np.unique(b[0]).tolist())
            valid &= bool(zero[0].all())
        details[name] = entry
    return dict(verdict=("PASS" if valid else "FAIL"), comparisons=details, records=records)


def suite(arm):
    # pytest (2004), ENG6 (2026) chunked per-ID suite. The lease holds through all subprocesses.
    scratch = reg.TMP / "r3/harness"
    suite_path = scratch / "eng7_gpu_suite.py"
    info = scratch / f"BUILD_{arm}.json"
    run_dir = reg.TMP / "r3" / f"G4_device_{arm}"
    home = Path.home()
    local = home / ".local"
    args = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev",
            "--tmpfs", "/mnt", "--tmpfs", "/tmp", "--bind", str(reg.TMP), str(reg.TMP),
            "--tmpfs", "/home"]
    for path in (local / "lib/python3.12/site-packages", local / "bin"):
        args += ["--ro-bind", str(path), str(path)]
    args += ["--chdir", reg.receipt(arm)["export"], "--", sys.executable, "-B", "-P",
             str(suite_path), str(info), str(run_dir), "G4", "--gpu"]
    rc = subprocess.run(args).returncode
    if rc:
        return rc
    current = json.loads((run_dir / "progress.json").read_text())
    dest = reg.DEVICE / arm / "G4.json"
    dest.write_text(json.dumps(current, indent=2) + "\n")
    if arm == "P":
        base = json.loads((reg.DEVICE / "B/G4.json").read_text())
        delta = {i: [base["ids"].get(i), current["ids"].get(i)] for i in base["ids"].keys() | current["ids"]
                 if base["ids"].get(i) != current["ids"].get(i)}
        same = set(base["collection_errors"]) == set(current["collection_errors"])
        (reg.DEVICE / "G4_compare.json").write_text(json.dumps(dict(delta=delta, collection_same=same), indent=2))
        return int(bool(delta) or not same)
    return 0


def execute(line):
    desc = reg.lines()[line]
    arm, key, kind = desc["arms"][0], desc["operand"], desc["kind"]
    builds = {a: reg.check(a) for a in desc["arms"]}
    if kind == "suite":
        return suite(arm)
    folder = reg.DEVICE / "lines" / line
    folder.mkdir(parents=True, exist_ok=False)
    if kind == "visibility":
        w = setup(arm, key)
        with w.tc.no_grad():
            report = a02.visibility(w, w.reg.LINES[key][1], folder)
        valid = report["verdict"] == "PASS"
    elif kind in ("g2", "sign", "cost", "scan"):
        report = pair(desc, folder)
        valid = report["verdict"] in ("PASS", "MEASURE")
    else:
        tree = Path(builds[arm]["export"])
        os.chdir(tree)
        raw_exit = None
        device = reg.DEVICE / arm / "gpu"
        if kind == "gw":
            w = reg.load("eng7_bound_witness", tree / "scripts/px1_witness.py")
            sys.argv = [str(tree / "scripts/px1_witness.py"), key]
            raw_exit = w.main()
            target = device / key
            obs = json.loads((target / "result.json").read_text())
        else:
            target = device / (("mixed-" if kind == "mixed" else "") + key)
            w = setup(arm, key)
            obs = a04.execute(w, arm, key, kind == "mixed", target)
        expected = desc["expected"]
        if expected == "MEASURE_BASELINE":
            valid = obs["verdict"] in ("BLOCKER", "NO_CONTENT_DIFFERENCE")
        elif expected == "MATCH_BASELINE_LEAK":
            baseline = json.loads((reg.DEVICE / "B/gpu" / ("mixed-" + key) / "result.json").read_text())
            valid = obs["verdict"] == baseline["verdict"] and obs["verdict"] in ("BLOCKER", "NO_CONTENT_DIFFERENCE")
        else:
            valid = obs["verdict"] == expected
        report = dict(verdict=obs["verdict"], expected=expected, raw_exit=raw_exit, result=str(target / "result.json"))
    report.update(line=line, accepted=bool(valid), builds=builds)
    (folder / "receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(line, report["verdict"], "accepted", bool(valid))
    return int(not valid)


if __name__ == "__main__":
    lease()
    if sys.argv[1] == "sample":
        sample(*sys.argv[2:5], Path(sys.argv[5]))
    else:
        sys.exit(execute(sys.argv[1]))
