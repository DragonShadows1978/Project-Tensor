"""H1 operand preparation and isolated library/lease resolution."""
from collections import Counter
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from a4 import ART, ROOT, SCRATCH, DEVICE, STEP, SUITE, a3, check, destination, dependencies, dispatch, dump, lines
from a4 import pins, px1, reg, run_env, suite_argv, witness_pins
from eng7_host_a3 import mixed_in_cpu_process, mixed_operands
from paired import below_cap
import witnesses as w


def ensure_cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("FORGE_GPU_LEASE"):
        raise ValueError("H1 requires hidden CUDA devices and no held lease")


def ref_data(lib):
    rows = {}
    for d, q, k in w.fixed_pairs():
        f = w.reference(lib, q, k, d)
        fp64 = w.exact64(q, k)
        lane_order = np.arange(d).reshape(-1, 32)
        lane_order[:, :16] = lane_order[:, :16][:, ::-1].copy()
        order = lane_order.ravel()
        reversed_q = np.ascontiguousarray(q[:, order])
        reversed_k = np.ascontiguousarray(k[:, order])
        reverse = w.reference(lib, reversed_q, reversed_k, d)
        counts = {n: w.word_diff(w.reference(lib, q[:n], k[:n], d), f[:n]) for n in w.COUNTS}
        fq, fk = (np.roll(obj, -w.SHIFT, axis=0) for obj in (q, k))
        rotation = np.roll(w.reference(lib, fq, fk, d), w.SHIFT)
        mutant = w.word_diff(f, reverse)
        rotated = w.word_diff(f, rotation)
        ok = bool(q.shape == k.shape == (w.N, d) and q.dtype == k.dtype == np.uint16
                  and np.isfinite(f).all() and not any(counts.values()) and not rotated and mutant > 0)
        rows[str(d)] = dict(d=d, pairs=w.N, q_sha256=w.digest(q), k_sha256=w.digest(k),
                            reference_sha256=w.digest(f), fp64_sha256=w.digest(fp64),
                            host_vs_fp64=w.errors(f, fp64), by_count=counts, rotation_diff=rotated,
                            odd_slot_permutation_diff=mutant, numpy=np.__version__, pass_=ok)
    return rows


def ref_only(out):
    ensure_cpu()
    compiler = str(a3.executable("g++"))
    tmp = Path(tempfile.mkdtemp(prefix="A4-W2-host-", dir=reg.TMP))
    src = ART / "refine_host.cpp"
    lib = tmp / "host.so"
    cmd = [compiler, "-O3", "-std=c++20", "-shared", "-fPIC", "-ffp-contract=off", "-fno-fast-math",
           str(src), "-o", str(lib)]
    subprocess.run(cmd, check=True)
    results = ref_data(C.CDLL(str(lib)))
    ok = all(row["pass_"] for row in results.values())
    dump(Path(out), dict(seed=w.SEED, scale=w.SCALE, host_source_sha256=reg.sha(src), command=cmd,
                         per_D=results, verdict="PASS" if ok else "FAIL"))
    print("W2 host reference", "PASS" if ok else "FAIL")
    return int(not ok)


def engine_operand(d):
    q, k, v, counts, target, cases, info = w.engine_fixture(d)
    observed = {}
    mask = np.tril(np.broadcast_to(k[0, 0, :, 0] != 0, (2, w.L, w.L))).copy()
    mask[:, 0, 0] = True
    base = w.pair_case(mask, target, info)
    assert np.array_equal(mask.sum(-1), np.tile(counts, (2, 1)))
    for label, loc in cases.items():
        changed_mask = mask.copy()
        changed_mask[loc] = False
        changed_mask[(*loc, 0)] = True
        modified = w.alter(q, loc)
        row = w.pair_case(changed_mask, target, info)
        row["changed_q_sha256"] = w.digest(modified)
        row["target_pair_set_unchanged"] = bool(np.array_equal(changed_mask[1, target], mask[1, target]))
        row["changed_query_rows"] = np.argwhere((q != modified).any(-1)).tolist()
        observed[label] = row
    ok = (base["old_launches"] == [0, 1] and observed["straddle"]["old_launches"] == [0]
          and observed["later_same_head"]["total_selected"] != base["total_selected"]
          and observed["other_head"]["first_slot"] != base["first_slot"]
          and all(row["target_pair_set_unchanged"] and row["changed_query_rows"] == [[0, *cases[label]]]
                  for label, row in observed.items()))
    return dict(d=d, q_shape=list(q.shape), k_shape=list(k.shape), v_shape=list(v.shape), target=[1, target],
                q_sha256=w.digest(q), k_sha256=w.digest(k), v_sha256=w.digest(v), geometry=info,
                base=base, cases=observed, pass_=ok)


def suite_probe(argv, tools):
    idx = argv.index("--")
    prefix, launch = argv[:idx + 1], argv[idx + 1:]
    # The A3 CPU entry prepares the real suite and calls the checker in its namespace.
    script = ROOT / "scripts/eng7_host_a3.py"
    prefix = prefix[:-1] + ["--ro-bind", str(script), str(script), "--"]
    cmd = prefix + launch[:3] + [str(script), *launch[3:]]
    env = dict(run_env(tools), PATH="/usr/bin:/bin")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return json.loads(result.stdout) if result.returncode == 0 else [
        dict(site="a4.suite_argv", pass_=False, exit=result.returncode, error=result.stderr.strip())]


def no_device_import(action, tools):
    cmd = [tools["bwrap"], "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev", "--",
           tools["python"], "-B", "-P", str(ROOT / STEP), "host", "imports", action]
    p = subprocess.run(cmd, env=run_env(tools), capture_output=True, text=True)
    return (json.loads(p.stdout) if p.returncode == 0 else
            dict(pass_=False, exit=p.returncode, error=p.stderr.strip()))


def imports(action):
    if Path("/dev/nvidiactl").exists() or Path("/dev/dri").exists():
        raise ValueError("device nodes must be absent")
    if action == "engine":
        bound = px1("P")
        from inspect import signature
        result = dict(module=str(bound.tc._C.__file__),
                      attention=str(signature(bound.tc.apa_gemm_selective_attention)),
                      debug=str(signature(bound.tc.apa_gemm_selective_debug)), pass_=True)
    else:
        probe = SCRATCH / f"refine_probe_{action}.so"
        lib = w.extension(probe)
        mapped = Path("/proc/self/maps").read_text()
        tools = pins()
        result = dict(module=str(probe), exported_abi=lib.eng7_refine_abi(),
                      dependencies={name: tools[name] in mapped for name in ("cudart", "cublas")})
        result["pass_"] = result["exported_abi"] == 1 and all(result["dependencies"].values())
    print(json.dumps(result))
    return 0


def main(action=None, arg=None):
    ensure_cpu()
    if action == "reference":
        return ref_only(arg)
    if action == "imports":
        return imports(arg)
    if action is not None:
        raise ValueError(action)
    tools = pins()
    rows = []

    def add(line, site, info):
        rows.append(dict(line=line, entry=site, **info))

    declared = lines()
    prior = {row["line"]: row for row in a3.read(ART.parent / "GPU_LINES.json")["lines"]}
    host = C.CDLL(str(SCRATCH / "refine_host.so"))
    reference = ref_data(host)
    for line, desc in declared.items():
        arm, kind = desc["arms"][0], desc["kind"]
        build = check(arm)
        add(line, "a4.check", dict(module=build["module"], sources=len(build["sources"]), pass_=True))
        for key, path in dependencies(desc).items():
            if key in declared:
                ok = destination(key, declared[key]) == path
                state = "produced by A4" if not path.is_file() else "present"
            else:
                result = a3.prerequisite(key, path)
                ok = key in prior and result["verdict"] in ("BLOCKER", "NO_CONTENT_DIFFERENCE")
                state = "accepted A3 prerequisite"
            add(line, "a4.dependencies", dict(producer=key, path=str(path), state=state, pass_=ok))
        cmd = dispatch(line, tools)
        args = [cmd[pos] for pos in (0, 1, 9, 11, 14)]
        add(line, "a4.dispatch", dict(executables=args, pass_=all(os.access(p, os.X_OK) for p in args)))
        if kind == "mixed":
            reg.DEVICE = DEVICE
            prepared, route, dtype, out = mixed_in_cpu_process(a3, arm, desc["operand"], build)
            operands = mixed_operands(prepared, route, dtype, a3.mixed_cases(), a3.a04)
            add(line, "eng7_host_a3.mixed_operands", dict(operands, pass_=len(operands["prepared"]) == 7))
        elif kind == "suite":
            out, argv = suite_argv(arm, "G4", True, tools)
            # The CPU probe binds a private device namespace while preserving all GPU argument paths.
            argv[argv.index("--dev-bind"):argv.index("--dev-bind") + 3] = ["--dev", "/dev"]
            for info in suite_probe(argv, tools):
                add(line, "eng7_host_a3.suite_probe", info)
        elif kind == "w1_engine":
            add(line, "a4.px1", no_device_import("engine", tools))
            for d in w.DIMS:
                add(line, "witnesses.engine_fixture", engine_operand(d))
        elif kind in ("w1_kernel", "w2", "w3"):
            witness_pins(kind, arm)
            add(line, "witnesses.extension", no_device_import(arm, tools))
            for info in reference.values():
                add(line, "witnesses.fixed_pairs / reference", info)
    check_lease = subprocess.run([tools["python"], tools["forge-gpu-lease-check"], "--require-held"],
                                 env=dict(run_env(tools), PATH="/usr/bin:/bin"), capture_output=True, text=True)
    add("all", "a4.lease", dict(exit=check_lease.returncode, stderr=check_lease.stderr.strip(),
        pass_=check_lease.returncode == 3 and "FORGE_GPU_LEASE is not set" in check_lease.stderr))
    base = np.array([[[0x3f80, 0x0000]]], np.uint16)
    yes = np.array([[True]])
    no = ~yes
    one_ulp = np.array([[[0x3f81, 0x0000]]], np.uint16)
    two_ulp = np.array([[[0x3f82, 0x0000]]], np.uint16)
    signed_zero = np.array([[[0x3f80, 0x8000]]], np.uint16)
    for name, result, wanted in (
        ("selected, one ULP", below_cap(base, one_ulp, yes, yes), True),
        ("selected, two ULP", below_cap(base, two_ulp, yes, yes), False),
        ("unselected, sign-bit difference", below_cap(base, signed_zero, no, no), False),
    ):
        add("eng7-a4-G2-gemm_bfloat16", "paired.below_cap", dict(result, case=name, pass_=result["passed"] == wanted))
    failures = [row for row in rows if not row["pass_"]]
    data = dict(gate="H1", verdict="PASS" if not failures else "FAIL", counts=Counter(row["line"] for row in rows),
                checked=len(rows), failures=len(failures), rows=rows)
    dest = ART / "HARNESS_HOST_CHECK_A4.json"
    with dest.open("x") as f:
        f.write(a3.display(json.dumps(data, indent=2)) + "\n")
    for row in failures:
        print(row)
    print("H1", data["verdict"], len(rows), "checks")
    return int(bool(failures))
