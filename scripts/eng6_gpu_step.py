import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")
"""ENG6 GPU step: the only script a staged ENG6 GPU line runs inside forge-gpu-run (line 2 is the held-lease check,
before any engine or CUDA import; every child it starts is this file and repeats the check first).

  python3 -B -P scripts/eng6_gpu_step.py <line>
  python3 -B -P scripts/eng6_gpu_step.py --child <kind> <package parent> <json args>   (its own children)

ENG6-F3 lines (artifacts/eng6/GPU_LINES_F3.json): g2h_<B|E> (as g2g) and g4h_<B|E>_NN (as g4g); E there means Build EF4.
ENG6-F2 lines (artifacts/eng6/GPU_LINES_F2.json): g2g_<B|E>, g3g_<B|E|m17> (the g3f rows with output decoys around the
gather's output, plus the Q6 record rows: refused then accepted, a second refusal naming its own position, two host
threads, and per-call CUDA allocation counts; the E line also counts Build EF1's per-call record for reference),
g4g_<B|E>_NN, g7g (Build B, EF1 and EF3 in rotating processes); E there means Build EF3.
ENG6-F1 lines (artifacts/eng6/GPU_LINES_F1.json): g2f_<B|E|m10> (G2 plus int4 K = 0, one child per K = 0 case),
g3f_<B|E|m06f|m07f|m11|m12> (G3 under F07's rules: forward and backward refusals with guards, a backward control, free
injection with the slot read back, two failures, the sticky trap), g4f_<B|E>_NN, g7f; E there means Build EF1.
Lines (artifacts/eng6/GPU_LINES.json): g2_<arm> (int4 and embedding results on CUDA operands, saved per case),
g3_<arm> (embedding device-index refusals, the backward after an in-place index change, free-failure injection, a
sticky error; g3r_<arm> is ENG6 A1's re-stage of the same rows), g4_<arm>_NN (production's suite per test ID,
scripts/eng6_suite.py), g7 (embedding forward timing, Build
B and Build E in alternating processes). Results go to artifacts/eng6/gpu/<line>/. This script never removes or
overrides CUDA_VISIBLE_DEVICES; it refuses (exit 7) if the environment hides the GPU.

Prior art: forge-gpu-run lease contract (house tooling); ENG5's GPU step scripts (this repo), whose child-per-case
layout this follows; LD_PRELOAD fault injection (LFI, Marinescu and Candea, 2009 -- unverified, lead to check); the CUDA
driver API's cuModuleLoadData / cuLaunchKernel to raise a real sticky error with a PTX `trap`.
"""
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPPORT = os.path.join(ROOT, "tensor_cuda", "tests", "support")
SHIMS = "/tmp/eng6_gpu_shim"
PKG = {a: os.path.join(ROOT, "tensor_cuda", "build-eng6", a, "pkg") for a in
       ("B", "E", "m05_range_check_skipped", "m06_free_status_dropped", "m07_error_not_consumed",
        "m09_backward_check_skipped", "EF1", "m06f_free_status_dropped", "m07f_error_not_consumed",
        "m10_fused_k0_unwritten", "m11_gather_unchecked", "m12_scatter_unchecked", "EF3", "m17_record_not_reset",
        "EF4")}
ARM = {"B": "B", "E": "E", "m05": "m05_range_check_skipped", "m06": "m06_free_status_dropped",
       "m07": "m07_error_not_consumed", "m09": "m09_backward_check_skipped"}
ARM_F1 = {"B": "B", "E": "EF1", "m06f": "m06f_free_status_dropped", "m07f": "m07f_error_not_consumed",
          "m10": "m10_fused_k0_unwritten", "m11": "m11_gather_unchecked", "m12": "m12_scatter_unchecked"}
ARM_F2 = {"B": "B", "E": "EF3", "m17": "m17_record_not_reset"}
ARM_F3 = {"B": "B", "E": "EF4"}
N_DECOY = 64
SEED = 20261130
V_G3, ROW_G3, N_G3 = 50, 8, 17
F1_INPUTS = ("scripts/eng6_gpu_step.py", "scripts/eng6_gpu_verdict.py", "scripts/eng6_suite.py",
             "tensor_cuda/tests/support/eng6_free_inject.c", "tensor_cuda/tests/support/cudart_count.c")
TRAP_PTX = (".version 6.0\n.target sm_50\n.address_size 64\n.visible .entry eng6_trap()\n{\n\ttrap;\n}\n")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build_shims():
    os.makedirs(SHIMS, exist_ok=True)
    cnt, inj = os.path.join(SHIMS, "cudart_count.so"), os.path.join(SHIMS, "eng6_free_inject.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-mgeneral-regs-only", "-o", cnt,
                    os.path.join(SUPPORT, "cudart_count.c"), "-ldl"], check=True, timeout=120)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-o", inj, os.path.join(SUPPORT, "eng6_free_inject.c"), "-ldl"],
                   check=True, timeout=120)
    return cnt, inj


def run_child(kind, pkg, args, preload=None, timeout=120):
    env = dict(os.environ)
    if preload:
        env["LD_PRELOAD"] = preload
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", kind, pkg,
                            json.dumps(args)], env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"outcome": "child_timeout", "kind": kind, "args": args, "timeout_s": timeout, "mutant_markers": []}
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG6CHILD ")]
    rec = json.loads(lines[-1][10:]) if lines else {"outcome": "child_died"}
    rec.update({"kind": kind, "args": args, "returncode": p.returncode, "seconds": round(time.time() - t0, 3),
                "stderr_tail": p.stderr[-800:],
                "mutant_markers": sorted({l.strip() for l in (p.stderr + "\n" + p.stdout).splitlines()
                                          if "ENG6_MUTANT_LINE" in l})})
    return rec


# ----------------------------------------------------------------------------------------------- children
def child(kind, pkg, args):
    sys.path.insert(0, pkg)
    import ctypes
    import numpy as np
    import tensor_cuda as tc
    C = tc._C
    out = {"module": os.path.realpath(C.__file__)}

    def emit():
        print("ENG6CHILD " + json.dumps(out), flush=True)

    def dev_tensor(a, dtype):
        if dtype == "bfloat16":
            return C.tensor(np.ascontiguousarray(a.astype(np.float32)), "cuda", False).astype("bfloat16")
        return C.tensor(np.ascontiguousarray(a), "cuda", False)

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from eng6_gpu_verdict import readback_bytes as to_bytes
    from eng6_gpu_verdict import edit_index
    from eng6_gpu_verdict import REC_SEQS, THREADS, COUNT_CALLS

    if kind == "g2":
        rng = np.random.default_rng(args["seed"])
        res = {}
        npz = {}
        for case in args["cases"]:
            name = case["name"]
            try:
                if case["op"] == "embedding":
                    V, rest = case["weight"][0], case["weight"][1:]
                    w = rng.standard_normal(case["weight"]).astype(np.float32)
                    idx = rng.integers(0, V, size=case["idx"]).astype(np.int64)
                    wt = dev_tensor(w if case["dtype"] != "float16" else w.astype(np.float16), case["dtype"])
                    if case.get("backward"):
                        wt = C.tensor(np.ascontiguousarray(w if case["dtype"] == "float32" else
                                                           w.astype(np.float16)), "cuda", True)
                        y = tc.embedding(wt, C.tensor(idx, "cuda", False))
                        y.sum().backward()
                        r = wt.grad
                    else:
                        r = tc.embedding(wt, C.tensor(idx, "cuda", False))
                else:
                    N, K, gs, M = case["N"], case["K"], case["gs"], case.get("M", 0)
                    G = K // gs
                    packed = C.tensor(rng.integers(0, 256, size=(N, K // 2)).astype(np.uint8), "cuda", False)
                    scales = C.tensor((rng.random((N, G)) * 0.09 + 0.01).astype(np.float16), "cuda", False)
                    zeros = (C.tensor((rng.standard_normal((N, G)) * 0.1).astype(np.float16), "cuda", False)
                             if case["zeros"] else C.tensor(np.zeros((0,), np.float16), "cuda", False))
                    if case["op"] == "int4_dequant":
                        r = tc.int4_dequant(packed, scales, zeros, gs, case["dtype"])
                    else:
                        x = dev_tensor(rng.standard_normal((M, K)).astype(
                            np.float16 if case["dtype"] == "float16" else np.float32), case["dtype"])
                        r = getattr(tc, case["op"])(x, packed, scales, zeros, gs)
                a, b = to_bytes(r)
                npz[name] = np.frombuffer(b, np.uint8)
                res[name] = {"outcome": "returned", "shape": list(r.shape), "dtype": r.dtype,
                             "bytes_sha256": sha(b), "nbytes": len(b), "view_dtype": str(a.dtype)}
            except Exception as e:  # noqa: BLE001
                res[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
        np.savez(args["npz"], **npz)
        out["cases"] = res
        return emit()

    if kind == "g2k0":
        tc.set_alloc_pooling(True)
        rng = np.random.default_rng(args["seed"])
        c = args["case"]
        N, M, gs, dt = c["N"], c.get("M", 0), c["gs"], c["dtype"]
        packed = C.tensor(np.zeros((N, 0), np.uint8), "cuda", False)
        scales = C.tensor(np.zeros((N, 0), np.float16), "cuda", False)
        zeros = C.tensor(np.zeros((0,), np.float16), "cuda", False)
        x = (dev_tensor(rng.standard_normal((M, 0)).astype(np.float16 if dt == "float16" else np.float32), dt)
             if c["op"] != "int4_dequant" else None)
        item = 4 if dt == "float32" else 2
        poison = C.tensor(np.full(max(M * N * item, 1), 0x5A, np.uint8), "cuda", False)
        C.synchronize()
        out["poison_ptr"] = int(poison.data_ptr())
        del poison
        try:
            if c["op"] == "int4_dequant":
                r = tc.int4_dequant(packed, scales, zeros, gs, dt)
            else:
                r = getattr(tc, c["op"])(x, packed, scales, zeros, gs)
            C.synchronize()
            a, b = to_bytes(r)
            out.update(outcome="returned", shape=list(r.shape), dtype=r.dtype, nbytes=len(b), hex=b.hex(),
                       all_zero=not any(b), out_ptr=int(r.data_ptr()) if len(b) else None)
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        return emit()

    if kind == "g3f_idx":
        L = ctypes.CDLL(None)
        L.eng3_cudart_count.restype = ctypes.c_ulong
        L.eng3_cudart_name.restype = ctypes.c_char_p
        names = [L.eng3_cudart_name(i).decode() for i in range(L.eng3_cudart_n())]
        launch_i = names.index("cudaLaunchKernel")
        tc.set_alloc_pooling(True)
        rng = np.random.default_rng(SEED)
        guard_a = C.tensor(np.full((64, ROW_G3), 7.25, np.float32), "cuda", False)
        w_np = rng.standard_normal((V_G3, ROW_G3)).astype(np.float32)
        w = C.tensor(w_np, "cuda", False)
        guard_b = C.tensor(np.full((64, ROW_G3), -3.5, np.float32), "cuda", False)
        before = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
        idx_np = rng.integers(0, V_G3, size=N_G3).astype(np.int64)
        if args["pos"] is not None:
            idx_np[args["pos"]] = args["value"]
        idx = C.tensor(idx_np, "cuda", False)
        C.synchronize()
        l0 = L.eng3_cudart_count(launch_i)
        try:
            r = tc.embedding(w, idx)
            C.synchronize()
            out.update(outcome="returned", shape=list(r.shape))
            if args["pos"] is None:
                out["values_ok"] = np.ascontiguousarray(r.numpy()).tobytes() == np.ascontiguousarray(
                    w_np[idx_np]).tobytes()
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        out["launches"] = int(L.eng3_cudart_count(launch_i) - l0)
        try:
            C.synchronize()
            after = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
            out["guards_unchanged"] = after == before
        except Exception as e:  # noqa: BLE001
            out["guards_unchanged"] = None
            out["after_error"] = str(e)
        return emit()

    if kind == "g3g_idx":
        L = ctypes.CDLL(None)
        L.eng3_cudart_count.restype = ctypes.c_ulong
        L.eng3_cudart_name.restype = ctypes.c_char_p
        names = [L.eng3_cudart_name(i).decode() for i in range(L.eng3_cudart_n())]
        launch_i = names.index("cudaLaunchKernel")
        tc.set_alloc_pooling(True)
        rng = np.random.default_rng(SEED)
        guard_a = C.tensor(np.full((64, ROW_G3), 7.25, np.float32), "cuda", False)
        w_np = rng.standard_normal((V_G3, ROW_G3)).astype(np.float32)
        w = C.tensor(w_np, "cuda", False)
        guard_b = C.tensor(np.full((64, ROW_G3), -3.5, np.float32), "cuda", False)
        before = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
        idx_np = rng.integers(0, V_G3, size=N_G3).astype(np.int64)
        if args["pos"] is not None:
            idx_np[args["pos"]] = args["value"]
        idx = C.tensor(idx_np, "cuda", False)
        C.synchronize()
        decoys = [C.tensor(np.full((N_G3, ROW_G3), 9.5 + i, np.float32), "cuda", False) for i in range(N_DECOY)]
        C.synchronize()
        out["out_hole_ptrs"] = [int(decoys[i].data_ptr()) for i in range(0, N_DECOY, 2)]
        kept = [decoys[i] for i in range(1, N_DECOY, 2)]
        decoys = None
        C.synchronize()
        d_before = [sha(d.numpy().tobytes()) for d in kept]
        l0 = L.eng3_cudart_count(launch_i)
        try:
            r = tc.embedding(w, idx)
            C.synchronize()
            out.update(outcome="returned", shape=list(r.shape), out_ptr=int(r.data_ptr()))
            if args["pos"] is None:
                out["values_ok"] = np.ascontiguousarray(r.numpy()).tobytes() == np.ascontiguousarray(
                    w_np[idx_np]).tobytes()
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        out["launches"] = int(L.eng3_cudart_count(launch_i) - l0)
        try:
            C.synchronize()
            out["guards_unchanged"] = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes())) == before
            changed = [i for i, d in enumerate(kept) if sha(d.numpy().tobytes()) != d_before[i]]
            out["out_decoys_unchanged"] = not changed
            out["out_decoys_changed"] = changed
        except Exception as e:  # noqa: BLE001
            out["guards_unchanged"] = None
            out["out_decoys_unchanged"] = None
            out["after_error"] = str(e)
        return emit()

    if kind == "g3g_record":
        import threading
        tc.set_alloc_pooling(bool(args.get("pooled", True)))
        rng = np.random.default_rng(SEED)
        w_np = rng.standard_normal((V_G3, ROW_G3)).astype(np.float32)
        w = C.tensor(w_np, "cuda", False)
        good = rng.integers(0, V_G3, size=N_G3).astype(np.int64)

        def fwd(bad):
            idx_np = good.copy()
            for p_, v_ in bad:
                idx_np[p_] = v_
            try:
                r = tc.embedding(w, C.tensor(idx_np, "cuda", False))
                C.synchronize()
                return {"outcome": "returned", "values_ok": np.ascontiguousarray(r.numpy()).tobytes()
                        == np.ascontiguousarray(w_np[idx_np]).tobytes()}
            except Exception as e:  # noqa: BLE001
                return {"outcome": "raised", "message": str(e)}

        def names_own(r, bad):
            p_, v_ = min(bad)
            m = r.get("message", "")
            return (r.get("outcome") == "raised" and m.startswith(f"embedding: index out of range at position {p_} ")
                    and f"value {v_};" in m)

        if args["mode"] in REC_SEQS:
            out["calls"] = [fwd(b) for b in REC_SEQS[args["mode"]]]
        elif args["mode"] == "backward_after_refusal":
            want = np.zeros((V_G3, ROW_G3), np.float32)
            np.add.at(want, good, 1.0)
            calls = [fwd([[4, -2]])]
            for edit in (None, [N_G3 // 2, V_G3 + 1000], None):
                wg = C.tensor(w_np, "cuda", True)
                idx = C.tensor(good.reshape(N_G3, 1), "cuda", False)
                try:
                    loss = tc.embedding(wg, idx).sum()
                    if edit is not None:
                        with tc.no_grad():
                            edit_index(C, idx, edit[0], edit[1])
                    loss.backward()
                    C.synchronize()
                    calls.append({"outcome": "returned", "backward": True,
                                  "grad_ok": np.ascontiguousarray(wg.grad.numpy()).tobytes() == want.tobytes()})
                except Exception as e:  # noqa: BLE001
                    calls.append({"outcome": "raised", "backward": True, "message": str(e)})
            calls.append(fwd([]))
            out["calls"] = calls
        elif args["mode"] == "two_threads":
            bar = threading.Barrier(2)
            res = {}

            def work(tid, iters, wait):
                pos, val = THREADS[tid]
                fails, n = [], 0
                if wait:
                    bar.wait()
                for _ in range(iters):
                    r1 = fwd([[pos, val]])
                    r2 = fwd([])
                    n += 2
                    if not names_own(r1, [[pos, val]]):
                        fails.append(r1)
                    if not (r2.get("outcome") == "returned" and r2.get("values_ok") is True):
                        fails.append(r2)
                res[tid] = {"calls": n, "n_fail": len(fails), "first_failures": fails[:3],
                            "thread_ident": threading.get_ident()}

            ts = [threading.Thread(target=work, args=(t, args["iters"], True)) for t in ("t0", "t1")]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            late = threading.Thread(target=work, args=("late", 2, False))
            late.start()
            late.join()
            out["threads"] = res
        return emit()

    if kind == "g3g_counts":
        L = ctypes.CDLL(None)
        L.eng3_cudart_count.restype = ctypes.c_ulong
        L.eng3_cudart_name.restype = ctypes.c_char_p
        names = [L.eng3_cudart_name(i).decode() for i in range(L.eng3_cudart_n())]

        def snap():
            return {n_: int(L.eng3_cudart_count(i)) for i, n_ in enumerate(names)}

        def delta(a, b):
            return {k: b[k] - a[k] for k in a if b[k] != a[k]}
        tc.set_alloc_pooling(bool(args["pooled"]))
        rng = np.random.default_rng(SEED)
        w = C.tensor(rng.standard_normal((V_G3, ROW_G3)).astype(np.float32), "cuda", False)
        good = rng.integers(0, V_G3, size=N_G3).astype(np.int64)
        idx = C.tensor(good, "cuda", False)
        bad_np = good.copy()
        bad_np[5] = V_G3
        bad = C.tensor(bad_np, "cuda", False)
        tc.embedding(w, idx)
        C.synchronize()
        s0 = snap()
        keep = [tc.embedding(w, idx) for _ in range(COUNT_CALLS)]
        s1 = snap()
        keep = None
        C.synchronize()
        s2 = snap()
        try:
            tc.embedding(w, bad)
            out["refused"] = False
        except Exception as e:  # noqa: BLE001
            out["refused"] = True
            out["refused_message"] = str(e)
        s3 = snap()
        out.update(n_calls=COUNT_CALLS, pooled=bool(args["pooled"]), accepted_delta=delta(s0, s1),
                   drop_delta=delta(s1, s2), refused_delta=delta(s2, s3))
        return emit()

    if kind == "g3f_backward":
        tc.set_alloc_pooling(True)
        rng = np.random.default_rng(SEED)
        guard_a = C.tensor(np.full((64, ROW_G3), 7.25, np.float32), "cuda", False)
        w = C.tensor(rng.standard_normal((V_G3, ROW_G3)).astype(np.float32), "cuda", True)
        guard_b = C.tensor(np.full((64, ROW_G3), -3.5, np.float32), "cuda", False)
        idx_np = rng.integers(0, V_G3, size=(N_G3, 1)).astype(np.int64)
        idx = C.tensor(idx_np, "cuda", False)
        y = tc.embedding(w, idx)
        loss = y.sum()
        C.synchronize()
        decoys = [C.tensor(np.full((V_G3 * ROW_G3,), 9.5 + i, np.float32), "cuda", False) for i in range(N_DECOY)]
        C.synchronize()
        out["hole_ptrs"] = [int(decoys[i].data_ptr()) for i in range(0, N_DECOY, 2)]
        kept = [decoys[i] for i in range(1, N_DECOY, 2)]
        out["decoy_ptrs"] = [int(d.data_ptr()) for d in kept]
        decoys = None
        C.synchronize()
        g_before = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
        d_before = [sha(d.numpy().tobytes()) for d in kept]
        if args["pos"] is not None:
            with tc.no_grad():
                out["edit"] = edit_index(C, idx, args["pos"], args["value"])
        C.synchronize()
        try:
            loss.backward()
            C.synchronize()
            out.update(outcome="returned")
            g = np.ascontiguousarray(w.grad.numpy())
            want = np.zeros((V_G3, ROW_G3), np.float32)
            np.add.at(want, idx_np[:, 0], 1.0)
            out["grad_ok"] = g.tobytes() == want.tobytes()
            out["grad_ptr"] = int(w.grad.data_ptr())
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        try:
            C.synchronize()
            out["guards_unchanged"] = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes())) == g_before
            changed = [i for i, d in enumerate(kept) if sha(d.numpy().tobytes()) != d_before[i]]
            out["decoys_unchanged"] = not changed
            out["decoys_changed"] = changed
            out["after"] = "clean"
        except Exception as e:  # noqa: BLE001
            out["guards_unchanged"] = None
            out["decoys_unchanged"] = None
            out["after"] = str(e)
        return emit()

    if kind in ("g3f_free", "g3f_free2"):
        L = ctypes.CDLL(None)
        cudart = ctypes.CDLL("libcudart.so.12", mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
        cudart.cudaGetErrorName.restype = ctypes.c_char_p
        cudart.cudaGetErrorString.restype = ctypes.c_char_p
        tc.set_alloc_pooling(bool(args["pooled"]))
        xs = [C.tensor(np.ones((1024,), np.float32), "cuda", False) for _ in range(2)]
        y = C.tensor(np.ones((16,), np.float32), "cuda", False)
        C.synchronize()
        kinds = [0] if kind == "g3f_free" else [0, 1]
        for i, k in enumerate(kinds):
            L.eng6_arm_free_kind(1 if args["pooled"] else 0, k)
            xs[i] = None
        out["fired"] = int(L.eng6_free_fired())
        out["missing"] = int(L.eng6_free_missing())
        out["codes"] = [int(L.eng6_free_code_at(i)) for i in range(len(kinds))]
        out["slots"] = [int(L.eng6_free_slot_at(i)) for i in range(len(kinds))]
        out["names"] = [cudart.cudaGetErrorName(c).decode() for c in out["codes"]]
        out["strings"] = [cudart.cudaGetErrorString(c).decode() for c in out["codes"]]
        out["slot_after_free"] = int(cudart.cudaPeekAtLastError())
        try:
            z = y + y
            v = np.asarray(z.numpy())
            out["later_entry"] = {"outcome": "returned", "all_two": bool(v.size == 16 and (v == 2.0).all()),
                                  "first": float(v.ravel()[0])}
        except Exception as e:  # noqa: BLE001
            out["later_entry"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
        stats = getattr(C, "_storage_free_stats", None)
        out["stats"] = dict(stats()) if stats else "absent"
        return emit()

    if kind == "g3_idx":
        L = ctypes.CDLL(None)
        L.eng3_cudart_count.restype = ctypes.c_ulong
        L.eng3_cudart_name.restype = ctypes.c_char_p
        names = [L.eng3_cudart_name(i).decode() for i in range(L.eng3_cudart_n())]
        launch_i = names.index("cudaLaunchKernel")
        tc.set_alloc_pooling(True)
        rng = np.random.default_rng(SEED)
        guard_a = C.tensor(np.full((64, ROW_G3), 7.25, np.float32), "cuda", False)
        w = C.tensor(rng.standard_normal((V_G3, ROW_G3)).astype(np.float32), "cuda", False)
        guard_b = C.tensor(np.full((64, ROW_G3), -3.5, np.float32), "cuda", False)
        before = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
        idx_np = rng.integers(0, V_G3, size=N_G3).astype(np.int64)
        if args["pos"] is not None:
            idx_np[args["pos"]] = args["value"]
        idx = C.tensor(idx_np, "cuda", False)
        C.synchronize()
        l0 = L.eng3_cudart_count(launch_i)
        try:
            r = tc.embedding(w, idx)
            C.synchronize()
            out.update(outcome="returned", shape=list(r.shape))
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        out["launches"] = int(L.eng3_cudart_count(launch_i) - l0)
        try:
            C.synchronize()
            after = (sha(guard_a.numpy().tobytes()), sha(guard_b.numpy().tobytes()))
            out["guards_unchanged"] = after == before
        except Exception as e:  # noqa: BLE001
            out["guards_unchanged"] = None
            out["after_error"] = str(e)
        return emit()

    if kind == "g3_backward":
        rng = np.random.default_rng(SEED)
        w = C.tensor(rng.standard_normal((V_G3, ROW_G3)).astype(np.float32), "cuda", True)
        idx_np = rng.integers(0, V_G3, size=(N_G3, 1)).astype(np.int64)
        idx = C.tensor(idx_np, "cuda", False)
        y = tc.embedding(w, idx)
        with tc.no_grad():
            out["edit"] = edit_index(C, idx, args["pos"], args["value"])
        C.synchronize()
        try:
            y.sum().backward()
            C.synchronize()
            out.update(outcome="returned")
        except Exception as e:  # noqa: BLE001
            out.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        try:
            C.synchronize()
            out["after"] = "clean"
        except Exception as e:  # noqa: BLE001
            out["after"] = str(e)
        return emit()

    if kind == "g3_free":
        L = ctypes.CDLL(None)
        tc.set_alloc_pooling(bool(args["pooled"]))
        x = C.tensor(np.ones((1024,), np.float32), "cuda", False)
        y = C.tensor(np.ones((16,), np.float32), "cuda", False)
        C.synchronize()
        L.eng6_arm_free(1 if args["pooled"] else 0)
        del x
        out["fired"] = int(L.eng6_free_fired())
        out["injected_code"] = int(L.eng6_free_code())
        cudart = ctypes.CDLL("libcudart.so.12", mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
        cudart.cudaGetErrorName.restype = ctypes.c_char_p
        cudart.cudaGetErrorString.restype = ctypes.c_char_p
        out["injected_name"] = cudart.cudaGetErrorName(out["injected_code"]).decode()
        out["injected_string"] = cudart.cudaGetErrorString(out["injected_code"]).decode()
        try:
            z = y + y
            out["later_entry"] = {"outcome": "returned", "first": float(z.numpy()[0])}
        except Exception as e:  # noqa: BLE001
            out["later_entry"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
        stats = getattr(C, "_storage_free_stats", None)
        out["stats"] = dict(stats()) if stats else "absent"
        return emit()

    if kind == "g3_sticky":
        x = C.tensor(np.ones((1024,), np.float32), "cuda", False)
        C.synchronize()
        cu = ctypes.CDLL("libcuda.so.1")
        ctx, mod, fn = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
        steps = {"cuCtxGetCurrent": cu.cuCtxGetCurrent(ctypes.byref(ctx)),
                 "cuModuleLoadData": cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(TRAP_PTX.encode()))}
        steps["cuModuleGetFunction"] = cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"eng6_trap")
        steps["cuLaunchKernel"] = cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, None, None)
        steps["cuCtxSynchronize"] = cu.cuCtxSynchronize()
        out["driver_steps"] = steps
        del x
        stats = getattr(C, "_storage_free_stats", None)
        out["stats"] = dict(stats()) if stats else "absent"
        later = []
        for _ in range(2):
            try:
                C.tensor(np.ones((4,), np.float32), "cuda", False)
                C.synchronize()
                later.append({"outcome": "returned"})
            except Exception as e:  # noqa: BLE001
                later.append({"outcome": "raised", "message": str(e)})
        out["later_calls"] = later
        return emit()

    if kind == "g7":
        tc.set_alloc_pooling(bool(args.get("pooled", False)))
        rng = np.random.default_rng(SEED)
        res = {}
        for sh in args["shapes"]:
            V, row, ishape = sh["V"], sh["row"], sh["idx"]
            w = C.tensor(rng.standard_normal((V, row)).astype(np.float32), "cuda", False)
            idx = C.tensor(rng.integers(0, V, size=ishape).astype(np.int64), "cuda", False)
            for _ in range(args["warmup"]):
                tc.embedding(w, idx)
            C.synchronize()
            t0 = time.perf_counter()
            for _ in range(args["iters"]):
                tc.embedding(w, idx)
            C.synchronize()
            res[sh["name"]] = (time.perf_counter() - t0) / args["iters"] * 1e6
        out["us_per_call"] = res
        return emit()
    raise SystemExit(f"unknown child kind {kind}")


# ----------------------------------------------------------------------------------------------- cases
def g2_cases():
    cases = []
    for dt in ("float32", "float16", "bfloat16"):
        for z in (True, False):
            tag = f"{dt}_{'zeros' if z else 'sym'}"
            cases.append({"name": f"dequant_{tag}", "op": "int4_dequant", "N": 48, "K": 128, "gs": 64, "zeros": z,
                          "dtype": dt})
            cases.append({"name": f"linear_{tag}", "op": "int4_linear", "M": 3, "N": 48, "K": 128, "gs": 64,
                          "zeros": z, "dtype": dt})
            cases.append({"name": f"fused_gemv_{tag}", "op": "int4_linear_fused", "M": 1, "N": 64, "K": 256,
                          "gs": 32, "zeros": z, "dtype": dt})
            cases.append({"name": f"fused_tile_{tag}", "op": "int4_linear_fused", "M": 5, "N": 40, "K": 96, "gs": 32,
                          "zeros": z, "dtype": dt})
            cases.append({"name": f"fused_tile_m1_gs4_{tag}", "op": "int4_linear_fused", "M": 1, "N": 24, "K": 64,
                          "gs": 4, "zeros": z, "dtype": dt})
        for wname, wshape, ishape in (("emb2d", [97, 33], [5, 7]), ("emb_wide", [1000, 64], [1, 64]),
                                      ("emb_rank1", [50], [3]), ("emb_rank3", [20, 3, 4], [6])):
            cases.append({"name": f"{wname}_{dt}", "op": "embedding", "weight": wshape, "idx": ishape, "dtype": dt})
    for dt in ("float32", "float16"):
        cases.append({"name": f"emb_backward_{dt}", "op": "embedding", "weight": [97, 33], "idx": [40],
                      "dtype": dt, "backward": True})
    return cases


def g3_plan():
    rows = []
    for pos_name, pos in (("first", 0), ("middle", N_G3 // 2), ("last", N_G3 - 1)):
        for vname, val in (("minus1", -1), ("V", V_G3), ("V_plus_1000", V_G3 + 1000)):
            rows.append(("g3_idx", f"idx_{vname}_{pos_name}", {"pos": pos, "value": val}, "count"))
    rows.append(("g3_idx", "idx_valid_control", {"pos": None, "value": None}, "count"))
    rows.append(("g3_backward", "backward_inplace_V_plus_1000_middle", {"pos": N_G3 // 2, "value": V_G3 + 1000},
                 None))
    rows.append(("g3_free", "free_cudaFree", {"pooled": False}, "inject"))
    rows.append(("g3_free", "free_cudaFreeAsync", {"pooled": True}, "inject"))
    rows.append(("g3_sticky", "sticky_trap", {}, None))
    return rows


def g2k0_cases():
    cases = []
    for dt in ("float32", "float16", "bfloat16"):
        cases.append({"name": f"k0_dequant_{dt}", "op": "int4_dequant", "N": 5, "gs": 32, "dtype": dt})
        for suf, M, N in (("", 3, 5), ("_m1", 1, 8)):
            cases.append({"name": f"k0_linear{suf}_{dt}", "op": "int4_linear", "M": M, "N": N, "gs": 32, "dtype": dt})
            cases.append({"name": f"k0_fused{suf}_{dt}", "op": "int4_linear_fused", "M": M, "N": N, "gs": 32,
                          "dtype": dt})
    return cases


def g3f_plan():
    rows = []
    for pos_name, pos in (("first", 0), ("middle", N_G3 // 2), ("last", N_G3 - 1)):
        for vname, val in (("minus1", -1), ("V", V_G3), ("V_plus_1000", V_G3 + 1000)):
            rows.append(("g3f_idx", f"idx_{vname}_{pos_name}", {"pos": pos, "value": val}, "count"))
    rows.append(("g3f_idx", "idx_valid_control", {"pos": None, "value": None}, "count"))
    for vname, val in (("minus1", -1), ("V", V_G3), ("V_plus_1000", V_G3 + 1000)):
        rows.append(("g3f_backward", f"backward_inplace_{vname}_middle", {"pos": N_G3 // 2, "value": val}, None))
    rows.append(("g3f_backward", "backward_control", {"pos": None, "value": None}, None))
    rows.append(("g3f_free", "free_cudaFree", {"pooled": False}, "inject"))
    rows.append(("g3f_free", "free_cudaFreeAsync", {"pooled": True}, "inject"))
    rows.append(("g3f_free2", "free_two_failures", {"pooled": False}, "inject"))
    rows.append(("g3_sticky", "sticky_trap", {}, None))
    return rows


def g3g_plan(arm):
    rows = []
    for k, name, a, pre in g3f_plan():
        rows.append(("g3g_idx" if k == "g3f_idx" else k, name, a, pre))
    if arm != "B":
        for mode in ("refused_then_accepted", "second_refusal_own_position", "backward_after_refusal"):
            rows.append(("g3g_record", f"record_{mode}", {"mode": mode}, None))
        rows.append(("g3g_record", "record_two_threads", {"mode": "two_threads", "iters": 20}, None))
    for pooled in (False, True):
        rows.append(("g3g_counts", f"record_counts_{'pooled' if pooled else 'raw'}", {"pooled": pooled}, "count"))
    return rows


G7_SHAPES = ([{"name": f"kokoro_T{T}_row{r}", "V": 178, "row": r, "idx": [1, T]} for T in (64, 256, 512)
              for r in (512, 768)] + [{"name": "grapa_8x4096_row1024", "V": 32768, "row": 1024, "idx": [8, 4096]}])


def main_line(line):
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit(7)
    d = os.path.join(ROOT, "artifacts", "eng6", "gpu", line)
    os.makedirs(d, exist_ok=True)
    os.environ.setdefault("TMPDIR", "/tmp/eng6_tmp")
    os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    kind = line.split("_")[0]
    rec = {"line": line, "start": time.time(),
           "scripts_sha256": {n: sha(open(os.path.join(ROOT, "scripts", n), "rb").read())
                              for n in ("eng6_gpu_step.py", "eng6_gpu_verdict.py")}}
    if kind in ("g2f", "g3f", "g4f", "g7f", "g2g", "g3g", "g4g", "g7g", "g2h", "g4h"):
        rec["f1_inputs_sha256"] = {n: sha(open(os.path.join(ROOT, n), "rb").read()) for n in F1_INPUTS}
    if kind in ("g2g", "g2h"):
        arm = (ARM_F2 if kind == "g2g" else ARM_F3)[line.split("_", 1)[1]]
        rec["child"] = run_child("g2", PKG[arm], {"seed": SEED, "cases": g2_cases(),
                                                  "npz": os.path.join(d, "outputs.npz")}, timeout=300)
        rec["k0"] = {c["name"]: run_child("g2k0", PKG[arm], {"seed": SEED, "case": c}, timeout=25)
                     for c in g2k0_cases()}
    elif kind == "g3g":
        a = line.split("_", 1)[1]
        cnt, inj = build_shims()
        rows = {}
        for k, name, args, pre in g3g_plan(a):
            rows[name] = run_child(k, PKG[ARM_F2[a]], args, {"count": cnt, "inject": inj}.get(pre), timeout=60)
        if a == "E":
            for pooled in (False, True):
                rows[f"record_counts_EF1_{'pooled' if pooled else 'raw'}"] = run_child(
                    "g3g_counts", PKG["EF1"], {"pooled": pooled}, cnt, timeout=60)
        rec["rows"] = rows
    elif kind in ("g4g", "g4h"):
        _, a, n = line.split("_")
        arm = (ARM_F2 if kind == "g4g" else ARM_F3)[a]
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts", "eng6_suite.py"),
                            f"gpu{kind[2]}_{arm}", arm, "--budget", "330"], capture_output=True, text=True,
                           timeout=470)
        rec["suite"] = {"exit": p.returncode, "stdout_tail": p.stdout[-3000:], "stderr_tail": p.stderr[-3000:]}
    elif kind == "g7g":
        reps = []
        order = ("B", "EF1", "EF3")
        for i in range(5):
            for arm in order[i % 3:] + order[:i % 3]:
                r = run_child("g7", PKG[arm], {"shapes": G7_SHAPES, "warmup": 20, "iters": 200}, timeout=80)
                reps.append({"repeat": i, "arm": arm, **r})
        rec["repeats"] = reps
    elif kind == "g2f":
        arm = ARM_F1[line.split("_", 1)[1]]
        rec["child"] = run_child("g2", PKG[arm], {"seed": SEED, "cases": g2_cases(),
                                                  "npz": os.path.join(d, "outputs.npz")}, timeout=300)
        rec["k0"] = {c["name"]: run_child("g2k0", PKG[arm], {"seed": SEED, "case": c}, timeout=25)
                     for c in g2k0_cases()}
    elif kind == "g3f":
        arm = ARM_F1[line.split("_", 1)[1]]
        cnt, inj = build_shims()
        rows = {}
        for k, name, args, pre in g3f_plan():
            rows[name] = run_child(k, PKG[arm], args, {"count": cnt, "inject": inj}.get(pre), timeout=25)
        rec["rows"] = rows
    elif kind == "g4f":
        _, a, n = line.split("_")
        arm = ARM_F1[a]
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts", "eng6_suite.py"),
                            f"gpuf_{arm}", arm, "--budget", "330"], capture_output=True, text=True, timeout=470)
        rec["suite"] = {"exit": p.returncode, "stdout_tail": p.stdout[-3000:], "stderr_tail": p.stderr[-3000:]}
    elif kind == "g7f":
        reps = []
        for i in range(5):
            for arm in (("B", "EF1") if i % 2 == 0 else ("EF1", "B")):
                r = run_child("g7", PKG[arm], {"shapes": G7_SHAPES, "warmup": 20, "iters": 200}, timeout=80)
                reps.append({"repeat": i, "arm": "E" if arm == "EF1" else arm, **r})
        rec["repeats"] = reps
    elif kind == "g2":
        arm = line.split("_", 1)[1]
        rec["child"] = run_child("g2", PKG[ARM[arm]], {"seed": SEED, "cases": g2_cases(),
                                                       "npz": os.path.join(d, "outputs.npz")}, timeout=380)
    elif kind in ("g3", "g3r"):
        arm = line.split("_", 1)[1]
        cnt, inj = build_shims()
        rows = {}
        for k, name, args, pre in g3_plan():
            rows[name] = run_child(k, PKG[ARM[arm]], args, {"count": cnt, "inject": inj}.get(pre), timeout=25)
        rec["rows"] = rows
    elif kind == "g4":
        _, arm, n = line.split("_")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts", "eng6_suite.py"), f"gpu_{arm}",
                            arm, "--budget", "330"], capture_output=True, text=True, timeout=470)
        rec["suite"] = {"exit": p.returncode, "stdout_tail": p.stdout[-3000:], "stderr_tail": p.stderr[-3000:]}
    elif kind == "g7":
        reps = []
        for i in range(5):
            for arm in (("B", "E") if i % 2 == 0 else ("E", "B")):
                r = run_child("g7", PKG[arm], {"shapes": G7_SHAPES, "warmup": 20, "iters": 200}, timeout=80)
                reps.append({"repeat": i, "arm": arm, **r})
        rec["repeats"] = reps
    rec["end"] = time.time()
    with open(os.path.join(d, "STEP.json"), "w") as f:
        json.dump(rec, f, indent=1)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eng6_gpu_verdict as verdict
    v = verdict.line_verdict(line, rec, d)
    with open(os.path.join(d, "VERDICT.json"), "w") as f:
        json.dump(v, f, indent=1)
    print("VERDICT", line, v.get("verdict"))
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
    else:
        sys.exit(main_line(sys.argv[1]))
