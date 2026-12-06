"""Session witnesses over the r15 model and compact-reference routes."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import time

from port_runtime import OUT, arm, boot, build_record, put


GEOMETRIES = [(1, h, 8, s) for h in (16, 32) for s in (2048, 8192, 32768)] + [
    (1, 2, 1, 255), (1, 4, 2, 257), (2, 2, 1, 257), (2, 4, 2, 257)
]
DISTINCT = [(2, 4, 1, 257, (512, 320, 384)), (1, 2, 1, 513, (512, 320, 384))]
MODEL = {"q17": "Qwen3-1.7B", "q4": "Qwen3-4B"}
FIELDS = ("out", "rotated_q", "mask", "bulk", "prefix")


class CopyEvent(ctypes.Structure):
    _fields_ = [(key, ctypes.c_size_t) for key in ("src", "dst", "width", "height", "src_pitch", "dst_pitch")]
    _fields_.append(("kind", ctypes.c_int))


def trace_api():
    lib = ctypes.CDLL(None)
    lib.ds1def_trace_start.argtypes = [ctypes.c_size_t]
    for name in ("calls", "syncs", "allocations", "count"):
        getattr(lib, "ds1def_trace_" + name).restype = ctypes.c_size_t
    lib.ds1def_trace_events.restype = ctypes.POINTER(CopyEvent)
    return lib


def copy_events(lib):
    n = lib.ds1def_trace_count()
    assert n < 8192
    return [{key: getattr(event, key) for key, _ in CopyEvent._fields_}
            for event in lib.ds1def_trace_events()[:n]]


def expected_error(fn, message, error=ValueError):
    try:
        fn()
    except error as exc:
        assert message in str(exc), str(exc)
        return
    raise AssertionError("missing refusal: " + message)


def prefix_fixture(key, role):
    tc, torch, np, _, _, _ = boot()
    from GPU import bits
    from apa_ab1_interop import tview

    candidate = role == "session"
    assert (os.environ.get("TC_APA_SP") is None) == candidate
    scenarios = "finite", "q_nan", "k_inf", "v_nan", "v_inf", "norm_overflow", "raw_inf_norm"
    if key == "distinct":
        geometry = [(b, h, kv, s, extra, "finite") for b, h, kv, s, extra in DISTINCT]
    elif key == "nonfinite":
        geometry = [(2, 4, 2, 257, (512, 320, 384), kind) for kind in scenarios]
    else:
        b, h, kv, s = GEOMETRIES[int(key) - 1]
        geometry = [(b, h, kv, s, (9, 13, 17), "finite")]
    fields, rows_report = {}, []
    for b, h, kv, s, extra, kind in geometry:
        rng = np.random.default_rng(20261130)
        qh = 4 * rng.standard_normal((b, h, 1, 128), dtype=np.float32)
        kh = rng.standard_normal((b, kv, s, 128), dtype=np.float32)
        vh = rng.standard_normal(kh.shape, dtype=np.float32)
        special = {
            "q_nan": (qh, (0, 0, 0, 11), np.nan),
            "k_inf": (kh, (0, 0, s - 1, 3), np.inf),
            "v_nan": (vh, (0, 0, s - 1, 1), np.nan),
            "v_inf": (vh, (0, 0, s - 1, 1), np.inf),
            "norm_overflow": (kh, (0, 0, s - 1, 7), np.float32(2e20)),
        }
        if kind in special:
            array, index, value = special[kind]
            array[index] = value

        def tensor(array):
            return tc.tensor(np.ascontiguousarray(array), dtype="bfloat16")

        q = tensor(qh)
        kc, vc, pc = (s + stride for stride in extra)
        positions = sorted(set(x for x in (1, 63, 64, 65, 255, 256, 257, s - 1, s) if 0 < x <= s))
        if kind != "finite":
            positions = [s]
        if candidate:
            cache = tc.ApaDecodeSession(kc, batch=b, heads=h, kv_heads=kv, v_capacity=vc,
                                       packed_capacity=pc)
            for t in (*cache._kv, cache._workspace[1]):
                tview(t).fill_(float("nan"))
            tview(cache._workspace[0]).fill_(255)
        start = 0
        for end in positions:
            kp, vp = tensor(kh[:, :, :end]), tensor(vh[:, :, :end])
            token = f"B{b}_H{h}_KV{kv}_S{s}/{kind}/{end}"
            if candidate:
                update = cache.seed_prefill if start == 0 else cache.append
                update(tensor(kh[:, :, start:end]), tensor(vh[:, :, start:end]))
                assert cache.visible_rows == end
                k, v = cache._kv
                codes, norm = cache._workspace
                if kind == "raw_inf_norm":
                    tview(norm)[0, 0, s - 1] = float("inf")
                diagnostics = cache._decode(q, diagnostics=True)
                normal = cache.decode(q)
            else:
                w = tc.ApaSpq1Workspace(kp, pc, fmt="tq4")
                k, v, codes, norm = kp, vp, w.codes, w.scales
                if kind == "raw_inf_norm":
                    tview(norm)[0, 0, s - 1] = float("inf")
                options = dict(carry="row", variant=0)
                diagnostics = tc.apa_eb3(q, kp, vp, w, 128**-.5, 8.1, diagnostics=True, **options)[:5]
                normal = tc.apa_eb3(q, kp, vp, w, 128**-.5, 8.1, **options)
            for name, value in zip(FIELDS, diagnostics, strict=True):
                fields[f"{token}/{name}"] = bits(value, torch)
            fields[f"{token}/normal"] = bits(normal, torch)
            for name, value in (("k", k), ("v", v), ("codes", codes), ("norms", norm)):
                fields[f"{token}/{name}"] = bits(value, torch)[:, :, :end].copy()
            if kind == "finite":
                assert np.any(fields[f"{token}/normal"] != fields[f"{token}/normal"].flat[0])
            if candidate and key == "nonfinite":
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel([SDPBackend.MATH]):
                    dense = torch.nn.functional.scaled_dot_product_attention(
                        tview(q), tview(kp), tview(vp), enable_gqa=True, scale=128**-.5)

                def classes(x):
                    return torch.where(x.isnan().any(-1), 1,
                                       torch.where(x.isinf().any(-1), 2, 0)).flatten().tolist()

                a, d = classes(tview(normal)), classes(dense)
                labels = ("finite", "NaN", "Inf")
                for i, (session, math_sdpa) in enumerate(zip(a, d, strict=True)):
                    rows_report.append(dict(fixture=kind, batch=i // h, head=i % h,
                                            session=labels[session], dense_sdpa=labels[math_sdpa],
                                            differs=session != math_sdpa))
            start = end
    assert fields
    with (OUT / f"{role}-fields.npz").open("xb") as handle:
        np.savez_compressed(handle, **fields)
    if rows_report:
        put(OUT / "nonfinite.json", dict(rows=rows_report,
                                       divergences=[r for r in rows_report if r["differs"]]))


def lifecycle():
    tc, torch, np, _, _, _ = boot()
    from GPU import bits
    from apa_ab1_interop import tview

    assert "TC_APA_SP" not in os.environ
    rng = np.random.default_rng(20261130)
    tr = trace_api()

    def make(heads, length):
        return tc.tensor(rng.standard_normal((2, heads, length, 128), dtype=np.float32), dtype="bfloat16")

    cache = tc.ApaDecodeSession(64, batch=2, heads=4, kv_heads=2, v_capacity=70, packed_capacity=75)
    q, k, v, kn, vn = make(4, 1), make(2, 63), make(2, 63), make(2, 1), make(2, 1)
    cache.seed_prefill(k, v)
    before = bits(cache.decode(q), torch)
    state = cache._state
    tr.ds1def_trace_start(2)
    try:
        expected_error(lambda: cache.append(kn, vn), "cudaMemcpy2DAsync", RuntimeError)
    finally:
        tr.ds1def_trace_stop()
    assert len(copy_events(tr)) == 2
    assert cache._state == state and np.array_equal(before, bits(cache.decode(q), torch))
    tr.ds1def_trace_start(0)
    try:
        cache.append(kn, vn)
        o = cache.decode(q)
    finally:
        tr.ds1def_trace_stop()
    assert len(copy_events(tr)) == 2 and tr.ds1def_trace_syncs() == 0
    assert cache.visible_rows == 64 and o.shape == q.shape
    tr.ds1def_trace_start(0)
    try:
        expected_error(lambda: cache.append(kn, vn), "append exceeds capacity")
    finally:
        tr.ds1def_trace_stop()
    assert tr.ds1def_trace_calls() == 0 and cache.visible_rows == 64
    state = cache._state
    cache._state = (*state[:1], state[1] + 1, state[2])
    expected_error(lambda: cache.decode(q), "stale append generation")
    cache._state = state
    cache._kv[1].mark_modified()
    expected_error(lambda: cache.decode(q), "stale storage binding or revision")
    assert torch.isfinite(tview(o)).all().item()
    put(OUT / "lifecycle.json", dict(failed_status="second cudaMemcpy2DAsync", before=63, after_retry=64,
                                    refused_overflow=True, stale_generation=True, stale_v_revision=True,
                                    steady_state_syncs=0, module=build_record()["module_sha256"]))


def model_setup(key):
    tc, torch, np, A, C, J = boot()
    name, value, *_ = key.split("/")
    model = MODEL[name]
    runner = J.Runner(model)
    assert "4070 SUPER" in torch.cuda.get_device_name(0)
    return tc, torch, np, A, C, J, runner, int(value)


def model_logits(step, key, role):
    tc, torch, np, _, C, J, runner, value = model_setup(key)
    from GPU import bits

    window = step == "quality" or len(key.split("/")[1]) < 3
    if window:
        start, n = C.T.DECODE_S0, C.T.DECODE_STEPS
        ids = C.window_ids(C.T.WIN8K, value)
    else:
        start, n = value, 104
        ids = C.corpus_ids()[:start + n + 1]
    kwargs = dict(seed_at=start) if role == "SESSION" else {}
    with torch.inference_mode():
        info, logits = J.decode_pass(runner, role, ids, S0=start, N=n, **kwargs)
    arr = bits(logits, torch)
    assert arr.dtype == np.uint16 and arr.shape == (n, runner.V) and np.any(arr != arr.flat[0])
    with (OUT / f"{arm()}-{role}-logits.npz").open("xb") as handle:
        np.savez_compressed(handle, logits=arr, token_ids=ids,
                            next_tokens=ids[start + 1:start + n + 1])
    put(OUT / f"{arm()}-{role}-logits.json", dict(role=role, module=build_record()["module_sha256"],
                                                start=start, steps=n, data=info,
                                                logits_sha256=hashlib.sha256(arr.tobytes()).hexdigest()))


def speed_or_copy(step, key, role):
    tc, torch, np, A, C, J, runner, start = model_setup(key)
    from DS1_GPU_RUNNER import CopyCensus
    from compact_timing import diagnostics

    warmup, steps, attn = 8, 64, 32
    stop = start + warmup + steps + attn
    ids = C.corpus_ids()[:stop + 1]
    gpu_ids = J.gpu_ids(ids)
    timing_start = diagnostics()
    with torch.inference_mode(), runner.session(role, stop, chunk_plan=runner.plan(start),
                                                 seed_at=start) as bridge:
        t0 = time.perf_counter()
        position = runner.prefill(bridge, gpu_ids, start, sample=False)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000

        def forward(row):
            hidden = runner.forward(bridge, gpu_ids, row, 1, position)
            runner.logits(hidden[:, -1]).argmax(-1)

        for row in range(start, start + warmup):
            forward(row)
        torch.cuda.synchronize()
        if step == "speed":
            t0 = time.perf_counter()
            for row in range(start + warmup, start + warmup + steps):
                forward(row)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000 / steps
            attention = []
            bridge.c.timing = True
            for row in range(start + warmup + steps, stop):
                bridge.c.events.clear()
                forward(row)
                torch.cuda.synchronize()
                assert bridge.c.events
                attention.append(sum(a.elapsed_time(b) for a, b in bridge.c.events))
            runner.sampler.sample("decode")
            record = dict(ms_per_token=ms, steps=steps, warmup=warmup, attention_ms=attention,
                          prefill_ms=prefill_ms, peak=runner.sampler.result(),
                          device=torch.cuda.get_device_name(0),
                          module=build_record()["module_sha256"],
                          token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                          diagnostics=dict(start=timing_start, end=diagnostics()))
            put(OUT / f"{role}-block.json", record)
            return 0

        audit = CopyCensus(tc, A).install()
        tr = trace_api()
        from apa_ab1_interop import info
        layout = []
        old_decode = getattr(tc._spo2, "_session_decode", None)
        launches = []

        def launch(q, k, v, codes, norms, rot, cb, span, diagnostics):
            launches.append(dict(span=span, pointers=[t.data_ptr() for t in (k, v, codes, norms)],
                                 pitches=[k.shape[2], v.shape[2], codes.shape[2], norms.shape[2]]))
            return old_decode(q, k, v, codes, norms, rot, cb, span, diagnostics)

        if role == "SESSION":
            tc._spo2._session_decode = launch
        try:
            for i, layer in enumerate(bridge.layers):
                if isinstance(layer, A.SessionLayer):
                    tensors = (*layer.session._kv, *layer.session._workspace)
                    names = ("K", "V", "codes", "norms")
                elif isinstance(layer, A.FlashLayer):
                    tensors, names = (layer.K, layer.V), ("K", "V")
                else:
                    tensors, names = (layer.Kt, layer.Vt, layer.w.codes, layer.w.scales), ("K", "V", "codes", "norms")
                cache = []
                for name, tensor in zip(names, tensors, strict=True):
                    if isinstance(tensor, tc.Tensor):
                        props = info(tensor)
                        base, size, dtype = props["base"], props["storage_nbytes"], tensor.dtype
                    else:
                        base, size = tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes()
                        dtype = str(tensor.dtype)
                    spec = dict(name=name, base=base, bytes=size, shape=list(tensor.shape), dtype=dtype)
                    audit.caches[base] = (f"{i}/{name}", tensor.shape, size)
                    cache.append(spec)
                layout.append(dict(layer=i, route=type(layer).__name__, caches=cache,
                                   seed_bytes=getattr(layer, "seed_bytes", 0)))
            assert len(layout) == runner.cfg.num_hidden_layers
            records = []
            for position_id in range(start + warmup, start + warmup + steps):
                audit.rows.clear()
                launches.clear()
                audit.active = True
                tr.ds1def_trace_start(0)
                try:
                    with audit.torch_mode():
                        forward(position_id)
                finally:
                    tr.ds1def_trace_stop()
                    audit.active = False
                copies = copy_events(tr)
                torch.cuda.synchronize()
                old_bytes = {str(row["layer"]): 0 for row in layout}
                for row in audit.rows:
                    old_bytes[row["cache"].split("/")[0]] += row["bytes"]
                for event in copies:
                    for row in layout:
                        for buf in row["caches"]:
                            if buf["base"] <= event["src"] < buf["base"] + buf["bytes"]:
                                old_bytes[str(row["layer"])] += event["width"] * event["height"]
                n_writes = []
                if role == "SESSION":
                    assert len(launches) == len(layout) - 1
                    for launch_row, layer in zip(launches, layout[1:], strict=True):
                        assert launch_row["span"] == position_id + 1
                        for desc, pre in zip(layer["caches"][:2], ("K", "V"), strict=True):
                            assert desc["name"] == pre
                            width = bridge.c.D * 2
                            matches = [e for e in copies if e["dst"] == desc["base"] + position_id * width
                                       and e["width"] == width and e["height"] == bridge.c.KVH
                                       and e["dst_pitch"] == desc["shape"][2] * width]
                            assert len(matches) == 1
                            n_writes.append(matches[0])
                records.append(dict(position=position_id, prefix_bytes=old_bytes, native_copies=copies,
                                    new_row_writes=n_writes, launches=list(launches),
                                    allocations=tr.ds1def_trace_allocations(), observations=list(audit.rows)))
        finally:
            if role == "SESSION":
                tc._spo2._session_decode = old_decode
            audit.restore()
    prefix = sum(sum(row["prefix_bytes"].values()) for row in records)
    owned_ptrs_match = all(
        launch_row["pointers"] == [buf["base"] for buf in layer["caches"]]
        for row in records for launch_row, layer in zip(row["launches"], layout[1:])
    )
    if role == "SESSION":
        ok = prefix == 0 and owned_ptrs_match and all(row["seed_bytes"] > 0 for row in layout[1:])
    else:
        ok = prefix > 0 and all(r["prefix_bytes"]["0"] == 0 for r in records)
    put(OUT / f"{role}-copy.json", dict(records=records, layout=layout, prefix_bytes=prefix,
                                       owned_ptrs_match=owned_ptrs_match, pass_copy=ok,
                                       module=build_record()["module_sha256"]))
    return 0 if ok else (1 if role == "SESSION" and prefix > 0 else 2)
