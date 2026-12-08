"""Capture matched B/P calls for the retained EB3 and SPQ1 routes."""
import os

from port_runtime import OUT, arm, boot, build_record, put
from session_gpu import DISTINCT, FIELDS, GEOMETRIES


# Project-Tensor DS1 A4 (2026) and IEEE 754 (1985) supply full-width views.
# Round 2 executes the same public compact/pitched entry in both exports.
def capture(shard):
    tc, torch, np, _, _, _ = boot()
    from DS1_GPU_RUNNER import bits
    from apa_ab1_interop import tview

    assert os.environ["TC_APA_SP"] == "1"
    native = tc._spo2
    fields = {}

    def save(path, tensor, *, varied=False):
        value = bits(tensor, torch)
        assert value.size and value.dtype.kind in "uib", (path, value.dtype)
        if varied and value.size > 1:
            assert np.any(value != value.flat[0]), path
        fields[path] = value

    def inputs(batch, heads, kv, span, width=128, dtype="bfloat16"):
        rng = np.random.default_rng(20261130 + heads + span)
        key = rng.standard_normal((batch, kv, span, width), dtype=np.float32)
        val = rng.standard_normal(key.shape, dtype=np.float32)
        query = rng.standard_normal((batch, heads, 1, width), dtype=np.float32) * 4
        return key, val, tc.tensor(query, dtype=dtype)

    def padded(source, capacity):
        rows = source.shape[2]
        return tc.tensor(np.pad(source, ((0, 0), (0, 0), (0, capacity - rows), (0, 0)),
                                constant_values=np.nan), dtype="bfloat16")

    def eb3(tag, entry, q, k, v, workspace, options):
        for carry, extra in (("default", {}), ("row", {"carry": "row"})):
            arrays = entry(q, k, v, workspace, 128**-.5, 8.1,
                           diagnostics=True, poison=True, **extra, **options)[:5]
            for name, tensor in zip(FIELDS, arrays, strict=True):
                save(f"{tag}/eb3/{carry}/{name}", tensor, varied=name == "out")
        save(f"{tag}/eb3/normal", entry(q, k, v, workspace, 128**-.5, 8.1, **options), varied=True)
        assert np.array_equal(fields[f"{tag}/eb3/default/out"], fields[f"{tag}/eb3/normal"])

    if shard == "01":
        for b, h, kv, s in GEOMETRIES:
            kh, vh, q = inputs(b, h, kv, s)
            k, v = padded(kh, s), padded(vh, s)
            w = tc.ApaSpq1Workspace(k, s + 17, fmt="tq4")
            tag = f"B{b}_H{h}_KV{kv}_S{s}"
            for name, tensor in zip(("rotated", "norm"), native.packed_prepare(k, w.rotation, 0), strict=True):
                save(f"{tag}/prepare/{name}", tensor, varied=True)
            save(f"{tag}/pack/codes", w.codes, varied=True)
            save(f"{tag}/pack/norms", w.scales, varied=True)
            eb3(tag, tc.apa_eb3, q, k, v, w, {})
        for dtype in ("float32", "bfloat16"):
            for width in (64, 128):
                kh, _, _ = inputs(2, 4, 2, 65, width, dtype)
                k = tc.tensor(kh, dtype=dtype)
                for fmt in ("int4", "tq4"):
                    tag = f"{dtype}/D{width}/{fmt}"
                    w = tc.ApaSpq1Workspace(k, 67, fmt=fmt)
                    save(f"{tag}/pack/codes", w.codes, varied=True)
                    save(f"{tag}/pack/norms", w.scales, varied=True)
    else:
        geometries = [(*g, (9, 13, 17)) for g in GEOMETRIES] + DISTINCT if shard == "02" else DISTINCT
        for b, h, kv, s, extra in geometries:
            kh, vh, q = inputs(b, h, kv, s)
            kc, vc, pc = (s + n for n in extra)
            k, v = padded(kh, kc), padded(vh, vc)
            pitch = dict(k_row_stride=kc * 128)
            tag = f"B{b}_H{h}_KV{kv}_S{s}"
            seed = tc.tensor(np.ascontiguousarray(kh[:, :, :1]), dtype="bfloat16")
            w = tc.ApaSpq1Workspace(seed, pc, fmt="tq4")
            if shard == "02":
                options = dict(S=s, valid_rows=s, **pitch)
                for start in (0, s - 1):
                    prepared = native.packed_prepare_pitched(k, w.rotation, start, **options)
                    for name, tensor in zip(("rotated", "norm"), prepared, strict=True):
                        save(f"{tag}/prepare/{start}/{name}", tensor, varied=True)
                rows = tc.tensor(np.ascontiguousarray(kh[:, :, 1:]), dtype="bfloat16")
                w.append_pitched(k, rows=rows, **options)
                eb3(tag, tc.apa_eb3_pitched, q, k, v, w, dict(v_row_stride=vc * 128, **options))
            else:
                for array in (k, v):
                    tview(array).fill_(float("nan"))
                tview(v)[:, :, :1].copy_(tview(tc.tensor(
                    np.ascontiguousarray(vh[:, :, :1]), dtype="bfloat16")))
                history = sorted(set(n for n in (63, 64, 65, 255, 256, 257, s - 1, s) if 1 < n <= s))
                start = 1
                for end in history:
                    rows = [tc.tensor(np.ascontiguousarray(a[:, :, start:end]), dtype="bfloat16")
                            for a in (kh, vh)]
                    w.append_pitched(k, rows=rows[0], v=v, v_rows=rows[1], S=end, valid_rows=end, **pitch)
                    assert w.valid_rows == end
                    for name, tensor in (("k", k), ("v", v), ("codes", w.codes), ("norms", w.scales)):
                        save(f"{tag}/append/{end}/{name}", tensor, varied=True)
                    start = end
    assert fields
    with (OUT / f"{arm()}-identity.npz").open("xb") as file:
        np.savez_compressed(file, **fields)
    put(OUT / f"{arm()}-identity.json", dict(shard=shard, fields=sorted(fields),
                                           module=build_record()["module_sha256"]))
