import numpy as np
import pytest
import torch

import tensor_cuda as tc


if tc._spo2 is None:
    pytest.skip("packed TensorCUDA build required", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("CUDA device required", allow_module_level=True)


@pytest.fixture(autouse=True)
def experimental_entries(monkeypatch):
    monkeypatch.setenv("TC_APA_SP", "1")


def cuda(array, dtype="bfloat16"):
    return tc.tensor(array, dtype=dtype, device="cuda")


def pad_rows(tensor, capacity, tail):
    prefix = tensor.numpy()
    shape = (*prefix.shape[:2], capacity, *prefix.shape[3:])
    padded = np.full(shape, tail, dtype=prefix.dtype)
    padded[:, :, :prefix.shape[2]] = prefix
    return cuda(padded, tensor.dtype)


# Prior art: Project-Tensor DS1PORT and REV2 w1 (2026), compact oracle and
# stride witnesses. DS1PORT-T1 adds a full-chunk case with distinct capacities.
@pytest.mark.parametrize(
    "B,H,KV,S,capacities",
    [
        pytest.param(1, 4, 2, 65, (70, 70, 70, 70, 70), id="w1-s65"),
        pytest.param(2, 8, 2, 600, (640, 640, 640, 640, 640), id="w1-s600"),
        pytest.param(2, 4, 1, 256, (768, 576, 448, 512, 640), id="distinct-full-chunk"),
    ],
)
def test_pitched_matches_compact(B, H, KV, S, capacities):
    D = 128
    k_cap, v_cap, vi_cap, vs_cap, codes_cap = capacities
    rng = np.random.default_rng(20261205)
    q = cuda(rng.standard_normal((B, H, 1, D)))
    k = rng.standard_normal((B, KV, S, D)).astype(np.float32)
    v = rng.standard_normal((B, KV, v_cap, D)).astype(np.float32)
    v[:, :, S:] = 3e4

    kc, vc = cuda(k), cuda(v[:, :, :S])
    k_backing = np.full((B, KV, k_cap, D), 3e4, dtype=np.float32)
    k_backing[:, :, :S] = -k
    kp, vp = cuda(k_backing), cuda(v)
    seed, rows = cuda(k[:, :, :1]), cuda(k[:, :, 1:])
    compact = tc.ApaSpq1Workspace(kc, S, fmt="tq4")
    pitched = tc.ApaSpq1Workspace(seed, codes_cap, fmt="tq4")
    k_tail = kp.numpy()[:, :, S:].tobytes()
    pitched.append_pitched(kp, rows=rows, S=S, valid_rows=S, k_row_stride=k_cap * D)

    assert pitched.codes.numpy()[:, :, :S].tobytes() == compact.codes.numpy().tobytes(), "append codes differ"
    assert pitched.scales.numpy()[:, :, :S].tobytes() == compact.scales.numpy().tobytes(), "append scales differ"
    assert kp.numpy()[:, :, :S].tobytes() == kc.numpy().tobytes(), "append K prefix differs"
    assert kp.numpy()[:, :, S:].tobytes() == k_tail, "append K tail changed"

    vic, vsc = tc.apa_eb2b_quantize(vc)
    vi, vs = pad_rows(vic, vi_cap, 0xA5), pad_rows(vsc, vs_cap, 3e4)
    pitch = dict(S=S, valid_rows=S, k_row_stride=k_cap * D, v_row_stride=v_cap * D)
    for carry in ("partition", "row"):
        c3 = tc.apa_eb3(q, kc, vc, compact, 0.125, 8.1, carry=carry)
        p3 = tc.apa_eb3_pitched(q, kp, vp, pitched, 0.125, 8.1, carry=carry, **pitch)
        assert p3.numpy().tobytes() == c3.numpy().tobytes(), f"EB3 {carry} bits differ"
        c4 = tc.apa_eb4(q, kc, vc, vic, vsc, compact, 0.125, 8.1, 0.05, carry=carry)
        p4 = tc.apa_eb4_pitched(
            q, kp, vp, vi, vs, pitched, 0.125, 8.1, 0.05, carry=carry,
            vi_row_stride=vi_cap * D, vs_row_stride=vs_cap, **pitch,
        )
        assert p4.numpy().tobytes() == c4.numpy().tobytes(), f"EB4 {carry} bits differ"


@pytest.mark.parametrize("refusal", ["valid_rows_omitted", "tq_false", "no_rows_positional"])
def test_pitched_append_refusal_preserves_buffers(refusal):
    S, capacity, D = 65, 70, 128
    rng = np.random.default_rng(20261205)
    data = rng.standard_normal((1, 2, capacity, D)).astype(np.float32)
    k, prefix, rows = cuda(data), cuda(data[:, :, :S - 1]), cuda(-data[:, :, S - 1:S])
    w = tc.ApaSpq1Workspace(prefix, capacity, fmt="tq4")
    buffers = k, w.codes, w.scales
    before = [(t.numpy().tobytes(), t.revision) for t in buffers]

    append = tc._spo2.packed_append_pitched
    args = k, w.codes, w.scales, w.rotation
    opts = dict(rows=rows, S=S, k_row_stride=capacity * D)
    if refusal == "valid_rows_omitted":
        with pytest.raises(RuntimeError) as error:
            append(*args, w.boundaries, S - 1, **opts)
        assert str(error.value) == f"packed workspace valid_rows=-1 must equal S={S}"
    elif refusal == "tq_false":
        with pytest.raises(RuntimeError) as error:
            append(*args, w.boundaries, S - 1, valid_rows=S, tq=False, **opts)
        assert str(error.value) == "apa_ds1: pitched append requires TQ4 bf16 D128"
    else:
        with pytest.raises(TypeError):
            append(*args, w.scales, w.boundaries, S - 1, True)

    assert [(t.numpy().tobytes(), t.revision) for t in buffers] == before
