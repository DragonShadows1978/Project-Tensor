"""Check default pool readings and repeated device refusals."""
# NVIDIA CUDA 11.2 (2020) cudaMallocAsync pool attributes, local checks. Unverified — lead to check.
import os

import pytest
import tensor_cuda as tc


@pytest.mark.parametrize("name", ["memory_stats", "reset_memory_high"])
def test_memory_api(name):
    fn = getattr(tc, name)
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "99":
        messages = []
        for _ in range(2):
            with pytest.raises(RuntimeError, match=name + ": cudaDeviceSynchronize") as exc:
                fn()
            messages.append(str(exc.value))
        assert messages[0] == messages[1]
    else:
        before = tc.memory_stats()
        if name == "reset_memory_high":
            assert fn() is None
        after = tc.memory_stats()
        assert before["device_total"] == after["device_total"] >= after["device_free"]
        for kind in ("used", "reserved"):
            assert after[f"pool_{kind}_high"] >= after[f"pool_{kind}_current"]
