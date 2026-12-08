"""Engine-owned fixed-capacity EB3 decode."""
import functools
import math
import numbers
import re
import struct
import threading

from . import Tensor, _spo2
from .quant import _tables


_MAX_INT = (1 << 31) - 1
_SCALE_F32 = bytes.fromhex("3db504f3")


def _device_index(device):
    if not isinstance(device, str) or not re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]{0,9}))?", device):
        raise ValueError("ApaDecodeSession: device must be cuda or cuda:<ordinal>")
    index = int(device.partition(":")[2] or "0")
    if index > _MAX_INT:
        raise ValueError("ApaDecodeSession: device must be cuda or cuda:<ordinal>")
    return index


@functools.lru_cache(maxsize=None)
def _device_tables(kv_heads, index):
    return tuple(_spo2._session_upload_table(t, index) for t in _tables(128, 4, kv_heads, True, "cpu"))


def _revisions(tensors):
    return tuple((tensor, tensor.revision) for tensor in tensors)


class ApaDecodeSession:
    """Own a BF16 D128 EB3 decode prefix on one CUDA device and its legacy stream."""

    __slots__ = ("_geometry", "_device", "_capacity", "_producer", "_kv",
                 "_workspace", "_tables", "_state")

    # FlashAttention KV cache (Dao, 2023), PagedAttention (Kwon et al., 2023),
    # Transformers StaticCache (year unverified), DS1 pitches (2026).
    # Taken: static append-in-place storage; ours: exact K/V and TQ4 ownership.
    def __init__(self, capacity, *, batch, heads, kv_heads, scale, device="cuda",
                 v_capacity=None, packed_capacity=None):
        if v_capacity is None:
            v_capacity = capacity
        if packed_capacity is None:
            packed_capacity = capacity
        sizes = (capacity, v_capacity, packed_capacity, batch, heads, kv_heads)
        if any(isinstance(n, bool) or not isinstance(n, numbers.Integral) for n in sizes):
            raise ValueError("ApaDecodeSession: capacity and geometry must be integers")
        capacity, v_capacity, packed_capacity, batch, heads, kv_heads = map(int, sizes)
        if min(capacity, v_capacity, packed_capacity, batch, heads, kv_heads) < 1:
            raise ValueError("ApaDecodeSession: capacity and geometry must be positive")
        if heads % kv_heads or not 2 <= heads // kv_heads <= 8:
            raise ValueError("ApaDecodeSession: requires 2 <= H/KVH <= 8 and divisible heads")
        visible_capacity = min(capacity, v_capacity, packed_capacity)
        if (max(capacity, v_capacity, packed_capacity) > _MAX_INT
                or batch * heads > _MAX_INT // 4
                or visible_capacity > _MAX_INT - 2047
                or batch * kv_heads * visible_capacity > _MAX_INT):
            raise ValueError("ApaDecodeSession: capacity or geometry exceeds native range")
        index = _device_index(device)
        try:
            scale_bits = struct.pack("!f", scale)
        except (TypeError, ValueError, OverflowError, struct.error):
            scale_bits = None
        if scale_bits != _SCALE_F32:
            raise ValueError("ApaDecodeSession: scale must be float32(1/sqrt(128))")
        if _spo2 is None or not hasattr(_spo2, "_session_decode"):
            raise RuntimeError("ApaDecodeSession: requires a packed EB3 build")
        _spo2._session_require_device(index)

        self._producer = threading.current_thread()
        self._geometry = batch, heads, kv_heads
        self._device = f"cuda:{index}"
        self._capacity = visible_capacity
        allocate = _spo2._session_allocate
        self._kv = (allocate((batch, kv_heads, capacity, 128), "bfloat16", index),
                    allocate((batch, kv_heads, v_capacity, 128), "bfloat16", index))
        self._workspace = (allocate((batch, kv_heads, packed_capacity, 64), "uint8", index),
                           allocate((batch, kv_heads, packed_capacity), "float32", index))
        self._tables = _device_tables(kv_heads, index)
        self._publish(0, 0)

    @property
    def visible_capacity(self):
        return self._capacity

    @property
    def visible_rows(self):
        return self._state[0]

    def __reduce_ex__(self, protocol):
        raise TypeError("ApaDecodeSession: sessions cannot be copied or serialized")

    # Project-Tensor P1-S3 (2026), PyTorch version counters (Paszke et al., 2019).
    # Taken: source/revision binding; ours: publish K/V and packed state together.
    def _publish(self, visible, generation):
        bindings = _revisions((*self._kv, *self._workspace, *self._tables))
        self._state = (visible, generation, bindings)

    def _check_owner(self):
        if threading.current_thread() is not self._producer:
            raise RuntimeError("ApaDecodeSession: requires the creating producer thread")

    def _check_binding(self):
        _, _, revisions = self._state
        tensors = (*self._kv, *self._workspace, *self._tables)
        if len(tensors) != len(revisions) or any(
                tensor is not source or tensor.revision != revision
                for tensor, (source, revision) in zip(tensors, revisions)):
            raise ValueError("ApaDecodeSession: stale storage binding or revision")

    def _check_operands(self, operands, heads, *, query=False):
        batch = self._geometry[0]
        if any(not isinstance(x, Tensor) for x in operands):
            raise TypeError("ApaDecodeSession: operands must be TensorCUDA tensors")
        shapes = [x.shape for x in operands]
        if any(len(s) != 4 or (s[0], s[1], s[3]) != (batch, heads, 128) for s in shapes):
            raise ValueError("ApaDecodeSession: operand geometry mismatch")
        if query and shapes[0][2] != 1:
            raise ValueError("ApaDecodeSession: decode requires L=1")
        if not query and (shapes[0][2] < 1 or shapes[0][2] != shapes[1][2]):
            raise ValueError("ApaDecodeSession: K/V row counts must match and be positive")
        if any(x.dtype != "bfloat16" for x in operands):
            raise ValueError("ApaDecodeSession: operands must be bfloat16")
        if any(x.device != self._device for x in operands):
            raise ValueError("ApaDecodeSession: operands must be on the session CUDA device")
        return shapes[0][2]

    def _append(self, k, v, *, seed):
        self._check_owner()
        start, generation, _ = self._state
        if seed and start:
            raise ValueError("ApaDecodeSession: already seeded")
        if not seed and not start:
            raise ValueError("ApaDecodeSession: seed_prefill must succeed first")
        rows = self._check_operands((k, v), self._geometry[2])
        if rows > self.visible_capacity - start:
            raise ValueError("ApaDecodeSession: append exceeds capacity")
        self._check_binding()
        for src in (k, v):
            src_begin = src.data_ptr()
            src_end = src_begin + math.prod(src.shape) * 2
            for dst in self._kv:
                dst_begin = dst.data_ptr()
                if src_begin < dst_begin + math.prod(dst.shape) * 2 and dst_begin < src_end:
                    raise ValueError("ApaDecodeSession: append source overlaps cache storage")
        rotation, _, boundaries = self._tables
        _spo2._session_append(*self._kv, *self._workspace, rotation, boundaries, start, k, v)
        self._publish(start + rows, generation + 1)

    def seed_prefill(self, k, v):
        """Commit the initial compact post-RoPE K/V prefix."""
        self._append(k, v, seed=True)

    def append(self, k_new, v_new):
        """Commit the next compact post-RoPE K/V rows."""
        self._append(k_new, v_new, seed=False)

    def _decode(self, q, *, diagnostics):
        self._check_owner()
        if not self.visible_rows:
            raise ValueError("ApaDecodeSession: seed_prefill must succeed first")
        self._check_operands((q,), self._geometry[1], query=True)
        self._check_binding()
        if q.data_ptr() % 8:
            raise ValueError("ApaDecodeSession: query must be 8-byte aligned")
        rotation, codebook, _ = self._tables
        return _spo2._session_decode(q, *self._kv, *self._workspace, rotation, codebook,
                                     self.visible_rows, diagnostics)

    def decode(self, q):
        """Decode a single query row per head over the committed prefix."""
        return self._decode(q, diagnostics=False)
