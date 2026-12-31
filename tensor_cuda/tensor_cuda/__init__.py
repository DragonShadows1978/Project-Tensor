"""Project Tensor — standalone CUDA tensor library (no PyTorch, no CuPy).

Phase 1 (the core engine) exposes a NumPy-friendly Tensor with reverse-mode
autograd backed entirely by hand-written CUDA kernels + cuBLAS. The C++ does the
work; this module is the thin Python ergonomics layer (factory helpers, dtype
plumbing, no_grad). See ROADMAP.md for the layers still being ported.
"""

from __future__ import annotations

import atexit
import contextlib
from collections.abc import Mapping
import operator
import sys

import numpy as np

try:
    from . import _tensor_cuda as _C
except ImportError:  # pragma: no cover
    import _tensor_cuda as _C  # fallback when the .so sits on PYTHONPATH

Tensor = _C.Tensor
attach_vjp = _C.attach_vjp
ApaInt4Workspace = _C.ApaInt4Workspace

_NP_DTYPE = {
    "float32": np.float32,
    "float16": np.float16,
    "int64": np.int64,
    "bool": np.bool_,
    "uint8": np.uint8,
}

# bfloat16 has no NumPy equivalent: build the host array as fp32 and cast the
# device tensor to bf16 afterward. Listing it here so callers passing
# dtype="bfloat16" no longer fall through _NP_DTYPE.get(..., np.float32) and get
# a SILENT fp32 downcast (which corrupts bf16 constants for OLMoE/Qwen-class
# models). dtype_from_string in the C++ already supports "bfloat16".
_DEVICE_CAST_DTYPE = {"bfloat16"}


def _np_dtype(dtype, name=False):
    """ENG2 F1: the host NumPy dtype for a supported dtype string (name=True: the string itself, after the str check
    only, for the callers' _DEVICE_CAST_DTYPE test). Anything else raises TypeError naming the supported dtypes,
    instead of the old silent float32 fallback (`_NP_DTYPE.get(dtype, np.float32)`): an unsupported string
    ("float64", "double", "int32", a typo) or any non-string -- ENG2-A1 (REV1 E2R-F01): checked with isinstance
    BEFORE any set/dict membership test, since membership compares hash and ==, so collections.UserString("float32")
    passed it. Prior art: NumPy's np.dtype("float99") TypeError, PyTorch's unknown-dtype refusal (unverified -- lead
    to check); TX3-F1's strict lookup (this repo), not adopted. Ours: the message, the list, the str-first order."""
    if isinstance(dtype, str) and (name or dtype in _NP_DTYPE):
        return dtype if name else _NP_DTYPE[dtype]
    # A non-string never reaches `in`/`[]` above (short-circuit), so no __eq__/__hash__ of the caller's object runs.
    supported = ", ".join([*_NP_DTYPE, *sorted(_DEVICE_CAST_DTYPE)])
    raise TypeError(f"unsupported dtype {dtype!r}; supported dtypes: {supported}")


def _tensor_from_device_cast(arr, device, dtype, requires_grad):
    # Prior art: PyTorch (Paszke et al., 2019) constructs leaf tensors at the
    # requested dtype; NVIDIA CUDA (2020) defines the bf16 conversion. Here
    # the existing device cast prepares storage before enabling gradients.
    result = _C.tensor(arr, device, False).astype(dtype).detach()
    result.requires_grad = requires_grad
    return result


def tensor(data, *, device="cuda", dtype="float32", requires_grad=False):
    """Create a Tensor from array-like data."""
    if _np_dtype(dtype, name=True) in _DEVICE_CAST_DTYPE:  # ENG2-A1 (E2R-F01): a non-string is refused first
        arr = np.ascontiguousarray(np.asarray(data, dtype=np.float32))
        return _tensor_from_device_cast(arr, device, dtype, requires_grad)
    arr = np.asarray(data, dtype=_np_dtype(dtype))  # ENG2 F1: refuses before any allocation
    arr = np.ascontiguousarray(arr)
    return _C.tensor(arr, device, requires_grad)


def _factory(np_fn):
    def make(*shape, device="cuda", dtype="float32", requires_grad=False):
        if _np_dtype(dtype, name=True) in _DEVICE_CAST_DTYPE:  # ENG2-A2 (REV2 E2R2-F01): before any shape handling
            shape = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            arr = np.ascontiguousarray(np_fn(shape).astype(np.float32))
            return _tensor_from_device_cast(arr, device, dtype, requires_grad)
        # ENG2-A2: every other dtype gets F1's check on the next line, also before the shape (a caller's list) is read.
        np_dtype = _np_dtype(dtype)  # ENG2 F1: refuses before np_fn allocates (or draws random numbers)
        # ENG2-A2 (E2R2-F01) prior art: validate-arguments-before-side-effects (no specific source known to me).
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        arr = np_fn(shape).astype(np_dtype)
        return _C.tensor(np.ascontiguousarray(arr), device, requires_grad)
    return make


zeros = _factory(np.zeros)
ones = _factory(np.ones)
randn = _factory(lambda s: np.random.randn(*s))
rand = _factory(lambda s: np.random.rand(*s))


def from_numpy(arr, *, device="cuda", requires_grad=False):
    return _C.tensor(np.ascontiguousarray(arr), device, requires_grad)


# P1T-M1 (Project-Voice T1): DLPack import. Prior art: the Python array API
# standard's from_dlpack (Consortium for Python Data API Standards, 2021-2023)
# and the PyTorch/CuPy importers' owner keepalive (the imported tensor keeps the
# producer's DLPack manager alive and calls its deleter when it dies); the
# versioned-then-legacy retry mirrors torch.utils.dlpack.from_dlpack. Ours: the
# TensorCUDA wiring (bindings.cpp, kernels.cu Storage).
_DLPACK_MAX_VERSION = (1, 3)   # the vendored dlpack.h (include/dlpack/dlpack.h)
_DLPACK_LEGACY_STREAM = 1      # DLPack int for the CUDA legacy default stream
_KDL_CUDA = 2


def from_dlpack(obj):
    """Zero-copy import of any DLPack CUDA producer (or a bare DLPack capsule).

    For an object with ``__dlpack__`` this calls
    ``obj.__dlpack__(stream=1, max_version=(1, 3))`` (retrying without
    ``max_version`` for a producer that predates it). ``stream=1`` names the
    consumer stream, TensorCUDA's legacy default stream, so the producer orders
    that stream after its own pending work before handing the capsule over.
    A bare capsule carries no stream information: the caller must already have
    ordered the producer's work.

    The result aliases the producer's memory (``data_ptr()`` is the producer's
    element 0) and keeps the producer's DLPack manager alive. When the last
    TensorCUDA reference to that memory dies, TensorCUDA first drains its own
    stream on the memory's device (switching to that device if another one is
    current, then restoring the caller's device), so no queued TensorCUDA
    kernel can still touch the memory, and then calls the producer's deleter
    with the GIL held. If that drain fails (a broken CUDA context), or the
    last reference dies while the interpreter is finalizing, the deleter is
    deliberately NOT called: the manager is leaked rather than risk a
    use-after-free or a GIL acquisition during shutdown (P1T-FIX1 F04/F05).
    Interpreter exit (P1T-FIX2 N5, P1T-FIX3 V3-01): an atexit hook stops
    admitting such releases and waits, GIL released and with NO time bound,
    until every release already admitted has finished (a release normally
    takes microseconds); ``_DLPACK_SHUTDOWN_WAIT_S`` is only the delay before
    the first stderr diagnostic, and another follows each time the time waited
    doubles (P1T-FIX7: whatever that knob holds, an unusable value or none at
    all, the close and the wait still happen; see ``_dlpack_shutdown_hook``). So a producer deleter that never returns makes interpreter exit
    wait for it (Ctrl-C does not interrupt that wait; SIGTERM / SIGKILL end the
    process). Every release that starts after the hook leaks (counted) without
    touching the GIL. A producer deleter that raises a C++ exception is
    contained and counted (P1T-FIX2 N4).
    The memory is never returned to TensorCUDA's pool and never
    ``cudaFree``-d by TensorCUDA.

    Refused with ``RuntimeError`` (P1T-FIX4 V4-03), before the capsule is
    consumed: the current-device query ``cudaGetDevice`` fails (for example no
    usable CUDA device); the producer keeps ownership.
    Refused with ``BufferError``, never converted: non-CUDA devices (CPU
    included), another CUDA device than TensorCUDA's, non-contiguous strides
    (a size-1 dimension may carry any stride), read-only tensors, and dtypes
    with no exact TensorCUDA match (supported: float32, float16, bfloat16,
    int64, uint8, bool). Refused with ``ValueError``: an element count, byte
    size, ``byte_offset`` + size or address range that overflows 64-bit
    arithmetic (P1T-FIX1 F03), counting every nonzero extent also when another
    extent is 0 (P1T-FIX2 N2: ``[0, 2**62, 4]`` is refused, not an empty
    tensor); ``TypeError``: anything that is neither a DLPack
    producer nor a capsule (``None`` included). The result has
    ``requires_grad=False``. If anything outside TensorCUDA later writes into
    it in place, call ``mark_modified()`` (see ``Tensor.__dlpack__``).
    """
    if not hasattr(obj, "__dlpack__"):
        return _C._from_dlpack_capsule(obj)   # bare capsule (TypeError otherwise)
    dev = getattr(obj, "__dlpack_device__", None)
    if dev is not None:
        dev_type, dev_id = dev()
        if int(dev_type) != _KDL_CUDA:
            raise BufferError(
                f"from_dlpack: only CUDA device memory (kDLCUDA = 2) can be "
                f"imported; the producer reports device ({int(dev_type)}, "
                f"{int(dev_id)})" + (" (CPU)" if int(dev_type) == 1 else ""))
    try:
        cap = obj.__dlpack__(stream=_DLPACK_LEGACY_STREAM,
                             max_version=_DLPACK_MAX_VERSION)
    except TypeError:
        cap = obj.__dlpack__(stream=_DLPACK_LEGACY_STREAM)
    return _C._from_dlpack_capsule(cap)


def empty(*shape, dtype="float32", device="cuda"):
    """Uninitialized tensor allocated on the device by the engine's allocator.

    Amendment 1 (P1T-M1): binds ``NDArray::empty`` with no host round-trip and
    no fill, so the CONTENTS ARE UNINITIALIZED (whatever the allocator hands
    back). Shape conventions match ``zeros``: ``empty(2, 3)``,
    ``empty((2, 3))`` or ``empty([2, 3])``; ``empty()`` is 0-d. Returns a
    Tensor with ``requires_grad=False``. Unlike ``zeros``, an unknown dtype
    string raises instead of falling back to float32. More than 8 dimensions
    (TensorCUDA's maximum rank), a negative extent, or an element count or
    byte size that overflows 64-bit arithmetic raises ``ValueError`` before
    anything is allocated (P1T-FIX1 F03). Every nonzero extent counts, also
    when another extent is 0 (P1T-FIX2 N2): the product of the extents with
    zeros counted as 1, times the element size, must fit in int64, so
    ``empty(0, 2**62, 4)`` raises while ``empty(0, 2**60)`` is an empty tensor
    (NumPy's rule).

    Device (P1T-FIX4): a CUDA tensor is allocated on the CURRENT CUDA device and
    labeled with it (``cudaGetDevice``, checked: ``RuntimeError`` if it fails);
    ``device="cuda:N"`` must name the current device (``ValueError``
    otherwise: TensorCUDA does not switch devices to allocate).
    """
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return _C.empty([operator.index(s) for s in shape], dtype, device)


# P1T-FIX2 (N5): interpreter-exit coordination for DLPack import releases that
# need the GIL (bindings.cpp, ImportReleaseLifecycle). CPython runs atexit
# callbacks before it marks the runtime finalizing (v3.12.3 pylifecycle.c,
# Py_FinalizeEx: _PyAtExit_Call at line 1815, _PyRuntimeState_SetFinalizing at
# 1833), so this hook closes admission while taking the GIL is still safe and
# waits for the releases already admitted.
# P1T-FIX3 (round-3 review V3-01): that wait has NO bound any more; FIX2's
# bounded return let finalization start while an admitted deleter was still
# running, and the process aborted when the deleter re-took the GIL. Knob: the
# time waited, in seconds, before the first stderr diagnostic (a release
# normally finishes in microseconds, so this only fires for a producer deleter
# that blocks); later diagnostics are written each time the time waited has
# doubled. Prior art: CPython's own threading._shutdown (joins non-daemon
# threads before finalizing, with no bound), the same "stop admitting, then wait
# for what already started" order; RCU-style grace periods (an unbounded wait
# for pre-existing readers) and the kernel's repeated stall warnings. Ours:
# applying them to the DLPack release at the atexit boundary.
# P1T-FIX7 (round-7 review V7-01): diagnostics only, and never able to stop the exit close-and-wait. The hook passes
# the knob as is to the native entry, which reads a float or an int (subclasses included) without calling any of its
# Python methods; anything else (None, a str, an object with __float__, an int beyond the double range) or a deleted
# knob uses the native default and the close and the wait still happen (stderr says the default was used). Initial
# value: that native default (bindings.cpp kDlpackShutdownDiagDefaultS), so the two cannot drift apart.
_DLPACK_SHUTDOWN_WAIT_S = _C._DLPACK_SHUTDOWN_DIAG_DEFAULT_S


def _dlpack_shutdown_hook():
    """atexit hook (P1T-FIX2 N5, P1T-FIX3 V3-01): close admission of GIL-taking
    DLPack import releases, then wait until every release admitted before that
    has finished. Interpreter finalization never starts while one is running.

    The wait has no bound. After ``_DLPACK_SHUTDOWN_WAIT_S`` seconds a line goes
    to stderr (how many are still running, seconds waited), and another each
    time the time waited doubles; the wait goes on. Consequence: a producer
    deleter that never returns makes interpreter exit wait forever. That is the
    producer's DLPack contract violation (a deleter must return), and waiting is
    the honest outcome: returning early would let CPython finalize under a
    running callback and abort the process (round-3 review V3-01, rc -6). Ctrl-C
    does not interrupt the wait; SIGTERM / SIGKILL still end the process.
    Releases that start after admission closed are deliberately leaked (no GIL
    is taken), as before.

    P1T-FIX7 (round-7 review V7-01, sweep (i)): diagnostic configuration never
    gates exit quiescence. The close is the hook's first call: the knob is read
    by a plain name load (a deleted knob is caught as NameError and passes None)
    and handed to the native entry as is, never converted here, so no float(),
    __float__ or OverflowError can run before the close (FIX2-FIX6 called
    float(knob): 1 << 4096 raised OverflowError, the close was skipped, and a
    finite deleter still running on another thread aborted the process at
    finalization). Everything else (the diagnostic lines, the recorded P1-T
    failures) is logged after the close, each line guarded. An exception that
    escapes the hook before its close (a Ctrl-C delivered at its first
    bytecode, where CPython 3.12 checks for pending signals) is handled by the
    native runner atexit actually calls, ``_C._dlpack_exit_hook_runner``: it
    closes and waits itself, logs the recorded failures nobody reported, and
    re-raises. Never raises, except a BaseException that arrived during it.
    P1T-FIX8 (round-8 review V8-02): a recorded P1-T CUDA failure is reported
    at exit even when its report cannot allocate. The native runner is the
    last reader: after this hook (returned or raised) and after the close and
    the wait, it writes, with C stdio, the records nobody raised and an R7
    report this hook raised but could not write, falling back to an
    allocation-free summary (count, first site, device, error name). This hook
    acknowledges with _C._dlpack_exit_report_written() that its lines are out.
    P1T-FIX7 (lead send-back L1): if locking the release lifecycle mutex
    fails (never observed), the close retries it, and that retry wait is
    diagnosed like the release wait (a stderr line after the knob's delay,
    then each time the retrying time doubles; _dlpack_release_stats()
    shutdown_lock_retries / shutdown_lock_diagnostics). No exit wait is
    silent.
    Prior art: CPython's atexit (a callback's exception is printed, the rest
    still run) and Python's try / finally; see bindings.cpp.
    """
    C = _C
    try:
        knob = _DLPACK_SHUTDOWN_WAIT_S
        missing = False
    except NameError:
        knob, missing = None, True
    result = hook_error = None
    try:
        result = C._dlpack_begin_shutdown(knob)    # V7-01: closes and waits for ANY knob object
    except Exception as e:  # noqa: BLE001  (raised only after the close and the wait: building the result failed)
        hook_error = e
    lines = []
    if hook_error is not None:
        lines.append(f"tensor_cuda: DLPack exit hook: admission was closed and the wait finished, then building its "
                     f"result failed ({type(hook_error).__name__}: {hook_error})")
    if result is not None:
        if result["first_diag_default_used"] and (missing or knob is not None):
            kind = type(knob)
            what = ("was deleted" if missing else "holds an int beyond the range of a C double"
                    if issubclass(kind, int) else f"holds a {kind.__name__} (not a float or an int)")
            lines.append(f"tensor_cuda: _DLPACK_SHUTDOWN_WAIT_S {what}; the exit wait used the default "
                         f"first-diagnostic delay of {result['first_diag_s']:g} s (the close and the wait are never "
                         f"affected)")
        if result["timed_out"]:
            lines.append(f"tensor_cuda: the DLPack release(s) admitted before exit finished after "
                         f"{result['waited_us'] / 1e6:.1f} s; interpreter exit continues")
    # P1T-FIX6 (FIX5 residual R7): a CUDA failure recorded on a P1-T path that could not raise, and not raised by a
    # synchronize() since, is logged here (an exception from an atexit callback has no handler). P1T-FIX7: attempted
    # whatever the close returned or raised (FIX6 skipped it when the close step raised).
    try:
        C._dlpack_raise_unraisable()
    except RuntimeError as e:
        lines.append(f"{e} (logged by tensor_cuda's interpreter-exit hook)")
    except Exception as e:  # noqa: BLE001  (MemoryError: the record stays; the native runner writes it, P1T-FIX8)
        lines.append(f"tensor_cuda: at exit, the recorded P1-T CUDA failures could not be reported "
                     f"({type(e).__name__}: {e})")
    written = True
    for line in lines:
        try:
            sys.stderr.write(line + "\n")
            sys.stderr.flush()
        except Exception:  # noqa: BLE001  (stderr may already be closed at exit)
            written = False
    if written:
        # P1T-FIX8 (V8-02): every line is out, including the R7 report raised here; the native runner, the last
        # reader at exit, then does not write that report's allocation-free summary again.
        try:
            C._dlpack_exit_report_written()
        except Exception:  # noqa: BLE001  (a _C without it: the runner writes the summary, a harmless repeat)
            pass


# P1T-FIX7 (V7-01): registered through the native runner: atexit calls _C._dlpack_exit_hook_runner(hook), which calls
# the hook and, only if the hook raised before closing (a Ctrl-C delivered at its first bytecode), closes and waits
# itself. To remove it: atexit.unregister(tensor_cuda._C._dlpack_exit_hook_runner).
atexit.register(_C._dlpack_exit_hook_runner, _dlpack_shutdown_hook)


def matmul(a, b, alpha=1.0, trans_b=False):
    # trans_b reads b as (..., N, K) row-major via cuBLAS OP_T — no transpose
    # copy. alpha is applied in the fp32 accumulator before the 16-bit store.
    return _C.matmul(a, b, alpha, trans_b)


def causal_softmax(scores):
    """Fused bottom-right causal softmax over (..., L, S) scores, S >= L.
    Inference-only (backward raises). Equivalent to adding the -1e4 causal
    bias then softmax, with masked entries exactly zero."""
    return _C.causal_softmax(scores)


def fused_sdpa_noncausal(q, k, v, scale):
    """Streaming non-causal SDPA for matching ``[B,H,L,D]`` tensors.

    Inference-only primitive used by ``functional.scaled_dot_product_attention``
    for HY3D-sized unmasked attention. It keeps only per-row online-softmax
    state and never materializes an ``Lq x Lk`` score matrix.
    """
    return _C.fused_sdpa_noncausal(q, k, v, float(scale))


def apa_int4_sdpa_noncausal(q, k, v, scale, zthr, refine_all=False):
    """Fused non-causal APA attention with packed symmetric INT4 bulk K.

    Inference-only, opt-in (EXP-APA-2). ``[B,H,L,D]`` q/k/v, same fp16/fp32
    dtype, even ``D <= 128``. Bulk scores come from an in-kernel packed-INT4
    K (symmetric-7 grid, one group per key vector — the EXP-APA-1
    convention); keys with ``|bulk| >= mean + zthr*std`` are rescored at
    full precision; the rest keep their bulk score (nothing is dropped) and
    the softmax denominator is exact over all keys, V full precision.
    ``refine_all=True`` (the r >= 1.0 case) skips the bulk pass entirely and
    is exact streaming SDPA. No ``Lq x Lk`` tensor is ever materialized.
    """
    return _C.apa_int4_sdpa_noncausal(q, k, v, float(scale), float(zthr),
                                      bool(refine_all))


def apa_refine_stats(reset=False):
    """EXP-APA-4 (K2) realized-refine-fraction counters.

    Returns ``(refined_pairs, total_pairs)`` accumulated by the Q-tile APA
    kernel (r < 1) across calls since the last reset, when ``TC_APA_FRAC=1``
    was set for those calls; both are 0 if the instrumentation never engaged.
    ``reset=True`` clears both counters after reading. Realized refine
    fraction = refined / total. The legacy streaming path (TC_ATTN_QTILE=0)
    is the frozen EXP-APA-2 instrument and is not instrumented.
    """
    return _C.apa_refine_stats(bool(reset))


def dda_raycast(grid_u8, origins_f32, directions_f32, max_steps):
    """First-hit voxel DDA over a resident 3D uint8 grid.

    Returns ``(hit_u8, material_u8, voxel_i64, face_axis_i64,
    face_sign_i64, distance_f32)`` with one output row per input ray.
    The operation is non-differentiable and all outputs are detached.
    """
    return _C.dda_raycast(
        grid_u8, origins_f32, directions_f32, max_steps
    )


def raster_winner_scatter_min(
    pixel_indices_i64,
    depth_keys_i64,
    face_ids_i64,
    pixel_count,
    *,
    threads=256,
):
    """Deterministic duplicate-aware winner scatter-min.

    Returns ``(winner_depth_i64, winner_face_i64)`` of length ``pixel_count``.
    Winner order is signed-int32 depth followed by lower positive one-based
    face ID.  Packed uint64 keys stay internal; background is
    ``(INT32_MAX, 0)``.  Detached, CUDA-only, and order-independent.
    """
    return _C.raster_winner_scatter_min(
        pixel_indices_i64,
        depth_keys_i64,
        face_ids_i64,
        pixel_count,
        threads,
    )


def raster_triangle_winners(
    clip_positions_f32,
    faces_i64,
    height,
    width,
    *,
    face_threads=256,
):
    """Raster-produce deterministic depth/face winners from clip triangles.

    Returns ``(winner_depth_i64[H,W], winner_face_i64[H,W])``.  Coverage is
    the frozen exact barycentric conjunction for both windings, without an
    epsilon or culling.  ``face_threads`` changes launch shape only.
    """
    return _C.raster_triangle_winners(
        clip_positions_f32, faces_i64, height, width, face_threads
    )


def raster_winner_resolve(
    clip_positions_f32,
    faces_i64,
    winner_face_i64,
    *,
    pixel_threads=256,
):
    """Resolve one won pixel per thread from the frozen fp32 operation order.

    Returns ``(resolved_depth_i64[H,W], barycentric_f32[H,W,3])`` and writes
    ``(INT32_MAX, [0,0,0])`` for background pixels.
    """
    return _C.raster_winner_resolve(
        clip_positions_f32, faces_i64, winner_face_i64, pixel_threads
    )


def rasterize_clip(
    clip_positions_f32,
    faces_i64,
    height,
    width,
    *,
    face_threads=256,
    pixel_threads=256,
):
    """Two-pass deterministic clip rasterizer.

    Returns ``(face_ids_i64, barycentric_f32, depth_keys_i64)`` in the same
    field order as the frozen paint oracle.  Winner selection uses internal
    packed-key atomic minimum; attributes are recomputed after selection.
    """
    return _C.rasterize_clip(
        clip_positions_f32,
        faces_i64,
        height,
        width,
        face_threads,
        pixel_threads,
    )


def bake_back_project(
    atlas_positions_h_f32,
    view_f32,
    view_depth_f32,
    view_reliable_u8,
    view_cosine_f32,
    world_to_camera_f32,
    image_projection_f32,
    depth_threshold,
    *,
    threads=256,
):
    """Project atlas samples into one square view and bilinearly gather it.

    Returns ``(valid_u8[N], colors_f32[N,C], cosine_f32[N],
    depth_delta_f32[N])``.  Projection and four-tap interpolation preserve the
    frozen paint oracle's fp32 operation order.  Invalid color/cosine rows are
    zero; depth deltas remain reported for visibility diagnostics.
    """
    return _C.bake_back_project(
        atlas_positions_h_f32,
        view_f32,
        view_depth_f32,
        view_reliable_u8,
        view_cosine_f32,
        world_to_camera_f32,
        image_projection_f32,
        float(depth_threshold),
        threads,
    )


def bake_cosine_blend(
    view_colors_f32,
    view_cosine_f32,
    view_valid_u8,
    view_weights_f32,
    view_enabled_u8,
    *,
    threads=256,
):
    """Blend per-view atlas samples in frozen dimension-0 order.

    Returns ``(texture_f32[N,C], trust_f32[N], valid_u8[N])``.  Cosine power,
    positive-weight comparison, accumulation, and normalization are fused; no
    view-sized weight tensor or cross-view atomic is created.  ``view_enabled``
    carries the caller's deterministic overlap/skip decisions.
    """
    return _C.bake_cosine_blend(
        view_colors_f32,
        view_cosine_f32,
        view_valid_u8,
        view_weights_f32,
        view_enabled_u8,
        threads,
    )


def build_inpaint_island_csr(
    faces_i64,
    vertex_islands_i64,
    uncolored_occurrences_i64,
):
    """Build the PAINT-CUDA-3 stable CSR and segmented-island metadata on CPU.

    Returns ``(neighbor_offsets_i64, neighbors_i64, active_island_ids_i64,
    island_offsets_i64, island_occurrences_i64)`` as contiguous NumPy arrays.
    Face/corner neighbor order and occurrence order within each island are
    stable, matching the frozen mesh-inpaint oracle.
    """
    faces = np.ascontiguousarray(np.asarray(faces_i64, dtype=np.int64))
    vertex_islands = np.ascontiguousarray(
        np.asarray(vertex_islands_i64, dtype=np.int64)
    )
    occurrences = np.ascontiguousarray(
        np.asarray(uncolored_occurrences_i64, dtype=np.int64)
    )
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces_i64 must have shape (F, 3)")
    if vertex_islands.ndim != 1:
        raise ValueError("vertex_islands_i64 must have shape (V,)")
    if occurrences.ndim != 1:
        raise ValueError("uncolored_occurrences_i64 must have shape (O,)")
    vertex_count = len(vertex_islands)
    if np.any(vertex_islands < 0):
        raise ValueError("vertex_islands_i64 must contain non-negative labels")
    if np.any(faces < 0) or np.any(faces >= vertex_count):
        raise ValueError("faces_i64 contains a vertex outside vertex_islands_i64")
    if np.any(occurrences < 0) or np.any(occurrences >= vertex_count):
        raise ValueError(
            "uncolored_occurrences_i64 contains a vertex outside vertex_islands_i64"
        )

    sources = np.ascontiguousarray(faces.reshape(-1), dtype=np.int64)
    targets = np.ascontiguousarray(
        np.roll(faces, -1, axis=1).reshape(-1), dtype=np.int64
    )
    if len(sources) and np.any(vertex_islands[sources] != vertex_islands[targets]):
        raise ValueError("vertex_islands_i64 splits an edge across island labels")
    source_order = np.argsort(sources, kind="stable")
    counts = np.bincount(sources, minlength=vertex_count).astype(
        np.int64, copy=False
    )
    neighbor_offsets = np.empty(vertex_count + 1, dtype=np.int64)
    neighbor_offsets[0] = 0
    np.cumsum(counts, out=neighbor_offsets[1:])
    neighbors = np.ascontiguousarray(targets[source_order], dtype=np.int64)

    if len(occurrences):
        occurrence_islands = vertex_islands[occurrences]
        active_islands, inverse = np.unique(occurrence_islands, return_inverse=True)
        island_order = np.argsort(inverse, kind="stable")
        island_occurrences = np.ascontiguousarray(
            occurrences[island_order], dtype=np.int64
        )
        island_counts = np.bincount(
            inverse, minlength=len(active_islands)
        ).astype(np.int64, copy=False)
    else:
        active_islands = np.empty(0, dtype=np.int64)
        island_occurrences = np.empty(0, dtype=np.int64)
        island_counts = np.empty(0, dtype=np.int64)
    island_offsets = np.empty(len(active_islands) + 1, dtype=np.int64)
    island_offsets[0] = 0
    np.cumsum(island_counts, out=island_offsets[1:])
    return (
        np.ascontiguousarray(neighbor_offsets),
        neighbors,
        np.ascontiguousarray(active_islands, dtype=np.int64),
        np.ascontiguousarray(island_offsets),
        island_occurrences,
    )


def inpaint_island_passes(
    positions_f32,
    vertex_colors_f32,
    vertex_mask_f32,
    neighbor_offsets_i64,
    neighbors_i64,
    island_offsets_i64,
    island_occurrences_i64,
    pass_count_cap,
    *,
    threads=128,
):
    """Execute bounded reference-order mesh smoothing on segmented islands.

    One warp owns one island and only lane zero visits its occurrences, so
    disconnected islands run concurrently without reordering work inside an
    island.  The call executes exactly ``pass_count_cap`` complete passes and
    returns cloned updated colors/mask plus final uncolored counts by active
    island.  Exact convergence/deadline policy remains host-side and normally
    drives this primitive one pass per launch.
    """
    return _C.inpaint_island_passes(
        positions_f32,
        vertex_colors_f32,
        vertex_mask_f32,
        neighbor_offsets_i64,
        neighbors_i64,
        island_offsets_i64,
        island_occurrences_i64,
        operator.index(pass_count_cap),
        operator.index(threads),
    )


_TERRAIN_RENDER_FROZEN_CONSTANTS = {
    "ambient_floor": np.float32(0.35),
    "ao_strength": np.float32(0.60),
    "ao_floor": np.float32(0.40),
    "value_jitter": np.float32(0.08),
    "channel_mix": np.float32(0.04),
}


def _terrain_lookup(source, names, label):
    if isinstance(source, Mapping):
        for name in names:
            if name in source:
                return source[name]
    else:
        for name in names:
            if hasattr(source, name):
                return getattr(source, name)
    raise ValueError(f"terrain_render: {label} is required")


def _terrain_vector(value, label):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(
            f"terrain_render: {label} must be a finite three-vector"
        )
    return np.ascontiguousarray(vector)


def _terrain_camera_terms(cam):
    """Build frozen Scorch camera terms without constructing any ray array."""
    if isinstance(cam, (tuple, list)) and len(cam) == 6:
        position, look_at, world_up, fov, width, height = cam
    else:
        position = _terrain_lookup(cam, ("position",), "cam.position")
        look_at = _terrain_lookup(cam, ("look_at", "target"), "cam.look_at")
        world_up = _terrain_lookup(cam, ("world_up", "up"), "cam.world_up")
        fov = _terrain_lookup(
            cam,
            ("vertical_fov_degrees", "fov_degrees", "fov"),
            "cam.vertical_fov_degrees",
        )
        width = _terrain_lookup(cam, ("width",), "cam.width")
        height = _terrain_lookup(cam, ("height",), "cam.height")

    position = _terrain_vector(position, "cam.position")
    look_at = _terrain_vector(look_at, "cam.look_at")
    world_up = _terrain_vector(world_up, "cam.world_up")
    try:
        fov = float(fov)
        width = int(width)
        height = int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "terrain_render: camera fov, width, and height must be numeric"
        ) from exc
    if not np.isfinite(fov) or not 0.0 < fov < 180.0:
        raise ValueError(
            "terrain_render: vertical_fov_degrees must lie between 0 and 180"
        )
    if width <= 0 or height <= 0:
        raise ValueError("terrain_render: image dimensions must be positive")

    # Keep the float32 operation order identical to Project-Scorch's
    # render.camera.camera_rays.  This is O(1) camera setup, not CPU ray work.
    forward = look_at - position
    forward_length = float(np.linalg.norm(forward))
    if forward_length == 0.0:
        raise ValueError("terrain_render: cam.position and cam.look_at must differ")
    forward /= np.float32(forward_length)
    right = np.cross(forward, world_up)
    right_length = float(np.linalg.norm(right))
    if right_length < 1.0e-7:
        raise ValueError(
            "terrain_render: cam.world_up must not be parallel to view direction"
        )
    right /= np.float32(right_length)
    camera_up = np.cross(right, forward).astype(np.float32)
    half_height = np.float32(np.tan(np.deg2rad(fov) * 0.5))
    half_width = half_height * np.float32(width / height)

    return (
        position,
        np.ascontiguousarray(forward),
        np.ascontiguousarray(right),
        np.ascontiguousarray(camera_up),
        float(half_width),
        float(half_height),
        width,
        height,
    )


def _terrain_light_direction(light):
    if isinstance(light, Mapping) or hasattr(light, "direction"):
        direction = _terrain_lookup(
            light,
            ("direction", "light_dir", "light_direction"),
            "light.direction",
        )
    else:
        direction = light
    direction = _terrain_vector(direction, "light.direction")
    length = float(np.linalg.norm(direction))
    if length < 1.0e-7:
        raise ValueError("terrain_render: light.direction must be non-zero")
    return np.ascontiguousarray(direction / np.float32(length))


def _terrain_max_steps(consts, materials_shape, object_shapes=()):
    default_steps = int(
        max(
            (sum(materials_shape), *(sum(shape) for shape in object_shapes))
        )
        + 3
    )
    if consts is None:
        return default_steps
    if isinstance(consts, Mapping):
        for name, frozen in _TERRAIN_RENDER_FROZEN_CONSTANTS.items():
            if name in consts and not np.isclose(
                np.float32(consts[name]), frozen, rtol=0.0, atol=1.0e-7
            ):
                raise ValueError(
                    f"terrain_render: {name} is frozen at {float(frozen)}"
                )
        value = consts.get("max_steps", default_steps)
    else:
        value = consts
    try:
        max_steps = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("terrain_render: consts.max_steps must be an integer") from exc
    if max_steps <= 0:
        raise ValueError("terrain_render: consts.max_steps must be positive")
    return max_steps


def _terrain_surface_mode(surface_mode):
    if not isinstance(surface_mode, str):
        raise TypeError("terrain_render: surface_mode must be 'blocky' or 'smooth'")
    if surface_mode not in ("blocky", "smooth"):
        raise ValueError("terrain_render: surface_mode must be 'blocky' or 'smooth'")
    return surface_mode


def _terrain_density_filter(density_filter):
    if isinstance(density_filter, (bool, np.bool_)):
        raise TypeError(
            "terrain_render: density_filter must be an integer 0, 1, or 2"
        )
    try:
        parsed = operator.index(density_filter)
    except TypeError as exc:
        raise TypeError(
            "terrain_render: density_filter must be an integer 0, 1, or 2"
        ) from exc
    if parsed not in (0, 1, 2):
        raise ValueError("terrain_render: density_filter must be 0, 1, or 2")
    return parsed


def _terrain_detail(detail):
    if isinstance(detail, (bool, np.bool_)):
        raise TypeError("terrain_render: detail must be an integer 0 or 1")
    try:
        parsed = operator.index(detail)
    except TypeError as exc:
        raise TypeError(
            "terrain_render: detail must be an integer 0 or 1"
        ) from exc
    if parsed not in (0, 1):
        raise ValueError("terrain_render: detail must be 0 or 1")
    return parsed


def _terrain_grounding(grounding):
    if isinstance(grounding, (bool, np.bool_)):
        raise TypeError("terrain_render: grounding must be an integer 0 or 1")
    try:
        parsed = operator.index(grounding)
    except TypeError as exc:
        raise TypeError(
            "terrain_render: grounding must be an integer 0 or 1"
        ) from exc
    if parsed not in (0, 1):
        raise ValueError("terrain_render: grounding must be 0 or 1")
    return parsed


def _terrain_grounding_parameters(z_horizon, fog_start, fog_full):
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(
                (z_horizon, fog_start, fog_full), dtype=np.float32
            )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "terrain_render: grounding parameters must be numeric"
        ) from exc
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("terrain_render: grounding parameters must be finite")
    if values[1] < np.float32(0.0) or values[2] <= values[1]:
        raise ValueError(
            "terrain_render: fog range must satisfy 0 <= fog_start < fog_full"
        )
    return tuple(float(value) for value in values)


def _terrain_objects(objects, materials_u8_device):
    """Validate and normalize the small host-side object descriptor list."""
    if objects is None:
        return None
    if not isinstance(objects, list):
        raise TypeError("terrain_render: objects must be a list or None")
    if len(objects) > 16:
        raise ValueError("terrain_render: objects supports at most 16 entries")

    normalized = []
    for index, descriptor in enumerate(objects):
        label = f"terrain_render: objects[{index}]"
        if not isinstance(descriptor, (tuple, list)) or len(descriptor) != 3:
            raise TypeError(f"{label} must be (grid, origin, palette)")
        grid, origin, palette = descriptor
        if not isinstance(grid, Tensor):
            raise TypeError(f"{label} grid must be a Tensor")
        if grid.dtype != "uint8" or grid.ndim != 3 or any(
            extent <= 0 for extent in grid.shape
        ):
            raise ValueError(f"{label} grid must be non-empty uint8 [X,Y,Z]")
        if grid.device != materials_u8_device.device:
            raise ValueError(f"{label} grid must share the terrain device")
        origin = _terrain_vector(origin, f"objects[{index}].origin")
        if not isinstance(palette, Tensor):
            raise TypeError(f"{label} palette must be a Tensor")
        if (
            palette.dtype != "uint8"
            or palette.ndim != 2
            or palette.shape[0] <= 0
            or palette.shape[1] != 3
        ):
            raise ValueError(f"{label} palette must be non-empty uint8 [N,3]")
        if palette.device != materials_u8_device.device:
            raise ValueError(f"{label} palette must share the terrain device")
        normalized.append((grid, origin.tolist(), palette))
    return normalized


def terrain_render(
    materials_u8_device,
    cam,
    light,
    palette,
    consts=None,
    surface_mode="blocky",
    density_filter=0,
    detail=0,
    objects=None,
    grounding=0,
    z_horizon=0.0,
    fog_start=600.0,
    fog_full=2400.0,
):
    """Render a resident voxel terrain entirely on the GPU.

    ``materials_u8_device`` is a CUDA ``uint8`` tensor shaped ``(X, Y, Z)``;
    ``palette`` is a CUDA ``uint8`` tensor shaped ``(N, 3)``.  ``cam`` is a
    mapping/object with ``position``, ``look_at``, ``world_up``,
    ``vertical_fov_degrees`` (``fov_degrees`` is accepted), ``width``, and
    ``height``; a six-item tuple in that order is also accepted.  ``light`` is
    a 3-vector or has a ``direction`` field.  Its direction points from light
    to terrain, so the shader uses ``dot(normal, -light_dir)``.

    ``consts`` may be ``None``, a positive integer max-step count, or a mapping
    containing ``max_steps`` plus any frozen constants at their specified
    values.  The return is ``(rgb_uint8[H,W,3], depth_float32[H,W])`` with
    black / ``-1`` for a miss.  ``surface_mode="blocky"`` is the unchanged
    WO-7B DDA path; ``surface_mode="smooth"`` uses a render-only trilinear
    occupancy isosurface.  Smooth ``density_filter=1`` samples a cached
    centered 3-tap box density and level 2 samples a cached centered 9-tap
    binomial/Gaussian density; zero preserves WO-8A byte-for-byte.  Cached
    fields are normalized u8 and are invalidated by source-storage revision.
    ``detail=1`` adds deterministic world-anchored procedural surface detail;
    the default `detail=0` retains the literal pre-WO-9B kernel paths.
    ``objects`` is ``None`` or a list of at most 16
    ``(grid_u8_device[X,Y,Z], origin_f32x3, palette_u8_device[N,3])``
    descriptors.  Object grids are axis-aligned in world space and use blocky
    entry-face shading plus object-local AO; terrain surface/detail selectors do
    not alter them.  ``grounding=1`` replaces terrain hits that enter solid
    directly through an x/y domain wall or the z=0 underside with flat basalt,
    and fills grid misses whose forward ray crosses ``z_horizon`` outside the
    x/y domain.  Plane color linearly fogs to black from ``fog_start`` through
    ``fog_full`` while retaining its true depth.  This operation is
    non-differentiable.
    """
    if not isinstance(materials_u8_device, Tensor):
        raise TypeError("terrain_render: materials_u8_device must be a Tensor")
    if not isinstance(palette, Tensor):
        raise TypeError("terrain_render: palette must be a device Tensor")
    (
        position,
        forward,
        right,
        up,
        half_width,
        half_height,
        width,
        height,
    ) = _terrain_camera_terms(cam)
    light_direction = _terrain_light_direction(light)
    objects = _terrain_objects(objects, materials_u8_device)
    object_shapes = () if not objects else tuple(obj[0].shape for obj in objects)
    max_steps = _terrain_max_steps(
        consts, materials_u8_device.shape, object_shapes
    )
    surface_mode = _terrain_surface_mode(surface_mode)
    density_filter = _terrain_density_filter(density_filter)
    detail = _terrain_detail(detail)
    grounding = _terrain_grounding(grounding)
    z_horizon, fog_start, fog_full = _terrain_grounding_parameters(
        z_horizon, fog_start, fog_full
    )
    if surface_mode == "blocky" and density_filter:
        raise ValueError(
            "terrain_render: density_filter is only supported in smooth mode"
        )
    arguments = (
        materials_u8_device,
        palette,
        position.tolist(),
        forward.tolist(),
        right.tolist(),
        up.tolist(),
        half_width,
        half_height,
        width,
        height,
        light_direction.tolist(),
        max_steps,
        surface_mode,
        density_filter,
        detail,
    )
    # None/empty objects still select the established no-object C++ overload.
    if not objects:
        objects = None
    return _C.terrain_render(
        *arguments,
        objects,
        grounding,
        z_horizon,
        fog_start,
        fog_full,
    )


def argmax_last_axis(a):
    """Device-side argmax over the LAST axis only (returns int64, axis
    removed). Decode-loop fast path (KERNEL_OPT_IMPLEMENTATION_PLAN.md Phase
    1.1): block-per-row grid-stride + warp-shuffle reduction, so a single
    vocab-sized logits row still parallelizes across a full block instead of
    the generic one-thread-per-row `Tensor.argmax`. Tie-break matches
    numpy.argmax (lowest index wins). Detached (no autograd)."""
    return _C.argmax_last_axis(a)


def rms_norm(x, w, eps=1e-6):
    """Fused RMSNorm over the last dim (single kernel, fp32 accumulate,
    output in x's dtype). Inference-only: backward raises — training code
    must use an unfused op chain. w must be fp32."""
    return _C.rms_norm(x, w, eps)


def rope_apply(x, cos, sin, pos0=0, inverse=False, pair_swap=False):
    """Fused RoPE: out = x*cos[pos0+l] + rotate_half(x)*sin[pos0+l] in
    ONE launch (the composed chain is ~8). x (..., L, D); tables (T, D)
    in x's dtype. Inference-only: backward raises."""
    return _C.rope_apply(x, cos, sin, pos0, inverse, pair_swap)


def write_rows(buf, src, start=0):
    """IN-PLACE ring write: src rows land at (start+l) %% CAP along
    buf's dim -2. The decode-cache primitive (zero-copy appends).
    Inference-only (raises under grad). MUTATES buf — callers own the
    sharing contract: never alias a written buffer from a held cache."""
    _C.write_rows(buf, src, start)


def export_rows(cache, dim, start, length):
    return _C.export_rows(cache, dim, start, length)


def export_rope_rows(cache, cos, sin, dim, start, length, pos0,
                     inverse=False, pair_swap=False):
    return _C.export_rope_rows(cache, cos, sin, dim, start, length, pos0,
                               inverse, pair_swap)


def export_row_pair(raw_cache, rope_cache, cos, sin, raw_dim, rope_dim,
                    raw_start, rope_start, length, pos0, inverse=False,
                    pair_swap=False):
    return _C.export_row_pair(raw_cache, rope_cache, cos, sin, raw_dim,
                              rope_dim, raw_start, rope_start, length, pos0,
                              inverse, pair_swap)


def export_row_pairs(raw_caches, rope_caches, cos, sin, raw_dim, rope_dim,
                     raw_starts, rope_starts, length, pos0, inverse=False,
                     pair_swap=False):
    return _C.export_row_pairs(list(raw_caches), list(rope_caches), cos, sin,
                               raw_dim, rope_dim, list(raw_starts),
                               list(rope_starts), length, pos0, inverse,
                               pair_swap)


def swap_row_pairs_with_rope(raw_caches, rope_caches, raw_inserts,
                             rope_inserts, cos, sin, raw_dim, rope_dim,
                             head_tokens, tail_start, pos0, pair_swap=False):
    return _C.swap_row_pairs_with_rope(
        list(raw_caches), list(rope_caches), list(raw_inserts),
        list(rope_inserts), cos, sin, raw_dim, rope_dim, head_tokens,
        tail_start, pos0, pair_swap)


def evict_row_pairs(raw_caches, rope_caches, raw_dim, rope_dim, head_tokens,
                    drop_tokens):
    return _C.evict_row_pairs(list(raw_caches), list(rope_caches), raw_dim,
                              rope_dim, head_tokens, drop_tokens)


def arena_row_pair_transaction(raw_caches, rope_caches, raw_inserts,
                               rope_inserts, cos, sin, raw_dim, rope_dim,
                               sink_tokens, current_mount_tokens,
                               arena_width, pair_swap=False):
    return _C.arena_row_pair_transaction(
        list(raw_caches), list(rope_caches), list(raw_inserts),
        list(rope_inserts), cos, sin, raw_dim, rope_dim, sink_tokens,
        current_mount_tokens, arena_width, pair_swap)


def int4_linear(x, packed, scales, zeros, group_size=128):
    """INT4 group-quantized linear: y = x @ dequant(W)^T. Inference only.
    Two-stage: dequant W to a full (K,N) fp16 buffer then cuBLAS matmul."""
    return _C.int4_linear(x, packed, scales, zeros, group_size)


def int4_linear_fused(x, packed, scales, zeros, group_size=128):
    """INT4 linear via a fused dequant-GEMM — same result as int4_linear but
    dequantizes the weight in shared-memory tiles inside the GEMM, avoiding the
    full (K,N) fp16 weight transient. Opt-in: a hand GEMM can lose to cuBLAS at
    large N, so benchmark before defaulting to it."""
    return _C.int4_linear_fused(x, packed, scales, zeros, group_size)


def w8a16_matmul(x, codes, scales, launch_config="m64n16"):
    """FP16 activations times Trinity-compatible group-32 symmetric-INT8 weights.

    Args:
        x: Contiguous FP16 activation with shape ``(..., K)`` and rank >= 2.
        codes: UINT8 codes with shape ``(O, K)``; signed q is ``code - 128``.
        scales: FP16 scales with shape ``(O, K // 32)``.
        launch_config: ``"m64n16"`` (default) or ``"m16n64"``. The K0 names
            are retained as compatibility/determinism selectors; K0b routes
            both to the production 64x64 reuse tile.

    Returns FP16 ``(..., O)`` with FP32 accumulation. K must be positive and
    divisible by 32. The fixed ``(O,K)`` weight broadcasts across every leading
    activation dimension, covering batched linears and im2col conv matrices.
    Four codes load together, weights are dequantized to FP16 shared memory,
    and HMMA accumulates in FP32; no full FP16 weight is materialized. Frozen-
    weight inference only; backward is unsupported.
    """
    configs = {"m64n16": 0, "m16n64": 1}
    try:
        config_id = configs[launch_config]
    except (KeyError, TypeError):
        raise ValueError(
            f"launch_config must be one of {tuple(configs)}, got {launch_config!r}"
        ) from None
    return _C.w8a16_matmul(x, codes, scales, config_id)


def int4_dequant(packed, scales, zeros, group_size=128, out_dtype="float16"):
    """Dequantize packed INT4 weight to a (K, N) transposed fp16/fp32 matrix."""
    return _C.int4_dequant(packed, scales, zeros, group_size, out_dtype)


def intn_linear(x, packed, scales, zeros, bits, in_features, group_size=128):
    """INT2/INT3 group-quantized linear: y = x @ dequant(W)^T."""
    return _C.intn_linear(x, packed, scales, zeros, bits, in_features, group_size)


def intn_linear_fused(x, packed, scales, zeros, bits, in_features, group_size=128):
    """INT2/INT3 fused dequant-GEMM/GEMV path without a full weight transient."""
    return _C.intn_linear_fused(
        x, packed, scales, zeros, bits, in_features, group_size
    )


def intn_dequant(
    packed, scales, zeros, bits, in_features, group_size=128, out_dtype="float16"
):
    """Dequantize packed INT2/INT3 weight to a (K, N) transposed matrix."""
    return _C.intn_dequant(
        packed, scales, zeros, bits, in_features, group_size, out_dtype
    )


def mxfp4_linear(x, blocks, scales):
    """GPT-OSS MXFP4 expert linear: y = x @ dequant(blocks, scales).

    `blocks` is shaped `(out_features, groups, 16)` uint8 and `scales` is
    `(out_features, groups)` uint8. Each 16-byte group expands to 32 FP4
    weights with E8M0 exponent scales. Inference-only frozen-weight path.
    """
    return _C.mxfp4_linear(x, blocks, scales)


def mxfp4_linear_expert(x, blocks, scales, expert_idx):
    """GPT-OSS resident MXFP4 expert linear from `[experts, N, G, 16]`.

    `expert_idx` selects the packed expert inside the CUDA op, avoiding uint8
    slicing in Python.
    """
    return _C.mxfp4_linear_expert(x, blocks, scales, expert_idx)


def kv_int4_pack(x, group=32):
    """Quantize+pack a KV tensor (B,KV,S,D) to D-grouped 4-bit. Returns
    (packed_uint8 (B,KV,S,D/2), scales (B,KV,S,D/group) in x.dtype).
    Symmetric-8, group-32. Distinct from int4_dequant (weight, K-grouped)."""
    return _C.kv_int4_pack(x, group)


def kv_int4_unpack(packed, scales, group=32, lo=0, n=0, out_dtype="bfloat16"):
    """Dequantize rows [lo:lo+n) of a packed KV buffer -> (B,KV,n,D)."""
    return _C.kv_int4_unpack(packed, scales, group, lo, n, out_dtype)


def gated_delta_step(q, k, v, a, b, A_neg, dt_bias, state):
    """Fused Gated DeltaNet decode step (one token, one layer, ONE launch):
    l2norm(q,k) + gate math (sigmoid/softplus/exp) + decay-first delta-rule
    state update + readout. All fp32. FUNCTIONAL: returns (out, new_state)
    and leaves the input state untouched, so callers may branch or hold
    references freely (the GRM restore-once-decode-many contract).
    q,k (B,Hk,Dk) raw heads; v (B,H,Dv); a,b (B,H); A_neg = -exp(A_log),
    dt_bias: H elements; state (B,H,Dk,Dv). Inference only (no autograd)."""
    return _C.gated_delta_step(q, k, v, a, b, A_neg, dt_bias, state)


def gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state):
    """fp32 inference: q,k (B,L,Hk,Dk), v (B,L,H,Dv), a,b (B,L,H), A_neg,dt_bias H elements, state (B,H,Dk,Dv) -> out (B,L,H,Dv), new_state (B,H,Dk,Dv)."""
    return _C.gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state)


def gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias):
    """Compute zero-state fp32 Gated DeltaNet readouts with a chunked VJP."""
    inputs = (q, k, v, a, b, A_neg, dt_bias)
    save = is_grad_enabled() and any(x.requires_grad for x in inputs[:5])
    out, bank = _C._gated_delta_chunked(inputs, save)
    if not save:
        return out

    def vjp(dy, active):
        grads = _C._gated_delta_chunked_backward(inputs, bank, dy)
        return tuple(g if flag else None for g, flag in zip(grads, active)) + (None, None, None)

    return attach_vjp(out, inputs + (bank,), vjp, name="gated_delta_chunked")


def apa_selective_attention(q, k, kq, v, scale, zthr, is_causal=False):
    """Fused sparse selective APA attention: full-precision dot only on the keys
    the bulk/quantized pass selects (|bulk| >= mean+zthr*std), rest stay quantized.
    q,k,kq,v: (B,H,L,D)/(B,H,S,D). Inference only (no autograd)."""
    return _C.apa_selective_attention(q, k, kq, v, scale, zthr, is_causal)


def apa_int4_workspace(k, capacity=0):
    """Create DF1 V1's opaque persistent symmetric-7 packed-K workspace.

    ``capacity`` is the maximum S rows per batch/KV head. The current rows of
    ``k`` are packed immediately; later attention calls pack only newly
    appended rows. Call ``workspace.reset()`` after any non-append K mutation.
    """
    return _C.apa_int4_workspace(k, int(capacity))


def apa_selective_attention_int4(
    q, k, v, scale, zthr, is_causal=False, *, workspace=None
):
    """Selective APA with transient symmetric-7 INT4 packing of ``k``.

    ``q`` is ``[B,H,L,D]`` while ``k``/``v`` are GQA-aware
    ``[B,KVH,S,D]``/``[B,KVH,S,VD]`` tensors. The call owns its packed
    workspace by default; callers retain no quantized-key ring. Passing an
    ``ApaInt4Workspace`` opts into DF1 V1 persistent derived state. Bulk dots
    dequantize in fp32 registers, selected keys use exact ``k``, and
    non-selected keys keep their bulk score. Causality is bottom-right when
    ``S > L``. Inference only (no autograd).
    """
    if workspace is not None:
        return _C.apa_selective_attention_int4_workspace(
            q, k, v, workspace, float(scale), float(zthr), bool(is_causal)
        )
    return _C.apa_selective_attention_int4(
        q, k, v, float(scale), float(zthr), bool(is_causal))


def _apa_int4_profile_stages(
    q, k, v, scale, zthr, is_causal=True, *, warmup=2, repeats=10,
    workspace=None, profile_append_rows=0,
):
    values = _C._apa_int4_profile_stages(
        q, k, v, float(scale), float(zthr), bool(is_causal), int(warmup),
        int(repeats), int(profile_append_rows), workspace,
    )
    return dict(zip(("pack", "stats", "split", "merge"), values))


def _apa_int4_decode_plan(
    rows, sequence, *, grid_fill=False, cache_bulk=False, split_stats=False
):
    values = _C._apa_int4_decode_plan(
        int(rows), int(sequence), bool(grid_fill), bool(cache_bulk),
        bool(split_stats),
    )
    return dict(zip(
        ("stats_partitions", "stats_partition_keys", "split_partitions",
         "split_partition_keys", "stats_partial_blocks",
         "stats_reduce_blocks", "split_blocks", "merge_blocks"), values
    ))
def apa_gemm_selective_attention(
    q, k, v, scale, zthr, is_causal=False, *, Lq=0, row0=0, window=0,
    k_codes=None, k_scales=None,
):
    """SB1 cuBLASLt INT8-bulk selective attention (inference only).

    ``q`` is ``[B,H,L,D]`` and ``k``/``v`` are GQA-aware
    ``[B,KVH,S,D]``/``[B,KVH,S,VD]`` BF16 tensors. Q and K use independent
    per-vector symmetric INT8 quantizers: ``scale=amax/127`` and CUDA
    ``roundf`` (nearest, halfway away from zero), clamped to ``[-127,127]``.
    The integer bulk is exact INT32; scores remain FP32 through scale,
    selection, selected-score scatter, and softmax. Only BF16 probabilities
    are materialized for P@V.

    With ``is_causal=True``, ``Lq`` is the full unsliced query length,
    ``row0`` is this chunk's absolute query start, and ``window=0`` means full
    bottom-right causal attention. ``Lq=0`` defaults to this chunk's ``L``.
    Optional ``k_codes``/``k_scales`` come from
    :func:`apa_gemm_selective_quantize_k`; pass both or neither.
    """
    args = (
        q, k, v, float(scale), float(zthr), bool(is_causal),
        int(Lq), int(row0), int(window),
    )
    if (k_codes is None and k_scales is None):
        return _C.apa_gemm_selective_attention(*args)
    if k_codes is None or k_scales is None:
        raise ValueError("pass both k_codes and k_scales, or neither")
    return _C.apa_gemm_selective_attention_cached(
        q, k, v, k_codes, k_scales, float(scale), float(zthr),
        bool(is_causal), int(Lq), int(row0), int(window),
    )


def apa_gemm_selective_quantize_k(k):
    """Return cacheable SB1 signed-INT8 bytes and FP32 per-key scales.

    Signed codes are stored bitwise in the returned public uint8 tensor.
    Quantization is per ``[D]`` key row, uses ``amax/127`` and CUDA ``roundf``
    (nearest, halfway away from zero), then clamps to ``[-127,127]``.
    """
    return _C.apa_gemm_selective_quantize_k(k)


def apa_gemm_selective_stats(reset=False):
    """Return ``(selected, valid, overflow_calls, dropped)`` for GEMM APA.

    ``overflow_calls`` counts calls with a sub-chunk above the nominal capacity.
    All selected pairs are refined, so ``dropped`` is zero.
    """
    return _C.apa_gemm_selective_stats(bool(reset))


def apa_gemm_selective_debug(
    q, k, scale, zthr, is_causal=False, *, Lq=0, row0=0, window=0,
):
    """Gate-only SB1 bulk visibility; not an inference hot-path API."""
    return _C.apa_gemm_selective_debug(
        q, k, float(scale), float(zthr), bool(is_causal),
        int(Lq), int(row0), int(window),
    )


def apa_selective_attention_sink(q, k, kq, v, sinks, scale, zthr, is_causal=False):
    """Sink-aware fused sparse selective APA attention for GPT-OSS.

    `sinks` is `(H,)`. Each head's sink logit participates in the online softmax
    denominator and contributes no value vector, so the returned output remains
    `(B,H,L,VD)`.
    """
    return _C.apa_selective_attention_sink(q, k, kq, v, sinks, scale, zthr, is_causal)


def apa_blend_softmax(bulk, rank, zthr, Lq=0, row0=0, window=0):
    """Fused APA blend+softmax over precomputed bulk/rank score matrices (..., S):
    per row thr = mean(|bulk|)+zthr*std(|bulk|); score = |bulk|>=thr ? rank : bulk;
    returns softmax(score). Pairs with cuBLAS bulk/rank matmuls.

    Two bounds conventions (Phase 3.1, board item 4a):
      Lq=0 (default): legacy sentinel path. Causal/window masking must already
        be baked into bulk/rank as large-negative scores by the caller.
      Lq>0: index-arithmetic path — no mask tensor needed, masked keys are
        never read. `row0` is the absolute query-chunk start (tiled callers
        slice queries into blocks of `blk` rows); `Lq` is the FULL query
        length `L` (not the chunk length); `window` is the sliding-window
        width (0 = full causal from key 0). Bottom-right causal convention:
        row i sees keys `0..(S-Lq)+row0+i` inclusive, matching
        `functional._causal_mask`. Sliding window: keys
        `(q_abs-window, q_abs]`, matching `gpt_oss20b_tc._gpt_oss_attention_mask`.
    """
    return _C.apa_blend_softmax(bulk, rank, zthr, Lq, row0, window)


def apa_blend_softmax_sink(bulk, rank, sinks, zthr, Lq=0, row0=0, window=0):
    """Sink-aware APA blend weights for GPT-OSS attention.

    `bulk` and `rank` are `(B,H,L,S)` score tensors. `sinks` is `(H,)`.
    Selection stats are computed over valid key scores only; the sink logit
    participates in the softmax denominator but no sink column is returned,
    so the result remains `(B,H,L,S)` for `weights @ V`.

    Bounds conventions identical to `apa_blend_softmax` above: `Lq=0` is the
    legacy sentinel path (masks baked into bulk/rank as large-negative bias);
    `Lq>0` is index-arithmetic (no mask tensor needed; `row0`/`Lq`/`window` as
    above).
    """
    return _C.apa_blend_softmax_sink(bulk, rank, sinks, zthr, Lq, row0, window)


def mse_loss(pred, target):
    return _C.mse_loss(pred, target)


def where(cond, x, y):
    return _C.where(cond, x, y)


def einsum(equation, *operands):
    from . import functional
    return functional.einsum(equation, *operands)


def embedding(weight, idx):
    if not isinstance(idx, Tensor):
        host = np.ascontiguousarray(np.asarray(idx, dtype=np.int64))
        if isinstance(weight, Tensor):  # ENG6-F1-A1 (ENG6R-F11); prior art: ENG2-A2's check-before-allocate order
            if len(weight.shape) == 0:
                raise RuntimeError("embedding: weight must have rank >= 1 (got a rank-0 tensor)")
            if weight.shape[0] == 0 and host.size > 0:
                raise RuntimeError(f"embedding: weight has 0 rows (V = 0), so each of idx's {host.size} indices "
                                   "is out of range")
        idx = _C.tensor(host, "cuda", False)
    return _C.embedding(weight, idx)


def cat(tensors, dim=0):
    return _C.cat(list(tensors), dim)


def splice_rows(old_cache, insert, dim, head_tokens, tail_start):
    return _C.splice_rows(old_cache, insert, dim, head_tokens, tail_start)


def evict_rows(old_cache, dim, head_tokens, drop_tokens):
    return _C.evict_rows(old_cache, dim, head_tokens, drop_tokens)


def stack(tensors, dim=0):
    return _C.stack(list(tensors), dim)


def cross_entropy(logits, target, *, device="cuda"):
    """Cross-entropy from logits. `target` may be int class labels (1D) or a
    float one-hot Tensor matching `logits`."""
    if isinstance(target, Tensor):
        return _C.cross_entropy(logits, target)
    labels = np.asarray(target).astype(np.int64).ravel()
    num_classes = logits.shape[-1]
    onehot = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    onehot[np.arange(labels.shape[0]), labels] = 1.0
    onehot = onehot.reshape(logits.shape)
    return _C.cross_entropy(logits, _C.tensor(onehot, device, False))


def save_checkpoint(path, model, **extra):
    """Save model parameters (+ optional extra scalars) to a .npz file."""
    sd = model.state_dict()
    payload = {f"model.{k}": v for k, v in sd.items()}
    for k, v in extra.items():
        payload[f"extra.{k}"] = np.array(v)
    np.savez(path, **payload)


def load_checkpoint(path, model):
    """Load parameters saved by save_checkpoint into `model`. Returns extras."""
    data = np.load(path, allow_pickle=True)
    sd = {k[len("model."):]: data[k] for k in data.files if k.startswith("model.")}
    model.load_state_dict(sd)
    return {k[len("extra."):]: data[k] for k in data.files if k.startswith("extra.")}


def weight_tie(src_module, src_attr, dst_module, dst_attr):
    """Tie two parameters to share one Tensor (e.g. embedding <-> LM head).

    Both modules then reference the same parameter object; gradients accumulate
    once and optimizers (which dedup by identity) update it once.
    """
    shared = getattr(src_module, src_attr)
    setattr(dst_module, dst_attr, shared)
    return shared


def checkpoint(fn, *inputs):
    """Gradient checkpointing.

    When grad mode is enabled and at least one explicit input requires grad,
    runs `fn(*inputs)` under no_grad during the forward pass and replays it
    during backward, saving only the checkpoint inputs instead of the full
    interior activation graph. Otherwise (including empty inputs, all-frozen
    inputs, or a call under no_grad), calls `fn` once in the current grad mode
    without checkpointing or revision checks. The function must return one Tensor.

    Input contract: every tensor ``fn`` reads must be passed in ``inputs``.
    Only ``inputs`` are saved and guarded; a tensor ``fn`` captures in a
    closure (or reaches through a global or an attribute) is neither saved nor
    checked, and a change to it before backward silently changes the
    recomputation. ``fn`` must not write its inputs. Keep replay-relevant
    state stable between forward and backward, including which inputs
    require grad. PyTorch's reentrant checkpoint likewise saves and version
    checks the explicitly passed tensor inputs.

    Revision guard (BWD-R4a r5b, r5d; same mechanism as ``attach_vjp``'s
    saved slots). When checkpointing is active, each input's Storage revision
    is recorded before ``fn`` runs. If ``fn`` changes any input's revision, checkpoint raises
    RuntimeError ("checkpoint: fn modified input slot <i> in place; a
    checkpointed function must not write its inputs") as soon as ``fn``
    returns. Before recomputing, backward raises RuntimeError ("checkpoint:
    saved input slot <i> was modified after the checkpointed forward") if any
    input's revision changed after that snapshot: a TensorCUDA in-place op, an
    optimizer step, or ``mark_modified()`` after an external write. Nothing is
    recomputed and no gradient is accumulated for that node.

    Writes the guard does not detect, because they do not update the
    revision: an external write that does not call ``mark_modified()``;
    writes through a DLPack re-import of an engine tensor;
    and tc_signal's untracked ``out=`` paths (for example
    ``instance_norm1d(..., out=t)`` and the conv ops under ``no_grad``), which
    write ``out`` without ``mark_modified()``. After an external write to
    checkpointed input storage, call ``mark_modified()`` on the saved input
    or an alias sharing that same Storage. A DLPack re-import can share the
    data pointer while carrying a different Storage revision.
    """
    return _C.checkpoint(fn, list(inputs))


def synchronize():
    """Wait for all queued device work (the engine's device synchronize), then report deferred P1-T errors.

    P1T-FIX6 (FIX5 residual R7): a CUDA failure on a P1-T core path that cannot raise where it happens (an imported
    tensor's device drain before its DLPack release, which then deliberately leaks the producer's memory; restoring the
    caller's device after that drain; fill_'s device guard unwinding after another error) was only counted in
    ``_C._dlpack_release_stats()``, so no API ever reported it. ``synchronize()`` now raises RuntimeError naming the
    first such failure and how many there were, once: the record is consumed only after the RuntimeError exists (a
    MemoryError while reporting leaves it for the next call). Same rule as ``tc_signal.synchronize()`` (P1T-FIX2 N1:
    a CUDA failure is never reported as success). Prior art: tc_signal's raise-once records; PyTorch's
    C10_CUDA_CHECK_WARN (an error found in a destructor is reported, not dropped)."""
    _C.synchronize()
    _C._dlpack_raise_unraisable()


def empty_cache():
    """Release device blocks held idle by the caching allocator back to the
    driver. Live tensors are unaffected."""
    _C.empty_cache()


def memory_stats():
    """Synchronize and return device and default pool counters in bytes."""
    return _C.memory_stats()


def reset_memory_high():
    """Synchronize and reset the default pool high-water marks to current bytes."""
    _C.reset_memory_high()


def set_alloc_pooling(enabled):
    """Enable the stream-ordered transients pool. Call AFTER model/weight
    loading: allocations made while disabled use raw cudaMalloc (persistents
    must stay raw — live pooled blocks pin pool chunks and cost context
    ceiling at OOM walls). Forward-pass transients allocated while enabled
    are pooled, removing the cudaMalloc/cudaFree serialization tax."""
    _C.set_alloc_pooling(bool(enabled))


def is_grad_enabled():
    return _C.is_grad_enabled()


@contextlib.contextmanager
def no_grad():
    prev = _C.is_grad_enabled()
    _C.set_grad_enabled(False)
    try:
        yield
    finally:
        _C.set_grad_enabled(prev)


from . import functional  # noqa: E402
from . import nn  # noqa: E402  (after _C and helpers are defined)
from . import optim  # noqa: E402
from . import quant  # noqa: E402
from . import quantization  # noqa: E402

apa_quant_attention = quant.apa_quant_attention
causal_pv = functional.causal_pv

__all__ = [
    "attach_vjp",
    "Tensor", "tensor", "from_numpy", "from_dlpack", "empty", "zeros", "ones", "randn", "rand",
    "matmul", "dda_raycast", "raster_winner_scatter_min",
    "raster_triangle_winners", "raster_winner_resolve", "rasterize_clip",
    "bake_back_project", "bake_cosine_blend", "build_inpaint_island_csr",
    "inpaint_island_passes",
    "terrain_render", "rms_norm", "rope_apply", "write_rows", "export_rows",
    "export_rope_rows", "export_row_pair", "export_row_pairs",
    "swap_row_pairs_with_rope", "evict_row_pairs",
    "arena_row_pair_transaction", "causal_softmax", "causal_pv", "fused_sdpa_noncausal", "apa_int4_sdpa_noncausal", "apa_refine_stats", "mse_loss", "cross_entropy", "where", "cat", "stack", "embedding",
    "synchronize", "empty_cache", "memory_stats", "reset_memory_high", "set_alloc_pooling", "no_grad", "is_grad_enabled", "nn", "optim", "functional",
    "quant", "quantization", "apa_quant_attention", "save_checkpoint", "load_checkpoint",
    "weight_tie", "checkpoint", "einsum", "int4_linear", "int4_linear_fused",
    "w8a16_matmul",
    "intn_linear", "intn_linear_fused",
    "mxfp4_linear", "mxfp4_linear_expert",
    "gated_delta_step",
    "gated_delta_prefill",
    "gated_delta_chunked",
    "int4_dequant", "intn_dequant", "apa_selective_attention",
    "apa_selective_attention_int4", "apa_int4_workspace", "ApaInt4Workspace",
    "apa_selective_attention_int4", "apa_gemm_selective_attention",
    "apa_gemm_selective_quantize_k", "apa_gemm_selective_stats",
    "apa_gemm_selective_debug",
    "apa_selective_attention_sink",
    "kv_int4_pack", "kv_int4_unpack",
    "apa_blend_softmax_sink", "argmax_last_axis",
    "apa_selective_fwd_train", "apa_selective_bwd", "apa_selective_train",
]


def apa_selective_fwd_train(q, k, kq, v, scale, zthr, is_causal=False):
    """O(L)-memory selective-attention training forward. Returns
    (out, lse, thr) — lse/thr are the saved per-row state the backward needs."""
    return _C.apa_selective_fwd_train(q, k, kq, v, scale, zthr, is_causal)


def apa_selective_bwd(q, k, kq, v, dO, lse, thr, scale, is_causal=False):
    """Selective-attention backward. Returns (dq, dk, dv)."""
    return _C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, scale, is_causal)


def apa_selective_train(q, k, kq, v, scale, zthr, is_causal=False):
    """Differentiable O(L)-memory selective attention (graft-native training).
    Selection is a stop-gradient (kq detached); q,k,v receive gradients.
    Returns a single (B,H,L,D) tensor with autograd wired."""
    return _C.apa_selective_train(q, k, kq, v, scale, zthr, is_causal)
__version__ = "0.1.0-phase1"

# APA-SP2: explicit epsilon API; existing launchers remain unchanged.
from .apa_sp2 import RegisteredMargins, apa_selective_attention_sp, quantize_sp2_keys
__all__ += ["RegisteredMargins", "apa_selective_attention_sp", "quantize_sp2_keys"]
# APA-P1-D: packed SP keys are the default representation (apa_packed.py).
from . import apa_packed
from .apa_packed import PackedSpKeys, PackedRegisteredMargins
__all__ += ["PackedSpKeys", "PackedRegisteredMargins"]

# APA-P1 port: Git three-way merge (2005), survey S5 dry run; inherited
# Project-Tensor SPQ1/SPQ4/SPQ6/EB2b/EB3/EB4 (2026), unchanged numerics.
# APA_SPO2_D1_BEGIN binding
# Prior art: CPython ExtensionFileLoader, Python Software Foundation; taken.
# Load the second initializer from the same binary, only when built with D1.
# APA-P1-F1 R9 (P1R-F09): whether the binary is a packed build is decided by
# its exported initializer symbol, not by catching ImportError. A binary that
# exports PyInit__tensor_cuda_spo2 is a packed build: any failure to load that
# initializer raises here, at package import, with the real cause. A binary
# without it (built without TC_APA_PACKED) leaves _spo2 None, and the packed
# API raises a clear error before allocating anything.
# Prior art: POSIX dlopen/dlsym (RTLD_NOLOAD returns the handle of a library
# that is already loaded, here the _C module itself), via Python ctypes; taken.
import importlib.util as _spo2_import
_SPO2_INITIALIZER = "PyInit__tensor_cuda_spo2"
_PACKED_BUILD_MESSAGE = "this tensor_cuda module was built without TC_APA_PACKED"


def _spo2_initializer_present(path):
    import ctypes
    import os as _os
    try:
        library = ctypes.CDLL(path, mode=_os.RTLD_NOLOAD | _os.RTLD_LAZY)
    except OSError:
        library = ctypes.CDLL(path, mode=_os.RTLD_LAZY)
    return hasattr(library, _SPO2_INITIALIZER)


def _spo2_load(path):
    if not _spo2_initializer_present(path):
        return None
    try:
        spec = _spo2_import.spec_from_file_location("_tensor_cuda_spo2", path)
        module = _spo2_import.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ImportError(f"tensor_cuda: packed build ({_SPO2_INITIALIZER} exported by {path}) "
                          f"failed to load its packed APA module: {exc!r}") from exc
    return module


def _require_packed_build(api):
    if _spo2 is None:
        raise RuntimeError(f"tensor_cuda: {api} is packed APA API; {_PACKED_BUILD_MESSAGE}")


_spo2 = _spo2_load(_C.__file__)
if _spo2 is not None:
    def _apa_spo2_entry(q, k, kq, v, scale, delta, is_causal=False, sinks=None, diagnostics=False, *, carry="partition", dots="ordered"):
        return _spo2.run(q,k,kq,v,scale,delta,is_causal,sinks,diagnostics,carry=carry,dots=dots)
    _C.apa_selective_attention_sp_d1 = _apa_spo2_entry
    _C.apa_spo2_dump = _spo2.run
# APA_SPQ1_BEGIN python_binding
# Prior art: ApaInt4Workspace V1 (Project-Tensor 2026), persistent append-only
# derived state; TurboQuant Zandieh et al. 2025 rotation/centroids, reused.
import numbers as _apa_numbers


def _apa_ds1_integer(value, name):
    # Prior art: Python PEP 3141 (2007), numbers.Integral. Taken: numeric
    # protocol; ours: normalize packed extents/pitches, excluding booleans.
    if not isinstance(value, _apa_numbers.Integral) or isinstance(value, bool):
        raise ValueError("apa_ds1: " + name + " must be an integer")
    return int(value)


def _apa_ds1_pitch(value, name):
    return -1 if value is None else _apa_ds1_integer(value, name)


class ApaSpq1Workspace:
    """Append-only packed keys. Reset by constructing a new workspace after edits.

    Tuple ABI is (uint8 codes [B,KV,capacity,D/2], fp32 scales [B,KV,capacity],
    fp32 rotations [KV,D,D], fp32 codebook [16]). Caller owns table validity.

    APA-P1-F1 R8 (P1R-F08): the workspace carries the same exact-K identity as
    PackedSpKeys (source object, append generation, storage revision), through
    the one shared helper in apa_packed. append() may extend rows; a call with
    no new rows, or check_source(), refuses a different K or an in-place edit.
    """
    def __init__(self, k, capacity, *, fmt):
        _require_packed_build("ApaSpq1Workspace")   # R9: before any allocation
        if fmt not in ("tq4", "int4"):
            raise ValueError("fmt must be tq4 or int4")
        B, H, S, D = k.shape
        if D not in (64, 128) or capacity < S:
            raise ValueError("packed workspace requires D64/D128 and capacity >= S")
        # APA-P1-F2 R3 (P1R2-F04): the capacity and the index products must fit
        # the native int that receives them, checked before anything is
        # allocated (shared helper with PackedSpKeys; INDEX_CENSUS.json).
        import numbers as _numbers
        if isinstance(capacity, bool) or not isinstance(capacity, _numbers.Integral):
            raise ValueError("packed workspace capacity must be an integer")
        apa_packed.check_native_range(B, H, S, D, int(capacity), S, fmt)
        from .quant import _tables
        self.fmt, self.capacity, self.valid_rows = fmt, int(capacity), 0
        self.geometry, self.dtype = (B,H,D), k.dtype
        self.generation, self._bound_generation = 0, -1
        self._source = self._source_id = self._source_revision = None
        self.codes = zeros([B,H,capacity,D//2],dtype="uint8",device=k.device)
        self.scales = zeros([B,H,capacity],device=k.device)
        self.rotation, self.codebook, self.boundaries = _tables(D,4,H,True,k.device)
        self.append(k)
    @property
    def packed(self):
        return (self.codes,self.scales,self.rotation,self.codebook)
    def invalidate(self):
        """Mark stale after a non-append edit of the keys; build a new workspace."""
        self.generation += 1
    def check_source(self, k):
        """Raise ValueError unless k is this workspace's current exact K (R8)."""
        apa_packed.check_exact_k(self, k)
        if k.shape[2] != self.valid_rows:
            raise ValueError("workspace format/valid rows mismatch; append explicitly before attention")
    def append(self, k):
        B,H,S,D=k.shape
        if self.valid_rows and self._bound_generation != self.generation:
            raise ValueError("apa_sp2: stale packed keys (append generation); build a new PackedSpKeys")
        if (B,H,D)!=self.geometry or k.dtype!=self.dtype or S<self.valid_rows or S>self.capacity:
            raise ValueError("packed append geometry/dtype/range mismatch")
        if S==self.valid_rows:
            if self._bound_generation == -1:   # an empty first append binds k
                apa_packed.bind_exact_k(self, k)
                return
            # No new rows: only the bound exact K, unedited, is accepted (R8).
            self.check_source(k)
            return
        # APA-P1-F2 R3: this append's prepare/pack grid fits the native int.
        apa_packed.check_native_range(B, H, S, D, self.capacity, S-self.valid_rows, self.fmt)
        if self.fmt=="tq4":
            # IEEE754 fixed-row arithmetic; TurboQuant tables unchanged.
            # Native norm/rotation schedule is independent of batch/append size.
            rotated,norms=_spo2.packed_prepare(k,self.rotation,self.valid_rows)
        else:
            rotated=norms=self.boundaries
        _spo2.packed_append(k,self.codes,self.scales,rotated,norms,self.boundaries,self.valid_rows,self.fmt=="tq4")
        self.valid_rows=S
        if self._bound_generation != -1:
            self.generation += 1
        apa_packed.bind_exact_k(self, k)

    def append_pitched(self, k, *, rows, S, k_row_stride=None, valid_rows, v=None, v_rows=None):
        """Append the logical prefix of a capacity-backed TQ4 tensor."""
        # DS1 (2026) head pitches and P1 exact-K revisions (PyTorch, Paszke et al., 2019).
        B,H,capacity,D=k.shape
        if (B,H,D)!=self.geometry or k.dtype!=self.dtype:
            raise ValueError("packed append geometry/dtype/range mismatch")
        if k.device!=self.codes.device:
            raise ValueError("packed device mismatch")
        start=self.valid_rows
        if (v is None)!=(v_rows is None):
            raise ValueError("pitched append requires both v and v_rows")
        operands=[(k,rows)]
        if v is not None:
            operands.append((v,v_rows))
        for dst,src in operands:
            if (len(src.shape)!=4 or (src.shape[0],src.shape[1],src.shape[3])!=self.geometry
                    or len(dst.shape)!=4 or (dst.shape[0],dst.shape[1],dst.shape[3])!=self.geometry):
                raise ValueError("packed append geometry/dtype/range mismatch")
            if src.dtype!=self.dtype or dst.dtype!=self.dtype:
                raise ValueError("packed append geometry/dtype/range mismatch")
            if src.device!=k.device or dst.device!=k.device:
                raise ValueError("packed device mismatch")
        n=rows.shape[2]
        if v_rows is not None and v_rows.shape[2]!=n:
            raise ValueError("packed append geometry/dtype/range mismatch")
        if self.fmt!="tq4" or D!=128 or k.dtype!="bfloat16":
            raise ValueError("apa_ds1: pitched append requires TQ4 bf16 D128")
        S=_apa_ds1_integer(S,"S")
        pitch=_apa_ds1_pitch(k_row_stride,"k_row_stride")
        if S<=0:
            raise ValueError("apa_ds1: S must be positive")
        if (max(S,start+n)>min(capacity,self.capacity)
                or (v is not None and max(S,start+n)>v.shape[2])):
            raise ValueError("apa_ds1: S exceeds capacity")
        if S!=start+n:
            raise ValueError("packed append geometry/dtype/range mismatch")
        prefill=None
        if start or getattr(self,"_pitched_backing",None) is not None:
            backing=getattr(self,"_pitched_backing",None)
            if backing is not None or apa_packed.is_exact_k_source(self,k):
                apa_packed.check_exact_k(self,k)
            else:
                prefill=self._source() if self._source is not None else None
                if prefill is None:
                    raise ValueError("pitched transition requires the bound compact prefill source")
                self.check_source(prefill)
        opts=dict(S=S,k_row_stride=pitch,valid_rows=_apa_ds1_integer(valid_rows,"valid_rows"))
        _spo2.packed_append_pitched(k,self.codes,self.scales,self.rotation,self.boundaries,
                                    start,rows=rows,prefill=prefill,v=v,v_rows=v_rows,**opts)
        self._pitched_backing=k
        if S>start or prefill is not None:
            self.generation+=1
        self.valid_rows=S
        apa_packed.bind_exact_k(self,k)


def _pitched_workspace(packed,k,valid_rows,arm):
    if isinstance(packed,ApaSpq1Workspace):
        if packed.fmt!="tq4":
            raise ValueError(arm+" requires a current TQ4 packed workspace")
        apa_packed.check_exact_k(packed,k)
        if valid_rows!=packed.valid_rows:
            valid_rows=-1
        packed=packed.packed
    return packed,valid_rows


def _workspace_tuple(packed, k, fmt, refusal):
    """Resolve an ApaSpq1Workspace argument to its tuple after the R8 identity check."""
    if isinstance(packed,ApaSpq1Workspace):
        if packed.fmt!=fmt:
            raise ValueError(refusal)
        packed.check_source(k)
        packed=packed.packed
    return packed
# APA-P1-F1 R10 (P1R-F10): the dead first wrapper of
# _C.apa_selective_attention_sp_d1_packed and its assignment were removed; the
# name has one definition, _apa_spq4_entry below.
if _spo2 is not None and hasattr(_spo2,"packed_run"):
    _C.apa_spq1_dump=_spo2.packed_run
    _C.apa_spq1_rotate=_spo2.packed_rotate
# APA_SPQ1_END python_binding
# APA_SPQ4_BEGIN python_binding
# Prior art: none beyond the SPQ1 entry it wraps (keyword plumbing only).
# gqa_path="r2" (default) is the unchanged SPQ1.1 r2 packed path; "tc" routes
# INT4 GQA decode (2 <= H/KV <= 8, bf16) to the tensor-core path (spq4.cuh).
def _apa_spq4_entry(q,k,v,packed,scale,delta,is_causal=False,sinks=None,diagnostics=False,*,fmt,carry="partition",gqa_path="r2"):
    packed=_workspace_tuple(packed,k,fmt,"workspace format/valid rows mismatch; append explicitly before attention")
    return _spo2.packed_run(q,k,v,packed,scale,delta,is_causal,sinks,diagnostics,fmt=fmt,carry=carry,gqa_path=gqa_path)
if _spo2 is not None and hasattr(_spo2,"packed_run"):
    _C.apa_selective_attention_sp_d1_packed=_apa_spq4_entry
# APA_SPQ4_END python_binding
# APA_EB2B_BEGIN python_binding
# Prior art: KIVI (Liu et al. 2024), per-token V; ThriftAttention (Sharratt
# 2026), block precision; existing SPQ4 entry convention. Explicit entry,
# never selected by existing APIs. Signed int8 bits use uint8 storage.
# APA-P1-F1 R4 (P1R-F04): delta and carry are required keyword arguments
# (validated natively as EB3's: delta finite >= 0, carry "partition" or
# "row"); the values the launch site used to hard-code are delta=8.1,
# carry="row". No prior art claimed; argument plumbing.
if _spo2 is not None and hasattr(_spo2, "eb2b_run"):
    def apa_eb2b_quantize(v):
        return _spo2.eb2b_quantize(v)

    def apa_eb2b(q, k, v, vi, vs, packed, scale, fraction, *, delta, carry,
                 force_bf16=False, diagnostics=False, profile=False):
        packed = _workspace_tuple(packed, k, "tq4", "EB2b requires current TQ4 packed workspace")
        return _spo2.eb2b_run(q, k, v, vi, vs, packed, scale, fraction, delta=delta, carry=carry,
                              force_bf16=force_bf16, diagnostics=diagnostics, profile=profile)
    __all__ += ["apa_eb2b_quantize", "apa_eb2b"]
# APA_EB2B_END python_binding
# APA_EB3_BEGIN python_binding
# Prior art: existing SPQ4/EB2b entry convention (keyword plumbing only).
# Explicit opt-in entry for the EB3 variant-B latency path, present only in
# builds compiled with TC_APA_EB3; never selected by existing APIs.
# APA-P1-F1 R3 (P1R-F03): carry defaults to "partition", as the other packed
# wrappers; row carry stays available by explicit argument.
if _spo2 is not None and hasattr(_spo2, "eb3_run"):
    def apa_eb3(q, k, v, packed, scale, delta, *, sinks=None, carry="partition",
                diagnostics=False, poison=False, timeline=False, variant=0):
        packed = _workspace_tuple(packed, k, "tq4", "EB3 requires a current TQ4 packed workspace")
        return _spo2.eb3_run(q, k, v, packed, scale, delta, sinks, carry,
                             diagnostics, poison, timeline, variant)

    def apa_eb3_pitched(q, k, v, packed, scale, delta, *, S, valid_rows, k_row_stride=-1, v_row_stride=-1, sinks=None, carry="partition",
                diagnostics=False, poison=False, timeline=False, variant=0):
        packed,valid_rows=_pitched_workspace(packed,k,valid_rows,"EB3")
        return _spo2.eb3_run_pitched(q, k, v, packed, scale, delta, sinks, carry,
                             diagnostics, poison, timeline, variant,
                             S=S, k_row_stride=k_row_stride, v_row_stride=v_row_stride, valid_rows=valid_rows)

    def apa_eb3_resources():
        return _spo2.eb3_resources()
    __all__ += ["apa_eb3", "apa_eb3_pitched", "apa_eb3_resources"]
# APA_EB3_END python_binding
# APA_EB4_BEGIN python_binding
# Prior art: existing SPQ4/EB2b/EB3 entry convention (keyword plumbing only); KIVI (Liu et al. 2024) per-token
# int8 V; ThriftAttention (Sharratt 2026) block precision (tk8). Explicit opt-in entry for the EB4 tk8 path on
# EB3, present only in builds compiled with TC_APA_EB4; never selected by existing APIs.
if _spo2 is not None and hasattr(_spo2, "eb4_run"):
    # APA-P1-F1 R3 (P1R-F03): carry defaults to "partition".
    def apa_eb4(q, k, v, vi, vs, packed, scale, delta, fraction, *, sinks=None, carry="partition",
                force_bf16=False, inject=None, diagnostics=False, poison=False):
        packed = _workspace_tuple(packed, k, "tq4", "EB4 requires a current TQ4 packed workspace")
        return _spo2.eb4_run(q, k, v, vi, vs, packed, scale, delta, fraction, sinks, carry,
                             force_bf16, inject, diagnostics, poison)

    def apa_eb4_pitched(q, k, v, vi, vs, packed, scale, delta, fraction, *, S, valid_rows, k_row_stride=-1, v_row_stride=-1, vi_row_stride=-1, vs_row_stride=-1, sinks=None, carry="partition",
                force_bf16=False, inject=None, diagnostics=False, poison=False):
        packed,valid_rows=_pitched_workspace(packed,k,valid_rows,"EB4")
        return _spo2.eb4_run_pitched(q, k, v, vi, vs, packed, scale, delta, fraction, sinks, carry,
                             force_bf16, inject, diagnostics, poison,
                             S=S, k_row_stride=k_row_stride, v_row_stride=v_row_stride, vi_row_stride=vi_row_stride, vs_row_stride=vs_row_stride, valid_rows=valid_rows)

    def apa_eb4_resources():
        return _spo2.eb4_resources()
    __all__ += ["apa_eb4", "apa_eb4_pitched", "apa_eb4_resources"]
# APA_EB4_END python_binding
# APA-P1-F1 R9 (P1R-F09): in a build without TC_APA_PACKED the packed public
# functions exist and raise a clear error (not an AttributeError) before
# allocating anything. They are not added to __all__.
if _spo2 is None:
    def _packed_stub(name):
        def stub(*args, **kwargs):
            _require_packed_build(name)
        stub.__name__ = name
        return stub
    apa_eb2b_quantize = _packed_stub("apa_eb2b_quantize")
    apa_eb2b = _packed_stub("apa_eb2b")
    apa_eb3 = _packed_stub("apa_eb3")
    apa_eb3_pitched = _packed_stub("apa_eb3_pitched")
    apa_eb3_resources = _packed_stub("apa_eb3_resources")
    apa_eb4 = _packed_stub("apa_eb4")
    apa_eb4_pitched = _packed_stub("apa_eb4_pitched")
    apa_eb4_resources = _packed_stub("apa_eb4_resources")
# APA_SPO2_D1_END binding

from .apa_decode_session import ApaDecodeSession

__all__ += ["ApaDecodeSession"]
