"""tc_signal: TensorCUDA add-on for signal ops (P1T-M2: Conv1d T2, ConvTranspose1d T3).

A separate package next to `tensor_cuda/` (David, 2026-10-12: keep core free of these kernels). It consumes any DLPack
CUDA producer (TensorCUDA tensors once M1 lands, torch tensors for testing), computes in fp32 on the legacy default
stream, deterministically (no atomics, no fast-math, cuBLAS in default math mode), and allocates outputs and scratch
through the module allocator (`set_allocator`). Usage: `PYTHONPATH=<Project-Tensor>/tc_signal`, then
`import tc_signal`.

API (exact, order P1T-M2):
    conv1d(x, w, b=None, *, stride=1, padding=0, dilation=1, groups=1, out=None)
    conv_transpose1d(x, w, b=None, *, stride=1, padding=0, output_padding=0, dilation=1, groups=1, out=None)
    set_allocator(fn)   # fn(shape: tuple) -> fp32 CUDA DLPack tensor; returns the previous allocator

Semantics are ONNX Conv / ConvTranspose (1-D): x [N, C_in, T]; conv1d w [C_out, C_in/groups, K]; conv_transpose1d
w [C_in, C_out/groups, K]; b [C_out] or None; padding an int or (pad_begin, pad_end).

Prior art: ONNX Conv/ConvTranspose operator specs (semantics); DLPack (dmlc/dlpack v1.3) and the Python array API
data-interchange protocol (operand exchange); im2col (Chellapilla, Puri & Simard 2006) and gather-form transposed
convolution (Dumoulin & Visin 2016) for the kernels (see src/conv.cu). The pluggable allocator callback mirrors CuPy's
`cupy.cuda.set_allocator` (CuPy, 2017-), which also returns control of allocation to the caller; ours differs in that
the allocator returns a DLPack tensor, not a raw pointer.
"""
from __future__ import annotations

import atexit
import operator
import sys

from . import _tc_signal as _C

__all__ = ['conv1d', 'conv_transpose1d', 'set_allocator', 'synchronize']

_SET_ALLOCATOR_HINT = ('call tc_signal.set_allocator(fn), where fn(shape: tuple) returns a float32 CUDA tensor that '
                       'implements __dlpack__ (for example lambda s: torch.empty(s, device="cuda"))')


def _default_allocator(shape):
    """`tensor_cuda.empty(*shape, dtype="float32")` (added by P1T-M1). Raises RuntimeError naming set_allocator when
    tensor_cuda is not importable, lacks `empty`, or its tensors do not export DLPack yet."""
    try:
        import tensor_cuda
    except ImportError as e:
        raise RuntimeError(f'tc_signal: the default allocator needs tensor_cuda.empty, but tensor_cuda is not '
                           f'importable ({e}); {_SET_ALLOCATOR_HINT}') from e
    empty = getattr(tensor_cuda, 'empty', None)
    if empty is None:
        raise RuntimeError('tc_signal: the default allocator needs tensor_cuda.empty (P1T-M1), which this '
                           f'tensor_cuda does not have; {_SET_ALLOCATOR_HINT}')
    t = empty(*shape, dtype='float32')
    if not hasattr(t, '__dlpack__'):
        raise RuntimeError('tc_signal: tensor_cuda.empty returned a tensor without __dlpack__ (P1T-M1 DLPack export '
                           f'missing); {_SET_ALLOCATOR_HINT}')
    return t


_allocator = _default_allocator


def _grad_context(inputs):
    tc = sys.modules.get("tensor_cuda")
    tensor_type = getattr(tc, "Tensor", ())
    if any(issubclass(type(x), tensor_type) and x.requires_grad for x in inputs) and tc.is_grad_enabled():
        return tc
    return None


def _refuse_no_backward(name, *inputs, out=None):
    if _grad_context(inputs) is not None:
        raise RuntimeError(f"tc_signal: {name}: no backward yet")
    destinations = out if isinstance(out, (tuple, list)) else (out,)
    if _grad_context(destinations) is not None:
        raise RuntimeError(f"tc_signal: {name}: out cannot require grad")


def _recording(name, out, *inputs):
    # Reverse-mode recording (Linnainmaa, 1970) and saved-input checks
    # (PyTorch autograd, 2019) through BWD-R1. Here the inference allocator
    # stays independent and the tracked path owns its destination.
    tc = _grad_context(inputs)
    if tc is None:
        # BWD-F1 H1 (audit BWDA-F06): frozen inputs take the untracked path, which used to write an `out=` that
        # requires grad without recording anything. Refuse that destination exactly as the four refused ops do
        # (_refuse_no_backward above: RuntimeError "out cannot require grad", under grad mode only), before any work.
        # Prior art: PyTorch refuses an out= tensor that requires grad under grad mode ("functions with out=...
        # arguments don't support automatic differentiation"); unverified -- lead to check. Ours: the reuse of the
        # refused ops' rule.
        destinations = out if isinstance(out, (tuple, list)) else (out,)
        if _grad_context(destinations) is not None:
            raise RuntimeError(f"tc_signal: {name}: out cannot require grad")
        return None
    if out is not None:
        raise ValueError(f"tc_signal: {name}: out= is unsupported when recording gradients")
    if any(x is not None and not issubclass(type(x), tc.Tensor) for x in inputs):
        raise TypeError(f"tc_signal: {name}: recording gradients requires TensorCUDA operands")
    if not callable(getattr(tc, "attach_vjp", None)):
        raise RuntimeError(f"tc_signal: {name}: recording gradients requires TensorCUDA with attach_vjp (BWD-R1)")
    return tc


def set_allocator(fn):
    """Set the allocator used for outputs (out=None) and im2col scratch: fn(shape: tuple) -> fp32 CUDA DLPack tensor of
    exactly that shape. Returns the previous allocator. `None` restores the default (tensor_cuda.empty)."""
    global _allocator
    if fn is not None and not callable(fn):
        raise TypeError(f'tc_signal.set_allocator: expected a callable or None, got {type(fn).__name__}')
    prev = _allocator
    _allocator = _default_allocator if fn is None else fn
    return prev


def _int(name, v):
    if isinstance(v, bool):
        raise TypeError(f'tc_signal: {name} must be an int, got bool')
    try:
        return operator.index(v)
    except TypeError:
        raise TypeError(f'tc_signal: {name} must be an int, got {type(v).__name__}') from None


def _pads(padding):
    if isinstance(padding, (tuple, list)):
        if len(padding) != 2:
            raise ValueError(f'tc_signal: padding must be an int or (pad_begin, pad_end), got {padding!r}')
        return _int('padding[0]', padding[0]), _int('padding[1]', padding[1])
    p = _int('padding', padding)
    return p, p


def _attach_conv(tc, name, value, x, w, b, transposed, attrs):
    # BWD-R2 (2026) and PyTorch autograd (Paszke et al., 2019): list saved
    # operands for revision checks. Here a biasless call reserves slot 2
    # with a frozen alias of an already listed input. The hook takes tensors.
    inputs = (x, w, x.detach() if b is None else b)
    value.mark_modified()

    def vjp(dy, needs_input_grad):
        dx, dw, db = (
            tc.empty(*shape, dtype='float32', device=x.device) if active else None
            for shape, active in zip((x.shape, w.shape, (dy.shape[1],)), needs_input_grad)
        )
        col, part = _C._conv_backward_scratch(transposed, x.shape, w.shape, dy.shape, attrs) if dw is not None else (0, 0)
        scratch = [tc.empty(size, dtype='float32', device=x.device) if size else None for size in (col, part)]
        _C._conv_backward_run(transposed, x, w, dy, dx, dw, db, *scratch, attrs)
        for grad in (dx, dw, db):
            if grad is not None:
                grad.mark_modified()
        return dx, dw, db

    return tc.attach_vjp(value, inputs, vjp, name=name)


def conv1d(x, w, b=None, *, stride=1, padding=0, dilation=1, groups=1, out=None):
    """ONNX Conv, 1-D: y[n, o, t] = b[o] + sum_{c in group(o), k} w[o, c, k] * x_pad[n, c, t*stride + k*dilation].

    x [N, C_in, T], w [C_out, C_in/groups, K], b [C_out] or None (fp32 CUDA DLPack producers or capsules).
    Output [N, C_out, (T + pb + pe - dilation*(K-1) - 1)//stride + 1], written into `out` if given, else allocated
    through the module allocator. Returns `out`.

    With grad mode enabled and any TensorCUDA operand requiring grad, returns a fresh TensorCUDA tensor with
    first-order fp32 gradients for x, w and optional b. Tracked calls require TensorCUDA operands, refuse `out=`,
    and allocate output and scratch on the operand device independently of `set_allocator`."""
    pb, pe = _pads(padding)
    s, d, g = _int('stride', stride), _int('dilation', dilation), _int('groups', groups)
    tc = _recording("conv1d", out, x, w, b)
    if tc is not None:
        xc, wc, bc, shape, size = _C.conv1d_plan(x, w, b, s, pb, pe, d, g)
        value = tc.empty(*shape, dtype='float32', device=x.device)
        scratch = tc.empty(size, dtype='float32', device=x.device) if size else None
        _C.conv1d_run(xc, wc, bc, value, scratch, s, pb, pe, d, g)
        return _attach_conv(tc, "conv1d", value, x, w, b, False, (s, pb, pe, 0, d, g))
    xc, wc, bc, out_shape, scratch_numel = _C.conv1d_plan(x, w, b, s, pb, pe, d, g)
    if out is None:
        out = _allocator(tuple(out_shape))
    scratch = _allocator((scratch_numel,)) if scratch_numel > 0 else None
    _C.conv1d_run(xc, wc, bc, out, scratch, s, pb, pe, d, g)
    return out


def conv_transpose1d(x, w, b=None, *, stride=1, padding=0, output_padding=0, dilation=1, groups=1, out=None):
    """ONNX ConvTranspose, 1-D (gather form, deterministic): x [N, C_in, T], w [C_in, C_out/groups, K] (ONNX layout),
    b [C_out] or None. Output [N, C_out, stride*(T-1) + output_padding + dilation*(K-1) + 1 - pb - pe], written into
    `out` if given, else allocated through the module allocator. Returns `out`.

    With grad mode enabled and any TensorCUDA operand requiring grad, returns a fresh TensorCUDA tensor with
    first-order fp32 gradients for x, w and optional b, including the resolved output-padding extent. Tracked calls
    require TensorCUDA operands, refuse `out=`, and allocate on the operand device independently of `set_allocator`."""
    pb, pe = _pads(padding)
    s, op, d, g = (_int('stride', stride), _int('output_padding', output_padding), _int('dilation', dilation),
                   _int('groups', groups))
    tc = _recording("conv_transpose1d", out, x, w, b)
    if tc is not None:
        xc, wc, bc, shape = _C.conv_transpose1d_plan(x, w, b, s, pb, pe, op, d, g)
        value = tc.empty(*shape, dtype='float32', device=x.device)
        _C.conv_transpose1d_run(xc, wc, bc, value, s, pb, pe, op, d, g)
        return _attach_conv(tc, "conv_transpose1d", value, x, w, b, True, (s, pb, pe, op, d, g))
    xc, wc, bc, out_shape = _C.conv_transpose1d_plan(x, w, b, s, pb, pe, op, d, g)
    if out is None:
        out = _allocator(tuple(out_shape))
    _C.conv_transpose1d_run(xc, wc, bc, out, s, pb, pe, op, d, g)
    return out


def synchronize():
    """Wait until the legacy default stream has passed every tc_signal launch queued so far, then release every consumed
    operand tc_signal still holds (P1T-FIX1, F01 deferred release; see README "Streams and lifetimes").

    tc_signal keeps each call's consumed DLPack managers (inputs, outputs, scratch) alive until the legacy stream has
    passed that call, and releases completed ones at the start of the next tc_signal call. Call synchronize() to release
    them now (for example before measuring memory, or before handing a producer's memory back by other means). It
    synchronizes the legacy stream of the current device and of every device with pending operands (stream syncs, not a
    device-wide sync).

    Errors (P1T-FIX2, N1): a CUDA failure is never reported as success. RuntimeError, naming the CUDA error, when
    - the current-device query (cudaGetDevice) fails, for example on a machine with no usable CUDA device, even when
      nothing is pending;
    - a device's legacy stream cannot be synchronized (its pending operands are then deliberately leaked, never
      released early);
    - an earlier release that could not raise failed (the fallback sync or the bound drain inside a tc_signal call); such
      a failure is raised once, by the next synchronize().
    MemoryError if the error message itself cannot be allocated. Prior art: torch.cuda.synchronize /
    cupy.cuda.Stream.synchronize (API shape only).

    P1T-FIX5: (V5-02) A failed completion-event query in an earlier call's drain, and a failed completion-event
    record, are among the earlier failures raised here, exactly once.

    P1T-FIX6: (V6-01) synchronize() never waits for another thread. FIX5 made it wait for producer releases already
    running on other threads; a caller holding a lock that such a release needed then deadlocked (round-6 review). A
    release that another thread's tc_signal call already started is that call's release and finishes on that thread;
    synchronize() releases what is still pending. Only the interpreter-exit hook waits for other threads (see
    _release_pending_at_exit). (V6-03) If the RuntimeError's message cannot be allocated, MemoryError is raised and the
    CUDA failures it would have named are kept: the next synchronize() raises them, once. Arguments: none (any argument
    raises TypeError without any of its methods being called)."""
    _C.synchronize()


# P1T-FIX5 (round-5 review V5-01) knob: seconds the exit hook waits for producer callbacks still running on other
# threads before its first stderr diagnostic; another line follows each time the time waited doubles. It never bounds
# the wait (a bounded return let CPython finalize under a running deleter and abort: round-3 V3-01 in core, round-5
# V5-01 here). A callback normally takes microseconds. Same knob and schedule as core's _DLPACK_SHUTDOWN_WAIT_S.
# P1T-FIX7 (round-7 review V7-01): diagnostics only, and NEVER able to stop the exit close-and-wait. The hook passes the
# knob as is to the native exit entry, which reads a float or an int (subclasses included) without calling any of its
# Python methods; anything else (None, a str, an object with __float__, an int beyond the double range) or a deleted
# knob uses the default below and the close and the wait still happen (stderr says the default was used). Initial value:
# the native default (src/tuning.h kExitDiagDefaultS), so the two cannot drift apart.
_RELEASE_EXIT_DIAG_S = _C._RELEASE_EXIT_DIAG_DEFAULT_S
_SYNCHRONIZE = _C.synchronize


def _exit_release(C):
    """The exit hook's release: _C._exit_synchronize, or the replacement when `C.synchronize` is not tc_signal's own."""
    release = C.synchronize
    if release is _SYNCHRONIZE:
        release = C._exit_synchronize
    release()


def _release_pending_at_exit():
    """atexit hook (runs before CPython marks the runtime finalizing; GIL held). Registered through the native runner
    `_C._exit_hook_runner` (see below).

    1. synchronize(): release whatever is still pending (P1T-FIX6: it does not wait for other threads; step 2 does).
       P1T-FIX2 (N1): an error is never swallowed silently; it is LOGGED to stderr (one line) and not raised (an
       exception from an atexit callback cannot be handled by anyone). Operands without a completion proof stay
       deliberately leaked; there is nothing else safe to do at exit.
    2. P1T-FIX5 (round-5 review V5-01): close the add-on's release admission for good, then wait, GIL released and
       with NO time bound, until no admitted producer callback of another thread is running: a deleter call (immediate
       release of a refused call, next-call drain, synchronize, bound drain, fallback sync), the drop of a capsule's
       last reference (its destructor is producer code), or a producer __dlpack__ / __dlpack_device__ call.
       Interpreter finalization therefore never starts under a running callback. From here on every later deleter call
       and capsule drop is deliberately leaked (counted in pending_stats() 'deleters_leaked_after_close' /
       'capsules_kept_after_close') and every later producer __dlpack__ call is refused (RuntimeError,
       'callbacks_refused_after_close'): no add-on code enters Python for them. Callbacks on this thread's own stack
       are excluded (the hook may be called from inside one). After _RELEASE_EXIT_DIAG_S seconds a line goes to stderr,
       then another each time the time waited doubles.
       P1T-FIX6: this is the ONLY place tc_signal waits for another thread, and the wait's contract is: the exiting
       thread must not hold a lock that such an admitted callback needs (the rule CPython applies when it joins
       non-daemon threads at exit; atexit callbacks normally run with no application lock held).
       Consequence: a producer deleter, capsule destructor or __dlpack__ that never returns makes interpreter exit wait
       for it. That is the producer's contract violation (a DLPack deleter must return); waiting is the honest outcome,
       an early return aborts the process (rc -6, "FATAL: exception not rethrown"). Ctrl-C does not interrupt the wait;
       SIGTERM / SIGKILL still end the process.

    P1T-FIX7 (round-7 review V7-01, sweep (i)): diagnostic configuration never gates exit quiescence. Step 2 is
    reached on every path that runs any statement of this hook:
      * step 1 runs inside try / finally and step 2 is the finally: an Exception from synchronize() is logged after
        the close; a BaseException (KeyboardInterrupt, SystemExit) still closes and waits, then propagates;
      * the knob is never converted here: it is passed as is (a deleted knob passes None), so no float(), __float__ or
        OverflowError can run before the close (FIX6 called float(knob): 1 << 4096 raised OverflowError, the close was
        skipped, and a finite deleter still running on a daemon thread aborted the process, rc 134);
      * the finally block reads the knob (a deleted knob is caught as NameError and passes None) and makes one call, the
        native close; nothing touches stderr before the close: every log line is written after it, each guarded.
    An exception that escapes the hook before its close is handled by the runner that atexit actually calls
    (_C._exit_hook_runner): when this hook raises before closing, the runner runs step 1 (synchronize(), a failure
    logged), closes admission and waits itself, logs any recorded CUDA failure nobody reported, and re-raises. That covers the asynchronous case a Python function cannot: CPython 3.12
    delivers a pending Ctrl-C at a frame's first instruction (RESUME), after a call returns and at a backward jump (the
    jump out of an except handler is one), so a KeyboardInterrupt can arrive before any statement of this hook runs.
    After a MemoryError from step 1 (V6-03: its CUDA failures are kept), synchronize() is called once more after the
    close, so the kept failures are logged too (after the close it releases nothing; late releases are leaked).
    P1T-FIX7 (lead send-back L1): every wait of exit is diagnosed on stderr, never silent: the wait of step 2 (also
    its polling fallback when the lifecycle mutex fails), and the device syncs of step 1 (while the native runner runs,
    each is preceded by a polled wait that writes a line after _RELEASE_EXIT_DIAG_S, then each time the time waited
    doubles); pending_stats() exit_wait_poll_diagnostics / exit_device_wait_diagnostics count them.
    P1T-FIX8 (round-8 review V8-02): a CUDA failure on a P1-T path, diagnostic code included, is reported at exit
    too, even when its report cannot allocate. The native runner is the last reader: after this hook (whether it
    returned or raised) and after the close and the wait, it writes, with C stdio, the records nobody raised and any
    report synchronize() raised here that this hook could not write (a MemoryError while building its line, stderr
    None or raising): the full report, or an allocation-free summary of the count and the first record (call,
    purpose, device, error name). This hook acknowledges, with _C._exit_report_written(), that it wrote its lines.
    (V8-01) A failed call of the device wait's own marker event is recorded and raised like any other CUDA failure, and
    the wait is then diagnosed by a watchdog thread; "finished" is printed only after completion was proved.
    Never raises, except a BaseException that arrived during it (after the close). Prior art: CPython's atexit, which
    itself prints (not raises) a callback's exception and runs the rest (taken: log-don't-raise); Python's try / finally
    guarantee, also for KeyboardInterrupt (language reference, "The try statement"); core's
    tensor_cuda._dlpack_shutdown_hook (P1T-FIX2 N5 / P1T-FIX3 V3-01), whose close-then-wait design and diagnostic
    schedule this reuses (see src/dlpack_operand.cpp, release lifecycle)."""
    C = _C
    knob = None
    missing = False
    sync_error = close_error = result = None
    try:
        _exit_release(C)
    except Exception as e:  # noqa: BLE001  (logged after the close, below)
        sync_error = e
    finally:
        # V7-01: plain loads and one call; the close and the wait happen whatever the knob holds.
        try:
            knob = _RELEASE_EXIT_DIAG_S
        except NameError:
            missing = True
        try:
            result = C._exit_close_admission(knob)
        except Exception as e:  # noqa: BLE001  (only after the close and the wait: building the result failed)
            close_error = e
    lines = []
    if isinstance(sync_error, MemoryError):
        try:
            _exit_release(C)  # the failures V6-03 kept when the first message could not be allocated
        except Exception as e:  # noqa: BLE001
            lines.append(f'tc_signal: synchronize() at exit, called again after the close to report what the '
                         f'MemoryError hid, raised {type(e).__name__}: {e}')
    if sync_error is not None:
        lines.insert(0, f'tc_signal: synchronize() at exit failed ({type(sync_error).__name__}: {sync_error}); operands '
                        f'without a completion proof were deliberately leaked, not released')
    if close_error is not None:
        lines.append(f'tc_signal: exit hook: admission was closed and the wait finished, then building its result failed '
                     f'({type(close_error).__name__}: {close_error})')
    if result is not None:
        if result['first_diag_default_used'] and (missing or knob is not None):
            kind = type(knob)
            what = ('was deleted' if missing else 'holds an int beyond the range of a C double'
                    if issubclass(kind, int) else f'holds a {kind.__name__} (not a float or an int)')
            lines.append(f'tc_signal: _RELEASE_EXIT_DIAG_S {what}; the exit wait used the default first-diagnostic '
                         f'delay of {result["first_diag_s"]:g} s (the close and the wait are never affected)')
        if result['overran']:
            lines.append(f'tc_signal: the producer callback(s) admitted before exit finished after '
                         f'{result["waited_us"] / 1e6:.1f} s; interpreter exit continues')
    written = True
    for line in lines:
        try:
            sys.stderr.write(line + '\n')
            sys.stderr.flush()
        except Exception:  # noqa: BLE001  (stderr may already be closed at exit)
            written = False
    if written:
        # P1T-FIX8 (V8-02): every line is out, including any report synchronize() raised here; the native runner, the
        # last reader at exit, then does not write that report's allocation-free summary again.
        try:
            C._exit_report_written()
        except Exception:  # noqa: BLE001  (a _C without it: the runner writes the summary, a harmless repeat)
            pass


# P1T-FIX7 (V7-01): registered through the native runner, not directly: atexit calls _C._exit_hook_runner(hook), which
# calls the hook and, only if the hook raised before closing (for example a Ctrl-C delivered at its first bytecode),
# closes and waits itself. To remove it: atexit.unregister(tc_signal._C._exit_hook_runner).
atexit.register(_C._exit_hook_runner, _release_pending_at_exit)


from ._lstm import lstm  # noqa: E402,F401  (P1T-M3: tc_signal/_lstm.py)
__all__.append('lstm')


from ._norms import group_norm, instance_norm1d, layer_norm  # noqa: E402  (P1T-M4, T5)
from ._small import reflection_pad1d, rint, upsample_nearest1d  # noqa: E402  (P1T-M4, T6)
__all__ += ['instance_norm1d', 'layer_norm', 'group_norm', 'upsample_nearest1d', 'reflection_pad1d', 'rint']


# BWD-R4b item 2: public dX / dW / dB of both convolutions over BWD-R3's private kernels (tc_signal/_conv_backward.py).
from ._conv_backward import conv1d_backward, conv_transpose1d_backward  # noqa: E402
__all__ += ['conv1d_backward', 'conv_transpose1d_backward']
