"""ENG9 S0-A CPU probe rows (GPU hidden, host-memory runtime stand-in preloaded); one row per process."""
# Prior art: barrier-forced thread interleavings (ordinary practice; CHESS, Musuvathi et al., 2008, is related and
# not used; unverified -- lead to check); the host stand-in is this repository's eng8_fakert.c (ENG8 S0).
import json
import sys
import threading

import numpy as np

ROW = sys.argv[2]
sys.path.insert(0, sys.argv[1])
import tensor_cuda as tc  # noqa: E402


def arr(values):
    a = np.asarray(values, dtype=np.float32)
    assert a.size and np.count_nonzero(a) and len(np.unique(a)) > 1, "L19: probe array nonzero and non-constant"
    return a


def outcome(fn):
    try:
        fn()
        return {"raised": None}
    except Exception as e:  # noqa: BLE001
        return {"raised": type(e).__name__, "message": str(e)}


def run():
    rec = {"row": ROW, "grad_enabled_at_start": tc.is_grad_enabled()}
    if ROW == "i1_mul_inplace_after_forward":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        y = a * b
        rec["b_revision_forward"] = b.revision
        tc._C.scale_(b, 2.0)
        rec["b_revision_before_backward"] = b.revision
        rec["backward"] = outcome(lambda: y.sum().backward())
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i1_control_attach_vjp_refuses":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        value = tc.tensor(arr([1.0, 2.0, 3.0]))
        y = tc.attach_vjp(value, [a], lambda dy, need: (dy,), name="probe")
        rec["a_revision_forward"] = a.revision
        tc._C.scale_(a, 2.0)
        rec["a_revision_before_backward"] = a.revision
        rec["backward"] = outcome(lambda: y.sum().backward())
    elif ROW == "i1_control_checkpoint_refuses":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        y = tc.checkpoint(lambda t: t * t, a)
        tc._C.scale_(a, 2.0)
        rec["backward"] = outcome(lambda: y.sum().backward())
    elif ROW == "i1_external_write_then_mark_modified":
        import ctypes
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        y = a * b
        rec["b_revision_forward"] = b.revision
        new = arr([7.0, 8.0, 9.0])
        ctypes.memmove(b.data_ptr(), new.ctypes.data, new.nbytes)
        b.mark_modified()
        rec["b_values_before_backward"] = b.numpy().tolist()
        rec["b_revision_before_backward"] = b.revision
        rec["backward"] = outcome(lambda: y.sum().backward())
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i1_output_saved_exp":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        y = a.exp()
        rec["y_revision_forward"] = y.revision
        tc._C.scale_(y, 2.0)
        rec["y_revision_before_backward"] = y.revision
        rec["backward"] = outcome(lambda: y.sum().backward())
    elif ROW == "i2_frozen_leaf_add":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=False)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        (a + b).sum().backward()
        rec["a_requires_grad"] = a.requires_grad
        rec["a_grad_defined"] = a.grad is not None
        rec["b_grad_defined"] = b.grad is not None
    elif ROW == "i2_frozen_leaf_mul":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=False)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        (a * b).sum().backward()
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i2_frozen_nonleaf":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        with tc.no_grad():
            c = a * 2.0
        rec["c_requires_grad"] = c.requires_grad
        (c * b).sum().backward()
        rec["c_grad_defined"] = c.grad is not None
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i2_frozen_at_forward_unfrozen_before_backward":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=False)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        y = (a * b).sum()
        a.requires_grad = True
        y.backward()
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i2_active_at_forward_frozen_before_backward":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        y = (a * b).sum()
        a.requires_grad = False
        y.backward()
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i2_control_attach_vjp_frozen_slot":
        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=False)
        b = tc.tensor(arr([4.0, 5.0, 6.0]), requires_grad=True)
        value = tc.tensor(arr([1.0, 2.0, 3.0]))
        seen = {}

        def vjp(dy, need):
            seen["need"] = list(need)
            return (None, dy)
        y = tc.attach_vjp(value, [a, b], vjp, name="probe")
        y.sum().backward()
        rec["needs_input_grad"] = seen.get("need")
        rec["a_grad_defined"] = a.grad is not None
    elif ROW == "i3_no_grad_leaks_across_threads":
        bar = threading.Barrier(2, timeout=30)
        seen = {}

        def holder():
            with tc.no_grad():
                bar.wait()
                bar.wait()

        def observer():
            bar.wait()
            seen["observer_grad_enabled_while_other_thread_in_no_grad"] = tc.is_grad_enabled()
            a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
            seen["observer_op_requires_grad"] = (a * 2.0).requires_grad
            bar.wait()
        ts = [threading.Thread(target=holder), threading.Thread(target=observer)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        rec.update(seen)
        rec["grad_enabled_after"] = tc.is_grad_enabled()
    elif ROW == "i3_lost_update":
        bar = threading.Barrier(2, timeout=30)
        seen = {}

        def holder():
            with tc.no_grad():
                bar.wait()
                bar.wait()
            bar.wait()

        def setter():
            bar.wait()
            tc._C.set_grad_enabled(False)
            seen["setter_after_own_set"] = tc.is_grad_enabled()
            bar.wait()
            bar.wait()
            seen["setter_after_other_thread_exit"] = tc.is_grad_enabled()
        ts = [threading.Thread(target=holder), threading.Thread(target=setter)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        rec.update(seen)
    elif ROW == "i3_checkpoint_forward_leaks":
        bar = threading.Barrier(2, timeout=30)
        seen = {}

        def fn(t):
            bar.wait()
            bar.wait()
            return t * 2.0

        def holder():
            a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
            seen["checkpoint_out_requires_grad"] = tc.checkpoint(fn, a).requires_grad

        def observer():
            bar.wait()
            seen["observer_grad_enabled_during_checkpoint_forward"] = tc.is_grad_enabled()
            bar.wait()
        ts = [threading.Thread(target=holder), threading.Thread(target=observer)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        rec.update(seen)
    elif ROW == "i3_checkpoint_replay_leaks":
        bar = threading.Barrier(2, timeout=30)
        seen = {"replays": 0}

        def fn(t):
            if tc.is_grad_enabled():
                seen["replays"] += 1
                bar.wait()
                bar.wait()
            return t * 2.0

        a = tc.tensor(arr([1.0, 2.0, 3.0]), requires_grad=True)
        y = tc.checkpoint(fn, a).sum()

        entered = threading.Event()

        def runner():
            entered.wait(30)
            y.backward()

        def observer():
            with tc.no_grad():
                seen["observer_mode_entering"] = tc.is_grad_enabled()
                entered.set()
                bar.wait()
                seen["observer_grad_enabled_in_own_no_grad_during_replay"] = tc.is_grad_enabled()
                bar.wait()
        to = threading.Thread(target=observer)
        to.start()
        tr = threading.Thread(target=runner)
        tr.start()
        tr.join(60)
        to.join(60)
        rec.update(seen)
    elif ROW in ("i2_eng8h_frozen_after_construction_host", "i2_eng8h_initially_frozen_host"):
        a = tc._C.tensor(np.zeros((0,), np.float32), "cpu", ROW.endswith("construction_host"))
        b = tc._C.tensor(np.asarray([1.0], np.float32), "cpu", True)
        y = a + b
        a.requires_grad = False
        rec["backward"] = outcome(lambda: y.backward())
        rec["a_grad_defined"] = a.grad is not None
        rec["b_grad_defined"] = b.grad is not None
    else:
        raise SystemExit("unknown row " + ROW)
    return rec


print("ENG9S0AROW " + json.dumps(run()), flush=True)
