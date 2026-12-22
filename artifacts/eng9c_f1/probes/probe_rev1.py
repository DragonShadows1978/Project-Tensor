"""ENG9C-REV1 CPU-only probes under eng8h_fakert.so (CUDA_VISIBLE_DEVICES=99).
Imports only tensor_cuda (0 hits in L58 CUDA_VISIBLE_DEVICES census).
"""
import hashlib
import json
import os
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "99", "L58: CUDA_VISIBLE_DEVICES must be 99"
pkg_dir = sys.argv[1]
label = sys.argv[2]
sys.path.insert(0, pkg_dir)

import numpy as np
import tensor_cuda as tc

so_path = os.path.abspath(tc._C.__file__)
so_sha256 = hashlib.sha256(open(so_path, "rb").read()).hexdigest()


def arr(vals, dtype=np.float32):
    a = np.asarray(vals, dtype=dtype)
    assert a.size and np.count_nonzero(a) and len(np.unique(a)) > 1
    return a


def T(vals, rg=False, dt="float32"):
    return tc.tensor(arr(vals), dtype=dt, requires_grad=rg)


def run_case(fn):
    try:
        out = fn()
        return {"outcome": "completed", "detail": out}
    except Exception as e:
        return {"outcome": "raised", "error_type": type(e).__name__, "message": str(e)}


results = {"label": label, "module": so_path, "module_sha256": so_sha256, "probes": {}}

# P1: Finding F1a -- apa_selective_train with q, k frozen and v active, scale_(v)
def p1_apa_v_only_write_v():
    tc._C.bp_kernel_2_set_variant("a")
    rng = np.random.default_rng(11)
    mk = lambda: arr((rng.standard_normal((1, 2, 5, 6)) * 0.1).astype(np.float32))
    q = tc.tensor(mk(), requires_grad=False)
    k = tc.tensor(mk(), requires_grad=False)
    kq = tc.tensor(mk(), requires_grad=False)
    v = tc.tensor(mk(), requires_grad=True)
    y = tc.apa_selective_train(q, k, kq, v, 0.4, 0.0, True)
    tc._C.scale_(v, 2.0)
    try:
        y.sum().backward()
        return {"outcome": "completed", "v_grad": v.grad is not None, "q_grad": q.grad is not None}
    except Exception as e:
        return {"outcome": "raised", "error_type": type(e).__name__, "message": str(e),
                "v_grad": v.grad is not None}


results["probes"]["P1_apa_q_k_frozen_v_active_write_v"] = p1_apa_v_only_write_v()

# P2: Finding F1b -- apa_selective_train variant "b" and "f_pass_a" (OUTPUT_DOT=false), scale_(output)
for var in ("b", "f_pass_a", "d"):
    def p2_apa_variant_write_out(vname=var):
        tc._C.bp_kernel_2_set_variant(vname)
        rng = np.random.default_rng(12)
        mk = lambda: arr((rng.standard_normal((1, 2, 5, 6)) * 0.1).astype(np.float32))
        q, k, v = (tc.tensor(mk(), requires_grad=True) for _ in range(3))
        kq = tc.tensor(mk(), requires_grad=False)
        y = tc.apa_selective_train(q, k, kq, v, 0.4, 0.0, True)
        tc._C.scale_(y, 2.0)
        tc._C.bp_kernel_2_set_variant("a")
        return run_case(y.sum().backward)
    results["probes"][f"P2_apa_variant_{var}_write_out"] = p2_apa_variant_write_out()

# P3a: R-S7 post-forward toggle (active at forward -> frozen before backward -> still refuses)
def p3a_toggle_freeze_after_forward():
    a, b = T([0.25, 0.5, 0.75], True), T([1.5, -0.5, 2.5], True)
    y = a * b
    a.requires_grad = False
    tc._C.scale_(b, 2.0)
    res = run_case(y.sum().backward)
    res["grads"] = {"a": a.grad is not None, "b": b.grad is not None}
    return res


results["probes"]["P3a_active_at_fwd_frozen_before_bwd"] = p3a_toggle_freeze_after_forward()

# P3b: R-S7 post-forward toggle (frozen at forward -> thawed before backward -> completes, no stale grad)
def p3b_toggle_thaw_after_forward():
    a, b = T([0.25, 0.5, 0.75], False), T([1.5, -0.5, 2.5], True)
    y = a * b
    a.requires_grad = True
    tc._C.scale_(b, 2.0)
    res = run_case(y.sum().backward)
    res["grads"] = {"a": a.grad is not None, "b": b.grad is not None}
    return res


results["probes"]["P3b_frozen_at_fwd_thawed_before_bwd"] = p3b_toggle_thaw_after_forward()

# P4: Multi-branch rollback where earlier closures accumulate into a leaf that ALSO participates in the failing op
def p4_multibranch_same_leaf_rollback():
    a = T([0.25, 0.5, 0.75], True)
    b = T([1.5, -0.5, 2.5], True)
    c = T([0.75, -1.25, 2.0], True)
    ((a * 2.0).sum() + (c * 3.0).sum()).backward()
    pa_before = int(a.grad.data_ptr())
    pc_before = int(c.grad.data_ptr())
    y = a * b
    tc._C.scale_(b, 2.0)
    # In reverse post-order of loss = y.sum() + (a * 5.0).sum() + (c * 4.0).sum(),
    # (c * 4.0) and (a * 5.0) run their backward closures BEFORE y (a * b) runs check_saved!
    loss = y.sum() + (a * 5.0).sum() + (c * 4.0).sum()
    res = run_case(loss.backward)
    pa_after = int(a.grad.data_ptr()) if a.grad is not None else None
    pc_after = int(c.grad.data_ptr()) if c.grad is not None else None
    res["restored_exact_ptrs"] = (pa_before == pa_after) and (pc_before == pc_after) and (b.grad is None)
    return res


results["probes"]["P4_multibranch_same_leaf_rollback"] = p4_multibranch_same_leaf_rollback()

# P5a: Second backward over same graph + clip_grad_norm_ + optimizer step
def p5a_second_backward_and_optim():
    a, b = T([0.25, 0.5, 0.75], True), T([1.5, -0.5, 2.5], True)
    opt = tc.optim.AdamW([a, b], lr=1e-2)
    y = a * b
    r1 = run_case(y.sum().backward)
    # scale_ on .grad (as clip_grad_norm_ does) does NOT touch a or b storage revision
    tc._C.scale_(a.grad, 0.5)
    r2 = run_case(y.sum().backward)
    opt.step()
    # Second backward on OLD graph after opt.step() mutated a, b -> refuses
    r3 = run_case(y.sum().backward)
    # Fresh forward after opt.step() -> completes
    opt.zero_grad()
    r4 = run_case((a * b).sum().backward)
    return {"bwd1": r1, "bwd2_after_grad_scale": r2, "bwd3_old_graph_after_step": r3, "bwd4_fresh_graph_after_step": r4}


results["probes"]["P5a_second_backward_and_optim"] = p5a_second_backward_and_optim()

# P5b: Checkpoint replay normal vs inner stale write during replay
def p5b_checkpoint_replay():
    x, w = T([0.25, 0.5, 0.75], True), T([1.5, -0.5, 2.5], True)
    ok = run_case(tc.checkpoint(lambda u, v: (u * v).exp(), x, w).sum().backward)

    c = T([0.75, -1.25, 2.0], True)
    (c * 2.0).sum().backward()
    pc_before = int(c.grad.data_ptr())

    def inner_stale(u):
        tmp = T([1.5, -0.5, 2.5], False)
        z = u * tmp
        tc._C.scale_(tmp, 2.0)
        return z

    x2 = T([0.25, 0.5, 0.75], True)
    out = tc.checkpoint(inner_stale, x2)
    loss = out.sum() + (c * 3.0).sum()
    stale = run_case(loss.backward)
    stale["outer_leaf_restored"] = (int(c.grad.data_ptr()) == pc_before) and (x2.grad is None)
    return {"normal_replay": ok, "inner_stale_replay": stale}


results["probes"]["P5b_checkpoint_replay"] = p5b_checkpoint_replay()

# P5c: attach_vjp callback mutating an upstream op's saved tensor mid-backward
def p5c_attach_vjp_mid_backward_write():
    a = T([0.25, 0.5, 0.75], True)
    t = T([1.5, -0.5, 2.5], False)
    c = T([0.75, -1.25, 2.0], True)
    (c * 2.0).sum().backward()
    pc_before = int(c.grad.data_ptr())
    u = a * t

    def cb(dy, active):
        tc._C.scale_(t, 2.0)
        return (dy,)

    z = tc.attach_vjp(T([0.5, 1.0, -2.0], False), [u], cb, name="mutate_upstream")
    loss = z.sum() + (c * 4.0).sum()
    res = run_case(loss.backward)
    res["c_restored"] = (int(c.grad.data_ptr()) == pc_before) and (a.grad is None)
    return res


results["probes"]["P5c_attach_vjp_mid_backward_write"] = p5c_attach_vjp_mid_backward_write()

# P5d: Self-alias with detached view (y = a * a.detach(), scale_(a)) and >64 parents in cat
def p5d_self_alias_and_gt64_parents():
    a = T([0.25, 0.5, 0.75], True)
    y = a * a.detach()
    tc._C.scale_(a, 2.0)
    alias_res = run_case(y.sum().backward)

    ts = [T([0.25, 0.5, 0.75], rg=(i == 68)) for i in range(70)]
    cat_out = tc.cat(ts, 0)
    w = T(np.linspace(0.1, 2.1, 210, dtype=np.float32), rg=False)
    z = cat_out * w
    gt64_ok = run_case(z.sum().backward)
    gt64_ok["p68_grad"] = ts[68].grad is not None and ts[0].grad is None

    z2 = tc.cat(ts, 0) * w
    tc._C.scale_(w, 2.0)
    gt64_refuse = run_case(z2.sum().backward)
    return {"self_detach_alias": alias_res, "gt64_parents_ok": gt64_ok, "gt64_parents_refuse": gt64_refuse}


results["probes"]["P5d_self_alias_and_gt64_parents"] = p5d_self_alias_and_gt64_parents()

print(json.dumps(results, indent=2))
