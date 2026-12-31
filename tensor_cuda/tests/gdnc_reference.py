"""Float64 gated delta rule and chunk boundary adjoints."""
# Yang, Kautz & Hatamizadeh (2024), Gated Delta Networks, decay-first rule.
# Yang, Wang, Zhang, Shen & Kim (2024), Parallelizing Linear Transformers with
# the Delta Rule over Sequence Length, WY formulation. flash-linear-attention
# (2024), chunked kernel precedent. Chen, Xu, Zhang & Guestrin (2016),
# Training Deep Nets with Sublinear Memory Cost, checkpointing.
# Local gated triangular solve, reverse derivation and NumPy implementation.
# Unverified — lead to check by titles.
import numpy as np


def _sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def _unit(x):
    return x / np.sqrt((x*x).sum(-1, keepdims=True) + 1e-6)


def _norm_grad(x, d):
    d = d.reshape(*x.shape[:-1], -1, x.shape[-1]).sum(-2)
    u = _unit(x)
    return (d - u * (d*u).sum(-1, keepdims=True)) / np.sqrt((x*x).sum(-1, keepdims=True) + 1e-6)


def _prepare(q, k, v, a, b, A_neg, dt_bias):
    rep = v.shape[2] // k.shape[2]
    Q = np.repeat(_unit(q), rep, 2) / np.sqrt(q.shape[-1])
    K = np.repeat(_unit(k), rep, 2)
    log_alpha = A_neg * np.logaddexp(0., a + dt_bias)
    return Q, K, v, log_alpha, _sigmoid(b)


def _pull(inputs, dQ, dK, dv, dg, dbeta):
    q, k, _, a, b, rate, bias = inputs
    da = dg * rate * _sigmoid(a + bias)
    beta = _sigmoid(b)
    db = dbeta * beta * (1 - beta)
    dr = (dg * np.logaddexp(0., a + bias)).sum((0, 1))
    return (_norm_grad(q, dQ / np.sqrt(q.shape[-1])), _norm_grad(k, dK),
            dv, da, db, dr, da.sum((0, 1)))


def _steps(inputs, state, tape=None):
    Q, K, v, g, beta = _prepare(*inputs)
    out = np.empty_like(v)
    for t in range(v.shape[1]):
        decay = np.exp(g[:, t, :, None, None])
        z = state * decay
        key = K[:, t, :, :, None]
        e = v[:, t] - (key * z).sum(-2)
        u = beta[:, t, :, None] * e
        if tape is not None:
            tape.append((state, z, e, u))
        state = z + key * u[..., None, :]
        out[:, t] = (Q[:, t, :, :, None] * state).sum(-2)
    return out, state


def recurrent_forward(q, k, v, a, b, A_neg, dt_bias, state0):
    return _steps((q, k, v, a, b, A_neg, dt_bias), state0)


def recurrent_backward(q, k, v, a, b, A_neg, dt_bias, state0, d_out, d_state):
    xs = q, k, v, a, b, A_neg, dt_bias
    tape = []
    _, state = _steps(xs, state0, tape)
    Q, K, v, g, beta = _prepare(*xs)
    dq, dk, dv, dg, dbeta = map(np.empty_like, (Q, K, v, g, beta))
    ds = d_state
    for t in reversed(range(v.shape[1])):
        prev, z, e, u = tape[t]
        dy = d_out[:, t, :, None, :]
        dq[:, t] = (state * dy).sum(-1)
        ds = ds + Q[:, t, :, :, None] * dy
        key = K[:, t, :, :, None]
        du = (ds * key).sum(-2)
        dbeta[:, t] = (du * e).sum(-1)
        de = du * beta[:, t, :, None]
        dv[:, t] = de
        dk[:, t] = (ds * u[..., None, :] - z * de[..., None, :]).sum(-1)
        dz = ds - key * de[..., None, :]
        dg[:, t] = (dz * z).sum((-2, -1))
        ds = dz * np.exp(g[:, t, :, None, None])
        state = prev
    return (*_pull(xs, dq, dk, dv, dg, dbeta), ds)


def _T(x):
    return x.swapaxes(-1, -2)


def _rows(xs, s):
    return tuple(x[:, s] for x in xs[:5]) + xs[5:]


def _factors(xs, entry):
    Q, K, V, g, b = (x.swapaxes(1, 2) for x in _prepare(*xs))
    p = g.cumsum(-1)
    r = np.exp(p)[..., None]
    D = np.tril(np.exp(np.tril(p[..., :, None] - p[..., None, :])))
    F = np.tril(D, -1)
    B = b[..., None]
    M = np.eye(p.shape[-1]) + B * F * (K @ _T(K))
    E = V - r * (K @ entry)
    U = np.linalg.solve(M, B * E)
    P = D * (Q @ _T(K))
    w = D[..., -1, :, None]
    return Q, K, B, r, D, F, M, E, U, P, w


def chunked_forward(q, k, v, a, b, A_neg, dt_bias, state0, C, *, save=False):
    xs = q, k, v, a, b, A_neg, dt_bias
    out = np.zeros_like(v)
    state = state0
    entries = []
    for t in range(0, v.shape[1], C):
        s = slice(t, t + C)
        if save:
            entries.append(state)
        Q, K, B, r, D, F, M, E, U, P, w = _factors(_rows(xs, s), state)
        out[:, s] = (r * (Q @ state) + P @ U).swapaxes(1, 2)
        state = r[..., -1:, :] * state + _T(K) @ (w * U)
    if save:
        return out, state, (xs, tuple(entries))
    return out, state


def _reverse(xs, entry, dy, ds):
    Q, K, B, r, D, F, M, E, U, P, w = _factors(xs, entry)
    dP = dy @ _T(U)
    dU = _T(P) @ dy + w * (K @ ds)
    Z = np.linalg.solve(_T(M), dU)
    dM = -np.tril(Z @ _T(U), -1)
    dv = B * Z
    gram = K @ _T(K)
    dbeta = (Z * E).sum(-1) + (dM * F * gram).sum(-1)
    dG = dM * B * F
    dQ = (r * dy) @ _T(entry) + (D * dP) @ K
    dK = ((w * U) @ _T(ds) + _T(D * dP) @ Q + (dG + _T(dG)) @ K
          - (r * dv) @ _T(entry))
    dp = (r * (dy * (Q @ entry) - dv * (K @ entry))).sum(-1)
    dp[..., -1] += r[..., -1, 0] * (entry * ds).sum((-2, -1))
    dD = dP * (Q @ _T(K)) + dM * B * gram
    dD[..., -1, :] += (U * (K @ ds)).sum(-1)
    dp += (D * dD).sum(-1) - (D * dD).sum(-2)
    dg = dp[..., ::-1].cumsum(-1)[..., ::-1]
    de = r[..., -1:, :] * ds + _T(Q) @ (r * dy) - _T(K) @ (r * dv)
    grads = _pull(xs, *(x.swapaxes(1, 2) for x in (dQ, dK, dv, dg, dbeta)))
    return grads, de


def chunked_backward(q, k, v, a, b, A_neg, dt_bias, state0, d_out, d_state, C, *, saved=None):
    if saved is None:
        saved = chunked_forward(q, k, v, a, b, A_neg, dt_bias, state0, C, save=True)[2]
    xs, entries = saved
    grads = tuple(map(np.zeros_like, xs))
    ds = d_state
    for i in reversed(range(len(entries))):
        s = slice(i * C, (i + 1) * C)
        entry = entries[i]
        local, ds = _reverse(_rows(xs, s), entry, d_out[:, s].swapaxes(1, 2), ds)
        for dst, src in zip(_rows(grads, s), local):
            dst += src
    return (*grads, ds)
