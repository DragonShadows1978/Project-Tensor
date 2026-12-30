"""Synthetic operands and decay-first Gated DeltaNet oracles."""
# Yang, Kautz and Hatamizadeh (2024), Gated Delta Networks, recurrent form.
# Project-Tensor kernels.cu:9625-9642 (2026), normalization and gate conventions.
# Local NumPy and engine evaluators. Unverified — lead to check.
import numpy as np

SHAPES = [(1, 16, 16, 128, 128), (1, 32, 16, 128, 128), (2, 16, 16, 128, 128),
          (1, 4, 2, 32, 4), (1, 2, 1, 256, 8)]


def cases():
    return [(i, n, z) for i in range(5)
            for n in [1, 2, 3, 31, 32, 33, 207] + ([512, 1517] if i < 2 else [])
            for z in (0, 1)]


def draws(i, n, z):
    batch, heads, keys, width, cols = SHAPES[i]
    rng = np.random.default_rng([20261230, i, n])
    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)
    return (normal(batch, n, keys, width), normal(batch, n, keys, width),
            normal(batch, n, heads, cols), normal(batch, n, heads), normal(batch, n, heads),
            -np.exp(normal(heads) * .5), normal(heads) * .5,
            normal(batch, heads, width, cols) if z else np.zeros((batch, heads, width, cols), np.float32))


def reference(xs):
    q, k, v, a, b, rate, bias, state = (x.astype(np.float64) for x in xs)
    out = np.empty_like(v)
    groups = v.shape[2] // k.shape[2]
    def unit(x):
        return np.repeat(x / np.sqrt(np.sum(x*x, axis=-1, keepdims=True) + 1e-6), groups, axis=2)
    q, k = unit(q) / np.sqrt(q.shape[-1]), unit(k)
    decay = np.exp(rate * np.logaddexp(0., a + bias))
    gain = 1. / (1. + np.exp(-b))
    for t in range(v.shape[1]):
        state *= decay[:, t, :, None, None]
        key = k[:, t, :, :, None]
        residual = v[:, t] - np.sum(key * state, axis=2)
        state += key * (gain[:, t, :, None] * residual)[:, :, None, :]
        out[:, t] = np.sum(q[:, t, :, :, None] * state, axis=2)
    return out, state


def composed(tc, xs):
    q, k, v, a, b, rate, bias, state = xs
    batch, length, heads, cols = v.shape
    keys, width = k.shape[2:]
    def unit(x):
        x = x.reshape([batch, length, keys, 1, width]).expand(
            [batch, length, keys, heads // keys, width]).reshape([batch, length, heads, width])
        return x * ((x*x).sum([-1], True) + 1e-6).pow(-.5)
    q, k = unit(q) * (width ** -.5), unit(k)
    shifted = a + bias
    log_decay = rate * (shifted.relu() + ((-shifted.abs()).exp() + 1.).log())
    gain = b.sigmoid()
    rows = []
    for t in range(length):
        def at(x, r, c):
            return x.slice(1, t, 1).reshape([batch, heads, r, c])
        key = at(k, width, 1)
        state = state * at(log_decay, 1, 1).exp()
        error = at(v, 1, cols) - (key * state).sum([2], True)
        state = state + key * (error * at(gain, 1, 1))
        rows.append((at(q, width, 1) * state).sum([2], True))
    return tc.cat(rows, dim=2).transpose(1, 2), state
