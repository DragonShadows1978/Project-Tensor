"""ENG-GDNC-D1-F1 registered CPU checks."""
# Central differences, classical numerical analysis (Newton/Gregory, 17th century).
# Batched perturbations and local gate grid, ENG-GDNC-D1 (2026).
# ENG-GDNC-D1-F1 (2026) local per-entry floors and structural-zero rule.
# Mutation testing, DeMillo, Lipton & Sayward (1978). Unverified — lead to check.
import ast
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import dnpf1_reference as base
import gdnc_reference as ref

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/gdnc_d1_f1'
NAMES = 'q k v a b A_neg dt_bias state0'.split()
SHAPES = [(1, 2, 1, 8, 4), (1, 2, 2, 8, 8), (2, 4, 2, 16, 8)]
LENGTHS = (1, 2, 7, 16, 17, 33, 64, 65)
STEPS = (1e-5, 2e-5)


def draw(seed, shape, L, nz):
    B, H, J, K, V = shape
    rng = np.random.default_rng([seed, *shape, L])
    normal = rng.standard_normal
    q = normal((B, L, J, K))
    v = normal((B, L, H, V))
    s = normal((B, H, K, V)) * nz
    xs = (q, normal(q.shape), v, normal(v.shape[:-1]), normal(v.shape[:-1]),
          rng.uniform(-2, -.1, H), normal(H), s)
    return xs, (normal(v.shape), normal(s.shape)), rng


def cases(seeds):
    for seed in seeds:
        for shape in SHAPES:
            for L in LENGTHS:
                for nz in (0, 1):
                    yield dict(seed=seed, shape=shape, L=L, nonzero_state=nz)


def digest(h, arrays):
    for x in arrays:
        assert x.dtype == np.float64
        h.update(x.tobytes())


def row(meta, gate, name, value, bar, x, y, **extra):
    finite = bool(np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(value))
    active = bool(x.any() and y.any())
    structural = (gate in ('G1c','G1d','G1e') and meta['L']==1 and
                  not meta['nonzero_state'] and name in ('a','A_neg','dt_bias'))
    exact = bool((y == 0).all() and (gate != 'G1c' or (x == 0).all()))
    valid = exact if structural else active
    return dict(**meta, gate=gate, input=name, value=float(value), bar=bar,
                finite=finite, nonzero=active, numeric=bool(finite and value <= bar),
                structural_zero=structural, signal_ok=valid,
                verdict='PASS' if finite and valid and value <= bar else 'RED', **extra)


def compare(meta, gate, names, xs, ys, bar):
    for name, x, y in zip(names, xs, ys, strict=True):
        value = abs(x-y).max() / max(abs(y).max(), 1e-30)
        yield row(meta, gate, name, value, bar, x, y)


def parity(h, mutant=None):
    if not mutant:
        for seed in range(5):
            for i, L, nz in base.cases():
                xs = tuple(x.astype(np.float64) for x in base.draws(i, L, nz))
                result = ref.recurrent_forward(*xs)
                target = base.reference(xs)
                digest(h, (*result, *target))
                meta = dict(seed=seed, shape=base.SHAPES[i], L=L, C=None, nonzero_state=nz)
                yield from compare(meta, 'G1a', ('out','state'), result, target, 1e-12)
    for m in cases(range(5)):
        if mutant and (m['seed'] or m['shape'] != SHAPES[0] or m['nonzero_state'] != int(mutant[0]!=1)):
            continue
        for C in (4, 16):
            if mutant and (m['L'], C) != mutant:
                continue
            xs, d, _ = draw(*m.values())
            out, state, saved = ref.chunked_forward(*xs, C, save=True)
            target = ref.recurrent_forward(*xs)
            grad = ref.chunked_backward(*xs, *d, C, saved=saved)
            back = ref.recurrent_backward(*xs, *d)
            digest(h, (out, state, *target, *grad, *back))
            yield from compare(dict(m,C=C), 'G1b', ('out','state'), (out,state), target, 1e-10)
            yield from compare(dict(m,C=C), 'G1c', NAMES, grad, back, 1e-9)


def differences(fn, xs, d, j, ids, step):
    B = xs[0].shape[0]
    vals = []
    for start in range(0, len(ids), 1 if j in (5, 6) else 64):
        idx = ids[start:start+ (1 if j in (5, 6) else 64)]
        n = len(idx)
        args = [x.copy() if x.ndim == 1 else np.concatenate([x]*n) for x in xs]
        losses = []
        for sign in (1, -1):
            view = args[j].reshape(n,-1)
            view[np.arange(n), idx] = xs[j].ravel()[idx] + sign * step
            y, s = fn(*args)
            losses.append(sum((z.reshape(n,B,-1)*w.reshape(1,B,-1)).sum((1,2))
                              for z,w in zip((y,s),d)))
        vals.append((losses[0] - losses[1]) / (2*step))
    return np.concatenate(vals)


def floors(h, cache, mutant=False):
    for m in cases([5]):
        if mutant and (m['L'] != 7 or m['shape'] != SHAPES[0] or not m['nonzero_state']):
            continue
        xs, d, rng = draw(*m.values())
        indices = [np.arange(x.size) if m['shape'] != SHAPES[2] or x.size <= 64
                   else rng.choice(x.size,64,replace=False) for x in xs]
        for C in ([None] if mutant else [None,4,16]):
            fn = ref.recurrent_forward if C is None else lambda *z: ref.chunked_forward(*z, C)
            y = fn(*xs)
            grads = (ref.recurrent_backward(*xs,*d) if C is None
                     else ref.chunked_backward(*xs,*d,C))
            terms = sum(abs(z*w).sum() for z,w in zip(y,d))
            digest(h, (*y, np.asarray(sum((z*w).sum() for z,w in zip(y,d)))))
            for j, ids in enumerate(indices):
                fd = [differences(fn,xs,d,j,ids,step) for step in STEPS]
                digest(h, fd)
                gap = abs(fd[0]-fd[1])
                bars = .1*(1e-6 + 1e-5*abs(grads[j].ravel()[ids]))
                worst = int(np.argmax(gap/bars))
                bounds = [float(2.2e-16 * terms / step) for step in STEPS]
                cache.append((m,C,j,ids,fd))
                yield dict(**m,C=C,input=NAMES[j],entries=len(ids),gap=float(gap.max()),
                           worst_flat=int(ids[worst]),worst_gap=float(gap[worst]),
                           bar=float(bars[worst]),ratio=float((gap/bars)[worst]),bounds=bounds,
                           verdict='PASS' if (gap<=bars).all() and max(bounds)<=1e-7 else 'RED')


def finite_checks(cache, h):
    for m,C,j,ids,fd in cache:
        if j == 0:
            xs,d,_ = draw(*m.values())
            grads = (ref.recurrent_backward(*xs,*d) if C is None
                     else ref.chunked_backward(*xs,*d,C))
            digest(h, grads)
        an = grads[j].ravel()[ids]
        for step, measured in zip(STEPS,fd):
            error = abs(measured-an)
            signal = abs(an*step)
            low = signal < 10*1e-7
            bar = np.where(low,1e-6,1e-6+1e-5*abs(an))
            worst = int(np.argmax(error/bar))
            yield row(dict(m,C=C),'G1d' if C is None else 'G1e',NAMES[j],
                      (error/bar)[worst],1.,measured,grads[j],h=step,entries=len(ids),
                      worst_flat=int(ids[worst]),abs_error=float(error[worst]),
                      entry_bar=float(bar[worst]),absolute_only_flat=ids[low].tolist(),
                      signal=signal.tolist(),flat_indices=ids.tolist() if len(ids)<xs[j].size else 'all')


def structure():
    tree = ast.parse(Path(ref.__file__).read_text())
    funcs = [n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name.startswith('chunked_')]
    bad = [ast.unparse(c.func) for f in funcs for c in ast.walk(f) if isinstance(c,ast.Call)
           and ast.unparse(c.func).split('.')[-1].startswith('recurrent_')]
    return dict(gate='G1f',shape=None,L=None,C=None,seed=None,input=[f.name for f in funcs],
                value=len(bad),bar=0,verdict='PASS' if not bad and len(funcs)>=2 else 'RED')


def encode(obj):
    return json.dumps(obj,separators=(',',':'),allow_nan=False).encode()+b'\n'


def run(repeat):
    cache = []
    h = hashlib.sha256()
    rows = list(parity(h))
    floor = list(floors(h,cache))
    path = ART/'FLOOR.json'
    data = encode(dict(steps=STEPS,bar='0.1*(1e-5*abs(an)+1e-6)',rounding_limit=1e-7,rows=floor))
    if repeat or path.exists():
        assert data == path.read_bytes()
    else:
        path.write_bytes(data)
    good = all(r['verdict']=='PASS' for r in floor)
    for r in finite_checks(cache,h):
        if not good:
            r.update(verdict='RED',registration_fault=True)
        rows.append(r)
    rows.append(structure())
    summary = {}
    for gate in sorted(set(r['gate'] for r in rows)):
        group = [r for r in rows if r['gate']==gate]
        summary[gate] = dict(rows=len(group),red=sum(r['verdict']=='RED' for r in group),
                             numeric_fail=sum(not r.get('numeric',True) for r in group),
                             structural=sum(r.get('structural_zero',False) for r in group),
                             signal_fail=sum(not r.get('signal_ok',True) for r in group),
                             entries=sum(r.get('entries',0) for r in group),
                             absolute_only=sum(len(r.get('absolute_only_flat',[])) for r in group),
                             max_value=max(r['value'] for r in group))
    passed = good and all(r['verdict']=='PASS' for r in rows)
    result = dict(summary=summary,verdict='PASS' if passed else 'RED',floor_pass=good,
                  arrays=h.hexdigest(),floor_sha256=hashlib.sha256(data).hexdigest(),
                  metric='G1a-c max absolute diff / max(max absolute reference,1e-30). G1d-e max per-entry error / (1e-5*abs(an)+1e-6), absolute 1e-6 only for signal=abs(an*h)<10*1e-7. Kink 0. Structural zeros require exact analytic zero, FD within bar. Other gradients finite and active.',
                  draws='G1a base.draws fixes its own seed per case in five passes. G1b-c seeds 0-4. Floor and G1d-e seed 5.',rows=rows)
    receipt = ART/'G1.json'
    payload = encode(result)
    if repeat or receipt.exists():
        assert payload == receipt.read_bytes()
    else:
        receipt.write_bytes(payload)
    print(summary,good,flush=True)
    return passed,[hashlib.sha256(x).hexdigest() for x in (data,payload)]


def test_g1():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
    first = run(False)
    second = run(True)
    result = dict(first=first[1],second=second[1],order=['FLOOR.json','G1.json'],
                  same_bytes=first==second,verdict='PASS' if first==second else 'RED')
    (ART/'REPEAT.json').write_bytes(encode(result))
    assert first==second and first[0]


if __name__ == '__main__':
    test_g1()
