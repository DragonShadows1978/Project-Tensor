"""Compare engine-owned suffix appends with a separate Build B compact replay."""
from contextlib import contextmanager
from port_runtime import OUT, arm, boot, build_record, put, space


@contextmanager
def observe(tc):
    # DS1 A5 copy census (2026); observe committed row operands outside speed blocks.
    calls=[]
    if arm()=='B':
        yield calls
        return
    original=tc.ApaSpq1Workspace.append_pitched
    def traced(workspace, k, **kw):
        start=workspace.valid_rows
        result=original(workspace,k,**kw)
        rows,values=kw['rows'],kw['v_rows']
        assert rows.shape==values.shape and rows.shape[2]==1
        assert workspace.valid_rows==start+1 and rows.dtype==values.dtype=='bfloat16'
        calls.append((start,2*rows.shape[0]*rows.shape[1]*rows.shape[2]*rows.shape[3]))
        return result
    tc.ApaSpq1Workspace.append_pitched=traced
    try:
        yield calls
    finally:
        tc.ApaSpq1Workspace.append_pitched=original


def run():
    # IEEE 754 integer views (1985/2008), Myers (1979) boundary values, DS1PORT A4 (2026).
    from GPU import bits
    from apa_ab1_interop import tview
    tc, torch, np, _, _, _ = boot()
    rng = np.random.default_rng(20261201)
    capacity = 68
    shape = (2, 2, capacity, 128)
    source = [tc.tensor(rng.normal(size=shape).astype(np.float32), dtype='bfloat16') for _ in range(2)]
    backing = [tc.tensor(np.full(shape, -123, np.float32), dtype='bfloat16') for _ in range(2)]
    k, v = backing
    seed = source[0].slice(2, 0, 60)
    w = tc.ApaSpq1Workspace(seed, capacity, fmt='tq4')
    tview(v)[:,:,:60].copy_(tview(source[1])[:,:,:60])
    start = 60
    captures = {}
    trace = []
    refusals = {}
    if arm() != 'B':
        host_row=tc.tensor(np.ones((2,2,1,128),np.float32),dtype='bfloat16',device='cpu')
        before=[bits(t,torch).copy() for t in (k,w.codes,w.scales)]
        state=(w.valid_rows,w.generation,w._source_revision,k.revision)
        try:
            w.append_pitched(k,rows=host_row,S=start+1,valid_rows=start+1,k_row_stride=capacity*128)
        except ValueError as error:
            assert str(error)=='packed device mismatch'
            refusals['nonempty_host_rows']=str(error)
        else:
            raise AssertionError('accepted CPU rows on CUDA backing')
        assert state==(w.valid_rows,w.generation,w._source_revision,k.revision)
        assert all(np.array_equal(old,bits(t,torch)) for old,t in zip(before,(k,w.codes,w.scales)))
    for n in (3, 1, 3, 1):
        end = start + n
        keys, values = [t.slice(2, start, end) for t in source]
        if arm() == 'B':
            kc, vc = [t.slice(2, 0, end) for t in source]
            w.append(kc)
            visible = [bits(t, torch) for t in (kc, vc)]
        else:
            rev = k.revision
            gen = w.generation
            w.append_pitched(k, rows=keys, v=v, v_rows=values, S=end,
                             valid_rows=end, k_row_stride=capacity*128)
            assert w.valid_rows == end and w.generation == gen+1 and k.revision > rev
            tc.apa_packed.check_exact_k(w, k)
            for t in backing:
                assert torch.all(tview(t)[:,:,end:] == -123)
            visible = [bits(tview(t)[:,:,:end], torch) for t in backing]
        for name, value in zip(('K','V','codes','scales'), [*visible,bits(w.codes,torch),bits(w.scales,torch)]):
            assert np.any(value != value.flat[0]), (end, name)
            captures[f'{start}-{n}-{name}'] = value.copy()
        trace.append(dict(start=start, n=n, end=end, generation=w.generation))
        start = end
    space()
    with (OUT/f'{arm()}-rows.npz').open('xb') as f:
        np.savez_compressed(f, **captures)
    differences = []
    if arm() != 'B':
        with np.load(OUT/'B-rows.npz') as ref:
            assert set(ref.files) == set(captures)
            for key, current in captures.items():
                base = ref[key]
                assert base.shape == current.shape and base.dtype == current.dtype
                diff = np.argwhere(base != current)
                if diff.size:
                    at = tuple(diff[0])
                    differences.append(dict(field=key, count=len(diff), index=list(map(int,at)),
                                            expected=int(base[at]), observed=int(current[at])))
        tview(k)[0,0,0,0].add_(1)
        k.mark_modified()
        empty = tc.tensor(np.empty((2,2,0,128),np.float32),dtype='bfloat16')
        state = (w.valid_rows,w.generation,w._source_revision,k.revision)
        try:
            w.append_pitched(k, rows=empty, S=capacity, valid_rows=capacity, k_row_stride=capacity*128)
        except ValueError as err:
            refusals['external_revision']=str(err)
            assert str(err) == 'apa_sp2: exact K was edited in place after packing; build a new PackedSpKeys'
        else:
            raise AssertionError('external revision accepted')
        assert state == (w.valid_rows,w.generation,w._source_revision,k.revision)
    put(OUT/f'{arm()}-append.json',dict(module=build_record()['module_sha256'],steps=trace,differences=differences,refusals=refusals))
    if arm() == 'MD6' and any(d['field'].endswith('-K') for d in differences):
        put(OUT/'mutation-mismatch.json',dict(mutant=arm(),comparison='B compact versus MD6 suffix write',
                                              mutation=build_record()['mutation'],differences=differences))
        return 1
    return 2 if differences else 0
