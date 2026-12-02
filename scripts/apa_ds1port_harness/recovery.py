"""Exercise a refused legacy-stream enqueue, then retry the same pitched append."""
import ctypes
from port_runtime import OUT, boot, put


def run():
    # CUDA C Programming Guide 12.6 (NVIDIA, 2024), stream capture and implicit dependencies.
    tc, torch, np, _, _, _ = boot()
    from tensor_cuda.apa_packed import check_exact_k
    from GPU import bits

    rt = ctypes.CDLL('libcudart.so.12')
    handle = ctypes.c_void_p
    for name, args in [('cudaStreamCreate', [ctypes.POINTER(handle)]),
                       ('cudaStreamBeginCapture', [handle, ctypes.c_int]),
                       ('cudaStreamEndCapture', [handle, ctypes.POINTER(handle)]),
                       ('cudaGraphDestroy', [handle]), ('cudaStreamDestroy', [handle])]:
        getattr(rt, name).argtypes = args
    for status_call in (rt.cudaPeekAtLastError, rt.cudaGetLastError):
        status_call.argtypes = []
        status_call.restype = ctypes.c_int
    rt.cudaGetErrorString.argtypes = [ctypes.c_int]
    rt.cudaGetErrorString.restype = ctypes.c_char_p

    def check(status):
        if status:
            raise RuntimeError(rt.cudaGetErrorString(status).decode())

    rng = np.random.default_rng(20261130)
    k, v, q = (tc.tensor(rng.normal(size=shape).astype('float32'),dtype='bfloat16',device='cuda')
               for shape in [(1,2,70,128),(1,2,70,128),(1,4,1,128)])
    seed = k.slice(2,0,63)
    w = tc.ApaSpq1Workspace(seed,70,fmt='tq4')
    def append(n):
        w.append_pitched(k,rows=k.slice(2,w.valid_rows,n-w.valid_rows),S=n,k_row_stride=70*128,valid_rows=n)
    append(64)
    torch.cuda.synchronize()

    def state():
        check_exact_k(w, k)
        return [w.valid_rows,w.generation,k.revision]

    def visible():
        return [bits(t,torch)[:,:,:w.valid_rows].copy() for t in (k,w.codes,w.scales)]

    before, original = state(), visible()
    stream, graph = handle(), handle()
    check(rt.cudaStreamCreate(ctypes.byref(stream)))
    raw = tc._spo2.packed_append_pitched
    observed = {}
    def captured_pack(*args, **kwargs):
        check(rt.cudaStreamBeginCapture(stream, 0))
        try:
            return raw(*args, **kwargs)
        finally:
            # NVIDIA CUDA Runtime API 12.6 (2024), Error Handling.
            observed['slot_after_refusal'] = rt.cudaPeekAtLastError()
            status = rt.cudaStreamEndCapture(stream, ctypes.byref(graph))
            observed['end_capture_status'] = status
            observed['slot_consumed'] = rt.cudaGetLastError()
            if graph:
                check(rt.cudaGraphDestroy(graph))
            if status != 901:
                check(status)
    try:
        tc._spo2.packed_append_pitched = captured_pack
        try:
            append(65)
        except RuntimeError as error:
            observed['message'] = str(error)
            expected = 'apa_spq1_pack_pitched: cudaMemcpy2DAsync failed: cudaErrorStreamCaptureImplicit: ' + rt.cudaGetErrorString(906).decode()
            assert str(error) == expected, (str(error), expected)
        else:
            raise AssertionError('pitched pack accepted a legacy-stream launch during blocking stream capture')
    finally:
        tc._spo2.packed_append_pitched = raw
        check(rt.cudaStreamDestroy(stream))
    assert state() == before
    assert all(np.array_equal(a,b) for a,b in zip(original,visible()))
    append(65)
    after = state()
    assert after[0] == 65 and after[1] == before[1]+1 and after[2] > before[2]
    kc, vc = k.slice(2,0,65), v.slice(2,0,65)
    wc = tc.ApaSpq1Workspace(kc,70,fmt='tq4')
    for a,b in zip((w.codes,w.scales),(wc.codes,wc.scales)):
        assert np.array_equal(bits(a,torch)[:,:,:65],bits(b,torch)[:,:,:65])
    vi,vs = tc.apa_eb2b_quantize(v)
    ci,cs = tc.apa_eb2b_quantize(vc)
    kw = dict(S=65,valid_rows=65,k_row_stride=70*128,v_row_stride=70*128,carry='row')
    results = [(tc.apa_eb3(q,kc,vc,wc,.125,8.1,carry='row'),
                tc.apa_eb3_pitched(q,k,v,w,.125,8.1,**kw)),
               (tc.apa_eb4(q,kc,vc,ci,cs,wc,.125,8.1,.05,carry='row'),
                tc.apa_eb4_pitched(q,k,v,vi,vs,w,.125,8.1,.05,vi_row_stride=70*128,vs_row_stride=70,**kw))]
    for compact, pitched in results:
        assert np.array_equal(bits(compact,torch),bits(pitched,torch))
    put(OUT/'recovery.json',dict(before=before, after=after, failure=observed,
        recovered=['prepare','append','EB3','EB4'], source='distinct incoming operand; stable backing object'))
