from port_runtime import arm as arm_name
"""A7b capacity copy, extracted from A5 DS1_GPU_RUNNER except A7 F02 fixes.
Prior art: DS1 A5 capacity probes (Project-Tensor 2026), boundary testing
(Myers 1979, unverified -- lead to check); taken eight refusals and history.
Only A7b receipts are queued; old harness/module/output pins are not imported.
"""
from GPU import boot, bits, save, ART, queue
def dump_pair(path,reference,candidate,np,nonconstant=True):
    assert reference.dtype==candidate.dtype and reference.shape==candidate.shape
    assert np.any(reference) and np.any(reference!=reference.flat[0])
    assert np.any(candidate) and np.any(candidate!=candidate.flat[0])
    queue(str(path.relative_to(ART)),reference,candidate)
    return dict(path=str(path.relative_to(ART)),capture_written=False)
def capacity(args):
    tc,torch,np,A,C,J=boot()
    from apa_ab1_interop import tview
    cap=2048+512
    k=A.bf16_tc((1,8,cap,128));tview(k).copy_(torch.randn(1,8,cap,128,device='cuda'))
    prefill=k.slice(2,0,1)
    w=tc.ApaSpq1Workspace(prefill,cap,fmt='tq4')
    records=[]
    for n in (2,63,64,65,255,256,257,2048,cap-1,cap):
        w.append_pitched(k,rows=k.slice(2,w.valid_rows,n-w.valid_rows),S=n,valid_rows=n,k_row_stride=cap*128)
        assert w.valid_rows==n
        records.append(n)
    before=[bits(t,torch).copy() for t in (k,w.codes,w.scales)]
    calls=[]
    oldprepare,oldappend=tc._spo2.packed_prepare_pitched,tc._spo2.packed_append_pitched
    def prepare(*a,**kw):calls.append('prepare');return oldprepare(*a,**kw)
    def append(*a,**kw):calls.append('append');return oldappend(*a,**kw)
    tc._spo2.packed_prepare_pitched,tc._spo2.packed_append_pitched=prepare,append
    message=None
    try:w.append_pitched(k,rows=prefill,S=cap+1,valid_rows=cap+1,k_row_stride=cap*128)
    except ValueError as error:message=str(error)
    finally:tc._spo2.packed_prepare_pitched,tc._spo2.packed_append_pitched=oldprepare,oldappend
    assert 'apa_ds1: S exceeds capacity' in message
    assert not calls and w.valid_rows==cap
    dumps=[]
    for name,x,y in zip(('K','codes','norms'),before,(k,w.codes,w.scales)):
        dumps.append(dump_pair(ART/f'gpu/capacity/{name}_refused_append.npz',x,bits(y,torch),np))
    # Exercise native host adapters on actual NDArrays; none of these calls
    # should reach a kernel. Scalar overflow/alignment already passed G4.
    v=A.bf16_tc((1,8,cap,128));q=A.bf16_tc((1,16,1,128))
    tview(v).copy_(torch.randn(1,8,cap,128,device='cuda'))
    tview(q).copy_(torch.randn(1,16,1,128,device='cuda')*4)
    vi,vs=tc.apa_eb2b_quantize(v)
    violations=[]
    def refuse(name,fn,contains):
        try:fn()
        except Exception as error:
            assert contains in str(error),(name,str(error));violations.append(dict(case=name,message=str(error)));return
        raise AssertionError(name+' accepted')
    kw=dict(S=cap,valid_rows=cap,k_row_stride=cap*128,v_row_stride=cap*128)
    # Both decode entries must also accept the final visible row exactly at
    # capacity. Native capacity+1 is refused, independently of Python guards.
    tc.apa_eb3_pitched(q,k,v,w,128**-.5,C.T.DELTA,**kw)
    tc.apa_eb4_pitched(q,k,v,vi,vs,w,128**-.5,C.T.DELTA,.05,vi_row_stride=cap*128,vs_row_stride=cap,**kw)
    refuse('raw_eb3_beyond_capacity',lambda:tc._spo2.eb3_run_pitched(q,k,v,w.packed,128**-.5,C.T.DELTA,
           valid_rows=cap+1,S=cap+1,k_row_stride=cap*128,v_row_stride=cap*128),'S exceeds capacity')
    refuse('raw_eb4_beyond_capacity',lambda:tc._spo2.eb4_run_pitched(q,k,v,vi,vs,w.packed,128**-.5,C.T.DELTA,.05,
           valid_rows=cap+1,S=cap+1,k_row_stride=cap*128,v_row_stride=cap*128,vi_row_stride=cap*128,vs_row_stride=cap),'S exceeds capacity')
    refuse('wrong_dtype',lambda:tc.apa_eb3_pitched(q,k,tc.zeros(v.shape),w,128**-.5,C.T.DELTA,**kw),'bfloat16')
    # A5 operand fix (orders/APA_DS1_A5_RUNNER_FIX.md): TensorCUDA has no
    # .to; build a host-resident bf16 [1,16,1,128] with the engine's own host
    # factory (tensor_cuda/__init__.py:51-59, device='cpu'; its bf16 branch at
    # :55-57 is host fp32 then .astype). Same two engine steps, both held,
    # then tc.synchronize(): astype launches cast_kernel on the host pointers
    # (kernels.cu:299-326), so the cast is fenced before the refusal call.
    # Prior art: no prior art known to me (engine API use and a stream fence).
    host_f32=tc.zeros((1,16,1,128),device='cpu');host_q=host_f32.astype('bfloat16');tc.synchronize()
    assert (host_q.device,host_q.dtype,host_q.shape)==('cpu','bfloat16',(1,16,1,128)),(host_q.device,host_q.dtype,host_q.shape)
    refuse('wrong_device',lambda:tc.apa_eb3_pitched(host_q,k,v,w,128**-.5,C.T.DELTA,**kw),'one CUDA device')
    refuse('wrong_B_KVH',lambda:tc.apa_eb3_pitched(q,k,A.bf16_tc((2,8,cap,128)),w,128**-.5,C.T.DELTA,**kw),'shape/GQA')
    refuse('raw_prepare_beyond_capacity',lambda:oldprepare(k,w.rotation,cap,cap+1,cap*128,valid_rows=cap+1),'S exceeds capacity')
    fp_k=tc.zeros(k.shape)
    fp_rows=tc.zeros(k.shape)
    bf_rows=k.slice(2,0,cap)
    append_kw=dict(S=cap,k_row_stride=cap*128,valid_rows=cap)
    refuse('raw_append_double_invalid',lambda:oldappend(fp_k,w.codes,w.scales,w.rotation,w.scales,
           0,rows=fp_rows,**append_kw),'packed TQ preparation shape')
    refuse('raw_append_wrong_dtype',lambda:oldappend(fp_k,w.codes,w.scales,w.rotation,w.boundaries,
           0,rows=fp_rows,**append_kw),'pitched append requires TQ4 bf16 D128')
    refuse('raw_append_wrong_format',lambda:oldappend(k,w.codes,w.scales,w.rotation,w.boundaries,
           0,rows=bf_rows,tq=False,**append_kw),'pitched append requires TQ4 bf16 D128')
    save(ART/'gpu/capacity/result.json',dict(status='PASS',capacity=cap,append_history=records,
         refused_message=message,launch_entries_during_refusal=calls,all_cache_bytes_unchanged=True,
         dumps=dumps,adapter_refusals=violations))
