"""Lead-only G3 executables. This file is staged, never run by the CPU seat.

Prior art: AB-1 runner and CUDA-event timing (NVIDIA), bitwise integer views
(IEEE 754), boundary-value testing (Myers 1979), PyTorch TorchDispatchMode
(PyTorch contributors). Taken: existing loops, hooks and exact comparison;
ours: DS1 layout/append witnesses and copy census. No new attention algorithm.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from port_runtime import ROOT, OUT as ART, boot, arm as arm_name
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, indent=1, allow_nan=False); f.write('\n')


def bits(t, torch):
    if isinstance(t, torch.Tensor):
        a = t.detach().contiguous().cpu()
    else:
        from apa_ab1_interop import tview
        a = tview(t).detach().contiguous().cpu()
    if a.dtype == torch.bfloat16 or a.dtype == torch.float16:
        return a.view(torch.int16).numpy().view('uint16')
    if a.dtype == torch.float32:
        return a.numpy().view('uint32')
    return a.numpy()


def dump_pair(path, reference, candidate, np, nonconstant=True):
    assert reference.shape == candidate.shape and reference.dtype == candidate.dtype
    same = bool(np.array_equal(reference, candidate))
    # A4 S1 vacuity. Prior art: IEEE 754 (1985) bit interpretation and
    # NumPy isfinite (NumPy contributors, 2006; unverified -- lead to check:
    # NumPy isfinite history). Taken: finite-value/size checks; ours: DS1
    # field policy. Random K, packed codes/norms, attention/rotation values
    # and floating diagnostics vary with independent seeded operands. Binary
    # decisions mask/flags/used may be constant and do not require variation.
    # All these registered fields must have at least one nonzero value:
    # random signals/norms are nonzero; mask refines the first row; flags/used
    # select at least one block. Single-element references cannot vary.
    field = Path(path).stem
    if field.startswith('append_'): field = field.rsplit('_', 1)[1]
    elif field.startswith('SP-tk8_'): field = field[len('SP-tk8_'):]
    elif field.startswith('SP_'): field = field[len('SP_'):]
    elif field.endswith('_refused_append'): field = field[:-len('_refused_append')]
    varying_fields = {'K', 'codes', 'norms', 'out', 'rotated_q', 'bulk',
                      'prefix', 'scores', 'logz', 'cm', 'cz', 'blog'}
    nonzero_fields = varying_fields | {'mask', 'flags', 'used'}
    assert field in nonzero_fields, (str(path), 'unknown vacuity field')
    # bits() supplies fp32 as uint32 and bf16 as uint16. Check the values,
    # not the integer encodings (which would accept encoded NaN/Inf).
    values = (reference.view(np.float32) if reference.dtype == np.uint32 else
              (reference.astype(np.uint32) << 16).view(np.float32)
              if reference.dtype == np.uint16 else reference)
    finite = bool(np.all(np.isfinite(values)))
    nonzero = bool(np.any(values != 0))
    varied = bool(reference.size >= 2 and np.any(reference != reference.flat[0]))
    must_vary = nonconstant and reference.size >= 2 and field in varying_fields
    assert finite and (nonzero or field not in nonzero_fields) and (varied or not must_vary), (str(path), 'vacuous reference')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    # Reference plus lossless XOR witness reconstructs both sides without
    # duplicating the full successful candidate. Zero XOR compresses tightly.
    with path.open('xb') as f:
        np.savez_compressed(f, reference=reference, candidate_xor=np.bitwise_xor(reference, candidate))
    record = dict(path=str(path.relative_to(ROOT)), equal=same,
                  reference_nonzero=nonzero, reference_nonconstant=varied,
                  reference_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
                  candidate_sha256=hashlib.sha256(candidate.tobytes()).hexdigest())
    assert same, record
    return record


def identity(args):
    tc, torch, np, A, C, J = boot()
    from apa_ab1_interop import tview
    records = []
    # H=16/32, KVH=8 reproduce the two AB-1 model geometries. The extra
    # B=2 case exercises flattened batch/head indexing and ragged tails.
    cases = [(1, h, 8, s) for h in (16, 32) for s in (2048, 8192, 32768)] + [(1, 2, 1, 255), (1, 4, 2, 257), (2, 2, 1, 257), (2, 4, 2, 257)]
    for B, H, K, S in cases:
        cap = S+512
        tag = f'B{B}_H{H}_KV{K}_S{S}'
        torch.manual_seed(20261102+H+S)
        q = A.bf16_tc((B,H,1,128)); k = A.bf16_tc((B,K,cap,128)); v = A.bf16_tc((B,K,cap,128))
        # Finite random operands with a query scale that exercises both SP
        # decisions at the registered delta=8.1; unused source suffix is poison.
        tview(q).copy_(torch.randn(B,H,1,128,device='cuda')*4)
        for t in (k,v):
            tview(t).fill_(float('nan'))
            tview(t)[:,:,:S].copy_(torch.randn(B,K,S,128,device='cuda'))
        vi, vs = tc.apa_eb2b_quantize(v)
        wc = tc.ApaSpq1Workspace(k.slice(2,0,1),cap,fmt='tq4')
        wp = tc.ApaSpq1Workspace(k.slice(2,0,1),cap,fmt='tq4')
        # Constructor packs row 0. Replay each registered history from zero
        # with poisoned packed suffixes; each new interval is saved once.
        for w in (wc,wp):
            w.valid_rows=0
            tview(w.codes).fill_(0xa5)
            tview(w.scales).fill_(float('nan'))
        history = sorted(set(n for n in (1,63,64,65,255,256,257,S-1,S) if 0<n<=S))
        previous = 0
        for n in history:
            oldc = bits(tview(wp.codes)[:,:,:previous],torch).copy()
            oldn = bits(tview(wp.scales)[:,:,:previous],torch).copy()
            compact_k=k.slice(2,0,n);wc.append(compact_k)
            if arm_name()=='B': wp=wc
            else: wp.append_pitched(k,rows=k.slice(2,wp.valid_rows,n-wp.valid_rows),S=n,valid_rows=n,k_row_stride=cap*128)
            assert wc.valid_rows == wp.valid_rows == n
            for name, x, y in [('codes',wc.codes,wp.codes),('norms',wc.scales,wp.scales)]:
                xb, yb = bits(x,torch), bits(y,torch)
                assert np.array_equal(xb,yb), (tag,n,name,'full capacity differs')
                records.append(dump_pair(ART/f'gpu/identity/{tag}/append_{n}_{name}.npz',
                                         xb[:,:,previous:n],yb[:,:,previous:n],np))
            assert np.array_equal(oldc,bits(tview(wp.codes)[:,:,:previous],torch))
            assert np.array_equal(oldn,bits(tview(wp.scales)[:,:,:previous],torch))
            previous = n
        compact_v = v.slice(2,0,S)
        compact_vi, compact_vs = tc.apa_eb2b_quantize(compact_v)
        pitched = dict(S=S,valid_rows=S,k_row_stride=cap*128,v_row_stride=cap*128)
        for arm in ('SP','SP-tk8'):
            if arm == 'SP':
                rc = tc.apa_eb3(q,compact_k,compact_v,wc,128**-.5,C.T.DELTA,carry="row",diagnostics=True)
                rp = rc if arm_name()=='B' else tc.apa_eb3_pitched(q,k,v,wp,128**-.5,C.T.DELTA,carry="row",diagnostics=True,**pitched)
                fields = ['out','rotated_q','mask','bulk','prefix']
            else:
                rc = tc.apa_eb4(q,compact_k,compact_v,compact_vi,compact_vs,wc,128**-.5,C.T.DELTA,.05,carry="row",diagnostics=True)
                rp = rc if arm_name()=='B' else tc.apa_eb4_pitched(q,k,v,vi,vs,wp,128**-.5,C.T.DELTA,.05,carry="row",diagnostics=True,
                                vi_row_stride=cap*128,vs_row_stride=cap,**pitched)
                fields = ['out','flags','used','scores','logz','cm','cz','blog','mask','bulk','prefix','rotated_q']
            for name, x, y in zip(fields,rc,rp):
                records.append(dump_pair(ART/f'gpu/identity/{tag}/{arm}_{name}.npz',bits(x,torch),bits(y,torch),np))
        torch.cuda.synchronize()
        print('identity PASS',tag,flush=True)
    save(ART/'gpu/identity/result.json',dict(status='PASS',cases=cases,records=records,append_histories='1,63,64,65,255,256,257,S-1,S (unique in range)',
                                           reference='compact defaults, same DS1 binary and code capacity',poisoned_suffix=True))


class CopyCensus:
    """Observe engine slice copies and, in the dedicated census, torch copies."""
    def __init__(self, tc, A, memory=None):
        self.tc,self.A,self.active = tc,A,False
        self.caches,self.rows = {},[]
        self.memory = memory

    def install(self):
        from apa_ab1_interop import info
        self.old_init,self.old_slice = self.A.SPLayer.__init__,self.tc.Tensor.slice
        def init(layer,*args,**kwargs):
            self.old_init(layer,*args,**kwargs)
            # Prior art: lifetime-scoped resource registries (standard systems
            # practice; no specific prior art known to me). A freed session's
            # address may be reused for unrelated activations; retain only the
            # current Ctx's real cache owners. No observed copy is suppressed.
            if getattr(self,'ctx',None) is not layer.c:
                self.caches={};self.ctx=layer.c
            for name in ('Kt','Vt','VIt','VSt'):
                if hasattr(layer,name):
                    t=getattr(layer,name); i=info(t)
                    self.caches[i['base']]=(name,t.shape,i['storage_nbytes'])
        def sliced(t,dim,start,length):
            i=info(t)
            track=self.memory and i['base'] in self.caches
            if track:
                name,shape,_=self.caches[i['base']]
                self.memory['before_slice'](name,shape,dim,start,length)
            if self.active and i['base'] in self.caches:
                name,shape,extent=self.caches[i['base']]
                count=1
                for j,n in enumerate(shape):count*=length if j==dim else n
                item=extent
                for n in shape:item//=n
                self.rows.append(dict(kind='Tensor.slice',cache=name,source_shape=list(shape),bytes=count*item))
            try:
                return self.old_slice(t,dim,start,length)
            except RuntimeError as error:
                if track:
                    self.memory['slice_error'](str(error))
                raise
        self.A.SPLayer.__init__,self.tc.Tensor.slice=init,sliced
        return self

    def restore(self):
        self.A.SPLayer.__init__,self.tc.Tensor.slice=self.old_init,self.old_slice

    def torch_mode(self):
        from torch.utils._python_dispatch import TorchDispatchMode
        census=self
        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                kwargs=kwargs or {}
                name=str(func)
                copying=name in ('aten.copy_.default','aten.clone.default','aten._to_copy.default','aten.contiguous.default')
                if census.active and copying and args:
                    src=args[1] if name=='aten.copy_.default' else args[0]
                    if hasattr(src,'untyped_storage'):
                        base=src.untyped_storage().data_ptr()
                        if base in census.caches and src.numel()>128 and (name!='aten.contiguous.default' or not src.is_contiguous()):
                            census.rows.append(dict(kind=name,cache=census.caches[base][0],bytes=src.numel()*src.element_size()))
                return func(*args,**kwargs)
        return Mode()


def speed(args):
    tc,torch,np,A,C,J=boot()
    census=CopyCensus(tc,A).install()
    original=J._decode_loop
    phases=[]
    def loop(*a,**kw):
        begin=len(census.rows);census.active=True
        try:return original(*a,**kw)
        finally:
            census.active=False
            phases.append(dict(start=a[4],steps=a[5],copies=census.rows[begin:]))
    J._decode_loop=loop
    R=J.Runner(args.model)
    try:
        with torch.inference_mode():J.speed(R,args.arm,args.S)
    finally:census.restore()
    path=ART/f'gpu/speed/{args.model}/{args.arm}_S{args.S}.json'
    result=json.loads(path.read_text());assert result['outcome']=='OK',result
    copied=sum(row['bytes'] for phase in phases for row in phase['copies'])
    save(path.with_name(path.stem+'_copy_bytes.json'),dict(status='PASS' if copied==0 else 'FAIL',
         bytes_copied=copied,kv_prefix_bytes_per_decode_step=0 if copied==0 else None,phases=phases,
         baseline_receipt=f'artifacts/apa_ab1/speed/{args.model}/{args.arm}_S{args.S}.json',
         ms_token=result['decode']['median_step_ms'],summed_attention_ms=result['decode']['median_attn_ms'],
         instrument='engine cache Tensor.slice; independent torch-copy census in G3 copy line'))
    assert copied==0


def logits(args):
    baseline=args.reference
    tc,torch,np,A,C,J=boot(baseline)
    R=J.Runner(args.model)
    speed_steps=C.T.SPEED_WARMUP_STEPS+C.T.SPEED_TIMED_STEPS+C.T.SPEED_TIMED_STEPS//2
    S0,N=(args.S,speed_steps) if args.S is not None else (C.T.DECODE_S0,C.T.DECODE_STEPS)
    ids=C.corpus_ids()[:S0+N+1] if args.S is not None else C.window_ids(C.T.WIN8K,args.window)
    from append_rows import observe
    from collections import Counter
    with torch.inference_mode(), observe(tc) as appends:
        info, output=J.decode_pass(R,'SP',ids,S0=S0,N=N)
    if not baseline:
        counts=Counter(pos for pos,size in appends)
        assert counts=={p:R.cfg.num_hidden_layers-1 for p in range(S0,S0+N)}
        save(ART/(arm_name()+'-logit-appends.json'),dict(entry='append_pitched',positions=counts,
             k_bytes=sum(size for pos,size in appends),v_bytes=sum(size for pos,size in appends)))
    from port_runtime import space
    space()
    assert output.dtype==torch.bfloat16
    arr=bits(output,torch)
    assert arr.dtype==np.uint16 and arr.shape[0]==N
    manifest=dict(model=args.model,S0=S0,positions=list(range(S0,S0+N)),tokens=ids[S0:S0+N].tolist(),dtype=str(output.dtype),
         shape=list(arr.shape),corpus_sha256=C.sha_bytes(np.asarray(ids,dtype=np.int64).tobytes()))
    save(ART/(arm_name()+'-logit-input.json'),manifest)
    if not baseline:assert json.loads((ART/'B-logit-input.json').read_text())==manifest
    assert np.any(arr) and np.any(arr!=arr.flat[0]), 'vacuous logits reference'
    directory=(ART/f'gpu/logits_speed/{args.model}/S{args.S}' if args.S is not None
               else ART/f'gpu/logits/{args.model}/w{args.window}')
    directory.mkdir(parents=True,exist_ok=True)
    if baseline:
        with (directory/'AB1_reference.npz').open('xb') as f:np.savez_compressed(f,logits_uint16=arr)
        source_receipt=(f'artifacts/apa_ab1/speed/{args.model}/SP_S{args.S}.json' if args.S is not None
                        else f'artifacts/apa_ab1/quality/{args.model}/decode/SP/w{args.window}.json')
        save(directory/'reference.json',dict(status='REFERENCE',module_sha256=sha(tc._C.__file__),
             arms_sha256=sha(A.__file__),source_receipt=source_receipt,
             token_sha256=C.sha_bytes(np.ascontiguousarray(ids).astype(np.int64).tobytes()),shape=list(arr.shape),
             nonzero=True,nonconstant=True,reference_replayed=True,
             note='Historical quality NPZ contains metrics, not SP logits. This is a pinned AB-1 replay on the exact historical steps.'))
    else:
        with np.load(directory/'AB1_reference.npz') as archive:ref=archive['logits_uint16']
        assert ref.shape==arr.shape
        xor=np.bitwise_xor(ref,arr)
        with (directory/'DS1_xor_uint16.npz').open('xb') as f:np.savez_compressed(f,xor_uint16=xor)
        equal=bool(np.array_equal(ref,arr))
        save(directory/'result.json',dict(status='PASS' if equal else 'FAIL',bitwise_equal=equal,
             mismatched_elements=int(np.count_nonzero(xor)),steps=N,
             S0=S0,window=args.window,model=args.model,
             reference_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
             candidate_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
             reference='AB1_reference.npz',candidate_lossless='reference XOR DS1_xor_uint16.npz'))
        if arm_name()=='MD6':return equal
        assert equal,'SP teacher-forced logits differ'


def logitpair(args):
    assert os.environ.get('DS1PORT_OUT')
    for flags in (['--reference'], []):
        extra=['--S',str(args.S)] if args.S is not None else []
        subprocess.run([sys.executable, '-P', str(Path(__file__).resolve()), 'logits',
                        '--model', args.model, '--window', str(args.window), *extra, *flags],
                       timeout=170, check=True)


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
    assert message=='apa_ds1: S exceeds capacity'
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


def census(args):
    tc,torch,np,A,C,J=boot()
    R=J.Runner('Qwen3-1.7B')
    instrument=CopyCensus(tc,A).install();rows=[]
    ids=J.gpu_ids(C.corpus_ids()[:32769])
    try:
        with torch.inference_mode():
            for arm in ('SP','SP-tk8'):
                with R.session(arm,32768+512,chunk_plan=R.plan(32767)) as br:
                    pos=R.prefill(br,ids,32767,sample=False)
                    instrument.rows=[];instrument.active=True
                    with instrument.torch_mode():out=R.forward(br,ids,32767,1,pos)
                    torch.cuda.synchronize();instrument.active=False
                    copied=sum(r['bytes'] for r in instrument.rows)
                    rows.append(dict(arm=arm,visible_S=32768,prefix_bytes=copied,copies=list(instrument.rows)))
                    assert copied==0,rows[-1]
    finally:instrument.restore()
    save(ART/'gpu/copy_census/result.json',dict(status='PASS',steps=rows,
         instruments=['Tensor.slice on capacity K/V/VI/VS storage','aten.copy_/clone/_to_copy/contiguous whose source is a current-session cache prefix'],
         excluded='new token writes into caches; no full-prefix source copy is allowed'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['identity','speed','logits','logitpair','capacity','census'])
    parser.add_argument('--model');parser.add_argument('--arm');parser.add_argument('--S',type=int)
    parser.add_argument('--window',type=int,default=0);parser.add_argument('--reference',action='store_true')
    args=parser.parse_args()
    globals()[args.kind](args)


if __name__=='__main__':main()
