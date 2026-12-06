from port_runtime import arm as arm_name
"""A4 identity copy: same 10 cases/seeds/history/operations; receipt-only A7 outputs.
Prior art: DS1 A4 (Project-Tensor 2026); IEEE754 unsigned views (1985).
All __file__/ART/module selection and capture writes are rebound through GPU.py.
"""
from GPU import boot, bits, dump_pair, queue, save, ART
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
                queue(tag+f'/full-{n}-'+name,xb,yb)
                records.append(dump_pair(ART/f'gpu/identity/{tag}/append_{n}_{name}.npz',
                                         xb[:,:,previous:n],yb[:,:,previous:n],np))
            if previous: queue(tag+f'/unchanged-{n}-codes',oldc,bits(tview(wp.codes)[:,:,:previous],torch))
            if previous: queue(tag+f'/unchanged-{n}-norms',oldn,bits(tview(wp.scales)[:,:,:previous],torch))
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
