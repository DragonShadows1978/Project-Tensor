"""Bind the copied calls against the isolated P extension and its Python package."""
import argparse
import ast
from collections import Counter
import difflib
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/apa_ds1port_impl'
H=ROOT/'scripts/apa_ds1port_harness'
P=ROOT/'tensor_cuda/build-ds1port/P'

def signature(f,bound):
    try:
        sig=inspect.signature(f)
    except (ValueError,TypeError):
        # PEP 362 (2006), pybind11 (Jakob 2016): reflect the compiled declaration.
        lines=f.__doc__.splitlines()
        line=next((x[3:] for x in lines if x.startswith('1. ')),lines[0]).split(' -> ')[0]
        args=ast.parse('def '+line+':pass').body[0].args
        for arg in [*args.args,*args.kwonlyargs]:
            arg.annotation=None
        ns={}
        exec('def reflected('+ast.unparse(args)+'):pass',ns)
        sig=inspect.signature(ns['reflected'])
    if bound:
        sig=sig.replace(parameters=list(sig.parameters.values())[1:])
    return sig

def resolve(f, tc, interop):
    if f.startswith('tc.') and '(' not in f:
        target=tc
        for name in f.split('.')[1:]:
            target=getattr(target,name)
        return target,False
    if f in ('oldprepare','oldappend'):
        return getattr(tc._spo2,{'oldprepare':'packed_prepare_pitched','oldappend':'packed_append_pitched'}[f]),False
    if f.startswith('_I.'):
        return getattr(interop,f[3:]),False
    if f=='self.old_slice':
        return tc.Tensor.slice,False
    if f.endswith('.slice'):
        return tc.Tensor.slice,True
    if f in ('w.append','wi.append','wc.append','wp.append','self.w.append','enc.append','w.append_pitched','wp.append_pitched','self.w.append_pitched'):
        return getattr(tc.ApaSpq1Workspace,f.split('.')[-1]),True
    if f=='self.ws.reset':
        return tc.ApaInt4Workspace.reset,True
    if f=='host_f32.astype':
        return tc.Tensor.astype,True
    return None,False

def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    parser = argparse.ArgumentParser()
    parser.add_argument('--build-record', type=Path, default=ART/'BUILD_P.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    build = json.loads(args.build_record.read_text())
    tree = (ROOT/build['module']).parents[2]
    sys.path[:0] = [str(tree/'tensor_cuda'), str(P)]
    import tensor_cuda as tc
    import _apa_ab1_interop as interop
    assert Path(tc._C.__file__).resolve()==ROOT/build['module']
    assert hashlib.sha256(Path(tc._C.__file__).read_bytes()).hexdigest()==build['module_sha256']
    deps=json.loads((ART/'COPY_DEPS.json').read_text())
    prior=json.loads(subprocess.check_output(['git','--no-optional-locks','show','fd6b6e3a28b30313356718e2117948519f25c128:artifacts/apa_ds1port_impl/BINDING_A1.json'],cwd=ROOT))
    records=[];changes=[];origin=[]
    for item in deps['files']:
        p=ROOT/item['destination']
        if p.suffix!='.py':continue
        source=p.read_text()
        old=(ROOT.parent/'tensor_fork_apa_wt_apa2p'/item['source']).read_text()
        orig=[r for r in prior['calls'] if r['source']==item['source']]
        local=[]
        for n in sorted((x for x in ast.walk(ast.parse(source)) if isinstance(x,ast.Call)),key=lambda x:(x.lineno,x.col_offset)):
            f=ast.unparse(n.func);target,bound=resolve(f, tc, interop)
            if target is None:continue
            sig=signature(target,bound)
            ex=ast.get_source_segment(source,n)
            kw=[k.arg for k in n.keywords if k.arg]
            var=any(isinstance(a,ast.Starred) for a in n.args)
            if not var:
                for k in n.keywords:
                    if k.arg:continue
                    pack=ast.unparse(k.value)
                    if pack=='kw' and p.name=='GPU.py':kw+=['inject','diagnostics']
                    elif pack=='append_kw':kw+=['S','k_row_stride','valid_rows']
                    else:
                        assert pack in ('kw','pitched'),(p,n.lineno,pack)
                        kw+=['S','k_row_stride','v_row_stride','valid_rows']
            rec=dict(source=item['destination'],line=n.lineno,call=ex,entry=f,signature=str(sig),keywords=kw)
            if var:
                rec['status']='observer forwards the intercepted call arguments'
            else:
                try:
                    sig.bind(*[None]*len(n.args),**dict.fromkeys(kw))
                except TypeError as error:
                    rec.update(status='refused', error=str(error))
                else:
                    rec['status']='bound'
            local.append(rec)
        records+=local
        # Link each historical row using matching line blocks and call text within each edit.
        blocks=difflib.SequenceMatcher(None,old.splitlines(),source.splitlines(),autojunk=False).get_opcodes()
        for prev in orig:
            i=prev['line']-1
            op,a,b,c,d=next(seg for seg in blocks if seg[1]<=i<seg[2])
            inside=[r for r in local if (r['line']==c+i-a+1 if op=='equal' else c<=r['line']-1<d)]
            if len(inside)>1:
                same=[r for r in inside if r['entry'].split('.')[-1].removesuffix('_pitched')==prev['entry'].split('.')[-1].removesuffix('_pitched')]
                if same:inside=same
            fate=dict(source=prev['source'],line=prev['line'],column=prev['column'],branch=prev.get('branch',''),old=prev['call'],
                      targets=[{'line':r['line'],'call':r['call']} for r in inside])
            if not inside:
                if "ns[" in prev['entry']:
                    fate['replacement']='host mismatch now exercises exported apa_ds1::require_valid_rows(3,4) in the compiled host replay'
                elif prev['entry'].endswith('.slice'):
                    fate['replacement']='retained the exact slice used by the final compact append'
                elif prev['entry']=='oldprepare' and 'w.rotation,0,cap' in prev['call'].replace(' ',''):
                    fate['replacement']='A6.3 rows overload takes rotation and boundaries directly'
                else:raise ValueError(fate)
            origin.append(fate)
            if not inside or any(r['call']!=prev['call'] for r in inside) or prev.get('branch'):
                changes.append(dict(**fate,oracle='A2.2 pitched ruling' if any('pitched' in r['call'] or 'oldappend' in r['call'] or 'oldprepare' in r['call'] for r in inside) else 'Build B compact contract; baseline outcome captured before P in the paired line',why='Strict entry routing, explicit metadata, compact call shape or exact bound source per A1/A2. See file diff.'))
    deps['adaptations_applied']=changes
    deps['amendment_3'] = [
        dict(case='SP and SP-tk8 model decode on P', old='torch K backing slice copy then metadata-only append_pitched',
             new="append_pitched(backing, rows=c.to_tc('k', k), S=nk, valid_rows=nk, k_row_stride=c.cap*c.D)",
             why='A3.3 gives the incoming post-RoPE BF16 K row to the engine. Prefill, variantB and Build B retain the compact flow.',
             oracle='A3.3; same incoming model row, coordinates and compact reference',
             binding=[r for r in records if r['entry']=='self.w.append_pitched']),
        dict(case='compact workspace dump refusal',old='literal full message',
             new='both refusal messages compared after 0x[0-9a-fA-F]+ maps to <address>; type and remaining text exact',
             oracle='A3.2 and COMPACT_B_HOST_1/2.json',why='per-process object repr addresses; see A3_MASK.json')]
    deps['amendment_4'] = dict(oracle='A4.1/A4.2; main compact calls, same bytes and target S',
        old='suffix preloaded in capacity K; model V written by torch',
        new='distinct K suffix, and V backing plus matching suffix in the model; unchanged compact B',
        calls=[r for r in records if r['entry'].endswith('.append_pitched')])
    deps['expectations']=[
      dict(case='each compact result, all compact controls including EB3/4 row carry and EB2b delta=8.1/row',old='DS1 historical replay',new='full-width result or exact exception captured from B before P, per line',oracle='Build B, staged reference first',why='A2.2, distinct compact ABI'),
      dict(case='dump tuple',old='metadata accepted',new='omit valid_rows; observe B result',oracle='Build B; COMPACT_B_HOST_1.json for host dispatch; device result staged',why='raw packed_run signature'),
      dict(case='dump workspace',old='four result tensors',new='Build B TypeError, full raw message retained, A3.2 address comparison',oracle='COMPACT_B_HOST_1.json; device line also records B first',why='pybind rejects workspace at dispatch'),
      dict(case='prepare capacity=2560 start=2560 S=2561',old='S exceeds capacity',new='S exceeds capacity',oracle='A2.2 descriptor before derived span',why='requested S is above physical capacity'),
      dict(case='double-invalid raw append',old='malformed prepared rows plus fp32 K',new='malformed TQ boundaries plus fp32 K/rows; packed TQ preparation shape',oracle='A2.2 operands first',why='A6.3 retains the native shape refusal before the pitched dtype check'),
      dict(case='dtype-only raw append',old='valid prepared rows plus fp32 K',new='valid rotation and boundaries plus matching fp32 K/rows; pitched append requires TQ4 bf16 D128',oracle='A2.2 pitched dtype rule',why='A6.3 supplies unprepared rows to the surviving native entry'),
    ]
    for item in deps['files']:
        old=(ROOT.parent/'tensor_fork_apa_wt_apa2p'/item['source']).read_text()
        new=(ROOT/item['destination']).read_text()
        item['diffs']=list(difflib.unified_diff(old.splitlines(),new.splitlines(),fromfile=item['source'],tofile=item['destination'],lineterm=''))
        item['final_sha256']=hashlib.sha256((ROOT/item['destination']).read_bytes()).hexdigest()
    if args.output is None:
        (ART/'COPY_DEPS.json').write_text(json.dumps(deps,indent=2)+'\n')
    result=dict(build_P=build['module_sha256'],patch=build['port_patch_sha256'],baseline=prior['baseline'],ds1=prior['ds1'],
                evidence='argument binding on imported P and interop; device execution staged',original_rows=origin,calls=records,totals=Counter(r['status'] for r in records))
    (args.output or ART/'BINDING_A1.json').write_text(json.dumps(result,indent=2)+'\n')
    print(len(origin),result['totals'])
    return int(bool(result['totals']['refused']))
if __name__=='__main__':sys.exit(main())
