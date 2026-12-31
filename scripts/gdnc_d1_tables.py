"""Compute all storage scenarios from P0, M1 and M2."""
# Hu et al. (2021) LoRA factors, Loshchilov & Hutter (2017) AdamW moments,
# Chen et al. (2016) activation checkpointing. Local graph counts and budgets.
# Unverified — lead to check by name.
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/'artifacts/gdnc_d1'
ART = BASE.with_name('gdnc_d1_f1')
TARGETS = {
    'mlp': ['gate_proj','up_proj','down_proj'],
    'linear_attn': ['in_proj_qkv','in_proj_z','out_proj'],
    'self_attn': ['q_proj','k_proj','v_proj','o_proj']}
OUTPUTS = ['q','k','v','a','b']
WHOLE = 'if the head runs over the whole row'
GIB = 2**30
LIMIT = 12*10**9
C = 128
LABEL = 'arithmetic (formula)'
MEASURED = 'measured (receipt)'
COLUMNS = ['Weights','LoRA16','LoRA64 sensitivity','State','Other Δ','Dense','APA','Rest',
           'Head90',WHOLE,'Work D','Work A','D16','A16','D64 sensitivity','A64 sensitivity']


def cell(n, source, measured=False):
    assert int(n)==n and n>=0
    return dict(bytes=int(n),GiB=n/GIB,label=MEASURED if measured else LABEL,source=source)


def budget(size,d,m,replay,rank):
    L = m['L']
    X,I,N,T,H,K,V,n,j,D,t = [d[k] for k in
        ('hidden_size','intermediate_size','num_hidden_layers','vocab_size',
         'linear_num_value_heads','linear_num_key_heads','linear_value_head_dim',
         'num_attention_heads','num_key_value_heads','head_dim','linear_conv_kernel_dim')]
    K *= d['linear_key_head_dim']
    V *= H
    Q,J = n*D,j*D
    U = 2*K+V
    R = round(D*d['rope_parameters']['partial_rotary_factor'])
    F = d['layer_types'].count('full_attention')
    M = N-F
    common = [(X,I),(X,I),(I,X)]
    delta = [(X,U),(X,V),(V,X)]
    full = [(X,2*Q),(X,J),(X,J),(Q,X)]
    packed = N*common+M*delta+F*full
    retained = (2*N+1)*X+M*(2*X*H+t*U+2*H+V//H)+F*2*D
    small = sum(a*b for a,b in packed)*(3/8+4/64)+X*T*(4/8+4/128)+4*retained
    weights = 2700000000 if size=='4B' else int(small)
    factors = sum(a+b for a,b in packed)
    cells = {'Weights':cell(weights,'GRM, mail 20261230-011252, decimal GB' if size=='4B'
                            else 'W in DESIGN.md, ARMA-CENSUS1 G3.txt:25 and M2_SAVED.json',size=='4B')}
    suffix = '16' if rank==16 else '64 sensitivity'
    cells['LoRA'+suffix] = cell(16*rank*factors,'16*r*sum(in+out) over targets, GRM mail 20261230-022929')
    def proj(pairs):
        return sum(3*b+rank for a,b in pairs)
    p = t-1
    state = m['state32']
    other = m['other32']-8*H+4*(L*(proj(delta)+3*t*U+6*V+4*H)+(L+2*p)*U)
    raw = 4*L*(proj(full)+2*Q+3*(Q+J)+4*(n+j)+Q+2*J+2*R+
               2*(Q+J)+11*R*(n+j)//2+4*Q)
    dense = raw+4*L*(2*Q+7*n*L+4*n)
    apa = raw+4*L*(J+2*n)
    rest = 4*L*(6*X+8+2*X+proj(common)+2*I)
    final = 4*(L*(X+3*X+4)+2*max(4096,L)*R)
    checkpoints = 4*N*L*X
    mask = 4*(L*L+1)
    vals = [M*state,M*other,F*dense,F*apa,N*rest]
    if replay:
        vals = [0,0,0,0,checkpoints]
    for name,num,expr in zip(COLUMNS[3:8],vals,['M*S','M*O','F*D','F*A','N*Rblock']):
        src = ('N*4*L*X' if name=='Rest' else '0 persistent, charged in Work') if replay else expr
        cells[name] = cell(num+(final if name=='Rest' else 0)+(mask if name=='Dense' else 0),
                           src+({'Rest':' + final','Dense':' + mask'}.get(name,''))+
                           ', DESIGN.md, M1.json and M2_SAVED.json')
    tile = 4*H*(12*C*C+10*C*max(V//H,K//d['linear_num_key_heads'])+16*C)
    grad5 = 4*L*(U+2*H)
    gdnc = grad5+4*L*V+3*(state//((L+C-1)//C))+tile
    scratch = 4*(8*L*max(I,U,2*Q)+max(a*b for a,b in packed))
    def head(tokens):
        return 4*(X*T+tokens*(3*T+2*X)+2*L*X)
    for key,tokens in [('Head90',90),(WHOLE,L)]:
        cells[key] = cell(head(tokens),f'Head({tokens}) in DESIGN.md, frozen tied head, M2_SAVED.json lm_head')
    wdelta = scratch+gdnc+int(replay)*(rest+state+other)
    components = dict(S=state,O=other,D=dense,A=apa,Rblock=rest,final=final,mask=mask,
                      scratch=scratch,tile=tile,gdnc=gdnc,grad5=grad5,head=head(90),wdelta=wdelta,
                      adapter_units=factors,full_head_pair=8*L*T,full_head_dequant=4*X*T)
    for key,att,work in [('D',dense,4*6*n*L*L),('A',apa,4*L*(2*Q+2*J))]:
        wattn = scratch+work+int(replay)*(rest+att)
        components['wattn'+key] = wattn
        cells['Work '+key] = cell(max(wdelta,wattn,head(90)),'max(wdelta,wattn'+key+',head) in components, DESIGN.md')
        names = ['Weights','LoRA'+suffix,'State','Other Δ','Dense' if key=='D' else 'APA','Rest','Work '+key]
        total = sum(cells[k]['bytes'] for k in names)
        cells[key+suffix] = cell(total,f'rank {rank} cells: '+' + '.join(names))
    return cells,components


def scenario(size,d,m,replay):
    L = m['L']
    cells,components = budget(size,d,m,replay,16)
    sensitivity,parts64 = budget(size,d,m,replay,64)
    cells.update({k:v for k,v in sensitivity.items() if k.endswith(' sensitivity')})
    fits = [k.split()[0] for k in COLUMNS[-4:] if cells[k]['bytes']<=LIMIT]
    footprint = 'fits in 12 GB' if len(fits)==4 else ('fits in 12 GB only with '+', '.join(fits) if fits else 'does not fit in 12 GB')
    return dict(size=size,L=L,replay=replay,components=components,
                sensitivity64=dict(components=parts64,cells=sensitivity),cells={k:cells[k] for k in COLUMNS},
                verdict=f'{L:,} tokens — {footprint} (arithmetic, to be measured)')


def render(rows):
    out = []
    for size in ['0.8B','4B']:
        for replay in (False,True):
            pair = [r for r in rows if r['size']==size and r['replay']==replay]
            out.extend(['### '+size+' · '+('layer replay' if replay else 'keep all'),'',
                        '| Tokens | '+' | '.join(COLUMNS)+' |','|'+ '---|'*(len(COLUMNS)+1)])
            for row in pair:
                cs = row['cells']
                out.append('| '+f"{row['L']:,}"+' | '+' | '.join(
                    f"{cs[k]['GiB']:.3f} {'M' if cs[k]['label']==MEASURED else 'F'}" for k in COLUMNS)+' |')
            for row in pair:
                out.extend(['',row['verdict']])
            out.append('')
    return '\n'.join(out)


def build():
    configs = json.loads((ART/'F0.json').read_text())['configs']
    measurements = json.loads((ART/'M1.json').read_text())['rows']
    ops = json.loads((BASE/'M2_SAVED.json').read_text())['ops']
    assert {'scaled_dot_product_attention','apa_selective_train','int4_linear'} <= {o['op'] for o in ops}
    return [scenario(m['size'],configs[m['size']]['fields'],m,replay)
            for m in measurements if m['C']==C for replay in (False,True)]


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
    rows = build()
    (ART/'MEMORY.json').write_text(json.dumps(dict(rows=rows,limit_bytes=LIMIT,C=C,unit=GIB,
        targets=TARGETS,rank=16,alpha=32,sensitivity_rank=64,answer_tokens=90,outputs=OUTPUTS,
        assumptions='GRM mail 20261230-022929. B=1, fp32, AdamW on adapters only, frozen head. DESIGN.md section 3. Work uses Head90. Rank 64 recomputes activations.'),indent=2)+'\n')
    for row in rows:
        print(row['size'],row['replay'],row['verdict'],[round(row['cells'][k]['GiB'],3) for k in COLUMNS])
