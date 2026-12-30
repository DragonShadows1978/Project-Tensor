"""Measure retained arrays and forward/backward high-water marks."""
# Chen et al. (2016), Training Deep Nets with Sublinear Memory Cost, boundaries.
# Local array accounting, ENG-GDNC-D1 (2026). Unverified — lead to check.
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tracemalloc
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'artifacts/gdnc_d1_f1'
sys.path.insert(0, str(ROOT/'tensor_cuda/tests'))
import gdnc_reference as ref


def guard():
    checks = []
    for attempt in range(11):
        disk = subprocess.check_output(['df','-h','/','/mnt/ForgeRealm','/mnt/ForgeRealm/tmp'],text=True)
        free = [shutil.disk_usage(p).free for p in ('/','/mnt/ForgeRealm','/mnt/ForgeRealm/tmp')]
        mem = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith('MemAvailable:'))) * 1024
        checks.append(dict(df=disk,free=free,MemAvailable=mem))
        if min(free[:2]) >= 40*2**30 and free[2] >= 5*2**30 and mem >= 12*2**30:
            return checks
        if attempt < 10:
            time.sleep(60)
    raise SystemExit(str(checks))


def measure(size, fields, L, C):
    checks = guard()
    H, J, K, V = (fields['linear_'+x] for x in
                  ('num_value_heads','num_key_heads','key_head_dim','value_head_dim'))
    rng = np.random.default_rng([L,H])
    n = rng.standard_normal
    tracemalloc.start()
    xs = (n((1,L,J,K)), n((1,L,J,K)), n((1,L,H,V)), n((1,L,H)), n((1,L,H)),
          rng.uniform(-2,-.1,H), n(H), n((1,H,K,V)))
    fbase = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    y,state,saved = ref.chunked_forward(*xs,C,save=True)
    fpeak = tracemalloc.get_traced_memory()[1]
    inputs, entries = saved
    arrays = dict(zip('q k v a b A_neg dt_bias'.split(),inputs))
    arrays.update({f'entry[{i}]':s for i,s in enumerate(entries)})
    assert entries[0] is xs[-1] and len(set(map(id,arrays.values()))) == len(arrays)
    counts = {name:dict(fp64=x.nbytes,fp32=x.nbytes//2) for name,x in arrays.items()}
    meas = sum(s.nbytes for s in entries)
    arith = ((L+C-1)//C)*H*K*V*8
    total = sum(x.nbytes for x in arrays.values())
    d = n(y.shape), n(state.shape)
    bbase = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    grads = ref.chunked_backward(*xs,*d,C,saved=saved)
    bpeak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    good = all(np.isfinite(x).all() for x in (y,state,*grads))
    return dict(size=size,L=L,C=C,shape=[1,H,J,K,V],checks=checks,arrays=counts,
                total64=total,total32=total//2,other32=(total-meas)//2,state64=meas,
                state32=meas//2,arith64=arith,relative_error=abs(arith-meas)/meas,
                forward_start=fbase,forward_peak=fpeak,backward_start=bbase,backward_peak=bpeak,
                finite=bool(good),verdict='PASS' if good and abs(arith-meas)<=.05*meas else 'RED')


if __name__ == '__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
    configs = json.loads((ART/'F0.json').read_text())['configs']
    rows = []
    for name,config in configs.items():
        for L in (386,600,1000,1601,2400,6000):
            for C in (64,128):
                row = measure(name,config['fields'],L,C)
                rows.append(row)
                print(name,L,C,row['state32'],row['other32'],row['forward_peak'],
                      row['backward_peak'],row['verdict'],flush=True)
                (ART/'M1.json').write_text(json.dumps(dict(rows=rows,units='bytes',
                  formula='ceil(L/C)*B*H*Dk*Dv*8. Entry zero aliases state0. fp32=fp64/2.',
                  peak='tracemalloc live incl inputs, backward also includes outputs, cotangents and saved arrays. Reset before each phase.'),indent=2)+'\n')
    assert all(r['verdict']=='PASS' for r in rows)
