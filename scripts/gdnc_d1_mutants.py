"""Run named numerical rows against patched scratch copies."""
# DeMillo, Lipton & Sayward (1978), mutation testing. Local faults from ENG-GDNC-D1.
# Unverified — lead to check.
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tensor_cuda/tests'))
import test_gdnc_reference as test

tmp = Path(os.environ['TMPDIR'])
df = subprocess.check_output(['df','-h',str(tmp),str(root)],text=True)
if shutil.disk_usage(tmp).free < 25*2**30:
    tmp = root/'scratch/gdnc_d1'
    os.environ['TMPDIR'] = str(tmp)
assert shutil.disk_usage(tmp if tmp.exists() else root).free >= 25*2**30
clean = test.ref
src = Path(clean.__file__).read_text()
patches = [
    ('_factors(_rows(xs, s), state)', '_factors(_rows(xs, s)[:5] + (A_neg * 0, dt_bias), state)', (17,4),'G1b',['out']),
    ('dbeta[:, t] = (du * e).sum(-1)','dbeta[:, t] = 0.',None,'G1d',['b']),
    ('entry = entries[i]', 'entry = entries[i+1] if i+1 < len(entries) else chunked_forward(*xs, state0, C)[1]',(33,16),'G1c',['q']),
    ('(d - u * (d*u).sum(-1, keepdims=True))','d',None,'G1d',['q','k']),
    ('range(0, v.shape[1], C)','range(0, v.shape[1] - v.shape[1] % C, C)',(17,16),'G1b',['out'])]


def run(mod, pair, gate, names):
    test.ref = mod
    h = hashlib.sha256()
    if pair:
        rows = list(test.parity(h,pair))
    else:
        cache = []
        floor = list(test.floors(h,cache,True))
        assert all(r['verdict']=='PASS' for r in floor)
        rows = list(test.finite_checks(cache,h))
    return [r for r in rows if r['gate']==gate and r['input'] in names]


rows = []
for i,(old,new,pair,gate,names) in enumerate(patches,1):
    baseline = run(clean,pair,gate,names)
    assert baseline and all(r['verdict']=='PASS' for r in baseline)
    name = 'mR'+str(i)
    assert src.count(old)==1
    path = tmp/name/'gdnc_reference.py'
    path.parent.mkdir(parents=True,exist_ok=True)
    patched = src.replace(old,new)
    if not path.exists():
        path.write_text(patched)
    assert subprocess.run(['rg','-l',os.environ['SCREEN_PATTERN'],str(path)]).returncode==1
    assert path.read_text()==patched
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    result = run(mod,pair,gate,names)
    killed = {r['input'] for r in result if not r['numeric']}==set(names)
    rows.append(dict(name=name,path=str(path),sha256=hashlib.sha256(patched.encode()).hexdigest(),
                     patch=[old,new],clean=baseline,mutant=result,verdict='KILLED' if killed else 'RED'))
    print(name,gate,[(r['input'],r['value']) for r in result])
test.ref = clean
(test.ART/'MUTANTS.json').write_text(json.dumps(dict(df=df,rows=rows,
    scope='Clean named numerical rows first. G1d local floor and comparisons only. Global G1 registration remains RED. L196 refused primary scratch below 25 GiB. Kept fallback copies.'),indent=2)+'\n')
assert all(r['verdict']=='KILLED' for r in rows)
