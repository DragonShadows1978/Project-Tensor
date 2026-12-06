"""Process-local provenance and full-width capture for the staged port replay."""
import functools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts/apa_ds1port_impl'
OUT=Path(os.environ['DS1PORT_OUT']).resolve()
INPUTS=ROOT.parent/'tensor_fork_apa_wt_apa2p/artifacts/apa_ds1/inputs'

def arm():
    return os.environ['DS1PORT_ARM']

def put(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:
        json.dump(obj,f,indent=1,allow_nan=False)
        f.write('\n')

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def build_record():
    return json.loads((ART/f'BUILD_{arm()}.json').read_text())

def space():
    if shutil.disk_usage(OUT).free < 25*1024**3:
        raise RuntimeError('less than 25 GiB free before receipt write')

@functools.lru_cache(maxsize=1)
def boot(baseline=False):
    subprocess.run(['forge-gpu-lease-check','--require-held'],check=True)
    record=build_record()
    mod=ROOT/record['module']
    assert mod.is_file() and sha(mod)==record['module_sha256']
    import tensor_cuda as tc
    assert Path(tc._C.__file__).resolve()==mod
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    import apa_ab1_common as C
    import apa_ab1_arms as A
    import apa_ab1_jobs as J
    return tc,torch,np,A,C,J

def compare_reference(name,ref,value):
    # A6 (2026), IEEE 754 integer views: compare and save each field before releasing its storage.
    import numpy as np
    space()
    key=hashlib.sha256(name.encode()).hexdigest()
    folder=OUT/'B-reference'
    path=folder/(key+'.npz')
    if arm()=='B':
        folder.mkdir(exist_ok=True)
        with path.open('xb') as f:np.savez_compressed(f,reference=ref)
        return {'B_compact':True,'P_pair':True,'mismatches':0}
    if os.environ.get('DS1PORT_STEP') in ('prefix','device-restore'):
        base=ref
    else:
        with np.load(path) as z:base=z['reference']
    assert base.shape==ref.shape==value.shape and base.dtype==ref.dtype==value.dtype
    same_ref=bool(np.array_equal(base,ref))
    same_pair=bool(np.array_equal(ref,value))
    target=OUT/arm()
    target.mkdir(exist_ok=True)
    with (target/(key+'.npz')).open('xb') as f:
        np.savez_compressed(f,candidate_xor=np.bitwise_xor(base,value),compact_xor=np.bitwise_xor(base,ref))
    return dict(B_compact=same_ref,P_pair=same_pair,mismatches=int(np.count_nonzero(base!=value)))
