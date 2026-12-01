"""Historical pytest cases from tensor_cuda/tests/test_apa_sp1_1.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tensor_cuda/tests'))
import ctypes
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pytest
import apa_sp1_reference as ref
import apa_sp1_1_reference as sp
ROOT = Path(__file__).resolve().parents[3]
ART = ROOT/'artifacts/apa_sp1'
sys.path.insert(0, str(ROOT/'scripts'))
from apa_sp1_gpu import arrays


def test_registration_and_every_existing_kernel_body_pinned():
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(ART/'registration_sp1_1.json') == (ART/'registration_sp1_1.sha256').read_text().split()[0]
    reg = json.loads((ART/'registration_sp1_1.json').read_text())
    assert reg['parent_registration_sha256'] == digest(ART/'registration.json')
    for name, pin in reg['pins'].items():
        assert digest(ROOT/pin['snapshot']) == pin['sha256']
    for name, sha in reg['sp1_gpu_receipts'].items():
        assert digest(ROOT/name) == sha
    before = (ROOT/reg['pins']['tensor_cuda/src/kernels.cu']['snapshot']).read_text()
    now = (ROOT/'tensor_cuda/src/kernels.cu').read_text()
    # Include full signature/body, not only baseline attention kernels.
    for start in (m.start() for m in re.finditer(r'__global__\s+void\s+', before)):
        opening = before.index('{', start)
        depth, end = 1, opening+1
        while depth:
            depth += (before[end]=='{') - (before[end]=='}')
            end += 1
        assert before[start:end] in now, before[start:opening]
    assert 'TC_APA_SPLITK_PART_KEYS = 128 * 16;' in now
    assert sp.PART_KEYS == 128*16


def test_baseline_failure_specific_keys_and_output_magnitude():
    reg=json.loads((ART/'registration.json').read_text())
    shape=reg['shapes'][10]
    assert shape['id']=='prefill_s2048_d64_c1_h4_kv4'
    q,k,kq,v=arrays(shape,np.random.SeedSequence([20260907,10]))
    # Use exactly the original chunk sizes to preserve BLAS reference order.
    for h,row,key,expected_thr_bits in [(1,1271,1199,0x3f9db1d7),(3,1137,737,0x3fc7c232)]:
        first=row//32*32;ri=row-first;qr=q[0,h,first:first+32]
        lengths=np.arange(first,first+32)+1
        bulk=qr@kq[0,h].T*np.float32(.125)
        cb=sp.cuda_bulk(qr,kq[0,h],.125)
        oldmask,oldthr=ref.zmask(bulk,reg['zthr'],lengths)
        mask,thr=sp.cuda_zmask(cb,reg['zthr'],lengths)
        assert oldmask[ri,key] and not mask[ri,key]
        assert int(thr[ri].view(np.uint32))==expected_thr_bits
        assert key < lengths[ri] and shape['H']==shape['KVH']
        if h==3:
            e=qr@k[0,h].T*np.float32(.125);ce=sp.cuda_bulk(qr,k[0,h],.125)
            before=ref.dense_scores(np.where(oldmask[ri],e[ri],bulk[ri]),v[0,h],lengths[ri])
            after=ref.dense_scores(np.where(mask[ri],ce[ri],cb[ri]),v[0,h],lengths[ri])
            receipt=next((ART/'gpu').glob(shape['id']+'.*.json'))
            observed=json.loads(receipt.read_text())['G2']['baseline_vs_own_emulator']['max_abs']
            assert abs(float(abs(before-after).max())-observed)<1e-7
            assert observed>reg['data']['gpu_fp32_tolerance']['atol']


def test_final_scoring_uses_complete_pinned_history_and_rejects_unmatched_hits():
    from apa_sp1_1_scoring import registered_receipts,score
    rows=registered_receipts();scores=score(rows)
    assert len(rows)==48 and all(s['verdict'] in ['HIT','MISS'] for s in scores.values())
    assert all(s['receipts'] for s in scores.values())
    assert sum(not r['tail']['matched'] for r in rows)==14
    assert scores['P3_half_shapes_deviation']['verdict']=='HIT'
    assert scores['P2_prefill_overlap_ge_0_8']['verdict']=='MISS'
    assert scores['P3_all_prefill_speed']['verdict']=='MISS'
    assert scores['A4_decode_speed_le_1']['verdict']=='MISS'  # coverage, not a made-up speed failure
    # A forged favorable number cannot turn unmatched coverage into a hit.
    altered=json.loads(json.dumps(rows))
    for row in altered:
        if not row['tail']['matched']:
            row['G3']['speedup']=.01;row['G3']['deviation_ratio']=.01
    assert score(altered)['A4_decode_speed_le_1']['verdict']=='MISS'
