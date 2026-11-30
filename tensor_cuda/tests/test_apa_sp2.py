"""G1: conditional proofs, actual host binding, immutable pins and runner logic.

These are author-run CPU tests, not blind verification or GPU sweep evidence.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from apa_sp2_common import ART, registration, sha
from support.tv1.registrations import SP2_EPSILONS
import apa_sp1_reference as ref
import apa_sp1_1_reference as split




def checked_skip_bound(bulk,exact,epsilon,e_q,mask):
    star=exact.max(-1,keepdims=True)
    relative=np.exp(exact-star)
    # Proof is about unnormalized mass over exp(s_star); normalization cancels.
    skip=~mask
    assert np.all(relative[skip]<epsilon)
    N=skip.sum(-1);Z=relative.sum(-1)
    M=(relative*skip).sum(-1)/Z
    assert np.all(M<=N*epsilon/Z+1e-14)
    mixed=np.where(mask,exact,bulk)
    u=np.exp(mixed-star)
    T=np.abs(u-relative).sum(-1)/Z
    tbound=N*epsilon*(-np.expm1(-e_q))/Z
    assert np.all(T<=tbound+1e-14)
    p=relative/Z[...,None];pt=u/u.sum(-1,keepdims=True)
    assert np.all(np.abs(p-pt).sum(-1)<=np.minimum(2,2*tbound)+2e-14)


def test_10000_known_error_draws_skip_mass_perturbation_and_monotonicity():
    rng = np.random.default_rng(19)
    known_errors = (0.0, 0.05, 0.5, 2.0, 8.0)
    visited=skipped=0
    for offset in range(0, 10_000, 100):
        e_q=known_errors[(offset // 100) % len(known_errors)]
        epsilon=SP2_EPSILONS[(offset // 100) % len(SP2_EPSILONS)]
        exact=rng.normal(0,6,size=(100, 128))
        bulk=exact+rng.uniform(-e_q,e_q,size=exact.shape)
        delta=-math.log(epsilon)+2*e_q
        prefix=np.maximum.accumulate(bulk,axis=-1)
        mask=bulk>=prefix-delta
        checked_skip_bound(bulk,exact,epsilon,e_q,mask)
        # Changing only the suffix cannot invalidate an earlier skip.
        suffix=rng.normal(0,50,size=(100,37))
        whole=np.concatenate([bulk,suffix],axis=-1)
        assert np.array_equal(mask,(whole>=np.maximum.accumulate(whole,axis=-1)-delta)[:,:bulk.shape[-1]])
        assert not np.any((bulk>=whole.max(-1,keepdims=True)-delta)&~mask)
        # Ordered random partitions have smaller prefix maxima; skips remain safe.
        pm=np.zeros_like(mask)
        labels=rng.integers(0,8,size=bulk.shape[-1])
        for p in range(8):
            ix=np.flatnonzero(labels==p)
            if ix.size:pm[:,ix]=bulk[:,ix]>=np.maximum.accumulate(bulk[:,ix],axis=-1)-delta
        assert not np.any(mask&~pm)
        checked_skip_bound(bulk,exact,epsilon,e_q,pm)
        finer=bulk>=prefix-(-math.log(epsilon/10)+2*e_q)
        assert not np.any(mask&~finer)
        visited+=len(bulk);skipped+=int((~mask).sum())
    assert visited==10000 and skipped>10000  # no all-refine/vacuous safety pass


def test_inclusive_boundary_and_large_error_correction_witness():
    eps=.1;e=2.;delta=-math.log(eps)+2*e
    bulk=np.array([e,e-delta-1e-6]);exact=np.array([0.,bulk[1]+e])
    mask=bulk>=np.maximum.accumulate(bulk)-delta
    assert mask.tolist()==[True,False]
    checked_skip_bound(bulk,exact,eps,e,mask)
    # Merely knowing exact weight<eps*w_star does NOT bound arbitrary upward error.
    exact=np.array([0.,math.log(eps)-.01]);badbulk=exact+np.array([0.,2.])
    assert abs(np.exp(badbulk[1])-np.exp(exact[1]))>eps
    # The actual 2e margin prevents that unsafe skip.
    assert (badbulk>=np.maximum.accumulate(badbulk)-delta).all()
    for e in (0.,.5,2.):
        b=np.array([1.,1.]);d=2*e
        assert (b>=np.maximum.accumulate(b)-d).all()


def test_scalar_host_derivation_rounding_and_invalid_domain():
    import tensor_cuda as tc

    for epsilon in [1.0, *SP2_EPSILONS, 1e-300]:
        for e in [0.,.05,.5,2.,8.]:
            exact=-math.log(epsilon)+2*e
            actual=tc._C.apa_sp2_delta(epsilon,e)
            assert actual>=exact
            assert actual==0 or float(np.nextafter(np.float32(actual),np.float32(-np.inf)))<=exact
    for eps,e in [(0,0),(-.1,0),(1.1,0),(np.nan,0),(np.inf,0),(.1,-1),(.1,np.nan),(.1,np.inf),(.1,1e100)]:
        with pytest.raises(RuntimeError):tc._C.apa_sp2_delta(eps,e)


def test_both_entries_agree_on_host_guards_and_cpu_prefill_split_outputs(monkeypatch):
    import tensor_cuda as tc

    monkeypatch.setenv('TC_APA_SP', '1')
    empty=tc.tensor(np.zeros((0,1,1,1),np.float32),device='cpu')
    args=(empty,empty,empty,empty,1.)
    for epsilon,e in [(1.,0.),(.1,.05),(.001,2.)]:
        delta=tc._C.apa_sp2_delta(epsilon,e)
        errors=[]
        for call in [lambda:tc._C.apa_selective_attention_sp(*args,delta),
                     lambda:tc._C.apa_selective_attention_sp_epsilon(*args,epsilon,e)]:
            with pytest.raises(RuntimeError) as caught:call()
            errors.append(str(caught.value))
        assert errors[0]==errors[1] and 'CUDA device' in errors[0]
        rng=np.random.default_rng(19)
        bulk=rng.normal(0,6,size=(4,97)).astype(np.float32)
        exact=bulk+rng.uniform(-e,e,bulk.shape).astype(np.float32)
        values=rng.normal(size=(4,97,3)).astype(np.float32)
        manual=np.float32(-math.log(epsilon)+2*e)
        if float(manual)<-math.log(epsilon)+2*e:manual=np.nextafter(manual,np.float32(np.inf))
        a,am=ref.online_batch(bulk,exact,values,delta)
        b,bm=ref.online_batch(bulk,exact,values,manual)
        assert np.array_equal(a,b) and np.array_equal(am,bm)
        for row in range(4):
            parts=np.array_split(np.arange(97),5)
            a,am=split.partition_online(bulk[row],exact[row],values[row],delta,parts,.3)
            b,bm=split.partition_online(bulk[row],exact[row],values[row],manual,parts,.3)
            assert np.array_equal(a,b) and np.array_equal(am,bm)
    monkeypatch.delenv('TC_APA_SP')
    with pytest.raises(RuntimeError,match='requires TC_APA_SP=1'):
        tc._C.apa_selective_attention_sp_epsilon(*args,.1,.5)


def example_table():
    from tensor_cuda.apa_sp2 import REGISTRATION_SHA256

    return dict(registration_sha256=REGISTRATION_SHA256,status='FROZEN',
                quantizer='turboquant_lloyd_max_rotated_fp32',measurement_classes=64,
                statistic='maximum_over_all_registered_G2_valid_scores',
                entries={f'{b}:{D}':dict(e_q=.5,count=1,mean=.5,max=.5,p99_9=.5) for b in (2,4) for D in (64,128)})


def test_table_provenance_no_fallback_and_launcher_lookup(tmp_path,monkeypatch):
    import tensor_cuda as tc

    path = tmp_path / 'synthetic_UNIT_TEST_ONLY.json'
    path.write_text(json.dumps(example_table()))
    margins=tc.RegisteredMargins.load(path,expected_sha256=sha(path))
    assert margins.lookup(2,128,'float32',1/math.sqrt(128))==.5
    with pytest.raises(TypeError):margins.entries['2:128']=1.
    for args in [(3,64,'float32',.125),(True,64,'float32',.125),(2,64,'float16',.125),(2,64,'float32',1.),(2,32,'float32',1.)]:
        with pytest.raises(ValueError):margins.lookup(*args)
    with pytest.raises(ValueError,match='SHA256'):tc.RegisteredMargins.load(path,expected_sha256='0'*64)
    bad=example_table();bad['measurement_classes']=63;path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='incomplete'):tc.RegisteredMargins.load(path,expected_sha256=sha(path))
    bad=example_table();bad['entries']['2:64']['e_q']=.4;path.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='invalid'):tc.RegisteredMargins.load(path,expected_sha256=sha(path))
    class Fake:
        shape=(1,4,16,64);dtype='float32';ndim=4
    calls=[]
    monkeypatch.setattr(tc._C,'apa_selective_attention_sp_epsilon',lambda *a:calls.append(a) or 'ok')
    monkeypatch.setenv('TC_APA_SP','1')
    q=Fake()
    assert tc.apa_selective_attention_sp(q,q,q,q,.125,.001,bulk_bits=2,margins=margins)=='ok'
    assert calls[0][5:7]==(.001,.5)
    with pytest.raises(ValueError,match='registered margin'):
        tc.apa_selective_attention_sp(q,q,q,q,.125,.001,bulk_bits=2,margins=None)
    monkeypatch.delenv('TC_APA_SP')
    with pytest.raises(RuntimeError,match='TC_APA_SP'):
        tc.apa_selective_attention_sp(q,q,q,q,.125,.001,bulk_bits=2,margins=margins)






