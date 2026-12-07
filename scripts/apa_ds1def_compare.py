"""Compare matched pytest phases and retain every raw difference separately."""
import re
from collections import Counter

def compact_outcomes(outcomes):
    # CPython object repr (Python 3), Project-Tensor A3.2 (2026): normalize address tokens only.
    return {key: {**value, 'message': re.sub(r'0x[0-9a-fA-F]+', '<address>', value['message'])}
            if not key.endswith('/route')
            and isinstance(value, dict) and set(value) == {'type', 'message'} else value
            for key, value in outcomes.items()}


def canonical(text):
    text=re.sub(r'/build-ds1def/(?:r[23]/)?(?:B|P)(?:_hooks)?/export/', '/build-ds1def/{arm}/export/',text)
    text=re.sub(r'/tmp/ds1def_(?:impl_r2|f1)_scratch/(?:catalogue-)?g7-(?:suites|root)-[BP]/','/tmp/{pytest}/',text)
    text=re.sub(r'/tmp/ds1def_(?:impl_(?:r2_)?|f1_)live[_-][^/]+/pytest/', '/tmp/{pytest}/',text)
    return re.sub(r'(<function [\w.]+ at )0x[0-9a-f]+>',r'\1{address}>',text)

def compare_suite(b,p):
    differences=[];rendering=[]
    def compare(key,a,z):
        if a==z:return
        if isinstance(a,str) and isinstance(z,str):
            left,right=canonical(a),canonical(z)
            if key == ('tensor_cuda/tests/test_dlpack.py::'
                       'test_fix2_n5_release_starting_during_the_wait_leaks_without_gil/call/reason'):
                clock=r'("shutdown_wait_us": )\d+'
                left,right=(re.sub(clock,r'\1{time}',text) for text in (left,right))
            if left==right:
                rendering.append(key)
                return
        differences.append(key)
    compare('ids',b['ids'],p['ids'])
    compare('exit',b['exit'],p['exit'])
    compare('collection size',len(b['collection']),len(p['collection']))
    for a,z in zip(b['collection'],p['collection']):
        for field in a.keys()|z.keys():compare('collection/'+a['id']+'/'+field,a.get(field),z.get(field))
    for node in b['phases'].keys()|p['phases'].keys():
        left=b['phases'].get(node,{});right=p['phases'].get(node,{})
        for phase in left.keys()|right.keys():
            a,z=left.get(phase,{}),right.get(phase,{})
            for field in a.keys()|z.keys():compare('/'.join((node,phase,field)),a.get(field),z.get(field))
    return dict(ids=len(b['ids']),differences=sorted(differences),local_renderings=sorted(rendering),
                normalization='export and pytest scratch paths, Python function repr addresses, and shutdown_wait_us in the one registered DLPack call reason; full unmodified traces in the input receipts')
