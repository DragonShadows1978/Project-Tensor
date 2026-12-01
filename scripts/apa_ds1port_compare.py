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
    text=re.sub(r'/build-ds1port/(?:B|P)(?:_hooks)?/export/', '/build-ds1port/{arm}/export/',text)
    text=re.sub(r'/tmp/ds1port_impl_scratch/g8-native-[BP]/','/tmp/{pytest}/',text)
    text=re.sub(r'/tmp/ds1port_impl_suite-[^/]+/pytest/', '/tmp/{pytest}/',text)
    return re.sub(r'(<function [\w.]+ at )0x[0-9a-f]+>',r'\1{address}>',text)

def compare_suite(b,p):
    differences=[];rendering=[]
    def compare(key,a,z):
        if a==z:return
        if isinstance(a,str) and isinstance(z,str) and canonical(a)==canonical(z):
            rendering.append(key)
        else:differences.append(key)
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
                normalization='export and pytest scratch paths, Python function repr addresses only; full unmodified traces in the input receipts')
