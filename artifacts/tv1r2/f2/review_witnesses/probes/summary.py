"""Reconcile paired default collections, the main registration and the F17 row."""
# Prior art: Git archive (Git, 2005 onward), SHA-256 (FIPS 180-2, 2002), pytest node IDs.
import csv,hashlib,json,os
from collections import Counter
from pathlib import Path

x=Path('/tmp/tv1rev2_e2768ea55')
out=Path('artifacts/tv1rev2/probes')
s=Path(next(line.split(' ',1)[1] for line in (out/'default.txt').read_text().splitlines() if line.startswith('scratch ')))
def read(path):
    return json.loads(path.read_bytes())
a,b=[read(s/arm/'data.json') for arm in ['7a21f68e','e2768ea55']]
rows=read(out/'intended_census.json')
by_id={r['id']:r['change'] for r in rows}
lost=set(a['collected'])-set(b['collected'])
print('bare-export default IDs lost by registered class:',dict(sorted(Counter(by_id.get(i,'unlisted') for i in lost).items())))
print('unlisted lost default IDs:',sum(n not in by_id for n in lost))
print('SP1 host collection:',next(r['reason'] for r in b['collection_outcomes'] if r['id']=='tensor_cuda/tests/test_apa_sp1_host.py'))
print('registered rewrites with recorded G1 kill:',sum(r['change']=='rewrite' and bool(r['g1']) for r in rows))
print('returned IDs with baseline-identical test function:',sum(r['change']=='return-to-suite' and r['production_eq_baseline'] for r in rows))
reg=Path('/mnt/ForgeRealm/Project-Tensor/artifacts/apa_sp2/registration.json')
print('production registration bytes SHA-256:',hashlib.sha256(reg.read_bytes()).hexdigest(),'G1 seed:',read(reg)['G1']['seed'])
with (x/'artifacts/tv1r2/TRIAGE_R2.csv').open() as f:
    triage=list(csv.DictReader(f))
print('amended rule 2 census:',dict(Counter('SP3' if r['test_file'].endswith('/test_apa_sp3.py') else 'SP4G' for r in triage if r['a2_rule']=='2')))
print('F17 row:',next(r['a2_skip'] for r in triage if r['test_id'].endswith('::test_host_fixture_geometry_census')))
source=(x/'tc_signal/tests/test_bwd_r4b_public_conv_backward.py').read_text().splitlines()
for line in (126,127,128):
    print(line,source[line-1].strip())

