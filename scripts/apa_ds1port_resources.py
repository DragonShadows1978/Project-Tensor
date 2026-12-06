"""Re-derive the blind review's static kernel resource census on the current exports."""
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/apa_ds1port_impl'
sys.path.insert(0, str(ROOT/'scripts'))
from apa_ds1port_build import sha

CUDA = Path('/usr/local/cuda-12.6/bin')
FAMILY = re.compile(r'(eb3::|eb4::|spq1::prepare|spq1::pack_tq|spq4::select_pv)')


def census(arm):
    # Project-Tensor REV1 p3 (2026), NVIDIA cuobjdump CUDA 12.6 (2024).
    build = json.loads((ART/f'BUILD_{arm}.json').read_text())
    module = ROOT/build['module']
    assert sha(module) == build['module_sha256']
    cmd = [CUDA/'cuobjdump', '--dump-resource-usage', module]
    raw = subprocess.check_output(cmd,text=True,timeout=180)
    (ART/f'A6_RESOURCES_{arm}.txt').write_text(raw)
    nodes = re.findall(r'Function (\S+):\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',raw)
    names = '\n'.join(r[0] for r in nodes)+'\n'
    symbols = subprocess.check_output([CUDA/'cu++filt'],input=names,text=True,timeout=45).splitlines()
    groups = defaultdict(list)
    for name,(_, *values) in zip(symbols,nodes,strict=True):
        family = name.split('(',1)[0]
        if FAMILY.search(family):
            groups[family].append(tuple(map(int,values)))
    return {name:sorted(values) for name,values in sorted(groups.items())}


def main():
    b,p=map(census,'BP')
    assert b.keys()==p.keys() and len(b)==11
    changes={name:{'B':b[name],'P':p[name]} for name in b if b[name]!=p[name]}
    assert len(changes)==6
    result=dict(fields=['registers','stack_bytes','shared_bytes','local_bytes'],changes=changes,
        unchanged=sorted(b.keys()-changes.keys()),oracle='APA-DS1PORT-REV1 probes/p3_resource_usage.out')
    (ART/'INTENDED_CHANGES.json').write_text(json.dumps(dict(
        static_kernel_resources=result,
        public_stubs='apa_eb3_pitched and apa_eb4_pitched raise R9 on non-packed builds',
        pitched_append='Rows-only binding; storage identity checked for every prefill source',
    ),indent=2)+'\n')
    print('resource families changed:',len(changes))


if __name__=='__main__':
    main()
