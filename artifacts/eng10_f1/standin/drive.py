import os,sys,subprocess
from pathlib import Path
W='/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10'
sys.path.insert(0,W+'/scripts')
import eng10f1_exit_rows as x, eng10_common as ec
real=subprocess.run
def run(a,*r,**k):
    if isinstance(a,list) and len(a)>2 and a[1]=='-c' and k.get('env'):
        e=k['env']=dict(k['env']); e['LD_PRELOAD']=' '.join(filter(None,[e.get('LD_PRELOAD'),'/tmp/eng10f1_stand/fake.so']))
        e['LD_LIBRARY_PATH']='/tmp/eng10f1_stand/libcu'
        if 'tc_signal' in a[2]: e['PYTHONPATH']=('/tmp/eng10f1_stand/torchstub:' if os.environ.get('STUB') else '')+e['PYTHONPATH']
    return real(a,*r,**k)
subprocess.run=run
out=Path(sys.argv[1]); home=out.parent/(out.stem+'_scratch'); home.mkdir(parents=True,exist_ok=True)
x.session(Path(sys.argv[2]),out,ec.read(sys.argv[3]),home)
