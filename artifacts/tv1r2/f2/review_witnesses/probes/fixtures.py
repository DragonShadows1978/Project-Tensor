"""Exercise the archived fixture checks without the GPU module prologue or external caches."""
# Prior art: pytest parametrization (pytest, 2004 onward), mutation testing (1978).
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest

root = Path('/tmp/tv1rev2_e2768ea55')
s = Path(os.environ['TMPDIR'])/'fixtures-control'
s.mkdir()
def function(path, name):
    module=ast.parse((root/path).read_bytes())
    return next(n for n in module.body if getattr(n,'name',None)==name)
def module_ast(nodes):
    return ast.Module(body=nodes,type_ignores=[])
def check_skip(path, name, arguments, globals):
    node=function(path,name)
    node.decorator_list=[]
    exec(compile(module_ast([node]),str(root/path),'exec'),globals)
    try:
        globals[name](*arguments)
    except pytest.skip.Exception as exc:
        print(name, 'SKIP', str(exc))
    else:
        raise AssertionError('expected incomplete input to be skipped')
a=root/'artifacts/apa_sp3'
snapshot = s/'snapshot'
snapshot.mkdir()
a4=json.loads((a/'a4_torch_sources.json').read_text())
protocol=json.loads((a/'protocol_amendment.json').read_text())
for name in a4['files']:
    if name!='modeling_minicpm.py':
        (snapshot/name).write_bytes(b'present but incorrect')
old=next(iter(protocol['input_sha256']))
protocol['input_sha256']={str(s/'missing'):protocol['input_sha256'][old],str(snapshot/'config.json'):'0'*64}
common=SimpleNamespace(ART=a,read=lambda p:protocol if p.name=='protocol_amendment.json' else a4,
                       registration=lambda:{'model':{'snapshot':str(snapshot)}})
for file,name,args in [('test_apa_sp3','test_protocol2_wrong_stream_sha_red',(None,s,'file_bytes')),('test_apa_sp3_a4','test_hf_snapshot_cpu_import_load_and_sliced_head',(s,None))]:
    check_skip('tensor_cuda/tests/'+file+'.py',name,args,dict(common=common,Path=Path,pytest=pytest))
manifest=s/'manifest.json'
manifest.write_text('{"cases":[]}')
src='tc_signal/tests/test_lstm.py'
nodes=[function(src,'_fixture_cases'),ast.parse('FIXTURE_CASES=_fixture_cases()').body[0],function(src,'test_lstm_real_fixture')]
test=s/'test_lstm_slice.py'
test.write_text("import json,os,pytest,hashlib\nFIXTURES_DIR="+repr(str(s))+"\n"+ast.unparse(module_ast(nodes))+'\n')
print('present manifest SHA-256:',hashlib.sha256(manifest.read_bytes()).hexdigest(),flush=True)
subprocess.run([sys.executable,'-m','pytest','-p','no:cacheprovider','--basetemp',str(s/'bt'),'-q','-rs',str(test)],cwd=s,env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),check=True)

