import importlib.util, os, subprocess, sys, torch
torch.cuda.is_available=lambda: True
D='/tmp/eng10f1_stand/new/'
s=importlib.util.spec_from_file_location('t5',D+'tc_signal/tests/test_fix5_findings.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
open('/tmp/eng10f1_stand/hold.c','w').write(m._DEVICE_HOLD_C); subprocess.run(['gcc','-shared','-fPIC','-O1','-o','/tmp/eng10f1_stand/hold.so','/tmp/eng10f1_stand/hold.c'],check=True)
env=m._env(LD_PRELOAD='/tmp/eng10f1_stand/fake.so',LD_LIBRARY_PATH='/tmp/eng10f1_stand/libcu',PYTHONPATH=D+'tensor_cuda:'+D+'tc_signal')
for mode in ('one_pending','one_pending_then_drained','completed_pending','record_fail'):
    r,res=m._run(m._V502_SCRIPT,'/tmp/eng10f1_stand/fake.so',mode,'/tmp/eng10f1_stand/hold.so',env=env)
    print(mode,r.returncode,res and {k:res.get(k) for k in ('entries_after_staging','call','entries_before_sync','entries_after_sync','second_sync','correct')}, r.stderr[-300:])
