"""Record collection and phase outcomes from one exported production suite."""
import json
import os
from pathlib import Path
import sys
import pytest

class Recorder:
    def __init__(self,path):
        self.path=path
        self.ids=[]
        self.collect=[]
        self.phases={}

    def pytest_collection_finish(self,session):
        self.ids=[item.nodeid for item in session.items]

    def pytest_collectreport(self,report):
        if not report.passed:
            self.collect.append(dict(id=report.nodeid,outcome=report.outcome,reason=str(report.longrepr)))

    def pytest_runtest_logreport(self,report):
        rec=dict(outcome=report.outcome)
        if report.longrepr:
            rec['reason']=str(report.longrepr[2] if isinstance(report.longrepr,tuple) else report.longrepr)
        if hasattr(report,'wasxfail'):
            rec['xfail']=str(report.wasxfail)
        self.phases.setdefault(report.nodeid,{})[report.when]=rec

    def pytest_sessionfinish(self,session,exitstatus):
        self.path.write_text(json.dumps(dict(ids=self.ids,collection=self.collect,phases=self.phases,exit=int(exitstatus)),indent=1)+'\n')

def main():
    if os.environ.get('DS1PORT_GPU_SUITE'):
        import subprocess
        subprocess.run(['forge-gpu-lease-check','--require-held'],check=True)
    import tensor_cuda as tc
    root=Path.cwd()
    assert Path(tc._C.__file__).resolve().is_relative_to(root/'tensor_cuda')
    if os.environ.get('DS1DEF_MODULE'):
        assert Path(tc._C.__file__).resolve() == Path(os.environ['DS1DEF_MODULE'])
        import tc_signal
        assert Path(tc_signal.__file__).resolve().is_relative_to(root/'tc_signal')
    out=Path(sys.argv[1]);args=sys.argv[2:]
    return pytest.main(['-q','-p','no:cacheprovider','--tb=short','--ignore=tensor_cuda/tests/test_selector_accuracy.py',*args],plugins=[Recorder(out)])
if __name__=='__main__':
    sys.exit(main())

class Shard:
    """Check the complete module collection before deselecting the other registered slices."""
    def __init__(self,full_ids,selected):
        self.full_ids=full_ids
        self.selected=selected

    def pytest_collection_modifyitems(self,config,items):
        by_id={item.nodeid:item for item in items}
        assert len(by_id)==len(items) and set(by_id)==set(self.full_ids),'collection differs from sealed file'
        selected=set(self.selected)
        config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in selected])
        items[:]=[by_id[node] for node in self.selected]
