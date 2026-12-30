"""Run the same step witnesses on B and Epp in separate interpreters."""
# Project-Tensor ENG-DNPF1 (2026) module isolation. Local exact text comparison.
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1f4_build import ART, TMP, ROOT, check, floors, save, sha

assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
test = ROOT / "tensor_cuda/tests/test_dnpf1f3_refusals.py"
pinned_test = subprocess.check_output(["git","--no-optional-locks","show","a2450da45:tensor_cuda/tests/test_dnpf1f3_refusals.py"], cwd=ROOT)
assert test.read_bytes() == pinned_test
runs = {}
directory = TMP / sys.argv[1]
directory.mkdir()
for arm in ("B", "Epp"):
    build = check(arm)
    pkg = str(Path(build["source"]) / "tensor_cuda")
    env = dict(os.environ, PYTHONPATH=pkg, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OPENBLAS_NUM_THREADS="1")
    cmd = ["timeout","180s","nice","-n","19","python3","-B","-P","-c",
           "import tensor_cuda as tc,pytest,sys; assert tc._C.__file__==sys.argv[1]; sys.exit(pytest.main(sys.argv[2:]))",
           build["module"],"-p","no:cacheprovider","--import-mode=importlib","-s","-v","--tb=short",
           str(test)+("::test_step_messages" if arm=="B" else "")]
    floors("T1 "+arm)
    run = subprocess.run(cmd, cwd=directory, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = directory/(arm+".log")
    log.write_text(run.stdout)
    def capture(key):
        return next((json.loads(s.split(key)[1]) for s in run.stdout.splitlines() if key in s and key+"{" in s),None)
    runs[arm] = dict(module=build["module_sha256"], argv=cmd, log=str(log), sha256=sha(log), rc=run.returncode,
                     step=capture("STEP_MESSAGES "), child=capture("CHILD_CACHE "), summary=run.stdout.splitlines()[-1:])
    print(arm,run.returncode,runs[arm]["summary"],flush=True)
ok = all(r["rc"]==0 for r in runs.values()) and runs["Epp"]["child"] and runs["B"]["step"] and runs["B"]["step"]==runs["Epp"]["step"]
save(ART/(sys.argv[1]+".json"),dict(runs=runs,step_exact=bool(ok),step_rows=len(runs["B"]["step"] or {}),
     test_sha256=sha(test),shape_rows=7,extent_rows=22,limit_rows=12,real_fork=False,mixed_device="G4 staged",verdict="PASS" if ok else "RED"))
raise SystemExit(0 if ok else 1)
