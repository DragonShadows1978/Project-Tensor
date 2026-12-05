set -eu
x=/tmp/tv1rev2_e2768ea55
p=$PWD/artifacts/tv1rev2/probes
s=$(mktemp -d "$TMPDIR/provenance.XXXXXX")
export TMPDIR="$s"
printf '{"runs":[]}\n' > "$s/empty-plan.json"
python3 -B -P "$x/scripts/tv1r2_f1_audit.py" "$x" "$s/work" "$s/result.json" --plan "$s/empty-plan.json"
python3 - "$s/result.json" <<'PY'
import json,sys
j=json.load(open(sys.argv[1]))
print('G2 empty plan: passed=%s runs=%d' % (j['passed'],len(j['runs'])))
PY
tracked="$x/tensor_cuda/tests/test_apa_sp2.py"
cp "$tracked" "$s/changed.py"
echo '# review-only content drift control' >> "$s/changed.py"
export EXPECTED="$(sha256sum "$tracked" | cut -d' ' -f1)"
# Git archive (2005 onward) and Bazel sandboxing (2015). A private bind models ordinary source drift without editing the archive.
bwrap --ro-bind / / --dev /dev --proc /proc --ro-bind "$s/changed.py" "$tracked" --chdir "$x" python3 -B -P - <<'PY'
import hashlib,json,os,sys
from pathlib import Path
x=Path.cwd()
sys.path.insert(0,str(x/'scripts'))
import tv1r2_f1_gpu as gpu
r=json.loads(Path(str(x)+'.export.json').read_text())
print('archive source bytes changed:',hashlib.sha256((x/'tensor_cuda/tests/test_apa_sp2.py').read_bytes()).hexdigest()!=os.environ['EXPECTED'])
gpu.check_export(dict(commit=r['commit'],patch_sha256=None),x,'after')
print('check_export: accepted')
PY

