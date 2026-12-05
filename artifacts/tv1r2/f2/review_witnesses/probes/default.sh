set -eu
s=$(mktemp -d "$TMPDIR/default.XXXXXX")
driver=/tmp/tv1rev2_e2768ea55/scripts/tv1r2_suite.py
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for arm in 7a21f68e e2768ea55; do
  test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 12582912
  x=/tmp/tv1rev2_$arm
  mkdir "$s/$arm"
  rc=0
  TMPDIR="$s/$arm" PYTHONPATH="$x/tensor_cuda:$x/tc_signal:$x" bwrap --ro-bind / / --dev /dev --proc /proc \
    --tmpfs "$HOME/.cache/huggingface" --bind "$s" "$s" --chdir "$x" python3 -B -P "$driver" --out "$s/$arm/data.json" \
    --basetemp "$s/$arm/temp" --collect > "$s/$arm/pytest.log" 2>&1 || rc=$?
  echo "$arm root exit=$rc"
done
python3 - "$s" <<'PY'
import json,sys
from pathlib import Path
s=Path(sys.argv[1])
rows=json.loads(Path('/tmp/tv1rev2_e2768ea55/artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json').read_bytes())
moves={r['id'] for r in rows if r['change']=='retire-to-lab'}
collections=[]
for arm in ('7a21f68e','e2768ea55'):
    j=json.loads((s/arm/'data.json').read_bytes())
    ids={n for n in j['collected'] if n.startswith(('tc_signal/tests/','tensor_cuda/tests/'))}
    print(arm,'root',len(j['collected']),'production',len(ids),'root collection errors',sum(e['outcome']=='failed' for e in j['collection_outcomes']))
    collections.append(ids)
a,b=collections
print('unexpected lost default IDs:',sorted(a-b-moves))
print('added default IDs:',sorted(b-a))
print('moved IDs left in default:',sorted(b & moves))
print('scratch',s)
PY

