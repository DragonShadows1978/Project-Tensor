set -u
x=/tmp/tv1rev2_e2768ea55
p=$PWD/artifacts/tv1rev2/probes
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python3 - "$x" <<'PY'
from pathlib import Path
import sys,json,subprocess,os
root=Path(sys.argv[1])
# Git archive (2005 onward) and F1's own inventory format. No native overlays in this source-only control.
names=sorted(str((Path(base)/n).relative_to(root)) for base,_,files in os.walk(root) for n in files)
receipt=json.loads(Path('artifacts/tv1r2/f1/lead_l160/EXPORT_e2768ea55.json').read_text())
assert names==receipt['tree']
Path(str(root)+'.export.json').write_text(json.dumps(dict(tree=names,products={},commit=receipt['commit'],patch=None)))
print('archive entries identical to lead inventory:',len(names))
PY
python3 -B -P "$x/scripts/tv1r2_f1_audit.py" "$x" "$TMPDIR/audit" "$TMPDIR/audit.json" --plan "$x/artifacts/tv1r2/f1/G2_PLAN_F1.json" > "$TMPDIR/audit.stdout" 2>&1
echo "registered audit exit=$?"
cat "$TMPDIR/audit/test_apa_p1f1_cpu/pytest.log" | sed "s|$HOME|\$HOME|g"
tail -1 "$TMPDIR/audit.stdout"

