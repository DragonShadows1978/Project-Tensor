#!/usr/bin/env bash
# Inside the r15 L160 bwrap: device-node count, check-seal, verify-only, G1 structural diff vs r14 and G2 hashes (vs the
# seat's G1/G2), H2 (462 r15 rows), check-seal again, then H1 last.
set -u
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
R=/tmp/ds1lead_r15
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal.log" 2>&1
rc=$?; echo "check-seal exit=$rc $(date -Is)"; tail -1 "$O/check_seal.log"
[ "$rc" = 0 ] || exit 3
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 GIT_DIR="$D/.git" timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --verify-only > "$O/verify_only.log" 2>&1
echo "verify-only exit=$? $(date -Is)"; tail -3 "$O/verify_only.log"
python3 -B -P - "$R/r14_manifest.json" "$A/STAGED_MANIFEST.json" "$O/seat_G1.json" "$O/G1_G2_LEAD.json" <<'PY'
import collections, hashlib, json, sys
a, b, sg1 = (json.load(open(p)) for p in sys.argv[1:4])
CORR = {"status", "identity", "distinct", "prefix", "recovery", "append-rows", "compact", "logit-cell", "logit-window",
        "copy", "copy-memory", "sptk8-memory", "speed"}
cnt = collections.Counter(); unexpected = []
for k in a.keys() | b.keys():
    if k in ('lines', 'scripts', 'cpu_receipts') or a.get(k) == b.get(k): continue
    unexpected.append(k)
scripts = sorted(f for f in a['scripts'].keys() | b['scripts'].keys() if a['scripts'].get(f) != b['scripts'].get(f))
replaced = sorted(f for f in a['cpu_receipts'] if f in b['cpu_receipts'] and a['cpu_receipts'][f] != b['cpu_receipts'][f])
added = sorted(set(b['cpu_receipts']) - set(a['cpu_receipts'])); removed = sorted(set(a['cpu_receipts']) - set(b['cpu_receipts']))
carried = changed = 0
for lab in a['lines'].keys() | b['lines'].keys():
    la, lb = a['lines'].get(lab), b['lines'].get(lab)
    if la == lb: carried += 1; continue
    changed += 1
    sel = la is not None and not la.get('mutant') and (la['step'] in CORR or lab.startswith('compact-tri-'))
    if not sel or lb is None: unexpected.append(lab); continue
    for f in la.keys() | lb.keys():
        if f != 'argv' and la.get(f) != lb.get(f): cnt['lines.' + f] += 1
    xa, xb = la['argv'], lb['argv']
    if len(xa) != len(xb): unexpected.append(lab); continue
    for i, (p, q) in enumerate(zip(xa, xb)):
        if p != q: cnt[f'lines.argv.{xa[i-1]}'] += 1
    import re
    if not (lb['out'].endswith('-r15') and re.sub(r'-r\d+$', '-r15', la['out']) == lb['out']): unexpected.append(lab)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
g2 = {f: dict(export=sha(f), r14_pin=a['scripts'][f], r15_pin=b['scripts'][f])
      for f in ('scripts/apa_ds1port_harness/compact_timing.py', 'scripts/apa_ds1port_score.py')}
out = dict(changed=dict(cnt), changed_lines=changed, carried=carried, unexpected=unexpected, scripts=scripts,
           replaced=replaced, added=added, removed=removed,
           only_allowed=(set(cnt) <= {'lines.out', 'lines.argv.--out'} and scripts == sorted(sg1['changed_scripts'])
                         and [x.split('/')[-1] for x in replaced] == sorted(sg1['replaced_receipts'])
                         and [x.split('/')[-1] for x in added] == sorted(sg1['added_receipts']) and not removed),
           equal_to_seat_G1=(cnt['lines.out'] == sg1['changed_fields']['lines.out'] == changed == 462
                             and cnt['lines.argv.--out'] == sg1['changed_fields']['lines.argv.--out'] and carried == sg1['carried']),
           g2=g2, g2_pass=all(len(set(v.values())) == 1 for v in g2.values()))
json.dump(out, open(sys.argv[4], 'w'), indent=1)
print('G1 lead:', dict(cnt), '| changed lines', changed, '| carried', carried, '| scripts', len(scripts), '| replaced', replaced,
      '| added', added, '| removed', removed, '| unexpected', len(unexpected), unexpected[:5])
print('G1 only allowed:', out['only_allowed'], '| equal to seat G1:', out['equal_to_seat_G1'])
print('G2 lead: all three hashes equal per file', out['g2_pass'])
PY
echo "G1/G2 exit=$? $(date -Is)"
for pass in other tri; do
echo "H2 $pass start $(date -Is)"
env CUDA_VISIBLE_DEVICES= H2PASS=$pass timeout 7200 nice -n 19 python3 -B -P - "$D" "$R/h2_$pass" > "$O/h2_$pass.log" 2>&1 <<'PY'
import json, os
from pathlib import Path
import sys

live, out = sys.argv[1:]
art = Path.cwd() / "artifacts/apa_ds1port_impl"
sys.path[:0] = [str(art / "r11_staging/host"), str(art / "r13_staging/host")]
import check
from h2 import planned

lines = json.loads((art / "STAGED_MANIFEST.json").read_text())["lines"]
r15 = [label for label, line in lines.items() if line["out"].endswith("-r15")]
assert len(r15) == 462
tri = [label for label in r15 if label.startswith("compact-tri-")]
if os.environ["H2PASS"] == "tri":
    labels = tri
    check.planned = planned
else:
    labels = [label for label in r15 if label not in tri]
assert len(labels) == (360 if os.environ["H2PASS"] == "tri" else 102)
sys.argv = [sys.argv[0], "r10", live, out, "--jobs", "8", "--only", *labels]
sys.exit(check.main())
PY
echo "H2 $pass exit=$? $(date -Is)"; tail -2 "$O/h2_$pass.log"
done
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal_after.log" 2>&1
echo "check-seal after G1 and H2 exit=$? $(date -Is)"; tail -1 "$O/check_seal_after.log"
mkdir -p "$R/h1-out" || exit 2
env CUDA_VISIBLE_DEVICES= TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1 DS1PORT_ARM=P DS1PORT_OUT=$R/h1-out \
  PYTHONPATH="$X/tensor_cuda/build-ds1port/P_M/export/tensor_cuda:$X/tensor_cuda/build-ds1port/P:$X/scripts:$X/scripts/apa_ds1port_harness" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TC_APA_SP=1 HF_HUB_OFFLINE=1 \
  timeout 1800 nice -n 19 python3 -B -P scripts/apa_ds1port_h1.py > "$O/h1.log" 2>&1
echo "H1 exit=$? $(date -Is)"; tail -2 "$O/h1.log"
python3 -B -P - "$A" "$O" <<'PY'
import json, sys
a, o = sys.argv[1], sys.argv[2]
L = lambda p: json.load(open(p))
h, c = L(f"{a}/HARNESS_HOST_CHECK_A5.json"), L(f"{o}/committed_HARNESS_HOST_CHECK_A5.json")
print("H1 lead: steps", len(h["steps"]), "passed", sum(s["passed"] for s in h["steps"]),
      "slices", len(h["slices"]), "passed", sum(s["passed"] for s in h["slices"]))
ct = lambda d: [s for s in d["steps"] if s["step"] == "compact-timing"]
print("H1 compact rows:", len(ct(h)), "equal to the pinned r14 record:", ct(h) == ct(c))
print("H1 module:", h.get("module"))
PY
