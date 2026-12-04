#!/usr/bin/env bash
# Inside the r14 L160 bwrap: device-node count, check-seal, verify-only, G1 structural diff vs r13 and G2 hashes (vs the
# seat's G1/G2), H2 (360 r14 rows, compared per row with the seat's H2_ROWS.tsv), check-seal again, then H1 last.
set -u
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
R=/tmp/ds1lead_r14b
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal.log" 2>&1
rc=$?; echo "check-seal exit=$rc $(date -Is)"; tail -1 "$O/check_seal.log"
[ "$rc" = 0 ] || exit 3
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 GIT_DIR="$D/.git" timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --verify-only > "$O/verify_only.log" 2>&1
echo "verify-only exit=$? $(date -Is)"; tail -1 "$O/verify_only.log"
python3 -B -P - "$R/r13_manifest.json" "$A/STAGED_MANIFEST.json" "$O/seat_G1.json" "$O/seat_G2.json" "$O/G1_G2_LEAD.json" <<'PY'
import collections, hashlib, json, sys
a, b, sg1, sg2 = (json.load(open(p)) for p in sys.argv[1:5])
cnt = collections.Counter(); unexpected = []
for k in a.keys() | b.keys():
    if k == 'lines' or a.get(k) == b.get(k): continue
    if k == 'scripts':
        for f in a[k].keys() | b[k].keys():
            if a[k].get(f) != b[k].get(f): cnt[f] += 1
    else: unexpected.append(k)
same = 0
for lab in a['lines'].keys() | b['lines'].keys():
    la, lb = a['lines'].get(lab), b['lines'].get(lab)
    if not lab.startswith('compact-tri-'):
        same += la == lb
        if la != lb: unexpected.append(lab)
        continue
    for f in la.keys() | lb.keys():
        if f != 'argv' and la.get(f) != lb.get(f):
            cnt[f] += 1
    xa, xb = la['argv'], lb['argv']
    if len(xa) != len(xb): unexpected.append(lab); continue
    for i, (p, q) in enumerate(zip(xa, xb)):
        if p != q: cnt[f'argv {xa[i-1]}'] += 1
    if not (lb['out'].endswith('-r14') and xb[xb.index('--max') + 1] == '900' and xb[xb.index('timeout') + 1] == '600s'): unexpected.append(lab)
allowed = {'out', 'argv --max', 'argv --out', 'argv timeout', 'scripts/apa_ds1port_step.py', 'scripts/apa_ds1port_seal.py'}
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
g2 = {f: dict(export=sha(f), r13_pin=a['scripts'][f], r14_pin=b['scripts'][f], seat_r13_pin=sg2[f]['r13_pin'])
      for f in ('scripts/apa_ds1port_harness/compact_timing.py', 'scripts/apa_ds1port_score.py')}
out = dict(changed=dict(cnt), unexpected=unexpected, other_lines_equal=same, only_allowed=set(cnt) <= allowed,
           equal_to_seat_G1=dict(cnt) == sg1['changed_fields'] and same == sg1['other_lines_unchanged'],
           g2=g2, g2_pass=all(len(set(v.values())) == 1 for v in g2.values()))
json.dump(out, open(sys.argv[5], 'w'), indent=1)
print('G1 lead:', dict(cnt), '| other lines equal', same, '| unexpected', len(unexpected), '| equal to seat G1', out['equal_to_seat_G1'])
print('G2 lead: all four hashes equal per file', out['g2_pass'])
PY
echo "G1/G2 exit=$? $(date -Is)"
echo "H2 start $(date -Is)"
env CUDA_VISIBLE_DEVICES= timeout 7200 nice -n 19 python3 -B -P - "$D" "$R/h2" > "$O/h2.log" 2>&1 <<'PY'
import json
from pathlib import Path
import sys

live, out = sys.argv[1:]
art = Path.cwd() / "artifacts/apa_ds1port_impl"
sys.path[:0] = [str(art / "r11_staging/host"), str(art / "r13_staging/host")]
import check
from h2 import planned

lines = json.loads((art / "STAGED_MANIFEST.json").read_text())["lines"]
labels = [label for label, line in lines.items()
          if label.startswith("compact-tri-") and line["out"].endswith("-r14")]
assert len(labels) == 360
check.planned = planned
sys.argv = [sys.argv[0], "r10", live, out, "--jobs", "8", "--only", *labels]
sys.exit(check.main())
PY
echo "H2 exit=$? $(date -Is)"; tail -3 "$O/h2.log"
python3 -B -P - "$R/h2/H2.json" "$O/seat_H2_ROWS.tsv" "$O/H2_LEAD_VS_SEAT.json" <<'PY'
import csv, json, sys
lead = json.load(open(sys.argv[1]))
key = lambda r: r.get("line") or r.get("label")
lp = {key(r): bool(r["passed"]) for r in lead["rows"]}
sp = {r["line"]: r["passed"] == "True" for r in csv.DictReader(open(sys.argv[2]), delimiter="\t")}
diff = sorted(k for k in lp.keys() | sp.keys() if lp.get(k) != sp.get(k))
out = dict(lead_seal=lead.get("seal"), lead_rows=len(lp), lead_passed=sum(lp.values()), seat_rows=len(sp),
           seat_passed=sum(sp.values()), lead_failed=sorted(k for k, v in lp.items() if not v), rows_differing_from_seat=diff)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("H2 lead", out["lead_passed"], "of", out["lead_rows"], "| seat", out["seat_passed"], "of", out["seat_rows"],
      "| rows differing", len(diff), diff[:8], "| failed", out["lead_failed"][:8], "| seal", str(out["lead_seal"])[:8])
PY
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal_after.log" 2>&1
echo "check-seal after G1 and H2 exit=$? $(date -Is)"; tail -1 "$O/check_seal_after.log"
mkdir -p "$R/h1-out" || exit 2
env CUDA_VISIBLE_DEVICES= TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1 DS1PORT_ARM=P DS1PORT_OUT=$R/h1-out \
  PYTHONPATH="$X/tensor_cuda/build-ds1port/P/export/tensor_cuda:$X/scripts:$X/scripts/apa_ds1port_harness" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TC_APA_SP=1 \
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
print("H1 compact rows:", len(ct(h)), "equal to the pinned record:", ct(h) == ct(c))
print("H1 receipt byte-equal to r13 lead H1:", open(f"{a}/HARNESS_HOST_CHECK_A5.json","rb").read() == open("/tmp/ds1lead_r13/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json","rb").read())
print("H1 receipt equal to the committed receipt:", h == c)
PY
