#!/usr/bin/env bash
# Inside the r13 L160 bwrap: device-node count, check-seal, verify-only, G1 scorer rows, H2 (360 r13 rows, compared
# per row with the seat's H2_ROWS.tsv), check-seal again, then H1 last (compact rows vs the pinned record).
set -u
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
R=/tmp/ds1lead_r13
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
H=$A/r13_staging/host
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal.log" 2>&1
rc=$?; echo "check-seal exit=$rc $(date -Is)"; tail -1 "$O/check_seal.log"
[ "$rc" = 0 ] || exit 3
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 GIT_DIR="$D/.git" timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --verify-only > "$O/verify_only.log" 2>&1
echo "verify-only exit=$? $(date -Is)"; tail -1 "$O/verify_only.log"
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 600 python3 -B -P "$H/g1.py" "$R/r12_score.py" "$R/g1" --scorer-only > "$O/G1_SCORER.json" 2> "$O/g1.err"
echo "G1 scorer exit=$? $(date -Is)"; tail -2 "$O/g1.err"
echo "H2 start $(date -Is)"
env CUDA_VISIBLE_DEVICES= timeout 7200 nice -n 19 python3 -B -P "$H/h2.py" "$D" "$R/h2" --jobs 8 > "$O/h2.log" 2>&1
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
print("H1 receipt byte-equal to r12 lead H1:", open(f"{a}/HARNESS_HOST_CHECK_A5.json","rb").read() == open("/tmp/ds1lead_r12/root/artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json","rb").read())
print("H1 receipt equal to the committed receipt:", h == c)
PY
