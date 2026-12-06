#!/usr/bin/env bash
# Inside the L160 bwrap: record device nodes, then check-seal, H1 (seat's recorded env) and H2 (committed host_a7 tool).
set -u
R=/tmp/ds1lead_r7
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 900 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal.log" 2>&1
echo "check-seal exit=$? $(date -Is)"; tail -2 "$O/check_seal.log"
mkdir -p "$R/h1-out" || exit 2
env CUDA_VISIBLE_DEVICES= TMPDIR=$R/tmp PYTHONDONTWRITEBYTECODE=1 DS1PORT_ARM=P DS1PORT_OUT=$R/h1-out \
  PYTHONPATH="$X/tensor_cuda/build-ds1port/P/export/tensor_cuda:$X/scripts:$X/scripts/apa_ds1port_harness" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TC_APA_SP=1 \
  timeout 1800 nice -n 19 python3 -B -P scripts/apa_ds1port_h1.py > "$O/h1.log" 2>&1
echo "H1 exit=$? $(date -Is)"; tail -3 "$O/h1.log"
python3 -B -P - "$A" "$O" <<'PY'
import json, sys
a, o = sys.argv[1], sys.argv[2]
L = lambda p: json.load(open(p))
h = L(f"{a}/HARNESS_HOST_CHECK_A5.json")
print("H1 lead: steps", len(h["steps"]), "passed", sum(s["passed"] for s in h["steps"]),
      "slices", len(h["slices"]), "passed", sum(s["passed"] for s in h["slices"]))
print("H1 receipt equal to the seat's r7 H1 receipt:", h == L(f"{o}/committed_HARNESS_HOST_CHECK_H1_A7.json"))
print("H1 receipt equal to the committed r6 receipt:", h == L(f"{o}/committed_HARNESS_HOST_CHECK_A5.json"))
for f in ("SLICE_CENSUS_A5", "COPY_MEMORY_A5"):
    print(f, "equal to committed:", L(f"{a}/{f}.json") == L(f"{o}/committed_{f}.json"))
PY
echo "H2 start $(date -Is)"
env CUDA_VISIBLE_DEVICES= PATH="$A/host_a7/nested-bin:$PATH" timeout 9000 nice -n 19 \
  python3 -B -P artifacts/apa_ds1port_impl/host_a7/check.py "$R/h2" > "$O/h2.log" 2>&1
echo "H2 exit=$? $(date -Is)"; tail -20 "$O/h2.log"
python3 -B -P - "$R/h2/HARNESS_HOST_CHECK_A7.json" "$O/seat_HARNESS_HOST_CHECK_A7.json" "$O/H2_LEAD_VS_SEAT.json" <<'PY'
import json, sys
lead, seat = (json.load(open(p)) for p in sys.argv[1:3])
lp = {r["line"]: r["passed"] for r in lead["rows"]}
sp = {r["line"]: r["passed"] for r in seat["rows"]}
diff = sorted(k for k in lp.keys() | sp.keys() if lp.get(k) != sp.get(k))
out = dict(lead_rows=len(lp), lead_passed=sum(lp.values()), seat_rows=len(sp), seat_passed=sum(sp.values()),
           lead_failed=sorted(k for k, v in lp.items() if not v), rows_differing_from_seat=diff)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("H2 lead", out["lead_passed"], "of", out["lead_rows"], "| seat", out["seat_passed"], "of", out["seat_rows"],
      "| rows differing", len(diff), diff[:10])
PY
