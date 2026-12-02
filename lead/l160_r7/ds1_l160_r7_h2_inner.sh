#!/usr/bin/env bash
# Inside the L160 bwrap: device-node count, check-seal, H2 into h2b, then the per-row comparison with the seat.
set -u
R=/tmp/ds1lead_r7
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 900 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal_h2b.log" 2>&1
rc=$?; echo "check-seal exit=$rc $(date -Is)"; tail -1 "$O/check_seal_h2b.log"
[ "$rc" = 0 ] || exit 3
echo "H2 start $(date -Is)"
env CUDA_VISIBLE_DEVICES= PATH="$A/host_a7/nested-bin:$PATH" timeout 9000 nice -n 19 \
  python3 -B -P artifacts/apa_ds1port_impl/host_a7/check.py "$R/h2b" > "$O/h2b.log" 2>&1
echo "H2 exit=$? $(date -Is)"; tail -17 "$O/h2b.log"
python3 -B -P - "$R/h2b/HARNESS_HOST_CHECK_A7.json" "$O/seat_HARNESS_HOST_CHECK_A7.json" "$O/H2_LEAD_VS_SEAT.json" <<'PY'
import json, sys
lead, seat = (json.load(open(p)) for p in sys.argv[1:3])
lp = {r["line"]: r["passed"] for r in lead["rows"]}
sp = {r["line"]: r["passed"] for r in seat["rows"]}
diff = sorted(k for k in lp.keys() | sp.keys() if lp.get(k) != sp.get(k))
out = dict(lead_rows=len(lp), lead_passed=sum(lp.values()), seat_rows=len(sp), seat_passed=sum(sp.values()),
           lead_failed=sorted(k for k, v in lp.items() if not v), rows_differing_from_seat=diff)
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("H2 lead", out["lead_passed"], "of", out["lead_rows"], "| seat", out["seat_passed"], "of", out["seat_rows"],
      "| rows differing", len(diff), diff[:12])
PY
