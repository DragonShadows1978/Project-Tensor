#!/usr/bin/env bash
# Inside the r10 L160 bwrap: device-node count and PATH, check-seal, H2 (no wrapper of the sealed tools; stand-in:
# forge-gpu-lease-check only, from r10_staging/host), per-row comparison with the seat's r9 receipt, check-seal again,
# G2 (A12.3 host proof, as APPLY_R10.md), then H1 last.
set -u
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
R=/tmp/ds1lead_r10
X=$R/root
O=$R/out
A=$X/artifacts/apa_ds1port_impl
echo "nvidia device nodes: $(ls -d /dev/nvidia* /dev/dri 2>/dev/null | wc -l)"
echo "PATH=$PATH"
echo "bwrap=$(command -v bwrap) python3=$(command -v python3) stand-ins: $(ls "$A/r10_staging/host" | tr '\n' ' ')"
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal.log" 2>&1
rc=$?; echo "check-seal exit=$rc $(date -Is)"; tail -1 "$O/check_seal.log"
[ "$rc" = 0 ] || exit 3
echo "H2 start $(date -Is)"
env CUDA_VISIBLE_DEVICES= timeout 10800 nice -n 19 \
  python3 -B -P artifacts/apa_ds1port_impl/r10_staging/host/check.py r10 "$D" "$R/h2" > "$O/h2.log" 2>&1
echo "H2 exit=$? $(date -Is)"; tail -3 "$O/h2.log"
python3 -B -P - "$R/h2/H2.json" "$O/seat_H2_r10.json" "$O/H2_LEAD_VS_SEAT.json" <<'PY'
import json, sys
lead, seat = (json.load(open(p)) for p in sys.argv[1:3])
key = lambda r: r.get("line") or r.get("label")
lp = {key(r): r["passed"] for r in lead["rows"]}
sp = {key(r): r["passed"] for r in seat["rows"]}
diff = sorted(k for k in lp.keys() | sp.keys() if lp.get(k) != sp.get(k))
out = dict(lead_seal=lead["seal"], seat_seal=seat["seal"], lead_rows=len(lp), lead_passed=sum(lp.values()),
           seat_rows=len(sp), seat_passed=sum(sp.values()), lead_failed=sorted(k for k, v in lp.items() if not v),
           rows_differing_from_seat=diff, lead_summary=lead["summary"])
json.dump(out, open(sys.argv[3], "w"), indent=1)
print("H2 lead", out["lead_passed"], "of", out["lead_rows"], "| seat", out["seat_passed"], "of", out["seat_rows"],
      "| rows differing", len(diff), diff[:12], "| failed", out["lead_failed"][:12])
PY
mkdir -p "$R/g2-out" || exit 2
git --no-optional-locks -C "$D" show 1387e3cf94ed4414b023627a5772c8d22e727ad7:scripts/apa_ds1port_harness/append_rows.py > "$R/r9_append_rows.py" || exit 2
env CUDA_VISIBLE_DEVICES= DS1PORT_ARM=P DS1PORT_OUT="$R/g2-out" APA_AB1_OUT="$R/g2-out" PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$X/tensor_cuda/build-ds1port/P/export/tensor_cuda:$X/tensor_cuda/build-ds1port/P:$X/scripts/apa_ds1port_harness" \
  timeout 600 python3 -B -P artifacts/apa_ds1port_impl/r10_staging/host/check_h.py "$D/artifacts/apa_ds1port_impl/gpu" "$R/r9_append_rows.py" > "$O/G2.json" 2> "$O/g2.err"
echo "G2 exit=$? $(date -Is)"; tail -2 "$O/g2.err"
python3 -B -P - "$O/G2.json" "$A/r10_staging/G2.json" <<'PY'
import json, sys
lead, seat = (json.load(open(p)) for p in sys.argv[1:3])
print("G2 lead equal to the seat's G2:", lead == seat, "| top keys", sorted(lead)[:8])
PY
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal > "$O/check_seal_after_h2.log" 2>&1
echo "check-seal after H2 exit=$? $(date -Is)"; tail -1 "$O/check_seal_after_h2.log"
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
print("H1 receipt equal to the seat's r10 H1:", h == L(f"{o}/seat_H1_r10.json"))
print("H1 receipt equal to the committed receipt:", h == L(f"{o}/committed_HARNESS_HOST_CHECK_A5.json"))
for f in ("SLICE_CENSUS_A5", "COPY_MEMORY_A5"):
    print(f, "equal to committed:", L(f"{a}/{f}.json") == L(f"{o}/committed_{f}.json"))
PY
