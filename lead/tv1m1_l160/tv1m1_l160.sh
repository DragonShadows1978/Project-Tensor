#!/usr/bin/env bash
# Lead L160 for TV1-M1 on git archive of dd6922529: replay M2's CPU comparison from the committed receipts (the two
# per-ID receipts, held back for size, copied in with sha256 checked against artifacts/tv1merge/HELD.sha256) with the
# archive's own compare tool and TV1's registered intended list; compare the verdict with the seat's CPU_COMPARE.json.
set -u
C=dd6922529
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1merge
R=/tmp/tv1lead_m1
X=$R/root
A=artifacts/tv1merge
[ -e "$R" ] && { echo "$R exists"; exit 2; }
mkdir -p "$X" || exit 2
git -C "$W" archive "$C" | tar -x -C "$X" || exit 3
while read -r sha f why; do
  case "$f" in "$A"/CPU_BEFORE.json|"$A"/CPU_AFTER.json) ;; *) continue;; esac
  [ "$(sha256sum "$W/$f" | cut -c1-64)" = "$sha" ] || { echo "held file changed: $f"; exit 4; }
  cp -a "$W/$f" "$X/$f" || exit 4
  echo "held copy ok $f"
done < "$W/$A/HELD.sha256"
for f in LAB_COLLECT.json DEFAULT_BEFORE.json DEFAULT_AFTER.json CPU_COMPARE.json; do [ -f "$X/$A/$f" ] || { echo "missing in archive: $f"; exit 5; }; done
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= timeout 900 python3 -B -P scripts/tv1r2_compare.py cpu --before "$A/CPU_BEFORE.json" --after "$A/CPU_AFTER.json" \
  --lab "$A/LAB_COLLECT.json" --before-default "$A/DEFAULT_BEFORE.json" --default-collection "$A/DEFAULT_AFTER.json" \
  --intended artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out "$R/CPU_COMPARE_LEAD.json"
echo "compare exit=$?"
python3 -B -P - "$X/$A/CPU_COMPARE.json" "$R/CPU_COMPARE_LEAD.json" <<'PY'
import json, sys
seat, lead = (json.load(open(p)) for p in sys.argv[1:3])
print("seat passed", seat.get("passed"), "unexpected", seat.get("unexpected"), "| lead passed", lead.get("passed"),
      "unexpected", lead.get("unexpected"), "| counts equal", seat.get("counts") == lead.get("counts"), lead.get("counts"))
print("identical receipts:", seat == lead)
PY
