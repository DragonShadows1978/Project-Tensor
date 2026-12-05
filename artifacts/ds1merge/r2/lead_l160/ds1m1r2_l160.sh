#!/usr/bin/env bash
# Lead L160 for DS1PORT-M1 round 2 on git archive of 3676dba58: replay M2's CPU comparison from the committed receipts
# (the two per-ID receipts, held back for size, copied in with sha256 checked against
# artifacts/ds1merge/r2/HELD_BACK_M1_R2.tsv) with the archive's own compare tool and TV1's registered intended list;
# apply M2's pass rule (every error list empty); compare with the seat's verdict.
set -u
C=3676dba58
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
R=/tmp/ds1lead_m1r2
X=$R/root
A=artifacts/ds1merge/r2
[ -e "$R" ] && { echo "$R exists"; exit 2; }
mkdir -p "$X" || exit 2
git -C "$W" archive "$C" | tar -x -C "$X" || exit 3
while IFS=$'\t' read -r f sha bytes why; do
  case "$f" in "$A"/CPU_BEFORE.json|"$A"/CPU_AFTER.json) ;; *) continue;; esac
  [ "$(sha256sum "$W/$f" | cut -c1-64)" = "$sha" ] || { echo "held file changed: $f"; exit 4; }
  cp -a "$W/$f" "$X/$f" || exit 4
  echo "held copy ok ($why, $bytes bytes) $f"
done < "$W/$A/HELD_BACK_M1_R2.tsv"
for f in CPU_BEFORE.json CPU_AFTER.json LAB_COLLECT.json DEFAULT_BEFORE.json DEFAULT_AFTER.json CPU_COMPARE.json CPU_BAR.json; do
  [ -f "$X/$A/$f" ] || { echo "missing in archive: $f"; exit 5; }
done
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= timeout 900 python3 -B -P scripts/tv1r2_compare.py cpu --before "$A/CPU_BEFORE.json" --after "$A/CPU_AFTER.json" \
  --lab "$A/LAB_COLLECT.json" --before-default "$A/DEFAULT_BEFORE.json" --default-collection "$A/DEFAULT_AFTER.json" \
  --intended artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out "$R/CPU_COMPARE_LEAD.json"
echo "compare exit=$? (raw verdict; M2's pass rule follows)"
python3 -B -P - "$X/$A/CPU_COMPARE.json" "$R/CPU_COMPARE_LEAD.json" "$X/$A/CPU_BAR.json" <<'PY'
import json, sys
seat, lead, bar = (json.load(open(p)) for p in sys.argv[1:4])
lists = {k: len(v) for k, v in lead.items() if isinstance(v, list) and k != "excused_product_skips"}
nonempty = {k: n for k, n in lists.items() if n}
print("lead raw passed", lead["passed"], "| error lists", len(lists), "| non-empty", nonempty,
      "| excused_product_skips", len(lead.get("excused_product_skips", [])))
print("PASS RULE (lead):", lead["passed"] is True and not nonempty, "| seat CPU_BAR passed:", bar.get("passed"))
print("counts equal", seat.get("counts") == lead.get("counts"), lead.get("counts"))
strip = lambda d: {k: v for k, v in d.items() if k != "inputs"}
print("verdict identical to the seat's (inputs excluded):", strip(seat) == strip(lead))
PY
