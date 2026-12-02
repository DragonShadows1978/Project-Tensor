#!/usr/bin/env bash
# Lead L160 for ENG7-M1 on git archive of 1c74b4443: replay M2's CPU comparison from the committed receipts (the two
# per-ID receipts, held back for size, copied in with sha256 checked against artifacts/eng7merge/HELD_BACK_M1.tsv) with
# the archive's own compare tool and TV1's registered intended list; apply the order's pass rule; compare with the seat.
set -u
C=1c74b4443
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7merge
R=/tmp/eng7lead_m1
X=$R/root
A=artifacts/eng7merge
[ -e "$R" ] && { echo "$R exists"; exit 2; }
mkdir -p "$X" || exit 2
git -C "$W" archive "$C" | tar -x -C "$X" || exit 3
while IFS=$'\t' read -r sha why f; do
  case "$f" in "$A"/CPU_BEFORE.json|"$A"/CPU_AFTER.json) ;; *) continue;; esac
  [ "$(sha256sum "$W/$f" | cut -c1-64)" = "$sha" ] || { echo "held file changed: $f"; exit 4; }
  cp -a "$W/$f" "$X/$f" || exit 4
  echo "held copy ok ($why) $f"
done < "$W/$A/HELD_BACK_M1.tsv"
for f in CPU_BEFORE.json CPU_AFTER.json LAB_COLLECT.json DEFAULT_BEFORE.json DEFAULT_AFTER.json CPU_COMPARE.json CPU_BAR.json; do
  [ -f "$X/$A/$f" ] || { echo "missing in archive: $f"; exit 5; }
done
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= timeout 900 python3 -B -P scripts/tv1r2_compare.py cpu --before "$A/CPU_BEFORE.json" --after "$A/CPU_AFTER.json" \
  --lab "$A/LAB_COLLECT.json" --before-default "$A/DEFAULT_BEFORE.json" --default-collection "$A/DEFAULT_AFTER.json" \
  --intended artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out "$R/CPU_COMPARE_LEAD.json"
echo "compare exit=$? (raw verdict; the order's pass rule follows)"
python3 -B -P - "$X/$A/CPU_COMPARE.json" "$R/CPU_COMPARE_LEAD.json" "$X/$A/CPU_BAR.json" <<'PY'
import json, sys
seat, lead, bar = (json.load(open(p)) for p in sys.argv[1:4])
new = "tensor_cuda/tests/test_eng7_px_visibility.py::"
lists = [k for k, v in lead.items() if isinstance(v, list) and k != "excused_product_skips"]
others = {k: len(lead[k]) for k in lists if k not in ("unexpected", "collection_changes") and lead[k]}
u = lead["unexpected"]
ok_u = all(r["id"].startswith(new) and r["before"] is None for r in u)
ids = {r["id"] for r in u}
passed_ids = {r["id"] for r in u if r["phase"] == "call" and tuple(r["after"]) == ("passed", "")}
cc = [c for c in lead.get("collection_changes", []) if not c.startswith(new.rstrip(":"))]
rule = ok_u and not others and not cc and ids == passed_ids
print("lead raw passed", lead["passed"], "| unexpected", len(u), "ENG7-only/before-absent", ok_u, "| ENG7 IDs", len(ids),
      "passing", len(passed_ids), "| other non-empty lists", others, "| other collection changes", cc)
print("PASS RULE (lead):", rule, "| seat CPU_BAR passed:", bar.get("passed"))
print("counts equal", seat.get("counts") == lead.get("counts"), lead.get("counts"))
strip = lambda d: {k: v for k, v in d.items() if k != "inputs"}
print("verdict identical to the seat's (inputs excluded):", strip(seat) == strip(lead))
PY
