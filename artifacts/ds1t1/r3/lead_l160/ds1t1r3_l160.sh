#!/usr/bin/env bash
# Lead L160 for DS1PORT-T1 round 3 on git archive of 7b0c33870: replay G2's TV1 comparison from the committed receipts (held
# per-ID receipts copied in, sha256 checked: M1 round 2's CPU_BEFORE.json and round 3's three gz after-arm outcomes) with the
# archive's own compare tool and TV1's intended list; apply T1's pass rule; compare with the seat's verdict.
set -u
C=7b0c33870
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge
R=/tmp/ds1lead_t1r3
X=$R/root
[ -e "$R" ] && { echo "$R exists"; exit 2; }
mkdir -p "$X" "$R/in" || exit 2
git -C "$W" archive "$C" | tar -x -C "$X" || exit 3
check() { [ "$(sha256sum "$1" | cut -c1-64)" = "$2" ] || { echo "sha mismatch: $1"; exit 4; }; echo "sha ok $1"; }
B=artifacts/ds1merge/r2/CPU_BEFORE.json
check "$W/$B" "$(awk -F'\t' -v p="$B" '$1==p{print $2}' "$W/artifacts/ds1merge/r2/HELD_BACK_M1_R2.tsv")"
cp -a "$W/$B" "$X/$B" || exit 4
for n in CPU LAB DEFAULT; do
  g=artifacts/ds1t1/r3/G2_$n.json.gz
  check "$W/$g" "$(awk -F'\t' -v p="$g" '$1==p{print $2}' "$W/artifacts/ds1t1/r3/HELD_BACK_T1R3.tsv")"
  gzip -dc "$W/$g" > "$R/in/G2_$n.json" || exit 4
done
cd "$X" || exit 2
env CUDA_VISIBLE_DEVICES= timeout 900 python3 -B -P scripts/tv1r2_compare.py cpu --before "$B" --after "$R/in/G2_CPU.json" \
  --lab "$R/in/G2_LAB.json" --before-default artifacts/ds1merge/r2/DEFAULT_BEFORE.json --default-collection "$R/in/G2_DEFAULT.json" \
  --intended artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out "$R/G2_COMPARE_LEAD.json"
echo "compare exit=$? (raw; T1's pass rule follows)"
python3 -B -P - artifacts/ds1t1/r3/G2_COMPARE.json "$R/G2_COMPARE_LEAD.json" <<'PY'
import json, sys
seat, lead = (json.load(open(p)) for p in sys.argv[1:3])
new = "tensor_cuda/tests/test_apa_ds1_pitched.py"
lists = {k: v for k, v in lead.items() if isinstance(v, list) and k != "excused_product_skips"}
bad = {k: v for k, v in lists.items() if v and not (
    k == "collection_changes" and all(x == new or x.startswith(new + "::") for x in v) or
    k == "unexpected" and all(e["id"].startswith(new) for e in v))}
print("lead non-empty lists", {k: len(v) for k, v in lists.items() if v}, "| outside the rule", bad)
print("PASS RULE (lead):", not bad, "| counts", lead["counts"])
strip = lambda d: {k: v for k, v in d.items() if k != "inputs"}
print("verdict identical to the seat's (inputs excluded):", strip(seat) == strip(lead))
PY
