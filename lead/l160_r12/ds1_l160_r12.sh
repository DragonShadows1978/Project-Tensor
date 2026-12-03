#!/usr/bin/env bash
# Lead L160 for APA-DS1PORT-I1 r12 (A14) on git archive of 040a15b0d: held receipts and the r12 manifest copied in with
# sha256 checked, build trees and the apa2p worktree bound read-only, private standard /dev (no NVIDIA node).
# Order: check-seal, verify-only, G1 scorer rows (vs r11 scorer), H2 (240 rows), check-seal again, H1 last.
set -u
C=040a15b0d
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
S=${LEAD_SCRATCH:?}
R=/tmp/ds1lead_r12
X=$R/root
O=$R/out
A=artifacts/apa_ds1port_impl
[ -e "$R" ] && { echo "$R exists (write-once)"; exit 2; }
mkdir -p "$X" "$O" "$R/tmp" "$R/tensor_fork_apa_wt_apa2p" || exit 2
echo "start $(date -Is) MemAvailable $(grep MemAvailable /proc/meminfo) /tmp free $(df -BG --output=avail /tmp | tail -1)"
git -C "$D" archive "$C" | tar -x -C "$X" || exit 3
[ -e "$X/tensor_cuda/build-ds1port" ] && { echo "archive already has a build tree"; exit 3; }
mkdir -p "$X/tensor_cuda/build-ds1port" || exit 2
while IFS=$'\t' read -r sha why f; do
  [ "$(sha256sum "$D/$f" | cut -c1-64)" = "$sha" ] || { echo "held file changed: $f"; exit 4; }
  mkdir -p "$(dirname "$X/$f")"; cp -a "$D/$f" "$X/$f" || exit 4
  echo "held copy ok ($why) $f"
done < "$S/ds1r12_held.tsv"
[ "$(sha256sum < "$X/$A/STAGED_MANIFEST.json" | cut -c1-64)" = 9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a ] || { echo "manifest is not r12"; exit 4; }
git -C "$D" --no-optional-locks show 84775e5a4:scripts/apa_ds1port_score.py > "$R/r11_score.py" || exit 4
for f in HARNESS_HOST_CHECK_A5 SLICE_CENSUS_A5 COPY_MEMORY_A5; do
  cp -a "$X/$A/$f.json" "$O/committed_$f.json" || exit 4
done
cp -a "$D/$A/r12_staging/H2_ROWS.tsv" "$O/seat_H2_ROWS.tsv" || exit 4
cp -a "$D/$A/r12_staging/H1.json" "$O/seat_H1_r12.json" || exit 4
echo "prep done $(date -Is)"
bwrap --die-with-parent --bind / / --dev /dev --proc /proc \
  --ro-bind "$D/tensor_cuda/build-ds1port" "$X/tensor_cuda/build-ds1port" \
  --ro-bind "$(dirname "$D")/tensor_fork_apa_wt_apa2p" "$R/tensor_fork_apa_wt_apa2p" \
  --chdir "$X" -- bash "$S/ds1_l160_r12_inner.sh"
echo "outer exit=$? $(date -Is)"
