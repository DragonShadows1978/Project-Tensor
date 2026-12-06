#!/usr/bin/env bash
# Lead L160 for APA-DS1PORT-I1 r15 (A15, rounds 2 to 4) on git archive of 9cec29289, in r14 L160's exact host form: held
# receipts and the r15 manifest copied in with sha256 checked, build trees and the apa2p worktree bound read-only, private
# standard /dev (no NVIDIA node) and its own /proc. Order: check-seal, verify-only, G1/G2 replay vs r14 (vs the seat's),
# H2 (462 r15 rows: 102 with the checker's own plan, 360 tri with r13's plan), check-seal again, H1 last (lead gates, R4.2).
set -u
C=9cec29289
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
S=<lead-scratch>
R=/tmp/ds1lead_r15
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
done < "$S/ds1r15_held.tsv"
[ "$(sha256sum < "$X/$A/STAGED_MANIFEST.json" | cut -c1-64)" = 94f51906cefa5a47124a1f8c587b358a3c50fb6ff8e3ed9ce2a20967ee5f4dcc ] || { echo "manifest is not r15"; exit 4; }
cp -a "$S/ds1_pre_r15_backup/$A/STAGED_MANIFEST.json" "$R/r14_manifest.json" || exit 4
[ "$(sha256sum < "$R/r14_manifest.json" | cut -c1-64)" = abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6 ] || { echo "backup is not r14"; exit 4; }
cp -a "$X/$A/HARNESS_HOST_CHECK_A5.json" "$O/committed_HARNESS_HOST_CHECK_A5.json" || exit 4
cp -a "$D/$A/r15b_staging/G1.json" "$O/seat_G1.json" || exit 4
cp -a "$D/$A/r15b_staging/G2.json" "$O/seat_G2.json" || exit 4
echo "prep done $(date -Is)"
bwrap --die-with-parent --bind / / --dev /dev --proc /proc \
  --ro-bind "$D/tensor_cuda/build-ds1port" "$X/tensor_cuda/build-ds1port" \
  --ro-bind "$(dirname "$D")/tensor_fork_apa_wt_apa2p" "$R/tensor_fork_apa_wt_apa2p" \
  --chdir "$X" -- bash "$S/ds1_l160_r15_inner.sh"
echo "outer exit=$? $(date -Is)"
