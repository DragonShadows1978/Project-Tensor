#!/usr/bin/env bash
# Lead L160 for APA-DS1PORT-I1 r14 (A14 round 5), attempt 2 (attempt 1 H2 stopped on its /tmp free-space assert during an outside root-disk spike) on git archive of d46d4231c: held receipts and the r14 manifest copied in with
# sha256 checked, build trees and the apa2p worktree bound read-only, private standard /dev (no NVIDIA node).
# Order: check-seal, verify-only, G1 structural diff vs r13 and G2 hashes, H2 (360 r14 rows), check-seal again, H1 last.
set -u
C=d46d4231c
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
S=${LEAD_SCRATCH:?}
R=/tmp/ds1lead_r14b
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
done < "$S/ds1r14_held.tsv"
[ "$(sha256sum < "$X/$A/STAGED_MANIFEST.json" | cut -c1-64)" = abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6 ] || { echo "manifest is not r14"; exit 4; }
cp -a "$S/ds1_pre_r14_backup/$A/STAGED_MANIFEST.json" "$R/r13_manifest.json" || exit 4
[ "$(sha256sum < "$R/r13_manifest.json" | cut -c1-64)" = 6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3 ] || { echo "backup is not r13"; exit 4; }
for f in HARNESS_HOST_CHECK_A5 SLICE_CENSUS_A5 COPY_MEMORY_A5; do
  cp -a "$X/$A/$f.json" "$O/committed_$f.json" || exit 4
done
cp -a "$D/$A/r14_staging/H2_ROWS.tsv" "$O/seat_H2_ROWS.tsv" || exit 4
cp -a "$D/$A/r14_staging/G1.json" "$O/seat_G1.json" || exit 4
cp -a "$D/$A/r14_staging/G2.json" "$O/seat_G2.json" || exit 4

echo "prep done $(date -Is)"
bwrap --die-with-parent --bind / / --dev /dev --proc /proc \
  --ro-bind "$D/tensor_cuda/build-ds1port" "$X/tensor_cuda/build-ds1port" \
  --ro-bind "$(dirname "$D")/tensor_fork_apa_wt_apa2p" "$R/tensor_fork_apa_wt_apa2p" \
  --chdir "$X" -- bash "$S/ds1_l160_r14b_inner.sh"
echo "outer exit=$? $(date -Is)"
