#!/usr/bin/env bash
# Lead L160 for APA-DS1PORT-I1 r10 (A12) on git archive of c43409f2c: held receipts and the r10 manifest copied in with
# sha256 checked, build trees bound read-only, private standard /dev (no NVIDIA node). Order per L160: check-seal,
# H2 (r10_staging/host/check.py, no wrapper of the sealed tools), G2, check-seal again, then H1 last.
set -u
C=c43409f2c
D=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
S=${LEAD_SCRATCH:?}
R=/tmp/ds1lead_r10
X=$R/root
O=$R/out
A=artifacts/apa_ds1port_impl
[ -e "$R" ] && { echo "$R exists (write-once)"; exit 2; }
mkdir -p "$X" "$O" "$R/tmp" || exit 2
echo "start $(date -Is) MemAvailable $(grep MemAvailable /proc/meminfo) /tmp free $(df -BG --output=avail /tmp | tail -1)"
git -C "$D" archive "$C" | tar -x -C "$X" || exit 3
[ -e "$X/tensor_cuda/build-ds1port" ] && { echo "archive already has a build tree"; exit 3; }
mkdir -p "$X/tensor_cuda/build-ds1port" || exit 2
ln -s "$(dirname "$D")/tensor_fork_apa_wt_apa2p" "$R/tensor_fork_apa_wt_apa2p" || exit 2
while IFS=$'\t' read -r sha why f; do
  [ "$(sha256sum "$D/$f" | cut -c1-64)" = "$sha" ] || { echo "held file changed: $f"; exit 4; }
  mkdir -p "$(dirname "$X/$f")"; cp -a "$D/$f" "$X/$f" || exit 4
  echo "held copy ok ($why) $f"
done < "$S/ds1r10_held.tsv"
cp -a "$D/$A/r10_staging/H2.json" "$O/seat_H2_r10.json" || exit 4
cp -a "$D/$A/r10_staging/H1.json" "$O/seat_H1_r10.json" || exit 4
for f in HARNESS_HOST_CHECK_A5 SLICE_CENSUS_A5 COPY_MEMORY_A5; do
  cp -a "$X/$A/$f.json" "$O/committed_$f.json" || exit 4
done
echo "prep done $(date -Is)"
bwrap --die-with-parent --bind / / --dev /dev --proc /proc \
  --ro-bind "$D/tensor_cuda/build-ds1port" "$X/tensor_cuda/build-ds1port" \
  --chdir "$X" -- bash "$S/ds1_l160_r10_inner.sh"
echo "outer exit=$? $(date -Is)"
