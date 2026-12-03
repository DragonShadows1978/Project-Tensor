#!/usr/bin/env bash
# Apply the staged DS1 r11 (A13 round 4) to the live ds1port worktree, per r11_staging/APPLY_R11.md (lead's fixed script).
# usage: ds1_apply_r11.sh <backup-dir> <expected r11 manifest sha256>
set -u
bk=$1; want=$2
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
cd "$W" || exit 2
st=artifacts/apa_ds1port_impl/r11_staging
art=artifacts/apa_ds1port_impl
builds=tensor_cuda/build-ds1port
[ -e "$bk" ] && { echo "backup dir exists: $bk"; exit 65; }
[ "$(sha256sum < "$art/STAGED_MANIFEST.json" | cut -c1-64)" = d149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550 ] \
  || { echo "live manifest is not r10 d149f2e2"; exit 66; }
[ "$(sha256sum < "$st/STAGED_MANIFEST.json" | cut -c1-64)" = "$want" ] || { echo "staged manifest is not $want"; exit 67; }
[ -e "$builds/round10/MD6" ] && { echo "$builds/round10/MD6 exists"; exit 68; }
[ -d "$builds/r11_staged/MD6" ] || { echo "no staged MD6 tree"; exit 69; }
mkdir -p "$bk"
find "$st/payload" -type f | LC_ALL=C sort | while IFS= read -r file; do
    target=${file#"$st/payload/"}
    mkdir -p "$bk/$(dirname "$target")"; cp -p -- "$target" "$bk/$target" || exit 3
done || exit 3
mkdir -p "$bk/$art"; cp -p -- "$art/STAGED_MANIFEST.json" "$art/STAGED_MANIFEST.sha256" "$bk/$art/" || exit 3
echo "backup done: $(find "$bk" -type f | wc -l) files"
sha256sum --quiet -c "$st/LIVE_BEFORE.sha256" || { echo "live pins differ from LIVE_BEFORE"; exit 4; }
echo "LIVE_BEFORE: all $(wc -l < "$st/LIVE_BEFORE.sha256") pins OK"
mkdir -p "$builds/round10" || exit 5
mv -- "$builds/MD6" "$builds/round10/MD6" || exit 5
mv -- "$builds/r11_staged/MD6" "$builds/MD6" || exit 5
echo "MD6: live r10 tree moved to $builds/round10/MD6; staged r11 tree moved in"
find "$st/payload" -type f | LC_ALL=C sort | while IFS= read -r file; do
    target=${file#"$st/payload/"}
    cp -p -- "$file" "$target" || exit 6
    echo "copied $target"
done || exit 6
cp -p -- "$st/STAGED_MANIFEST.json" "$st/STAGED_MANIFEST.sha256" "$art/" || exit 7
sha256sum --quiet -c "$st/APPLIED.sha256" || exit 9
echo "APPLIED: all $(wc -l < "$st/APPLIED.sha256") pins OK"
CUDA_VISIBLE_DEVICES= timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal
echo "check-seal rc=$?"
CUDA_VISIBLE_DEVICES= timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --verify-only
echo "verify-only rc=$?"
