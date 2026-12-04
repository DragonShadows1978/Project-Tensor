#!/usr/bin/env bash
# Apply the staged DS1 r13 (A14 round 2-3) to the live ds1port worktree, per r13_staging/APPLY_R13.md (lead's fixed script).
# usage: ds1_apply_r13.sh <backup-dir> <expected r13 manifest sha256>
set -u
bk=$1; want=$2
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
cd "$W" || exit 2
st=artifacts/apa_ds1port_impl/r13_staging
art=artifacts/apa_ds1port_impl
[ -e "$bk" ] && { echo "backup dir exists: $bk"; exit 65; }
[ "$(sha256sum < "$art/STAGED_MANIFEST.json" | cut -c1-64)" = 9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a ] \
  || { echo "live manifest is not r12 9b677c35"; exit 66; }
[ "$(sha256sum < "$st/STAGED_MANIFEST.json" | cut -c1-64)" = "$want" ] || { echo "staged manifest is not $want"; exit 67; }
[ "$(find "$st/payload" -type f | wc -l)" -eq 4 ] || { echo "payload is not four files"; exit 68; }
mkdir -p "$bk"
find "$st/payload" -type f | LC_ALL=C sort | while IFS= read -r file; do
    target=${file#"$st/payload/"}
    mkdir -p "$bk/$(dirname "$target")"; cp -p -- "$target" "$bk/$target" || exit 3
done || exit 3
mkdir -p "$bk/$art"; cp -p -- "$art/STAGED_MANIFEST.json" "$art/STAGED_MANIFEST.sha256" "$bk/$art/" || exit 3
echo "backup done: $(find "$bk" -type f | wc -l) files"
sha256sum --quiet -c "$st/LIVE_BEFORE.sha256" || { echo "live pins differ from LIVE_BEFORE"; exit 4; }
echo "LIVE_BEFORE: all $(wc -l < "$st/LIVE_BEFORE.sha256") pins OK"
find "$st/payload" -type f | LC_ALL=C sort | while IFS= read -r file; do
    target=${file#"$st/payload/"}
    cp -p -- "$file" "$target" || exit 6
    echo "copied $target"
done || exit 6
cp -p -- "$st/STAGED_MANIFEST.json" "$st/STAGED_MANIFEST.sha256" "$art/" || exit 7
sha256sum --quiet -c "$st/APPLIED.sha256" || exit 9
echo "APPLIED: all $(wc -l < "$st/APPLIED.sha256") pins OK"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --check-seal
echo "check-seal rc=$?"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 timeout 1200 python3 -B -P scripts/apa_ds1port_seal.py --verify-only
echo "verify-only rc=$?"
