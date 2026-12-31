#!/usr/bin/env bash
# ENG-GDNC-M0 lead runner for GRM block T52 (01:30-01:50 local, 2026-12-31). Child output to files only.
set -u
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc
OUT=$LEAD_SCRATCH/m0_card
START=1798696724; END=1798697924
LOCK=$TALK_LOCK  # the shared talk-room lock under /run/user/1000
log() { echo "$(date +%T) $*" >> "$OUT/runner.log"; }
finish() { log "FINISH $1"; echo "$1" > "$OUT/DONE"
  m=/mnt/ForgeRealm/SessionMail/.tmp/$(date +%Y%m%d-%H%M%S)_Project-Tensor_m0-card-done.md
  printf 'From: Project-Tensor (lead runner)\nTo: Project-Tensor\nRe: M0 card runner finished: %s\n---\nSee %s/runner.log\n' "$1" "$OUT" > "$m"
  mv "$m" /mnt/ForgeRealm/SessionMail/Project-Tensor/new/; exit 0; }
cd "$W" || finish "no worktree"
log "waiting for block start"
while [ "$(date +%s)" -lt "$START" ]; do sleep 10; done
declare -A NEED=([L1]=180 [L2]=180 [L3]=180 [L4]=180 [L5]=240)
for L in L1 L2 L3 L4 L5; do
  while ! flock -n -x "$LOCK" true; do
    [ $(( $(date +%s) + ${NEED[$L]} )) -gt "$END" ] && finish "STOP before $L: talk lock held and block too short"
    log "$L: talk lock held, waiting"; sleep 15
  done
  [ $(( $(date +%s) + ${NEED[$L]} )) -gt "$END" ] && finish "STOP before $L: block too short"
  lead=$(python3 -c "import json;print(json.load(open('artifacts/gdnc_m0/GPU_LINES.json'))['lines']['$L']['lead'])")
  verdict=$(python3 -c "import json;print(json.load(open('artifacts/gdnc_m0/GPU_LINES.json'))['lines']['$L']['verdict'])")
  log "$L start: $lead"
  systemd-run --user --scope --unit="tensor-gdnc-m0-$L" -q -p MemoryMax=8G -p OOMPolicy=continue bash -c "$lead" > "$OUT/$L.lead.log" 2>&1 < /dev/null
  rc=$?; log "$L lead rc=$rc"
  bash -c "$verdict" > "$OUT/$L.verdict.log" 2>&1 < /dev/null; vrc=$?; log "$L verdict rc=$vrc"
  if [ "$L" = L1 ] && [ "$vrc" -ne 0 ]; then finish "STOP after L1: verdict rc $vrc"; fi
done
after=$(python3 -c "import json;print(json.load(open('artifacts/gdnc_m0/GPU_LINES.json'))['after_all'])")
bash -c "$after" > "$OUT/after_all.log" 2>&1 < /dev/null; log "after_all rc=$?"
finish "all lines run"
