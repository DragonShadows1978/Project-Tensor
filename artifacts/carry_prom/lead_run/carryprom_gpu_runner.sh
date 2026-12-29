#!/usr/bin/env bash
# Lead runner for CARRY-PROM's staged GPU lines (plan c7b9acfd): each line's "lead" command in plan order, with the
# launcher's environment. Retry only exit 75 with no RESULT.json (60 s wait); any other non-zero stops. Child output to
# files. Usage: carryprom_gpu_runner.sh <deadline epoch: no line starts after it>
set -u
DEADLINE=$1
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom
RES=/mnt/ForgeRealm/tmp/carryprom/results
OUT=/mnt/ForgeRealm/tmp/carryprom/lead_run
mkdir -p "$RES" "$OUT" /mnt/ForgeRealm/tmp/carryprom/runtmp
cd "$W" || exit 2
unset TC_APA_SP_CARRY TC_APA_SP_STORAGE APA_P1D_SRC APA_P1_GPU CARRYI1_MUTANT TC_APA_SPQ1_REFERENCE ENG1_CENSUS_DIR FORGE_GPU_DRY_RUN CUDA_VISIBLE_DEVICES
export CARRYPROM_GPU_ROOT=/mnt/ForgeRealm/tmp/carryprom/gpuroot
export CARRYPROM_ENGINE_SHA256=4a839892c005b31b291ae69de5a030d1422e31a358baaf2a9159d1e50aea8809
export CARRYPROM_SEALED_SHA256=c7b9acfddf6b85a517aa301db4e48e3556642e86922e3b9bf608ed405c8dd8eb
export CARRYPROM_RESULTS=$RES
export TMPDIR=/mnt/ForgeRealm/tmp/carryprom/runtmp
log() { echo "$* $(date '+%F %T')" >> "$OUT/RUNNER.txt"; }
log "runner armed, deadline $(date -d @"$DEADLINE" '+%F %T')"
for name in K45_2047 K45_2048 K45_2049 K45_2050 K45_4096 K45_4097 K45_8192 K45_witness APA_DS1 APA_P1_PF2 terrain_parent signal2 signal3 dlpack; do
  n=0
  while :; do
    if [ "$(date +%s)" -ge "$DEADLINE" ]; then log "deadline: $name not started"; log "DONE stopped"; touch "$OUT/RUNNER_DONE"; exit 3; fi
    n=$((n+1))
    log "start $name attempt $n"
    timeout 680s nice -n 19 python3 -B -P artifacts/carry_prom/gpu_line.py "$name" > "$OUT/${name}_${n}.txt" 2>&1 < /dev/null
    rc=$?
    log "end $name attempt $n rc $rc"
    if [ "$rc" = 0 ]; then break; fi
    if [ "$rc" = 75 ] && [ ! -e "$RES/$name/RESULT.json" ]; then sleep 60; continue; fi
    log "STOP on $name rc $rc"; log "DONE stopped"; touch "$OUT/RUNNER_DONE"; exit 1
  done
done
log "DONE all 14"
touch "$OUT/RUNNER_DONE"
