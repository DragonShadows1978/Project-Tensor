#!/usr/bin/env bash
# Lead strace pass of ENG7-M1's M3 (as TV1-M1's): ENG7's test file on the after export, CUDA hidden, own memory scope.
set -u
S=${LEAD_SCRATCH:?}
[ -e /tmp/eng7merge_lead_m3 ] && { echo "STOP: scratch exists"; exit 2; }
cd /tmp/eng7merge_after || exit 2
env -u OLDPWD CUDA_VISIBLE_DEVICES= timeout 1800 systemd-run --user --scope --quiet -p MemoryMax=8G -p OOMPolicy=continue -p CPUWeight=50 \
  nice -n 19 python3 -B -P /tmp/eng7merge_after/scripts/tv1r2_f1_audit.py --plan $S/eng7m1_m3_plan.json \
  /tmp/eng7merge_after /tmp/eng7merge_lead_m3 $S/ENG7M1_M3_STRACE_LEAD.json > $S/eng7m1_m3.log 2>&1
echo "audit exit=$? $(date -Iseconds)"
