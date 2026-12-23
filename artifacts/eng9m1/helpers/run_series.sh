#!/bin/bash
# ENG9-M1 M4: run <arm>'s four CPU series, one part at a time (budget 470 s, as ENG9C-F1's GCF5 series).
cd "$(dirname "$0")/../../.." || exit 1
arm=$1
for lane in cpu99 cpuempty; do
  case $lane in cpu99) v=99;; cpuempty) v=;; esac
  for group in core tcs; do
    s=${lane}_$arm; [ $group = tcs ] && s=${lane}tcs_$arm
    for part in 1 2 3 4 5 6 7 8 9 10; do
      grep -q '"complete": true' artifacts/eng9m1/suite/$s/progress.json 2>/dev/null && break
      echo "$(date -u +%FT%TZ) START $s part $part CUDA_VISIBLE_DEVICES='$v'"
      CUDA_VISIBLE_DEVICES=$v systemd-run --user --scope -q -p MemoryMax=12G -p OOMPolicy=continue nice -n 19 timeout 9000 \
        python3 -B -P scripts/eng9m1_suite.py run $s $arm --lane $lane --group $group --budget 470 >> logs/eng9m1_suite_$s.log 2>&1
      rc=$?; echo "$(date -u +%FT%TZ) END $s rc $rc"; [ $rc = 0 ] || exit $rc
    done
  done
done
echo "$(date -u +%FT%TZ) ALL DONE $arm"
