#!/usr/bin/env bash
set -u
set -C
ds1def_repo=$(cd "$(dirname "$0")/../../../.." && pwd)
ds1def_receipts="$ds1def_repo/artifacts/apa_ds1def_impl/f1/r2"
export CUDA_VISIBLE_DEVICES=''
export TMPDIR=/tmp/ds1def_f1_r2_scratch
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$ds1def_repo/scripts:$ds1def_repo/scripts/apa_ds1def_harness"
label=$1
limit=$2
log=$3
shift 3
cd "$ds1def_repo" || exit
printf -v command '%q ' timeout "$limit" "$@"
if timeout "$limit" "$@" > "$ds1def_receipts/$log" 2>&1; then
    verdict=0
else
    verdict=$?
fi
printf '%s\t%s\t%s\t%s\n' "$label" "${command% }" "$verdict" "$log" >> "$ds1def_receipts/GATE_COMMANDS.tsv"
printf '%s exit=%s\n' "$label" "$verdict"
tail -n 18 "$ds1def_receipts/$log"
exit "$verdict"
