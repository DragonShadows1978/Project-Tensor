#!/usr/bin/env bash
set -euo pipefail
live=$1
seat=$2
stage="$live/artifacts/apa_ds1port_impl/r15b_staging"
root="$seat/h1_retry_root"

# Project-Tensor DS1PORT r14 H1 and the A15 round 2 overlay (2026) supply the host invocation.
# Round 3 inherits the managed sandbox's /dev and empties CUDA_VISIBLE_DEVICES.
(cd "$root" && sha256sum -c "$stage/APPLIED.sha256")
module="$root/tensor_cuda/build-ds1port/P_M/export/tensor_cuda"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TC_APA_SP=1 DS1PORT_ARM=P DS1PORT_OUT="$seat/h1-retry-out" TMPDIR="$seat/retry-tmp"
export PYTHONPATH="$module:$root/tensor_cuda/build-ds1port/P:$root/scripts:$root/scripts/apa_ds1port_harness"
exec bwrap --die-with-parent --ro-bind / / --dev-bind /dev /dev --bind "$seat" "$seat" \
  --ro-bind "$live/tensor_cuda/build-ds1port" "$root/tensor_cuda/build-ds1port" \
  --chdir "$root" -- bash -c '
    set -eu
    shopt -s nullglob
    paths=(/dev/nvidia* /dev/dri/* /dev/char/195:*)
    printf "GPU node count=%s\n" "${#paths[@]}"
    for path in "${paths[@]}"; do printf "GPU node path=%s\n" "$path"; done
    printf "CUDA_VISIBLE_DEVICES=%q\n" "$CUDA_VISIBLE_DEVICES"
    head -c 1 /dev/urandom >/dev/null
    exec python3 -B -P scripts/apa_ds1port_h1.py
  '
