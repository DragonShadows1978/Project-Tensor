#!/usr/bin/env bash
# Lead run of A15's H1 on round 2's candidate in r14 L160's exact H1 environment (bwrap --bind / / --dev /dev --proc /proc, as ds1_l160_r14.sh),
# CUDA_VISIBLE_DEVICES emptied. Otherwise the same invocation as the seat's round-3 H1_RETRY_COMMAND.sh, with round 2's overlay
# (sha256-checked against r15b_staging/APPLIED.sha256) as the root and the lead's scratch for outputs.
set -euo pipefail
live=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port
seat=/tmp/ds1lead_h1_r15b
stage="$live/artifacts/apa_ds1port_impl/r15b_staging"
root=/tmp/ds1port_r15b_scratch/h1_root
(cd "$root" && sha256sum -c "$stage/APPLIED.sha256")
module="$root/tensor_cuda/build-ds1port/P_M/export/tensor_cuda"
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TC_APA_SP=1 DS1PORT_ARM=P DS1PORT_OUT="$seat/h1-out" TMPDIR="$seat/tmp"
export PYTHONPATH="$module:$root/tensor_cuda/build-ds1port/P:$root/scripts:$root/scripts/apa_ds1port_harness"
exec bwrap --die-with-parent --bind / / --dev /dev --proc /proc \
  --ro-bind "$live/tensor_cuda/build-ds1port" "$root/tensor_cuda/build-ds1port" \
  --chdir "$root" -- bash -c '
    set -eu
    shopt -s nullglob
    paths=(/dev/nvidia*)
    printf "GPU node count=%s\n" "${#paths[@]}"
    printf "CUDA_VISIBLE_DEVICES=%q\n" "$CUDA_VISIBLE_DEVICES"
    exec python3 -B -P scripts/apa_ds1port_h1.py
  '
