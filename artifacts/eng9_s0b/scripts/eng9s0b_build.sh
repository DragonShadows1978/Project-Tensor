#!/usr/bin/env bash
# ENG9 S0-B: one CPU-probe build of base 6f23891f7 out of tree (git archive into /tmp, build dir in the worktree).
set -euo pipefail
W=/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y
BASE=6f23891f7
SRC=/tmp/eng9s0b_src
BLD=$W/tensor_cuda/build-eng9s0b/B
R=$W/artifacts/eng9_s0b/build
export TMPDIR=/tmp/eng9s0b_tmp
mkdir -p "$TMPDIR" "$SRC" "$BLD"
avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
free=$(df -B1 --output=avail /mnt/ForgeRealm | tail -1)
echo "mem_available_kB=$avail disk_free_B=$free" | tee "$R/floors.txt"
[ "$avail" -ge 12000000 ] || { echo "STOP: MemAvailable below 12 GB"; exit 3; }
[ "$free" -ge 40000000000 ] || { echo "STOP: disk below 40 GB"; exit 3; }
git -C "$W" archive "$BASE" tensor_cuda | tar -x -C "$SRC"
SCOPE=(systemd-run --user --scope -q -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 --setenv=TMPDIR=$TMPDIR --setenv=CUDA_VISIBLE_DEVICES=99 --setenv=CUDACXX=/usr/local/cuda-12.6/bin/nvcc)
date -Is > "$R/build_start.txt"
timeout 600 "${SCOPE[@]}" nice -n 19 cmake -S "$SRC/tensor_cuda" -B "$BLD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11=/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src -DFETCHCONTENT_FULLY_DISCONNECTED=ON > "$R/configure.log" 2>&1
echo "configure exit 0"
timeout 3000 "${SCOPE[@]}" nice -n 19 cmake --build "$BLD" -j 8 > "$R/build.log" 2>&1
echo "build exit 0"
date -Is > "$R/build_end.txt"
mkdir -p "$BLD/module"
cp "$SRC/tensor_cuda/tensor_cuda/"_tensor_cuda*.so "$BLD/module/"
sha256sum "$SRC/tensor_cuda/tensor_cuda/"_tensor_cuda*.so "$BLD/module/"*.so | tee "$R/module_sha256.txt"
