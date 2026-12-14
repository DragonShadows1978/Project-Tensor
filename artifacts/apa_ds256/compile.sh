#!/usr/bin/env bash
set -eu
: "${CUDA_HOME:=/usr/local/cuda}"
: "${ARCH:=120}"
: "${PYBIND_INCLUDE:?point at the include folder of pybind11}"
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_$ARCH -c dense.cu -o dense.o
g++ -std=c++17 -O3 -Wall -Wextra -I"$PYBIND_INCLUDE" -I"$CUDA_HOME/include" \
    $(python3-config --includes) replay.cpp dense.o -L"$CUDA_HOME/lib64" \
    -Wl,-rpath,"$CUDA_HOME/lib64" -lcublas -lcudart $(python3-config --embed --ldflags) -o replay
