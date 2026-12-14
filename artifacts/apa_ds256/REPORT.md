# DS256 · replay of ten Qwen4 attention layers

**All 20 measured D256 outputs passed the registered 5% relative L2 limit.
APA was slower at 2K and faster at 16K against this FP32 comparator.**
The 8,192-byte D128 synthetic result matched the original exactly.
These are single-query replay measurements, with one prompt and one GPU.

## What changed

The packed extension exposes a width-aware factory, `tensor_cuda._spo2.ApaDecodeSession`.
It accepts the existing constructor keywords plus `head_dim`. Omitting it or
passing 128 delegates to the existing class. The original top-level
`tensor_cuda.ApaDecodeSession` still has its D128 signature. This keeps
consumer routing unchanged and leaves the choice of a public alias to review.

For 256, use `head_dim=256`, `scale=0.0625`, `heads=16`, `kv_heads=2`
and `batch=1` for the tested model. The returned owner has `seed_prefill`,
`append`, `decode`, `visible_rows` and `visible_capacity`. K/V shape is
[B, KVH, rows, 256]. Q and output are [B, H, 1, 256]. The inputs are BF16
on the session's current CUDA device, with positional encoding already
applied. Per-operand capacities may differ. The visible limit is the minimum.

The D256 path uses the existing pitched append, rotation tables and TQ4
packing with 256 threads and a 256-element preparation buffer. The bulk
kernel now reads both 16-byte vectors per lane for a wide key. EB3 computes
one score over the entire head, applies its row-prefix threshold once and
uses its existing unfused selector followed by the chunk merge. The cache
is private to the C++ owner. Selection uses delta 8.1. The measured refine
fraction is the fraction of query/key pairs selected, not the group union,
memory traffic, a preset quota or a fraction of layers.

## Microbenchmark and error by prefix

| Prefix | APA µs | Dense FP32 µs | Dense / APA | Refined | Mean rel. L2 | Worst rel. L2 |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 | 32.91 | 26.88 | 0.82× | 62.52% | 0.1687% | 0.1734% |
| 16,384 | 39.43 | 150.63 | 3.82× | 35.42% | 0.1746% | 0.1879% |

[Layer measurements](layers.csv) and [timing pairs](pairs.csv) are from
one RTX 5090. Each time is the mean of ten layer medians. For each layer
there were 12 warmups per arm, then 12 alternating pairs, 32 calls per
arm per pair, with synchronization around each group. Host wall time
includes the APA binding and output allocation. Dense uses preallocated
FP32 cuBLAS strided batched SGEMMs in pedantic mode and an explicit CUDA
softmax. Both operate on the same BF16-rounded inputs. The separate CPU
oracle accumulates in double. The maximum dense comparator relative L2
was 2.72e-7. Timings exclude cache construction, input transfer, diagnostics
and reference evaluation. They do not compare against FlashAttention,
Strata's sparse kernels, or a tuned BF16 baseline.

## Storage accounting

Computed payload per layer in MiB from the allocations in session256.h,
eb3.cuh, dense.cu and replay.cpp. The tested capacities were S+1 for K,
S+2 for V and S for packed keys.

| Prefix | APA K/V + codes + norms | APA tables | APA decode arena | FP32 K/V | FP32 scores | BF16 K/V only |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 | 4.519 | 0.500 | 0.298 | 8 | 0.125 | 4 |
| 16,384 | 36.128 | 0.500 | 2.277 | 64 | 1 | 32 |

Each KV head retains 1,024 bytes of exact BF16 K/V per row and adds
128 bytes of codes and 4 bytes of norm. This costs 12.89% extra over
equal-capacity BF16 alone. Tables are (2 × 256² + 31) floats. The
diagnostics-off arena contains a rotated query, byte mask, FP32 scores
and 259 floats per head per 256-row chunk. Figures exclude Q and output,
append temporaries, allocator pools and library workspaces. No peak VRAM
measurement or cache saving against BF16 is claimed.

## Evidence and limits

- [Frozen plan](PLAN.md), [execution ledger](LEDGER.md), [CPU](cpu.txt),
  [original](base.txt), [candidate](synthetic.txt) and [D128 hashes](outputs.sha256).
  All three host mutations were detected. GPU synthetic covered B=2,
  H=16, KVH=2, 517 rows, distinct pitches, a second-half signal, empty
  decode, overflow, seed vs append and every selection bit.
- A scratch Qwen4-35B-A3B OpenUncensored Q4_K_M prefill produced 27,141
  tokens of input with zero cache hits. Attention ordinals 0–9 map to
  blocks 3, 7, …, 39. For each prefix we used that position's own post-RoPE
  query and the complete causal prefix including self. K was captured after
  RoPE and V after projection, before KV cache quantization. Both lengths
  are prefixes of one forward pass. Replay uses all keys, irrespective of
  the model's own sparse index. No GDN layers, model integration, generation
  quality, perplexity, multi-GPU, concurrency or full upstream suite tested.
- The unmodified DS1DEF host tests passed 99/99 on CUDA 12.8. A CUDA 13
  host run timed out in alignment and was interrupted. **Not claimed fixed.**
  The CUDA 13 GPU gates passed. D128 output parity covers one fixture.
  Compiled instructions differed across builds, as recorded in the ledger.
  These are author-run checks pending independent review.

## Reproduction

Build the base and branch in separate trees with the default packed
configuration and CMake flag `-DCMAKE_CUDA_ARCHITECTURES=120`. From this
directory, with a matching Python development installation and NumPy:

```sh
g++ -std=c++17 -O3 -Wall -Wextra cpu.cpp -o /tmp/ds256-cpu
/tmp/ds256-cpu
PYBIND_INCLUDE="$BUILD/_deps/pybind11-src/include" CUDA_HOME=/usr/local/cuda-13.0 bash compile.sh
PYTHONPATH="$BASE/tensor_cuda" ./replay base
PYTHONPATH="$BRANCH/tensor_cuda" ./replay test
cmp base128.bin candidate128.bin
# With local operands, in a clean run directory (pairs.csv is append-only)
PYTHONPATH="$BRANCH/tensor_cuda" ./replay replay
```

The [operand manifest](tensors.sha256) identifies the local capture.
Raw activations and model weights are excluded. Replay reads little-endian
FP32 files `tensors/k0` through `k9` and `v0` through `v9` of shape
[16384,2,256], and `q0` through `q9` of shape [2,16,256] at zero-based
positions 2047 and 16383. The synthetic gates need no model files.
The garden prompt began with “Review the following measurements from an
imaginary garden. Give a short summary.” followed by a newline and 980
lines of the form “Bed i has X red tulips, Y yellow roses and Z violets.”
with a trailing newline, i starting at 0, X=73i mod 991, Y=23i mod 631,
Z=7i mod 117. Chat formatting and model builds affect capture identity.

## Prior art

Project-Tensor DS1DEF, SPQ1 and EB3 (2026) provide the session, packed
layout and row selector. The rotation and codebook follow TurboQuant
(Zandieh et al., 2025) as implemented in quant.py. Chunk reduction follows
Flash-Decoding (2023) via the existing merge kernel. The harness uses
cuBLAS strided batching (NVIDIA, 2017) and max-shift softmax (Milakov and
Gimelshein, 2018). Contributions here are the width adapter and replay tests.
