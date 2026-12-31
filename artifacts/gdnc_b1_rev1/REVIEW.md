# ENG-GDNC-B1-REV1 review (filed by the lead, verbatim from the seat's final message)

Order `94bab0e65`. Reviewer: Claude Opus 5.6 Agent seat (every served message `claude-opus-5-6`, requested
`claude-opus-5-6`). Author of the reviewed diff: Codex gpt-6.3-astra. Diff `8a1bc85fe..530e8b440`, four product files.

---

## Verdict

The kernels match the design and the float64 reference everywhere I checked. There is one blocking finding: precision is lost in the within-chunk cumulative gate sum. This comes from the design's formula, which the code follows faithfully.

I read the whole four-file diff, the design's math, kernel and backward-budget sections, the reference and the refusal test, plus the engine code around them: autograd, storage, the device guard, the DLPack import, and `gated_delta_step` and `gated_delta_prefill`.

I also ran two in-memory NumPy transcriptions of the kernel arithmetic on the CPU, one of the forward and backward and one of the forward only. Nothing was written, built or run on the GPU. The numbers below come from those transcriptions, not from the device.

## Blocking

### B1. The fp32 cumulative gate sum destroys later decays in a chunk

**Where:** `tensor_cuda/src/kernels.cu:9961` (`g[j] = (p += g[j])`), consumed at `:10024` (`expf(s.p[u]-s.p[h*n+j])`) and `:9967` (`expf(g[s.n-1]-g[i])`).

**What is wrong:**
- Every pairwise decay is the difference of two fp32 prefix sums that restart only at the chunk boundary.
- After one or more strongly forgetting tokens, `|p|` is large. The small log-decays of later tokens are then rounded to a multiple of ulp(p), or vanish.
- D, M, P and w are wrong for every later pair in that chunk, although the forgetting token should have no influence on those pairs.
- `gated_delta_prefill` exponentiates each token's gate separately and has no such loss.
- The error therefore grows with the gate history. It is not the ordinary fp32 rounding the spec allows.
- The backward rebuilds the same D and w, so all five gradients carry the same error.

**Producing path:** B=1, L=128, H=Hk=1, Dk=32, Dv=16, `dt_bias=0`, b=-2, and q, k, v, dy drawn from a normal distribution. The errors are relative L2 against the float64 reference.

| A_neg | a (strong tokens) | a (all other tokens) | Chunked fp32 output | Worst row | Gradients, all five | Token-by-token fp32 |
|---|---|---|---|---|---|---|
| -16 | 20 on tokens 0-63 | -7 | 1.7e-2 | 3.4e-2 | 1.7e-2 to 2.2e-2 | 5.4e-7 |
| -16 | 10 on tokens 0-31 | -7 | 1.6e-3 | 3.3e-3 | 1.5e-3 to 1.6e-3 | 6.9e-7 |
| -16 | 100 on token 32 | -7 | 1.3e-3 | 2.9e-3 | 1.2e-3 to 1.5e-3 | 6.5e-7 |
| -1 | 1e4 on token 32 | -4.6 | 6.0e-3 | 1.5e-2 | 5.8e-3 to 6.5e-3 | 7.9e-7 |
| -1 | 1e6 on token 32 | -4.6 | 3.3e-1 | 9.0e-1 | 3.1e-1 to 3.3e-1 | 7.9e-7 |

In the first row, `p` is about -20,480 after token 63, where one fp32 ulp is 0.00195. Each later log-decay of about -0.0146 is therefore stored as 7 or 8 ulps.

**Severity:**
- The spec places no bound on a, A_neg or `dt_bias`, and it promises prefill's arithmetic "up to fp32 rounding". By the order's definition that makes this blocking.
- With random gates the effect is mild. The median output error was 3.5e-7 for A_neg=-1 and a ~ N(-4, 2), and 3.7e-5 for A_neg=-16 and a ~ N(-7, 10), against about 1.2e-7 to 1.7e-7 for the recurrence.
- C = 64 reduces it by about 1.5 to 2.5 times but does not remove it.
- If the lead registers a gate range and an error bar that real gates meet, this becomes a documented limit.
- Otherwise the pairwise log-decays need more precision than one fp32 prefix sum, for example a compensated or two-float `p`, or sums taken over the segment between the two tokens.

## Minor

### M1. The backward re-checks the live `requires_grad` flag of A_neg and dt_bias

**Where:** `tensor_cuda/src/bindings.cpp:2426`, reached from the backward through `gdnc_inputs` in `_gated_delta_chunked_backward`.

- **Sequence:** `out = gated_delta_chunked(q,k,v,a,b,A_neg,dt_bias)` with both frozen, then `A_neg.requires_grad = True`, then `out.backward()`.
- **Result:** the backward raises "expected seven inputs with frozen A_neg and dt_bias", although the forward was valid. The engine fixes a node's active edges at forward time (`autograd.cpp`, `parent_active`).
- **Consequence:** the VJP callback is already consumed when this raises, so resetting the flag and retrying fails too. The forward must be rerun.
- The freeze check belongs to the forward entry only. No wrong gradient results.

### M2. The checked device guard is never restored explicitly on the success path

**Where:** `tensor_cuda/src/kernels.cu:10195`.

- `CheckedDeviceGuard` is documented so that `restore()` is the success-path restore and raises on failure. The destructor is meant for unwinding. `fill_` calls `guard.restore()`; `gdnc::run` does not.
- **Sequence:** operands on `cuda:1`, the caller's current device is 0, and `cudaSetDevice(0)` fails on exit.
- **Result:** the op returns normally with the caller left on device 1. The failure is only recorded, under text that says "while fill_ unwound after another error".

## Nit

### N1. The sigmoid derivative loses accuracy for large b

**Where:** `tensor_cuda/src/kernels.cu:10110`, `db*beta*(1.f-beta)`.

- `1.f-beta` cancels for large positive b. The relative error of the db factor is of order 1e-3 at b = 10, and db is exactly 0 from about b = 17, where the true factor is about 4e-8.
- The absolute error is negligible. Computing the complement as `1/(1+expf(b))` avoids it.

## Kernels against the design: no finding beyond B1

The full transcription, run in float64 with B=2, L=300 (partial last chunk), Hk=2, H=4, Dk=24 and Dv=20, agrees with the reference's recurrent oracle. The errors were 6.5e-16 on the output and at most 1.6e-15 on the five gradients. In fp32 the same case gives 3.1e-7 and at most 8.9e-7.

By reading, these are correct:
- **Head mapping:** `h/group` in `Plane::get`, the head sum in `pull_norm`, and the absolute offsets in `row` and `key`, including the batch split when B·H exceeds 65,535.
- **Masks:** strict-lower in M, dM, dGram, dbGram and dRatio, and lower with the diagonal in D and P.
- **Solve:** the panel solve and its index-reversed transpose. Column blocks are disjoint, and the barriers cover the shared panels.
- **Gate adjoint:** the row-sum minus column-sum terms, the last-row `tail` terms (the self term cancels), the `r[l]·<X,G>` term and the reverse sum.
- **Boundary adjoint:** the in-place update of G, the skip at chunk 0, and G staying unmodified until its last reader.
- **Remaining derivatives:** softplus, both norms, and the 1/sqrt(Dk) factor.
- **Memory safety:** no race, no uninitialised read and no out-of-bounds access found.

## Boundary of the entry point

| Item | Outcome |
|---|---|
| dtype, rank, extents (batch included), L=0, H not a multiple of Hk, Dk or Dv above 256, B or H above 65,535 | Refused by a `RuntimeError` naming the op, before allocation and launch |
| B, L, Hk, H, Dk or Dv at zero, one at a time | Refused; Hk=0 is caught before the modulo |
| Host operand; different CUDA devices | Refused for all seven operands |
| A_neg or dt_bias requiring grad | Refused at the forward, also under no-grad (see M1 for the backward) |
| Dk not a multiple of 32, Dv not a multiple of 4 | Handled |
| Non-contiguous operands | Cannot reach the op: arrays are always contiguous, and the DLPack import refuses strided input |
| Offsets | Handled through `data_ptr()` |
| Alignment | The import checks `byte_offset` only. A producer base pointer that is not 4-byte aligned would reach a launch, as with every engine op; this diff does not make it worse |
| Aliased operands | Handled: inputs are read-only, outputs are fresh, and gradients accumulate separately |
| Integer products | Memory offsets that can exceed int32 are int64. The largest int index is 65,535·128·256 - 1 = 2,147,450,879, which fits. Workspace, bank and carry counts are int64 |
| Grid limits | Every y and z dimension is at most 65,535 |
| Allocation failure, forward or backward | All allocations precede the first launch and are released on the throw. The backward restores leaf gradients. The error is the allocator's `RuntimeError` and does not name the op |
| Bad bank or dy passed to the private backward | dtype, device and shape are refused |

## Other categories

- **Autograd contract:** no finding beyond M1. There is one `attach_vjp` node. It keeps the seven operands and the bank, plus the engine's own reference to the output value. Only active slots receive gradients, and no bank is allocated without grad.
- **`gated_delta_step` and `gated_delta_prefill`:** no finding. The diff adds code only and touches neither the functions nor their shared helpers.
- **ENG-SAVED-VERSION:** not made worse. `attach_vjp` compares storage revisions of all eight saved inputs before and after the callback, so engine in-place writes between forward and backward are refused. Writes that do not bump the revision remain the known gap.

blocking: 1, minor: 2, nit: 1
