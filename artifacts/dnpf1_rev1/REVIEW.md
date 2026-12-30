<!-- ENG-DNPF1-REV1 review, Claude Opus seat (opus56-high, every message model claude-opus-5-6), final message filed verbatim by the lead. -->

# ENG-DNPF1-REV1: review of the five-file product diff, `bc259f73..610ef55ba`

**Result:** no blocking findings. The diff meets the spec as written. I found one minor defect at the entry point's boundary and three nits.

**How checked:** by reading only. I also disassembled two modules already on disk, B `6304c605` and E `b972de1c`, to stdout with `cuobjdump`. I confirmed that `kernels.cu`, `bindings.cpp`, `core.h` and `quant.py` in E's source export are byte-identical to the worktree. I ran nothing on the GPU, wrote nothing and built nothing.

## Findings

### F1 (minor): operands on different CUDA devices are not refused and reach the launch
**Where:** `tensor_cuda/src/kernels.cu:9821-9826`, with the shared launcher at `9743-9760`.

**What is wrong:** `require_cuda_storage` (`kernels.cu:193-209`) checks only `device.is_cuda()`, never `device.index`. No other check in `gated_delta_prefill` compares devices. The launch then runs on the thread's current device with whatever pointers it was given.

**Sequence that shows it (needs a host with two GPUs):**
1. Make device 1 current and import `q` with `from_dlpack`. The import labels it with the current index (`bindings.cpp:1224` and the `dev.index = cur` line).
2. Make device 0 current and create the other seven operands there.
3. Call `gated_delta_prefill(q, ...)`. Every check passes, and the kernel on device 0 dereferences a device 1 pointer. That is an illegal address fault, or a silent peer read if peer access is enabled.

**Why it is not blocking:**
- `gated_delta_step` has the same gap, and the spec asks for the step's refusals plus the listed ones.
- The engine labels every device string as index 0, so it takes a DLPack import on a second GPU to get there. This host has one GPU.

**Suggested direction:** several entries in the same file already refuse this case, for example `fused_sdpa_noncausal` at `6692-6694`. Comparing all eight operands' `device.index` before the allocations would close the mixed case. It would not catch all operands sitting on a device that is not current, which is an engine-wide assumption.

### F2 (nit): shape refusals do not say which operand is wrong
**Where:** `kernels.cu:9808`, `9812`, `9820`.

- The extent check passes the literal name `"operand"` for all six tensors, so the message reads `operand.shape[1] = ...`. The step names `state`, `v` or `q`.
- `operand shape mismatch` covers seven different conditions with no name and no shapes. For example, `b` of shape (B, L+1, H) and `dt_bias` with H-1 elements give the same text.

### F3 (nit): the new op's shapes are not documented in the product files
**Where:** `kernels.cu:9634-9645`, `core.h:523-526`, `__init__.py:1209`.

- The comment block above the kernels still describes only the step's shapes (`q,k: (B, Hk, Dk)`, `out: (B, H, Dv)`).
- The header declaration has no comment, and the docstring gives no operand shapes.
- The L axis, and that row t is the readout after token t, can be learned only from the code or the refusals.
- The placeholder "Unverified — lead to check." is still at `kernels.cu:9645` and `quant.py:111`. It should be resolved before promotion.

### F4 (nit): the memo's lock is held across the first scipy import
**Where:** `tensor_cuda/tensor_cuda/quant.py:117-122`.

**Sequence:** thread A makes the first `_norm_ppf(0.85)` call and is inside `from scipy.stats import norm` with the lock held. Thread B calls `os.fork()`. The child inherits a locked `RLock` whose owner does not exist there, so the child's first `_norm_ppf` call hangs. The old function had no lock of its own.

The window is one import or one evaluation per distinct p, so this is remote. The lock is what makes "once per process" hold across threads, so it has a purpose.

## The spec, item by item

| Spec item | Result |
|---|---|
| Outputs and token order | Correct. Row index is `(bb*L + t)*H + h`. q and k offsets are `((bb*L + t)*Hk + hk)*Dk`. State is written once, after token L-1. |
| Functional, fresh buffers | Correct. All inputs are read through `const` pointers. `out` and `new_state` are new allocations (`9823-9824`). The binding returns both without gradient tracking, as the step does. |
| Shared per-token routine | Correct. Both kernels call `gated_delta_sequence`, which calls `gated_delta_token`; the step passes L = 1. |
| State held in registers, same grid | Correct. `sl[8]` persists across tokens, and one launcher uses grid (Dv/4, H, B) and block (32, 4). The receipt shows zero stack and zero local bytes. |
| Races and uninitialised reads | None. Each warp owns one state column, and only lane 0 writes `out`. `sl[r]` is read only where `r < Dk/32`, the same rows that were loaded. |
| Refusals before launch | Correct. All of them, host storage included, also come before the output allocations. |
| `gated_delta_step` unchanged | Correct for sm_89 (below). |
| `_norm_ppf` | Correct (below). |

**`gated_delta_step`, bit for bit:**
- **Explicit FMA:** line 9686 replaces `alpha*sl + (kl*rk)*delta` with `__fmaf_rn(alpha, sl, (kl*rk)*delta)`. That is the contraction the old module already used. B's machine code has `FMUL` of (kl·rk) and delta, then `FFMA(alpha, sl, product)`, in both the unrolled loop and the remainder loop.
- **Everything else:** the norm sums, both reciprocal square roots, softplus, both exponentials, the kv sum, the residual, the readout sum and the shuffle order match between the two modules. Only operand order in commutative additions differs.
- **Prefill kernel:** its machine code has the same arithmetic as the new step. The one hoisted value is `rsqrtf(Dk)`, which does not depend on the token.
- **Removed guard:** `if (j >= Dv) return;` could never fire, because the step refuses Dv not divisible by 4.
- **Limit:** I compared sm_89 code only. The default build also lists other architectures.

**`_norm_ppf`:**
- The function body is unchanged and wrapped afterwards, so the bits are the same with scipy and on the fallback.
- `typed=True` keeps a float32 p from sharing an entry with an equal float64 p. That costs one extra evaluation, never a wrong value.
- `0.0` and `-0.0` share an entry, and both return minus infinity.
- Exceptions are not cached. Callers in the repository pass scalars.
- Nothing else in `quant.py` changes.

## The entry point's whole boundary

| Input class | Outcome |
|---|---|
| Any operand on the host | Refused (`9821`) |
| Operands on different CUDA devices | **Reaches the launch** (F1) |
| Any dtype other than fp32, any of the eight operands | Refused (`9799-9801`) |
| Wrong rank of q, k, v, a, b or state | Refused (`9803-9805`) |
| Rank of `A_neg` or `dt_bias` | Not checked. Any rank with exactly H elements is handled correctly, which fits "H elements" and the step. |
| B, L, H, Hk, Dk or Dv disagreeing between operands | Refused (`9817-9820`); every operand's full shape is compared |
| `A_neg` or `dt_bias` without H elements | Refused; the step does not check this |
| Hk = 0, or H not divisible by Hk | Refused (`9813`) |
| Dk not a multiple of 32, Dk above 256, Dv not a multiple of 4 | Refused (`9815`) |
| B, L, H, Dk or Dv = 0 | Refused (`9811`), one at a time or together |
| Zero extent in one operand only | Refused as a shape mismatch |
| B or H above 65535 | Refused (`9811`) |
| Grid x (Dv/4) | At most about 5.4e8, inside the limit. The int column index cannot overflow. |
| Any extent above INT_MAX | Refused before narrowing (`9806-9808`) |
| Element and byte products | Outputs copy the shape of an existing fp32 operand, and the array constructor checks the byte product. `numel` is overflow-checked. Every kernel offset is formed in int64. |
| Element offsets (imported tensors) | Handled; `data_ptr()` applies the offset |
| Non-contiguous operands | Cannot exist: arrays are always contiguous and the import refuses strided tensors. Same as the step. |
| Misaligned base pointer | Not checked here, nor in the step. The import checks that `byte_offset` is a multiple of the element size, but not the base address. Only a malformed producer could reach a launch this way. This is existing import behaviour, so I do not count it as a finding. |

## Categories with nothing to report
- Wrong results in the spec's range: none.
- Out-of-bounds access, races or uninitialised reads on a single-GPU host: none.
- A refusal in the spec that can be skipped: none.
- A change to `gated_delta_step`'s results: none.
- Binding and exports (`bindings.cpp:2415-2425`, `__init__.py:1208-1210` and `1580`): argument order and names match the header and the spec.

## Prior art
This review proposes no algorithm. The one suggestion, comparing operand device indices, is the pattern already in this file at `6692-6694`.

blocking: 0, minor: 1, nit: 3
