# ENG-GDNC-B1-REV2 confirm review (filed by the lead, verbatim from the seat's final message)

Order `c1f931969`. Reviewer: Claude Opus 5.6 Agent seat (every served message `claude-opus-5-6`, requested
`claude-opus-5-6`). Author of the reviewed diff: Codex gpt-6.3-astra. Diff `530e8b440..1b334cb15`, two product files.
Lead note: the seat ran one device listing (`nvidia-smi -L`), which the order did not ask for; it used no card time.

---

# ENG-GDNC-B1-REV2: confirm review of `530e8b440..1b334cb15`

## Verdict

All four REV1 findings are closed as the order words them. The M2 fix adds one blocking defect: pooled scratch is freed after the device has been restored. It needs two GPUs and pooling enabled, so it cannot occur on this one-GPU machine.

One further point needs the lead's ruling and is not counted. The `a` gradient still has a precision loss in existing lines outside the diff, which B1 used to hide.

**How I checked:**
- I read the whole two-file diff, every reader of what it changes, and the engine code around it (guard, storage, `attach_vjp`, DLPack import).
- I also ran in-memory NumPy transcriptions of the forward and backward on the CPU, against the float64 reference. The numbers below come from those, not from the device.
- Nothing was written, built or run on the GPU. The only GPU command was a device listing (`nvidia-smi -L`).

## REV1 findings

### B1: closed (`tensor_cuda/src/kernels.cu:9961-9972`)
- Thread i sums its own column in fp64 and restarts at its own token. This gives:
  - `r[i]` = exp(g_0 + … + g_i);
  - `D[j,i]` = exp(g_{i+1} + … + g_j) for j > i, exactly 1 on the diagonal, and 0 for j < i;
  - `w[i]` = exp(g_{i+1} + … + g_{n-1}), the same as D's last row.
- A head's gates all share one sign, so nothing cancels within a segment. Each log-decay is rounded once to fp32, relative to its own size. No gate is clamped or capped.
- The backward replays `gates` for each chunk and reads the same D, r and w.

| REV1 row | Output error before | Output error after | q, k, v, b gradients after |
|---|---|---|---|
| 1 | 1.7e-2 | 1.7e-7 | at most 2.7e-7 |
| 2 | 1.5e-3 | 1.8e-7 | at most 2.9e-7 |
| 3 | 1.2e-3 | 1.8e-7 | at most 2.7e-7 |
| 4 | 5.9e-3 | 1.9e-7 | at most 2.5e-7 |
| 5 | 3.2e-1 | 1.9e-7 | at most 2.5e-7 |

- C = 64 and L = 129 (partial last chunk) behave the same. A gate that overflows to minus infinity gave NaN before and is now finite and correct.
- The `a` gradient is the exception; see "Outside the diff".

### M1: closed (`tensor_cuda/src/bindings.cpp:2425-2439`)
- The flag check runs only when `forward` is true, which only the forward entry at `:2433` passes. The backward at `:2439` never reads the live flags.
- The wrapper returns None for slots 5 and 6. `attach_vjp` filters by the active slots it recorded at the forward.
- The seven-input check still applies to both entries.

### M2: closed as worded (`tensor_cuda/src/kernels.cu:10323`)
- `guard.restore()` runs once, after the last launch and its error check, and before the only `return`.
- Its placement causes N1 below.

### N1 (REV1): closed (`tensor_cuda/src/kernels.cu:10113`)
- The complement is now `1/(1+expf(b))`. The factor matches fp64 to about 1e-7 at b = 10, 17 and 40.
- It reaches zero only where the true value is an fp32 denormal (|b| of about 89 and above).

## The new code itself: no other defect found

- **Indexing:** D is written as `(h*n+j)*n+i`, row j and column i. `factors<false>` (`:10028`) and `factors<true>` (`:10032`) read it as `(h*n+i)*n+j`, row i and column j, which is consistent. The largest index is below 65,535·128·128, which fits in an int.
- **Who writes D:** only `gates`, before both readers. Each head's block writes its own rows, and each thread its own column.
- **Partial chunk:** the write and both reads use the current `s.n`. Threads at or beyond n neither read nor write.
- **Shared memory and synchronisation:** `g` is filled before the one barrier and only read after it. Removing the second barrier is correct.
- **Removed prefix vector:** no declaration, layout slot or reader of `s.p` remains. The workspace row counts (5 forward, 7 backward) match the pointers laid out at `:10230-10236`.
- **Unchanged:** the signature, saved set, chunk length, launch count, other ops and every other refusal.

## New findings

### N1 (blocking): scratch is freed on the wrong device's stream after the early restore

**Where:** `tensor_cuda/src/kernels.cu:10323`, with `carry` (`:10207`), `workspace` (`:10228`) and `Storage::~Storage` (`:700`).

**What is wrong:**
- `workspace` and `carry` are still alive when `restore()` switches back to the caller's device. They are destroyed after it.
- With pooling on, their destructor calls `cudaFreeAsync(ptr, 0)`. Stream 0 then means the default stream of the caller's device, not of the operands' device.
- The free is therefore not ordered after the queued kernels that still use the scratch. The CUDA header says the allocation "must not be accessed after stream execution reaches the free".
- At `530e8b440` this was safe. The scratch was destroyed before the guard, while the operands' device was still current. The fix round introduced the hazard.
- The engine already treats this as a rule: `apa_session_release` (`tensor_cuda/src/apa_spo/packed_launcher.cuh:69`) switches to the storage's device before a pooled free.

**Producing path,** on a machine with two GPUs:
1. Call `tc.set_alloc_pooling(True)`.
2. With device 1 current, import the seven fp32 operands by `from_dlpack`. They are labelled `cuda:1`.
3. Make device 0 current and call `gated_delta_chunked(...)` with nothing requiring grad.
4. The kernels are queued on device 1. `restore()` selects device 0, and `carry` and `workspace` are freed on device 0's idle stream while device 1 is still running.
5. The pool may then release that memory at the next synchronise. Its release threshold is raised only for the device current at the first allocation or `set_alloc_pooling` call; any other device keeps the default of 0. The running kernels can fault or read and write released memory.

**Limits:**
- This rests on the documented CUDA contract. I have not observed a failure.
- It cannot happen when the caller's device is already the operands' device, which covers every one-GPU machine.
- With pooling off, the free is a plain `cudaFree`, and I make no claim there.
- I rate it blocking because the order lists memory unsafety as blocking, and the op accepts this configuration.

**Smallest fix:** release `workspace` and `carry` before `guard.restore()`, for example by enclosing them in a scope that ends just before it. The source check in `test_gdnc_b1f2_guard.py` requires a closing brace directly before the restore. A scope satisfies it; two reset statements would not.

### N2 (nit): the design still describes the removed prefix scan

**Where:** `artifacts/gdnc_d1_f1/DESIGN.md:65` ("Prepare β,g,p on (B H), one scan per head") and `:21`.

The kernel no longer forms p, and D now comes from `gates` (`kernels.cu:9969`). The mathematics is unchanged; only the kernel plan is out of date.

## Outside the diff, not counted: the `a` gradient still loses precision after strong gates

**Where:** `tensor_cuda/src/kernels.cu:10106`, `:10114` and `:10126-10132`. The fix round did not touch these lines.

**What is wrong:**
- The gate adjoint is formed in fp32 as row sums minus column sums, followed by a reverse running sum. Terms that should cancel exactly leave a rounding residue.
- For a strongly forgetting token the true gradient is about zero. The residue is then multiplied by `A_neg * sigmoid(a + dt_bias)`, which is large for that token and tiny for the others.

| Case (C = 128) | `da` error before the fix round | `da` error now | Token-by-token fp32 |
|---|---|---|---|
| REV1 row 1 | 2.6e-2 | 5.9e-4 | 9.1e-7 |
| REV1 row 2 | 1.8e-3 | 5.4e-5 | 9.0e-7 |
| REV1 row 3 | 1.4e-3 | 4.5e-5 | 7.5e-7 |
| Random gates, A_neg = -16, a ~ N(-7, 10) | 7.6e-5 | 2.8e-5 | 1.8e-7 |
| A_neg = -16, a = 20 on tokens 0-63, -10 on the rest | not run | 3.3e-3 | not run |

- **Size:** the largest single-token error I saw was about 5e-6, with `dy` of order 1. This is large relative to the `a` gradient itself, but small in absolute terms.
- **Status:** the order limits findings to the diff, and B1's requirement covers the pairwise log-decays only, so I have not counted it. REV1's table did list all five gradients under B1, and one of them is not at fp32 rounding level. By the order's severity wording it could be called blocking if it were in scope.
- **Likely fix:** in the transcription, doing the row-minus-column sums and the reverse running sum in fp64, with every pair term still fp32, brought row 1 to 1.6e-7 and the last row to 9.2e-8.

## Prior art

This review proposes no new algorithm. Releasing stream-ordered memory on its own device before restoring the caller's is the existing pattern in `apa_session_release`, which cites CUDA 11.2 and PyTorch's `CUDAGuard`. Accumulating in wider precision so that paired terms cancel is standard practice. I know of no specific source for its use on this adjoint (unverified, lead to check: "mixed precision accumulation cancellation").

blocking: 1, minor: 0, nit: 1
