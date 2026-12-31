# ENG-GDNC-B1-REV3 confirm review (filed by the lead, verbatim from the seat's final message)

Order `9e37eba91`. Reviewer: Claude Opus 5.6 Agent seat (every served message `claude-opus-5-6`, requested
`claude-opus-5-6`; no GPU command in its tool calls). Author of the reviewed diff: Codex gpt-6.3-astra. Diff `1b334cb15..087d9e131`, `kernels.cu`.

---

# ENG-GDNC-B1-REV3: confirm review of `1b334cb15..087d9e131`

## Verdict

Both REV2 code findings are closed. I found no new defect in the fix round's diff.

**How I checked**
- I read the whole `kernels.cu` diff and every reader of what it changes. I also read the device guard, the `Storage` constructor and destructor, the bindings and the wrapper.
- I ran in-memory NumPy transcriptions of the forward and backward on the CPU, with one head and L of 128, 129 and 300. I compared them with the float64 reference. The error figures below come from those, not from the device.
- I wrote nothing, built nothing and ran no GPU command.

## REV2 findings

### N1 (blocking): closed, `tensor_cuda/src/kernels.cu:10212-10334`
- **Scope:** `carry` (`:10213`) and `workspace` (`:10234`) are now declared inside a block that closes at `:10333`. `guard.restore()` follows at `:10334`, so both are freed while the operands' device is still current.
- **Nothing else is left over:** these are the only non-returned allocations in `run`. The other three `alloc` calls go into `result`, which is returned.
- **Error path:** the guard (`:10202`) is declared before `result` and before the scope. On an exception, `workspace`, `carry` and `result` are destroyed first, and then the guard restores the device.
- **Bounds:** every launch, the memset, the `buffers` list, both lambdas and every use of `bank` and the `Chunk` pointers lie inside the scope. After it, only `guard.restore()` and `return result` run. `result` is not resized after its element pointers are taken.

### The `a` gradient after strong gates: closed, `tensor_cuda/src/kernels.cu:10100-10119`, `:10125-10136`, `:10144`
- **What is now fp64:** the endpoint and tail sums, the terminal state dot and the reverse running sum. The row-minus-column difference is taken in fp64 (`:10110`), and each pair term is still formed in fp32.
- **Why the residue goes away:** both endpoints read the same stored fp32 `dRatio` value, and both uses of `tail` read the same stored value. The paired terms therefore cancel to fp64 rounding.

| Case (L = 128, C = 128) | `da` error, fp32 sums | `da` error, this diff | Token-by-token fp32 |
|---|---|---|---|
| A_neg = -16, a ~ N(-7, 10) | 2.4e-5 | 2.0e-7 | 1.9e-7 |
| A_neg = -16, a = 20 on tokens 0-63, -10 on the rest | 2.2e-3 | 3.9e-7 | 4.2e-7 |
| A_neg = -16, one strong gate at token 64 | 1.4e-2 | 3.2e-7 | 6.9e-7 |
| A_neg = -16, a strong gate every 7 tokens | 8.2e-2 | 1.9e-7 | 3.4e-7 |
| A_neg = -1e6, a strong gate every 50 tokens | 1.9e+3 | 1.9e-7 | 2.0e-7 |

C = 64, and L = 129 and 300, behave the same on these cases, with a largest error of 6.6e-7. The q, k, v and b gradients stay at or below 4.0e-7 on them.

### N2 (nit): no code check needed
The design text is the lead's edit. At this commit, `artifacts/gdnc_d1_f1/DESIGN.md:65` still names the removed prefix `p`. Line 61 still says reductions accumulate in fp32, which is no longer true for the gate adjoint. The same edit can cover both.

## The new code itself: no defect found

- **Placement and alignment:** `dp` starts at the base of `workspace`, which is its own allocation at offset 0, and `tail` starts `rows` doubles later. Both are 8-byte aligned for any `rows`. The cursor then moves by `4*rows` floats, exactly two fp64 vectors.
- **Size:** the backward needs 4 + 5 = 9 float rows, which matches `:10234`. The square and feature counts are unchanged at 10 each. The forward stays at 5, 5 and 5.
- **`dp` and `tail`:** `reduce_rows` writes both. `reverse_scan` reads both and rewrites `dp`, and `chain` reads `dp`. All index as `h*n+i` within `rows`, and no float pointer aliases them.
- **Forward path:** `dp` and `tail` stay null, and none of the three kernels that use them is launched.
- **`sum128<T>`:**
  - Each type has its own shared buffer. The two consecutive fp64 calls reuse one buffer safely, because a barrier precedes each write and each read.
  - The CUDA headers provide a `double` overload of `__shfl_down_sync`.
  - The calls in `prepare` and `pull_norm` and the `db` call stay `float`. The `dp`, `tail` and `dot` calls are `double`.
  - At `:10131` the conditional mixes `double` and `0.f`, so it is `double`, and every thread makes the call.
- **Conversion back to fp32:** there is one, at `:10144`, applied to `dp` before the rate and sigmoid factors. The order of evaluation is unchanged.
- **Nothing else moved:** the launch sites (15), product calls (19), storage checks (17) and refusals (7) in `gdnc` have the same counts as at `1b334cb15`. The signature, saved set, chunk length and other ops are untouched.

## New findings

None.

## Outside the diff, not counted

**1. `da` is less precise when keys are strongly correlated.** This is a limit of the chunked form in fp32, not of the sums this round fixed.
- With key cosine about 0.99 and b = 6 or 17, the relative error of `da` is 1e-4 to 2.5e-4. Token-by-token fp32 gives about 1e-6 or less.
- At cosine 0.9 the error is between 1.6e-6 and 3e-5.
- At cosine 0.99 the fp32 sums at `1b334cb15` give the same error. Forming the pair terms in fp64 does not remove it either, so the error comes from the fp32 factors and solves.
- In the design's own metric (largest error over largest reference), the worst case I saw is about 2e-4, against its proposed limit of 2e-3 for `da`.

**2. Arrays the op returns can still be freed on another device's stream.**
- This covers the outputs, the gradients and the saved bank. `Storage::~Storage` (`tensor_cuda/src/kernels.cu:700`) frees on whichever device is current when the last reference goes.
- With two GPUs, pooling on and the caller on another device, dropping the bank after a backward has the same ordering gap N1 had.
- This is engine-wide and predates the diff, and the order limits N1 to temporaries that are not returned. It cannot happen on a one-GPU machine.

## Prior art

This review proposes no new algorithm. The code cites Higham (1993), "The Accuracy of Floating Point Summation", for the wider sums. For the scoped release it cites CUDA 11.2 and the engine's own `apa_session_release`. Both citations fit what the code does. I did not check them against the literature (unverified, lead to check by title).

blocking: 0, minor: 0, nit: 0