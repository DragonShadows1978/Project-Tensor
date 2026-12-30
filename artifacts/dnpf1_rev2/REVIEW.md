<!-- ENG-DNPF1-REV2 confirm review, Claude Opus seat (opus56-high, every message model claude-opus-5-6), final message filed verbatim by the lead. -->

# ENG-DNPF1-REV2: confirm review of the fix diff `610ef55ba..62ac17329`

**Result:** no blocking findings. F1, F3 and F4 are fixed as ruled. F2 is fixed except that four of the prefill's limit refusals still leave out the actual value (one nit).

**How checked:** I read the whole diff in context. I also ran two short CPU-only Python checks of the memo's source, held in memory with a stand-in scipy. I wrote no files, built nothing and ran nothing on the GPU.

## Verdicts

### F1 (operands on different CUDA devices): fixed
`tensor_cuda/src/kernels.cu:9762-9773`, called at `9779` (step) and `9812` (prefill).

- **Placement:** the check is the first statement after the operand array in both ops, so it comes before any allocation or launch. The bindings do no work before it (`bindings.cpp:2404-2425`).
- **Coverage:** every later CUDA operand is compared with the first CUDA operand, so any pair with different indices is caught. The message names the op and two operands that really differ, and the name table matches the operand array's order in both ops.
- **Host and CUDA mixed:** host operands are skipped, so the call falls through to `require_cuda_storage` (`193-209`). The diff does not touch that function, so its text is unchanged.
- **All operands on the host:** the scan ends at 8 and the loop does not run, so nothing is read out of bounds.
- **Order of refusals:** a call with two CUDA indices plus another fault (wrong dtype, or a third operand on the host) now reports the device mismatch first. That fits the ruling. With at most one CUDA index present, the earlier order is unchanged.

### F2 (shape refusals name the operand): fixed for shapes and integer range, incomplete for the limit refusals
`kernels.cu:9820-9844`.

- **Integer range (`9820-9822`):** each refusal names its operand, axis and value. The operand order (state, q, k, v, a, b) is the same as before.
- **Shape mismatch (`9834-9844`):** all seven conditions are kept, in the same order. Each names its operand and gives the actual and expected shapes. `A_neg` and `dt_bias` are still compared by element count.
- **Set of refused inputs:** unchanged. Splitting the zero-length test from the state-extent test does not let anything through.
- **`gated_delta_step`:** its messages are unchanged (`9780-9797`).
- **Gap:** see N1.

### F3 (shapes documented, placeholders resolved): fixed
`tensor_cuda/tensor_cuda/__init__.py:1209`, `kernels.cu:9645`, `quant.py:111`.

- The docstring is one line, and its shapes match the checks at `kernels.cu:9838-9844` and both outputs.
- Both placeholders are gone. The paper's title, authors, arXiv number and venue match what I know of it; I did not look it up again. The Python standard-library line is correct (`register_at_fork` arrived in 3.7).

### F4 (memo lock across a fork): fixed as ruled
`tensor_cuda/tensor_cuda/quant.py:119-125`.

- **Lock and cache:** the child hook rebinds the lock that `lookup` reads, so the child gets a fresh, unlocked one. The cache object is untouched and carries over.
- **Values and the once-per-p rule:** unchanged. The hook is registered once per import of the module.
- **In-memory check:** a child forked while another thread was evaluating a value returned normally, as did a child forked when idle.

**What remains, not counted as a finding:** the exact sequence in the first review, a fork while another thread is still inside the first `from scipy.stats import norm`, still hangs the child.
- The memo's lock is no longer the cause. The child waits on Python's own per-module import lock, at `quant.py:89`.
- The undecorated function hangs at the same place, so this predates the memo and the diff does not introduce it.
- The changelog should therefore say the memo's lock is fork-safe, not that the first call is. Importing scipy before forking would avoid the hang.

## New findings

### N1 (nit): four limit refusals in the prefill do not give the actual value
**Where:** `kernels.cu:9826`, `9828`, `9830`, `9832`.

**What is wrong:** the F2 ruling asks each extent and shape refusal for the actual and the expected shape. These four name the operand and the rule, but not what was passed.

**Inputs that show it:**
- State of shape (1, 65536, 32, 4) and state of shape (1, 4, 0, 4) both give `state extents must be positive with B,H <= 65535`.
- q of shape (1, 2, 3, 32) with 4 state heads gives `q.shape[2] must be positive and divide state.shape[1]`, without the 3 or the 4.

**Why it is a nit:** the refusals are correct, cannot be skipped and name the right operand. The F3 order's own wording (R2) asked for actual and expected shapes only in the shape-mismatch refusal, and the diff meets that. The gap is against the broader wording in this order.

**Suggested direction:** append `bcast_shape_text(state.shape)` or `bcast_shape_text(q.shape)` to each message. `tensor_cuda/tests/test_dnpf1f3_refusals.py:55-67` matches these texts exactly and would need the same change.

## Nothing to report
- **Arithmetic:** no kernel, launcher or output-allocation line changes. The only edit near the kernels is a comment.
- **Memory safety and skippable refusals:** none found.
- **Lines outside the diff made wrong by it:** none in the product files.

## Prior art
This review proposes no algorithm. The message suggestion reuses `bcast_shape_text`, already in the file at `kernels.cu:1198`.

blocking: 0, minor: 0, nit: 1
