# ENG8A-REV1: cross-model review of the ENG8-A engine round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `9ab44bb16`. You are a blind reviewer. A different model (Claude)
wrote ENG8-A, a round of TensorCUDA engine fixes:
- a device switch-and-restore guard in three packed entries;
- the thread's CUDA error slot is consumed after every engine raise;
- masked attention with non-finite V values;
- a new public `tc.causal_pv`;
- a probe temp-directory fix;
- small `gemm_apa` items.

This review is on Gemini because the round's tests use an LD_PRELOAD CUDA-runtime stand-in and fault hooks, which have
stopped Codex review seats before.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev1/` in this worktree, plus the scratch directory `/tmp/eng8arev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng8arev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 5be43944d 9ab44bb16 -- tensor_cuda scripts/eng6_probe.py
```

It spans 18 files, +1,016/−94:
- the engine sources, `core.h`, `functional.py` and `__init__.py`;
- the ENG6 probe and its test;
- the new tests `test_eng8a_stand_in.py` and `test_eng8a_gpu.py`;
- the stand-in `tests/support/eng8_fakert.c`.

**Read these:**
- The order with the lead's rulings: `orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md` (R-A1 to R-A9).
- The survey it implements: `docs/ENG8_S0_SURVEY.md`, items 2 to 7.
- The census it uses: `artifacts/eng8_s0/SLOT_CENSUS.json`.

**Do not read** (the author's reasoning): `artifacts/eng8a/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md` entry for
ENG8-A, and `logs/`.

## Questions (each with file:line and evidence)

1. **R-A1, packed entries:**
   - Do `packed_rotate`, `packed_prepare` and `packed_append` allocate and launch on the operands' device?
   - Do they restore the caller's current device on every exit path, including a raise between the switch and the
     restore and a failing restore?
   - Is the guard placed after every refusal and before any allocation or launch?
2. **R-A2, consume after report:** for every `raises_slot_kept` site in `SLOT_CENSUS.json`:
   - Is the exception built from the call's own returned status?
   - Is the slot then consumed, and then the raise made?
   - Is the message byte-identical to Build B's?
   - Name any site where the message changed, the consume was missed, or the status attributed is not the failing
     call's.
3. **R-A3, consume-only sites:**
   - Does any consume at a cleanup, pool or `empty_cache` site hide a failure the caller must see?
   - Does the `cudaFuncSetAttribute` check raise, naming the entry, before its launch?
   - Is there any new raise outside R-A3's list?
4. **R-A4, masked non-finite V:**
   - In composed SDPA with `attn_mask`, does row i exclude a non-finite `V[j]` exactly when the broadcast mask is `-inf`
     at (i, j), or j is causally masked?
   - Is a finite negative mask value treated as visible?
   - Is the call bitwise `tc.matmul` when no key is non-finite?
   - Check the native scan `_C._nonfinite_value_keys` for its index bounds and dtypes.
5. **R-A5, `tc.causal_pv`:**
   - Do its semantics match `F._causal_pv` and the blend mapping `first_query = S - Lq + row0`?
   - Does autograd flow to both `weights` and `value`?
   - Are its argument refusals made before any CUDA call?
   - Can `window`, `chunk_rows` or `first_query` take a value that produces a wrong result instead of a refusal?
6. **R-A6 and R-A9:**
   - Are the gemm_apa text items, the `static_assert` and the citations as ruled?
   - Is the routing unchanged?
   - Does `eng6_probe.py --shim-dir` confine its writes and replace the file atomically?
7. **Tests:**
   - Do the new tests check what their names say, with the stand-in's counters and slot values asserted?
   - Does any test pass trivially?
   - Is the stand-in's behaviour (`eng8_fakert.c`) faithful to the CUDA runtime calls it stands in for, for the paths
     the tests use?
8. **New defects anywhere in the diff:**
   - a wrong result;
   - an abort;
   - a race;
   - an out-of-range index;
   - a device left switched;
   - an error slot left set;
   - changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a wrong result, an abort, a race or an out-of-range access on an input a caller can pass. Name the
  producing path.
- **MAJOR:** a ruling not implemented as ruled, a reachable contract violation, or a changed message.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic and Python-level checks of `functional.py` against a NumPy reference. If
  Build E imports with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`), its module is in `tensor_cuda/build-eng8a/E/module/`;
  otherwise review by reading and say so.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8-A implements R-A1 to R-A9 as ruled without adding defects.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md`
- **Exercises:**
  - the 18-file diff;
  - the slot census;
  - optional CPU probes against Build E (sha256 `fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4`).
- **Does not cover:**
  - the staged GPU lines (lead-run in GRM's T21b block);
  - item 1 (ENG8-H, another branch);
  - the narrowing fixes (NARROW, another branch);
  - speed;
  - promotion.
- **Operand census:** the callers of each changed entry, from the package and the consumer roots:
  - `/mnt/ForgeRealm/GraftRepository/core` (grep only);
  - `/mnt/ForgeRealm/GRAPA-Native-LLM` (grep only).

  List them.
- **Baseline isolation:** the prior product is `5be43944d` (production main `6b5c257a5` plus the survey's files). The
  fix is `9ab44bb16`.
- **Required evidence:** `artifacts/eng8a_rev1/REPORT.md` and `artifacts/eng8a_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the probe commands with outputs, and the files
    you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` before the first probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree, plus the consumer roots (grep only). Single-test runs read the package, Build E's
  module and the stand-in build in TMPDIR. ENG8-A's GA8 suite run recorded no other worktree path.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The tests use an LD_PRELOAD CUDA-runtime stand-in.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng8a_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 8;
- the probe commands with exit codes;
- the files you read.
