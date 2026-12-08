# APA-DS1DEF-REV2: narrow confirm review of the F1 fixes (Claude seat; read-only; no GPU)

You are a confirm reviewer. A different model wrote this code. Under the review-loop rule, a confirm round checks the
fix diff only:
- is each finding of the prior review fixed as the lead ruled;
- does the fix diff itself add a defect (a wrong result, crash, memory-unsafe path, late refusal, changed legacy
  behaviour, or a test that does not test what it claims)?

Do not re-review the unchanged product. Do not edit anything.

## What you review

Worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def` (branch `ds1def`).
The fix diff:

```
git -C <worktree> diff f5a31c2b3 a3b0a3ac0 -- tensor_cuda/ ':!tensor_cuda/build-*'
```

It covers `apa_decode_session.py`, `ops.h`, `bindings.cpp`, `eb3.cuh`, `packed_launcher.cuh` and
`test_apa_ds1def_host.py`. Read surrounding base sources only as the diff needs them.

**Read these:**
- the prior review: `artifacts/apa_ds1def_rev1/REPORT.md`;
- the lead's rulings: `orders/APA_DS1DEF_F1_FIXES.md` (section "Where things stand" and "Fixes");
- ruling 1: `orders/APA_DS1DEF_F1_RULING1.md`.

**Do not read** (author reasoning):
- `artifacts/apa_ds1def_impl/f1/REPORT.md`, `artifacts/apa_ds1def_impl/f1/r2/REPORT.md` and any other seat
  `REPORT.md` or `LEDGER.md` under `artifacts/apa_ds1def_impl/`;
- any `CHANGELOG.md` entry for APA-DS1DEF;
- `logs/`.

**Facts measured by the lead (context, not claims to re-prove):**
- the F1 build passed all 673 registered GPU lines: SESSION/FLASH 1.063 to 1.127, upper95 at most 1.166, including
  consumer capacity (q17 at 32768, q4 at 16384);
- quality KL ratio 1.014 and 1.017;
- the GPU suite matches B and P per test ID;
- every existing sm89 function has identical SASS;
- the session test passes 96 of 96 in a plain production run;
- 18 registered mutants are killed.

## Questions (each with file:line and evidence)

1. **REV1 MAJOR-1.** Does `test_apa_ds1def_host.py` run in a plain production run with no harness library, module or
   caller-set preload? Does any test skip because a harness piece is missing?
2. **REV1 MINOR-2.** Do the tests now kill M1 to M13 from REV1's Probe 5, and witness each refusal REV1 named? Run a
   sample of those mutants yourself on a scratch copy and report the kills.
3. **REV1 MINOR-3.** Is there a positive control showing that the counter counts a real CUDA runtime call?
4. **NIT-1 and NIT-2.** Is the generation check removed or made meaningful, with nothing left dead? Is `visible_capacity`
   named for what it returns, and are all readers updated?
5. **Q-a, as ruling 1 sets it.** On `cudaErrorMemoryAllocation`, does the session allocator:
   1. clear the error;
   2. drain with a checked `cudaStreamSynchronize(0)`, raising if the drain fails;
   3. call `empty_cache()`;
   4. retry exactly once?

   Is that the same sequence as `Storage::Storage` (`kernels.cu:240-262`)? Is `kernels.cu` untouched?
6. **Q-b.** Is every session-owned asynchronous allocation freed on the device that allocated it, with the caller's
   current device restored, and is that safe if the free happens during teardown or after an exception?
7. **Q-c.** Does the session's L2 budget come from visible rows, while legacy callers' budget is unchanged? Is R2.1's
   legacy source structure of `apa_eb3_run` intact (first occurrence, first code line, refusal order,
   `if(timeline && G!=2 && G!=4)`, `NDArray arena(`, launch order)?
8. **Q-d.** Does the required `scale` keyword accept only the float32 bits `0x3db504f3`, refuse anything else before any
   CUDA call with the `ApaDecodeSession: ` prefix, and handle NaN, negative and integer inputs sensibly?
9. **New defects.** Does anything in the fix diff add a defect that REV1 did not have?

## How you may check

- Read-only everywhere. CPU-only probes against the built exports `tensor_cuda/build-ds1def/r3/P/export` (F1) and
  `tensor_cuda/build-ds1def/B/export` (base). Use `CUDA_VISIBLE_DEVICES=` (empty), with `PYTHONPATH` set to the
  export's `tensor_cuda` folder. Put scratch only under `/tmp/ds1def_rev2_*`.
- **NO GPU:** never run `forge-gpu-run` or `compute-sanitizer`, and never set `CUDA_VISIBLE_DEVICES` to a device index.
  NO git writes. NO edits outside `/tmp/ds1def_rev2_*`. NO deletes. NO subagents. Every command runs under `timeout`
  (at most 10 minutes).

## Severity

- **BLOCKING:** a wrong result, a crash or a memory-unsafe path on an input a caller can pass. Name the producing path.
- **MAJOR:** a prior finding not fixed as ruled, or a reachable contract violation added by the fix diff.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## Mechanism & scope

- **Measures:** whether F1 fixed REV1's findings as ruled without adding defects.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_F1_FIXES.md`
- **Exercises:** the F1 fix diff and CPU probes against the F1 and base exports.
- **Does not cover:** the unchanged product, already reviewed by REV1; the GPU harness scripts; GPU behaviour except by
  reading; consumers; promotion.
- **Operand census:** callers of each changed native function (`grep -rn "apa_session_\|_session_\|apa_eb3_run"
  tensor_cuda/src tensor_cuda/tensor_cuda tensor_cuda/include`). List them.
- **Baseline isolation:** the prior product is `f5a31c2b3`, the fix is `a3b0a3ac0`, and B is main `6010c96e`.
- **Required evidence:** your final message: findings by severity with file:line, producing path and evidence; an answer
  per question; the probe commands with outputs; and the files you read.
- **Forbidden configuration:** GPU use, edits, git writes, deletes, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L59:** the registration is this file's commit; the start record is the lead's Agent dispatch.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L114:** big jobs none: CPU probes stay under 1 GB; none needs systemd.
- **All other lessons:** n/a (no gates, no writes, no staged commands).

## Done

Your final message is the report, findings first. Agent seats cannot write report files, so the lead files it
verbatim.
