# APA-DS1DEF-REV1: blind cross-model review of the ApaDecodeSession product (Claude seat; read-only; no GPU)

You are a blind reviewer. A different model wrote this code. Find real defects in the product: wrong results,
crashes, memory-unsafe paths, refusals that come too late, legacy behaviour that changed, and tests that do not test
what they claim. Do not edit anything.

## What you review

The product is the diff between production main `6010c96e` (Build B) and round 2's product commit `f5a31c2b3` on
branch `ds1def`, in the worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`:

```
git -C <worktree> diff 6010c96e f5a31c2b3 -- tensor_cuda/ ':!tensor_cuda/build-*'
```

Seven files:
- `tensor_cuda/tensor_cuda/apa_decode_session.py` (new);
- `tensor_cuda/tensor_cuda/__init__.py`;
- `tensor_cuda/include/tc/ops.h`;
- `tensor_cuda/src/bindings.cpp`;
- `tensor_cuda/src/apa_spo/eb3.cuh`;
- `tensor_cuda/src/apa_spo/packed_launcher.cuh`;
- `tensor_cuda/tests/test_apa_ds1def_host.py` (new).

Read the surrounding base sources as needed: the rest of `tensor_cuda/src/apa_spo/`, `tensor_cuda/src/`, and
`tensor_cuda/tensor_cuda/`.

**The specification (read these):**
- `orders/APA_DS1DEF_I1_SESSION.md`: sections "Lead rulings (binding)", "Work and gates" and "Mechanism & scope";
- `orders/APA_DS1DEF_I1_R2_LEGACY_SOURCE.md`: rulings R2.1 to R2.6;
- `artifacts/apa_ds1def/DESIGN.md` and `artifacts/apa_ds1def/REGISTRATION_DRAFT.md`.

**Do not read** (author reasoning, kept from you on purpose):
- `artifacts/apa_ds1def_impl/REPORT.md`;
- `artifacts/apa_ds1def_impl/r2/REPORT.md`;
- any `CHANGELOG.md` entry for APA-DS1DEF;
- the seat logs under `logs/`.

**Facts measured by the lead (context, not claims to re-prove):**
- the GPU run passed all 625 registered lines;
- session decode is bitwise equal to compact EB3 on the registered cases;
- every existing sm89 function has identical SASS between B and P (839 of 839);
- the production suites show identical per-test outcomes on B and P, on CPU and GPU.

A defect can still exist outside what those cases exercised. That is what you are looking for.

## Questions to answer (each with file:line and evidence)

1. **Legacy unchanged.** Does the trailing runtime selector added to `apa_eb3_run` leave every existing caller's
   behaviour, refusals and environment checks exactly as before? Can any legacy or Python caller reach the session
   path or set the selector?
2. **Refusal order.** Does every session refusal (shape, dtype, profile, capacity, device, lifecycle) happen before any
   CUDA call, except one `cudaGetDevice` query before the current-device refusal (R2.6)? Does every message start with
   `ApaDecodeSession: `?
3. **Memory safety.** Check bounds on `seed_prefill` and `append` against `capacity`, `v_capacity` and
   `packed_capacity`; integer overflow in size and offset arithmetic; stride and contiguity assumptions; aliasing
   between caller tensors and session-owned buffers; reads of rows past the valid length.
4. **No hidden copy.** Does `decode` read K and V in place from the session-owned capacity? Look for slices, views,
   `.contiguous()`, dtype casts or Python-side concatenation that would copy the prefix per token.
5. **Bitwise contract.** Is there any input in the admitted profile where the session's result could differ from
   compact EB3, for example capacity padding or stale rows entering a reduction, or a different launch geometry?
6. **Lifecycle.** What happens on decode before seed, a second seed, append past capacity, use after an exception
   mid-append (partial state), a device or stream change between calls, and object teardown?
7. **Admission.** Is the admitted profile enforced exactly (BF16; D = VD = 128; GQA with H/KVH from 2 to 8; L = 1; EB3
   variant 0; row carry; delta 8.1), and are other profiles refused? Does the session need no experimental switch,
   while enabling nothing else in the SP family?
8. **Bindings.** Check the argument checks in `bindings.cpp` (null or undefined tensors, device, dtype, rank), how
   exceptions map, and GIL handling.
9. **Tests.** Does each test in `test_apa_ds1def_host.py` fail on a plausible broken implementation? Name any test that
   is vacuous.

## How you may check

- Read-only everywhere. You may run CPU-only probes against the built P export
  `tensor_cuda/build-ds1def/r2/P/export` and the B export `tensor_cuda/build-ds1def/B/export`. Use
  `CUDA_VISIBLE_DEVICES=` (empty) and `PYTHONPATH` set to the export's `tensor_cuda` folder. Put scratch only under
  `/tmp/ds1def_rev1_*`.
- Prefer a probe over an argument when a claim is checkable on CPU, and quote its command and output.
- **NO GPU:** never run `forge-gpu-run` or `compute-sanitizer`, and never set `CUDA_VISIBLE_DEVICES` to a device index.
  NO git writes. NO edits to any file outside `/tmp/ds1def_rev1_*`. NO deletes. NO subagents. Every command runs
  under `timeout` (at most 10 minutes).

## Severity

- **BLOCKING:** a wrong result, a crash or a memory-unsafe path on an input a caller can pass. Name the producing path
  (call sequence and inputs).
- **MAJOR:** a contract violation that is reachable, or a test whose failure would hide a BLOCKING defect.
- **MINOR:** a real defect with limited reach, or a refusal message or order slip.
- **NIT:** style or lean-code issues (comments that explain why, docstrings longer than one line).

A finding without a producing path or failure scenario is a question, not a finding; list questions separately.

## Mechanism & scope

- **Measures:** whether the session product has defects that the registered gates did not exercise.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/artifacts/apa_ds1def/DESIGN.md`
- **Exercises:** the seven product files and their base-source context; CPU probes against the B and P exports.
- **Does not cover:**
  - the GPU harness scripts under `scripts/apa_ds1def_*` (harness items are tracked by the lead);
  - GPU behaviour, except by reading;
  - any consumer, adapter or loader;
  - promotion.
- **Operand census:** the callers of `apa_eb3_run` and of the new session native call. Find them with
  `grep -rn "apa_eb3_run\|apa_decode_session" tensor_cuda/src tensor_cuda/tensor_cuda tensor_cuda/include` and list
  them.
- **Baseline isolation:** B is main `6010c96e`; P is `f5a31c2b3`. The builds in the worktree match those commits.
- **Required evidence:** your final message: findings by severity with file:line, producing path and evidence; questions;
  the probe commands with outputs; and the list of files you read.
- **Forbidden configuration:** GPU use, edits, git writes, deletes, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L59:** the registration is this file's commit; the start record is the lead's Agent dispatch.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L114:** big jobs none: CPU probes stay under 1 GB; none needs systemd.
- **All other lessons:** n/a (no gates, no writes, no staged commands).

## Done

Your final message is the report. Agent seats cannot write report files, so the lead files it verbatim. Put the
findings first.
