# APA-MX7B-REV2: blind cross-model review of the fast APA store's unreviewed parts (Claude seat; read-only; no GPU)

**Dispatched 2026-12-14** from branch `s0-1214`. You are a blind reviewer. A different model (Codex) wrote this code.
Two parts of the fast APA store have never had a cross-model review, and MX7PORT S0 (`docs/MX7PORT_S0_SURVEY.md` in
this worktree, section "Open lab items") lists both as blocking a port:

- **Part A, a confirm review of F1's fix diff.** Is each finding of the prior review (MX7B-REV1) fixed as the lead
  ruled, and does the fix diff itself add a defect?
- **Part B, a full review of the five MX6 files** the store builds on (the table check, codecs and `Tables`), which
  REV1 did not cover.

Do not edit anything in the product.

## What you review

The store's worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_mx7bf1`
(branch `apa-mx7bf1` at `9c0a46d2c`). Read it in place.

**Part A, the fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa diff 7bbf02df0 9c0a46d2c -- tensor_cuda/ ':!tensor_cuda/build-*'
```

Seven files: `src/apa_fable2/binding.inc`, `fable2.cu`, `mutation.inc`, `refusal_mutation.inc`,
`tensor_cuda/apa_fable2.py`, `tests/test_apa_fable2_budget.py`, `tests/test_apa_fable2_cpu.py`. Read surrounding
sources only as the diff needs them.

**Part B, the MX6 files at `9c0a46d2c`:** `tensor_cuda/src/apa_fable/binding.inc`, `fable.cu`, `fable.cuh`, and
`tensor_cuda/tensor_cuda/apa_fable.py`, plus the parts of `fable2` that call into them. MX7PORT S0 counts five MX6
files; list the fifth if you find one, or say there are four.

**Read these:**
- the prior review: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_mx7rev/artifacts/apa_mx7rev/REPORT.md`
  and its `findings.json`, and the lead's F01 ruling `LEAD_RULING_F01.md` in the same folder;
- the lead's fix rulings: `orders/APA_MX7B_F1_REVIEW_FIXES.md` in the store's worktree (and its amendments
  `APA_MX7B_F1_A1_RESUME.md`, `APA_MX7B_F1_A2_CLAUDE_FINISH.md`, `APA_MX7B_F1_A3_G4_WINDOW.md` for what changed);
- the store's design: `artifacts/apa_mx7b/DESIGN_B.md` and `artifacts/apa_mx7d/DESIGN.md` in the store's worktree;
- the owner's APA definition: every key is kept; the top-scoring keys at full precision, the bulk tail quantized in
  storage; a uniform read of all keys at one precision is not APA (`docs/APA.md` in this worktree for context).

**Do not read** (author reasoning):
- any seat `REPORT*.md` or `LEDGER.md` under `artifacts/apa_mx7b/`, `artifacts/apa_mx7bf1/`, `artifacts/apa_mx6*/`
  or `artifacts/apa_mx7/` (the design documents named above are allowed);
- any `CHANGELOG.md` entry for MX6 or MX7;
- `logs/`;
- `docs/MX7PORT_S0_SURVEY.md` beyond its "Open lab items" section (it was written by a Claude seat; keep your review
  independent of its conclusions).

**Facts measured by the lead (context, not claims to re-prove):**
- REV1's blocker F01 (a missing barrier in `reduce_heads`) was confirmed on device by racecheck, and F1's fix ran clean
  under racecheck at G=2 and G=4, with the control showing the hazard (`apa-mx7bf1` R4 receipts);
- F1's GPU round passed speed against flash on 1.7B 8K, 1.7B 32K and 4B 24K for the budget policy; its determinism
  gate is RED on clock fields only.

## Questions (each with file:line and evidence)

1. **Each REV1 finding** (F01 to F10, by REV1's numbering): fixed as the lead's F1 order ruled, fixed differently, or
   open? Quote the ruling and the fixing lines.
2. **New defects in the fix diff:** a wrong result, crash, race, out-of-bounds access, late refusal, changed behaviour
   outside the ruling, or a test that does not test what it claims.
3. **MX6 table check (`apa_mx6_admit`):** does it refuse every table that is not the pinned one, before any device
   work, and can a caller reach the codecs with an unchecked table?
4. **MX6 codecs:** for every shape and value class a caller can pass (including non-finite K or V, zero norms, extreme
   scales, the smallest and largest admitted shapes), does encode then decode stay within the design's stated bounds,
   and is every index in range? Name any producing path to an out-of-bounds read or write.
5. **Device and memory contracts across both parts:** current-device handling, allocation failures, teardown on an
   exception, the CUDA status check after each call, and host/device pointer mixing.
6. **Store fidelity:** does any decide, select or read stage use a value that is not a stored, counted field of the
   key's tier (for example exact K of a key already demoted to cold)? The house rule since MX5: every operand such a
   stage uses must be stored and counted.
7. **Default policy:** what does the code select when the caller gives no policy, and where?

## How you may check

- Read-only everywhere. CPU-only probes (refusal paths, codec round trips in Python, host arithmetic) against the built
  export under the store's worktree `tensor_cuda/build-mx7bf1-r3/` if it loads with the GPU hidden; otherwise by
  reading. Use `CUDA_VISIBLE_DEVICES=99`, with `PYTHONPATH` set to that export's package folder. Put scratch only under
  `/tmp/mx7brev2_*`, and point `TMPDIR` there.
- You may write your structured findings to `artifacts/mx7brev2/findings.json` in this worktree
  (`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`). Nothing else in any
  worktree.
- **NO GPU:** never run `forge-gpu-run` or `compute-sanitizer`, and never set `CUDA_VISIBLE_DEVICES` to a real device
  index or unset it. NO git writes. NO deletes. NO subagents. Every command runs under `timeout` (at most 10 minutes)
  and `nice -n 19`.
- Two other seats work in this worktree, writing only `docs/ENG8_S0_SURVEY.md`, `artifacts/eng8_s0/`,
  `tensor_cuda/build-eng8s0/`, `docs/NARROW_S0_SURVEY.md`, `artifacts/narrow_s0/` and `tensor_cuda/build-narrows0/`.
  Never touch those paths.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Severity

- **BLOCKING:** a wrong result, a crash, a race or a memory-unsafe path on an input a caller can pass. Name the
  producing path.
- **MAJOR:** a prior finding not fixed as ruled, a reachable contract violation, or a store-fidelity breach.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## Mechanism & scope

- **Measures:** whether F1 fixed REV1's findings as ruled without adding defects, and whether the MX6 parts the store
  uses are correct and memory-safe.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_mx7bf1/orders/APA_MX7B_F1_REVIEW_FIXES.md`
- **Exercises:** the F1 fix diff, the MX6 files, and CPU probes against the F1 export.
- **Does not cover:** the parts of `fable2` REV1 already reviewed and F1 did not change; the GPU harness scripts; GPU
  behaviour except by reading; speed; model-level quality; the port; promotion.
- **Operand census:** callers of each changed or reviewed native function
  (`grep -rn "apa_mx6_\|fable2_\|Fable2\|FableStore" tensor_cuda/src tensor_cuda/tensor_cuda tensor_cuda/tests` in the
  store's worktree). List them.
- **Baseline isolation:** the prior product is `7bbf02df0`, the fix is `9c0a46d2c`.
- **Required evidence:** your final message: findings by severity with file:line, producing path and evidence; an
  answer per question; the probe commands with outputs; and the files you read.
- **Forbidden configuration:** GPU use, edits outside the two named write paths, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` in the store's worktree before the first
  probe; guard: no probe imports a file with a hit; compute-sanitizer never run.
- **L59:** the registration is this file's commit; the start record is the lead's Agent dispatch.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L114:** big jobs none: CPU probes stay under 1 GB; none needs systemd.
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/mx7brev2/REPORT.md`.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Your final message is the report, findings first, then the answer to each question, the probe commands with outputs,
and the files you read. The lead files it verbatim.
