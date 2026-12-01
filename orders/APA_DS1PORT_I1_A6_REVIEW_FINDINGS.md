# APA-DS1PORT-I1 Amendment 6: close the blind review's non-harness findings with A5 (compact timing line, two NITs), in one round (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 to 5 (A5 `3a5cb7f85`). They stand except
where this amendment replaces them. This round carries A5 and A6 together. This file is registered before the round
starts and is immutable.

YOUR WRITABLE TARGET is A5's: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. In this round, product edits are limited to A6.2 and A6.3. Edits, builds and dry runs are
AUTHORIZED. No GPU.

## Why

The blind cross-model review APA-DS1PORT-REV1 (Claude Opus; receipts `cf8f7bdaf` in the `ds1portrev` worktree,
`artifacts/ds1portrev/REPORT.md` and `findings.json`) found no product defect in the diff.
- **Already in A5:** its three BLOCKERs (DS1PR-F01 slices, F02 compact operands, F04 a test path outside the export)
  and MINOR F03 (the two-device line). F01 lists more slice sites than A5 names: `GPU.py:73`, `CAPACITY.py:23`,
  `recovery.py:32`, `replay.py:156,198,205,240` and `append_rows.py:62`. A5.1's census covers them all.
- **This amendment closes the rest:**
  - **F05 (MINOR):** the compact and pitched paths share kernels that now take runtime row strides. The compiled
    resources changed (6 of 11 kernel families: registers or stack), so `apa_eb3_resources()` and
    `apa_eb4_resources()` report different figures than Build B. Compact EB3 and EB4 timing is not measured B against P
    anywhere.
  - **F06 (NIT):** a non-packed build has no stubs for `apa_eb3_pitched` and `apa_eb4_pitched` (R9).
  - **F07 (NIT):** the DS1-era no-rows overload of `packed_append_pitched` is still registered (`bindings.cpp:3049`). It
    is the caller-writes design A4 replaced, and its branch skips the prefill overlap check
    (`packed_launcher.cuh:204-208`).

## Amendment A6

- **A6.1, compact timing (F05).** Stage timing lines for the compact `apa_eb3` and `apa_eb4` entries, Build B against
  P, at the speed gate's model geometries.
  - Scoring: the sealed estimator (ratio of arithmetic means of block ms, paired bootstrap seed 20261130, 50,000
    resamples, upper one-sided 95 % bound), with 12 blocks per cell and the arms interleaved as the speed lines are.
  - **Registered bar (the lead's):** the upper bound of P/B is at most 1.05 in every entry and geometry cell. A cell
    above it is a defect for a later round, never waived.
  - Record the changed resource figures (from the reviewer's `p3_resource_usage.out`, re-derived on your new P) as an
    intended change in `INTENDED_CHANGES` and in your CHANGELOG entry.
- **A6.2, stubs (F06).** Add the non-packed stubs for `apa_eb3_pitched` and `apa_eb4_pitched`, raising the R9 error, with
  a CPU test on a non-packed import path or its existing equivalent.
- **A6.3, the no-rows overload (F07).** Drop the DS1-era no-rows overload of `packed_append_pitched`. Adapt the refusal
  probes that called it to the rows overload, keeping the same refusal and expected message. Document storage identity as
  the overlap rule in the report. If dropping it breaks a caller outside the harness, stop and report that caller instead.
- **A6.4, rebuild and re-seal.** A6.2 and A6.3 change P, so rebuild P and its mutants as the order says. A5.7's partial
  re-seal then covers every P-arm line. List them (L118). Build B's lines with byte-identical inputs keep their seal.

## Gates

A5's gates (H1, G3, G7 and G8 CPU on the new P, G0, G6), plus:
- **A6 CPU:** the stub test passes; the adapted refusal probes give their registered refusals on the rows overload; G8
  CPU on the new P shows 0 differences against B except the intended ones listed.
- **A6.1 staging:** the timing lines are staged and dry-run to their registered exit, and H1 covers their operand
  preparation.

**Registered acceptance:** the seat's part passes when A5's gates and A6's pass. The round is accepted when the lead's
GPU re-runs give their registered exits, the A6.1 bar holds, and the lead's L160 re-run passes.

## Mechanism & scope

- **Measures:** A5's, plus compact EB3 and EB4 non-regression in time, and the two API cleanups.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1portrev/artifacts/ds1portrev/REPORT.md`
- **Exercises:** A5's, plus the timing lines, the stubs, the overload removal, the rebuilt P and the full re-seal.
- **Does not cover:** A1.2's two-device witness (not runnable on one GPU, A5.4); ENG-NARROW-RESIDUALS; promotion.
- **Operand census:** every caller of the dropped overload (grep the worktree and the consumer roots, file:line); every
  caller of the two new stubs.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B.
- **Required evidence:** A5's, plus the timing lines with dry-run exits, the stub test, the adapted probes, the caller
  census, the rebuild receipts and the re-seal list.
- **Forbidden configuration:** A5's, plus any product edit beyond A6.2 and A6.3, and a timing line that measures
  anything other than the compact entries.

## Registration checklist (order-lint)

- **L01:** as A5; record versions in `artifacts/apa_ds1port_impl/preflight_L01_A5.txt`.
- **L16:** the cheapest pass would time only one entry at one geometry. Excluded: both entries at every speed-gate
  geometry.
- **L17:** n/a (no visual or experiential output).
- **L31:** the 1.05 bar is the lead's constraint; no owner bar exists for compact non-regression.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** the repair allowance is A5's (3), shared across A5 and A6.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r6.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; the rebuild replaces the P and mutant trees.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** as A5.6, extended to the A6.1 timing lines; multi-device or large lines: none beyond A5.4's
  (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** A6.4's list.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs H1, G0's source-map match and G8's
  CPU lane on git archive of the lead's commit.
- **L162:** oracle Build B (main `7a21f68e`) for the compact entries and the sealed rulings for the pitched entries;
  adaptations: operand preparation only (A5.1 to A5.3) and A6.3's probe move to the rows overload; refusal order as
  Amendment 2, each adapted probe keeping its refusal and message.
- **All other lessons:** as answered in the order and Amendments 1 to 5, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Lean code: the CHANGELOG entry goes in your final message. Ceiling: 5 hours for A5 and A6 together.

## Done

A5's report, completed with A6: the timing lines and their dry-run exits, the stub test, the overload removal with its
caller census, the rebuild receipts, the full re-seal list, deviations, prior art and the CHANGELOG entry.
