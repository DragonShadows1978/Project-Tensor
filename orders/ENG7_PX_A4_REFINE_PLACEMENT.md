# ENG7-PX Amendment 4: make A05's refined scores independent of pair placement with an engine refine kernel, bound the refine work by the selected total, and close the review's NITs (Codex; no GPU)

Amends: `orders/ENG7_PX_CAUSAL_FIXES.md` (`24ff6e6cc`) and Amendments 1 to 3 (`423ec3b5f`, `cd9b1b66c`, `40bf6d192`).
They stand except where this amendment replaces them. This file is registered before the round resumes and is
immutable.

YOUR WRITABLE TARGET is the order's writable set in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px`. In this round, product edits
are limited to `tensor_cuda/src/gemm_apa.cu` (and a header it needs), the stale text in
`tensor_cuda/tensor_cuda/__init__.py:1314-1318`, and `artifacts/eng7/INTENDED_CHANGES.json`. Round outputs go under
`artifacts/eng7/r4/`. Scratch `/tmp/eng7_scratch/`. Edits, builds and dry runs are AUTHORIZED. No GPU.

## Why

The blind cross-model review ENG7-PX-REV1 (Claude Opus 5.5; receipts `0a2223cb6` in the `eng7rev` worktree,
`artifacts/eng7rev/REPORT.md` and `findings.json`) found the five fixes as ruled. Two findings hung on one question:
- **F01 (MAJOR):** below the cap, A05's bitwise equality to Build B assumes the refine GEMM's per-pair result does not
  depend on the batch count. Build B launches `n = old capacity`; P launches `n = min(chunk_valid, 262144, budget)`
  (`gemm_apa.cu:448-456`).
- **F02 (MINOR):** slices are laid out in flattened `(b*H+h)*L+i` order, so selections at later query positions move an
  earlier row's pairs to other batch indices and launches (host replay: a target row's pairs move from one launch into
  two when a later key's demand rises).

The lead ran the staged witness `eng7rev-cublas-n` (the refine call form through cuBLAS 12.6.4 on the RTX 4070 SUPER).
It reads **N_DEPENDENT**:
- per-pair FP32 bits change with the batch count (n = 257, 7 and 1 differ at D = 64, 96 and 128; n = 131072 or 65536
  differ by one pair at D = 96 and 128);
- they also change with the batch index: 2 to 4 pairs differ after rotating the pairs;
- a repeat at the same n is bitwise equal.

So F01 and F02 are blockers. Padding every launch to one n would not close F02, because the batch index matters too.
An earlier row's refined score must not depend on any other row's selections.

**Ruling change (lead's own constraint).** A05's ruling said results below the cap stay bitwise equal to Build B. Build
B's refined values are themselves placement-dependent: B places pairs by arrival order through one atomic cursor, and
cuBLAS's result depends on the index. So Build B is not a bitwise oracle for refined pair values. The causal rule wins.
Refined values are judged against a fixed-order host reference and an accuracy bar. Everything else keeps the order's
oracle.

## Amendment A4

- **A4.1, the refine kernel (F01, F02).** Replace the sparse path's gather, cuBLAS batched GEMM and scatter
  (`refine_pairs`, `gemm_apa.cu:448-490`) with an engine kernel:
  - It computes each selected pair's scaled dot product of its BF16 Q and K rows in FP32.
  - The summation order is a function of D alone. No pair's result may depend on its slot index, on the count of
    pairs or on any other pair.
  - Scale is applied in one fixed place. Write the exact order in your CHANGELOG entry.
  - The kernel may read Q and K through the pair indices directly. A gather buffer is optional.
  - Every selected pair is refined, as now.
  - The dense branch (`compact_pairs_bounded` with its dense GEMM) is out of scope unless your census shows a
    placement dependence there; if it does, stop and report it.
- **A4.2, bound the work (F03).** Refine work must scale with the selected total, not with `chunk_valid`: no launches
  of padding past it. Keep the one host sync the path already has, or add none.
- **A4.3, NITs, one fix each:**
  - F06: correct the stale text at `gemm_apa.cu:825-826`, `:348-350` and `__init__.py:1314-1318`.
  - F07: add the missing barrier in `scale_stats_count` (`gemm_apa.cu:308-309`).
  - F08: list A01's opt-in fused-route eligibility (`TC_FUSED_SDPA_NONCAUSAL=1`) in `INTENDED_CHANGES.json`.
  - F09 is optional and not required.
- **A4.4, intended changes.** Before any after-run, add to `INTENDED_CHANGES.json`: refined pair values may differ
  from Build B's in low bits (fixed-order sum instead of cuBLAS), and so may SB2 outputs at rows with a refined pair.
  Name the witnesses W2 and W3 and the G2 bar below.

## Gates

The order's G1, G4 (CPU and staged GPU), G5 and G6 on the new P, plus:
- **W1, placement invariance (staged GPU, the acceptance test for F01 and F02).** Two parts, each at D = 64, 96 and
  128:
  - **Engine-path part.** At the real SB2 entry, a target row's refined scores (or, if no entry exposes them, its output
    row) must be bitwise unchanged when other rows' selection counts change. Vary later rows in the same head, rows in
    other heads, and a straddling case like the review's host replay. Use the review's scenario
    (`artifacts/eng7rev/probes/a05_host_replay.py`) as the template.
  - **Kernel part.** The same pairs at batch counts 1, 7, 257, 65536, 131072 and 262144, and under rotation, must give
    bitwise-equal values (the review's `cublas_n_invariance.py` design applied to the new kernel).
  - The kernel part may use a test-only extension compiled from the product source outside the product package, as
    the DS1 port's refusal-metadata module does.
- **W2, reference (staged GPU).** On the review witness's pairs (seed 20261201, 262,144 pairs per D), the kernel's
  values are bitwise equal to a host reference that runs the same fixed order in FP32.
- **W3, accuracy (staged GPU; the lead's bar).**
  - On the same pairs, the kernel's maximum absolute error against the FP64 dot product of the same BF16 inputs (times
    scale) is at most 2 times cuBLAS's, measured in the same line with the review's call form, at each D.
  - Report the mean absolute error for both.
- **G2 for sparse GEMM APA below the cap (re-registered, the lead's bar).** P against Build B. Every output element
  satisfies |P − B| ≤ max(1 unit in the last place of the output dtype, 2^-16 · max(1, |B|)). Any element that differs
  at all must lie in a row with at least one refined pair. All other G2 routes stay bitwise.
- **GW:** every PX1 line on a sparse GEMM APA route keeps its registered reading on the new P. The A05 lines give
  NO_CONTENT_DIFFERENCE.
- **G5 additions:**
  - **M05R:** a refine kernel whose summation order depends on the slot index must fail W1.
  - **M05:** reverting A05 must still turn the A05 GW lines back to BLOCKER.
- **Cost (reported, no bar):** SB2 timing B against P on PX1's shapes and at the review's zthr 2 and 3 cases.
- **Re-stage:** every line whose route includes the sparse GEMM APA path, G4's suites, the mutants and W1 to W3. List
  them (L118). Dry-run each once.

**Registered acceptance:** your part passes when G1, G4 CPU and G6 pass, the mutants are built and staged, and every
re-staged line dry-runs to its registered exit. The round is accepted when the lead's W1 to W3, G2, GW, G4 GPU and
mutant lines pass and the lead's L160 re-run passes. Then a narrow confirm review of this diff only.

## Mechanism & scope

- **Measures:** whether A05's refined scores are independent of pair placement and of other rows, at refine accuracy
  no worse than 2 times cuBLAS's, with the review's NITs closed.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7rev/artifacts/eng7rev/REPORT.md`
- **Exercises:** the sparse refine path, the new kernel, its host reference, W1 to W3, G2's sparse lines, GW's sparse
  lines, M05 and M05R, G1, G4 and the cost lines.
- **Does not cover:** F04 (causality passed through `attn_mask`, a consumer path outside A2.1) and F05 (blend followed
  by a consumer's matmul); both are registered successors. Also out of scope: the dense refine branch (unless its
  census shows a placement dependence), F09, and everything the order excludes.
- **Operand census:** every caller of `refine_pairs`, `compact_row_keys`, `count_refinements` and `scale_stats_count`
  (grep, file:line).
- **Baseline isolation:** as the order: Build B is ENG6 at `be1ef7b55`.
- **Required evidence:** the patch and its sha256, the rebuilt P and mutant receipts, the kernel's order and host
  reference, W1 to W3 staged with dry-run exits, the updated `INTENDED_CHANGES.json`, G1 and G4 CPU receipts, the
  re-stage list, and the report.
- **Forbidden configuration:** cuBLAS or any library call for the sparse refine; a summation order that depends on
  anything but D; a knob that restores the old path; a change to the selection predicate, the thresholds or the
  dense branch; everything the order forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would keep cuBLAS and pad every launch to one n. Excluded: W1 rotates pairs across batch
  indices. A kernel that skipped refinement would be placement-invariant but fails W3 and G2.
- **L17:** n/a (no visual or experiential output).
- **L41:** M05R's expected failure (W1) and M05's (the A05 GW lines) come from this amendment and the order.
- **L55:** n/a for the refine values (they change by design and are judged by W2, W3 and the G2 bar); other routes keep
  the order's answer.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r5.log`.
- **L67:** NVMe floor 20 GB with a wait (L164), `/tmp` 20 GB stop; the rebuild replaces P and the mutant trees under
  `tensor_cuda/build-eng7/`.
- **L74:** filter risk none: a deterministic dot-product kernel judged by differential witnesses, with no fault
  injection and no memory-safety probe.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** as Amendment 3's H1; extend it to W1 to W3's operand preparation and the test-only extension's
  import. Multi-device or large lines: none (1 GPU, 12 GiB).
- **L82:** product writes are `gemm_apa.cu` (and a header it needs) and the named `__init__.py` lines; grep your diff for
  any other product path before reporting.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** every line on the sparse GEMM APA route, G4's suites and the mutants re-stage; list them with their folders.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G1, G4 CPU and W2's host reference
  on git archive of the lead's commit.
- **L162:** oracle: Build B for every route except refined values, which follow W2's host reference and W3's bar;
  adaptations: the refine path only; refusal order unchanged.
- **All other lessons:** as answered in the order and Amendments 1 to 3, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Lean code: the CHANGELOG entry goes in your final message. Prior Art Directive (known: batch-invariant kernels, He and
Thinking Machines Lab 2025; NVIDIA cuBLAS "Results reproducibility"; unverified, lead to check). Read the order,
Amendments 1 to 3, your round-3 and A3 reports, and the review's report and findings first. **Wall:** 4 hours.

## Done

The order's report completed for A4: the kernel and its summation order with file:line, the host reference, W1 to W3
staged with dry-run exits, M05R, the G2 bar's registration, G1 and G4 CPU on the new P, the re-stage list with dry-run
exits, the cost lines, the F03 and NIT changes, the census, deviations, prior art and the CHANGELOG entry.
