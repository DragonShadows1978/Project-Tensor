# ENG6-F1: fix the review findings: K = 0 keeps production's int4 results, the index check moves into the gather and scatter kernels, overflow-safe extents, a coherent free-stats snapshot, and stricter G3 rules (Claude; CPU; GPU lines staged)

Follows: ENG6 (`505035a2f`, product `f61f1a8ba`), Amendment 1 (`d4664500c`, `843f9724f`), and the blind review
ENG6-REV1 (`2a1f2d507`) with its resume (`2fb710404`). Read the ENG6 order and Amendment 1 in full first. Their rules,
gates and machine rules hold unless this order replaces them. This file is registered before the round starts and is
immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`, the ENG6
order's writable set, unchanged. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

The Codex review was stopped twice by its provider's filter. It still left ten findings, and its second run confirmed
F05, F09 and F10 from the code. Read them in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev/artifacts/eng6rev/findings.json`
and `findings_r2.json`, and the lead's rulings in that worktree's `orders/ENG6_REV1_A1_RESUME.md`. This round fixes
everything the rulings keep open. A cross-model review of the fixed tree follows.

## Lead rulings (binding)

- **F01, K = 0 on the int4 entries: R1 controls.** This supersedes Q2 for these entries.
  - `int4_dequant` with K = 0 returns production's result (an empty `[N, 0]`).
  - The two-stage `int4_linear` with K = 0 returns production's zero-filled `[M, N]`, bitwise.
  - `int4_linear_fused` with K = 0 returns the same zero-filled `[M, N]` as the two-stage entry; today it returns an
    unwritten output (INT4-K0-UNWRITTEN).
  - Every other Q1 clause stands.
- **F02 and F03:** intended changes. List each case in `INTENDED_CHANGES_F1.json` with its ruling: rank-3 views of
  `packed` or `scales`, a flat `zeros`, an empty non-int64 index, and an out-of-range index with row = 0. No code
  change.
- **F05, the free-stats snapshot.** `_storage_free_stats` returns a coherent pair: the count and the last error name
  come from one synchronized state. "Last" means the last failure to publish. The destructor still never throws.
- **F09, overflow-safe extents.** The embedding `row` and the MXFP4 leading-dimension products use a zero-first,
  overflow-checked product (as `numel_of` does). No admitted shape, including zero-element views with huge extents,
  reaches signed overflow.
- **F10 and E2/E3, the check moves into the kernels.**
  - The forward gather and the backward scatter-add each check every index they read, at the read: `0 <= i < V`.
  - An out-of-range index is never used to address memory. Its row is not read or written. The kernel records the
    first offending flat position and its value, as the check kernel does now (`atomicMin` on the position).
  - After the kernel, one 8-byte readback (the existing one) tells the host whether to refuse. The refusal message is
    unchanged. The output or gradient buffer of a refused call is discarded.
  - The separate check kernel goes.
  - Accepted results stay bitwise equal to Build B (R1).
  - The index storage is read once per element, and that value is both checked and used. So a write between check and
    use cannot defeat the check.
  - E1's metadata refusals and the V = 0 rule are unchanged.
- **F07, stricter G3 rules.** Make the G3 verdicts check what their names claim, as F07 says:
  - every trap-setup step's result;
  - the specific sticky launch failure at sync, in the free diagnostic and on both later calls;
  - a real non-sticky injection (no fallback that reports an error code without going through the last-error slot);
  - in Build E, the later entry returns its expected value;
  - in Build B, the later entry reports the injected error under its own name.
  Extend the verdict self-test to cover each tightened rule.
- **F08, test gaps.** The empty-result tests assert the output dtype. A precomputed-rows path (`ENG6_E_RECORD`) is
  bound to the expected module sha256, or removed. The host-guard part of F08 is F04 (out of scope).
- **F04 (no host-operand guard)** stays out of scope (HOST-COMPUTE-HMM). **F06** is not a finding.

## Gates

- **G1 (CPU):** the ENG6 G1 rows, updated for F01, plus:
  - one row per F01 entry on host tensors, up to the first CUDA need;
  - F09 rows with zero-element views of huge extents: each returns the empty result, and the overflow-checked helper is
    exercised;
  - F05's snapshot through its entry.
- **G2 (GPU line, staged):** ENG6's G2 shapes, plus K = 0 for all three int4 entries. Build E is bitwise equal to
  Build B everywhere, except fused K = 0, which equals the two-stage K = 0 result.
- **G3 (GPU lines, staged):** the `g3r` rows under the tightened F07 rules, plus:
  - an index edited in place between the forward and the backward (Amendment 1's route) is refused by the backward;
  - for each forward and backward refusal, the guard allocations around `weight` and the gradient are unchanged.
  New line IDs `g3f_*`, one per build and mutant.
- **G4 (CPU, and GPU lines staged):** production's suite per test ID, Build B against the new Build E. Outcomes match
  except the intended changes in `INTENDED_CHANGES.json` and `INTENDED_CHANGES_F1.json`.
- **G5, mutants** (registered in `MUTANTS.json` before they run; append, never rewrite):
  - `m10_fused_k0_unwritten`: the fused K = 0 fix is reverted (G2);
  - `m11_gather_unchecked`: the gather kernel's per-read check is removed (G3);
  - `m12_scatter_unchecked`: the scatter kernel's per-read check is removed (G3);
  - `m13_extent_product_unchecked`: F09's checked product is replaced by a plain multiply. Name the check that kills it
    (for example a build with `-fsanitize=signed-integer-overflow` on the CPU path). If none can, report it RED with the
    reason.
  - Re-run m05, m06, m07 and m09 where the new code changes their sites; say which apply.
- **G7 (GPU line, staged):** ENG6's G7 timing on Build B and the new Build E at the same shapes. Report the added time
  per call next to ENG6's 35-47 µs.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when G1, G4's CPU half, the CPU-killable mutants and G6 pass, and G2,
G3, G4's GPU half, G7 and the GPU mutants are staged and dry-run clean. The round is accepted when the lead's GPU lines
pass. Then the cross-model review of the fixed tree.

## Mechanism & scope

- **Measures:** whether ENG6's review findings are fixed under the rulings above, with accepted results unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev/artifacts/eng6rev/findings.json`
- **Exercises:** the int4 entries at K = 0; the embedding forward and backward kernels; the extent products; the
  free-stats state; the G3 harness and verdict code; the tests.
- **Does not cover:** F04 (the host-operand guard); other entries' operand checks; promotion.
- **Required evidence:** the gates' receipts under `artifacts/eng6/` named `_F1`; `INTENDED_CHANGES_F1.json`; the
  mutant rows; the staged GPU lines with dry-run exits; the report.
- **Operand census:** every call site of the embedding gather and scatter kernels, the int4 entries' K = 0 paths, and
  every new use of the checked product. List them with file:line.
- **Baseline isolation:** Build B (production main `7a21f68e`) is the reference for R1. ENG6's Build E is not a
  reference.
- **Forbidden configuration:** a knob that turns any check off; a refusal of an input Build B serves correctly (except
  the listed intended changes); a second readback per call; addressing memory with an unchecked index.

## Registration checklist (order-lint)

- **L01:** instruments as the ENG6 order; record versions in `artifacts/eng6/preflight_L01_F1.txt`.
- **L16:** the cheapest pass would keep the check kernel and add a second check in the gather. Excluded: the ruling
  removes the separate check kernel and forbids a second readback; m11 and m12 must be killed.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat (Opus 5.5, high, Agent tool). The cross-model review of the fixed tree follows.
- **L41 / L47:** the mutants' expected failures come from this order, written before they run.
- **L48:** every GPU line runs as written from the worktree root through the real `forge-gpu-run`; dry run once each.
- **L56:** the repair allowance is 3.
- **L59:** the registration is this order's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; builds and jobs over 1 GB in their own `MemoryMax=12G` scope, started with `MemAvailable` at or
  above 12 GB.
- **L118:** list every gate, line and test that reads the changed kernels, the step and verdict scripts, or the intended
  change lists, and say whether each is re-run.
- **L127:** Claude seat: the final message is the report; the lead files it as `artifacts/eng6/REPORT_F1.md`.
- **All other lessons:** as answered in the ENG6 order, unchanged.

## Rules

As the ENG6 order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git
writes. NO subagents. No background waits. No deletes. No GPU. RED honesty. Lean code: no explanatory comments; the CHANGELOG entry goes in your
final message. Prior Art Directive applies. Ceiling: 6 hours.

## Done

Your final message is the report: each ruling's change with file:line, the gate receipts, the mutant table, the staged
GPU lines with dry-run exits, the census, deviations, prior art, and the CHANGELOG entry.
