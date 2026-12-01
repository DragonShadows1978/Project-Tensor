# ENG6-F2: fix the Gemini review's findings, check extents before narrowing, and remove the per-call record allocation from the embedding check (Claude; CPU; GPU lines staged)

Follows: ENG6-F1 (`211c8d8fd`) and its Amendment 1 (`d9dd478d0`), and the blind cross-model review ENG6-REV2 (Gemini;
`3610125e5`, receipts `d02dffcc5`). Read the ENG6 order, the F1 order and its Amendment 1 in full first. Their rulings,
gates and machine rules hold unless this order replaces them. This file is registered before the round starts and is
immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`, the ENG6
order's writable set, unchanged. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

The review (`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev2/artifacts/eng6rev2/REPORT.md`
and `findings.json`, with probes under `probes/`) found 0 blocking defects and four others. It also answered the cost
question. The per-call readback is required by E2. But with pooling off (the default), every embedding call also does a
raw `cudaMalloc`, a `cudaMemsetAsync` and a synchronizing `cudaFree` for its 32-byte record. That is likely most of
the measured 35-47 µs. This round fixes the findings and removes that per-call allocation.

## Lead rulings (binding)

- **A0, start from the final F1 tree.** Apply `artifacts/eng6/source_F1A1.diff` to the worktree first (`git apply`;
  no git writes). The F1 GPU lines have finished, so the worktree may change now.
- **ENG6R2-F01, narrowing before arithmetic.** `gated_delta_step` (kernels.cu, about :9408-9419) checks
  `q.shape[1] == 0` and every extent it narrows to `int` against `INT_MAX`, in `int64_t`, before any narrowing. It
  takes the modulo in `int64_t`. Then **extend Z1** to this pattern:
  - census every host-side narrowing of an operand extent, or a value computed from one, to a 32-bit type that feeds a
    division, a modulo or a launch dimension, in `tensor_cuda/src/*.cu` and `*.cpp`;
  - class each site as `guarded`, `cannot_overflow` or `defect`, as Z1 did;
  - fix every defect by refusing before the narrowing, naming the entry and operand.
  Inputs production serves correctly stay unchanged (R1). An input that narrowed to a wrong value may change to a
  refusal; list each in `INTENDED_CHANGES_F2.json`.
- **ENG6R2-F02, checked products.** Replace `K = 2 * packed.shape[1]` in the int4 validator (and wherever its callers
  recompute it), `K = G * 32` in the mxfp4 launch, and the mxfp4 expert offset products with overflow-checked products.
  On overflow, refuse naming the entry and operand. Census every other `shape[i] * constant` or `shape[i] * shape[j]`
  product in the files ENG6 changed, and fix any unchecked one that can overflow on an admitted shape.
- **ENG6R2-F03, the backward row.** Rename or reword `embedding_backward-f09_huge_zero_view` so its name says the
  forward refuses it. Show that `f09_empty_huge_view` reaches `embedding_backward`'s extent site and kills m13 there.
- **ENG6R2-F04, G3 rules.** `later_entry_clean` covers `free_two_failures`. `g3_idx`'s guards are placed around the
  written output as well as `weight`. Re-judge every recorded F1 `g3f_*` STEP file with the new verdict code (CPU) and
  report whether any verdict changes.
- **Q6, the record.** Accepted embedding calls make no allocation, no free and no memset for the device record. Keep
  E2's contract and the single read per index (F10).
  - Use a persistent record per host thread and device. It is initialized once, reset only after a refused call, and
    read back with one small copy and a stream sync.
  - It is safe under concurrent host threads.
  - It is safe at process exit: no CUDA call after the driver shuts down. Follow the engine's existing lifetime rules
    for other persistent device buffers, and cite the one you follow.
  - Refused calls may make the 16-byte second read (F1 deviation 3, accepted).
- **Unchanged:** every other ENG6 and F1 ruling. F04 of REV1 (host-operand guard) stays out of scope (HOST-COMPUTE-HMM).

## Gates

- **G1 (CPU):** every F1 and F1-A1 row, plus rows for F01 (the narrowing refusals, with 0 CUDA calls where they come
  before any call) and F02 (the overflow refusals). Build the new tree as arm `EF3`.
- **G2, G3, G4, G7 (GPU lines, staged):** as F1, on EF3, with new line IDs `g2g_*`, `g3g_*`, `g4g_*` and `g7g`. G3
  adds:
  - a refused call followed by an accepted call, which returns the right result;
  - a second refused call, which names its own first bad position and value (the record was reset);
  - the same from two host threads at once.
  G7 reports the added time per call next to F1's.
- **G4 (CPU):** production's suite per test ID, Build B against EF3. Outcomes match except the intended changes in
  `INTENDED_CHANGES*.json`.
- **G5, mutants** (registered in `MUTANTS.json` before they run; append only):
  - `m15_narrow_before_check`: F01's check is removed at `gated_delta_step` (G1);
  - `m16_k_product_unchecked`: F02's checked product is a plain multiply again (killed under UBSan, as m13);
  - `m17_record_not_reset`: the record is not reset after a refusal (G3, staged).
  Re-run m11 and m12 on EF3 if the record change touches their sites; say which apply.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when G1, G4's CPU half, the CPU-killable mutants and G6 pass, and the
GPU lines are staged and dry-run clean. The round is accepted when the lead's GPU lines pass. Then a narrow Gemini
re-review of this round's diff.

## Mechanism & scope

- **Measures:** whether the Gemini review's findings are fixed, whether every narrowing-before-arithmetic site is
  checked, and whether the embedding check costs less with the same contract.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6rev2/artifacts/eng6rev2/REPORT.md`
- **Exercises:** `gated_delta_step` and every narrowing site the census finds; the int4 and mxfp4 K and offset products;
  the embedding record; the G3 harness and verdict; the tests.
- **Does not cover:** HOST-COMPUTE-HMM; entries outside the census; promotion.
- **Required evidence:** gate receipts under `artifacts/eng6/` named `_F2`; `NARROW_CENSUS_F2.json`;
  `INTENDED_CHANGES_F2.json`; the mutant rows; the staged GPU lines with dry-run exits; the report.
- **Operand census:** every call site of the changed entries, and every narrowing site (the census above).
- **Baseline isolation:** Build B (production main `7a21f68e`) is the reference for R1. EF1 and EF2 are not references.
- **Forbidden configuration:** a knob that turns any check off; a refusal of an input Build B serves correctly (except
  listed intended changes); a per-call allocation or free for the record on an accepted call; a CUDA call from a
  destructor that can run after driver shutdown.

## Registration checklist (order-lint)

- **L01:** instruments as the ENG6 order; record versions in `artifacts/eng6/preflight_L01_F2.txt`.
- **L16:** the cheapest pass would turn pooling on for the record only and call it done. That would still allocate
  from the pool per call. Excluded: the ruling forbids any per-call allocation, free or memset on an accepted call, and
  G7 must show the change.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat (Opus 5.5, high, Agent tool). The narrow Gemini re-review of this round follows.
- **L41 / L47:** the mutants' expected failures come from this order, written before they run.
- **L48:** every GPU line runs as written from the worktree root through the real `forge-gpu-run`; dry run once each.
- **L56:** the repair allowance is 3.
- **L59:** the registration is this order's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; builds and jobs over 1 GB in their own `MemoryMax=12G` scope, started with `MemAvailable` at or
  above 12 GB.
- **L118:** list every gate, line and test that reads the changed kernels, scripts or intended-change lists, and say
  whether each is re-run.
- **L127:** Claude seat: the final message is the report; the lead files it as `artifacts/eng6/REPORT_F2.md`.
- **All other lessons:** as answered in the ENG6 and F1 orders, unchanged.

## Rules

As the ENG6 order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git
writes. NO subagents. No background waits. No deletes. No GPU. RED honesty. Lean code: no explanatory comments; the
CHANGELOG entry goes in your final message. Prior Art Directive applies. Ceiling: 6 hours.

## Done

Your final message is the report: each ruling's change with file:line, the narrowing census summary, the gate receipts,
the mutant table, the staged GPU lines with dry-run exits, G7's expected comparison, the census of consumers,
deviations, prior art, and the CHANGELOG entry.
