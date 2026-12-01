# ENG7-PX Amendment 2: finish A02 at the dense SDPA and composed APA callers (Codex Astra; no GPU)

Amends: `orders/ENG7_PX_CAUSAL_FIXES.md` (`24ff6e6cc`) and Amendment 1 (`423ec3b5f`). Both stand except where this
amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is the order's writable set plus `tensor_cuda/tensor_cuda/functional.py` and
`tensor_cuda/tensor_cuda/quant.py`, in `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px`.
No GPU.

## Why

Round 2 fixed A01, A03, A04 and A05 and passed G1 (12 of 12) and G4 CPU (5,867 IDs). A02 is open at three callers:
dense SDPA (`functional.py:177`, `:200`) and composed APA (`quant.py:331`). Their causal P@V uses the generic GEMM.
The seat showed that changing 0 × Inf inside the generic GEMM would change correct unmasked matmul. The two Python
files were outside the order's writable set, a lead scope fault.

## Amendment A2

- **A2.1, A02 at the callers.** On these three causal paths:
  - When V (the rows the call can mask) is all finite, keep the existing generic GEMM path, bitwise equal to Build B.
  - When V holds a non-finite value, route the product through a path where masked keys contribute exactly nothing,
    as the A02 ruling says: a new engine entry, or an existing masked kernel.
  - Plain matmul keeps IEEE semantics (0 × Inf stays NaN).
  - Report the cost of the finiteness check on PX1's shapes as a staged timing line.
- **A2.2, gates.** The six PX1 A02 lines must give NO_CONTENT_DIFFERENCE on Build P, and turn back to BLOCKER under a
  mutant that skips the non-finite route. G2's finite bitwise lines cover the three callers. Re-run G1 and G4 CPU on
  the new P. Re-stage and dry-run the lines the change touches.
- **Unchanged:** everything else in the order and Amendment 1. The repair allowance restarts at 3. Wall: 4 hours from
  this dispatch.

## Mechanism & scope

- **Measures:** as the order; this amendment completes A02 at the Python callers.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px/artifacts/eng7/REPORT.md`
- **Exercises:** the three callers, the non-finite route, its mutant, G1, G4 CPU, and the re-staged lines.
- **Does not cover:** the generic GEMM's semantics; everything the order excludes.
- **Operand census:** every caller of the three changed functions (grep, file:line).
- **Baseline isolation:** as the order: Build B is ENG6 at `be1ef7b55`.
- **Required evidence:** the order's, plus the A02 mutant, the timing line, and the re-staged dry runs.
- **Forbidden configuration:** a change to generic matmul semantics; a change to finite-V results; everything the order
  forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would zero non-finite V everywhere. Excluded: plain matmul keeps IEEE semantics, and
  visible non-finite values must still propagate (PX1's content test compares rows ≤ i against the run with V
  unchanged there).
- **L17:** n/a (no visual or experiential output).
- **L41:** the A02 mutant must turn the six PX1 A02 lines back to BLOCKER.
- **L55:** with all-finite V the existing GEMM runs unchanged, so results are bitwise equal by construction.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r3.log`.
- **L67:** NVMe floor 20 GB with a wait (L164), `/tmp` 20 GB stop.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L82:** product writes are the order's set plus the two named Python files; grep your diff for any other product
  path before reporting.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G1 and G4 CPU on git archive of the
  lead's commit.
- **L162:** as the order and Amendment 1. Copied scripts: the PX1 witness and lines, already read and dry-run in rounds
  1 and 2, judge the tree. Degenerate expected outputs: the six all-sentinel A04 lines, checked by A1's zero-output
  function.
- **All other lessons:** as answered in the order and Amendment 1, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. Read
the order, Amendment 1 and your round-2 report first; continue from round 2's state.

## Done

The order's report, completed for A02, with the mutant, the timing line, G1, G4 CPU on the new P, and the re-staged
lines with dry-run exits.
