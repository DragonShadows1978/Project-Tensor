# ENG7-PX Amendment 1: the A04 acceptance for all-sentinel fixtures, a non-degenerate A04 witness, and the disk floor (Codex Astra; no GPU)

Amends: `orders/ENG7_PX_CAUSAL_FIXES.md` (`24ff6e6cc`). The order stands except where this amendment replaces it. This
file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px`
with the order's writable set. No GPU.

## Why

Round 1 stopped correctly before any product edit (`artifacts/eng7/REPORT.md`, `artifacts/eng7/A04_COMPARATOR.json`).
PX1's two legacy fixtures score every key at −10000, so under ruling A04 every key is masked and the correct output is
all zeros. PX1's comparator refuses a constant operand before scoring, so the six A04 lines can never read
NO_CONTENT_DIFFERENCE. The A04 ruling also left open how inputs with masked sentinel keys may change. Both are lead
faults in the order.

## Amendment A1

- **A1.1, the six all-sentinel lines** (`legacy_*` and `legacy-sink_*`, three dtypes each). On Build P they pass when
  every saved output word of every run (base, rerun, suffix and the length extensions) is numerically zero (either
  sign, no NaN), and the self-pair is equal. Write that check as a new registered function in `scripts/eng7_*`; PX1's
  comparator copy stays unchanged. On Build B and on the A04 mutant, the same lines must still read BLOCKER under PX1's
  comparator.
- **A1.2, a non-degenerate A04 witness.** Add a line per route and dtype where the visible keys carry ordinary scores
  and only keys after row i sit at or below the sentinel, the caller-prebiased form the mode exists for. It must give
  NO_CONTENT_DIFFERENCE under PX1's comparator on Build P (outputs nonconstant), and BLOCKER on Build B or the A04
  mutant. If Build B's leak there is too small to change a bit, record that and rely on the mutant line.
- **A1.3, R1 for A04 (replaces the A04 ruling's last sentence).** Inputs with no key at or below the sentinel stay
  bitwise equal to Build B. Inputs with such keys change only by the removed sentinel terms, which are intended changes
  listed in `INTENDED_CHANGES.json`.
- **A1.4, the disk floor.** Stop building below 25 GB free on `/mnt/ForgeRealm` (it was 40). That keeps the house's
  20 GB headroom; DELETE_ME flushes are due from about midday. `/tmp` stays at 20 GB.
- **Unchanged:** everything else in the order. The repair allowance restarts at 3. Wall: 6 hours from this dispatch.

## Mechanism & scope

- **Measures:** as the order; this amendment fixes A04's acceptance for degenerate fixtures and adds a non-degenerate
  witness.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px/artifacts/eng7/REPORT.md`
- **Exercises:** the A04 routes, the six PX1 lines, the new witness, and everything the order exercises.
- **Does not cover:** everything the order excludes.
- **Operand census:** the six all-sentinel PX1 lines and the new A04 lines.
- **Baseline isolation:** as the order: Build B is ENG6 at `be1ef7b55`.
- **Required evidence:** the order's, plus the zero-output check, its receipts, and the new A04 lines with dry-run exits.
- **Forbidden configuration:** editing PX1's comparator copy; a zero-output pass on a line that is not all-sentinel;
  everything the order forbids.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would accept any constant output on the six lines. Excluded: the check requires exact
  zeros (no NaN), and A1.2's non-degenerate witness must pass PX1's own comparator.
- **L17:** n/a (no visual or experiential output).
- **L19:** A1.2's saved arrays are checked nonconstant before comparing; A1.1's are checked to be all zero.
- **L41:** the A04 mutant must turn A1.1's lines back to BLOCKER under PX1's comparator, and A1.2's lines too where
  Build B leaks.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r2.log`.
- **L67:** build floor 25 GB on `/mnt/ForgeRealm`, 20 GB on `/tmp`; free at sealing about 40 GB on the NVMe.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G1 and G4 CPU on git archive of the
  lead's commit.
- **L162:** oracle PX1's sealed rule for every PX1 line but the six A1.1 lines, whose oracle is the zero-output check;
  Build B's observed outcome for unchanged inputs; adaptations as the order; refusal order n/a.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Read the order and your round-1 report first; continue from round 1's preflight.

## Done

The order's report, plus the A04 zero-output check and the new A04 lines.
