# DS1PORT-T1 round 2: the seat moves to a Claude Opus 5.5 Agent seat after Codex's content filter stopped round 1 at G2; the round-1 test files are kept as written; finish G2 to G5

Amends: `orders/DS1PORT_T1_TESTS.md` (`555f91136`). Every rule, gate, pass rule, writable limit and STOP of that order
holds unless this file changes it. Registered before round 2 starts; immutable.
ID reuse: round 2 of DS1PORT-T1, not a new order.

**Round 1** (Codex, run 20261205T171246Z-3794711; SHIM-DONE 69: the provider's content filter refused the run during
G2's comparison). What it left:
- the two test changes;
- G1 PASS on both builds (`artifacts/ds1t1/G1_PACKED.verdict`, `G1_NONPACKED.verdict`): the R9 tests pass, and the
  new file skips at module level;
- G2's suite run started but not judged; G3, G4 and G5 not run;
- its ledger notes that `strace` cannot trace in the Codex sandbox (PTRACE_TRACEME refused).
Per the house rule for filter stops, the rest goes to a Claude seat.

YOUR WRITABLE TARGET is round 1's: `artifacts/ds1t1/` (keep round 1's files; write round 2's under
`artifacts/ds1t1/r2/`) and scratch under `/tmp/ds1t1r2_*`. **The two test files are read-only now.** They are kept
exactly as round 1 wrote them:
- `tensor_cuda/tests/test_apa_ds1_pitched.py`, sha256 `56fa7a0abb78185b75ad95b30091f60ab2eda4c41fc6d15bd0840128c2c5e508`;
- `tensor_cuda/tests/test_apa_p1f1_cpu.py`, sha256 `cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad`.
Check both at start and at the end. On a mismatch, STOP.

## Preflight

- creates: /tmp/ds1t1r2_scratch/

## Round 2

- **A2.1:** the seat is a Claude Opus 5.5 Agent-tool seat (`opus55-high`) that the lead dispatches. It is still
  cross-model to the DS1 code's Codex author.
- **A2.2, gates:**
  - G1 stands as round 1 recorded it.
  - Run G2 (fresh after arm on an archive with the two files laid over HEAD's, TV1's comparison, the registered pass
    rule), G3, G4 and G5 as the order states.
  - G5's `strace` runs outside the Codex sandbox now. If it still cannot trace, record the first unmet need and STOP
    G5 only; the lead then runs G5.
  - If a test fails a gate, report it. A test change is a new round, not a repair.
- **A2.3:** a job over 1 GB (each suite arm) runs in its own scope:
  `systemd-run --user --scope --quiet -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 --unit=ds1t1r2-<job> <command>`,
  started only with `MemAvailable` at or above 12 GB (L164: otherwise wait in 60-second steps up to 30 minutes, then
  STOP).
- **A2.4:** your final message is the report. The lead files it verbatim as `artifacts/ds1t1/r2/REPORT.md`. Do not
  write `REPORT.md` yourself.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/orders/DS1PORT_T1_TESTS.md`
- **Exercises:** as the order; G2 to G5.
- **Does not cover:** as the order; the test files' content (fixed by round 1; the lead reads them).
- **Operand census:** as the order.
- **Baseline isolation:** as the order.
- **Required evidence:** as the order, under `artifacts/ds1t1/r2/`.
- **Forbidden configuration:** as the order, plus any edit to the two test files.

## Registration checklist (order-lint)

- **L34:** a Claude model runs gates on tests a Codex seat wrote: cross-model.
- **L59:** the registration is this file's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L74:** filter risk off Codex (Claude seat), per the filter-stop rule.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; suite arms in their own `MemoryMax=12G` scope (A2.3).
- **L127:** Claude seat: the final message is the report (A2.4).
- **L164:** floors guard suite runs (jobs over 1 GB); on miss: wait in 60-second steps up to 30 minutes, then STOP.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. **Ceiling:** 2
hours.

## Done

As the order, for round 2: G2 to G5 with commands, exits and verbatim summaries; the six staged GPU lines with dry-run
exits and host proofs; and the test files' sha256 at start and end.
