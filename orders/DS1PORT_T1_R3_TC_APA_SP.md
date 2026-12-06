# DS1PORT-T1 round 3: the new GPU test must enable the experimental APA entries (TC_APA_SP=1) as production's other APA tests do; re-stage the six GPU lines on the fixed file (Claude Opus 5.5 Agent seat)

Amends: `orders/DS1PORT_T1_TESTS.md` (`555f91136`) and its round 2 (`orders/DS1PORT_T1_R2_CLAUDE.md`, `5f50c7ca8`).
Everything in them holds unless this file changes it. Registered before round 3 starts; immutable.
ID reuse: round 3 of DS1PORT-T1, not a new order.

**Why.** Round 2 passed G2 to G5 (receipts `b9e67e514`, lead L160 `42e8dc82d`). But the engine refuses EB3 and EB4 unless
`TC_APA_SP=1` is set at call time: `tensor_cuda/src/apa_spo/eb3.cuh:926-927` and `eb4.cuh:691-692` raise "apa_sp:
experimental entry requires TC_APA_SP=1 (default OFF)". `tensor_cuda/tests/test_apa_ds1_pitched.py` never sets it, so on
a GPU every EB3/EB4 call would raise. The pass line would fail, and the mutant lines would fail for that reason instead
of on an identity assertion. REV2's witness w1 hit exactly this refusal on the GPU at 13:36. The host proofs could not
show it, because the file skips at module level without a device. Production's other APA tests set the flag with
pytest's `monkeypatch.setenv("TC_APA_SP", "1")` (`tensor_cuda/tests/test_apa_sp3.py:71`,
`tensor_cuda/tests/test_apa_pf2_nonfinite.py:91`).

YOUR WRITABLE TARGET:
- `tensor_cuda/tests/test_apa_ds1_pitched.py` (this change only);
- the new folder `artifacts/ds1t1/r3/`;
- scratch under `/tmp/ds1t1r3_*`.
`tensor_cuda/tests/test_apa_p1f1_cpu.py` stays as round 2 left it (sha256
`cf8fce1209602d2ce68b0f8ed8f16be4d131fdf4edf7741693e932ed99e592ad`). Round 1's and round 2's receipts are read-only.

## Preflight

- creates: /tmp/ds1t1r3_scratch/

## Round 3

- **R3.1, the change:** `test_apa_ds1_pitched.py` sets `TC_APA_SP=1` for each of its tests through `monkeypatch`
  (an autouse fixture in the module, or a `monkeypatch` argument per test), the way the files above do. Nothing else in
  the file changes. Record the diff.
- **R3.2, gates:** on the changed file:
  - G1 (both builds);
  - G2 (the after arm re-run on an archive with the two files laid over, against round 2's before arm, under the same
    pass rule);
  - G5.
  G3 stands (the R9 file is unchanged).
- **R3.3, G4 re-staged:** the six GPU lines and `ds1t1_gpu.py` are re-staged under `artifacts/ds1t1/r3/`, with the
  test-file pin moved to the new sha256 and nothing else changed. Show the diff against round 2's script. Dry-run each
  line (exit 78) and repeat the host proofs. The judges are unchanged.
  - A further check, because the host cannot run the bodies: with CUDA hidden, show that the module-level skip is the
    only thing between collection and the first EB3 call. Record each test's call order up to its first engine entry,
    read from the source.
- **A2.1 to A2.4 of round 2 hold:** Claude seat, scopes for suite arms, the final message is the report.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/orders/DS1PORT_T1_TESTS.md`
- **Exercises:** the changed test file under G1, G2 and G5; G4's re-staged lines.
- **Does not cover:** the GPU run (the lead's); as the order.
- **Operand census:** `TC_APA_SP` readers in the engine (`eb2b.cuh:154`, `eb3.cuh:926`, `eb4.cuh:691`); the new file's
  entry calls.
- **Baseline isolation:** as the order.
- **Required evidence:** the diff; G1, G2 and G5 receipts; G4's re-staged lines with dry-run exits, host proofs and
  the script diff; the call-order record; all under `artifacts/ds1t1/r3/`.
- **Forbidden configuration:** as the order, plus any change to the test file beyond R3.1, and any change to
  `ds1t1_gpu.py` beyond the pin.

## Registration checklist (order-lint)

- **L34:** a Claude model edits and gates a test a Codex seat wrote: cross-model.
- **L41:** reach is shown when the lead's GPU lines run. The pass line exercises every call. Each mutant line must fail
  on an identity or equality assertion, which proves the flag no longer stops the calls first.
- **L59:** the registration is this file's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; suite arms in their own `MemoryMax=12G` scope.
- **L127:** Claude seat: the final message is the report; the lead files it as `artifacts/ds1t1/r3/REPORT.md`.
- **L164:** floors guard suite runs (jobs over 1 GB); on miss: wait in 60-second steps up to 30 minutes, then STOP.
- **All other lessons:** as answered in the order and round 2, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Lean code: no
explanatory comments in the test. **Ceiling:** 90 minutes.

## Done

As the order, for round 3: the diff, G1, G2, G5, the re-staged G4 with dry-run exits, host proofs and script diff,
the call-order record, both test files' sha256 at start and end, and the changelog line.
