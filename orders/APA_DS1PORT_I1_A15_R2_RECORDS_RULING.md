# APA-DS1PORT-I1 Amendment 15, round 2: lead ruling after round 1's G4 stop (the replaced build records are cpu_receipts; DS1's r14 build family stays verifiable under new names; H1 binds the new P; G8 fills all ten tri cells) (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md` (`ad1e70ea7`). Every rule, gate, bar, writable limit and STOP
of A15 holds unless this file changes it. Registered before round 2 starts; immutable.
ID reuse: round 2 of A15, not a new amendment.

**Round 1** (run 20261205T162729Z-3740013, receipts `455e03a71`): RED at G4, as the gates require. A15 replaced
`BUILD_B.json`, `BUILD_P.json` and `G0_SOURCES.json` but also said every `cpu_receipts` pin stays unchanged, and those
three files are `cpu_receipts` entries. That is a lead registration fault (A15's L118/L167 answer missed it). Round 1
also passed G1, G2, G3 and G7, and found that the rebuilt helpers are byte-identical to DS1's.

YOUR WRITABLE TARGET is A15's, with the staged payload in the new folder `artifacts/apa_ds1port_impl/r15b_staging/`
instead of `r15_staging/`. Round 1's `r15_staging/` is a receipt and is read-only. The exports and copies under
`tensor_cuda/build-ds1port/B_M/` and `P_M/` are reused after a sha256 re-check against round 1's G3 receipts.

## Preflight

- creates: /tmp/ds1port_r15b_scratch/

## Lead ruling (round 2)

- **R2.1, records.**
  - DS1's r14 records stay as they are, under new names: `BUILD_B_r14.json` and `BUILD_P_r14.json` are byte-identical
    copies of the r14 `BUILD_B.json` and `BUILD_P.json`.
  - In `G0_SOURCES.json`, the new `builds.B_r14` and `builds.P_r14` keep the r14 module sha256 and name those copies as
    `source_receipt`.
  - `BUILD_B.json` and `BUILD_P.json` become the merged arms' records (A15's format, with `copied_from`,
    `copied_sha256` and `commit`).
  - Pins: the `cpu_receipts` pins of `BUILD_B.json`, `BUILD_P.json` and `G0_SOURCES.json` change to the new bytes. Two
    new `cpu_receipts` entries pin the `_r14` copies, and their sha256 equal r14's pins of `BUILD_B.json` and
    `BUILD_P.json`. No other `cpu_receipts` pin changes.
- **R2.2, the verifier** (`apa_ds1port_seal.py` `verify()`, `:26` onward).
  - DS1's build-family checks run exactly as at r14, against `B_r14` and `P_r14` and their unchanged exports under
    `tensor_cuda/build-ds1port/B` and `P`. That covers the baseline commit, `PORT_A6.patch`, hooks, non-packed and the
    mutants as single-site edits of P.
  - The merged arms B and P are verified by:
    - `commit` (`2ae7d04ff` / `49f53e558`);
    - an engine-source map equal to that commit's git blobs (G3's method);
    - the module's sha256 equal to `copied_sha256`;
    - no patch coupling.
- **R2.3, H1's binding evidence** (`apa_ds1port_h1.py:110-112`).
  - The binding probe that produced `BINDING_A1.json` (`apa_ds1port_bind.py`) runs on the merged P module and writes
    `BINDING_R15.json` (a new `cpu_receipts` entry).
  - H1 checks `BUILD_P.json`'s module against the binding record that record names (a `binding` field; the r14 P's
    stays `BINDING_A1.json`).
  - The binding must show no refused call, as at r14. If the probe cannot run on the new module on the host, STOP and
    report.
- **R2.4, G8:** the tri fixture fills all ten cells (36 blocks each), constructed so that A2/A1 = 1.000 and P/B = 1.000
  in every cell. The speed fixture is as A15. Report that the speed score reads no module digest.
- **R2.5, helpers:** G7 showed the rebuilt helpers are byte-identical to DS1's, so the step keeps using DS1's `B` and
  `P` helper folders. A15's conditional `helper_dir` change does not apply.
- **Allowed script changes** (the only ones; their `scripts` pins change with them):
  - `apa_ds1port_step.py`: the `-r15` out-name rule (A15);
  - `apa_ds1port_seal.py`: `reseal_r15` with R2.1, and `verify()` per R2.2;
  - `apa_ds1port_h1.py`: R2.3;
  - `apa_ds1port_bind.py`: an output-path option, and the build record to bind, for R2.3.
  The scorer, `compact_timing.py` and every measurement path stay byte-equal.
- **G1's allowed differences** become exactly:
  - the 462 lines' `out` and `--out`;
  - the four `scripts` pins above;
  - the three changed `cpu_receipts` pins;
  - the three new `cpu_receipts` entries (`BUILD_B_r14.json`, `BUILD_P_r14.json`, `BINDING_R15.json`).
  Everything else is equal as a JSON value.
- **Repairs:** the L56 allowance resets to 3 for this round.

## Gates

A15's gates, with these changes:
- G1 as extended above;
- G4 also shows `verify()` passing on DS1's r14 family, and on the merged arms;
- H1 with R2.3;
- G8 with R2.4.
Registered acceptance as A15.

## Mechanism & scope

- **Measures:** as A15.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md`
- **Exercises:** as A15, plus the renamed r14 records, the extended verifier and the new binding record.
- **Does not cover:** as A15.
- **Operand census:** as A15, plus `apa_ds1port_seal.py:26` onward (`verify()`), `apa_ds1port_h1.py:110-112` and
  `apa_ds1port_bind.py:60-155`.
- **Baseline isolation:** as A15.
- **Required evidence:** as A15, under `r15b_staging/`, plus `BINDING_R15.json` and the `verify()` transcripts.
- **Forbidden configuration:** as A15, plus any write under `r15_staging/`.

## Registration checklist (order-lint)

- **L09:** clock files none: G1 compares JSON values of the two manifests outside the allowed fields, G2, G3 and G6
  compare per-file sha256, and no clock-bearing file is compared for identity; null pair = r14 against itself under
  G1's diff -> zero differences.
- **L16:** as A15. A further cheap pass would weaken `verify()` for every arm. Excluded: R2.2 keeps DS1's family checks
  unchanged on the `_r14` records, and G4 shows both parts passing.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a15r2.log`.
- **L118 / L167:** DS1's build records: grep `grep -n -E "BUILD_|G0_SOURCES|source_receipt|builds\[|BINDING_" scripts/apa_ds1port_*.py`
  -> 38 records at the live r14 seal (seal 12, step 7, a4_check 4, score 4, bind 3, build 2, h1 2, and one each in
  a3_check, host, resources and stubs); changed `BUILD_B.json`, `BUILD_P.json`, `G0_SOURCES.json` and their three
  `cpu_receipts` pins, the 462 lines' `out`, four `scripts` pins; new `BUILD_B_r14.json`, `BUILD_P_r14.json`,
  `BINDING_R15.json` and their pins; unchanged every other record, pin and `G0_SOURCES` entry (the r14 family keeps
  its checks; other lines are not re-run).
- **L113:** run DS1 r14 seal pins 83 files plus 11 build records; the live files stay untouched (the payload is
  staged); gate G6 (`LIVE_BEFORE.sha256` equals the live files after your run).
- **L170:** quiet gate = round 4's rule, unchanged: a hard wait (60-second steps, up to 15 minutes) until no Tensor
  seat process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start
  and end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines
  (Tensor work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped,
  and their count is reported with the verdict.
- **L174:** the scorer reads G8's ten hand-made tri cells and one speed cell -> P/B 1.000, A2/A1 1.000, SP/flash 1.500
  (`r15b_staging/G8_SCORER_SYNTH.json`). The step harness reaches the new arms through H2.
- **All other lessons:** as answered in A15, unchanged.

## Rules

As A15. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Lean code. Prior Art
Directive. RED honesty. This order is immutable. **Ceiling:** 3 hours.

## Done

As A15, for round 2, under `r15b_staging/`, with G4's `verify()` transcripts and `BINDING_R15.json`.
