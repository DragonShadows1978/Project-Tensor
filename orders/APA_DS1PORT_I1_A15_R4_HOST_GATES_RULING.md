# APA-DS1PORT-I1 Amendment 15, round 4: lead ruling after round 3's H1 stop (H1 and H2 become lead gates, run in r14 L160's exact host environment; the seat runs G8 and the 462 dry runs on round 2's candidate) (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md` (`ad1e70ea7`) and its rulings for round 2 (`9a3283e84`) and
round 3 (`c0f20247c`). Everything in them holds unless this file changes it. Registered before round 4 starts;
immutable.
ID reuse: round 4 of A15, not a new amendment.

**Round 3** (run 20261205T165658Z-3774631, receipts `c77361dcc`): the candidate check (R3.1) passed. H1 failed again at
its first slice with "OS call failed or operation not supported on this OS": the seat's sandbox has no GPU device
nodes and no fresh `/proc`.

**The lead's finding** (`c77361dcc`, `lead/r15_queue/`):
- r14's lead L160 ran H1 in `bwrap --bind / / --dev /dev --proc /proc` (zero device nodes, its own `/proc`) and it
  passed.
- In that exact form, all four modules report "no CUDA-capable device is detected" (`H1_HIDING_PROBE_R14ENV.tsv`):
  production's installed engine `69328dd5`, the promotion build `4766cc2e`, and DS1's r14 B and r14 P.
- The lead's round-2 probe did not reproduce that form, so its conclusion is corrected there.
- The lead ran H1 on round 2's candidate in r14's exact form: 25/25 steps, 51/51 slices, and the 10 compact rows equal
  r14's pinned record (`lead/r15_queue/h1_lead/`).
- The registered host environment is the lead's, not the seat's sandbox.

YOUR WRITABLE TARGET is A15's, limited to the new folder `artifacts/apa_ds1port_impl/r15b_staging/round4/` and scratch
under `/tmp/ds1port_r15d_*`. Everything else in `r15b_staging/` is read-only.

## Preflight

- creates: /tmp/ds1port_r15d_scratch/

## Lead ruling (round 4)

- **R4.1, the candidate:** as R3.1. Check the two pinned sha256 values and every payload digest at entry and at
  closeout. On any mismatch, STOP.
- **R4.2, H1 and H2 are lead gates.** The lead runs them in its L160, on a git archive of the applied r15 commit, in r14
  L160's exact form (`bwrap --bind / / --dev /dev --proc /proc`, `CUDA_VISIBLE_DEVICES` emptied):
  - H1 as registered;
  - H2 over the 462 r15 lines with DS1's host checker, as r14's L160 ran it over the 360 tri lines.
  You do not run H1 or H2.
- **R4.3, your gates:**
  - G8 (ten tri cells and one speed cell; round 2's ruling R2.4), in a scratch copy of the tree with the candidate
    applied;
  - the 462 dry runs (`FORGE_GPU_DRY_RUN=1`, exit 78, `-r15` in each argv).
- **Repairs:** the L56 allowance is 3 for this round.

## Gates

R4.1, G8 and the dry runs. **Registered acceptance:** your part passes when R4.1 holds and G8 and the 462 dry runs
pass. The round is accepted when:
- the lead applies r15;
- the lead's L160 passes check-seal, verify, the G1/G2 replay, H1 and H2 on the applied archive;
- the r15 GPU run meets A15's rules.

## Mechanism & scope

- **Measures:** as A15.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md`
- **Exercises:** G8 and the dry runs on round 2's candidate.
- **Does not cover:** H1 and H2 (the lead's, R4.2); what round 2 gated; as A15.
- **Operand census:** as A15 and round 2. G8 calls the scorer through `apa_ds1port_score.py:174` onward (`check_seal`
  first) and `score()` at `:21`.
- **Baseline isolation:** as A15.
- **Required evidence:** R4.1's checks; G8's receipt `round4/G8_SCORER_SYNTH.json` with its fixture generator; the 462
  dry-run exits with argv; the report; all under `r15b_staging/round4/`.
- **Forbidden configuration:** as A15 and its rounds, plus any change to round 2's candidate, and running H1 or H2.

## Registration checklist (order-lint)

- **L09:** clock files none: R4.1 compares per-file sha256; G8 compares scorer outputs with constructed exact values; no
  clock-bearing file is compared for identity.
- **L16:** a cheap pass would build G8's fixture so the scorer never reads a P record (for example, an invalid null that
  stops before P/B). Excluded: G8 needs a valid null in all ten cells and P/B read back at 1.000.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a15r4.log`.
- **L79:** dry runs with `FORGE_GPU_DRY_RUN=1` (exit 78, no lease); the lease-side host proof is H2, now the lead's
  (R4.2). L79 (lease side): 462 lease-side paths run by the lead from the sealed argv with the device nodes absent ->
  the lead's L160 receipt; stand-ins: `forge-gpu-lease-check` only.
- **L167:** n/a (no record changes in this round; the candidate is pinned by R4.1).
- **L170:** quiet gate = round 4's rule, unchanged: a hard wait (60-second steps, up to 15 minutes) until no Tensor
  seat process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start
  and end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines
  (Tensor work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped,
  and their count is reported with the verdict.
- **L174:** the scorer reads G8's ten hand-made tri cells and one speed cell -> P/B 1.000, A2/A1 1.000, SP/flash 1.500
  (`r15b_staging/round4/G8_SCORER_SYNTH.json`).
- **All other lessons:** as answered in A15 and its rounds, unchanged.

## Rules

As A15. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. This order
is immutable. **Ceiling:** 90 minutes.

## Done

R4.1's checks, G8, the dry runs and the report, under `r15b_staging/round4/`.
