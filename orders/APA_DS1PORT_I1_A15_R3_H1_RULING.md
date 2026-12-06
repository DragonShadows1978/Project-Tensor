# APA-DS1PORT-I1 Amendment 15, round 3: lead ruling after round 2's H1 stop (H1 runs as at r14, with CUDA hidden by CUDA_VISIBLE_DEVICES only; resume from H1 on round 2's candidate unchanged) (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md` (`ad1e70ea7`) and its round 2 ruling
(`orders/APA_DS1PORT_I1_A15_R2_RECORDS_RULING.md`, `9a3283e84`). Everything in them holds unless this file changes it.
Registered before round 3 starts; immutable.
ID reuse: round 3 of A15, not a new amendment.

**Round 2** (run 20261205T163849Z-3758700, receipts `003cc8fa9`): G1, G2, G3, G4, G6 and G7 passed on the staged
candidate, then H1 exited 1 at its first slice (`apa_ds1port_h1.py:84`). H1 was run in a root with the device nodes
absent, where the CUDA runtime reports "OS call failed or operation not supported on this OS". H1's assertion expects
"no CUDA-capable device is detected", the message the runtime gives with `CUDA_VISIBLE_DEVICES` emptied and the nodes
present. That is how H1 ran at r14 (`apa_ds1port_h1.py:103` asserts only `CUDA_VISIBLE_DEVICES==''`).

**Lead probe** (`lead/r15_queue/H1_HIDING_PROBE.tsv`, script `lead/r15_queue/h1diag.py`, in `003cc8fa9`). The first CUDA
allocation was run on all four modules: production's installed engine `69328dd5`, the promotion build `4766cc2e`, and
DS1's r14 B `91c4e843` and r14 P `2c385512`. Every module gives the OS-call message with the nodes absent, and the
no-device message with `CUDA_VISIBLE_DEVICES` emptied only. The message depends on how the GPU is hidden, not on the
module. A15 said "H2 ... with the device nodes absent" and "H1 as A14 round 5"; applying the nodes-absent setting to H1
was a slip under an ambiguous order (lead wording).

YOUR WRITABLE TARGET is A15's, limited to the new folder `artifacts/apa_ds1port_impl/r15b_staging/round3/` and scratch
under `/tmp/ds1port_r15c_*`. Everything else in `r15b_staging/` (round 2's candidate and receipts) is read-only.

## Preflight

- creates: /tmp/ds1port_r15c_scratch/

## Lead ruling (round 3)

- **R3.1, the candidate is round 2's, unchanged.** Before anything else, check that `r15b_staging/STAGED_MANIFEST.json`
  has sha256 `94f51906cefa5a47124a1f8c587b358a3c50fb6ff8e3ed9ce2a20967ee5f4dcc` and `r15b_staging/APPLIED.sha256` has
  `353bd352283bd5f80bcd0d7d7085598b787e2a3e3732e752f91504b793d9f55c`, and that each payload file under
  `r15b_staging/payload/` matches the digest `APPLIED.sha256` lists for its live path. On any mismatch, STOP. G1, G2, G3, G4, G6 and G7 stand as round 2 recorded them.
- **R3.2, H1** runs as at r14: in your sandbox, with `CUDA_VISIBLE_DEVICES` emptied and the device nodes as the sandbox
  provides them, against the candidate (in a scratch overlay, as round 2). Its assertions are unchanged.
- **R3.3, H2** runs with the device nodes absent, as A15 says. Each row passes when the lease-side code reaches the
  worker launch with the sealed command and the worker stops at its first GPU-only call, whichever of the two runtime
  messages above it reports. Record which one each row saw.
- **R3.4, then G8 (ten tri cells, one speed cell) and the 462 dry runs**, as A15 and round 2 say.
- **Repairs:** the L56 allowance is 3 for this round.

## Gates

H1 (R3.2), H2 (R3.3), G8 and the dry runs, as registered. **Registered acceptance:** your part passes when R3.1's check
holds and H1, H2, G8 and the dry runs pass. The round is accepted as A15 says (lead apply, L160, GPU run).

## Mechanism & scope

- **Measures:** as A15.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md`
- **Exercises:** H1, H2, G8 and the dry runs on round 2's candidate.
- **Does not cover:** what round 2 already gated (G1 to G4, G6, G7); as A15.
- **Operand census:** as A15 and round 2; H1's environment assertion `apa_ds1port_h1.py:103`, its barrier assertion
  `:84`.
- **Baseline isolation:** as A15.
- **Required evidence:** R3.1's hash check; H1 and H2 receipts with the message each row saw; G8's receipt; the 462
  dry-run exits; the report; all under `r15b_staging/round3/`.
- **Forbidden configuration:** as A15 and round 2, plus any change to round 2's candidate.

## Registration checklist (order-lint)

- **L09:** clock files none: R3.1 compares per-file sha256; H1's compact rows are compared with the pinned record as
  at r14; no clock-bearing file is compared for identity.
- **L16:** a cheap pass would loosen H1's barrier assertion to accept any message. Excluded: H1 is unchanged and runs
  in its r14 environment, and only H2 (nodes absent) accepts the second message, which the lead probe shows every
  module gives there.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a15r3.log`.
- **L79 (lease side):** H2 over the 462 lines with the device nodes absent -> `r15b_staging/round3/` receipt; stand-ins:
  `forge-gpu-lease-check` only.
- **L167:** n/a (no record changes in this round; round 2's candidate is pinned by R3.1).
- **L170:** quiet gate = round 4's rule, unchanged: a hard wait (60-second steps, up to 15 minutes) until no Tensor
  seat process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start
  and end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines
  (Tensor work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped,
  and their count is reported with the verdict.
- **All other lessons:** as answered in A15 and round 2, unchanged.

## Rules

As A15. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. This order
is immutable. **Ceiling:** 2 hours.

## Done

As A15, for round 3: R3.1's check, H1, H2 (with the message per row), G8, the dry runs and the report, under
`r15b_staging/round3/`.
