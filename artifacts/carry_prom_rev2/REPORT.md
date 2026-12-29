# CARRY-PROM-REV2: blind confirm of the CARRY-PROM-F1 diff (filed by the lead from the seat's final message)

Reviewer: Claude Opus 5.6 Agent seat (opus56-high; every transcript message on claude-opus-5-6), standing in for the
planned Gemini seat, whose five-hour pool was empty (agy SHIM-REFUSED usage, five_hour=0%). The author of the reviewed
diff was Codex GPT.

**Verdict: PASS. 0 BLOCKING, 0 MAJOR, 0 MINOR, 0 NIT.** Diff `4b687ad7a..e839cea10 -- tensor_cuda`. `tensor_cuda` is
unchanged from `e839cea10` to `74f5248f8`.

- **R-F1, yes:**
  - `packed_ineligible_reason` (`apa_packed.py:130-145`) only reports.
  - Every dense choice checks the carry before device work: `apa_packed.py:117-118` via `resolve_storage`, and the
    fallback at `apa_sp2.py:101`.
  - An explicit packed request on ineligible keys raises its ineligibility error (`apa_sp2.py:98-99`) with the selector
    unset, `partition` and `row`.
- **R-F2, yes:**
  - The dense order is now the switch (`apa_sp2.py:140-141`), then the carry (`:143`), then the packed table (`:144-145`),
    then the remaining validation.
  - The packed order is unchanged.
  - A 10,116-case before/after matrix changed only 627 cases, all in the ruled classes. No route, output or default moved.
- **R-F3, yes:** comment-only. The comment-stripped hashes are equal by two methods. The comment matches the code
  (`packed_prefill.cuh:87,201-202`).
- **Q4, no new defects:**
  - It reproduced `repro.json` (7 failed and 7 passed on the pre-fix code).
  - It rebuilt mF1 to mF3; each is killed for its named reason.
  - Two extra mutants of its own (guard dropped in `_dense_sp`; fallback guard moved after `_tables`) are also killed.
- **Observation (not a finding):** switch-first also changes one combination REV1 did not name. With dense Kq, the packed
  table, the switch off and the carry unset or `split`, the error was the packed-table ValueError and is now the switch
  RuntimeError. No row pins that order: a mutant moving only `apa_sp2.py:144-145` ahead of the switch would survive.
  The lead registers it as a minor coverage gap.

Commands: single test IDs only (`CUDA_VISIBLE_DEVICES=99`). The fixed code gave 14/14. Pre-fix and each mutant gave the
failure counts above. `test_carry_i1_dispatch` and `test_apa_p1d_policy` IDs gave 27/27. No GPU, no build, and the K3
suites were read as data only. The reviewer did not open the F1 REPORT.md, LEDGER.md, logs/ or any commit message.
Scratch is left at /mnt/ForgeRealm/tmp/carrypromrev2_scratch/.
