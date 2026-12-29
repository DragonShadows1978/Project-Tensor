# CARRY-PROM promotion record: partition carry as the packed SP default

**Change.** Branch `carry-prom` of the APA fork onto production main `0b9486150`, which has not moved since the branch
was cut. The branch is the CARRY-S0 survey (`165fa419c`), the CARRY-I1 round (`e62ecccde`) and its fix round CARRY-I1-F1
(`475f88fb5`), a merge of production main `0b9486150` (`ee7b1b529`), then CARRY-PROM (`4b687ad7a`), its fix round
CARRY-PROM-F1 (`e839cea10`), the build and re-stage round CARRY-PROM-S1 (`d0adf88be`), two review receipts, the lead's
GPU receipts (`85c2ac0b3`), and this record with the CHANGELOG entries.

The product diff from main is 5 files: `tensor_cuda/src/apa_spo/packed_prefill.cuh` (carry flag and the 2,048-key
reset), `tensor_cuda/src/bindings.cpp` (`carry` keyword on `_spo2.packed_prefill`, default `"row"`),
`tensor_cuda/tensor_cuda/apa_packed.py` (selector, default, dense guard), `tensor_cuda/tensor_cuda/apa_sp2.py` (dense
guard and check order) and `docs/APA.md` (the carry rules). Tests: `carry_i1_reference.py`, `test_carry_i1_dispatch.py`,
`test_carry_i1_rule.py`, `test_carry_prom_default.py`, `test_carry_prom_f1.py` (new) and `test_apa_p1d_policy.py`
(two pinned expectations) in `tensor_cuda/tests/`. The rest is harness scripts (`scripts/carry_s0_*.py`,
`scripts/carry_i1*.py`), orders and receipts. No tc_signal file changes.

**Why.** Register row PX1-SP-CARRY: packed SP prefill carried the refinement running maximum across the whole row and
packed decode reset it every 2,048 keys. The refined set at the same absolute query therefore depended on how a prompt
was split into calls (PX1 witness: (L, S) = (1, 2049) against (2, 2050)). CARRY-I1 built two length-invariant arms,
`row` and `partition`. The sealed A/B CARRY-AB2 (fork branch `carry-ab`, `fb7e4a75e`, quality and identity adopted
from CARRY-AB-F1 `f521e13ee`) chose C, partition:
- Quality (KL against the FP32 reference, as a multiple of the flash noise floor; bar 1.5): C 1.234, 1.185, 1.015 and
  0.996 in the four cells (Qwen3-1.7B and Qwen3-4B, prefill and decode). The old convention scored 1.752 in 1.7B
  prefill.
- Speed (upper 95% bound of C/A, bar 1.05): all 12 cells valid, worst 1.0458. 8K prefill about 2.6% slower, decode
  level, 32K attention with 2,048 query rows about 3% faster.
- Identity: a split prompt and an unsplit one give the same output under C; the old convention separates.

**What changes for callers.**
- With `TC_APA_SP=1` and packed keys (the shipped storage), and `TC_APA_SP_CARRY` unset or empty: packed prefill
  (more than one query row) over more than 2,048 keys resets the running maximum every 2,048 keys. At 2,048 keys or
  fewer, and on decode, the rule is the previous build's: the rules agree through 2,048 keys, decode already reset
  every 2,048 keys, and CARRY-I1 K5 found the kernel's row path bitwise equal between the old and new builds.
- `TC_APA_SP_CARRY=split` gives the previous packed behaviour; `row` and `partition` select the arms explicitly; any
  other value is refused before device work.
- Dense storage refuses `row` and `partition` with `ValueError` before device work. Unset, empty and `split` keep the
  dense route unchanged.
- The dense entry checks `TC_APA_SP` before the dense carry and the packed-table mismatch, as the packed entry does, so
  a packed margin table with dense keys and the switch off now raises the switch error first.
- `_spo2.packed_prefill(..., carry="row")`: new keyword with the old behaviour as its default. No other signature,
  return or default changes.
- No project calls these routes today (static search of GRAPA, GRM and Voice: 0 files).

**Evidence.**
- CPU: CARRY-PROM K1 301 passed, 83 skipped, 0 failed in the worktree and a clean export; F1 K1 106/106; mutants mP1
  to mP3 and mF1 to mF3 killed; existing suites 3,651 IDs with 0 outcome differences against production `0b9486150`.
- GPU (lead run, module `4a839892`, tc_signal `b8f39587`, plan `c7b9acfd`, receipts `85c2ac0b3`): 14 of 14 lines,
  no retries. Identity: 228 cases, 684 comparisons of the default route against explicit partition, 0 differences;
  the PX1 witness separates under explicit split as the control requires. APA_DS1 105/105; APA_P1_PF2 199 passed and
  6 skipped (P1 hook tests skip by design). ENG10 parity: terrain_parent 160/160, signal2 90/90, signal3 75/75,
  dlpack 257/257, ENG10's counts.
- CARRY-I1-F1 GPU: 21 of 21 lines (fork branch `carry-i1`, `8b1df890d`).
- Reviews (`REVIEW_RECEIPT.json`): CARRY-PROM-REV1, Gemini 4 Carbon high, blind, the whole product diff from main:
  0 blocking, 0 major, 2 minor, 1 nit, all fixed in F1. CARRY-PROM-REV2, Claude Opus 5.6, blind confirm of the F1
  diff: 0 findings. Each reviewer is a different model from the authors of the diff it read.
- Module to install: sha256 `4a839892c005b31b291ae69de5a030d1422e31a358baaf2a9159d1e50aea8809`, built by CARRY-PROM-S1
  from a git archive of `49a8a03f7` (`artifacts/carry_prom_s1/BUILD.json`). Its four build inputs
  (`tensor_cuda/CMakeLists.txt`, `src`, `include`, `tensor_cuda`) have the same git trees at the branch tip. sm_89
  only; NEEDED and RUNPATH entries equal the installed engine's.

**Scope.**
- Covers: the five product files and the tests above; the harness scripts, orders and receipts on the branch; the
  CHANGELOG entries; the install of module `4a839892` as production's engine module.
- Does not cover:
  - tc_signal's module (unchanged; stays `b8f39587`);
  - a test that pins the packed-table refusal behind the switch on the dense path (REV2 observation, registered as a
    coverage gap);
  - the session, EB3/EB4 entries, D1 and the raw natives (their carry is unchanged);
  - W1B-DEFAULT-SKIP, FIX-WINDOW-REST, EXIT-DIAG-GPU-LATE and the other open register rows;
  - consumer code and any project switching to these routes.

**Approval.** The owner replied through Ember on 2026-12-29, Discord message 1587472826477051979. Reply, verbatim:
"A— make it so". Option A: merge carry-prom into production and install its engine, then check the GRAPA, GRM and
Voice imports in a window agreed with GRM.

**Install and rollback.** Merge and install happen in one step. The swap checks that HEAD is the merge commit and that
its tree equals this record's commit, then checks the module's sha256. It copies the module into place and keeps the
previous one as `_tensor_cuda...so.pre-<stamp>-faafc5fc`. Checks after the swap: no-device import from the production
path, a GPU smoke under forge-gpu-run, the ENG10 parity groups on a git archive of the merge with the installed module,
and consumer import checks. To roll back, rename the kept module back into place.
