# APA-DS1 port promotion record: capacity-backed (pitched) K/V decode entries

**Change.** The DS1 port lane (`apa-ds1port`, product last changed at `4e3147e51`) merged onto production main
`2ae7d04ff`. The promotion tree is `49f53e558`. On top of it, the ds1merge branch adds the production tests and,
through the merge `45f49cf86`, the A15/r15 receipts. Neither of those changes an engine path. The product and test diff
from main is 9 files in `tensor_cuda/` (+535/−57, not counting `CHANGELOG.md`):
- **product (7 files):** `include/tc/ops.h`, `src/bindings.cpp`, `src/apa_spo/eb3.cuh`, `eb4.cuh`, `packed.cuh`,
  `packed_launcher.cuh` and the package `__init__.py`;
- **tests (2 files):** the new `tests/test_apa_ds1_pitched.py` and two stub rows added to `tests/test_apa_p1f1_cpu.py`.

The rest of the merge is receipts under `artifacts/apa_ds1port*`, `artifacts/ds1*` and `lead/`, the orders, and the
lane's harness scripts (`scripts/apa_ds1port_*`).

Why: the owner's decode speed target is within 1.x of flash. Main copies the K/V prefix on every decode step: AB-1
measured 31.7 of 39.7 ms per token at 32K on Qwen3-1.7B. DS1 removes that copy by letting decode read K and V in place
from a capacity-sized buffer, with a row pitch and a visible prefix S.
- **New entries:**
  - `apa_eb3_pitched` and `apa_eb4_pitched`, which take independent row strides for K, V, VI and VS and a required
    `valid_rows`;
  - `ApaSpq1Workspace.append_pitched`, which validates the new K rows (and optional V rows) and enqueues them on the
    operand device, then prepares and packs K before it publishes the prefix and the revision;
  - the native `packed_prepare_pitched`, `packed_append_pitched`, `eb3_run_pitched` and `eb4_run_pitched`.
- **Shared kernels:** compact and pitched share the EB3, EB4 and SPQ1 prepare kernels, which now take runtime row
  strides.
- **Binding:** the first pitched decode after a compact prefill copies the prefill rows into the capacity buffer once.
  It then binds the backing buffer's source, revision and generation.
- **Rulings:** C1 to C8 of `orders/APA_DS1PORT_I1_IMPLEMENT.md`.
  - Build B's refusals come first, with B's type and message; the pitch checks follow; `valid_rows` comes last.
  - A refusal before the device makes no CUDA call.
  - The visible prefix advances only after a successful enqueue.
  - Legacy entry signatures, defaults and outcomes are unchanged.

**Scope.**
- *Covers:* the pitched entries and the pitched append, on CPU and GPU, together with the shared compact kernels they
  changed.
- *Does not cover:*
  - **Making pitched decode the default.** That is a later round under ruling C8. Callers that pass no pitch behave
    exactly as on main. As on main, EB3 and EB4 stay experimental entries behind `TC_APA_SP=1`.
  - MEM1 (design ruling 1: DS1 only).
  - Pitched operands for stock `packed_run` and EB2b (ruling C8).
  - The two-device witness. This machine has one GPU, so it is a temporary limitation under ruling A5.4. Its evidence
    is the CPU refusal cases, the code and the blind review.
  - DS1PORT-ARM-TMP-LEAK, a scratch-folder leak in the lane's step harness (not product code; registered).

**Intended API (REV2 DS1PR2-F01, documented at merge).** `packed_append_pitched` keeps two arguments:
- a `tq` keyword: the default is true, and `tq=False` is refused;
- `valid_rows=-1` as the default: it is refused unless it equals S.

Both refuse before any CUDA call.

**Cross-model review coverage.** See `REVIEW_RECEIPTS.md`. Codex seats wrote the product: Astra in rounds 3 and 5 (rounds 1
and 2 stopped before any product edit) and Sol in the A5/A6 round.
- **REV1** (Claude Opus, blind; ds1portrev `cf8f7bdaf`) found no product defect.
  - Its three harness BLOCKERs were fixed in A5.
  - MINOR F03 (the two-device line) is recorded as not runnable on one GPU (A5.4).
  - MINOR F05 (compact timing not measured) became the compact timing lines, A6.1 to A14, which pass in r14 and r15.
  - Its two NITs were fixed in the product in A6.2 and A6.3.
- **REV2** (Claude Opus 5.5) was a confirm review of A6's diff and of the merge onto main. It found 0 blocking findings:
  F01 is documented above, and F02 got production tests in DS1PORT-T1.

**Gate evidence.**
- **r15 on the GPU, the final measurement** (A15, ds1port receipts `2dc411b7a` and `caec9bf2a`, lead L160 `1b2662da7`).
  B is production's installed engine (module `69328dd5`) and P is the module to install (`4766cc2e`). 462/462 lines
  exited as registered on the first attempt.
  - **Correctness (42 lines):** identity, distinct and prefix comparisons are equal in every field group, and the
    logit windows and cells exit 0.
  - **Speed (60 lines; the owner's bar is SP/flash upper95 under 2.0):** 5/5 cells pass. SP/flash per token is 1.083 to
    1.124 (upper95 1.099 to 1.153). SP-tk8/flash is 1.177 to 1.199 (upper95 1.196 to 1.212).
  - **Compact timing, P against B (360 three-arm lines; the lead's bar is upper95 at most 1.05 in every cell):**
    - the A/A null is valid in 10/10 cells;
    - the B band is 0.836 to 0.988 of r7's B;
    - P/B is 0.995 to 1.036, with upper95 1.001 to 1.044.
- **r14:** the same three-arm rule on DS1's own base passed (P/B upper95 0.999 to 1.037; ds1port `6bc3efc72`).
- **Mutants:**
  - DS1's stride and capacity mutants MD1 to MD5 are killed by the new production test on the GPU. MD1 to MD4 fail on
    "EB4 partition bits differ" and MD5 fails on "append codes differ" (`dc8c5b805`).
  - Deleting either non-packed stub fails the R9 test (T1 G3).
- **REV2's witness w1, on module `4766cc2e`:** pitched equals compact bitwise for EB3 and EB4, for both carries and both
  geometries. The pitched append matches, and A6.3's three refusals leave the buffers unchanged (`671b2df71`).
- **Lead L160 re-runs on git archives:** every DS1 round from r6 to r15 (under `lead/`), M1 round 2 (`6e7341b18`) and
  T1 (`42e8dc82d`, `edbcb633a`).

**Cost.** The compact path is the default and the path every current caller uses. Its time per call is unchanged
within the bar: P/B upper95 is at most 1.044, and the largest cell is eb4/q17/2048 at a P/B point of 1.036.
- Six kernel families change their compiled resources (registers or stack), because they take runtime row strides: EB3
  bulk swap, EB3 select-PV, EB4 mixed select, and the three SPQ1 prepare dtypes. A6 recorded them as intended.
- The pitched path's decode cost is the speed result above.

**Merged-tree check (DS1PORT-M1, DS1 on production main `2ae7d04ff` after ENG7 merged).**
- **Trial merge `4917185ca`:** no conflicts. Git auto-merged `bindings.cpp` and `__init__.py`.
  - M1 round 1 was RED as registered: DS1's r9 staging copy of `test_apa_p1f1_cpu.py` shadowed production's module in
    root collection, and 15 IDs were lost (`23f48f0bf`).
  - Promotion tree `49f53e558` leaves that receipt out. This was an assembly change by the lead; no test or product
    content was edited.
- **CPU suite per test ID** (TV1's tools): 6,348 IDs per arm and 18,745 phases, with every error list empty
  (`3676dba58`). The lead's L160 replay reproduces it (`6e7341b18`).
  - With T1's tests laid over, the only difference is the new file in `collection_changes`. It skips without a device,
    as the rule allows (`b9e67e514`, `7b0c33870`; L160 `edbcb633a`).
  - Neither new test file reads an untracked file (T1 G5, strace).
- **GPU comparison on module `4766cc2e`:** 31 lines, 1,525 IDs per arm and 4,415 phases, with every error list empty
  (`671b2df71`).
  - Attempt 1's lines were refused by the adapter's lease guard before any test ran. The guard refuses an unset
    `CUDA_VISIBLE_DEVICES`.
  - The retry, with `CUDA_VISIBLE_DEVICES=0`, is a ledgered deviation from the 75/76/124 retry rule.
- **SASS census (M4):** both builds have the same 62 functions.
  - 47 functions are equal.
  - 15 differ: nine EB3 `select_pv` and six EB4 `select_mixed`. The differences are equal instruction counts with only
    shared-memory offsets changed, because the merged build places the equal-size `mxs` and `dens` shared arrays in
    swapped order.
  - All 16 packed-launcher kernels are equal.
  - That difference is why r15 re-timed the merged engine, and it passed every bar.
- **Main's changes on DS1's path:** two storage-cleanup hunks from main lie on DS1's path, and no auto-merged hunk pair
  is within 20 lines.
  - REV2 checked that DS1's hunks are content-identical to DS1's own diff.
  - It also checked that main's one changed helper on the path (`apa_int4_fixed_partition_layout`) returns the same
    value for every S DS1 accepts (12,153,945 values).

**Install.** Install exactly module `4766cc2e`: the packed build of a git archive of `49f53e558` with the install CMake
configuration, which is the module r15, M3, w1 and T1's GPU lines ran. Keep the previous binaries (`69328dd5`). In the
same step:
- check the import from the production path for Voice, GRAPA and GRM;
- run the regression tests on the CPU lane;
- run a GPU smoke of `test_apa_ds1_pitched.py` in a short lease.

**Approval.** Asked 2026-12-05 23:35 EST via Ember (`20261205-233540_Project-Tensor_ds1-merge-decision.md`):
A = merge and install now, with import checks for Voice, GRAPA and GRM right after, then start the default-switch round;
B = keep DS1 in the fork until the default-switch round is done and merge both together. Reply 2026-12-06 13:09:25 EST
(Discord 1579198092928880722, via Ember, author verified), verbatim: "A— merge it".
