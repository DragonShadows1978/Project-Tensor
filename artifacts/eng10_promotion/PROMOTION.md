# ENG10 promotion record: the EB3/EB4 stored-norm guard, append revisions, and clean-checkout and load-proof tests

**Change.** Branch `eng10` of the APA fork onto production main `0e3fecfe0`, which has not moved since the branch was cut.
There is no assembly merge: the round (`351f1e4d6`), its four fix rounds (ENG10-F1 `745134a55`, F2 `5051eb663`,
F3 `f8e6cf65d`, F4 `333563221`), their receipts and four review receipts sit in one line on top of main, followed by
this record and the CHANGELOG entries.

The product diff from main is 5 engine files (+27/−9): `tensor_cuda/src/apa_spo/eb3.cuh`, `eb4.cuh`,
`packed_launcher.cuh`, `tensor_cuda/src/bindings.cpp` (two docstring lines) and `tensor_cuda/tensor_cuda/__init__.py`
(one docstring). No tc_signal source or package file changes. The round's test changes cover:
- `tests/test_bp_kernel_3.py` and `tests/test_bp_kernel_4.py`;
- in `tensor_cuda/tests/`: `test_eng1.py` and `test_dlpack.py`, plus five new ENG10 tool and row tests;
- in `tc_signal/tests/`: `test_fix5_findings.py`, `test_fix6_findings.py` and `test_fix7_findings.py`.
The rest is the ENG10 harness scripts, orders and receipts under `artifacts/eng10*`. docs/APA.md non-finite clause 3
now names every packed route (R-E4).

**Why.** The owner's standing direction is that real defects are fixed, never waived. The register carried:
- **EB-NORM-GUARD** (ENG9 S0-B O1): EB3 and EB4 loaded caller-stored key norms with no non-finite guard, so a
  hand-built packed cache with an infinite stored norm gave finite wrong rows on those decode routes. APA-P1 clause 3
  says such a key makes every row that reads it non-finite. The engine's own prepare already writes the NaN sentinel,
  so only caller-built caches were affected.
- **APPEND-REVISION** (ENG9-C R-S3): `packed_append`, `packed_append_pitched` and `_session_append` wrote codes and
  scales without bumping their Storage revisions, so the ENG9-C saved-revision check could not see those writes.
- **CLEAN-EXPORT-FAILS** (ENG9 S0-B O2): four test IDs failed on any clean checkout (an untracked 84 MB reference
  file, two engine source pins moved by promoted rounds, and a `.git` dependency).
- **FIX7-EXIT-WINDOW** (found by ENG10's own GPU lines): exit-hook tests used fixed sleeps that a loaded machine could
  outlast. They failed on the previous build too.

**What changes for callers.**
- A hand-built packed cache whose stored key norm is non-finite now gives non-finite rows on EB3 and EB4 (compact and
  pitched, and `ApaDecodeSession`) for every row that reads that key. Every other row, and every clean run, is bit for
  bit the previous build.
- After a successful non-empty append, the codes' and scales' revisions move by one. A backward whose saved inputs
  include those buffers now refuses (ENG9-C message) if an append wrote them after the forward. Refused calls bump
  nothing.
- No signature, default or return change.

**Evidence.**
- CPU, round 1: G0, G1, G5 and G6 passed. G6 compared per test ID against the previous build: B 3,500 IDs and E 3,502;
  the 6 registered failures now pass, 2 new tests pass, and the unexpected set is empty.
- GPU, lead-run (receipts `00f6c2ab8`, `21eac8114`):
  - G2 passed on 453 of 453 poisoned-norm cases, with clean rows bitwise equal to B. Witnesses on B show the guard
    changes something at bulk_copy, bulk_swap and bulk_stats.
  - G3 passed.
  - Mutants mE1 to mE4, mA1 to mA3 and mC2 were killed.
  - G7: the 18 suite lines passed under amendment A1. Its three exit-hook IDs agree on both arms, and r1's FAIL is
    kept in the record.
- Fix rounds: F1 (H0 to H7 passed; seven mutants killed), F2 (K0 to K7 passed; mG1 to mG4 killed), F3 (K0 to K6
  passed; mH1 to mH5 killed), F4 (K0 to K6 passed; mI1 to mI3 killed). F1's eight GPU lines were superseded by F2's plan before
  they ran. The lead ran each later round's eight lines (terrain parent, signal2 and signal3 pairs, dlpack pair). F2's
  bar failed on one timing check: an exit diagnostic line printed 0.4 s late. F3 replaced that check with the documented
  schedule, and the F3 and F4 verdicts are PASS (`8f6f9b86a` for F4). Register EXIT-DIAG-GPU-LATE stays open as an
  observation.
- Reviews (see `REVIEW_RECEIPT.json`): four blind reviews by Gemini 4 Carbon high, a different model from both authors.
  REV1 found 0 blocking and 1 major, the major being a lead registration fault closed by ruling R-A2'. Every minor from
  REV1 to REV3 was fixed in F1 to F4, and REV4 found 0 at any severity.
- Module to install: Build E, sha256 `faafc5fc28bf94723e45ab55237987332d000418e724d6fe10e04537b0899918`
  (`artifacts/eng10/recheck/BUILD_E.json`). Its 49 recorded source files equal the branch tip's, and `CMakeLists.txt`
  is unchanged from main. The module is sm_89 only, and its NEEDED and RUNPATH entries match the installed engine's.

**Scope.**
- Covers:
  - the five engine files above and the three entries' revision behaviour;
  - the test and harness files listed;
  - the CHANGELOG entries and the APA.md clause 3 sentence;
  - the install of Build E as production's engine module.
- Does not cover:
  - tc_signal's module (unchanged; stays `b8f39587`);
  - GPU speed (not measured; one `isfinite` per stored-norm load on the EB3 and EB4 bulk paths);
  - W1B-DEFAULT-SKIP, PX1-SP-CARRY, FIX-WINDOW-REST, EXIT-DIAG-GPU-LATE and the other open register rows;
  - consumer code.

**Approval.** The owner replied through Ember on 2026-12-26, Discord message 1586486796152344597 at 20:52:07 UTC. Reply,
verbatim: "A— let it rip at convenience". Option A: merge, then install on GRM's go once its Q08 run is done, keep
today's engine for rollback, and run import checks for GRM, GRAPA and Voice.

**Install and rollback.** Merge and install happen in one step. The swap checks that HEAD is the merge commit and that its
engine paths equal the branch tip's, then checks Build E's sha256. It copies Build E into place and keeps the previous
module as `_tensor_cuda...so.pre-<stamp>-bf2318ae`. Checks after the swap: no-device import from the production path, a
GPU smoke under forge-gpu-run, the ENG10 lane test files on a git archive of the merge with the installed module, and
consumer import checks. To roll back, rename the kept module back into place.
