# TV1 promotion record: production tests that run from a clean checkout

**Change.** Tests only; no engine code changes, so no install. TV1 round 2 (branch `tv1r2`, last commit `f5d665bb1`)
merged onto production main `d92d6108` as branch `tv1merge` (trial merge `eb93c20a5`, no conflicts; its diff against
`d92d6108` equals TV1's branch delta byte for byte). The product-side diff is 23 files in `tensor_cuda/tests/` and
`tc_signal/tests/` (+136/−545), including the new helper `tensor_cuda/tests/support/tv1/registrations.py`. The rest is
TV1's scripts (`scripts/tv1r2_*`, `scripts/tv1merge_gpu.py`), lab files beside their receipts, receipts, orders and
CHANGELOG entries in `tensor_cuda/CHANGELOG.md`.

- Production's suite had tests that read files git does not track (old build records, receipts, captures), so a fresh
  checkout could not run them.
- 26 test IDs now build their cases in code against the current engine or generated inputs.
- 50 test IDs that only check GraftRepository code or old experiment history move to lab files outside the default run
  (registered in `artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json`).
- 45 tc_signal native diagnostics come back with a named skip when the engine build is absent.
- 12 LSTM tests check Voice's pinned fixture folder (Voice pinned it in place).

**Scope.**
- *Covers:* the default production suite on CPU and GPU, from a clean checkout.
- *Does not cover:*
  - the 50 moved tests, which no longer run by default (they test code outside the engine);
  - the read audit's strictness on this machine (it flags Python's own start-up files; register item);
  - REV4's three NITs (TV1R4-F01 to F03) and REV3's non-blocking items (TV1R3-F04/F06/F07/F08);
  - ENG6's regression test compiles its preload into a fixed `/tmp/eng6_shim` folder (new hardening item).

**Cross-model review coverage.** See `REVIEW_RECEIPTS.md`: REV1 (Claude), REV2 (Codex, of the Claude round F1),
REV3 (Claude), REV4 (Claude, confirm), each by a model other than the round's author. REV4: 0 blocking, 3 NITs.

**Gate evidence (TV1 against `7a21f68e`).**
- G1: 49 of 49 planted mutants killed by the rewritten tests (F3).
- G3 CPU and GPU comparisons: every ID passing on production still passes; on the GPU 6,971 before and 6,921 after IDs,
  the 50 registered moves, 20,770 phases, 0 unexpected (`f5d665bb1`).
- Lead L160 replay on an export of F3 (`8db49f6c8`).

**Merged-tree check (TV1 on production main `d92d6108`, after ENG6 merged).** Order `TV1_MERGE_CHECK_M1.md`:
- CPU suite per test ID with TV1's own tools, both arms on the same products built from `d92d6108`: 6,386 before and
  6,336 after IDs, the 50 registered moves only, 18,859 phases, 0 unexpected; all 154 ENG6 test IDs equal
  (`b294353cc`). The lead's L160 replay on a git archive of `dd6922529` reproduces it.
- Clean-checkout reads of ENG6's new test file: Python audit 0 undeclared reads (seat); the lead's strace run shows no
  read of untracked checkout data (the audit's flags are system paths and compiler probes).
- GPU comparison on the shards holding TV1's changed test files and ENG6's test file: 1,276 before and 1,226 after IDs,
  the 50 moves, 3,672 phases, 0 unexpected (`dd6922529`).

**Approval.** Asked 2026-12-01 14:19 EST via Ember (`20261201-141944_Project-Tensor_tv1-merge-decision.md`):
A = merge TV1 into production now (tests only); B = keep it in the fork for now. Reply 2026-12-01 22:19:45 EST
(Discord 1577524649779138681, via Ember, author verified), verbatim: "A — works for me."
