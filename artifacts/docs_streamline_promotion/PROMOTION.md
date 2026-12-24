# Docs streamline promotion record: README, changelog and a tidy root

**Change.** Branch `docs-streamline` of the APA fork onto production main `5a1d4859`. It is documentation and file moves
only:
- `README.md` rewritten to lead with Adaptive Precision Attention and its newest path, `tensor_cuda.ApaDecodeSession`,
  then how APA got here, the build, the engine, the evidence, the limits and a repository layout table;
- a new project `CHANGELOG.md`, one entry per production merge, newest first, through ENG9 (`5a1d4859`);
- `docs/APA.md` section 9 (the decode session), a note in `docs/ENGINE_BUILD_LOG.md` on where later installs are
  recorded and what is installed now, a line in `docs/LEGACY_TENSOR_GPU_V2.md`, the status line of
  `tensor_cuda/README.md`;
- 19 CuPy-era files moved from the root to `legacy/` with `git mv` (history kept), plus `legacy/README.md` and an empty
  `legacy/__init__.py`;
- `pyproject.toml`: the license field changed from MIT to AGPL-3.0, matching `LICENSE`.

**Why.** The owner asked to streamline the public repository: update the README and changelog, put the most advanced
APA path front and center, and tidy the root.

**What changes for callers.** Nothing imports the moved files: no tracked code in this repository, and no code in the
three consumer repositories. An unscoped `pytest` from the repository root collects the same 64 legacy test IDs as
before, now under `legacy/`, with or without the root on `PYTHONPATH`; the empty `legacy/__init__.py` keeps their
import of `tensor_gpu_v2` working. No engine source, test, build or default changes.

**Scope.**
- *Covers:* the files above.
- *Does not cover:*
  - the engine, its tests and its builds (unchanged);
  - older documents this change does not touch, including `docs/SUPPORT_MATRIX.md` (last updated 2026-08-04, and the
    README now says so);
  - the third option offered (stop tracking internal records such as `artifacts/`), which the owner did not choose.

**Cross-model review.** Claude Opus 5.5 (the lead) wrote the change.
- **REV1** (Gemini 4 Carbon high via agy, `c1989a54f`): 0 BLOCKING, 0 MAJOR, 5 MINOR, 2 NIT. It found no import of a
  moved file anywhere, and every decode-session number matched its receipt. The findings were a changelog hash that
  covered only part of its entry, the DS1 speed range's scope, the legacy notes' dates, the moved tests' imports under
  an unscoped run, the decode-session speed being whole-model time in a Transformers harness, a missing layout row, and
  the admitted profile's full conditions.
- **Fixes** (`6f7c9b599`): all seven.
- **REV2** (Codex `gpt-6.3-astra`, a confirm of the fix diff `c1989a54f..6f7c9b599`): F-01 to F-07 all FIXED, no new
  findings; its own collect-only check matched. Both runs were served on the requested model. See `REVIEW_RECEIPT.json`.

**Lead checks.**
- 116 relative links and anchors in the changed documents resolve.
- The moved tests' collection, compared in three trees (`5a1d4859` root layout, the new layout without and with
  `legacy/__init__.py`): 64 IDs at the root; without the file, a run without `PYTHONPATH` collected 30 with 4 import
  errors; with it, the same 64 IDs under `legacy/` in both modes.
- The commit screen for the public remote passed on every commit.

**Approval.** In session, 2026-12-21 11:45 EST, answering "How far should streamline go?" (A docs only; B A plus moving
the CuPy-era root files into `legacy/`; C B plus no longer tracking internal records), verbatim: "B is good. All of A
plus  tidying up the root." The draft was shown before any commit. Go, in session 2026-12-24 08:47 EST, verbatim:
"Go. I'd approved".
