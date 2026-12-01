# ENG6-F3: lead L160 re-run on the lead's commit 1f0e52713 (2026-12-01)

Method: `git archive 1f0e52713` exported to /tmp. The export's own scripts did the work (lead driver
`eng6_f3_l160.sh`, kept in the lead's scratch):
- `scripts/eng6_build.py EF4` rebuilt EF4 from the export's sources;
- G1 ran `tensor_cuda/tests/test_eng6_operand_contracts.py` on the CPU lane against that module;
- `scripts/eng6_suite.py leadl160 EF4` ran G4's CPU half.
Build B's G4 record is the seat's committed `g4/cpuh_B/outcomes.json`; Build B does not change.

- **Sources:** the export's EF4 source map sha256 is `ec0b3ad6230cce944b9e0457966209edf610ad9d29b60f435ea69154c8b89203`,
  equal to the seat's `BUILD_EF4.json`. So the commit holds exactly the sources the seat gated. The module sha256 is
  `ac3c206f…`, against the seat's `a27ad205…`: the build directory differs, and nvcc writes a path hash into
  internal-linkage names.
- **G1:** 154 passed, 0 failed (`G1_LEAD_1f0e52713.xml`).
- **G4 CPU:** 5,919 IDs, the same ID set as both seat records. 5,917 outcomes equal Build B's and the seat's EF4 record.
  Two differ, both from the export environment:
  - `test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge` failed with its own wall-clock
    rail (`A5_COOPERATIVE_WORKER_RAIL`) at load average about 41. Run alone on the same export and module it passed
    (1 passed in 33.83 s). The same ID flipped between the seat's F2 and F3 sessions.
  - `test_eng1.py::test_e6_terrain_writes_nothing` needs a git checkout: it detects writes with `git status`, and the
    export has no `.git`. On a detached checkout of `1f0e52713`, with the module built from the identical sources, it
    passed (1 passed in 95.94 s).
- The collection error (`test_selector_accuracy.py`, which reads `sys.argv`) is the same as in both seat records.

**Verdict: L160 PASS** for G1 and G4's CPU half on the lead's commit.
