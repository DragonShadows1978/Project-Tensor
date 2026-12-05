# TV1 round 2 F1: the lead's L160 re-run on the lead's own commit

Commit `e2768ea55` (TV1 F1 with Amendments 1 and 2), exported with `scripts/tv1r2_f1_export.py --arm after`, no patch
(`EXPORT_e2768ea55.json`). The export's own scripts, committed plan and committed cumulative intended list were used.

- **G2, the strace read audit** (`G2_LEAD_e2768ea55.json`): `passed: true`, `patch: null`, 22 runs, 0 flags.
- **G3 CPU** (`G3_COMPARE_LEAD_e2768ea55_r3.json`): `passed: true`. 0 unexpected IDs, 0 collection changes, 0 missing lab
  IDs, 0 rewrite failures. 6,179 before IDs and 6,129 after IDs.
  - The before arm is Build B's F1 receipt (`G3_CPU_BEFORE_F1.json`, an export of `7a21f68e`), reused because Build B
    does not change.
  - The after arm is the full suite (`tensor_cuda/tests`, `tc_signal/tests`), with `test_terrain_render.py` ignored as
    the before arm did (TV1 order L40: that file writes tracked files).
- **Lead slips on the way:**
  - Run 1's G3 wrote its output outside the bwrap-writable dir, so no result was written.
  - Run 2 left out the terrain_render ignore, giving 152 unexpected phases from that one file only
    (`G3_COMPARE_LEAD_e2768ea55.json`, kept).
  - Run 3 matches the before arm, and it is the receipt.
- The run scripts and the 9 MB after-arm file are held back with their sha256 in `LEAD_HELD_BACK.txt`.
