# ENG9C-F1 GPU lines: lead note on the verdict

All nine staged lines ran under forge-gpu-run, one at a time in the P2 gap, and each exited 0 with a `RESULT.json`.
`scripts/eng9c_f1_gpu_verdict.py` exited 1. `GPU_VERDICT.json`: `gf1_values`, `gf4_D`, `gf8_voice` and `gf8_grapa` PASS;
`gpu_D` FAIL.

**The registered gpu_D bar is met.** The F1 order (`orders/ENG9C_F1_REV1_FIXES.md:89`) registers "the GPU suite per
test ID on D against ENG9-C's gpu_C series, 0 unexpected outside the registered IDs". In `GPU_COMPARE.json`, C has 7,270
IDs and D has 7,310. There are 40 differences, all registered, and 0 unexpected. 45 registered outcomes were checked
with 0 mismatches, and both sides have 113 failures.

**Why the verdict script says FAIL:** the seat added a failure-message rule to the compare (report, deviation 3). It
fails on one message, an inherited failure that fails on both builds for the same reason:
`tensor_cuda/tests/test_eng1.py::test_e6_terrain_writes_nothing` asserts at `test_eng1.py:840` that the suite tree is a
git checkout, and it is not one.
- git's error text depends on where the tree sits. ENG9-C's gpu_C tree was `/tmp/eng9c_tree_C`
  (`scripts/eng9c_gpu_line.py:16`), on the root filesystem: "not a git repository (or any of the parent directories)".
- F1's gpu_D tree is `/mnt/ForgeRealm/tmp/eng9cf1_tree_D`, on a separate mount, so git adds "Stopping at filesystem
  boundary".
- The assertion, the line and the cause are the same on both sides. This is not an engine difference.

**Classification:** a harness calibration gap in the seat's message normaliser, which was calibrated on CPU series
whose trees sat on one filesystem. It is not a product defect, and no re-run is needed.

**Carry:** in the ENG9 merge check, put both compared trees on the same filesystem, or have the normaliser map git's
not-a-repository text.
