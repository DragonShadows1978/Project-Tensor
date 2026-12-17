# ENG8P-S4 report (Claude Sonnet 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG8P_S4_STALE4_RETIRE.md` (`2c950af3f`). The seat's check outputs are copied beside this file from
`/tmp/eng8ps4_checks/`. Lead verification on disk: one file changed, 0 added and 11 deleted lines, both function
definitions removed, 31 top-level tests remain, `py_compile` exits 0.

---

**Verdict: S1, S2 and S3 all pass.** The only edit is `tensor_cuda/tests/test_eng8h_host_guard.py`, with 11 lines
deleted (the order's functions, decorator and blank lines).

The baseline is `HEAD` (2c950af3f). Its copy of the file is identical to the `3be5de6f7` copy:
`git diff 3be5de6f7 HEAD -- <file>` is empty, saved as `/tmp/eng8ps4_checks/baseline.txt`.

**S1** (`S1_stat.txt`, `S1_diff.txt`)

```
 tensor_cuda/tests/test_eng8h_host_guard.py | 11 -----------
 1 file changed, 11 deletions(-)
```

The diff removes `test_f3_cross_entropy_empty_host_onehot_refused_before_any_call` with its parametrize decorator
(rows `xent_2x0_2x0_fp32`, `xent_2x0_2x0_fp16`, `xent_2x1_1x0_fp32`) and
`test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept`, plus the separating blank lines (full hunk in
`S1_diff.txt`). Two blank lines remain before `CHILD_F4`.

**S2** (`S2.txt`, script `s2.py`)
- Top-level `test_*` functions went from 33 to 31.
- Removed: `test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept` and
  `test_f3_cross_entropy_empty_host_onehot_refused_before_any_call`. Added: none.
- The order of the remaining 31 is preserved.
- Functions whose source text changed (`ast.get_source_segment`, all top-level functions): none, `[]`.
- Top-level nodes that are not functions (child scripts, tables, imports, helpers, the fixture) are identical before
  and after.
- The two removed names sat between `test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace` and
  `test_f4_cross_entropy_host_onehot_refused_before_any_call`.
- The retired IDs are `xent_2x0_2x0_fp32`, `xent_2x0_2x0_fp16`, `xent_2x1_1x0_fp32` and the single broadcast-error row
  (4 IDs). The F3 child-script rows were left in place, as the order says.

**S3** (`S3.txt`): `python3 -m py_compile` on the edited file gave `S3 exit=0`.

`git status --short` shows only ` M tensor_cuda/tests/test_eng8h_host_guard.py`.

**Deviations:** none. No suite (ENG8-M1 runs it), no build, no GPU, git read-only. No files deleted.

**Changelog entry:** 2026-12-17, ENG8P-S4. Removed the four ENG8H-F3 cross-entropy rows (two functions) from
`test_eng8h_host_guard.py`, because ruling R-HI1 makes `cross_entropy` refuse a host onehot at its first guarded call.
The F4 rows `test_f4_cross_entropy_host_onehot_refused_before_any_call` (2x0_2x0_fp32, 2x0_2x0_fp16, 2x1_1x0_fp32,
2x3_2x0_fp32) hold the replacement expectations. This retires ENG8H-STALE4.

**Prior art:** no prior art known to me (a test-row deletion plus an `ast` source-text comparison).
