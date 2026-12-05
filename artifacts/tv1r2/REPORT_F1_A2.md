# TV1 round 2 F1 Amendment 2 report

## TV1-R2-F1-A2 report (Claude seat): PASS. G2 now has 0 flags on all 22 files; G3 and G4 pass

NF2 (`test_a7_pool_on_before_load_and_june_flags`) is moved to the a7 lab file under your option A ruling. Its code is copied with an identical AST, it is removed from production, and its triage row is updated. Nothing else changed.

**Export used by every gate:** `/tmp/tv1r2f1a2_export_8561b507796a_p2f38897ab49b`.
- It is `git archive 8561b507796ac737895e6616e50eea9850485daf` (HEAD) with `artifacts/tv1r2/f1/SOURCE_F1A2.diff` applied by `patch -p1` inside the export.
- **Patch sha256:** `2f38897ab49b6db4cf4bc1c3d2eafa7fa8efa412d550796bceaee96331059af7`.
- **Build B export:** `/tmp/tv1r2f1a2_export_7a21f68e4509` (`7a21f68e4509134ca301b625756552aabedeed85`).

**Where each receipt records the commit and patch:**
- G2 and G4 record the commit and patch sha256 inside the receipt.
- The suite-run and comparison receipts record the export path, which names both.
- To cover every receipt, I added `EXPORT_RECORD_F1A2.json` (sha256 `0dc29f1b…`). It holds both export records (full commit, patch sha256) and the sha256 of each receipt.

| Gate | Verdict | Receipt (`artifacts/tv1r2/f1/`) |
|---|---|---|
| G2 | **PASS**: 22 runs, 0 flags, `passed: true`, audit exit 0 | `G2_READ_AUDIT_F1A2.json` |
| G3 CPU | **PASS** (the a7 file; the L118 history files) | `G3_CPU_COMPARE_F1A2.json`, `L118_CPU_COMPARE_F1A2.json` |
| G4 | **PASS** | `G4_AST_COLLECTION_F1A2.json` |

### G2
- The F1 plan and audit ran unchanged (`G2_PLAN_F1.json`, `scripts/tv1r2_f1_audit.py`, identical to HEAD).
- `test_apa_sp4g_a7`: exit 0, **0 flags**. Amendment 1 had 6.
- Every other run has 0 flags. The exit codes are the same as F1 and Amendment 1: 0, with 1 for sp4g_a4 and sp4g_a5 and 5 for the six tc_signal runs.

### G3 CPU
The runner for both arms is the export's own `tv1r2_suite.py` (sha256 `1efefd91…`), because Build B has no runner.

**a7 file:**
- Before: `1 failed, 29 passed in 0.56s`.
- After: `28 passed in 0.31s`.
- Lab collection: `2 tests collected`, both a7 lab IDs, NF2 included.
- NF2 passed on Build B; it is absent after.
- Comparison, using the narrowed list `INTENDED_SCOPED_G3_F1A2.json` (2 rows):

`{"passed": true, "unexpected": 0, "collection_changes": 0, "missing_lab_ids": 0, "retired_present": 0, "default_lab_ids": 0, "rewrite_failures": 0, "rewrites_not_collected": 0, "returned_missing": 0, "excused_product_skips": 0, "unexcused_product_skips": 0, "counts": {"before_ids": 30, "after_ids": 28, "compared_phases": 90, "affected_ids": 2}}`

**L118 files** (sp4g, a3–a6):
- Before: `11 failed, 118 passed`.
- After: `4 failed, 119 passed`.
- Comparison: `{"passed": true, "unexpected": 0, ... "counts": {"before_ids": 129, "after_ids": 123, "compared_phases": 387, "affected_ids": 8}}`.

### G4
`{"passed": true, "lab": 51, "lab_missing": 0, "root": 6616, "moved_in_root": 0}`
- **NF2:** `lab_ast_equal: true`, `in_production: false`.
- **a7 file against `7a21f68e`:** only 2 functions removed (NF2 and the earlier registration-grid move), nothing added, nothing changed.
- **Default collection:** 6616 IDs, one fewer than Amendment 1's 6617. 28 a7 IDs, NF2 not among them.
- **Lab:** collectable explicitly, 51 IDs (50 before plus NF2).
- The single extra lab ID, `[file_bytes]`, is unchanged from F1.

### Census
- In the a7 file, NF2 is the only caller of the SP4G loader `base.Model` (it was at line 253).
- `base.resident` at lines 192 and 197 is not the loader.

### Triage
The NF2 row in `TRIAGE_R2.csv` was rewritten in place, with CRLF kept:
- `unresolved` → `retire-to-lab`;
- a2_rule 6 → 2;
- lab `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py`.

The table still has 431 rows.

### Deviations
- None.
- No script was repaired, so 0 of 3 repairs are used.
- F1's `make_labs_F1.py` rewrote all 14 lab files, but `sha256sum -c` shows 13 are byte-identical; only the a7 lab changed.

### Lead's commit (code paths: `artifacts/tv1r2/f1/PATHS_F1A2.txt`)
- `tensor_cuda/tests/test_apa_sp4g_a7.py`
- `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py`
- `artifacts/tv1r2/TRIAGE_R2.csv`
- `artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json`
- `artifacts/tv1r2/f1/INTENDED_SCOPED_G3_F1A2.json`
- `artifacts/tv1r2/f1/INTENDED_SCOPED_L118_F1A2.json`
- `artifacts/tv1r2/f1/PATHS_F1A2.txt`

**Receipts to force-add** (all under `artifacts/tv1r2/f1/`; the JSON and log files are git-ignored):
- `SOURCE_F1A2.diff`
- `EXPORT_RECORD_F1A2.json`
- `G2_READ_AUDIT_F1A2.json`
- `G3_CPU_{BEFORE,AFTER}_F1A2.{json,log}`
- `G3_CPU_LAB_COLLECT_F1A2.json`
- `G3_CPU_COMPARE_F1A2.json`
- `L118_CPU_{BEFORE,AFTER}_F1A2.{json,log}`
- `L118_CPU_COMPARE_F1A2.json`
- `G4_AST_COLLECTION_F1A2.json`

### L160: `git status --porcelain --untracked-files=all`
| Status | Path | Mark |
|---|---|---|
| ` M` | artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py | commit |
| ` M` | artifacts/tv1r2/TRIAGE_R2.csv | commit |
| ` M` | tensor_cuda/tests/test_apa_sp4g_a7.py | commit |
| `??` | artifacts/tv1r2/f1/PATHS_F1A2.txt | commit |
| `??` | artifacts/tv1r2/f1/SOURCE_F1A2.diff | commit (receipt) |
| `??` | artifacts/tv1r2/FILES_WRITTEN_R3.tsv | was there before me; not mine |
| `??` | tensor_cuda/build-tv1r2/** (355 files) | was there before me; scratch build products |
| `!!` | the 3 `INTENDED_*_F1A2.json` files | commit (force-add) |
| `!!` | `EXPORT_RECORD_F1A2.json`, `G2_*`, `G3_*`, `L118_*` and `G4_*` `_F1A2` files (14) | commit (force-add) |

**Scratch, not for commit:** `/tmp/tv1r2f1a2_*` (exports, run directories, G2 and G4 scratch). I also reused `/tmp/tv1r2f1a1_scratch/run_suite.sh`.

### Prior art
- AST identity of moved code: Python `ast` (2008).
- Process-tree file tracing: strace (1991).
- Hermetic test trees: Bazel sandboxed tests (2015).
- Narrowing the per-ID comparison's intended list to the files run: no prior art known to me.

### CHANGELOG entry
2026-12-01, TV1-R2-F1-A2 (Claude seat), under `orders/TV1_R2_F1_A2_NF2_TO_LAB.md` (`8561b5077`). Commit pending (lead).
- **What changed:** `test_a7_pool_on_before_load_and_june_flags` moved to `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a7.py`, AST-identical to `7a21f68e`, under A2.1 rule 2.
- **Ruling:** lead option A. The code under test is the SP4G loader, which imports and pins GraftRepository's adapter. A1.3 is withdrawn.
- **Result:** the G2 strace audit has 0 flags on all 22 files.

---

## Lead notes (2026-12-01)

Filed verbatim by the lead (extracted from the seat's final message).

- **Verified by the lead:** the three changed code paths equal HEAD `8561b5077` plus `SOURCE_F1A2.diff`, with 0
  mismatches.
- **Accepted:** G2 0 flags on 22 files, and G3 and G4 PASS on the export.
- **Next (L160):** the lead re-runs G2 and the G3 CPU comparison on a `git archive` export of the lead's commit, then
  re-stages the GPU lines on that commit.
