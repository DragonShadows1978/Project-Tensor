# TV1 round 2 F1 Amendment 1 report

## TV1-R2-F1-A1 report (Claude seat): RED. G2 still fails as registered, on NF2 only. NF1 is fixed, and G3 and G4 pass.

NF2 cannot be fixed the way A1.3 says. The code under test needs the real GraftRepository path, so any fake path makes the test fail. Changing only the fake path also leaves two GraftRepository reads that G2 flags. As A2.2 says, I listed NF2 as `unresolved` and left it unchanged. NF1 is moved to the lab, and all 22 G2 files except `test_apa_sp4g_a7.py` are clean.

**Export used by every gate:** `/tmp/tv1r2f1a1_export_c3b82e2079d4_p43e6a2d0094b`.
- It is `git archive c3b82e2079d4be7625a13ac9c5df086682415d19` (HEAD) with `artifacts/tv1r2/f1/SOURCE_F1A1.diff` applied by `patch -p1` inside the export.
- Patch sha256: `43e6a2d0094bf9c9e56165285a9708694a936238d0d0742561b98a6d1fb2642a`.
- HEAD's tree differs from `3bce9ab76` only by `orders/TV1_R2_F1_A1_G2_FLAGS.md` (`git diff --stat`: 1 file, 81 insertions).
- Build B export: `/tmp/tv1r2f1a1_export_7a21f68e4509` (`7a21f68e4509134ca301b625756552aabedeed85`, no patch).

| Gate | Verdict | Receipt (`artifacts/tv1r2/f1/`) |
|---|---|---|
| G2 | **FAIL as registered**: 21 of 22 files have 0 flags; `test_apa_sp4g_a7` has 6 flags (NF2, unchanged) | `G2_READ_AUDIT_F1A1.json` (sha256 `bac1a068…`) |
| G3 CPU | **PASS** | `G3_CPU_COMPARE_F1A1.json` (sha256 `90b09238…`) |
| G4 | **PASS** | `G4_AST_COLLECTION_F1A1.json` (sha256 `1d2883df…`) |

### G2
- The F1 plan and audit ran unchanged: `$E/artifacts/tv1r2/f1/G2_PLAN_F1.json` with `scripts/tv1r2_f1_audit.py`, sha256 `b0639e3c…`, the same as HEAD. Nothing was reclassified as noise.
- `test_apa_sp4g_a2`: **0 flags**. F1 had 15. Exit 0, 16 IDs; F1 had 17.
- `test_apa_sp4g_a7`: the same 6 flags as F1: `newfstatat /mnt`, `/mnt/ForgeRealm`, `/mnt/ForgeRealm/GraftRepository`, `.../core`, `.../core/gemma4_tc.py`, and `openat /mnt/ForgeRealm/GraftRepository`.
- Every other run's exit code matches F1. The 0 / 1 / 5 pattern is unchanged, with 0 missing-input failures.
- Audit result: `passed: false`.

### NF2: why A1.3 cannot hold
- `scripts/apa_sp4g_model.py:78` runs `sys.path.insert(0,'/mnt/ForgeRealm/GraftRepository')`.
- `:80` runs `if Path(gemma.__file__).resolve()!=Path('/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py'):raise Red('WRONG_GEMMA_ADAPTER')`.
- Both run inside `base.Model()`, before any assertion in the test.
- I registered a trial before running it (`NF2_TRIAL_PLAN_F1A1.json`, at 07:15:32Z). It used HEAD exports and the unchanged audit:

| Trial | Test outcome | G2 flags |
|---|---|---|
| fake path `str(tmp_path/'gemma4_tc.py')` (`TRIAL_NF2_tmp_path_F1A1.diff`) | `failed: apa_sp4g_common.Red: WRONG_GEMMA_ADAPTER` | 2: `newfstatat` + `openat /mnt/ForgeRealm/GraftRepository` |
| fake path `str(R/'scripts/apa_sp4g_model.py')`, a tracked path (`TRIAL_NF2_tracked_F1A1.diff`) | `failed: ... WRONG_GEMMA_ADAPTER` | the same 2 |
| A1.3 mutant: real path restored (HEAD) | passed | 6, so G2 kills the mutant |

- My prediction that the file-stat flags would disappear held. I did not write down that the `:78` sys.path insert would keep two directory flags.
- **So no rewrite of the fake path alone can pass G2 or G3.** I did not append the NF2 mutant to `MUTANTS.json`, because no rewrite exists for it to test.
- **Options for the lead:**
  - **A (recommended):** class NF2 as `retire-to-lab` under A1.1. The code under test is the SP4G loader, which imports from GraftRepository's root (`apa_sp4g_model.py:78-79`). This matches its sp4g siblings.
  - **B:** amend A1.3 so the test can also patch the `:80` pin and `sys.path`. This changes more than the fake path, and it leaves the pin's red branch untested.
  - **C:** change `apa_sp4g_model.py`. That file is outside the writable set.

### NF1 (A1.2)
- A2.1 gives rule 5, so `retire-to-lab` as expected. `rail_rows()` (`scripts/apa_sp4g_a2_report.py:19`, `job_path` at `scripts/apa_sp4g_common.py:61`) stats 15 git-ignored, absent `jobs_a1` receipts. The test is experiment-history bookkeeping. Rules 1-4 do not fit.
- The function is removed from `tensor_cuda/tests/test_apa_sp4g_a2.py` (old lines 48-53, the function plus one blank line).
- `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py` was regenerated with F1's `tools/make_labs_F1.py` from `INTENDED_CHANGES_F1A1.json`. The tool rewrote all 14 lab files, but 13 came out byte-identical (`sha256sum -c`); only the a2 lab changed.
- **Lab location:** I used the existing a2 lab file, which matches "the lab file" in A1.2. Its directory `artifacts/apa_sp4g/` contains `jobs_a1/`.
- **Census of `rail_rows()` callers (grep):** `scripts/apa_sp4g_a2_report.py:88` (`render`) and the moved test. Nothing else.

### G3 CPU
**Runs:**
- Before (Build B export): `2 failed, 47 passed in 2.95s`.
- After: `45 passed in 3.39s`.
- Lab collection (explicit, importlib): `4 tests collected`.

**Comparison** on the two files, with the intended list narrowed to those files (`INTENDED_SCOPED_G3_F1A1.json`, 4 rows):

`{"passed": true, "unexpected": 0, "collection_changes": 0, "missing_lab_ids": 0, "retired_present": 0, "default_lab_ids": 0, "rewrite_failures": 0, "rewrites_not_collected": 0, "returned_missing": 0, "excused_product_skips": 0, "unexcused_product_skips": 0, "counts": {"before_ids": 49, "after_ids": 45, "compared_phases": 147, "affected_ids": 4}}`

**The two IDs:**
- NF1: passed before; absent from the after run; present in the lab collection.
- NF2: passed, passed.

**L118** (the sp4g, a3-a6 files whose history tests hash `test_apa_sp4g*.py`):
- `L118_CPU_COMPARE_F1A1.json`: passed true, unexpected 0.
- All four history tests fail with the same reason as F1: `..._HISTORICAL_CHANGED: tensor_cuda/tests/test_apa_sp4g.py`.

### G4
`{"passed": true, "lab": 50, "lab_missing": 0, "root": 6617, "moved_in_root": 0}`
- NF1: `lab_ast_equal: true`, `in_production: false`.
- The a2 file's top-level diff against `7a21f68e` is only the 3 moved functions removed, with nothing added or changed.
- The lab set is F1's 49 plus NF1.
- The root count of 6617 matches F1. `test_apa_sp4g_a2.py` already fails root collection on both F1 and this export (`ImportError ... aggregate_rows`), which is one of the 93 pre-existing errors.

### Triage rows (`TRIAGE_R2.csv`, appended, CRLF kept)
- NF1: `retire-to-lab`, a2_rule 5.
- NF2: `unresolved`, a2_rule 6. The reason and the trial receipts are in the row.

### Deviations
1. The first G3 before-arm runs failed: `can't open file '/tmp/tv1r2f1a1_export_7a21f68e4509/scripts/tv1r2_suite.py'`. Build B has no runner. I re-ran with the export's runner, which has the same sha256 `1efefd91…` (F1 deviation 4 did the same). This is a tool slip in a scratch wrapper.
2. The first comparisons ran against F1's full intended list and showed scope artifacts (46 missing lab IDs, 45 returned IDs not run). I kept them as `*_COMPARE_F1A1_unscoped.json` and re-ran with the list narrowed to the files run. The verdict code did not change.
3. `scripts/tv1r2_f1_g4.py` gained an `--intended` option (the default is unchanged). I made that edit before any gate run. No committed script was repaired after a gate run, so 0 of 3 repairs are used. Items 1 and 2 are yours to count.
4. I gated HEAD `c3b82e207`, not `3bce9ab76`. The trees differ only by the order file.

### Lead's commit (code paths: `artifacts/tv1r2/f1/PATHS_F1A1.txt`)
Code paths:
- `tensor_cuda/tests/test_apa_sp4g_a2.py`
- `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py`
- `artifacts/tv1r2/TRIAGE_R2.csv`
- `artifacts/tv1r2/f1/INTENDED_CHANGES_F1A1.json`
- `scripts/tv1r2_f1_g4.py`
- `artifacts/tv1r2/f1/NF2_TRIAL_PLAN_F1A1.json`
- `artifacts/tv1r2/f1/G2_TRIAL_PLAN_A7_F1A1.json`
- `artifacts/tv1r2/f1/TRIAL_NF2_tmp_path_F1A1.diff`
- `artifacts/tv1r2/f1/TRIAL_NF2_tracked_F1A1.diff`
- `artifacts/tv1r2/f1/PATHS_F1A1.txt`

Receipts to force-add (all under `artifacts/tv1r2/f1/`; most are git-ignored):
- `SOURCE_F1A1.diff`
- `G2_READ_AUDIT_F1A1.json`
- `G3_CPU_{BEFORE,AFTER}_F1A1.{json,log}`
- `G3_CPU_LAB_COLLECT_F1A1.json`, `G3_CPU_LAB_COLLECT_F1A1_a2only.json`
- `G3_CPU_COMPARE_F1A1.json`, `G3_CPU_COMPARE_F1A1_unscoped.json`
- `L118_CPU_{BEFORE,AFTER}_F1A1.{json,log}`
- `L118_CPU_COMPARE_F1A1.json`, `L118_CPU_COMPARE_F1A1_unscoped.json`
- `INTENDED_SCOPED_{G3,L118}_F1A1.json`
- `G4_AST_COLLECTION_F1A1.json`
- `NF2_TRIAL_{TMP_PATH,TRACKED,MUTANT_REAL_PATH}_F1A1.json`

### L160: `git status --porcelain --untracked-files=all`
| Status | Path | Mark |
|---|---|---|
| ` M` | artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py | commit |
| ` M` | artifacts/tv1r2/TRIAGE_R2.csv | commit |
| ` M` | scripts/tv1r2_f1_g4.py | commit |
| ` M` | tensor_cuda/tests/test_apa_sp4g_a2.py | commit |
| `??` | artifacts/tv1r2/f1/PATHS_F1A1.txt | commit |
| `??` | artifacts/tv1r2/f1/SOURCE_F1A1.diff | commit (receipt) |
| `??` | artifacts/tv1r2/f1/TRIAL_NF2_tmp_path_F1A1.diff | commit |
| `??` | artifacts/tv1r2/f1/TRIAL_NF2_tracked_F1A1.diff | commit |
| `??` | artifacts/tv1r2/FILES_WRITTEN_R3.tsv | was there before me; not mine |
| `??` | tensor_cuda/build-tv1r2/** (355 files) | was there before me; scratch build products |
| `!!` | the 24 ignored `*_F1A1.json` / `*_F1A1.log` files listed above | commit (force-add) |

Scratch, not for commit:
- `/tmp/tv1r2f1a1_*`: the exports, trial exports, run directories and `run_suite.sh`.
- Systemd scopes used: `MemoryMax=12G`, `OOMPolicy=continue`, each started with MemAvailable at or above 29 GB.

### Prior art
- AST identity of moved code: Python `ast` (2008).
- Process-tree file tracing: strace (1991).
- Hermetic test trees: Bazel sandboxed tests (2015).
- The NF2 mutant (restore the outside path): mutation testing, DeMillo, Lipton and Sayward (1978).
- Narrowing the per-ID comparison's intended list to the files run: no prior art known to me.

### CHANGELOG entry
2026-12-01, TV1-R2-F1-A1 (Claude seat), under `orders/TV1_R2_F1_A1_G2_FLAGS.md` (`c3b82e207`). Commit pending (lead).
- NF1 (`test_a2_rail_bookkeeping_distinguishes_observed_and_deferred`) moved to `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a2.py` under A2.1 rule 5, AST-identical to `7a21f68e`.
- The G4 tool takes `--intended`.
- NF2 (`test_a7_pool_on_before_load_and_june_flags`) is left unchanged and triaged `unresolved` under A2.2. A1.3's rewrite fails against the adapter pin at `scripts/apa_sp4g_model.py:78-80`. It awaits a lead ruling.

---

## Lead notes (2026-12-01)

Filed verbatim by the lead (extracted from the seat's final message).

- **Verified by the lead:** the four changed code paths equal HEAD \`c3b82e207\` plus \`SOURCE_F1A1.diff\`, with 0
  mismatches.
- **G2 stays FAIL as registered, on NF2 only.** The seat was right not to force A1.3. The SP4G loader under test inserts
  GraftRepository's root into \`sys.path\` and pins the real adapter file (\`scripts/apa_sp4g_model.py:78-80\`), so no
  fake-path rewrite can pass.
- **Lead fault:** A1.3 was written without reading that loader.
- **Ruling: option A.** NF2 is \`retire-to-lab\`, like its sp4g siblings; its code under test is the SP4G loader that
  imports from GraftRepository. Amendment 2 registers this.
- **Deviations 1-4:** accepted.
