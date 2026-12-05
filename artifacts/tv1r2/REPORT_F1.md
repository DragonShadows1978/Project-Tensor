# TV1 round 2 F1 report

# TV1 round 2 F1 report (Claude seat): the seat's part is RED because G2 fails as registered

All gates ran on a clean export, never on the working tree. The final export is `/tmp/tv1r2f1_export_74d4c52733b8_p0aabfe192e96`: `git archive 74d4c52733b8cf22184f8c426959231a661545d8` with `artifacts/tv1r2/f1/SOURCE_F1.diff` applied by `patch -p1` inside the export (patch sha256 `0aabfe192e9676bc45312b9f6fa9922224f1ab65725eedba7b5d67718cea124e`). The Build B baseline export is `/tmp/tv1r2f1_export_7a21f68e4509` (commit `7a21f68e4509134ca301b625756552aabedeed85`).

| Gate | Verdict | Receipt (all under `artifacts/tv1r2/f1/`) |
|---|---|---|
| G1 | **PASS**: 45 of 45 mutants killed at the registered assertion, with the mutated line shown to run | `MUTANT_RESULTS_F1.json` |
| G2 | **FAIL as registered**: 20 of 22 files clean; 2 files flagged | `G2_READ_AUDIT_F1_r2.json`, `G2_ADJUDICATION_F1.txt`, `G2_ATTRIBUTION_F1.json`, `G2_NEGATIVE_CONTROL_F1.json` |
| G3 CPU | **PASS** | `G3_CPU_COMPARE_F1_final.json` |
| G4 | **PASS** | `G4_AST_COLLECTION_F1.json` |
| G5 | **PASS** | `G5_SCOPE_F1.json` |
| GPU | **STAGED**: 71 lines, every dry run exited 78 | `GPU_LINES_F1.json`, `GPU_PLAN_F1.json` |

**Which export each gate ran on.** G1, G2 and the G3 after arm ran on export v3, `/tmp/tv1r2f1_export_74d4c52733b8_pc3cba74fe83b`. v3 and the final v5 differ in exactly two harness files, `scripts/tv1r2_compare.py` and `scripts/tv1r2_f1_g4.py` (`EXPORT_V3_V5_DIFF_F1.txt`, `diff -rq`, installed build products included). The G3 comparison and G4 were then re-run on v5.

## G2: why it fails
Both flags are in files TV1 changed. Both tests are pre-existing, outside the triage, and the census missed them, as it missed F06.
- **NF1:** `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_rail_bookkeeping_distinguishes_observed_and_deferred`. `rail_rows()` (`scripts/apa_sp4g_a2_report.py:19`) checks with `exists()` for 15 receipt paths under `artifacts/apa_sp4g/jobs_a1/`, which match the `*.json` ignore rule. All 15 are absent in production too (44 present, 44 tracked there), so the outcome does not depend on files git does not track.
- **NF2:** `tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_pool_on_before_load_and_june_flags`. It stats `/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py` and opens that directory. The test sets this path as a fake `__file__` at line 242. With GraftRepository replaced by an empty tmpfs it still passes: `1 passed in 0.29s`.

Neither looks like a real dependency on untracked files, but the bar I registered fails on any flag, so this is RED. Whether to class these two rows is your call.

**First G2 run.** `G2_READ_AUDIT_F1.json` also flagged a stat of `/mnt/ForgeRealm/Project-Tensor`. That came from bash reading my shell's inherited `OLDPWD`. I re-ran with `env -u OLDPWD`; the r2 receipt above is that re-run. The first receipt is kept.

**Negative control.** The same audit, run on HEAD without my patch, catches F02: `newfstatat tensor_cuda/build-tv1r2/nonpacked_source/.../_tensor_cuda...so ENOENT`, and the test fails with `AssertionError: PosixPath(...)`. It also catches F04: `FileNotFoundError: ... huggingface/datasets/wikitext/.../dataset_info.json`.

**A2.4.** With `$HOME/.cache/huggingface` hidden, both rule-4 rewrites skip with their named reason. `[file_bytes]` gives `Skipped: external pinned fixture absent: PROTOCOL-2 Hugging Face inputs`, and `hf_snapshot` gives `Skipped: external pinned fixture absent: MiniCPM3-4B Hugging Face snapshot`. The p1f1 r9 test passed with its declared build product.

## G3 CPU
- Before arm (`7a21f68e` export): `2172 failed, 3180 passed, 825 skipped, 2 warnings, 16 errors in 588.03s`.
- After arm (v3): `2139 failed, 3180 passed, 825 skipped, 2 warnings, 1 error in 612.70s`.
- Comparison: `{"passed": true, "unexpected": 0, "collection_changes": 0, "rewrite_failures": 0, "returned_missing": 0, "unexcused_product_skips": 0, "counts": {"before_ids": 6179, "after_ids": 6131, "compared_phases": 18245, "affected_ids": 78}}`.
- All 30 rewrites passed on CPU, including d96 ×2, `[file_bytes]`, `hf_snapshot` and p1f1 r9.

## G4
- 30 moved functions: all 30 lab copies AST-equal to `7a21f68e`. Only the narrowed `test_protocol2_wrong_stream_sha_red` is still in production, as listed under F05.
- 25 returned functions (45 IDs): all present and AST-equal. Each fix file has 1 guard line, and outside that guard the only module-level change is the F12 assignment (plus F18 in fix8).
- Lab collection: 49 IDs, none missing. The one extra is the `[file_bytes]` sibling.
- Root collection: 6,617 IDs, 0 lab IDs, 0 moved IDs, 93 pre-existing errors.

## Fixes
| Finding | Fix (file:line) |
|---|---|
| F01 | The helper is committed (`9e0fce225`). The export imports it; G3 shows sp2 and spd1 passing. |
| F02 | `test_apa_p1f1_cpu.py:31` takes `APA_P1F1_NON_PACKED_MODULE`; `:328` skips with `"TensorCUDA build product absent: non-packed module"`. The docstring documents the variable. |
| F03 | The G2 audit uses `strace -f -e trace=%file` on the export, inside bwrap (`scripts/tv1r2_f1_audit.py`). Every gate runs on an export. |
| F04 | `test_apa_sp3.py:197-198` gets the named skip. Triage now records it as rule 4 rewrite. |
| F05 | Listed in `INTENDED_CHANGES_F1.json` as `parametrize-narrowed`. Ruling: `[canonical_bytes]` reaches the GraftRepository pin (rule 2); `[file_bytes]` stays (rule 4). |
| F06 | `test_apa_sp3_a4.py:345-347` gets the named skip, and a triage row was added (rule 4). |
| F07 | d96 rewritten like the d512 twin (`import tensor_cuda as tc`) and returned to `test_apa_sp3.py:61-75`. It is gone from the lab, and the triage rows are now rule 5 rewrite. |
| F08 | `support/tv1/registrations.py:8` holds the literal `SP2_REGISTRATION_SHA256`, which `test_apa_sp2.py:136` uses. The zeroed-pin mutant is killed. |
| F09 | Corrected count: 31 rule-2 rows remain. Only 5 test or pin GraftRepository's Gemma adapter (`core/gemma4_tc.py`). The other 26 are SP3 harness tests whose only GraftRepository contact is a hashed scoring-source pin. The two d96 rows left rule 2 under F07. |
| F10 | `scripts/tv1r2_compare.py` compares (outcome, normalized reason) for each ID. The build-product skip is excused only when the receipt's `build_products[...]` says the product is absent; on GPU both arms install pybind11, so the skip is never excused there. Four `sp4g_a3`–`a6` history tests whose failure reason changes were predicted from the r3/r4 receipts and registered before any F1 run (`reason-change`). |
| F11 | `scripts/tv1r2_compare.py cpu` produced `G3_CPU_COMPARE_F1_final.json`. |
| F12 | `str(TESTS_DIR.parents[1] / 'tensor_cuda/build/_deps/pybind11-src/include')` at fix2:51, fix3:44, fix6:52, fix7:59, fix8:53. |
| F13 | `test_lstm.py:39` adds the `TC_SIGNAL_LSTM_FIXTURES` override; `:186` puts the manifest pin assert as the first statement of each real-fixture test. |
| F14 | All 14 lab files were regenerated from the `7a21f68e` origin preamble with their own imports; none uses `runpy` (`tools/make_labs_F1.py`). |
| F15 | `test_apa_sp2.py:42` restores seed `2026090601`. |
| F16 | Blank-line residue removed. Every changed file is AST-identical before and after. |
| F17 | The triage skip location is now `test_bwd_r4b_public_conv_backward.py:124-125`, with the pin at `:126`. |
| F18 | `test_fix8_findings.py:681` uses `repr((waited, s))`. It was checked that pytest no longer truncates a str message. Nothing else in that test changed. |

## Mutants (G1, 45 of 45 killed)
- All 26 earlier entries were re-run on the export and killed.
- 19 new F1 entries, all killed:
  - `sp-flag-bypass` and `sp-scalar-bypass` on d96 ×2;
  - `registration-pin-zeroed` on `table_provenance`, failing with "unregistered or incomplete margin table";
  - `sp3-stream-unpinned` on `[file_bytes]`, failing with "DID NOT RAISE";
  - `sliced-head-off-by-one` on `hf_snapshot`, failing with "Tensor-likes are not equal";
  - `lstm-manifest-unpinned` on the 12 LSTM IDs, killed at the pin assert line.

## GPU lines (staged, not run)
- 71 lines: `f1-before-01..35`, `f1-after-01..35`, `f1-lab-01`. Each forge exit was 78 and each inner exit was null.
- Lead command: `python3 -B -P scripts/tv1r2_f1_gpu.py --plan artifacts/tv1r2/f1/GPU_PLAN_F1.json run <line>`.
- The lease check is at `scripts/tv1r2_f1_gpu.py:112`.
- A step run without a lease refuses before doing anything: `forge-gpu-lease-check: FORGE_GPU_LEASE is not set`, then `step exit=1` (`GPU_STEP_NOLEASE_F1.txt`).
- The post-device smoke passed (`GPU_SMOKE_F1.txt`).
- **For the real commit:** re-stage with `stage --commit <sha>` and no patch, using a new `--plan` path, before running these lines.

## Commit
- **Code paths (51):** listed in `artifacts/tv1r2/f1/PATHS_F1.txt`. They are the 14 lab files, `MUTANTS.json` (append only, 26 → 45), `TRIAGE_R2.csv`, `scripts/tv1r2_{compare,f1_audit,f1_export,f1_g4,f1_gpu,f1_mutants,suite}.py`, 21 test files plus the helper, and the f1 tools and plan files.
- **Receipts, added with the commit:** these are git-ignored and need force-add. They are all the `*.json` files under `artifacts/tv1r2/f1/`, plus `SOURCE_F1.diff`, `G3_CPU_*_F1.log`, the `*_F1.txt` files and `preflight_L01_F1.txt`.

## L118 census (consumers of the changed files)
| Consumer | Re-run this round? |
|---|---|
| G1 | yes |
| G2 | yes |
| G3 both arms | yes |
| G4 | yes |
| All 71 GPU shards | re-staged |
| The 4 `sp4g_a3`–`a6` tests that pin the bytes of `test_apa_sp4g.py` | yes (registered as `reason-change`) |
| `TRIAGE_R2.csv` | read by no gate |
| Old `tv1r2_gpu.py` / `tv1r2_mutants.py` (r3/r4) | not re-run, kept as history |

The old `tv1r2_mutants.py` would raise `KeyError` on the new mutant names, and it calls `os.symlink`.

## Deviations
1. **Harness repairs after a gate run: 3 of 3 used.** These were:
   - the mutant runner resolved the mutant engine inside the export; fixed with `--source-root`;
   - the CPU returned-ID rule made the first compare FAIL (`G3_CPU_COMPARE_F1.json` is kept);
   - G4 read the baseline through git inside the export; fixed with `--baseline`.

   Before any gate run there were also trial corrections:
   - the LSTM witness regex;
   - four refinements to the G2 noise classifier;
   - the audit `--runner` override;
   - a smoke test rewritten so it deletes nothing.

   Whether those count toward the allowance is your call.
2. `preflight_L01_F1.txt` was written after the first export and the trials.
3. Existing files were not made lean. R2 and F18 say nothing else in those files may change.
4. The G3 before arm ran while trial jobs were also running. It used the runner from export v1, which has the same sha256 (`1efefd91…`).
5. The baseline was re-measured on a clean `7a21f68e` export. Its numbers differ from r3's before arm, which ran on the working tree.
6. The `sp3-stream-unpinned` mutant changes two sites.
7. The LSTM mutant ran on CPU with `torch.cuda.is_available` patched by a harness plugin. There is no unmutated baseline because the fixtures are absent.
8. `TRIAGE_R2.csv` was edited in place (CRLF kept).
9. Leftovers: `scripts/__pycache__/*.pyc` caches remain, and 45 `/tmp/tv1r2f1_*` scratch directories.

## Prior art
- Hermetic tests from a git archive: Bazel sandboxed tests (2015).
- Process-tree file tracing: strace (1991). In-process audit hooks: PEP 578 (2019).
- Mutation testing: DeMillo, Lipton and Sayward (1978).
- AST identity checks: Python `ast` (2008).
- Pre-lease SHA check on GPU lines: ENG5-S (Project-Tensor, 2026).
- Comparing normalized failure reasons per ID, and classifying paths against the archived tree: no prior art known to me. Unverified, lead to check: "test outcome diff failure message normalization" and "strace hermeticity audit".

## CHANGELOG entry
2026-12-01, TV1-R2-F1 (Claude seat). This fixes the cross-model review TV1-R2-REV1 findings F01–F18.
- **p1f1 r9:** finds the non-packed module through `APA_P1F1_NON_PACKED_MODULE` and skips with a named reason when it is absent.
- **New named skips:** sp3 `[file_bytes]` and the sp3_a4 `hf_snapshot` test skip with a named reason when the Hugging Face inputs are absent (A2.1 rule 4).
- **d96:** the guard test is rewritten on the current engine and back in production.
- **sp2:** the registration pin in the provenance test is an independent literal again, and the registered seed is restored.
- **tc_signal fix2–fix8:** the default pybind11 path is this checkout's build directory.
- **LSTM:** each real-fixture test checks the manifest pin itself, and `TC_SIGNAL_LSTM_FIXTURES` overrides the fixture path.
- **fix8 L2:** the assertion message keeps the full shim dict.
- **Lab files:** carry their own imports.
- **Harness:** every gate now runs on a git-archive export. G2 is an strace audit. The comparison checks normalized failure reasons and excuses the build-product skip only when the product is really absent. The CPU comparison script is committed.
- **Rulings:** lead rulings H0 and F02–F18 of `orders/TV1_R2_F1_REVIEW_FIXES.md` (`74d4c5273`).
- **Commit:** pending (lead).

All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/`, with receipts in `artifacts/tv1r2/f1/`.

---

## Lead notes (2026-12-01)

Filed verbatim by the lead (extracted from the seat's final message).

- **Verified on disk by the lead:**
  - `G3_CPU_COMPARE_F1_final.json`: passed true, no unexpected IDs, no rewrite failures.
  - `MUTANT_RESULTS_F1.json`: 45 of 45 killed.
  - `G2_READ_AUDIT_F1_r2.json`: passed false over 22 runs, on export `..._pc3cba74fe83b` of `74d4c527`.
  - `PATHS_F1.txt`: 51 paths.
- **G2 stays FAIL as registered.**
  - NF1 (`test_a2_rail_bookkeeping_distinguishes_observed_and_deferred` stats 15 untracked receipt paths) is a latent
    dependency: its outcome would change if those receipts appeared.
  - NF2 (`test_a7_pool_on_before_load_and_june_flags` stats a real GraftRepository path used as a fake `__file__`)
    reads another repository's tree.
  - Both go to an amendment under the class rule. The bar is not relaxed.
- **Deviation 1 (repair allowance):** the three post-gate repairs count; the trial corrections before any gate run do
  not. The amendment restarts the allowance.
- **Deviations 2-9:** accepted.
- **L160:** before promotion the lead re-runs G2 and G3 on an export of the lead's commit, after the amendment.
