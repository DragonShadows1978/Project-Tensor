# ENG8-M1 round 1 report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG8_MERGE_CHECK_M1.md` (`d25fa594a`, corrected `e01f81df7`). Receipts beside this file; files held
back from the commit (per-part suite files, `EXPECTED_P.json` over 3 MB, logs) are listed with sha256 in
`HELD_BACK_M1.tsv` and stay on disk in this worktree.

---

**ENG8-M1 is RED: I stopped at M4.** M0 to M3 pass. M4 found unexpected per-ID differences in both CPU lanes: 66 in
lane 99 and 69 in lane empty. Per the order I did not stage or dry-run M5, and nothing in product or test files was
changed.

Every unexpected difference is in a lane-owned narrowi1 or eng8a test file. All 6,207 production-suite and eng8h-file
IDs match H3 exactly in both lanes. From reading the source, none of the differences looks caused by the merge (see
"Why each class differs" below), but by the registered rule each one is unexpected. They go to the owning lanes or to
the lead's ruling.

## M0 premises: PASS (`M0_PREMISES.json`, written 2026-12-17T22:53Z)
- `HEAD` is `e01f81df782513f90cc9d9cdbd5a56bf26173dd8`. The assembly `b966fce66b4243df1e0838221167cbd831d6106d` is its
  ancestor (chain d25fa594a, then e01f81df7).
- `git diff --quiet b966fce66 HEAD -- ':!orders'` exits 0; the only name that differs is
  `orders/ENG8_MERGE_CHECK_M1.md`. `git status --porcelain` was empty before the first write.
- Ownership: 19 test files changed between main and the assembly; each equals the lane in the order's map.
  `test_narrow_i1_refusals.py` equals both eng8h and narrowi1. `test_eng8h_host_guard.py` is eng8h's copy minus 11
  removed lines (the two retired functions) with 0 added lines.
- The four retired IDs are absent: neither function name occurs in the assembly file.
- L167: all three diffs exit 0 with empty output.
- Q: `git merge-tree --write-tree 859a408e7 17c10062c` gives `49831aee13c51f314ee59704ea715ae2df95c14b`, equal to the
  order. The pre-S4 tree is `94fe1a4d9e1b3bec863e7fc4ee94e06763a1b329`.

## M1 products: PASS
- **Module** (`build/BUILD_P.json`): sha256 `557187c14bc2bf6dd250cdd7961ff5302d7a64119e71ba91e7d2b73a455b7bf1`,
  19,062,304 bytes (not H3's `01b4f8cd…`); 49 engine sources, source map
  `6b036973816a0102134f6af47dbe93ddeca2d856113eb05085dcc0149a24c450`; built from `git archive b966fce66 tensor_cuda`
  into `/tmp/eng8m1s_src_P`, build directory `tensor_cuda/build-eng8h/P`.
- **Source proof** (`build/SOURCE_PROOF_P.json`): all 206 tracked `tensor_cuda/` blobs of b966fce66 match the export's
  files, and so do all 49 engine sources; the only extra file is the built `.so`. The CMake cache has 0 differences
  from H3's: Release, architecture 89, nvcc V12.6.85, `/usr/bin/c++`, pybind11 v2.12.0 from the same source.
- **Package:** `tensor_cuda/build-eng8h/P/pkg`, assembled by `scripts/eng8h_pkg.py` unchanged; module sha matches.

## M2 guard checker: PASS (`GH0_P.json`)
Verdict PASS, failures []. 246 statement rows: 145 guarded, 92 excluded by order, 7 internal buffers, 2 hand-mapped.
201 launch statements; 247 diff lines across the allowed classes. Identical to the lead's pre-run.

## M3 expectations (`EXPECTED_P.json`, held back, sha256 in `HELD_BACK_M1.tsv`)
Written at 23:04:31Z; P's first suite run started at 23:05:56Z.

| Lane | Exact IDs | E2 (J) | E3, H3 ran it | E3 record override | E4 | E4, eng8h files | E1 retired | Class R |
|---|---|---|---|---|---|---|---|---|
| 99 | 6,542 | 216 | 117 | 2 | 4,263 | 1,944 | 4 | 0 |
| empty | 6,542 | 216 | 117 | 2 | 4,263 | 1,944 | 4 | 0 |
| gpu | 6,547 | 216 | 117 | 2 | 4,268 | 1,944 | 4 | 0 |

- E2 premise holds: 64 eng8a-file IDs in H3 (45 passed, 19 skipped), 0 mismatches and 0 missing between `cpu99_H3`
  and `cpuempty_H3`.
- E4 overrides (6 = 2 IDs x 3 lanes): `test_narrow_i1_models.py::test_g5_model_gpu_fit[D6b]` and `[D7]`, from
  `artifacts/narrowf3/INTENDED_CHANGES.json` `existing_test_ids_changed[0]` and `[1]`, field `after_A1_2_rebase`
  (passed; H3 also passed), because the accepted tip carries the A1-2 rebase (`test_narrow_i1_models.py:40-41`). The
  other field, `after_R_L2_path`, says failed.
- 0 conflicts, 0 class R entries. Every eng8a_f1 to f5 entry lists only eng8a-file IDs (E2 governs). The narrowf1 to
  narrowf3 `new_test_ids` lists state no outcome; none of those IDs is in H3, so E3 governs them.
- E3 skip conditions (file:line): `test_narrow_f1_models.py:41` (B's copied tree absent);
  `test_narrow_f1_refusals.py:26-27` module skipif, `:66` `verdict_reason`; `test_narrow_f2_refusals.py:26-27`,
  `:66`; `test_narrow_f2_row0.py:67` (F's copied tree absent); `test_narrow_f3_counter.py:78` (B's copied tree
  absent); `test_narrow_f3_refusals.py:19-20`, `:59`; `test_narrow_i1_refusals.py:23-24`. No written skip condition:
  `test_narrow_f2_models.py`, `test_narrow_f3_models.py`, `test_narrow_i1_models.py`.
- Pre-run note: `test_narrow_f3_models.py:17` and `:27` read the untracked `tensor_cuda/build-narrowf2/G/src_root`
  without a skip.

## M4 CPU suites: FAIL (`M4_CPU_CLASSIFY.json`)
| Series | Parts | IDs | Passed | Failed | Skipped | Error | Complete | Collection errors | Tree writes |
|---|---|---|---|---|---|---|---|---|---|
| `cpu99_P` | 3 | 7,089 | 3,403 | 2,479 | 1,169 | 38 | yes | same as H3 (`test_selector_accuracy.py`) | 0 |
| `cpuempty_P` | 3 | 7,089 | 3,713 | 2,278 | 1,060 | 38 | yes | same as H3 | 0 |

Matched: all 4,263 + 1,944 E4 IDs match H3 in both lanes; E2 216/216 (lane 99), 213/216 (lane empty); E3 IDs H3 ran
113/119; E3 new IDs 132 passed and 355 skipped in each lane; E1 all 4 absent; all 450 E3 skips per lane match a
written condition (`M4_E3_SKIP_REASONS.json`).

Unexpected, both lanes (66):
- `test_narrow_f3_models.py` (60): `test_a1_f2_models_site_in_range[<site>-G|U]` 38 errors (all 19 sites, both arms);
  `test_a1_f2_i1_models_target_is_first_refusal[<mid>-G]` 18 failed (D10a-d, D2-D5, D6a-c, D7, D8a-e, D9);
  `test_a1_rev2_substitution_fails_on_each_form[gm4_blend_lo_minus_tid|gm5_blend_bound_lo-G|U]` 4 failed.
- `test_narrow_i1_models.py::test_g5_model_gpu_fit[D10c, D6b, D6c, D7, D8a, D8c]`: 6, passed in H3, failed in P.

Unexpected, lane empty only (3): `test_eng8a_stand_in.py::test_gf1_slot_clean[gf1_bwd_driver_version]`,
`[gf1_bwd_getdevice]`, `[gf1_bwd_report_alloc]`: J says passed, P failed.

Why each class differs (the seat's reading of the source, not a run):
1. f3_models: FileNotFoundError on `build-narrowf2/G/src_root/.../kernels.cu`, which is untracked (0 files in
   `git ls-tree`); the `rows` fixture loads both arms, so the U-arm site rows error too. The U-arm substitution rows
   fail because their target text occurs 0 times in `kernels.cu` at narrowi1's own tip `17c10062c`, at Q and at P.
2. i1_models gpu_fit: `scripts/narrowi1_models.py:329` reads `artifacts/narrowf2/gpu/<line>/VERDICT.json` (tracked),
   but the suite tree's directory rule takes only directories named in test files, so `narrowf2` is missing; the
   status comes back "provisional", which fails the A1-2 assertion. H3's older copy accepted "provisional".
3. gf1 rows: `tensor_cuda/src/bwd_selftest.cpp:153-154` returns "no device" whenever `CUDA_VISIBLE_DEVICES` is
   empty, before any runtime call; that blob at P equals eng8a's tip (b91169b9). E2 took lane empty's expectations
   from `cpu99_J`; the premise check covered only the 64 IDs H3 also ran, and no J empty-lane series exists.

Plain compare (`M4_PLAIN_COMPARE_cpu99_H3_vs_P.json`): 709 differences, all in lane-owned files: 4 retired eng8h IDs
absent, 152 eng8a IDs new (27 + 121 + 4), 547 narrow IDs new, 6 i1_models IDs passed to failed. Lane empty shows the
same plus the 3 gf1 rows.

## M5: not staged (stop rule)
No `GPU_LINES.json`, dry runs or lease-side proofs. The copied tools answer the file:line questions: lease check first
statement `scripts/eng8m1_gpu_step.py:25`; module sha256 before the engine import: gh5 and xent
`scripts/eng8m1_gpu_step.py:172-177` (before `:101`); suite lines `scripts/eng8m1_suite.py:137-138` and `:140-145`
(before `import tensor_cuda` at `:238`); preflight `scripts/eng8m1_gpu_line.py:106-110`.

## M6 and deviations
- **Git object store write.** The seat's M0 helper ran `git merge-tree --write-tree` inside the fork through a Python
  subprocess, which wrote or refreshed loose objects (the Q tree object's mtime is the seat's run, 17:53:21 local). No
  ref, index or worktree file changed. The same command from Bash was refused by the SG1 guard; the seat re-derived
  the hash in a scratch clone `/tmp/eng8m1s_mt` with the same result.
- Build parallelism `-j6` became `-j4` per the machine rules (a literal change in `COPIED_SCRIPTS.json`).
- `cpu99_P` attempt 1 gave 1,284 errors because the basetemp parent `/tmp/eng8m1s_pt` did not exist; moved to
  `suite/cpu99_P.attempt1_no_basetemp_parent/`, directory created, re-run (L56(a)).
- Suite budget 300 s per part (`cpuempty_H3`'s recorded budget; `cpu99_H3`'s part receipt is not committed); each
  part under a 580 s timeout.
- L56(b): 4 edits to scratch helpers, each before its output was used (two to `copy_tools.py`, two to
  `m0_premises.py`); the pytest no-op in `INSTRUMENTS.log` was redone with a scratch test file after the `/dev/null`
  form returned rc 4.
- Helpers in `/tmp/eng8m1s_scratch/helpers/`, copies in `helpers/`.
- No GPU use, no git commits, nothing deleted. L109 stdlib-name check: 0 hits. At the end `/mnt/ForgeRealm` had 59 GB
  free and `/tmp` 45 GB; scratch `/tmp/eng8m1s_{mt,pt,scratch,src_P,src_Q,tmp,tree_P}` about 0.95 GB.

## Prior art
Per-ID outcome diff and classifier: a keyed diff of two outcome maps, as in this repo's `scripts/eng8hf4_compare.py`
and `scripts/eng8af3_compare.py`; no other prior art known to the seat. Q tree: git's merge-ort
`merge-tree --write-tree`. Source proof: git blob content addressing. Nothing novel.

## Changelog entry
2026-12-17, ENG8-M1: merge check of the eng8prom assembly (b966fce66), Build P `557187c1…`. GH0 PASS; CPU lanes 99
and empty RED with 66 and 69 unexpected IDs in narrowi1 and eng8a test files; all production-suite and eng8h IDs match
H3. No product change.

---

**Lead notes (not the seat's text).**
- Lead check of class 1: `scripts/narrowf1_models.py` `REV2_SUBS_U` targets the unsigned counter form, which occurs
  4 times in narrowi1's arm-U lab copy (`build-narrowf3/U/src_root`) and 0 times at the tip (R-L3 kept the int64
  form, 4 occurrences); narrowi1's own run `artifacts/narrowf3/l3/A1_F3_MODELS.xml` passed 78/78 with both lab inputs
  present. The file depends on lab inputs a clean export lacks: a test defect, fixed in ENG8P-F1.
- Class 3: expecting `cpu99_J` in lane empty was the lead's registration fault (no J empty-lane series exists); the
  test also depends on the parent's lane, fixed in ENG8P-F1.
- Class 2: harness gap; ENG8-M1 round 2 carries `artifacts/narrowf2/gpu/`.
- The `git merge-tree --write-tree` instruction in M2 was the lead's: it writes objects. Round 2 gives Q's hash and
  derives it only in a scratch clone.
