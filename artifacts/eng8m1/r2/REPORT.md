# ENG8-M1 round 2 report (Claude Sonnet 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG8_MERGE_CHECK_M1_R2.md` (`f234e6825`), amending `orders/ENG8_MERGE_CHECK_M1.md`. Files held back from
the commit are listed with sha256 in `HELD_BACK_M1R2.tsv`. Lead L160 check: `scripts/eng8m1r2_classify.py` re-run by
the lead gives the same verdict (PASS in both lanes, 0 unexpected of 7,089).

---

**ENG8-M1 round 2 passes: M0, M4 and M6 pass, and M5 is staged and dry-run clean.** Both CPU lanes are complete with 0
unexpected IDs, and all 8 GPU lines exit 78 on dry run. The check passes only when the lead's M5 GPU lines pass.
Nothing was fixed or edited outside the writable set.

## M0 premises: PASS (`M0_PREMISES.json`, 2026-12-18T00:10:11Z, the first receipt)
- HEAD `f234e68258b3997ed8ab53adc3f424d942389e8b` (the amendment commit); ENG8P-F1 `1c4594080`. Arm P2's suite tree is
  the export of `1c4594080`; the engine module is round 1's Build P, from `b966fce6…`.
- `git diff --name-only 1c4594080 HEAD` lists only `orders/ENG8_MERGE_CHECK_M1_R2.md`.
- `git status --porcelain -uall` lists only held-back files plus the untracked `tensor_cuda/build-eng8h/`; the sha256
  and byte counts of all 16 rows in `HELD_BACK_M1.tsv` and `HELD_BACK_F1.tsv` match.
- Between `b966fce66` and `1c4594080` only `test_eng8a_stand_in.py` and `test_narrow_f3_models.py` differ.
- The four retired IDs are still absent at `1c4594080`. L167: the three lane-record diffs print nothing.
- Q not re-derived (`git merge-tree --write-tree` writes objects): `49831aee13c51f314ee59704ea715ae2df95c14b` from the
  order.

## M1 reuse proof (no rebuild)
`git diff --quiet b966fce66 1c4594080 -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
tensor_cuda/CMakeLists.txt tc_signal` exits 0. Module sha256
`557187c14bc2bf6dd250cdd7961ff5302d7a64119e71ba91e7d2b73a455b7bf1` in the order, `BUILD_P.json`,
`build-eng8h/P/pkg/...so` and `build-eng8h/P/module/...so`.

## M2: reused `artifacts/eng8m1/GH0_P.json`
PASS, empty failure list; 246 rows, 145 guarded, 92 excluded by order, 7 internal buffers, 2 hand-mapped. GH0 not run;
object store untouched.

## Tools: seven copies, literals only
`scripts/eng8m1r2_{suite,compare,classify,gpu_line,gpu_step,gpu_verdict,lease_side}.py`, line counts unchanged, 0 unused
substitutions; every changed hunk by file:line in `COPIED_SCRIPTS.json`. Literal classes: `BASE` `1c4594080`, arm `P2`;
paths under `artifacts/eng8m1/r2/`, `/tmp/eng8m1r2_*`, `logs/eng8m1r2_*`; labels `eng8m1r2-<line>`; series names with a
`P2` suffix; the module record stays `artifacts/eng8m1/build/BUILD_P.json` and the module arm stays `"P"`
(`suite:135-136`, `gpu_step:165, 203, 214`, `gpu_line:26, 120-121`); the tree rule adds `narrowf2` at `suite:75` and in
`TREE_RULE` at `suite:46` (reason in `TREE_P2.json`).

L08 census of `eng8m1|BASE|_P\b|"P"` before/after: suite 16/17, compare 2/2, classify 18/17, gpu_line 48/42, gpu_step
22/16, gpu_verdict 10/7, lease_side 7/7. Leftover grep `grep -n 'artifacts/eng8m1/' scripts/eng8m1r2_*` prints only the
three reused `BUILD_P.json` lines.

P2 tree (`TREE_P2.json`): manifest sha256 `57710e5f6ea2234ef29742ee2af5f935e5b384ccbfcef3ee4a91aa9a3bf6cf67`, 12,427
files; against round 1's tree 599 files differ (589 under `artifacts/narrowf2/`, the 2 ENG8P-F1 test files, 8 round-1
scripts).

## M3: `EXPECTED_P2.json` (held back; written 2026-12-18T00:12:32Z, first P2 suite run 00:13:26Z)

| Rule | Lane 99 | Lane empty | Lane gpu | Round 1 |
|---|---|---|---|---|
| E2 (Build J) | 216 | 216 | 216 | 216 |
| E3, H3 ran it | 117 | 117 | 117 | 117 |
| E3, record override | 2 | 2 | 2 | 2 |
| E3, f3_models exact (new) | 78 | 78 | 78 | — |
| E4 | 4,263 | 4,263 | 4,268 | 4,263 / 4,263 / 4,268 |
| E4, eng8h files | 1,944 | 1,944 | 1,944 | 1,944 |
| E1 retired | 4 | 4 | 4 | 4 |
| Class R | 0 | 0 | 0 | 0 |
| **Exact IDs** | **6,620** | **6,620** | **6,625** | 6,542 / 6,542 / 6,547 |

- E2 premise: ENG8P-F1's F1d runs (lanes 99 and empty) 170 IDs each, 0 missing, 0 extra, 0 differences against
  `cpu99_J`; round 1's lane-empty run of `test_eng8a_gpu.py` 46 IDs, 0 missing, 0 differences; the H3 premise still
  holds (64 IDs, 0 mismatches).
- E3 f3_models (ID set from `artifacts/eng8p_f1/F1b.xml`): 39 `-G` rows skipped with the G reason; the two U-form
  substitution rows skipped with the U reason; the other 37 `-U` rows passed; 0 disagreements with F1b.
- E4 overrides: 6, unchanged (`test_g5_model_gpu_fit[D6b]`, `[D7]` expect passed in 3 lanes, from
  `artifacts/narrowf3/INTENDED_CHANGES.json` `existing_test_ids_changed[0]`/`[1]`, field `after_A1_2_rebase`); 0
  conflicts.
- E3 skip conditions as round 1, plus `test_narrow_f3_models.py:35-36` and `:90-91`.

## M4 CPU suites: PASS (`M4_CPU_CLASSIFY.json`)
Both series with round 1's budget (300 s per part), `nice -n 19` in a systemd scope (MemoryMax=12G); basetemp parent
created first.

| Series | Parts | IDs | Passed | Failed | Skipped | Complete | Tree writes | Collection errors |
|---|---|---|---|---|---|---|---|---|
| `cpu99_P2` | 2 | 7,089 | 3,428 | 2,451 | 1,210 | yes | 0 | `test_selector_accuracy.py`, equal to H3 |
| `cpuempty_P2` | 2 | 7,089 | 3,741 | 2,247 | 1,101 | yes | 0 | `test_selector_accuracy.py`, equal to H3 |

- Classification per lane: 0 differences, 0 one-sided IDs, 0 class R, collection errors equal.
- Matched in both lanes: E4 4,263 + 1,944; E2 216; E3 H3-ran 117; overrides 2; f3_models exact 78; E3 new IDs 114
  passed + 355 skipped; E1 4 absent.
- Skip reasons (`M4_E3_SKIP_REASONS.json`): all 450 other-file skips per lane match a written condition; the 78
  f3_models IDs equal the expected set (37 passed, 39 G skips, 2 U skips).
- Round 1 against round 2: `cpu99_P` vs `cpu99_P2` 66 IDs (60 in `test_narrow_f3_models.py`: 19 error to passed, 19
  error to skipped, 22 failed to skipped; the 6 gpu_fit IDs failed to passed); `cpuempty_P` vs `cpuempty_P2` 69 (the
  same plus the 3 `gf1_bwd_*` rows, failed to passed). 0 one-sided IDs; every difference is in the two ENG8P-F1 files
  or the 6 gpu_fit IDs.
- Plain compare against H3: 703 differences in each lane (4 retired eng8h IDs absent; 699 present only in P2: 152
  eng8a, 547 narrow).

## M5 GPU lines: staged, all dry runs exit 78 (`GPU_LINES.json`, `gpu_dry/*.json`)
- `gpu_P2_01` to `_06` (`--min 480 --max 540`, timeout 500), `gh5_P2` and `xent_P2` (`--min 180 --max 540`, timeout
  300); dry-run budget 540 each; every preflight module sha `557187c1…`.
- Lease check, first statement: `scripts/eng8m1r2_gpu_step.py:25-26`. Module sha256 before any engine import: gh5 and
  xent `scripts/eng8m1r2_gpu_step.py:172-177` (called at `:203`, `:214`, before `:217`); suite lines
  `scripts/eng8m1r2_suite.py:135-145` (before `import tensor_cuda` at `:238`); line preflight
  `scripts/eng8m1r2_gpu_line.py:106-110`.
- Lease-side proof (`LEASE_SIDE.json`): 8/8 lines from the sealed argv under bwrap with no NVIDIA nodes exit 0 with
  `RESULT.json`; the 21 `gh5_P2` rows each refuse with the no-device message; `xent_P2`'s child exits 1 at its first
  GPU call, as F4's `xent_gpu_lane_hidden`; suite runners exit 0; nothing written to the worktree.
- Host proof (`HOST_PROOF.json`): gh5 stand-in verdict PASS on 21 rows, its 3 constructed-failure variants FAIL; xent
  row tables 16 class, 5 first, 4 control, stand-in child exits 0, hidden-lane child exits 1, 5 constructed-failure
  variants FAIL (the stand-in record as is gives FAIL, as in F4); suite preflights 6/6 exit 0; collection in the P2 tree
  7,087 IDs, none outside the series (the 2 not collected are `<module skipped>` entries); the classifier's gpu lane on a
  constructed series gives PASS, and FAIL with one flipped ID.
- P2 tree manifest re-verified after the lease-side runs: unchanged.

## M6
No GPU, no git writes (no `merge-tree`, `commit-tree` or `hash-object -w`), no deletes, no product or test edits;
round 1's files untouched. Writes only under `scripts/eng8m1r2_*`, `artifacts/eng8m1/r2/`, `logs/eng8m1r2_*`,
`/tmp/eng8m1r2_*`. L109: 0 hits. At the end `/mnt/ForgeRealm` 51 GB free, `/` 31 GB.

## Deviations
- Helper repair (L56(b), 1 of 3): `copy_tools.py` output-literal fix and `"x"` to `"w"` open, re-run before any output
  was used.
- Cosmetic: the error text at `scripts/eng8m1r2_suite.py:138` still says `BUILD_{arm}.json` (would name
  `BUILD_P2.json`; the file read is `BUILD_P.json`); left as is (literals only).
- The first `git status` was run without `GIT_OPTIONAL_LOCKS=0` and may have refreshed the index stat cache; all later
  git calls used it; all git use read-only.
- `HOST_PROOF.json` came from a scratch helper adapted from `scripts/eng8hf4_host_proof.py` (helpers in `helpers/`).
- Each series took 2 parts instead of 3 at the same 300 s budget.
- Two empty directories left: `gpu/` and `suite/gpu_P2/`.

## Prior art
No prior art beyond round 1's: a keyed diff of per-ID outcome maps, git blob addressing, bubblewrap namespaces.

## Changelog entry
2026-12-18, ENG8-M1 round 2: merge check of the eng8prom assembly after ENG8P-F1 (`1c4594080`), Build P `557187c1…`
reused after the engine-path `git diff --quiet`; `artifacts/narrowf2` in the suite tree. CPU lanes 99 and empty PASS
with 0 unexpected IDs of 7,089 each; 8 GPU lines staged and dry-run clean. No product or test change.
