# APA-DS1PORT-I1 A13 round 3 (Claude seat): report

**Verdict: RED on one gate, which is a conflict in the lead's order and needs your ruling. Everything else passes.**

- **Pass:** G1, G2, G3, G5, G6, H1 and H2; the MD6 build; and A13.3's record, source and RUNPATH checks.
- **Fails:** G4's `verify()` check (`apa_ds1port_seal.py --verify-only`). It stops at `apa_ds1port_seal.py:87` with `AssertionError: G0 source map differs from r6`.
- **Why it fails:**
  - `verify()` builds `mutants` from the `mutation` field of each `BUILD_*.json` (`:86`).
  - A13.2's registered MD6 string therefore changes `G0_SOURCES.json` in two places: `mutants.MD6.new` and `builds.MD6.module`.
  - The round-2 ruling allows only `builds.MD6.module` to change, and lists any other change as forbidden. I followed the ruling.
  - So the one key that differs is `mutants.MD6.new` (`'copy_rows(k,rows,start-1);'` vs `'copy_rows(k,rows,start>0?start-1:start);'`).
- **What it does not affect:** `check_seal()` does not read `mutants`. The staged lines, the dry runs, H1, H2 and G2 all pass on the staged seal.
- **What would clear it:** in a scratch copy only (not staged), updating that one value makes `verify()` pass.
- **If you allow it:** edit that one value in the payload's `G0_SOURCES.json`, re-run `--reseal-r11` in a scratch export, and re-stage the manifest, sidecar and `APPLIED.sha256`. Nothing else moves.

Resumed after the 09:21 login cut. Only the ledger was edited after that: three line citations in `LEDGER_A13_R3.md`. They were off by one because the prior-art comment line moved them down, and they now read step `:118`, `:153`, `:182,216,218`. Nothing was rebuilt or re-run. All five payload files match their APPLIED pins and the export copies. Their last write was at 08:40:24, before the final reseal, H2 (08:41) and H1 (09:16).

## Start state and gate lines
- **Dispatch HEAD:** `1d4a50ba0c075b1404ce7628d59ef53881cd0bb7` at start and end.
- **G1 PASS.** Reach table in `REACH.md`; summary below.
- **G2 PASS.** 5 of 5 r10 receipts classed as killed; 3 of 3 controls fail, each with its own message; arm codes recorded as 0, 1 and 3.
- **G3 PASS.** The payload is the 5 files from the ruling. The patch replays at fuzz 0 to the exact payload bytes. Nothing new appears outside `r11_staging/` and `r11_staged/`.
- **G4: build PASS, record checks PASS, `verify()` FAIL at `:87`** (the conflict above).
- **G5 PASS.** 31 of 31 dry runs exit 78; 469 of 469 carried lines check out.
- **H1 PASS.** 25 of 25 steps, 51 of 51 slices.
- **H2 PASS.** 500 of 500 rows (31 of them re-run), 0 failing.
- **G6 PASS.** 981 live pins, 952,762 build-tree files and 9,670 `gpu/` files are identical at start and end. No GPU, no git writes, nothing deleted outside `/tmp`.

## A13.1 reach table (`REACH.md`)

**L118 census:** 33 hits. 26 are in DS1 files and 7 are unrelated. The order's pre-count said 9 unrelated; I count 7. One row per hit is in `L118_CENSUS.tsv`.

**MD1 to MD5** (from `GPU.distinct`'s shapes and r10's `B_compact` column):

| Mutant | Reaches the compact reference? | r10 `B_compact` false | r10 exit | r11 killed set |
|---|---|---|---|---|
| MD1 | no (`kc` and `vc` both have capacity S) | 0 | 1 | 1, same as r10's rule |
| MD2 | no | 0 | 1 | 1, same |
| MD3 | no | 0 | 1 | 1, same |
| MD4 | **yes** (`kc` has capacity S; `wc` codes have S+384) | 10, all `B2_H4_KV1_S257/EB4/*`, each with mismatches | 2 | 10 |
| MD5 | no, by the receipt only (shapes alone don't settle it) | 0 | 1 | 28, same |

**MD6** (`copy_rows(k,rows,start>0?start-1:start)`). The call census was printed by running Python (`host/reach.py` → `REACH_MD6.json`):
- **25 logit lines.**
  - Call shape: each line makes one call per pitched layer (27 on Qwen3-1.7B, 35 on Qwen3-4B) for each prefill chunk of 2,048 rows (the 7,936-row window ends in a 1,792-row chunk), and one per decode row.
  - The mutation changes 176,875 calls and leaves 771 unchanged. The unchanged ones are the first chunks, at start 0.
  - Lines with S0 = 2,048 have a single chunk, so only their decode calls change.
  - Per-line configuration is in `MD6_LOGIT_CONFIG.tsv`; all 5,752 call rows are in `MD6_APPEND_REACH.tsv`. Round 2's two header-only TSVs were replaced, with the same columns.
- **append-rows line.**
  - Copies: four, at starts 60, 63, 64 and 67, with 3, 1, 3 and 1 rows. The mutation writes them at 59..61, 62, 63..65 and 66, the same as under the old mutation.
  - Refusals: the two refusal calls refuse before any copy.

## M (file:line in `r11_staging/payload/`), and `PORT_A13.patch`
- **`scripts/apa_ds1port_step.py`:**
  - `kill()` at `:53`, called by the worker at `:118`.
  - `mutation-mismatch.json` gains a `b_compact_false` list at `:119`.
  - The `-r11` suffix rule at `:153`.
  - `arm_codes.json` at `:182,216,218`.
- **`scripts/apa_ds1port_build.py`:**
  - The MD6 string at `:16`.
  - `--commit` and `--log` at `:35,44,55,100-103`; defaults unchanged.
- **`scripts/apa_ds1port_seal.py`:** `reseal_r11` at `:361`, CLI at `:415`.
- **`BUILD_MD6.json`, `G0_SOURCES.json`.**
- **Patch:** `artifacts/apa_ds1port_impl/r11_staging/PORT_A13.patch`. Its replay record is `PATCH_REPLAY.txt`.
- **Check order in `kill()`:** it checks the killed set and the `B2_H4_KV1_S257` prefix before rule 1, so the three controls stop with three different messages. A13.2 does not fix the order.

## G2 host proof (`G2.json`, `host/g2.py`)

**Controls** (copies of MD4's comparison). Each fails with this message:
1. One `B_compact`-false field with mismatches set to 0:
   `mutant kill refused: compact reference differs from B without a candidate mismatch: ['B2_H4_KV1_S257/EB4/out']`
2. Every `B2_H4_KV1_S257` mismatch set to 0:
   `mutant kill refused: no field differs from the B reference`
3. Killed fields renamed outside the prefix:
   `mutant kill refused: no killed field starts with B2_H4_KV1_S257`

**Arm codes**, driven through the step's real `main()` with a stand-in arm executable:

| Line | Stand-in exits | `arm_codes.json` | `exit.json` exit |
|---|---|---|---|
| MD1 (with a mismatch file) | 0, 1 | [0, 1] | 1 |
| MD2 | 0, 1 | [0, 1] | 2 |
| speed | 0, 0, 0 | [0, 0, 0] | 0 |
| copy | 0, 3 | [0, 3] | 3 |

- `exit.json` keeps its r10 form: keys `line`, `exit` and `arms`, with all planned arms listed.
- The arm loop still stops at the first non-zero arm, so 0, 1 and 3 cannot all occur in one line. That is why there are four drives.

## MD6 build and A13.3 checks (`A133_CHECKS.json`)
- **Build:** in the scratch export, at `nice -n 19 -j4`, from 08:31:19 to 08:33:59, exit 0.
  - Module: `ad4b766852ec5c3f90448bc5d03a24075084ecc15dabc72334075cc9a2103f5f`.
  - Log: `BUILD_MD6_r11.log`.
  - Staged at `tensor_cuda/build-ds1port/r11_staged/MD6`; `diff -rq` shows it identical to the built tree, with no links.
- **`commit`** is `baad71f5c7fd0943a9a3cf3324c899d8aaa9ca52`, the full hash: true.
- **Patch hashes** equal r10's MD6 record: `export_patch_sha256` `2e8524de…` and `port_patch_sha256` `cd9e3107…`.
- **Source map vs P:** MD6's map differs from P's only in `tensor_cuda/src/apa_spo/packed_launcher.cuh`. That file equals P's with the one registered string replaced (P `53d69c43…`, MD6 `b6a85e44…`).
- **RUNPATH:** `/usr/local/cuda-12.6/targets/x86_64-linux/lib` only.
- **`verify()`:** every check through line 86 passes; line 87 fails, as described at the top (`VERIFY_R11.log`, `VERIFY_R11_DIAGNOSIS.log`).

## `G0_SOURCES.json` (round-2 ruling)

| | sha256 |
|---|---|
| Before | `5eff04f506d7b3c5e18d04a5a26d6688853426dbbf9d06b4bb6dccca57700ce1` |
| After | `e0d435ec666e6c98a1c950de9900873a819d393875f706479394ef1322b584fc` |

- **Key-level diff:** of 50 leaf keys, only `builds.MD6.module` changed, from `0d2078ed6d41688f37ed80b036424c26eb1a131c9dc7c214b895f67c54889841` to `ad4b766852ec5c3f90448bc5d03a24075084ecc15dabc72334075cc9a2103f5f`.
- **Method:** one text substitution, so every other byte is identical. Record: `G0_SOURCES_DIFF.json`.

## H1 and H2

**H1** (run last, unchanged script):
- 25 of 25 steps and 51 of 51 slices pass, and the result equals r10's seat H1.
- It differs from the committed round-6 receipts only in 13 source line coordinates, as in r10.

**H2** (500 of 500, 08:41:08 to 09:16:17, exit 0):
- Check-seal passed before and after, and there were 0 NVIDIA or DRI device nodes inside the sandbox.
- No row's pass flag differs from r10's seat H2.
- The only stand-in is `forge-gpu-lease-check`.
- **By step** (passed / re-run / failed):

| Step | Passed | Re-run | Failed |
|---|---|---|---|
| append-rows | 2 | 1 | 0 |
| compact | 1 | 0 | 0 |
| compact-timing | 120 | 0 | 0 |
| copy | 5 | 0 | 0 |
| copy-memory | 1 | 0 | 0 |
| distinct | 6 | 5 | 0 |
| identity | 1 | 0 | 0 |
| logit-cell | 10 | 5 | 0 |
| logit-window | 40 | 20 | 0 |
| prefix | 1 | 0 | 0 |
| recovery | 1 | 0 | 0 |
| speed | 60 | 0 | 0 |
| sptk8-memory | 4 | 0 | 0 |
| status | 1 | 0 | 0 |
| suite | 246 | 0 | 0 |
| tickets | 1 | 0 | 0 |
| **Total** | **500** | **31** | **0** |

- **Workers:** 1,063 launches, 29 nested-mount rows and 52 no-device skips, the same counts as r10.
- **Re-run rows,** all passing with outer exit 2 at the no-device stop (`H2_RERUN_ROWS.tsv`):
  - MD6 append-rows, MD1, MD2, MD3, MD4, MD5;
  - MD6-logit-cell q17 2048, 8192, 32768 and q4 2048, 8192;
  - MD6-logit-window q17 and q4, each at windows 0, 4, 8, 12, 16, 20, 24, 28, 32 and 35.
- **Failing rows:** none.
- All 500 line folders hold `arm_codes.json`. Under H2 they record 0s, because the A7 tracer substitutes 0 after a verified no-device stop.

## r11 seal, re-run and carried lists, dry runs
- **Manifest:** `6819927abf1697684eb51343edb97ed7f609401d74d6e1135e84f9fb78cdf825`. **Sidecar:** `162b000e317b45a2f932c55d2db6b44c0fec3cf872ebb4d1a9d108160d0bc077`.
- **Changes against r10:**
  - the 3 scripts;
  - in `cpu_receipts`, `BUILD_MD6.json` and `G0_SOURCES.json`;
  - for the 31 mutant lines, `out` and the last argv element (`-r10` → `-r11`), with `expected_live` still 1;
  - an added `a13` key.
- **Applied pins:** 981, of which 9 differ from live (`APPLIED.sha256`).
- A first reseal (`0eccb8f5…`) was superseded when I added the prior-art citations; nothing from it is staged.
- **Re-run, in order** (`RERUN.tsv`):
  - `a13.first`: MD6 append-rows, MD1 to MD5;
  - `a13.logit`: the 25 MD6 logit lines.
  - All 31 dry runs exit 78, with `would_start` true, argv matching and empty stderr (`DRY_RUNS.jsonl`).
- **Carried** (`CARRIED.tsv`): 469 runnable lines hold their registered exits in r7 (341), r8 (32), r9 (5) and r10 (92) folders, and each line entry is identical to r10's. `device-restore` stays excluded (one device).

## Live seal hashes, before and after (identical)
- `STAGED_MANIFEST.json`: `d149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550`
- `STAGED_MANIFEST.sha256`: `a52dcb607e4116332dc90b8c75d119370ef302a1880289d761a78cf14d59aab4`
- `LIVE_BEFORE.sha256` and `LIVE_AFTER.sha256` are byte-identical (981 pins).
- The tracked diff stayed `artifacts/apa_ds1port_impl/COPY_DEPS.json`, which was already there at start.

## New files (`git status --porcelain -uall`; full list in `r11_staging/L160_FILES_R3.txt`)

`??` (untracked, under `artifacts/apa_ds1port_impl/r11_staging/`):
- APPLIED.sha256, APPLY_R11.md, CARRIED.tsv, DISPATCH_HEAD.txt, DRY_RUNS.jsonl
- H2_RERUN_ROWS.tsv, H2_SUMMARY.tsv
- host/arm_standin.py, host/check.py, host/forge-gpu-lease-check, host/g2.py, host/reach.py, host/sitecustomize.py
- L118_CENSUS.tsv, L118_GREP.txt, L160_FILES_R3.txt, LEDGER_A13_R3.md
- LIVE_AFTER.sha256, LIVE_BEFORE.sha256
- MD6_APPEND_REACH.tsv, MD6_LOGIT_CONFIG.tsv (replacing round 2's header-only files)
- PATCH_REPLAY.txt, PORT_A13.patch
- payload/scripts/apa_ds1port_{build,seal,step}.py
- preflight_L01_A5.txt, REACH.md, RERUN.tsv, STAGED_MANIFEST.sha256, STATUS_AUDIT_R3.txt

Also untracked: `tensor_cuda/build-ds1port/r11_staged/MD6/` (7,031 untracked rows; 34,017 files; 1.2 GB).

`!!` (ignored, so they need force-adding at commit):
- A133_CHECKS.json, BUILD_MD6_r11.log, G0_SOURCES_DIFF.json, G2.json, G5_CARRIED_AND_DRY.json
- H1.json, H1.log, H2.json, H2.log
- REACH_MD6.json, STAGED_MANIFEST.json
- VERIFY_R11.log, VERIFY_R11_DIAGNOSIS.log
- payload/artifacts/apa_ds1port_impl/{BUILD_MD6.json, G0_SOURCES.json}

Round 1's four records are unchanged.

**Scratch I could not remove:** `/tmp/apa-a13-r3c`, about 3.5 GB (`/tmp` is exempt).

## Deviations
1. **G4 conflict.** `verify()` fails at `:87`; it is not resolved, as above.
2. **First H2 start.** I stopped the 08:38 H2 run after about 1 minute to add the prior-art citations, which changed payload hashes. Its scratch was discarded, and the final reseal, dry runs, G2 and H2 all ran on the final bytes.
3. **L01 versions** went to `r11_staging/preflight_L01_A5.txt`, not the live file, as in r10, because the live file is outside the write set.
4. **H2 checker.** It is r10's checker with an `r11` variant that binds `r11_staged/MD6` read-only over the export's MD6. After you apply r11, use the `r10` variant, as `APPLY_R11.md` says.
5. **No symlink for `tensor_fork_apa_wt_apa2p`.** It is bound with bwrap beside the export root; r10's lead script used a symlink, which the house law bars.
6. **One lead premise not checked on the host:** "the pitched pack carries a non-finite row". It is native-only; the GPU run will test it.
7. **Census count.** The L118 grep has 7 unrelated hits, not the order's 9.

## Prior art
- **Killed-mutant criterion** (output differs from the reference): DeMillo, Lipton and Sayward, "Hints on Test Data Selection", 1978. Taken: the kill definition.
- **`B2_H4_KV1_S257` prefix rule and the compact/candidate field comparison:** Project-Tensor DS1PORT A6 (2026).
- **Admitting a mutation that also reaches the compact reference,** provided every such field differs from B: A13.2 as the lead registered it. No prior art known to me for that exact admission.
- **Resealing:** DS1PORT A12.5 `reseal_r10` (2026).
- **H2:** the A7/A8 launch tracer and Bubblewrap (2016).
- **Hashing:** SHA-256 (NIST FIPS 180-4, 2015).
- **`arm_codes.json`:** plain bookkeeping; no prior art known to me.
- **Code-site citations:** in `kill()` (step) and in `reseal_r11` (seal).

## CHANGELOG entry
`2026-12-03, APA-DS1PORT-I1 A13 round 3 (Claude seat; Codex round 2 stopped by its content filter). The distinct mutant kill rule moves into apa_ds1port_step.kill(): the killed fields are those that differ from B's saved reference, at least one must start with B2_H4_KV1_S257, and any field whose compact reference differs from B must also be killed; mutation-mismatch.json lists the killed fields and the B_compact-false fields (A13.2, lead re-registration under A12's closing clause). The step parent writes arm_codes.json with each arm's raw return code in run order; exit.json is unchanged. MD6 becomes copy_rows(k,rows,start>0?start-1:start), rebuilt from baad71f5c (build.py gains --commit and --log; defaults unchanged). The r11 seal (reseal_r11) re-runs the 31 mutant lines at exit 1 with mutation-mismatch.json and carries the base lines (round-2 ruling); G0_SOURCES.json changes builds.MD6.module only. Open: seal verify() line 87 needs mutants.MD6.new to change too (lead ruling pending). Commit: <lead>.`

Paths:
- Staging: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r11_staging/` (ledger `LEDGER_A13_R3.md`, apply steps `APPLY_R11.md`)
- MD6 tree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/tensor_cuda/build-ds1port/r11_staged/MD6/`
- Scratch: `/tmp/apa-a13-r3c/`
