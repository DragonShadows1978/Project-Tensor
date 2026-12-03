# APA-DS1PORT-I1 A13 round 4 (Claude seat): report

**Verdict: every round-4 gate passes (G0, G4, G5, G3/G6).** The r11 seal is restaged and ready for you to apply and run L160. As the ruling says, there was no rebuild and no H1 or H2 re-run.

## Start record
- `r11_staging/DISPATCH_HEAD_R4.txt` was written first: HEAD `a0c78844ede11123ebf38489cae75cda69a8789f`, 2026-12-03 09:35:50 EST.
- HEAD was the same at the end.

## G0: `G0_SOURCES.json` (PASS)

| | sha256 |
|---|---|
| Before (live) | `5eff04f506d7b3c5e18d04a5a26d6688853426dbbf9d06b4bb6dccca57700ce1` |
| After (payload) | `e8f7300df33837ac94af08f6f0f78a60c967d422b571bb8efbca75d5520e1f3f` |

- **Key-level diff:** of 50 leaf keys, exactly two changed. A line diff shows only lines 31 and 72.
  - `builds.MD6.module`: `0d2078ed6d41688f37ed80b036424c26eb1a131c9dc7c214b895f67c54889841` → `ad4b766852ec5c3f90448bc5d03a24075084ecc15dabc72334075cc9a2103f5f`
  - `mutants.MD6.new`: `copy_rows(k,rows,start-1);` → `copy_rows(k,rows,start>0?start-1:start);`
- **Method:** two text substitutions on the live bytes. Record: `G0_SOURCES_DIFF.json`.

## Unchanged from round 3 (checked by sha256)
- **Payload scripts:**
  - `apa_ds1port_step.py` `824b2350…`
  - `apa_ds1port_build.py` `8c300c19…`
  - `apa_ds1port_seal.py` `28a3153f…`
- **`BUILD_MD6.json`:** `63392ddc…`. All four equal round 3's APPLIED pins.
- **Staged MD6 tree:** 34,017 files, equal to round 3's built tree (sha256 and size). Module `ad4b7668…`. Not rebuilt.

## r11 seal (fresh scratch export of `a0c78844e`, from the r10 manifest `d149f2e2`)

| | sha256 |
|---|---|
| Manifest | `8e107cf5fae96ca8c2632452bd01837fa5cd262cff10d2ea9b43412fcfab1fd4` |
| Sidecar | `cff91faa852252abeb1fce2445f6658a3c5250bce5930b5f18fc79ef554d4510` |

- **Against r10:** the 3 scripts; `cpu_receipts` entries `BUILD_MD6.json` and `G0_SOURCES.json`; the `out` and last argv element of the 31 mutant lines; and the added `a13` key.
- **Against round 3's manifest:** only the `cpu_receipts.G0_SOURCES.json` pin (`e0d435ec…` → `e8f7300d…`).
- **Applied pins:** 981, of which 9 differ from live. Against round 3's APPLIED list, only `G0_SOURCES.json` and the two seal files differ.
- Round 3's seal `6819927a…` is superseded; it is kept in `round3/`.

## G4 (PASS)
- **`--verify-only`:** exit 0. Its only output is the 7 `patching file …` lines from its own patch replay (`VERIFY_R11_R4.log`).
- **`--check-seal`:** exit 0, `Manifest, dependencies, modules and exported sources match.` (`CHECK_SEAL_R11_R4.log`).
- **A13.3 record checks:** equal to round 3's (`A133_CHECKS_R4.json`).

## G5 (PASS)
- **Dry runs:** 31 of 31 exit 78, with `would_start` true, argv matching and empty stderr (`DRY_RUNS.jsonl`).
  - `a13.first`: MD6 append-rows, MD1 to MD5.
  - `a13.logit`: the 25 MD6 logit lines.
- **Carried** (`CARRIED.tsv`): 469 runnable lines hold their registered exits in r7 (341), r8 (32), r9 (5) and r10 (92) folders, and each line entry is identical to r10's. `device-restore` stays excluded (one device).
- `RERUN.tsv`, `CARRIED.tsv`, `DRY_RUNS.jsonl` and `G5_CARRIED_AND_DRY.json` are byte-identical to round 3's, because no field in them depends on the seal digest.

## Round-3 files moved into `r11_staging/round3/` (names unchanged; also listed in `MOVED_ROUND3.tsv`)
- `payload/artifacts/apa_ds1port_impl/G0_SOURCES.json`: `e0d435ec666e6c98a1c950de9900873a819d393875f706479394ef1322b584fc`
- `STAGED_MANIFEST.json`: `6819927abf1697684eb51343edb97ed7f609401d74d6e1135e84f9fb78cdf825`
- `STAGED_MANIFEST.sha256`: `162b000e317b45a2f932c55d2db6b44c0fec3cf872ebb4d1a9d108160d0bc077`
- `APPLIED.sha256`: `3db22d2226083a534cded1b2d486e8d74b313a4d9ebd9f2f46940a036f15e1b5`
- `RERUN.tsv`: `d9801e5170397193775c5fe26e1ad0b42d8d6763c03a8f525771d54b25aa4183`
- `CARRIED.tsv`: `5270f4bf83b0ca401b8ac152dae6a1e2052af3dee5f36e7eab79df71a334ce1b`
- `DRY_RUNS.jsonl`: `59446cec66c895ec835a3d6f46f7f7f672dbd7ba3abb0a7db4df3b7155324316`
- `G5_CARRIED_AND_DRY.json`: `c53852687f3728d8da1355f85207d3dea16dd5fc7d008507601bd501ffd58b21`
- `G0_SOURCES_DIFF.json`: `9b8b8929a2f9d85a4e346b7fd36bcdd99f9d8d753a0f55d744e70aeccd71acf8`
- `APPLY_R11.md`: `a8a73274dca38850ea9993a6fa5a3b5abee58acc728969d9cb478cf9b4b3eca1`

## Live seal hashes, before and after (identical)
- `STAGED_MANIFEST.json`: `d149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550`
- `STAGED_MANIFEST.sha256`: `a52dcb607e4116332dc90b8c75d119370ef302a1880289d761a78cf14d59aab4`

## G3/G6 audit (`STATUS_AUDIT_R4.txt`)
- **Live state:** 981 live pins, 952,762 build-tree files and 9,670 `gpu/` files are identical at start and end.
- **Status rows:** no row removed, and none added or changed outside `r11_staging/`.
- **Tracked diff:**
  - `COPY_DEPS.json`, which was already there at start;
  - plus the four staging files you committed in `9d7d8666e` that this round replaces: `APPLY_R11.md`, `G0_SOURCES_DIFF.json`, `STAGED_MANIFEST.sha256` and the payload `G0_SOURCES.json`.
- No GPU, no git writes, nothing deleted outside `/tmp`. `APPLY_R11.md` was not executed.

## Files created or changed this round (`git status`, compared with the start; also in `L160_FILES_R4.txt`)

```
 M r11_staging/APPLY_R11.md                  (rewritten for the final seal, no conflict section)
 M r11_staging/G0_SOURCES_DIFF.json
 M r11_staging/STAGED_MANIFEST.sha256
 M r11_staging/payload/artifacts/apa_ds1port_impl/G0_SOURCES.json
 M r11_staging/preflight_L01_A5.txt          (L01 versions appended)
?? r11_staging/L160_FILES_R4.txt, LEDGER_A13_R4.md, LIVE_AFTER_R4.sha256, LIVE_BEFORE_R4.sha256,
   MOVED_ROUND3.tsv, STATUS_AUDIT_R4.txt
?? r11_staging/round3/{APPLIED.sha256, APPLY_R11.md, CARRIED.tsv, DRY_RUNS.jsonl, RERUN.tsv, STAGED_MANIFEST.sha256}
!! r11_staging/A133_CHECKS_R4.json, CHECK_SEAL_R11_R4.log, VERIFY_R11_R4.log
!! r11_staging/round3/{G0_SOURCES_DIFF.json, G5_CARRIED_AND_DRY.json, STAGED_MANIFEST.json, payload/}
```
All paths are under `artifacts/apa_ds1port_impl/`.

These files also got new content, but their status row was already there at start, so they don't show above:
- `DISPATCH_HEAD_R4.txt` (written before the start status was taken);
- `STAGED_MANIFEST.json`, `APPLIED.sha256` and `G5_CARRIED_AND_DRY.json` (ignored or untracked);
- `RERUN.tsv`, `CARRIED.tsv` and `DRY_RUNS.jsonl` (same bytes as round 3's).

Files matching `!!` are git-ignored and need force-adding at commit.

**Scratch:** `/tmp/apa-a13-r4c` (exempt from the no-deletes rule).

## Deviations
- **New file names.** I wrote `LIVE_BEFORE_R4`/`LIVE_AFTER_R4`, `STATUS_AUDIT_R4.txt` and `LEDGER_A13_R4.md` as new files. Round 3's copies were left in place, so there was nothing to move for them.
- **L01 versions** were appended to the existing staging file rather than replacing it.
- **Re-used checker.** The A13.3 checks were re-run with round 3's checker script, `/tmp/apa-a13-r3c/tools/a133.py`.

## Prior art
No new algorithm, rule or proof technique this round. The reseal follows DS1PORT A12.5 `reseal_r10` and round 3's `reseal_r11` (Project-Tensor, 2026). The key-level diff and SHA-256 pins (NIST FIPS 180-4, 2015) follow round 3.

## CHANGELOG entry
`2026-12-03, APA-DS1PORT-I1 A13 round 4 (Claude seat). Lead ruling a0c78844e: G0_SOURCES.json changes on builds.MD6.module and mutants.MD6.new, because seal verify() derives mutants from the MD6 build record. r11 re-sealed from the r10 manifest: manifest 8e107cf5, sidecar cff91faa. It differs from round 3's seal only in the G0_SOURCES.json pin. verify-only and check-seal pass; 31 dry runs exit 78; 469 lines carried. Payload scripts, BUILD_MD6.json and the staged MD6 tree are unchanged from round 3. Commit: <lead>.`

Paths:
- Staging: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r11_staging/` (ledger `LEDGER_A13_R4.md`, apply steps `APPLY_R11.md`)
- MD6 tree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/tensor_cuda/build-ds1port/r11_staged/MD6/`
