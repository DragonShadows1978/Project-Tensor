# APA-DS1DEF-F1 A3 report

**PASS for A3 registration and CPU verification.** The new seal is `199717a12dec5276405dc5549ec6756c48737f3da85cdcd60b50f0c521d41d61`. The mechanical comparison found exactly 25 rail changes, 648 byte-identical rows, and 246 byte-identical suite shards. All 25 launcher dry runs exited 78 with a 1,140-second budget and a 1,100-second minimum. The CPU seal check accepted all 673 rows. Live completion under A3 remains unverified. [Seal sidecar](../STAGED_MANIFEST.sha256) · [Rail diff](RAIL_DIFF.json) · [Dry-run receipts](DRY_RUN.jsonl) · [Seal check](SEAL_CHECK_REPLAY.log)

## Rails and evidence

| Registered lines | Rows | Old timeout / limit / min / max | A3 timeout / limit / min / max |
|---|---:|---|---|
| `speed-q17-8192-c32768-12` | 1 | 500s / 500 / 500 / 540 | 1100s / 1100 / 1100 / 1140 |
| `speed-q4-2048-c16384-01` through `-12` | 12 | 500s / 500 / 500 / 540 | 1100s / 1100 / 1100 / 1140 |
| `speed-q4-8192-c16384-01` through `-12` | 12 | 500s / 500 / 500 / 540 | 1100s / 1100 / 1100 / 1140 |

- **T17 launcher receipt and registered basis.** The old q17 block 12 ran under the lease and returned 124 at its 500-second timeout. The 520 seconds in A3's `2 * 520 + 60` formula are a registered planning input. The timeout censored the measurement at 500 seconds. A3 attributes the observed wall time to model loading under host I/O contention. The CPU receipts establish the configured rails and admission budget. [T17 wrapper log](/tmp/forge-gpu-run.log:6664) · [A3 order](../../../../../orders/APA_DS1DEF_F1_A3_CAP_RAILS.md)
- **Mechanical comparison.** Verified the required copy at SHA-256 `f6878c654fcdebd83edb5da62bf73f80129b7ef686df9c58a6014c2df54dbc19`. Generated the candidate in scratch with the register's `seal-a3` command and published it after comparison. Restoring the four rail values for the 25 rows and the old `head` and register pin reproduced the original file byte for byte. The 648 matching rows include all 23 finished q17 capacity rows. All other script pins, the build records, product and token hashes, receipt pins, and baseline `6010c96e` matched. The register pin is now `10214cf1f0d82351b15d01f87a5b3a68a25e2a935caabd3de12a3b5b00383640`. The new head is the A3 order commit `8453fea9ae3499ac8d687e0905bd4768ea29abc5`. [Rail diff](RAIL_DIFF.json)
- **Amendment binding.** Moved amendment 05 with `mv -n` under its superseded name. Amendment 06 binds the same harness mapping and text to the new seal and its `rebinds` record points to the archived 05 document and old seal. The archive's SHA-256 matches the original 05 file. [Publication receipt](PUBLISH.json) · [Amendment 06](../STAGED_AMENDMENT_06.json) · [Superseded amendment 05](../SUPERSEDED_STAGED_AMENDMENT_05_sealf6878c65.json)
- **CPU launcher verification.** Each receipt includes the exact sealed argv, process exit, launcher JSON, and before/after output checks. All 25 reported `would_start=true` and a 40-second budget surplus, with their live output paths absent before and after. The launcher returned in its dry-run branch, before lease acquisition and log writes. [Dry-run receipts](DRY_RUN.jsonl)
- **CPU seal verification.** The command below exited 0 with empty CUDA visibility and without acquiring a lease. It verified the manifest digest, rebound script pins, patch, input token hash, and pinned receipts. [Seal check](SEAL_CHECK_REPLAY.log)

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH=./scripts timeout 90s python3 -B -P -c 'from apa_ds1def_step import ART, check_seal, sha; manifest = check_seal(); assert len(manifest["lines"]) == 673; print("check_seal accepted", len(manifest["lines"]), "staged lines, SHA-256", sha(ART / "STAGED_MANIFEST.json"))'
```

## Operand census

- `apa_ds1def_step.py` passes `row["limit_s"]` to the per-arm subprocess in `child()`. [Step](../../../../../scripts/apa_ds1def_step.py#L214)
- `apa_ds1def_cpu.py` checks the launcher's dry-run budget against the reported minimum and requires that minimum to equal `row["limit_s"]`. [CPU driver](../../../../../scripts/apa_ds1def_cpu.py#L161)
- `apa_ds1def_register.py` reads the old rail in `wall_estimates()` for the prior-attempt filter, uses it in `rederive_lines()` for F1's limit and estimates, and writes the A3 rails in `seal_a3()`. The registered grep found these references and the step and CPU readers above. It found zero in the harness. [Register](../../../../../scripts/apa_ds1def_register.py#L335)
- The lead runner reads `entry["argv"]` and passes it unmodified beneath its 2,700-second wrapper. The launcher evaluates `--min` and `--max` with its 30-second default margin and hands off the sealed inner GNU `timeout` command during live execution. The lead's Tensor-block margin is 1,200 seconds. [Lead runner](../../../../../lead/ds1def_gpu/ds1def_lead_lines.py#L84) · [Tensor-block margin](../../../../../lead/ds1def_gpu/tensor_blocks.py#L6)

## Deviations

- The first register command exited 1 with `ModuleNotFoundError: No module named 'apa_ds1def_common'`. Added the established `PYTHONPATH=./scripts` environment and regenerated in a fresh scratch directory. [Ledger](LEDGER.md)
- The first seal-check one-liner reached its reporting step, then exited 1 with `FileNotFoundError: [Errno 2] No such file or directory` for `f1/r2/S`. The one-liner above corrected the digest print path and exited 0. Both deviations were invocation errors. Zero source repairs were required. [Failed invocation](SEAL_CHECK.log) · [Successful replay](SEAL_CHECK_REPLAY.log)

## Prior art

APA-DS1DEF-I1 round 2 A1 and Forge GPU Window GW3 / L79 (2026) supply the four-rail layout and launcher admission convention. A3 supplies the 25 labels and the registered `2 * 520 + 60` rail. [A1 order](../../../../../orders/APA_DS1DEF_I1_R2_A1_RAILS.md) · [A3 order](../../../../../orders/APA_DS1DEF_F1_A3_CAP_RAILS.md)

## CHANGELOG entry

2026-12-07 — APA-DS1DEF-F1 A3 — Set the outer timeout, arm limit, and launcher minimum to 1,100 seconds and launcher maximum to 1,140 seconds for the 25 speed rows named in A3.1. Re-sealed the manifest and rebound amendment 05 as amendment 06 under A3.2–A3.3. Registration commit `8453fea9ae3499ac8d687e0905bd4768ea29abc5`. Implementation commit pending lead integration.

## Files written

- Register source at `scripts/apa_ds1def_register.py`.
- Published files in `f1/r2/` are `STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`, and `STAGED_AMENDMENT_06.json`. The original `STAGED_AMENDMENT_05.json` moved to `SUPERSEDED_STAGED_AMENDMENT_05_sealf6878c65.json`.
- Evidence under `f1/r2/a3/` includes `RAIL_DIFF.json`, `PUBLISH.json`, `DRY_RUN.jsonl`, `SEAL_CHECK.log`, `SEAL_CHECK_REPLAY.log`, `LEDGER.md`, and `REPORT.md`.
- Scratch under `/tmp/ds1def_f1a3_scratch/` contains `STAGED_MANIFEST_F1.json`, `check_rail_diff.py`, `dry_changed.py`, and `candidate_with_pythonpath/STAGED_MANIFEST.json` and `candidate_with_pythonpath/STAGED_MANIFEST.sha256`. The initial `candidate/` directory is empty. The dry runs created no `forge.log`.
- Existing Git ignore rules cover the published manifest JSON, amendment JSON files, and the A3 JSON and log receipts. The files are present on disk. There were no Git writes, deletions, or GPU runs.
