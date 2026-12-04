# APA-DS1PORT-I1 A14 round 3 report

**PASS. r13 is staged.** G1–G4, H1, H2 and G6 passed. H2 passed 360 of 360 lines with all 1,080 workers reaching `torch.cuda.get_device_name(0)` and stopping with `RuntimeError: No CUDA GPUs are available`. The lead's runner integration, apply, L160 and GPU acceptance are pending. [H2_SUMMARY.tsv](H2_SUMMARY.tsv), [H2_ROWS.tsv](H2_ROWS.tsv), [H2_FIRST_WORKER.log](H2_FIRST_WORKER.log), [APPLY_R13.md](APPLY_R13.md)

The compact worker records procfs CPU and load immediately after `boot()` and after the timed loop. The worker path grep returned exit 1 with zero clock-query matches. The round 3 manifest differs from round 2 solely at the compact worker pin. The scorer, step, re-seal mechanism, quiet check and H2 helper are byte-identical to round 2. The staged manifest SHA-256 is `6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3`. [WORKER_NO_NVIDIA_SMI.txt](WORKER_NO_NVIDIA_SMI.txt), [PORT_A14R3.patch](PORT_A14R3.patch), [STAGED_MANIFEST.sha256](STAGED_MANIFEST.sha256)

| Gate | Evidence |
| --- | --- |
| G1 | Ten exact estimator rows, seven registered scorer cases and three controls, 18 stand-in processes under the six arm orders. The worker stand-in exercised both snapshot boundaries with a PATH lacking the clock tool and observed zero subprocess calls. [G1.json](G1.json) |
| G2 | Six AST identities against r12 and 240 carried B null arm records matching pinned operand digests and geometry. [G2.json](G2.json) |
| G3 | Four staged scripts in the live-to-r13 patch. Patch replay matched the staged bytes. The tracked diff outside staging was the existing held `COPY_DEPS.json`. [PATCH_REPLAY.log](PATCH_REPLAY.log), [STATUS_AUDIT.txt](STATUS_AUDIT.txt) |
| G4 | Scratch re-seal, applied hashes, seal check and verify-only passed. All 360 real dry runs used the sealed argv and exited 78. There are 120 superseded r12 P/B lines, 500 carried receipt exits including the 120 null lines, and one carried one-device exclusion. [G4.json](G4.json), [DRY_RUNS.jsonl](DRY_RUNS.jsonl), [NEW.tsv](NEW.tsv), [SUPERSEDED.tsv](SUPERSEDED.tsv), [CARRIED.tsv](CARRIED.tsv) |
| H1 | 25 step rows and 51 slice rows passed. All ten compact rows match the old pin and the full record matches the r12 H1 rerun. [H1.json](H1.json), [H1_SUMMARY.json](H1_SUMMARY.json) |
| H2 | 360 parent exits of 0 and 1,080 worker no-device stops at the first CUDA call. The seal still passed afterward. [H2.json](H2.json), [CHECK_SEAL_AFTER_H2.log](CHECK_SEAL_AFTER_H2.log) |
| G6 | SHA-256 matched across 981 live seal paths and 998,173 regular files under the live build and GPU trees. Read-only Git status matched outside staging. [STATUS_AUDIT.txt](STATUS_AUDIT.txt), [LIVE_BEFORE.sha256](LIVE_BEFORE.sha256), [LIVE_AFTER.sha256](LIVE_AFTER.sha256) |

Moved and hash-verified all 46 round 2 files as a complete bundle at `round2/`. The file list and SHA-256 permit direct verification from staging. The L160 inventory includes current and archived receipts. [ROUND2_MOVED.sha256](ROUND2_MOVED.sha256), [L160_FILES.txt](L160_FILES.txt)

The initial archive preflight used an incorrect count and stopped before moving files. The first export inherited a tracked-file list that included moved paths and stopped at tar's `Cannot stat: No such file or directory`. The successful export excludes staging and uses a fresh scratch root. H1 ran with a separate receipt copy. Its first summary compared unrelated slice coordinates to the older pin, and H2's first summary misread the arm field. The corrected summaries use the original successful gate outputs. Scratch is retained at `/tmp/apa-ds1-a14r3.6BCUuDpc`. [Ledger](LEDGER_A14R3.md), [PREPARE_FIRST_ATTEMPT.log](PREPARE_FIRST_ATTEMPT.log)

## Prior art

Linux procfs (1992), documented in `proc_pid_stat(5)` and `proc_loadavg(5)), supplies the CPU and load fields. Round 3 changes the sampling boundary and worker schema by lead ruling. The carried scorer and quiet check retain their round 2 prior-art annotations. [Round 2 ledger](round2/LEDGER_A14R2.md)

## Changelog entry for the lead

2026-12-03 · APA-DS1PORT-I1 A14 round 3 · Ruling `731d872c9`. Re-stage r13 with CPU and load snapshots after `boot()` and after the timed loop. The ruling assigns SM and memory clock diagnostics to the lead runner around each line.
