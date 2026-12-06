# APA-DS1PORT-I1 A14 round 5 report

**Seat PASS.** r14 is staged at manifest SHA-256 `abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6`. G1–G4, G6, H1, H2 and all 360 dry runs passed. The lead's apply, L160 and fresh GPU run remain pending. A6.1 still requires a P/B upper bound of at most 1.05 in every cell. [APPLY_R14.md](APPLY_R14.md), [STAGED_MANIFEST.sha256](STAGED_MANIFEST.sha256), [LEDGER_A14R5.md](LEDGER_A14R5.md)

The staged step recognizes the `-r14` out-name suffix. The staged seal adds `reseal_r14` and its CLI option, starting from the registered r13 digest. Only the two script payloads are staged. [apa_ds1port_step.py:153](payload/scripts/apa_ds1port_step.py#L153), [apa_ds1port_seal.py:491](payload/scripts/apa_ds1port_seal.py#L491), [PORT_A14R5.patch](PORT_A14R5.patch)

| Gate | Evidence |
| --- | --- |
| G1 | Structural diff found exactly 360 changes each to the timeout value, lease maximum, argv out path and JSON out path. Both authorized script pins and the sidecar digest changed once. The other 621 entries match. Unexpected differences and r13 self-diff are both zero. [G1.json](G1.json), [CHANGED.tsv](CHANGED.tsv) |
| G2 | r13 pins, live bytes and staged export bytes agree for `compact_timing.py` (`e527ba60ca05c997cb996134a14e5c1ae7a0dae84c7287b4a44337e1d228aec1`) and `apa_ds1port_score.py` (`4f4aae316f63d7a3892877ee5c58ac416d98603f961c3a8107f68bb39bdd06f1`). [G2.json](G2.json) |
| G3 and G6 | Read-only Git inventories agree and show only the pre-existing held `COPY_DEPS.json` tracked diff. All 981 live seal and transitive paths match by SHA-256. The build and GPU inventories agree for 999,805 hashed files and 77,956 directories. All 234 r13 P records stayed unopened and match by file metadata and the lead's retained digests. [G3_G6.json](G3_G6.json), [LIVE_BEFORE.sha256](LIVE_BEFORE.sha256), [LIVE_AFTER.sha256](LIVE_AFTER.sha256) |
| G4 | Patch replay at fuzz zero, applier checksums, seal check and verify-only passed in scratch. Carried entries comprise 500 verified exits, 120 superseded lines and the two-device line. [APPLIED.sha256](APPLIED.sha256), [CHECK_SEAL.log](CHECK_SEAL.log), [VERIFY.log](VERIFY.log), [CARRIED.tsv](CARRIED.tsv) |
| Dry runs | The real `forge-gpu-run` returned exit 78 for all 360 lines and echoed max 900 and the sealed `timeout 600s` argv. Zero output folders were created. [DRY_RUNS.jsonl](DRY_RUNS.jsonl) |
| H1 | All 25 step rows and 51 slice rows passed. All 10 compact rows equal the pin. The output has the same 13 slice source-coordinate offsets seen in r13 L160. [H1.json](H1.json), [H1_SUMMARY.json](H1_SUMMARY.json) |
| H2 | All 360 parents exited 0. Each launched the three sealed arms. All 1,080 worker traces show `torch.cuda.get_device_name(0)` and end with `RuntimeError: No CUDA GPUs are available`. The seal passed afterward. [H2_ROWS.tsv](H2_ROWS.tsv), [H2_FIRST_WORKER.log](H2_FIRST_WORKER.log), [CHECK_SEAL_AFTER_H2.log](CHECK_SEAL_AFTER_H2.log) |

The live r13 manifest SHA-256 was `6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3` before and after. Its sidecar SHA-256 was `a9831df527bd31fb675d8f0f4c8109b376da55fdc0cfd4d1196f76ded7d64413` before and after. L118 located 37 hits and L167 located 92 (seal 66, step 10, score 16). The inventory lists every staged file. [G3_G6.json](G3_G6.json), [L118_CENSUS.tsv](L118_CENSUS.tsv), [L167_GREP.txt](L167_GREP.txt), [L160_FILES.txt](L160_FILES.txt)

## Deviations

The first verify-only and H2 launches inherited a read-only `/tmp`. Verify-only raised `OSError: [Errno 30] Read-only file system: '/tmp/ds1port_impl_patch_mycn27h2'`. All 360 initial H2 parents exited 2 before starting their workers with the same error on their own scratch paths. The fresh retries used writable `/tmp` and the registered gate criteria. The first G6 comparison also tripped on different checksum-list row ordering. Comparing the registered per-path hashes found zero differences. [VERIFY_FIRST_ATTEMPT.log](VERIFY_FIRST_ATTEMPT.log), [H2_FIRST_ATTEMPT_PARENT.log](H2_FIRST_ATTEMPT_PARENT.log), [G3_G6_FIRST_COMPARISON.json](G3_G6_FIRST_COMPARISON.json)

## Prior art

Project-Tensor DS1PORT `reseal_r13` (2026) provides the pinned re-seal and on-disk check pattern and the existing suffix handling supplies the out-name rule. The lead's A14r5 ruling supplies the in-place substitutions. GNU Coreutils `timeout` and System-Claude's `forge-gpu-run` GW3 (2026) provide the existing timeout and admission interfaces. [PORT_A14R5.patch](PORT_A14R5.patch)

## CHANGELOG entry

2026-12-04 — APA-DS1PORT-I1 A14r5 (`46d75a6e0`, ruling). Re-seal the 360 compact tri-arm lines as r14 using a 600 s line timeout and a 900 s lease ceiling. Accept `-r14` out names in the step and add `--reseal-r14` to the seal tool. Applied commit pending lead. [Registration](../../../orders/APA_DS1PORT_I1_A14_R5_R14_TIMEOUT_RESEAL.md)
