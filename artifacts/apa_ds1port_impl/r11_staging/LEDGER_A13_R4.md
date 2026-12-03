# APA-DS1PORT-I1 A13 round 4 ledger (Claude seat)

- **Start.** `DISPATCH_HEAD_R4.txt` written first: HEAD `a0c78844ede11123ebf38489cae75cda69a8789f`, 2026-12-03 09:35:50 EST (order `a0c78844e`; round-3 records `9d7d8666e`). Live seal `d149f2e2`, sidecar `a52dcb60`; 981 live pins match and equal round 3's `LIVE_BEFORE.sha256` ([LIVE_BEFORE_R4.sha256](LIVE_BEFORE_R4.sha256)). Start status, tracked diff, build-tree hash and `gpu/` listing in scratch `/tmp/apa-a13-r4c`. MemAvailable 32.9 GiB, `/tmp` 61 GB, NVMe 97 GB.
- **Unchanged from round 3 (sha256).** Payload `apa_ds1port_step.py` `824b2350…`, `apa_ds1port_build.py` `8c300c19…`, `apa_ds1port_seal.py` `28a3153f…`, `BUILD_MD6.json` `63392ddc…` all equal round 3's APPLIED pins; the staged MD6 tree (34,017 files) equals round 3's built tree file for file (sha256 and size); module `ad4b7668…`. No rebuild.
- **Round-3 files moved, names unchanged** ([MOVED_ROUND3.tsv](MOVED_ROUND3.tsv)):
  - `payload/artifacts/apa_ds1port_impl/G0_SOURCES.json` -> `round3/payload/artifacts/apa_ds1port_impl/G0_SOURCES.json`, sha256 `e0d435ec666e6c98a1c950de9900873a819d393875f706479394ef1322b584fc`
  - `STAGED_MANIFEST.json` -> `round3/STAGED_MANIFEST.json`, sha256 `6819927abf1697684eb51343edb97ed7f609401d74d6e1135e84f9fb78cdf825`
  - `STAGED_MANIFEST.sha256` -> `round3/STAGED_MANIFEST.sha256`, sha256 `162b000e317b45a2f932c55d2db6b44c0fec3cf872ebb4d1a9d108160d0bc077`
  - `APPLIED.sha256` -> `round3/APPLIED.sha256`, sha256 `3db22d2226083a534cded1b2d486e8d74b313a4d9ebd9f2f46940a036f15e1b5`
  - `RERUN.tsv` -> `round3/RERUN.tsv`, sha256 `d9801e5170397193775c5fe26e1ad0b42d8d6763c03a8f525771d54b25aa4183`
  - `CARRIED.tsv` -> `round3/CARRIED.tsv`, sha256 `5270f4bf83b0ca401b8ac152dae6a1e2052af3dee5f36e7eab79df71a334ce1b`
  - `DRY_RUNS.jsonl` -> `round3/DRY_RUNS.jsonl`, sha256 `59446cec66c895ec835a3d6f46f7f7f672dbd7ba3abb0a7db4df3b7155324316`
  - `G5_CARRIED_AND_DRY.json` -> `round3/G5_CARRIED_AND_DRY.json`, sha256 `c53852687f3728d8da1355f85207d3dea16dd5fc7d008507601bd501ffd58b21`
  - `G0_SOURCES_DIFF.json` -> `round3/G0_SOURCES_DIFF.json`, sha256 `9b8b8929a2f9d85a4e346b7fd36bcdd99f9d8d753a0f55d744e70aeccd71acf8`
  - `APPLY_R11.md` -> `round3/APPLY_R11.md`, sha256 `a8a73274dca38850ea9993a6fa5a3b5abee58acc728969d9cb478cf9b4b3eca1`
- **G0 PASS.** Payload `G0_SOURCES.json` written from live by two text substitutions: before `5eff04f506d7b3c5e18d04a5a26d6688853426dbbf9d06b4bb6dccca57700ce1`, after `e8f7300df33837ac94af08f6f0f78a60c967d422b571bb8efbca75d5520e1f3f`. 50 leaf keys; exactly `builds.MD6.module` (`0d2078ed…` -> `ad4b7668…`) and `mutants.MD6.new` (`copy_rows(k,rows,start-1);` -> `copy_rows(k,rows,start>0?start-1:start);`) differ; a line diff shows only lines 31 and 72 ([G0_SOURCES_DIFF.json](G0_SOURCES_DIFF.json)).
- **Re-seal.** Fresh scratch export of `a0c78844e` with the payload and the ten held files, MD6 bound from `r11_staged/MD6`, live trees read-only, private `/dev`. `reseal_r11` from the r10 manifest (`d149f2e2`): manifest `8e107cf5fae96ca8c2632452bd01837fa5cd262cff10d2ea9b43412fcfab1fd4`, sidecar `cff91faa852252abeb1fce2445f6658a3c5250bce5930b5f18fc79ef554d4510`. Against r10: 3 scripts, `cpu_receipts` `BUILD_MD6.json` and `G0_SOURCES.json`, 31 mutant `out`/argv tails, added `a13`. Against round 3's manifest: only `cpu_receipts.G0_SOURCES.json` (`e0d435ec…` -> `e8f7300d…`). 981 applied pins; 9 differ from live; against round 3's `APPLIED.sha256` only `G0_SOURCES.json` and the two seal files differ ([APPLIED.sha256](APPLIED.sha256)).
- **G4 PASS.** `--verify-only` exit 0, its only output the seven `patching file` lines of its own patch replay ([VERIFY_R11_R4.log](VERIFY_R11_R4.log)); `--check-seal` exit 0, `Manifest, dependencies, modules and exported sources match.` ([CHECK_SEAL_R11_R4.log](CHECK_SEAL_R11_R4.log)). A13.3's record checks equal round 3's ([A133_CHECKS_R4.json](A133_CHECKS_R4.json)).
- **G5 PASS.** 31 of 31 re-run lines dry-run to exit 78 (`would_start` true, argv match, empty stderr); 469 runnable carried lines hold their registered exits in r7 (341), r8 (32), r9 (5) and r10 (92) folders, line entries identical to r10; `device-restore` excluded (one device). `RERUN.tsv`, `CARRIED.tsv`, `DRY_RUNS.jsonl` and `G5_CARRIED_AND_DRY.json` are byte-identical to round 3's (no receipt field depends on the seal digest).
- **G3/G6 PASS.** [STATUS_AUDIT_R4.txt](STATUS_AUDIT_R4.txt). No git writes, no GPU, nothing deleted outside `/tmp`; H1 and H2 not re-run (the ruling moves them to the lead's L160).
- **Staged for the lead.** [APPLY_R11.md](APPLY_R11.md) rewritten for the final seal without the conflict section; not executed.

## Prior art

No new algorithm, rule or proof technique this round. Re-sealing follows DS1PORT A12.5 `reseal_r10` and round 3's `reseal_r11` (Project-Tensor, 2026); the key-level JSON diff and SHA-256 pins (NIST FIPS 180-4, 2015) are as round 3.
