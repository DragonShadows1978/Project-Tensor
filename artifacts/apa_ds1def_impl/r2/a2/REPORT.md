# APA-DS1DEF-I1 round 2 amendment A2

**RED at SUITE_DIFF.** A2 specifies 49 stale test IDs. The two CPU export collections and the lead census identify **50** across the registered 16 shards. There are 49 IDs for absent functions and one for an absent parametrization. A2's 13 per-file stale counts also sum to 50. The verifier exited 1 with `AssertionError: ['exact_49_distinct_and_49_selected_removals']`. [Mechanical diff and per-ID evidence](SUITE_DIFF.json)

## Collection and comparison

- The sealed `Recorder` and `Shard` reproduced the original guard failure on B with the A1 `046-01` shard. Pytest exited 3 with `AssertionError: collection differs from sealed file` and recorded zero test phases. The lead's GPU step had mapped the failing worker to exit 2. [CPU reproduction](BASELINE_GUARD.json) · [Lead exit receipt](../gpu/suite-B-046-01.lead_stale_ids/exit.json)
- The register ran 13 full-file collections in each export with CUDA hidden. All 26 exited 0. B and P agreed for each file and each collection equalled the sealed full-file set after the recorded removals. In both copies of `test_apa_sp3.py` at lines 195–196, `test_protocol2_wrong_stream_sha_red` has only `attack=['file_bytes']`. Its `[canonical_bytes]` ID is the fiftieth stale ID. [Register output](REGISTER.log) · [Source and collection evidence](SUITE_DIFF.json)
- The candidate contains 50 selected-ID removals and 81 removals from the full-file lists, which repeat for split files. Each shard retains a nonempty ordered selection. The byte comparison of JSON values passed for every one of the 625 line rows in order, all 230 other suite entries, all 37 other script pins and every top-level field outside `head`, `scripts` and `suite`. The comparison independently found 309 lead `exit.json` files at their sealed paths with registered exits, while the order states 310 passes. All 625 rows matched. The 309 locally confirmed passes belong to rows outside the affected set. [Comparison and lead receipt labels](SUITE_DIFF.json)

## Seal and gate status

| Item | Status |
|---|---|
| Active A1 manifest SHA256 | `d7bcc7314ab65078aa3c6c811f123753efecbed728ff7f88fced0837f1968128` |
| A2 candidate SHA256 in scratch | `15845d06f9f481fbb32e205af9d0415d8a5c46707448bb3d0d8d47b348c70988` |
| A1 amendment binding | `STAGED_AMENDMENT_02.json` still binds to A1 |
| A2.3 sealed shard proof | Pending at STOP, 0 of 32 candidate shard collections |
| A2.4 publication and rebound amendment | Pending at STOP |
| A2.4 launcher dry runs and candidate seal check | Pending at STOP, 0 of 625 dry runs |

Before the register edit, A1 passed `check_seal()` with all 625 rows. The worktree now contains the candidate register with SHA256 `dacc08114e6afe77f9f0c8d199146da9d06f53f6c02d88a286267f029d0fc2e5`. The active A1 seal still pins `c3f71d8643fad3ec46bf419182918ed18d2f1e86cd8947a31d94ea6ff83aff14`, so its script-pin check would now fail. Publication requires the lead to resolve the 49-ID count against A2.1's removal rule in a registered amendment. GPU execution and the six missing fixture inputs remain open with the lead. [Active sidecar](../STAGED_MANIFEST.sha256) · [A1 amendment](../STAGED_AMENDMENT_02.json) · [Script-pin comparison](SUITE_DIFF.json)

## Operand census

- `scripts/apa_ds1def_step.py:103` reads the sealed shard and passes its `full_file_ids` and `ids` to `Shard` for suite worker collection.
- `scripts/apa_ds1def_cpu.py:301` enumerates the shard keys for the suite scorer. Its CPU test runner at line 118 instead uses `tests.G7.cpu_catalogues`.
- `scripts/apa_ds1def_pytest.py:49` consumes the two lists through `Shard`. `Recorder` at line 8 records the selected collection through pytest hooks.
- `scripts/apa_ds1def_register.py:186` reads DS1's suite, checks it against A1 and derives the candidate. The original G0 registration at lines 310 and 335 reads the DS1 suite directly. The requested source search found no other direct suite-key readers in the scripts and harness. The lead's separate census helper also reads the suite.

## Deviations

- The `forge-gpu-run --version` probe exited 64 with `forge-gpu-run: unrecognized arguments: --version` before admission. It lacked the registered dry-run and scratch-log environment and appended one `no-window 64` row to `/tmp/forge-gpu-run.log`. The wrapper launched neither a lease nor a staged command. [Ledger](LEDGER.md)
- The first baseline probe passed a string receipt path and ended with `AttributeError: 'str' object has no attribute 'write_text'` after emitting the expected collection assertion. The corrected replay used a `Path` and produced the full receipt. One read-only preflight inventory also encountered a null nonpacked signal path. The repeated inventory checked the registered B and P modules. The CUDA-hidden helper reported a `tc_signal` cleanup diagnostic containing `cudaErrorNoDevice: no CUDA-capable device is detected`. Its collect-only receipts confirm zero executed test phases. [First transcript](BASELINE_FIRST_ATTEMPT.json) · [Replay](BASELINE_GUARD.json)

## Prior art

Project-Tensor's DS1 r15 `Shard` (2026) supplies the full-file node-ID comparison and ordered selection. A2 supplies the CPU membership filter and 16-key scope. No prior art known to me for the A2-specific selection rule. Project-Tensor's Forge GPU Window GW3 (2026) supplies the dry-run interface. [Register annotation](../../../../scripts/apa_ds1def_register.py#L212) · [Ledger](LEDGER.md)

## CHANGELOG entry

2026-12-06 · APA-DS1DEF-I1 round 2 A2 · Derive candidate suite shards from matching B and P CPU collections under A2.1 and compare the candidate against the copied A1 seal under A2.2. The count check stopped publication at 50 stale IDs against the registered 49. Order commit `f5d62a5d22339e52998d1a3a2f1d076a093507f1`. Implementation commit pending lead action.

## Files written

- `scripts/apa_ds1def_register.py`
- `artifacts/apa_ds1def_impl/r2/a2/` holds `BASELINE_FIRST_ATTEMPT.json`, `BASELINE_GUARD.json`, `REGISTER.log`, `SUITE_DIFF.json`, `LEDGER.md` and this report.
- `/tmp/ds1def_impl_r2a2_scratch/` holds `STAGED_MANIFEST_A1.json`, the candidate `STAGED_MANIFEST.json` and `STAGED_MANIFEST.sha256`, `a2_verify.py`, `baseline-replay-B-046-01/record.json` and 13 catalogue JSON files per arm under `catalogue-B/` and `catalogue-P/`. The initial `baseline-B-046-01/` receipt directory is empty.
- The instrument probe appended a record to the preexisting `/tmp/forge-gpu-run.log` outside the scratch root.

## Resume (ruling 1)

**PASS for A2.3 and A2.4.** The CPU collection proof passed for all 32 B/P shard runs. The run 1 candidate was published byte for byte, `STAGED_AMENDMENT_03.json` binds to its seal, all 625 launcher dry runs exited 78, and `check_seal()` accepted 625 lines.

- **SUITE_DIFF recheck.** 50 distinct selected IDs were removed from the 16 registered shards. There are 49 absent functions and one absent parametrization, `tensor_cuda/tests/test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]`. The report records each ID and reason, including the 81 removals counted across repeated full-file lists. Every shard retains a nonempty ordered selection and the 13 archived B/P full-file collections agree. All prior comparisons and operands reproduced outside the count assertion. The 625 ordered line rows, 230 other suite entries, 37 other script pins and remaining top-level fields are byte-identical to A1. The published manifest contains one register pin. The original A2 candidate head is `f5d62a5d22339e52998d1a3a2f1d076a093507f1`, the parent of ruling commit `3a24e1c880ba305ddeb6852c8bb2334bfa31ab25`. [Ruling 1 comparison](SUITE_DIFF_RULING1.json) · [Run 1 comparison](SUITE_DIFF.json)
- **A2.3 CPU collection.** The sealed `Recorder` and `Shard` ran from the registered B and P exports with CUDA hidden. All 32 exited 0 and matched their ordered selections, with 314 selected node IDs per export and zero test phases. This includes B `046-01`, which hit the collection guard under A1. [Per-shard transcripts](SHARD_COLLECT.json)
- **A2.4 publication.** The manifest SHA256 is `15845d06f9f481fbb32e205af9d0415d8a5c46707448bb3d0d8d47b348c70988`. The preserved register SHA256 is `dacc08114e6afe77f9f0c8d199146da9d06f53f6c02d88a286267f029d0fc2e5`. Amendment 02 was moved under its superseded name. Amendment 03 retains its script mapping and text and records the new binding. [Publication receipt](PUBLISH.json) · [Active amendment](../STAGED_AMENDMENT_03.json) · [Archived amendment](../SUPERSEDED_STAGED_AMENDMENT_02_seald7bcc731.json)
- **Launcher and seal.** Each sealed argv ran once through the real launcher in dry-run mode. All 625 JSON receipts report `budget >= min` with minimum surplus 40.0 s. Exit 78 and state `halted` were recorded on every row. The output-path metadata matched before and after each run, including the 309 paths already present. The one-line CPU `check_seal()` command returned 0. [Every launcher exit](DRY_RUN.jsonl) · [Dry-run summary](DRY_SUMMARY.log) · [Seal check](SEAL_CHECK.log)

### Deviations and scope

The resume took the registered publication path from the preserved candidate. No L56 repair was used. All 32 collection child processes emitted the existing `tc_signal` cleanup diagnostic `cudaErrorNoDevice: no CUDA-capable device is detected` on stderr. The exit, guard and exact selected IDs were verified from the same runs. The launcher received the requested scratch `FORGE_GPU_RUN_LOG` path and returned through its dry-run branch before append logging. Per-line logs are in the receipt directory. The lead owns lease-side proof and GPU execution. The six missing absolute fixture inputs remain open. [Ledger](LEDGER.md) · [Shard transcripts](SHARD_COLLECT.json)

### Prior art

Project-Tensor's DS1 r15 `Shard` (2026) supplies the full-file node-ID guard and ordered selection. Forge GPU Window GW3 (Project-Tensor, 2026) supplies the early dry-run exit and admission JSON. A1 supplies the per-line receipt comparison. Ruling 1 applies the corrected count to the existing A2 filter and validates the preserved candidate. No prior art known to me for the A2-specific selection rule. [Register annotation](../../../../scripts/apa_ds1def_register.py#L212) · [Ledger](LEDGER.md)

### CHANGELOG entry

2026-12-06 · APA-DS1DEF-I1 round 2 A2 ruling 1 · Confirmed the 50 stale IDs under A2.1, proved the 16 candidate shards in both exports, published the preserved candidate and rebound amendment 02 as amendment 03. Ruling commit `3a24e1c880ba305ddeb6852c8bb2334bfa31ab25`. Implementation commit pending lead action.

### Files written

- `r2/a2/` received `SUITE_DIFF_RULING1.json`, `SHARD_COLLECT.json`, `PUBLISH.json`, `DRY_RUN.jsonl`, `DRY_SUMMARY.log` and `SEAL_CHECK.log`. This report and `LEDGER.md` were appended.
- The published pair is `r2/STAGED_MANIFEST.json` and `r2/STAGED_MANIFEST.sha256`. `r2/STAGED_AMENDMENT_03.json` is new. `r2/STAGED_AMENDMENT_02.json` was moved to `r2/SUPERSEDED_STAGED_AMENDMENT_02_seald7bcc731.json`.
- New scratch under `/tmp/ds1def_impl_r2a2_scratch/` consists of `a2_ruling1_verify.py`, `a2_ruling1_dry.py`, `STAGED_MANIFEST_A1.sha256` and one `record.json` in each of the 32 `ruling1-sealed-{B,P}-<key>/` directories.
