# APA-DS1PORT-I1 Amendment 7

**Seat verdict RED.** H1, the local r7 seal, all dry runs and G6 passed. H2 failed on 25 of 495 runnable lines. The A7 archive comparison also found four inherited CPU receipt discrepancies. The lead's GPU exits, L160 and the A6.1 timing bar remain pending.

## Harness changes

- A7.1 uses the fixed scripts directory on the lease-side pytest path. The sole importer is `scripts/apa_ds1port_step.py:181` and its path is installed at line 143. Tickets collected 9 IDs per arm and status collected 15 per arm. Both matched the frozen catalogues.
- A7.2 records the non-clearing peek, EndCapture's returned status and the consumed slot at `scripts/apa_ds1port_harness/recovery.py:57–60`. They flow to `recovery.json` under `failure` at line 96. The sole wrapped invocation is the append at line 68 following installation at line 66. The public dispatch calling it is `tensor_cuda/tensor_cuda/__init__.py:1795`. The retry and its assertions begin at line 80. The host worker stopped on its first CUDA allocation, so the lead's GPU run is required to observe the three values and score the retry.
- A7.3 recognizes the suffix at `scripts/apa_ds1port_step.py:134`. The [patch](PORT_A7.patch) reproduced the three edited scripts and the checksum sidecar with a fuzz-zero replay from `4e3147e51`.

## Host gates

H1 used the unchanged script and Build P. The [fresh receipt](HARNESS_HOST_CHECK_H1_A7.json) contains 25 step/cell entries, 51 slice sites, 152 binding records and two ticket input exports. The 76 step/cell and slice rows passed. The four recovery slice line numbers account for the fresh receipt's differences from A5.

| H2 step | Passed | Failed |
|---|---:|---:|
| append-rows | 2 | 0 |
| compact | 1 | 0 |
| compact-timing | 120 | 0 |
| copy | 5 | 0 |
| copy-memory | 1 | 0 |
| distinct | 6 | 0 |
| identity | 1 | 0 |
| logit-cell | 10 | 0 |
| logit-window | 40 | 0 |
| prefix | 1 | 0 |
| recovery | 1 | 0 |
| speed | 60 | 0 |
| status | 1 | 0 |
| suite | 220 | 25 |
| tickets | 1 | 0 |
| **Total** | **470** | **25** |

All 495 sealed runnable argv reached a worker launch. The [H2 receipt](HARNESS_HOST_CHECK_A7.json) records 773 worker invocations, their actual exits, and the expected and observed stops. All 31 mutation-bearing commands reached their mutant worker. Repeated model and timing rows used the first-worker stop where the complete run order was already exercised by representative commands. A first-worker stop proves neither a mutation kill nor a live result.

The 25 red rows collected zero of 781 sealed IDs after their module reported `Skipped: no CUDA device`. The unchanged shard selector gave `INTERNALERROR> AssertionError: collection differs from sealed file`, pytest exit 3. Build B failed collection and the lease parent stopped before Build P.

| CUDA-gated module | Failed rows | Missing IDs |
|---|---|---:|
| test_contract.py | suite-011-01, suite-011-02 | 75 |
| test_conv.py | suite-012-01, suite-012-02, suite-012-03 | 83 |
| test_fix1_findings.py | suite-013-01, suite-013-02 | 47 |
| test_fix2_findings.py | suite-014-01 | 19 |
| test_fix3_findings.py | suite-015-01 | 6 |
| test_fix4_findings.py | suite-016-01 | 18 |
| test_fix5_findings.py | suite-017-01 | 23 |
| test_fix6_findings.py | suite-018-01, suite-018-02 | 67 |
| test_fix7_findings.py | suite-019-01, suite-019-02 | 75 |
| test_fix8_findings.py | suite-020-01 | 33 |
| test_lstm.py | suite-021-01, suite-021-02, suite-021-03 | 117 |
| test_norms.py | suite-022-01, suite-022-02, suite-022-03, suite-022-04 | 146 |
| test_small_ops.py | suite-023-01, suite-023-02 | 72 |

## Seal and archive

The local r7 manifest SHA-256 is `f5e02ea6dd97f6ad6949375ebd6a8b35be994511417ed9c6dfb155daec03397f`. All 495 dry runs returned exit 78 and empty stderr. The dry JSON records the exact lease argv and available admission for each. The two-device line remains marked `not_runnable: one device`. [Manifest](STAGED_MANIFEST.json) · [Dry journal](DRY_RUNS_A7.jsonl) · [L118 output folders and exits](L118_A7.tsv)

The sealed r6 inputs rehashed identically across 11 engine modules, 48 sources per export, five auxiliary modules, 356 fixture copies, 36 CPU receipts and the token input. The 343 base prerequisites point to r7 directories. [Digest comparison and prerequisite paths](RESEAL_A7.json)

The archive check against `4e3147e51` is RED. Its `COPY_DEPS.json` blob starts `8746330321e5` and the local r6 pin starts `ea8579935469`. The archive omits `G8_NATIVE_B.json`, `G8_NATIVE_P.json` and `TEST_READS_A5.json`. The local files match the existing pins. The check retained the pins and the earlier receipts. [Archive comparison](A7_DIFF.json) · [L160 file inventory](L160_FILES_A7.txt) · [Git status snapshot](L160_STATUS_R7.txt.gz)

## Execution notes

The first H2 pytest batch encountered 29 `/dev/null` permission errors in the nested Bubblewrap command. Giving that namespace a standard-device `/dev` resolved the instrument error on all 29 attempts. Twenty-two passed after the retry, and seven reached the same CUDA-gated collection failure as the other 18 red rows. The H1 mount diagnostics and the compact timing JSON representation correction are recorded in the ledger. Initial read-only orientation commands ran without the prescribed timeout. The gates used bounded foreground commands with CUDA hidden.

The host driver lives under `host_a7/`. Its inputs are the sealed step argv, the real build exports and the recorded pytest catalogues. Run from the worktree root with `CUDA_VISIBLE_DEVICES=` and prepend `$PWD/artifacts/apa_ds1port_impl/host_a7/nested-bin` to `PATH` for the standard-device nested mount. Invoke `python3 -B -P artifacts/apa_ds1port_impl/host_a7/check.py /tmp/<fresh-name> <sealed-line> ...` with bounded batches. The collect-only plug-in writes the checkpoint after the real pytest recorder completes. The lease shim refused both a visible CUDA mask and a synthetic NVIDIA device marker. Scratch prerequisites let the mutant commands read the registered r7 base paths.

G6 passed. Actual GPU folders stayed untouched, including under the nested mount. The proof audited the production source diff and every sealed build digest. Zero GPU executions, builds, git writes, deletions and DELETE_ME moves. Raw attempts and controls are under `/tmp/ds1port_impl_r7.JMaCPH`. [Execution ledger](LEDGER_A7.md)

## Prior art

- NVIDIA CUDA Runtime API 12.6 (2024) supplies the error-slot peek and consume semantics. A7 chooses their placement around the existing harness EndCapture call.
- CPython 3.12 (Python Software Foundation, 2023), pytest 9.0.2 (pytest developers, 2025), Linux mount namespaces (Linux 2.4.19, 2002) and Bubblewrap (2016) supply the subprocess, collection and mount interfaces. A7 composes these interfaces around the sealed commands. External dates unverified — lead to check `pytest 9.0.2 release date`, `Linux 2.4.19 mount namespace` and `Bubblewrap initial release 2016`.
- No prior art known to me for the path and suffix corrections beyond the existing Project-Tensor harness.
