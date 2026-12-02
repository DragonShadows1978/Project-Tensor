# TV1 round 2 F3, Amendment 2

**Partial acceptance.** GR, GJ, G3, G4 and G5 passed. All 71 lines dry-ran once with exit 78 on the H0 export. F08 final-commit binding remains open. The seat can bind the current commit and its patch. Only the lead can create the commit containing those bytes. The device suite, L160 and confirm review remain with the lead.

| Export | Source identity |
|---|---|
| Build B | 7a21f68e4509134ca301b625756552aabedeed85, same suite driver as the after arm |
| Pre-F3 | 23c324ee55f4d1d51b18d2a8962e84ac3a0c775e |
| F3 H0 | a09f1b609335b86d109471286ceba5b57fe5f329 plus [SOURCE_F3.diff](SOURCE_F3.diff), SHA-256 62d7ea4649af4e5bfbeb1badf9fd129b754fd118d2fd25ef49a3c5703b0fa089 |

## Judge results

| Gate | F2 | F3 |
|---|---|---|
| P1, real G3 receipts, 18,245 paired-inventory phase keys | Exit 1, 686 missing-default entries and one missing rewrite-evidence entry | Exit 0, zero findings |
| P4, removed root-default ID, CPU and GPU compare | Both rejected, 687 missing-default entries and one missing-evidence entry | Both rejected, one missing-default entry |
| P4, removed shard ID, CPU and GPU compare | Both rejected, three unexpected phases alongside 686/1 pre-existing findings | Both rejected, three unexpected phases |
| P5, real G4 receipt | Rejected | Accepted. All 93 root errors were registered on Build B, including three move origins |
| P5, added off-list origin error | Rejected | Rejected with the origin term isolated and with the full error record |
| P10, fresh G1 | 37/49. The 12 LSTM rows showed exit 4 and the scorer supplied no outcome | 49/49. All 12 LSTM rows scored the registered pin failure at module collection, exit 4 |
| GJ | F2 controls and reference transcripts supplied | [Transcript](GJ_F3.txt) ends in GJ PASS. The intact export passed and the changed tracked blob failed. The archived incomplete G4 control still failed |

P1 uses the original F2 suite receipt paths and the intended-change file in each export. P4 uses the two IDs selected by the oracle. The GPU comparison consumed those CPU receipts in checksum-bound shard envelopes. The full-suite measurements remain the F2 measurements. P5 adds an actual move-origin module absent from the registered Build B error list. [G3](G3_F3.json) · [G4](G4_F3.json) · [GR](GR_F3.json)

The original short GJ comparison calls lack one or both required inventories or phases. The complete-evidence controls in the same run accepted the scoped pair, registered R9 skip and registered reason. The F2 individual-control driver is read from the registered scratch tree. Its digest is in [GJ_F3.json](GJ_F3.json). The full G2 audit stays narrowed under the lead ruling.

## Changes

- F01 at `scripts/tv1r2_compare.py:103` applies P4's baseline membership test. The GPU judge calls it at `scripts/tv1r2_f1_gpu.py:274`.
- F02 at `scripts/tv1r2_compare.py:107` requires each rewritten ID in both shard collections and preserves its baseline default-collection obligation.
- F03 at `scripts/tv1r2_f1_g4.py:59` applies the registered Build B allowance to the stored origin-error field. Line 156 computes the off-list field for newly constructed receipts.
- F05 at `scripts/tv1r2_f1_mutants.py:127` retains the failed module collection outcome. Line 138 checks the registered file, frame and assertion followed by pytest's assertion failure, with exit 4.
- F3 GPU staging uses fresh IDs, export names, scratch, plan and comparison outputs. [71 staged lines and real wrapper exits](GPU_LINES_F3.json) · [Plan](GPU_PLAN_F3.json)

The seat's plan binds HEAD plus the patch. A later F3 commit-only staging run needs a fresh output path because the stage writer uses exclusive creation. From the reviewed commit, the lead can use `--plan artifacts/tv1r2/f3/GPU_PLAN_F3_COMMITTED.json stage --commit HEAD` with the exported F3 staging script, source root set to the committed worktree, no patch argument, and the registered dry-run environment. The resulting plan records the resolved full commit and null patch. That lead run has no receipt in this dispatch.

## Storage and scope

The ledger records the NVMe and root-disk free bytes before each write-heavy batch. Zero NVMe waits. No GPU run, git write, or deletion by the seat. Temporary exports and control work are retained. [Ledger](LEDGER_F3.md) · [G5](G5_F3.json) · [Full git status](STATUS_F3.txt) · [Seat files and classifications](FILES_WRITTEN_F3.tsv) · [Retained scratch paths](SCRATCH_FILES_F3.tsv.gz) · [Caller and staged-line census](CALLERS_F3.tsv) · [Oracle copy hashes](ORACLES_F3.sha256)

## Deviations

Initial read-only discovery preceded the explicit timeout and CUDA environment wrapper. An initial cgroup-limit lookup used the sysfs root and failed. The process cgroup was identified separately and the memory preflight was checked before heavy jobs. Three repairs used the allowance. The P4 harness first passed a Path where the CLI supplies a string, then compared an in-memory tuple to its JSON array representation. The scratch inventory writer initially failed to classify a module-level call. Both failed replay transcripts and the partial inventory were retained. All successful replays used the same judge patch. No test, oracle, audit or triage changes.

## Prior art

McKeeman (1998) supplies differential testing, and pytest (2004 onward) supplies collection and phase reports. REV3 P4 and P5 (2026) supply the registered inventory predicates, Build B allowance and control constructions. DeMillo, Lipton and Sayward (1978) supply mutation scoring. REV3 P10 (2026) identifies the exact pytest pin refusal. Git (2005) supplies archive and blob identity. ENG5-S (2026) supplies the existing leased-wrapper dry-run method. F3 applies the rulings to the judges and connects the controls to both exported versions.

## CHANGELOG entry

2026-12-01, TV1 R2 F3. Apply the REV3 baseline-membership and rewrite predicates to G3, the registered Build B error allowance to G4, and collection-time LSTM manifest-pin scoring to G1. Add direct judge replays and F3 GPU line staging. Commit pending lead review.

## Verbatim replay commands and output

### GR_COLLECTIONS_F2_F3

~~~text
$ python3 -B -P /tmp/tv1r2f3_scratch/tv1r2_f3_replay_collections.py /tmp/tv1r2f3_pre_23c324ee5 /tmp/tv1r2f3_scratch/gr-v3-F2 F2 --g4 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f2/G4_F2.json 
judge /tmp/tv1r2f3_pre_23c324ee5 23c324ee55f4d1d51b18d2a8962e84ac3a0c775e None
$ /usr/bin/python3 -B -P /tmp/tv1r2f3_pre_23c324ee5/scripts/tv1r2_compare.py cpu --before /tmp/tv1r2f2_scratch/G3_before_final/result.json --after /tmp/tv1r2f2_scratch/G3_after_final/result.json --lab /tmp/tv1r2f2_scratch/g4-final/lab/collect.json --default-collection /tmp/tv1r2f2_scratch/g4-final/root/collect.json --before-default /tmp/tv1r2f2_scratch/G3_before_final_default/result.json --intended /tmp/tv1r2f3_pre_23c324ee5/artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out /tmp/tv1r2f3_scratch/gr-v3-F2/P1.json
{"passed": false, "unexpected": 0, "missing_lab_ids": 0, "retired_present": 0, "default_lab_ids": 0, "missing_default": 686, "missing_evidence": 1, "rewrite_failures": 0, "rewrites_not_collected": 0, "collection_changes": 0, "excused_product_skips": 0, "counts": {"before_ids": 6179, "after_ids": 6129, "compared_phases": 18245}, "before_identity": {"root": "/tmp/tv1r2f2_export_7a21f68e4509_8844b04e2d6a", "commit": "7a21f68e4509134ca301b625756552aabedeed85", "patch_sha256": null, "driver_sha256": "8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac"}, "after_identity": {"root": "/tmp/tv1r2f2_export_6617dcb973e9_p3ac5170ebaf2", "commit": "6617dcb973e938e19085433f3f39e6266a3d15d1", "patch_sha256": "3ac5170ebaf24d85ad48a4843978ddb0678028eaeebf55df39ed68bbdc4e61e8", "driver_sha256": "8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac"}}
P1 exit 1
P4 CPU real False {'missing_default': 686, 'missing_evidence': 1}
P4 GPU-compare real False {'missing_default': 686, 'missing_evidence': 1}
P4 CPU remove-default False {'missing_default': 687, 'missing_evidence': 1}
P4 GPU-compare remove-default False {'missing_default': 687, 'missing_evidence': 1}
P4 CPU drop-shard False {'unexpected': 3, 'missing_default': 686, 'missing_evidence': 1}
P4 GPU-compare drop-shard False {'unexpected': 3, 'missing_default': 686, 'missing_evidence': 1}
P4 removed tensor_cuda/tests/test_apa_int4_sdpa_noncausal.py::test_apa_int4_dit_full_shape[float16-0.001] dropped tensor_cuda/tests/test_apa_sp3_a4.py::test_a4_registered_dag_ranges_bounds_and_grid
P5 real False isolated off-list origin False coherent off-list origin False tensor_cuda/tests/test_apa_p1f2_cpu.py
~~~

### GR_COLLECTIONS_F3_F3

~~~text
$ python3 -B -P /tmp/tv1r2f3_scratch/tv1r2_f3_replay_collections.py /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af /tmp/tv1r2f3_scratch/gr-v3-F3 F3 --g4 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f2/G4_F2.json 
judge /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af a09f1b609335b86d109471286ceba5b57fe5f329 {'path': 'artifacts/tv1r2/f3/SOURCE_F3.diff', 'sha256': '62d7ea4649af4e5bfbeb1badf9fd129b754fd118d2fd25ef49a3c5703b0fa089', 'output': 'patching file scripts/tv1r2_compare.py\npatching file scripts/tv1r2_f1_g4.py\npatching file scripts/tv1r2_f1_gpu.py\npatching file scripts/tv1r2_f1_mutants.py\n'}
$ /usr/bin/python3 -B -P /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af/scripts/tv1r2_compare.py cpu --before /tmp/tv1r2f2_scratch/G3_before_final/result.json --after /tmp/tv1r2f2_scratch/G3_after_final/result.json --lab /tmp/tv1r2f2_scratch/g4-final/lab/collect.json --default-collection /tmp/tv1r2f2_scratch/g4-final/root/collect.json --before-default /tmp/tv1r2f2_scratch/G3_before_final_default/result.json --intended /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af/artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json --out /tmp/tv1r2f3_scratch/gr-v3-F3/P1.json
{"passed": true, "unexpected": 0, "missing_lab_ids": 0, "retired_present": 0, "default_lab_ids": 0, "missing_default": 0, "missing_evidence": 0, "rewrite_failures": 0, "rewrites_not_collected": 0, "collection_changes": 0, "excused_product_skips": 0, "counts": {"before_ids": 6179, "after_ids": 6129, "compared_phases": 18245}, "before_identity": {"root": "/tmp/tv1r2f2_export_7a21f68e4509_8844b04e2d6a", "commit": "7a21f68e4509134ca301b625756552aabedeed85", "patch_sha256": null, "driver_sha256": "8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac"}, "after_identity": {"root": "/tmp/tv1r2f2_export_6617dcb973e9_p3ac5170ebaf2", "commit": "6617dcb973e938e19085433f3f39e6266a3d15d1", "patch_sha256": "3ac5170ebaf24d85ad48a4843978ddb0678028eaeebf55df39ed68bbdc4e61e8", "driver_sha256": "8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac"}}
P1 exit 0
P4 CPU real True {}
P4 GPU-compare real True {}
P4 CPU remove-default False {'missing_default': 1}
P4 GPU-compare remove-default False {'missing_default': 1}
P4 CPU drop-shard False {'unexpected': 3}
P4 GPU-compare drop-shard False {'unexpected': 3}
P4 removed tensor_cuda/tests/test_apa_int4_sdpa_noncausal.py::test_apa_int4_dit_full_shape[float16-0.001] dropped tensor_cuda/tests/test_apa_sp3_a4.py::test_a4_registered_dag_ranges_bounds_and_grid
P5 real True isolated off-list origin False coherent off-list origin False tensor_cuda/tests/test_apa_p1f2_cpu.py
~~~

### GR_P10_F2_F3

~~~text
$ python3 -B -P /tmp/tv1r2f3_scratch/tv1r2_f3_replay_mutants.py /tmp/tv1r2f3_pre_23c324ee5 /tmp/tv1r2f3_scratch/mutants-F2 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f3/G1_F2_F3.json F2 --source-root /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2 
$ /usr/bin/python3 -B -P /tmp/tv1r2f3_pre_23c324ee5/scripts/tv1r2_f1_mutants.py /tmp/tv1r2f3_pre_23c324ee5 /tmp/tv1r2f3_scratch/mutants-F2 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f3/G1_F2_F3.json --source-root /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2
sp-flag-bypass 1 ['killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed']
sp-scalar-bypass 1 ['killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed']
sp-rank-bypass 1 ['killed']
sp-dtype-bypass 1 ['killed']
sp2-drop-error-margin 1 ['killed']
sp2-wrong-device-error 1 ['killed']
sp2-round-down 1 ['killed']
margin-understate 1 ['killed']
greenwash-red 1 ['killed']
dry-run-imports-torch 1 ['killed']
prediction-missing-hit 1 ['killed']
missing-receipt-mislabel 1 ['killed']
nonpacked-allocates 1 ['killed']
registration-pin-zeroed 1 ['killed']
sp3-stream-unpinned 1 ['killed']
sliced-head-off-by-one 1 ['killed']
lstm-manifest-unpinned 4 ['failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate', 'failed-gate']
foreign-base-engine 1 ['killed']
protocol-member-damaged 1 ['killed']
snapshot-member-missing 1 ['killed']
empty-lstm-population 4 ['killed']
P10 23c324ee55f4d1d51b18d2a8962e84ac3a0c775e /tmp/tv1r2f3_pre_23c324ee5 exit 1 killed 37 / 49
LSTM Counter({('failed-gate', 4, None, False, True): 12})
~~~

### GR_P10_F3_F3

~~~text
$ python3 -B -P /tmp/tv1r2f3_scratch/tv1r2_f3_replay_mutants.py /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af /tmp/tv1r2f3_scratch/mutants-F3 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f3/G1_F3_F3.json F3 --source-root /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2 
$ /usr/bin/python3 -B -P /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af/scripts/tv1r2_f1_mutants.py /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af /tmp/tv1r2f3_scratch/mutants-F3 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/f3/G1_F3_F3.json --source-root /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2
sp-flag-bypass 1 ['killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed']
sp-scalar-bypass 1 ['killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed']
sp-rank-bypass 1 ['killed']
sp-dtype-bypass 1 ['killed']
sp2-drop-error-margin 1 ['killed']
sp2-wrong-device-error 1 ['killed']
sp2-round-down 1 ['killed']
margin-understate 1 ['killed']
greenwash-red 1 ['killed']
dry-run-imports-torch 1 ['killed']
prediction-missing-hit 1 ['killed']
missing-receipt-mislabel 1 ['killed']
nonpacked-allocates 1 ['killed']
registration-pin-zeroed 1 ['killed']
sp3-stream-unpinned 1 ['killed']
sliced-head-off-by-one 1 ['killed']
lstm-manifest-unpinned 4 ['killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed', 'killed']
foreign-base-engine 1 ['killed']
protocol-member-damaged 1 ['killed']
snapshot-member-missing 1 ['killed']
empty-lstm-population 4 ['killed']
P10 a09f1b609335b86d109471286ceba5b57fe5f329 /tmp/tv1r2f3_export_a09f1b609335_p62d7ea4649af exit 0 killed 49 / 49
LSTM Counter({('killed', 4, 'failed', True, True): 12})
~~~


---

## Lead notes (2026-12-01 11:0x EST)

Seat: Codex gpt-6.2-astra high, round 3 (run `20261201T153647Z-545849`, SHIM-DONE 0), after Amendments 1 (replay
against oracles) and 2 (waiting disk floor). Accepted for the seat's part:
- **GR:** on the reviewer's own oracles, P1, P4, P5 and P10 pass on F3 and fail on F2 as registered.
- **GJ, G3, G4, G5:** pass.
- **GPU:** all 71 lines dry-ran with exit 78.
The F08 NIT (the plan names `a09f1b609` plus the patch, not the lead's commit) is cosmetic: the export of that pair
equals the lead's commit tree, which the lead's L160 replay checks. Held back: the binary scratch inventory (sha256 in
`LEAD_HELD_BACK_F3.txt`). Next: the lead's L160 replays on a git archive of the lead's commit, a confirm review of this
diff (Claude), then the 71 GPU lines.
