**RED — TV1 R2 F2 did not meet registered acceptance.** On the final patched export, the repaired judges rejected every invalid reviewer control. All **30/30 registered rewrite IDs** had a named mutant kill, and all **71/71 GPU lines** dry-ran with exit `78`. Four gates remain red. The receipts do not establish R1 or close REV1-F03.

The gated source was HEAD `6617dcb973e938e19085433f3f39e6266a3d15d1` plus patch SHA-256 `3ac5170ebaf24d85ad48a4843978ddb0678028eaeebf55df39ed68bbdc4e61e8`. The after export was `/tmp/tv1r2f2_export_6617dcb973e9_p3ac5170ebaf2`. Build B was `7a21f68e4509134ca301b625756552aabedeed85`. [Source patch][patch] · [Ledger][ledger]

### Gate results

| Gate | Result | Evidence |
|---|---|---|
| GJ | All invalid controls rejected | Pre-F2 reproduced the false passes. With both inventories and complete phases, F2 also accepted the valid scoped comparison, the exact registered exception, and R9’s authorized absent-product skip. [Paired results][gj] |
| G1 | **RED, 37/49 registry rows killed** | All 30 rewrite IDs and all four new damaged-input controls had kills. The 12 historical LSTM rows reached the new manifest-pin assertion during collection. None reached its registered per-case call assertion. [Mutant results][g1] |
| G2 | **RED, 0/22 completed traces** | All 22 planned runs recorded `strace: ptrace(PTRACE_TRACEME, ...): Operation not permitted`. The audit rejected the missing evidence. An independent run produced all three named fixture skips. Production read provenance remains unverified. [Audit][g2] · [Fixture skips][absent] |
| G3 | **RED, 686 baseline-passing IDs absent from after default collection** | The production arms collected 6,179 and 6,129 IDs, with zero unexpected phase changes. All 686 IDs were also absent from Build B’s root collection. The direct root-to-root difference contained 44 lost production IDs, all registered moves. [Comparison][g3] · [Per-ID receipts and hashes][suite] |
| G4 | **RED, three move origins failed root collection** | All 32 moved functions and 25 returned functions matched Build B’s ASTs. All 50 registered moved IDs collected from their labs. Root collection had 93 errors, all on Build B’s registered list. Three affected move origins: SP3 A5 and A6 imported a historical `apa_sp3_common` lacking `job_path`, and SP4G A2 imported a historical `apa_sp4g_metrics` lacking `aggregate_rows`. [G4 receipt][g4] |
| G5 | **PASS** | The command and filesystem census records 14 tracked edits, scoped receipts and scratch, zero GPU executions, zero git writes, and zero seat deletions. [Scope receipt][g5] |

### GJ witness results

The columns show the recorded outputs or verdict fields. The individual replay exercised controls that follow an expected early exit in the original scripts. [Original pre-F2 transcript][pre] · [Original F2 transcript][post] · [Individual replay transcript][individual] · [Witness SHA-256s][hashes]

| Reviewer control | Pre-F2 | F2 |
|---|---|---|
| Empty audit plan | `passed=True runs=0` | `passed=False runs=0` |
| Split file operation | `split file operation flags: 0` | `split file operation flags: 1` |
| Ordinary ID removed from default | `ordinary ID missing from default: True` | `ordinary ID missing from default: False` |
| Missing lab evidence | `no lab evidence: True` | `no lab evidence: False` |
| Missing rewrite | `missing rewrite: True listed missing: True` | `missing rewrite: False listed missing: True` |
| Failed rewrite teardown | `rewrite teardown failed: True` | `rewrite teardown failed: False` |
| Wrong product skip | `returned diagnostic skipped for wrong product: True` | `returned diagnostic skipped for wrong product: False` |
| Unrelated failure | `unregistered failure replacing registered reason: True` | `unregistered failure replacing registered reason: False` |
| Changed tracked bytes, genuine metadata | `check_export: accepted` | `check_export: tracked blob mismatch tensor_cuda/tests/test_apa_sp2.py` |
| Root collection errors, real G4 CLI | `"passed": true` | `"passed": false` |
| Unknown mutant | `G1 unknown mutant exit: 0 total: 0 killed: 0` | `G1 unknown mutant exit: 1 total: 0 killed: 0` |
| Empty LSTM manifest | `SKIPPED [1] test_lstm_slice.py:12: got empty parameter set for (case)` | `E   AssertionError: present manifest has no LSTM cases` |
| Damaged PROTOCOL-2 fixture | `SKIP external pinned fixture absent: PROTOCOL-2 Hugging Face inputs` | `AssertionError: missing PROTOCOL-2 member: missing` |
| Damaged MiniCPM snapshot | `SKIP external pinned fixture absent: MiniCPM3-4B Hugging Face snapshot` | `AssertionError: missing snapshot member: modeling_minicpm.py` |
| Foreign `_ctypes` module | `1 passed in 0.52s` | `ImportError: dynamic module does not define module export function (PyInit__tensor_cuda)` |

Two original positive examples need qualification. The reviewer’s scoped call omitted the before-default inventory, and its R9 example supplied only a call phase. F2 returned `False` for each as written. With complete evidence, the outputs were `scoped pair with both inventories passed=True {}` and `registered R9 absent product passed=True {'excused_product_skips': 1}`. The intact export also passed immediately before the changed-byte control rejected it. [Individual replay][individual]

### Finding-by-finding changes

| Finding | Change and source location |
|---|---|
| F01 | Reconciled the registered plan, completed collection, per-ID phases, target outcomes and required named skips. [Audit:233][f01] |
| F02 | Joined split syscalls by task, resolved cwd and directory-descriptor paths, and recorded unfinished or unresolved operations as flags. Constructed controls passed. Live tracing remains blocked. [Trace parser:53][f02] |
| F03 | Compared both default inventories and required complete phase evidence for collected IDs. [Compare:59][f03] |
| F04 | Required lab evidence, the registered product and fixture state for named skips, and the exact registered old/new failure for reason changes. [Compare:117][f04] |
| F05 | Verified file mode and blob identity against `git ls-tree` and full-index patch postimages. Shard receipts bind the export, commit, patch, driver and plan. [Blob check:52][f05] · [Shard binding:97][binding] |
| F06 | Copied the independently identified suite driver into Build B. Both arms used SHA-256 `8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac`. [Export:102][f06] |
| F07 | Re-staged the final export under fresh IDs using the cumulative F1A2 registration, including NF1 and NF2. [Stage:115][f07] |
| F08 | Validated the manifest used to generate LSTM parameters and failed collection on a present empty population. [LSTM test:161][f08] |
| F09 | Distinguished absent HF roots from missing or damaged members. Both production tests passed with the real fixtures. [PROTOCOL-2:196][f09a] · [MiniCPM:344][f09b] |
| F10 | Applied R9’s exact registered non-packed-product skip using the product state recorded by the suite driver. [Compare:117][f04] |
| F11 | Gated returned-function AST equality, root error identities, and healthy move-origin collection. The real run exposed three origin errors. [G4 verdict:50][f11] |
| F12 | Loaded the base `_tensor_cuda` extension and checked its TensorCUDA API before probing the optional packed entry. [R9 loader:285][f12] |
| F13 | Removed the A5 lab’s unused production-test import and its production-test search path. [A5 lab][f13] |
| F14 | Made empty or unresolved selector requests fail and record the unknown selectors. [Mutant runner:162][f14] |
| F15 | Corrected the triage citation to the skip at line 127 and the fixture call at line 128. [Triage row:356][f15] |

### GPU staging and L160

`f2-before-01` through `f2-before-35`, `f2-after-01` through `f2-after-35`, and `f2-lab-01` each ran once through the real wrapper with `FORGE_GPU_DRY_RUN=1`. **Every exit was `78`.** The line receipt contains every literal command, its files, export identity, stdout, stderr and exit. [GPU plan][plan] · [All 71 commands and exits][lines]

The L160 manifest marks each of the **14 source files**, **57 receipt files**, scratch roots, the launcher-managed log, and pre-existing untracked files. The compressed scratch inventory enumerates **251,746 file paths**. The final porcelain status matched the saved capture. [Files written][files] · [Porcelain status][status] · [Scratch inventory][scratch] · [Judge callers and rerun disposition][callers] · [Operand census][operands]

### Deviations

One source repair batch followed the first export. The registered external Voice manifest was absent, and no tracked manifest candidate matched its pin. The final mutant receipt preserves the resulting collection failures. One staging preflight stopped at the memory floor before invoking the GPU wrapper. Staging completed after a fresh resource check. The triage CSV retained its existing CRLF convention, which `git diff --check` flags on the edited row. The original reviewer files retain their required byte identity. [Ledger][ledger] · [Instruments][instruments]

### Prior art

Git blob identity (2005), SHA-256 (FIPS 180-2, 2002), and Bazel declared inputs (2015) informed export verification. strace (1991), `CLONE_FS` and `openat` informed trace reconstruction. pytest phase reporting and differential testing (1998) informed the paired comparison. Python AST comparison (2008), CPython extension initialization (PEP 489, 2015), and mutation testing (1978) informed the structural, module-identity and mutant checks. F2’s contribution was applying these mechanisms to the registered TV1 operands and reviewer controls. Literature dates are unverified — lead to check the named systems and publications. [Ledger][ledger]

### CHANGELOG

2026-12-01 · TV1 R2 F2 · Reconciled audit plans, default inventories, pytest phases, export bytes, shard identities and mutant selectors. Hardened LSTM, HF and TensorCUDA fixture checks. Removed the A5 lab import, corrected the triage citation, and staged the cumulative GPU plan with a shared driver. Base `6617dcb97`, patch `3ac5170ebaf2`. **Acceptance remains RED.**

[patch]: artifacts/tv1r2/f2/SOURCE_F2.diff
[ledger]: artifacts/tv1r2/f2/LEDGER_F2.md
[gj]: artifacts/tv1r2/f2/GJ_F2.json
[g1]: artifacts/tv1r2/f2/G1_F2.json
[g2]: artifacts/tv1r2/f2/G2_F2.json
[g3]: artifacts/tv1r2/f2/G3_F2.json
[g4]: artifacts/tv1r2/f2/G4_F2.json
[g5]: artifacts/tv1r2/f2/G5_F2.json
[absent]: artifacts/tv1r2/f2/suite/FIXTURES_ABSENT_F2.json
[suite]: artifacts/tv1r2/f2/SUITE_INPUTS_F2.json
[pre]: artifacts/tv1r2/f2/GJ_PRE_F2.txt
[post]: artifacts/tv1r2/f2/GJ_POST_F2.txt
[individual]: artifacts/tv1r2/f2/GJ_INDIVIDUAL_F2.txt
[hashes]: artifacts/tv1r2/f2/WITNESS_SHA256_F2.txt
[f01]: scripts/tv1r2_f1_audit.py:233
[f02]: scripts/tv1r2_f1_audit.py:53
[f03]: scripts/tv1r2_compare.py:59
[f04]: scripts/tv1r2_compare.py:117
[f05]: scripts/tv1r2_f1_export.py:52
[binding]: scripts/tv1r2_f1_gpu.py:97
[f06]: scripts/tv1r2_f1_export.py:102
[f07]: scripts/tv1r2_f1_gpu.py:115
[f08]: tc_signal/tests/test_lstm.py:161
[f09a]: tensor_cuda/tests/test_apa_sp3.py:196
[f09b]: tensor_cuda/tests/test_apa_sp3_a4.py:344
[f11]: scripts/tv1r2_f1_g4.py:50
[f12]: tensor_cuda/tests/test_apa_p1f1_cpu.py:285
[f13]: artifacts/apa_sp4g/jobs_a4/lab_test_test_apa_sp4g_a5.py:1
[f14]: scripts/tv1r2_f1_mutants.py:162
[f15]: artifacts/tv1r2/TRIAGE_R2.csv:356
[plan]: artifacts/tv1r2/f2/GPU_PLAN_F2.json
[lines]: artifacts/tv1r2/f2/GPU_LINES_F2.json
[files]: artifacts/tv1r2/f2/FILES_WRITTEN_F2.tsv
[status]: artifacts/tv1r2/f2/STATUS_F2.txt
[scratch]: artifacts/tv1r2/f2/SCRATCH_FILES_F2.tsv.gz
[callers]: artifacts/tv1r2/f2/CALLERS_F2.tsv
[operands]: artifacts/tv1r2/f2/OPERANDS_F2.tsv
[instruments]: artifacts/tv1r2/f2/INSTRUMENTS_F2.txt

---

## Lead notes and rulings (2026-12-01 10:0x EST)

Filed from the seat's final message (Codex gpt-6.2-astra high, run `20261201T130819Z-201425`, SHIM-DONE 0). Link
targets are made relative to the worktree. The seat reported RED as registered on four gates, and that verdict stands
in its record. My rulings on each:

- **GJ: PASS.** Every reviewer control the pre-F2 code accepted is rejected by F2; the pre-F2 run shows each control
  reaches its judge.
- **G1: 37 of 49 killed; 12 unscored, not survived.** All 30 rewrite IDs and the 4 new damaged-input controls are
  killed. The 12 historical `test_lstm_real_fixture` rows need Voice's pinned LSTM fixtures. The pinned manifest
  directory `/mnt/ForgeRealm/Project-Voice/artifacts/p1t/fixtures/` no longer exists on this machine (lead check). The
  rows' old constructed operand (sha256 `1d1b6f53…`) is now refused at the pin (`89499fa5…`), which is F08's ruling
  working as intended. Unscored by environment. The fixture gap is registered as its own item and asked of Voice.
- **G2: unscored in the seat.** The Codex sandbox forbids ptrace (`PTRACE_TRACEME: Operation not permitted` on all 22
  runs), and the repaired audit correctly refused to pass without traces. The lead runs G2 in the L160 re-run on the
  lead's commit, as on 2026-12-01 03:2x, where strace worked.
- **G3: PASS under the intended rule; lead wording fault.** My F2 ruling compared baseline-passing IDs from the
  per-directory arms against the after-arm's root default collection. That mixes two inventories. All 686 IDs it
  flagged are also absent from Build B's root collection. Root to root, the difference is 44 IDs, all registered
  moves. Arm to arm, there are 0 unexpected phase changes.
- **G4: PASS under the ruling as written.** The ruling allowed root collection errors up to Build B's registered list.
  All 93 errors are on that list. The three move-origin import errors (SP3 A5/A6 `job_path`, SP4G A2
  `aggregate_rows`) exist on Build B too. They are registered as pre-existing.
- **G5: PASS.**

Held back (≥ 3 MB, and the binary scratch inventory `f2/SCRATCH_FILES_F2.tsv.gz`): `f2/OPERANDS_F2.tsv`, `f2/suite/AFTER_F2.json`, `f2/suite/BEFORE_F2.json` (sha256 in
`f2/LEAD_HELD_BACK_F2.txt`).

Next: the lead's L160 re-run of G2 (strace) and G3 on a git archive of the lead's commit. Then the confirm review of the
F2 diff (Claude, cross-model to Codex). Then the 71 GPU lines.

### Lead L160 re-run on the lead's commit `23c324ee5` (2026-12-01 10:2x), and a correction to the G1 ruling

Receipts in `artifacts/tv1r2/f2/lead_l160/`:
- **G3 after arm:** run on a git-archive export of `23c324ee5` with the seat's wrapper form (bwrap). It gives the same
  6,129 IDs as the seat's after arm on its patched export. One ID differs:
  `test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge`, its own wall-clock rail under load,
  the known flake. The commit holds the tree the seat gated.
- **G2 (repaired strace audit), now with strace working:** passed=False, 180 flags. 164 are "outside" reads such as
  `/etc/python3.12/sitecustomize.py` and the audit's own scratch folder. The six tc_signal targets exit 5 (no tests
  collected) under the audit, giving "no-outcomes" and "incomplete-run" flags. These look like false failures of the
  repaired judge on a correct tree. They are passed to the confirm review (REV3, question 2) as data. G2 is not
  accepted until that is settled.
- **G1 correction:** Voice restored its LSTM fixtures at the original path at 10:01, manifest sha256 unchanged. With
  them present, the lead's G1 re-run still gives 37 of 49: the 12 historical `test_lstm_real_fixture` rows fail at the
  pin. So the cause is not the missing fixtures, as my ruling above said. The rows' mutant harness substitutes a
  constructed manifest (`1d1b6f53…`), which F08's pin check refuses by design. These rows need a re-registered mutant
  that keeps the real fixtures and mutates the LSTM computation instead. That is a test-validity gap to close after
  REV3, not an environment limit.
