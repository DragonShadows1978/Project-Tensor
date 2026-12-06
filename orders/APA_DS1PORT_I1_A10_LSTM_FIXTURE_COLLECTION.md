# APA-DS1PORT-I1 Amendment 10: the three LSTM suite shards were sealed with Voice's fixture folder hidden; re-seal their IDs as the device collects them, in both staged r8 seals (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_A9_SPTK8_32K_MEMORY.md` (`0ad3b4251`) and its staged output under
`artifacts/apa_ds1port_impl/r8_staging/` (A9 seat run 20261202T063915Z-3214496). A8 and A9 stand except where this
amendment changes the staged seals. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `artifacts/apa_ds1port_impl/r8_staging/` (the seal tool's change is staged there as a
patch, never written to the live `scripts/`) and scratch under `/tmp`. Edits and dry
runs there are AUTHORIZED. No product edit, no rebuild, no GPU. The live seal files (`STAGED_MANIFEST.json`,
`STAGED_MANIFEST.sha256`) and every file the live seal hashes stay untouched. A9's seat wrote them by accident through
an unquoted heredoc. Write documents with quoted heredocs or with Python, never by shell-expanding text that contains
commands.

## Why

- **The lead's census of the r7 GPU run.** Of the 32 suite shards that exited 2 in r7, 29 went through the nested mount
  (A8.1's fix). The other three, `suite-021-01` to `-03` (`tc_signal/tests/test_lstm.py`), stopped in collection with
  `AssertionError: collection differs from sealed file` (`scripts/apa_ds1port_pytest.py:53`).
- **Cause.** `test_lstm.py:160-182` builds `test_lstm_real_fixture`'s cases from Voice's pinned fixture folder
  (`tcs_lstm_census.py:87-89`: `/mnt/ForgeRealm/Project-Voice/artifacts/p1t/fixtures`, manifest sha256 `89499fa5…`,
  12 cases).
  - The sealed list (live r7 and both A9 r8 seals) holds 117 IDs, including `test_lstm_real_fixture[NOTSET]`, the ID
    pytest gives an empty parameter list. So the seal's collection ran where that folder was hidden.
  - On the device the folder is visible. The receipt `gpu/suite-021-01-r7/B-suite.json` records 128 collected IDs,
    with 12 `test_lstm_real_fixture[real-…]` IDs in place of `[NOTSET]`: 117 − 1 + 12 = 128.
  - Voice's manifest on disk matches the test's pin. Check it again first.
- **Why H2 could not see it.** The module skips at collection without a device, so on the host those rows prove only
  the launch path (L79). A re-run on r8 as staged fails the same way. The mutants need every `base_ok` exit, so this
  blocks them.
- **Other shards.** The lead's grep of every sealed ID found `[NOTSET]` only in these three shards' file. Other tests
  that name paths outside the export (for example `tc_signal/tests/tcs_census.py`, `m4_census.py`,
  `tensor_cuda/tests/test_apa_sp4g*.py`) collected as sealed in r7.

## Amendment A10

- **A10.1, find the hidden folder.** Find where the seal's collection runs (`scripts/apa_ds1port_seal.py` or the tool
  that produced `full_file_ids`) and why Voice's folder was not visible there. Name the cause with file:line.
- **A10.2, re-seal the LSTM shards' IDs as the device collects them.**
  - **Lists:** in both staged seals (r8C and r8R), the `full_file_ids` of the three `test_lstm.py` shards become the
    128 IDs the device collects.
  - **Shards:** `[NOTSET]` is replaced by the 12 real-fixture IDs in the shard that held it (`021-01`); the other two
    shards' `ids` are unchanged.
  - **Source records:** the 128 IDs are the list in `gpu/suite-021-01-r7/B-suite.json` (what pytest collected on the
    device).
  - **Cross-check:** derive the 12 IDs again from Voice's manifest with the test's own rule (`test_lstm.py:169-182`:
    the LSTM cases, `id` with `T4/` replaced by `real-`) and show that both lists are equal.
  - **Shard budget:** if adding 11 IDs to `021-01` breaks the shard's registered time or size rule, split it under
    the seal's existing rule and list the new shard keys.
- **A10.3, census of collection-time outside reads.** For every suite shard, decide whether its collected IDs depend on
  a path outside the export, by a test or module reading or listing it during collection.
  - For each one, give the path, file:line, and whether the sealed IDs equal what the device collected in r7 (from
    that shard's r7 receipt).
  - List every difference. The lead expects only the three LSTM shards; any other difference gets the same treatment
    as A10.2.
- **A10.4, fix the seal tool so the next seal sees what the device sees.** Make the seal's collection see Voice's
  folder, and any other outside path from A10.3's census, read-only, as the lease worker does. Do not widen it beyond
  those paths. Stage the tool change under `r8_staging/` as a patch on `scripts/apa_ds1port_seal.py`, applied with
  r8.
- **A10.5, re-seal both alternatives.**
  - The re-run lists gain nothing: the three LSTM shards are already re-run lines in both A9 seals. Confirm it.
  - Re-hash each manifest and its sidecar.
  - Dry-run the three LSTM lines in both alternatives to exit 78.
  - Every other line's manifest entry stays byte-identical to A9's staged one. Show the JSON diff.
  - Update `APPLY_R8_C.md` and `APPLY_R8_R.md` with the new hashes and the seal-tool patch. Do not execute them.

## Gates

- **G1:** both lists are equal: the 128 IDs from the GPU receipt, and the cross-check derived from Voice's manifest
  (sha `89499fa5…` matches `tcs_lstm_census.py:88`).
- **G2:** both staged manifests' JSON diffs against A9's staged ones touch only the LSTM shards' ID lists (and new
  shard keys if A10.2 splits), the seal-tool hash, and the sidecars.
- **G3:** the three LSTM lines in both alternatives dry-run to exit 78; H2's launch-path rows for them pass under A8.2's
  rule (no wrapper of the sealed tools).
- **G4:** A10.3's census table is complete for every suite shard, with each difference listed.
- **G6:** writes only in this round's writable set; the live seal files and every file the live seal hashes are
  byte-identical before and after (sha256 recorded at start and end); no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when G1 to G4 and G6 pass. The round is accepted when the lead applies the
chosen alternative and the three LSTM lines give exit 0 on the GPU, collecting exactly the sealed 128 IDs.

## Mechanism & scope

- **Measures:** whether the sealed collection of the LSTM suite shards matches what the device collects, and whether
  any other shard's sealed IDs depend on a path the seal could not see.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A9_SPTK8_32K_MEMORY.md`
- **Exercises:** `scripts/apa_ds1port_seal.py`'s collection, the staged r8 manifests' suite entries,
  `scripts/apa_ds1port_pytest.py`'s collection check (dry runs), H2's launch path for the three lines.
- **Does not cover:** product behaviour (unchanged); the test's own design (production keeps the pinned-fixture
  check); the A9 memory diagnostic and its decision; the A6.1 timing defect; promotion.
- **Operand census:** A10.3 (every suite shard).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r7 build trees are reused unchanged.
- **Required evidence:** A10.1's cause, both re-sealed manifests and sidecars with JSON diffs, the seal-tool patch,
  G1's two lists, the census table, the dry-run exits, before and after hashes of the live seal files, and the report.
- **Forbidden configuration:** any product or test edit; any write to the live seal files or to `gpu/`; executing the
  apply documents; widening the seal tool's visible paths beyond A10.3's census.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt`.
- **L16:** the cheapest pass would hand-edit `[NOTSET]` into 12 IDs in one manifest. Excluded: both alternatives, the
  seal tool's own cause and fix, the census of every shard, and G1's cross-check.
- **L17:** n/a (no visual or experiential output).
- **L31:** no owner bar is involved.
- **L36 (timing):** n/a (no timing gate in this amendment).
- **L48:** the three LSTM lines run as written from the worktree root through the real `forge-gpu-run`.
- **L56:** the repair allowance is 1 for this amendment.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a10.log`.
- **L67:** no large outputs; `/tmp` 20 GB stop; the scratch export is about 2 GB.
- **L74:** filter risk files not opened: `scripts/apa_ds1port_harness/replay.py`, `recovery.py`, `apa_ab1_interop.py`,
  `DS1_GPU_RUNNER.py`, `apa_ab1_common.py` and `scripts/apa_ds1port_host.py` (ctypes or raw-pointer code; never
  opened, printed or diffed). Grep of `scripts/apa_ds1port_seal.py`, `scripts/apa_ds1port_pytest.py`,
  `tc_signal/tests/test_lstm.py` and `tc_signal/tests/tcs_lstm_census.py` for
  `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each. On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; the lead's GPU runs write only under `gpu/`.
- **L79 host proof:** the LSTM module skips at collection without a device. The host proves the launch path and the
  sealed lists; the GPU proves the collection. The seal tool's collection is checked by G1 and the census.
- **L81:** source records: the 128 IDs come from `gpu/suite-021-01-r7/B-suite.json`, the IDs pytest collected on the
  device. The cross-check comes from Voice's manifest under the test's own rule.
- **L118:** A10.3's census, and A10.5's confirmation that the re-run lists are unchanged.
- **L160:** new files listed by the seat (git status --porcelain -uall). The lead's L160 re-runs H1 and H2 on a git
  archive after applying the chosen alternative.
- **L165:** n/a (no capacity ruling in this amendment).
- **All other lessons:** as answered in the order and Amendments 1 to 9, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. Never write into
Project-Voice (read its fixture folder only). RED honesty. Lean code: no explanatory comments; the CHANGELOG entry goes
in your final message. Prior Art Directive applies. Ceiling: 1.5 hours.

## Done

Your final message is the report:
- A10.1's cause with file:line, and the seal-tool patch;
- G1's two lists (counts and the 12 IDs), both manifests' JSON diffs and new hashes;
- the census table and its differences;
- dry-run exits, live seal hashes before and after;
- deviations, prior art and the CHANGELOG entry.
