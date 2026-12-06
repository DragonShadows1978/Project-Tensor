# DS1PORT-M1 round 2: the same merge check on the promotion tree 49f53e558 (DS1's r9 staging copy of test_apa_p1f1_cpu.py left out) (Codex; no product or test edits)

Amends: `orders/DS1PORT_MERGE_CHECK_M1.md` (`df95c4181`). Every check, rule, pass rule, writable set, read-only list,
file you must not open, machine rule, ceiling and Done item of that order holds unchanged, except as stated here.
ID reuse: round 2 of DS1PORT-M1, not a new fix round

**Round 1** (run 20261205T143117Z-3607695, receipts `23f48f0bf`): RED at M2 as registered. The trial merge `4917185ca`
tracked DS1's r9 staging copy
`artifacts/apa_ds1port_impl/r9_staging/payload/tensor_cuda/tests/test_apa_p1f1_cpu.py`. The default root collection
imported it first under the module name `test_apa_p1f1_cpu`, so the 15 IDs of the real
`tensor_cuda/tests/test_apa_p1f1_cpu.py` failed with "import file mismatch". M1 passed; M3 and M4 did not run.

**Lead change (assembly, no test or product content):** the promotion tree `49f53e558` is `4917185ca` with that copy
removed from the tree (`git rm --cached`; the file stays on disk here and in the fork's `apa-ds1port` branch), plus
round 1's receipts under `artifacts/ds1merge/` and the base order. Its engine and test paths equal `4917185ca`'s.
Its count of test-named files outside the test folders is 109, equal to production main `2ae7d04ff`.

## Preflight

- creates: /tmp/ds1merge_r2_scratch/

## What changes

- **after** is `49f53e558` everywhere the base order says `4917185ca` (exports, M2, M3, M4(b)'s merged files).
- **M1:**
  - prove `git diff --quiet 4917185ca 49f53e558 -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
    tensor_cuda/CMakeLists.txt tc_signal tensor_cuda/tests tc_signal/tests tests` exits 0;
  - then reuse round 1's after products (packed `4766cc2e…`, non-packed `feefab74…`, under
    `tensor_cuda/build-ds1merge/`), each sha256 re-checked against round 1's `artifacts/ds1merge/PRODUCTS.json`;
  - repeat the base order's other M1 proofs with `49f53e558` as after;
  - write the round-2 products manifest.
  Before products are as in round 1.
- **Outputs:** every round-2 receipt goes under `artifacts/ds1merge/r2/`, with scratch under `/tmp/ds1merge_r2_*`.
  Round 1's files under `artifacts/ds1merge/` are read-only. The writable set is otherwise the base order's.
- **M2** pass rule unchanged: every error list in the comparator's verdict is empty.
- **M4** runs whatever M2 or M3 shows. It reads only the judged P module, the after packed module, sealed DS1 records
  and diff hunks, so a stop at M2 or M3 does not stop it. Report M4 in full either way.

## Mechanism & scope

- **Measures:** as the base order, on the promotion tree `49f53e558`.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/orders/DS1PORT_MERGE_CHECK_M1.md`
- **Exercises:** as the base order.
- **Does not cover:** as the base order; also round 1's receipts (kept as recorded).
- **Operand census:** as the base order.
- **Baseline isolation:** as the base order (before `2ae7d04ff` with production's installed engine; after
  `49f53e558` with round 1's after build, whose source equality to `49f53e558` M1 proves).
- **Required evidence:** the base order's list, under `artifacts/ds1merge/r2/`, plus the reuse proof (the `git diff
  --quiet` exit and both re-checked sha256).
- **Forbidden configuration:** as the base order; also any write under `artifacts/ds1merge/` outside `r2/`.

## Registration checklist (order-lint)

- **L09:** as the base order. Answer form: clock files none: M2's compared rows are TV1's per-ID outcomes
  (durations and run records masked by key as TV1's comparator does); M4(a) compared: per-function SASS text,
  masked only by the named non-code sources.
- **L16:** as the base order. A further cheap pass would reuse round 1's after build for a tree whose engine
  differs. Excluded: M1's `git diff --quiet` over the engine and test paths, and the sha256 re-check.
- **L34:** seat Codex gpt-6.2-sol (workspace-write: no GPU, no ptrace, no sockets); socket cases: none (round 1 ran
  M1 and M2 in this sandbox) -> none. L34 companions: as the base order. L34 reuse: unchanged tools. L34 loops: n/a
  (the suite ran in this sandbox in round 1).
- **L56:** as the base order.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of
  `logs/ds1merge_m1_r2.log`.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** n/a (no seal is changed; round 1's receipts are read-only).
- **L160:** as the base order, on round 2's receipts.
- **L164:** floors guard builds and suite arms (jobs over 1 GB); on miss: wait in 60-second steps up to 30 min, then
  STOP. The disk floors guard the exports; on miss: STOP.
- **L167:** DS1 sealed records: grep `git diff --name-only 6bc3efc72 49f53e558 -- artifacts/apa_ds1port_impl/*.json`
  -> 3 records used (`BUILD_P.json`, `CALLERS_FINAL.json`, `HUNK_MAP_FINAL.json`); changed none (the command prints
  nothing); unchanged all 3 (the only change under `artifacts/apa_ds1port_impl/` is the removed staging copy).
- **L99 premises (checked by the lead before sealing):**
  - `git diff --quiet 4917185ca 49f53e558` over the engine and test paths exits 0;
  - the tree's test-named files outside the test folders number 109, as in `2ae7d04ff`;
  - round 1's after products are on disk at the sha256 recorded in `artifacts/ds1merge/PRODUCTS.json`.
- **L01, L30, L48, L79, L125:** as answered in the base order (instruments and `cuobjdump` check; hash receipts;
  lines run as written through the real `forge-gpu-run`; host proof with CUDA hidden; lease check at
  `scripts/eng7merge_gpu.py:71`, the seat confirming the line for any adapter).
- **All other lessons:** as answered in the base order, unchanged.

## Rules

As the base order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first.
- This order is immutable.
- NO git writes, no subagents, no background waits.
- No deletes outside `/tmp`.
- No GPU (`forge-gpu-run` dry run only, with `FORGE_GPU_RUN_LOG=/tmp/ds1merge_r2_scratch/forge.log`).
- RED honesty.
- Ceiling: 4 hours.

## Done

The base order's Done items for round 2, plus the reuse proof.
