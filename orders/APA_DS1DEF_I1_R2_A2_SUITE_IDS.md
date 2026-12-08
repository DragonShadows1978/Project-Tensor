# APA-DS1DEF-I1 round 2, amendment A2: drop the 49 stale test IDs from 16 GPU suite shards and re-seal; nothing else changes (Codex; no GPU)

Amends: `orders/APA_DS1DEF_I1_R2_A1_RAILS.md` (`ac2bc1ca8`) and, through it, the round 2 order (`8d44ed600`) and
`orders/APA_DS1DEF_I1_SESSION.md` (`6b5726c3e`). Every rule, gate, bar, writable limit and STOP of those orders holds
unless this file changes it. Registered before A2 starts; immutable. ID reuse: amendment A2 of APA-DS1DEF-I1 round 2,
not a new order.

## What happened

The lead's GPU run under seal `d7bcc731…` passed 310 lines with every exit as registered: identity, pitch, mutants,
contracts, copy, speed, quality, and suite shards `000-01` to `045-01` for B and P. `suite-B-046-01` exited 2 at
2306 EST, before any test ran: `scripts/apa_ds1def_pytest.py:57` refused because the collection differed from the
sealed file.

**Cause (registration fault).** `scripts/apa_ds1def_register.py` builds the GPU suite shards from DS1 r15's manifest
(`for key in ds1["suite"]`). Later merges to main removed or re-parametrized tests in 13 files, so 49 sealed IDs no
longer exist in the B or P export source. Round 2's R2.3 re-froze the current catalogue for the CPU lane only. The
lead's census, `lead/ds1def_gpu/SUITE_CENSUS.json`, collected each file on CPU in both exports and checked each missing
ID's test function against the source. The 13 `tc_signal` files collect nothing on CPU because they skip without CUDA,
but their shards already passed on the GPU.

| file | shard keys | sealed IDs | stale |
|---|---|---|---|
| `tensor_cuda/tests/test_apa_p1f2_cpu.py` | 046-01 | 31 | 1 |
| `tensor_cuda/tests/test_apa_sp1_1.py` | 054-01 | 15 | 3 |
| `tensor_cuda/tests/test_apa_sp1_reference.py` | 057-01 | 21 | 1 |
| `tensor_cuda/tests/test_apa_sp2.py` | 058-01 | 9 | 4 |
| `tensor_cuda/tests/test_apa_sp3.py` | 059-01, 059-02 | 59 | 26 |
| `tensor_cuda/tests/test_apa_sp3_a5.py` | 061-01 | 24 | 2 |
| `tensor_cuda/tests/test_apa_sp3_a6.py` | 062-01, 062-02 | 44 | 1 |
| `tensor_cuda/tests/test_apa_sp4g.py` | 063-01, 063-02 | 48 | 4 |
| `tensor_cuda/tests/test_apa_sp4g_a2.py` | 064-01 | 19 | 3 |
| `tensor_cuda/tests/test_apa_sp4g_a4.py` | 066-01 | 13 | 1 |
| `tensor_cuda/tests/test_apa_sp4g_a5.py` | 067-01 | 28 | 1 |
| `tensor_cuda/tests/test_apa_sp4g_a7.py` | 069-01 | 30 | 2 |
| `tensor_cuda/tests/test_apa_spd1.py` | 070-01 | 23 | 1 |

For each of these files, CPU collection in B and P equals the sealed list minus the stale IDs and adds none.
`test_apa_sp3.py::test_protocol2_wrong_stream_sha_red[canonical_bytes]` is stale because the current source has
`@pytest.mark.parametrize('attack',['file_bytes'])` only.

YOUR WRITABLE TARGET is `scripts/apa_ds1def_register.py` (the suite shard derivation only), `artifacts/apa_ds1def_impl/r2/`
(the re-sealed `STAGED_MANIFEST.json` and `.sha256`, the amendment files named in A2.4, and new files under `r2/a2/`),
and scratch under `/tmp/ds1def_impl_r2a2_*`. Edits and CPU runs are AUTHORIZED there. Everything else is read-only, in
particular `r2/gpu/`, `r2/quiet/`, every other script, the harness, every build and `lead/`.

## Preflight

- creates: /tmp/ds1def_impl_r2a2_scratch/

## Amendment A2

- **A2.1, the shard rule.** For each suite shard key, keep DS1's shard as it is, except: remove from `full_file_ids`
  and from `ids` every ID whose test function no longer exists in the B export's source of that file, or whose
  parametrization is not in the current collection of that file. The current collection is
  `pytest --collect-only -q` with `CUDA_VISIBLE_DEVICES` empty, run in the B and P exports; the two must agree. Never
  add an ID. Keep order. If removing the stale IDs leaves a shard's `ids` empty, STOP and report: the census shows no
  such shard.
- **A2.2, nothing else moves.** Line order, labels, rows, argv, rails and expected exits stay byte-identical as JSON
  values. So does every suite shard outside the 16 keys above, and every top-level field except `suite` (those 16
  keys), `scripts` (the new register.py pin) and `head`. Write `r2/a2/SUITE_DIFF.json`: for each of the 16 keys, the
  removed IDs with the reason (function absent, or parametrization absent), plus a mechanical check against the lead's
  copy of the A1 seal that nothing else differs. Make that copy first, and only by copying:
  `cp artifacts/apa_ds1def_impl/r2/STAGED_MANIFEST.json /tmp/ds1def_impl_r2a2_scratch/STAGED_MANIFEST_A1.json`
  (sha256 `d7bcc7314ab65078aa3c6c811f123753efecbed728ff7f88fced0837f1968128`).
- **A2.3, host proof of the changed shards.** For each of the 16 keys, in both the B and P exports, run the sealed
  shard plugins' collection on CPU: `Recorder` and `Shard` from `scripts/apa_ds1def_pytest.py`, with `--collect-only`.
  The collection guard at `apa_ds1def_pytest.py:57` must pass, and the selected IDs must equal the new `ids`. Receipt:
  `r2/a2/SHARD_COLLECT.json`.
- **A2.4, re-seal and amendment binding.** Re-run the register script to write the new `STAGED_MANIFEST.json` and
  `.sha256`. Then carry the harness amendment over to the new seal: rename (with `mv`, never delete)
  `r2/STAGED_AMENDMENT_02.json` to `r2/SUPERSEDED_STAGED_AMENDMENT_02_seald7bcc731.json`, and write
  `r2/STAGED_AMENDMENT_03.json` with the same content, `original_manifest_sha256` set to the new seal, and a `rebinds`
  record. Dry-run every line once at exit 78 (`FORGE_GPU_DRY_RUN=1`,
  `FORGE_GPU_RUN_LOG=/tmp/ds1def_impl_r2a2_scratch/forge.log`). Show that `check_seal()` accepts the new seal, on one
  `python3 -B -P -c` line (CPU, no lease).

## Mechanism & scope

- **Measures:** whether the 16 GPU suite shards' sealed IDs equal the current test files' collection, with no other
  registration change.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_I1_SESSION.md`
- **Exercises:** the register script's suite shard derivation, the re-seal, the shard plugins' collection on CPU, the
  step script's seal check, and 625 dry runs.
- **Does not cover:**
  - any product, test, harness, gate, bar or expected-exit change;
  - GPU runs, which are the lead's; the lead keeps the 310 finished lines, whose rows A2.2 holds byte-identical;
  - the six absolute test inputs missing on this host, read by `test_apa_sp3*` and `test_apa_sp4g*` (a separate open
    item for the review).
- **Operand census:** every reader of `manifest["suite"]`: `scripts/apa_ds1def_step.py` (`worker()` builds `Shard`
  from it), `scripts/apa_ds1def_cpu.py` (the suite scorer), `scripts/apa_ds1def_pytest.py`, and any other reader found
  by `grep -n '"suite"\]' scripts/apa_ds1def_*.py scripts/apa_ds1def_harness/*.py`. List them.
- **Baseline isolation:** as the order.
- **Required evidence:** under `artifacts/apa_ds1def_impl/r2/a2/`: `SUITE_DIFF.json`, `SHARD_COLLECT.json`, the dry-run
  log with every exit, the seal-check output, and the report.
- **Forbidden configuration:**
  - as the order;
  - adding any test ID;
  - any change outside A2.2's list;
  - any write under `r2/gpu/`, `r2/quiet/` or `lead/`;
  - deleting any file.

## Registration checklist (order-lint)

- **L09:** clock files none: A2 compares JSON values and test IDs.
- **L16:** a cheap pass would drop every ID that fails on CPU, including real GPU tests. Excluded: A2.1 removes only IDs
  whose function or parametrization is absent from the current source and collection, and A2.3 checks each changed
  shard's collection in both exports.
- **L38:** no test changes.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_impl_r2a2.log`.
- **L67:** no builds; the new seal is about 12 MB; collections and dry runs write only to scratch and pytest basetemp
  under `/tmp/ds1def_impl_r2a2_scratch/`. Free space now: 100 GB on `/mnt/ForgeRealm`.
- **L114:** big jobs none; each pytest collection and the register run stay under 1 GB; none needs systemd in the
  seat.
- **L118:** consumers of `manifest["suite"]` are listed under Operand census.
- **L164:** floors: none needed (no job over 1 GB).
- **L167:** scripts/apa_ds1def_register.py: grep `grep -c "apa_ds1def_register"
  artifacts/apa_ds1def_impl/r2/STAGED_MANIFEST.json` -> 1 record (its `scripts` pin); changed: that pin, `head`, 16
  `suite` entries, `STAGED_MANIFEST.json` and `.sha256`, and the amendment binding (A2.4); unchanged: every line row
  (A2.2), `receipt_pins` (no pinned receipt changes), `patch_sha256`, `tokens_sha256` and `builds` (no product, input
  or build change), every other script pin.
- **L79 budget:** rails unchanged from A1: every line has `--min T <= --max (T + 40) - margin 30`, and A2.4's dry-run
  JSON shows `budget >= min` for every line.
- **L79 (run time):** unchanged from A1; the largest suite shard took 122 s against `T = 470`.
- **L79 (host proof):** A2.3 runs the changed shards' collection through the sealed plugins on CPU in both exports.
- **L79 (lease side):** the lead runs the 32 changed suite lines' sealed argv in bubblewrap with `--dev /dev`, a
  stand-in lease check and a tmpfs over `r2/gpu/` before resuming, as for A1 (`lead/ds1def_gpu/hostproof/`).
- **L56:** as the order; repairs allowance 2 for A2. A2 has no data gate. The STOP list is the free-space stops, the
  wall, an empty shard (A2.1) and a failed `SUITE_DIFF.json` check.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU: every command
runs with `CUDA_VISIBLE_DEVICES` empty. Lean code. Prior Art Directive. RED honesty. This order is immutable.
**Ceiling:** 2 hours. Your final message is the report; also write `artifacts/apa_ds1def_impl/r2/a2/REPORT.md`.

## Done

Under `artifacts/apa_ds1def_impl/r2/a2/`: the removed IDs per key with reasons, the diff check, the shard collection
receipts, the new seal sha256, the amendment rebinding, 625 dry-run exits, the seal-check output, deviations, the
CHANGELOG entry and every file written.
