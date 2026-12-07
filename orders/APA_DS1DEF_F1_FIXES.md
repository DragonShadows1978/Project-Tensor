# APA-DS1DEF-F1: fix the blind review's findings, make the session test run in production, size the L2 budget from visible rows, add speed cells at consumer capacity, and re-seal the GPU lines (Codex; no GPU)

Follows: `orders/APA_DS1DEF_I1_SESSION.md` (`6b5726c3e`), round 2 (`8d44ed600`), A1 (`ac2bc1ca8`), A2 (`f5d62a5d2`,
ruling `3a24e1c88`) and the review REV1 (order `c81432935`, report `artifacts/apa_ds1def_rev1/REPORT.md`, `07107cf8b`).
Every rule, gate, bar and STOP of the I1 order and of round 2 holds unless this file changes it. Registered before the
seat starts; immutable. ID: APA-DS1DEF-F1, a new fix round on branch `ds1def` from `07107cf8b`.

## Where things stand

The lead's GPU run passed all 625 lines under seal `15845d06` (receipts `868dde5ff`; ledger `549d128e5`):
- speed SESSION/FLASH 1.095 to 1.146, upper95 at most 1.230;
- quality KL ratio 1.014 and 1.017;
- GPU suite B = P on 6,974 IDs.

REV1 found no BLOCKING defect. The lead's rulings on its findings:

| REV1 item | ruling |
|---|---|
| MAJOR-1: `tensor_cuda/tests/test_apa_ds1def_host.py` errors on all 63 tests outside the harness (lead re-check: 63 errors on the P export with no preload; `scripts/apa_ds1def_cpu.py:95-96` ignores it in every CPU suite lane) | fix: F1.1 |
| MINOR-1: `_spo2._session_decode` and `_session_append` reachable flag-free on caller buffers | not a defect. The I1 order allows a typed native session entry. The native code fixes the profile and bounds every buffer, as REV1 confirmed. Underscore entries are private by convention. No change. |
| MINOR-2: 12 of 13 single-line mutants of `apa_decode_session.py` survive the host test; several frozen refusals have no witness; the two selector-skipped legacy environment checks have no CPU pin | fix: F1.2 |
| MINOR-3: no positive control for the zero-CUDA-call assertions | fix: F1.3 |
| NIT-1: the stale append-generation comparison cannot fire through the API | one fix: F1.4 |
| NIT-2: the property `capacity` returns min(K, V, packed), while the constructor's `capacity` is K | one fix: F1.5 |
| NIT-3: prior-art year for the stream-ordered allocator | no change. CUDA 11.2 (December 2020) introduced `cudaMallocAsync`, so the new comment is right. The older comment at `eb3.cuh:821` sits in legacy source that R2.1 keeps. |
| Q-a: `apa_session_empty` (`packed_launcher.cuh:68-79`) has no drain, trim and retry on out-of-memory, unlike `Storage::Storage` (`kernels.cu:247-259`) | fix: F1.6 |
| Q-b: session scratch and `out` are freed with `cudaFreeAsync(ptr, 0)` on whatever device is current at free time | fix: F1.7 |
| Q-c: the L2 budget uses the whole packed capacity (`eb3.cuh:1039-1042`). The speed lines built each session with capacity equal to the stop row (`apa_ab1_runner.py:47` via `session_gpu.py:243`), so consumer-sized capacities were never timed | fix and measure: F1.8 and F1.11 |
| Q-d: the session hard-codes scale 1/sqrt(128), so a future D = 128 consumer with another scale would be silently wrong | fix: F1.9 |
| Q-e: `_device_tables` shares read-only tables across sessions | intended: the tables are constants, and a write to them is refused everywhere (fails safe). No change. |

YOUR WRITABLE TARGET (edits, builds and CPU runs AUTHORIZED):
- the seven product files of the I1 order: `apa_decode_session.py`, `__init__.py`, `ops.h`, `bindings.cpp`, `eb3.cuh`,
  `packed_launcher.cuh`, `test_apa_ds1def_host.py`;
- `scripts/apa_ds1def_*` and `scripts/apa_ds1def_harness/`;
- new builds under `tensor_cuda/build-ds1def/r3/`;
- receipts under `artifacts/apa_ds1def_impl/f1/`;
- scratch under `/tmp/ds1def_f1_*`.

Read-only: round 1 and 2 receipts (`artifacts/apa_ds1def_impl/` outside `f1/`), every existing build, `lead/`, every
existing test file, and every other source file. The B, B_hooks and B_nopacked builds are reused after a sha256
re-check of each module against round 1's `G0_SOURCES.json`.

## Preflight

- creates: /tmp/ds1def_f1_scratch/

## Fixes

- **F1.1, the session test runs in production.** `test_apa_ds1def_host.py` passes in a plain production run with no
  harness library, no `_ds1def_host` module and no preload set by the caller. Count CUDA calls with ENG3's production
  counter, as `tensor_cuda/tests/test_bwdf2_fixes.py` (`run_rows`, `verdict`) and `test_bwdf3_fixes.py:207` do.
  Build operands with production code only. No test may skip because a harness piece is missing. G7's CPU lane drops
  the `--ignore` and runs the file in both exports: B lacks the file, so its IDs exist only on P, and every one of them
  must pass on P.
- **F1.2, the mutation bar.** Register, before running them, the 13 single-line mutants of REV1's Probe 5 (M1 to M13,
  as REV1 lists them) and one mutant per refusal in the manifest's `refusal_order` that has no witness. Each must be
  killed by a CPU test in `test_apa_ds1def_host.py`. A recording stand-in for the native entry is allowed for mutants
  visible only in the decode arguments (M9 K/V swap, M10 publish without advance). Add CPU witnesses that the two
  legacy environment checks the selector skips (`APA_FXTC1_VARIANT` at `eb3.cuh:929-930` and `APA_P1_EARLY_COUNTER`
  at `:938`) still refuse, with their messages and zero CUDA calls, on every legacy entry. Receipt:
  `f1/MUTANTS.json`, with each mutant's diff, the killing test ID and its exit.
- **F1.3, positive control.** In the same counter, one test shows that a call reaching the CUDA runtime is counted
  (count >= 1), so a broken interposition cannot pass the zero-call assertions vacuously.
- **F1.4, NIT-1.** Make the generation check guard a real path, or remove it. One fix; say which, and why.
- **F1.5, NIT-2.** Rename the min-capacity property so its name says what it returns. The constructor's `capacity`
  stays. Update every reader.
- **F1.6, Q-a.** `apa_session_empty` handles out-of-memory exactly as `Storage::Storage` does (drain, trim, retry),
  reusing that code rather than copying it. Cite the lines.
- **F1.7, Q-b.** Every session-owned asynchronous allocation is freed on the device that allocated it, as `Storage`
  frees.
- **F1.8, Q-c.** The session's L2 budget is computed from its visible rows, not from the packed capacity. Legacy
  callers' budget and every other legacy host behaviour stay exactly as before. R2.1's constraints on `apa_eb3_run`'s
  source still hold: first occurrence, first code line, refusal order, `if(timeline && G!=2 && G!=4)`, `NDArray
  arena(` and launch order.
- **F1.9, Q-d.** The constructor takes a required keyword `scale`. It accepts only the float32 bits of 1/sqrt(128)
  (`0x3db504f3`). Any other value is refused before any CUDA call, with a message starting `ApaDecodeSession: `.
  Update the harness and tests.
- **F1.10, harness.**
  - (a) Give the GPU suite score its own action (`gpu-suite`); `suite` stays the CPU lane.
  - (b) The step's `lease()` follows GW6: `forge-gpu-lease-check --require-held` and nothing more. Visibility is not
    required, and it is never changed before the check.
  - (c) The harness seeds `test_apa_p1_early_counter.py`'s relative SPQ3 captures beside each new build's export, as
    `../tensor_fork_apa_wt_ds1port/scripts/apa_ds1port_test_inputs.py:59-64` did, sha256-checked against the
    export's `artifacts/apa_p1_a1/INPUT_CENSUS.json`.
  - (d) The GPU suite shards keep A2's current-collection derivation.
- **F1.11, speed at consumer capacity.** Register 4 new speed cells of 12 blocks each, same roles, block orders and
  bar as G5:
  - q17 at S = 2048 and S = 8192, capacity 32768;
  - q4 at S = 2048 and S = 8192, capacity 16384;
  - every role's cache gets the same capacity.
  The existing 5 cells keep capacity = stop row. Before registering, check from the existing receipts that each new
  cell fits in VRAM, using peak bytes from `GPU_SPEED_SCORE.json`'s `peak` fields; a cell that does not fit is
  replaced by the largest power-of-two capacity that does, and the reason is recorded.

## Gates (your part, CPU only)

- **G0:**
  - builds P, P_hooks, MD1, MD4, MD5 and MD7 from this round's patch under `build-ds1def/r3/`, and the B builds
    re-checked;
  - the frozen manifest: every line of round 2's manifest re-derived for the new builds plus F1.11's cells. Rails as A1,
    with `est` for each existing line taken from its measured T16 wall time (lead receipts
    `artifacts/apa_ds1def_impl/r2/gpu/<line>/exit.json` and `lead/ds1def_gpu/lines.*` logs, or the runner logs), and
    for each new cell from its matching existing cell;
  - one dry run of every line at exit 78, with `budget >= min`;
  - the scorer's synthetic cell and its r15 replay;
  - `check_seal()` accepting the new seal.
- **G1 and G3 (CPU parts):** as round 2, plus the new `scale` refusal in G3's order.
- **R9:** every existing sm89 function keeps identical SASS between B and P (M4 method).
- **G7 CPU lane:** as round 2, now including the session test file (F1.1).
- **F1.2:** all registered mutants killed.

## Mechanism & scope

- **Measures:** whether the session product, after REV1's fixes, keeps every existing entry unchanged, refuses
  exactly as registered, is held by a test file that runs in production and kills the registered mutants, and is
  staged to be timed at consumer capacity.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/artifacts/apa_ds1def/DESIGN.md`
- **Exercises:** the seven product files, the harness, the register script, the six new builds, G0, the CPU parts of G1
  and G3, R9, G7's CPU lane and the mutants.
- **Does not cover:** GPU runs (the lead's); any consumer default, adapter or loader (owner, option A); EB4 or PF2 in
  the session; the two-device witness (unscored, A5.4); promotion.
- **Operand census:** the callers of every changed native function (`grep -rn "apa_eb3_run\|apa_session_\|_session_"
  tensor_cuda/src tensor_cuda/tensor_cuda tensor_cuda/include`); every reader of the renamed property and of `scale`
  in `scripts/apa_ds1def_harness/`; every reader of `limit_s`, `manifest["suite"]` and the speed cells. List them.
- **Baseline isolation:** B is main `6010c96e`; nothing else is merged.
- **Required evidence:** under `artifacts/apa_ds1def_impl/f1/`:
  - the patch and its sha256;
  - source maps and build receipts;
  - the SASS census;
  - CPU gate receipts and `MUTANTS.json`;
  - F1.11's VRAM check;
  - the staged manifest with dry-run exits;
  - the report.
- **Forbidden configuration:**
  - any consumer default change;
  - a change to any existing entry's outcome, flag-off refusal, signature or default;
  - a change to a `__global__` or `__device__` function;
  - any edit to an existing test;
  - a gate on the working tree;
  - GPU use;
  - git writes;
  - deletes.

## Registration checklist (order-lint)

- **L09:** clock files none: G1, G7 and R9 compare per-ID outcomes, full-width values and SASS text.
- **L16:** a cheap pass would make the test file skip outside the harness. Excluded: F1.1 forbids harness-missing
  skips, and G7 requires every P-only ID to pass.
- **L38:** existing tests stay frozen; only the new session test file changes.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_f1.log`.
- **L67:** six new builds under `tensor_cuda/build-ds1def/r3/`, about 17 GB. Free space now: about 95 GB on
  `/mnt/ForgeRealm`. The order's stops (40 GB and 20 GB) hold.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** the changed quantities (`limit_s`, the suite shards, the speed cells, the property name, `scale`) are listed
  under Operand census with every consumer.
- **L164:** floors guard builds and suite arms (jobs over 1 GB: 12 GB MemAvailable). On a miss: wait 30 min in
  60-second steps, then STOP.
- **L167:** the product patch and P builds: grep `grep -n "patch_sha256\|module_sha256\|receipt_pins"
  scripts/apa_ds1def_*.py` -> 14 records; changed: `patch_sha256` and `PRODUCT.patch`, every P-side `BUILD_*.json`
  and its `module_sha256` (P, P_hooks, MD1, MD4, MD5, MD7), the `receipt_pins` the new receipts replace, every script
  pin the seat edits, `head`, `STAGED_MANIFEST.json` and `.sha256`, and the amendment binding; unchanged:
  `tokens_sha256` (same input tokens) and the B, B_hooks and B_nopacked records (no rebuild; sha256 re-checked). The
  seat repeats the grep and lists each record's old and new value.
- **L79 budget:** every line has `--min T <= --max (T + 40) - margin 30`, and the dry-run JSON shows `budget >= min`.
- **L79 (run time):** each line's `T = max(registered, 2 * est + 60)`, with `est` the line's measured T16 wall time or,
  for F1.11's cells, the matching existing cell's.
- **L79 (host proof):** the CPU parts of G1 and G3 run every step's operand preparation on the P build up to the first
  GPU-only call; F1.1's file runs in production form.
- **L79 (lease side):** the lead runs it after the seal, as for A1 and A2 (`lead/ds1def_gpu/hostproof/`): one row per
  distinct step and run list, and every changed line.
- **L125:** `scripts/apa_ds1def_step.py` calls `forge-gpu-lease-check --require-held` before any engine import or any
  change to `CUDA_VISIBLE_DEVICES` (F1.10 b). Prelude run: the lead's lease-side host proof (receipt under
  `lead/ds1def_gpu/hostproof/`).
- **L56:** (a) tool slips go under Deviations: re-run into a fresh path and continue. (b) At most 3 repairs of your own
  scripts before any gate judges data, none changing a registered rule. A gate FAIL stops. The STOP list is the
  free-space stops, the wall and a gate FAIL.
- **L74:** filter risk low (the round 1 and 2 seats wrote the same kind of host test on Codex). If the filter stops the
  run, the lead re-routes the rest to a Claude seat.
- **All other lessons:** as answered in the I1 order, unchanged.

## Rules

Codex gpt-6.2-sol, xhigh effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md`
first. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU: every command runs
with `CUDA_VISIBLE_DEVICES` empty; call `forge-gpu-run` only with `FORGE_GPU_DRY_RUN=1` and a scratch
`FORGE_GPU_RUN_LOG`. Lean code: no comment says why; the why goes in the CHANGELOG entry. Prior Art Directive. RED
honesty. This order is immutable. **Ceiling:** 6 hours. Your final message is the report; also write
`artifacts/apa_ds1def_impl/f1/REPORT.md`.

## Done

Under `artifacts/apa_ds1def_impl/f1/`:
- each fix with file:line and the route taken;
- G0, the CPU parts of G1 and G3, R9, G7's CPU lane and the mutants, each with commands, exits and summaries;
- F1.11's capacities and VRAM check;
- the staged line list with dry-run exits and the new seal sha256;
- deviations, prior art, the CHANGELOG entry and every file written.
