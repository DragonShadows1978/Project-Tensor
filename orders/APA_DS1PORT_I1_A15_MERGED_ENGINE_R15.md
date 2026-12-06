# APA-DS1PORT-I1 Amendment 15: re-measure DS1's GPU results on the merged engine (r15 re-seal: B = production's installed engine, P = the promotion build to install; DS1's correctness, speed and three-arm timing lines) (Codex; no GPU)

Amends: the I1 order and its amendments through A14 round 5 (`46d75a6e0`). The live tree is r14 as the lead applied it
(seal `abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6`; r14 GPU receipts `6bc3efc72`). This file is the
lead's ruling. It is registered before round 1 starts and is immutable. **Every bar is unchanged.**
ID reuse: A14 round 2 named "A15" as the step after a P/B failure under a valid null. That never happened (r14 passed),
so the ID is free and is used here.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`, limited to:
- the new folder `artifacts/apa_ds1port_impl/r15_staging/` (the staged payload);
- the new build folders `tensor_cuda/build-ds1port/B_M/` and `tensor_cuda/build-ds1port/P_M/` (the merged arms' exports,
  copied modules and any helper modules);
- scratch under `/tmp/ds1port_r15_*`.
Writes there are AUTHORIZED. No product edit, no engine build, no GPU. The live seal files, every file they hash, the live
build trees (`B`, `P`, `B_hooks`, `P_hooks`, `P_nonpacked`, `MD1` to `MD6`) and `gpu/` stay untouched.
**Read-only:** everything else, including the ds1merge worktree
(`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge`), the instd92d worktree, and
production's installed engine. **Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Preflight

- creates: /tmp/ds1port_r15_scratch/

## Why

DS1PORT-M1 round 2 (ds1merge receipts `3676dba58`, lead L160 `6e7341b18`) compared DS1's kernels in the merged build
with the judged P. 15 of 62 functions differ (nine `tc::eb3::select_pv`, six `tc::eb4::select_mixed`): equal
instruction counts, with shared-memory load and store offsets changed. Under M1's registered reading, DS1's GPU results
and r14's timing therefore do not carry to the merged engine, and the lead registers the re-measurement. This is it.

The question is whether the engine that would be installed keeps DS1's results against the engine it would replace. So
B is production's installed engine, and P is the promotion build, the exact module the install would copy.

## Lead ruling (r15)

- **Arm B (merged base):**
  - tree: `git archive 2ae7d04ff` (production main), exported to `tensor_cuda/build-ds1port/B_M/export`;
  - module: a copy of production's installed engine
    `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`
    (sha256 `69328dd5fb83eefd750ee36cffdc360a6b68728ab2f8f8730613efb2fac246a7`), at the module path B's record uses
    inside its export.
- **Arm P (promotion build):**
  - tree: `git archive 49f53e558` (DS1 merged onto main, the promotion tree), exported to
    `tensor_cuda/build-ds1port/P_M/export`;
  - module: a copy of the ds1merge worktree's
    `tensor_cuda/build-ds1merge/products/packed/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (sha256
    `4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21`). It was built from the export of `4917185ca`,
    whose engine and test paths equal `49f53e558`, with the install build's CMake configuration
    (`orders/DS1PORT_MERGE_CHECK_M1.md:60` in the ds1merge worktree).
- **tc_signal, both arms:** the module M1 used for both of its arms, sha256
  `920c2ab65fe6f5c47d7f6a723cf88a071942562a95cd2d8500ce9ebcb6ff195e`
  (`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_instd92d/tc_signal/tc_signal/_tc_signal.cpython-312-x86_64-linux-gnu.so`),
  placed where B's and P's exports hold theirs.
- **Helpers** (`_apa_ab1_interop`, `_apa_ds1port_refusal_metadata`, `test-inputs`): reuse DS1's `B` and `P` helper
  folders unchanged if every source and header they compile from is byte-equal between DS1's B/P trees and the merged
  trees (sha256 receipt). Otherwise build the differing helpers into `B_M/` or `P_M/` with the commands DS1's records
  hold for them, and take the helper folder from the build record (the conditional step change below).
- **Build records:** `BUILD_B.json` and `BUILD_P.json` are replaced in place by the merged arms' records. They keep
  `BUILD_B.json`'s format, with `copied_from` and `copied_sha256` in place of build commands. `G0_SOURCES.json`'s
  `builds.B` and `builds.P` take the new module sha256. Every other build record and `G0_SOURCES` entry is unchanged.
  r14's records stay in git history at `6bc3efc72`, where M1 pinned the judged P.
- **Lines (r15):** exactly these 462 non-mutant lines, each the live entry with its output folder suffix changed to
  `-r15` (in `out` and `--out`). The labels, keys, steps, argv (r14's 600 s timeout and `--max 900` on the tri lines
  included) and expected exits are otherwise unchanged.
  - Correctness (42): `status`, `identity`, `distinct`, `prefix`, `recovery`, `append-rows`, `compact` (1 each);
    `logit-cell` (5); `logit-window` (20); `copy` (5); `copy-memory` (1); `sptk8-memory` (4).
  - Speed (60).
  - Three-arm compact timing (360; step `compact-timing`, keys ending `/tri`).
  The lead counted these in the live manifest: 102 non-tri lines with suffixes `-r10` 92, `-r7` 6, `-r9` 4, plus the 360
  tri lines at `-r14`. If your count differs, STOP: a lead premise is wrong.
- **Not re-run, and why:**
  - suite shards: M3's 31 merged-tree lines run production's GPU tests on these same two modules;
  - mutants `MD1` to `MD6`: they test the power of DS1's harness, which is unchanged, not the installed module;
  - `tickets`: it needs hook builds, which are diagnostic and not shipped;
  - `device-restore`: it needs two GPUs (DS1PORT-DEVICE-ONE-GPU);
  - the two-arm `compact-timing` and `compact-null` lines: A14 replaced them with the three-arm lines.
- **Rules, unchanged:**
  - each line's registered exit;
  - the correctness lines' sealed compare rules;
  - the owner's speed bar: the sealed scorer's `score()` with suffix `-r15`; in every cell SP/flash and SP-tk8/flash
    are reported, and SP/flash's upper 95% bound is under 2.0;
  - A14 round 2.3's three-arm rules: the A/A null valid in every cell, read before any P record is opened; the B
    sanity band against r7; P/B upper 95% at most 1.05 in every cell; rule 5 (a missed exit stops the run);
  - round 4's quiet gate.
- **The lead's GPU run order:** correctness lines, then speed, then tri. Scoring: correctness by line exits and compare
  rules; speed by `score(gpu, suffix='-r15')`; tri by `--compact-tri-null`, then `--compact-tri` only on a valid null.
- **Allowed script changes** (the only ones):
  - `apa_ds1port_step.py`:
    - the out-name rule (`:153`) also strips `-r15`;
    - only if a helper had to be rebuilt: the helper folder (`:197-198`) comes from the build record's `helper_dir` when
      present, else the current `B`/`P` folder.
  - `apa_ds1port_seal.py`: a `reseal_r15(previous_path)` that asserts the r14 manifest's sha256 above, applies the suffix
    change to the 462 lines, and writes the two build records and `G0_SOURCES.json`'s two entries. The CLI gains
    `--reseal-r15 R14_MANIFEST`, and the usage line lists it.
  The `scripts` pins of those two files change with them. No other pin may change. The scorer, `compact_timing.py`, the
  A/A logic and every measurement path stay byte-equal.

## Work

1. Count the lines (above), then make the two exports, copy the three modules (sha256 at the source before the copy,
   and of the copy), and settle the helpers with a byte-equality receipt.
2. Stage under `r15_staging/`:
   - `PORT_A15.patch`;
   - the payload, manifest, sidecar, the two build records and `G0_SOURCES.json`;
   - `APPLIED.sha256`, `LIVE_BEFORE.sha256`;
   - `CHANGED.tsv` (the 462 lines, old and new `out`), `CARRIED.tsv`;
   - `DRY_RUNS.jsonl` (the 462 dry runs);
   - `APPLY_R15.md`.
   Do not execute `APPLY_R15.md`.
3. Run the gates.

## Gates

- **G1, the structural diff.** Load the r14 and r15 manifests as JSON. For each of the 462 lines, the only differences
  are `out` and `--out`. Every other line, and every key outside `lines` except the two changed `scripts` pins, is equal
  as a JSON value. Print the counts per changed field, and zero elsewhere.
- **G2, unchanged instruments:** `apa_ds1port_score.py`, `compact_timing.py` and every other pinned script have the
  same sha256 as their r14 pins.
- **G3, the arms:**
  - each export's full engine-source map (`tensor_cuda/src`, `tensor_cuda/include`, `tensor_cuda/tensor_cuda`,
    `tensor_cuda/CMakeLists.txt`, `tc_signal`), by sha256, equals the blobs of its commit (`git ls-tree -r` of
    `2ae7d04ff` and `49f53e558`);
  - each copied module's sha256 equals the value above and its source file's at copy time;
  - each new record's `source_sha256` equals its export's files;
  - both modules import on the host with CUDA hidden from their exports, and report their own path.
- **G4, G6, H1, H2:** as A14 round 5, for r15. H2 runs over the 462 lines from the sealed argv with the device nodes
  absent, and stops each line at its first GPU-only call. H1's compact rows equal the pinned record.
- **G7, helpers:** the byte-equality receipt, or the rebuilt helpers with their commands and sha256.
- **G8, the scorer accepts the new arms (L174):** in a scratch copy of the tree with r15 applied (under
  `/tmp/ds1port_r15_scratch/`, never the live tree), hand-make the records for one tri cell (36 blocks, A1, A2 and P
  records carrying the r15 `G0_SOURCES` module sha256, with constructed block times that give A2/A1 = 1.000 and
  P/B = 1.000 exactly) and for one speed cell (12 blocks, constructed so SP/flash = 1.500 exactly). Run
  `--compact-tri-null`, `--compact-tri` and `score(gpu, suffix='-r15')` on them exactly as the lead will. They must read
  back those values. Receipt `r15_staging/G8_SCORER_SYNTH.json`.
- **Dry runs:** all 462 r15 lines dry-run to exit 78 with `FORGE_GPU_DRY_RUN=1`, and each argv shows the `-r15` folder.

**Registered acceptance:** your part passes when G1 to G4, G6 to G8, H1, H2 and the dry runs pass. The round is accepted
when the lead applies r15, its L160 passes, and the r15 GPU run meets the rules above. A missed bar is a result. The
lead reports it, and DS1 does not merge as it stands.

## Mechanism & scope

- **Measures:** DS1's correctness, the owner's speed bar and the three-arm compact timing, on the engine that would be
  installed against the engine it would replace.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A14_R2_TRI_ARM_INSTRUMENT.md`
- **Exercises:** the r15 re-seal, the two merged arms, the copies, the helpers, the dry runs, H1 and H2.
- **Does not cover:** the GPU run itself (the lead's); the lines listed as not re-run; the install (it follows the
  owner's approval).
- **Operand census:** the build records the step, the seal check and the scorer read: `apa_ds1port_step.py:191` (each
  arm's `BUILD_<build>.json`), `:197-198` (helper folder), `check_seal` (`:27`, the `G0_SOURCES` builds and their
  `source_receipt`), and `apa_ds1port_score.py:90` and `:132` (each record's module against `G0_SOURCES` builds).
- **Baseline isolation:** B is production main `2ae7d04ff` with its installed engine. P is the promotion tree
  `49f53e558` with the module to install. Neither is rebuilt.
- **Required evidence:**
  - the counts and the copies' sha256;
  - `PORT_A15.patch`;
  - G1's diff summary and G2's hashes;
  - G3's maps and import receipts;
  - G7's receipt;
  - H1 and H2 receipts;
  - the r15 manifest, sidecar, records and `APPLY_R15.md`;
  - `CHANGED.tsv` and `CARRIED.tsv`;
  - the 462 dry-run exits;
  - live seal hashes before and after;
  - the report.
- **Forbidden configuration:**
  - as A14 round 5;
  - any engine build;
  - any change outside the allowed list;
  - opening any GPU record under `gpu/`.

## Machine rules

At most one CPU-busy process at a time at `nice -n 19`. The lead launches you in a `MemoryMax=14G` scope. Every command
runs under a `timeout` (30 minutes, 60 for H2). Before each export, wait while `/mnt/ForgeRealm` has under 20 GB free
(checks every 5 minutes, up to 1 hour, then STOP). **Ceiling:** 3 hours.

## Registration checklist (order-lint)

- **L01:** as A14 round 5 (git read-only, python3, pytest, bwrap, `forge-gpu-run` dry run only), with versions in
  `r15_staging/INSTRUMENTS.log`.
- **L09:** identity here is:
  - G1's JSON-value equality outside the allowed fields;
  - G2's and G3's per-file sha256 equality.
  clock files: none compared; per-run ids: none in the compared files. Null pair: the r14 manifest against itself under
  G1's diff -> zero differences.
- **L16:** the cheapest pass would measure a module other than the one to install (rebuild P, or reuse the judged P),
  or loosen a rule in passing. Excluded: G3 pins both modules by sha256 to the installed file and the promotion build,
  G1 allows only the folder suffix, and G2 pins the instruments.
- **L36 (timing):** as A14 round 2. r14's null upper bounds were 1.000 to 1.038.
- **L42:** at the medians of earlier DS1 runs (r7 to r14), the correctness lines take about 70 minutes, speed about 111
  and tri about 240: about 7 hours in all. They span the lead's GPU blocks through the runner's block gate.
- **L56:** slips: record under Deviations, re-run into a fresh path, continue. Harness exceptions before any gate
  judges data: up to 3 repairs, each ledgered, none changing a rule or a pin outside the allowed list. A gate FAIL
  stops. The STOP list (a wrong count, the floor wait, a gate FAIL, the ceiling) is exhaustive.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a15.log`.
- **L67 / L164:** floors guard the exports (about 1.2 GB each); on miss: wait in 5-minute steps up to 1 hour, then
  STOP. `/tmp` STOP below 20 GB.
- **L74:** filter risk none (staging and host proofs as A14).
- **L76:** the lead writes nothing in the writable set while you run.
- **L79:** dry runs with `FORGE_GPU_DRY_RUN=1` (exit 78, no lease). L79 budget: every staged line keeps its live
  `--min`/`--max` (as r14 for tri; as r10 for the others), all of which dry-ran clean at r14. L79 (run time): as r14;
  retry on 75/76 only, receipts moved aside by the lead. L79 (host proof): H1 as A14 round 5. L79 (lease side): H2
  over the 462 lines with the device nodes absent; stand-ins: `forge-gpu-lease-check` only.
- **L99 (lead premises, checked at 1130 before sealing):** the live manifest sha256 above; the line counts above; the
  three module sha256 above (lead `sha256sum`); the step, seal and scorer lines cited under Operand census;
  `DS1PORT_MERGE_CHECK_M1.md:60` (the install build's configuration for the after packed module).
- **L103:** G3's full-tree engine-source maps for both arms; each line refuses a module whose sha256 differs (the step
  at `:195-196`).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118 / L167:** DS1's build records: grep `grep -n -E "BUILD_|G0_SOURCES|source_receipt|builds\[" scripts/apa_ds1port_*.py`
  -> 32 records at the live r14 seal (seal 10, step 7, score 4, a4_check 3, build 2, and one each in a3_check, bind,
  h1, host, resources and stubs); changed `BUILD_B.json`, `BUILD_P.json`, `G0_SOURCES.json` `builds.B` and `builds.P`,
  the 462 lines' `out`, the two `scripts` pins and `STAGED_MANIFEST.sha256`; unchanged every other `BUILD_*` record and
  `G0_SOURCES` entry (their lines are not re-run) and every `cpu_receipts` entry (CPU evidence, not re-run). Record your
  own count of the consumers and confirm each reads the changed records only as listed.
- **L113:** run DS1 r14 seal pins 83 files (`STAGED_MANIFEST.json`: 41 scripts, 1 input, 36 CPU receipts;
  `G0_SOURCES.json`: 5 auxiliary) plus 11 build records; forbidden here (the writable target excludes them, and every
  change is staged as payload for the lead to apply); gate G6 (`LIVE_BEFORE.sha256` equals the live files after your
  run).
- **L30:** the three module hashes are recorded in the ds1merge worktree's `artifacts/ds1merge/r2/PRODUCTS.json`:
  line 6 (installed engine `69328dd5…`), line 28 (after packed `4766cc2e…`), lines 11 and 33 (tc_signal `920c2ab6…`).
- **L174:** the scorer reads G8's hand-made tri and speed cells -> P/B 1.000, A2/A1 1.000, SP/flash 1.500
  (`r15_staging/G8_SCORER_SYNTH.json`). The step harness reaches the new arms through H2.
- **L125:** as A14 (`apa_ds1port_step.py` lease check before any CUDA import).
- **L160:** the lead re-runs G1, G3 and H2's row count on a git archive of the applied tree.
- **L170:** quiet gate = round 4's rule, unchanged: a hard wait (60-second steps, up to 15 minutes) until no Tensor
  seat process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start
  and end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines
  (Tensor work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped, and
  their count is reported with the verdict.
- **L21:** `*.json` is git-ignored here; the lead force-adds the staged payload and receipts after screening.
- **L11, L38, L40, L41, L82, L126:** as answered in A14 and its rounds; no binary is claimed unchanged (G3 pins the
  copies by sha256), no inherited test is frozen, gates write only under `r15_staging/` and scratch, no mutant runs, the
  writable list is folders this order creates, and no live run writes while you run.
- **All other lessons:** as answered in A14 and its rounds 2 to 5, unchanged.

## Rules

As A14. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Never kill a process you did not start. Lean code.
Prior Art Directive. RED honesty. This order is immutable.

## Done

As A14 round 5, for r15, with the line counts, the copies' sha256, G3's maps and G7's receipt.
