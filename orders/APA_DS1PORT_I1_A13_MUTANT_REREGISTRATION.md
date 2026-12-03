# APA-DS1PORT-I1 Amendment 13: re-register the mutants after r10 (MD6's copy kept inside the buffer and rebuilt; the distinct kill rule accepts a mutation that also reaches the compact reference; each arm's exit code recorded); stage r11 (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A12_APPEND_INSTRUMENT.md` (`1387e3cf9`), A11 (`6792e95eb`), A9 (`0ad3b4251`) and A10
(`c8eda85ea`). The live tree is r10 as the lead applied it (`c43409f2c`, seal `d149f2e2`); the lead's L160 is
`039cb39cf`. The r10 GPU receipts are committed (`f4deee135`, base for G3: record HEAD when you start). A9 to A12 stand
except where this amendment changes them. This file is registered before the round starts and is immutable. **This is
the lead's re-registration under A12's closing clause ("A failure after this repair is not repaired under A9's
allowance; the lead re-registers"). It opens no repair allowance: a mutant line that misses its exit in r11 goes back
to the lead.**

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `artifacts/apa_ds1port_impl/r11_staging/`, the new folder `tensor_cuda/build-ds1port/r11_staged/`
and scratch under `/tmp`. Edits, scratch exports, the one MD6 rebuild in a scratch export, and dry runs there are
AUTHORIZED. Every change to a live file is staged there as payload, never written live. No product edit, no GPU. The
live seal files (`STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`), every file the live seal hashes, every live build
tree and `gpu/` stay untouched. Write documents with quoted heredocs or with Python, never by shell-expanding text that
contains commands.

## Why

- **r10's result (receipts `f4deee135`).** All 92 re-run base lines give their registered exits; the 25 logit lines
  pass. A12.4 passes (251 receipts equal to r7). 17 of the 31 mutant lines give their registered exits: MD1, MD2, MD3,
  MD5 and the MD6 `append-rows` line exit 1. 14 do not.
- **MD6 logit lines, 13 of 25 fail.** MD6 changes `copy_rows(k,rows,start);` to `copy_rows(k,rows,start-1);`
  (`scripts/apa_ds1port_build.py:16`). Under A11's G, the P arm's first K copy has `start == 0`, so the mutated copy
  targets one row before the K buffer. On 12 lines the CUDA runtime refuses it (`cudaErrorInvalidValue`, traceback
  through `append_pitched`), which A12's rule counted. On 13 lines the worker process ends on a signal inside that
  copy, with no traceback (the lead's records, one per line: `lead/r10_queue/MD6_SEGV_CORES.json`). Either way the
  logit comparison is never reached, so the lines did not test what their registered exit 1 (full-width logit
  mismatch, `scripts/apa_ds1port_step.py:116-119`) claims. The step
  turns any mutant arm exit other than 1 into 2 (`apa_ds1port_step.py:219`), so the receipts do not show how the arm
  ended.
- **MD4 fails.** MD4 reads EB4's code capacity from `k` in place of `codes` (`apa_ds1port_build.py:21`). The distinct
  worker asserts `B_compact` on every field before it records a kill (`apa_ds1port_step.py:103`). `B_compact` compares
  the arm's own compact reference with B's saved reference (`scripts/apa_ds1port_harness/port_runtime.py:55-77`). In
  `GPU.distinct` the compact reference call passes `kc` (capacity `S`) with workspace codes of capacity `cc = S+384`
  (`scripts/apa_ds1port_harness/GPU.py`, `tc.apa_eb4(q,kc,vc,vic,vsc,wc.packed,...)`), so MD4 changes the compact
  reference as well as the pitched candidate. 10 `B2_H4_KV1_S257/EB4` fields have `B_compact` false and every one of
  them differs from B's saved reference (`gpu/MD4-r10/MD4-comparison.json`). The assertion fires; the line exits 2.
- **Lead registration faults.** A12's MD6 rule named only the raised-error form, and the mutation itself leaves the
  buffer under G. Neither A12.1 nor the lead asked whether a distinct mutant reaches the arm's own compact reference.
  r10 is the first round in which the DS1 mutant lines ran.

## Amendment A13

- **A13.1, reach table (L41), before any edit.** For each mutant MD1 to MD6, from the Python callers and the r10
  receipts only (never a native source, see L74):
  - which calls the mutation changes, the check that kills it, and the r10 exit;
  - for MD1 to MD5: whether the compact reference call in `GPU.distinct` reaches the mutated line, from the shapes the
    call passes (as stated above for MD4), checked against the r10 comparison's `B_compact` column;
  - for the new MD6 (A13.3): every `append_pitched` call the MD6 logit lines and the MD6 `append-rows` line make, with
    its `start` and row count, from the configuration values printed by running Python (as A12.2 did), and which of
    them the mutation changes (`start > 0`).
- **A13.2, fix M (harness only).**
  - **Distinct kill rule** (`apa_ds1port_step.py`, the mutant branch of the `identity`/`distinct` worker). In place of
    `assert all(f['B_compact'] ...)`:
    1. a field with `B_compact` false must have `mismatches > 0` (the mutation reached the compact reference and the
       candidate alike); otherwise the worker stops with its own message and the line exits 2;
    2. the killed fields are those with `mismatches > 0` (candidate differs from B's saved reference); the kill needs
       at least one killed field whose name starts with `B2_H4_KV1_S257`, as today;
    3. `mutation-mismatch.json` lists the killed fields and, separately, the fields with `B_compact` false.
    Make the rule one function the worker calls, so G2 runs the same code. For a mutant whose `B_compact` holds on
    every field, the killed set equals today's.
  - **Arm exit codes.** The step's parent writes `arm_codes.json` in the line folder: each arm it ran, in run order,
    with the raw `returncode` as `subprocess` reports it. `exit.json` keeps its form and meaning (the content checker reads
    `exit.json["arms"]` as build and role pairs).
  - **MD6 mutation.** In `apa_ds1port_build.py`'s `MUTATIONS`, MD6 becomes
    `("packed_launcher.cuh", "copy_rows(k,rows,start);", "copy_rows(k,rows,start>0?start-1:start);")`. The arm keeps
    the name MD6, so `append_rows.py:136`, `DS1_GPU_RUNNER.py:293` and `apa_ds1port_seal.py:132,156,181` need no edit.
    In words: the copy writes the new rows from `start-1` whenever `start > 0`, so it overwrites the previous last row
    and leaves the newest row as it was; it stays inside the buffer because `start-1 >= 0` and the copy ends at row
    `S-2`. The logit path's K buffers are zero-filled (`apa_ab1_arms.py:56-57,276`), and the pitched pack carries a
    non-finite row rather than refusing it, so the logits stay finite and differ from B's.
  - **Rebuild commit.** The seal requires every non-B build to come from `baad71f5c` (`apa_ds1port_seal.py:36`), but
    `build.py` archives `HEAD` for non-B arms. Make the smallest change that lets the MD6 rebuild archive `baad71f5c`,
    with the default behaviour unchanged. The build log goes to a new path that overwrites no live log (for example
    `logs/apa_ds1port_impl_r11_build_MD6.log`).
  - No other change. No edit to `DS1_GPU_RUNNER.py`, `replay.py`, `append_rows.py` or `GPU.py`.
- **A13.3, the MD6 rebuild (one build, in scratch).** In a scratch export with r11's payload applied, CUDA hidden, run
  the build script for MD6 (it checks the NVMe floor and `MemAvailable >= 12 GiB`, and builds at `nice -n 19`, `-j4`).
  Then copy the finished `MD6` build folder to `tensor_cuda/build-ds1port/r11_staged/MD6/` and stage the new
  `BUILD_MD6.json` under `r11_staging/`. Checks, printing only sha256 values and booleans:
  - `commit` is `baad71f5c`'s full hash; `export_patch_sha256` and `port_patch_sha256` equal r10's MD6 record;
  - the seal's own verify (`apa_ds1port_seal.py --verify-only`, or its `verify()` function) passes in the scratch
    export with the staged MD6 tree in place: MD6's source map differs from P's only in
    `tensor_cuda/src/apa_spo/packed_launcher.cuh`, and that file equals P's with the one registered string replaced;
  - the module's `RUNPATH` names no scratch path (`readelf -d`).
- **A13.4, host proof of M (L79).** On the host, with CUDA hidden:
  - **Kill rule on the r10 receipts:** the step's kill function, called on `gpu/MD1-r10` to `gpu/MD5-r10`'s
    `*-comparison.json` (read-only), classifies all five as killed; for MD1, MD2, MD3 and MD5 the killed set equals
    the one today's rule gives.
  - **Controls, each must fail with its own message:** a copy of MD4's comparison with one `B_compact`-false field's
    `mismatches` set to 0; a copy with every `B2_H4_KV1_S257` field's `mismatches` set to 0; a copy with the
    `B2_H4_KV1_S257` killed fields renamed outside that prefix.
  - **Arm codes:** drive the step's arm loop with stand-in arm commands that exit 0, 1 and 3; `arm_codes.json`
    records 0, 1 and 3 in run order, and `exit.json` has its r10 form.
- **A13.5, the r11 re-seal (one alternative).**
  - **Re-run with `-r11` folders:** the 31 mutant lines (MD1 to MD5, the MD6 `append-rows` line, the 25 MD6 logit
    lines).
  - **Carried over:** every other line keeps its accepted folder (r7 to r10). M changes only the mutant branch, adds
    `arm_codes.json`, and rebuilds MD6, which no base line uses. If the seal's own hashing ties any base line to a
    changed input, list the line and the input and stop for a lead ruling; do not widen the re-run set yourself.
  - **Seal mechanics:** as A12.5 (`reseal_r10`), with `-r11` accepted by the step's line-name rule; the changed
    scripts are `apa_ds1port_step.py`, `apa_ds1port_build.py` and `apa_ds1port_seal.py`, plus `BUILD_MD6.json` and the
    MD6 module. Any other digest that differs from r10 is a stop.
  - **Registered exits for r11 (manifest values unchanged):** every mutant line exits 1 with its
    `mutation-mismatch.json`. For the MD6 logit lines that means a full-width logit mismatch; A12's exit-2 clause is
    withdrawn. Any other exit fails the line.
  - **Dry runs:** every re-run line dry-runs to exit 78 (`FORGE_GPU_DRY_RUN=1`).
  - **Run order for the lead:** MD1 to MD5 and the MD6 `append-rows` line, then the 25 MD6 logit lines.
  - **Staging:** payload, manifest, sidecar, `APPLIED.sha256`, `LIVE_BEFORE.sha256` and `APPLY_R11.md` under
    `r11_staging/`; the MD6 tree under `tensor_cuda/build-ds1port/r11_staged/MD6/`. `APPLY_R11.md` moves the live MD6
    tree aside to `tensor_cuda/build-ds1port/round10/MD6` (never deleted) before the staged one goes in. Do not
    execute it.

## Gates

- **G1, reach:** A13.1 complete.
- **G2, host proof:** A13.4, with every control failing as stated.
- **G3, diff:** product files and live build trees are byte-identical to the live tree at the dispatch commit (record
  `git rev-parse HEAD` first; compare with `git diff --name-only <that hash>` and `git status --porcelain --ignored`).
  Compare each payload file with its live counterpart; `git status --porcelain --ignored` at the end shows nothing new
  outside `r11_staging/` and `tensor_cuda/build-ds1port/r11_staged/` beyond the start listing. The payload touches
  only `apa_ds1port_step.py`, `apa_ds1port_build.py`, `apa_ds1port_seal.py` and `BUILD_MD6.json`. Show it as
  `PORT_A13.patch`.
- **G4, MD6 build:** A13.3's checks pass.
- **G5, re-seal:** the r11 manifest is staged; every re-run line dry-runs to exit 78 in the scratch export; the carried
  list matches its receipts (exit and folder).
- **H1:** as A5.6, unchanged script; every row passes in a scratch export with r11 applied.
- **H2:** as A8.2, for every runnable r11 line, with no wrapper of the sealed tools and the NVIDIA device nodes absent.
  Every re-run row passes.
- **G6:** writes only in this round's writable set; the live seal files, every file they hash and every live build
  tree are byte-identical before and after (sha256 at start and end); no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when G1 to G6, H1 and H2 pass. The round is accepted when:
- the lead applies r11 and its L160 passes;
- every r11 re-run line exits 1 on the GPU with its `mutation-mismatch.json`.

DS1PORT-COMPACT-TIMING (A6.1's bar) stays an acknowledged defect for A14; it is not in this round.

## Mechanism & scope

- **Measures:** whether each DS1 mutant is killed by the check it is registered against, once MD6's copy stays inside
  the buffer and the distinct kill rule admits a mutation that also reaches the compact reference.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A12_APPEND_INSTRUMENT.md`
- **Exercises:** the distinct kill function, `arm_codes.json`, the MD6 mutation and rebuild, the r11 seal, H1 and H2.
- **Does not cover:** product behaviour (unchanged); the base lines (r10 and earlier receipts carry); A6.1 compact
  timing (A14); A1.2's two-device witness (A5.4); promotion.
- **Operand census:** A13.1.
- **Lead premises (L99), checked before sealing:** MD6's `append-rows` witness first writes at row 60 (A12.1's
  census, `r10_staging/CENSUS.md` row MD6 append-rows); the logit path's K buffers are `tc.zeros`
  (`apa_ab1_arms.py:56-57,276`); the pitched pack stores a NaN scale for a non-finite key row and raises nothing for it
  (lead read of `packed.cuh:52-75`); the MD6 module's only `RUNPATH` is the CUDA 12.6 library folder (`readelf -d`).
  r10's MD6 record holds `export_patch_sha256` `2e8524de7c14...` and the commit `baad71f5c7fd...`
  (`artifacts/apa_ds1port_impl/BUILD_MD6.json`).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; P and MD1 to MD5 build trees are reused unchanged;
  only MD6 is rebuilt, from `baad71f5c`.
- **Required evidence:** the reach table; `PORT_A13.patch`; G2's host proof with the controls; the MD6 build record and
  A13.3's checks; H1 and H2 receipts; the r11 manifest, sidecar and `APPLY_R11.md`; the re-run and carried lists; the
  dry-run exits; live seal hashes before and after; the report.
- **Forbidden configuration:**
  - any product edit, or a rebuild other than MD6's;
  - any change to the model, prompts, S, chunk size, decode steps, arm lists or the manifest's expected exits;
  - a kill rule that passes a mutant with no field differing from B's saved reference;
  - counting any exit other than 1 with `mutation-mismatch.json` as a kill;
  - an edit to `DS1_GPU_RUNNER.py`, `replay.py`, `append_rows.py` or `GPU.py`;
  - a wrapper, shim or hook that changes a tool or call the sealed code makes during H2;
  - a write to the live seal files, a live build tree or `gpu/`;
  - executing `APPLY_R11.md`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap, cmake, nvcc and readelf
  included).
- **L16:** the cheapest passes, and what excludes each:
  - Count the MD6 crash or CUDA error as a kill. Excluded: r11's registered exit is 1 with `mutation-mismatch.json`,
    which only a full-width logit mismatch writes (`apa_ds1port_step.py:116-119,219`), and the forbidden list.
  - Drop the `B_compact` check. Excluded: rule 1 and G2's first control.
  - Make MD6 a no-op or rebuild it from `HEAD`. Excluded: G4 (the seal's per-mutant source check) and the GPU exit 1.
  - Re-run only the failed lines. Excluded: A13.5 re-runs all 31 mutant lines on the new step and build.
- **L17:** n/a (no visual or experiential output).
- **L31:** the owner's bar (upper bound under 2.0x FLASH in every cell) is unchanged.
- **L36 (timing):** n/a; no timing line re-runs.
- **L41:** A13.1 is the reach table; MD6's new mutation reaches every `append_pitched` call with `start > 0`.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** not a repair under A9's allowance; the lead's re-registration under A12's closing clause.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a13.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop. The scratch export is about 2 GB, the MD6 build about
  1.2 GB in `/tmp`, and its staged copy about 1.2 GB on the NVMe.
- **L74:** filter-risk files are not opened: `scripts/apa_ds1port_harness/replay.py`, `DS1_GPU_RUNNER.py`,
  `recovery.py`, `apa_ab1_interop.py`, `apa_ab1_common.py`, `scripts/apa_ds1port_host.py`,
  `tensor_cuda/tensor_cuda/__init__.py`, and every native source under `tensor_cuda/src/` (including `eb4.cuh`,
  `packed.cuh` and `packed_launcher.cuh`). They are run by their existing commands and hashed, never opened, printed
  or diffed; the build applies the mutation by the script's string replacement, and A13.3 compares sha256 values and
  booleans only. Lead pre-check, grep for `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each in
  `apa_ds1port_step.py`, `apa_ds1port_build.py`, `apa_ds1port_seal.py`, `GPU.py` and `port_runtime.py`. Grep any other
  file the same way before opening it. A census grep prints only the matching line. On `SHIM-DONE exit=69` the lead
  re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; no lead GPU run is in progress (the r10 runner
  exited at 0742).
- **L79 host proof:** G2 proves the kill rule on the r10 receipts with controls, and the arm codes on stand-ins. The
  MD6 mutation's effect is proven on the GPU (exit 1 on its 26 lines). Staged lines dry-run with `FORGE_GPU_DRY_RUN=1`
  (exit 78, no lease). Multi-device or large lines: none beyond A5.4's (1 GPU, 12 GiB).
- **L81:** source records: `lead/r10_queue/R10_VERDICT.json`, `lead/r10_queue/MD6_SEGV_CORES.json`,
  `gpu/MD4-r10/MD4-comparison.json` and `gpu/MD4-r10/MD4-distinct.log`, committed in `f4deee135`.
- **L114:** big jobs: the seat is launched in a MemoryMax=14G scope; the MD6 build runs inside it at `nice -n 19`,
  `-j4`, and `build.py` refuses below 12 GiB available. None needs systemd in the seat.
- **L118:** consumers of what M changes, from
  `git ls-files scripts | grep '\.py$' | xargs grep -n -E "B_compact|P_pair|mutation-mismatch|startswith\('MD'\)|== ?'MD6'|== ?\"MD6\"|MUTATIONS|BUILD_MD6|arm_codes"`
  -> 33 hits at the live seal (lead pre-count; 9 in unrelated `apa_ld1`, `apa_ld2`, `apa_om135`, `apa_pf2f3` files).
  Record your own count and one row per DS1 hit: changed by M, or carried with the reason.
- **L126:** no GPU run writes during the round.
- **L09:** identity here is sha256 equality over named files (A13.3: the seal's per-mutant source check, the two patch
  hashes); no stdout or stderr identity. clock files none: no compared file is written from the clock. per-run ids
  none: excluded; null pair live r10 MD6 tree vs live P tree under the seal's verify -> pass (`039cb39cf`, L160
  check-seal on r10).
- **L30:** the patch hashes A13.3 matches are recorded in `artifacts/apa_ds1port_impl/BUILD_MD6.json`, keys
  `export_patch_sha256` and `port_patch_sha256`; the commit in key `commit`.
- **L99:** the premises are listed with their sources under Mechanism & scope ("Lead premises (L99)"); the one open
  premise (whether the seal's hashing ties a base line to a changed input) is a seat check that runs first, and a
  hit is a stop for a lead ruling, not a widened re-run.
- **L12 pins:** `mutation-mismatch.json` (distinct mutants gain the `B_compact`-false list) -> no reader (L118 grep:
  writers only, `apa_ds1port_step.py:106,117`, `append_rows.py:137`); `arm_codes.json` is new, with no reader;
  `exit.json` unchanged. New states: none beyond the MD6 build itself.
- **L21:** `r11_staging/*.json` are git-ignored by the `*.json` rule; the lead force-adds them at commit.
- **L34:** seat Codex gpt-6.2-sol xhigh; no GPU, sockets or ptrace needed; H1 and H2 run as in A12. Content filter:
  no stand-in that signals itself; the arm-code stand-ins exit normally. On `SHIM-DONE exit=69` the lead re-routes to a
  Claude seat.
- **L40:** every gate and the build run in the scratch export, as A12's H1 and H2 did; `build.py` writes the build
  tree, `BUILD_MD6.json` and its log inside that export. Nothing is written outside the lists.
- **L103:** MD6 is built from `baad71f5c` with `A6_HEAD.patch` and the one MD6 string; G4 runs the seal's full engine
  source map check; every staged line checks the seal (module sha256) before its lease, as in r10.
- **L164:** floors guard the scratch export and the MD6 build (jobs over 1 GB): `build.py` refuses below 12 GiB
  available, the NVMe floor is 20 GB. On a miss, wait in 60-second steps up to 30 minutes, then STOP.
- **L154:** G2's kill-rule rows call the worker's own kill function on the r10 comparison receipts; the arm-code rows
  run the step's own arm loop.
- **L160:** new files listed by the seat (`git status --porcelain -uall`). The lead re-runs H1, H2 and G2 on a git
  archive of the lead's commit after applying r11, with build trees bound read-only and the NVIDIA device nodes absent.
- **L162:** oracle as Amendment 2. Adaptation: the mutant kill classification only. Base-line cases, expected values
  and assertions never change.
- **L165:** n/a (no capacity or memory ruling in this round).
- **L166:** changed calls: the distinct worker's mutant branch (`apa_ds1port_step.py:101-107`) and the step's arm loop
  (`:199-201`, adds `arm_codes.json`); `MUTATIONS["MD6"]` (`apa_ds1port_build.py:16`). Census: the L118 grep above.
  Carried: `append_rows.py:136-137` (MD6 `append-rows` K check; its first write is at row 60, so `start > 0` and the
  mutation acts as before), `DS1_GPU_RUNNER.py:293` (returns the logit equality for MD6; read from the grep line
  only), `GPU.py:41` and `port_runtime.py:65,77` (comparison fields, unchanged), `apa_ds1port_seal.py:62-69` (the
  per-mutant source check, which G4 runs). Host proof G2 (`r11_staging/`, A13.4) (controls: a `B_compact`-false field
  with no mismatch, no `B2_H4_KV1_S257` mismatch, killed fields outside the prefix each fail). Mutants: all six re-run
  in r11, registered at exit 1.
- **All other lessons:** as answered in the order and Amendments 1 to 12, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. Never write into
Project-Voice or production Project-Tensor. RED honesty. Lean code: no explanatory comments; the CHANGELOG entry goes in
your final message. Prior Art Directive applies. Ceiling: 4 hours.

## Done

Your final message is the report:
- A13.1's reach table, and M with file:line; `PORT_A13.patch`;
- G2's host proof and each control's message;
- the MD6 build record and A13.3's checks;
- H1's result; H2's table summarized by step, with every re-run row and every failing row listed;
- the r11 seal, the re-run and carried lists, and the dry-run exits;
- live seal hashes before and after; every file you created (`git status --porcelain -uall`);
- deviations, prior art and the CHANGELOG entry.
