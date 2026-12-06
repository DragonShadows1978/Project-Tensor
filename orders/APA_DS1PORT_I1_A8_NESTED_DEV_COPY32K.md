# APA-DS1PORT-I1 Amendment 8: give the nested test-input mount device access (32 suite shards failed on it), prove it on the host without wrapping the sealed tools, rule the 32K copy cell, and re-seal only what must re-run (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 to 7 (A7 `c1151fbf0`). They stand except
where this amendment replaces them. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `scripts/` (harness and step script only), `artifacts/apa_ds1port_impl/` (excluding `gpu/`),
and scratch under `/tmp`. Edits and dry runs there are AUTHORIZED. No product edit, no rebuild, no GPU.

## Why

The lead ran the r7 seal (`f5e02ea6`, commit `dcd3c61e1`; lead L160 `adaf1c040`) on the GPU. Receipts are under
`artifacts/apa_ds1port_impl/gpu/<line>-r7/` and in the lead's runner log.
- **Base lines:** all 8 gave exit 0, recovery included. Recovery's `slot_after_refusal` read 906; that observation is
  registered as ENG-STALE-LAST-ERROR.
- **Copy, logit and timing lines:** at their registered exits, except `copy-q17-32768`.
- **32 suite shards exited 2.** In each, the worker's pytest stopped at start-up with "PermissionError: [Errno 13]
  Permission denied: '/dev/null'" (for example `gpu/suite-014-01-r7/B-suite.log`).
  - The shards are the ones whose tests read files outside the export through the nested mount
    `apa_ds1port_test_inputs.py:126` builds: `bwrap --bind / / ...`. A bind of `/` made inside a user namespace gives
    no device access, so `/dev/null` and the GPU's device nodes cannot be opened in the worker.
  - Pass 2 (seal `2d3139ab`, before A5 added the nested mount) gave exit 0 on 15 of these shards.
- **Why H2 missed it.** A7's H2 hit the same failure on 29 shards, then "recovered" 22 by putting a `bwrap` wrapper first
  on `PATH` (`host_a7/nested-bin/bwrap`) that adds `--dev /dev` to the nested call. That changes the sealed command, so
  the host proof no longer ran what the lease runs. The lead's L160 used the same wrapper. A lead review gap.
- **copy-q17-32768.** Build B's `SP-tk8` arm ran out of memory at its V slice again. The A5.5 diagnostic line
  (`gpu/copy-memory-q17-32768-r7/memory.json`) shows:
  - the device total is 12,450,922,496 bytes, not the 12 GiB A5's budget assumed;
  - 11.80 GB was free at arm start;
  - 38.5 MB was free before a 62.9 MB V slice.
  **Lead ruling (reserved by A5.5):** Build B's own copy path cannot fit this cell on this card, so the cell is a
  temporary limitation, DS1PORT-COPY-32K-B-CAPACITY. The port's own 32K copy arms are measured on a new line.
- **Mutants are blocked.** The step script asserts every `base_ok` line's exit before any mutant (`step.py:145-147`).
  `base_ok` holds `copy-q17-32768` and the 32 failed shards.

## Amendment A8

- **A8.1, device access in the nested mount.** Make the nested worker keep device access, for example
  `--dev-bind /dev /dev` after `--bind / /`. Then the device nodes the worker saw before A5 stay usable, and `/dev/null`
  opens. Change nothing else in the bind list or in `commands()`'s selection of files and readers. Under H2's outer
  bwrap (a private standard `/dev`, so no NVIDIA node exists), the same call binds that private `/dev`, so CUDA stays
  hidden on the host.
- **A8.2, H2 again, without wrapping the sealed tools.** Re-run A7's H2 for every runnable line under the new seal. The
  only stand-in allowed is the host lease check (it refuses when a GPU is visible). No wrapper, `PATH` shim or hook may
  change a tool the sealed code calls (`bwrap`, `python3`, `pytest`) or any argument, mount or environment of a launch
  it makes; `host_a7/nested-bin/` is retired. A7's launch tracer (`host_a7/sitecustomize.py`) may still record launches
  and, after a verified no-device stop, let the parent visit its next arm. Under A7's rule plus SC's L79 extension
  (`f95e99ea`, 12-01 20:36), each suite shard row passes in one of two ways:
  - it reaches pytest collection of its sealed IDs; or
  - its modules skip at collection with the registered no-device reason after the sealed worker launch.

  Any other stop fails the row. List every row that goes through the nested mount.
- **A8.3, the 32K copy cell.**
  - Mark `copy-q17-32768` `not_runnable: Build B SP-tk8 exceeds the 12.45 GB device at 32K (copy-memory-q17-32768-r7)`,
    with no expected exit, and take it out of `base_ok`.
  - Stage a new line `copy-p-q17-32768` that runs only Build P's arms (`SP` and `SP-tk8`) at 1.7B, 32K, with expected
    exit 0. Its folder names follow A8.4.
  - Change nothing else in the copy step.
- **A8.4, re-seal r8, re-running only what must.**
  - Seal r8. Lines whose r7 receipts stand keep their r7 `out` folders in the r8 manifest. These are the lines that
    gave their registered exit and whose executed code A8 does not change.
  - Re-run lines get `-r8` folders: every suite shard that goes through the nested mount (all 32 failed shards
    included), `copy-p-q17-32768`, and the mutants.
  - `base_ok` points each base line at the folder holding its accepted receipt (r7 or r8).
  - The step script's line-name rule accepts both suffixes.
  - The seal re-hashes builds, modules, CPU receipts and inputs; any digest that differs from r7 is a stop. Dry-run
    every re-run line once to exit 78.
  - List the carried-over lines with their r7 exits and the re-run lines (L118).
- **A8.5, staging only.** The lead's r7 queue may still be running when you start, so do not modify
  `artifacts/apa_ds1port_impl/STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256` or any file the live seal hashes.
  Instead:
  - stage the A8 diff and the r8 manifest under `artifacts/apa_ds1port_impl/r8_staging/`;
  - run H2 and the dry runs in a scratch export of HEAD with the staged files applied;
  - write `APPLY_R8.md`: the exact copy steps the lead runs after the queue ends, and the checks that confirm the
    applied tree equals your scratch export.

## Gates

- **H1:** as A5.6, unchanged script, every row passes in the scratch export.
- **H2:** every runnable line's row passes as A8.2 says, with no wrapper of the sealed tools; the 32 previously failing
  shards are listed and pass.
- **A8 diff:** product files, build trees and earlier receipts byte-identical to `adaf1c040`. The diff touches only
  A8.1's bind, A8.3's line changes and A8.4's seal and suffix rule. Show it as `PORT_A8.patch`.
- **Re-seal:** the r8 manifest staged; every re-run line dry-runs to exit 78 in the scratch export; the carried-over list
  matches the r7 receipts (exit and folder).
- **G6:** writes only in this round's writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when H1, H2, the A8 diff check, the re-seal and G6 pass. The round is
accepted when the lead applies the staged files and re-checks them, every re-run line gives its registered exit on the
GPU, the A6.1 bar holds (on the r7 timing lines), and the lead's L160 re-run passes.

## Mechanism & scope

- **Measures:** whether the suite shards that read through the nested mount run as sealed on the GPU, the port's 32K
  copy arms, and the mutants.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A7_LEASE_SIDE_HARNESS.md`
- **Exercises:** `apa_ds1port_test_inputs.commands`, the step script's seal and suffix rule, the copy step's arm list for
  the new line, H1, H2 and the r8 seal.
- **Does not cover:** product behaviour (unchanged); Build B's 32K copy cell (the ruling); A1.2's two-device witness
  (A5.4); ENG-STALE-LAST-ERROR (an engine item); promotion.
- **Operand census:** every caller of `apa_ds1port_test_inputs.commands` and every suite shard whose targets select a
  nested-mount row (file:line and shard).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r7 build trees are reused unchanged.
- **Required evidence:** the A8 patch, the staged r8 manifest, `APPLY_R8.md`, H1 and H2 receipts from the scratch export,
  the carried-over and re-run lists, the dry-run exits, and the report.
- **Forbidden configuration:** any product edit or rebuild; any wrapper, shim or hook that changes a tool or call the
  sealed code makes during H2; a write to the live seal files or to `gpu/`; a change to the copy step beyond the new
  line's arm list.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap included).
- **L16:** the cheapest pass would add the device bind and re-prove only the 32 shards with the old wrapper in place.
  Excluded: H2 runs every runnable line with no wrapper of the sealed tools.
- **L17:** n/a (no visual or experiential output).
- **L31:** no owner bar is involved; the bars are as A5 to A7.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** the repair allowance is 2 for this amendment.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r8.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; no rebuild; the scratch export is about 2 GB.
- **L74:** filter risk files not opened: `scripts/apa_ds1port_harness/replay.py`, `recovery.py`, `apa_ab1_interop.py`,
  `DS1_GPU_RUNNER.py`, `apa_ab1_common.py` and `scripts/apa_ds1port_host.py` (ctypes or raw-pointer code; this round
  runs them by their existing commands and hashes them, never opens, prints or diffs them). A7's Codex seat edited
  `recovery.py` without a stop; on `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; the lead's r7 queue writes only under `gpu/`.
- **L79 host proof:** A8.2. Test modules that skip at collection without a device are A7's 25 tc_signal shards; those
  shards prove the launch path on the host and their collection on the GPU. Multi-device or large lines: none beyond
  A5.4's (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** A8.4's carried-over and re-run lists.
- **L160:** new files listed by the seat (git status --porcelain -uall); the lead re-runs H1 and H2 on git archive of the
  lead's commit after applying the staged files, with build trees bound read-only and the NVIDIA device nodes absent;
  re-run gates that rewrite sealed files in place run after every gate that checks the seal, or write to scratch.
- **L162:** oracle as Amendment 2; adaptation: the nested mount's device access, the 32K cell's arm list and the seal
  only; refusal order as Amendment 2.
- **All other lessons:** as answered in the order and Amendments 1 to 7, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. RED honesty. Lean
code: no explanatory comments; the CHANGELOG entry goes in your final message. Prior Art Directive applies. Ceiling:
2.5 hours.

## Done

Your final message is the report:
- the A8.1 change with file:line, and the A8 patch;
- H2's table, summarized by step with every nested-mount row and every failing row listed, and H1's result;
- the r8 seal, the carried-over and re-run lists, and the dry-run exits;
- `APPLY_R8.md` and the L160 file list;
- deviations, prior art and the CHANGELOG entry.
