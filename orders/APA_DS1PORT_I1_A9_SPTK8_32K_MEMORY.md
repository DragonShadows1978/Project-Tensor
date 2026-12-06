# APA-DS1PORT-I1 Amendment 9: the 32K SP-tk8 arm runs out of memory under both builds; measure where the memory is, fix the harness if a torch cache holds it, and re-seal r8 with the nested-mount fix (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_A8_NESTED_DEV_COPY32K.md` (`abb8fb69b`, registered and never dispatched). This round
carries out A8 with A9 in place of A8.3 and A8.4. A8.1 (device access in the nested mount), A8.2 (H2 without wrapping
the sealed tools) and A8.5 (staging only) stand as written. The order and Amendments 1 to 7 stand except where A8 or
A9 replaces them. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `scripts/` (harness and step script only), `artifacts/apa_ds1port_impl/` (excluding `gpu/`),
and scratch under `/tmp`. Edits and dry runs there are AUTHORIZED. No product edit, no rebuild, no GPU.

## Why

The lead's r7 queue (seal `f5e02ea6`) ran the 32K speed lines after A8 was registered.
- **Speed, 32K.** Every `speed-q17-32768-NN` line exited 2 against a registered 0 (`gpu/speed-q17-32768-NN-r7/`).
  - In each one, `P SP-tk8` raised `RuntimeError: cudaMallocAsync failed: out of memory` at
    `scripts/apa_ds1port_harness/apa_ab1_arms.py:311` (`self.Vt.slice(2, 0, nk)`, the prefill path of `SPLayer`).
  - `B FLASH` and `P SP` completed wherever they ran before it.
  - In lines 05 and 06, `P SP-tk8` was the line's first arm and failed in a fresh process. Nothing left over from
    another arm caused it.
- **Copy, 32K.** In `copy-q17-32768-r7`, `B SP` completed, then `B SP-tk8` failed at the same site. No P arm ran.
- **A8.3's ruling is withdrawn.** A8.3 ruled DS1PORT-COPY-32K-B-CAPACITY: Build B's own copy path cannot fit.
  Build P fails at the same harness site, so the ruling's premise is false. Two lead registration gaps:
  - the speed lines' expected exit 0 at 32K was registered without a residency check of SP-tk8 at 32K;
  - A8.3 ruled on one build's failure.
- **Two allocators share the card.**
  - Torch's caching allocator holds the model, the prefill activations and the harness's torch-side buffers.
  - The engine's stream-ordered pool is set up at `tensor_cuda/src/kernels.cu:144-209`. It has a 256 MB release
    threshold, and it retries once after a stream sync when an allocation fails.
  - Memory that torch has freed but still caches is invisible to that retry.
  - A5.5's diagnostic (`gpu/copy-memory-q17-32768-r7/memory.json`) recorded only the device's free and total bytes:
    11.80 GB free at arm start, then 38.5 MB free before a 62.9 MB V slice. So it cannot tell memory torch has cached
    from memory that is really in use.
- **This cell is under the owner's bar.** The speed bar is the owner's: the upper bound under 2.0x FLASH in every cell
  (the order, line 61). The 32K SP-tk8 cell is one of those cells.

## Amendment A9

- **A9.1, the memory diagnostic.** Extend the `copy-memory` step (or add a step beside it) so that one SP-tk8 run
  records, as data, never raising:
  - at arm start, at every SP-tk8 prefill-path engine allocation of the slice site, and at the end or at the first
    failing allocation:
    - the device's free and total bytes;
    - torch's `memory_allocated` and `memory_reserved`, current and peak;
    - the engine pool's reserved and used bytes, if the engine already exposes a read of them (no engine change;
      if it does not, write `not exposed`);
    - the arm's resident cache bytes (`br.nbytes()`);
  - at a failure, the requested bytes and the failing call.

  Stage four lines: `sptk8-memory-copy-B-q17-32768`, `sptk8-memory-copy-P-q17-32768`,
  `sptk8-memory-speed-B-q17-32768` and `sptk8-memory-speed-P-q17-32768`. Each runs one build's SP-tk8 arm at 1.7B,
  32K, through the copy job's or the speed job's own session and prefill, with expected exit 0. The diagnostic
  changes no other step's executed code.
- **A9.2, the decision rule (sealed now; the lead applies it to the A9.1 receipts).**
  - **C, cache:** in every diagnostic line that hits a failing allocation, torch's `memory_reserved` minus
    `memory_allocated` at that allocation is at least the requested bytes minus the device's free bytes.
  - **R, residency:** any failing diagnostic line where C's inequality does not hold.
  - **No diagnostic fails:** path C. Its re-run lines are the test.
- **A9.3, two staged alternatives.** Stage both under `artifacts/apa_ds1port_impl/r8_staging/`, each as a complete r8
  manifest with its own `APPLY_R8_<C|R>.md`. The lead applies the one A9.2 picks.
  - **r8C, release fix F.**
    - **What F does:** hand torch's cached, unallocated memory back to the device before the SP arms' prefill-path
      engine allocations, so the engine pool can use it.
    - **Same for every run:** F applies to both builds and every size alike, with no build or size condition.
    - **What F must not change:** the arm's stored bytes (`br.nbytes()`), the arm's math and its outputs. F stays out
      of every timed decode region; its cost may fall in the prefill chunk events, which are report fields, not a bar.
    - **Lines:** `copy-q17-32768` stays runnable with expected exit 0 and stays in `base_ok`.
  - **r8R, residency limitation.**
    - **Lines:** the 32K copy and speed lines drop the SP-tk8 arm for both builds and keep their other arms, with
      expected exit 0.
    - **Ruling:** the cell is DS1PORT-SPTK8-32K-CAPACITY, a temporary limitation pending the lead.
    - **The owner's bar:** "every cell" then has a missing cell. The lead reports that to the owner as a conflict
      and does not settle it.
- **A9.4, the r8 re-seal (replaces A8.4), in both alternatives.**
  - **Carried over:** lines that gave their registered exit in r7 and whose executed code this round does not change
    keep their r7 `out` folders.
  - **Re-run with `-r8` folders:**
    - every suite shard that goes through the nested mount (A8.1), the 32 failed shards included;
    - every `speed-q17-32768-NN` line and `copy-q17-32768`;
    - the four A9.1 diagnostic lines;
    - every line whose executed code F changes (r8C only; census every caller of the code F touches, L118);
    - the mutants.
  - **Seal mechanics:**
    - `base_ok` points each base line at the folder holding its accepted receipt (r7 or r8), and the step script's
      line-name rule accepts both suffixes.
    - The seal re-hashes builds, modules, CPU receipts and inputs; any digest that differs from r7 outside this
      round's diff is a stop.
    - Dry-run every re-run line in both alternatives once, to exit 78.
  - **Run order:** the four diagnostic lines first, so the lead can apply A9.2 before the rest of the queue.
- **A9.5, the content check for F (r8C).** For each arm that completed in r7 on a line F re-runs, the r8 receipt's
  content digests equal r7's, timing fields excluded:
  - the copy JSON's content fields;
  - the speed block's `token_sha256`;
  - any logit or token digest the line writes.

  Write this check as a script the lead runs after the GPU run, and dry-run it on the r7 receipts against themselves
  (exit 0) and against a deliberately edited copy (non-zero).

## Gates

- **H1:** as A5.6, unchanged script, every row passes in the scratch export (r8C applied).
- **H2:** as A8.2, for every runnable line of both alternatives, with no wrapper of the sealed tools; the 32
  previously failing shards are listed and pass.
- **Diff:** product files, build trees and earlier receipts byte-identical to `abb8fb69b`. Show the diff for each
  alternative as `PORT_A9_C.patch` and `PORT_A9_R.patch`. They touch only:
  - A8.1's bind;
  - the A9.1 diagnostic;
  - F (C) or the 32K arm lists (R);
  - A9.4's seal and suffix rule;
  - A9.5's check script.
- **Re-seal:** both r8 manifests staged; every re-run line dry-runs to exit 78 in the scratch export; the carried-over
  list matches the r7 receipts (exit and folder).
- **F check (CPU):** F runs on the host path (torch CPU stand-in or the A7 tracer) without changing any output H1
  compares; A9.5's dry runs give 0 and non-zero as stated.
- **G6:** writes only in this round's writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when H1, H2, the diff check, the re-seal, the F check and G6 pass. The
round is accepted when all of the following hold:
- the lead applies the alternative A9.2 picks and re-checks it;
- every re-run line gives its registered exit on the GPU;
- A9.5 passes (r8C);
- the A6.1 bar holds on the r7 timing lines;
- the lead's L160 re-run passes.

## Mechanism & scope

- **Measures:** where the memory goes when the SP-tk8 arm runs at 32K on this card under each build; whether a torch
  cache release lets the 32K copy and speed cells run with unchanged content; whether the nested-mount suite shards
  run as sealed; the mutants.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A8_NESTED_DEV_COPY32K.md`
- **Exercises:** `SPLayer` prefill path (`apa_ab1_arms.py`), the copy and speed jobs' sessions (`apa_ab1_jobs.py`), the
  copy-memory step, `apa_ds1port_test_inputs.commands`, the step script's seal and suffix rule, H1, H2 and both r8
  seals.
- **Does not cover:** product behaviour (unchanged); the engine pool's policy (an engine item if the diagnostic points
  there); A1.2's two-device witness (A5.4); ENG-STALE-LAST-ERROR; promotion.
- **Operand census:** every caller of the code F touches (file:line and the lines that execute it); every caller of
  `apa_ds1port_test_inputs.commands` and every suite shard whose targets select a nested-mount row.
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r7 build trees are reused unchanged.
- **Required evidence:** both patches, both staged r8 manifests, both `APPLY_R8_*.md`, the A9.5 script and its dry
  runs, H1 and H2 receipts, the carried-over and re-run lists, the dry-run exits, and the report.
- **Forbidden configuration:**
  - any product edit or rebuild;
  - an F that changes stored bytes, outputs or a timed decode region;
  - any build or size condition on F;
  - any wrapper, shim or hook that changes a tool or call the sealed code makes during H2;
  - a write to the live seal files or to `gpu/`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap included).
- **L16:** the cheapest pass would rule the cell a capacity limit from one build's failure, as A8.3 did. Excluded: the
  diagnostic runs both builds in both jobs, and the rule is sealed before it runs. A second cheap pass would add
  `torch.cuda.empty_cache()` and see exit 0 with changed content. Excluded: A9.5's content check.
- **L17:** n/a (no visual or experiential output).
- **L31:** the owner's bar (upper bound under 2.0x FLASH in every cell) is unchanged; r8R reports a missing cell as a
  conflict for the owner.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** the repair allowance is 2 for this amendment.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r8.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; no rebuild; the scratch export is about 2 GB.
- **L74:** filter risk files not opened: `scripts/apa_ds1port_harness/replay.py`, `recovery.py`, `apa_ab1_interop.py`,
  `DS1_GPU_RUNNER.py`, `apa_ab1_common.py` and `scripts/apa_ds1port_host.py` (ctypes or raw-pointer code; this round
  runs them by their existing commands and hashes them, never opens, prints or diffs them). Grep of the files this
  round edits (`apa_ab1_arms.py`, `apa_ab1_jobs.py`, `apa_ds1port_step.py`, `apa_ab1_runner.py`,
  `apa_ds1port_test_inputs.py`) for `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each. On
  `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run; the lead's GPU runs write only under `gpu/`.
- **L79 host proof:** A8.2. The diagnostic and F are device-memory behaviour, so the host proves their launch path and
  the content check; the GPU proves the memory. Test modules that skip at collection without a device are A7's 25
  tc_signal shards. Multi-device or large lines: none beyond A5.4's (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** A9.4's carried-over and re-run lists and the census of F's callers.
- **L160:** new files listed by the seat (git status --porcelain -uall); the lead re-runs H1 and H2 on git archive of the
  lead's commit after applying the chosen alternative, with build trees bound read-only and the NVIDIA device nodes
  absent; re-run gates that rewrite sealed files in place run after every gate that checks the seal, or write to
  scratch.
- **L162:** oracle as Amendment 2; adaptation: the nested mount's device access, the memory diagnostic, F or the 32K
  arm lists, and the seal only; refusal order as Amendment 2.
- **All other lessons:** as answered in the order and Amendments 1 to 8, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes. NO
subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. RED honesty. Lean
code: no explanatory comments; the CHANGELOG entry goes in your final message. Prior Art Directive applies. Ceiling:
3 hours.

## Done

Your final message is the report:
- the A8.1 change with file:line; the A9.1 diagnostic and F with file:line; both patches;
- H2's table, summarized by step with every nested-mount row and every failing row listed, and H1's result;
- both r8 seals, the carried-over and re-run lists, F's caller census, and the dry-run exits;
- the A9.5 script and its dry runs; both `APPLY_R8_*.md` and the L160 file list;
- deviations, prior art and the CHANGELOG entry.
