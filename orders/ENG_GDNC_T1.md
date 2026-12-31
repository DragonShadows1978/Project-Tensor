# ORDER ENG-GDNC-T1: one real training step on the real weights, on module E3

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. The measurement the owner's install request will
carry: the memory and the seconds of one LoRA training step on the 0.8B and the 4B, on our engine, with the chunked
DeltaNet op (ENG-GDNC-B1 as fixed by F3, module E3 `93e3d27c`, card run `9bcffd07a`).

## Why

- **The op is built and checked on its own** (B1, F1 to F3, three reviews, the last clean). What nobody has measured
  is a whole training step: every layer, layer replay, LoRA adapters, the loss and the optimizer.
- **M0's inventory** (card run 1, `8a1bc85fe`) reserved the predicted bytes of a whole row; it ran no step. Its rows
  put the 4B with dense attention and replay at 8.06 GB at 1,601 tokens and 11.96 GB at 2,400, on a 12.45 GB card.
- **GRM** (mail `20261231-073933`) asked Tensor to order this probe, read-only over its archive as M0 did: both sizes,
  rows of 386, 1,000, 1,601 and 2,400 tokens, dense attention, on E3; the whole-step peak and the median seconds of 3
  steps after a warm-up; LoRA gradients finite and nonzero. GRM's own wiring order follows after the install.
- **What stays the owner's:** the engine install, and the start of a real tuning run. This probe trains nothing: it
  takes 4 steps on synthetic tokens and keeps no adapter.

## The work (lead rulings)

- **R1, the step harness.** New `scripts/gdnc_t1_step.py`, built on M0's `scripts/gdnc_m0_layer.py` and its helpers
  (copy each reused script byte for byte into `scripts/gdnc_t1_*.py` first, then list every changed line, L08). One
  fresh process per row.
  - **Archive and packages, read-only:** GRM's archive of commit `293a0c0a` that M0 unpacked at
    `/mnt/ForgeRealm/tmp/gdnc_m0/grm` (check that `core/qwen35_tc.py` has sha256
    `dc6d7e6520ad7505be688143c3153654d215bb139fae8ddb19f2ce48fbbade16` before each row); packages `A4-gptq-128` (0.8B)
    and `4B-A4-gptq-128` (4B) in
    `/mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem/WorkTree/pubmem_wt_room1/scratch_room1/packages/`, with
    M0's sha256s of their `MANIFEST.sha256` files (`3c9585da…` and `df815eec…`, `orders/ENG_GDNC_M0.md` R3).
  - **Engine:** module E3, read-only, at
    `/mnt/ForgeRealm/Project-Tensor/Fork/engine_keep/gdnc_b1f3_E3_93e3d27c/source/tensor_cuda`, pinned through
    `GRM_MEASURE_ENGINE=<its module path>:93e3d27ce7b792fc75e535b1b32ac43868d534ae7e83e8df9b16fd81a5da6d9f`, with
    that package root first on `PYTHONPATH`, as M0 did.
  - **Loading and fp32 flags:** as M0's R3 (pooling off while loading, then on; the four flags as M0 set them, with
    `LinearTC.DTYPE` left as loaded).
  - **Attention:** the dense route, `attention_mode` "standard", patched per process as M0's route D.
  - **DeltaNet under grad:** in this process only, the port's call at `core/qwen35_tc.py:270-271`
    (`tc.gated_delta_prefill`) goes to `tc.gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)` when grad is on and
    the state is the zero start. Return what the port needs from that call; if the port reads the final state on the
    training path, record where. Count the chunked calls per step.
  - **LoRA, rank 16,** on the design's adapter targets (`artifacts/gdnc_d1_f1/DESIGN.md`, "What the numbers include";
    GRM mail `20261230-022929`): `mlp.{gate,up,down}_proj` on every layer, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}`
    on the DeltaNet layers, `self_attn.{q,k,v,o}_proj` on the full-attention layers. In this process only, each
    targeted projection returns its base output plus `(x A) B`, scaling 1. A is (in, 16), seeded N(0, 1/in); B is
    (16, out), seeded N(0, 1e-3). These are the probe's own initial values, chosen so that both factors get a
    gradient on the first step; they are not GRM's training init. A and B are fp32 leaves that require grad; nothing
    else requires grad (the frozen set as the design lists it).
  - **The row:** B = 1; token ids seeded uniform over the model's vocabulary; the answer span is the last 90 tokens
    (the design's Head90); the loss is the mean next-token cross-entropy over the answer span, with the head applied
    to those positions only.
  - **Layer replay:** a forward with grad off that keeps only each layer's input (1, L, X) fp32; then the final norm,
    head and loss with grad from the last layer's output as a leaf; then, layer by layer in reverse, recompute the
    layer with grad from its saved input as a leaf, run the engine's backward with the incoming gradient, and pass the
    input's gradient down. Release each layer's graph before the next.
  - **Optimizer:** the engine's AdamW on the adapter factors only, learning rate 1e-4, one update per step.
  - **One step** = the replay forward, the head and loss, the reverse replay and the optimizer update, ended by a
    device sync.
- **R2, report only: replay against the plain graph.** Row T0: the 0.8B, its first 4 layers only, then the final norm
  and head, L = 129. Run one step's gradients with replay and with one plain graph over the same 4 layers (no replay),
  from the same initial values. Report the loss bytes of both and, for every adapter factor, the error metric between
  the two gradients. No bar (the two layouts accumulate fan-in in different orders).
- **R3, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt. Error metric where one is used: max absolute difference over
the whole tensor, divided by max(max absolute reference, 1e-30), with no mask.

- **P0 (CPU):**
  - **Preflight (L01):** `python3 --version`, `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here at this order's commit, and in GRM's archive.
  - **Census (L118):** in GRM's archive, every call of `gated_delta_prefill`, every class whose forward the LoRA wrap
    patches, the attention-mode switch, and the loader functions the probe calls (none may import torch). In this
    worktree, every reader of `scripts/gdnc_m0_*.py`. Give each command, rc and hit count.
  - Receipt: `artifacts/gdnc_t1/P0.json`.
- **H (CPU), host proof:** every row prepared on the CPU up to the first device call, as M0's host mode does, with its
  host peak bytes. Receipt: `artifacts/gdnc_t1/HOST_PROOF.json`.
- **T0 (GPU, staged):** R2's row. Reported only, beyond the T1 sanity rules below.
- **T1 (GPU, staged), the step rows:** the 0.8B and the 4B, each at L = 386, 1,000, 1,601 and 2,400. Per row:
  - **Readings:** `device_total`, `device_free` and the pool counters before loading, after loading, before the
    first timed step and after the last; `reset_memory_high()` before the warm-up and again before the first timed
    step. **Whole-step peak** = `pool_used_high` after the third timed step, minus `pool_used_current` before the
    first timed step, plus that baseline reported beside it.
  - **Steps:** 1 warm-up step, then 3 timed steps, each ended by a device sync; report each and the median.
  - **Quiet gate for timing (L170):** before the warm-up, a 1-minute load under 18, waiting up to 5 minutes in
    30-second steps. If it cannot be met, run the steps for memory anyway and record the seconds as "not timed", with
    the load.
  - **An allocation failure is a result:** record the reading and the error text, and end that row's process; the
    next row is a fresh process.
  - **Bars, on every row that completed a step:**
    - the loss is finite;
    - every adapter factor's gradient after the first timed step is finite and has at least one nonzero entry (the
      count of factors equals the design's targets times two);
    - the chunked op ran under grad on every DeltaNet layer in every step (call count per step = the number of
      DeltaNet layers), and the dense route ran on every full-attention layer;
    - the module is E3 by sha256.
  - **Every row ends with a terminal:** "measured", "allocation failure", or "not timed" for the seconds only.
- **Fixture mutants (CPU, on constructed returns), each must be caught by the T1 verdict:**
  - mT1: one adapter factor's gradient all zero;
  - mT2: a step in which the DeltaNet layers took the per-token loop (chunked call count 0);
  - mT3: a row whose module sha256 is not E3's.
  Receipt: `artifacts/gdnc_t1/VERDICT_FIXTURES.json`, with a terminal label per fixture.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from what the earlier rounds'
  K9 lists excepted (the lead's dispatch logs under `logs/`, `scratch/gdnc_d1/`, `artifacts/gdnc_d1_f1/G1.json`, the
  held-back `*.log` files under `artifacts/gdnc_m0/gpu_run1/`, the `SCRATCH.txt.gz` files under `artifacts/gdnc_b1*/`,
  and B1's moved-aside first-round files).

## CPU and GPU lines

- **CPU (the seat runs them):** P0, H, the fixture mutants, and every host-side step of the GPU lines.
- **GPU (the seat stages, the lead runs):** T0 and T1.
  - Write each line as a `forge-gpu-run` line with `--min`/`--max 600`/`--margin 120` and an inner `timeout`, in
    `artifacts/gdnc_t1/GPU_LINES.json`, with its lead command and its verdict command. Split the rows over as many lines
    as keep each line's `--min` at or under 480 s.
  - **Line budgets:** the CPU side cannot time a device step. Set each `--min` from a written estimate: package load
    (the room measured about 35 s for the 4B package load and less for the 0.8B), 4 steps per row, each step at least
    2 x (number of DeltaNet layers x B1-F3's P5 per-layer time at that length, scaled linearly for other lengths)
    plus the same again for the other layers, then 3 x that sum rounded up to 30 s, and at least 120 s. Record the
    estimate's inputs. The inner timeout is `--min` - 10 s.
  - Dry-run each line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78), after its own preflight (pins of the
    probe scripts, the module and the archive file).
  - Budget all lines together at under 40 minutes of card. The lead runs them in a block that GRM books.

## Mechanism & scope

- **Measures:** the whole-step memory peak and the seconds per step of one LoRA rank-16 training step with layer
  replay and dense attention on the real 4-bit packages of the 0.8B and the 4B, at four lengths, on module E3; and
  whether the step's adapter gradients are live.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** GRM's archived port and loader, read-only, with the probe's in-process patches; module E3; the staged
  GPU lines.
- **Does not cover:**
  - the quality of a tuned model, or any training run beyond 4 steps;
  - GRM's training wrapper, answer gather and scatter, packed rows or real training data;
  - the blend attention route (it cuts score gradients);
  - bf16, batch above 1, and any rank other than 16;
  - any engine or product change, any default change, promotion and install.
- **Operand census:** P0's census; the two packages, four lengths, the T0 row and the adapter targets.
- **Baseline isolation:** module E3 by sha256 from its read-only keep copy; GRM's archive by the sha256 of
  `core/qwen35_tc.py`; the packages by their `MANIFEST.sha256` hashes. The live worktree's product files are never
  imported.
- **Required evidence:** under `artifacts/gdnc_t1/`: `P0.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`,
  `VERDICT_FIXTURES.json`, `GPU_LINES.json` with the dry-run receipts and the budget estimate, `L08.diff`, `K9.json`,
  `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set; any product or test change;
  - any write in GRM's trees, its archive or its packages;
  - torch or transformers;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_t1/`:
1. P0 and H pass.
2. Every GPU line is staged, and its dry run exits 78 after its preflight.
3. The fixture mutants are each caught, and the lease-side proof is written.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 4 hours after launch, even if gates are left. Order of work if time is
short: P0, R1, H, the T1 staging, the fixtures, R2 and T0, K9.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-b1`, at the commit that adds this order). Edits are AUTHORIZED in:
- new files `scripts/gdnc_t1_*.py`, and the folder `artifacts/gdnc_t1/`;
- scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_t1`
  (on the NVMe, outside this worktree).

**Read-only:**
- everything else here, and every other worktree;
- GRM's archive at `/mnt/ForgeRealm/tmp/gdnc_m0/grm`, and the two packages, which you hash and read through the
  loader, never copy;
- module E3's keep copy at `/mnt/ForgeRealm/Project-Tensor/Fork/engine_keep/gdnc_b1f3_E3_93e3d27c`.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1630 to 1655, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree or in GRM's archive that
  `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list). Check each code file
  before opening it; never read, copy or edit one.
- **Scope of this rule:** it covers what you read into your own context: printing, paging, searching with shown
  matches, or editing a file. Programs you run may read any file in their read set, data and receipts included, as
  long as they never print that file's contents to your context. Hashing a file is allowed.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed. No subagents. No background waits. No network.
- **No torch and no transformers,** in any file or command. GRM's loader module may hold torch imports inside
  functions the probe never calls; record the functions the probe calls, and that none of them imports torch.
- Every command runs with `timeout` and `nice -n 19`, under 30 minutes.
- **The machine is shared:** one host proof at a time. Before each host proof of a 4B row (jobs over 1 GB), check that
  `MemAvailable` is at least 12 GB; if not, wait in 60-second steps up to 10 minutes, then STOP. Static reading and
  small scans need no check.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** at sealing, the NVMe (`/mnt/ForgeRealm`) had about 210 GB free. Keep `artifacts/gdnc_t1/` under 10 MB and
  `$TMPDIR` under 5 GB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Cite at the code site: Chen et al., "Training Deep
  Nets with Sublinear Memory Cost" (2016), replay; Hu et al., "LoRA" (2021), adapters; Loshchilov and Hutter,
  "Decoupled Weight Decay Regularization" (2019), AdamW. No network, so mark them "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: on every row that completed a step, a finite loss, every adapter gradient finite with a
  nonzero entry, the chunked call count equal to the number of DeltaNet layers per step, the dense route on every
  full-attention layer, and the E3 module sha256; every row ends with a terminal. Each one-sided. Memory and seconds
  are measurements with no bar.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the fixed numbers are rank 16, the 90-token answer span, the learning rate, the step count, the
  probe's init scales, and the load gate of 18, each stated above).
- **L08:** M0's reused scripts are copied byte for byte first, and every changed line is listed in `L08.diff`.
- **L09:** T0 compares the two loss values by `tobytes()` and the gradients by the error metric over the whole tensor,
  no mask, reported only; T1 compares pool counters as ints.
  - clock files: n/a (no file comparison; timing receipts are not compared);
  - per-run ids: n/a (no identity comparison across runs).
- **L13:** n/a (no suite comparison and no identity set; this order changes no product or test file).
- **L14:** n/a (no gain gate).
- **L16:** the cheapest passes, and what excludes each:
  - a step whose DeltaNet layers run the per-token loop (fits nothing at 2,400, but might still "complete" short rows):
    the chunked call-count bar, and mT2;
  - a step with dead adapters (no graph through them): the nonzero-gradient bar on every factor, and mT1;
  - a row measured on another module: the sha256 bar, and mT3;
  - a peak read without the replay (all layers' graphs kept): the replay rule is in R1, and T0 reports replay against
    the plain graph.
- **L19:** the nonzero-gradient rule on every adapter factor, and the finite-loss rule.
- **L20:** sizes, lengths, rank, answer span, seeds and steps fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 4-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** seeded token ids uniform over the vocabulary, inside every refusal bound of the port and the op; no
  exclusion.
- **L25:** n/a (no host BLAS result enters a device comparison; T0 compares device with device and is reported only).
- **L30:** the packages are bound by their `MANIFEST.sha256` hashes, GRM's archive by `core/qwen35_tc.py`'s sha256, and
  the module by its sha256, all stated above.
- **L32:** sizing: the whole-step peak is measured at each of GRM's four lengths on both sizes; 2,400 is the worst case
  in GRM's range. Conditions recorded: dense attention, rank 16, B = 1, layer replay, the card's free bytes before the
  row.
- **L41:** n/a (no device mutants; the fixture mutants are caught by the verdict on constructed returns).
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: M0's inventory rows (`artifacts/gdnc_m0/gpu_run1/L3`, `L5`
  VERDICT.json), B1-F3's P5 (`artifacts/gdnc_b1_f3/gpu_run1/RESULTS.md`).
- **L48:** each staged line runs in its dry run exactly as written (same script, same argv, a plain subprocess from the
  worktree root) with `FORGE_GPU_DRY_RUN=1`, after its preflight. The post-device steps are driven on constructed
  returns for one row of each size, receipt list `artifacts/gdnc_t1/VERDICT_FIXTURES.json`, with a terminal label per
  step. Each line's exit status is its job's.
- **L55 layouts:** cross-layout bar n/a: T0 compares replay with the plain graph and is reported only, with no bar,
  because the fan-in order differs between the layouts; within-layout bytes: n/a (no bitwise gate); forward and loss
  bytes: T0 reports both losses' bytes; mutant: n/a (report-only row).
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a closed code file into your context;
  - any need to run GPU work;
  - a needed change to GRM's code or packages, or to any product file.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, GRM's archive, the two packages and module E3's keep copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only, a few files per row.
- **L74:** filter risk files not opened: as listed in "Do not open", with its scope. A SHIM-DONE exit=69 moves the
  order to a Claude seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min from the written estimate above, 3 x the estimate rounded up to 30 s; retry on
    rc 75 (lease busy) only, with the output path suffixed `_r2`.
  - L79 (host proof): every row prepared on the CPU up to the device call -> `artifacts/gdnc_t1/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_t1/LEASE_SIDE.json`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles: GRM's port and loader are read-only and patched only in the probe's own process; M0's scripts are
  copied, not edited; no product or test file is touched.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L114 GPU:** no RLIMIT_AS; lead scope MemoryMax=8G; peak host bytes per line measured in `HOST_PROOF.json` and under
  6 GB.
- **L117:** consumer GRM (mail `20261230-022929`); trained: the LoRA factors on the listed targets; frozen: every base
  weight, in_proj_a, in_proj_b, A_log, dt_bias, conv1d, all norms, the embedding and the tied head, as the design
  lists; the op's A_neg and dt_bias refused if they require grad.
- **L118:** the P0 census.
- **L121:** n/a (no exclusion rests on a ratio).
- **L124:** n/a (no inherited suite runs in this order).
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_t1/REPORT.md`.
- **L146:** n/a (no new readout; the memory readout is ENG-GDNC-M0's, calibrated in its run 1).
- **L163:** scripts the seat writes print paths via `str(path)` (absolute outside the worktree, never
  `Path.relative_to(ROOT)` on an outside path); static root guard: none in this repo; the verdict fixtures on the
  outside output paths under `$TMPDIR` companion -> seat.
- **L165:** the peak is measured, not derived; the residual of each row is reported beside it.
- **L170:** quiet gate = before each row's warm-up, a 1-minute load under 18, waiting up to 5 minutes in 30-second
  steps; recorded: the load at start and end; a row that cannot meet it records "not timed" for its seconds and is
  carried, never dropped.
- **L183:** n/a (no speed bar; the seconds are reported only).
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_T1.md`,
  0 hits.
- **L40:** the copied M0 scripts hard-code `TMP = /mnt/ForgeRealm/tmp/gdnc_m0` and `ART = artifacts/gdnc_m0`; the copies
  point them at `$TMPDIR` and `artifacts/gdnc_t1/` (listed in `L08.diff`). GRM's loader runs under `python3 -B` and
  is expected to write nothing; any write it attempts is recorded under Deviations. The GPU lines write under
  `$TMPDIR` only.
- **L88:** n/a (the token ids are synthetic seeded draws, and no production training feed builder exists yet to match:
  GRM's training wrapper is later work; the measured memory and seconds do not depend on the token values; no padding,
  special tokens or masks beyond the model's causal mask are built).
- **L164:** the MemAvailable floor guards host proofs of 4B rows (jobs over 1 GB); on a miss, wait in 60-second steps up
  to 10 minutes, then STOP.
- **ID reuse:** `gdnc_t1`, `ENG-GDNC-T1`, rows T0 and T1, and fixtures mT1 to mT3 are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the port's file:line for every patch the probe makes, and the loader functions it calls;
- the GPU lines staged, with their budget estimates, dry-run rc and card budget;
- the fixture mutants' results;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
