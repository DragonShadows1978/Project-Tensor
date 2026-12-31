# ORDER ENG-GDNC-M0: the training memory model measured on the card, before any backward kernel

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. The first build step of ENG-GDNC, as its design
asks: `artifacts/gdnc_d1_f1/DESIGN.md`, section "The first card measurement".

## Why

- **ENG-GDNC-D1-F1** (commit `83218b06c`, receipts `artifacts/gdnc_d1_f1/`) sized the chunked Gated DeltaNet training
  route by arithmetic. With layer replay at GRM's 2,400-token planning limit, rank 16 on GRM's projections and the
  head only at the answer positions, `MEMORY.json` gives:
  - 0.8B: 4.304 GiB dense, 2.808 GiB selective;
  - 4B: 10.924 GiB dense, 270,592,764 bytes under the 12 x 10^9 limit; 7.295 GiB selective.
  - Every fit line there reads "(arithmetic, to be measured)".
- **The design's rule:** measure on the card before the backward kernel is written. A miss blocks that fit claim, and
  the difference must be attributed first.
- **The engine cannot read the high-water marks yet.** Device free and total and the pool's current bytes are read
  only inside the BP timer (`tensor_cuda/include/tc/bp_op_timing.h:40-48`). Nothing reads the pool's high-water marks
  or resets them. This order adds that readout (R1).
- **GRM, mail `20261230-232455`:** the packages, with their sha256s (R3); yes to a read-only import of its port from
  a git archive, with `tc.gated_delta_prefill` wrapped in the probe's own process; about 25 minutes of card in a
  Tensor block.

## The work (lead rulings)

- **R1, the readout.** Add two functions.
  - `memory_stats()` returns a dict of Python ints, in bytes:
    - `device_free` and `device_total`, from `cudaMemGetInfo`;
    - `pool_used_current`, `pool_used_high`, `pool_reserved_current` and `pool_reserved_high`, from the default
      pool's `cudaMemPoolAttrUsedMemCurrent`, `cudaMemPoolAttrUsedMemHigh`, `cudaMemPoolAttrReservedMemCurrent` and
      `cudaMemPoolAttrReservedMemHigh`.
  - `reset_memory_high()` sets both high-water attributes to 0, which CUDA defines as a reset to the current value.
  - Both synchronize the device first. A failing CUDA call raises `RuntimeError` naming the function and the call.
  - **Where:** next to `empty_cache` in `tensor_cuda/src/kernels.cu:248`, `tensor_cuda/include/tc/core.h:756`,
    `tensor_cuda/src/bindings.cpp:3034` and `tensor_cuda/tensor_cuda/__init__.py:1524`, with the `__all__` entry next
    to `:1573`. One-line docstrings.
  - Nothing else in the engine changes.
- **R2, probe A: one DeltaNet core, no model.** `scripts/gdnc_m0_core.py`. One fresh process per case.
  - **Cases:**
    - sizes (B, H, Hk, Dk, Dv): (1, 16, 16, 128, 128), the 0.8B; and (1, 32, 16, 128, 128), the 4B;
    - L = 386, 600, 1,000, 1,601, 2,400 and 6,000;
    - C = 64 and 128.
    - That is 24 cases.
  - **Order in each process:** `set_alloc_pooling(True)` (as the room does after loading), then
    `reset_memory_high()` and a baseline reading. After each phase, `synchronize()` and a reading.
    - a1, the seven raw operands in fp32: q and k (1, L, Hk, Dk), v (1, L, H, Dv), a and b (1, L, H), A_neg and
      dt_bias (H). Seeded draws as `tensor_cuda/tests/dnpf1_reference.py` makes them.
    - a2, the entry bank: one fp32 tensor of ceil(L / C) x H x Dk x Dv elements.
    - a3, the forward: for each chunk in order, copy the entry state into its bank slot, then call
      `tc.gated_delta_prefill` on the chunk with that state, from a zero state at chunk 0. Keep the chunk outputs.
    - a4, the backward workspace: one tensor of the design's `gdnc` bytes at this case's C (section "Backward working
      budgets"). These bytes are simulated: report them apart.
  - **Measured values** come from `pool_used_high` differences between readings. Report the requested bytes beside
    each one, so the allocator's rounding shows.
- **R3, probes B and C on the real weights.** `scripts/gdnc_m0_layer.py`. One process per package.
  - **Packages** (read-only), in
    `/mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem/WorkTree/pubmem_wt_room1/scratch_room1/packages/`. The
    sha256 is of each package's `MANIFEST.sha256` file:

    | package | size | sha256 of `MANIFEST.sha256` |
    |---|---|---|
    | `A4-gptq-128` | 0.8B (the room serves it) | `3c9585da50116b5331ce28ddc9b52ea49dd4ee3c9f3eccf0f89a397580c7b20d` |
    | `M3H4-gptq` | 0.8B | `73669f087a4bc582a832e28607533b081eb84567b8113d91f513973bb46efe31` |
    | `4B-A4-gptq-128` | 4B | `df815eec863e5bf1064102b264a45dd49afd1be9ecaa75ea62106c2cb9d7d991` |

  - **Loader** (GRM, mail `20261230-232753`): the room's own path, `scripts/ldr2/lean_loader.py:103`,
    `load_lean(directory, tc)`, with `tc` from `scripts/q09/engine.py:72`, `port()`.
    - Take both from one `git archive` of commit `293a0c0a` of GRM's fork repository
      `/mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem`, unpacked under `$TMPDIR`. Its `core/qwen35_tc.py` has
      sha256 `dc6d7e6520ad7505be688143c3153654d215bb139fae8ddb19f2ce48fbbade16`, the same file as at GRM main `ddfc8f79`.
    - Never import from GRM's live worktrees; the room may be loading from them.
    - **Engine:** `port()` checks the module against a pin. Point it at build E with
      `GRM_MEASURE_ENGINE=<absolute path of build E's module>:<its sha256>` (`scripts/q09/common.py:71-84`), with
      build E's package first on `PYTHONPATH`. Each package's own pin check (`lean_loader.py:106`) still applies.
    - `load_lean` refuses to run with torch or transformers loaded (`lean_loader.py:19-21`). Keep it that way.
  - **Loading:** pooling off while loading, then `set_alloc_pooling(True)`, as the room does.
    - **Weights** = `device_total - device_free` after the load, minus the same reading before it.
    - **Residual** at each reading = `device_total - device_free - pool_reserved_current - weights`.
  - **Probe B, one block under grad.** The training route computes in fp32 (the design's four-byte counts). So after
    `load_lean` returns, set the four flags it sets (`lean_loader.py:111-112`) to the composed fp32 paths in this
    process only: `BlockTC.COMPUTE_DTYPE` and `LinearTC.DTYPE` to `'float32'`, `QuantLinearTC.FUSED_DECODE` and
    `RMSNormTC.USE_FUSED` to `False`.
    - Record, by the port's file:line, what each flag controls. If one of them governs how loaded weights are stored,
      leave that one as loaded and record it under Deviations.
    - Then, for each L of R2, ascending, take two blocks:
    - the first `linear_attention` layer and the first `full_attention` layer of the config;
    - block input x (1, L, X) fp32, seeded, as a leaf that requires grad; rotary tables from the model's own code;
      no cache;
    - in this process only, `tc.gated_delta_prefill` is replaced by a probe core. It runs the real op per chunk of
      C = 128, keeps the entry bank as R2 does, and returns the output through `tc.attach_vjp`, with the seven raw
      operands as inputs and the bank held by the VJP. The VJP raises if it is ever called. No backward runs.
    - Readings before the call, and after it with a sync: `peak` = `pool_used_high` - before, and `retained` =
      `pool_used_current` - before.
    - **Then release:** drop every reference, sync, `empty_cache()`, and take a reading.
    - **Skip a case** when its predicted peak exceeds `device_free - 1 GiB`. Record it as "skipped, predicted over",
      with the number.
    - **Record which attention code ran under grad,** by the port's file:line. If a block's output does not require
      grad, the graph is not live. Record it, with the first op on the path whose output does not require grad while
      an input does, and do not judge that case's bars. That op is a finding for GRM's training route.
  - **Formulas for B:** the seat writes `scripts/gdnc_m0_formulas.py`, which imports `scripts/gdnc_d1_tables.py`
    unchanged. It adds a no-adapter variant, with P(list) = sum(out) instead of sum(3 out + r), for Rblock, O, Bfull
    and D.
    - DeltaNet block: Rblock0 + O0 + S + other32 at C = 128.
    - Full block: Rblock0 + D0 + Mask.
  - **Probe C, the inventory,** after B in the same process. Take each `artifacts/gdnc_d1_f1/MEMORY.json` row of the
    package's size at rank 16: keep-all and layer replay, every length, route D and route A.
    - Reserve each component as one `tc.empty` tensor of its bytes, in lifetime order: LoRA16 state; then the row's
      held terms (State, Other Δ, the route's attention storage, Rest); then Work; then the Head90 allowance. The real
      weights stay loaded.
    - **No forced oversize.** Before each reservation, if `device_total - device_free` plus its bytes would exceed
      12 x 10^9, stop the row. Record that component as the first crossing, with the lower bound.
    - An allocation failure is a result: record it with the reading.
    - After each row, release as in B.
- **R4, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report. A prior-art citation at the code site is allowed.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):**
  - **Preflight (L01):** run `nvcc --version` for `/usr/local/cuda-12.6/bin/nvcc`, `python3 --version`,
    `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here at this order's commit. A failed re-location is reported, not a STOP.
  - **Census (L118):** `rg -n 'memory_stats|reset_memory_high'` over `tensor_cuda/`, `tests/` and `scripts/`, with the
    command, rc and hit count. A clash with an existing name is a STOP.
  - **Packages:** recompute the three sha256s in R3's table, and record GRM's archived files with their sha256s.
  - Receipt: `artifacts/gdnc_m0/P0.json`.
- **K1 (CPU builds):** each build gets its module sha256 and a sha256 map of `tensor_cuda/src`,
  `tensor_cuda/include` and `tensor_cuda/tensor_cuda` (L103).
  - Build **B** from a git archive of `9994ebc45`. That is production main; its installed module is `fc0970e9`.
  - Build **E** from a git archive of your tip state.
- **S1 (CPU suite):** per test ID, B against E.
  - **Scope:** `tensor_cuda/tests` and `tests`, with `CUDA_VISIBLE_DEVICES=99`, each run from its git archive.
  - **Bar:** 0 differences outside the new test files. Register those in `artifacts/gdnc_m0/EXPECTED_CHANGES.json`
    before the first E run.
- **T1 (CPU):** `tensor_cuda/tests/test_gdnc_m0_memory_stats.py`. With no device visible, each R1 function raises
  `RuntimeError` naming itself, and the next call raises the same way.
- **G-R1 (GPU, staged), the readout, on build E, with pooling on:**
  - every key is present and is an int, and `device_free <= device_total`;
  - allocate a 64 MiB tensor and sync: `pool_used_high >= 64 MiB` and `pool_used_high >= pool_used_current`;
  - drop it, sync, then `reset_memory_high()`: `pool_used_high == pool_used_current` and
    `pool_reserved_high == pool_reserved_current`.
- **S2 (GPU suite, staged), on build E:** `tensor_cuda/tests/test_gated_delta_step.py`, `test_dnpf1_prefill.py`,
  `test_dnpf1f3_refusals.py` and the new test file. Bar: 0 failures.
- **G0 (GPU, staged), a clean card.** At each line's first reading, `device_total - device_free` is at most
  1.5 x 10^9 bytes. Otherwise the line exits 3 and records the reading. The lead re-runs it once the card is clear.
- **A (GPU, staged), probe A,** every case:
  - **G-A1:** `|meas(a1) - other32| <= 0.05 x meas(a1)`, where other32 = 4[L(2 Hk Dk + H Dv + 2H) + 2H];
  - **G-A2:** `|meas(a2) - S| <= 0.05 x meas(a2)`, where S = 4 ceil(L / C) H Dk Dv;
  - **reported, no bar:** the forward's transient bytes in a3, and the a4 reservation.
- **B (GPU, staged), probe B,** every case that ran:
  - **G-B0:** the block output requires grad;
  - **G-B1 (one-sided):** `retained <= ` the case's no-adapter formula;
  - **G-B2:** after the release, `pool_used_current` is within 1 MiB of the reading before the case;
  - **reported:** `peak - retained` beside the design's `scratch` reserve. Every case with `retained` under
    0.8 x its formula gets a reconciliation row naming the formula terms the graph does not hold, with their bytes.
- **C (GPU, staged), probe C:**
  - **The prediction:** the row's `MEMORY.json` total for its route at rank 16, with the Weights cell replaced by the
    measured weights, plus the residual at the first reading. A row is predicted to fit when that is at most
    12 x 10^9 bytes.
  - **G-C1, every row predicted to fit:** every component is reserved, with no allocation failure, and the highest
    `device_total - device_free` reading of the row is at most 12 x 10^9 bytes.
  - **G-C2, every row predicted not to fit:** the first crossing component and its lower bound are recorded.
  - **The table:** measured peak beside the prediction, per row.
- **M (mutants, CPU, on verdict fixtures):** each is killed on its named row; see the table below.
- **K9:** write and scope audit. `git status --porcelain -uall --ignored` lists only the writable set, apart from the
  lead's dispatch logs under `logs/` and the retained scratch under `scratch/gdnc_d1/`, which are not yours.

## Mutants

Each is a patched copy of the verdict script under `$TMPDIR`, run on constructed fixtures. The verdict prints
`GDNC_M0_MUTANT <id>` on stderr when the mutated line runs. The product tree carries no mutant code.

| Mutant | Killing row |
|---|---|
| mV1: S uses floor(L / C) instead of ceil(L / C) | G-A2, the fixture at 0.8B, L = 386, C = 128 |
| mV2: the C prediction leaves out the residual | G-C1 prediction, a fixture whose residual moves the row over 12 x 10^9 |
| mV3: G-B2 compares against the reading after the load, not the one before the case | G-B2, a fixture with a 10 MiB leak |

## CPU and GPU lines

- **CPU (the seat runs them):** P0, K1, S1, T1, the mutants, and every host-side step of the GPU lines.
- **GPU (the seat stages, the lead runs):** G0, G-R1, S2, A, B and C.
  - Write each line as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout`, in
    `artifacts/gdnc_m0/GPU_LINES.json`.
  - **The lines:**
    - L1: G-R1 and S2;
    - L2: probe A, 24 processes;
    - L3, L4 and L5: probes B and C, one package each (`A4-gptq-128`, `M3H4-gptq`, `4B-A4-gptq-128`).
  - Each line has a step script that writes its receipt, and a verdict script the lead runs after.
  - **Reuse the house pattern:** `scripts/dnpf1_build.py`, `dnpf1_gpu_line.py`, `dnpf1_gpu_step.py`,
    `dnpf1_gpu_verdict.py` and `dnpf1_suite.py`. Copy each byte for byte into `scripts/gdnc_m0_*.py` first, then list
    every changed line (L08).
  - Dry-run each line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
  - The lead runs the lines in a Tensor block that GRM books. Budget all lines together at under 25 minutes of card.

## Mechanism & scope

- **Measures:** whether the design's memory model holds on the card:
  - the core's saved inputs and entry bank against the arithmetic;
  - one real block's live graph against the formula;
  - each `MEMORY.json` row on top of the real weights and the real residual, against 12 x 10^9 bytes.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** builds B and E from git archives; the readout; the three probes on the staged lines; GRM's archived
  port and loader, read-only; the verdict fixtures and mutants.
- **Does not cover:**
  - any chunked forward or backward kernel;
  - a real backward pass, an optimizer step or a tuning run;
  - the adapters in the real graph (their bytes are reserved in C, never measured in B);
  - bf16;
  - any default change;
  - promotion and install, which wait for the owner.
- **Operand census:** R2's 24 cases; R3's three packages, two blocks and six lengths; the `MEMORY.json` rows.
- **Baseline isolation:** builds B and E from git archives, each with its sha256. The live worktree is never built or
  imported. GRM's code is imported from its own git archive under `$TMPDIR`, never from GRM's working trees.
- **Required evidence:** under `artifacts/gdnc_m0/`:
  - the receipts of P0, K1, S1, T1, the mutants and K9;
  - `GPU_LINES.json` and the dry-run receipts;
  - the build records with module sha256s;
  - `EXPECTED_CHANGES.json`;
  - `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json`, as in the base pattern;
  - `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - any write in GRM's trees;
  - editing or weakening any existing assertion;
  - changing a default;
  - torch or transformers;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_m0/`:
1. P0, K1, S1 and T1 pass, and every mutant is killed.
2. Lines L1 to L5 are staged, and each dry run exits 78.
3. The verdict fixtures and proofs listed above are written.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line, edit `docs/` or `tensor_cuda/CHANGELOG.md`, or
touch GRM's trees.

**Time limit (a budget, not a rail):** report 4 hours after launch, even if gates are left. Each gate writes its own
receipt, so a later round resumes from them. Order of work if time is short: P0, R1, K1, T1, the L1 and L2 staging,
the L3 to L5 staging, S1, the mutants.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-m0`, at the commit that adds this order; its tree is production main `9994ebc45` plus the ENG-GDNC-D1
design files). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`, `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/bindings.cpp` and
  `tensor_cuda/tensor_cuda/__init__.py`: R1's two functions, at the places R1 names, only;
- new files `tensor_cuda/tests/test_gdnc_m0_*.py` and `scripts/gdnc_m0_*.py`, and the folder `artifacts/gdnc_m0/`;
- builds, exports, suite copies, GRM's archive and scratch under `$TMPDIR`, which the lead sets to
  `/mnt/ForgeRealm/tmp/gdnc_m0`.
  - If a write there is refused, use `scratch/gdnc_m0/` in the worktree and record it under Deviations.
  - Drop each tar once it is unpacked. It is under `$TMPDIR`, so that is allowed.

**Read-only:**
- everything else here, and every other worktree;
- GRM's fork repository: `git -C /mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem archive 293a0c0a`, written to a
  file under `$TMPDIR`; and the three packages in R3, which you hash and read through the loader, never copy;
- the production repository: read its pybind11 copy at
  `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`, as `scripts/dnpf1_build.py` does.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S1 only;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other file that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list).
  Check each file before opening it. Running them inside a suite is fine; never read, copy or edit them.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits. No network.
- **No torch and no transformers,** in any file or command. GRM's loader module may hold torch imports inside
  functions the probe never calls; record the functions the probe calls, and that none of them imports torch.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes, or under 60 for builds.
- **The machine is shared:** run one build or one suite at a time, builds at `-j 4` at most. Check that
  `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** at sealing, `/` had 257 GB free, the NVMe (`/mnt/ForgeRealm`) 268 GB and `/mnt/ForgeRealm/tmp` 30 GB.
  - Check `df -h / /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each build or export.
  - Stop building below 40 GB free on `/`, and stop exporting below 50 GB free on the NVMe or 5 GB on
    `/mnt/ForgeRealm/tmp`.
  - Keep `artifacts/gdnc_m0/` under 20 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Cite at the code site:
  - the stream-ordered allocator and its pool attributes: NVIDIA CUDA 11.2 (2020), `cudaMallocAsync` and
    `cudaMemPoolGetAttribute`;
  - for the design's memory terms: Chen et al., "Training Deep Nets with Sublinear Memory Cost" (2016), replay; Hu et
    al., "LoRA" (2021), adapters.
  - No network, so mark them "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: G-A1 and G-A2 `|meas - arith| <= 0.05 x meas`; G-B1 `retained <= formula`, one-sided;
  G-B2 within 1 MiB; G-C1 peak at most 12 x 10^9 bytes with no allocation failure; G0 at most 1.5 x 10^9 bytes; G-R1
  and T1 exact; S1 and S2 as stated.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the fixed numbers are the bars above, the 1 GiB skip margin, and the memory and disk floors).
- **L08:** the house scripts are copied byte for byte first, and every changed line is listed.
- **L09:** line 141 compares readings as Python ints, exactly, no mask. S1 and S2 compare the map from test ID to
  outcome taken from each run's pytest junit XML.
  - clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; logs are not compared.
  - per-run ids: pids and temp paths in junit and logs: excluded; null pair B vs B (the seat's first two S1 runs of
    build B, before any E run) -> pass (`artifacts/gdnc_m0/S1_NULL.json`).
- **L13:** S1 and S2: additions excluded = the new test files in `EXPECTED_CHANGES.json`; compared set = BASE's
  members only.
- **L14:** n/a (no gain gate).
- **L16:** the cheapest passes, and what excludes each:
  - a readout that returns the current value as the high one: G-R1's 64 MiB row after the drop;
  - a probe A that sizes its tensors from the formula and reports requested bytes: the measured values come from the
    pool counters (R2), and the verdict reads only those;
  - a probe B whose graph is not live, so it retains nothing: G-B0;
  - a probe C that never reaches the limit: G-C1 judges the highest device reading against 12 x 10^9, with the real
    weights loaded;
  - a fit verdict that drops the residual: mV2.
- **L19:** G-R1 checks that `pool_used_high` moved by at least the 64 MiB allocated.
- **L20:** the sizes, lengths, chunk lengths, blocks and packages are fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 4-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** seeded N(0, 1) draws at fixed shapes for the core and the block inputs; no exclusion needed.
- **L25:** every measured value is a device allocator counter; the arithmetic side is exact integer formulas.
- **L30:** GRM's packages are bound by the sha256 of their `MANIFEST.sha256` files (R3); GRM's code by commit
  `293a0c0a`, the port file's sha256 in R3, and the sha256 of each archived file the probe imports (P0).
- **L32:** sizing: per case on the card, at every length of GRM's range (386 to 2,400) and at 6,000; the worst case
  over the consumer's range is GRM's 2,400. No bounded buffer.
- **L41:** mutant markers, as stated.
- **L44:** every number in the report comes from a receipt line or a formula named next to it.
- **L47:** the expected values name their receipts: `artifacts/gdnc_d1_f1/MEMORY.json` and `M1.json` at `83218b06c`.
- **L48:** each staged line runs in its dry run exactly as written (same script, same argv, a plain subprocess from the
  worktree root) with `FORGE_GPU_DRY_RUN=1`. The post-device steps (readings, formulas, verdict) are driven on
  constructed returns of every case class: the smallest and largest R2 case, a B case run and one skipped, a C row
  that fits, one that crosses and one with an allocation failure. Receipt list `artifacts/gdnc_m0/VERDICT_FIXTURES.json`,
  with a terminal label per step. Each line's exit status is its job's.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a file in "Do not open";
  - any need to run GPU work;
  - a name clash in P0's census;
  - a package sha256 that differs from R3's table.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, GRM's archives and package hashes, and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only, under 50 MB each.
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min 120 >= its run, 3 x the CPU-side time of the same steps (basis: `HOST_PROOF.json`),
    plus the package load (4B about 35 s on the card, GRM's room record); retry on rc 75 (lease busy) only: the same
    argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line, for every case and row, prepared on the CPU build E up to the device
    call -> `artifacts/gdnc_m0/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_m0/LEASE_SIDE.json`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles for the new names: none exist (P0 census). Edited product files: the four R1 places only.
- **L103:** the build records carry the three tree maps.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L114 GPU:** no RLIMIT_AS; lead scope MemoryMax=8G; peak host bytes under 6 GB per line (the 4B package is 3.2 GB
  on disk), measured on the CPU side for each line and recorded in `HOST_PROOF.json`.
- **L117:** no trained operands: no backward runs. The VJP that probe B attaches raises if called.
- **L118:** the P0 census.
- **L121:** n/a (no exclusion rests on a ratio).
- **L124:** timing assertions: the seat runs `rg -n 'wait_for|elapsed|perf_counter|monotonic|sleep\(' tensor_cuda/tests tests`
  in P0 and records the count and lines; BASE load recorded at each suite start; niceness 19 for S1 and 0 for S2;
  rule re-run 3 per class (a test that fails on one arm only is re-run alone up to 3 times on that arm and matches if
  a re-run passes), lanes S1 and S2, the GPU lane included.
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_m0/REPORT.md`.
- **L128:** n/a (no arm-swapping runner: each build runs from its own git archive under `$TMPDIR`).
- **L164:** floors guard builds, suites and exports (jobs over 1 GB, writes over 5 GB); on miss: wait 10 min in
  60-second steps, then STOP.
- **L165:** measured by L3 to L5 (residual = `device_total - device_free - pool_reserved_current - weights` at every
  reading, R3) before ruling; the fit lines stay arithmetic until those lines run, and the report labels them so.
- **L170:** n/a (no timed lines).
- **L183:** n/a (no speed bar).
- **L189:** the suites run from clean git archives.
- **L190:** B and E run in the same lane, back to back.
- **L05:** n/a (no fix is registered; a miss is attributed by the split this order measures: the core in probe A, one
  block's graph in probe B, the rest of the row in probe C, each against its own formula term).
- **L105:** G-A1 and G-A2 two-sided vs the arithmetic, reference the arithmetic formula; formula
  `|meas - arith| <= 0.05 x meas` (two-sided: the formula is the model under test, so a miss either way falsifies it).
  G-B1 one-sided vs the no-adapter formula, reference the formula; formula `retained <= formula` (the formula is a
  reserve: less is allowed, and below 0.8 x it is reconciled). G-C1 one-sided vs 12 x 10^9 bytes.
- **L146:** calibrated in `artifacts/gdnc_m0/gpu/L1/G_R1.json`, G-R1, which runs in L1 before any probe line (null
  moves `pool_used_high - pool_used_current` and `pool_reserved_high - pool_reserved_current` after the drop and reset
  vs bar 0 exactly; aligned: a 64 MiB allocation reads `pool_used_high` >= 67,108,864 bytes).
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_M0.md`,
  0 hits.
- **ID reuse:** `gdnc_m0` and `ENG-GDNC-M0` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the mutant table;
- the build module sha256s;
- the GPU lines staged, with their dry-run rc and card budget;
- GRM's archived commits and file sha256s, and the loader functions the probe calls;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
