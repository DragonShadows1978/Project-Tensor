# ORDER ENG-GDNC-B1: the chunked Gated DeltaNet training op, forward and backward

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. The build step of ENG-GDNC, from its design
(`artifacts/gdnc_d1_f1/DESIGN.md`) and its card memory measurement (`artifacts/gdnc_m0/gpu_run1/`).

## Why

- **The DeltaNet layers cannot be trained on our engine today.** Under grad, the port's per-token loop keeps every
  token's state. ARMA-CENSUS1 counted 87.9 GiB at 1,000 tokens on the 0.8B (`3bb987854`, `CENSUS.md:62-71`).
  `gated_delta_step` and `gated_delta_prefill` are inference only.
- **The design** (ENG-GDNC-D1-F1, `83218b06c`) gives the chunked forward, the analytic chunked backward, the launch
  plan and the tolerances. Its float64 reference `tensor_cuda/tests/gdnc_reference.py` agrees with the recurrence:
  rel 1e-10 forward and 1e-9 backward (G1), and with finite differences (G1d, G1e).
- **The card measurement** (ENG-GDNC-M0, run 1, `8a1bc85fe`, ledger `8d1bca01c`):
  - The DeltaNet block retains 0.963 of the design's formula on the 0.8B at every length. The core's saved inputs and
    entry bank are within 5 % of the arithmetic.
  - With layer replay at 2,400 tokens, the 0.8B's whole row peaks at 5.24 GB on dense attention, under 12 x 10^9
    bytes. The dense block's measured excess over its formula is 9.8 MB there.
- **GRM** (mail `20261231-010357`): it tunes the 0.8B, and it trains through dense attention.
- **What stays the owner's:** the engine install, and the start of a real tuning run.

## The work (lead rulings)

- **R1, the op.** Add `gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)`. It returns `out`.
  - **Operands:** as `gated_delta_prefill`, fp32:
    - q and k (B, L, Hk, Dk);
    - v (B, L, H, Dv);
    - a and b (B, L, H);
    - A_neg and dt_bias, H elements each.
    - There is no state operand. Every training row starts from a zero state (GRM, mail `20261230-022929`).
  - **Result:** `out` (B, L, H, Dv), fp32. Row t is the readout after token t, as in `gated_delta_prefill`.
  - **Forward:** the design's "Chunked forward", the gated WY form with the unit lower triangular solve. C = 128 is
    a compile-time constant. A build with `-DGDNC_CHUNK=64` gives C = 64, the design's build comparison. All
    accumulation is fp32, with no reduced-mantissa matrix modes.
  - **Under grad:** when any of q, k, v, a or b requires grad, the op records one node through `tc.attach_vjp`
    (`tensor_cuda/src/bindings.cpp:2765`).
    - **Saved:** references to the seven raw operands, plus the entry bank of ceil(L / C) states
      (B, H, Dk, Dv) written by the forward. Nothing else.
    - **The VJP** calls the backward kernel, the design's "Analytic chunked backward". It replays each chunk from its
      stored entry, in reverse chunk order. dX is carried through every boundary, and the first entry's adjoint is
      discarded. It returns gradients for q, k, v, a and b.
  - **Frozen operands:** A_neg and dt_bias get no gradient. If either requires grad, the op raises.
  - **Without grad:** the forward runs, and no bank is kept past the call.
  - **Refusals,** each a `RuntimeError` naming the op, raised before any launch:
    - a dtype other than fp32; a host operand;
    - operands on different CUDA devices, by ENG-DNPF1-F4's rule;
    - wrong ranks; extents that disagree;
    - L = 0; H not a multiple of Hk;
    - Dk or Dv above 256; B or H above 65,535.
    - Every G1 shape below must be accepted.
  - **Launch plan:** as the design's "The kernels" proposes. Report each kernel's registers, spills and shared bytes
    from the compiler's resource output. No bar on them.
  - **Where:**
    - kernels and launchers next to `gated_delta_prefill` (`tensor_cuda/src/kernels.cu:9844`);
    - declarations next to `tensor_cuda/include/tc/core.h:523`;
    - bindings next to `tensor_cuda/src/bindings.cpp:2415`;
    - the Python wrapper next to `tensor_cuda/tensor_cuda/__init__.py:1208`, with a one-line docstring, and its
      `__all__` entry.
- **R2, the existing ops stay as they are.** `gated_delta_step` and `gated_delta_prefill` give bitwise build B's
  results on every G7 row. The new kernels may call `gated_delta_token` (`kernels.cu:9683`) only if G7 still holds.
- **R3, a side item, report only: where the dense block's excess comes from.** M0 measured the full-attention block
  on the dense route 0.5 to 1.4 % over its formula.
  - Census on the CPU, by source, the tensors that route keeps under grad: GRM's port at
    `core/qwen35_tc.py:406-410` in GRM's archive under `/mnt/ForgeRealm/tmp/gdnc_m0/grm` (commit `293a0c0a`), and
    the engine's composed attention it calls.
  - Name each tensor the design's D and Rblock formulas leave out, with its bytes at 386 and 2,400 tokens on the
    0.8B. Compare the sum with M0's measured excess (`artifacts/gdnc_m0/gpu_run1/L3/VERDICT.json`).
  - No card, no bar.
- **R4, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report. A prior-art citation at the code site is allowed (below).

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt. Error metric, from the design: max absolute difference over
the whole tensor, divided by max(max absolute reference, 1e-30), with no mask. The reference is the float64 rule in
`gdnc_reference.py`, fed the device's fp32 operands widened to float64.

- **P0 (CPU):**
  - **Preflight (L01):** run `nvcc --version` for `/usr/local/cuda-12.6/bin/nvcc`, `python3 --version`,
    `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here at this order's commit.
  - **Census (L118):** `rg -n 'gated_delta_chunked'` over `tensor_cuda/`, `tests/` and `scripts/` (0 hits expected);
    and every reader of `gated_delta_step`, `gated_delta_prefill` and `attach_vjp` in those folders, with the
    command, rc and hit count.
  - Receipt: `artifacts/gdnc_b1/P0.json`.
- **K1 (CPU builds):** each build gets its module sha256 and a sha256 map of `tensor_cuda/src`,
  `tensor_cuda/include` and `tensor_cuda/tensor_cuda` (L103).
  - **B** from a git archive of `8a1bc85fe` (ENG-GDNC-M0's tip: production main plus the memory readout).
  - **E** from a git archive of your tip state. **E64** is the same tree with `-DGDNC_CHUNK=64`.
  - **M**, the mutant module, with `-DGDNC_MUTANTS` (below).
- **T1 (CPU):** `tensor_cuda/tests/test_gdnc_b1_refusals.py`. With no device visible, each refusal of R1 that needs
  no device raises the named `RuntimeError`.
- **G1 (GPU, staged), forward accuracy, builds E and E64:** `out` error at most 3e-4 on every row.
  - **Shapes (B, H, Hk, Dk, Dv):** (1, 2, 1, 8, 4), (1, 2, 2, 8, 8), (2, 4, 2, 16, 8), and the two F0 shapes
    (1, 16, 16, 128, 128), the 0.8B, and (1, 32, 16, 128, 128), the 4B.
  - **Lengths:** 1, 2, 7, 16, 17, 33, 64, 65, C - 1, C, C + 1 and 2C + 1 at each build's C, on every shape. Then
    386, 600, 1,000, 1,601, 2,400 and 6,000 on the two F0 shapes.
  - **Seeds:** 0 to 4 up to 2C + 1; 0 and 1 from 386 on. Draws as `gdnc_reference.py`'s G1 makes them.
- **G2 (GPU, staged), backward accuracy, builds E and E64,** on G1's rows, with a seeded N(0, 1) `d_out`:
  - error at most 1e-3 for dq, dk and dv, and at most 2e-3 for da and db;
  - every gradient finite;
  - at L = 1, da exactly 0 in every entry, as the decay multiplies a zero state;
  - every other gradient on every row, and da on every row with L > 1, not all zero.
- **G3 (GPU, staged), the saved set and the workspace,** build E, the two F0 shapes, L = 386, 2,400 and 6,000.
  Use `tc.memory_stats()` and `tc.reset_memory_high()`, after `set_alloc_pooling(True)`.
  - **retained** = `pool_used_current` after the forward under grad, minus the reading before.
    Bar: `retained <= 1.05 x (S + other32 + out bytes)`, where S = 4 ceil(L / C) H Dk Dv and other32 is the
    design's.
  - **backward peak** = `pool_used_high` during the backward, minus the reading before it. Bar:
    `backward peak <= 1.05 x (gdnc + 5 gradient outputs)`, from the design's "Backward working budgets" at C = 128.
  - After both, release every reference, sync, `empty_cache()`; `pool_used_current` within 1 MiB of the first
    reading.
- **G4 (GPU, staged), autograd.** On the 0.8B shape at L = 33 and 386, build E:
  - Make q, k, v, a and b leaves that require grad. Call `tc.gated_delta_chunked`, then `sum(out x W)` with a seeded
    W, then the engine's backward. The leaves' `.grad` are bitwise the VJP's direct return for `d_out` = W.
  - A_neg or dt_bias requiring grad raises.
  - Without grad, no node is recorded and nothing is retained after the call (G3's reading rule).
- **G7 (GPU, staged), the existing ops unchanged,** B against E. `gated_delta_step` at L = 1 and
  `gated_delta_prefill` at L = 1, 33 and 512, on the 0.8B and 4B shapes, zero and seeded states. `out` and
  `new_state` are bitwise equal.
- **P5 (GPU, staged), speed, reported with no bar.** Forward plus backward per layer, on the 0.8B shape at L = 386
  and 2,400, build E.
  - **Protocol:** nice 0; a 2-second clock warm-up; 3 warm-up calls, then 11 timed calls, each ended by a device
    sync; the median.
  - Time only when the 1-minute load is under 18. Otherwise record "not timed" with the load.
- **S1 (CPU suite):** per test ID, B against E.
  - **Scope:** `tensor_cuda/tests` and `tests`, with `CUDA_VISIBLE_DEVICES=99`, each from its git archive.
  - **Bar:** 0 differences outside the new test files. Register those, and every file the diff from `8a1bc85fe`
    adds, in `artifacts/gdnc_b1/EXPECTED_CHANGES.json` before the first E run.
- **S2 (GPU suite, staged), build E:** `tensor_cuda/tests/test_gated_delta_step.py`, `test_dnpf1_prefill.py`,
  `test_dnpf1f3_refusals.py`, `test_gdnc_m0_memory_stats.py` and the new test files. Bar: 0 failures.
- **M (mutants):** every mutant is killed by its named row, with the marker showing that row ran the mutated line.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs
  under `logs/`, the retained scratch under `scratch/gdnc_d1/`, `artifacts/gdnc_d1_f1/G1.json`, and the held-back
  `*.log` files under `artifacts/gdnc_m0/gpu_run1/`.

## Mutants

- **How they are made:** `scripts/gdnc_b1_mutate.py` patches a scratch copy of the E archive. The product tree
  carries no mutant code.
- **The device mutants** go into module M, compiled with `-DGDNC_MUTANTS`. `GDNC_MUTANT=<id>` selects one at run
  time.
  - The host launcher prints `GDNC_MUTANT_LINE <id>` on stderr when it launches a mutated kernel.
  - With the variable unset, M's G1 and G2 results equal E's. A row shows it.

| Mutant | Killing row |
|---|---|
| mK1: F keeps the diagonal (lower, not strictly lower) | G1, (1, 2, 2, 8, 8), L = 2, seed 0 |
| mK2: the backward drops dX at chunk boundaries | G2, 0.8B shape, L = C + 1, dq |
| mK3: the key head of value head h is `h % Hk` | G1, 4B shape, L = 1 |
| mK4: db leaves out the factor β(1 - β) | G2, (1, 2, 1, 8, 4), L = 7, db |
| mK5: the backward solve uses M instead of its transpose | G2, (1, 2, 2, 8, 8), L = 7, dv |
| mK6: the bank stores each chunk's exit state as its entry | G2, 0.8B shape, L = 2C + 1, dk |

## CPU and GPU lines

- **CPU (the seat runs them):** P0, K1, T1, S1, R3, and the mutant build.
- **GPU (the seat stages, the lead runs):** G1, G2, G3, G4, G7, P5, S2 and the mutant rows.
  - Write each line as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout`, in
    `artifacts/gdnc_b1/GPU_LINES.json`. Set each `--min` to 3 x the CPU-side time of its steps, rounded up to 30 s,
    and at least 120 s. Set each inner timeout to `--min` - 10 s. Split any line that needs more than 480 s.
  - Each line has a step script that writes its receipt, and a verdict script the lead runs after.
  - **Reuse the house pattern:** `scripts/dnpf1_build.py`, `dnpf1_gpu_line.py`, `dnpf1_gpu_step.py`,
    `dnpf1_gpu_verdict.py`, `dnpf1_mutate.py` and `dnpf1_suite.py`, and `scripts/gdnc_m0_core.py` for the memory
    readings. Copy each byte for byte into `scripts/gdnc_b1_*.py` first, then list every changed line (L08).
  - **The float64 references** for G1 and G2 are computed on the CPU by the line's host side, or before it, from
    the same seeded draws. They are never computed from device output.
  - Dry-run each line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
  - Budget all lines together at under 40 minutes of card. The lead runs them in a block that GRM books.

## Mechanism & scope

- **Measures:**
  - whether the chunked op's forward and gradients match the float64 rule within the design's tolerances, at both
    chunk lengths, at GRM's lengths;
  - whether it saves only the raw inputs and the entry bank, and whether its backward stays inside the design's
    workspace;
  - whether it plugs into the engine's autograd;
  - whether the existing gated-delta ops are unchanged.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** builds B, E, E64 and M from git archives; the CPU rows and suite; the staged GPU lines; the source
  census of R3.
- **Does not cover:**
  - GRM's training route: the port's wiring, layer replay, LoRA, the optimizer and the loss;
  - a tuning run, or any quality number;
  - gradients for A_neg, dt_bias or an initial state;
  - bf16;
  - any default change;
  - promotion and install, which wait for the owner.
- **Operand census:** P0's census; G1's shapes, lengths and seeds.
- **Baseline isolation:** builds B, E, E64 and M from git archives, each with its sha256. The live worktree is never
  built or imported.
- **Required evidence:** under `artifacts/gdnc_b1/`:
  - the receipts of P0, K1, T1, S1, R3 and K9;
  - `GPU_LINES.json` and the dry-run receipts;
  - the mutant table with killing rows;
  - the build records with module sha256s and the compiler resource output;
  - `EXPECTED_CHANGES.json`;
  - `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json`, as in the base pattern;
  - `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - any write in GRM's trees or archive;
  - editing or weakening any existing assertion;
  - changing a default;
  - torch or transformers;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_b1/`:
1. P0, K1, T1 and S1 pass.
2. Every GPU line is staged, and its dry run exits 78.
3. The verdict fixtures and proofs listed above are written, and R3's census is reported.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line, edit `docs/` or `tensor_cuda/CHANGELOG.md`, or
touch GRM's trees.

**Time limit (a budget, not a rail):** report 6 hours after launch, even if gates are left. Each gate writes its own
receipt, so a later round resumes from them. Order of work if time is short: P0, R1's forward, K1, the G1 staging,
R1's backward, the G2 staging, G4 and G7 staging, G3, T1, S1, the mutants, P5, R3.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-b1`, at the commit that adds this order; its parent is ENG-GDNC-M0's tip `8a1bc85fe`). Edits and builds
are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`, `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/bindings.cpp` and
  `tensor_cuda/tensor_cuda/__init__.py`: the new op, at the places R1 names, only;
- new files `tensor_cuda/tests/test_gdnc_b1_*.py` and `scripts/gdnc_b1_*.py`, and the folder `artifacts/gdnc_b1/`;
- builds, exports, suite copies, references and scratch under `$TMPDIR`, which the lead sets to
  `/mnt/ForgeRealm/tmp/gdnc_b1`.
  - If a write there is refused, use `scratch/gdnc_b1/` in the worktree and record it under Deviations.
  - Drop each tar once it is unpacked. It is under `$TMPDIR`, so that is allowed.

**Read-only:**
- everything else here, and every other worktree;
- GRM's archive under `/mnt/ForgeRealm/tmp/gdnc_m0/grm` (commit `293a0c0a`), for R3 only;
- the production repository: read its pybind11 copy at
  `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`, as `scripts/dnpf1_build.py` does.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1630 to 1655, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S1 only;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree or in GRM's archive that
  `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list). Check each code file
  before opening it; never read, copy or edit one.
- **Scope of this rule:** it covers what you read into your own context: printing, paging, searching with shown
  matches, or editing a file. Programs you run may read any file in their read set, data and receipts included,
  as long as they never print that file's contents to your context. Hashing a file is allowed.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits. No network.
- **No torch and no transformers,** in any file or command. NumPy and the standard library only on the host side.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes, or under 60 for builds.
- **The machine is shared:** run one build or one suite at a time, builds at `-j 4` at most. Check that
  `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** at sealing, `/` had 256 GB free, the NVMe (`/mnt/ForgeRealm`) 266 GB and `/mnt/ForgeRealm/tmp` 28 GB.
  - Check `df -h / /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each build or export.
  - Stop building below 40 GB free on `/`; stop exporting below 50 GB free on the NVMe or 5 GB on
    `/mnt/ForgeRealm/tmp`.
  - Keep `artifacts/gdnc_b1/` under 30 MB. Keep reference arrays under `$TMPDIR`, under 8 GB in all.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Cite at the code site:
  - Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule" (2024), the recurrence;
  - Yang et al., "Parallelizing Linear Transformers with the Delta Rule over Sequence Length" (2024), the WY form
    and chunking;
  - flash-linear-attention (2024), the chunked precedent, by name only. Never copy code from it or any outside
    library.
  - ENG-GDNC-D1 and D1-F1 (2026), this repo, the equations and the reverse pass.
  - No network, so mark them "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: G1 out error <= 3e-4; G2 dq, dk, dv <= 1e-3 and da, db <= 2e-3; G2 structural zero
  exactly 0; G3 retained <= 1.05 x (S + other32 + out) and backward peak <= 1.05 x (gdnc + gradients), release within
  1 MiB; G4 and G7 bitwise; S1 and S2 as stated. Each one-sided.
- **L04:** n/a (no builder rungs; the C = 64 build is a comparison build, not a fallback).
- **L06:** n/a (the fixed numbers are the design's tolerances, the 1.05 factor, and the memory and disk floors).
- **L08:** the house scripts are copied byte for byte first, and every changed line is listed.
- **L09:** G4 compares `numpy.ndarray.tobytes()` of the leaves' gradients with the VJP's direct return, no mask; G7
  compares `tobytes()` of `out` and `new_state`, no mask; G1 and G2 use the design's error metric over the whole
  tensor, no mask; G3 compares allocator readings as ints, no mask; S1 and S2 compare the map from test ID to
  outcome from each run's pytest junit XML.
  - clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; P5's timing receipts are not compared;
    logs are not compared.
  - per-run ids: pids and temp paths in junit and logs: excluded; null pair B vs B (the seat's first two S1 runs of
    build B, before any E run) -> pass (`artifacts/gdnc_b1/S1_NULL.json`).
- **L13:** G7: additions excluded = none (existing ops only); compared set = whole set. S1 and S2: additions excluded
  = the files in `EXPECTED_CHANGES.json`; compared set = BASE's members only.
- **L14:** n/a (no gain gate; P5 is reported only).
- **L16:** the cheapest passes, and what excludes each:
  - an op that runs `gated_delta_prefill` forward and a composed per-token backward: G3's retained bar (it would
    keep per-token states) and its workspace bar;
  - a backward that returns zeros for a or b: G2's not-all-zero rule on every row with L > 1, and mK4;
  - a forward exact only at L <= C: G1's rows at C + 1, 2C + 1 and up to 6,000, and mK2/mK6 on the backward;
  - an op that keeps the bank but not the raw inputs (recomputing from a copy): G3's retained bar counts only
    references, and G4's bitwise rule pins the gradients.
- **L19:** G2's finite and not-all-zero rule, and the structural zero of da at L = 1.
- **L20:** shapes, lengths, chunk lengths and seeds fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 6-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** seeded draws as the reference's G1 makes them, inside every R1 limit; no exclusion needed.
- **L25:** G1 and G2 compare device fp32 with a float64 NumPy reference on the host fed the same fp32 operands; no
  host BLAS result enters the device side; G4 and G7 compare device with device.
- **L30:** n/a (no outside file is bound by hash; builds are bound by their module sha256s).
- **L32:** sizing: G3 at the F0 shapes and L = 386, 2,400 and 6,000; the worst case over GRM's range is 2,400, with
  6,000 beside it. The bank's size is its design formula, checked in G3.
- **L41:** mutant markers, as stated.
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: the design's tolerances in `artifacts/gdnc_d1_f1/DESIGN.md`
  ("Tolerances for the build"); M0's measurements at `8a1bc85fe`.
- **L48:** each staged line runs in its dry run exactly as written (same script, same argv, a plain subprocess from the
  worktree root) with `FORGE_GPU_DRY_RUN=1`. The post-device steps (readback, references, comparators, verdict) are
  driven on constructed returns of the smallest shape (1, 2, 1, 8, 4) at L = 1 and the 4B shape at L = 6,000; receipt
  list `artifacts/gdnc_b1/VERDICT_FIXTURES.json`, with a terminal label per step. Each line's exit status is its
  job's.
- **L55 layouts:** cross-layout bar n/a (one layout, row-major contiguous, as `gated_delta_prefill`); within-layout
  bytes G4 by construction (the leaves' `.grad` are the VJP's own arrays passed through the engine's accumulation of
  a single contribution); forward and loss bytes: the forward as G1, loss `sum(out x W)`; mutant mK2.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a closed code file into your context;
  - any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, GRM's archive for R3, and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only.
- **L74:** filter risk files not opened: as listed in "Do not open", with its scope. A SHIM-DONE exit=69 moves the
  order to a Claude seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min >= 3 x the CPU-side time of the same steps, rounded up to 30 s (basis:
    `HOST_PROOF.json`); retry on rc 75 (lease busy) only: the same argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line x every G1 geometry prepared on the CPU build E up to the device call
    -> `artifacts/gdnc_b1/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_b1/LEASE_SIDE.json`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles for `gated_delta_step`, `gated_delta_prefill` and `attach_vjp`: from P0's census. Treatment: product
  files are edited only as R1 allows; tests run unchanged in S1 and S2; harness files are untouched.
- **L103:** the build records carry the three tree maps.
- **L105:** G1 and G2 one-sided against the float64 reference; formula `err(device) <= bar`. G3 one-sided against the
  design's formulas; formula `measured <= 1.05 x formula`.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L114 GPU:** no RLIMIT_AS; lead scope MemoryMax=8G; peak host bytes under 6 GB per line (the float64 references at
  6,000 tokens on the 4B shape), measured on the CPU side for each line and recorded in `HOST_PROOF.json`.
- **L117:** trained operands: q, k, v, a and b, as GRM named (mail `20261230-022929`); A_neg and dt_bias are frozen
  and refused if they require grad; no initial state.
- **L118:** the P0 census.
- **L121:** n/a (no exclusion rests on a ratio).
- **L124:** timing assertions: the seat runs `rg -n 'wait_for|elapsed|perf_counter|monotonic|sleep\(' tensor_cuda/tests tests`
  in P0 and records the count and lines; BASE load recorded at each suite start; niceness 19 for S1 and 0 for S2;
  rule re-run 3 per class (a test that fails on one arm only is re-run alone up to 3 times on that arm and matches if
  a re-run passes), lanes S1 and S2, the GPU lane included.
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_b1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner: each build runs from its own git archive under `$TMPDIR`).
- **L146:** n/a (no new readout; the memory readout is calibrated by ENG-GDNC-M0's G-R1, run 1 PASS at `8a1bc85fe`).
- **L164:** floors guard builds, suites and exports (jobs over 1 GB, writes over 5 GB); on miss: wait 10 min in
  60-second steps, then STOP.
- **L165:** measured by G3 (residual not needed: G3 reads the engine pool's own counters around the op) before ruling;
  the whole-row fit stays M0's measurement.
- **L170:** quiet gate = before each P5 line, a 1-minute load under 18, waiting up to 5 minutes in 30-second steps;
  recorded: the load at start and end; a line that cannot meet it records "not timed" and is carried, never dropped.
- **L183:** n/a (no speed bar; P5 is reported only).
- **L189:** the suites run from clean git archives.
- **L190:** B and E run in the same lane, back to back.
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_B1.md`,
  0 hits.
- **L92:** n/a (no finite-difference gate in this order; the design's finite-difference checks ran on the float64
  reference in ENG-GDNC-D1-F1, `artifacts/gdnc_d1_f1/G1.json`).
- **L145:** n/a (no finite-difference gate in this order, as L92).
- **ID reuse:** `gdnc_b1` and `ENG-GDNC-B1` are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the mutant table;
- the build module sha256s and each kernel's resource use;
- the GPU lines staged, with their dry-run rc and card budget;
- R3's census table;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
