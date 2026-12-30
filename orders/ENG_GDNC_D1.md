# ORDER ENG-GDNC-D1: design of a chunked Gated DeltaNet forward and backward, with its float64 reference and memory measured first

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"** (ARMA-CENSUS1 gap 1, "engine, large: chunked
DeltaNet forward and backward"). This order is a design: no kernel, no card.

## Why

- **ARMA-CENSUS1** (receipts on branch `arma-census`, commit `3bb987854`, `artifacts/arma_census1/CENSUS.md` and
  `REPORT.md` in worktree `tensor_fork_apa_wt_armacensus`) found:
  - GRM's port runs the DeltaNet prompt pass as a per-token loop (`core/qwen35_tc.py:275-285`). Under autograd it
    keeps 5 state-sized tensors per token and layer: 87.9 GiB at 1,000 tokens and 527 GiB at 6,000 on the 0.8B. Nothing
    trains until a chunked forward with a matching backward exists.
  - The engine's fused DeltaNet ops are inference only.
- **The lead's plan page to SC** said that saving only each chunk's entry state brings the DeltaNet term "well under
  1 GiB". That was arithmetic, not measured, and it covered one term on one size.
- **SC, 12-30** (mail `20261230-022555`): go now on the design, no card; the build follows ENG-DNPF1. Four points:
  1. **Both sizes.** "State what the backward needs in memory for each at 1,000 and 6,000 tokens. If the 4B does not
     fit in 12 GB, say it plainly."
  2. **The cheapest check first.** "Make it the first thing measured, before the full kernel is written."
  3. **Tolerances sealed before the first run,** with the float64 reference and the finite-difference step written
     down.
  4. **Train and serve differ:** name with GRM which number on the serving route decides that a tuned model is
     better. The lead is asking GRM; the lead adds GRM's answer to the design at filing.
- **The owner, 12-29:** no torch, no transformers, no outside trainer. Our engine only. Gradients are checked against
  float64 NumPy and finite differences.

## The work (lead rulings)

- **R1, the float64 reference** in a new file `tensor_cuda/tests/gdnc_reference.py`, NumPy only:
  - `recurrent_forward(q, k, v, a, b, A_neg, dt_bias, state0)` -> `(out, state)`: the engine step's math, token by
    token: the l2norm of q and k with SUM + 1e-6 inside the root, q scaled by 1/sqrt(Dk), `alpha =
    exp(A_neg * softplus(a + dt_bias))`, `beta = sigmoid(b)`, decay first, then the delta correction, then the readout
    (the device routine `gated_delta_token`, `tensor_cuda/src/kernels.cu:9647-9693`; the existing float64 rule
    `tensor_cuda/tests/dnpf1_reference.py:28-44`). Value head h reads key head h / (H / Hk).
  - `recurrent_backward(...)`: the hand-derived backward of `recurrent_forward` through time, for a loss whose
    gradients `d_out` and `d_state` are given. It returns gradients for q, k, v, a, b, A_neg, dt_bias and state0.
  - `chunked_forward(..., C)` and `chunked_backward(..., C)`: the chunked form with chunk length C. Inside a chunk the
    outputs come from the chunk entry state and matrix products over the chunk's tokens (the WY or UT form of the
    delta rule with the gates); between chunks only the state passes. The backward keeps only each chunk's entry
    state from the forward and recomputes everything else inside the chunk. `chunked_*` never calls `recurrent_*`.
  - Shapes as the engine: q, k (B, L, Hk, Dk); v (B, L, H, Dv); a, b (B, L, H); A_neg, dt_bias (H,); state
    (B, H, Dk, Dv). L need not be a multiple of C.
- **R2, the tests** in a new file `tensor_cuda/tests/test_gdnc_reference.py`, CPU only, which assert the G1 bars below.
- **R3, the memory measurement (M1),** in `scripts/gdnc_d1_memory.py`: one DeltaNet layer of each size at 1,000 and
  6,000 tokens, B = 1, run through `chunked_forward` with the backward's saved set kept. Record:
  - the bytes of every array the forward keeps for `chunked_backward` (the sum of `nbytes`), in float64 as run and in
    float32 (half of it, the kernel's dtype);
  - the `tracemalloc` peak of the forward and of the backward;
  - for C = 64 and for the chunk length the design picks.
- **R4, the engine census (M2).** For each engine op that GRM's port uses on a training forward (the port's call
  sites and ARMA-CENSUS1's G1 rows), record what its backward keeps, with file:line in `tensor_cuda/src/ops.cpp`,
  `tensor_cuda/src/autograd.cpp` or `tensor_cuda/tensor_cuda/functional.py`. Include both attention routes under grad
  that the census names: the dense composed route (`functional.py:301-` `scaled_dot_product_attention`) and
  `apa_selective_train`. Receipt `artifacts/gdnc_d1/M2_SAVED.json` (op, file:line, saved tensors, bytes formula).
- **R5, the design** in `artifacts/gdnc_d1/DESIGN.md`, plain words, with these sections in this order:
  1. **The math:** forward recurrence (as R1), the chunked forward, the chunked backward, written out, with what is
     saved and what is recomputed.
  2. **The kernels:** the launches for the forward and the backward, their grids, register and shared-memory budget
     on sm_89, the chunk length chosen and why, fp32 accumulation. The per-token routine of ENG-DNPF1
     (`gated_delta_token`) is the forward's per-token reference.
  3. **Memory, both sizes** (SC point 1): one table per size, rows 1,000 and 6,000 tokens, built from
     `artifacts/gdnc_d1/MEMORY.json`. Columns, each cell a number in GiB with its label "measured (receipt)" or
     "arithmetic (formula)":
     - weights on the card: the 0.8B package `M3H4-gptq`, and the 4B 4-bit package at 2.7 GB in play (GRM's measured
       line, quoted in the lead's page; cite it as "GRM, mail 20261230-011252");
     - LoRA adapters with their gradients and AdamW state, adapters on every linear projection, at rank 16 and rank
       64 (labelled: an assumption until GRM names them);
     - DeltaNet saved state (from M1);
     - DeltaNet other saved activations (from M1 and M2);
     - full-attention layers under grad, for each route in R4;
     - the rest of each layer's saved activations (M2);
     - working memory of the backward for one layer at a time.
     - Each table appears twice: keeping every layer's saved set, and with each layer's forward recomputed in the
       backward (only layer inputs kept).
     - Under each table, one plain line per row: "fits in 12 GB", "does not fit in 12 GB", or "fits in 12 GB only
       with X", each followed by "(arithmetic, to be measured)" unless every term in the row is measured. If the 4B
       does not fit, the line says so in those words.
     - The worst case over the consumer's range: the longest of 6,000 tokens and the longest row length GRM names
       (the lead adds GRM's lengths at filing; until then 6,000 is the worst case stated).
  4. **The first card measurement** (SC point 2): the line the build runs first, before the backward kernel is
     written: what it runs, at which sizes and lengths, what it reads (the engine pool's peak), and the bar it must
     meet against this design's table.
  5. **Tolerances for the build,** proposed numbers for the build's gates against this reference: forward, each
     gradient, the metric, the shapes. The lead seals them in the build order before its first run.
  6. **The serving-route number** (SC point 4): a header with the line "pending GRM; the lead fills this in".
  7. **Risks and open questions.**
  8. **Prior art.**
- **R6, lean code.** No comments that explain code; docstrings are one line at most. Prior-art citations at the code
  site are allowed.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):**
  - **Preflight (L01):** `python3 --version`, `python3 -c "import numpy; print(numpy.__version__)"`,
    `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited in this order at this branch's base `610ef55ba` and in GRM's file (sha256
    below). A failed re-location is reported, not a STOP.
  - **Configs:** find the `config.json` of the 0.8B and of the 4B that GRM's loader reads (`core/qwen35_tc.py:79`),
    and record each path, sha256 and the fields the port reads (`core/qwen35_tc.py:98-107`). If one is not found,
    use the class defaults at `core/qwen35_tc.py:40-60` for that size, mark it, and continue.
  - **Census (L118):** this order changes no product file; the census is of the new files' readers: none at the base
    (`rg -l 'gdnc' tensor_cuda tests scripts` at the base, rc and count recorded).
- **G1 (CPU), the reference is right.** Seeds 0 to 4; float64 throughout. The metric is
  `rel(x, y) = max|x - y| / max(max|y|, 1e-30)`, over all entries, no mask.
  - **G1a:** `recurrent_forward` against `dnpf1_reference.reference` on every case of its `cases()` (74 cases over
    the five shapes, `tensor_cuda/tests/dnpf1_reference.py:7-14`, operands from `draws`, `:17-26`, cast to float64):
    rel <= 1e-12 for `out` and for the state.
  - **G1b:** `chunked_forward` against `recurrent_forward`: rel <= 1e-10 for `out` and the state.
  - **G1c:** `chunked_backward` against `recurrent_backward`: rel <= 1e-9 for every gradient.
  - **G1d:** `recurrent_backward` against central finite differences of the scalar loss
    `sum(out * W) + sum(state * V)` (W and V seeded N(0, 1)), at two steps, h = 1e-5 and h = 2e-5, every entry of
    every input: `|fd - an| <= 1e-5 * |an| + 1e-6` for each entry at both steps.
  - **G1 floor:** before G1d, on the clean reference at every G1 shape, record per input the largest
    `|fd(1e-5) - fd(2e-5)|` and the rounding bound `2.2e-16 * sum(|terms of the loss|) / h` (receipt
    `artifacts/gdnc_d1/FLOOR.json`). If either exceeds 1e-7 (a tenth of the absolute bar) for any input, G1d is RED as
    a registration fault: report the floor and do not change the bar.
  - **G1e:** the same finite-difference check on `chunked_backward`.
  - **Shapes** (B, H, Hk, Dk, Dv): (1, 2, 1, 8, 4), (1, 2, 2, 8, 8), (2, 4, 2, 16, 8). Lengths L: 1, 2, 7, 16, 17,
    33, 64, 65. Chunk C: 4 and 16. State0: zero and seeded nonzero. Gates: `a` and `b` seeded per token; A_neg
    seeded in [-2, -0.1]. G1a to G1c run every seed. G1d, G1e and the floor run seed 0: every entry of every input
    at the first two shapes; at the third shape, 64 seeded entries per input (every entry of an input with fewer).
  - **G1f, structure:** an `ast` check that no function named `chunked_*` calls a function named `recurrent_*`.
- **G2 (CPU), memory measured (M1).** The four rows (0.8B and 4B shapes from P0, 1,000 and 6,000 tokens) at C = 64
  and at the design's C. For the DeltaNet saved-state term, the design's arithmetic and M1's measured bytes agree:
  `|arith - meas| <= 0.05 * meas`. A miss means the design's formula is wrong: fix the formula, re-run, and report
  both. Receipt `artifacts/gdnc_d1/M1.json`.
- **G3 (CPU), the table is complete.** `MEMORY.json` has every cell of R5 section 3 for both sizes and both lengths,
  each with a number, a label and a source (receipt path or formula), and one verdict line per row. A check script
  `scripts/gdnc_d1_check.py` asserts it and that `DESIGN.md`'s tables equal `MEMORY.json` cell for cell.
- **G4 (CPU), the tests catch wrong references.** Each mutant is a patched copy under `$TMPDIR`, run with R2's tests;
  each must fail the row named.

| Mutant | Killing row |
|---|---|
| mR1: `chunked_forward` drops the decay inside a chunk (alpha = 1 within the chunk) | G1b, L = 17, C = 4 |
| mR2: `recurrent_backward` drops the gradient through beta | G1d, `b` |
| mR3: `chunked_backward` starts chunk c from its exit state instead of its entry state | G1c, L = 33, C = 16 |
| mR4: the l2norm backward omits the projection term (treats the norm as a constant) | G1d, `q` and `k` |
| mR5: `chunked_forward` loses the last partial chunk (L not a multiple of C) | G1b, L = 17, C = 16 |

- **D (CPU), the design is whole.** `DESIGN.md` has the eight sections of R5 in order (a heading check in
  `gdnc_d1_check.py`), and every number in it comes from a receipt or a formula named next to it.
- **K9:** write and scope audit. `git status --porcelain -uall --ignored` lists only the writable set, apart from the
  lead's own dispatch log `logs/eng_gdnc_d1_r1.log`, which is not yours.

## Mechanism & scope

- **Measures:**
  - whether a float64 chunked forward and backward of the engine's gated delta rule agree with the recurrence and with
    finite differences;
  - how many bytes the chunked backward keeps for one DeltaNet layer of each size at 1,000 and 6,000 tokens;
  - what each engine op on the training forward keeps for its backward.
- **Mechanism doc:** none (this order writes the design doc itself, at artifacts/gdnc_d1/DESIGN.md)
- **Exercises:** the new reference and its tests on the CPU; the memory script; the census of the engine's backward
  code; the mutants.
- **Does not cover:**
  - any CUDA kernel, build or card measurement: those are the build order's;
  - the port's attention routing, adapters, loss and optimizer: GRM's work;
  - the serving-route number: GRM names it;
  - bf16 operands;
  - any default change, promotion or install.
- **Operand census:** the shapes and configs in P0 and G1.
- **Baseline isolation:** n/a for a build (none is made). The reference is checked against the existing float64 rule
  at the base, read from the worktree's committed copy.
- **Required evidence:** under `artifacts/gdnc_d1/`: `P0.json`, `G1.json` (per row: shape, L, C, seed, input, value,
  bar, verdict), `M1.json`, `M2_SAVED.json`, `MEMORY.json`, `G3.json`, `MUTANTS.json`, `D.json`, `K9.json`,
  `DESIGN.md`, `WRITE_LIST.txt` and `SHA256SUMS`.
- **Forbidden configuration:**
  - any GPU work or CUDA build;
  - edits outside the writable set;
  - editing any existing file;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_d1/`:
1. P0 passes; G1a to G1f pass on every row.
2. G2 passes for all four rows at both chunk lengths.
3. G3 and D pass.
4. All five mutants are killed on their rows.
5. K9 passes.

**Stop then.** Write the report and end. Do not write a CUDA kernel, edit `docs/` or `tensor_cuda/CHANGELOG.md`, or
touch GRM's tree.

**Time limit (a budget, not a rail):** report 4 hours after launch, even if gates are left. Each gate writes its own
receipt, so a later round resumes from them. Order of work if time is short: P0, R1 and G1, R3 and G2, R4, R5 and G3,
the mutants, D, K9.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-d1`, at the commit that adds this order; its base is ENG-DNPF1's `610ef55ba`). Edits are AUTHORIZED in:
- new files `tensor_cuda/tests/gdnc_reference.py`, `tensor_cuda/tests/test_gdnc_reference.py` and
  `scripts/gdnc_d1_*.py`, and the folder `artifacts/gdnc_d1/`;
- scratch, mutant copies and outputs under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/gdnc_d1`.
  - If a write there is refused, use `scratch/gdnc_d1/` in the worktree and record it under Deviations.

**Read-only:**
- everything else here, and every other worktree;
- ARMA-CENSUS1's receipts `CENSUS.md`, `CENSUS.tsv`, `G1.txt`, `G2.txt`, `G3.txt` and `REPORT.md` in
  `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_armacensus/artifacts/arma_census1/`;
- GRM's `core/qwen35_tc.py`, sha256 `3f84f8e99f5cf8932440e5d6ff29df41cbf3fdaf13d27f3bbe8fb1dc3a7ec41b`, at
  `/mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem/WorkTree/pubmem_wt_meas1/core/qwen35_tc.py`, and the two
  `config.json` files P0 finds. Re-hash GRM's file before reading it.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `artifacts/arma_census1/SEARCHES.txt` in the census worktree;
- any GRM file other than the one above and the configs; in particular `GRM_ARMA_TEACH.md` and the `orders/` folder of
  GRM's `pubmem_wt_arma`;
- any other file that `rg -l 'ctypes|LD_PRELOAD'` lists. Check each file before opening it; never read, copy or edit
  one.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed. No subagents. No background waits. No network.
- **No torch and no transformers,** in any file or command. NumPy and the standard library only.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes each.
- **The machine is shared:** run one heavy job at a time. Check that `MemAvailable` is at least 12 GB before each M1
  row. The largest M1 row (4B, 6,000 tokens, float64) should keep under 4 GB; record its peak.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Run everything with `CUDA_VISIBLE_DEVICES=99`. Never import `tensor_cuda`'s compiled module. Never
  run `nvidia-smi` or `compute-sanitizer`.
- **Disk:** `/` had 252 GB free and the NVMe (`/mnt/ForgeRealm`) 143 GB at sealing. Check `df -h / /mnt/ForgeRealm`
  before each M1 row. Stop below 40 GB free on either. Keep `artifacts/gdnc_d1/` under 20 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Cite at the code site and in the design:
  - the gated delta rule: Yang, Kautz and Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule"
    (2024);
  - the chunked (WY) form of the delta rule: Yang, Wang, Zhang, Shen and Kim, "Parallelizing Linear Transformers with
    the Delta Rule over Sequence Length" (2024);
  - the open-source chunked kernels of the flash-linear-attention project (2024), by name only;
  - saving chunk boundaries and recomputing inside: gradient checkpointing, Chen, Xu, Zhang and Guestrin, "Training
    Deep Nets with Sublinear Memory Cost" (2016).
  - No network, so mark them "unverified — lead to check". Never copy code from any outside library; derive the
    backward yourself and say which parts are yours.

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: G1a rel <= 1e-12; G1b rel <= 1e-10; G1c rel <= 1e-9; G1d and G1e
  `|fd - an| <= 1e-5 * |an| + 1e-6` at h = 1e-5 and 2e-5; G2 `|arith - meas| <= 0.05 * meas`. Each is one-sided.
- **L08:** n/a (no house script is copied; all new files).
- **L16:** the cheapest passes, and what excludes each:
  - a chunked forward that loops the recurrence inside each chunk: G1f's `ast` check;
  - a backward made by finite differences: G1c and G1e would pass, so the time limit and G1f exclude it only weakly;
    the design's section 1 must write out the analytic backward, and D checks that it is there;
  - a memory table filled from arithmetic alone: G2 requires the measured DeltaNet term to match;
  - a reference that agrees with itself but not the engine: G1a ties it to the existing float64 rule.
- **L19:** G1 rows check that `out` and each gradient are finite and not all zero.
- **L20:** the shapes, lengths and chunk lengths are fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 4-hour time limit is a budget, not a rail.
- **L30:** GRM's file is bound by its sha256; the seat re-hashes it before reading.
- **L41:** n/a (no device mutants; CPU mutants are patched copies, killed on named rows).
- **L44:** every number in the report and the design comes from a receipt line or a formula named next to it.
- **L47:** the expected values name their receipts: ARMA-CENSUS1's `CENSUS.md` at `3bb987854` for the eager-loop
  memory, and GRM's measured 2.7 GB card line as quoted.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a file in "Do not open";
  - any need for GPU work or torch.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every shell and script.
- **L64:** the reads are this worktree, the census receipts named, GRM's one file and the two configs.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; nothing large is written.
- **L74:** filter risk files not opened: `tc_signal/`, `tensor_cuda/tests/support/`, `scripts/apa_ds1def_harness/`,
  `__init__.py` 1620-1645, `bindings.cpp` 820-850, the census's `SEARCHES.txt`, `GRM_ARMA_TEACH.md`, and any
  `rg -l 'ctypes|LD_PRELOAD'` hit. A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry on Codex.
- **L79:** n/a (no GPU lines are staged; the design describes the build's first card line in words).
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L103:** n/a (no build).
- **L117:** trained operands of the future kernel: gradients for q, k, v, a, b, A_neg, dt_bias and the initial state
  are all derived and checked in G1 (GRM has been asked which it trains; the design states the cost of each).
- **L118:** the P0 census.
- **L125:** n/a (no staged lines).
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_d1/REPORT.md`.
- **L189:** n/a (no suite from an archive; the tests are new and run in place on the CPU).
- **L190:** n/a (no reference runs across lanes).
- **ID reuse:** `gdnc_d1` and `ENG-GDNC-D1` are new.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the only fixed numbers are memory and disk floors).
- **L09:** line 106: the rel metric over all entries, no mask. Lines 107-109: the rel bar against the existing
  float64 rule's `out` and state, read as float64 arrays, no mask. Lines 110-119: arrays compared with the rel metric
  or the per-entry finite-difference bound, all entries, no mask. Line 131 (G3): `DESIGN.md`'s table cells compared to
  `MEMORY.json` as strings after the same rounding, no mask.
  - clock files: none compared; `tracemalloc` peaks are recorded, not compared.
  - per-run ids: none; null pair n/a (deterministic float64 NumPy on fixed seeds; G1 is re-run once and must give the
    same bytes, recorded in `G1.json`).
- **L13:** n/a (no suite comparison).
- **L14:** n/a (no gain gate).
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** the seeded draws are synthetic N(0, 1) tensors at fixed small shapes; A_neg in [-2, -0.1]; no exclusion
  needed.
- **L25:** both sides of every compared value are float64 NumPy on the CPU; BLAS order can differ between the two
  forms, which is why G1b and G1c are tolerances and not bitwise.
- **L48:** n/a (no staged lines).
- **L55 layouts:** cross-layout bar G1c (chunked against recurrent gradients, two layouts of the same sums); within-
  layout bytes: G1's re-run gives the same bytes; forward and loss bytes: the loss is fixed by seeded W and V;
  mutants mR1 to mR5.
- **L90:** n/a (no existing file is edited; the census in P0 is of the new names).
- **L105:** G1 one-sided against float64 references; formulas as in L03.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; M1's largest row under 4 GB.
- **L121:** the exclusion "a backward made by finite differences" is weak by measure (it passes G1c), so D's check of
  section 1 carries it; stated plainly.
- **L124:** n/a (no timing assertions).
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard the M1 rows; on miss: wait 10 min in 60-second steps, then STOP.
- **L170:** n/a (no timed lines).
- **L183:** n/a (no speed bar).
- **L32:** the sizing figures handed on are the memory table's: measured or derived for one layer at B = 1 on the
  CPU (M1) and from the census formulas (M2), stated per size at 1,000 and 6,000 tokens; the worst case over the
  consumer's range is the longest length (6,000, or GRM's longest row when named). No bounded buffer.
- **L59:** sealed-before-run proof: the lead quotes this order's commit time (`git log -1 --format=%cI`) and the
  shim's own `SHIM-RUN` start record (the run id's UTC stamp, written by the shim before the seat starts) in the
  ledger; the seat records both in `P0.json` from `git log` and the log's first line.
- **L92:** the checked graph has no piecewise or discrete op: softplus is computed as `numpy.logaddexp(0, x)`, smooth;
  sigmoid, exp and the l2norm with +1e-6 inside the root are smooth everywhere. Judge: agreement with the analytic
  gradient at two steps (1e-5, 2e-5) under one bar. L92 floor: measured by the seat before G1d (`FLOOR.json`), stop
  rule above; bar `1e-5 * |an| + 1e-6`; faults mR2 -> input `b` (every entry: beta scales each token's update), mR4 ->
  inputs `q` and `k` (every entry: the norm's projection term is nonzero for any non-axis-aligned draw).
- **L145:** evaluation point: the seeded draws of G1; the readout `sum(out * W) + sum(state * V)` is linear, so
  differentiable there. Signal: per entry the bar has an absolute floor 1e-6, against a rounding floor that the stop
  rule holds at or below 1e-7 (10x); an entry whose signal `|an * h|` is below that is judged by the absolute term
  only, stated as such in `G1.json`.
- **L163:** scripts the seat writes or edits print paths via `str(path)` of the absolute path (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; `scripts/gdnc_d1_check.py` run on the final
  tree companion -> seat.
- **L165:** measured by the build's first card line, R5 section 4 (residual = device total minus device free minus
  the engine pool's reserved bytes minus the weights, at start and end and per length step) before ruling; the
  design's fit lines are arithmetic hypotheses until then, labelled so.
- **L196:** clones: 5 at once x under 1 MB (patched copies of the one new reference file) on the NVMe
  (`$TMPDIR=/mnt/ForgeRealm/tmp/gdnc_d1`); free at dispatch 143 GB, stop 25 GB; cleared after G4 (delete-exempt
  path).
- **L70:** n/a (no device computation is compared; every compared value is float64 NumPy on the CPU, and the
  finite-difference floor is measured by the seat on the clean reference before G1d).
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the memory tables for both sizes with their verdict lines, copied from `DESIGN.md`;
- the mutant table;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
