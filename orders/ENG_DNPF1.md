# ORDER ENG-DNPF1: a fused Gated DeltaNet prefill op, and the APA quantile cache

Serves GRM's ranked list **line 1, "the first word"**. The quantile cache serves **line 2, "decode"**.

## Why

- **TALK-PROF1** ran on the card on 12-30. Its receipts are on branch `talk-prof`, commit `0c61ec669`, in
  `artifacts/talk_prof1/gpu/PROFILE.md`. On GRM's 0.8B package `M3H4-gptq`, over 29 talk turns:
  - The first word has a median of 0.593 s and a max of 4.12 s.
  - The prompt pass (prefill) is 96% of it, about 2.7 ms per prompt token.
  - In nsys, three generic kernels take 93% of the prefill's kernel time: `reduce_kernel<float>` 65%,
    `binary_kernel<float>` 23% and `dimcopy_kernel` 5%.
  - Those kernels come from the per-token Gated DeltaNet loop in GRM's port, `core/qwen35_tc.py:275-285`. Each token
    and each linear layer pays two sums over a 16 x 128 x 128 state and seven elementwise ops.
  - The fused `tc.gated_delta_step` serves decode only (`core/qwen35_tc.py:236`, `L == 1`).
- **Line 2:** the decode step is 14.1 ms. In it, `tensor_cuda/tensor_cuda/quant.py:318` calls `_norm_ppf`, which is
  scipy's `norm.ppf` on a constant, once per full-attention layer per step: 390 calls, 59 ms over 65 steps.
- **SC, 12-29** (mail `20261229-235443`): "Tensor may write and review it now, in its fork, if the profile names it
  for the first word. The install waits for [the owner's] approval as always."
- **GRM, 12-30** (mail `20261230-004625`) said yes to `tc.gated_delta_prefill` and asked for a proposed port diff,
  cited by line.

## The work (lead rulings)

- **R1, the op.** Add `gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state)`, which returns `(out, new_state)`.
  - It runs `gated_delta_step`'s math over L tokens in one launch.
  - **Operands:**
    - `q` and `k`: shape (B, L, Hk, Dk), fp32, raw post-conv heads;
    - `v`: (B, L, H, Dv);
    - `a` and `b`: (B, L, H);
    - `A_neg` and `dt_bias`: H elements each;
    - `state`: (B, H, Dk, Dv).
  - **Results:**
    - `out` has shape (B, L, H, Dv), fp32. Row t is the readout after token t.
    - `new_state` has shape (B, H, Dk, Dv). It is the state after token L-1.
  - **Functional:** every input, the state included, is unchanged after the call. `out` and `new_state` are fresh
    buffers. The call is inference only, like `gated_delta_step`.
  - **Same arithmetic as the step:**
    - The per-token work is one `__device__ __forceinline__` routine, used by both kernels: the l2norm of q and k,
      the gates, the decay-first delta update and the readout.
    - Each warp keeps its state column in registers across the L tokens. The state is read once and written once.
    - The launch grid is `gated_delta_step`'s (`tensor_cuda/src/kernels.cu:9730`).
  - **Refusals:**
    - every refusal of `gated_delta_step` (`kernels.cu:9707-9724`), with the new op's name in the message;
    - L = 0;
    - q, k, v, a and b disagreeing on B or L;
    - wrong ranks.
    - Each refusal raises before any launch.
    - The op treats a non-contiguous operand exactly as `gated_delta_step` does. Record what that is (P0).
  - **Where:**
    - kernel and launcher next to `gated_delta_step` (`kernels.cu:9625-9742`);
    - declaration next to `tensor_cuda/include/tc/core.h:513-521`;
    - binding next to `tensor_cuda/src/bindings.cpp:2404`;
    - Python wrapper next to `tensor_cuda/tensor_cuda/__init__.py:1197-1205`, with a one-line docstring;
    - the `__all__` entry next to `:1574`.
- **R2, the step stays as it is.** `gated_delta_step`'s results are bitwise today's on every P2 row. You may move
  its per-token code into the shared routine only under that gate.
- **R3, the quantile cache.** `_norm_ppf` (`tensor_cuda/tensor_cuda/quant.py:83-108`) computes each distinct `p` once
  per process and returns the same float as today, bit for bit. That holds with scipy present and on the fallback
  branch. Nothing else in `quant.py` changes.
- **R4, the proposed port diff for GRM.**
  - Write a unified diff against GRM's `core/qwen35_tc.py`, sha256 `3f84f8e99f5cf893...`, at
    `/mnt/ForgeRealm/GraftRepository/Fork/grm_fork_pubmem/WorkTree/pubmem_wt_meas1/core/qwen35_tc.py`.
  - What the diff does, inside `GatedDeltaNetTC.__call__` (`:209-293`) and nowhere else:
    - When `USE_FUSED_STEP` is set, `hasattr(tc, "gated_delta_prefill")` is true and the step branch at `:236` does
      not apply, the prompt pass calls `tc.gated_delta_prefill` instead of the loop at `:275-285`.
    - When state is None, it passes a zero state.
    - The conv, the gated RMSNorm and the output projection stay as they are.
    - Without the op, the code takes today's loop.
  - The diff carries GRM's code lines. Our remote is public and other projects' code is never copied into our
    receipts, so:
    - write the diff to `$TMPDIR/port_diff/qwen35_prefill.diff`, outside the worktree;
    - receipts cite it only by its path, its sha256 and GRM's line numbers.
  - GRM's own seat applies it and runs GRM's gates.
- **R5, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  CHANGELOG entry in your report. A prior-art citation at the code site is allowed (below).

## Gates (registered here, before any after-run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):**
  - **Preflight (L01):** run `nvcc --version` for `/usr/local/cuda-12.6/bin/nvcc`, `python3 --version`,
    `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited in this order at `bc259f73`. A failed re-location is reported, not a STOP.
  - **Census (L118)**, receipt `artifacts/dnpf1/P0_CENSUS.json`. It covers every reader of `gated_delta_step`, of
    `_norm_ppf` and of the line at `quant.py:318`, in `tensor_cuda/`, `tests/` and `scripts/`, with the command, rc
    and hit count. It also records how `gated_delta_step` treats a non-contiguous operand, with its line.
- **K1 (CPU builds):** each build gets its module sha256 and a sha256 map of `tensor_cuda/src`,
  `tensor_cuda/include` and `tensor_cuda/tensor_cuda` (L103).
  - Build **B** from a git archive of `bc259f73`.
  - Build **E** from a git archive of your tip state, product and test files.
  - Build one **mutant** module (below).
- **P1 (GPU, staged), bitwise identity, build E.**
  - On every row, `out` and `new_state` of `gated_delta_prefill` equal, bit for bit, the stacked outputs and the final
    state of L chained `gated_delta_step` calls in the same build.
  - **Shapes (B, H, Hk, Dk, Dv):**
    - (1, 16, 16, 128, 128): the 0.8B;
    - (1, 32, 16, 128, 128): the 4B;
    - (2, 16, 16, 128, 128);
    - (1, 4, 2, 32, 4): the smallest allowed shape;
    - (1, 2, 1, 256, 8): the largest Dk.
  - **L:** 1, 2, 3, 31, 32, 33 and 207 on every shape; 512 and 1517 on the 0.8B and 4B shapes only.
  - **State in:** zeros, and a seeded nonzero state.
  - **Inputs:** seeded draws; q, k, v, a and b from N(0, 1); `A_neg = -exp(N(0, 0.5))`; `dt_bias` from N(0, 0.5).
  - **Chunk chain (0.8B, 4B):** prefill(1517) equals prefill(512), then prefill(512), then prefill(493), chained
    through `new_state`, bit for bit. GRM prefills in 512-token chunks.
- **P2 (GPU, staged), the step unchanged.** For build E against build B, `gated_delta_step`'s `out` and `new_state`
  are bitwise equal on:
  - the P1 shapes at L = 1;
  - 64 chained steps on the 0.8B and 4B shapes.
- **P3 (GPU, staged), the contract.**
  - Every input buffer, the state included, is byte-equal before and after each P1 call.
  - `out` and `new_state` do not alias any input. Compare data pointers.
  - Every R1 refusal raises a `RuntimeError` naming the op, the way `tensor_cuda/tests/test_gated_delta_step.py:67-74`
    tests the step's dtype refusal, and the next valid call after it succeeds. Never count launches with a preload or
    ctypes shim.
- **P4 (GPU, staged), accuracy.**
  - Write a float64 NumPy reference of the decay-first delta rule from the math in `kernels.cu:9625-9642`, never from
    GRM's code. Put it in `tensor_cuda/tests/dnpf1_reference.py`.
  - On the P1 shapes with L up to 512, report the max absolute and max relative error of `out` and `new_state` for:
    - (a) the op;
    - (b) a composed loop of generic engine ops (sum, mul, add, exp, sigmoid) with the same math.
  - **Bar, one-sided:** on every row, the op's error is at most 2 x the composed loop's error + 1e-6.
- **P5 (GPU, staged), speed.**
  - **Protocol:** timed lines at nice 0; a 2-second clock warm-up; 5 warm-up calls, then 31 timed calls, each ended by
    a device sync; report the median.
  - Record the load at the start. Refuse to time at load 24 or more, as TALK-PROF1's V4 did.
  - **A/A:** time the op twice in the same line and report the ratio.
  - **Arms**, on the 0.8B and 4B shapes with B = 1 and L = 207, 512 and 1517:
    - the op;
    - L chained `gated_delta_step` calls;
    - the composed loop of P4(b).
  - **Bars, one-sided,** at the 0.8B shape with L = 207:
    - the op's median is at most 0.1 x the composed loop's median;
    - the op's median is at most 0.5 x the median of the L chained `gated_delta_step` calls.
  - **Report:** the projected saving per prompt, 18 x (composed - op) for the 0.8B (18 linear layers) and 24 x for
    the 4B (24 linear layers). Label it projected; the talk's real seconds come from the joint line with GRM, later.
- **Q1 (CPU), the cache.**
  - **Grid:** 2,001 values of p evenly spaced in [0, 1]. Add 1e-12, 1 - 1e-12, p values 1e-4 apart around 0.5, and
    every percentile the P0 census finds the APA routes passing.
  - On that grid, E's `_norm_ppf` returns the same float64 bits as B's (compare with `struct.pack`). Check it with
    scipy present, and with scipy's import blocked so the fallback branch runs.
  - A recording double shows each distinct p reaches the underlying computation once.
- **S1 (CPU suite):** per test ID, B against E.
  - **Scope:** `tensor_cuda/tests` and `tests`, with `CUDA_VISIBLE_DEVICES=99`, each run from its git archive.
  - **Bar:** 0 differences outside the new test files. Register those in `artifacts/dnpf1/EXPECTED_CHANGES.json`
    before the first E run.
- **S2 (GPU suite, staged):** per test ID, B against E, with the same rule as S1.
  - **Scope:** `tensor_cuda/tests/test_gated_delta_step.py`, `tensor_cuda/tests/test_eng6_operand_contracts.py`
    (run only, see "Do not open"), the new test files, and every APA test file in the P0 census that reaches
    `_norm_ppf`.
- **M (mutants):** every mutant is killed by its named row, with the marker showing that row ran the mutated line.
- **D (CPU), the port diff.**
  - `git apply --check` of the diff passes against a scratch copy of GRM's file. Check its sha256 first.
  - The diff's hunks lie inside `:209-293` only.
  - The new branch is guarded by `hasattr(tc, "gated_delta_prefill")`.
  - Record the diff's sha256 and its hunk ranges in `artifacts/dnpf1/D_PORT_DIFF.json`. The diff text stays out of the
    tree.
- **K9:** write and scope audit. `git status --porcelain -uall --ignored` lists only the writable set.

## Mutants

- **How they are made:** `scripts/dnpf1_mutate.py` makes each mutant in a patched scratch copy of the E archive. The
  product tree carries no mutant code.
- **The device mutants** go into one module compiled with `-DDNPF1_MUTANTS`. `DNPF1_MUTANT=<id>` selects one at run
  time.
  - The host launcher prints `DNPF1_MUTANT_LINE <id>` on stderr when it launches a mutated kernel.
  - With the variable unset, that module's P1 outputs equal E's. A row shows it.
- **mQ1** is a patched copy of `quant.py`, run on the CPU.

| Mutant | Killing row |
|---|---|
| mP1: the prefill kernel re-reads the state from the input at every token | P1, 0.8B, L = 2, nonzero state |
| mP2: `new_state` is the state after token L-2 | P1, 0.8B, L = 3, `new_state` |
| mP3: the kernel writes its running state into the input state buffer | P3, input byte-equality, 0.8B, L = 2 |
| mP4: the key head of value head h is `h % Hk` instead of `h / (H / Hk)` | P1, 4B shape, L = 1 |
| mP5: token t reads `a` and `b` of token 0 | P1, 0.8B, L = 2, with distinct a and b per token |
| mQ1: the cache keys on `round(p, 3)` | Q1, the p values 1e-4 apart |

## CPU and GPU lines

- **CPU (the seat runs them):** P0, K1, Q1, S1, D, the mQ1 row and the mutant build.
- **GPU (the seat stages, the lead runs):** P1 to P5, S2, and the device mutant rows.
  - Write each line as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout`, in
    `artifacts/dnpf1/GPU_LINES.json`.
  - Each line has a step script that writes its receipt, and a verdict script the lead runs after.
  - Reuse the house pattern at the base: `scripts/carry_i1_build.py`, `carry_i1_gpu_line.py`, `carry_i1_gpu_step.py`,
    `carry_i1_gpu_verdict.py` and `carry_i1_suite.py`. Copy each byte for byte into `scripts/dnpf1_*.py` first, then
    list every changed line (L08).
  - Dry-run each line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
  - The lead runs the lines after asking GRM for the card. Budget all lines together at under 20 minutes of card.

## Mechanism & scope

- **Measures:**
  - whether one launch of `gated_delta_prefill` gives, bit for bit, what L chained `gated_delta_step` calls give;
  - whether it is no less accurate than the composed loop it replaces, and how much faster it is at the talk's
    prompt lengths;
  - whether `_norm_ppf` returns today's values while computing each p once.
- **Mechanism doc:** none (a new op over the existing step's math, documented at kernels.cu:9625-9642)
- **Exercises:** build E against build B, both from git archives; the mutant build; the CPU rows and suite; the
  staged GPU lines; the port diff's apply check.
- **Does not cover:**
  - the talk's measured seconds: that is the joint line with GRM's branch, later;
  - GRM's port gates, which are GRM's order;
  - a backward or the chunked (WY) form: ARMA-CENSUS1 sizes those for training;
  - bf16 operands;
  - the decode step's other host costs;
  - any default change;
  - promotion and install, which wait for the owner.
- **Operand census:** P0's census, and the shapes P1 runs.
- **Baseline isolation:**
  - Build B from a git archive of `bc259f73` (production main; the installed module is `4a839892`).
  - Build E from a git archive of your tip state.
  - Each build has its sha256. The live worktree is never built or imported.
- **Required evidence:** under `artifacts/dnpf1/`:
  - the receipts of P0, K1, Q1, S1, D and K9;
  - `GPU_LINES.json` and the dry-run receipts;
  - the mutant table with killing rows;
  - the build records with module sha256;
  - `EXPECTED_CHANGES.json` and `D_PORT_DIFF.json`;
  - `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json`, as in the base pattern;
  - `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - editing or weakening any existing assertion;
  - changing a default;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/dnpf1/`:
1. P0, K1, Q1, S1 and D PASS, and mQ1 is killed.
2. Every GPU line for P1 to P5, S2 and the device mutant rows is staged, and its dry run exits 78.
3. The verdict fixtures and proofs listed above are written.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line, edit `docs/` or `tensor_cuda/CHANGELOG.md`, or
touch GRM's tree.

**Time limit (a budget, not a rail):** report 5 hours after launch, even if gates are left. Each gate writes its own
receipt, so a later round resumes from them. Order of work if time is short: P0, R1 and R2, K1, the P1 to P3 staging,
Q1 and R3, S1, the P4 and P5 staging, D and R4, the mutants, S2.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order; its tree is production main `bc259f73`). Edits and builds are
AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`: the new kernel and launcher and the shared per-token routine, next to
  `gated_delta_step` only;
- `tensor_cuda/include/tc/core.h`: the new declaration only;
- `tensor_cuda/src/bindings.cpp`: the new binding next to line 2404 only;
- `tensor_cuda/tensor_cuda/__init__.py`: the new wrapper and its `__all__` entry only;
- `tensor_cuda/tensor_cuda/quant.py`: `_norm_ppf`'s cache only;
- new files `tensor_cuda/tests/test_dnpf1_*.py`, `tensor_cuda/tests/dnpf1_reference.py` and `scripts/dnpf1_*.py`,
  and the folder `artifacts/dnpf1/`;
- builds, exports, suite copies, the port diff and scratch under `$TMPDIR`, which the lead sets to
  `/mnt/ForgeRealm/tmp/dnpf1`.
  - If a write there is refused, use `scratch/dnpf1/` in the worktree and record it under Deviations.
  - Drop each tar once it is unpacked. It is under `$TMPDIR`, so that is allowed.

**Read-only:**
- everything else here, and every other worktree;
- GRM's `core/qwen35_tc.py` in `pubmem_wt_meas1` (copy it to `$TMPDIR` for the apply check);
- the production repository: read its pybind11 copy at
  `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`, as `scripts/carry_i1_build.py` does.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S2 only;
- any other test or script that `rg -l 'ctypes|LD_PRELOAD'` lists. Check each file before opening it. Running them
  inside a suite is fine; never read, copy or edit them.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits. No network.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes, or under 60 for builds.
- **The machine is shared:** run one build or one suite at a time, builds at `-j 4` at most. Check that
  `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** `/` had 262 GB free and the NVMe (`/mnt/ForgeRealm`) 164 GB at sealing. Check `df -h / /mnt/ForgeRealm`
  before each build or export. Stop building below 40 GB free on `/`, and stop exporting below 50 GB free on the
  NVMe. Keep `artifacts/dnpf1/` under 50 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Cite at the code site:
  - the recurrent (token-serial) form of the gated delta rule: Yang, Kautz and Hatamizadeh, "Gated Delta Networks:
    Improving Mamba2 with Delta Rule" (2024);
  - the register-resident state per warp: the existing `gated_delta_step_kernel` (this repo).
  - No network, so mark them "unverified — lead to check". Never copy code from any outside library.

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars are P1 and P2 bitwise; P4 at most 2 x the composed error + 1e-6; P5 at most 0.1 x the
  composed loop and at most 0.5 x the chained steps; Q1 bitwise. Each is one-sided where stated.
- **L08:** the house scripts are copied byte for byte first, and every changed line is listed.
- **L16:** the cheapest passes, and what excludes each:
  - An op that loops L launches of the step kernel inside the binding: it passes P1, so P5's 0.5 x bar against the
    chained steps excludes it.
  - A cache that returns a constant: Q1's grid compares every value.
  - A prefill that ignores the input state: P1's nonzero-state rows and mP1.
  - A kernel that skips the chunk chain: P1's chunk-chain rows.
- **L19:** P1 rows check that `out` is finite and not all zero, and that `new_state` differs from the input state.
- **L20:** the shapes and lengths are fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 5-hour time limit is a budget, not a rail.
- **L30:** GRM's file is bound by its sha256 (R4). The seat re-hashes it before the apply check.
- **L41:** mutant markers, as stated.
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: TALK-PROF1's `PROFILE.md` at `0c61ec669` for the profile numbers.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a file in "Do not open";
  - any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, GRM's one file and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only.
- **L74:** filter risk files not opened: `tensor_cuda/tests/test_eng6_operand_contracts.py`, `tc_signal/`,
  `tensor_cuda/tests/support/`, `scripts/apa_ds1def_harness/`, `__init__.py` 1620-1645, `bindings.cpp` 820-850, and any
  `rg -l 'ctypes|LD_PRELOAD'` hit. A SHIM-DONE exit=69 moves the order to a Claude seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min 120 >= its run, 3 x the CPU-side time of the same steps (basis: `HOST_PROOF.json`);
    retry on rc 75 (lease busy) only: the same argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line x every P1 geometry prepared on the CPU build E up to the device call ->
    `artifacts/dnpf1/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/dnpf1/LEASE_SIDE.json`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L103:** the build records carry the three tree maps.
- **L117:** no trained operands. The op is inference only.
- **L118:** the P0 census.
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1/REPORT.md`.
- **L189:** the suites run from clean git archives.
- **L190:** B and E run in the same lane, back to back.
- **ID reuse:** `dnpf1` and `ENG-DNPF1` are new.
- **L04:** n/a (no builder rungs; the only fallback is the port's loop when the op is absent, which is GRM's gate).
- **L06:** n/a (the only fixed numbers are host-memory and disk floors, not count thresholds).
- **L09:** line 113: each input buffer's `numpy.ndarray.tobytes()` read back before and after the call, compared
  exactly, no mask. Line 189: the copies are compared to their sources with `cmp`, byte for byte, before any edit.
  Lines 56-60, 99-112, 133-135 and 141-143: arrays are compared by equality of `numpy.ndarray.tobytes()` of the
  float32 results, with no mask; Q1 compares `struct.pack('<d', x)`; S1 and S2 compare the map from test ID to outcome
  taken from each run's pytest junit XML.
  - clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; P5's timing receipts are not compared;
    logs are not compared.
  - per-run ids: pids and temp paths in junit and logs: excluded; null pair B vs B (the seat's first two S1 runs of
    build B, before any E run) -> pass (`artifacts/dnpf1/S1_NULL.json`).
- **L13:** P2: additions excluded = none (P2 compares an existing op only); compared set = whole set. S1 and S2:
  additions excluded = the new test files in `EXPECTED_CHANGES.json`; compared set = BASE's members only.
- **L14:** n/a (no gain gate).
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** the seeded draws are synthetic N(0, 1) tensors at fixed shapes inside every R1 limit; no exclusion is
  needed.
- **L25:** both sides of P1 and P2 are GPU kernels; no host BLAS or thread pool enters a compared value. The port's
  call shapes are prefill chunks of L up to 512 at B = 1 and decode at L = 1; P1 covers L = 1 to 1517 and the 512-token
  chunk chain, at B = 1 and 2.
- **L48:** each staged line runs in its dry run exactly as written (same script, same argv, a plain subprocess from the
  worktree root) with `FORGE_GPU_DRY_RUN=1`. The post-device steps (readback, comparators, verdict) are driven on
  constructed returns of every shape class, the smallest (1, 4, 2, 32, 4) and the largest (1, 32, 16, 128, 128), at
  L = 1 and 1517; receipt list `artifacts/dnpf1/VERDICT_FIXTURES.json`, with a terminal label per step. Each line's
  exit status is its job's.
- **L55 layouts:** cross-layout bar n/a (no gradients, one layout); within-layout bytes P1 rows, by construction: both
  kernels run the same per-token routine, and at L = 2 the second token reads the register value that the step would
  have stored and reloaded, an exact fp32 round trip; forward and loss bytes: the forward as P1, no loss; mutant mP1.
- **L90:** roles for `gated_delta_step` (`rg -l`, 24 files): product 4, test 2, harness 15, generated 3; for
  `_norm_ppf` (34 files): product 1 (`quant.py`), test 12, harness 21. Treatment: product is edited only as R1 to R3
  allow; tests run unchanged in S1 and S2; harness and generated files are untouched.
- **L105:** P4 one-sided vs the composed loop, reference the float64 NumPy rule; formula err(op) <= 2 x err(composed)
  + 1e-6. P5 one-sided vs the composed loop and vs the chained steps; formulas median(op) <= 0.1 x median(composed)
  and median(op) <= 0.5 x median(chained).
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L114 GPU:** no RLIMIT_AS; lead scope MemoryMax=8G; peak host bytes under 4 GB per line, measured on the CPU side
  for each line and recorded in `HOST_PROOF.json`.
- **L121:** the exclusion "an op that loops L launches": its P5 ratio to the chained steps is about 1.0 by
  construction (it is the chained steps) vs bar 0.5. Its ratio to the composed loop, from TALK-PROF1's nsys, is about
  16 us per step kernel (18.83 ms over 1,170 calls) against about 125 us per token per layer for the loop: about
  0.13 vs bar 0.1 (receipt `artifacts/talk_prof1/gpu/PROFILE.md` at `0c61ec669`).
- **L124:** timing assertions: the seat runs `rg -n 'wait_for|elapsed|perf_counter|monotonic|sleep\(' tensor_cuda/tests tests`
  in P0 and records the count and lines; BASE load recorded at each suite start; niceness 19 for S1 and 0 for S2;
  rule re-run 3 per class (a test that fails on one arm only is re-run alone up to 3 times on that arm and matches if
  a re-run passes), lanes S1 and S2, the GPU lane included.
- **L128:** n/a (no arm-swapping runner: each arm runs from its own git archive under `$TMPDIR`, and nothing is
  swapped into the worktree).
- **L164:** floors guard builds, suites and exports (jobs over 1 GB, writes over 5 GB); on miss: wait 10 min in
  60-second steps, then STOP.
- **L170:** quiet gate = before each P5 line, no `codex-shim.sh` or `agy-shim.sh` command line and a 1-minute load of
  at most 8, waiting up to 5 minutes in 30-second steps; recorded: the load at start and end and the seat processes
  seen; flagged lines are carried with the flag (`quiet: false`) and counted in the verdict, never dropped.
- **L183:** P5's two bars from ENG-DNPF1; reference re-timed in-window (the composed loop and the chained steps
  interleaved with the op in one line: op, chained, composed, op).
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the mutant table;
- the build module sha256s;
- the GPU lines staged, with their dry-run rc;
- the port diff's path, sha256 and hunk ranges;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
