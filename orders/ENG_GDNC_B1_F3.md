# ORDER ENG-GDNC-B1-F3: fix the confirm review's findings in the chunked Gated DeltaNet training op

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. The fix round after the confirm review
ENG-GDNC-B1-REV2 (`artifacts/gdnc_b1_rev2/REVIEW.md`: blocking 1, nit 1, and one finding outside its diff that the lead
puts in scope). The op is ENG-GDNC-B1's, as fixed by F2 (`1b334cb15`).

## Why

- **N1 (blocking), scratch freed on the wrong device.** F2 put `guard.restore()` at the end of `gdnc::run`
  (`tensor_cuda/src/kernels.cu:10323`), while `carry` (`:10207`) and `workspace` (`:10228`) are still alive. With
  pooling on, their destructors call `cudaFreeAsync(ptr, 0)` (`Storage::~Storage`, `:700`) on the caller's device
  rather than the operands' device, unordered after the queued kernels that still use them. It needs two GPUs and
  pooling; it is memory unsafety, so it is fixed now. The engine's own pattern is `apa_session_release`
  (`tensor_cuda/src/apa_spo/packed_launcher.cuh:69`).
- **The a gradient after strong gates (lead puts it in scope).** The gate adjoint is formed in fp32 as row sums minus
  column sums (`reduce_rows`, `kernels.cu:10100-10114`) and a reverse running sum (`reverse_scan`, `:10119-10132`).
  Terms that should cancel leave a rounding residue, which the strong token's large `A_neg * sigmoid(a + dt_bias)`
  factor then multiplies. The review's transcription gives da 5.9e-4 relative L2 on REV1's first row and 3.3e-3 on
  A_neg = -16, a = 20 on tokens 0 to 63 and -10 elsewhere (bar 2e-3), against about 1e-6 for the token recurrence. The
  spec promised `gated_delta_prefill`'s arithmetic up to fp32 rounding for every gradient.
- **N2 (nit).** The design still describes the removed prefix scan. The lead edits the design; no seat work.

## The work (lead rulings)

- **R1, scratch before restore (N1).** Every pooled temporary that `gdnc::run` allocates (`workspace`, `carry`, and
  any other local array that is not returned) is released on the success path while the operands' device is still
  current, before `guard.restore()`. A scope that closes just before the restore is enough. Census every local array
  in `gdnc::run` in P0. The error path stays as it is (destructors run before the guard's).
- **R2, the gate adjoint (a gradient).** The sums that form the gate adjoint, the row-minus-column sums in
  `reduce_rows` and the reverse running sum in `reverse_scan`, accumulate in fp64; each pair term stays fp32. The
  method's detail is yours: say what you changed, with its cost in registers and time (P5). The review's
  transcription of this form gave 1.6e-7 on REV1's first row.
- **R3, nothing else changes.** Signature, saved set, refusals, chunk lengths, defaults, F2's segment sums and the
  existing ops stay as F2 left them. If the launch count changes, move the pin at
  `tensor_cuda/tests/test_eng8h_host_guard.py:219` by F1's method (an independent census of the launches the diff from
  `8a1bc85fe` adds must equal the lint's count minus 201; then a program edits that one literal, printing only the
  sha256 before and after and the count of replaced lines; if the numbers disagree, STOP).
- **R4, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt. Error metric, from the design: max absolute difference over
the whole tensor, divided by max(max absolute reference, 1e-30), with no mask. The reference is the float64 rule in
`tensor_cuda/tests/gdnc_reference.py`, fed the device's fp32 operands widened to float64.

- **P0 (CPU):**
  - **Preflight (L01):** run `nvcc --version` for `/usr/local/cuda-12.6/bin/nvcc`, `python3 --version`,
    `~/.local/bin/rg --version` and `git --version`, each with a no-op.
  - **Re-locate** every file:line cited here at this order's commit.
  - **Census (L118):** every local array in `gdnc::run`; every reader of `s.dp`, `s.tail` and `s.dRatio` in
    `kernels.cu`; every reader of `eng8h_gh0_lint` and of `test_gdnc_b1f2_guard.py`'s pattern in `tensor_cuda/tests`,
    `tests` and `scripts`. Give each command, rc and hit count.
  - Receipt: `artifacts/gdnc_b1_f3/P0.json`.
- **K1 (CPU builds):** each build gets its module sha256 and a sha256 map of `tensor_cuda/src`,
  `tensor_cuda/include` and `tensor_cuda/tensor_cuda` (L103).
  - **B** is B1's build B (module `b21859ae…`), reused read-only.
  - **E3** from a git archive of your tip state. **E3_64** is the same tree with `-DGDNC_CHUNK=64`.
  - **M3**, the mutant module, with `-DGDNC_MUTANTS` (below).
- **T1 (CPU):** B1's `test_gdnc_b1_refusals.py` and F2's `test_gdnc_b1f2_guard.py` pass unchanged. A new
  `tensor_cuda/tests/test_gdnc_b1f3_scratch.py` reads `kernels.cu` and checks that in `gdnc::run` every local array
  that is not returned is declared inside a scope that closes before `guard.restore()`.
- **D1 (CPU), doubles,** as F1 and F2: every mutant below gets a float64 double of the same fault on the reference,
  with the patch's file:line and the reference's file:line; its ratio (the error metric between the double and the
  unmutated reference, over the tensor's bar) on its row. mK1 to mK7 keep F2's rows and tensors if the ratio is still
  at least 10, otherwise F1's rule on the same row. mK8's row is chosen below. Null doubles give 0. Receipt:
  `artifacts/gdnc_b1_f3/DOUBLES.json`, with `date` written by the command that writes it.
  - **mK8's double** applies fp32 accumulation to the same sums the kernel's patch changes, in the kernel's order as
    far as NumPy can follow it; record where it cannot.
  - **mK8's row, sealed here:** go through the grid rows Y below in their listed order and take the first whose da
    ratio is at least 10. If none reaches 10, take the grid row with the largest da ratio if that ratio is at least 3
    (the device's own error on da was at most 0.0048 of its bar in B1's card run 1), and say so. Otherwise STOP and
    report.
- **G1 (GPU, staged), forward accuracy, builds E3 and E3_64:** `out` error at most 3e-4 on every row.
  - **All of F2's G1 rows** (`artifacts/gdnc_b1_f2/REFERENCES.json`): B1's rows, X1 to X5 and R.
  - **New grid rows Y1 to Y8,** shape (1, 1, 1, 32, 16), L = 128 and 257, seeds 0 and 1, q, k, v and `d_out` seeded
    N(0, 1), `dt_bias` = 0, b = -2 on every token, A_neg = -16, and a = s on tokens 0 to m - 1, t elsewhere, in this
    order of (s, m, t): Y1 (20, 64, -10), Y2 (20, 64, -12), Y3 (20, 96, -10), Y4 (20, 96, -12), Y5 (40, 64, -10),
    Y6 (40, 64, -12), Y7 (40, 96, -10), Y8 (40, 96, -12).
  - The float64 references for the new rows are computed on the CPU from the same seeded draws, never from device
    output.
- **G2 (GPU, staged), backward accuracy, builds E3 and E3_64,** on every G1 row, B1's rules: error at most 1e-3 for dq,
  dk and dv and at most 2e-3 for da and db; every gradient finite; da exactly 0 at L = 1; every other gradient on every
  row, and da on every row with L > 1, not all zero.
- **G3 (GPU, staged), memory,** B1's G3 rows and bars on build E3, by B1's reading rule.
- **G4 (GPU, staged), autograd,** F2's G4 rows on build E3: B1's rows, the null pair and the two flag-change rows.
- **G7 (GPU, staged), the existing ops unchanged,** B against E3, B1's G7 rows, bitwise.
- **P5 (GPU, staged), speed, reported with no bar:** B1's P5 protocol and rows on build E3, beside B1's card run 1
  medians (7.14 ms at L = 386, 29.39 ms at L = 2,400; `artifacts/gdnc_b1/gpu_run1/RESULTS.md`).
- **S1 (CPU suite):** per test ID, B against E3, each from a fresh git archive, with `CUDA_VISIBLE_DEVICES=99`.
  - **Scope:** `tensor_cuda/tests` and `tests`.
  - **Bar:** 0 differences outside B1's and F2's `EXPECTED_CHANGES.json` and the new test file, registered in
    `artifacts/gdnc_b1_f3/EXPECTED_CHANGES.json` before the first E3 run.
- **S2 (GPU suite, staged), build E3:** F2's S2 files and the new test file. Bar: 0 failures.
- **M (mutants):** every mutant is killed by its row, with the marker showing that row ran the mutated line; with the
  variable unset, M3's results equal E3's on every mutant row.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from:
  - the lead's dispatch logs under `logs/`, and the retained scratch under `scratch/gdnc_d1/`;
  - `artifacts/gdnc_d1_f1/G1.json`, the held-back `*.log` files under `artifacts/gdnc_m0/gpu_run1/`, and
    `artifacts/gdnc_b1/SCRATCH.txt.gz` and `artifacts/gdnc_b1_f2/SCRATCH.txt.gz`;
  - B1's moved-aside first-round files under `artifacts/gdnc_b1/` (`*_r1*`, `*_r2_partial*`).

## Mutants

- **How they are made:** a copy of F2's `scripts/gdnc_b1f2_mutate.py` as `scripts/gdnc_b1f3_mutate.py` patches a
  scratch copy of the E3 archive. The product tree carries no mutant code. Module M3 is compiled with `-DGDNC_MUTANTS`;
  `GDNC_MUTANT=<id>` selects one at run time; the host launcher prints `GDNC_MUTANT_LINE <id>` on stderr when it
  launches a mutated kernel.

| Mutant | Fault | Killing row |
|---|---|---|
| mK1 to mK7 | as F2 | F2's rows and tensors (`artifacts/gdnc_b1_f2/DOUBLES.json`), unless D1 moves one by F1's rule |
| mK8 | the gate adjoint's sums accumulate in fp32 (F2's arithmetic) | the Y row D1 picks, da |

## CPU and GPU lines

- **CPU (the seat runs them):** P0, K1, T1, D1, S1, and the mutant build.
- **GPU (the seat stages, the lead runs):** G1, G2, G3, G4, G7, P5, S2 and the mutant rows.
  - **Copy F2's line scripts** byte for byte into `scripts/gdnc_b1f3_*.py` first (every `scripts/gdnc_b1f2_*.py`),
    then list every changed line (L08). The copies use `artifacts/gdnc_b1_f3/` and `$TMPDIR`, never B1's or F2's
    folders, apart from reading build B and the two reference caches.
  - Write each line as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout`, in
    `artifacts/gdnc_b1_f3/GPU_LINES.json`. Set each `--min` to 3 x the CPU-side time of its steps, rounded up to 30 s,
    and at least 120 s. Set each inner timeout to `--min` - 10 s. Split any line that needs more than 480 s.
  - Each line has a step script that writes its receipt, and a verdict script the lead runs after. Both G12 lines must
    pass before M.
  - Dry-run each line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78), after its runner's own preflight, so
    that a line that passes its dry run passes its preflight on the card.
  - Budget all lines together at under 40 minutes of card. The lead runs them in a block that GRM books.

## Mechanism & scope

- **Measures:**
  - whether the op's scratch is released on the operands' device before the caller's device is restored;
  - whether every gradient, da included, stays within the design's tolerances on B1's rows and on gates that make
    the chunk prefix large, at both chunk lengths;
  - whether memory, autograd and the existing ops stay as before.
- **Mechanism doc:** artifacts/gdnc_d1_f1/DESIGN.md
- **Exercises:** builds E3, E3_64 and M3 from git archives, and B1's build B; the CPU rows, doubles and suite; the
  staged GPU lines.
- **Does not cover:**
  - a device test on two GPUs (one card; R1 is checked in the source by T1);
  - GRM's training route: the port's wiring, layer replay, LoRA, the optimizer and the loss;
  - a tuning run, or any quality number;
  - gradients for A_neg, dt_bias or an initial state; bf16;
  - any default change; promotion and install, which wait for the owner.
- **Operand census:** P0's census; G1's shapes, lengths, seeds and gate rows.
- **Baseline isolation:** builds from git archives, each with its sha256; build B is B1's, read-only. The live
  worktree is never built or imported.
- **Required evidence:** under `artifacts/gdnc_b1_f3/`: the receipts of P0, K1, T1, D1, S1 and K9; `GPU_LINES.json`
  and the dry-run receipts; the mutant table; the build records with module sha256s and compiler resource output;
  `EXPECTED_CHANGES.json`; `VERDICT_FIXTURES.json`, `HOST_PROOF.json` and `LEASE_SIDE.json`, as in F2; `L08.diff`;
  `SHA256SUMS`.
- **Forbidden configuration:**
  - GPU work by the seat;
  - edits outside the writable set;
  - any write in B1's, F1's or F2's receipt folders, or under `/mnt/ForgeRealm/tmp/gdnc_b1` or
    `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_b1f2`;
  - editing or weakening any existing assertion, apart from R3's literal;
  - changing a default;
  - torch or transformers;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_b1_f3/`:
1. P0, K1, T1, D1 and S1 pass.
2. Every GPU line is staged, its dry run exits 78, and its preflight passes.
3. The verdict fixtures and proofs listed above are written.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line, edit `docs/`, `artifacts/gdnc_d1_f1/DESIGN.md` or
`tensor_cuda/CHANGELOG.md`.

**Time limit (a budget, not a rail):** report 5 hours after launch, even if gates are left. Each gate writes its own
receipt, so a later round resumes from them. Order of work if time is short: P0, R1, R2, K1, D1, the G1 and G2
staging, T1, S1, the rest of the staging, the mutants, P5.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-b1`, at the commit that adds this order). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`: R1 and R2, inside the gated_delta_chunked code only;
- `tensor_cuda/tests/test_eng8h_host_guard.py`: R3's one literal, by program, only if the launch count changes;
- new files `tensor_cuda/tests/test_gdnc_b1f3_*.py` and `scripts/gdnc_b1f3_*.py`, and the folder
  `artifacts/gdnc_b1_f3/`;
- builds, exports, suite copies, references and scratch under `$TMPDIR`, which the lead sets to
  `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_b1f3` (on the NVMe, outside this worktree).
  Drop each tar once it is unpacked, and your own suite copies once S1 has its receipts; both are under `$TMPDIR`, so
  that is allowed.

**Read-only:**
- everything else here, and every other worktree;
- B1's build B and reference cache under `/mnt/ForgeRealm/tmp/gdnc_b1` (`gdnc_b1_B/` and `reference/`), and F2's
  reference arrays under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_b1f2`, pinned by
  `artifacts/gdnc_b1/BUILD_B.json`, `artifacts/gdnc_b1/REFERENCES.json` and `artifacts/gdnc_b1_f2/REFERENCES.json`;
- the production repository's pybind11 copy at `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tests/test_eng8h_host_guard.py`: R3 edits it by program only;
- `tensor_cuda/tensor_cuda/__init__.py` lines 1630 to 1655, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S1 only;
- the lead's dispatch logs under `logs/`, and `scratch/gdnc_d1/screened_unrun.py`;
- any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'`
  lists (the brackets keep this order itself off that list). Check each code file before opening it; never read,
  copy or edit one, apart from R3's program edit.
- **Scope of this rule:** it covers what you read into your own context: printing, paging, searching with shown
  matches, or editing a file by hand. Programs you run may read any file in their read set, data and receipts
  included, as long as they never print that file's contents to your context. Hashing a file is allowed.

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
- **Disk:** at sealing, the NVMe (`/mnt/ForgeRealm`) had about 210 GB free and `/` about 255 GB.
  - Check `df -h / /mnt/ForgeRealm` before each build or export.
  - Stop building below 40 GB free on `/`; stop exporting below 50 GB free on the NVMe.
  - Keep `artifacts/gdnc_b1_f3/` under 30 MB, and new reference arrays under `$TMPDIR` under 2 GB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. For R2 cite what the wider accumulation rests on
  (for example Higham, "The Accuracy of Floating Point Summation", 1993); for R1 the engine's own
  `apa_session_release` pattern and the CUDA stream-ordered allocator contract. Keep the earlier rounds' citations.
  No network, so mark outside citations "unverified — lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: G1 out error <= 3e-4; G2 dq, dk, dv <= 1e-3 and da, db <= 2e-3; G2 structural zero exactly
  0; G3 B1's bars; G4 and G7 bitwise; D1 ratios as stated and nulls 0; S1 and S2 as stated. Each one-sided.
- **L04:** n/a (no builder rungs; the C = 64 build is a comparison build, not a fallback).
- **L06:** n/a (the fixed numbers are the design's tolerances, B1's factors, F1's factor 10, the factor 3 fallback for
  mK8 with its stated basis, and the memory and disk floors).
- **L08:** F2's scripts are copied byte for byte first, and every changed line is listed in `L08.diff`.
- **L09:** G4 and G7 compare `numpy.ndarray.tobytes()`, no mask; G1 and G2 use the design's error metric over the
  whole tensor, no mask; G3 compares allocator readings as ints, no mask; D1 compares float64 arrays by the same
  metric; S1 and S2 compare the map from test ID to outcome from each run's pytest junit XML.
  - clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; P5's timing receipts are not compared;
    logs are not compared.
  - per-run ids: pids and temp paths in junit and logs: excluded; null pair B vs B -> pass, from B1's
    `artifacts/gdnc_b1/S1_NULL.json` (7,702 IDs identical); no new null run.
- **L13:** G7: additions excluded = none; compared set = whole set. S1 and S2: additions excluded = the files in the
  three `EXPECTED_CHANGES.json`; compared set = BASE's members only.
- **L14:** n/a (no gain gate; P5 is reported only).
- **L16:** the cheapest passes, and what excludes each:
  - a fix that only frees one of the two temporaries: T1's check covers every local array not returned, from P0's
    census;
  - a fix for da that clamps or zeroes it on strong tokens: G2's not-all-zero rule and the da bar against the
    unclamped float64 reference on X and Y rows;
  - a fix that only helps C = 128: G2 on build E3_64 on every row;
  - a fix that costs the existing rows: every earlier row stays under its bar, and G3, G4 and G7 are re-run.
- **L19:** G2's finite and not-all-zero rule, the structural zero of da at L = 1, and D1's null doubles.
- **L20:** shapes, lengths, chunk lengths, seeds and gate rows fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 5-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** the new rows' draws are fixed above and inside B1's refusal bounds; no exclusion.
- **L25:** G1 and G2 compare device fp32 with a float64 NumPy reference on the host fed the same fp32 operands; no host
  BLAS result enters the device side; G4 and G7 compare device with device.
- **L30:** n/a (no outside file is bound by hash; builds are bound by their module sha256s).
- **L32:** sizing: G3's rows are B1's; the worst case over GRM's range is 2,400, with 6,000 beside it. If R1 or R2
  changes workspace, the report gives the bytes per chunk and head, and G3's backward bar still applies.
- **L38:** inherited pins: `test_eng8h_host_guard.py:219` pins the launch count (R3 re-pins it by census if needed);
  `test_gdnc_b1f2_guard.py:17` pins `}` then `guard.restore(); return result;` at the end of `gdnc::run`, which a
  scope closing before the restore keeps; `test_gdnc_b1_refusals.py:16-17` pins the forward refusal messages, which do
  not change; F2's `artifacts/gdnc_b1_f2/GPU_LINES.json` pins F2's product file and scripts, so F2's runner refuses
  after this order's edits by design (F2's lines are not run; this order stages its own). Lead census:
  `rg -n 'gdnc_inputs|_gated_delta_chunked_backward|gated_delta_chunked|guard.restore' tensor_cuda/tests tests` -> 4
  hits: test_gdnc_b1_refusals.py:16-17 (above), test_apa_sp4g_a7.py:221 and test_dlpack.py:2030 (other ops' guards,
  unrelated); no other test reader.
- **L41:** mutant markers, as stated.
- **L44:** every number in the report comes from a receipt line.
- **L47:** the expected values name their receipts: the tolerances in `artifacts/gdnc_d1_f1/DESIGN.md` ("Tolerances
  for the build"); B1's card run at `f44864148`; the review's numbers at `artifacts/gdnc_b1_rev2/REVIEW.md`.
- **L48:** each staged line runs in its dry run exactly as written (same script, same argv, a plain subprocess from the
  worktree root) with `FORGE_GPU_DRY_RUN=1`, after its runner's preflight. The post-device steps are driven on
  constructed returns of the smallest shape at L = 1, of X1 and Y1 at L = 128 and of the 4B shape at L = 6,000;
  receipt list `artifacts/gdnc_b1_f3/VERDICT_FIXTURES.json`, with a terminal label per step. Each line's exit status
  is its job's.
- **L55 layouts:** cross-layout bar n/a (one layout, row-major contiguous); within-layout bytes G4 by construction, with
  F2's null pair; forward and loss bytes: the forward as G1, loss `sum(out x W)`; mutant mK8.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive:
  - a write needed outside the writable set;
  - any need to open a closed code file into your context;
  - any need to run GPU work;
  - R3's census disagreeing with the lint's count;
  - a mutant with no row or tensor that meets D1's rule.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L59:** "registered here, before any run" is proven by order: the rows and bars are this order's text at its commit
  (commit time from `git log -1 --format=%cI`); `DOUBLES.json` records `date` output written by the command that
  writes it; no device result of E3 exists before the lead's card run, whose runner records its own start time.
- **L64:** the reads are this worktree, build B, the two reference caches, and production's pybind11 copy; the suites
  read their own archives under `$TMPDIR`.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only.
- **L69:** existing ops' output bytes -> build B (G7); suite outcomes -> B's suite (S1, S2); autograd bytes -> the same
  build's direct VJP return and the null pair (G4); accuracy -> the float64 reference (G1, G2). One identity gate per
  class.
- **L70:** G1 and G2 compare the device with the float64 reference under the design's fixed tolerances, not two device
  computations; G4's flag-change rows keep F2's device null pair before their bound.
- **L74:** filter risk files not opened: as listed in "Do not open", with its scope. A SHIM-DONE exit=69 moves the
  order to a Claude seat, with no retry on Codex.
- **L79:** dry runs only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min >= 3 x the CPU-side time of the same steps, rounded up to 30 s (basis:
    `HOST_PROOF.json`); retry on rc 75 (lease busy) only: the same argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line x every G1 geometry prepared on the CPU build E3 up to the device call
    -> `artifacts/gdnc_b1_f3/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_b1_f3/LEASE_SIDE.json`.
- **L82:** the writable set above. The write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles: `kernels.cu` is edited only as R1 and R2 allow; `test_eng8h_host_guard.py` only by R3; the earlier
  rounds' tests run unchanged in S1 and S2; the earlier rounds' scripts are not edited (F3 works on its copies).
- **L103:** the build records carry the three tree maps.
- **L104:** each ratio in D1 is per tensor per case (one tensor of one registered row; no shared objects), N = 1
  tensor per check; the bars 10 and 3 act on one continuous error ratio, not on a count of events, so no event slack
  applies.
- **L105:** G1 and G2 one-sided against the float64 reference; formula `err(device) <= bar`. G3 one-sided against the
  design's formulas, as B1.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L114 GPU:** no RLIMIT_AS; lead scope MemoryMax=8G; peak host bytes under 6 GB per line, measured on the CPU side
  for each line and recorded in `HOST_PROOF.json`.
- **L117:** consumer GRM (mail `20261230-022929`); trained q, k, v, a, b; frozen A_neg, dt_bias, refused at the forward
  if they require grad, per that ruling; no initial state.
- **L118:** the P0 census.
- **L119:** n/a (the diff is product code; findings follow the review's rule: a blocking finding names its producing
  path).
- **L121:** n/a (no exclusion rests on a ratio).
- **L124:** timing assertions: as B1's P0 recorded; rule re-run 3 per class (a test that fails on one arm only is
  re-run alone up to 3 times on that arm and matches if a re-run passes), lanes S1 and S2, the GPU lane included.
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L126:** n/a (no live run writes to any root the suites read).
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/gdnc_b1_f3/REPORT.md`.
- **L128:** n/a (no arm-swapping runner: each build runs from its own git archive under `$TMPDIR`).
- **L146:** n/a (no new readout; the memory readout is ENG-GDNC-M0's, calibrated in its run 1).
- **L163:** scripts the seat writes or edits print paths via `str(path)` (absolute outside the worktree, never
  `Path.relative_to(ROOT)` on an outside path); static root guard: none in this repo; the verdict fixtures on the
  outside output paths under `$TMPDIR` companion -> seat.
- **L164:** floors guard builds, suites and exports (jobs over 1 GB, writes over 5 GB); on miss: wait 10 min in
  60-second steps, then STOP.
- **L165:** measured by G3 (residual not needed: G3 reads the engine pool's own counters around the op) before ruling;
  the whole-row fit stays M0's measurement.
- **L170:** quiet gate = before each P5 line, a 1-minute load under 18, waiting up to 5 minutes in 30-second steps;
  recorded: the load at start and end; a line that cannot meet it records "not timed" and is carried, never dropped.
- **L183:** n/a (no speed bar; P5 is reported only).
- **L189:** the suites run from clean git archives.
- **L190:** B and E3 run in the same lane, back to back.
- **L197:** ports: none; ruled functions: `gdnc::run`'s scratch and the gate adjoint kernels: grep `rg -n 'gdnc::run|reduce_rows|reverse_scan|guard.restore' tensor_cuda/tests tests` -> 2 hits, both unrelated (test_apa_sp4g_a7.py:221, another op's guard; test_dlpack.py:2030, a comment), plus test_gdnc_b1f2_guard.py:17, whose regex pins the restore form without the literal text, kept by a scope that closes before the restore; else STOP if a further hit needs an edit outside the writable set, otherwise list it and keep it working.
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_B1_F3.md`,
  0 hits.
- **L92:** n/a (no finite-difference gate; the design's finite-difference checks ran on the float64 reference in
  ENG-GDNC-D1-F1).
- **L145:** n/a (no finite-difference gate, as L92).
- **ID reuse:** `gdnc_b1_f3`, `gdnc_b1f3`, `ENG-GDNC-B1-F3`, the builds E3, E3_64 and M3, the rows Y1 to Y8, and mutant
  mK8 are new.
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- R1's and R2's changes, with their cost, and a design amendment text for R2;
- the mutant table with ratios and killing rows;
- the build module sha256s and each kernel's resource use;
- the GPU lines staged, with their dry-run rc and card budget;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
