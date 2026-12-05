# ENG6: int4 and embedding operands are checked, zero extents never divide, and failed frees are counted (implementing round)

Follows: ENG5 (production main `7a21f68e` carries ENG5-S; this branch starts there)
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`
(branch `eng6`, from production main `7a21f68e`, at the commit carrying this order). Edits, builds and CPU runs are
AUTHORIZED, limited to:
- `tensor_cuda/src/*.cu` and `tensor_cuda/src/*.cpp`: only the checks of parts Q, E, S and Z below, plus host helpers
  you add for them, and the one private diagnostic entry of S1;
- `tensor_cuda/include/tc/*.h`: only declarations of helpers you add;
- existing tests under `tensor_cuda/tests/`: only the changes R2 allows, each listed;
- the new `tensor_cuda/tests/test_eng6_*.py`, new sources under `tensor_cuda/tests/support/`, new `scripts/eng6_*.py`,
  and everything under `artifacts/eng6/` (no changelog file: your CHANGELOG entry goes in your final message);
- the build directory `tensor_cuda/build-eng6/` and the built module it installs into this worktree's package;
- `logs/eng6_*`, and scratch under `/tmp/eng6_*`. Point `TMPDIR` there for every command.

**Read-only:** every other file here; every other worktree (ENG5's `tensor_fork_apa_wt_eng5` is useful for tooling and
build commands; copy what you reuse into your own `scripts/eng6_*.py`); the production repository; and the consumer
roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepository`
(grep only, for the consumer lists).
**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.
**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them (Machine rules).

## Why

Recorded engine defects in production, each with no fix yet:

- **INT4-K0-UNWRITTEN** (found by ENG5): `int4_linear_fused` with K = 0 and M, N > 0 returns an output it never wrote.
- **INT4 operand guards** (TX3 finding 1, lead-verified on an older main; never merged): `int4_dequant`
  (`kernels.cu:4621`), `int4_linear` (`:4656`) and `int4_linear_fused` (`:4767`) check dtypes only. Nothing checks
  `group_size > 0` (`K / group_size` at `:4639` and `:4782`), `K % group_size`, the rank of `packed` and `scales`, or
  that `scales` and `zeros` are `[N, K / group_size]`. The kernels index `scales` by `n * G + g`, so an undersized
  `scales` is read past its end. The sub-byte path already has these checks: `validate_intn_weight`
  (`kernels.cu:5041-5073`), which refuses `in_features <= 0`.
- **EMBED-V0-DIV** (found by ENG5-F1): `embedding_forward` computes `row = weight.numel() / V` (`kernels.cu:5688`)
  before any check; `embedding_backward` does the same (`:5706`).
- **Embedding indices** (lead reading for this order): `embedding_forward` casts `idx` to `int64_t*` without checking
  its dtype (`:5697`), and `embed_fwd_kernel` reads `w[idx[i] * row + j]` with no range check (`:1862-1867`). An index
  tensor of another dtype is read past its end; an index outside `[0, V)` reads outside `weight`. The backward kernel
  adds into `gWf[idx[i] * row + j]` the same way (`:1869-1874`). The Python wrapper converts only non-Tensor indices to
  int64 (`tensor_cuda/__init__.py:1392-1395`). Voice's Kokoro engine (`kokoro_tc/model.py:802`, `:850`, `:862`) and
  GRAPA's model code call `tc.embedding`.
- **NATIVE-STORAGE-FREE-STATUS** (found by ENG5-S-REV1): `Storage::~Storage` calls `cudaFreeAsync` or `cudaFree`
  (`kernels.cu:545-546`) and discards the status. A failed free is invisible, and its error is left as the thread's
  last error, so a later entry's `cuda_check_last` can report it under the wrong name (ENG4-F3 measured that
  mislabel).
- **The class behind EMBED-V0-DIV and the earlier DIV0-LAST1:** a host division by an operand extent that can be zero.
  It has never been censused across the engine.

## Lead rulings (binding)

### Part Q: int4 operands

- **Q1.** `int4_dequant`, `int4_linear` and `int4_linear_fused` share one validator, modelled on
  `validate_intn_weight`. Before any allocation or CUDA call, it refuses with `RuntimeError` naming the entry and the
  operand:
  - `packed` not rank 2 or not uint8; `scales` not rank 2 or not float16;
  - `group_size <= 0`; `K = 2 * packed.shape[1]` equal to 0 (the intn wording: "in_features must be > 0");
    `K % group_size != 0`;
  - `scales` not `[N, K / group_size]`; a non-empty `zeros` not float16 or not `[N, K / group_size]`;
  - for the two linear entries, `x` of rank 0, or `x.shape[-1] != K`.
- **Q2.** K = 0 is refused, as the intn path refuses it. That fixes INT4-K0-UNWRITTEN: no entry returns an unwritten
  output.

### Part E: embedding

- **E1, metadata.** Before any allocation or CUDA call, `embedding_forward` refuses: `weight` of rank 0; `idx` not
  int64; and `V == 0` with a non-empty `idx` (every index is then out of range). `row` is the product of
  `weight.shape[1:]`, never a division. `V == 0` with an empty `idx` returns the empty result Build B's shape rule
  gives. `embedding_backward` computes `row` the same way.
- **E2, index range.** An index outside `[0, V)` (negative included) is refused by the call itself, with
  `RuntimeError` naming `embedding` and the first offending position and value. No kernel reads `weight` or writes the
  gradient outside its storage, for any index value. You choose the mechanism (for example a check kernel and one
  small readback). Record the reason in the report, and measure its cost (G7).
- **E3.** The backward never adds outside `gWf`, including when the index tensor is changed in place between forward
  and backward. Either the backward checks too, or you show from the code that it cannot see an index the forward did
  not check. Cite it.

### Part S: failed frees

- **S1.** `Storage::~Storage` checks the status of `cudaFreeAsync` and `cudaFree`. It never throws. A failure
  increments a counter and records the CUDA error name. Both are readable through one new private diagnostic entry,
  `_storage_free_stats`, beside `_dlpack_release_stats` (`bindings.cpp:2894`).
- **S2.** A failed free whose error is not sticky does not surface as an error of a later, unrelated entry: the
  destructor consumes its own error. A sticky error stays visible: it cannot be cleared, and later calls must keep
  failing. Show both cases with failure injection (G3).

### Part Z: zero-extent division census

- **Z1, census.** Write `artifacts/eng6/DIV_CENSUS.json`: every host-side integer division or modulo in
  `tensor_cuda/src/*.cu` and `*.cpp` whose divisor is an operand extent, a product of extents, or a value computed from
  them (`group_size` and `row` included). Give each its file:line and a class: `guarded` (cite the check that runs
  first), `cannot_be_zero` (with the reason), or `defect`.
- **Z2, fix.** Every `defect` row is fixed in this round. Before the division, either refuse with `RuntimeError`
  naming the entry and operand, or return the empty result the entry's shape rule defines, whichever Build B's other
  zero-extent paths of that entry do (cite one). A refusal of an input Build B serves correctly is a regression (R1).

### All parts

- **R1, accepted results unchanged.** For every input Build B accepts and computes correctly on CUDA operands, Build E's
  result is bitwise equal to Build B's (G4). No knob is added. An input that Build B served wrongly (an unwritten
  output, a read outside storage) may change to a refusal; each such row is listed in `INTENDED_CHANGES.json` before any
  after-run.
- **R2, existing tests.** An existing test that asserts a behaviour this order changes is edited to assert the new
  behaviour, with the same parametrization. Each edit is listed in `INTENDED_CHANGES.json` with the old and new
  assertion, before any after-run. No other existing test changes.
- **R3, order of checks.** The metadata refusals of Q1, E1 and Z2 run before ENG5's host-operand guard and before any
  CUDA call, so CPU tests can reach them with host tensors. An operand with admitted metadata still meets ENG5's guard
  unchanged.

## Gates

- **G1, CPU only** (`CUDA_VISIBLE_DEVICES` empty). Through the public Python API, with ENG3's CUDA call counter
  (`tensor_cuda/tests/support/cudart_count.c`):
  - every Q1 and E1 refusal, one row per clause and entry, refuses naming the entry and operand, with 0 CUDA calls;
  - every Z2 fix, one row each, gives its registered refusal or empty result with Build B's call count;
  - each admitted-metadata row (the smallest admitted shapes) reaches ENG5's host-operand refusal unchanged.
- **G2, GPU line, int4 and embedding results.** On CUDA operands, for registered shapes and seeds over every dtype each
  entry accepts (the GEMV and tile paths of `int4_linear_fused` both covered): Build E's outputs are bitwise equal to
  Build B's.
- **G3, GPU line, refusals and injection.**
  - Embedding indices of `-1`, `V` and `V + 1000` at the first, a middle and the last position refuse naming the
    position and value. No out-of-bounds access happens: show it with a guard allocation around `weight` whose bytes are
    unchanged afterwards, or with another method you justify.
  - A preload library built from a new tracked source under `tests/support/` makes `cudaFree` and then
    `cudaFreeAsync` return a non-sticky error once. Build B: the counter is absent and a later entry's check reports
    the error under its own name. Build E: the counter reads 1 with the error name, and the later entry runs clean.
  - A sticky error is not cleared by Build E's destructor.
- **G4, no regression.** Production's test suite, per test ID, Build B against Build E, on CPU, and staged as GPU lines.
  Outcomes are identical except the intended changes listed before the after-run, each with its ruling.
- **G5, mutants** (validity of the new tests). Each one fails its named assertion in `artifacts/eng6/MUTANTS.json`,
  written before any mutant runs:
  - `m01_group_size_unchecked`: Q1 drops `group_size <= 0` (G1);
  - `m02_scales_shape_unchecked`: Q1 drops the `scales` shape clause (G1);
  - `m03_idx_dtype_unchecked`: E1 drops the int64 clause (G1);
  - `m04_row_by_division`: `row` is computed as `weight.numel() / V` again (G1, the V = 0 rows);
  - `m05_range_check_skipped`: E2's check does not run (G3, staged GPU line);
  - `m06_free_status_dropped`: S1 discards the status again (G3, staged GPU line);
  - `m07_error_not_consumed`: S2's consumption is removed (G3, staged GPU line);
  - `m08_one_div_fix_reverted`: one Z2 fix is reverted (G1).
- **G6, scope.** Writes only in the writable set. No GPU use. No git writes, nothing deleted.
- **G7, embedding cost (reported, not a bar).** A staged GPU line times `tc.embedding` forward on Build B and Build E
  at consumer shapes: Kokoro-like (`[1, T]` indices, T in {64, 256, 512}, rows 512 and 768) and GRAPA-like
  (`[8, 4096]`, row 1024), 5 paired repeats each. Report the added time per call. The lead takes the numbers to Voice
  and GRAPA before any promotion.

**Registered acceptance:** the seat's part passes when G1, G4's CPU half, the CPU-killable mutants, G6 and the Z1 census
pass, and G2, G3, G4's GPU half, G7 and the GPU mutants are staged and dry-run clean. The round is ACCEPTED when the
lead's GPU lines pass too. Then a cross-model (Codex) review follows. This is an infrastructure change: promotion needs
the owner's verbatim approval and the review receipt.

## Builds

- **Build B:** this branch's base, production main `7a21f68e`, default configuration.
- **Build E:** this round's tree.

Build both out of tree under `tensor_cuda/build-eng6/`, the way ENG5 built its arms (`artifacts/eng5/REPORT.md` in
`tensor_fork_apa_wt_eng5` records the commands). Each build receipt records the module sha256 and a sha256 map of every
engine source (`tensor_cuda/src/`, `tensor_cuda/include/`, `tensor_cuda/tensor_cuda/`).

## Mechanism & scope

- **Measures:** whether the int4 and embedding entries refuse every operand they cannot compute before any work, with
  no read or write outside storage; whether host divisions by zero extents are gone; whether a failed free is counted
  and kept from mislabelling a later entry. Device results for accepted inputs stay bitwise unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6/tensor_cuda/src/kernels.cu`
  at `7a21f68e` (`validate_intn_weight` at `:5041-5073`, the model for
  Q1; `Storage::~Storage` at `:515-549`; ENG5's guard comments), and ENG5's `artifacts/eng5/REPORT.md` in
  `tensor_fork_apa_wt_eng5` (the operand contract it shipped).
- **Exercises:** the three int4 entries, both embedding functions and their kernels, the Storage destructor, every Z1
  site; Builds B and E plus mutant builds; CPU tests with no visible GPU and the CUDA call counter; staged GPU lines for
  G2, G3, G4, G7 and the GPU mutants.
- **Does not cover:**
  - TX3's other findings (the exact int4 oracle, test tolerance wording, dtype strings), which stay with TX3;
  - `intn_*`, `mxfp4_*` and `w8a16_matmul`, except Z1 rows in them;
  - device-side divisions inside kernels;
  - kernel numerics, performance beyond G7, and promotion.
- **Required evidence:** `DIV_CENSUS.json`; the diff; Build B, Build E and mutant build receipts with module sha256s;
  G1's CPU result; `MUTANTS.json` and `MUTANT_RESULTS.json`; `INTENDED_CHANGES.json`; G4's CPU per-ID before and after;
  the staged GPU lines with their dry-run exits; the consumer lists (Part E and the int4 entries).
- **Operand census:** every operand of the three int4 entries and both embedding functions; every Z1 site; the
  consumer call sites of `tc.embedding` and the int4 entries (grep).
- **Baseline isolation:** Build B is the reference for G2, G3's Build B side and G4. Production is read-only.
- **Forbidden configuration:**
  - any change to a result Build B computes correctly on CUDA operands;
  - a refusal that runs after a CUDA call (R3);
  - a check that clamps or wraps an index instead of refusing it;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds and any job over 1 GB run in their
  own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`. Start one only
  with `MemAvailable` at or above 12 GB.
- **Time:** every command under 30 minutes, except builds (under 60). Long commands run detached and are waited on in
  the foreground with `timeout <n> tail --pid`. The round's ceiling is 6 hours of wall time.
- **Disk:** stop if `/mnt/ForgeRealm` has under 40 GB free.
- **GPU:** GRAPA has priority on the GPU. You run no GPU work of any kind:
  - never call a GPU step function directly, never run `compute-sanitizer` (it removes `CUDA_VISIBLE_DEVICES` from its
    target, so its target sees the GPU), and never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours;
  - a smoke of a staged line is its `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  Stage each GPU line as one command in `artifacts/eng6/GPU_LINES.json`, in this form:
  `forge-gpu-run --min <measured or estimated seconds, at most 480> --max 540 --label eng6-<line> -- timeout <≤500>s ...`.
  Each line must fit in 500 seconds; split any that would not. Every step script a line runs starts, before it imports
  the engine or any CUDA library, with
  `if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")`.
  Each line writes its result under `artifacts/eng6/gpu/<line>/`, and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are cmake, nvcc, gcc (for the preload sources), pytest, python3 with NumPy and
  `forge-gpu-run`. Run each with `--version` (or `--status --min 30 --max 540`) first.
- **L02:** GPU lines carry an explicit `--min`. Each lane's smoke is its dry run.
- **L03:** n/a (no share is gated).
- **L04:** no fallback is added. A bad operand is refused, never repaired or clamped.
- **L07:** n/a (no prediction is registered).
- **L08:** builds go to `tensor_cuda/build-eng6/`, receipts to `artifacts/eng6/`, and scratch to `/tmp/eng6_*`.
- **L09:** clock files: none compared. G2 and G4 compare outputs per element on same-width unsigned views after dtype and
  shape checks, and test outcomes per ID. Logs and timings are never compared.
- **L10:** results on CUDA operands are held to identity with Build B (R1, G2, G4).
- **L12:** the inherited gates are production's test suite per ID. Intended changes are listed before the after-run,
  each with its ruling (R2).
- **L14:** n/a (no gain gate; G7 is reported only).
- **L15:** n/a (no threshold is fitted).
- **L16:** the cheapest passing work would add the named checks only to the paths an existing test calls, or check
  `idx` on the host only for host-side indices. Excluded by G1's per-clause rows over every entry, G3's device-index
  rows, the Z1 whole-tree census, and mutants `m01` to `m08`.
- **L17:** n/a (no visual or experiential output).
- **L18:** n/a (no owner requirement is implemented behind an option).
- **L19:** every bitwise comparison first checks that each side is nonzero and non-constant, at full width.
- **L21:** the remote is public. No personal names, no raw quotes, and home paths as `$HOME/...`. `*.json` is
  git-ignored in this repository; the lead force-adds the receipts after screening. The registration is this order,
  tracked under `orders/`.
- **L22:** G1's shapes, G2's shapes and seeds and G3's injected calls are defined by this order and your
  `MUTANTS.json`; inputs use recorded seeds.
- **L25:** each build runs in its own process, with the same inputs from the same seeds, compared afterwards.
- **L31:** n/a (no arm tests an alternative to an owner requirement).
- **L32:** n/a (no bounded buffer and no sizing figure).
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The review that follows is Codex, so it is cross-model.
- **L35:** your registrations (`MUTANTS.json`, the census, the intended-change list) may fix cases and seeds. They may
  not remove, narrow or reclassify anything a gate covers. If a clause cannot hold as written, stop and report RED.
- **L37:** n/a (no knob, lever or spec key is added).
- **L38:** existing tests change only as R2 allows, each listed.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng6_*`. The engine's
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm` files (TERRAIN-TEST-WRITES). Restore those files
  afterwards from git (read-only git: `git show HEAD:<path>` into the file), or exclude that file and list it.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs. Show that each
  killing test executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L47:** the mutants' expected failures come from this order, never from this round's runs.
- **L48:** every GPU line is staged to run as written, from the worktree root, through the real `forge-gpu-run`. Before
  staging, drive each line's post-device code (readback, comparison, verdict) on constructed results of each dtype and
  shape class it will see, including the smallest, and list those steps in `GPU_LINES.json`. No trailing command
  masks a line's exit.
- **L53:** n/a (nothing is built or proven for another project's run; Voice and GRAPA are named as consumers).
- **L55:** for one witness per Z1 class, show the site, its divisor, the class and the check or reason.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** G1 runs with `CUDA_VISIBLE_DEVICES` empty. No child of yours removes or overrides it, and
  `compute-sanitizer` is never run by you.
- **L60:** the boundary census is Q1's and E1's clause list plus `DIV_CENSUS.json`. For each of the five functions,
  record device placement, dtype, rank, extents, every integer product and quotient, and every dimension at zero (one
  at a time), each as guarded, cannot be violated (with the reason), or fixed here.
- **L64:** reads are this worktree, ENG5's worktree for tooling and receipts, and the three consumer roots (grep only).
  The inherited suite reads what it reads; record the paths it reads outside the worktree in one CPU run under a read
  audit (an audit hook on `open`), with counts.
- **L65:** leave-and-list form for any file you would remove.
- **L67:** builds go to `tensor_cuda/build-eng6/`; ENG4's whole build tree with all its arms and mutants was 989 MB
  (`du -sh`, 2026-11-23). Free space at sealing: 107 GB on `/mnt/ForgeRealm` (`df -h`, 2026-11-30 10:5x). Check before
  each build and stop below 40 GB.
- **L69:** one reference per operand class:
  - results on CUDA operands -> Build B (G2, G4);
  - metadata refusals -> this order's clauses (G1);
  - index range -> `[0, V)` (G3);
  - failed frees -> Build B under the same injection (G3);
  - test outcomes -> Build B per ID (G4).
- **L74:** plain wording. These are engine operand checks, status checks and their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run (`m05`, `m06` and `m07` as staged GPU lines).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check. Use it once per staged line.
- **L81:** Build B's sides are recorded by this round, not taken from earlier receipts. ENG5's and TX3's findings are
  cited for what they recorded; this round re-measures each.
- **L82:** `grep -nE "(/|%) *(group_size|row|V|K|N|S|D|G)\b" tensor_cuda/src/*.cu tensor_cuda/src/*.cpp` (73 lines at
  `7a21f68e`) and `grep -nE "numel\(\) */ *[A-Za-z_]" tensor_cuda/src` (11 lines) start the Z1 census; it is not limited
  to them.
- **L89:** evasion: an int4 or embedding path reachable under another name (`Embedding.forward`, `int4_grad`'s
  dequant, `ops::` callers in C++). Excluded by placing the checks in the C++ functions the bindings call, so every
  caller gets them, and by listing every in-repo caller in the census. Control: `m01` and `m03`.
- **L90:** roles: product (in-repo C++ and Python callers), test (existing tests), consumer (Voice, GRAPA and GRM sites,
  read-only), and harness (your scripts). Record the count per role. Product callers and consumer sites are not
  edited. If a consumer site passes an operand this round refuses (for example int32 indices, or `group_size` 0), stop
  and report RED with the call site: that is a lead ruling, not a seat decision.
- **L99:** the rulings rest on these lead readings at `7a21f68e`, run before sealing:
  - `kernels.cu:4621` `int4_dequant`, `:4656` `int4_linear`, `:4767` `int4_linear_fused` check dtypes only;
    `validate_intn_weight` is at `:5041-5073`;
  - `:5686-5702` `embedding_forward` (`row = weight.numel() / V` at `:5688`); `:5703` `embedding_backward`
    (`:5706`); `embed_fwd_kernel` and `embed_bwd_kernel` at `:1862-1874`;
  - `:515` `Storage::~Storage`, with the frees at `:545-546`;
  - `bindings.cpp:2349` binds `embedding` to `ops::embedding`; `:2359` binds `int4_linear_fused`;
    `_dlpack_release_stats` is at `:2894`;
  - across `tensor_cuda/src/*.cu` and `*.cpp`: 8 `cudaMemcpy(`, 139 `<<<` launches and 124 `cuda_check_last(` calls
    (grep counts).
  Seat check that runs first: re-run these readings and record any difference.
- **L102:** no generated file or registry depends on the writable files.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt, and
  the receipt carries the full-tree source sha256 map.
- **L104:** no ratio or fraction bar. Every gate is exact (per clause, per test ID, per injected call); G7 is reported.
- **L109:** your helpers run as `python3 -B -P` (or `-I`). List every `.py` you wrote, and confirm none shares a
  standard-library module name.
- **L111:** n/a (no storage design is emulated).
- **L114:** big jobs run in the seat's own systemd scope (`MemoryMax=12G`); none needs systemd beyond that (Claude
  seat). L114 GPU: no RLIMIT_AS; lead scope `MemoryMax=12G` with `OOMPolicy=continue`; peak host bytes per line listed
  in `GPU_LINES.json`.
- **L117:** n/a (no gradient formula is implemented or changed; E3 checks the backward's index bounds only).
- **L118:** the consumers of the changed checks are the census's product callers, tests and consumer sites, and every
  Z1 site.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`, so a retry can move it first.
- **L125:** every staged line names its step script, and `GPU_LINES.json` cites the file:line where that script runs
  `forge-gpu-lease-check --require-held` before any engine or CUDA import.
- **L128:** the seat's suite runner installs each build's module (`tensor_cuda/tensor_cuda/_tensor_cuda*.so`) into this
  worktree's package, temporarily written and restored; scope checked by sha256 after restore.
- **L127:** Claude seat: your final message is the report (the sections under Done); the lead files it as
  `artifacts/eng6/REPORT.md`. Structured receipts are written by you.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes, in the leave-and-list form. Never kill a process you did not start.
- **Lean code:** no comment says what a section does or why it is correct. Allowed: a bare order tag where a line would
  otherwise look wrong (`// ENG6 E2`), an outside fact the code cannot show, and the Prior Art Directive's code-site
  citation. The why goes in your final message as a `tensor_cuda/CHANGELOG.md` entry (date, order id, what changed,
  the ruling, commit left blank); the lead appends it at merge.
- **Prior Art Directive:** annotate each code site and the report. Known: PyTorch's embedding index check ("index out
  of range in self") and device-side asserts; the CUDA runtime's error model (returned status, sticky versus non-sticky
  errors, `cudaGetLastError`); GPTQ/AWQ-style group-quantized int4 layouts (the `[N, K / group_size]` scales);
  LD_PRELOAD interposition with `dlsym(RTLD_NEXT)` (as in ENG3's counter); mutation testing (DeMillo, Lipton and
  Sayward, 1978). Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- G1 to G7, each PASS, FAIL, STAGED or REPORTED;
- the Z1 census summary (count per class) and every `defect` row with its fix;
- E2's mechanism and the reason for it;
- the diff summary;
- every module sha256;
- G4's CPU per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the consumer lists;
- the CHANGELOG entry;
- the deviations;
- every file written.
