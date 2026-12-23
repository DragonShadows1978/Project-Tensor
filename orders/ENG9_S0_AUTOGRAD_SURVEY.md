# ENG9 S0-A: survey of the three open autograd defects on production main, and a draft of their fix round (CPU, read-mostly)

**Dispatched 2026-12-21** on branch `s0-1221`, from production main `6f23891f7` (ENG8 merged, engine `557187c1`). This
is a survey round: it writes a design draft for the lead. It registers nothing, changes no product code and runs no GPU
work.

## Why

TensorCUDA writes its own backward passes; the owner's direction is "we write our own backwards pass", and the
standing goal is zero known defects. ENG8 (merged 12-18) registered three autograd defects as successors, each parked
because it is an engine design change that needs a census first. The lead needs, per item, a reading at this base, a
census, a witness design and a fix design, so the implementing round (ENG9) can be registered from facts.

The items, as recorded in the lead ledger (cites are from older bases; re-locate each at this base):

1. **ENG-SAVED-VERSION** (registered 12-15 from ENG8A-REV4-F01). Autograd closures capture saved NDArrays, which share
   storage with the caller's tensors, and nothing checks their revision at backward time. Every op whose backward
   reads a saved input (mul, div, matmul and others) can give a silently wrong gradient after an in-place write to that
   input between forward and backward. PyTorch raises there, through saved-tensor version counters. ENG8-A's rulings
   for `nan_to_num` took the mask "at forward time" for this reason (R-L1, `artifacts/eng8a_f4/`).
2. **ENG-FROZEN-ACCUM** (registered 12-15 during ENG8H-F3). Op closures call `accumulate_grad` on every operand, so an
   operand that was frozen when the op ran (for example `a + b` with `a.requires_grad=False`) still receives a
   `.grad`. This has been the behaviour from Build B to G; PyTorch gives frozen tensors no gradient.
3. **ENG-GRADMODE-GLOBAL** (registered 12-15 during ENG8A-F5). Grad mode is one global atomic, overridden only inside
   a VJP callback (`tensor_cuda/src/autograd.cpp`, `g_grad_enabled` and `callback_grad_mode`). Any decision that reads
   it more than once is racy under concurrent toggles from several threads. Known instance: `functional.py` reads
   `is_grad_enabled()` and `requires_grad` in Python to route gradients (ENG8A-F5's census of split grad-mode
   decisions is under `artifacts/eng8a_f5/`). The root fix is a thread-local grad mode, as PyTorch has.

A parallel seat surveys the other open engine rows (order `ENG9_S0_BACKLOG_SURVEY.md`); leave those out except where
an item above touches the same lines.

## The task

Write `docs/ENG9_S0_AUTOGRAD_SURVEY.md`, citing `file:line` at `6f23891f7` for every fact, with one section per item:

1. **Still live?** Re-locate the code and say whether the defect is present at this base, with the lines that show it.
2. **Census.**
   - Item 1: every op closure that reads a saved operand in its backward (which operands, which ops), and every entry
     that writes a tensor's storage in place (Tensor methods, `functional` and `nn` helpers, bindings such as
     `write_rows`, and any existing modified-marking call). Record each with its role (product, test, consumer,
     harness) and a count per role.
   - Item 2: every op closure and the operands it accumulates into, with whether it checks `requires_grad` first.
   - Item 3: every read of the grad mode (C++ and Python), with whether a decision reads it more than once, and every
     place the engine or a consumer runs autograd from more than one thread.
3. **Producing path.** Who can reach it: in-repo callers, and the consumer roots `/mnt/ForgeRealm/Project-Voice`,
   `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepositoryMemory` (grep only; Voice trains the Kokoro
   decoder through TensorCUDA's backward). Name the call sites or write "not found". For item 2, say whether any
   consumer reads `.grad` of a frozen tensor today (a fix would change what it sees).
4. **Witness design.** The smallest test that fails on this base and passes after the fix. Say whether it can run on
   CPU with the GPU hidden (the host-memory stand-ins under `tensor_cuda/tests/support/` and ENG3's call counter
   `cudart_count.c`) or needs a GPU line. Item 3's witness must be deterministic (for example a barrier that forces the
   interleaving), never a timing race.
5. **Fix design and the rulings it needs.**
   - Item 1: where the counter lives (Storage or NDArray, and views), which entries bump it, what backward does on a
     mismatch (the error text), and the cost per op.
   - Item 2: the rule for which operands get a gradient (frozen at forward time, as ENG8-A's R-L1 took the mask), and
     what changes for leaf and non-leaf tensors.
   - Item 3: a thread-local mode with the global setter's meaning kept or changed, and how the Python context managers
     map onto it.
   Mark every choice that needs a lead ruling, and say which choices change a consumer-visible result.
6. **Risk to consumers.** For each fix, which consumer call sites could see a new error, a changed `.grad` or a changed
   result.
7. **A draft order** for the implementing round (or two, if the items split cleanly), in the house form: writable set,
   lead rulings, gates, mutants (each with the assertion that kills it), CPU versus GPU lines, a cost forecast, and a
   registration checklist the lead can finish.
8. **Prior art** for each fix design, with what is taken and what is new. Unverified items are marked "lead to check".
   The engine stays ours: PyTorch is prior art to cite, never a dependency.

You may run CPU probes (GPU hidden) against a module you build yourself from this base out of tree under
`tensor_cuda/build-eng9s0a/`, and read-only probes against nothing else. A build is optional; say whether you built.

## Mechanism & scope

- **Measures:** nothing scientific. The deliverables are per-item facts at this base, censuses, witness and fix designs,
  and a draft order.
- **Mechanism doc:** `tensor_cuda/CHANGELOG.md` (the shipped autograd and BWD contracts, ENG8-A's entries included)
- **Exercises:** reading engine sources, tests, the ENG8-A receipts and review reports; static censuses; at most a few
  CPU probes with the GPU hidden.
- **Does not cover:**
  - any fix;
  - GPU work;
  - the other open engine rows (parallel seat);
  - promotion.
- **Operand census:** the three items above; the consumer roots by grep.
- **Baseline isolation:** production main `6f23891f7` as checked out here is the only base.
- **Required evidence:** the survey document with `file:line` cites, the census outputs under `artifacts/eng9_s0a/`,
  and any probe receipts.
- **Forbidden configuration:**
  - edits to product code or existing tests;
  - writes outside the writable list;
  - GPU;
  - git writes;
  - deleting anything yourself.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`
(branch `s0-1221`). Writes are AUTHORIZED in:
- `docs/ENG9_S0_AUTOGRAD_SURVEY.md`;
- `artifacts/eng9_s0a/` (new);
- `tensor_cuda/build-eng9s0a/` (new, optional);
- scratch under `/tmp/eng9s0a_*`. Point `TMPDIR` there.

**Shared worktree.** One other survey seat works in this worktree at the same time, writing only
`docs/ENG9_S0_BACKLOG_SURVEY.md`, `artifacts/eng9_s0b/` and `tensor_cuda/build-eng9s0b/`. Never write, move or build in
its paths, and never build into the package directory `tensor_cuda/tensor_cuda/` (an out-of-tree module is loaded by
path or `PYTHONPATH` from your build directory).

**Read-only:** everything else here; every other worktree; the production repository; the consumer roots (grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git is allowed). No subagents. No background waits. Every command under 30 minutes (builds
  under 60), with `timeout` and `nice -n 19`.
- Builds run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50`,
  started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run probes with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm` before a build; stop building below 40 GB free.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and
  list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots
  named here.
- **Lean code:** the draft order tells its seat that the why goes in `tensor_cuda/CHANGELOG.md`, not in code comments.
- **Your final message is the report.** If a document write is refused, put the full survey in the final message.
- **Prior Art Directive:** as in AGENTS.md.

## Registration checklist (order-lint)

- **L01:** the instruments are python3, grep, and (optionally) cmake, nvcc and gcc for a CPU-probe build. Run each
  with `--version` before use and record it.
- **L02:** n/a. No GPU line is staged or run. The draft order says how each proposed GPU line will be smoked.
- **L05:** n/a. No attribution claim is made.
- **L08:** n/a. No script is copied; any helper is new and lives under `artifacts/eng9_s0a/`.
- **L09:** n/a (no identity comparison is gated; clock files none). Any probe comparison is per element on same-width
  unsigned views, after dtype and shape checks.
- **L16:** the cheapest passing survey restates the ledger's three paragraphs without reading this base. Excluded:
  every fact carries a `file:line` at `6f23891f7`, and each census is re-taken with its counts.
- **L19:** any probe array is checked nonzero and non-constant before a comparison.
- **L21:** the fork is local, but write as if public: no personal names, home paths as `$HOME/...`.
- **L40:** pytest, if you run any, uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9s0a_*`.
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm`: do not run it.
- **L41:** n/a. No mutant runs. The draft names, for each proposed mutant, the assertion that kills it and how a
  later round shows the killing test executes the mutated line.
- **L55:** for each item judged live, show one instance: the entry, the operand or state, and the line where the defect
  acts.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L65:** no deletes, as stated.
- **L82:** the writable set is new paths only; no product code is edited. Start item 2's census from
  `grep -n "accumulate_grad" tensor_cuda/src/*.cpp tensor_cuda/src/*.cu tensor_cuda/src/*.cuh`.
- **L20:** n/a. No parameter is calibrated; "smallest test" means fewest operations, not a tuned value.
- **L46:** n/a. No confinement gate runs.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` before the first probe, record hits;
  guard: no probe imports a file with a hit; compute-sanitizer never run.
- **L67:** no line keeps receipts beyond text censuses and at most one CPU build (about 1 GB). `df -B1 /mnt/ForgeRealm`
  at sealing, 2026-12-21 01:30 EST: about 56 GB free. Stop line 40 GB before a build: on a miss, skip the build and
  survey statically.
- **L81:** every expectation the draft takes from ENG8-A receipts gives a 'source records: ...' line naming the call
  and which of dtype, values, shape and device that receipt captured.
- **L89:** n/a for this survey (no guard runs). The draft's rules answer L89 themselves (aliases, views, `Tensor`
  methods and properties, the second module).
- **L90:** each census records each caller's role (product, test, consumer, harness) with a count per role.
- **L99:** the item citations above are as recorded at older bases; the seat re-locates each first. A failed
  re-location defers that item and is reported, not a STOP.
- **L109:** your helpers run as `python3 -B -P` (or `-I`); none shares a standard-library module name.
- **L114:** big jobs (a build) run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat);
  L114 GPU: n/a (no GPU line).
- **L117:** the draft names the trained operands of each consumer that trains through TensorCUDA (Voice's Kokoro
  decoder first), so the fix round's gates cover the operands that really receive gradients.
- **L118:** the draft lists every existing gate, test and line that consumes `.grad` of an op's operands, before any
  rule changes which operands get one.
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/eng9_s0a/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard a build (a job over 1 GB); on miss: wait 20 min in 60-second steps, then STOP the build
  (skip it and survey statically). Static reading and censuses are not gated.

## Done

Your final message gives:
- the path and sha256 of `docs/ENG9_S0_AUTOGRAD_SURVEY.md`;
- per item: live / fixed / changed, the census counts, the producing path, the witness kind (CPU or GPU), and the
  rulings it needs;
- the draft order(s) in brief, with the cost forecast;
- the deviations;
- every file written;
- a "Prior art" heading.
