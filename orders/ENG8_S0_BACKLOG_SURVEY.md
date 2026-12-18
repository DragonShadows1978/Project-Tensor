# ENG8 S0: survey of the open engine defects on production main, and a draft of the next fix round (CPU, read-mostly)

**Dispatched 2026-12-14** on branch `s0-1214`, from production main `6b5c257a5` (APA-DS1DEF merged). This is a survey
round: it writes a design draft for the lead. It registers nothing, changes no product code and runs no GPU work.

## Why

The standing goal for TensorCUDA is zero known defects. Seven recorded engine defects are still open on production
main. Each was found by an earlier round and parked as out of that round's scope. Their citations were taken at older
bases and line numbers have moved. The lead needs, per item, a fresh reading at this base and a fix design, so the next
implementing round (ENG8) can be registered from facts.

The items, as recorded (old citations; re-locate each at this base):

1. **HOST-COMPUTE-HMM.** Public compute entries pass a host tensor's pointer into kernels; that works only because this
   machine's driver has HMM. ENG3's census counted 172 such entries. ENG5 tried host guards (branch `eng5`, worktree
   `tensor_fork_apa_wt_eng5`, receipts under `artifacts/eng5/`) and its Part H was parked after three Codex reviews
   (`eng5rev1` 51182b7f7, `eng5rev2` fb10c24b4, `eng5rev3` 0764373c9): the guards and their empty-operand predicates
   refused calls Build B served with no CUDA call (over-refusal), and Build B's async launch on freed host memory
   corrupted the heap. ENG5's status-check part (ENG5-S) was merged; Part H was not.
2. **PACKED-CURRENT-DEVICE.** Compact `packed_prepare` and `packed_append` allocate and launch on the caller's current
   device with no check that it is the operand's device and no switch and restore. EB3 and EB4 do switch and restore.
3. **ENG-STALE-LAST-ERROR.** After a checked engine failure, the CUDA runtime's per-thread last-error slot keeps the
   error (production's `check_cuda_status` never reads the slot, by ENG4-F3's design). The next `cuda_check_last` in
   the same thread may then report it against an innocent op. Witness recorded on 12-01: a refused
   `cudaMemcpy2DAsync` in `apa_spq1_pack_pitched` left error 906 in the slot.
4. **ENG7REV-F04.** Causality passed through `attn_mask` with `is_causal=False` (the composed path in
   `functional.py`; a consumer builds a sliding band this way) still lets a future non-finite V turn earlier rows NaN.
   Proposed successor: take the masked set from the mask's `-inf` entries.
5. **ENG7REV-F05.** The engine's `causal_pv` has no Python binding, so a consumer that follows the blend kernels with
   its own `tc.matmul` keeps the exposure ENG7 closed elsewhere. Proposed successor: bind `tc.causal_pv`.
6. **ENG6-TEST-FIXED-TMP.** `test_eng6_operand_contracts.py` compiled its call-counter preload into a fixed `/tmp`
   folder (seen 12-02); concurrent runs could collide. Proposed fix: compile into pytest's `tmp_path`.
7. **ENG7REV2-ITEMS** (hardening and text, no producing path): F01 the SB2 text in `core.h` still describes the
   removed gather and skinny GEMM; F02 `kSparseGatherBudget` / `gather_bytes` price a buffer the sparse path no longer
   allocates; F03 one block per row carries long rows (cost only, measure before changing); F04 the refine header
   assumes `blockDim % 32 == 0` (a `static_assert` was suggested); F05 the W1 kernel witness has one pair per block;
   F06 the code-site citation omits the warp reduction prior art.

Narrowing residuals (ENG-NARROW-RESIDUALS) are surveyed by a parallel seat (order `NARROW_S0_SURVEY.md`); leave them
out except where an item above touches the same lines.

## The task

Write `docs/ENG8_S0_SURVEY.md`, citing `file:line` at `6b5c257a5` for every fact, with one section per item:

1. **Still live?** Re-locate the code. Say whether the defect is present at this base, fixed, or changed, with the
   lines that show it. For item 1, re-take the count of public compute entries that reach a CUDA call with a host
   operand (a static census, like ENG3's and ENG5's H1; reuse `scripts/eng5_*.py` from `tensor_fork_apa_wt_eng5` by
   copying it into `artifacts/eng8_s0/`, byte for byte, with sha256 and every changed literal listed).
2. **Producing path.** Who can reach it: in-repo callers, and the consumer roots `/mnt/ForgeRealm/Project-Voice/engine`
   and `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepositoryMemory` (grep only). Name the call
   sites or write "not found".
3. **Witness design.** The smallest test that fails on this base and passes after the fix. Say whether it can run on
   CPU with the GPU hidden (`CUDA_VISIBLE_DEVICES` empty, with ENG3's CUDA call counter
   `tensor_cuda/tests/support/cudart_count.c`) or needs a GPU line. For item 3, design the refused-call-then-checked-op
   witness. For item 1, explain how the witness avoids running Build B's host launch on freed memory (ENG5-F2's heap
   corruption).
4. **Fix design and the ruling it needs.** For item 1, read ENG5's three review reports and say which of their
   BLOCKER classes a new design must avoid, and propose a guard rule that never refuses a call Build B serves with no
   CUDA call. For item 3, lay out the two options (consume the slot after a checked failure, or keep ENG4-F3 and
   document) with what each changes for callers. For item 4, state the masked-set rule and which entries and
   consumers it touches.
5. **Risk to consumers.** For each fix, which consumer call sites could see a changed result or a new refusal.
6. **A draft order** for an implementing round (or two, if the items split cleanly), in the house form: writable set,
   lead rulings to make, gates, mutants (each with the assertion that kills it), CPU versus GPU lines, a cost forecast,
   and a registration checklist the lead can finish. Mark every choice that needs a lead ruling.
7. **Prior art** for each fix design, with what is taken and what is new. Unverified items are marked "lead to check".

You may run CPU probes (GPU hidden) against a module you build yourself from this base out of tree under
`tensor_cuda/build-eng8s0/`, and read-only probes against nothing else. A build is optional; say whether you built.

## Mechanism & scope

- **Measures:** nothing scientific. The deliverables are per-item facts at this base, witness and fix designs, and a
  draft order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng5/artifacts/eng5/REPORT.md`
  (the parked host-guard round), and `tensor_cuda/CHANGELOG.md` at this base (the shipped ENG1 to ENG7 contracts).
- **Exercises:** reading engine sources, tests, ENG3/ENG5/ENG6/ENG7 receipts and review reports; static censuses; at
  most a few CPU probes with the GPU hidden.
- **Does not cover:**
  - any fix;
  - GPU work;
  - the narrowing residuals (parallel seat);
  - promotion.
- **Operand census:** the seven items above; the consumer roots by grep.
- **Baseline isolation:** production main `6b5c257a5` as checked out here is the only base.
- **Required evidence:** the survey document with `file:line` cites, the census outputs under `artifacts/eng8_s0/`,
  and any probe receipts.
- **Forbidden configuration:**
  - edits to product code or existing tests;
  - writes outside the writable list;
  - GPU;
  - git writes;
  - deleting anything yourself.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `s0-1214`). Writes are AUTHORIZED in:
- `docs/ENG8_S0_SURVEY.md`;
- `artifacts/eng8_s0/` (new);
- `tensor_cuda/build-eng8s0/` (new, optional);
- scratch under `/tmp/eng8s0_*`. Point `TMPDIR` there.

**Shared worktree.** Two other survey seats work in this worktree at the same time, writing only
`docs/NARROW_S0_SURVEY.md` + `artifacts/narrow_s0/` + `tensor_cuda/build-narrows0/`, and
`docs/MX7PORT_S0_SURVEY.md` + `artifacts/mx7port_s0/`. Never write, move or build in their paths, and never build into
the package directory `tensor_cuda/tensor_cuda/` (an out-of-tree module is loaded by path or `PYTHONPATH` from your
build directory).

**Read-only:** everything else here; every other worktree; the production repository; the consumer roots (grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git is allowed). No subagents. No background waits. Every command under 30 minutes (builds
  under 60), with `timeout` and `nice -n 19`.
- Builds run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50`,
  started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run probes with it empty. Never
  run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm` before a build; stop building below 35 GB free.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and
  list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots
  named here.
- **Your final message is the report.** If a document write is refused, put the full survey in the final message.
- **Prior Art Directive:** as in AGENTS.md.

## Registration checklist (order-lint)

- **L01:** the instruments are python3, grep, and (optionally) cmake, nvcc and gcc for a CPU-probe build. Run each
  with `--version` before use and record it.
- **L02:** n/a. No GPU line is staged or run. The draft order says how each proposed GPU line will be smoked.
- **L05:** n/a. No attribution claim is made.
- **L08:** copied ENG5 scripts go byte for byte into `artifacts/eng8_s0/`, every changed literal listed with sha256
  before and after.
- **L09:** n/a (no identity comparison is gated; clock files none). Any probe comparison is per element on same-width
  unsigned views, after dtype and shape checks.
- **L16:** the cheapest passing survey restates the recorded citations without reading this base. Excluded: every
  fact carries a `file:line` at `6b5c257a5`, and item 1's count is re-taken.
- **L19:** any probe array is checked nonzero and non-constant before a comparison.
- **L21:** the fork is local, but write as if public: no personal names, home paths as `$HOME/...`.
- **L40:** pytest, if you run any, uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng8s0_*`.
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm`: do not run it.
- **L41:** n/a. No mutant runs. The draft names, for each proposed mutant, the assertion that kills it and how a
  later round shows the killing test executes the mutated line.
- **L55:** for each item judged live, show one instance: the entry, the operand or state, and the line where the defect
  acts.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L65:** no deletes, as stated.
- **L82:** the writable set is new paths only; no product code is edited. Start item 1's census from
  `grep -n "m.def\|\.def(\|def_property" tensor_cuda/src/bindings.cpp`.
- **L20:** n/a. No parameter is calibrated; "smallest test" means fewest operations, not a tuned value.
- **L46:** n/a. No confinement gate runs; ENG6-TEST-FIXED-TMP's draft fix must carry its own L46 answer.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` before the first probe, record hits;
  guard: no probe imports a file with a hit; compute-sanitizer never run.
- **L67:** no line keeps receipts beyond text censuses and at most one CPU build (ENG5's whole build tree with arms and
  mutants was 989 MB). `df -B1 /mnt/ForgeRealm` at sealing, 2026-12-14 15:25: 45,598,973,952 free. Stop line 35 GB
  before a build: on a miss, skip the build and survey statically.
- **L81:** every expectation the draft takes from ENG3/ENG5/ENG7 receipts gives a 'source records: ...' line naming
  the call and which of dtype, values, shape and device that receipt captured.
- **L89:** n/a for this survey (no guard runs). The draft's guard rule answers L89 itself (aliases, `Tensor` methods
  and properties, the second module).
- **L90:** the item-1 census records each caller's role (product, test, consumer, harness) with a count per role.
- **L99:** the item citations above are as recorded at older bases; the seat re-locates each first. A failed
  re-location defers that item and is reported, not a STOP.
- **L109:** your helpers run as `python3 -B -P` (or `-I`); none shares a standard-library module name.
- **L114:** big jobs (a build) run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat);
  L114 GPU: n/a (no GPU line).
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/eng8_s0/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard a build (a job over 1 GB); on miss: wait 20 min in 60-second steps, then STOP the build
  (skip it and survey statically). Static reading and censuses are not gated.

## Done

Your final message gives:
- the path and sha256 of `docs/ENG8_S0_SURVEY.md`;
- per item: live / fixed / changed, the producing path, the witness kind (CPU or GPU), and the ruling it needs;
- the draft order(s) in brief, with the cost forecast;
- the deviations;
- every file written;
- a "Prior art" heading.
