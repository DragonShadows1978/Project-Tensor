# ENG9 S0-B: re-read of the other open engine rows on production main, and a draft of the next fix round (CPU, read-mostly)

**Dispatched 2026-12-21** on branch `s0-1221`, from production main `6f23891f7` (ENG8 merged, engine `557187c1`). This
is a survey round: it writes a design draft for the lead. It registers nothing, changes no product code and runs no GPU
work.

## Why

The standing goal for TensorCUDA is zero known defects, and every open item carries a status. The lead's register
still lists the engine rows below as open. Some were probably fixed by later rounds (ENG1 to ENG8, TX3-F1, PF2, DS1,
DS1DEF) without the row being closed; others are still live. A closure must rest on a check, not on the lead's
recollection. The lead needs, per row, a reading at this base: fixed (by which commit, shown by which lines or test),
or live (with a witness and fix design), so the register can be corrected and the next fix round registered from facts.

The rows, as recorded (cites are from older bases; re-locate each at this base):

**A. Rows ENG8's promotion record says it fixed** (ENG8 S0 items; `docs/ENG8_S0_SURVEY.md`,
`artifacts/eng8_promotion/PROMOTION.md`). Confirm each, or show what is left:
1. **PACKED-CURRENT-DEVICE.** Compact `packed_prepare` and `packed_append` allocated and launched on the caller's
   current device with no check, switch or restore.
2. **HOST-COMPUTE-HMM.** Public compute entries passed a host tensor's pointer into engine kernels (ENG3 counted 172).
3. **ENG7REV-F04.** Causality passed through `attn_mask` with `is_causal=False` let a future non-finite V reach earlier
   rows.
4. **ENG7REV-F05.** `causal_pv` had no Python binding.
5. **ENG7REV2-ITEMS** F01 to F06 (gemm_apa text, the gather budget, rows per block, the `blockDim % 32` assumption, the
   W1 witness, the warp-reduction citation). Say for each whether it was fixed, measured, or left.
6. **ENG6-TEST-FIXED-TMP.** `test_eng6_operand_contracts.py` compiled its preload into a fixed `/tmp` folder.
7. **ENG-STALE-LAST-ERROR, the remainder.** ENG8-A consumed the runtime's last-error slot at every checked failure
   except a `current_cuda_device` call in `bwd_selftest.cpp` (outside its writable set). Lay out the two options
   (consume there too, or keep ENG4-F3's design there and document) with what each changes.

**B. Older rows outside ENG8 S0:**
8. **HOST-TENSOR-NEEDS-DEVICE + HOST-ASTYPE-HMM** (found 11-14 by DS1-A5). `NDArray::from_host` called
   `cuda_check_last` after a host memcpy, so no tensor could be built without a visible GPU; `astype` on a host tensor
   launched `cast_kernel` on malloc'd host memory (works only under HMM).
9. **GN1.** `nn.GroupNorm.forward` reshapes with `-1`, which `NDArray::reshape` did not infer, so every call failed
   (ENG1's RESHAPE-NEG1 may have fixed it).
10. **TX3 findings** (10-28): `int4_dequant` and `int4_linear_fused` lacked `group_size > 0`, `K % group_size` and
    scales/zeros shape guards; `test_int4_linear.py` claimed bit-exact but asserted a tolerance; `_NP_DTYPE.get(...,
    float32)` fell back silently in `__init__.py`.
11. **Engine K/V ABI.** The contiguous `[B,KVH,S,D]` layout forced prefix copies every decode step (DS1's pitched
    entries and DS1DEF's session may have closed it).
12. **APA-P1 decode clause 3.** A raw `+Inf` stored norm was hidden by packed decode (PF2-F2's fix, merged with PF2).
13. **NARROW successor.** The GEMM-attention `row0` at `gemm_apa.cu:102` (old cite) is an inherited integer overflow
    named by NARROW-F2's review and left out of NARROW's scope.
14. **PX1-SP-CARRY.** Packed SP prefill's running-max carry depends on (L, S): (1, 2049) and (2, 2050) at the same
    absolute query select different sets even in exact arithmetic. A design question for a length-invariant mode:
    describe it, do not propose a fix.
15. **SP4G-HISTORICAL-PIN.** Four production tests (`test_apa_sp4g_a3` to `a6`) fail with `A{n}_HISTORICAL_CHANGED`.
    A fix exists on the lab branch `sp4gpin2` (`77203eeec`), not merged. Say whether it still applies to this base
    (`git diff` read-only).
16. **tc_signal rows.** TCSIG-EXIT-NODEVICE-NOISE (the at-exit guard prints a `cudaErrorNoDevice` message in every
    process with CUDA hidden), TCSIG-FIX8-L2-WAIT (one 2.59 s wait against a 0.5 s bound, read as a process stall), and
    LSTM-FIXTURES-ABSENT (`tc_signal/tests/test_lstm.py` reads fixtures from a Voice path that no longer exists).

The autograd successors (ENG-SAVED-VERSION, ENG-FROZEN-ACCUM, ENG-GRADMODE-GLOBAL) are surveyed by a parallel seat
(order `ENG9_S0_AUTOGRAD_SURVEY.md`); leave them out.

## The task

Write `docs/ENG9_S0_BACKLOG_SURVEY.md`, citing `file:line` at `6f23891f7` for every fact. Start with a table, one row
per item: item, verdict (fixed / live / changed / design question), the evidence (lines, test ID, or the fixing commit
found with read-only `git log -S` or `git log -L`), and the next step. Then one section per live item:

1. **Still live?** The lines that show it at this base, and one instance (L55).
2. **Producing path.** In-repo callers, and the consumer roots `/mnt/ForgeRealm/Project-Voice`,
   `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepositoryMemory` (grep only). Name the call sites or
   write "not found".
3. **Witness design.** The smallest test that fails on this base and passes after the fix, and whether it runs on CPU
   with the GPU hidden (the stand-ins under `tensor_cuda/tests/support/`) or needs a GPU line.
4. **Fix design and the ruling it needs.** Mark every choice that needs a lead ruling.
5. **Risk to consumers.** Which consumer call sites could see a changed result or a new refusal.

For a fixed item, one paragraph is enough: the fixing commit and the lines or test that show it.

End with **a draft order** for one implementing round over the live items (or a note that none is needed), in the
house form: writable set, lead rulings, gates, mutants (each with the assertion that kills it), CPU versus GPU lines, a
cost forecast, and a registration checklist the lead can finish. Then **Prior art** for each fix design, with what is
taken and what is new; unverified items are marked "lead to check".

You may run CPU probes (GPU hidden) against a module you build yourself from this base out of tree under
`tensor_cuda/build-eng9s0b/`, and read-only probes against nothing else. A build is optional; say whether you built.

## Mechanism & scope

- **Measures:** nothing scientific. The deliverables are a per-row verdict at this base with evidence, witness and fix
  designs for live rows, and a draft order.
- **Mechanism doc:** `tensor_cuda/CHANGELOG.md` (the shipped ENG1 to ENG8 contracts) and `docs/ENG8_S0_SURVEY.md`
- **Exercises:** reading engine and tc_signal sources, tests, receipts and review reports; read-only git history; at
  most a few CPU probes with the GPU hidden.
- **Does not cover:**
  - any fix;
  - GPU work;
  - the autograd successors (parallel seat);
  - promotion.
- **Operand census:** the sixteen rows above; the consumer roots by grep.
- **Baseline isolation:** production main `6f23891f7` as checked out here is the only base.
- **Required evidence:** the survey document with `file:line` cites, any census outputs under `artifacts/eng9_s0b/`,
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
- `docs/ENG9_S0_BACKLOG_SURVEY.md`;
- `artifacts/eng9_s0b/` (new);
- `tensor_cuda/build-eng9s0b/` (new, optional);
- scratch under `/tmp/eng9s0b_*`. Point `TMPDIR` there.

**Shared worktree.** One other survey seat works in this worktree at the same time, writing only
`docs/ENG9_S0_AUTOGRAD_SURVEY.md`, `artifacts/eng9_s0a/` and `tensor_cuda/build-eng9s0a/`. Never write, move or build in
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

- **L01:** the instruments are python3, grep, git (read-only), and (optionally) cmake, nvcc and gcc for a CPU-probe
  build. Run each with `--version` before use and record it.
- **L02:** n/a. No GPU line is staged or run. The draft order says how each proposed GPU line will be smoked.
- **L05:** n/a. No attribution claim is made.
- **L08:** n/a. No script is copied; any helper is new and lives under `artifacts/eng9_s0b/`.
- **L09:** n/a (no identity comparison is gated; clock files none). Any probe comparison is per element on same-width
  unsigned views, after dtype and shape checks.
- **L16:** the cheapest passing survey marks every row "fixed" from the promotion record's wording. Excluded: every
  verdict carries a `file:line` at `6f23891f7` or a test ID, plus the fixing commit for a fixed row.
- **L19:** any probe array is checked nonzero and non-constant before a comparison.
- **L21:** the fork is local, but write as if public: no personal names, home paths as `$HOME/...`.
- **L40:** pytest, if you run any, uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9s0b_*`.
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm`: do not run it.
- **L41:** n/a. No mutant runs. The draft names, for each proposed mutant, the assertion that kills it and how a
  later round shows the killing test executes the mutated line.
- **L55:** for each item judged live, show one instance: the entry, the operand or state, and the line where the defect
  acts.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L65:** no deletes, as stated.
- **L82:** the writable set is new paths only; no product code is edited. Start item 13 from
  `grep -n "row0" tensor_cuda/src/gemm_apa.cu`.
- **L20:** n/a. No parameter is calibrated; "smallest test" means fewest operations, not a tuned value.
- **L46:** n/a. No confinement gate runs; any `/tmp` fix in the draft carries its own L46 answer.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tc_signal` before the first probe, record
  hits; guard: no probe imports a file with a hit; compute-sanitizer never run.
- **L67:** no line keeps receipts beyond text censuses and at most one CPU build (about 1 GB). `df -B1 /mnt/ForgeRealm`
  at sealing, 2026-12-21 01:30 EST: about 56 GB free. Stop line 40 GB before a build: on a miss, skip the build and
  survey statically.
- **L81:** every expectation the draft takes from earlier receipts gives a 'source records: ...' line naming the call
  and which of dtype, values, shape and device that receipt captured.
- **L89:** n/a for this survey (no guard runs). Any guard rule in the draft answers L89 itself.
- **L90:** any census records each caller's role (product, test, consumer, harness) with a count per role.
- **L99:** the item citations above are as recorded at older bases; the seat re-locates each first. A failed
  re-location defers that item and is reported, not a STOP.
- **L109:** your helpers run as `python3 -B -P` (or `-I`); none shares a standard-library module name.
- **L114:** big jobs (a build) run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat);
  L114 GPU: n/a (no GPU line).
- **L118:** before the draft changes any shared check or test, it lists every gate, test and line that consumes it.
- **L127:** Claude seat: final message is the report, lead files it at `artifacts/eng9_s0b/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard a build (a job over 1 GB); on miss: wait 20 min in 60-second steps, then STOP the build
  (skip it and survey statically). Static reading and censuses are not gated.

## Done

Your final message gives:
- the path and sha256 of `docs/ENG9_S0_BACKLOG_SURVEY.md`;
- the verdict table;
- per live item: the producing path, the witness kind (CPU or GPU), and the ruling it needs;
- the draft order in brief, with the cost forecast;
- the deviations;
- every file written;
- a "Prior art" heading.
