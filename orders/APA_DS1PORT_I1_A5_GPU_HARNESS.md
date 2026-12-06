# APA-DS1PORT-I1 Amendment 5: fix the harness faults the lead's GPU lines found, prove every harness call on the host, then re-seal (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 to 4. They stand except where this
amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is unchanged: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`
with the order's writable set. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

The lead ran the sealed lines from `8ff052fac` (lead L160 `ad69c50db`) on the GPU. The receipts are under
`artifacts/apa_ds1port_impl/gpu/<line>/` and the runner log is
`artifacts/apa_ds1port_impl/gpu/LEAD_RUN_A4.jsonl`.
- **Passed:** `status` (B and P, 11 passed, 4 skipped each), the 5 logit-cell lines, 4 of 5 copy lines, and every speed
  line so far.
- **Failed with exit 2, where 0 was registered:** every base correctness line except `status`. The mutants were skipped
  as the runner rule says. The causes, read by the lead from the logs:
  1. **Slice length used as an end (harness).** TensorCUDA's `Tensor.slice(dim, start, length)` takes a length. Harness
     calls pass an end row. Examples:
     - `IDENTITY_COPY.py:41` passes `rows=k.slice(2, wp.valid_rows, n)` with `S=n`, so `rows` has `n` rows, not
       `n - valid_rows`. The port then rightly refuses `S != start + rows` ("packed append geometry/dtype/range
       mismatch"). Lines `identity`, `distinct` and `prefix` fail this way.
     - "slice: start 63 and length 64 out of range for extent 70" in `recovery`, and the same at extent 68 in
       `append-rows` (Build B).
  2. **compact (harness).** `replay.py:63` passes the bf16 key `(1,1,257,128)` to `apa_sp2.quantize_sp2_keys(k, 4,
     storage='packed')`. Build B refuses: "apa_sp2: quantizer requires registered fp32 key geometry". The same file also
     shows `packed_run()` refusing an `ApaSpq1Workspace` where Build B takes a `packed` tuple
     (`gpu/compact/B-dump-refusal.json`).
  3. **tickets (location).** `test_apa_p1_early_counter.py::test_early_counter_gpu[eb4]` fails on `B_hooks` with
     FileNotFoundError. The test resolves `../tensor_fork_apa_wt_spq3/artifacts/...` relative to its tree, and that path
     does not exist beside the build export.
  4. **device-restore (lead registration fault).** Amendment A1.2 asked for a device witness that runs each pitched
     entry under a mismatched current device. That needs two devices, and this machine has one GPU (RTX 4070 SUPER).
     The line was staged with `requires_devices: 2` and an expected exit of 0, so it can never pass here.
  5. **copy-q17-32768 (unexplained).** Build B's `SP-tk8` arm hit "cudaMallocAsync failed: out of memory" at
     `DS1_GPU_RUNNER.py:181` (the `sliced` wrapper), on a 12 GiB device.
- **Why the dry runs missed it:** each dry run stopped at exit 78 before the lease, so no harness code past argument
  parsing ever ran.

## Amendment A5

- **A5.1, slices.** Census every `.slice(` call in `scripts/apa_ds1port_harness/` and `scripts/apa_ds1port_step.py`
  (file:line, the intended rows, and whether the third argument is a length). Fix each call that passes an end. The
  cases, geometries, histories, expected values and assertions stay unchanged.
- **A5.2, compact.** Feed `quantize_sp2_keys` and `packed_run` the operands their documented contracts take on each
  build, for example the fp32 key built from the same bf16 values by exact upcast, and the `packed` tuple on Build B. The
  saved outputs and their comparisons stay unchanged. Record each adaptation in `COPY_DEPS.json` with its reason.
- **A5.3, tickets and test reads.** Census, by reading, every file a staged pytest line (tickets, status, the suite
  shards) reads through a path that leaves the build export. For each one, make the file reachable at the exact path
  the test computes. Use a byte copy inside the build tree, checked by sha256 against its source, and make it identical
  for every arm. Test files stay unchanged. Report the census.
- **A5.4, device-restore (lead ruling).** On a one-GPU machine, the two-device witness is recorded as **not runnable
  here**: a temporary limitation the lead registers. Mark the line `not_runnable: one device`, with no expected exit,
  and leave it out of `base_ok`. A1.2's device rule stands. Its evidence is the CPU refusal cases, the code, and the
  blind review.
- **A5.5, copy-q17-32768.** Diagnose without the GPU:
  - compute the byte budget of Build B's `SP-tk8` arm at 1.7B, 32K, from shapes and dtypes, against 12 GiB;
  - say whether the `sliced` wrapper at `DS1_GPU_RUNNER.py:181` allocates a copy;
  - stage one diagnostic line that records free and total device memory at arm start and right before the failing slice.
  Change no gate. The lead rules on the cell after the diagnostic runs.
- **A5.6, host proof of every harness call (new gate H1).** Before any line is staged, run on the CPU build, with the
  real engine, at each step's smallest registered geometry, all of each step's operand preparation, up to its first
  GPU-only entry: every slice, reshape, dtype change and argument built for an entry call. Assert each entry's documented
  preconditions. For example, for the pitched append: `rows.shape[2] == S - valid_rows`, matching geometry and dtype.
  - Receipt: `artifacts/apa_ds1port_impl/HARNESS_HOST_CHECK_A5.json`, one row per step and call site, each with its
    precondition results.
  - A step whose preparation needs a GPU-only output is listed with the first such call, and its preconditions are
    asserted on the host for every call before that point.
- **A5.7, re-seal.** Re-seal G0 for the changed files only. List every staged line that reads a changed file (L118).
  Only those lines change seal and get re-dry-run. Lines whose inputs are byte-identical keep their seal, and the lead's
  receipts for them stand.

## Gates

- **H1:** every row of `HARNESS_HOST_CHECK_A5.json` passes, with no step missing.
- **G3, G7 and G8 CPU:** re-run on the current P. They must stay as round 5.
- **G0:** the re-seal matches A5.7, and every re-sealed line dry-runs to its registered exit.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when H1, G3, G7, G8 CPU, G0 and G6 pass. The round is accepted when the
lead's re-runs of the re-sealed base lines and mutants give their registered exits, and the lead's L160 re-run passes.

## Mechanism & scope

- **Measures:** whether the GPU harness feeds every sealed entry operands that meet the entry's contract, proven on the
  host before the GPU.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A4_APPEND_ROWS.md`
- **Exercises:** the harness files, the step script, H1, the CPU gates, the re-seal and the diagnostic line.
- **Does not cover:** product code (unchanged unless H1 shows the product refusing an input that meets its documented
  contract; then stop and report it, with no product edit); GPU runs; the review.
- **Operand census:** A5.1's slice census, A5.3's read census, and every entry call site H1 covers (file:line).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B.
- **Required evidence:** the two censuses, `HARNESS_HOST_CHECK_A5.json`, `COPY_DEPS.json` rows, the G3, G7 and G8
  receipts, the re-seal with dry-run exits, the A5.5 budget and diagnostic line, and the report.
- **Forbidden configuration:** changing a case, geometry, expected value or assertion; editing a test file; editing
  product code; a knob that skips a check.

## Registration checklist (order-lint)

- **L01:** instruments as the order; record versions in `artifacts/apa_ds1port_impl/preflight_L01_A5.txt`.
- **L16:** the cheapest pass would make H1 assert only what the harness already does. Excluded: H1 asserts each entry's
  documented preconditions, taken from the entry, not from the harness.
- **L17:** n/a (no visual or experiential output).
- **L48:** every staged line still runs as written from the worktree root through the real `forge-gpu-run`; H1 is the
  part a dry run cannot reach.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r6.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** A5.7's list of every line that reads a changed file.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs H1, G0's source-map match and G8's
  CPU lane on git archive of the lead's commit.
- **L162:** oracle as Amendment 2; adaptations as Amendment 2, plus A5.1 to A5.3 (operand preparation only, each in
  `COPY_DEPS.json`); refusal order as Amendment 2.
- **All other lessons:** as answered in the order and Amendments 1 to 4, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Read the order, the amendments, your round-5 report and the lead's GPU receipts first; continue from round 5's state.
Ceiling: 4 hours.

## Done

The order's report, completed: the two censuses, every fix with file:line, H1's table, the `COPY_DEPS.json` rows, G3, G7
and G8 CPU, the re-seal with every re-sealed line and its dry-run exit, the A5.5 budget and diagnostic line, and
deviations.
