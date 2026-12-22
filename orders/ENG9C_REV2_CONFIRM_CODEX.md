# ENG9C-REV2: narrow confirm review of the ENG9C-F1 fix diff (Codex seat; read-only; no GPU)

**Dispatched 2026-12-22** from branch `eng9c` at `258df1b54`. You are a blind reviewer. A different model (Claude)
wrote ENG9-C, a check in TensorCUDA (the project's own CUDA engine): a backward pass refuses when storage that a
gradient term reads was written between the forward and the backward. Each closure declares the storages it reads as
saved slots, and each slot names the parents ("readers") whose gradient term reads it. A first review (ENG9C-REV1)
found four items. A fix round (ENG9C-F1, a Claude seat) fixed them. This is a narrow confirm: the fix diff only, each
finding against its ruling, and new defects in the fix diff. Do not re-review ENG9-C as a whole.

YOUR WRITABLE TARGET is `artifacts/eng9c_rev2/` in this worktree, plus the scratch directory `/tmp/eng9crev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`. Read it in
place.

**The fix diff (engine):**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c diff 143c34475 3d22ee1fe -- tensor_cuda/src tensor_cuda/include
```

It changes the two `apa_selective_train` slot lists in `tensor_cuda/src/ops.cpp` and adds one line to `from_op` in
`tensor_cuda/src/autograd.cpp`.

**The fix diff (tests), read as a diff only:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c diff 143c34475 3d22ee1fe -- tensor_cuda/tests/test_eng9c_saved_revision.py
```

Read this file only through that diff; do not open the file itself (see "Do not open").

**Read these:**
- The findings: `artifacts/eng9c_rev1/findings.json` (F01 to F04).
- The rulings: `orders/ENG9C_F1_REV1_FIXES.md` (R-C1 to R-C5).
- The engine sources the rulings rest on: `tensor_cuda/src/ops.cpp` (the variant setter at `:24-32` and
  `apa_selective_train`), `tensor_cuda/src/autograd.cpp` (`from_op` and the check in the backward), and the APA backward
  kernels in `tensor_cuda/src/kernels.cu` that `apa_selective_bwd_variant` (`ops.cpp:1486-1516`) and the default path
  launch.
- The census and its tool: `artifacts/eng9c_f1/APA_READERS.json`, `artifacts/eng9c_f1/GCF3_CENSUS.json`,
  `scripts/eng9c_f1_apa_readers.py`, `scripts/eng9c_f1_census.py`.
- The round's receipts: `artifacts/eng9c_f1/GCF0.json`, `GCF1_GCF2_GCF4.json`, `GCF4_SHIPPED.json`,
  `EXPECTED_CHANGES.json`, `GCF5_COMPARE_cpu99.json`, `GCF5_COMPARE_cpuempty.json`,
  `OPERAND_CENSUS.json`, `GPU_LINES.json`, `GPU_VERDICT.json`, `GPU_COMPARE.json`, `GPU_LEAD_NOTE.md` and
  `artifacts/eng9c_f1/gpu/*/RESULT.json`.

**Do not read** (the author's reasoning): `artifacts/eng9c_f1/REPORT.md`, `artifacts/eng9c_f1/LEDGER.txt`, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that load a runtime stand-in; see L74):
- `tensor_cuda/tests/test_eng9c_saved_revision.py` as a file (the diff above is the allowed view);
- `tensor_cuda/tests/support/`;
- `artifacts/eng9c_rev1/probes/`, `artifacts/eng9c_rev1/REPORT.md`, `artifacts/eng9c_f1/probes/`;
- every `scripts/eng9c_*.py` except `scripts/eng9c_f1_apa_readers.py`, `scripts/eng9c_f1_census.py` and
  `scripts/eng9c_f1_callers.py`;
- `artifacts/eng9c_f1/GCF6_MUTANTS.json`, `HOST_PROOF.json`, `HOST_PROOF_VERDICT.json`, `LEASE_SIDE.json`, `artifacts/eng9c_f1/gcf1_gcf2_gcf4/`,
  `artifacts/eng9c_f1/mutants/`, `artifacts/eng9c_f1/gpu_dry/` and `artifacts/eng9c_f1/copied/`.

## Questions (each with file:line and evidence)

1. **F01 under R-C1, the census:** for each variant that `bp_kernel_2_set_variant` accepts, and for the default path,
   does `APA_READERS.json` match the kernels? For each gradient (dQ, dK, dV), name the kernel lines that read `vd` and
   `out`. A gradient term that reads a storage whose slot no longer names that parent is a missed refusal.
2. **F01 under R-C1, the declarations:** does the condition at `ops.cpp:1055` (`variant == "b" || variant ==
   "f_pass_a"`) select exactly the variants that never read `out`? Is the variant the slot list is built from the same
   one the closure's backward launches (`ops.cpp:1046-1049`), including when `bp_kernel_2_set_variant` is called again
   between the forward and the backward, on the same thread or another?
3. **R-C2, R-C3 and R-C5:** from the test diff, does the `apa_selective_train/variant` row now build with a variant
   that reads `out`, with its assertions unchanged? Do the two R-C3 rows assert what R-C3 rules (active then frozen
   raises the ruled text; frozen then active completes with `a.grad` None)? Is the removed `dlpack_alias` handler
   unreferenced anywhere in `tensor_cuda/tests` (grep only)?
4. **R-C4:** is the `reserve` the only change to `from_op`, and does it leave the stored slots and their order
   unchanged?
5. **The device check:** do the `gf1_values` cells gate what R-C1 needs (on every variant, dV unchanged by a write to
   `v`; on `b` and `f_pass_a`, all gradients unchanged by a write to `out`), and do they pass? `GPU_VERDICT.json` reports
   `gpu_D` FAIL on one failure-message difference; check the lead's classification in
   `artifacts/eng9c_f1/GPU_LEAD_NOTE.md` against `artifacts/eng9c_f1/GPU_COMPARE.json`.
6. **New defects in the fix diff:** a missed refusal (a storage a gradient term reads, written between the forward and
   the backward, with no refusal), a false refusal, or changed behaviour with no write between the forward and the
   backward.

## Severity

- **BLOCKING:** a missed refusal on a path a caller can reach. Name the producing path (variant, active parents,
  written storage).
- **MAJOR:** a ruling not implemented as ruled.
- **MINOR:** a real defect with limited reach, such as a false refusal no consumer reaches.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question. A case shown only by editing an input no code of
ours writes is hardening, not blocking. Each REV1 finding gets a status: FIXED, PARTLY FIXED or NOT FIXED.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only, text-level probes: you may copy `scripts/eng9c_f1_apa_readers.py` and `scripts/eng9c_f1_census.py` (which
  it imports) byte for byte into `/tmp/eng9crev2_scratch/scripts/` (the tool finds the census module beside itself), and
  run `python3 /tmp/eng9crev2_scratch/scripts/eng9c_f1_apa_readers.py <tree> <out>`. `<tree>` is a
  folder in your scratch holding `src/kernels.cu` and `src/ops.cpp` copied from `tensor_cuda/`, as they are or with one
  edit you make; `<out>` is a file in your scratch. Never run `eng9c_f1_census.py` itself (its entry point writes
  under `/mnt/ForgeRealm/tmp`). Do not import the engine and do not run tests.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
  cited as file:line, never copied into receipts.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether F01 to F04 are fixed as ruled, and whether the fix diff adds a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c/orders/ENG9C_F1_REV1_FIXES.md`
- **Exercises:**
  - the fix diff;
  - the census against the kernel sources;
  - the round's CPU and GPU receipts;
  - text-level runs of the census tool `eng9c_f1_apa_readers.py`.
- **Does not cover:**
  - ENG9-C outside the fix diff (REV1 reviewed it);
  - the other 70 `from_op` calls beyond GCF3's census;
  - ENG9-A and ENG9-B;
  - speed;
  - promotion.
- **Operand census:** the callers of `apa_selective_train`, `bp_kernel_2_set_variant` and `apa_selective_bwd_variant`
  in `tensor_cuda/` and `scripts/` (grep only; test files are grepped, never opened). List them.
- **Baseline isolation:** the prior state is `143c34475` (ENG9-C with REV1's receipts); the fix is `3d22ee1fe`; GPU
  receipts at `258df1b54`.
- **Required evidence:** `artifacts/eng9c_rev2/REPORT.md` and `artifacts/eng9c_rev2/findings.json` (a list of
  `{id, severity, file, line, summary, producing_path, evidence}`, plus one `{id, status}` entry per REV1 finding).
- **Forbidden configuration:** GPU use, engine imports, test runs, writes outside the writable target, git writes,
  deletes, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** no probe imports the engine, and none sets `CUDA_VISIBLE_DEVICES`; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree only. No test is run; only `eng9c_f1_apa_readers.py` runs, on source copies in the
  scratch directory.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng9c_saved_revision.py` (diff view only),
  `tensor_cuda/tests/support/`, `artifacts/eng9c_rev1/probes/`, `artifacts/eng9c_rev1/REPORT.md`,
  `artifacts/eng9c_f1/probes/`, every `scripts/eng9c_*.py` except the three census tools, `GCF6_MUTANTS.json` (its
  failure traces name the stand-in library), `HOST_PROOF.json`,
  `HOST_PROOF_VERDICT.json`, `LEASE_SIDE.json`, `gcf1_gcf2_gcf4/`, `mutants/`, `gpu_dry/`, `copied/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT|fakert`) finds 0
    hits in the engine diff, the three census tools and every receipt in the read set (`APA_READERS.json`,
    `GCF3_CENSUS.json`, the GCF0 to GCF5 receipts, the GPU receipts and the lead note). In the test diff's
    changed lines it finds 7: six test signatures taking a fixture named `stand_in`, and the removed handler's line.
    The rulings order names the stand-in twice, in its own checklist, as plain words.
  - Plain wording: which gradient terms read which saved storages. The read set has no call-counting stand-in and no
    injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L08:** the two census tools are copied byte for byte into `/tmp/eng9crev2_scratch/scripts/`. The only path either
  derives from its own location is that folder (`eng9c_f1_apa_readers.py:12-13` adds it to the import path); the
  readers tool reads only the `<tree>` argument and writes only `<out>`. No receipt is checked against a copy's location.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L117:** consumer GRAPA, `grapa/attention.py:71` (per `artifacts/eng9c_f1/OPERAND_CENSUS.json`); it trains `q`, `k`
  and `v` together; `kq` is an auxiliary operand with no gradient; no refusal is ruled here.
- **L188:** n/a (the one command line is a template whose `<tree>` and `<out>` the reviewer fills; the tool reads
  `sys.argv` and has no argparse).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (text probes only).
- **L119:** blocking = named producing path (variant, active parents, written storage) shown from the kernel source or
  a census run; hardening = edited-input only, one fix, lead-verified; scope = `143c34475..3d22ee1fe` and REV1's
  findings.
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng9c_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L197:** n/a (ports no file and rules no function: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9c_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each REV1 finding's status with evidence (file:line);
- any new finding by severity, with file:line;
- an answer to each of questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
