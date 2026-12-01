# APA-DS1PORT-I1 Amendment 7: fix the two harness faults the r6 GPU base lines found, prove the step script's lease-side code on the host, and re-seal as r7 (Codex; no GPU; harness only)

Amends: `orders/APA_DS1PORT_I1_IMPLEMENT.md` (`7b74225b4`) with Amendments 1 to 6 (A5 `3a5cb7f85`, A6 `83d5d21a6`).
They stand except where this amendment replaces them. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to `scripts/` (harness and step script only), `artifacts/apa_ds1port_impl/` (excluding `gpu/`),
and scratch under `/tmp`. Edits and dry runs there are AUTHORIZED. No product edit, no rebuild, no GPU.

## Why

The lead ran the r6 seal (`cd3a13cf`, commit `4e3147e51`) on the GPU. The receipts are in the lead's log and under
`artifacts/apa_ds1port_impl/gpu/<line>-r6/`. Of the 8 base lines, 5 gave their registered exit 0: compact, identity,
distinct, prefix and append-rows. Three exited 2 on harness faults, so the mutants did not run (the base_ok rule):
- **tickets and status:** `scripts/apa_ds1port_step.py:179` runs `from apa_ds1port_test_inputs import commands` in the
  lease-side process. That process's `sys.path` does not hold `scripts/`, so it raises `ModuleNotFoundError`. The
  suite branch runs the same import, so all 245 suite shards would fail the same way. Their `-r6` folders are empty.
- **recovery** (`gpu/recovery-r6/P-recovery.log`): the refused enqueue during capture behaves as registered. The
  retry at `recovery.py:74` then fails in `k.slice` with "CUDA error at slice: operation failed due to a previous error
  during capture" (901). `cudaStreamEndCapture` (the harness's own call, `recovery.py:53`) returns 901, and the runtime
  also leaves 901 in the thread's last-error slot. The harness never consumes it, so the engine's next
  `cuda_check_last` reports it. Production's `check_cuda_status` never touches that slot by design (ENG4-F3,
  `kernels.cu:108-118`). So the engine's own refused `cudaMemcpy2DAsync` (906) may also be left in the slot. The
  witness has to measure that, not hide it. Pass 1 never got this far: it stopped on the slice fault A5.1 fixed.

Why H1 missed both: H1's rows for status and suite defer to the CPU G7 and G8 runs. Those call the pytest recorder
directly and never execute the step script's lease-side code. The recovery fault needs a device. So this round adds a
host proof that runs the real step script.

## Amendment A7

- **A7.1, the import.** Make `apa_ds1port_test_inputs` importable in the step script's lease-side process for suite,
  tickets and status. Do it the same way the suite branch already reaches `apa_ds1port_compare` (`step.py:188-190`), or
  by an equivalent fixed path. Change nothing else in those branches.
- **A7.2, recovery.** In `recovery.py`'s capture wrapper:
  - Record `cudaPeekAtLastError()` right after the refused call returns or raises, before `cudaStreamEndCapture`, as
    `slot_after_refusal`.
  - Record `cudaStreamEndCapture`'s status (registered 901).
  - Consume the slot with `cudaGetLastError()` and record that value as `slot_consumed`. The harness's own EndCapture
    error is the harness's to consume.
  - The retry and every assertion after it stay as registered.
  - Put the three values in `recovery.json`. `slot_after_refusal` is an observation, not a gate: the lead registers
    what it shows against production. Do not change production to alter it.
- **A7.3, r7 seal.** `step.py` and the harness change, so re-seal every runnable line as r7. Every output folder ends
  in `-r7`, and the step script's line-name rule follows the new suffix (`step.py:134` strips `-r6` today). The base_ok
  list and mutant prerequisites point at the r7 base folders. Build trees, modules, CPU receipts and inputs are
  unchanged: the seal re-hashes them, and any digest that differs from r6 is a stop. Dry-run every runnable line once
  to its registered dry exit.
- **A7.4, gate H2: the lease-side host proof.** For every distinct path through `step.py`'s lease-side code (each step,
  each run list, mutant and non-mutant, every suite shard), run the real step script with CUDA hidden:
  - Run it as the lease runs it: the sealed argv after `forge-gpu-run --`, from the worktree root. Satisfy
    `forge-gpu-lease-check` with a host-only stand-in. The stand-in refuses when a GPU is visible.
  - No write lands in the worktree's sealed output folders. Redirect the `--out` folder writes to scratch, for example
    with a bubblewrap tmpfs over `artifacts/apa_ds1port_impl/gpu`, so the seal's path checks still see the real paths.
  - A row passes when the lease-side code reaches the worker launch with the sealed command, and the worker either
    stops at its first GPU-only call (the no-device error) or, for a pytest shard, collects exactly the sealed IDs with
    no import or collection error.
  - Any other exception fails the row.
  - Receipt: `HARNESS_HOST_CHECK_A7.json`, one row per line (or per shard), with the stop observed. H1 is re-run
    unchanged and must still pass.

## Gates

- **H1:** as A5.6, re-run, every row passes.
- **H2:** every row of `HARNESS_HOST_CHECK_A7.json` passes, with no runnable line missing.
- **A7 diff:** product files, build trees and earlier receipts are byte-identical to `4e3147e51`. The diff touches only
  the import in A7.1, the wrapper in A7.2 and A7.3's suffix and seal. Show it as a patch, `PORT_A7.patch`.
- **Re-seal:** every runnable line re-sealed as r7 and dry-run to its registered dry exit. device-restore stays not
  runnable (A5.4).
- **G6:** writes only in this round's writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when H1, H2, the A7 diff check, the re-seal and G6 pass. The round is
accepted when the lead's L160 re-run passes, every r7 line the lead runs on the GPU gives its registered exit, and the
A6.1 bar holds.

## Mechanism & scope

- **Measures:** whether every staged line's lease-side code runs as sealed, and whether recovery after a refused
  enqueue under capture is witnessed with the last-error slot measured.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A5_GPU_HARNESS.md`
- **Exercises:** `step.py`'s lease-side branches, `recovery.py`'s capture wrapper, H1, H2 and the r7 seal.
- **Does not cover:** product behaviour (unchanged); production's last-error slot rule (ENG4-F3), which stays as it is
  and is only observed; A1.2's two-device witness (A5.4); promotion.
- **Operand census:** every importer of `apa_ds1port_test_inputs` and every caller of the capture wrapper (file:line).
- **Baseline isolation:** as the order: main `7a21f68e` is Build B; the r6 build trees are reused unchanged.
- **Required evidence:** the A7 patch, `HARNESS_HOST_CHECK_A7.json`, H1's receipt, the r7 seal with every dry-run exit,
  the digest comparison against r6, and the report.
- **Forbidden configuration:** any product edit or rebuild; a stand-in lease check that accepts when a GPU is visible;
  any write into `artifacts/apa_ds1port_impl/gpu/`; clearing the last-error slot anywhere except after the harness's
  own `cudaStreamEndCapture`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt` (bwrap included).
- **L16:** the cheapest pass would fix the two lines and prove only them. Excluded: H2 covers every runnable line's
  lease-side path, suite shards included.
- **L17:** n/a (no visual or experiential output).
- **L31:** no owner bar is involved; the bars are as A5 and A6.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the
  same argv on the host.
- **L56:** the repair allowance is 2 for this amendment.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_r7.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop; no rebuild in this round.
- **L74:** filter risk: the capture wrapper reads a CUDA runtime status. This is a plain status read on a refused call,
  with no fault injection and no memory-safety probe. The wrapper exists already (A2). Contract C wording: record three
  status values.
- **L76:** the lead writes nothing in the writable set while you run, and runs no GPU line.
- **L79 host proof:** H1 as A5.6. H2 extends it to the step script's lease-side code. Multi-device or large lines: none
  beyond A5.4's (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** every line reads `step.py`, so A7.3 re-seals all of them. List them with their r7 folders.
- **L160:** new files listed by the seat (git status --porcelain -uall). The lead re-runs H1 and H2 on git archive of
  the lead's commit, with the worktree's build trees bound read-only at the same relative path.
- **L162:** oracle as Amendment 2; adaptation: the A7.2 slot reads and the A7.1 import only; refusal order as
  Amendment 2, each refusal keeping its message.
- **All other lessons:** as answered in the order and Amendments 1 to 6, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes.
NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. No walks of `/` or `/mnt`. RED honesty: a failed
gate is a result, reported with receipts. Lean code: no explanatory comments; the CHANGELOG entry goes in your final
message. Prior Art Directive applies. Ceiling: 2 hours.

## Done

Your final message is the report:
- the A7.1 and A7.2 changes with file:line, and the A7 patch;
- H2's table, summarized by step with every failing row listed, and H1's result;
- the r7 seal with the dry-run exits and the digest comparison against r6;
- the L118 list and the L160 file list;
- deviations, prior art and the CHANGELOG entry.
