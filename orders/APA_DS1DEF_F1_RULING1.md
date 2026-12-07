# APA-DS1DEF-F1, ruling 1: F1.6 restates Storage's out-of-memory sequence in the session allocator with the shared primitives; kernels.cu stays untouched; finish F1 (Codex; no GPU)

Amends: `orders/APA_DS1DEF_F1_FIXES.md` (`a292aa86e`). Every rule, writable limit, gate and STOP of F1 holds unless
this file changes it. Registered before the resume; immutable. ID reuse: F1 of APA-DS1DEF, resumed.

**F1 run 1** (run `20261207T054756Z-3422460`, SHIM-DONE 0 in 3,866 s): RED on F1.6 only. The seat correctly did not
edit the read-only `tensor_cuda/src/kernels.cu`. Storage's drain, trim and retry is inline in `Storage::Storage`
(`kernels.cu:240-262`), so no helper exists to reuse. Everything else passed on the candidate:
- F1.1 to F1.5 and F1.7 to F1.11;
- 16 of 16 registered mutants killed;
- G0 (six r3 builds, 673 dry runs at 78, seal `f86ff3db…`);
- the CPU parts of G1 (56 cases, B = P) and G3 (39 cases);
- R9 (839 of 839 identical);
- G7's CPU lane (6,348 shared IDs equal; 95 P-only session tests pass).

## Lead ruling

- **R1.1, the route for F1.6.** Do not edit `kernels.cu`, `core.h` or `Storage`. In the session's own allocator
  (`packed_launcher.cuh`, `apa_session_empty` or its successor), on `cudaErrorMemoryAllocation` from the asynchronous
  allocation, run the same four steps as `Storage::Storage`, in the same order:
  1. clear the sticky error (`cudaGetLastError()`);
  2. drain with `check_cuda_status(cudaStreamSynchronize(0), <session label>, "cudaStreamSynchronize (drain)")`;
     a failed drain raises instead of retrying;
  3. call `empty_cache()`;
  4. retry the allocation once.

  Call the existing `check_cuda_status` and `empty_cache`; do not re-implement them. The label starts with
  `ApaDecodeSession`. A failed retry raises with the existing message form. This replaces F1.6's "reuse rather than
  copy": the shared parts are reused, and only the four-step control sequence is restated.
- **R1.2, witnesses.**
  - A CPU test in `test_apa_ds1def_host.py` pins the structure of the session allocator's out-of-memory branch:
    error clear, checked drain, `empty_cache`, one retry, in that order, with no second retry.
  - Register two single-line mutants and kill them with that test: one drops the retry, one drops the drain check.
  - A GPU witness that forces out-of-memory is not registered. It is fault injection: Codex's filter has stopped such
    tests before, and no deterministic real-VRAM trigger exists on this host. Record it as unscored with that reason
    (L35).
- **R1.3, resume.** Apply R1.1 to the candidate. Rebuild what the change touches (P, P_hooks and the four mutant builds
  in place under `build-ds1def/r3/`, overwriting run 1's outputs there; no fresh build path, to keep disk use flat). Re-run G0 (sources, builds, the manifest re-sealed,
  673 dry runs at 78, the seal check), the CPU parts of G1 and G3, R9, G7's CPU lane and the mutation gate (now 18
  mutants). Keep F1 run 1's receipts as they are, and put the resume's receipts under `artifacts/apa_ds1def_impl/f1/r2/`.
- **Repairs:** the L56 allowance is 2 for the resume.

## Mechanism & scope

- **Measures:** as F1, with F1.6 done by R1.1's route.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_F1_FIXES.md`
- **Exercises:** as F1, plus the session allocator's out-of-memory branch and its two mutants.
- **Does not cover:** as F1, plus a GPU witness of the out-of-memory retry (unscored, R1.2).
- **Operand census:** as F1, plus every caller of the session allocator (`grep -n "apa_session_empty"
  tensor_cuda/src -r`). List them.
- **Baseline isolation:** as F1: B is main `6010c96e`.
- **Required evidence:** as F1, under `f1/r2/`, plus the allocator diff, the structural test, and the two new mutants
  with their killing test.
- **Forbidden configuration:** as F1, plus any edit to `kernels.cu`, `core.h` or `Storage`.

## Registration checklist (order-lint)

- **L09:** clock files none: as F1.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_f1_r2.log`.
- **L67:** in-place rebuilds under `tensor_cuda/build-ds1def/r3/`; growth is near zero. Free space now: 56 GB on
  `/mnt/ForgeRealm`. The order's stops (40 GB and 20 GB) hold, and the lead offloads superseded round 1 builds in
  parallel.
- **L79 budget:** as F1: every line has `--min T <= --max (T + 40) - margin 30`, and the dry-run JSON shows
  `budget >= min`.
- **L79 (run time):** as F1: each line's `T = max(registered, 2 * est + 60)` from measured T16 times.
- **L79 (host proof):** as F1: the CPU parts of G1 and G3 run each step's operand preparation up to the first GPU-only
  call.
- **L79 (lease side):** the lead's, after the seal, as F1.
- **L167:** the product patch and P builds: grep `grep -n "patch_sha256\|module_sha256\|receipt_pins"
  scripts/apa_ds1def_*.py` -> 14 records; changed: `patch_sha256` and `PRODUCT.patch`, every P-side `BUILD_*.json` and
  its `module_sha256`, the `receipt_pins` the new receipts replace, `head`, the manifest pair and the amendment
  binding; unchanged: `tokens_sha256` (same input) and the B-side records (no rebuild; sha256 re-checked).
- **L56:** as F1; the allowance is 2 for the resume. The STOP list is the free-space stops, the wall and a gate FAIL.
- **All other lessons:** as answered in F1 and the I1 order, unchanged.

## Rules

As F1. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. **Ceiling:** 3 hours.
Your final message is the report; also write `artifacts/apa_ds1def_impl/f1/r2/REPORT.md`.

## Done

As F1, under `artifacts/apa_ds1def_impl/f1/r2/`: the allocator change with file:line, the structural test and the two
mutants, every re-run gate with commands and exits, the new seal sha256, deviations, the CHANGELOG entry and every
file written.
