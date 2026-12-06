# APA-DS1DEF-I1 round 2: keep the legacy EB3 entry's source and code as they are and give the session its own way in; re-run G0, the CPU gates, R9 and G7 (Codex; no GPU)

Amends: `orders/APA_DS1DEF_I1_SESSION.md` (`6b5726c3e`). Every rule, gate, bar, writable limit and STOP of that order
holds unless this file changes it. Registered before round 2 starts; immutable.
ID reuse: round 2 of APA-DS1DEF-I1, not a new order.

**Round 1** (run `20261206T191610Z-2477105`, SHIM-DONE 0, receipts `936c9ff08`): RED at G7, as registered.
- Passed: G0 (six registered and three auxiliary builds, 985 dry runs at exit 78, the scorer's synthetic cell and its
  r15 replay); the CPU parts of G1 (48 tests on B and P, zero differences) and G3 (15 tests; zero CUDA calls before
  each refusal).
- G7 failed on two production tests that read `eb3.cuh`'s source text. Both passed on B and failed on P:
  - `tensor_cuda/tests/test_apa_p1f2_cpu.py:426`: in the text from the first `std::vector<NDArray> apa_eb3_run(`,
    `if(timeline && G!=2 && G!=4)` must come before `NDArray arena(`, which must come before `<<<`;
  - `tensor_cuda/tests/test_apa_p1f3_cpu.py:158`: the first code line of that function must be
    `apa_spo_require_attention_extents("apa_eb3",{{"q",&q},{"k",&k},{"v",&v}});`.
  The cause was round 1 turning the legacy `apa_eb3_run` body into `template<bool Session> apa_eb3_run_impl`, with
  thin wrappers and a renamed arena construction.
- R9 found 13 EB3 kernels (four bulk, nine select) with changed SASS, shared-memory store offsets only, so G6 took the
  360-line timing path. No `__global__` or `__device__` line changed in the patch; the template instantiation is the
  likely cause.
- The seat reported three open items: G0's CPU catalogue reused DS1's 6,232-ID list, while both current exports collect
  6,348 IDs; the full-width GPU identity of the retained dense, blend, GEMM and training routes was not staged; and G4's
  copy observer does not yet cover the Torch concat, repeat and conversion paths.

YOUR WRITABLE TARGET is round 1's, with three changes:
- round 2's receipts go under the new folder `artifacts/apa_ds1def_impl/r2/`; round 1's receipts are read-only;
- round 2's P, P_hooks and mutant builds go under the new `tensor_cuda/build-ds1def/r2/`; round 1's B, B_hooks and
  B_nopacked builds are reused after a sha256 re-check of each module against round 1's `G0_SOURCES.json`, and are
  otherwise read-only;
- scratch is under `/tmp/ds1def_impl_r2_*`.

## Preflight

- creates: /tmp/ds1def_impl_r2_scratch/

## Lead ruling (round 2)

- **R2.1, the legacy EB3 source stays.** In `eb3.cuh`, the existing `std::vector<NDArray> apa_eb3_run(` definition (the
  one with the full validation and launch body) remains the first occurrence of that text, with its body's first code
  line, its refusals, `if(timeline && G!=2 && G!=4)`, `NDArray arena(` and its launches in their current order. Every
  existing production test passes unchanged; no test file is edited. The lead's recommended route, not a requirement:
  one trailing runtime parameter on that function, set only by the session's native call, which skips the environment
  checks and does nothing else differently for legacy callers; no template. If you take another route, say why.
- **R2.2, existing kernels.** Aim for identical SASS in every existing function (R9's M4 method). If R9 still finds a
  changed existing function, G6 takes the registered timing path, and the report names the change that caused it.
- **R2.3, the CPU catalogue.** G0 freezes the current catalogue: the test IDs both exports collect at this round's base,
  per lane, not DS1's list. G7's CPU lane is judged against it.
- **R2.4, G1's device scope.** G1's staged device identity covers every route whose host or device code the patch
  changes: EB3 compact and pitched, SPQ1 prepare and pack (compact and pitched), and the packed append. A route whose
  host source is byte-identical between B and P and whose kernels have identical SASS is covered by R9's census and by
  G7's GPU lane per test ID; no separate line is needed for it. List which routes fall on each side.
- **R2.5, G4's copy observer** also counts, on every engaged layer, every Torch `cat`, `stack`, `repeat`,
  `repeat_interleave`, `expand` followed by a copy, `clone`, `contiguous`, dtype or device conversion, and indexed or
  sliced copy whose output holds at least one prefix row per KV head, in addition to round 1's TensorCUDA slices and
  intercepted CUDA copies. MD7 must still fail it. Its positive control (B's compact path) must show nonzero prefix
  bytes through the same observer.
- **R2.6, the device query.** A `cudaGetDevice` query (no allocation, launch or copy) may come before the session's
  current-device refusal, as C4's check does today. Every other session refusal precedes every CUDA call.
- **R2.7, gates.** Re-run G0 (P, P_hooks and the four mutants built from exports at this round's commit; the frozen
  manifest, with R2.3's catalogue and R2.4's and R2.5's lines; one dry run of every staged line at exit 78), the CPU
  parts of G1 and G3, R9's census and G7's CPU lane. Staged lines and expected exits are as round 1's, changed only by
  R2.4 and R2.5, and by R9's selection.
- **Repairs:** the L56 allowance is 3 for this round.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_I1_SESSION.md`
- **Exercises:** as the order; the reworked EB3 entry and session call; G0, the CPU parts of G1 and G3, R9 and G7's CPU
  lane.
- **Does not cover:** as the order.
- **Operand census:** as the order, plus the two failing tests (`test_apa_p1f2_cpu.py:426`,
  `test_apa_p1f3_cpu.py:158`) and every other test that reads `eb3.cuh` or `packed_launcher.cuh` as text (find them with
  `grep -ln "eb3.cuh\|packed_launcher.cuh" tensor_cuda/tests/*.py` and list them).
- **Baseline isolation:** as the order.
- **Required evidence:** as the order, under `artifacts/apa_ds1def_impl/r2/`, plus the B-build sha256 re-check, R2.3's
  catalogue, R2.4's route list and R2.5's observer coverage list.
- **Forbidden configuration:** as the order, plus any edit to an existing test, and any write under round 1's receipts
  or builds.

## Registration checklist (order-lint)

- **L09:** clock files none: G1 and G7 compare per-ID outcomes and full-width values; R9 compares SASS text; no
  clock-bearing file is compared for identity.
- **L16:** a cheap pass would restore the two tests' text while leaving the legacy entry's behaviour changed.
  Excluded: G1's CPU identity of every existing entry's refusals and G1's staged device identity of the changed routes
  (R2.4) still apply.
- **L38:** existing tests stay frozen; R2.1 forbids editing them.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_impl_r2.log`.
- **L67:** six new builds under `tensor_cuda/build-ds1def/r2/`, about 17 GB. Free space at sealing: 144 GB on
  `/mnt/ForgeRealm` and 99 GB on `/tmp`; the order's stops (40 GB and 20 GB) hold.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** R2.3 freezes the current catalogue; R2.4 lists every route the patch changes and every test and line that
  reads it.
- **L164:** floors guard builds and suite arms (jobs over 1 GB: 12 GB MemAvailable); on miss: wait 30 min in 60-second
  steps, then STOP.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Lean code. Prior
Art Directive. RED honesty. This order is immutable. **Ceiling:** 6 hours. Your final message is the report; also write
`artifacts/apa_ds1def_impl/r2/REPORT.md`.

## Done

As the order, for round 2, under `artifacts/apa_ds1def_impl/r2/`: the reworked entry with file:line and the route
taken; G0, the CPU parts of G1 and G3, R9 and G7's CPU lane with commands, exits and summaries; R2.3's catalogue,
R2.4's route list and R2.5's coverage list; the staged line list with dry-run exits; deviations; the CHANGELOG entry;
every file written.
