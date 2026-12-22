# ENG9B-F1 round 1 report (STOP at R-B4's rail), filed by the lead from the seat's final message

Seat: Claude Opus 5.6 Agent seat (`opus56-high`; every `message.model` in its transcript is `claude-opus-5-6`). Order
`bc4f98a81`. The text below is the seat's final message with light reformatting; the three ported files' full
sha256 values are in `RB4_STOP.json`.

---

# ENG9B-F1 — STOP at R-B4's registered rail (no product or test change made)

**Verdict: STOP.** R-B4: "If the new test needs any other file absent from this tree, STOP and report it with the import
chain." It does. Stopped before any edit, build or gate (L175 lists "R-B4's missing import" as a seat stop). Nothing in
F01/F02/F03/F05 is started; F04 is not ported.

## The missing import (R-B4)

`tensor_cuda/tests/test_int4_reference_cpu.py:33` → `import int4_cases as C` → **`tensor_cuda/tests/int4_cases.py`, absent
at HEAD `bc4f98a81`** → `int4_cases.py:22` → `import int4_reference as R` (present). Its other imports: stdlib +
NumPy. Chain ends there.

Confirmed by running, not only reading (scratch git archive of HEAD's `tensor_cuda/tests`, `CUDA_VISIBLE_DEVICES=99`,
own systemd scope):

| Probe | Tree | Result | Receipt |
|---|---|---|---|
| A | the two R-B4 ports only | rc 2 — `ModuleNotFoundError: No module named 'int4_cases'` | `artifacts/eng9b_f1/RB4_PROBE_A_two_ports.txt` |
| B | A + `int4_cases.py` from `7a562b646` | rc 0 — `79 passed, 1 warning in 2.77s` | `artifacts/eng9b_f1/RB4_PROBE_B_plus_int4_cases.txt` |

sha256 at `7a562b646` (also in `RB4_STOP.json`): `INT4_CONTRACT.md` `e6bc4287…7524f`; `test_int4_reference_cpu.py`
`d8c1304a…bc44a4`; `int4_cases.py` `934e01eb…41be0`.

**Fix to decide:** add `int4_cases.py` as a third byte-for-byte port (and to the writable set). Probe B shows that suffices
for the CPU test.

## Other order conflicts to settle in the same amendment (found while reading; none worked around)

1. **GBF4 "every citation path in the four int4 files resolves" cannot pass even with the third port.** A filename scan
   finds absent paths: in the round-1 files, `core/quantized_linear.py` (`test_int4_linear.py:2`; `int4_reference.py:27,
   462`) and `MUTATIONS.md` (`int4_reference.py:32`), absent at `7a562b646` too; and in `INT4_CONTRACT.md`,
   `artifacts/tx3_f1/sass/…`, `orders/TX3_F1B_FIX.md`, `verdict.py`, `artifacts/tx3_f1b/gpu_runs/run1/measured_int4_linear_ulp.tsv`,
   `artifacts/tx3_f1/cpu/sensitivity_counts.tsv`, `grapa/deterministic.py` and others. Suggest scoping GBF4 to F04's
   targets (`INT4_CONTRACT.md` and `test_int4_reference_cpu.py`) and listing the rest as known historical references.
2. **R-B1's example forms collide with existing GPU-only tests.** `test_fix7_findings.py:197-200` swaps the hook's `_C`
   for a proxy whose only override is `synchronize(self)`; `:303` then asserts the injected error is logged, which fails
   if the hook calls a new private entry unconditionally or passes `synchronize` an argument. Separately, the native
   trace modules in `test_fix6:309`, `test_fix7:722` and `test_fix8:154` bind `&tcs::synchronize_and_release_all`
   directly, so an added parameter (even defaulted) breaks their no-argument calls, and an overload makes the address
   ambiguous. Planned design: leave `synchronize_and_release_all()` untouched, add a separately named native exit
   release, and have the hook use its private entry only while `C.synchronize` is still the module's own function,
   otherwise calling the replacement. No public signature or assertion changes; confirm or rule otherwise.
3. **GBF5 is not fully CPU-demonstrable.** `test_fix2/7/8_findings.py` skip at module level without a GPU, so all six
   exit-message tests run only in GBF8 (round 1 ran them green on SE in `gpu_tcs_E`).
4. **GBF6 "empty" lane vs the GPU rule.** The order and the dispatch both say keep `CUDA_VISIBLE_DEVICES=99` and never
   override it. Unless the empty value is authorized, the plan is lane 99 only, with the empty lane recorded in
   `LEAD_RUN_ADDED.json`.
5. **L191's import test is outside the writable set.** It names `tensor_cuda/tests/test_eng9b_f1_verdict_import.py`,
   but new tests are allowed only under `tc_signal/tests/` (GBF9 would fail it). Add the path, or allow it in
   `tc_signal/tests/`.
6. **Round 1's `test_eng9b_verdict_import.py` will pick up the new scripts.** It globs `scripts/eng9b_*.py` and exempts
   only `eng9b_gpu_step.py`, so a byte-for-byte copy as `eng9b_f1_gpu_step.py` would fail it. Plan: keep the lease
   check as the first statement but run it only when the file runs as a script (how the staged lines run it); confirm
   that satisfies L125.
7. **The new int4 CPU test falls under the L58 exclusion** (its docstring names `CUDA_VISIBLE_DEVICES`), so the CPU
   suite lane skips it; GBF4 has to run it standalone, and `tcs_F_*` does not cover it.

## Gates and "Done" items

| Item | Status |
|---|---|
| GBF0–GBF3, GBF5–GBF9 | NOT RUN (stopped first) |
| GBF4 | STOP (missing import) |
| mBF1–mBF3, Build SF, `DEVICE_ROUTES.json`, `EXPECTED_CHANGES.json`, `GPU_LINES.json`, dry-runs | not started |

**Module checks (recomputed, all match round 1's report):** SB `fdfb32da61d400ddac65f60b386754ef51a8ab3c415e15027c0bb778ff3e8395`;
SE `7282da048ce56812f33c4a07d41ad9d9fba96ed914d53f6b2bcb7b8cf774c566`; engine E
`2c362061f9928f070d45136a2a498d1cd52f77b503baef9b10da823ecefffa7a`.

**R-B4 review check (by reading the report, not by running):** no REV3 finding applies to `test_int4_reference_cpu.py`.
REV3-F01 is in `STAGED_GPU_COMMANDS.sh`; REV3-F02 in the constructed-outcome plugin and that staged script; REV3-F03 and
F04 in `verdict.py`.

**F03, partial read only (not a census):** the operand-taking plan and run entries read (conv, LSTM, norms, small ops)
call `drain_completed()` first and so already mark; the unmarked routes seen are those REV1 named.

**Consumer notice / CHANGELOG entry:** none (nothing changed).

## Deviations

- The probe command block ended with exit 2 because its final `ls` looked for a `conftest.py` that does not exist; the
  probes had already finished, with their exit codes in their logs.

## Files written

Under `artifacts/eng9b_f1/`: `RB4_STOP.json` (git-ignored by the `*.json` rule; needs a forced add),
`RB4_PROBE_A_two_ports.txt`, `RB4_PROBE_B_plus_int4_cases.txt`. Scratch left at `/mnt/ForgeRealm/tmp/eng9bf1_rb4/`.
`git diff` on tracked files is empty. No git writes, no GPU, no deletes.

## Prior art

No algorithm was implemented this round. For the planned F05 citation, the one in `test_eng9b_exit.py:3-4` fits both code
sites: the CUDA Runtime error model (`cudaGetDeviceCount` returning `cudaErrorNoDevice`), CPython `atexit`, and P1T-FIX2
N1 in this repository. No prior art known for telling an exit hook's own release call apart by a private entry.
Unverified, lead to check: "atexit suppress no device error private entry".
