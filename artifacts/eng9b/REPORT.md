# ENG9-B report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG9B_ENGINE_BACKLOG_FIXES.md` (`885ad380c`), on branch `eng9b` (base `b64eeb39d`).

---

ENG9-B is done on the CPU side: every CPU gate passes and the five CPU mutants are killed. GB3, GB4 (with mutant mT1) and GB8 need a GPU, so they are staged for you and not yet run. All 18 staged lines exit 78 in a forge-gpu-run dry run. The governor is halted right now (budget 0), so the L79 check that the dry-run budget covers `--min` cannot pass yet; see LRA-1 below.

No git writes, no GPU use, no compute-sanitizer, nothing deleted. CPU work ran with `CUDA_VISIBLE_DEVICES=99`; builds and suites ran in their own `systemd-run --user --scope` (MemoryMax=12G, OOMPolicy=continue).

## Gate verdicts

| Gate | Verdict | Receipt (under `artifacts/eng9b/`) |
|---|---|---|
| GB0 | 20 of 21 cites found at the cited line; `dlpack_operand.cpp:2155-2160` (`cudaPeekAtLastError()`) is one line earlier, at 2154. L01 preflight all rc 0 | `GB0.json`, `PREFLIGHT_L01.txt` |
| GB1 | PASS, 43 checks | `GB1.json`, `rows/ROWS_{B,E,MN1,MN2}.json`, `INSTRUMENTS.json` |
| GB2 | PASS, 36 checks | `GB2.json`, `rows/ROWS_{BU,EU,MN3}.json` |
| GB3 | staged, not run (GPU) | `GPU_LINES.json` line `gb3`; `HOST_PROOF.json` |
| GB4 with mT1 | staged, not run (GPU) | line `gb4`; `HOST_PROOF.json` (mT1 marker seen on the host) |
| GB5 | PASS, 7 checks | `GB5.json`, `suite/gb5_S6`, `suite/gb5_B` |
| GB6 | PASS, 13 checks | `GB6.json`, `tcsig/ROWS_{SB,SE,MS1,MS2}.json` |
| GB7 | PASS: 3,445 IDs on B, 3,461 on E; 16 differences, all registered; 0 unexpected | `GB7.json`, `suite/cpu99_{B,E}`, `suite/cpu99tcs_{B,E}` |
| GB8 | staged, not run (GPU) | lines `gpu_{B,E}_01..05`, `tcs_{B,E}_01..03` |
| GB9 | CPU part PASS (5 of 5 killed); mT1 staged | `GB9.json`, `MUTANTS_N.json`, `MUTANTS_S.json` |
| GB10 | PASS, 1,507 entries, 0 outside the writable set | `GB10.json`, `GB10_status.txt` |
| L189 clean export | PASS: 19 IDs, identical outcomes in the worktree and in E's export | `GB7_CLEAN_EXPORT.json` |
| L191 | `NAME_CHECK.txt` PASS; `VERDICT_FIXTURES.json` PASS (pass→PASS, fail / missing receipt / wrong module sha256→FAIL); `test_eng9b_verdict_import.py::test_import` passed in GB7 | as named |
| L79 | `HOST_PROOF.json`: 3 steps × 3 entries at bf16 [1,1,1,4] prepared on B and E. `LEASE_SIDE.json`: all 18 lines exit 0 with RESULT.json, device nodes absent | as named |

## Part B1: engine and tests

**Row 13, gemm_apa row0 (R-N1, R-N2 (a)).**
- `tensor_cuda/src/gemm_apa.cu:108` now reads `if (S < full_lq || row0 < 0 || row0 > full_lq - L)`, same message. Line 107 is the one-line code-site citation (`// ENG9B R-N1. Prior art: CERT C INT32-C. ...`).
- `gemm_apa.cu:679` now reads `const int64_t chunk_row0 = is_causal ? row0 + q0 : 0;`.

GB1, using S0-B's stand-in compiled unchanged (I1):
- On all three entries, E refuses row0 = 2^63-1 (L=1 and L=2) and 2^63-2 (L=2) with the exact message and 0 CUDA calls.
- B passes validation on the same rows. Its first-entry counts equal `PROBES.json`: 26/3/11 calls/launches/allocations for 2^63-1 and for row0 0; 0/0/0 for 2^63-2 and for row0 1.
- At the boundary (L=1, S=Lq=2), row0 = 1 is accepted on B and E with equal counts; row0 = 2 is refused on both with 0 calls.

GB1 call sequences used a second stand-in, I2. It is a copy of `eng8h_fakert.c` with an ordered call log, plus stand-ins for cuBLASLt and `cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`; the changed lines are in `INSTRUMENTS.json`. With it, whole calls run to completion. The valid causal and non-causal calls give identical sequences on B and E for all three entries (93, 87, 87, 81, 54 and 54 entries).

GB2, UBSan pair (`-fsanitize=signed-integer-overflow`, recoverable mode):
- The non-causal row uses H=1024, S=7000, L=2, zthr=-inf, which gives a query chunk of 1, so the loop runs twice. With row0 = 2^63-1, B_U reports `gemm_apa.cu:678:15: runtime error: signed integer overflow: 9223372036854775807 + 1`.
- E_U runs that row clean and completes it.
- Every GB1 row runs clean on E_U.
- B_U also reports the old causal bound overflowing at `:107:47`.

**Row 10 (2), the int4 test claim (R-T1 (a)).**
- `tensor_cuda/tests/test_int4_linear.py` and the new `tensor_cuda/tests/int4_reference.py` are byte-for-byte copies from `tx3-f1` (7a562b646). Their sha256 are 7b48f008… and e3c48b81…; the base file's was 3f9d90f0…. No line was changed after copying (`COPIED.json`).
- On the CPU, the reference with mT1's double rounding gives 6,963 fp16 differences against D1 (the contract, `RN16(RN32(s*q+z))`), so the ported test can kill mT1 (`HOST_PROOF.json`). Whether it does is GB4, on the GPU.

**O4 (R-G1).** The comment line at `tensor_cuda/tensor_cuda/nn.py:610` is deleted, and the file's AST is unchanged (`COPIED.json`).

## Part B2: tc_signal exit guard (R-S1 (a))

- `dlpack_operand.cpp:1864-1876`: a process-wide "device requested" flag, set first thing in `drain_completed()`, which every operand-taking entry point calls first.
- `dlpack_operand.cpp:2180`: public `synchronize()` called outside the exit runner sets the same flag.
- `dlpack_operand.cpp:2107-2120`: the quiet rule. It holds only when all of these are true:
  - the exit runner is running;
  - the runner recorded an absent-device code;
  - no device was requested;
  - nothing is pending;
  - the only unreported records are the prior-error slot and the drain's own records, and every one of them carries that code.
- `dlpack_operand.cpp:2194-2197`: when the rule holds, the records are cleared and nothing is written.
- `dlpack_operand.h:271-272`: declarations for the flag and the absent-device setter.
- `tc_signal/src/bindings.cpp`: `:19` includes `cuda_runtime.h`. `:466-477` define `absent_device_code()`: `cudaGetDeviceCount` returning `cudaErrorNoDevice`, or `cudaErrorInsufficientDriver` with driver version 0. `:481` calls it only when no device was requested.
- No new CUDA call was added to `dlpack_operand.cpp`, because the fix6/7/8 trace modules compile it with stub CUDA symbols. `__init__.py` is unchanged.

GB6, with CUDA hidden:
- Import-only process: E writes nothing to stderr; B writes the exit line.
- Injected error (`cuda:current_device` armed): E still writes the line with `cudaErrorLaunchFailure`.
- Public `synchronize()`: still raises `cudaErrorNoDevice` on E, and the exit line is still written.

## Part B3: SP4G merge check (GB5)

Both commits were run from git archives with the same modules. 6f23891f7 has 167 IDs (120 passed, 47 failed); b64eeb39d has 163 (120 passed, 43 failed).
- Exactly the four registration-preservation IDs of a3–a6 are gone; all four failed at 6f23891f7.
- Every other ID keeps its outcome.
- The four lab files are AST-identical to the removed functions.
- The 43 failures on both commits are the clean-export failures S0-B recorded as O2.

## Mutants (GB9)

| Mutant | Killing row | Result |
|---|---|---|
| mN1 (old `row0 + L > full_lq`) | GB1 attention, row0 = 2^63-1: 26 CUDA calls where E makes 0 | KILLED, marker seen |
| mN2 (`row0 >= full_lq - L`) | GB1 boundary row0 = 1 (L=1, S=Lq=2): refused | KILLED, marker seen |
| mN3 (`chunk_row0 = row0 + q0` always) | GB2 UBSan non-causal row: overflow at `gemm_apa.cu:680` | KILLED, marker seen |
| mS1 (quiet rule accepts any code) | GB6 injected-error row: no exit line | KILLED, marker seen |
| mS2 (quiet rule in public `synchronize()`) | GB6 public row: no raise | KILLED, marker seen |
| mT1 (dequant double rounding) | GB4 `MT1_ported` (survival row `MT1_base`) | STAGED; marker seen on the host |

## Module sha256 (`build/BUILD_<arm>.json`)

| Arm | sha256 |
|---|---|
| B | `60d420335f6dfc2902fae504590a2ff9176a3241c4131650c242b6a9420d32cc` |
| E | `2c362061f9928f070d45136a2a498d1cd52f77b503baef9b10da823ecefffa7a` |
| B_U | `b6fbd3548e8f5b3cacd8e9aa102a92aa8015d42c63cc899524de4dc4eadf3fb8` |
| E_U | `cc6f8eea73588ec667e29e2f14316196d9033286451c67385c98e3fe0bd42cdf` |
| MN1 | `d4d4e4e53708ef2f5a9dd49c19b81141c031f1d53e7d8359b17fb0473af523a8` |
| MN2 | `0f85e11ef65b24bbc3bf85c75da083e078e0f6d25b817f1317a934d5eb114bdb` |
| MN3 | `2c8e58e2918c78be1c3609f53e53f9c53b44c8e539f7d79b2981a0f5fa2f9090` |
| MT1 | `79bac0d7081076ba48ac1a6b85c8027b65eda0bf61afb79373e497960b1ff079` |
| tc_signal SB | `fdfb32da61d400ddac65f60b386754ef51a8ab3c415e15027c0bb778ff3e8395` |
| tc_signal SE | `7282da048ce56812f33c4a07d41ad9d9fba96ed914d53f6b2bcb7b8cf774c566` |
| tc_signal MS1 | `59fdaf44ed4c928618988731d547c5534361d8de41db77c49a4020a44b0eaa6b` |
| tc_signal MS2 | `57e3baf6cb9f798c1517f9922fe8550741deb5b2c6e0aefb9f6fef2ae65e284e` |

Each tensor_cuda build took about 4 minutes and each tc_signal build about 20 seconds. Build directories total 436 MB (374 tensor_cuda, 62 tc_signal); `artifacts/eng9b` is 75 MB. /mnt/ForgeRealm had 156 GB free at the end.

## EXPECTED_CHANGES.json and GB7

`EXPECTED_CHANGES.json` (sha256 `2455cd48…`) was registered before any E-family run. It allows:
- **New E-only IDs:** 12 in `test_eng9b_row0.py`, 1 `test_eng9b_verdict_import.py::test_import`, and 3 in `tc_signal/tests/test_eng9b_exit.py`. Expected outcome: passed on the CPU lane; on the GPU lane, skipped except the import test, which passes.
- **Same three IDs of `test_int4_linear.py`:** outcome must be equal on B and E.

GB7 observed exactly the 16 new IDs, all passed. The int4 IDs were equal: two failed on both (no device), one passed on both. The L58 guard left 44 files that name `CUDA_VISIBLE_DEVICES` out of GB7 and listed them for GB8; they include the six tc_signal exit-message tests (`GB7.json` `l58_excluded_files`).

## Staged GPU lines (`GPU_LINES.json`, dry runs in `gpu_dry/`)

Command shape: `forge-gpu-run --min <m> --max 540 --label eng9b-<line> -- timeout <t>s python3 -B -P scripts/eng9b_gpu_step.py <line>`.

| Lines | min / timeout | What it runs | Dry-run exit |
|---|---|---|---|
| `gb3` | 180 / 300 | GB3 on B and E | 78 |
| `gb4` | 180 / 300 | GB4 with mT1 (E, MT1, B) | 78 |
| `gpu_B_01..05`, `gpu_E_01..05` | 480 / 500 | GB8 core suite (`tensor_cuda/tests`, `tests`), 200 s parts | 78 each |
| `tcs_B_01..03`, `tcs_E_01..03` | 480 / 500 | GB8 tc_signal suite, 200 s parts | 78 each |

- The lease check is the step's first statement, `scripts/eng9b_gpu_step.py:17-19`, before the engine is imported and before `CUDA_VISIBLE_DEVICES` is read (L125). Every line uses this one step script.
- After the runs: `python3 -B -P scripts/eng9b_gpu_verdict.py` writes `GPU_VERDICT.json`.

Items moved to you (`LEAD_RUN_ADDED.json`):
- **LRA-1:** every dry run reported state "halted", budget 0, `would_start` false. Re-run the dry runs inside the GPU window to show the budget covers `--min`.
- **LRA-2:** there is no recorded GPU time for tc_signal/tests at this budget. If a series is incomplete after its staged parts, add the next part number with the same command.
- **LRA-3:** GB3, GB4 and GB8 are GPU-only.

## R-T1 review check (TX3-F1-REV3, 7a562b646)

None of the four REV3 findings applies to the two ported files; all are in TX3-F1's GPU gate tooling, so nothing was fixed here:
- **REV3-F01:** `artifacts/tx3_f1/gpu/STAGED_GPU_COMMANDS.sh` (exit status not passed on).
- **REV3-F02:** `artifacts/tx3_f1/gpu/synthetic/tx3f1c_constructed_outcome.py` and the staged script (an inherited pytest plugin).
- **REV3-F03:** `artifacts/tx3_f1/gpu/verdict.py` (nested JUnit elements).
- **REV3-F04:** `verdict.py` (retry ordering).
- REV1-F05, which REV3 still lists as partly closed, is also in `STAGED_GPU_COMMANDS.sh` and `verdict.py`.

One observation outside REV3: the ported docstring cites `artifacts/tx3_f1/INT4_CONTRACT.md`, which does not exist in this tree. It was kept because the port is byte for byte.

## Deviations and interpretations

1. **Build E source.** I could not commit, so E is `git archive b64eeb39d` with the changed and new worktree files overlaid. Each overlaid file and its sha256 is in `BUILD_E.json` and `suite/TREE_E.json`.
2. **Meaning of "no device was ever used" (R-S1).** I read it as: no tc_signal entry point asked for device work, and the device count query says no device. The survey's definition alone (16a.4) would silence `test_fix2_findings.py:155` and `test_fix7_findings.py:292`, which the order says must keep passing; the request flag keeps them printing. Residual: `cublas_config`, `fp32_divide_probe`, `build_info` and `lstm_cublas_config` (the last is in `lstm_bindings.cpp`, outside the writable set) do not set the flag. A no-device process whose only tc_signal call is one of those exits quietly; the call itself still reports its own error to the caller.
3. **GB1 sequences and GB2 use the I2 stand-in.** S0-B's stand-in stops every call at `cublasLtCreate`, so a call never reaches its second chunk. GB2 also uses UBSan's recoverable mode and reads the reports from stderr.
4. **Suite runner change.** Running tc_signal/tests in the same pytest session as the rest made `tests/test_bp_kernel_2.py` import tc_signal's `conftest.py`, a collection error. tc_signal/tests now runs as its own session (`--group tcs`). The first round's receipts are kept in `superseded_r1/`.
5. **L56 (b) repairs of my own scripts (3):**
   - I2 lacked an occupancy stand-in, so the cub scan failed with "no CUDA-capable device"; added, and the rows re-run.
   - The GPU child's random seed depended on row order, which would have given B and E different inputs; fixed before any run.
   - The clean-export rule required pytest exit 0, although two device tests fail on the CPU by design in both runs; changed to per-ID equality (`superseded_r2/`).
6. **Lean-code self-correction.** A what-comment I had added at `dlpack_operand.h` was removed. SE, MS1 and MS2 rebuilt bit-identical; GB6, tree E, GB7, the clean export, the name check, the dry runs and the lease side were all re-run (`superseded_r3/`).
7. **L56 (a) slip.** The first pre-check had no basetemp parent directory; re-run.
8. **Lean code in tests.** The ported tx3-f1 files keep their long docstrings because R-T1 requires byte for byte. The new test files have a one-line docstring plus the Prior Art citation.

## Files written

Modified:
- `tensor_cuda/src/gemm_apa.cu`
- `tensor_cuda/tensor_cuda/nn.py`
- `tensor_cuda/tests/test_int4_linear.py`
- `tc_signal/src/dlpack_operand.cpp`
- `tc_signal/src/dlpack_operand.h`
- `tc_signal/src/bindings.cpp`

New:
- `tensor_cuda/tests/int4_reference.py`
- `tensor_cuda/tests/test_eng9b_row0.py`
- `tensor_cuda/tests/test_eng9b_verdict_import.py`
- `tc_signal/tests/test_eng9b_exit.py`
- 14 scripts: `scripts/eng9b_{audit,build,compare,gb0,gb5,gpu_child,gpu_line,gpu_step,gpu_verdict,host_proof,lease_side,rows,suite,tcsig}.py`
- `artifacts/eng9b/**`, including `superseded_r1`–`r3`

Build dirs:
- `tensor_cuda/build-eng9b/{B,BU,E,EU,MN1,MN2,MN3,MT1}`
- `tc_signal/build-eng9b/{SB,SE,MS1,MS2}` plus `SE.old_*`, `MS1.old_*`, `MS2.old_*` (renamed, not deleted). Do not commit the build dirs.

Scratch left in /tmp: `/tmp/eng9b_{fakert,proto,pt,scratch,tmp}`, `/tmp/eng9b_src_*` (including `.old_*`), `/tmp/eng9b_tree_{B,E,S6}` and `/tmp/eng9b_tree_E.old_r{1,2,3}`.

The write list comes from an observed `git status --porcelain --ignored` (`GB10_status.txt`).

## CHANGELOG entry (for `tensor_cuda/CHANGELOG.md`)

> **2026-12-21, ENG9-B** (order 885ad380c; commit: lead to fill). Rulings R-N1, R-N2 (a), R-T1 (a), R-S1 (a), R-G1; requirement: zero known engine defects.
> - **gemm_apa:** the causal row0 bound is now `row0 > full_lq - L`, so an out-of-range row0 near INT64_MAX is refused before any CUDA call with the existing message. The query-chunk row0 is formed only on the causal path. No in-range result changes.
> - **test_int4_linear.py:** replaced by tx3-f1's contract test (dequant bitwise against `RN16(RN32(s*q+z))`, a composition identity and a derived bound), plus its pure-NumPy `int4_reference.py`.
> - **nn.py:** the stale GroupNorm reshape comment is removed.
> - **tc_signal:** the at-exit guard no longer prints its `synchronize()` failure in a process that has no CUDA device, never asked tc_signal for device work and has nothing pending. Public `synchronize()` still raises, and every other exit failure is still logged.
> - **New tests:** `test_eng9b_row0.py`, `tc_signal/tests/test_eng9b_exit.py`, `test_eng9b_verdict_import.py`.

## Prior art

- **R-N1 overflow-free bound:** CERT C INT32-C (rearranging a comparison so no intermediate leaves the operand range); this repo's NARROW-F1 midpoint fix. Taken: the rearrangement. Mine: nothing new.
- **R-N2:** no prior art known to me (form a value only on the path that reads it).
- **UBSan `-fsanitize=signed-integer-overflow`** as the instrument for GB2: GCC 4.9 (2014) and Clang. Unverified; lead to check.
- **Stand-ins (I1, I2):** LD_PRELOAD interposition, as in this repo's ENG3, ENG8-A and ENG8-H stand-ins. The cuBLASLt and occupancy stand-ins and the ordered call log are mine; no prior art known to me.
- **R-T1:** TX3-F1's SASS-read contract (this repo); IEEE 754 round-to-nearest; Higham (2002) §3.1; mutation testing, DeMillo, Lipton and Sayward (1978). Unverified; lead to check the citation years.
- **R-S1:** CUDA Runtime error model (`cudaGetDeviceCount` returns `cudaErrorNoDevice`); CPython atexit; P1T-FIX2 N1 and `bwd_selftest.cpp`'s no-device rule (this repo). The "device requested" flag is mine; no prior art known to me. Search terms for the lead: "suppress atexit CUDA error no device".
- **Lease side, suite runner, verdict, compare:** adapted from this repo's ENG8-M1 r2 scripts (`COPIED.json`); bubblewrap; pytest hook API.
- **SP4G AST identity:** Python `ast.dump` comparison, as SP4G-PIN2's `G1_G4_AST.json`.

All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/` unless they start with `/tmp`.
