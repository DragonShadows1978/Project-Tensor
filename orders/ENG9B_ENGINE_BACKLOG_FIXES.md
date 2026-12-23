# ENG9-B: fix the live engine backlog rows ENG9 S0-B found (gemm_apa row0, the int4 test claim, tc_signal's exit message), and check the lead's SP4G merge

**Dispatched 2026-12-21** on branch `eng9b`, worktree `tensor_fork_apa_wt_eng9b`. Base `b64eeb39d` = production main
`6f23891f7` + the ENG9 S0 orders and S0-B receipts + the lead's merge of `sp4gpin2` (ruling R-P1 (a); tests only, no
engine file). This is an implementing round. Its GPU lines are staged for the lead; the seat runs none.

## Why

The standing goal is zero known engine defects; real findings are fixed, never waived. ENG9 S0-B
(`docs/ENG9_S0_BACKLOG_SURVEY.md`, receipts `9bca58143`) re-read sixteen open rows at `6f23891f7` and found four live.
One is closed by the lead's merge (SP4G pins). This round fixes the other three, plus one stale comment. Read the
survey's sections 10, 13 and 16a and its draft order before starting: they are the design this order adopts, with the
rulings below.

## The work

**Part B1, engine and tests.**
1. **Row 13, gemm_apa row0 (NARROW-ROW0).** `tensor_cuda/src/gemm_apa.cu:107` checks the causal bound as
   `row0 + L > full_lq`, which overflows for `row0` near `INT64_MAX` (S0-B measured `row0 = 2^63-1` passing validation
   with 26 CUDA calls; `2^63-2` refused). `:678` forms `chunk_row0 = row0 + q0` on every path, which overflows on the
   non-causal path for such a `row0`.
   - **R-N1:** rewrite the causal check in an overflow-free form, `row0 > full_lq - L` (after the existing `S < full_lq`
     and `row0 < 0` tests), with the same message.
   - **R-N2 (a):** form `chunk_row0` only on the causal path; the non-causal path never adds `row0`.
   - **R-N3:** the instruments are the stand-in runtime rows (CPU, as S0-B's `PROBES.json`) and a UBSan build pair
     (`-fsanitize=signed-integer-overflow`, B_U and E_U) for the non-causal overflow, which no call count can see.
2. **Row 10 (2), the int4 test claim.** `tensor_cuda/tests/test_int4_linear.py:5-7` claims on-device dequant matches
   NumPy bit-exactly; `:66` asserts `< 1e-2`. S0-B's host emulation: 6,963 of 16,384 fp16 elements differ from the
   test's own NumPy reference.
   - **R-T1 (a):** port the rewrite from the lab branch `tx3-f1` (`test_int4_linear.py` and the new
     `int4_reference.py`, contract `D1 = RN16(RN32(s*q+z))`), copied byte for byte with every changed line listed.
   - First read that branch's last review, `docs/TX3_F1_REV3_REPORT.md` (receipts `7a562b646`, REJECT on gate tooling).
     If any of its findings applies to the two files you port, not only to TX3-F1's gate scripts, fix it here and
     list it. A finding is fixed, never carried.
3. **O4.** The comment at `tensor_cuda/tensor_cuda/nn.py:610` ("NDArray::reshape does not infer -1") is false since
   `ec96f49f5`. **R-G1:** delete that comment line only; the reshape call stays as it is.

**Part B2, tc_signal (row 16a, TCSIG-EXIT-NODEVICE-NOISE).** In any process with CUDA hidden, tc_signal's at-exit
release guard prints `tc_signal: synchronize() at exit failed (... cudaErrorNoDevice ...)` even though no device memory
exists (`tc_signal/tc_signal/__init__.py:311-314, 332-334`; `tc_signal/src/dlpack_operand.cpp:1537-1542, 2155-2160`).
- **R-S1 (a):** quiet only at exit, and only when no device was ever used and nothing is pending. Public
  `synchronize()` keeps raising when there is no device. Every other exit failure keeps its message: the tests that
  assert it (`tc_signal/tests/test_fix2_findings.py:155`, `test_fix7_findings.py:292, 303, 356, 545`,
  `test_fix8_findings.py:458`) keep passing unchanged.

**Part B3, check the lead's SP4G merge (row 15).** On a git archive of `6f23891f7` and one of `b64eeb39d`, collect and
run the SP4G test files on CPU: exactly the four IDs `test_apa_sp4g_a{3,4,5,6}`'s preservation tests are gone; every
other SP4G ID keeps its outcome; the four lab files in `artifacts/apa_sp4g/` are AST-identical to the functions removed.

**Out of this round:** row 16b (TCSIG-FIX8-L2-WAIT, closed by ruling R-S2 (a) as a process stall), row 14's carry,
row 11's ABI, O1 (EB3/EB4 norm guard), O2, O3, ENG7REV2 F02/F03, GRM's band mask, and the autograd successors.

## Gates (registered here, before any after-run)

- **GB0:** re-locate every cite above at `b64eeb39d`; a failed re-location is reported, not a STOP. Preflight L01.
- **GB1 (CPU, stand-in):** on the three `apa_gemm_selective_*` entries:
  - E refuses `row0 = 2^63-1` (causal) with the exact existing message and 0 CUDA calls; B's counts equal S0-B's
    `PROBES.json`;
  - the boundary `row0 = full_lq - L` is accepted on B and E with equal call counts, and `full_lq - L + 1` is refused on
    both;
  - one valid causal and one valid non-causal call make equal call sequences on B and E.
- **GB2 (CPU, UBSan pair):** a non-causal call with `L` over one chunk and `row0 = 2^63-1` reports signed overflow on
  B_U and runs clean on E_U; GB1's rows run clean on E_U.
- **GB3 (GPU, staged):** on E, one causal refusal on the device; one in-range causal and one non-causal call bitwise
  equal to B (per element on same-width unsigned views, after dtype and shape checks).
- **GB4 (GPU, staged):** the ported `test_int4_linear.py` passes on E; mutant mT1 survives the base file and is killed
  by the ported one.
- **GB5 (CPU):** Part B3.
- **GB6 (CPU, tc_signal B and E builds):** with `CUDA_VISIBLE_DEVICES` hidden, a process that imports tc_signal and
  exits prints nothing from the guard on E and the line on B; a process with an injected exit error prints the line on
  E; public `synchronize()` with CUDA hidden raises on E.
- **GB7 (CPU):** per test ID, B against E (`tensor_cuda/tests`, `tests`, `tc_signal/tests` CPU-runnable files), with 0
  differences outside the intended changes, which you register in `artifacts/eng9b/EXPECTED_CHANGES.json` before the
  first E run.
- **GB8 (GPU, staged):** the GPU suite per test ID, B against E, same rule (lead runs it).
- **GB9:** every mutant below killed by its named row, with the marker showing the row ran the mutated line.
- **GB10:** write and scope audit: `git status --porcelain --ignored` lists only the writable set.

## Mutants

Each mutant prints `ENG9B_MUTANT_LINE <id>` on stderr when its mutated line runs (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mN1: causal check left as `row0 + L > full_lq` | GB1 `row0 = 2^63-1`: E gives 0 CUDA calls (the mutant gives 26) |
| mN2: off by one (`row0 >= full_lq - L`) | GB1 boundary row: `row0 = full_lq - L` accepted |
| mN3: `chunk_row0 = row0 + q0` restored on the non-causal path | GB2 UBSan row reports the overflow |
| mT1: dequant double rounding | GB4: the ported test fails on the device |
| mS1: exit-quiet rule accepts any error code | GB6 injected-error row: the line is still printed |
| mS2: quiet rule applied to public `synchronize()` | GB6: public `synchronize()` with CUDA hidden raises |

## CPU and GPU lines

- **CPU (the seat runs them):** GB0, GB1, GB2, GB5, GB6, GB7, and the mutants mN1, mN2, mN3, mS1, mS2.
- **GPU (the seat stages, the lead runs):** GB3, GB4 with mT1, GB8. Write each as a `forge-gpu-run` line with
  `--min`/`--max` and an inner `timeout` in `artifacts/eng9b/GPU_LINES.json`, with a script that writes its receipt and
  a verdict script the lead runs after. Dry-run each through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).
  The lead coordinates the GPU window with GRM.

## Mechanism & scope

- **Measures:** (i) whether `apa_gemm_selective_*` refuse an out-of-range causal row0 without signed overflow and form no
  overflowing chunk row0; (ii) whether `test_int4_linear.py` asserts what it claims; (iii) whether tc_signal's exit
  guard is quiet when no device was ever used and loud otherwise; (iv) whether the lead's SP4G merge removed exactly the
  four tests.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/docs/ENG9_S0_BACKLOG_SURVEY.md`
- **Exercises:** Build E against Build B (both from git archives, same configuration as S0-B's build); the stand-in
  runtime on CPU; a UBSan build pair; tc_signal B and E builds; staged GPU lines.
- **Does not cover:** the out-of-round items listed above; any consumer change; timing.
- **Operand census:** the three `apa_gemm_selective_*` bindings (`bindings.cpp:2549-2575`, debug binding `:2588`);
  `test_int4_linear.py`'s callers (S0-B's `CALLER_CENSUS.json`); tc_signal's exit path and the six tests that assert
  its message; the SP4G files.
- **Baseline isolation:** Build B from a git archive of `b64eeb39d`; Build E from a git archive of your tip state
  (product and test files only), each with its sha256; never the live worktree.
- **Required evidence:** under `artifacts/eng9b/`: the gate receipts GB0 to GB10, the mutant table with killing rows,
  the build records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; weakening or deleting any existing
  assertion except the claim in `test_int4_linear.py`'s docstring that R-T1 replaces; git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b`
(branch `eng9b`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/gemm_apa.cu`;
- `tensor_cuda/tests/test_int4_linear.py` and new `tensor_cuda/tests/int4_reference.py`;
- `tensor_cuda/tensor_cuda/nn.py` (the one comment line at 610 only);
- `tc_signal/src/dlpack_operand.cpp`, `tc_signal/src/dlpack_operand.h`, `tc_signal/src/bindings.cpp`,
  `tc_signal/tc_signal/__init__.py`;
- new `tensor_cuda/tests/test_eng9b_*.py` and `tc_signal/tests/test_eng9b_exit.py`;
- new `scripts/eng9b_*.py`, `artifacts/eng9b/`, `tensor_cuda/build-eng9b/`, `tc_signal/build-eng9b/`;
- scratch under `/tmp/eng9b_*`. Point `TMPDIR` there.

**Read-only:** everything else here, including `tensor_cuda/CHANGELOG.md` (put your entry in the final report; the lead
appends it); every other worktree (`tensor_fork_apa_wt_s0y` has a survey seat working in it); the production
repository; the consumer roots (grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git is allowed; `git archive` to a file under `/tmp/eng9b_*` is allowed). No subagents. No
  background waits. Every command under 30 minutes (builds under 60), with `timeout` and `nice -n 19`.
- Builds and suite runs over 1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G
  -p OOMPolicy=continue -p CPUWeight=50`, started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm` before each build; stop building below 40 GB free.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside
  `/tmp`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** nvcc 12.6, gcc, cmake, strace and the UBSan runtime: `--version` and a no-op each; a no-op row through the
  stand-in.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies from `tx3-f1`: `test_int4_linear.py` and `int4_reference.py`, byte for byte into the tree, then every
  changed line listed with sha256 before and after; S0-B's probe script, if reused, copied the same way into
  `scripts/eng9b_*`.
- **L09:** clock files none: no file is compared whole; GB3 compares tensors per element on same-width unsigned views
  after dtype and shape checks. line 31: "copied byte for byte with every changed line listed" (L08 copy check by
  sha256 and line diff, not an identity gate); line 48: "AST-identical to the functions removed" (compared by
  `ast.dump` of each function, no clock or path field in it).
- **L16:** the cheapest pass for row 13 fixes only the causal check and leaves `:678`: mN3 and GB2 exclude it. For 16a,
  the cheapest pass silences every exit line: mS1 excludes it. For 10 (2), the cheapest pass edits the docstring only:
  GB4's mT1 row excludes it.
- **L19:** GB3 and GB4 arrays are checked nonzero and non-constant before comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9b_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** S0-B sections 10.1, 13.1 and 16a.1 give the instances; GB0 re-shows each at the base.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests tc_signal` first (S0-B's `artifacts/eng9_s0b/census/L58_cuda_visible_devices.txt` is the base
  record); guard: GB7 skips files with a hit and lists them for GB8; compute-sanitizer never run.
- **L65:** no deletes, as stated.
- **L67:** builds (B, E, B_U, E_U, tc_signal B and E) and receipts stay under 3 GB; `df -B1 /mnt/ForgeRealm` at
  sealing, 2026-12-21: about 47 GB free. Stop line 40 GB before each build.
- **L81:** source records: S0-B's `PROBES.json` captured outcome, message and per-call counts; operands bf16 `[1,1,1,4]`
  CUDA-labelled under the stand-in; values not recorded. `SP4G_A3_A7_cpu99.txt` captured outcomes and messages only.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** row0 reaches the engine only through the three bindings named in the operand census; the refusal sits in
  the shared validation so every route is covered; GB1 runs all three.
- **L90:** caller roles from S0-B's `CALLER_CENSUS.json`, counted per role.
- **L99:** cites are from S0-B at `6f23891f7`; GB0 re-locates them at `b64eeb39d`.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L118:** consumers of the changed checks and tests: GB7/GB8 expectation tables (ENG8-M1 r2's outcome files list the
  four SP4G IDs as failed: B3 accounts for them); `test_int4_linear.py` in the GPU suite lane; the six tc_signal tests
  that assert the exit message (named in Part B2).
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9b/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard each build (a job over 1 GB); on a miss wait 20 min in 60-second steps, then STOP and report.
- **L189:** clean-export run `artifacts/eng9b/GB7_CLEAN_EXPORT.json` (to be written: the new and changed test files run
  from a git archive of E as well as in the worktree); inputs: tracked `tensor_cuda/tests/int4_reference.py` and the
  four `artifacts/apa_sp4g/lab_test_*.py` files / built the E engine module and the E tc_signal module / skip-when-absent
  none expected (any you add is listed by file:line in the report).
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78); no line is run any other way on the CPU.
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (GB3, GB4, mT1 lines) or --min 480 <= --max 540
    - margin 60 (GB8 suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): each line --min 180 >= its run of under 120 s (basis: ENG8-M1 r2's GH5 and XENT lines at the same
    budget) and --min 480 >= each suite part's run (basis: ENG8-M1 r2's gpu_P2 parts, 8 lines in 10 min); retry on 75
    (lease not taken): only a line with no `RESULT.json` under `artifacts/eng9b/gpu/<line>/`.
  - L79 (host proof): 3 steps x 3 call sites (the `apa_gemm_selective_*` entries) prepared on the CPU build at bf16
    [1,1,1,4] under the stand-in -> `artifacts/eng9b/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG8-M1
    r2's `LEASE_SIDE.json`) -> `artifacts/eng9b/LEASE_SIDE.json`.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are GB3, GB4 (with mT1) and GB8; a
  finding that only moves a case, companion or suite to the lead is recorded with its id and a static witness in
  `artifacts/eng9b/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL, a build that still
  fails after 3 repairs, or the disk floor.
- **L191:** fixture run `artifacts/eng9b/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check `artifacts/eng9b/NAME_CHECK.txt`
  (every script and path named in `GPU_LINES.json` exists in E's export); import test
  `tensor_cuda/tests/test_eng9b_verdict_import.py::test_import` (the new scripts import with `-B -P`).

## Done

Your final message gives:
- per part: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with killing rows;
- module sha256 of B, E, B_U, E_U and the tc_signal builds;
- `EXPECTED_CHANGES.json` and the GB7 result;
- the staged GPU lines and their dry-run exits;
- the R-T1 review check (each `7a562b646` finding: applies to the ported files or not, and what you did);
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
