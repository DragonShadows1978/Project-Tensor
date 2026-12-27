# ENG10 — implementation report

**CPU implementation and regression gates passed. All 30 GPU lines are staged. G10 is RED.**

The sole G10 exception is `logs/eng10_r1.log`, an ignored dispatch log already present before my first edit. It was created at 20:11:34 EST on December 25. The order permits only the two documentation logs. I left all three untouched. The independent audit found **zero unauthorized paths added by this seat**.

No GPU work, Git writes, deletions or out-of-scope product changes were performed.

[Active receipt index](artifacts/eng10/INDEX.json) · [Implementation ledger](artifacts/eng10/LEDGER.md) · [Complete write list](artifacts/eng10/WRITE_LIST.txt)

## Gate verdicts

All receipt paths below are relative to `artifacts/eng10/`. The `recheck/` receipts are authoritative after the G6 repair.

| Gate | Verdict | Receipt |
|---|---|---|
| G0 | PASS — 75 citations relocated, no misses | `G0.json`, `L01.json`, `A_CENSUS.json`, `B_CENSUS.json` |
| G1 | PASS — all six active modules built and verified | `recheck/G1.json` |
| G2 | STAGED — 673 cases | `G2.json` |
| G3 | STAGED — 12 append cases | `G3.json` |
| G4 | WITHDRAWN | `G4.json` |
| G5 | PASS — 7/7 worktree and clean E archive | `recheck/G5.json` |
| G6 | PASS — zero unexpected differences | `G6.json`, `G6_CLEAN_EXPORT.json` |
| G7 | STAGED — 18 suite lines | `G7.json` |
| G8 | CPU mC2 KILLED, seven native mutants staged | `G8.json`, `MUTANTS.json` |
| G9 | STAGED — report-only | `G9.json` |
| G10 | **FAIL** — one pre-existing unlisted log | `G10.json` |

## Part A — EB-NORM-GUARD

Applied the PF2-F1 stored-norm sentinel at every EB3 and EB4 load.

| Load | Edited location | Routes |
|---|---|---|
| `bulk_copy` | `tensor_cuda/src/apa_spo/eb3.cuh:294–298` | EB3 variant 6 |
| `bulk_swap` | `tensor_cuda/src/apa_spo/eb3.cuh:385–389` | EB3 variants 0, 4, 5, 7, 8 |
| `bulk_stats` | `tensor_cuda/src/apa_spo/eb4.cuh:151–155` | EB4 |

EB3 variants 1, 2 and 3 already use guarded SPQ6 loads. They remain in G2 as controls.

### Producing-path census

| Entry | Caller-stored norms reach decode raw | G2 cases per applicable arm |
|---|---|---:|
| `eb3_run` | Yes | 180 |
| `eb3_run_pitched` | Yes | 180 |
| `eb4_run` | Yes | 40 |
| `eb4_run_pitched` | Yes | 40 |
| `_p1_test_run.eb` | Yes | 90 |
| `_p1_test_run.mixed` | Yes | 20 |
| `_p1_test_run_pitched.eb` | Yes | 90 |
| `_p1_test_run_pitched.mixed` | Yes | 20 |
| `_session_decode` | Yes | 10 |
| `ApaDecodeSession.decode` | Engine-owned workspace only | 3 |

The four P1 branches require separate hook-enabled builds. The ordinary `packed_run` dispatches SPQ4. EB3 and EB4 enforce one query row.

The G2 matrix uses BF16, B=1, H=4, KVH=2, D=128, S=273, and capacities 273 or 280. Keys 260 and 269 exercise opposite load lanes. Readers have opposite score signs and a separate KV group supplies unaffected rows.

**R-E2 source finding.** No additional propagation change was indicated. The prefix maximum can discard NaN, but the unordered refinement comparison leaves the original score intact. Softmax includes it, and the existing denominator handling propagates it through the merge. The device output gate remains pending.

G2 requires finite B witnesses per affected load, non-finite E readers, bitwise-equal unaffected rows, and bitwise-equal clean B/E outputs. The default unselected mutant build is also compared against E.

**R-E4 proposed sentence for the lead**

> On every packed route, including EB3 and EB4 compact and pitched decode and `ApaDecodeSession`, a key whose stored norm is non-finite for any reason makes every output row that reads it non-finite.

`docs/APA.md` remains untouched.

## Part B — APPEND-REVISION

| Entry | Revision changes |
|---|---|
| `packed_append` | Codes and scales after successful nonempty TQ4 or INT4 packing |
| `packed_append_pitched` | Codes and scales for appended rows, preserving existing K and optional V accounting |
| `_session_append` | Codes, scales, K and V through the shared pitched implementation |

Changes are at `tensor_cuda/src/apa_spo/packed_launcher.cuh:265–267,346–352`. Validation precedes the new bumps. Empty and prefill-only paths preserve their existing write semantics.

The three documentation sites are `tensor_cuda/src/bindings.cpp:170,2806` and `tensor_cuda/tensor_cuda/__init__.py:1493–1494`.

The first G6 run exposed an additional contract requirement at `tensor_cuda/tests/test_bwd_r1_review.py:127–130`. Its existing assertion requires `packed_append` to remain named in `attach_vjp` documentation. I moved that clause out of the undetected-writes list and made it affirmative on line 2806. No unrelated wording or test assertion changed.

The host checkpoint controls confirmed that uint8, float32 and BF16 inputs can all be recorded. Explicit revision changes produced the existing saved-input-slot refusal. Actual append-induced refusals remain G3 work for the lead.

## Part D — clean-checkout validity

**R-C1.** `tests/test_bp_kernel_4.py:89–113` builds the forward and backward reference files under `tmp_path` using tracked CPU reference implementations. Neither original dry-run test asserted the real reference contents. No companion assertion move or new absence skip was necessary.

**R-C2.** The full B archive disproved the premise that variant A failed solely because its tracked baseline was absent. It also failed the BP1 fixed-offset hash check. I applied the registered promoted-source ruling to that pin.

| Pin | Trace and action |
|---|---|
| BP1 variant A and forward kernel | First offset drift `93810effb` through `a28e28ef8`. Original bytes survive at offsets 188986 and 182063. Use registered BP4 baseline ranges. |
| BP3 preamble | Promoted changes beginning with `93810effb`. Compare tracked BP3/BP4 prefixes. |
| Forward launcher | `16dc96c2b`, `1f0e52713` through `d92d6108b`, then `447e27d37` through `6f23891f7`. Use BP4 baseline. |
| BP3 ownership | `1f0e52713`, `9ab44bb16`, `447e27d37`, all promoted. Use the registered BP3 post-image in BP4 baseline. |
| BP3 end delimiter | `4f27cd422` through `2ae7d04ff`, followed by `dcd46abbf`. Use the intact historical delimiter. |
| BP3 default body and BP4 backward switch | `5644b5df9`, `3d22ee1fe` through `5a1d4859a`. Compare independent registered baseline images. |
| BP4 thread-local selector and marker | Existing current-source assertions still hold. Retained unchanged. |

The complete commit-by-commit trace is in [D_PIN_TRACE.json](artifacts/eng10/D_PIN_TRACE.json). No unpromoted change was found.

Edited locations are `tests/test_bp_kernel_3.py:111–137` and `tests/test_bp_kernel_4.py:115–130`.

**R-C3.** `tensor_cuda/tests/test_eng1.py:837–893` uses relative path, size and SHA-256 snapshots with the original root exclusions. The final Git and snapshot probes agreed across 53,413 files. The original terrain parent ran its six child IDs, resulting in five passes and one device skip. The standalone terrain module was excluded.

Receipts include `recheck/D_GIT_EQUALITY.json`, `recheck/mC2.json`, `D_READERS.txt` and `D_READERS_AFTER.txt`. The permitted reader census found the test definitions and the new ENG10 E6 control.

## G6 — CPU regression comparison

[EXPECTED_CHANGES.json](artifacts/eng10/EXPECTED_CHANGES.json) was sealed before the first E build. Its SHA-256 remains `3673cd7ce943717bab1bc9b00f395a7f500d3b3268f46b7ef26327695c8ac13f`.

| Outcome | B | E |
|---|---:|---:|
| Selected test IDs | 3,500 | 3,502 |
| Passed | 1,258 | 1,266 |
| Failed with CUDA masked | 2,032 | 2,026 |
| Skipped, including module skips | 219 | 219 |
| Collection errors | 1 | 1 |
| Missing or duplicate selected IDs | 0 | 0 |

All six registered failing IDs became passes. The two new tests passed. **Unexpected differences were zero.** No timing reruns were needed.

The inherited `test_selector_accuracy.py` collection error remains visible on both arms. G6 establishes regression parity under `CUDA_VISIBLE_DEVICES=99`. It does not establish GPU suite success.

All 253 outcomes from the four changed or new test files agreed between the worktree and clean export. The 48 CPU exclusions are included in G7.

## Active module SHA-256

| Arm | SHA-256 |
|---|---|
| B | `b6785332d118d45f9b10b4fa4cb33116e7bab9910672a164b917e2686382553b` |
| E | `faafc5fc28bf94723e45ab55237987332d000418e724d6fe10e04537b0899918` |
| M | `93ec4fcb3911fef58e52c7a864305f9b4e11f462b7edfe0bdb9fe0c8f7bd7139` |
| BH | `36e1601cdf3ce40694215d2cddf3b038326de077da28aa1d80641c9a89c1eddf` |
| EH | `865d696b6c453b40b5b057c20ff7f498b81dbe440004185bb34ef65ff3631d10` |
| S | `b86f2807f3bf92b31d1afe61e77f316df3dc0d811ccf35d34f1f422f454d4ad2` |

M is one runtime-selectable native mutant build. BH/EH expose the P1 test bindings. S is the unchanged `tc_signal` dependency.

The superseded initial E, EH and M module hashes are preserved in `recheck/BUILD_DIFF.json`. The three rebuilds differ only at `bindings.cpp:2806`. Both full source archives originated from the same base tar SHA-256 `b9cc6d1871c2e44f1d7c54fea0c5eaf630c9137e1fe480f5c5537e9be2fb4fb7`.

## G8 — mutation table

| Mutant | Named killing row | Status |
|---|---|---|
| mE1 | EB3 v6, raw +Inf, keys 260 and 269 | STAGED |
| mE2 | EB3 v0, raw +Inf, keys 260 and 269 | STAGED |
| mE3 | EB4, raw +Inf, keys 260 and 269 | STAGED |
| mE4 | All three sites, raw −Inf, keys 260 and 269 | STAGED |
| mE5 | Conditional propagation reversion | N/A |
| mA1 | `compact_tq`, codes and scales | STAGED |
| mA2 | `pitched_kv` and `session`, codes and scales | STAGED |
| mA3 | `compact_refused`, premature revisions | STAGED |
| mC2 | `test_e6_snapshot_same_size`, same-size byte rewrite | **KILLED** |

mC2 reached its mutated line twice and failed at the named assertion. Native verdicts require the expected stderr markers and matched control evidence. No native kill is claimed.

## GPU handoff

[GPU_LINES.json](artifacts/eng10/GPU_LINES.json) contains the sealed commands, module hashes and launch instructions. [DRY_RUNS.json](artifacts/eng10/DRY_RUNS.json) records all 30 dry runs.

| Lines | Count | Min / max / inner timeout | Dry exit |
|---|---:|---|---|
| `g2`, `g2_hooks`, `g3` | 3 | 180 / 540 / 160 s | 78 each |
| `mE1`–`mE4`, `mA1`–`mA3` | 7 | 180 / 540 / 160 s | 78 each |
| `g7_{B,E}_{core1,core2,dlpack,terrain_parent,core3,signal1,signal2,signal3,signal4}` | 18 | 480 / 540 / 460 s | 78 each |
| `g9_4096`, `g9_32768` | 2 | 480 / 540 / 460 s | 78 each |

Every line reported a 540-second budget and `would_start=true`. No lease record was created.

The lead should use each line's `launch` command from the worktree root after the GPU reservation ends. For example:

```bash
python3 -B -P scripts/eng10_gpu_line.py run g2
```

After completing the lines:

```bash
python3 -B -P scripts/eng10_gpu_verdict.py
```

The preflight verifies the sealed modules before requesting a lease. The held-lease checks are at `scripts/eng10_gpu_step.py:1–3`, `scripts/eng10_gpu_rows.py:1–3` and `scripts/eng10_suite.py:2–4`.

| Staging evidence | Result |
|---|---|
| `VERDICT_FIXTURES.json` | 168/168 expected fixture decisions |
| `NAME_CHECK.txt` | All named source paths verified in E |
| `HOST_PROOF.json` | All 30 lines prepared to their host boundaries |
| `LEASE_SIDE.json` | All 30 sealed inner commands refused by the real lease checker in device-free bubblewrap |
| `LEAD_RUN_ADDED.json` | No additional lead cases |

G9 uses the ordered 4096 and 32768 cells with interleaved B1/B2/E observations. The README actually lists 2K, 8K and 32K. The 4K cell follows the order. No timing result or performance claim is available yet.

## Deviations and retained evidence

- Full B exposed six distinct failing IDs, including the unexpected variant-A offset failure.
- The initial source-trace helper assumed the BP3 baseline contained a later selector. The live-source assertion was retained after correcting that assumption.
- The first G5 receipt reader used the wrong nesting for `target`. The gate was rerun.
- The suite driver initially treated six zero-test modules as missing tests. It now verifies their collection explicitly.
- The initial `tc_signal` package layout produced two subprocess import failures. Separate native suite archive copies corrected the layout.
- The initial G6 contract regression and repair are preserved in `G6_INITIAL_CORE.json` and `RECHECK.json`. The registration is unchanged.
- The CPU checkpoint probe initially used an unsupported explicit backward seed. The supported implicit-seed call succeeded.
- The L74 restrictions limited direct census reads. Prior suite metadata supplemented the CPU exclusion census.
- G10 remains literally RED because of the pre-existing dispatch log. Removing or hiding it would exceed the writable scope.

## Files written

The final observed inventory contains **123 workspace files**, comprising eight tracked edits, twelve new source or test files and 103 evidence files. The complete individual path listing is [WRITE_LIST.txt](artifacts/eng10/WRITE_LIST.txt).

**Tracked edits**

- `tensor_cuda/src/apa_spo/{eb3.cuh,eb4.cuh,packed_launcher.cuh}`
- `tensor_cuda/src/bindings.cpp`
- `tensor_cuda/tensor_cuda/__init__.py`
- `tensor_cuda/tests/test_eng1.py`
- `tests/{test_bp_kernel_3.py,test_bp_kernel_4.py}`

**New test and drivers**

- `tensor_cuda/tests/test_eng10_verdict_import.py`
- `scripts/eng10_{build,common,cpu,gpu_line,gpu_rows,gpu_step,gpu_verdict,host_proof,mutants,suite,verdict_fixtures}.py`

**Evidence under `artifacts/eng10/`**

- `G0.json` through `G10.json`, `INDEX.json`, `LEDGER.md`, `WRITE_LIST.txt`, `SCRATCH.txt`
- `A_CENSUS.json`, `B_CENSUS.json`, `D_CENSUS.json`, `D_PIN_TRACE.json`, `D_GIT_EQUALITY.json`, `D_READERS{,_AFTER}.txt`
- `BUILD_{B,BH,E,EH,M,S}.json`, `EXPORT_{B,E}.json`, `SUITE_EXPORT_{B,E}.json`
- `G5_{B,WORKTREE,EXPORT}.json`, `G6_{INITIAL_CORE,CLEAN_EXPORT}.json`, `RECHECK.json`, `EXPECTED_CHANGES.json`, `mC2.json`
- `L01.json`, `L58.json`, `L58_CENSUS.txt`, `L124_CENSUS.txt`
- `GPU_LINES.json`, `DRY_RUNS.json`, `MUTANTS.json`, `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `LEAD_RUN_ADDED.json`
- `gpu_dry/<line>.json` for all 30 named lines
- `suite/{B_core,B_core_r2,B_signal,B_signal_r2,E_changed,E_core,E_core_r2,E_signal}.json`
- `recheck/{BUILD_DIFF,BUILD_E,BUILD_EH,BUILD_M,DOC_HOST,D_GIT_EQUALITY,EXPORT_E,G1,G5,G5_EXPORT,G5_WORKTREE,SUITE_EXPORT_E,mC2}.json`

Artifacts total 2,160,343 bytes. All builds, archives, temporary test directories and helper scratch remain under `/tmp/eng10_run/`, inventoried in [SCRATCH.txt](artifacts/eng10/SCRATCH.txt). No `DELETE_ME` entries.

## CHANGELOG entry

**2026-12-25 — ENG10 — commit pending lead integration.** Applied APA-P1 clause 3 stored-norm guards to EB3 and EB4. Extended Storage revision accounting to written APA append destinations under R-S3 and corrected the documented revision contract. Updated clean-export BP campaign source checks and temporary reference generation under R-C1/R-C2. Replaced the ENG1 terrain Git dependency with per-file SHA-256 snapshots under R-C3.

## Prior art

- **Project-Tensor APA-PF2-F1 and APA-P1-F1, 2026.** Existing non-finite sentinel and denominator conventions reused at EB loads.
- **Project-Tensor BWD-R4 and ENG9-C, 2026, and PyTorch saved-tensor versions, 2019.** Existing per-Storage revision accounting and checkpoint validation extended to append destinations.
- **BP-KERNEL campaigns, 2026, Git archive and pickaxe, 2005, FIPS 180-4, 2015.** Historical source images, promotion tracing and file digests applied to the affected tests.
- **Mutation testing, 1978, ENG9-B and ENG9-M1, 2026.** Reused mutation evidence, lease staging and per-ID comparisons with ENG10-specific operands and verdicts.
- **IEEE 754, 2019, NumPy unsigned views, 2006, and CUDA 12.6 BF16 conversion, 2024.** Used for the staged per-element bit comparisons.

External literature references are **unverified — lead to check** using “PyTorch SavedVariable version counter,” “mutation testing 1978,” “IEEE 754 NaN unordered,” and “FIPS 180-4 SHA-256.” No novelty claim.

**Final disposition:** CPU gates passed, mC2 killed, GPU work staged and unexecuted. G10 remains RED solely for the independently documented pre-existing dispatch log.