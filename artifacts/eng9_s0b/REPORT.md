# ENG9 S0-B report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG9_S0_BACKLOG_SURVEY.md` (`d3b24b58d`).

---

# ENG9 S0-B report: 10 of the 16 rows are fixed at 6f23891f7, 4 are live, 1 changed and 1 is a design question

The survey is written. Each fixed row has its fixing commit (checked as an ancestor of the base) plus source lines and a test ID or a probe. I built the engine once, CPU only. All probes ran with `CUDA_VISIBLE_DEVICES=99`. Nothing ran on the GPU, no product code changed, there were no git writes and nothing was deleted.

**Survey:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/docs/ENG9_S0_BACKLOG_SURVEY.md`, sha256 `2539d1b0222f140b1634f061a8f22277e4f59440a3aca3f0d6609c99a525b0a8` (627 lines).

**Build:** `tensor_cuda/build-eng9s0b/B`, made from `git archive 6f23891f7` in its own scope with MemoryMax=12G. It took 4 min 6 s. Module sha256 `e63148357a3e02e7925fb6061511403250f883b451e7892eab642fbf91786673`.

**Base equivalence:** the engine and test files at the base equal ENG8-M1 round 2's base `1c4594080`. So the recorded M1 r2 outcomes count as outcomes of this base.

## Verdict table

| # | Item | Verdict | Evidence (at 6f23891f7) | Next step |
|---|---|---|---|---|
| 1 | PACKED-CURRENT-DEVICE | fixed | `9ab44bb16`. Device guard and restore at `packed_launcher.cuh:161/165, 187/191, 253/256, 260/263`. 13 stand-in rows (`test_ga1_*`) pass in both CPU lanes | close |
| 2 | HOST-COMPUTE-HMM | fixed | `447e27d37` plus F1 to F4. `core.h:730-734`. GH0 on Build P: PASS on 201 launch statements. Probe: host `relu` and `+` are refused | close (guard cost never measured) |
| 3 | ENG7REV-F04 | fixed | `9ab44bb16` R-A4 and `46c650320`. `functional.py:216-232, 366-367`. GA4 on GPU: PASS | close. GRM's band mask is still -1e4 (`gemma4_tc.py:422`) |
| 4 | ENG7REV-F05 | fixed | `9ab44bb16` R-A5 and later fix rounds. `functional.py:260-298`, exported at `__init__.py:1555,1567`. GA5 on GPU: PASS | close |
| 5 | ENG7REV2 F01-F06 | F01, F04, F06 fixed; F05 measured; F02 pricing and F03 deferred by ruling | `core.h:577-582`, `gemm_apa.cu:31, 36-38`, `gemm_apa_refine.cuh:12-13`. W1b passed on GPU (GA7). The refine header has not changed since | close; F02/F03 stay deferred |
| 6 | ENG6-TEST-FIXED-TMP | fixed | `9ab44bb16` R-A9. `eng6_probe.py:35-43`. GA6 PASS, mA9 killed | close |
| 7 | ENG-STALE-LAST-ERROR remainder | fixed (option A was taken) | `46c650320` R-F3, `bwd_selftest.cpp:114-123, 152-168`. Re-census: 42 raise sites, all through helpers that clear the error slot; 0 ignored | close |
| 8 | HOST-TENSOR-NEEDS-DEVICE + HOST-ASTYPE-HMM | fixed | `9c6a8f5e8`, `kernels.cu:1041-1049, 1112-1115`. Probes: host upload and host cast to f16 are bitwise exact | close |
| 9 | GN1 | fixed | `50b3418f5` (`nn.py:611`) and `ec96f49f5` (`kernels.cu:1144-1183`). 405 of 405 GPU IDs pass | close; the comment at `nn.py:610` is now false |
| 10 | TX3 findings | (1) and (3) fixed; (2) live | (1) `f61f1a8ba`, `kernels.cu:4812-4842`. (3) `2237299bb`, `__init__.py:44-56`. Both confirmed by probes. (2) `test_int4_linear.py:5-7` claims bit-exact, `:66` asserts `< 1e-2` | ENG9-B, ruling R-T1 |
| 11 | Engine K/V ABI | changed | Opt-in no-copy paths exist: pitched EB3/EB4 (`197d67aab`, `8ff052fac`) and `ApaDecodeSession` (`f5a31c2b3`). Compact entries keep the copy by ruling C8. No consumer uses either path | ruling R-K1 |
| 12 | APA-P1 clause 3 | fixed on the clause's route | `4e7311536` (merge `952c6b0ef`). Guards at `packed.cuh:151-152, 208-209`, `spq4.cuh:115-116`, `spq6.cuh:146-147`. 76 GPU IDs pass | close; observation O1 below |
| 13 | NARROW successor (gemm_apa row0) | live, measured | `gemm_apa.cu:107` (old cite `:102`) and `:678`. Probe: `row0 = 2^63-1` passes validation and makes 26 CUDA calls, 3 launches and 11 allocations, the same as `row0 = 0`. `2^63-2` is refused with 0 calls | ENG9-B, rulings R-N1 to R-N3 |
| 14 | PX1-SP-CARRY | design question | Decode carries per 2048-key partition (`apa_packed.py:548`, `apa_sp1_1.cuh:2`); prefill carries over the whole row (`packed_prefill.cuh:5-6`) | lead or owner ruling; a sealed A/B can settle it |
| 15 | SP4G-HISTORICAL-PIN | live | CPU run: 4 failed with `A{3..6}_HISTORICAL_CHANGED`, 103 passed. The lab fix `77203eeec` still applies: its four test files are unchanged from its merge-base `6010c96ec` to the base. Only its CHANGELOG hunk needs re-appending | ruling R-P1 (a lead merge is enough) |
| 16a | TCSIG-EXIT-NODEVICE-NOISE | live (static reading) | `tc_signal/__init__.py:311-314, 332-334`; `dlpack_operand.cpp:1537-1542, 2155-2160` | ENG9-B, ruling R-S1 |
| 16b | TCSIG-FIX8-L2-WAIT | open timing-bound question | `test_fix8_findings.py:643, 680-681` (0.5 s wall-clock bound; one failure at 2.59 s under load) | ruling R-S2 |
| 16c | LSTM-FIXTURES-ABSENT | fixed outside the repository | The manifest's sha256 `89499fa5…8639f` matches the pin at `tcs_lstm_census.py:88` | close |

**Observations outside the 16 rows** (candidates to register as successors; not fixed here):
- **O1:** EB3 and EB4 load caller-stored norms without PF2's non-finite guard (`eb3.cuh:294, 381-382`; `eb4.cuh:151-152`). Clause 3 covers only the `apa_sp2` route, so whether it should cover EB3/EB4 is a scoping ruling. A witness needs a GPU line.
- **O2:** 113 test IDs fail in ENG8-M1's clean-export lanes. Of those, 47 are SP4G IDs, yet in this worktree 103 of the 107 a3-a7 IDs pass. The extra failures depend on the export, not the engine; I did not establish the cause.
- **O3:** the W1b witness skips in every default run unless `ENG8A_W1B_LIB` is set.
- **O4:** the comment at `nn.py:610` is stale.

## Live items: producing path, witness kind and ruling needed

**10 (2), the int4 test claim.**
- **Producing path:** test only. Consumers: one GRM test (`gemma4_l47_engine_bisect.py:66, 68`).
- **Host emulation (not a device measurement):** 6,963 of 16,384 fp16 elements differ from the test's own NumPy reference. So the "bit-exact" claim would be false against that reference, not just unasserted.
- **Witness:** GPU. A double-rounding mutant (mT1) survives the current test and is killed by the rewritten one.
- **Ruling R-T1:**
  - (a) port the rewrite from the lab branch `tx3-f1`. Its GPU verdict was PASS on 326/326, but its last review (`7a562b646`) rejected the gate tooling, so check that finding first;
  - (b) correct the docstring only.

**13, gemm_apa row0 overflow.**
- **Producing path:** bindings at `bindings.cpp:2549-2575, 2588`. Consumer calls are GRM `gemma4_tc.py:676-678` (causal, row0 in range) and `:591-592` (non-causal, row0 = 0), so no consumer result changes.
- **Witness:** CPU under the stand-in runtime, already measured on the base. An optional UBSan build pair would catch the non-causal overflow at `:678`.
- **Rulings:**
  - R-N1: rewrite the check as `row0 > full_lq - L`, same message;
  - R-N2: on the non-causal path, either (a) form `chunk_row0` only when causal (recommended) or (b) refuse a nonzero row0;
  - R-N3: which instrument to use.

**15, SP4G pin.**
- **Producing path:** test only. The four tests read GRM code, which is the TV1 rule for moving a test to the lab.
- **Witness:** CPU.
- **Ruling R-P1:** (a) you merge `sp4gpin2` and resolve the CHANGELOG conflict by appending (recommended); (b) a seat re-applies it.

**16a, tc_signal exit noise.**
- **Producing path:** any process that imports `tc_signal` with CUDA hidden. That includes Voice (11 import lines, e.g. `engine/kokoro_tc/tail_vjp.py:80`). The core engine alone prints nothing at exit (probe).
- **Witness:** CPU, but it needs its own tc_signal build.
- **Ruling R-S1:** (a) quiet only at exit, so public `synchronize()` keeps raising (recommended); (b) let `synchronize()` itself succeed when there is no device and nothing is pending.

**16b, the FIX8 timing bound.**
- **Witness:** GPU lines only (the test module needs a device).
- **Ruling R-S2:** (a) close it as a process stall on the 700-run replica receipt (recommended unless it recurs); (b) replace the wall-clock bound with a requested-timeout observable from the existing shim.

## Draft order ENG9-B in brief
- **Scope:** rows 13, 10 (2), 15 and 16a, plus 16b only under R-S2 (b) and the stale comment under R-G1. It can split at no cost into B1 (engine and tests) and B2 (tc_signal).
- **Gates:**
  - GB1: stand-in rows for row 13;
  - GB2: optional UBSan pair;
  - GB3: one GPU sample row on E;
  - GB4: the int4 test with mT1, on GPU;
  - GB5: SP4G collection;
  - GB6: tc_signal exit rows;
  - GB7/GB8: CPU and GPU suites per test ID, B against E;
  - GB9: mutants; GB10: write and scope audit.
- **Mutants:** mN1, mN2, mN3, mT1, mP1, mS1, mS2. Each has its killing assertion in the doc.
- **Cost forecast:**
  - seat about 3 to 5 h;
  - builds: tensor_cuda B and E at about 4 min each, plus 2 UBSan builds if chosen, plus tc_signal B and E (time unknown);
  - CPU suite: 2 arms of about 1 h each (estimate);
  - GPU: 3 short lines plus the suite lanes, about 30 min total by ENG8-M1 r2's timing;
  - one blind cross-model review plus one confirm. The 16a lifecycle code should go to Gemini first for review.
- The registration checklist is drafted in the doc for you to finish.

## Deviations
1. **GRM root:** the order's `/mnt/ForgeRealm/GraftRepositoryMemory` does not exist, so I grepped `/mnt/ForgeRealm/GraftRepository`. Its HEAD moved from `6ccb5b3` to `bad8404` (its own ledger commit) during the census.
2. **Blocked merge test:** a `git merge-tree --write-tree` attempt (to test-merge 77203eeec) was denied by hook SG1 as a git write. Nothing ran; I used per-file diffs instead.
3. **Script repairs (L56b), each 1 of 3:**
   - the census script's WorkTree/Fork exclusion also excluded the worktree itself, giving 0 in-repo hits. I limited the exclusion to the consumer roots, narrowed the item-12 pattern and re-ran;
   - the int4 emulation script had one output-metric fix.
4. **tc_signal not built:** the order allows one build, so 16a is static reading plus the register's receipts. M1's suite has no `tc_signal/` IDs.
5. **Tests not run:** test files that touch `CUDA_VISIBLE_DEVICES` were not run (L58 guard). Their evidence is M1 r2's recorded outcomes. The SP4G a3-a7 files have no such hit, so I ran them.
6. **ENG7REV-F04 notice unconfirmed:** I found no record that ENG8 S0's proposed notice to GRM about the -1e4 band was ever sent.

## Files written
Everything below is under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/`.
- `docs/ENG9_S0_BACKLOG_SURVEY.md`
- `artifacts/eng9_s0b/LEDGER.txt` and `preflight_L01.txt`
- `artifacts/eng9_s0b/build/`: `floors.txt`, `configure.log`, `build.log`, `build_start.txt`, `build_end.txt`, `module_sha256.txt`
- `artifacts/eng9_s0b/census/`: `L58_cuda_visible_devices.txt`, `L82_gemm_apa_row0.txt`, `SLOT_CENSUS_BASE.json`, `CALLER_CENSUS.json`
- `artifacts/eng9_s0b/probe/`: `PROBES.json`, `TX3_PROBES.json`, `INT4_DEQUANT_EMULATION.json`, `SP4G_A3_A7_cpu99.txt`
- `artifacts/eng9_s0b/scripts/`: `eng9s0b_build.sh`, `eng9s0b_m1_outcomes.py`, `eng9s0b_int4_emul.py`, `eng9s0b_probes.py`, `eng9s0b_probe_tx3.py`, `eng9s0b_census.py`
- `tensor_cuda/build-eng9s0b/B/` (47 MB, including `module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`)

Commit note: `*.json` and `*.log` under `artifacts/eng9_s0b/` are git-ignored, so screen with `git status --ignored`.

Scratch left in place (it cannot be deleted): `/tmp/eng9s0b_src`, `/tmp/eng9s0b_tmp`, `/tmp/eng9s0b_fakert`, `/tmp/eng9s0b_pt`.

**CHANGELOG entry:** none (survey only; no product change).

## Prior art
- **13 (overflow-free comparison):** rearranging the comparison so no intermediate overflows, as in CERT INT32-C and this repo's NARROW-F1 R-F2 midpoint. UBSan `-fsanitize=signed-integer-overflow` is the instrument. Unverified; lead to check "CERT INT32-C". The stand-in runtime is ENG8 S0 / ENG8-A's. Nothing new.
- **10 (2):** TX3-F1's contract `D1 = RN16(RN32(s*q+z))`, read from SASS (this repo); IEEE 754-2008; Higham (2002) §3.1; mutation testing (DeMillo, Lipton and Sayward, 1978). Years unverified; lead to check. For the emulation script, no prior art known to me.
- **15:** TV1 round 2 rule A2.1 and SP4G-PIN2 (this repo). Nothing new.
- **16a:** the CUDA Runtime error model; CPython `atexit`; P1T-FIX2 N1 and `bwd_selftest` `has_cuda_device` (this repo). Nothing new.
- **16b:** LD_PRELOAD interposition of pthread waits (this repo's L2 shim); fake-clock / requested-timeout testing. Unverified; lead to check "deterministic timeout testing fake clock pthread_cond_timedwait". For the exact shim assertion, no prior art known to me.
- **14 (options only):** BLASST (arXiv 2512.12087) running-max criterion; Flash-Decoding (2023); Thinking Machines Lab (2025) batch invariance. All as cited by PX1-R1; unverified, lead to check.
- **11:** FlashAttention KV cache and PagedAttention (Kwon et al., 2023), as cited at `apa_decode_session.py:41-43`.
- **Censuses:** ENG8-A's slot census, reused unchanged. For `eng9s0b_census.py`, no prior art known to me.
