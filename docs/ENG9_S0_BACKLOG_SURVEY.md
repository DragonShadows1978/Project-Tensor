# ENG9 S0-B survey: sixteen open engine rows re-read at production main 6f23891f7, with witness and fix designs and a draft of the next round

Order: `orders/ENG9_S0_BACKLOG_SURVEY.md` (d3b24b58d, branch `s0-1221`). Seat: Claude Opus 5.5. Date: 2026-12-21.

**Verdict.** Of the sixteen rows, ten are fixed at 6f23891f7 and four are live. One has changed, and one is a design
question.
- **Fixed (10):** rows 1 to 9 and 12. Each has a fixing commit that is an ancestor of the base, plus source lines and a
  test ID or a probe. Row 10 is split: two of its three findings are fixed. Row 16's third sub-row
  (LSTM-FIXTURES-ABSENT) was fixed outside the repository.
- **Live (4):**
  - row 10's test claim (`test_int4_linear.py` says "bit-exactly" and asserts a tolerance);
  - row 13 (`gemm_apa.cu:107`, `row0 + L` overflows). It was measured on the base build: `row0 = 2^63-1` passes
    validation and makes 26 CUDA calls, the same as `row0 = 0`;
  - row 15 (four SP4G IDs fail at the base; the lab fix `77203eeec` still applies);
  - row 16's TCSIG-EXIT-NODEVICE-NOISE (static reading).
- **Changed (1):** row 11. A no-copy decode path exists but is opt-in, and no consumer uses it.
- **Design question (1):** row 14 (decode carries per 2048-key partition, prefill carries over the whole row). Row 16's
  TCSIG-FIX8-L2-WAIT is a timing-bound question, not an engine defect.
- **Observations outside the sixteen rows** (successor candidates; no fix proposed here):
  - EB3 and EB4 load caller-stored norms without PF2's guard;
  - 113 IDs fail in ENG8-M1's clean-export lanes;
  - the W1b witness is skipped in every default run;
  - the comment at `nn.py:610` is stale.

**Evidence base.**
- Every `file:line` is at 6f23891f7. The worktree HEAD d3b24b58d differs from it only in two `orders/` files
  (`artifacts/eng9_s0b/preflight_L01.txt`).
- The engine and test files at 6f23891f7 equal ENG8-M1 round 2's base `1c4594080`: `git diff 1c4594080 6f23891f7`
  over `tensor_cuda tc_signal scripts tests` changes only CHANGELOG and M1's own scripts. M1 r2's recorded outcomes
  (`artifacts/eng8m1/r2/suite/{cpu99_P2,cpuempty_P2,gpu_P2}/outcomes.json`) are therefore outcomes of this base. They
  are read with `artifacts/eng9_s0b/scripts/eng9s0b_m1_outcomes.py`. M1's suite has no `tc_signal/` IDs.
- **Build:** one CPU build of this base, out of tree. Source: `git archive 6f23891f7 tensor_cuda` into
  `/tmp/eng9s0b_src`. Build dir `tensor_cuda/build-eng9s0b/B`, Release, sm_89, nvcc 12.6, in its own systemd scope
  (MemoryMax=12G). It took 4 min 6 s. Module sha256 `e63148357a3e02e7925fb6061511403250f883b451e7892eab642fbf91786673`
  (`artifacts/eng9_s0b/build/module_sha256.txt`).
- **Probes:** every probe ran with `CUDA_VISIBLE_DEVICES=99`. The stand-in is `tensor_cuda/tests/support/eng8_fakert.c`,
  compiled unchanged to `/tmp/eng9s0b_fakert/eng8_fakert.so`. Receipts:
  - `artifacts/eng9_s0b/probe/PROBES.json`
  - `TX3_PROBES.json`
  - `INT4_DEQUANT_EMULATION.json`
  - `SP4G_A3_A7_cpu99.txt`
- **Consumer roots:** Voice `1847f6b` and GRAPA `f22ad802`. The order's GRM root `/mnt/ForgeRealm/GraftRepositoryMemory`
  does not exist, so `/mnt/ForgeRealm/GraftRepository` was grepped instead. It was at `6ccb5b3` (branch lc1-wip) when
  the census began and moved to `bad8404` during the survey (Deviation 1). Census:
  `artifacts/eng9_s0b/census/CALLER_CENSUS.json`.

## Summary table

| # | Item | Verdict at 6f23891f7 | Evidence | Next step |
|---|---|---|---|---|
| 1 | PACKED-CURRENT-DEVICE | **fixed** | `9ab44bb16` (ENG8-A R-A1). `packed_launcher.cuh:161,165` (rotate), `:187,191` (prepare), `:253,256` and `:260,263` (append); guard at `kernels.cu:464-506`. M1 r2: `test_eng8a_stand_in.py::test_ga1_*` (13 IDs) pass in both CPU lanes | close |
| 2 | HOST-COMPUTE-HMM | **fixed** | `447e27d37` (ENG8-H), plus F1 `9ad4fec22`, F2 `e06f84b1b`, F3 `664b03936`, F4 `7e04bb67e`. `core.h:730-734`; `kernels.cu:1416,1440`. GH0 on Build P: PASS, 201 launch statements (`artifacts/eng8m1/GH0_P.json`). Probe: `relu` and `+` on host refused (`PROBES.json` item2_*) | close; guard cost was never measured (promotion scope) |
| 3 | ENG7REV-F04 | **fixed** | `9ab44bb16` R-A4, plus `46c650320` R-F2. `functional.py:216-232,366-367`; scan `bindings.cpp:2117`. ENG8-A GA4 GPU PASS, B fails the exclusion rows, mA6/mA7 killed (`artifacts/eng8a/GPU_VERDICT.json`) | close; GRM's band is still -1e4 (`gemma4_tc.py:422`), which is the consumer's action |
| 4 | ENG7REV-F05 | **fixed** | `9ab44bb16` R-A5, then `46c650320`, `261efb7b0`, `80f705b20`, `88004db91`. `functional.py:260-298`; exported `__init__.py:1555,1567`. GA5 GPU PASS | close; consumers have not migrated (their action) |
| 5 | ENG7REV2-ITEMS F01-F06 | **fixed** F01/F04/F06; **measured** F05; **left by ruling** F02 pricing and F03 | `9ab44bb16` R-A6: `core.h:577-582` (F01), `gemm_apa.cu:31` (F04), `gemm_apa_refine.cuh:10-13` (F06), `gemm_apa.cu:36-38,687` (F02 renamed, routing unchanged). F05: GA7_W1b PASS on Build E, and the refine header is unchanged since (`git diff 9ab44bb16 6f23891f7 -- gemm_apa_refine.cuh` is empty) | close F01/F04/F05/F06; F02/F03 stay deferred. The W1b row skips in default runs (observation O3) |
| 6 | ENG6-TEST-FIXED-TMP | **fixed** | `9ab44bb16` R-A9. `scripts/eng6_probe.py:35-43` (mkdtemp, mkstemp, os.replace); `test_eng6_operand_contracts.py:61-63`. GA6 strace PASS, mA9 killed (`artifacts/eng8a/REPORT.md:18,153`) | close |
| 7 | ENG-STALE-LAST-ERROR remainder | **fixed** (option A taken) | `46c650320` (ENG8A-F1 R-F3): `bwd_selftest.cpp:114-123,152-168`. M1 r2: `test_gf1_slot_clean[gf1_bwd_getdevice]` and `[gf1_bwd_driver_version]` pass. Re-census at base: 42 raise sites, all through consuming helpers; 0 ignored (`census/SLOT_CENSUS_BASE.json`) | close |
| 8 | HOST-TENSOR-NEEDS-DEVICE + HOST-ASTYPE-HMM | **fixed** | `9c6a8f5e8` (ENG3 E2/E3). `kernels.cu:1036-1051` (from_host), `:1108-1115` (astype host branch), `:893-912`. Probes: host upload and host astype f16 are bitwise with the GPU hidden (`PROBES.json` item8_*) | close |
| 9 | GN1 | **fixed** | `50b3418f5` (GN1 r1, explicit extent `nn.py:611`) and `ec96f49f5` (ENG1 E1 reshape -1, `kernels.cu:1144-1183`). M1 r2 GPU lane: 405 of 405 `test_groupnorm_gn1` IDs pass. Probe: host `reshape([2,-1,3])` (`PROBES.json`) | close; the comment at `nn.py:610` is now false (O4) |
| 10 | TX3 findings | (1) guards **fixed**; (3) dtype fallback **fixed**; (2) test claim **live** | (1) `f61f1a8ba` (ENG6): `kernels.cu:4812-4842`, used at `:4853,4876,4989`. (3) `2237299bb` (ENG2 F1): `__init__.py:44-56`. Probes in `TX3_PROBES.json`. (2) `test_int4_linear.py:5-7` claims bit-exact, `:66` asserts `< 1e-2`; unchanged since `81731c6e4` | round ENG9-B (R-T1) |
| 11 | Engine K/V ABI | **changed** | Opt-in no-copy paths: pitched EB3/EB4 (`197d67aab`, `8ff052fac`, merged `6010c96ec`) and `ApaDecodeSession` (`f5a31c2b3`, `a3b0a3ac0`; `apa_decode_session.py:35`). Compact entries keep the per-step copy by ruling C8 (CHANGELOG `:157-158`). Census: 0 consumer uses | lead ruling: close the engine row, with adoption left to consumers |
| 12 | APA-P1 decode clause 3 | **fixed** on the clause's route | `4e7311536` (PF2 assembly; merge `952c6b0ef`). Decode-load guard at `packed.cuh:151-152,208-209`, `spq4.cuh:115-116`, `spq6.cuh:146-147`. M1 r2 GPU: 76 `test_apa_pf2_nonfinite` IDs pass (`::test_decode_partition_raw_nonfinite_norm` included) | close; O1 (EB3/EB4) is a scoping question |
| 13 | NARROW successor (gemm_apa row0) | **live** (measured) | `gemm_apa.cu:107` (was :102); also `:678` on the non-causal path. Probe: `row0=2^63-1` with causal L=S=Lq=1 passes validation and makes 26 CUDA calls, 3 launches and 11 allocations, the same as `row0=0`; `row0=2^63-2` is refused with 0 calls | round ENG9-B (R-N1..R-N3) |
| 14 | PX1-SP-CARRY | **design question** (present) | Decode: `carry="partition"` (`apa_packed.py:548`; `apa_sp1_1.cuh:2`). Prefill: whole-row carry (`packed_prefill.cuh:5-6,55,85`; `apa_packed.py:494-497,531`) | lead or owner ruling on a length-invariant mode (§14) |
| 15 | SP4G-HISTORICAL-PIN | **live** | CPU run in this worktree: 4 failed with `A{3..6}_HISTORICAL_CHANGED: tensor_cuda/tests/test_apa_sp4g.py`, 103 passed (`SP4G_A3_A7_cpu99.txt`). `77203eeec` is not an ancestor of the base. Its four test files are unchanged from its merge-base `6010c96ec` to the base, so the hunks apply. Its CHANGELOG hunk needs a re-append | round ENG9-B (R-P1: a lead merge is enough) |
| 16a | TCSIG-EXIT-NODEVICE-NOISE | **live** (static) | `tc_signal/__init__.py:311-314,332-334`; `dlpack_operand.cpp:1537-1542,2155-2160` | round ENG9-B (R-S1) |
| 16b | TCSIG-FIX8-L2-WAIT | **open, timing-bound question** | `tc_signal/tests/test_fix8_findings.py:643,675-682` (0.5 s wall-clock bound). One failure (2.59 s) under load; the replica reading was 700 runs with a 0.054 s maximum (register) | R-S2 |
| 16c | LSTM-FIXTURES-ABSENT | **fixed** (outside the repository) | Fixtures restored by Voice on 12-01. Measured: `manifest.json` sha256 `89499fa5…8639f` equals the pin `tc_signal/tests/tcs_lstm_census.py:88` | close |

---

## Fixed rows

**1 PACKED-CURRENT-DEVICE.** `9ab44bb16` gives `apa_spq1_rotate`, `apa_spq1_prepare` and both branches of
`apa_spq1_pack` a `CheckedDeviceGuard` on the operand's device, with `restore()` after the launch check:
- `packed_launcher.cuh:161/165`, `:187/191`, `:253/256` and `:260/263`;
- the guard class is `kernels.cu:464-506`.

Its stand-in rows passed in both CPU lanes of M1 r2: `test_ga1_operand_device[*]`, `test_ga1_switch_refusal[*]`,
`test_ga1_restore_failure_raised[*]` and `test_ga1_pitched_control`, 13 IDs in all.

**2 HOST-COMPUTE-HMM.** `447e27d37` and its four fix rounds put `require_cuda_storage` (`core.h:733`) directly before
every launch, cuBLAS, cub and tensor-copy statement. `HostStorageRefusal` is at `core.h:730`. Examples are
`kernels.cu:1416` (ew_binary) and `:1440` (ew_unary).
- GH0 on Build P, whose engine equals this base: PASS, with 201 launch statements, 145 guarded and 0 failures.
- GH5 on the GPU: 21 rows PASS (PROMOTION.md).
- Probe on this base (GPU hidden): `tc.tensor(a, device="cpu").relu()` raises "ew_unary: a must be a CUDA tensor (got
  host storage)", and `t + t` raises "ew_binary: a must be a CUDA tensor (got host storage)" (`PROBES.json`).
- Residual, outside the row: the guards' cost was never measured (PROMOTION.md "Does not cover").

**3 ENG7REV-F04.**
- `_masked_pv` (`functional.py:216-232`) hides a non-finite `V[j]` from row i exactly where `attn_mask` is -inf at
  (i, j) or j is causally masked.
- The masked path returns through it (`:366-367`).
- `9ab44bb16` R-A4 added it; `46c650320` R-F2 takes the causal row count from the query.
- On the GPU (ENG8-A T24), GA4 PASS: B fails the band and causal-plus-mask rows, finite V is bitwise equal to B, and
  mA6/mA7 are killed.
- GRM's `_band_mask` still masks with -1e4 (`GraftRepository/core/gemma4_tc.py:422` at `bad8404`), so its NaN exposure
  is unchanged until GRM moves to -inf. ENG8 S0 R-A4 proposed a notice to GRM. This survey found no record that the
  notice was sent; lead to check.

**4 ENG7REV-F05.** `tc.causal_pv(weights, value, *, chunk_rows, first_query, window=0)` is public:
- source `functional.py:260-298`, alias `__init__.py:1555`, in `__all__` at `:1567`;
- it has autograd (`_pv_hiding`, `:183-213`) and the argument contracts of ENG8A-F1 to F4;
- GA5 passed on the GPU (`GPU_VERDICT.json`).

Consumer migration is the consumers' action, and none has migrated.

**5 ENG7REV2-ITEMS.**
- **F01 fixed:** `core.h:577-582` now says selected keys are "refined by a fixed warp reduction over BF16 Q/K rows
  (sparse branch)".
- **F02:** renamed and re-commented as the dense-branch routing budget (`gemm_apa.cu:36-38`). The price and the route
  are unchanged (`:684-687`), and re-pricing is deferred by ruling R-A6.
- **F03:** deferred (cost; measure first).
- **F04 fixed:** `static_assert(kThreads % 32 == 0, ...)` at `gemm_apa.cu:31`.
- **F05 measured:** GA7_W1b PASS on Build E, with rows of 9 to 64 pairs (`test_eng8a_gpu.py:213-245`). The refine
  header did not change after Build E. The production row skips unless `ENG8A_W1B_LIB` is set: it was skipped in all
  three M1 r2 lanes (O3).
- **F06 fixed:** Harris (2007) and Luitjens (2014) are cited at `gemm_apa_refine.cuh:12-13`.

**6 ENG6-TEST-FIXED-TMP.**
- `scripts/eng6_probe.py:35-43` builds the counter in `--shim-dir`. Without one, it uses `tempfile.mkdtemp`; it writes
  to an `mkstemp` name and then calls `os.replace`.
- The test passes `tmp_path_factory.mktemp("eng6_shim")` (`test_eng6_operand_contracts.py:61-63`).
- `9ab44bb16` R-A9. GA6 strace audit PASS, and mA9 was killed (`artifacts/eng8a/REPORT.md:113,153`).

The same-class site ENG8 S0 named (`test_apa_p1f2_cpu.py:37`, `/tmp/apap1f2_treeF0`) is only a default path. It is never
written (grep: two lines, the docstring and the assignment).

**7 ENG-STALE-LAST-ERROR, remainder.** ENG8A-F1 (`46c650320`, R-F3) took option A, consume-after-report, at the one
site ENG8-A left:
- `current_cuda_device` builds its report, calls `cudaGetLastError()`, then throws (`bwd_selftest.cpp:114-123`);
- `has_cuda_device` consumes on both failure paths (`:152-168`);
- the self-test's `check` wrapper consumes (`:64-72`).

Option B (keep ENG4-F3's design there and document it) is no longer open: the code at the base is option A. M1 r2:
`test_gf1_slot_clean[gf1_bwd_getdevice]` and `[gf1_bwd_driver_version]` pass in both CPU lanes.

Re-census at this base: ENG8-A's text rule, `scripts/eng8a_slot_census.py`, run unchanged, output
`census/SLOT_CENSUS_BASE.json`. It finds 42 `raises_slot_kept` sites by its window rule. Every one passes the status to
a helper that builds its report, consumes the slot, then throws:
- `check_cuda_status` (`kernels.cu:167-174`): 22 sites;
- `check_cuda` (`gemm_apa.cu:51-57`): 3;
- `pv_check` (`matmul.cu:284-290`): 2;
- `check_backward_cuda` (`ops.cpp:673-679`): 3;
- `validate_cuda_memset` (`paint_raster.cu:51-57`): 2;
- the bk2/bk3 `event_check` and `check` lambdas (`kernels.cu:4210`): 10.

The class `ignored` is empty, against 12 at ENG8 S0's base.

**8 HOST-TENSOR-NEEDS-DEVICE + HOST-ASTYPE-HMM.** `9c6a8f5e8` (ENG3) fixed both:
- `from_host` makes CUDA calls only on the device branch (`kernels.cu:1041-1049`);
- `astype` on a host tensor runs `host_astype_into` (`:1112-1115`, body `:894-912`), with no kernel.

Probe on this base, GPU hidden (`PROBES.json`):
- `tc.tensor(a, device="cpu").numpy()` is bitwise equal to `a`;
- `.astype("float16")` is bitwise equal to NumPy's `astype(np.float16)`, on 6 nonzero, non-constant values.

M1 r2: every `test_eng3_host.py::test_g1_*` ID passes in all three lanes.

**9 GN1.** `GroupNorm.forward` reshapes with an explicit group extent (`nn.py:611`), from GN1 round 1 `50b3418f5`.
`NDArray::reshape` has inferred -1 since ENG1 E1 (`ec96f49f5`, `kernels.cu:1144-1183`). On M1 r2's GPU lane, all 405
`test_groupnorm_gn1` IDs pass. The probe `tc.tensor(arange(24), "cpu").reshape([2,-1,3])` gives shape `[2,4,3]`,
bitwise. The comment at `nn.py:610`, "NDArray::reshape does not infer -1", is now false (O4).

**10 (1) and (3).**
- **(1) Guards.** `validate_int4_weight` (`kernels.cu:4812-4842`) refuses `group_size <= 0`, `K % group_size`, and
  scales or zeros of the wrong shape or dtype. It runs first in `int4_dequant`, `int4_linear` and `int4_linear_fused`
  (`:4853,4876,4989`). This is ENG6 `f61f1a8ba`, with NARROW-F1 R-F6 for the fused M/N refusals. Probe (`TX3_PROBES.json`,
  host operands, GPU hidden): `group_size=0` gives "int4_dequant: group_size must be > 0 (got 0)" and "int4_linear_fused:
  group_size must be > 0 (got 0)"; K=8 with gs=3 and a scales shape mismatch are refused with their messages.
- **(3) dtype fallback.** `_np_dtype` (`__init__.py:44-56`, ENG2 F1, `2237299bb`) raises TypeError for any
  unsupported string or non-string. Probe: `dtype=np.float16` and `dtype="float64"` both raise "unsupported dtype ...".

**12 APA-P1 clause 3** (`docs/APA.md:136`: "a key whose stored norm is non-finite, for any reason, makes every row that
reads it non-finite"). At each decode load, the packed route maps a non-finite stored norm to the quiet-NaN sentinel:
- `packed.cuh:151-152` (bulk_shared) and `:208-209`;
- `spq4.cuh:115-116` and `spq6.cuh:146-147`.

It came with the PF2 assembly `4e7311536` (merge `952c6b0ef`). On M1 r2's GPU lane, 76 IDs of
`test_apa_pf2_nonfinite.py` pass, including `test_decode_partition_raw_nonfinite_norm` (raw +Inf, -Inf and NaN norms;
`scripts/apa_pf2f3_nonfinite.py:144-200`). O1 is the question outside this route.

**16c LSTM-FIXTURES-ABSENT.** The register records that Voice restored the fixtures at the original path on 12-01.
Measured now: `/mnt/ForgeRealm/Project-Voice/artifacts/p1t/fixtures/manifest.json` has sha256
`89499fa537d109a1b3a616f88dfec1423fcb586ac26f0f94687fb4b8cea8639f`, equal to `FIXTURES_MANIFEST_SHA256`
(`tc_signal/tests/tcs_lstm_census.py:88`). `test_lstm.py:162-190` checks that pin. There is no Tensor commit; the risk
of a future offload is Voice's (its KEEP_IN_PLACE note).

---

## 10 (2). `test_int4_linear.py` claims bit-exact and asserts a tolerance

### 10.1 Still live?
Yes:
- `tensor_cuda/tests/test_int4_linear.py:5-7` says dequant "matches the NumPy dequant bit-exactly (in fp16)";
- `:65-66` asserts `diff.max() < 1e-2`;
- the file is unchanged since `81731c6e4`.

**L55 instance.**
- The call is `int4_dequant(p_t, s_t, z_t, 128, "float16")` with N=64, K=256, seed 0 (`:49-66`).
- The device computes `float w = (float)q * scale + zero` (`kernels.cu:4795`), then one store-conversion to fp16 (`st<T>`).
- The reference `dequant_ref` (`:37-46`) computes `w_grouped * scales + zeros` in NumPy float16, which rounds twice.

**Host emulation** (`probe/INT4_DEQUANT_EMULATION.json`; reasoning plus emulation, not a device measurement):
- The kernel's arithmetic is taken as exact `q*s` (a 4-bit q times an fp16 s fits fp32), one fp32 rounding of the add,
  then one fp16 rounding.
- Against the test's reference, **6,963 of 16,384** elements differ in their fp16 bits. The maximum absolute difference
  is 4.9e-4, and 12 differ in sign near zero.
- So the claim is not just unasserted: it would be false against this reference.
- TX3-F1 read the same contract, `D1 = RN16(RN32(s*q + z))`, from the sm_89 SASS (branch `tx3-f1`,
  `tensor_cuda/tests/test_int4_exact.py:4-6`, `artifacts/tx3_f1/INT4_CONTRACT.md` on that branch).

### 10.2 Producing path
- Test only. The engine is not at fault, and the defect is the test's validity.
- In-repo callers of `int4_dequant`: 8 product, 5 test and 27 harness lines (`CALLER_CENSUS.json`; rg types py and cpp,
  so `.cu` excluded).
- Consumers: GRM `tests/gemma4_l47_engine_bisect.py:66,68` only, a GRM test. Voice and GRAPA: not found.

### 10.3 Witness design
- The defect is a test that cannot fail on a wrong rounding, so the witness is a mutant kill:
  - **mT1:** the dequant kernel computes `__float2half(__half2float(__float2half(q*s)) + z)`, the reference's
    double rounding.
  - The base test passes with mT1 (its 1e-2 tolerance covers a one-ulp change). The rewritten test fails with mT1.
- It needs a GPU line: no CPU path runs `int4_dequant`, because host operands are refused.
- CPU part: the emulation above, and a text row checking that the docstring and the assertion agree.

### 10.4 Fix design and ruling R-T1
- **(a) Recommended.** Port TX3-F1's rewrite:
  - `tensor_cuda/tests/test_int4_linear.py` and the pure-NumPy reference `tensor_cuda/tests/int4_reference.py` from
    branch `tx3-f1` (`git diff 6f23891f7...tx3-f1` shows only those test-side files for this purpose);
  - it asserts the dequant bitwise against D1 and the composition identity, with a derived bound (Higham 2002) on
    `int4_linear`.
  - TX3-F1C's GPU verdict was PASS on 326/326 (`0349cef2a`). Its last review, REV3 (`7a562b646`), REJECTED on gate
    tooling only. Lead to check that the REV3 findings do not touch these two files.
- **(b)** Correct the docstring only, so the claim matches the tolerance. That is cheap, but it leaves the dequant
  rounding unasserted.

### 10.5 Risk to consumers
None. Test only.

---

## 13. `gemm_apa.cu`: `row0 + L` overflows in causal validation

### 13.1 Still live? Yes, measured.
`grep -n row0 tensor_cuda/src/gemm_apa.cu` is in `artifacts/eng9_s0b/census/L82_gemm_apa_row0.txt`. The cite moved from
`:102` to `:107`:
- `validate()` checks `if (S < full_lq || row0 < 0 || row0 + L > full_lq)` with `int64_t row0` and `int64_t L`.
- At `row0 = 2^63-1`, `row0 + L` is signed overflow, which is undefined (ISO C++17 [expr]/4).
- In this build it wraps negative, so the refusal does not fire.
- Downstream, `chunk_row0 = row0 + q0` (`:678`), `valid_pairs` (`:345`), `valid_range` (`:259`) and the causal PV
  offset (`:751`) all add to the wrapped value.

**L55 instance** (measured on this base's build under the stand-in; `PROBES.json`):

| row0 (causal, B=H=KVH=1, L=S=Lq=1, D=4, bf16 cuda-labelled) | outcome | CUDA calls / launches / allocations in the call |
|---|---|---|
| `2^63-1` | passes `validate`; stops at `cublasLtCreate: cuBLAS status 1` (no cuBLASLt under the stand-in) | 26 / 3 / 11 |
| `2^63-2` (control: `row0+1` fits) | "apa_gemm_selective_attention invalid bottom-right causal Lq/row0 bounds" | 0 / 0 / 0 |
| `1` (control) | the same refusal | 0 / 0 / 0 |
| `0` (control, valid) | the same path as `2^63-1` | 26 / 3 / 11 |

On a device, `valid_pairs` and `valid_range` then compute `hi64 = S - full_lq + row0 + i + 1`, which overflows again
(`:259,345`). This is predicted from source, not run on a GPU. **Non-causal path:** row0 is not validated (`:106-113`),
but `chunk_row0 = row0 + q0` (`:678`) is still formed for every chunk. For `q0 > 0` (L above the query chunk) and a
large row0 that is a second signed overflow. Its value is unused when non-causal, but the overflow is still undefined.
No CPU observable shows it without a sanitizer.

### 13.2 Producing path
- **Bindings** pass `int64_t row0` through: `bindings.cpp:2549-2561` and the cached variant `:2562-2575`. Lq and window
  are range-checked there (NARROW-I1 D12), row0 is not. The Python wrappers `__init__.py:1269-1300,1322-1329` pass
  `int(row0)`.
- **In-repo:** 19 product, 9 test and 81 harness lines (`CALLER_CENSUS.json` item13).
- **Consumers:**
  - GRM `core/gemma4_tc.py:676-678`: prefill, causal, `Lq=S_all, row0=position_offset`, with position_offset in
    `[0, S_all)`;
  - GRM `core/gemma4_tc.py:591-592`: decode, non-causal, default row0 0;
  - GRM `scripts/apamq_fc_ppl.py` wraps or monkeypatches the entry; `tests/gemma4_apa_decode_fused.py` only checks
    `hasattr`.
  - Voice and GRAPA: not found.

### 13.3 Witness design (CPU, stand-in; GPU optional)
- **Rows,** for `apa_gemm_selective_attention`, `_cached` and `apa_gemm_selective_debug`:
  - causal `row0 ∈ {2^63-1, 2^63-L}` with `L ∈ {1, 2}` and `S = Lq = L`: E raises the existing message with 0 CUDA calls;
    B makes calls (measured above for the first entry);
  - boundary pair `row0 = full_lq - L` (accepted, calls > 0) and `full_lq - L + 1` (refused, 0 calls), equal on B and E;
  - a valid call's counts equal on B and E.
- **Non-causal overflow** (`:678`): only a sanitizer sees it. Ruling R-N3 offers a UBSan host build
  (`-Xcompiler -fsanitize=signed-integer-overflow -fno-sanitize-recover=all`, linked with libubsan) on B and E. A
  non-causal row with `L > choose_query_chunk(...)` and `row0 = 2^63-1` aborts on B_U and passes on E_U.
- **GPU (E only, optional):** one causal refusal row on the device, plus one in-range call bitwise equal to B.

### 13.4 Fix design and rulings
- **R-N1:** write the check as `row0 < 0 || row0 > full_lq - L` (`full_lq` and `L` are at most INT_MAX after the checks
  at `:118-120`, so the subtraction cannot overflow). The message is unchanged. For every input on which `row0 + L`
  does not overflow, the result is identical. Callers below are bounded once row0 ≤ full_lq − L ≤ INT_MAX.
  - Ordering note: the INT_MAX check on `full_lq` and L (`:118-120`) comes after the causal check today. Either move
    the causal check after it, or compute `full_lq - L` in int64 first: both are int64 inputs no larger than 2^63−1
    and ≥ 1, so the difference fits.
- **R-N2 (non-causal row0):**
  - (a) **recommended:** form `chunk_row0` only when causal (`is_causal ? row0 + q0 : 0`). No new refusal, and no result
    changes (non-causal never reads it).
  - (b) Refuse `row0 != 0` when non-causal. This is a new refusal; GRM's decode passes 0, but scripts may not.
- **R-N3:** the witness instrument, either the stand-in only or the stand-in plus a UBSan build pair.

### 13.5 Risk to consumers
None found:
- GRM's causal row0 is in range;
- the non-causal row0 is the default 0;
- in-range results are unchanged by construction (R-N1 is equivalent wherever the old expression was defined).

---

## 15. SP4G-HISTORICAL-PIN

### 15.1 Still live?
Yes. Run on CPU in this worktree layout (`probe/SP4G_A3_A7_cpu99.txt`; pytest with `-p no:cacheprovider` and
`--basetemp /tmp/eng9s0b_pt/sp4g`, GPU hidden, this base's build) gives 4 failed and 103 passed:
- `test_apa_sp4g_a3.py::test_a3_registration_preservation_and_real_prefix_geometry`;
- `a4::test_a4_registration_preservation_and_transitive_gate`;
- `a5::test_a5_propagation_ungated_and_registration_preserved`;
- `a6::test_a6_registration_preserved_and_literal_bound_failures_reported`.

**L55 instance:** `common.preserved()` raises `Red('A5_HISTORICAL_CHANGED: tensor_cuda/tests/test_apa_sp4g.py')` at
`scripts/apa_sp4g_a5_common.py:24`, because TV1 rewrote the pinned file. The a3, a4 and a6 helpers raise the same.

### 15.2 Producing path and the lab fix
- Test only.
- `77203eeec` (branch `sp4gpin2`, not an ancestor of the base) deletes the four functions (69 lines) and adds
  `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{3,4,5,6}.py`, AST-identical.
- `git diff --stat 6010c96ec 6f23891f7` over the four test files is empty, and the four lab files do not exist at the
  base. So those hunks apply unchanged.
- Its CHANGELOG hunk appends at the end of a file that has gained 313 lines since. That is a mechanical
  append conflict.
- A test merge (`git merge-tree --write-tree`) was blocked by the git-write hook and not run (Deviation 2).
- The tests read GRM code (`GraftRepository/core/*.py` through `preserved()`), which is the TV1 retire-to-lab rule.

### 15.3 Witness
CPU, worktree layout: after the change, the four IDs are gone, the other 103 keep "passed", collection drops by 4, and
the lab files are AST-identical to `6010c96ec`'s functions (`artifacts/sp4g_pin2/G1_G4_AST.json` on that branch).

### 15.4 Fix and ruling R-P1
- (a) **Recommended:** the lead merges `sp4gpin2` and resolves the CHANGELOG conflict by appending. This is a
  mechanical merge fix, ledgered; no seat is needed.
- (b) A seat re-applies the patch inside ENG9-B.

### 15.5 Risk
None. Test collection only.

**Observation O2** (outside the row; successor candidate). In ENG8-M1 r2's clean-export lanes, 47 SP4G IDs fail in all
three lanes, not 4:
- a3 2, a4 2, a5 21, a6 6, a7 13, `test_apa_sp4g.py` 3.

The GPU lane's 113 failures are:
- 36 `test_apa_sp3_a6`, 19 `sp3_a5`, the 47 SP4G IDs, 3 `sp3`, 2 `sp3_a4`;
- 3 `tests/test_bp_kernel_4`, 2 `tests/test_bp_kernel_3` and 1 `test_eng1`.

PROMOTION.md says these equal production's `gpu_B`. In this worktree, 103 of the 107 a3-a7 IDs pass, so the extra
failures depend on the export, not the engine. The cause is not established here. Lead to check M1's TREE_P2 inclusion
rule against the files the SP3 and SP4G helpers read. This conflicts with TV1's requirement that tests run from a clean
checkout, so it is a TV1-class successor (for example TV1-EXPORT-113).

---

## 16a. TCSIG-EXIT-NODEVICE-NOISE

### 16a.1 Still live? Yes, by static reading.
It was not measured: tc_signal is a separate native module, and the order allows one CPU build. The register's receipt
(12-01: seen in GRM, Voice and Tensor CPU runs; REG-AUDIT1 12-07 still present) stands.

**L55 instance,** a process with `CUDA_VISIBLE_DEVICES=99` that imports `tc_signal` and exits:
1. `atexit` runs `_C._exit_hook_runner(_release_pending_at_exit)` (`tc_signal/__init__.py:367`).
2. The hook calls `C.synchronize()` (`:311-314`), which calls `synchronize_and_release_all`.
3. `cudaPeekAtLastError` is recorded if non-zero (`dlpack_operand.cpp:2155-2160`). Per `:1920`, the runtime's
   no-device state is never reset.
4. `sync_and_release_all_impl` calls `cudaGetDevice`, which fails, so `rep.query_failed` is set (`:1537-1542`; P1T-FIX2 N1
   deliberately made a device-less synchronize an error).
5. `has_unreported_records`, then a RuntimeError.
6. The hook writes "tc_signal: synchronize() at exit failed (...); operands without a completion proof were
   deliberately leaked, not released" (`__init__.py:332-334`).

Nothing was pending, and no device memory existed.

The host-only control on this base's tensor_cuda gives empty stderr at exit (`PROBES.json` exit_host_only_tensor_cuda).
The noise is tc_signal's, not the core engine's.

### 16a.2 Producing path
Any process that imports `tc_signal` with CUDA hidden:
- in-repo tests (83 import lines, one harness);
- Voice, 11 lines: `engine/kokoro_tc/tail_vjp.py:80`, `model.py:376`, and 9 more in its tests and tools;
- GRAPA and GRM: no direct import found. The register's GRM sighting would come through Voice or Tensor code paths;
  lead to check.

### 16a.3 Witness (CPU, its own tc_signal build)
- Child: `CUDA_VISIBLE_DEVICES=99 python -c "import tc_signal"`. E's stderr is exactly empty. B shows the line.
- Control rows:
  - with CUDA hidden, a public `tc_signal.synchronize()` still raises on E (if R-S1 (a));
  - an injected non-NoDevice failure (the existing test hook `kCudaCurrentDevice`, `dlpack_operand.cpp:1536-1538`) still
    prints its exit line on E.

### 16a.4 Fix design and ruling R-S1
- **No device present** means: `cudaGetDeviceCount` returns `cudaErrorNoDevice` (or `cudaErrorInsufficientDriver` with
  driver version 0, the rule of `bwd_selftest.cpp:152-168`), the pending list is empty, and every unreported record is
  that same code.
- (a) **Recommended:** exit-only quiet. The native exit runner, or a flag passed to the hook, drops this one record
  class at exit. Public `synchronize()` keeps P1T-FIX2 N1 (it still raises).
- (b) `synchronize()` itself returns success when no device is present and nothing is pending. That changes a public
  contract N1 set.

### 16a.5 Risk to consumers
Under (a), no result changes. The only difference is one stderr line that is no longer written at exit in device-less
processes.

---

## 16b. TCSIG-FIX8-L2-WAIT (timing-bound question)

- **State.** `test_fix8_l2_failed_stop_lock_costs_no_silent_wait[1]` asserts `waited < 0.5 s` (`_L2_STOP_BOUND_S`,
  `test_fix8_findings.py:643,680-681`). The FIX8 defect it guards slept until the next diagnostic, about 4.6 s. The module
  skips without a CUDA device (`:45`).
- **History.** One failure (2.59 s) on a loaded TV1 GPU shard. TV1-R2-REV1 Q7 read it as a process stall: 700 replica
  runs at load 31-34, maximum 0.054 s. This is from the register; the replica receipt was not re-opened here.
- **R-S2:**
  - (a) **recommended now:** close it as a process stall on that receipt and keep the test. If it recurs, take (b).
  - (b) Make the observable load-independent. The L2 shim (`:510-606`) already intercepts the watchdog's mutex and wait
    calls. It would record each timed wait's requested timeout after `t_stop`, and the test would assert that none
    exceeds the poll interval. The FIX8 defect's 4.6 s wait would still fail. A SIGSTOP of the child after `t_stop` would
    fail the old assertion and pass the new one, which is the load-insensitivity witness. Which libc symbol carries
    `std::condition_variable::wait_until` (`pthread_cond_timedwait` or `pthread_cond_clockwait`) is unverified; lead to
    check. These are GPU lines, because the module needs a device.

---

## 11. Engine K/V ABI (changed)

- **No-copy decode exists, opt-in:**
  - `apa_eb3_pitched` and `apa_eb4_pitched` with `packed_append_pitched` (DS1PORT-I1, `197d67aab` and `8ff052fac`,
    merged `6010c96ec`) read K and V in place (CHANGELOG `:145-160`);
  - `ApaDecodeSession` (`f5a31c2b3`, `a3b0a3ac0`; `apa_decode_session.py:35-65`) owns the K/V capacity for one admitted
    profile: BF16, D=VD=128, GQA 2-8, L=1, EB3 row carry.
- **Ruling C8** keeps the compact entries and their copy unchanged (CHANGELOG `:157-158`).
- **Census:** no consumer uses pitched entries or the session (0 hits in Voice, GRAPA, GRM).
- Consumers' APA calls are `apa_selective_attention`, `apa_selective_train`, `apa_blend_softmax` and others, which take
  contiguous `[B,KVH,S,D]`. NDArray has no strides (`core.h:11,114-120`).
- **Ruling needed (R-K1):** close the engine row as "changed: a no-copy path exists; adoption is the consumers'", or keep
  it open as a design row for a strided K/V ABI on the selective entries. That would be scope growth, and a matter for
  the owner.

## 14. PX1-SP-CARRY (design question; no fix proposed)

**What it is.**
- SP selection refines key j when its bulk score is at least `running_max - delta`.
- **Decode** (L=1, the public packed route) uses `carry="partition"`: the running max resets at each contiguous
  2048-key partition (`apa_sp1_1.cuh:2-3`, "inclusive prefix over each contiguous 2048-key partition";
  `apa_packed.py:548`).
- **Prefill** (L>1) carries the whole-row running maximum from key 0 (`packed_prefill.cuh:5-6`, loop `:55,85`;
  `apa_packed.py:494-497,531`; the dense prefill kernel likewise).
- `docs/APA.md:126-127` already says the two agree only for S ≤ 2048.

**Example.**
- PX1-R1's example (`ed32d4dba:artifacts/px1/LEAK.md:35`, REPORT `:60`) has a fixed 2048-token past.
- `(L,S) = (1,2049)` (decode at absolute query 2048) resets the max at key 2048. `(2,2050)` (prefill, whose first row is
  the same query) carries the max from key 0.
- With bulk scores 3, 0, … and `delta=1`, the key at 2048 is refined in one and not the other, in exact arithmetic.
  The ideal BF16 outputs are 0.00356 and 0.00048.

**Options for a length-invariant mode** (for the owner or lead; none proposed):
- (i) Decode adopts row carry. The packed decode already accepts `carry="row"` (`launcher.cuh:150,217`), and
  `ApaDecodeSession` runs EB3 with row carry. It costs a prefix max over earlier chunk maxima.
- (ii) Prefill adopts partition carry by absolute key index, resetting at multiples of 2048.
- (iii) Keep both and document the selection as (L,S)-dependent beyond 2048 keys (today's state).

(i) and (ii) change selected sets for S > 2048 on one route each. A sealed A/B on quality (KL against the floor) could
choose between them without the owner.

**Observation O1** (outside row 12's route; successor candidate). EB3 and EB4 load stored norms without PF2's guard:
- `eb3.cuh:294,381-382` and `eb4.cuh:151-152`;
- the engine's own prepare kernel maps non-finite K to a NaN norm (`packed.cuh:122-124`), so only a caller-stored ±Inf
  norm (a hand-built packed tuple) reaches EB3/EB4 raw;
- clause 3 names the `apa_sp2` route (`docs/APA.md:110-136`), and DS1DEF's promotion scope excluded PF2 (commit
  `a0dce0cc0` message).

Whether clause 3 should cover EB3/EB4 is a scoping ruling. A witness needs a GPU line. **O3:** the W1b row is skipped by
default (§5). **O4:** `nn.py:610` is stale (§9).

---

## Draft order ENG9-B: rows 13, 10 (2), 15, 16a (and 16b if R-S2 (b)); the lead finishes registration

The lead may split this into B1 (13, 10 (2), 15, O4: engine and tests) and B2 (16a/16b: tc_signal) at no cost. Row 15
may be a lead merge instead (R-P1 (a)).

### Mechanism & scope
- **Measures:**
  - (i) whether `apa_gemm_selective_*` refuse causal row0 without signed overflow, and form no overflowing chunk row0;
  - (ii) whether `test_int4_linear.py` asserts what it claims;
  - (iii) SP4G default collection;
  - (iv) tc_signal's exit stderr with no device.
- **Mechanism doc:** `docs/ENG9_S0_BACKLOG_SURVEY.md` and `tensor_cuda/CHANGELOG.md` at the base.
- **Exercises:** Build E against Build B, both from git archives; the stand-in on CPU; tc_signal B and E builds; short
  GPU lines.
- **Does not cover:**
  - row 14's carry;
  - O1, O2 and O3;
  - row 11's ABI;
  - F02/F03;
  - GRM's band mask.

### Writable set
- `tensor_cuda/src/gemm_apa.cu` (13).
- `tensor_cuda/tests/test_int4_linear.py`, plus new `tensor_cuda/tests/int4_reference.py` (10 (2), copied from `tx3-f1`).
- `tensor_cuda/tests/test_apa_sp4g_a{3,4,5,6}.py`, plus new `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{3,4,5,6}.py`
  (15, from `77203eeec`, if R-P1 (b)).
- `tensor_cuda/tensor_cuda/nn.py` (line 610 only; O4).
- `tc_signal/src/dlpack_operand.cpp`, `tc_signal/src/dlpack_operand.h`, `tc_signal/src/bindings.cpp`,
  `tc_signal/tc_signal/__init__.py` (16a).
- `tc_signal/tests/test_fix8_findings.py` (16b, only under R-S2 (b)).
- New: `tensor_cuda/tests/test_eng9b_*.py`, `tc_signal/tests/test_eng9b_exit.py`, `scripts/eng9b_*.py`,
  `artifacts/eng9b/`, `tensor_cuda/build-eng9b/`, and a tc_signal build dir under `tc_signal/build-eng9b/`.
- Lean code: no comment says what or why. The why goes in `tensor_cuda/CHANGELOG.md` (entry in the final report).

### Lead rulings
R-N1, R-N2, R-N3 (§13.4); R-T1 (§10.4); R-P1 (§15.4); R-S1 (§16a.4); R-S2 (§16b); and:
- **R-G1:** delete the false comment at `nn.py:610` (lean-code rule).
- **R-K1** (§11), R-carry (§14) and O1 to O3 are scoping rulings outside this round.

### Gates (registered before any after-run)
- **GB0:** re-locate every cite. Preflight L01 for nvcc 12.6, gcc, cmake, strace, the stand-in no-op row, and UBSan
  (if R-N3).
- **GB1 (CPU, stand-in):** §13.3's rows on the three entries:
  - E refuses with the exact existing message and 0 CUDA calls;
  - B's counts are as `PROBES.json` records;
  - the boundary pair and a valid call are equal on B and E.
- **GB2 (CPU, UBSan, if R-N3):** the non-causal `L > chunk` row with row0 `2^63-1` aborts on B_U and passes on E_U. GB1's
  rows run clean on E_U.
- **GB3 (GPU, E only):** one causal refusal on the device. One in-range causal call and one non-causal call are bitwise
  equal to B.
- **GB4 (GPU):** the rewritten `test_int4_linear.py` passes on E. Mutant mT1 survives the base file and is killed by the
  new one.
- **GB5 (CPU):** SP4G a3-a7 in the worktree layout. The four IDs are gone and the remaining 103 keep their outcome;
  collection is −4; the lab files are AST-identical.
- **GB6 (CPU, tc_signal B/E):** §16a.3's three rows.
- **GB7:** CPU suite per test ID, B against E (`tensor_cuda/tests`, `tests`, tc_signal CPU), with 0 differences outside
  the intended changes registered first.
- **GB8:** GPU suite per test ID (lead lines), same rule. It includes tc_signal's GPU module if 16b is in.
- **GB9:** mutants. **GB10:** write and scope audit (git status `--ignored` included).

### Mutants
Each emits `ENG9B_MUTANT_LINE <id>` on stderr when the mutated line runs (L41). The killing row captures the marker, which
shows that the row executed the line.

| Mutant | Killing assertion |
|---|---|
| mN1 causal check left as `row0 + L > full_lq` | GB1 `row0=2^63-1` row: `cuda_calls == 0` (B gives 26) |
| mN2 new form off by one (`row0 >= full_lq - L`) | GB1 boundary row: `row0 = full_lq - L` accepted |
| mN3 non-causal `chunk_row0 = row0 + q0` restored | GB2 UBSan non-causal row aborts (no CPU kill without R-N3; then it is a named survivor) |
| mT1 dequant double rounding | GB4: the new test fails (GPU) |
| mP1 one of the four SP4G tests left in production | GB5: collection diff and that ID's failure |
| mS1 exit-quiet rule accepts any error code | GB6 injected-error row: the line is still printed |
| mS2 quiet rule applied to public `synchronize()` | GB6: public `synchronize()` with CUDA hidden raises |

### CPU and GPU lines
- **CPU:** GB0, GB1, GB2, GB5, GB6, GB7, mN1, mN2, mN3 (UBSan), mP1, mS1, mS2.
- **GPU:** GB3, GB4 (with mT1), GB8, and 16b's lines under R-S2 (b).
- Each GPU line is smoked first through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).

### Cost forecast
- **Seat:** about 3 to 5 h, with B1 and B2 each about half.
- **Builds:** tensor_cuda B and E (about 4 min each; this survey's build took 4 min 6 s), plus two UBSan builds under
  R-N3; tc_signal B and E (time unknown; lead to check). Under 1 GB of disk.
- **CPU suite:** 2 arms. Estimate about 1 h each; lead to check against ENG8-M1.
- **GPU:** GB3, GB4 and mT1, about 3 lines of under 5 min. The suite lane: ENG8-M1 r2 ran 8 GPU lines, including a
  7,094-ID suite lane, from 20:06 to 20:16 EST (PROMOTION.md), so about 30 min for both arms.
- **Reviews:** one blind cross-model review plus one confirm. The 16a native change is lifecycle code; route its review
  per the Codex content-filter note (a Gemini-first review where an injection harness is read).

### Registration checklist (for the lead to finish)
- **L01:** nvcc 12.6, gcc, cmake, strace `--version`; a no-op through the stand-in; UBSan runtime present (if R-N3).
- **L02:** every GPU line is dry-run to 78.
- **L08:** copies: `test_int4_linear.py` and `int4_reference.py` from `tx3-f1`; the four lab files and the test hunks
  from `77203eeec`. Each with its source commit and a diff listing.
- **L16:**
  - The cheapest pass for 13 fixes `validate` only and leaves `:678`; mN3 and GB2 exclude it (or it is a named survivor
    without R-N3).
  - For 16a, the cheapest pass silences every exit line; mS1 excludes it.
  - For 10 (2), the cheapest pass edits the docstring only; GB4's mT1 row excludes it under R-T1 (a).
- **L19:** GB3 and GB4 arrays are checked nonzero and non-constant.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and TMPDIR under `/tmp/eng9b_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as above.
- **L46:** n/a. No `/tmp` fix.
- **L55:** §10.1, §13.1, §15.1, §16a.1.
- **L58:** probes with `CUDA_VISIBLE_DEVICES=99`; census first.
- **L67:** builds and receipts under 2 GB.
- **L81:** source records: `PROBES.json` captured outcome, message, and per-call counts. The operands were bf16
  `[1,1,1,4]` cuda-labelled under the stand-in; values were not recorded. `SP4G_A3_A7_cpu99.txt` captured outcomes and
  messages only.
- **L82:** the writable set above; the write list comes from an observed run.
- **L89:** row0 passes only through the three bindings (`bindings.cpp:2549-2575` and the debug binding `:2588`). Placing the
  refusal in `validate()` covers every route.
- **L90:** roles from `CALLER_CENSUS.json`.
- **L99:** re-locate first.
- **L109:** helpers run with `-B -P`.
- **L114:** builds run in their own scope with MemoryMax=12G.
- **L118:** consumers of the changed checks and tests:
  - GB7/GB8 expectation tables (the M1 r2 outcome files list the four SP4G IDs as failed);
  - `test_int4_linear.py`, consumed by the GPU suite lane;
  - the tc_signal tests that read exit stderr: lead to grep `synchronize() at exit failed` in `tc_signal/tests`.
- **L127:** the final message is the report.
- **L164:** floors before builds.

---

## Prior art

| Design | Taken from | New |
|---|---|---|
| 13 overflow-free bound check (`row0 > full_lq - L`) | Rearranging a comparison so that no intermediate leaves the operands' range: CERT C INT32-C, and this repo's NARROW-F1 R-F2 midpoint `lo + (hi - lo) / 2`. UBSan `-fsanitize=signed-integer-overflow` (GCC 4.9 / Clang 3.3) as the instrument. Unverified; lead to check "CERT INT32-C ensure operations on signed integers do not overflow" | none |
| 13 stand-in witness | ENG8 S0 / ENG8-A host-memory CUDA runtime stand-in (this repo); LD_PRELOAD interposition | none |
| 10 (2) contract D1 and the bitwise test | TX3-F1 (this repo, the SASS-read contract); IEEE 754-2008 round-to-nearest; Higham (2002) §3.1 for the `int4_linear` bound; mutation testing (DeMillo, Lipton and Sayward, 1978) for mT1. Unverified; lead to check the citation years | the host emulation script (no prior art known to me; ordinary rounding emulation) |
| 15 move to the lab | TV1 round 2 rule A2.1 (this repo); SP4G-PIN2 | none |
| 16a exit-only quiet rule | CUDA Runtime error model (`cudaGetDeviceCount` → `cudaErrorNoDevice`); CPython `atexit`; P1T-FIX2 N1 (this repo); `bwd_selftest.cpp` `has_cuda_device` no-device rule (this repo) | none |
| 16b load-independent wait observable | LD_PRELOAD interposition of pthread waits (this repo's L2 shim); fake-clock / requested-timeout assertions in place of elapsed wall-clock. Unverified; lead to check "deterministic timeout testing fake clock pthread_cond_timedwait interposition" | no prior art known to me for this exact shim assertion |
| 14 options | BLASST (arXiv 2512.12087) running-max refine criterion; Flash-Decoding (2023) split-KV partitions; Thinking Machines Lab (2025) batch-invariant kernels. All as cited by PX1-R1; unverified, lead to check | none; options only |
| 11 | FlashAttention KV cache, PagedAttention (Kwon et al., 2023), as cited at `apa_decode_session.py:41-43` | none |
| Censuses | ENG8-A's slot census, run unchanged (`scripts/eng8a_slot_census.py`); rg inventories | no prior art known to me for `eng9s0b_census.py` (an ordinary grep census) |
