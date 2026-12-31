# tensor_cuda CHANGELOG

One entry per order: date, order, what changed and why, and the commit. Entries are appended by the lead at merge (house lean-code rule, 2026-11-28: the reasoning lives here, not in code comments).

## 2026-11-30 — ENG6 (orders/ENG6_OPERAND_CONTRACTS.md), commit: f61f1a8ba
- int4_dequant, int4_linear, int4_linear_fused share one validator: packed uint8 rank 2, scales float16 [N, K/group_size],
  group_size > 0, K = 2*packed.shape[1] > 0, K % group_size == 0, non-empty zeros float16 [N, K/group_size], x rank >= 1
  with x.shape[-1] == K; refused before any CUDA call naming the entry and operand (rulings Q1, Q2; fixes INT4-K0-UNWRITTEN).
- embedding: weight rank >= 1, idx int64, V == 0 with non-empty idx refused; row is the product of weight.shape[1:];
  V == 0 with empty idx returns the empty result; every index outside [0, V) is refused by the call (host scan for host
  idx; check kernel + 8-byte readback for CUDA idx), in the forward and again in the backward (E1-E3; EMBED-V0-DIV).
- Storage::~Storage checks cudaFree/cudaFreeAsync, counts failures with the last error name (_C._storage_free_stats),
  never throws, and consumes its own error from the last-error slot (S1, S2; NATIVE-STORAGE-FREE-STATUS).
- Zero-divisor census (artifacts/eng6/DIV_CENSUS.json); fixes: conv/pool zero stride, mxfp4 zero groups, kv_int4 group 0,
  gated_delta_step zero key heads (Z1, Z2).

## 2026-11-30 — ENG6 A1 (orders/ENG6_A1_G3_BACKWARD_ROW.md), commit: 843f9724f (receipts; no engine change)
- No engine change. G3's backward row edits idx under tc.no_grad() after the forward, through an 8-byte data_ptr write
  plus mark_modified (write_rows refuses int64: DISPATCH_FLOAT), then runs the backward with grad on (A1.2).
- Mutant m09_backward_check_skipped: Build E without E3's backward index check (kernels.cu embedding_backward); killed
  by G3 rule backward_refused only when the backward row reached the mutated line (A1.3).
- G3 re-staged as g3r_E/B/m05/m06/m07/m09 on one script version (runner refuses on a script hash change) (A1.4).

## 2026-11-30 — ENG6-F1 (orders/ENG6_F1_REVIEW_FIXES.md), commit: 211c8d8fd
- int4: K = 0 is no longer refused (F01, R1 controls): int4_dequant returns Build B's empty [0, N], int4_linear Build
  B's zero-filled [M, N], int4_linear_fused the same zeros via zeros_checked (fixes INT4-K0-UNWRITTEN); the other Q1
  clauses stand (scales [N, 0] at K = 0).
- embedding: the forward gather and backward scatter check every index at its read (0 <= i < V); a bad index's row is
  neither read nor written; the first bad flat position (atomicMin) and its value go to a device record; one 8-byte
  readback decides the refusal (message unchanged); the separate check kernel is removed; host idx keeps the host loop
  (F10, E2, E3).
- Extent products: embedding row, mxfp4 M and int4_linear_fused M use numel_of over the extent slice (zero-first,
  overflow-checked); the backward's idx.numel() * row is overflow-checked (F09).
- _storage_free_stats: count and last error code read from one atomic word, published by one CAS (F05).

## 2026-12-01 — ENG6-F1 Amendment 1 (orders/ENG6_F1_A1_WRAPPER_ORDER.md), commit: d9dd478d0
- tc.embedding with a non-Tensor index: the wrapper refuses E1's weight clauses (rank 0; V = 0 with a non-empty index,
  counted on the normalized int64 host array) before the index upload, with the native entry's messages (ENG6R-F11,
  A1.2). A Tensor index and a non-Tensor weight take the native path unchanged.

## 2026-12-01 — ENG6-F2 (orders/ENG6_F2_REVIEW2_FIXES.md), commit: 16dc96c2b
- gated_delta_step: every extent it narrows to int is refused above 2147483647 before narrowing; q.shape[1] == 0
  and the head modulo are computed in int64 (ENG6R2-F01).
- Narrowing census (NARROW_CENSUS_F2.json): extents, row counts and launch grids narrowed to int are refused above
  2147483647, naming the entry and the value, in apa_selective_attention(_sink), apa_selective_fwd_train,
  apa_selective_bwd, reduce, apa_blend_softmax(_sink), int4/intn/mxfp4 GEMV and tile grids, argmax_last_axis,
  apa_int4_sdpa_noncausal, causal_softmax, rms_norm, conv/pool make_dims and apa_gemm_selective_quantize_k;
  all-empty outputs keep their empty result (F01).
- Checked products: int4 K = 2 * packed.shape[1] (validated once, passed to callers), mxfp4 K = 32 * G and the
  expert offsets, kv_int4_unpack D = 2 * packed.shape[3] refuse on int64 overflow naming the entry and product (F02).
- Embedding index record: one persistent record per host thread and device, created once, reset only after a
  refusal, read with one 8-byte copy; accepted calls make no allocation, memset or free for it; never freed, no
  CUDA call at thread or process exit (Q6).

## 2026-12-01 — ENG6-F3 (orders/ENG6_F3_REVIEW3_HARDENING.md), commit: 1f0e52713
- Ceilings on extents narrowed to int are computed in int64 in remainder form: the split-K dispatch, apa_selective_int4's
  fixed and wave layouts (and _apa_int4_decode_plan), the q-tile counts of fused_sdpa_noncausal and
  apa_int4_sdpa_noncausal, apa_selective_bwd_bk3's grid. A split-K or split-stats part count above 65535 (grid y) is
  refused before allocation naming the entry; a wave partition width above 2147483647 is refused (ENG6R3-F01).
- saturating_extent_product is zero-first; the four apa_selective_* entries take rows from the validated int64
  product; apa_selective_splitk_dispatch receives rows and the entry name (ENG6R3-F02).
- Zero-first checked int64 products: intn_packed_bytes (K * bits, + 7), kv_int4_pack rows, apa_selective_attention_int4
  rows64, axis_split (argmax/argmin/cumsum), im2col's C * kh * kw (ENG6R3-F03).
- Census defects (NARROW_CENSUS_F3): apa_selective_bwd_bk2's launch grid B * KVH * S refused above 2147483647;
  flatten's merged extent product checked.
- G1 row for mxfp4_linear_expert's expert-offset guard (ENG6R3-F04).

## 2026-11-30 — TV1 round 2 (orders/TV1_R2_REWRITE_AND_RETIRE.md with Amendments 1-3), commit: 332b5dab4 (helper 9e0fce225)
- Tests only; no engine change. Production tests stop reading files git does not track (old build records, receipts,
  captures), so a fresh checkout can run the default suite (owner requirement: tests run from a clean checkout).
- 26 test IDs rewritten to build their cases in code against the current engine or generated inputs (the six-rule
  census in the order).
- Tests that only check GraftRepository code or old experiment history move to lab files beside their receipts, outside
  the default run (50 IDs leave the default run; registered in artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json).
- The 45 tc_signal native-diagnostic IDs read the engine's own build products (CMake pybind11 sources) and come back
  with a named skip when the build is absent (Amendment 3: the engine's build products are not another project's code).
- tensor_cuda/tests/support/tv1/registrations.py holds the registered IDs and reasons (committed in 9e0fce225 after the
  lead's product commit left it out: TV1-R2-REV1 F01).

## 2026-12-01 — TV1 R2 F1 and amendments A1, A2 (orders/TV1_R2_F1_REVIEW_FIXES.md, TV1_R2_F1_A1_G2_FLAGS.md, TV1_R2_F1_A2_NF2_TO_LAB.md), commits: 3bce9ab76, f9f2222dc, e2768ea55
- Fixes TV1-R2-REV1 F01-F18. p1f1's R9 test finds the non-packed module through APA_P1F1_NON_PACKED_MODULE and skips
  with a named reason when it is absent; sp3 and sp3_a4 skip with a named reason when the Hugging Face inputs are absent
  (rule 4); the d96 guard test is rewritten on the current engine; sp2's registration pin is an independent literal and
  its seed restored; tc_signal fix2-fix8 use this checkout's build directory for pybind11; each LSTM real-fixture test
  checks Voice's manifest pin and TC_SIGNAL_LSTM_FIXTURES overrides the fixture path.
- A1: the SP4G A2 bookkeeping test (stats untracked receipts) moves to its lab file, AST-identical to 7a21f68e.
- A2: the A7 pool test moves to its lab file (it tests the loader that pins GraftRepository's adapter; lead option A).
  The read audit shows 0 flags on all 22 files on a clean export.

## 2026-12-01 — TV1 R2 F2 (orders/TV1_R2_F2_REVIEW2_FIXES.md), commit: 23c324ee5
- Fixes TV1-R2-REV2's blocking findings: every gate judge rejects the reviewer's constructed controls; the LSTM, HF and
  TensorCUDA fixture tests fail on damaged inputs instead of skipping; audit plans, default inventories, pytest phases,
  export bytes, shard identities and mutant selectors reconciled; the cumulative GPU plan staged with one driver.

## 2026-12-01 — TV1 R2 F3 (orders/TV1_R2_F3_JUDGE_FIXES.md with A1, A2), commit: 4a69057cf
- Fixes TV1-R2-REV3's blocking findings (judges that failed a correct tree): G3 uses REV3's baseline-membership and
  rewrite predicates, G4 the registered Build B error allowance, G1 scores the LSTM manifest-pin rows at collection
  time. Judge replays on the reviewer's oracles; 71 GPU lines staged. TV1-R2-REV4 (confirm): 0 blocking, 3 NITs.

## 2026-12-02 — TV1-M1 merged-tree check (orders/TV1_MERGE_CHECK_M1.md), commit: b294353cc
- No test change. TV1 merged onto production main d92d6108 (ENG6): the CPU suite per test ID equals d92d6108's except
  the 50 registered moves; ENG6's 154 test IDs are equal in both arms; ENG6's test file reads no untracked checkout file.

## 2026-12-01 — ENG7-PX round 1 (orders/ENG7_PX_CAUSAL_FIXES.md), commit: 997f661fb (receipts; no engine change)
- No engine change. The seat stopped at the mechanism check: PX1's A04 fixtures put every key at the sentinel, so the
  fixed output is all zero, which PX1's comparator refuses (lead order fault; Amendment 1).

## 2026-12-01 — ENG7-PX Amendment 1 (orders/ENG7_PX_A1_A04_ZERO_OUTPUT.md), commit: 4f27cd422
- TransformerEncoderLayer passes its causal flag and attention mask to attention by keyword, so a causal encoder layer
  is causal (PX1-A01).
- SB2 and BK4 forward select masked exceptional values: a future Inf or NaN in V no longer turns earlier rows into NaN
  through a masked multiply (PX1-A03).
- Both legacy blend normalizers and their output weights exclude prebiased sentinel keys, so a masked sentinel key gets
  no weight (PX1-A04).
- Sparse APA reserves refinement slots per row, so a later row cannot take an earlier row's refinement (PX1-A05).

## 2026-12-01 — ENG7-PX Amendment 2 (orders/ENG7_PX_A2_A02_CALLERS.md), commit: 8ffb84047
- Dense SDPA and composed APA (functional.py, quant.py callers) exclude causally masked non-finite V from P@V; finite V
  keeps the original GEMM, bitwise; these callers share SB2's exceptional-key scan (PX1-A02). The scan is a per-call
  finiteness check with a host sync: eager SDPA bf16 +15.9%, quant015 fp32 +9.7% (A3 re-measure; no cost bar).

## 2026-12-01 — ENG7-PX Amendment 3 (orders/ENG7_PX_A3_GPU_HARNESS.md), commit: d16282a19 (harness; no engine change)
- No engine change. Mixed A04 witnesses use same-arm device controls and matching Build B baselines; device suites run
  the staging-pinned lease checker inside bubblewrap; staging records declare prerequisites, checked by H1.

## 2026-12-01 — ENG7-PX Amendment 4 (orders/ENG7_PX_A4_REFINE_PLACEMENT.md), commit: 28ec3acba
- Sparse SB2 refines each selected BF16 Q/K pair in the row-compaction kernel with a fixed summation order that depends
  on D alone: lane l starts at +0 and FMAs components l, l+32, l+64, ... < D in FP32 round-to-nearest; the warp adds
  partials by shuffle-down 16, 8, 4, 2, 1; lane 0 multiplies once by the FP32 scale. cuBLAS is removed from the sparse
  refine (ENG7-PX-REV1 F01/F02: cuBLAS per-pair bits depend on batch count and pair index, so a pair's score depended on
  where it landed). Refine work iterates only over each row's selected slice (F03); stats report calls above nominal
  capacity with zero dropped pairs; the stats reduction synchronizes before reusing shared storage.
- Accuracy: the kernel's maximum absolute error against FP64 is at most cuBLAS's at D = 64, 96 and 128 (W3); results are
  placement invariant (W1) and bitwise equal to a fixed-order host reference (W2). Warp reduction: Harris (2007),
  Luitjens (2014).

## 2026-12-01 — ENG7-PX Amendment 5 (orders/ENG7_PX_A5_G2_SAMPLE_DIGEST.md), commit: e43743968 (harness; no engine change)
- No engine change. The G2 sparse sample saves and digests a C-contiguous selected-rows array, so the digest and the
  saved bytes describe one layout; a post-GPU host proof (H2) runs every A4 line kind's host code on stand-in outputs.

## 2026-12-02 — ENG7-M1 (orders/ENG7_MERGE_CHECK_M1.md), commit: 1c74b4443 (check; no engine change)
- No engine change. ENG7 merged onto production main ed346be0 (TV1): production's suite per test ID equal to main on
  CPU and GPU apart from ENG7's new test file; ENG7's test file reads no untracked file from a clean checkout.

## 2026-12-01 — APA-DS1PORT-I1 rounds 3 and 5 (orders/APA_DS1PORT_I1_IMPLEMENT.md, A1 to A4), commits: 197d67aab, 8ff052fac
- Opt-in capacity-backed (pitched) TQ4 decode: apa_eb3_pitched and apa_eb4_pitched read K, V, VI and VS in place from
  capacity buffers with independent row strides and a visible prefix S, removing main's per-step K/V prefix copy (AB-1:
  31.7 of 39.7 ms per token at 32K on Qwen3-1.7B). Native packed_prepare_pitched, packed_append_pitched,
  eb3_run_pitched and eb4_run_pitched; compact and pitched share the EB3, EB4 and SPQ1 prepare kernels, which take
  runtime row strides.
- Validation order (C1, C3): Build B's refusals first with B's type and message, then the pitch checks, then
  valid_rows; a refusal before the device makes no CUDA call. The visible prefix advances only after a successful
  enqueue (C2). Device and stream rules are main's compact path's (C4). TQ4 prepare changes only the K load address;
  PF2's NaN norm and score handling are unchanged (C5).
- Binding (C7): the first pitched decode after a compact prefill copies the prefill rows into the capacity buffer once
  and binds the backing buffer's source, revision and generation; each engine append advances S and the revision.
- Separate strict entries (C8): valid_rows is required on the pitched entries only; legacy signatures, defaults and
  outcomes are unchanged; stock packed_run and EB2b do not accept pitched operands. Pitched decode is not the default.
- ApaSpq1Workspace.append_pitched (A4): validates and enqueues the new K rows (and optional V rows) on the operand
  device, then prepares and packs K before publishing the prefix and revision.

## 2026-12-01 — APA-DS1PORT-I1 A5 and A6 (orders/APA_DS1PORT_I1_A5_GPU_HARNESS.md, APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md), commit: 4e3147e51
- Non-packed builds expose apa_eb3_pitched and apa_eb4_pitched as R9 stubs, outside __all__ (APA-DS1PORT-REV1 F06).
- The DS1-era no-rows (caller-writes) overload of packed_append_pitched is removed; the rows operand is required and
  the overload's refusals keep their messages through the rows binding (REV1 F07).
- Intended compiled-resource changes (runtime row strides): EB3 bulk swap, EB3 select-PV, EB4 mixed select and the three
  SPQ1 prepare dtypes. Compact EB3/EB4 time per call, Build B against P, stays within upper95 1.05 (A6.1, A14; r14 and
  r15 on the merged engine).
- Intended API at merge (APA-DS1PORT-REV2 F01): packed_append_pitched keeps a tq keyword (default true; tq=False is
  refused) and valid_rows=-1 as default (refused unless it equals S); both refuse before any CUDA call.

## 2026-12-05 — DS1PORT-T1 (orders/DS1PORT_T1_TESTS.md, rounds 2 and 3), commits: b9e67e514, 7b0c33870 (tests; no engine change)
- The R9 non-packed loader test also requires apa_eb3_pitched and apa_eb4_pitched to raise the exact R9 message and stay
  out of __all__ (REV2 F02).
- New test_apa_ds1_pitched.py: pitched against compact EB3/EB4, bitwise, both carries, on REV2 w1's two geometries and
  one distinct-capacity full-chunk case; the pitched append against the compact workspace; A6.3's three refusals leave
  bytes and revision unchanged. It sets TC_APA_SP=1 per test through an autouse monkeypatch fixture, as
  test_apa_sp3.py and test_apa_pf2_nonfinite.py do (round 3; the engine refuses EB3/EB4 without it).
- On the GPU it passes on the installed module and kills DS1's stride and capacity mutants MD1 to MD5 (dc8c5b805).

## 2026-12-05 — DS1PORT-M1 and APA-DS1PORT-I1 A15 (orders/DS1PORT_MERGE_CHECK_M1_R2.md, APA_DS1PORT_I1_A15_MERGED_ENGINE_R15.md), commits: 3676dba58, caec9bf2a (check; no engine change)
- No engine change. DS1 merged onto production main 2ae7d04ff: production's suite per test ID equal to main on CPU
  (6,348 IDs) and GPU (1,525 IDs, 31 lines) apart from DS1's new test file. 15 of DS1's 62 EB3, EB4 and packed
  kernels differ in SASS only by the swapped placement of the equal-size mxs and dens shared arrays; r15 re-timed the
  merged engine against production's installed engine and every bar holds (P/B upper95 at most 1.044; SP/flash upper95
  at most 1.212).

## 2026-12-06 — APA-DS1DEF-I1 (orders/APA_DS1DEF_I1_SESSION.md; round 2 orders/APA_DS1DEF_I1_R2_LEGACY_SOURCE.md), commit: f5a31c2b3
- New `ApaDecodeSession` (`tensor_cuda.apa_decode_session`): an engine-owned K/V capacity for APA decode. `decode`
  reads K and V in place (pitched EB3), so no prefix is copied per token. It runs without `TC_APA_SP` for one admitted
  profile (BF16; D = VD = 128; GQA with H/KVH from 2 to 8, divisible; L = 1; EB3 variant 0, row carry, delta 8.1) and
  changes no consumer default (owner, 2026-12-06, option A: "A is fine").
- `seed_prefill`, `append` and `decode` refuse before any CUDA call, except one `cudaGetDevice` before the
  current-device refusal (R2.6). Every message starts with "ApaDecodeSession: ".
- `apa_eb3_run` keeps its source shape and legacy behaviour (R2.1). A trailing runtime selector, set only by the
  session's native call, skips the environment checks for the session. All 839 existing sm89 functions keep
  identical SASS.
- The private natives `_spo2._session_*` back the class. They fix the profile and bound every buffer natively (REV1
  MINOR-1, ruled not a defect: private by convention).

## 2026-12-07 — APA-DS1DEF-F1 (orders/APA_DS1DEF_F1_FIXES.md; ruling orders/APA_DS1DEF_F1_RULING1.md; amendment A3), commit: a3b0a3ac0
- REV1 fixes:
  - `tests/test_apa_ds1def_host.py` runs in a plain production run with ENG3's counter (MAJOR-1);
  - it kills the registered single-line mutants and pins the two legacy environment refusals the selector skips
    (MINOR-2), with a positive counter control (MINOR-3).
- Session storage frees on the device that allocated it (Q-b).
- Session scratch, on `cudaErrorMemoryAllocation`, clears the error, drains with a checked status, calls
  `empty_cache()` and retries once, the same sequence as `Storage::Storage` (Q-a, ruling 1). `kernels.cu` and `core.h`
  are untouched.
- The session's L2 prefetch budget counts visible rows, not packed capacity (Q-c). Legacy callers' budget is
  unchanged.
- The constructor requires `scale` and accepts only float32(1/sqrt(128)) (Q-d), so a consumer with another scale is
  refused rather than silently wrong.
- `visible_capacity` names min(K, V, packed) rows (NIT-2), and the unreachable generation comparison is removed
  (NIT-1).
- Measured on the GPU (T17, 673 lines):
  - SESSION/FLASH 1.063 to 1.127 per decode token, upper95 at most 1.166, including consumer capacity (Qwen3-1.7B at
    32768 rows, Qwen3-4B at 16384);
  - quality KL 1.014 and 1.017 of the FP32-vs-flash floor;
  - the GPU suite matches B and P.

## 2026-12-07 — APA-DS1DEF-F2 (orders/APA_DS1DEF_F2_NITS.md), commit: f9b2b5ae7
- REV2 NIT fixes:
  - witnesses for head divisibility, for acceptance of an 8-byte-aligned query, and for the scale refusal preceding
    the packed-build refusal;
  - three comments removed.
- The rebuilt module equals F1's except for nvcc's build-keyed module tags (lead check `F2_MODULE_EQUIV.json`), so
  F1's GPU evidence covers it.
- Open, not blocking: the session's rotation prefetch covers head 0's visible rows when S < capacity (REV2 Q-1). It
  affects speed only, and is a registered follow-up A/B.

## 2026-12-14 — NARROW-I1 (orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md), commit: a05dcfefe
- apa_quantize_gather refuses, before the output allocation: boundaries or codebook of another dtype than rotated's or
  on another device; boundaries.numel() > INT_MAX; codebook.numel() < boundaries.numel() + 1 (D1; R-6 b).
- apa_blend_softmax refuses a rank shaped unlike bulk (R-6 a) and S > INT_MAX before the output allocation (D2);
  apa_blend_softmax_sink refuses S > INT_MAX before the output allocation (D3).
- int4_linear_fused refuses M, N, G = K/group_size, K > INT_MAX (D4-D6); intn_linear_fused M, N, G, bytes, K (D7, D8);
  mxfp4_linear and mxfp4_linear_expert (shared launcher) M, N, G, K = 32G, ahead of the x-shape check (D9, D10).
- Tensor.sort refuses a last extent > INT_MAX in the binding (D11, R-3); apa_gemm_selective_attention(_cached),
  apa_gemm_selective_debug, apa_blend_softmax and apa_blend_softmax_sink refuse Lq or window outside
  [INT_MIN, INT_MAX] in the binding (D12, R-2).
- All refusals are RuntimeError naming entry, operand and value (R-7); nothing is widened or clamped and no value
  <= INT_MAX is refused (R-1). The extent refusals are unconditional: an extent > INT_MAX is refused even when another
  extent makes the output empty, where Build B returned the empty result.
- Measured (CPU): census of 528 narrowing sites, 32 reachable defects before and 0 after; 36 refusal rows with exact
  messages and 0 CUDA calls; 59 boundary-pair rows pass (the same file fails 58 on Build B); 6,188 CPU suite IDs, 0
  differences; 21 of 21 CPU mutants killed. GPU lines staged (dry runs exit 78); round accepted only on GPU lines.

## 2026-12-14 — ENG8-A (orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md), commit: 9ab44bb16
- Compact packed_rotate / packed_prepare / packed_append switch to the operands' CUDA device with CheckedDeviceGuard and
  restore the caller's on every exit, as the pitched pair (R-A1; PACKED-CURRENT-DEVICE).
- Engine raises that left the failed call's error in the thread's CUDA error slot now build the report from the call's
  own status, consume the slot, then throw: check_cuda_status, Storage constructor, gemm_apa check_cuda, matmul
  pv_check and zeros_checked, ops check_backward_cuda, paint_raster validate_cuda_memset, bk2/bk3 event checks,
  APAMQ-DF1 timers, apa_refine_stats, the TC_APA_FRAC counter, eb3/eb4 inline throws and eb3 tickets. Messages
  unchanged (R-A2; ENG-STALE-LAST-ERROR). Not changed: bwd_selftest.cpp current_cuda_device (outside the writable set).
- init_default_pool and empty_cache consume a failure and raise nothing; event destroys and eb3 ticket frees on an error
  path consume; cudaFuncSetAttribute at the int4, intn and mxfp4 GEMV sites is checked before its launch (R-A3).
- Composed SDPA with attn_mask excludes a non-finite V[j] from row i exactly where the mask is -inf at (i, j) or j is
  causally masked; finite V stays tc.matmul, bitwise. New native scan _C._nonfinite_value_keys (R-A4; ENG7REV-F04).
- New public tc.causal_pv(weights, value, *, chunk_rows, first_query, window=0) with autograd (R-A5; ENG7REV-F05).
- scripts/eng6_probe.py --shim-dir; the ENG6 test passes a tmp_path_factory folder (R-A9; ENG6-TEST-FIXED-TMP).
- gemm_apa: kSparseGatherBudget renamed kDenseRoutingBudget (routing unchanged), static_assert(kThreads % 32 == 0),
  Harris (2007) and Luitjens (2014) cited (R-A6; F03 deferred). Tests: test_eng8a_stand_in.py, test_eng8a_gpu.py.
- Measured (CPU, lane 99): B 6135 test IDs against E 6199, 64 differences, all new IDs, 0 unexpected; GA1 and GA2 rows
  pass on E and fail on B, messages byte-equal; 8 of 8 CPU mutants killed. 43 GPU lines staged (dry runs exit 78).

## 2026-12-14 — NARROW-F1 (orders/NARROW_F1_REV1B_FIXES.md), commit: dcd46abbf
- Tensor.sort and apa_blend_softmax refuse a rank-0 operand before reading its last axis (R-F1).
- apa_quantize_gather's binary search computes its midpoint as lo + (hi - lo) / 2 (R-F2).
- apa_blend_softmax and apa_blend_softmax_sink kernels use 64-bit column counters; int4 and intn tile GEMM kernels use a
  64-bit k-tile counter (R-F3, R-F4). No accepted operand is refused; results are unchanged where the old arithmetic
  did not overflow.
- apa_blend_softmax refuses a rank whose dtype differs from bulk's ("apa_blend_softmax: dtype mismatch") (R-F5).
- int4_linear_fused refuses M or N above INT_MAX before its K == 0 zero fill (R-F6).
- Measured (CPU): F0 to F5, F7 and F8 pass; 8 of 8 mutants killed on the CPU (f7 as two CPU rows, R-F8). SASS: the
  module gains a second 64-bit division helper, and the float32 blend kernels change shape (unbounded 680 to 296
  instructions); the staged cost lines measure it. 32 GPU lines staged, replacing NARROW-I1's 30.

## 2026-12-14 — NARROW-F2 (orders/NARROW_F2_REV2_FIXES.md), commit: 913705aff
- apa_blend_softmax and apa_blend_softmax_sink saturate row0 to [-2^33, 2^33] on the host before launch (R-G1, REV2
  R2-B1). The clamped causal endpoints (hi, lo) equal exact integer arithmetic for every int64 row0, since S and Lq are
  at most INT_MAX. No new refusal; the kernels' device code is unchanged.
- Lab models: every model row reaches its target check as the first refusal, with group_size > 1 for the K and G models
  and impossible inputs skipped with a reason (R-G2); the blend model checks each loop's index interval from the parsed
  start and bound (R-G3); the gather model evaluates the parsed update expressions and requires convergence within the
  binary-search step bound (R-G4); the G5 docstring names the verdict directory it reads (N1).
- Measured (CPU): K0 to K4, K6 and K7 pass; 8 of 8 mutants killed on the CPU. SASS identical, 840 of 840 functions; the
  module is stripped and about 4,272 normalised host disassembly lines differ, not attributable to functions, with the
  clamp the only host source change. 33 GPU lines staged; G5 (ii) stays provisional for them (N1 allowed one fix).

## 2026-12-14/15 — ENG8-H (orders/ENG8H_HOST_OPERAND_GUARD.md, amendment orders/ENG8H_A1_RH6_RETAKE.md), commit: 447e27d37
- require_cuda_storage(primitive, {{name, &tensor}, ...}) (core.h, kernels.cu): raises "<primitive>: <operand> must be a
  CUDA tensor (got host storage)" for the first listed operand with numel() > 0 not on CUDA (R-H1, R-H4; HOST-COMPUTE-HMM).
- A guard statement directly before every kernel launch, cuBLAS/cuBLASLt GEMM, cub scan and tensor cudaMemcpy/cudaMemset
  in kernels.cu, conv.cu, matmul.cu, gemm_apa.cu, apa_sp1_1.cuh, apa_sp2.cuh, and before matmul_backward's BackwardGemm
  call (ops.cpp); empty operands unchecked (R-H2); packed apa_spo, paint, terrain and dda unchanged (already refuse host).
- Hoisted union checks before the first CUDA call in axpy_, Variable::accumulate_grad and the int4 workspace append (R-H5).
- Accepted interpretations (A1-4): mxfp4_linear_launch takes blocks and scales so its guard sees the tensors; NDArray::to
  guards only the device side of its copy; of 125 compute entries, _apa_int4_profile_stages and
  apa_selective_attention_int4_workspace are held to Build B; two behaviour changes: embedding with a host idx and a CUDA
  weight, and apa_blend_softmax_sink with a non-empty host rank, are now refused.
- Tests (R-H6, completed by A1-2): existing verdict rows accept the guard's refusal at Build B's host-launch step; new
  tests/test_eng8h_host_guard.py and tests/support/eng8h_fakert.c.
- Measured (CPU): GH0 lint 145 statements guarded; GH6 0 unexpected differences in lane 99 and the empty lane; 6 of 6
  mutants killed. 58 GPU lines staged (dry runs exit 78).

## 2026-12-15 — NARROW-F3 (orders/NARROW_F3_N2_G5_COUNTER_AB.md, amended by orders/NARROW_F3_A1_MODELS_N2.md), commit: d873debf2
- R-L3 arm U (adoption pending the sealed cost rule): the 12 column loops of apa_blend_softmax_kernel2 and
  apa_blend_softmax_sink_kernel use unsigned 32-bit counters, with lo, hi and S converted to unsigned before each
  comparison. Build F2's int64 counters stay unless R-L3's rule adopts U and U's identity and suite lines pass.
  The committed engine source is unchanged by this round; the lead's R-L3 application (receipts 17c10062c) keeps G.
- Lab: the n2 GPU case and a host check that refuses to stage a line without a case (R-L1); NARROW-I1's G5 (ii) reads
  artifacts/narrowf2/gpu and its GPU-fit test asserts the recorded evaluation (R-L2, A1-2); the F2 blend model reads an
  unsigned counter, and REV2's gm4/gm5 have unsigned-form substitutions (A1-1).
- Measured (CPU): L0 to L3, L5 and L6 pass; the host check covers all 14 staged lines. Two existing gm4/gm5 search
  assertions in test_narrow_f2_models.py still fail on U's source (that file is not editable under A1). 14 GPU lines
  staged; cost_ab ran 9 repeats and its PASS covers identity and completeness only.

## 2026-12-15 — ENG8A-F1 (orders/ENG8A_F1_REV1_FIXES.md), commit: 46c650320
- tc.causal_pv and the C++ causal_pv bounds() compute hi = clamp(first_query + r + 1, 0, S) exactly for every signed
  64-bit first_query (clamped into [-(chunk_rows + 1), S] before the add; new private functional._causal_hi). Before,
  first_query in [2^63 - chunk_rows, 2^63 - 1] wrapped and hid visible non-finite keys (R-F1; ENG8AREV1-F01).
- Composed SDPA's masked PV takes the causal row count from the query, as the causal score mask does; with Lq equal to
  the weights' rows the result is unchanged (R-F2; F02). causal_pv semantics moved from its docstring (R-F7).
- bwd_selftest current_cuda_device and has_cuda_device's cudaDriverGetVersion path build the report, consume the CUDA
  error slot, then raise; ~ApaDfStageTimer and ~BackwardGemm consume after a failed cleanup call and raise nothing
  (R-F3; F03, F04, F07). tc.causal_pv refuses first_query or window outside signed 64-bit (OverflowError) and rank above
  TC_MAX_DIMS (ValueError) before any CUDA call (R-F4; F05).
- Tests: GPU rows for _pv_hiding autograd and masked SDPA, bitwise against a per-row composed reference (R-F5; F06);
  stand-in rows for every R-F3 site and the R-F4 refusals, with a test-only row-support interposer (R-F6; F08);
  eng8_fakert.c returns 256-byte-aligned allocations; eng6_probe.py --shim-dir without a value exits 2 (R-F7; F09).
- Not changed: include/tc/bp_op_timing.h bp::Scope (outside the writable set; residual in CLEANUP_CENSUS.json).
- Measured (CPU): all nine findings reproduced on Build E before any edit; GF0 to GF3, GF5, GF8, GF9 pass; 6 of 6 CPU
  mutants killed. 9 GPU lines staged (dry runs exit 78).

## 2026-12-15 — ENG8H-F1 (orders/ENG8H_F1_REV1_FIXES.md), commit: 9ad4fec22
- require_cuda_storage throws HostStorageRefusal (a std::runtime_error; core.h) (R-HF4).
- _apa_int4_profile_stages checks q, k, v and the workspace's codes and scales before its first rewind (R-HF1; H01).
- Build B's zero-CUDA validation keeps precedence (R-HF2): axpy_'s check runs inside ew_scalar's dtype dispatch;
  accumulate_grad checks only a CUDA g ahead of reduce_to; embedding's check comes before the index record (H02-H04).
- No CUDA call before a refusal (R-HF3): split-K, int4/intn/mxfp4 GEMV (before cudaFuncSetAttribute), embedding_fwd,
  apa_selective_bwd, masked_fill (mask) and cross_entropy (onehot) check before their first launch (H04-H06).
- Tensor::backward restores every leaf's .grad from a host-side snapshot when a storage refusal is raised (R-HF4 as
  implemented; H07). R-HF4's literal pre-check could not hold: it conflicts with R-HF2 (H03) and R-HF11. The seat
  carried on with the rollback and flagged the placement clause for a lead ruling.
- Tests: the 19 registered rows of test_bwdf2_fixes.py accept the refusal (R-HF7); test_eng6_operand_contracts.py
  requires cuda_calls == 0 (R-HF8); test_eng8h_host_guard.py gains 19 rows; scripts/eng8h_gh0_lint.py locates each
  check by the statement it guards (R-HF6, H09).
- Measured (CPU): all thirteen findings fixed; GHF0 to GHF7, GHF9 and GHF10 pass (123 entries refused with 0 work calls;
  8 of 8 mutants killed, 6 of them engine mutants). 8 GPU lines staged (dry runs exit 78).

## 2026-12-15 — ENG8A-F2 (orders/ENG8A_F2_REV2_FIXES.md), commit: 261efb7b0
- tc.causal_pv argument contract (R-G1; ENG8AREV2-F01, F03, F04): chunk_rows, first_query and window must be a Python
  int (not bool) or a NumPy integer scalar other than np.timedelta64, else TypeError "causal_pv: <arg> must be an int
  (got <type>)"; each is converted with operator.index and every later comparison uses the converted ints, so an
  unsigned NumPy chunk_rows no longer wraps the clamp bound. Integers of more than 40 digits are named by bit length
  (new private functional._int_text).
- include/tc/bp_op_timing.h (R-G4): bp::check builds its report, consumes the CUDA error slot, then throws (message
  unchanged), covering begin, end, sample, wall_begin and wall_end. bp::Scope's destructor never throws while an
  exception is active: it destroys its events, consuming each failure, and drops its row. A failed end() on a normal
  exit still leaves its index on the timer stack, as before.
- Cleanup census completed (R-G3; F05): artifacts/eng8a_f2/CLEANUP_CENSUS.json, 45 rows; no tensor_cuda/src change.
- Tests: a GPU row calls _masked_pv directly and compares weights.grad and value.grad bitwise with the per-row composed
  reference (R-G2; F02); stand-in rows for every NumPy integer type x argument and for bp::Scope unwind, nested and
  normal-exit, with a test-only row-support library.
- Measured (CPU): GG0 to GG3, GG6 and GG7 pass; 53 new rows pass on G and 18 fail on F; 4 of 4 CPU mutants killed. 6 GPU
  lines staged (dry runs exit 78).

## 2026-12-15 — ENG8A-F3 (orders/ENG8A_F3_REV3_FIXES.md), commit: 80f705b20
- src/ops.cpp nan_to_num backward (R-K1; ENG8AREV3-F01): the incoming gradient where the input was finite, exactly 0
  where it was NaN, +inf or -inf (float32, float16, bfloat16). Deliberate gradient change at non-finite inputs; forward
  unchanged. Consumers: functional._causal_pv and _pv_hiding (SDPA causal and masked paths, tc.causal_pv, quant's
  causal path); no engine caller in GRM core, GRAPA or Voice engine.
- tc.causal_pv (R-K2; F02): an operator.index failure on an argument that passed the type gate raises TypeError
  "causal_pv: <arg> must be an int (got <type name>)" before any CUDA call.
- R-K3 (F03), ruled, no code change: for an int subclass causal_pv's messages render the converted integer.
- include/tc/bp_op_timing.h (R-K5; F05): bp::begin returns a per-session row id; bp::end matches the top row's id and
  nulls each event handle after its successful destroy; bp::drop pops every row above and including the dropped
  scope's, destroys each popped row's live handles (failures consumed) and erases them; tokens are never reused.
- Cleanup census adds the attach_vjp callback deleter's indirect Storage release (R-K4; F04, F06).
- Tests: stand-in rows for the wrapped index failure and for an unwinding scope over a live manual timer; GPU rows for
  nan_to_num's gradient at NaN, +inf, -inf in the three dtypes.
- Measured (CPU): all three findings reproduced on G and gone on H; GK0 (CPU), GK1, GK2, GK5, GK6 pass; the 8 new
  stand-in rows pass on H and fail on G; mK2 and mK3 killed. 7 GPU lines staged (dry runs exit 78).

## 2026-12-15 — ENG8H-F2 (orders/ENG8H_F2_REV2_FIXES.md), commit: e06f84b1b
- DeferredStorageCheck (core.h, kernels.cu): an entry's storage check that runs at its first require_cuda_storage call,
  after the validation Build B makes before its first CUDA call (R-HG3, R-HG4).
- apa_selective_attention_int4_profile: R-HF1's pre-check removed; valid_rows is saved before the first rewind and
  restored on any exception, which propagates unchanged (R-HG1; R2-01, R2-02).
- apa_selective_bwd: check deferred and armed only when B*H*L > 0, so a zero-row call is served as Build B served it
  (R-HG2, R-HG3; R2-03, R2-04). cross_entropy: onehot check deferred, so reduce_max's constructor error comes first
  (R2-05). Variable::accumulate_grad: Build E's {grad, g} check, deferred; message "accumulate_grad: grad must be a CUDA
  tensor (got host storage)" replaces F1's "ew_binary: a" (R-HG4; R2-06, R2-07).
- Tensor::backward is transactional: it snapshots every node's gradient reachable through all parent edges that the pass
  does not clear, and on any exception (a Python VJP's included) restores them and rethrows; Tensor::from_op keeps every
  defined parent, frozen ones too (R-HG5; R2-08, R2-09). Behaviour change: Build E left partial leaf gradients.
- Tests: test_eng8h_host_guard.py gains 15 rows; the lint allowlist is by file, function and count (R-HG7; R2-11).
  test_f1_refused_profile_keeps_the_workspace fails by ruling R-HG1.
- Measured (CPU): all eleven findings reproduced on F; GHG1 rows give each ruling's result (every main finding row fails
  with F in G's place); GHG2 compares 4,621 rows, 19 differences all in registered classes, 0 unexplained; GHG3 21 rows
  equal B; GHG4 16 registered differences per lane; 7 of 7 mutants killed. 8 GPU lines staged. Eight inference-only ops
  now hold their frozen inputs alive with the output's graph (Deviation 3).

## 2026-12-15 — ENG8A-F4 (orders/ENG8A_F4_REV4_FIXES.md), commit: 88004db91
- src/ops.cpp nan_to_num (R-L1; ENG8AREV4-F01, F02): when the input requires grad (grad mode on), the forward also
  computes the input's finite mask and the backward captures that mask instead of the input, so it reads no storage the
  caller can write. The select flattens mask, incoming gradient and zeros to rank 1 and restores the gradient's shape,
  serving every rank the forward accepts (rank 9 and above and empty tensors as Build G served them). No extra forward
  work when the input does not require grad or grad mode is off. The saved-input version check is registered separately.
- tc.causal_pv (R-L2; F03): both named refusals read the argument's type name from the type's own __name__ slot as an
  exact str, running no caller code. Messages unchanged for every type whose metaclass does not override __name__.
- R-L3 (F04), ruled, no code change: R-K2 converts Exception subclasses only; a BaseException that is not an Exception
  propagates unchanged. Cleanup census locators moved to Build I (R-L4; F05).
- Tests: stand-in rows for the backward at rank 9 and 10 (empty and one element; rank 8 control) and for the type-name
  refusal; GPU rows for the gradient after an in-place write of +inf or 3.0 over the input (three dtypes) and rank 9/10.
- Measured (CPU): GL0 (CPU part), GL1, GL2, GL4 (CPU kills), GL5, GL6 pass. One GL1 clause (one-element rank-9 values
  against G) cannot be observed on the CPU and is staged instead (Deviation 1). 8 GPU lines staged (dry runs exit 78).

## 2026-12-15 — ENG8A-F5 (orders/ENG8A_F5_REV5_FIXES.md), commit: 76f1a0f62
- src/ops.cpp nan_to_num (R-M1; ENG8AREV5-F01): one decision for the finite mask. The forward calls from_op first with a
  closure that captures a shared holder, and fills the holder with the input's finite mask exactly when that from_op
  call registered the backward. nan_to_num no longer reads grad mode or requires_grad itself; the backward reads only
  the holder. The mask is still taken at forward time and never when no backward is registered; results, messages and
  device work as Build I's (R-M4).
- R-M2 census (artifacts/eng8a_f5/GRAD_MODE_CENSUS.json): nan_to_num was the only split grad-mode decision in
  tensor_cuda/src; checkpoint_py's two reads only choose its path; the ten inference-only refusals are single reads.
- R-M3 (F02), ruled, no code change: a type whose __name__ is a str subclass with its own formatter renders its plain
  string, as one with a metaclass override does; R-L5's message exception is widened to these two cases.
- Tests: stand-in rows for grad mode toggled just before or after from_op in both directions on a test-only hooked
  build (skipped on builds without the hook), and for grad mode on/off x input requiring grad or not.
- Measured (CPU): GM0 reproduced a SIGSEGV on the hooked copy of Build I; GM1 8 of 8 hooked rows pass on J's hooked copy;
  GM2 lane 99, 8 differences, all registered new IDs; mM1 killed. 5 GPU lines staged (dry runs exit 78). The holder
  costs one host heap allocation per call and no device work (Deviation 2).

## 2026-12-15 — ENG8H-F3 (orders/ENG8H_F3_REV3_FIXES.md; Amendment 1 orders/ENG8H_F3_A1_LINT_XENT.md), commit: 664b03936
- apa_selective_attention_int4_profile: each rewind sets valid_rows to min(its value at the call's entry,
  S - append_rows), so a profile call never marks valid a row it did not pack; R-HG1's restore stays (R-HH1; R3-01).
- Variable::parent_active (autograd.h) records per edge whether the parent required grad when the edge was built;
  Tensor::backward follows an edge only if it was active then and the parent requires grad now. Frozen parents stay in
  the list for R-HG5's snapshot (R-HH2; R3-02; A1-3: traversal only; ENG-FROZEN-ACCUM is a separate item).
- cross_entropy (A1-2): with CUDA logits and an empty host onehot that passes ew_binary's validation, "reduce: out must
  be a CUDA tensor (got host storage)" now comes at the path's first guarded call. Superseded by R-HI1 in ENG8H-F4.
- R-HH3 (R3-03) and R-HH4 (R3-04), ruled, no code change: the rollback covers the engine's own writes, not a user VJP's
  in-place write; an output allocation before the refusal matches Build B.
- scripts/eng8h_gh0_lint.py: the diff parser reads hunk-header counts, so only file-header lines are headers (R-HH6;
  R3-06); the allowlist gains F3's lines (A1-1).
- Tests: test_eng8h_host_guard.py gains 11 rows; test_f1_refused_profile_keeps_the_workspace is rebased (R-HH7).
- Measured (CPU, Build H2): GHH0 to GHH4, GHH6 and GHH7 pass; 12 registered differences per lane, 0 unexpected; 4 of 4
  mutants killed. 8 GPU lines staged. Round 1 was RED on GHH2 and GHH3; Amendment 1 fixed both.

## 2026-12-15 — ENG8H-F4 (orders/ENG8H_F4_REV4_FIXES.md), commit: 7e04bb67e
- cross_entropy: with CUDA logits and a host onehot of any extents (empty included), the call is refused "ew_binary: a
  must be a CUDA tensor (got host storage)" at the path's first guarded CUDA call; validation Build B makes before its
  first CUDA call still comes first (R-HI1; R4-01, R4-02). A1-2's probe, swallowed exception and surrogate are removed.
- DeferredStorageCheck gains include_empty (default false); its other users are unchanged.
- Message changes by ruling (R-HI1): the empty-onehot class (zero-prefix logits such as [0,3] included), R4-01's absurd
  view, and host onehots whose broadcast or dtype error Builds B to H2 raised only after the log-softmax launches now
  all give "ew_binary: a must be a CUDA tensor (got host storage)". Every other input keeps H2's outcome and message.
- scripts/eng8h_gh0_lint.py: the diff parser splits lines on "\n" only and reads diff output without newline
  translation, so FF, VT, CR, FS, GS, RS, NEL and the Unicode separators stay inside a line (R-HI3; R4-04). The
  allowlist takes R-HI1's eight lines and drops A1-2's rows (R-HI4). MULTI_CALL_CENSUS completed (R-HI2).
- Tests: test_eng8h_host_guard.py gains 14 rows. ENG8H-F3's four A1-2 rows fail by ruling and were retired in ENG8P-S4.
- Measured (CPU, Build H3): GHI0 to GHI3, GHI5 and GHI6 pass; 18 registered differences per lane, 0 unexpected; mHI1 and
  mHI2 killed. 8 GPU lines staged (dry runs exit 78).

## 2026-12-15 — ENG8H-F5 to F8B, GH0 lint rounds (orders/ENG8H_F5_REV5_LINT_CR.md to orders/ENG8H_F8B_REV8_FORMAT_RULES.md), commits: f8968f372, 7c2cca0a3, 72c3a0c6f, 6bd02041b
- Scripts and docs only; no engine or test change (the product diff against the prior round is empty in each round).
  The changes are to scripts/eng8h_gh0_lint.py and, in F8B, docs/ENG8H_GH0_LINT_CONTRACT.md.
- F5 (f8968f372, R-HJ1, R-HJ2): both source reads that feed line numbers keep their line endings, so lines count LF only.
- F6 (7c2cca0a3, R-HK1 to R-HK3): comments and string, character and raw literals are scanned left to right with LF
  offsets kept; file-level refusals for CR, unapproved backslash-LF splices and unterminated constructs.
- F7 (72c3a0c6f, R-HL1, R-HL2): refuses sources outside a declared lexical subset; guard conditions compare with their
  literal spellings (whitespace outside literals dropped, inside kept).
- F8B (6bd02041b, R-HM1 to R-HM9): input-format refusals (NUL, VT, FF, splice and directive forms, header-name comment
  openers, literal-prefix macros), FAIL rows for changed files without unified hunks, a preprocessor-directive barrier on
  guard adjacency, and shared-condition limits for a leading else, spacing and writes; the accepted source format is
  written in the 88-line contract. F8B first stopped RED (R-HM4's contract could not hold within R-HM5) and again at A1
  (mutant rows, R-HM7); A2 passed.
- Measured (CPU): F5 GHJ0 to GHJ4 pass, mHJ1 killed; F6 GHK0 to GHK4 pass; F7 GHL0 to GHL4 pass, H3 receipt
  byte-identical to F6; F8B A2 GHM0 to GHM4 pass, 8 of 8 mutants killed, H3 receipts identical to F7's (246 statement and
  247 diff rows), REV8 sweep of 79 pairs gives 73 FAIL and 6 correct PASS.

## 2026-12-17 — ENG8P-S4 (orders/ENG8P_S4_STALE4_RETIRE.md), commit: b966fce66
- Removed the four ENG8H-F3 cross-entropy rows (two functions, 11 deleted lines) from tests/test_eng8h_host_guard.py,
  because ruling R-HI1 makes cross_entropy refuse a host onehot at its first guarded call. The F4 rows
  test_f4_cross_entropy_host_onehot_refused_before_any_call hold the replacement expectations. Retires ENG8H-STALE4.
- Measured: one file changed, 0 added and 11 deleted lines; top-level tests 33 to 31, the order of the rest preserved, no
  remaining function's source text changed; py_compile exits 0. No suite, build or GPU run in this round.

## 2026-12-17 — ENG8P-F1 (orders/ENG8P_F1_CLEAN_EXPORT_TESTS.md), commit: 1c4594080
- tests/test_narrow_f3_models.py: rows of arm G skip when the copied G tree is absent; the two
  test_a1_rev2_substitution_fails_on_each_form[*-U] rows skip when NARROWF3_PACKAGE_PARENT is unset; the module fixture
  reads each arm lazily. tests/test_eng8a_stand_in.py: run_row_f1 sets CUDA_VISIBLE_DEVICES=99 in the child of the
  gf1_bwd_* rows only (ENG8-M1 round 1, RED at M4; rulings R1 and R2).
- Measured: clean export 37 passed, 41 skipped, 0 failed; lab layout 78 passed with the ID set equal to the recorded 78;
  arm P in both lanes 170 IDs for the file, 0 outcome differences against Build J (166 passed, 4 skipped); HEAD's file in
  the empty lane had 3 failures, exactly the gf1_bwd_* rows. The diff is 25 added and 3 deleted lines in two files.

## 2026-12-07 — SP4G-PIN2 (orders/SP4G_PIN2_TO_LAB.md; register item SP4G-HISTORICAL-PIN), commit: see git log
- Four SP4G registration-preservation tests leave the production suite for the lab under TV1 round 2's rule R2 and
  Amendment 2 rule A2.1, rule 2: a test that reads another project's code is retire-to-lab. They read
  `GraftRepository/core/*.py` through `preserved()`/`verify_sources()`. They had failed on main since TV1 rewrote the
  test file they pin.
- The tests are `test_a3_registration_preservation_and_real_prefix_geometry`,
  `test_a4_registration_preservation_and_transitive_gate`, `test_a5_propagation_ungated_and_registration_preserved` and
  `test_a6_registration_preserved_and_literal_bound_failures_reported`. Each is AST-identical to `6010c96e` in
  `artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{3,4,5,6}.py`. The production files lose only those functions.
- Default collection goes from 3895 to 3891 (the 35 existing collection errors are unchanged). The other 163 SP4G IDs
  keep their outcomes. SP4G-PIN1's git-history pin route is superseded; its record is on branch `sp4gpin`.

## 2026-12-21 — ENG9-A (orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md; Amendment A1 orders/ENG9A_A1_MA5_KILL_ROW.md), commit: 87dbcca16
- Frozen operands no longer receive gradients (ENG-FROZEN-ACCUM). `accumulate_grad` adds a gradient only when the edge
  from the running backward node was active at the forward and the operand still requires grad. A thread-local running
  node, set by `backward_impl` around each closure and restored after a nested checkpoint backward, makes the check once,
  centrally. Root seeding is unchanged (R-F1 = B, R-F2, R-F4).
- Grad mode is per calling thread (ENG-GRADMODE-GLOBAL): a thread-local replaces the process-wide atomic, every new
  thread starts with grad on, and the VJP-callback override stays on top. No Python API change (R-G1 to R-G4).
- `tests/test_eng8h_host_guard.py:755` flips its assertion (R-F3). Lean pass on `autograd.cpp` and `autograd.h`: comments
  removed, tokens identical with comments stripped.
- New tests: `test_eng9a_autograd_state.py` (26 stand-in rows, 7 GPU-lane rows) and `test_eng9a_verdict_import.py`.
- Measured (CPU, stand-in): GA1 19 of 19 and GA2 6 of 6 rows pass; GA7 6 of 6 mutants killed under A1-1 (mA5's registered
  row never reached the mutated line, so A1 moved its kill to a new row); both CPU lanes show 34 differences against base
  (7,089 to 7,123 IDs), all registered, 0 unexpected; clean export 96 passed, 10 skipped, 0 differences; GRAPA host
  proof: 338 of 338 parameters have `.grad` and 0 of 4 frozen operands do (base: 2 of 4). GPU lines were staged, not run.

## 2026-12-21 — ENG9-B (orders/ENG9B_ENGINE_BACKLOG_FIXES.md), commit: c89d32bf4
- `src/gemm_apa.cu`: the causal row0 bound is `row0 > full_lq - L` (same message), so a row0 near INT64_MAX is refused
  before any CUDA call; the query-chunk row0 is formed only on the causal path (`is_causal ? row0 + q0 : 0`). No
  in-range result changes (R-N1, R-N2 (a)). Requirement: zero known engine defects.
- `tests/test_int4_linear.py` replaced by tx3-f1's contract test (dequant bitwise against `RN16(RN32(s*q+z))`, a
  composition identity, a derived bound), with its pure-NumPy `tests/int4_reference.py`, both byte for byte (R-T1 (a)).
  `tensor_cuda/nn.py`: the stale GroupNorm reshape comment is removed, AST unchanged (R-G1).
- New tests: `test_eng9b_row0.py` (12 rows) and `test_eng9b_verdict_import.py`. The tc_signal part of the round is in
  `tc_signal/CHANGELOG.md`.
- Measured (CPU, stand-in): GB1 43 checks pass, the new build refuses row0 2^63-1 and 2^63-2 with 0 CUDA calls where
  base makes 26 calls; GB2 UBSan: base reports signed overflow at `gemm_apa.cu:678`, the new build runs clean; GB7 lane
  99: 3,445 IDs on base, 3,461 on the new build, 16 differences, all registered, 0 unexpected; GB5: merging SP4G-PIN2
  removes exactly the four a3 to a6 IDs and every other ID keeps its outcome; mutants mN1 to mN3 killed. GB3, GB4 (with
  mutant mT1) and GB8 are GPU-only and were staged, not run.

## 2026-12-21 — ENG9A-F1 (orders/ENG9A_F1_REV1_FIXES.md; Amendment A1 orders/ENG9A_F1_A1_CHECKPOINT_SNAPSHOT.md), commit: 06bb2a16f
- R-F5 (ENG9A-REV1-F01): "still requires grad at backward" means at the start of that backward call. `backward_impl`
  exposes the set of operands it found at entry through a thread-local, saved and restored around nested backward calls,
  and `accumulate_grad` tests membership in that set instead of the live flag. A `requires_grad` change during a running
  backward takes effect from the next backward call; no new refusal.
- A1: `checkpoint_py`'s replay inputs and accumulate condition (`bindings.cpp`) use the same query, `in_running_backward`
  (declared in `autograd.h`). Round 1 stopped at the R-F5 rail because checkpoint's closure read the live flag.
- R-F6 (F02): mirror row `checkpoint_input_frozen_then_unfrozen` added to `test_eng9a_autograd_state.py`, no existing
  assertion changed. R-F7 (F03): what-comments removed from `autograd.h` and the test docstring, parse identity checked.
- New tests: `test_eng9a_f1_snapshot.py` (6 host value, 6 stand-in, 6 GPU-lane rows), `test_eng9a_f1_verdict_import.py`.
- Measured (CPU, stand-in): GF1 12 of 12 CPU rows pass (9 fail on ENG9-A's build and on base); GF3 0 outcome changes over
  170 IDs; both CPU lanes 7,123 to 7,144 IDs, 21 differences, all registered, 0 unexpected; GF6 4 of 4 mutants killed;
  clean export 42 passed, 13 skipped, 0 differences. The mirror row was strengthened after the first runs (Deviation 2 of
  the report). 8 GPU lines staged, not run.

## 2026-12-21 — ENG9-C (orders/ENG9C_SAVED_REVISION_CHECK.md), commit: 5644b5df9
- ENG-SAVED-VERSION: each op closure that reads storage a caller can write declares it as a saved slot at `from_op`
  (`saved_input`, `saved_output`, `saved_aux`, each with a mask of the parents whose gradient reads it); `from_op` gains
  a defaulted `SavedSlots` argument. A slot records its `Storage::revision` at the forward, only when a reading parent is
  active at the forward (R-S1, R-S7, R-S10).
- `backward_impl` checks every slot of a node just before that node's closure runs, inside the R-HG5 transactional
  `try` (R-S9). A mismatch raises `RuntimeError`: `<op> backward: saved tensor <slot> was modified in place after the
  forward (revision <r0>, now <r1>)` (R-S2). Files: `autograd.h`, `autograd.cpp`, `ops.cpp` (42 `from_op` sites, 40 closures).
- Not covered: non-bumping writers (R-S3), leaf writes (R-S4), `nan_to_num` (R-S5), `attach_vjp` and `checkpoint`, which
  keep their own checks (R-S6). No closure arithmetic changed. New tests: `test_eng9c_saved_revision.py`,
  `test_eng9c_verdict_import.py` (121 new IDs).
- Measured (CPU, stand-in): GC1 71 of 71 refusal rows raise the ruled text with leaf `.grad` handles unchanged; GC3
  census 0 misses (base: 62 slot misses over 40 closures); both lanes 7,144 to 7,265 IDs, 121 differences, all
  registered, 0 unexpected; clean export 118 passed, 3 skipped, 0 differences; mutants mC1 to mC8: 7 killed, mC5
  equivalent (a revision only increases); GC9 host time median C/B 1.029 against a B/B null of 1.015, taken with the quiet
  gate not met. The report flags the APA reader sets (all three parents) as a judgment call. 10 GPU lines staged.

## 2026-12-21 — ENG9B-F1 (orders/ENG9B_F1_REV1_FIXES.md; Amendment A1 orders/ENG9B_F1_A1_AMENDMENT.md), commit: d95500a93
- R-B4, A1-1 (F04): the int4 CPU tests are ported byte for byte from tx3-f1: `tests/test_int4_reference_cpu.py`,
  `tests/int4_cases.py` and `artifacts/tx3_f1/INT4_CONTRACT.md`. Round 1 stopped at R-B4's rail because the test imports
  `int4_cases.py`, absent here (without it `ModuleNotFoundError`, with it 79 passed); A1 added it to the port set.
- New test: `tests/test_eng9b_f1_verdict_import.py`. No other `tensor_cuda` file changed; the product changes of the
  round (F01 to F03, F05) are in `tc_signal/CHANGELOG.md`.
- Measured (CPU): the new int4 CPU test passes standalone, 79 passed (GBF4).

## 2026-12-22 — ENG9C-F1 (orders/ENG9C_F1_REV1_FIXES.md), commit: 3d22ee1fe
- `apa_selective_train`'s saved slots name only the parents whose gradient term reads each storage, per backward variant
  (R-C1, ENG9C-REV1 F01): `input 2` (v) has readers {0, 1}; `output` has readers {0, 1} and is declared on variants `d`,
  `f`, `g1`, `g2` only. Writes that refused under ENG9-C and now complete: `v`, or the output, with only `v` active; the
  output under `b` or `f_pass_a`. A writer to `v` with `q` or `k` active still refuses.
- `from_op` reserves its slot vector before recording (R-C4, F03). Files: `ops.cpp` (two slot lists), `autograd.cpp` (one
  line), `tests/test_eng9c_saved_revision.py`; no closure body, capture list, signature or Python file changed.
- Tests: rows per APA variant and active set (14 must complete, 24 must refuse); 2 rows that change `requires_grad` after
  the forward (R-C3, F02); the variant refusal row builds with `f` (R-C2); an unreferenced row handler removed (R-C5, F04).
- Measured (CPU, stand-in): a kernel-source census gives the readers of all 7 variants (no variant's dV reads `vd` or
  `out`); GCF3 0 misses, 0 extra slots; both lanes 7,265 to 7,305 IDs, 40 differences, all registered, 0 unexpected;
  clean export 158 passed, 3 skipped, 0 differences; GCF6 10 of 10 mutants killed. 9 GPU lines staged, not run.

## 2026-12-25 — ENG10 (orders/ENG10_ENGINE_ROUND.md), commit: 351f1e4d6
- EB3 and EB4 read caller-stored key norms through the PF2-F1 sentinel (`isfinite(n) ? n : NaN`) at `eb3.cuh` bulk_copy
  and bulk_swap and `eb4.cuh` bulk_stats (R-E1; register EB-NORM-GUARD, ENG9 S0-B O1). A non-finite stored norm now
  makes every row that reads the key non-finite on every packed route, as APA-P1 clause 3 says (R-E2). Rows that do not
  read the key, and clean runs, stay bit for bit equal to the previous build (R-E3). No propagation change was needed:
  the refinement compare keeps the NaN score and the existing denominator handling carries it.
- `packed_append`, `packed_append_pitched` and `_session_append` bump the revision of codes and scales after a
  successful non-empty pack. The pitched path keeps its K and V accounting, and validation comes before the bumps
  (R-A1; APPEND-REVISION, ENG9-C R-S3). The `bindings.cpp` and `__init__.py` docstrings no longer list `packed_append`
  as a write the saved-revision check cannot see (R-A2, as amended by ruling R-A2').
- Clean-checkout test validity (R-C1 to R-C3): the two `test_bp_kernel_4` dry-run tests build their reference files
  under `tmp_path` from tracked CPU references. Source pins in `test_bp_kernel_3` and `test_bp_kernel_4` whose regions
  promoted rounds changed now compare the tracked campaign baselines (trace: `artifacts/eng10/D_PIN_TRACE.json`, no
  unpromoted change found). The ENG1 terrain test's no-write check takes per-file sha256 snapshots in place of
  `git status`.
- Measured: CPU per-ID compare against the previous build on 3,500 IDs, 0 unexpected. GPU: 453 of 453 poisoned-norm
  cases give the required rows, and mutants mE1 to mE4, mA1 to mA3 and mC2 were killed (receipts `00f6c2ab8`,
  `21eac8114`).

## 2026-12-26 — ENG10-F1 (orders/ENG10_F1_FIX_ROUND.md), commit: 745134a55
- The GPU step refuses a missing or invalid launcher ticket in one line, after the lease check and before any engine
  import (ENG10-REV1 F2). The E6 snapshot records symlinks as links, dangling ones included (REV1 F3). A single-ID
  suite run can complete (F4). The `test_dlpack.py` exit tests use the held callback (FIX7-EXIT-WINDOW). F1 suite
  export, eight staged GPU lines and their verdict added. No engine source change.

## 2026-12-26 — ENG10-F2 (orders/ENG10_F2_FIX_ROUND.md), commit: 5051eb663
- The GPU step refuses, in one line, a ticket from a launch that already reached or passed the lease, and any failed
  preflight (ENG10-REV2 F1). `test_dlpack.py` subprocess timeouts go from 60 to 120 s, above the 60 s hold limit
  (REV2 F2). The E6 snapshot records a symlinked root as a link (REV2 F3). The F1 and F2 verdicts record a malformed
  receipt as INVALID and compare a re-run with an existing verdict (REV2 F4). F2 suite export and eight staged GPU
  lines; they supersede the F1 plan. No engine source change.

## 2026-12-26 — ENG10-F3 (orders/ENG10_F3_FIX_ROUND.md), commit: f8e6cf65d
- The exit-wait diagnostic check in `test_dlpack.py` (admitted-release exit test) follows the documented schedule:
  first line due at 5.0 s, each later line at twice the printed time of the line before, each under 0.5 s late
  (ruling: the documented schedule is the specification, and the engine does not change). New `test_eng10f3_diag.py`
  feeds accepted and rejected line sequences to both checks. F3 suite export, eight staged GPU lines (540 to 600 s
  budgets, 520 s inner timeout) and the `f3` verdict; the F2 plan is superseded.

## 2026-12-26 — ENG10-F4 (orders/ENG10_F4_FIX_ROUND.md), commit: 333563221
- `test_dlpack.py` uses the same exact decimal comparison and the same count rule as `test_fix5_findings.py`. Here the
  rule also gives the expected `shutdown_diagnostics` (R-I1, R-I2, from ENG10-REV3 F1 and F2). `e6_snapshot` in
  `test_eng1.py` records the first symbolic link on the path from the outer root to the target and does not walk past it
  (R-I3, REV3 F3). New `test_eng10f4_rows.py` holds the boundary, count-rule and `f4` verdict rows. F4 suite export,
  eight staged GPU lines and the `f4` verdict; the F3 plan is superseded. Reviewed clean by ENG10-REV4 (`76ce29663`).

## 2026-12-26 — CARRY-I1 (orders/CARRY_I1_ARMS.md), commit: e62ecccde
- Opt-in `TC_APA_SP_CARRY` selector on public packed SP attention (`apa_packed.packed_attention`), read and checked
  after the `TC_APA_SP` gate on every call: `row` carries the refinement running maximum across the whole row in
  prefill and decode (decode backend `spq4_packed_r2_tq4_row`); `partition` resets it every 2,048 keys in both phases
  (prefill backend `spq_packed_prefill_tq4_partition`); unset, empty or `split` kept the shipped convention at this
  round (whole-row prefill, partitioned decode). Other values are refused before device work.
- `_spo2.packed_prefill` takes `carry="row"|"partition"` (keyword, default `"row"`); with `partition` the kernel resets
  only the bulk running maximum at each 2,048-key boundary (`packed_prefill.cuh`). Margin table, delta rule and output
  layout unchanged.
- Why: register row PX1-SP-CARRY. Under the shipped convention the refined set at the same absolute query depended on
  how a prompt was split into calls, because prefill and decode carried the maximum differently (CARRY-S0 survey,
  `165fa419c`). Both length-invariant arms were built so a sealed A/B could choose.
- Round 1 was RED on one item: the cached dense route ran with a set selector instead of refusing (fixed in
  CARRY-I1-F1). CPU rule oracle, four builds and 18 K3 cases passed.

## 2026-12-26 — CARRY-I1-F1 (orders/CARRY_I1_F1_DENSE_GUARD.md), commit: 475f88fb5
- Dense storage refuses `TC_APA_SP_CARRY` values other than unset, empty or `split` with `ValueError` before any
  native call: in `resolve_storage` when dense is chosen, and in `apa_selective_attention_sp` on dense `kq` (ruling
  R-F1; CARRY-I1 R-C1: a carry arm never runs on dense keys silently). Unset-selector dense and packed routes
  unchanged; raw natives, D1, the session and the EB entries out of scope (R-C5).
- GPU: 21 of 21 lines passed (receipts on the fork's carry-i1 branch, `8b1df890d`).

## 2026-12-28 — CARRY-PROM (orders/CARRY_PROM_DEFAULT.md), commit: 4b687ad7a
- Partition carry is the packed SP default: with `TC_APA_SP_CARRY` unset or empty, packed prefill and decode reset the
  running maximum every 2,048 keys (`apa_packed.py`, the fallback changes from `split` to `partition`). Explicit
  `split` gives the previous packed behaviour; explicit `row` and `partition` and the dense rule are unchanged. No
  kernel, binding, margin, table or signature change.
- Why: CARRY-AB2 sealed outcome C (fork branch carry-ab, `fb7e4a75e`): partition clears the quality bar in all four
  cells (KL 1.23, 1.18, 1.02 and 1.00 times the flash noise floor; bar 1.5; the old convention scored 1.75 in one
  cell) and the speed bar in all 12 timed cells (upper 95% bound of C/A at most 1.046; bar 1.05). Output is the same
  whether a prompt is split or not.
- Tests that pinned the old default above 2,048 keys now name `split` or compare with the partition reference
  (`test_carry_i1_dispatch.py`, `test_apa_p1d_policy.py`); new `test_carry_prom_default.py`. docs/APA.md states the
  default and the explicit values. Existing suites: 3,651 IDs, 0 outcome differences against production `0b9486150`.

## 2026-12-29 — CARRY-PROM-F1 (orders/CARRY_PROM_F1_FIX.md), commit: e839cea10
- `packed_ineligible_reason` only reports; the dense carry check runs where dense storage is chosen (explicit dense or
  the dense fallback), so an explicit packed request on ineligible keys gets its ineligibility error (CARRY-PROM-REV1
  F01, ruling R-F1).
- The dense path checks `TC_APA_SP` first, then the dense carry, then the packed-table mismatch, then its existing
  validation, as the packed path does (REV1 F02, R-F2). The `packed_prefill.cuh` header states the caller-chosen carry
  (REV1 F03, comment only). New `test_carry_prom_f1.py` (14 cases, 7 failed on the pre-fix code). Reviewed clean by
  CARRY-PROM-REV2 (`b4f3336fc`).
- GPU (lead, module `4a839892`, receipts `85c2ac0b3`): 228 of 228 identity cases with the default route equal to
  explicit partition (684 comparisons, 0 differences); APA_DS1 105/105; APA_P1_PF2 199 passed, 6 skipped by design;
  ENG10 parity suites at ENG10's counts.

## 2026-12-30 — ENG-DNPF1 (orders/ENG_DNPF1.md), commit: 610ef55ba
- New inference-only op `gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state)` -> `(out, new_state)`: the gated
  delta recurrence over a whole prompt in one launch, token after token, with the state kept in registers. It shares
  its per-token routine with `gated_delta_step`, so its outputs and final state are bit for bit those of the chained
  single steps. Shapes: `q`, `k` (B, L, Hk, Dk); `v` (B, L, H, Dv); `a`, `b` (B, L, H); `A_neg`, `dt_bias` H elements;
  `state` (B, H, Dk, Dv). fp32, CUDA only, no gradient. `gated_delta_step`'s machine code is unchanged.
- `_norm_ppf` in `quant.py` is memoized (same bits, repeated APA percentile calls stop recomputing).
- Why: TALK-PROF1 (`0c61ec669`) named GRM's per-token Python loop over this recurrence as the largest share of the
  talk's first-word time (about ten engine calls per token per DeltaNet layer). No default or signature changes;
  callers opt in.
- Tests: `dnpf1_reference.py`, `test_dnpf1_prefill.py`. Existing suites: 7,501 IDs, 0 outcome differences against
  production `bc259f73`.

## 2026-12-30 — ENG-DNPF1-F3 (orders/ENG_DNPF1_F3.md), commit: a2450da45
- Fixes from the blind review ENG-DNPF1-REV1 (`950a933c4`): both gated-delta entry points refuse operands on different
  CUDA devices before any allocation, naming the operands (F1); the prefill's shape refusals name the operand and give
  the actual and expected shapes (F2); the op's shapes are in its docstring and the prior-art citations are resolved
  (F3); the `_norm_ppf` memo lock is replaced in a forked child, so the memo's lock is fork-safe (F4).
- Tests: `test_dnpf1f3_refusals.py`. Existing suites: 7,655 IDs, 0 outcome differences.

## 2026-12-30 — ENG-DNPF1-F4 (orders/ENG_DNPF1_F4.md), commit: 62ac17329
- The device check compares indices among CUDA operands only, so a call that mixes host and CUDA operands keeps ENG8-H's
  uniform host-storage refusal message, and a CUDA index mismatch keeps the F3 message. The rebuilt module `fc0970e9`
  equals build E bit for bit on 78 identity rows.
- Reviewed by ENG-DNPF1-REV2 (`45041f3e2`): F1 to F4 fixed as ruled, 0 blocking, 0 minor, 1 nit (four limit refusals
  do not give the actual value; closed under the one-fix rule for nits).
- GPU (lead runs on module `fc0970e9`): bit for bit equal to chained steps (P13, G1, G5 at batch 3 and 10), step
  equal to production's build, refusals and messages (G3, G4); 4B layer at 207 tokens 1.03 ms against 36.3 ms for
  chained steps and 215 ms for the composed loop. In the talk (GRM's port, 4B, 29 turns): first word 1.13 -> 0.24 s.

## 2026-12-30 — ENG-GDNC-D1 and D1-F1 (orders/ENG_GDNC_D1.md, ENG_GDNC_D1_F1.md), commits: e8cb5a803, 83218b06c
- Tests only: `tests/gdnc_reference.py`, a float64 rule for the gated delta recurrence with its token-by-token oracle
  and the chunked gated WY form, forward and analytic backward; `tests/test_gdnc_reference.py` checks the chunked
  form against the oracle and against finite differences. The design is `artifacts/gdnc_d1_f1/DESIGN.md`.
- Why: the DeltaNet layers of GRM's 0.8B and 4B could not be trained on the engine (a per-token graph keeps every
  token's state, 87.9 GiB per row at 1,000 tokens on the 0.8B, ARMA-CENSUS1); a chunked training op needed a checked
  rule first.

## 2026-12-31 — ENG-GDNC-M0 (orders/ENG_GDNC_M0.md, F1, F2), commit: 6305dc4a0
- New `memory_stats()` -> dict of device free and total bytes and the default pool's used and reserved bytes, current
  and high; `reset_memory_high()` resets the pool's two high marks. Both synchronize first and raise a `RuntimeError`
  naming the function and the CUDA call on any error. No allocator or default change.
- Why: the design's rule was to measure training memory on the card before writing the backward kernel, and the
  engine could not read high-water marks.
- Test: `test_gdnc_m0_memory_stats.py` (no-device refusals). Reviewed blind in ENG-GDNC-M0-REV1 (`22d1e9f5f`): readings
  correct; one blocking finding (the error slot), fixed in ENG-GDNC-M0-F3.

## 2026-12-31 — ENG-GDNC-B1 (orders/ENG_GDNC_B1.md), commit: d47487abb
- New training op `gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)` -> `out`: the gated delta recurrence from a
  zero state in chunks of 128 tokens (64 in a comparison build) in the gated WY form, fp32. Under grad it records one
  node through `attach_vjp` that saves the seven raw operands and one entry state per chunk, and its analytic backward
  returns gradients for q, k, v, a and b. A_neg and dt_bias are refused if they require grad. Shapes as
  `gated_delta_prefill`, with no state operand. Refusals before any launch for dtype, host storage, mixed devices,
  ranks, extents, L = 0, H not a multiple of Hk, Dk or Dv above 256, B or H above 65,535.
- Why: GRM's ranked list line 8, tuning on our engine; GRM's trained operands are q, k, v, a and b, every row starting
  from a zero state (GRM mail 20261230-022929). `gated_delta_step` and `gated_delta_prefill` are unchanged.
- Test: `test_gdnc_b1_refusals.py`.

## 2026-12-31 — ENG-GDNC-B1-F1 (orders/ENG_GDNC_B1_F1.md), commit: 530e8b440
- `test_eng8h_host_guard.py`: the source launch-count pin moves from 201 to 216, after an independent census of the
  15 guarded launches the op adds.

## 2026-12-31 — ENG-GDNC-B1-F2 (orders/ENG_GDNC_B1_F2.md), commit: 1b334cb15
- Fixes from the blind review ENG-GDNC-B1-REV1 (`fe5821242`). Each in-chunk log-decay is now a sum over the tokens
  between the pair, accumulated in fp64 from the fp32 gates and rounded once, instead of a difference of one fp32
  prefix per chunk; after a strongly forgetting token the prefix had rounded later decays away (review rows: output
  error 1.3e-3 to 3.3e-1, against about 7e-7 for the token recurrence). The frozen check on A_neg and dt_bias runs at
  the forward only; the backward uses the slots recorded at the forward. The success path calls the device guard's
  `restore()`. The sigmoid derivative uses `1 / (1 + exp(b))` in place of `1 - beta`.
- Test: `test_gdnc_b1f2_guard.py` (source check of the restore).

## 2026-12-31 — ENG-GDNC-B1-F3 (orders/ENG_GDNC_B1_F3.md), commit: 087d9e131
- Fixes from the confirm review ENG-GDNC-B1-REV2 (`bcc2727fa`). The op's scratch is released while the operands'
  device is current, before the caller's device is restored (with pooling and two GPUs the free could land on the
  wrong device's stream). The gate adjoint's row-minus-column sums, tail sums, terminal state dot and reverse running
  sum accumulate in fp64 from fp32 pair terms; in fp32 they left a residue that a strongly forgetting token's large
  gate factor multiplied (da up to 3.3e-3 against a 2e-3 limit).
- Reviewed by ENG-GDNC-B1-REV3 (`154971dc1`): 0 blocking, 0 minor, 0 nits. Known limit, written into the design: with
  near-parallel keys da reaches about 2e-4 of the G1 metric, inside its 2e-3 limit.
- Test: `test_gdnc_b1f3_scratch.py` (source check of the scope).
- GPU (lead runs on module `93e3d27c`): 714 accuracy rows at both chunk lengths, strong gates included, worst error
  0.0038 of the limit for the output and at most 0.0011 for any gradient; retained bytes exactly the entry states plus
  the output; autograd and the existing ops bit for bit; all eight planted faults caught. One real LoRA rank-16 step
  with layer replay on GRM's 4-bit packages (ENG-GDNC-T1): the 0.8B at 2,400 tokens 4.9 GB on the card and 2.08 s a
  step, the 4B 11.6 GB and 7.37 s; every adapter's gradient live.

## 2026-12-31 — ENG-GDNC-M0-F3 (orders/ENG_GDNC_M0_F3.md), commit: e91761d3c
- `memory_stats()` and `reset_memory_high()` check every CUDA call through `check_cuda_status`, which builds the
  report, consumes the thread's last-error slot, then throws (ENG8-A R-A2); before, a failed readout call left its error
  in the slot for the next unrelated engine call to report (review ENG-GDNC-M0-REV1 F01). Messages keep the prefix
  `<function>: <CUDA call>` and continue `failed: <error name>: <text>`. The counters' citation is the CUDA Programming
  Guide, section 4.3.4.3 (F02), as NVIDIA publishes it for CUDA 12 and read on 2026-12-31 (M0-REV2B's nit: the code
  comment names no guide version or year; recorded here instead of a code change).
- Test: `test_gdnc_m0f3_slot.py`, one stand-in row per CUDA call of the two functions and a device check of the pool
  counters around 64 MiB allocations. Device code is unchanged from module `93e3d27c` (855 functions, 0 SASS
  differences); the chunked op is bit for bit equal on E3 and E4 (`f8a1c3821`).
- Module installed with this promotion: E4, `ef8f53f9`.
