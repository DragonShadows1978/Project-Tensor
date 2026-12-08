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
