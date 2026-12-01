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
