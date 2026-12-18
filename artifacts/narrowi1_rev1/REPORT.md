# NARROW-I1-REV1B — RED under the unconditional-refusal ruling

Build E bypassed the M and N checks for int4 with K=0. All 32 original narrowing sites are guarded on paths that reach a cast. The five BLOCKING findings below are inherited from the baseline. The diff adds a second use of the unchecked scalar sort axis. The test issues limit the conclusions available from the catalogue and G5.

Review of dcd58c9fd → a05dcfefe, 2026-12-14 dispatch. Evidence classes are source reasoning, host arithmetic and small CPU probes. Machine-readable findings are in [findings.json](findings.json).

| Severity | ID | File and line | Finding |
|---|---|---|---|
| BLOCKING | B1 | bindings.cpp:2055 | Scalar sort and blend index an empty shape (inherited). |
| BLOCKING | B2 | kernels.cu:2132 | Gather can overflow its search midpoint (inherited). |
| BLOCKING | B3 | kernels.cu:4403 | Both blend kernels can overflow column indices (inherited). |
| BLOCKING | B4 | kernels.cu:4800 | Int4 and intn tile counters can overflow (inherited). |
| BLOCKING | B5 | kernels.cu:4497 | Equal shapes still permit a wrong-width rank read (inherited). |
| MAJOR | M1 | kernels.cu:4894 | Int4 skips unconditional M and N refusals at K=0. |
| MINOR | T1 | narrowi1_models.py:181 | The model can pass a disabled or ineffective guard. |
| MINOR | T2 | narrowi1_models.py:143 | All five modeled D8d inputs fail divisibility first. |
| MINOR | T3 | narrowi1_models.py:139 | The D8a prediction ignores the CUDA grid limit. |
| MINOR | T4 | narrowi1_rows.py:51 | The row catalogue misses R-6(b) device mismatches. |
| NIT | N1 | narrowi1_rows.py:245 | Cached scalar rows omit 544 input bytes. |

## Answers

1. All 32 original sites have the right inclusive guard before the cast and output. The RuntimeErrors name the entry, operand and value (kernels.cu:103–106, bindings.cpp:79–84). M1 bypasses the casts entirely.
2. No new range check rejects an in-range operand, widens it or clamps it. G before K and intn bytes before K preserve all bounds (kernels.cu:4897–4901,5354–5358,5604–5607).
3. Both R-6 checks precede allocation and device work. Blend compares shapes. Gather checks both dtypes, both device types and indices, and codebook length (kernels.cu:4471–4472,2141–2155).
4. No further lossy integer argument conversion was found at the reviewed scale. Grid casts still rely on memory limits, and the old blend row checks follow allocation (kernels.cu:686,4483–4489,4644–4647).
5. No break was evident for the listed model inputs. GPT-OSS forwards a configurable window, so 2147483648 would now raise even for tiny tensors (gpt_oss20b_tc.py:482,492–494). No such configuration was observed.
6. Keep unconditional refusal for the designated operands. It gives callers one range contract across empty and nonempty batches. Move int4 M and N checks before the zero-fill return (kernels.cu:4894). P1 confirmed both bypasses.
7. The 95 row labels match their calls, and the expected refusal strings match source. P3 confirmed 39 refusals and 15 next checks. Paired rows use the same entry, sometimes different branches. The expert row lacks its own maximum partner. G5 can pass ineffective checks (narrowi1_rows.py:147–156,185–216 and narrowi1_models.py:163–189).
8. I found no newly introduced wrong result, abort, out-of-range access or late refusal. B1–B5 are inherited hazards. P1 confirmed scalar construction. The unsafe accesses are source findings, with host arithmetic in P4. No GPU execution was attempted.

## Evidence for findings

### B1 · BLOCKING · tensor_cuda/src/bindings.cpp:2055

_C.empty([], 'float16', 'cpu').sort() evaluates shape().back() before check_int_arg. Two such scalars passed to apa_blend_softmax pass shape equality, then read bulk.shape[-1].

P1 confirms shape (). core.h:47 uses std::vector. bindings.cpp:1314-1325 permits rank zero. The new :2055 repeats the invalid access at :2056 (base :2046). kernels.cu:4471-4474 has the parallel case. Both are out of range before any device work. No crash was induced.

### B2 · BLOCKING · tensor_cuda/src/kernels.cu:2132

Use contiguous fp16 CUDA rotated=[1], 1610612736 zero boundaries and 1610612737 codebook elements. First comparison advances lo to 805306369, hi stays 1610612736.

kernels.cu:2141-2157 accepts the same-device, same-type 6 GiB tables plus one half. At :2132 the second sum is 2415919105. Signed overflow is undefined. With 32-bit wrap and arithmetic shift the next index is -939524096 (P4). :678 reads at that offset.

### B3 · BLOCKING · tensor_cuda/src/kernels.cu:4403

Use fp16 bulk=rank [1,2147483647] or [1,1,1,2147483647] with one fp16 sink, Lq=1, row0=0, window=1. Use a device with room for the output.

kernels.cu:4394-4404,4529-4539 give hi=2147483647 and lo=2147483646. Thread 2 forms 2147483648 immediately. With signed wrap a negative j passes j<hi and indexes before the row. The unbounded loops at :4407,4543 also step from 2147483392 by 256 (P4). Signed overflow is undefined.

### B4 · BLOCKING · tensor_cuda/src/kernels.cu:4800

Use M=N=1, fp16 x, empty zeros, one fp16 scale and group_size=K. Int4 K=2147483646 uses packed [1,1073741823]. Intn K=2147483647, bits=2 uses [1,536870912].

kernels.cu:4790,4800-4813,4910,4945 and :5280-5290,5370-5372,5398. Neither uses GEMV. Last k0=2147483632, then +16 exceeds signed int (P4). With wrap the negative kx and kw pass the upper bounds and index before row zero. MXFP4 K is a multiple of 32 so its final increment fits. This is signed arithmetic UB, not a cast miss.

### B5 · BLOCKING · tensor_cuda/src/kernels.cu:4497

Use CUDA bulk fp32 [[1,1]], rank fp16 [[2,3]], zthr=0 and default bounds. Both scores meet the threshold. Reading rank[1] as fp32 starts at byte 4 of a four-byte tensor.

bindings.cpp:2656-2663 passes both tensors directly. kernels.cu:4471 tests shape alone. :4494-4503 chooses T from bulk and treats rank as T. :4422-4423,4435-4438 select rank. Compare sink's dtype guard at :4635. R-6(a) required shape only.

### M1 · MAJOR · tensor_cuda/src/kernels.cu:4894

Call int4_linear_fused with x=[M,0] fp16, packed=[N,0] uint8, scales=[N,0] fp16, empty zeros and group_size=1. Try (M,N)=(0,2147483648) and the reverse.

P1 returned (0, 2147483648) and (2147483648, 0). kernels.cu:4711-4747 accepts these inputs and :4894 returns via matmul.cu:73-76 before :4897-4898. With a positive other extent :74 allocates and :79 can zero device memory. This violates the later ruling for D6a/b operands. This branch does no narrowing.

### T1 · MINOR · scripts/narrowi1_models.py:181

In memory only, replace the D8d checked value with 0, or put if (false) before the D2 S check. Both models still report i_pass=True.

P4. scripts/narrowi1_models.py:46-60 matches text, :174-186 accepts any earlier or later refusal for changed values. K catches every oversized byte sample. test_narrow_i1_models.py:27-32 never requires the target check to fire. Other refusal tests may detect these changes.

### T2 · MINOR · scripts/narrowi1_models.py:143

The model constructs K from bytes with group_size=4. The five K values have remainders 1,3,2,1,2. None reaches the bytes guard in the real entry.

P4 and kernels.cu:5176-5178,5347-5357. scripts/narrowi1_models.py:68-81 does not use bytes or a packed stride. The actual catalogue at narrowi1_rows.py:165-174 uses divisible K and reaches the intended checks (P3 with zero rows, P6 arithmetic).

### T3 · MINOR · scripts/narrowi1_models.py:139

D8a has M=2147483648, K=N=1. The tile launch requests grid.y=134217728. The model predicts an unwritten output as though the kernel could run.

DEFECTS.json:352-381, kernels.cu:2550,4790,5393-5405. The hardware limit is 65535. The base checks the ceiling against INT_MAX only. Expect an invalid launch, not evidence of a successful return with unwritten rows. Same issue for D6a and D10a. No GPU verdict inspected.

### T4 · MINOR · scripts/narrowi1_rows.py:51

Removing either device comparison at kernels.cu:2145-2146 leaves every gather row here unchanged. All three arguments are always made by the same CPU factory.

narrowi1_rows.py:3-5,51-72 covers codebook length and both dtype mismatches. The implementation order:71-75 asks for one row per refusal. No claim about excluded or staged tests.

### N1 · NIT · scripts/narrowi1_rows.py:245

Every gsac row builds 512 uint8 codes and eight fp32 scales besides q, k and v. The shapes returned to row() omit both cache tensors.

narrowi1_rows.py:45-47,238-245. P6 measured 3616 input bytes by shape versus 3072 listed for each of ten rows. No effect on the refusal itself.

For B1, autograd.h:79 returns the underlying vector directly. The B2 table sizes together exceed 6 GiB by two bytes. P4 gives examples of 32-bit arithmetic under wrap. C++ signed overflow does not guarantee a particular wrap result. None of B1–B5 was executed to failure.

## Q1. Site evidence

Source review and P6. DEFECTS.json groups 32 sites into 21 records. Each base ID and class matched the E census, and all 32 E site texts matched this worktree. Of 528 sites, 408 stayed guarded and 88 stayed harmless. The remaining 32 changed from reachable to guarded. No other status change. I used the final census in census_E_final because the path directly under narrowi1 was absent. The permitted product diff was +59/−1. A read-only diff against a05dcfefe for both product files, both catalogue/model scripts and the permitted test was empty.

K denotes tensor_cuda/src/kernels.cu and B denotes tensor_cuda/src/bindings.cpp. Each row below passes the pre-cast, pre-output, bound and diagnostic checks for the producing path. The last column gives the output construction line or the first engine handoff for a binding. E column positions distinguish arguments on one line. All extents use [0, 2147483647]. Each D12 argument uses [−2147483648, 2147483647]. A prior invalid operand may win. No GPU counters were used.

| ID | Entry and checked operand | Base line:column | E guard | E cast line:column | Output or handoff |
|---|---|---|---|---|---|
| D1 | apa_quantize_gather boundaries.numel() | K2141:12 | K2150 | K2157:12 | K2155 |
| D2 | apa_blend_softmax S bounded | K4478:46 | K4482 | K4498:46 | K4483 |
| D2 | apa_blend_softmax S legacy | K4483:46 | K4482 | K4503:46 | K4483 |
| D3 | apa_blend_softmax_sink S bounded | K4634:29 | K4643 | K4656:29 | K4644 |
| D3 | apa_blend_softmax_sink S legacy | K4639:29 | K4643 | K4661:29 | K4644 |
| D4 | int4_linear_fused G | K4874:11 | K4899 | K4901:11 | K4902 |
| D5 | int4_linear_fused N GEMV | K4902:46 | K4898 | K4929:46 | K4902 |
| D6a | int4_linear_fused M | K4922:42 | K4897 | K4949:42 | K4902 |
| D6b | int4_linear_fused N | K4922:50 | K4898 | K4949:50 | K4902 |
| D6c | int4_linear_fused K | K4922:58 | K4900 | K4949:58 | K4902 |
| D7 | intn_linear_fused N GEMV | K5349:46 | K5355 | K5382:46 | K5362 |
| D8a | intn_linear_fused M | K5369:42 | K5354 | K5402:42 | K5362 |
| D8b | intn_linear_fused N | K5369:50 | K5355 | K5402:50 | K5362 |
| D8c | intn_linear_fused K | K5369:58 | K5358 | K5402:58 | K5362 |
| D8d | intn_linear_fused bytes | K5369:66 | K5357 | K5402:66 | K5362 |
| D8e | intn_linear_fused G | K5370:27 | K5356 | K5403:27 | K5362 |
| D9 | both mxfp4 entries N GEMV | K5599:46 | K5605 | K5637:46 | K5617 |
| D10a | both mxfp4 entries M | K5619:42 | K5604 | K5657:42 | K5617 |
| D10b | both mxfp4 entries N | K5619:50 | K5605 | K5657:50 | K5617 |
| D10c | both mxfp4 entries K | K5619:58 | K5607 | K5657:58 | K5617 |
| D10d | both mxfp4 entries G | K5619:66 | K5606 | K5657:66 | K5617 |
| D11 | Tensor.sort t.shape[-1] | B2046:46 | B2055 | B2056:46 | B2056 |
| D12 | apa_gemm_selective_attention Lq | B2540:24 | B2547 | B2552:24 | B2550 |
| D12 | apa_gemm_selective_attention window | B2540:39 | B2548 | B2552:39 | B2550 |
| D12 | apa_gemm_selective_attention_cached Lq | B2552:24 | B2561 | B2566:24 | B2564 |
| D12 | apa_gemm_selective_attention_cached window | B2552:39 | B2562 | B2566:39 | B2564 |
| D12 | apa_gemm_selective_debug Lq | B2574:9 | B2586 | B2590:9 | B2588 |
| D12 | apa_gemm_selective_debug window | B2574:24 | B2587 | B2590:24 | B2588 |
| D12 | apa_blend_softmax Lq | B2644:47 | B2658 | B2662:47 | B2660 |
| D12 | apa_blend_softmax window | B2644:62 | B2659 | B2662:62 | B2660 |
| D12 | apa_blend_softmax_sink Lq | B2653:49 | B2669 | B2673:49 | B2672 |
| D12 | apa_blend_softmax_sink window | B2653:64 | B2670 | B2673:64 | B2672 |

K103–106 and B79–84 format the actual operand label and decimal value. K5663–5691 passes the public MXFP4 name through the common launcher. B2056 passes the already checked extent to ops.cpp:1255–1257 and K6275–6276 allocates the two sort outputs. B2544–2590 and B2656–2673 keep row0 as int64. The scalar guarantee concerns int64 arguments that bind successfully. Python integers outside int64 may fail conversion before these checks. R-7 specifies RuntimeError. The entry/operand/value requirement for narrowing is R-1. The separate R-6(a) message names the mismatch without printing the shapes.

## Q2–4. Bounds, ordering and remaining conversions

- K4711–4747 validates positive group size, even K from the packed width, divisibility and scale shape. K5150–5198 restricts intn to two or three bits, positive K and group size, divisible K and checked int64 byte arithmetic. For valid K, G ≤ K and ceil(3K/8) ≤ K. A large G or byte count can change which error appears first. Both G and bytes can fit while K fails. K5601–5608 checks 32G in int64, then M,N,G,K before matching x. This changes the first error on malformed inputs such as D10d. P3 and P5 isolate those bounds with zero elements. No new limit on the codebook count itself. At INT_MAX boundaries the codebook needs 2147483648 entries, permissible under R-1 despite the draft suggestion at docs/NARROW_S0_SURVEY.md:280.
- B2363–2364 and B2656–2663 forward tensors without device operations. K2141–2154 checks metadata and counts, using codebook.numel() ≤ boundaries.numel() for the bad case. K61–63 formats device metadata locally. K4471 compares full vectors even at equal numel. K4633–4641 already checks sink ranks, dtypes and shapes. No new refusal follows CUDA work. Checks compare recorded devices, with no claim about physical allocation provenance. K671–673 only computes a pointer for the MXFP4 callers. ops.cpp:918–924,959–986 constructs autograd results after the checked forward calls.
- K4487–4503 excludes empty bulk and bounds rows. For positive rows, Lchunk divides rows or is 1 for a vector. K4645–4661 bounds the positive product B·H·L, hence H and L. K632–661 bounds nonzero factors even next to zero. With S=1 and 2147483648 rows the inherited row checks can raise after output allocation in either variant. These were already guarded sites, outside F1's new S checks. The sink keeps its existing empty exception at K4646. K4395–4398,4530–4533 bound hi to [0,S] before casting and only subtract positive window. Extreme row0 addition can itself overflow int64, a different operation outside the conversion census.
- K4912–4949,5366–5403,5622–5657 form grid ceilings in int64 from checked M and N. The GEMV shared-memory cap of 96 KiB implies K ≤ 49152, bounding G and bytes too. The grid-y hardware limit is a separate constraint (T3). K5682–5684 uses checked int64 expert offsets. B1323 and core.h:129 convert rank, bounded at eight for the public empty factory (B1316–1319). K686 is still an unchecked grid conversion for K2160 and K6281. The first excessive count is 549755813633 elements or outer rows. No such case fits the surveyed hardware. This is a physical assumption in S0:134.
- gemm_apa.cu:74–120 bounds the positive dimensions, full query length, padded stride and rows·S. The query and key row counts at :152–153 are bounded by rows and rows·S respectively, since KVH ≤ H and L ≥ 1. :252–254,338–341 bound window endpoints. :350–366,382–389 bound compact indices. :34,581–600 bound chunk size and capacity. :705,716,779 use score counts. :656,736 also rely on physical memory for q/output copy grids. No new scalar narrowing via the cached or debug path. The floating scale and threshold casts remain outside this integer review.

## Q5–6. Caller census and policy

Evidence is static call-site inspection. No model jobs ran. The S0 statement at survey:240 that GRM has zero calls is stale for the named checkout.

| Caller | Operands and compatibility |
|---|---|
| tensor_cuda/tensor_cuda/__init__.py:1104–1109,1150–1154,1166–1182 | int4, intn, MXFP4 and expert wrappers forward their tensors, bits, K, group size and expert index directly to B2372–2390. |
| __init__.py:1269–1299,1322–1329,1342–1375 | GEMM attention picks B2544 or B2557 according to cache presence. Debug uses B2583. Both blends forward Lq,row0,window to B2656,2666. Python int conversion does not impose int32. |
| quant.py:30–45,69–80,119–126 | Float32 rotation, adjacent boundaries and same-device tables. Direct B2363 call. Its two sorts are NumPy. No package Tensor.sort caller found. Tensor is exported at __init__.py:24. |
| GRM mistral7b_tc.py:134–143,264–300 | Fused int4/intn select by bits and row count. At :283 both scores reshape to [B,H,bl,S]. At :298 both multiply the same query chunk by corresponding keys. Lq=L or 0, window=0. Matching caches satisfy the new shape check. |
| GRM gpt_oss20b_tc.py:441–494,1017–1044 | Repeated keys and identical mask give matching score shapes. Sink gets L or 0 and int(sliding_window) or 0. Resident experts at :1020,1027 and selected weights at :1042,1044 use matching packed group axes. A caller supplying a huge window can trigger R-2 even with causal=False. |
| GRM qwen38_tc.py:1336–1354 | Diagnostic intn call has M=1, bits=3 and (N,K) in {(6144,5120),(5120,17408),(248320,5120)}. No limit hit. |
| GRM gemma4_tc.py:129–130,591–592,676–678 | Fused int4 projection, uncached GEMM decode with defaults and causal GEMM prefill with Lq=S_all, row0=position_offset and window=0. |
| GRAPA grapa/codebooks.py:58–64,71–83 | Float32 construction and rotation, matching default device, per-head 2^bits−1 boundaries and 2^bits levels. The table count fits for bits ≤ 31. No mismatch in the displayed path. |

No inspected normal call depends on an oversized empty result. Open-ended wrappers cannot establish compatibility for every conceivable argument. For example, passing two [0,2147483648] tensors to blend used to return empty at base K4463 and its empty branch. P1 now raises. Keep that explicit policy and apply M1 before K4894, leaving valid zero-fill behavior intact. No product edit here.

## Q7. Catalogue and model evidence

P6 checked dispatch labels and input metadata only. P3 used the pinned module for all small refusals and small accepts having a specified later check. The other 41 rows were read, without inferring runtime counters or allocator behavior. The shared string constructors at narrowi1_rows.py:24–29 match K103–106 and B79–84. The CPU row specification at :7–10 allows a later error when next_prefix is None. That cannot establish successful computation.

| narrowi1_rows.py | Evidence by group |
|---|---|
| 51–72 | D1 varies nb with nc=nb+1. R6b uses 3/3 versus 3/4 and mismatches each table dtype independently. Strings agree with K2141–2154. See T4. |
| 76–102 | D2/D3 use matching rank and S, plus H=1 and one sink for D3. R6a compares [2,4] to [2,3] and [8]. Both raise K4472. |
| 105–134 | D6a/b vary M/N, D6c uses the largest even K=2147483646. D4 G=INT_MAX proceeds to the K refusal at 4294967294. D5 shares the D6b N guard, with different GEMV eligibility. D5 inputs alone total 12884901904 bytes, 16 above 12 GiB. |
| 137–174 | D7 and D8b share the N check. D8b_pair_max uses M=1 versus 2 for D8b, switching branch eligibility. D8a/c/e isolate M/K/G. For D8d the three K values divide exactly. K=5726623058 reaches K refusal after bytes=INT_MAX. K=5726623061 gives 2147483648 bytes. The survey's 5726623062 gives 2147483649, correcting DEFECTS.json:468. |
| 177–216 | D10a/b use zero groups and reach the zero-group error at the maximum. D10c uses K=2147483616 versus 2147483648. D10d has x width 1 inconsistent with 32G but the G and K checks precede that mismatch. P5 also used matching widths. D9_expert uses G=0 and only the over side, sharing the launcher with plain D10b. P3 separately paired expert N. These are guard witnesses, not GEMV or tile executions. |
| 219–232 | D11 calls the same method with uint8 over and float16 at max. K6275–6277 would allocate values and int64 indices before launch. Including the input, the max row needs 25769803764 logical bytes. A later allocation failure would not prove launch. P1 used zero outer rows. |
| 235–269 | All five D12 tags vary Lq and window independently over 4294967301, both signed endpoints and both adjacent failures. The cached path passes both extra tensors. GSA next errors come from gemm_apa.cu:82–85,628–629,771–772 before causal validation. A CPU pass at INT_MAX does not imply valid causal geometry. |

G5 is sensitive to a deleted label and the shared bound text, but its regex does not prove reachability or that the helper throws. P4 shows two false passes. D4, D8e and D10d in narrowi1_models.py:132,145,151 couple G to K. The K effect wins at :75–80, so these samples do not demonstrate a G-only wrong index. D4 includes impossible odd K. D10c skips three samples including INT_MAX (:149,171–173), contrary to the catalogue note at :189. The largest representable K is tested by the pair. test_narrow_i1_models.py:35–38 accepts provisional when the verdict file is absent. If present, :192–201 of the model requires B_effect equality. No device comparison is claimed.

## Q8. Disposition

The product changes check metadata and leave accepted kernel implementations intact. B1–B5 are safety findings on existing paths under the supplied severity definition. They should be tracked separately from this patch's M1 and test issues. The new sort line itself must have a last axis before evaluating back(). Require valid rank and compatible blend metadata before indexing. Preserve R-1 at the high end when addressing midpoint and loop arithmetic. For tests, require a reachable witness for the named operand, distinguish illegal launch geometry from a completed kernel, and cover both table devices. No evidence here supports promotion or a full-engine safety claim.

## Review record and limitations

The supplied order was the registration. I read the mirror and mechanism first. I restricted the read-only comparison to the two product files and test_narrow_i1_models.py to honor L74. I used narrowi1_rows.py for the refusal catalogue. No excluded file was opened. Before P1 the L58 search used the following scope, excluding prohibited paths and Python caches. The grep exited 0 with 43 matches in 19 test files, zero in the package. There were no matches in either permitted script. No matching file was imported.

```sh
command grep -rn --exclude-dir=support --exclude=test_narrow_i1_refusals.py --exclude-dir=__pycache__ "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests
command grep -n CUDA_VISIBLE_DEVICES scripts/narrowi1_{rows,models}.py
```

Source and receipt reads ran under TMPDIR=/tmp/narrowi1rev1_scratch timeout 120s nice -n 19 bash -c. The module hash matched the order. P2 failed importing NumPy with isolated Python. P3 retained safe path mode and disabled inherited PYTHONPATH. No builds, suites, GPU work, staged lines, large allocations, instrumentation, timing, other-entry review or promotion. R-8 is lead-run. No suite, counter or device result is inferred. No writes besides this report and findings.json, no deletions and no scratch to reclaim. No implementation or changelog change.

## Probe commands and exits

All commands used `TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19`. The report records each stdin body and output verbatim.

| Probe | Command after prefix | Exit |
|---|---|---|
| P1, P4, P5 | `python3 -I -B -` | 0 each |
| P2 | `python3 -I -B -` | 1, NumPy unavailable in isolated mode |
| P3, P6 | `env -u PYTHONPATH python3 -P -B -` | 0 each |

### P1 · Empty int4, sort and blend · exit 0

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowi1/E/build/module").resolve()
sys.path[:0] = [str(p), str(pathlib.Path("tensor_cuda").resolve())]
import _tensor_cuda as c
sha = hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()
assert pathlib.Path(c.__file__).parent == p and sha == "f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52"
print(sha, flush=True)
E = lambda s,d="float16": c.empty(s,d,"cpu")
U = 1 << 31
print("scalar", E([]).shape)
for m,n in [(0,U),(U,0)]:
    a = c.int4_linear_fused(E([m,0]),E([n,0],"uint8"),E([n,0]),E([0]),1)
    print("int4 K=0",a.shape)
for s in [U-1,U,2*U]:
    x=E([0,s])
    for f in [lambda: x.sort()[0],lambda: c.apa_blend_softmax(x,x,0.5,0,0,0)]:
        try: print("accepted", f().shape)
        except RuntimeError as e: print(type(e).__name__,str(e))
PY
```

```text
f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
scalar ()
int4 K=0 (0, 2147483648)
int4 K=0 (2147483648, 0)
accepted (0, 2147483647)
accepted (0, 2147483647)
RuntimeError Tensor.sort: t.shape[-1] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
RuntimeError apa_blend_softmax: S = bulk.shape[-1] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
RuntimeError Tensor.sort: t.shape[-1] = 4294967296 is outside [0, 2147483647], the range this entry computes in int; refused
RuntimeError apa_blend_softmax: S = bulk.shape[-1] = 4294967296 is outside [0, 2147483647], the range this entry computes in int; refused
```

### P2 · Wrapper import attempt · exit 1

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowi1/E/build/module").resolve()
sys.path[:0] = [str(p), str(pathlib.Path("tensor_cuda").resolve())]
import _tensor_cuda as c
sha = hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()
assert pathlib.Path(c.__file__).parent == p and sha == "f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52"
print(sha, flush=True)
E = lambda s,d="float16": c.empty(s,d,"cpu")
U = 1 << 31
import tensor_cuda as tc
assert tc._C is c
sys.path.insert(0, str(pathlib.Path("scripts").resolve()))
from narrowi1_rows import ROWS
from collections import Counter
print(len(ROWS),Counter(r["group"] for r in ROWS.values()))
counts=Counter()
for key,r in ROWS.items():
    kind,label,*tail=r["expect"]
    if r["bytes"]>100000 or (kind=="accept" and not tail[0]): continue
    try: r["call"](tc,E,None)
    except RuntimeError as e:
        assert str(e)==label if kind=="refuse" else str(e).startswith(tail[0]),(key,str(e))
        counts[kind]+=1
    else: raise AssertionError(key)
print(counts)
print("zero byte operands")
for K,gs in [(5726623058,220254733),(5726623061,131071),(5726623062,954437177)]:
    try: tc.intn_linear_fused(E([0,K]),E([0,(3*K+7)//8],"uint8"),E([0,K//gs]),E([0]),3,K,gs)
    except RuntimeError as e: print(K,str(e))
for n in [U-1,U]:
    try: print("expert",tc.mxfp4_linear_expert(E([0,0]),E([1,n,0,16],"uint8"),E([1,n,0],"uint8"),0).shape)
    except RuntimeError as e: print(str(e))
PY
```

```text
f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
Traceback (most recent call last):
  File "<stdin>", line 10, in <module>
  File "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/tensor_cuda/tensor_cuda/__init__.py", line 17, in <module>
    import numpy as np
ModuleNotFoundError: No module named 'numpy'
```

### P3 · Small catalogue rows, byte arithmetic and expert N · exit 0

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 env -u PYTHONPATH python3 -P -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowi1/E/build/module").resolve()
sys.path[:0] = [str(p), str(pathlib.Path("tensor_cuda").resolve())]
import _tensor_cuda as c
sha = hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()
assert pathlib.Path(c.__file__).parent == p and sha == "f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52"
print(sha, flush=True)
E = lambda s,d="float16": c.empty(s,d,"cpu")
U = 1 << 31
import tensor_cuda as tc
assert tc._C is c
sys.path.insert(0, str(pathlib.Path("scripts").resolve()))
from narrowi1_rows import ROWS
from collections import Counter
print(len(ROWS),Counter(r["group"] for r in ROWS.values()))
counts=Counter()
for key,r in ROWS.items():
    kind,label,*tail=r["expect"]
    if r["bytes"]>100000 or (kind=="accept" and not tail[0]): continue
    try: r["call"](tc,E,None)
    except RuntimeError as e:
        assert str(e)==label if kind=="refuse" else str(e).startswith(tail[0]),(key,str(e))
        counts[kind]+=1
    else: raise AssertionError(key)
print(counts)
print("zero byte operands")
for K,gs in [(5726623058,220254733),(5726623061,131071),(5726623062,954437177)]:
    try: tc.intn_linear_fused(E([0,K]),E([0,(3*K+7)//8],"uint8"),E([0,K//gs]),E([0]),3,K,gs)
    except RuntimeError as e: print(K,str(e))
for n in [U-1,U]:
    try: print("expert",tc.mxfp4_linear_expert(E([0,0]),E([1,n,0,16],"uint8"),E([1,n,0],"uint8"),0).shape)
    except RuntimeError as e: print(str(e))
PY
```

```text
f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
95 Counter({'G3': 59, 'G2': 28, 'G2+': 8})
Counter({'refuse': 39, 'accept': 15})
zero byte operands
5726623058 intn_linear_fused: K = in_features = 5726623058 is outside [0, 2147483647], the range this entry computes in int; refused
5726623061 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
5726623062 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 2147483649 is outside [0, 2147483647], the range this entry computes in int; refused
expert (0, 2147483647)
mxfp4_linear_expert: N (blocks' output rows) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
```

### P4 · Model sensitivity and host arithmetic · exit 0

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib
sys.path.insert(0,"scripts")
import narrowi1_models as m
src=pathlib.Path("tensor_cuda/src/kernels.cu").read_text()
for k in m.SAMPLE:
    n=m.k_for_bytes3(k)
    print(k,n,n%4)
for mid in ("D4","D8d","D8e","D10c","D10d"):
    r=m.run_model(src,mid)
    print(mid,r["i_pass"],[x.get("effect_on_B","skip") for x in r["rows"]])
# DeMillo, Lipton & Sayward (1978), in-memory predicate sensitivity only.
for mid,orig,mut in [("D8d",'/ 8)", bytes);','/ 8)", 0);'),("D2",'check_int_value("apa_blend_softmax", "S','if (false) check_int_value("apa_blend_softmax", "S')]:
    assert src.count(orig)==1
    r=m.run_model(src.replace(orig,mut),mid)
    print(mid,r["check_expr"],r["i_pass"],[x.get("own_check_refuses") for x in r["rows"]])
nb=3<<29
lo=nb//2+1
print("lo hi sum signed32 midpoint",lo,nb,lo+nb,m.i32(lo+nb)>>1)
print("stride ends",[(v,v+inc,m.i32(v+inc)) for v,inc in [(2**31-256,256),(2**31-16,16)]])
PY
```

```text
2147483647 5726623057 1
2147483648 5726623059 3
4294967295 11453246118 2
4294967296 11453246121 1
4294967301 11453246134 2
D4 True ['correct', 'zero', 'zero', 'zero', 'k loop truncated']
D8d True ['k loop truncated', 'k loop truncated', 'zero', 'zero', 'zero']
D8e True ['correct', 'zero', 'zero', 'zero', 'k loop truncated']
D10c True ['skip', 'zero', 'skip', 'zero', 'skip']
D10d True ['zero', 'zero', 'zero', 'zero', 'k loop truncated']
D8d 0 True [False, False, False, False, False]
D2 S True [False, True, True, True, True]
lo hi sum signed32 midpoint 805306369 1610612736 2415919105 -939524096
stride ends [(2147483392, 2147483648, -2147483648), (2147483632, 2147483648, -2147483648)]
```

### P5 · Matching zero-element operand boundaries · exit 0

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowi1/E/build/module").resolve()
sys.path[:0] = [str(p), str(pathlib.Path("tensor_cuda").resolve())]
import _tensor_cuda as c
sha = hashlib.sha256(pathlib.Path(c.__file__).read_bytes()).hexdigest()
assert pathlib.Path(c.__file__).parent == p and sha == "f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52"
print(sha, flush=True)
E = lambda s,d="float16": c.empty(s,d,"cpu")
U = 1 << 31
z=E([0])
for v in (U-1,U):
    for g,k in [(v,32*v),(v//32,32*(v//32))]:
        try: print("mx",g,c.mxfp4_linear(E([0,k]),E([0,g,16],"uint8"),E([0,g],"uint8")).shape)
        except RuntimeError as e: print(str(e))
    x=E([0,1,1,v])
    try: print("sink",c.apa_blend_softmax_sink(x,x,E([1]),0.5,0,0,0).shape)
    except RuntimeError as e: print(str(e))
    for k,gs in [(v,1),(v,v if v<U else U//2)]:
        try: print("intn",gs,c.intn_linear_fused(E([0,k]),E([0,(2*k+7)//8],"uint8"),E([0,k//gs]),z,2,k,gs).shape)
        except RuntimeError as e: print(str(e))
    for k,gs in [(2*v,2) if v<U else (v,1),(v//2*2,v//2*2 if v<U else U//2)]:
        try: print("int4",gs,c.int4_linear_fused(E([0,k]),E([0,k//2],"uint8"),E([0,k//gs]),z,gs).shape)
        except RuntimeError as e: print(str(e))
PY
```

```text
f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
mxfp4_linear: K = 32 * G = 68719476704 is outside [0, 2147483647], the range this entry computes in int; refused
mx 67108863 (0, 0)
sink (0, 1, 1, 2147483647)
intn 1 (0, 0)
intn 2147483647 (0, 0)
int4_linear_fused: K = x.shape[-1] = 4294967294 is outside [0, 2147483647], the range this entry computes in int; refused
int4 2147483646 (0, 0)
mxfp4_linear: G (blocks' group count) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
mxfp4_linear: K = 32 * G = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
apa_blend_softmax_sink: S = bulk.shape[3] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
intn_linear_fused: G = in_features / group_size = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
intn_linear_fused: K = in_features = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
int4_linear_fused: G = K / group_size = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
int4_linear_fused: K = x.shape[-1] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
```

### P6 · Receipt and catalogue metadata cross-check · exit 0

```sh
TMPDIR=/tmp/narrowi1rev1_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120s nice -n 19 env -u PYTHONPATH python3 -P -B - <<'PY'
import sys, pathlib, json, collections, math
sys.path.insert(0,"scripts")
import narrowi1_rows as r
b,d,e=[json.load(open(f)) for f in ("artifacts/narrow_s0/NARROW_CENSUS.json","artifacts/narrow_s0/DEFECTS.json","artifacts/narrowi1/census_E_final/NARROW_CENSUS_E.json")]
dr={"src/"+s for x in d["defects"] for s in x["sites"]}
assert dr=={x["id"] for x in b["rows"] if x["class"]=="defect_reachable"}
assert {x["id"]:x["class"] for x in b["rows"]}=={x["id_base"]:x["base_class"] for x in e["rows"]}
print(len(d["defects"]),len(dr),collections.Counter((x["base_class"],x["class"]) for x in e["rows"]))
for x in e["rows"]:
    if x["id_base"] in dr:
        f,l,c=x["id_fixed"].split(":")
        lines=pathlib.Path("tensor_cuda",f).read_text().splitlines()
        assert lines[int(l)-1].strip()==x["text"].strip()
        j=int(x["narrowi1_refusal"].split(":")[1])
        assert j<int(l) and "check_int_" in lines[j-1]
print("all defect source texts and guard locations matched")
class Calls:
    def __getattr__(self,name):
        return lambda *args,**kw: name+("_cached" if "k_codes" in kw else "")
class Host:
    _C=Calls()
    def __getattr__(self,name): return getattr(self._C,name)
class Meta:
    def sort(self): return "Tensor.sort"
delta=collections.Counter()
for key,row in r.ROWS.items():
    shapes=[]
    def operand(s,t):
        shapes.append((s,t))
        return Meta()
    assert row["call"](Host(),operand,None)==row["entry"],key
    delta[r.nbytes(*shapes)-row["bytes"]]+=1
    if key in ["D5","D11_pair_max","D12_gsac_Lq"]: print(key,shapes,r.nbytes(*shapes))
print("catalogue entry labels",len(r.ROWS),"input byte deltas",delta)
print("intn (K, remainder, bytes)",[(k,k%gs,(3*k+7)//8) for k,gs in [(5726623058,220254733),(5726623061,131071),(5726623062,954437177)]])
PY
```

```text
21 32 Counter({('guarded_upstream', 'guarded_upstream'): 408, ('harmless', 'harmless'): 88, ('defect_reachable', 'guarded_upstream'): 32})
all defect source texts and guard locations matched
D5 [([1, 8], 'float16'), ([2147483648, 4], 'uint8'), ([2147483648, 1], 'float16'), ([0], 'float16')] 12884901904
D11_pair_max [([2147483647], 'float16')] 4294967294
D12_gsac_Lq [([1, 2, 4, 64], 'bfloat16'), ([1, 1, 8, 64], 'bfloat16'), ([1, 1, 8, 64], 'bfloat16'), ([1, 1, 8, 64], 'uint8'), ([1, 1, 8], 'float32')] 3616
catalogue entry labels 95 input byte deltas Counter({0: 85, 544: 10})
intn (K, remainder, bytes) [(5726623058, 0, 2147483647), (5726623061, 0, 2147483648), (5726623062, 0, 2147483649)]
```

## Files read

- /mnt/ForgeRealm/HOUSE_RULES.md, the supplied AGENTS instructions and dispatch, orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md and docs/NARROW_S0_SURVEY.md.
- artifacts/narrow_s0/{NARROW_CENSUS,DEFECTS}.json and artifacts/narrowi1/census_E_final/NARROW_CENSUS_E.json.
- tensor_cuda/src/{bindings.cpp,kernels.cu,ops.cpp,matmul.cu,gemm_apa.cu}, tensor_cuda/include/tc/{core,ops,autograd}.h, tensor_cuda/tensor_cuda/{__init__,quant}.py, scripts/narrowi1_{rows,models}.py, tensor_cuda/tests/test_narrow_i1_models.py and Build E’s _tensor_cuda.cpython-312-x86_64-linux-gnu.so. Package and permitted test files were also searched for callers or environment overrides.
- /mnt/ForgeRealm/GraftRepository/core/{mistral7b,gpt_oss20b,qwen38,gemma4}_tc.py and /mnt/ForgeRealm/GRAPA-Native-LLM/grapa/codebooks.py, call sites and operand construction only.

The package search covered tensor_cuda/tensor_cuda. The permitted test search was confined to L58. The pinned module is in tensor_cuda/build-narrowi1/E/build/module/. Only the authorized call-site context was used outside the worktree, apart from the required house rules.

## Prior art

CERT C INT31-C (2016) and ENG6 (2026) supplied the range-check rule. Myers (1979) supplied boundary analysis, and DeMillo, Lipton and Sayward (1978) supplied mutation testing. The witnesses and two in-memory substitutions are specific to this review. External citations unverified — lead to check “CERT INT31-C”, “Myers boundary value analysis” and “DeMillo Lipton Sayward mutation testing”.

ISO C++17 (2017) signed arithmetic rules and ISO C++20 (2020) integral conversions distinguish overflow from a modeled narrowing. The hardware bound is also recorded at kernels.cu:2550. The order and survey supply the earlier references. No new algorithm, optimization or product code. This report records the review work in lieu of any separate ledger under the two-file restriction.
