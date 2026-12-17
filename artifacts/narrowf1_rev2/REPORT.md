# NARROW-F1-REV2 · RED

The six REV1B product findings are fixed as ruled. T1 remains partly open under the requirement for the target check’s own refusal. The separate BLOCKING endpoint overflow is inherited and requires an extreme int64 chunk offset outside valid query geometry. No new F1 product defect found. Source review and four CPU probes only.

Reviewed `bd6367061` (E) → `dcd46abbf` (F), dispatched 2026-12-14. See [findings.json](findings.json). The table includes inherited risks, model limitations and documentation. No implementation changes.

## Findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| BLOCKING | R2-B1 | kernels.cu:4399 | Both bounded blends can overflow the causal endpoint for an extreme int64 row0 (inherited). |
| MAJOR | R2-M1 | narrowi1_models.py:216 | T1 remains partly open. A passing model can miss the target refusal. |
| MINOR | R2-T1 | narrowf1_models.py:245 | The F2 blend model accepts negative indices and substitutes S for unknown loop bounds. |
| MINOR | R2-T2 | narrowf1_models.py:196 | The F2 gather model supplies the search update itself and misses lost progress. |
| NIT | R2-N1 | narrowi1_models.py:10 | The G5 docstring still directs readers to the old verdict directory. |

## Answers

1. **REV1B** — B1–B5, M1, T2, T3’s CPU predictions, T4 and N1 are fixed as ruled. T1 remains partly open. The three registered substitutions fail, but D8c can pass when G refuses before K (narrowi1_models.py:213–218). GPU staging was outside review.
2. **Rank zero** — No unguarded shape index found on the touched paths. Sort and blend check first (bindings.cpp:2055–2058, kernels.cu:4474–4487). Gather uses counts and copies the shape without indexing it (kernels.cu:2141–2159).
3. **Arithmetic** — The changed indices preserve the old defined sequence. The last tile starts at 2147483632, lane 15 fits, and the exit increment is 64-bit (kernels.cu:4809–4815,5290–5294). The full int64 `row0` domain remains unsafe at kernels.cu:4398–4399,4538–4539. The witness uses an invalid chunk start accepted by the bindings. Signed wrap predicts a wrong mask. No GPU result was observed.
4. **Ordering** — All new refusals precede output storage and device work. Int4 still zero-fills in range (kernels.cu:4905–4907). Intn rejects K=0 and MXFP4 checks M/N before returning (kernels.cu:5183,5364–5373,5614–5628). Neither needs the move.
5. **Identity** — No changed value found on the common defined domain. Two ruled refusals replace defined empty results, mixed-dtype blend on `[0,1]` and int4 with K=0 and (M,N)=(0,2147483648) or its reverse (kernels.cu:4476,4905–4907). Bitwise GPU equality was untested.
6. **Consumers** — No break found. Both Mistral paths and GPT-OSS use the same query dtype for each score pair (mistral7b_tc.py:278–299, gpt_oss20b_tc.py:485–494, matmul.cu:93–99,206).
7. **Models** — D8d reaches bytes for all five samples. All three grid-y predictions are correct. Target predicates are checked, but reachability is enforced only for D8d. F2 accepts a negative column and a non-advancing gather update (narrowi1_models.py:181,216, narrowf1_models.py:196,245).
8. **New defects** — No new product wrong result, abort, out-of-range access or late refusal found. The endpoint overflow predates F1. The new defects found are in model coverage and documentation.

## Producing paths and evidence

### R2-B1 · BLOCKING · tensor_cuda/src/kernels.cu:4399

Call apa_blend_softmax on CUDA fp32 bulk=rank=[[0]], or the sink variant with [1,1,1,1] zeros and one zero sink. Set zthr=0, Lq=S=1, row0=9223372036854775807, window=0. This binds but is not a valid chunk of Lq. At row 0 the final +1 exceeds INT64_MAX. With signed wrap the valid column is masked and the result is zero instead of 1 or 0.5.

bindings.cpp:2658-2675 checks Lq and window only. kernels.cu:4397-4401,4537-4541 overflow before clamping, then :4455-4459,4622-4626 zero masked columns. Build B kernels.cu:4379-4380,4510-4511 already had this arithmetic. P1 confirms scalar binding on empty shapes. P3 shows exact versus wrapped endpoints. Signed overflow is undefined, no GPU outcome was measured. This lies outside the int32-only proof.

### R2-M1 · MAJOR · scripts/narrowi1_models.py:216

D8c with K=4294967295 or 4294967301 and group_size=1 passes i_pass although G refuses first. D4 reports reachability for impossible odd K. A D2 return of bulk on oversized S just before the guard also passes. Replacing D4's checked K/group_size with K passes because every model row uses group_size=1.

narrowi1_models.py:54-72,159-172,181,202-221 computes the target predicate separately and enforces reachability for D8d alone. test_narrow_i1_models.py:27-32 accepts this. P2 and P4 confirm the false positives and actual G refusals at kernels.cu:5366 before K at :5368. The three registered T1 substitutions are caught.

### R2-T1 · MINOR · scripts/narrowf1_models.py:245

Change the first bounded start from lo + tid to lo - tid in memory. With lo=0 and tid=255, j=-255 passes j<hi and addresses before row zero. Changing j<hi to j<lo also passes while removing the first pass over valid scores.

P3 reports all 19 sites green in both substitutions, minimum j=-255 for the first. narrowf1_models.py:208-245 checks arithmetic events but not the index interval or expected start and maps every non-hi bound to S. test_narrow_f1_models.py:45-56 requires matches and in_range only. Actual F starts and bounds are correct.

### R2-T2 · MINOR · scripts/narrowf1_models.py:196

Replace lo = mid + 1 with lo = mid in memory. For one boundary below x, lo=mid=0 and hi=1 never change. All modeled paths and midpoint comparisons still pass.

P3. narrowf1_models.py:173-204 reads initialization and midpoint but evaluates a literal mid + 1 and never requires convergence at the step cap. test_narrow_f1_models.py:54-56,77-79 cannot distinguish this change. The actual update in kernels.cu:2134 is correct.

### R2-N1 · NIT · scripts/narrowi1_models.py:10

With a verdict only under artifacts/narrowi1/gpu, a reader following line 10 expects a comparison but gets provisional.

narrowi1_models.py:231-236 now reads artifacts/narrowf1/gpu. test_narrow_i1_models.py:35-38 accepts provisional. This is a documentation mismatch, no verdict file was inspected.

## Q1 · Rulings and fixing lines

Quotes in column two are from orders/NARROW_F1_REV1B_FIXES.md. K denotes tensor_cuda/src/kernels.cu, Bnd denotes tensor_cuda/src/bindings.cpp, I and F denote scripts/narrowi1_models.py and scripts/narrowf1_models.py. Line numbers refer to the F tree unless marked otherwise. Evidence is source reasoning unless a host probe is named.

| REV1B | Ruling and lines | Disposition and fixing text |
|---|---|---|
| B1 | R-F1:49–52 “refuses a rank-0 operand before that read” | Fixed as ruled. Bnd:2055–2058 `if (t.shape().empty())` precedes both back() calls. K:4478–4481 `if (bulk.ndim() == 0)` precedes the last axis. P1 confirms both named RuntimeErrors. |
| B2 | R-F2:53–54 “lo + (hi - lo) / 2” | Fixed as ruled. K:2134 `int mid = lo + (hi - lo) / 2`. P3 gives 1207959552 on REV1B’s second step. |
| B3 | R-F3:55–59 “the column index and loop counter in both blend kernels” | Fixed as ruled for S through INT_MAX. K:4406,4430,4546,4584 use `int64_t j = (int64_t)lo + tid`. K:4410,4438,4455,4462,4551,4592,4622,4629 use `int64_t j = tid`. All keep `j += nt`. R2-B1 concerns different arithmetic. |
| B4 | R-F4:60–61 “no `K` up to `INT_MAX` overflows” | Fixed as ruled. K:4809–4815,5290–5294 `int64_t k0 = 0; k0 < K; k0 += TC_I4_TILE`, `(int)k0 + threadIdx.x` and `.y`. P3 and P4. |
| B5 | R-F5:62–63 “refuses a rank whose dtype differs from bulk's” | Fixed as ruled. K:4476–4477 `if (rank.dtype != bulk.dtype)` throws “apa_blend_softmax: dtype mismatch”, as at K:4643–4644. P1 confirms both directions. |
| M1 | R-F6:64–67 “the M and N refusals come before the `K == 0` return” | Fixed as ruled. K:4903–4907 checks “M (rows of x)” and “N = packed.shape[0]” before `if (K == 0) return zeros_checked(...)`. P1. |
| T1 | R-F7:68–69 “Each model must require its target check's own refusal” | Partly open. I:196,213 requires `own is not None and refuses(own) and unc`. I:181,216 restricts actual reachability enforcement to `REACH_REQUIRED = {"D8d"}`. P2 catches all three registered mutations at test_narrow_i1_models.py:41–54 but also finds surviving mutations. P4 verifies G wins for two D8c samples. |
| T2 | R-F7:70 “D8d's modelled inputs must be divisible so they reach the bytes check” | Fixed as ruled. I:141–148,170 `if k % gs == 0` and `bits=3`. I:206–218 and test_narrow_i1_models.py:57–62 check reach and value. P2 confirms at K:5366–5368. |
| T3 | R-F7:71–73 “predict an invalid launch where `grid.y` exceeds it” | Fixed as ruled in scope. I:26,80–85 `if gy > GRID_Y_MAX: return "invalid launch"` after the host grid check. test_narrow_i1_models.py:65–70 covers all three. Staged expectations unreviewed by order. |
| T4 | R-F8:74–75 “or by a CPU row if one can be built without a GPU” | Fixed as ruled. narrowi1_rows.py:75–90 uses `qg_dev("cpu", "cuda")` and `qg_dev("cuda", "cpu")`. MUTANTS.json:73–90 registers f7a and f7b. P1 gets the two exact diagnostics. |
| N1 | :76 “cached scalar rows list their cache tensors' bytes” | Fixed as ruled. narrowi1_rows.py:260–264 adds `[([1, 1, 8, 64], U8), ([1, 1, 8], "float32")] if cached else []`. P1 finds 3616 bytes on all ten rows, 3072 + 512 + 32. |

## Q2 · Shape reads

- Bnd:2055–2058 checks the vector returned at autograd.h:79. The subsequent ops.cpp:1255–1257 handoff reaches K:6276 with rank ≥1. The separate Tensor.topk binding at Bnd:2050–2052 has no such guard and is outside the touched sort entry. No unsafe scalar call was attempted.
- Bnd:2658–2678 reads no axes. K:4474–4487 compares full vectors, checks dtype and rank, and conditionally reads the second-last dimension only at nd≥2. K:4641–4649 checks both ranks and short-circuits the sink rank before indexing. Bnd:2365–2367 and K:2141–2168 never index the gather shape. K:81–88 makes a scalar count one. Refusing it would exclude a valid flat input. P1 used a scalar codebook with an empty rotated tensor.
- Bnd:2374–2392 and ops.cpp:918–924,959–986 forward the arrays. K:4722–4746,4751–4755,4895–4902 validate int4 packed, scales and x first. Optional zeros use count and vector equality. K:5194–5206,5351–5360 do the same for intn, including short-circuiting nonempty zeros. MXFP4 validates plain and expert weights before extracting N/G and checks x in the common launcher (K:5571–5579,5589–5600,5608–5618,5675–5695).
- D12 attention, cached and debug bindings at Bnd:2546–2574,2585–2592 call gemm_apa.cu:628,771. Its :77–89 guards q/k/v before indexed reads. Cache shape comparisons at :163–169 follow validation. No new scalar narrowing found.

## Q3 · Signed arithmetic and sequence identity

**Gather.** K:2128–2135,2152–2164 keep `0 ≤ lo ≤ hi ≤ nb ≤ INT_MAX`. Inside the loop the difference is positive, the midpoint is in [lo,hi), and mid+1 ≤ hi. The new midpoint equals floor((lo+hi)/2) wherever the old sum fits. Induction on the unchanged comparison gives the same reads and codebook index, including empty boundaries. The table has at least nb+1 entries. The element index widens before the grid product. K:676–686 accepts 64-bit offsets. This reasoning concerns the specified domain, without extending the host grid conversion to arbitrarily large element counts.

**Blends.** K:4388–4406,4494–4511,4527–4546,4652–4669 bound launched rows and use 256 threads. On a launched row the divisors are positive and fit, h is below H, and row offsets widen before multiplication. When the endpoint arithmetic is defined, 0 ≤ lo ≤ hi ≤ S. Only a positive window is subtracted, so hi-window fits int. For in-range nonnegative row0 through INT_MAX, abs_i and valid_hi fit int64 even with maximal local row. Valid tiled geometry is tighter still (core.h:654–661). The largest start or exit is at most INT_MAX+255 = 2147483902. Each executed column is below S. Reductions index at most 255 (K:4416–4424,4447–4452,4560–4577,4607–4618). The six passes per kernel preserve starts, order, stride, reductions, masks and stores. Only the integer widths changed. P3 checks the limiting values.

**Limit of that claim.** Bnd:2659–2664,2669–2675 accepts int64 row0 independently of Lq. R2-B1 applies even with S=1. With Lq=3, S=1 and INT64_MIN, the subtraction and addition also underflow before clamping. Neither is a valid absolute query chunk. Build B already has both endpoint expressions. A separate inherited use of `row0 + L` in gemm_apa.cu:102 can overflow in causal validation with L=1, S=Lq=1, BF16 CUDA q/k/v of shape [1,1,1,4] and INT64_MAX, before the intended refusal. This is outside the changed column arithmetic. No observed device behavior is inferred from modeled wrap.

**Tiles.** K:4798,4806–4833,4948–4958,5287–5313,5402–5413 use 16×16 tiles. The final aligned start is at most floor((INT_MAX−1)/16)×16 = 2147483632. Casting it to int is exact. Unsigned lane addition gives at most 2147483647, exactly representable on assignment to int. The first excluded lane is guarded. Only the 64-bit exit increment can reach 2147483648. The same padded bound covers row/column coordinates. Row, weight, scale, zero and output products widen first and stay below 2^62. For int4, kw/2 is below K/2 because K is even. For intn, K:5209–5220 widens bit arithmetic, the highest bit is at most 3K−1 and the last byte lies below ceil(K×bits/8). Positive divisible groups keep g<G. Tile iteration, padding and accumulation order are unchanged. GEMV is unchanged, with eight warps per block and K≤49152 from the 96 KiB check (K:4859–4876,4919–4938,5324–5337,5374–5393). The largest padded warp index also fits. P4 finds the 15 expected failing sites in B and P3 finds 152 in-range gated rows across 19 sites in F.

## Q4–5 · Refusal order and identity

R-1 and the forbidden configuration (I1 order:38–40,134–137 and F1 order:171–174) concern output allocation and device work. Bnd:2055–2058 precedes topk outputs at K:6285–6286. K:4476–4479 precedes K:4490 and both launches. K:4905–4906 precedes both K:4907 and :4911. Host metadata can allocate, including the shape vector at K:4900–4903,4707–4708 and diagnostic strings. A literal guarantee of zero host heap activity would be false. The inherited blend launch-row guards at K:4496,4655 still follow output allocation for e.g. 2^31 rows and S=1. No new refusal is late. No runtime call counting was performed.

K:81–88 handles zero leading extents. The same zeros_checked call at matmul.cu:73–86 still returns empty or fills every output byte with zero. Intn requires positive K before division. MXFP4 plain and expert share the M/N/G/K gates before the existing nonempty zero-group exception or empty return. P1 and P4 confirm both endpoints without large allocations.

R-F9:77–79 allows refusals. E at K:4471–4487 and B at K:4452–4467 returned an empty [0,1] for fp16 bulk and fp32 rank. E at K:4894 and B at K:4872 returned [0,2^31] or [2^31,0] with x=[M,0], packed=[N,0], scales=[N,0], empty zeros and group size 1. P1 now gets the ruled errors. These are observable changes if identity is read literally over all formerly defined returns. R-F5 and R-F6 explicitly require them. The scalar sort and plain scalar blend reads already lacked a defined result. No further change to a defined common result was found by source reasoning.

## Q6 · Caller census

| Caller | Operands and effect |
|---|---|
| tensor_cuda/tensor_cuda/__init__.py:24,1104–1109,1150–1154,1166–1182 | Tensor exposes sort. No package Tensor.sort call found. Fused int4 and intn forward weights, group size, and for intn bits and K. MXFP4 plain and expert forward blocks, scales and optional expert index. |
| __init__.py:1269–1299,1322–1329,1342–1375 | GEMM attention selects uncached or cached, debug has its own binding. Both blends forward Lq, row0 and window. Direct callers can pass extreme row0. |
| quant.py:41,51,69–80,111–132,290 | Both sorts are NumPy. The gather uses fp32 rotated keys and fp32 adjacent boundaries and levels, then restores key dtype. |
| GRM mistral7b_tc.py:129–144,264–300 | Bits select fused int4 or intn. MQA uses the same Qf and reshapes both scores to [B,H,bl,S]. The other branch shares Qi. Same scalar and query dtype in each pair. Lq=L or 0, row0=i, window=0. |
| GRM gpt_oss20b_tc.py:476–495,1012–1044 | Qi and scale are shared and any mask is applied equally. Sink already enforces matching dtypes. The configured window was already range-checked in E. Resident gate/down use expert MXFP4, selected gate/down use plain MXFP4. |
| GRM gemma4_tc.py:113–130,580–592,672–678 | Group-32 int4 with uint8 packed, fp16 scales and empty zeros. GEMM decode uses defaults, causal prefill uses S_all and position_offset with window 0. |
| GRM qwen38_tc.py:1336–1354 | INT3 diagnostic, BF16 x, M=1, (N,K) of (6144,5120), (5120,17408), (248320,5120). |
| GRAPA grapa/codebooks.py:58–64,71–87 | fp32 per-head rotation and tables, 2^bits−1 boundaries for 2^bits levels. The boundary count fits through bits=31. |

The dtype inference follows __init__.py:340–343, bindings.cpp:2117, ops.cpp:842–844 and matmul.cu:93–99,175,190–206. Successful matmuls require equal operand dtypes and return the query dtype. Scalar multiplication preserves it (ops.cpp:92–94, K:1369–1376). This establishes equality without assuming a fixed precision for every model. No actual model run or guarantee for arbitrary user-supplied configurations.

## Q7–8 · Model and row evidence

- **F1 rows.** narrowf1_rows.py:47–74 covers scalar sort, blend, sink and gather, rank-one controls, both dtype directions and a matched pair. Lines 77–95 pair both M and N with zero opposite extent at INT_MAX and INT_MAX+1, plus a nonempty 2×3 zero result. P1 exercises all refusals and returns. The four controls that proceed to a device were read only. The dtype witness uses zthr=0.5 in the row and 0 in REV1B. The guard runs before scores are read.
- **T1.** I:47–72 recognizes a helper bound and approximates control flow from text. It does require the target expression’s own out-of-range predicate. F5’s three named substitutions fail. R2-M1 treats a hypothetical predicate alone as insufficient evidence for “own refusal”. P2 shows earlier refusal on D6c and D8c at 4294967295 and 4294967301. P4 confirms this on real D8c validation with M=N=0. D4 and D6c also use odd K, impossible by K:4733. D10c skips three nonmultiples of 32 including INT_MAX. narrowi1_rows.py:205–207 does have the largest multiple, 2147483616. I:232–236 allows provisional when the verdict is absent, explicitly accepted at test_narrow_i1_models.py:35–38. That conveys no GPU evidence.
- **D8d.** P2 retained K, G, group size, bits and packed width with zero rows to remove the storage cost. All five divisions are exact. At 2147483647 bytes the next K guard fires. The other four fail at bytes. K:5166–5206 and :5351–5368 establish precedence. The distinct catalogue cases at narrowi1_rows.py:183–192 give 2147483648, 2147483647 and 2147483649 bytes respectively.
- **Grid y.** D6a, D8a and D10a model M>1 with positive K, so the tiled launches at K:4951–4954,5405–5408,5660–5663 apply. The five ceilings are 134217728, 134217728, 268435456, 268435456 and 268435457. Each fits the signed host grid check and exceeds K:2552’s 65535. This predicts an invalid B launch if allocation succeeds. D10a in narrowi1_rows.py:208–212 instead uses G=0 for a host refusal, distinct from the G=1 model. No GPU line was checked.
- **T4.** Bnd:111–119 and K:64–68,240–242,618,990–993 allow zero-byte tensors with CPU and CUDA labels without a device operation. Dropping either operand’s device check at K:2147–2148 exposes the distinct codebook-length refusal at K:2153. This kills the registered per-operand deletions by message. Both indices are zero. Individual index-only deletions and genuine multi-GPU behavior are untested. No mutant execution claimed.
- **F2.** test_narrow_f1_models.py:20–25,39–42,45–79 requires rows by site and has concrete B witnesses. The B fixture skips if its tree is absent. That tree was present. F:249–276 checks the last tile and lane 15. P3 demonstrates the two false passes in the findings and a bound substitution. The substitutions affect strings in memory only. The test of midpoint equality alone can also succeed on a path stopped at an overflow before comparison (F:184–204). The separate in-range test rejects that event.
- **Disposition.** Preserve the confirmed product fixes. For R2-M1 require a realizable witness naming the first refusing guard, with abstract predicate-only cases identified separately. For F2 check the expected index interval, bound and advancing search update. For the inherited endpoint, the lead should settle the contract for invalid chunk offsets before changing behavior. No change implemented.

## Review record

The supplied registration and mirror governed this review. The restricted paths were excluded from the diff and census. The product diff was +32/−20. The working copy diff against F was empty for the eight named, permitted files. Reads and writes ran under `TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 timeout 600 nice -n 19` or a shorter timeout. Python 3.12.3, bytecode writes disabled. Only REPORT.md and findings.json written, scratch directory empty. No deletes or scratch files to reclaim. No separate ledger or changelog written.

```sh
git --no-optional-locks -C "$PWD" diff bd6367061 dcd46abbf -- tensor_cuda/src tensor_cuda/tests/test_narrow_{i1,f1}_models.py scripts/narrow{i1,f1}_{rows,models}.py
git --no-optional-locks -C "$PWD" diff --stat dcd46abbf -- tensor_cuda/src/{kernels.cu,bindings.cpp} tensor_cuda/tests/test_narrow_{i1,f1}_models.py scripts/narrow{i1,f1}_{rows,models}.py
command grep -rn --exclude-dir=support --exclude-dir=__pycache__ --exclude='test_narrow_i1_refusals*' --exclude='test_narrow_f1_refusals*' --exclude='LEDGER*' --exclude='CHANGELOG.md' --exclude-dir=logs "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests
command grep -n CUDA_VISIBLE_DEVICES scripts/narrow{i1,f1}_{rows,models}.py
```

L58 ran before P1. First grep exit 0, 43 matches in 19 permitted test files, zero in the package. Second grep exit 1, no hits. No matched file imported. The package search excluded no relevant wrapper. No refusal test, support file, author report, excluded script, ledger, changelog, log or excluded artifact directory was opened. The order forbids GPU runs. No suite, staged-line audit, CUDA call counter, speed, promotion, or broad census of the other 408 sites. Heavy inputs were not allocated under the 1 GB limit. Metadata-only substitutions are identified above. No Builds B or E binaries run. Build F sha256 verified as `d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0`.

## Probe commands and exits

Each probe used `TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120 nice -n 19` followed by the command shown. The report includes the exact stdin and output for each.

| Probe | Command | Exit |
|---|---|---|
| P1 — Build F refusals and zero fill | `env -u PYTHONPATH python3 -P -B -` | 0 |
| P2 — G5, D8d and substitutions | `python3 -I -B -` | 0 |
| P3 — F2 and exact boundary arithmetic | `python3 -I -B -` | 0 |
| P4 — B source, G precedence and MXFP4 | `python3 -I -B -` | 0 |

### P1 · exit 0

```sh
TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120 nice -n 19 env -u PYTHONPATH python3 -P -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowf1/F/build/module").resolve()
sys.path[:0] = [str(p), "tensor_cuda", "scripts"]
import _tensor_cuda as c
lib = pathlib.Path(c.__file__)
sha = hashlib.sha256(lib.read_bytes()).hexdigest()
assert lib.parent == p and sha == "d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0"
print(sha)
E = lambda s,d="float16": c.empty(s,d,"cpu")
import tensor_cuda as tc, narrowf1_rows as f, narrowi1_rows as i
assert tc._C is c
# Myers (1979), boundary analysis applied to REV1B and the F rows.
for key, r in list(f.ROWS.items()) + [(k,v) for k,v in i.ROWS.items() if k.startswith("R6b_device")]:
    kind, expect, *rest = r["expect"]
    if kind == "accept": continue
    try: a = r["call"](tc,E,None)
    except RuntimeError as e:
        print(key, type(e).__name__, str(e))
        assert kind == "refuse" and str(e) == expect
    else:
        assert kind == "returns" and list(a.shape) == expect
        vals = a.numpy().tolist() if key.endswith("zeros") else []
        print(key,a.shape,vals)
        if key.endswith("zeros"): assert vals == [[0.,0.,0.]]*2
cache = [r["bytes"] for k,r in i.ROWS.items() if k.startswith("D12_gsac_")]
print("cached rows",len(cache),set(cache))
for f in [lambda:tc.apa_blend_softmax(E([0,1]),E([0,1],"float32"),0.5),
          lambda:tc.apa_blend_softmax(E([0,1]),E([0,1]),0.5,1,2**63-1,0),
          lambda:tc.apa_blend_softmax_sink(E([0,1,1,1]),E([0,1,1,1]),E([1]),0.5,1,2**63-1,0),
          lambda:c.apa_quantize_gather(E([0]),E([0]),E([]))]:
    try: print("empty result",f().shape)
    except RuntimeError as e: print(str(e))
PY
```

```text
d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0
RF1_sort_rank0 RuntimeError Tensor.sort: t must have rank >= 1 (got a rank-0 tensor); refused
RF1_blend_rank0 RuntimeError apa_blend_softmax: bulk must have rank >= 1 (got a rank-0 tensor); refused
RF1_sink_rank0 RuntimeError apa_blend_softmax_sink: bulk/rank must be rank-4
RF5_blend_f32_f16 RuntimeError apa_blend_softmax: dtype mismatch
RF5_blend_f16_f32 RuntimeError apa_blend_softmax: dtype mismatch
RF6_int4_k0_N RuntimeError int4_linear_fused: N = packed.shape[0] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
RF6_int4_k0_M RuntimeError int4_linear_fused: M (rows of x) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
RF6_int4_k0_N_max (0, 2147483647) []
RF6_int4_k0_M_max (2147483647, 0) []
RF6_int4_k0_zeros (2, 3) [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
R6b_device_boundaries RuntimeError apa_quantize_gather: boundaries and codebook must be on rotated's device cuda:0 (got cpu and cuda:0); refused
R6b_device_codebook RuntimeError apa_quantize_gather: boundaries and codebook must be on rotated's device cuda:0 (got cuda:0 and cpu); refused
cached rows 10 {3616}
apa_blend_softmax: dtype mismatch
empty result (0, 1)
empty result (0, 1, 1, 1)
empty result (0,)
```

### P2 · exit 0

```sh
TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120 nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowf1/F/build/module").resolve()
sys.path[:0] = [str(p), "tensor_cuda", "scripts"]
import _tensor_cuda as c
lib = pathlib.Path(c.__file__)
sha = hashlib.sha256(lib.read_bytes()).hexdigest()
assert lib.parent == p and sha == "d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0"
print(sha)
E = lambda s,d="float16": c.empty(s,d,"cpu")
import narrowi1_models as m
src = pathlib.Path("tensor_cuda/src/kernels.cu").read_text()
# Myers (1979) boundary analysis. Zero rows retain K, packed width and G.
for mid in m.MODELS:
    r = m.run_model(src,mid)
    assert r["i_pass"]
    print(mid,"skips", [x["value"] for x in r["rows"] if "skipped" in x],
          "earlier",[(x["value"],x["refused_by"]) for x in r["rows"] if x.get("reaches_own_check")==False])
    if mid in ("D6a","D8a","D10a"):
        print([( (x["operands"]["M"]+15)//16, x["effect_on_B"]) for x in r["rows"]])
    if mid != "D8d": continue
    for x in r["rows"]:
        o=x["operands"]
        k,g,b,gs = (o[y] for y in ("K","G","bytes","group_size"))
        assert k%gs==0 and g<=m.INT_MAX and b==(3*k+7)//8==x["value"]
        try: c.intn_linear_fused(E([0,k]),E([0,b],"uint8"),E([0,g]),E([0]),3,k,gs)
        except RuntimeError as e:
            print(k,gs,g,b,str(e))
            assert str(e).startswith("intn_linear_fused: "+("bytes =" if b>m.INT_MAX else "K ="))
        else: raise AssertionError
# DeMillo, Lipton and Sayward (1978), in-memory substitutions only.
d2='  check_int_value("apa_blend_softmax", "S'
for mid,old,new in [('D8d','/ 8)", bytes);','/ 8)", 0);'),('D2',d2,'  if (false) '+d2),
                    ('D2',d2,'  if (false)\n  '+d2),('D2',d2,'  if (S > 2147483647) return bulk;\n'+d2),
                    ('D4','"G = K / group_size", K / group_size);','"G = K / group_size", K);')]:
    assert src.count(old)==1
    print(mid,repr(new),m.run_model(src.replace(old,new),mid)["i_pass"])
PY
```

```text
d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0
D2 skips [] earlier []
D3 skips [] earlier []
D4 skips [] earlier []
D5 skips [] earlier []
D6a skips [] earlier []
[(134217728, 'invalid launch'), (134217728, 'invalid launch'), (268435456, 'invalid launch'), (268435456, 'invalid launch'), (268435457, 'invalid launch')]
D6b skips [] earlier []
D6c skips [] earlier [(4294967295, 'G = K / group_size'), (4294967301, 'G = K / group_size')]
D7 skips [] earlier []
D8a skips [] earlier []
[(134217728, 'invalid launch'), (134217728, 'invalid launch'), (268435456, 'invalid launch'), (268435456, 'invalid launch'), (268435457, 'invalid launch')]
D8b skips [] earlier []
D8c skips [] earlier [(4294967295, 'G = in_features / group_size'), (4294967301, 'G = in_features / group_size')]
D8d skips [] earlier []
5726623058 13 440509466 2147483647 intn_linear_fused: K = in_features = 5726623058 is outside [0, 2147483647], the range this entry computes in int; refused
5726623059 3 1908874353 2147483648 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
11453246118 6 1908874353 4294967295 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 4294967295 is outside [0, 2147483647], the range this entry computes in int; refused
11453246121 79 144977799 4294967296 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 4294967296 is outside [0, 2147483647], the range this entry computes in int; refused
11453246134 11 1041204194 4294967301 intn_linear_fused: bytes = ceil(in_features * bits / 8) = 4294967301 is outside [0, 2147483647], the range this entry computes in int; refused
D8e skips [] earlier []
D9 skips [] earlier []
D10a skips [] earlier []
[(134217728, 'invalid launch'), (134217728, 'invalid launch'), (268435456, 'invalid launch'), (268435456, 'invalid launch'), (268435457, 'invalid launch')]
D10b skips [] earlier []
D10c skips [2147483647, 4294967295, 4294967301] earlier []
D10d skips [] earlier []
D8d '/ 8)", 0);' False
D2 '  if (false)   check_int_value("apa_blend_softmax", "S' False
D2 '  if (false)\n    check_int_value("apa_blend_softmax", "S' False
D2 '  if (S > 2147483647) return bulk;\n  check_int_value("apa_blend_softmax", "S' True
D4 '"G = K / group_size", K);' True
```

### P3 · exit 0

```sh
TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120 nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib
sys.path.insert(0,"scripts")
import narrowf1_models as f
src=pathlib.Path("tensor_cuda/src/kernels.cu").read_text()
# DeMillo, Lipton and Sayward (1978), in-memory source sensitivity.
old="int64_t j = (int64_t)lo + tid"
for label,code in [("F",src), ("minus",src.replace(old,old.replace("+","-"),1)),
                   ("bound",src.replace("j < hi; j += nt","j < lo; j += nt",1)),
                   ("gather",src.replace("lo = mid + 1; else hi = mid;", "lo = mid; else hi = mid;",1))]:
    if label!="F": assert code!=src
    rows=[r for r in f.run(code) if not r.get("info_only")]
    print(label,len(rows),len(f.summary(rows)),all(r["match_ok"] and r["in_range"] for r in rows),
          min(r["j_first"] for r in rows if "j_first" in r),
          all(r["equals_reference_where_defined"] for r in rows if r["site"]=="apa_qg_kernel:mid"))
# Bloch (2006) midpoint and CERT INT32-C range checks, exact host integers.
I=2**31-1
for k in f.SAMPLE:
    t=(k-1)//16*16
    print("K, last tile, max lane, exit",k,t,t+15,t+16)
lo,hi=805306369,1610612736
print("midpoint",lo+(hi-lo)//2,(lo+hi)//2)
print("blend S-1+2, max exit",I-1+2,I-1+256)
for row0,S,Lq,i in [(2**63-1,1,1,0),(2**63-1,2,2,1),(-2**63,1,3,0),(I,I,1,I-1)]:
    a=row0+i
    b=S-Lq+a+1
    w=(b+2**63)%2**64-2**63
    print("row0 S Lq i abs_i valid_hi exact_hi wrap_hi",row0,S,Lq,i,a,b,min(S,max(0,b)),min(S,max(0,w)))
PY
```

```text
F 152 19 True 0 True
minus 152 19 True -255 True
bound 148 19 True 0 True
gather 152 19 True 0 True
K, last tile, max lane, exit 2147483647 2147483632 2147483647 2147483648
K, last tile, max lane, exit 2147483646 2147483632 2147483647 2147483648
K, last tile, max lane, exit 2147483392 2147483376 2147483391 2147483392
K, last tile, max lane, exit 2147483631 2147483616 2147483631 2147483632
midpoint 1207959552 1207959552
blend S-1+2, max exit 2147483648 2147483902
row0 S Lq i abs_i valid_hi exact_hi wrap_hi 9223372036854775807 1 1 0 9223372036854775807 9223372036854775808 1 0
row0 S Lq i abs_i valid_hi exact_hi wrap_hi 9223372036854775807 2 2 1 9223372036854775808 9223372036854775809 2 0
row0 S Lq i abs_i valid_hi exact_hi wrap_hi -9223372036854775808 1 3 0 -9223372036854775808 -9223372036854775809 0 1
row0 S Lq i abs_i valid_hi exact_hi wrap_hi 2147483647 2147483647 1 2147483646 4294967293 6442450940 2147483647 2147483647
```

### P4 · exit 0

```sh
TMPDIR=/tmp/narrowf1rev2_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 120 nice -n 19 python3 -I -B - <<'PY'
import sys, pathlib, hashlib
p = pathlib.Path("tensor_cuda/build-narrowf1/F/build/module").resolve()
sys.path[:0] = [str(p), "tensor_cuda", "scripts"]
import _tensor_cuda as c
lib = pathlib.Path(c.__file__)
sha = hashlib.sha256(lib.read_bytes()).hexdigest()
assert lib.parent == p and sha == "d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0"
print(sha)
E = lambda s,d="float16": c.empty(s,d,"cpu")
import narrowf1_models as f, narrowi1_models as m
# Myers (1979) boundary analysis. Match the B source selected by test_narrow_f1_models.py.
src=pathlib.Path("tensor_cuda/src/kernels.cu").read_text()
b=pathlib.Path("tensor_cuda/build-narrowi1/B/src_root/tensor_cuda/src/kernels.cu").read_text()
sites=f.summary(f.run(b))
bad=[s for s,v in sites.items() if v["rev1b_out_of_range"]]
print("B sites, REV1B overflow sites",len(sites),len(bad),bad)
# Zero M,N isolate the same weight-validation and guard order with no data.
for mid in ("D4","D6c","D8c"):
    for x in m.run_model(src,mid)["rows"]:
        if x["value"] not in (4294967295,4294967301): continue
        o=x["operands"]
        K,G,gs=o["K"],o["G"],o["group_size"]
        print(mid,K,"model reaches",x["reaches_own_check"],"own refuses",x["own_check_refuses"])
        if mid!="D8c":
            print("packed int4 width quotient,remainder",divmod(K,2))
            continue
        try: c.intn_linear_fused(E([0,K]),E([0,o["bytes"]],"uint8"),E([0,G]),E([0]),2,K,gs)
        except RuntimeError as e: print(str(e))
        else: raise AssertionError
for n in (2**31-1,2**31):
    for fn in (lambda:c.mxfp4_linear(E([n,0]),E([0,0,16],"uint8"),E([0,0],"uint8")),
               lambda:c.mxfp4_linear_expert(E([0,0]),E([1,n,0,16],"uint8"),E([1,n,0],"uint8"),0)):
        try: print("MX",fn().shape)
        except RuntimeError as e: print(str(e))
try: c.intn_linear_fused(E([0,0]),E([0,0],"uint8"),E([0,0]),E([0]),2,0,1)
except RuntimeError as e: print(str(e))
PY
```

```text
d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0
B sites, REV1B overflow sites 19 15 ['apa_qg_kernel:mid', 'apa_blend_softmax_kernel2#0', 'apa_blend_softmax_kernel2#1', 'apa_blend_softmax_kernel2#2', 'apa_blend_softmax_kernel2#3', 'apa_blend_softmax_kernel2#4', 'apa_blend_softmax_kernel2#5', 'apa_blend_softmax_sink_kernel#0', 'apa_blend_softmax_sink_kernel#1', 'apa_blend_softmax_sink_kernel#2', 'apa_blend_softmax_sink_kernel#3', 'apa_blend_softmax_sink_kernel#4', 'apa_blend_softmax_sink_kernel#5', 'int4_gemm_fused_kernel:k0', 'intn_gemm_fused_kernel:k0']
D4 4294967295 model reaches True own refuses True
packed int4 width quotient,remainder (2147483647, 1)
D4 4294967301 model reaches True own refuses True
packed int4 width quotient,remainder (2147483650, 1)
D6c 4294967295 model reaches False own refuses True
packed int4 width quotient,remainder (2147483647, 1)
D6c 4294967301 model reaches False own refuses True
packed int4 width quotient,remainder (2147483650, 1)
D8c 4294967295 model reaches False own refuses True
intn_linear_fused: G = in_features / group_size = 4294967295 is outside [0, 2147483647], the range this entry computes in int; refused
D8c 4294967301 model reaches False own refuses True
intn_linear_fused: G = in_features / group_size = 4294967301 is outside [0, 2147483647], the range this entry computes in int; refused
MX (2147483647, 0)
MX (0, 2147483647)
mxfp4_linear: M (rows of x) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
mxfp4_linear_expert: N (blocks' output rows) = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused
intn_linear_fused: in_features must be > 0
```

## Files read

- Supplied AGENTS instructions and dispatch, `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/{NARROW_F1_REV1B_FIXES,NARROW_I1_REFUSE_NARROWED_EXTENTS}.md`, `artifacts/narrowi1_rev1/{REPORT.md,findings.json}`, `artifacts/narrowf1/MUTANTS.json` (device registration).
- `tensor_cuda/src/{bindings.cpp,kernels.cu,ops.cpp,matmul.cu,gemm_apa.cu}`, `tensor_cuda/include/tc/{autograd,core}.h`, `tensor_cuda/tensor_cuda/{__init__,quant}.py`, `scripts/narrow{i1,f1}_{models,rows}.py`, `tensor_cuda/tests/test_narrow_{i1,f1}_models.py`. Package-wide caller search and imports, permitted package and test files for L58 only beyond those reads.
- `tensor_cuda/build-narrowi1/B/src_root/tensor_cuda/src/kernels.cu`, `tensor_cuda/build-narrowf1/F/build/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`.
- `/mnt/ForgeRealm/GraftRepository/core/{mistral7b,gpt_oss20b,gemma4,qwen38}_tc.py` and `/mnt/ForgeRealm/GRAPA-Native-LLM/grapa/codebooks.py` at the named calls and operand construction.

## Prior art

Myers (1979) supplied boundary analysis, DeMillo, Lipton and Sayward (1978) supplied mutation testing, and Bloch (2006) supplied the midpoint identity. CERT C INT31-C/INT32-C (2016), ISO C++17 (2017) and NVIDIA’s CUDA C++ Programming Guide (12.6, 2024) inform the range and launch checks. The witnesses and substitutions are review-specific. External references unverified — lead to check “Myers boundary value analysis”, “DeMillo Lipton Sayward mutation testing”, “Bloch binary search midpoint”, “CERT INT31-C INT32-C”, “C++17 signed overflow” and “CUDA 12.6 grid dimensions”.
