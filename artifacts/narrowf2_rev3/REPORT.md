# NARROW-F2-REV3 · 91b8d4e25 → 913705aff

**RED on model validity.** No new product defect or refusal found. All six REV2 substitutions fail. R2-M1 remains partly open under R-G2.

## Findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| BLOCKING | — | — | None found |
| MAJOR | R3-M1 | `scripts/narrowi1_models.py:125` | An unparsed throw can hide the first refusal. |
| MINOR | R3-T1 | `scripts/narrowf2_row0_model.py:86` | A conditional clamp can count as unconditional. |
| MINOR | R3-T2 | `scripts/narrowf2_row0_model.py:108` | The parsed local-row divisor is ignored. |
| MINOR | R3-T3 | `scripts/narrowf2_row0_model.py:160` | The upper saturation proof overstates its margin by one. |
| MINOR | R3-T4 | `scripts/narrowf1_models.py:229` | The blend parser can change C++ comparison precedence. |
| NIT | — | — | None found |

## Answers

1. **REV2 dispositions.** R2-B1, R2-T1, R2-T2 and R2-N1 are fixed as ruled for the reported failures. R2-M1 is partly open. The models reject all six substitutions, but an earlier throw can still pass as a metadata check (`narrowi1_models.py:125,295`, P4).
2. **Saturation.** Both clamps at `kernels.cu:4501,4661` precede every bounded launch. With M = INT_MAX and B = 2³³, the minimum upper margin is B − M + 1 and the maximum lower endpoint is −B + 2M − 1. Thus both tails preserve exact `hi` and `lo` for every int64 offset (`:4397–4401,4542–4546`, P1). No accepted call is newly refused or changes a defined result. GPU bitwise identity and SASS were not checked.
3. **Consumers.** All three named GRM calls pass `row0=i` from `range(0,L,blk)` (`mistral7b_tc.py:275,283–284,293,298–299`, `gpt_oss20b_tc.py:483,492–494`). Accepted bounded calls have 0 ≤ i < L = Lq ≤ INT_MAX. Noncausal calls ignore the offset. Package wrappers forward it unchanged, defaulting to zero (`__init__.py:1342–1375`).
4. **Models.** P2 found 86 live rows across 18 models, 68 first refusals and six explicit skips. Every model requires a reached refusal (`narrowi1_models.py:303–322`). All six substitutions failed, including both D8c values. Unknown blend bounds fail. Unknown throws can still pass, and K1 can credit a skipped clamp. P4–P6 demonstrate the limits.
5. **New defects.** One MAJOR and four MINOR model findings. The wrong-result and out-of-range scenarios require substitutions. None was found in the shipped product diff.

## Probe commands and exits

Each command received the Python input reproduced in REPORT.md.

| Probe | Command | Exit |
|---|---|---|
| P1 · Exact endpoints and F/G source | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P1` | 0 |
| P2 · Reachability and REV2 substitutions | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P2` | 0 |
| P3 · Build G CPU entries | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P3` | 0 |
| P4 · Unknown exits and blend bound | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P4` | 0 |
| P5 · Clamp and divisor variants | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P5` | 0 |
| P6 · Sink comparison precedence | `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P6` | 0 |

## Files read

- Supplied instructions and dispatch, `/mnt/ForgeRealm/HOUSE_RULES.md`, `orders/NARROW_F2_REV2_FIXES.md`, `artifacts/narrowf1_rev2/{REPORT.md,findings.json}`.
- `tensor_cuda/src/{kernels.cu,bindings.cpp}`, `scripts/{narrowi1_models,narrowf1_models,narrowf2_row0_model}.py`, `tensor_cuda/tests/test_narrow_f2_{models,row0}.py`, `tensor_cuda/tensor_cuda/__init__.py`. Package search and L58 grep over permitted package and test files.
- `/mnt/ForgeRealm/GraftRepository/core/{mistral7b,gpt_oss20b}_tc.py` for the named calls.
- `tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu`, `tensor_cuda/build-narrowf2/G/build/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`, and both REV3 outputs for verification.

## Q1 · Rulings and fixing lines

Quotes come from `orders/NARROW_F2_REV2_FIXES.md`. K = `kernels.cu`, I = `narrowi1_models.py`, F = `narrowf1_models.py`.

| REV2 | Ruling | Disposition and source |
|---|---|---|
| R2-B1 | R-G1:49–53 “saturate `row0` on the host before launch” | Fixed as ruled. K:4473 `constexpr int64_t kBlendRow0Bound = int64_t(1) << 33;` and K:4501,4661 `row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);` |
| R2-M1 | R-G2:58–64 “every model row checks that its target check is the first refusal for its sampled operand” | Partly open. I:238,247,251 use `K=2 * v, gs=2` or `gs=gs_for_k(v)`. I:306 checks `elif differs and not r["target_is_first_refusal"]:`. I:125 still assumes “precondition on tensor metadata” for any unknown throw. |
| R2-T1 | R-G3:65–67 “An unknown bound is a FAIL, never `S`.” | Fixed as ruled for REV2. F:247,268,308 `bv, bev = eval_or_none(bound, env)` and `if j0 < 0 or jl >= S:`. R3-T4 concerns a newly accepted compound expression. |
| R2-T2 | R-G4:68–70 “evaluates the update expressions parsed from the source” and “requires the search to converge within the step cap” | Fixed as ruled. F:181,187,209,211,214,225 use `inc.eval(lo_expr)`, `inc.eval(hi_expr)`, `converged = lo >= hi and steps <= cap` and `lo == target`. |
| R2-N1 | N1:71 “the G5 docstring points to the current verdict directory” | Fixed as ruled. I:15 `artifacts/narrowf1/gpu/<line>/VERDICT.json` agrees with I:329 `"artifacts/narrowf1/gpu", line.lower(), "VERDICT.json"`. |

## Q2 · Endpoint proof and control flow

Source reasoning for 91b8d4e25 → 913705aff. The only six product additions are K:4471–4474,4501,4661. No device expression changed. The two calls bind int64 row0 without narrowing it, with int bounds on Lq and window (bindings.cpp:79–84,2658–2678). K:103–107,4493,4500,4656,4660 bound S and launched rows. A positive row count gives a positive chunk divisor no greater than the row count, including the rank-one fallback at K:4491. Thus 0 ≤ i_local ≤ M−1. Plain empty inputs return at K:4498. The proof includes S=0 because the sink entry can reach its dispatch with zero columns.

K:4501 precedes K:4502–4516 and K:4661 precedes K:4662–4675. Each float dispatch passes that same local row0 to its only true instantiation (K:4508–4511,4667–4670). Earlier exits never launch. With Lq ≤ 0 the false instantiations omit the only uses at K:4396–4402,4541–4547. Changing a discarded argument cannot alter their result.

For 0 ≤ S ≤ M, 1 ≤ Lq ≤ M, write v(r) = S − Lq + (r + i_local) + 1. On [−B,B] saturation is the identity. For r ≥ B, v(r) − S ≥ B − M + 1 = 6442450946. At and above B, hi = S. For r ≤ −B, v(r) ≤ −B + 2M − 1 = −4294967299. At and below −B, hi = 0. Following saturation, the magnitudes of all int64 intermediates are bounded by B + 2M = 12884901886. S is widened before subtraction. A positive window gives −M ≤ hi − window ≤ M−1 in int. Otherwise lo is zero without subtraction. Thus both endpoints coincide with the exact ones, including offsets for which F overflowed. This preserves the columns, masks and floating operations on F’s defined domain (K:4406,4430,4455–4459,4551,4589,4627–4631). R-G5:72–75 is supported here at source level only.

P1 made 12672 independent comparisons counting repeated boundary cases. REV2’s four (hi,lo) pairs were (1,0), (2,0), (0,0), (2147483647,0). Each G source model passed 12415 cases. Each F copy failed 880, including the first three REV2 cases. K1 in test_narrow_f2_row0.py:39–74 checks parse success, sample and proof results, explicit operands and the copied F source when present. The F copy existed. P5 found genuine failures for a dropped clamp and ±2³¹. No observed device output is inferred from signed overflow.

## Q3 · Operand census

| Caller | row0 | Other operands |
|---|---|---|
| tensor_cuda/tensor_cuda/__init__.py:1342,1359 | plain argument, default 0 | forwards Lq, window |
| tensor_cuda/tensor_cuda/__init__.py:1362,1375 | sink argument, default 0 | forwards Lq, window |
| GRM mistral7b_tc.py:264,275–284 | MQA i | L if causal else 0, window 0 |
| GRM mistral7b_tc.py:293–299 | other branch i | L if causal else 0, window 0 |
| GRM gpt_oss20b_tc.py:479–494 | sink i | L if causal else 0, configured sliding window or 0 |

No other package caller found. The named GRM calls tile the query dimension, so the accepted bounded case is strictly inside ±B. The noncausal Lq=0 sentinel does not itself bound L. No claim that an arbitrary noncausal shape or a direct package caller must pass an in-range offset is needed. Consumer reads were restricted to the named GRM files.

## Q4 · Model evidence

P2 checked the actual operand values as well as reach and status. I:180–199,238–260,279–288 exclude three odd D6c K values and three D10c nonmultiples of 32, marking each unreached. These constraints follow from K:4739–4743,5617. D6c and D10c add the largest representable values below M. I:289–322 requires the target to be reached on fitting controls too. A later refusal is allowed there. K:4911–4915,5370–5374,5620–5623 give the numeric guard order. K:5186–5193 requires a positive divisible K for intn. P3 used M=N=0 to isolate real G and K precedence without storage. Its empty blend calls check scalar acceptance and empty results only.

The two new model test groups in test_narrow_f2_models.py:66–97 require live refusals, group sizes above one on the specified rows, nonempty matched sites, interval rows and converged searches. Lines 100–148 require unique replacements and a failure result. P2 replayed the semantic substitutions without relying on the markers. F:178–225 evaluates both updates. F:229–328 checks starts and ends, then coverage by residue modulo 256. P2 observed 240 interval rows for twelve loops and 24 search rows across eight sizes and three paths. The 406 gated rows also include the existing tile checks. These are finite checks. They cannot establish general C++ equivalence.

| REV2 substitution | P2 observation |
|---|---|
| D8c old group rule | G wins at 4294967295 and 4294967301. P3 confirms K wins instead with gs=3. |
| D4 checks K | The fitting G=M control has K=2M and incorrectly refuses. |
| D2 returns bulk before S | Four oversized rows become unreached. |
| Plain first loop lo − tid | 24 failing rows, including j=−255. |
| Plain first loop j < lo | 16 interval failures, including a missing singleton. |
| Gather lo = mid | 16 failures including loss of progress at the step cap. |

Additional controls in P2 rejected an unknown bound and the wrong hi update. The count of failing rows is per substitution. A probe exit of zero means the probe completed, including where it exposed a false pass.

## Q5 · Producing paths

### R3-M1 · MAJOR · scripts/narrowi1_models.py:125

Before kernels.cu:4493 insert `if (S > 2147483647LL) throw std::runtime_error("early");`. D2 with S=2147483648 takes that throw before the S check. The model credits the S check anyway.

P4. Lines 107–113 return None for the C++ LL suffix. Lines 124–125 classify every such throw as a metadata precondition. Lines 294–306 exclude it from blocked exits. Both i_pass and target_is_first_refusal are True. Removing LL makes i_pass False. test_narrow_f2_models.py:66–76 accepts the false result.

### R3-T1 · MINOR · scripts/narrowf2_row0_model.py:86

Insert `if (Lq <= 0)` on the line immediately before kernels.cu:4501 without braces. The bounded launch skips the clamp. With S=Lq=1, row0=INT64_MAX and r=0 the final +1 at :4399 overflows.

P5 conditional. Lines 76–96 check text and brace depth. Lines 123–124 apply the clamp to every operand. All 12415 plain rows, four proof rows and four REV2 cases pass. test_narrow_f2_row0.py:39–61 uses the same result. The shipped clamp is unconditional.

### R3-T2 · MINOR · scripts/narrowf2_row0_model.py:108

Change `r % Lchunk` at kernels.cu:4397 to `r % S`. With plain shape [2,1], r=1, Lq=2, row0=window=0, the correct i_local=1 gives hi=1. The substituted i_local=0 gives hi=0 and masks the only column at :4456.

P5 divisor. Lines 105–111 accept S as a nonempty match. Lines 121–128 inject the sample i directly. The model passes with zero failed rows. This limits what K1 says about deriving i_local, even though its endpoint arithmetic for a supplied i is correct.

### R3-T3 · MINOR · scripts/narrowf2_row0_model.py:160

Use upper bound INT_MAX-2 with lower bound -2^33. At S=1, Lq=INT_MAX, i=0 and row0=INT_MAX-1, hi changes from 1 to 0. The first proof still reports margin 0 and holds=True.

P1 and P5 tight. Lines 160,163–164 compute upper+2-INT_MAX for the stated upper+1-INT_MAX. All four proof predicates pass but 270 sampled rows fail. At 2^33 the true margin is 6442450946 and the reported value is 6442450947. No overall false pass for this mutation.

### R3-T4 · MINOR · scripts/narrowf1_models.py:229

At kernels.cu:4551 substitute `j < hi | hi` in the first sink loop. For [1,1,1,1], Lq=1, row0=window=0, hi=S=1. C++ evaluates `(j < hi) | hi`, true even at j=256. The mutant would read outside the row at :4552. The model evaluates `j < (hi | hi)` and stops.

P4 and P6. Lines 229,247,260–277,308–315 evaluate the entire suffix as a bound. All 28 affected rows including 20 intervals pass, as do all 402 gated rows. The analogous & variant omits all iterations for even hi. test_narrow_f2_models.py:86–97 accepts these rows. This concerns substituted source only.

**Not claimed fixed.** R-G2’s general first-refusal requirement. The new model findings do not establish a defect in the live CUDA code. No change was made to the implementation, tests, orders or evidence from other seats.

## Review record

The supplied dispatch registers this read-only confirm. Evidence classes are source review, integer reasoning and CPU probes. The scoped diff was six files, 676 insertions and 38 deletions. The same paths had an empty worktree diff against 913705aff. The review used the following read commands under `TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 timeout 300s nice -n 19` in the dispatched worktree.

```sh
git --no-optional-locks -C "$PWD" diff 91b8d4e25 913705aff -- tensor_cuda/src tensor_cuda/tests/test_narrow_f2_row0.py tensor_cuda/tests/test_narrow_f2_models.py scripts/narrowi1_models.py scripts/narrowf1_models.py scripts/narrowf2_row0_model.py
git --no-optional-locks -C "$PWD" diff --exit-code 913705aff -- tensor_cuda/src tensor_cuda/tests/test_narrow_f2_row0.py tensor_cuda/tests/test_narrow_f2_models.py scripts/narrowi1_models.py scripts/narrowf1_models.py scripts/narrowf2_row0_model.py
grep -rn --exclude-dir=support --exclude-dir=__pycache__ --exclude='test_narrow_i1_refusals*' --exclude='test_narrow_f1_refusals*' --exclude='test_narrow_f2_refusals*' --exclude='LEDGER*' --exclude='CHANGELOG.md' --exclude-dir=logs "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests
grep -n CUDA_VISIBLE_DEVICES scripts/{narrowf1_models,narrowi1_models,narrowf2_row0_model}.py
```

L58 ran before P1 with L74 exclusions. First grep exit 0, 43 matches across 19 permitted test files and none in the package. Model grep exit 1, no matches. No file with a hit was imported. Build G loaded from the pinned directory and matched sha256 `56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516`. No suite or test file was executed. No GPU runs, staged-line audit, SASS comparison, GEMM attention review, speed or promotion checks under this diff-only order. The Build F comparison uses its copied source only. The G5 path check concerns agreement with the comparator, with no verdict files opened.

The two written files are `artifacts/narrowf2_rev3/REPORT.md` and `artifacts/narrowf2_rev3/findings.json`. Scratch directory `/tmp/narrowf2rev3_scratch/` is empty. No deletions or files to reclaim. No separate ledger or changelog writes under this dispatch.

## Probe transcripts

### P1 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P1 <<'PY'
# Myers (1979) boundaries, CERT INT32-C (2016) signed ranges. REV3 endpoints.
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
import narrowf2_row0_model as m
M,B,A,Z=2**31-1,2**33,-2**63,2**63-1
def endpoint(r,s,q,i,w):
    h=max(0,min(s,(s-q)+(r+i)+1))
    return h,max(0,h-w) if w>0 else 0
n=0
for s,q,i,w in product([0,1,2,3,M-1,M],[1,2,3,M],[0,1,M-2,M-1],[-M-1,-1,0,1,7,M]):
    for c in (A,Z,-B,B,s-q,q-s-i-1,q-i-1,0):
        for r in range(max(A,c-1),min(Z,c+1)+1):
            t=max(-B,min(B,r))
            assert all(A<=v<=Z for v in (t+i,s-q,s-q+t+i,s-q+t+i+1))
            assert endpoint(t,s,q,i,w)==endpoint(r,s,q,i,w)
            n+=1
print("exact comparisons",n,"REV2",[endpoint(*p) for p in m.REV2])
print("min upper margin, max lower endpoint",B-M+1,-B+2*M-1)
for path in ("tensor_cuda/src/kernels.cu","tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu"):
    res=m.run(Path(path).read_text())
    for name,e in res["entries"].items():
        print(path,name,e["sample_rows"],e["rows_failing"],e["pass"],
              [m.check(res,name,*p)[0] for p in m.REV2],[p.get("value") for p in e["proofs"]])
PY
```

```text
exact comparisons 12672 REV2 [(1, 0), (2, 0), (0, 0), (2147483647, 0)]
min upper margin, max lower endpoint 6442450946 -4294967299
tensor_cuda/src/kernels.cu apa_blend_softmax 12415 0 True [True, True, True, True] [6442450947, -4294967299, 12884901886, None]
tensor_cuda/src/kernels.cu apa_blend_softmax_sink 12415 0 True [True, True, True, True] [6442450947, -4294967299, 12884901886, None]
tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu apa_blend_softmax 12415 880 False [False, False, False, True] [None]
tensor_cuda/build-narrowf1/F/src_root/tensor_cuda/src/kernels.cu apa_blend_softmax_sink 12415 880 False [False, False, False, True] [None]
```

### P2 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P2 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"scripts")
import narrowi1_models as i, narrowf1_models as f
s=Path("tensor_cuda/src/kernels.cu").read_text()
d='  check_int_value("apa_blend_softmax", "S'
# DeMillo, Lipton and Sayward (1978), REV2 substitutions in memory.
rows=[]
for mid in i.MODELS:
    m=i.run_model(s,mid)
    assert m["i_pass"] and m["reached_refusing_rows"]
    live=[r for r in m["rows"] if "skipped" not in r]
    rows+=live
    assert all(r["reaches_own_check"] and r["own_check_value"]==r["value"] and
               r["target_is_first_refusal"]==r["differs"] for r in live)
    if mid in ("D4","D6c","D8c","D8e"):
        print(mid,[(r["value"],r["operands"]["group_size"]) for r in live])
    for r in m["rows"]:
        if "skipped" in r:
            assert not r["reaches_own_check"]
            print("skip",mid,r["value"],r["skipped"])
print("models/live/first",len(i.MODELS),len(rows),sum(r["target_is_first_refusal"] for r in rows))
a=[r for r in f.run(s) if not r.get("info_only")]
assert all(r["match_ok"] and r["in_range"] for r in a)
print("sites/rows/interval/search",len(f.summary(a)),len(a),sum(r.get("kind")=="interval" for r in a),sum("converged" in r for r in a))
g='"G = K / group_size", K / group_size);'
assert s.count(g)==s.count(d)==1
for mid,code,mk in [("D8c",s,lambda v:i.intn_ops(K=v,gs=1 if v%(1<<30) else 1<<30)),
                    ("D4",s.replace(g,'"G = K / group_size", K);'),None),
                    ("D2",s.replace(d,'  if (S > 2147483647) return bulk;\n'+d),None)]:
    m=i.run_model(code,mid,mk)
    print(mid,m["i_pass"],[(r["value"],r["refused_by"],r["reaches_own_check"]) for r in m["rows"] if "violation" in r])
loop="int64_t j = (int64_t)lo + tid; j < hi;"
upd="lo = mid + 1; else hi = mid;"
for x,y in [(loop,loop.replace("+","-")),(loop,loop.replace("hi","lo")),(upd,upd.replace(" + 1","")),
            (loop,loop.replace("hi","unknown")),(upd,upd.replace("hi = mid","hi = mid + 1"))]:
    assert x in s
    a=[r for r in f.run(s.replace(x,y,1)) if not r["in_range"] and not r.get("info_only")]
    print(y,len(a),a[0]["site"],a[0]["events"][0])
PY
```

```text
D4 [(2147483647, 2), (2147483648, 2), (4294967295, 2), (4294967296, 2), (4294967301, 2)]
D6c [(2147483648, 1073741824), (4294967296, 1073741824), (2147483646, 2)]
skip D6c 2147483647 odd K is impossible for int4 (K = 2 * packed.shape[1])
skip D6c 4294967295 odd K is impossible for int4 (K = 2 * packed.shape[1])
skip D6c 4294967301 odd K is impossible for int4 (K = 2 * packed.shape[1])
D8c [(2147483647, 2147483647), (2147483648, 1073741824), (4294967295, 3), (4294967296, 1073741824), (4294967301, 3)]
D8e [(2147483647, 2), (2147483648, 2), (4294967295, 2), (4294967296, 2), (4294967301, 2)]
skip D10c 2147483647 operand not representable (K = 32 * G)
skip D10c 4294967295 operand not representable (K = 32 * G)
skip D10c 4294967301 operand not representable (K = 32 * G)
models/live/first 18 86 68
sites/rows/interval/search 19 406 240 24
D8c False [(4294967295, 'G = in_features / group_size', False), (4294967301, 'G = in_features / group_size', False)]
D4 False [(2147483647, 'G = K / group_size', True)]
D2 False [(2147483648, 'S = bulk.shape[-1]', False), (4294967295, 'S = bulk.shape[-1]', False), (4294967296, 'S = bulk.shape[-1]', False), (4294967301, 'S = bulk.shape[-1]', False)]
int64_t j = (int64_t)lo - tid; j < hi; 24 apa_blend_softmax_kernel2#0 {'event': 'index outside [0, S)', 'j_first': -255, 'j_last': 2147483393, 'S': 2147483647}
int64_t j = (int64_t)lo + tid; j < lo; 16 apa_blend_softmax_kernel2#0 {'event': 'loop interval differs from the registered interval', 'expected': [2147483646, 2147483647], 'bound_evaluated': 2147483646, 'min_start': 2147483646, 'max_start': 2147483901}
lo = mid; else hi = mid; 16 apa_qg_kernel:mid {'event': 'search does not converge within the step cap', 'cap': 31, 'lo': 2147483646, 'hi': 2147483647}
int64_t j = (int64_t)lo + tid; j < unknown; 28 apa_blend_softmax_kernel2#0 {'event': 'expression not understood', 'expression': 'unknown', 'error': "'unknown identifier unknown'"}
lo = mid + 1; else hi = mid + 1; 15 apa_qg_kernel:mid {'event': 'search does not converge within the step cap', 'cap': 31, 'lo': 0, 'hi': 2}
```

### P3 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P3 <<'PY'
# Myers (1979) boundary values. REV3 holds M=N=0 for guard precedence only.
import sys, hashlib
from pathlib import Path
p=Path("tensor_cuda/build-narrowf2/G/build/module").resolve()
sys.path.insert(0,str(p))
import _tensor_cuda as c
lib=Path(c.__file__)
sha=hashlib.sha256(lib.read_bytes()).hexdigest()
assert lib.parent==p and sha=="56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516"
print(sha)
def E(shape,d="float16"): return c.empty(shape,d,"cpu")
for r in (-2**63,-2**33-1,2**33+1,2**63-1):
    a,b=E([0,1]),E([0,1,1,1])
    print(r,c.apa_blend_softmax(a,a,0.,1,r,0).shape,
          c.apa_blend_softmax_sink(b,b,E([1]),0.,1,r,0).shape)
for k in (4294967295,4294967301):
    for gs in (1,3):
        try: c.intn_linear_fused(E([0,k]),E([0,(2*k+7)//8],"uint8"),E([0,k//gs]),E([0]),2,k,gs)
        except RuntimeError as e: print(k,gs,str(e))
        else: raise AssertionError
PY
```

```text
56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516
-9223372036854775808 (0, 1) (0, 1, 1, 1)
-8589934593 (0, 1) (0, 1, 1, 1)
8589934593 (0, 1) (0, 1, 1, 1)
9223372036854775807 (0, 1) (0, 1, 1, 1)
4294967295 1 intn_linear_fused: G = in_features / group_size = 4294967295 is outside [0, 2147483647], the range this entry computes in int; refused
4294967295 3 intn_linear_fused: K = in_features = 4294967295 is outside [0, 2147483647], the range this entry computes in int; refused
4294967301 1 intn_linear_fused: G = in_features / group_size = 4294967301 is outside [0, 2147483647], the range this entry computes in int; refused
4294967301 3 intn_linear_fused: K = in_features = 4294967301 is outside [0, 2147483647], the range this entry computes in int; refused
```

### P4 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P4 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"scripts")
import narrowi1_models as i, narrowf1_models as f
s=Path("tensor_cuda/src/kernels.cu").read_text()
d='  check_int_value("apa_blend_softmax", "S'
# DeMillo, Lipton and Sayward (1978). REV3 variants on first refusal and bound semantics.
for stmt in ['if (S > 2147483647LL) throw std::runtime_error("early");',
             'if (S > 2147483647LL) return bulk;',
             'if (S > 2147483647) throw std::runtime_error("early");']:
    assert s.count(d)==1
    res=i.run_model(s.replace(d,"  "+stmt+"\n"+d),"D2")
    r=res["rows"][1]
    print(stmt,res["i_pass"],r["value"],r["early_exits"][-1],r["target_is_first_refusal"])
k="apa_blend_softmax_sink_kernel"
a,b=f.kernel_body(s,k)
x=s[:a]+s[a:b].replace("j < hi;","j < hi & hi;",1)+s[b:]
rows=[r for r in f.blend_rows(x,k) if r["site"]==k+"#0"]
assert x!=s and rows
print(rows[0]["bound"],len(rows),all(r["match_ok"] and r["in_range"] for r in rows))
h=2147483646
print("expected nonempty, modeled bound, actual first condition",0<h,h&h,(0<h)&h)
PY
```

```text
if (S > 2147483647LL) throw std::runtime_error("early"); True 2147483648 {'kind': 'throw', 'condition': 'S > 2147483647LL', 'verdict': 'precondition on tensor metadata'} True
if (S > 2147483647LL) return bulk; False 2147483648 {'kind': 'return', 'condition': 'S > 2147483647LL', 'verdict': 'unknown'} False
if (S > 2147483647) throw std::runtime_error("early"); False 2147483648 {'kind': 'throw', 'condition': 'S > 2147483647', 'verdict': 'taken'} False
hi & hi 28 True
expected nonempty, modeled bound, actual first condition True 2147483646 0
```

### P5 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P5 <<'PY'
# DeMillo, Lipton and Sayward (1978) mutations, Myers (1979) boundary neighbors.
import sys
from pathlib import Path
sys.path.insert(0,"scripts")
import narrowf2_row0_model as m
s=Path("tensor_cuda/src/kernels.cu").read_text()
cl="  row0 = std::clamp<int64_t>"
M=m.INT_MAX
for name,old,new in [("conditional",cl,"  if (Lq <= 0)\n  "+cl),
                     ("divisor","int i_local = r % Lchunk;","int i_local = r % S;"),
                     ("tight","-kBlendRow0Bound, kBlendRow0Bound","-kBlendRow0Bound, 2147483645"),
                     ("dropped","  row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);",""),
                     ("small","int64_t(1) << 33","int64_t(1) << 31")]:
    assert old in s
    res=m.run(s.replace(old,new,1))
    key="apa_blend_softmax"
    e=res["entries"][key]
    print(name,res["pass"],e["rows_failing"],e["kernel"]["i_local"],e["proofs"][0].get("value"),
          [p["holds"] for p in e["proofs"]],[m.check(res,key,*p)[0] for p in m.REV2])
print("r=1 Lchunk=2 S=1 Lq=2",m.exact(0,1,2,1%2,0),m.exact(0,1,2,1%1,0))
print("tight",M-2-M+1,m.exact(M-2,1,M,0,0),m.exact(M-1,1,M,0,0))
PY
```

```text
conditional True 0 Lchunk 6442450947 [True, True, True, True] [True, True, True, True]
divisor True 0 S 6442450947 [True, True, True, True] [True, True, True, True]
tight False 270 Lchunk 0 [True, True, True, True] [True, True, True, True]
dropped False 880 Lchunk None [False] [False, False, False, True]
small False 665 Lchunk 3 [True, False, True, True] [True, True, True, True]
r=1 Lchunk=2 S=1 Lq=2 (1, 0) (0, 0)
tight -1 (0, 0) (1, 0)
```

### P6 · exit 0

```sh
TMPDIR=/tmp/narrowf2rev3_scratch CUDA_VISIBLE_DEVICES=99 OPENBLAS_NUM_THREADS=1 timeout 300s nice -n 19 python3 -I -B - P6 <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,"scripts")
import narrowi1_models as i, narrowf1_models as f
s=Path("tensor_cuda/src/kernels.cu").read_text()
d='  check_int_value("apa_blend_softmax", "S'
# DeMillo, Lipton and Sayward (1978), C++17 operator precedence. REV3 sink case.
k="apa_blend_softmax_sink_kernel"
a,b=f.kernel_body(s,k)
code=s[:a]+s[a:b].replace("j < hi;","j < hi | hi;",1)+s[b:]
assert code!=s
rows=[r for r in f.run(code) if not r.get("info_only")]
site=[r for r in rows if r["site"]==k+"#0"]
print("gated",len(rows),all(r["match_ok"] and r["in_range"] for r in rows),
      "sink",site[0]["bound"],len(site),sum(r.get("kind")=="interval" for r in site))
for h in (1,2147483646):
    j=((h+255)//256)*256
    print("S=hi, first excluded lane-0 j, model, C++",h,j,j<(h|h),bool((j<h)|h))
PY
```

```text
gated 402 True sink hi | hi 28 20
S=hi, first excluded lane-0 j, model, C++ 1 256 False True
S=hi, first excluded lane-0 j, model, C++ 2147483646 2147483648 False True
```

## Prior art

Myers (1979) supplied boundary analysis and DeMillo, Lipton and Sayward (1978) supplied mutation testing. CERT C INT32-C (2016) and ISO C++17 (2017) informed the range and precedence checks. REV2 supplied the six substitutions. The additional witnesses and independent bounds are specific to this review. External references unverified — lead to check “Myers boundary value analysis”, “DeMillo Lipton Sayward mutation testing”, “CERT INT32-C” and “C++17 relational bitwise precedence”.
