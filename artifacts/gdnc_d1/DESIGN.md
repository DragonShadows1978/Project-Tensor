# ENG-GDNC-D1 · Chunked Gated DeltaNet training design

CPU design only. The reference agrees numerically with its comparators. The registered suite is RED. See G1.json, FLOOR.json and Risks and open questions. No device fit or serving result has been established.

## The math

Follow ENG-DNPF1 gated_delta_token (tensor_cuda/src/kernels.cu:9646-9692) and dnpf1_reference.py:28-43. Axes are B,L,Hk,Dk for raw q,k and B,L,H,Dv for v. Gates a,b have axes B,L,H. A_neg and dt_bias are shared by batch and time. State axes are B,H,Dk,Dv. Work below is per batch and value head h, using key head floor(h/(H/Hk)). Vectors at one token are rows. T denotes transpose in the equations. The normalization constant and scale are fixed by the device routine.

    u(x) = x / sqrt(sum(x²) + 1e-6)
    Q = u(q)/sqrt(Dk)                     K = u(k)
    x = a + dt_bias                        g = A_neg logaddexp(0,x)
    alpha = exp(g)                         beta = sigmoid(b)
    Z = alpha Sprev                        e = v - K Z
    U = beta e                             S = Z + Kᵀ U
    Y = Q S

Read after writing. With incoming gradients dY and dS, the token adjoint uses G = dS + Qᵀ dY. Then dQ = dY Sᵀ, dU = K G, dβ = dot(dU,e), dv = β dU, dK = U Gᵀ − dv Zᵀ, dZ = G − Kᵀ dv, dg = sum(dZ ⊙ Z), and dSprev = alpha dZ. Reverse time to reach state0. The recurrent oracle deliberately stores the intermediates.

### Chunked forward

Take up to C valid rows. X denotes this chunk's entry state. With p the cumulative sum of g restarted at each boundary, set r = exp(p), D[i,j] = exp(p[i] − p[j]) for j ≤ i and zero elsewhere. Never exponentiate the upper triangle or divide two cumulative products. F is strictly lower D. Row multiplications by r or β broadcast down the feature columns. Let e_last be the final unit vector, w the last row of D written as a column and l the last index.

    M = I + β ⊙ F ⊙ (K Kᵀ)
    E = V − r ⊙ (K X)
    M U = β ⊙ E
    P = D ⊙ (Q Kᵀ)
    Y = r ⊙ (Q X) + P U
    Sfinal = r[l] X + Kᵀ (w ⊙ U)

Each earlier update contributes its decayed outer product to the next prediction. Moving these terms left gives a unit lower triangular solve, the gated WY form. Readout includes the diagonal. The entry state of the next chunk is Sfinal. Only the state crosses chunks. A partial chunk uses its own final row. The NumPy reference uses a general solve on the triangular matrix.

### Analytic chunked backward

Save references to raw q,k,v,a,b,A_neg,dt_bias and the entry states, including state0 exactly once. No internal token states, normalized inputs or triangular factors survive for this VJP. The user-visible output and final state have separate lifetimes. Use chunked_forward with save=True and pass saved= to chunked_backward. Omitting saved recomputes boundaries too. Replay the equations above in reverse chunk order from the stored entry. Start with G = d_state, use the matching rows T = d_out, and propagate dX as the next G. Here rowsum and colsum return vectors indexed by the respective free axis.

    dP = T Uᵀ
    dU = Pᵀ T + w ⊙ (K G)
    Mᵀ Z = dU
    dM = −strict_lower(Z Uᵀ)
    dV = β ⊙ Z
    dβ = rowsum(Z ⊙ E) + rowsum(dM ⊙ F ⊙ (K Kᵀ))
    dGram = dM ⊙ β ⊙ F
    dQ = (r ⊙ T) Xᵀ + (D ⊙ dP) K
    dK = (w ⊙ U) Gᵀ + (D ⊙ dP)ᵀ Q + (dGram + dGramᵀ) K − (r ⊙ dV) Xᵀ
    dX = r[l] G + Qᵀ (r ⊙ T) − Kᵀ (r ⊙ dV)
    dD = dP ⊙ (Q Kᵀ) + dM ⊙ β ⊙ (K Kᵀ)
    dD[l,:] += rowsum(U ⊙ (K G))ᵀ
    dp = r ⊙ rowsum(T ⊙ (Q X) − dV ⊙ (K X))
    dp[l] += r[l] sum(X ⊙ G)
    dp += rowsum(D ⊙ dD) − colsum(D ⊙ dD)
    dg = reverse_cumsum(dp)

The transpose solve follows from M dU = d(β ⊙ E) − dM U in differential notation. Each log-ratio contributes to both endpoints. The diagonal cancels. Both backward forms finish with da = dg A_neg sigmoid(x), db = dβ β (1−β), dA_neg = sum over batch and time of dg softplus(x), and ddt_bias = sum of da over the same axes. Add shared key-head contributions and divide the query adjoint by sqrt(Dk). For either raw vector z with accumulated adjoint t, return (t − u(z) dot(t,u(z))) / sqrt(sum(z²)+1e-6). Return dX from the first chunk as dstate0.

The fp32 gradient costs in bytes are 4BLHkDk each for q and k, 4BLHDv for v, 4BLH each for a and b, 4H each for A_neg and dt_bias, and 4BHDkDv for state0. The build should support all even if the caller freezes the constants.

## The kernels

This is a proposed launch plan, with no compilation or occupancy result. Choose C=128 from M1.json. Relative to C=64 this halves entry bytes at both measured lengths. It doubles the leading per-token triangular work and quadruples each square scratch plane. The state saving matters most on 4B. Retain C=64 as the build comparison. Accumulate products, reductions, state and solves in fp32, without reduced-mantissa matrix modes. Use gated_delta_token as the per-token forward comparator.

For each chunk in order, stream one chunk of scratch. Let c be its valid length, b = B H, and tiles(m,n) = (ceil(n/32),ceil(m/32),b). Launch dependencies in one stream.

- Prepare Q,K and reciprocal norms on (c,B Hk), one block per row. Prepare β,g,p on (B H), one scan per head. Read grouped Q,K by index.
- Form D,F,M,P with tiles(c,c), then E and the right side with tiles(c,Dv). Solve M U in blocks on (ceil(Dv/32),b). Each block owns disjoint columns, walks diagonal panels of width 16, then updates the remaining rows by tiled products. No block reads another block's unfinished solution.
- Form Y on tiles(c,Dv) and the exit on tiles(Dk,Dv). Store the latter directly into the next boundary or final output. Mask loads and stores beyond valid extents.
- Reverse the chunk order. Replay preparation through P and U. Build dP on tiles(c,c), dU on tiles(c,Dv), then solve the transposed panels in descending order on the same column grid. Form dM,dGram,dD on tiles(c,c), dQ,dK on tiles(c,Dk), dV on tiles(c,Dv) and dX on tiles(Dk,Dv). Split sums into successive launches accumulating into the destination. Reuse dead planes. Keep G unchanged until all readers finish.
- Reduce dβ and the two endpoint sums on (c,b), reduce the final state dot and reverse-scan on (b), then chain gate gradients on (c,b). Reduce shared Q,K adjoints before the norm derivative on (c,B Hk). Reduce parameter partials in a fixed order per head on (H), adding across chunks. No detached boundary.

Resource targets for sm_89 follow the proposed tiling. Use 128 threads per block, a target of at most 96 registers each (12,288 registers per block), and at most 32 KiB shared per block. A 32×32 tile gives 8 results per thread. Double-buffered pairs of 32×16 fp32 operand panels require 2×2×32×16×4 = 8,192 bytes. Even with a 16×16 diagonal panel, 128 scan words and a 32×32 reduction tile the sum is 13,824 bytes. Spill neither full states nor square matrices into per-thread arrays. The larger scratch arrays live in the global workspace budget below. Verify compiler resource output, spills, shared padding and actual residency before making performance claims.

## Memory, both sizes

All cells are GiB (bytes divided by 2^30), rounded to three decimals. Compare unrounded bytes against 12×10^9 bytes, a conservative reading of 12 GB. B=1. P0.json binds both configs. The 0.8B config is an M3H4-gptq metadata copy. The 4B weight line is the supplied external measurement, GRM, mail 20261230-011252, 2.7 decimal GB for the 4-bit package. Its scope and rounding need confirmation. All extrapolations including fp32 conversion from M1 are arithmetic. Table source is MEMORY.json, generated by scripts/gdnc_d1_tables.py.

D and A mean dense composed attention and apa_selective_train. Suffixes 16 and 64 are LoRA ranks, assumed until GRM names the targets. Totals add weights, one LoRA column, State, Other Δ, the matching attention column, Rest and its Work. Work includes the active replay graph where applicable. All fit statements assume the tiled head, fp32 model below, finite inputs, no returned training caches and no allocator or external overhead. At present 6,000 is the worst stated consumer length. Recompute for max(6,000, GRM's longest row) when supplied.

### 0.8B · keep all

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.332 arithmetic (formula) | 0.221 arithmetic (formula) | 0.883 arithmetic (formula) | 0.141 arithmetic (formula) | 8.480 arithmetic (formula) | 2.477 arithmetic (formula) | 1.141 arithmetic (formula) | 3.606 arithmetic (formula) | 1.607 arithmetic (formula) | 1.607 arithmetic (formula) | 16.864 arithmetic (formula) | 17.527 arithmetic (formula) | 15.529 arithmetic (formula) | 16.191 arithmetic (formula) |
| 6,000 | 0.332 arithmetic (formula) | 0.221 arithmetic (formula) | 0.883 arithmetic (formula) | 0.826 arithmetic (formula) | 50.870 arithmetic (formula) | 52.526 arithmetic (formula) | 6.848 arithmetic (formula) | 21.625 arithmetic (formula) | 7.559 arithmetic (formula) | 1.646 arithmetic (formula) | 133.960 arithmetic (formula) | 134.622 arithmetic (formula) | 82.368 arithmetic (formula) | 83.030 arithmetic (formula) |

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 0.8B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.332 arithmetic (formula) | 0.221 arithmetic (formula) | 0.883 arithmetic (formula) | 0.000 arithmetic (formula) | 0.000 arithmetic (formula) | 0.004 arithmetic (formula) | 0.000 arithmetic (formula) | 0.109 arithmetic (formula) | 1.607 arithmetic (formula) | 1.607 arithmetic (formula) | 2.273 arithmetic (formula) | 2.935 arithmetic (formula) | 2.269 arithmetic (formula) | 2.931 arithmetic (formula) |
| 6,000 | 0.332 arithmetic (formula) | 0.221 arithmetic (formula) | 0.883 arithmetic (formula) | 0.000 arithmetic (formula) | 0.000 arithmetic (formula) | 0.134 arithmetic (formula) | 0.000 arithmetic (formula) | 0.644 arithmetic (formula) | 17.189 arithmetic (formula) | 5.100 arithmetic (formula) | 18.520 arithmetic (formula) | 19.182 arithmetic (formula) | 6.296 arithmetic (formula) | 6.959 arithmetic (formula) |

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — fits in 12 GB only with A16, A64 (arithmetic, to be measured)

### 4B · keep all

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 2.515 measured (receipt) | 0.544 arithmetic (formula) | 2.174 arithmetic (formula) | 0.375 arithmetic (formula) | 16.495 arithmetic (formula) | 6.634 arithmetic (formula) | 3.078 arithmetic (formula) | 12.210 arithmetic (formula) | 3.042 arithmetic (formula) | 3.042 arithmetic (formula) | 41.814 arithmetic (formula) | 43.445 arithmetic (formula) | 38.258 arithmetic (formula) | 39.889 arithmetic (formula) |
| 6,000 | 2.515 measured (receipt) | 0.544 arithmetic (formula) | 2.174 arithmetic (formula) | 2.203 arithmetic (formula) | 98.950 arithmetic (formula) | 140.052 arithmetic (formula) | 18.468 arithmetic (formula) | 73.251 arithmetic (formula) | 14.610 arithmetic (formula) | 3.137 arithmetic (formula) | 332.125 arithmetic (formula) | 333.756 arithmetic (formula) | 199.067 arithmetic (formula) | 200.698 arithmetic (formula) |

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 4B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 2.515 measured (receipt) | 0.544 arithmetic (formula) | 2.174 arithmetic (formula) | 0.000 arithmetic (formula) | 0.000 arithmetic (formula) | 0.004 arithmetic (formula) | 0.000 arithmetic (formula) | 0.345 arithmetic (formula) | 3.042 arithmetic (formula) | 3.042 arithmetic (formula) | 6.449 arithmetic (formula) | 8.079 arithmetic (formula) | 6.445 arithmetic (formula) | 8.076 arithmetic (formula) |
| 6,000 | 2.515 measured (receipt) | 0.544 arithmetic (formula) | 2.174 arithmetic (formula) | 0.000 arithmetic (formula) | 0.000 arithmetic (formula) | 0.134 arithmetic (formula) | 0.000 arithmetic (formula) | 2.063 arithmetic (formula) | 34.382 arithmetic (formula) | 8.558 arithmetic (formula) | 39.637 arithmetic (formula) | 41.268 arithmetic (formula) | 13.679 arithmetic (formula) | 15.309 arithmetic (formula) |

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### What the numbers include

M1.json records one-layer NumPy array sizes by name and both live tracemalloc peaks. For 4B at 6,000 the C=64 forward/backward peaks were 1,009,492,016 and 1,635,834,090 bytes. At C=128 they were 853,160,051 and 1,494,536,459 bytes. These include live inputs and the backward also includes outputs and seeds. They are CPU figures. Allocator behavior and workspace on the device remain unmeasured.

M1 state S = 4 ceil(L/C) H Dk Dv. The fp32 projection halves measured fp64 nbytes. The saved inputs other32 = 4[L(2HkDk + HDv + 2H) + 2H] in M1. At C=128 and 6,000, M1 gives S = 49,283,072 bytes on 0.8B and 98,566,144 on 4B. Across all DeltaNet layers the state alone is 0.826 and 2.203 GiB respectively (MEMORY.json keep all). For comparison the old five tensors cost 87.890625 and 527.343750 GiB at the two lengths on 0.8B (ARMA-CENSUS1, 3bb987854, CENSUS.md:62-71). The under-one-GiB estimate only describes the smaller model's boundaries under this choice.

M2_SAVED.json maps CENSUS.tsv:2-248 to source lines and storage. TensorCUDA retains parents on active graph nodes (autograd.cpp:196-228), including intermediates needed only for shapes. The reverse sweep clears intermediate gradients (358-372). Count unique storage, including copied slices, permutations and expansions. Reshapes alias. Include inactive parents of active nodes. The tables reserve space as though every projected path is live and every linear has a separate unscaled adapter branch with scaling folded into a factor. These are planning counts, including some conservative reserves, rather than observed lifetimes. All activation and gradient counts use four bytes. No mixed-precision result is implied.

Use the following symbols from P0.json. X is hidden width, I intermediate, T vocabulary, N layers, F full layers, M=N−F delta layers, K=Hk Dk, V=H Dv, U=2K+V, t conv taps, p=t−1, n and j query and KV heads, d attention head width, Q=n d, J=j d, R rotary width. C=128. Multiplication by L in these formulas is per sequence.

- Projection pairs are common [(X,I),(X,I),(I,X)], delta [(X,U),(X,V),(X,H),(X,H),(V,X)], full [(X,2Q),(X,J),(X,J),(Q,X)] and head (X,T), with multiplicities N,M,F and one. See ARMA-CENSUS1 CENSUS.md:36-48 and core/qwen35_tc.py:217-220,294,327-336,401,409,482. LoRA costs 16 r sum(in+out) bytes for two fp32 factors with gradients and two AdamW moments. Include the output head even with tied source embeddings. The input lookup stays on the host. Factor units are in MEMORY.json components.adapter_units.
- W for 0.8B is sum(in×out) over packed body pairs times (3/8+4/64), plus XT(4/8+4/128), plus 4[(2N+1)X + M(2XH+tU+2H+Dv) + F 2d]. Body excludes the two fp32 gate heads. This allows fp16 scales and zeros, fp32 taps, norms and gate constants (G3.txt:7-25 of ARMA-CENSUS1, M2 packed rows). The external 4B line replaces W entirely.
- Define P(list) = sum(3 out + 64) over the listed pairs. Reserve base output, adapter output, addition and the latent at the larger rank for both scenarios. Reuse existing inputs. Rblock = 4L[6X+8+2X+P(common)+2I] includes two composed norms, two residual adds, MLP projections, SiLU and product. Each norm produces square, normalized and weighted vectors plus sum, mean, shift and power. Final = 4[L(4X+4)+2 max(4096,L)R] covers original embedding or end boundary, final norm and shared rotary tables (port:442-454,469-482).
- O = other32 − 8H + 4{L[P(delta) − 2H + 3tU + 6V + 4H] + (L+2p)U}. The first subtraction shares gate constants with weights. The second shares the projected gates with M1. Tap slices, products, sums and SiLU give t+t+(t−1)+1 vectors, plus padding and concatenation. Include split q,k,v via M1. Count readout, square, normalized, weighted, SiLU of z and gated result plus norm scalars (port:222-234,254-256,289-295). The conv graph accounts for much of Other Δ.
- Common full-attention bytes Bfull = 4L[P(full)+2Q+3(Q+J)+4(n+j)+Q+2J+2R+2(Q+J)+11R(n+j)/2+4Q]. These terms are projections, q/gate slices, norms, initial transposes, trig slices, rotary splits and joins, rotary internals and output/gate work (port:327-336,358-363,399-401 and functional.py:442-449). The rotary internals include halves, negated half, rotation, two products and sum.
- D = Bfull + 4L[2Q+7nL+4n] counts expanded K,V, scores, masked scores, guarded scores, shift, exponentials, division, final product and four row vectors (functional.py:301-353,99-132 and ops.cpp:1145-1150). Mask = 4(L²+1) once, including a zero constant. A = Bfull + 4L[J+2n] includes detached reconstructed keys and fp32 log-sum-exp and threshold (ops.cpp:1024-1070). Its grouped K,V need no expansion. The default blend cuts score gradients (ARMA-CENSUS1 CENSUS.md:56-58). Neither table is evidence of a working port switch.
- Keep all charges M S, M O, F D plus Mask or F A, and N Rblock plus Final. Layer replay keeps only 4NLX bytes of layer inputs plus Final and the dense Mask if used. It charges exactly one reconstructed block at a time to Work. It requires explicit layer inputs and live parameter paths, deterministic replay and a single output without caches. The current caller collects caches (port:470-482). A training wrapper must change this behavior.

### Backward working budgets

These expressions define the planning reserves in MEMORY.json components. They are hypotheses for a build to falsify. They exclude loss-specific tensors outside the head allowance, allocator fragmentation, other processes and library-private workspaces. Do not interpret spare space as a measured margin.

    scratch = 4[8L max(I,U,2Q) + max(in×out over packed body)]
    tile = 4H[12C² + 10C max(Dk,Dv) + 16C]
    gdnc = other32 + 4LV + 3(4H Dk Dv) + tile
    wdelta = scratch + gdnc + replay × (Rblock + S + O)
    wattnD = scratch + 4(6nL²) + replay × (Rblock + D)
    wattnA = scratch + 4L(2Q+2J) + replay × (Rblock + A)
    head = 4[XT + C(5T+2X+64) + 2LX + 64(T+X)]
    Work = max(wdelta, matching wattn, head)

Replay is one when enabled and zero otherwise. Reserve eight widest linear buffers for upstream, two branches, two accumulation buffers, transpose, broadcast and pointwise temporary, plus a dequantized matrix (ops.cpp:922-948,963-995). The chunk workspace budgets twelve square planes for factors and their adjoints, ten feature planes for prepared inputs, updates and gradients, and sixteen row vectors for gates and reductions. Reuse dead planes. The rest of gdnc covers all input gradients, dY and exit, incoming and outgoing state buffers. Dense allows six extra score planes for the incoming derivative, numerator and denominator branches, product, quotient and accumulation (ops.cpp:79-86). APA allows incoming, dQ,dK,dV (kernels.cu:3917-3923).

The head estimate assumes token tiles of at most C with immediate gradient consumption, a full fp32 dequantized head, five logit-sized tile arrays for base, adapter, combined, loss scratch and gradient, tile input and gradient, adapter latent, sequence input and gradient and a temporary factor gradient. This needs GRM integration. The existing full output at port:482 instead requires 8LT bytes just for logits plus their gradient, 11,919,360,000 bytes at 6,000 before weights or XT dequantization (MEMORY.json full_head_pair). With those full arrays even the smaller replay case at that length does not fit in 12 GB. No training fit is unconditional.

## The first card measurement

Before writing the backward kernel, run a cold allocation and forward probe through the engine. First measure one DeltaNet layer, B=1 at each P0 size and L=1,000 then 6,000, C=64 then 128. Use real prepared projection, conv and gate shapes. Reserve the exact M1 fp32 entry bank and output buffers using the engine allocator. Use the existing ENG-DNPF1 forward per chunk for the boundary handoff until the new forward exists. Hold only entries and the seven raw operands for the core. Exercise the outer graph under grad with a temporary live readout leaf, reserving the future gradients and scratch without executing a backward kernel. Check live array bytes against S and other32 individually within the order's G2 five percent. Separate the core measurement from the enclosing graph.

Then probe the matching full-layer inventories, one route and rank at a time, including weights, adapter state, mask, layer inputs and the maximum of the three workspace reservations. Reproduce both keep and replay lifetimes. Reserve any missing component explicitly and report simulated bytes separately. Do not force a known oversize allocation. Record the lower bound and first component that crosses capacity. Repeat after integration with actual backward before certifying fit.

Use the engine's transient pool after loading weights (kernels.cu:232-298). Reset high-water counters per case and synchronize before readings. Record used and reserved current and high bytes, pre-pool weights, total and free device bytes at start, each length step, peak phases and end. Residual = total − free − pool reserved − weights. Charge nonpool adapters once in the residual if allocated there. Compare incremental pool used high plus the modeled outside-pool allocations against the matching unrounded MEMORY.json total. Proposed pass requires no excess over that budget and, for each predicted fit, peak reserved plus weights plus maximum residual ≤ 12×10^9 bytes and no allocation failure. A smaller used peak is credible only after inventory reconciliation. A miss blocks that fit claim. Attribute the difference before spending time on the backward kernel.

## Tolerances for the build

Proposals to seal before any build run, independent of D1 results. Compare device fp32 with the float64 recurrence fed identical fp32-rounded operands widened to float64. Use max absolute difference divided by max(max absolute reference,1e-30) per entire tensor with no mask (G1 metric). Proposed upper limits are 3e-4 each for out and state, 1e-3 each for dq, dk, dv and dstate0, 2e-3 each for da and db, and 3e-3 each for dA_neg and ddt_bias. Require finite results. Require exact zeros for structurally zero derivatives and a nonzero signal on the other registered tensors. Include d_out and d_state simultaneously and isolate each loss branch in additional runs.

Use the G1 shapes (1,2,1,8,4), (1,2,2,8,8), (2,4,2,16,8) in B,H,Hk,Dk,Dv order and both P0 shapes (1,16,16,128,128), (1,32,16,128,128). Proposed lengths are G1's 1,2,7,16,17,33,64,65 plus C−1,C,C+1,2C+1,1,000,6,000 at C=64 and 128. Use G1 seeds 0 through 4, zero and nonzero starts. Stream the long float64 comparator by saving boundaries and replaying recurrent segments for its reverse pass. Avoid full per-token tapes across long rows. The D1 central steps remain h=1e-5 and 2e-5 with sum(out W)+sum(state V), independently seeded normal W,V, and |fd−analytic| ≤ 1e-5 |analytic| + 1e-6 per entry. Resolve the floor registration failure separately before relying on that gate.

## The serving-route number

pending GRM; the lead fills this in

## Risks and open questions

- G1.json shows numerical agreement but L19 fails. At L=1 with zero initial state the decay multiplies zero, so a, A_neg and dt_bias gradients vanish identically. G1c and G1e are RED on these rows. FLOOR.json records 15 A_neg step gaps above 1e-7, maximum 2.532640763774907e-7. The largest rounding bound is 7.284728307693228e-9. G1d is RED as registered even though diagnostic errors meet their per-entry bar. Do not loosen it after the run.
- dnpf1_reference.py:11-14 returns (5×7+2×2)×2 = 78 cases. The order's 74 is a count mismatch. Its draws fix their own seeds. G1.json repeats the same base cases for every outer seed. G1f checks direct calls only. The equations and implementation provide the evidence for analytic differentiation. Mutation results in MUTANTS.json concern clean named rows only.
- Dense guarded attention is quadratic. APA changes selection and key gradients. GRM must validate routing, head tiling, adapter placement, replay, optimizer and serving quality. Composed softplus at exactly zero differs from the smooth derivative (ARMA-CENSUS1 CENSUS.md:53). Long gates may underflow and grouped reductions can change rounding. Packed rows, variable lengths, padding, nonfinite fallback paths, retained caches and multiple cached masks require separate accounting.
- P0.json lacks the start stamp because the dispatch log failed the read filter. The filing lead must supply that evidence. The budget has no device measurement. A full backward, a serving run and independent review remain open.

## Prior art

Unverified — lead to check. Search by the titles and project names below. No outside implementation was consulted.

- Yang, Kautz and Hatamizadeh, “Gated Delta Networks: Improving Mamba2 with Delta Rule” (2024), gated recurrence.
- Yang, Wang, Zhang, Shen and Kim, “Parallelizing Linear Transformers with the Delta Rule over Sequence Length” (2024), WY chunking. flash-linear-attention (2024), chunked kernel precedent by name only.
- Chen, Xu, Zhang and Guestrin, “Training Deep Nets with Sublinear Memory Cost” (2016), boundary checkpointing and replay.
- Hu et al., LoRA (2021), low-rank factors. Loshchilov and Hutter, Decoupled Weight Decay Regularization (2017), AdamW state. DeMillo, Lipton and Sayward (1978), mutation testing. Newton and Gregory, classical finite differences (17th century), symmetric numerical checks. NVIDIA Ada tuning guide (2022), device resource terminology.
- ENG-DNPF1 and ARMA-CENSUS1 (2026), engine conventions and call-site inventory. Local work comprises the gated triangular equations and independently derived reverse pass, NumPy implementation, batched perturbation checks, storage accounting, launch proposal and capacity hypotheses. No novelty claim.
