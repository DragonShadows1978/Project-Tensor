# ENG-GDNC-D1-F1 · Chunked Gated DeltaNet training design

CPU design only. The reference agrees numerically with its comparators. The revised checks pass on the registered draws (G1.json, FLOOR.json and REPEAT.json). At the 2,400-token planning limit both sizes require layer replay under the table assumptions. Both attention routes then fit at rank 16 by arithmetic (MEMORY.json). No device fit or serving result has been established.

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

Take up to C valid rows. X denotes this chunk's entry state. With p the cumulative sum of g restarted at each boundary, set r = exp(p), D[i,j] = exp(p[i] − p[j]) for j ≤ i and zero elsewhere. Never exponentiate the upper triangle or divide two cumulative products. As built (ENG-GDNC-B1-F2), p is the mathematical definition only: each log-ratio p[i] − p[j] is evaluated directly as the sum of g over tokens j+1 through i (zero on the diagonal), accumulated in fp64 from the fp32 token gates, rounded to fp32 and then exponentiated; r comes from the segment that starts at the chunk entry, and w from the last row of D. One fp32 prefix per chunk rounded the later small log-decays to the prefix's ulp after a strongly forgetting token (review ENG-GDNC-B1-REV1, finding B1). F is strictly lower D. Row multiplications by r or β broadcast down the feature columns. Let e_last be the final unit vector, w the last row of D written as a column and l the last index.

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

As built (ENG-GDNC-B1-F3), the gate adjoint's sums accumulate in fp64 from fp32 pair terms: the row-minus-column endpoint sums, the last-row tail terms, sum(X ⊙ G) and the reverse running sum; the completed dg is rounded to fp32 before the gate chain. In fp32, paired terms that should cancel left a residue that the large A_neg sigmoid(x) of a strongly forgetting token multiplied (review ENG-GDNC-B1-REV2).

The transpose solve follows from M dU = d(β ⊙ E) − dM U in differential notation. Each log-ratio contributes to both endpoints. The diagonal cancels. Both backward forms finish with da = dg A_neg sigmoid(x), db = dβ β (1−β), dA_neg = sum over batch and time of dg softplus(x), and ddt_bias = sum of da over the same axes. Add shared key-head contributions and divide the query adjoint by sqrt(Dk). For either raw vector z with accumulated adjoint t, return (t − u(z) dot(t,u(z))) / sqrt(sum(z²)+1e-6). Return dX from the first chunk as dstate0.

The fp32 gradient costs in bytes are 4BLHkDk each for q and k, 4BLHDv for v, 4BLH each for a and b, 4H each for A_neg and dt_bias, and 4BHDkDv for state0. The last three costs describe optional reference checks.

## The kernels

The training kernel computes gradients for q, k, v, a and b only (GRM, mail 20261230-022929). The reference keeps A_neg, dt_bias and initial-state gradients for checking only. The two gate projections are frozen but their input paths still require da and db. Each training row starts at zero. Carry dX internally through all chunk boundaries and discard the first entry adjoint.

This is a proposed launch plan, with no compilation or occupancy result. Choose C=128 from M1.json. Compared with C=64, this cuts the boundary count from seven to four at L=386 and halves it on every other measured length (ceil(L/C)). It doubles the leading per-token triangular work and quadruples each square scratch plane. The state saving matters most on 4B. Retain C=64 as the build comparison. Accumulate products, reductions, state and solves in fp32, without reduced-mantissa matrix modes, apart from the in-chunk log-ratio segments (fp64, B1-F2) and the gate adjoint's sums (fp64, B1-F3). Use gated_delta_token as the per-token forward comparator.

For each chunk in order, stream one chunk of scratch. Let c be its valid length, b = B H, and tiles(m,n) = (ceil(n/32),ceil(m/32),b). Launch dependencies in one stream.

- Prepare Q,K and reciprocal norms on (c,B Hk), one block per row. Prepare β and g, and form D, r and w on (B H): each thread owns one column of D and sums its segments in fp64 (as built, B1-F2). Read grouped Q,K by index.
- Form F,M,P from D with tiles(c,c), then E and the right side with tiles(c,Dv). Solve M U in blocks on (ceil(Dv/32),b). Each block owns disjoint columns, walks diagonal panels of width 16, then updates the remaining rows by tiled products. No block reads another block's unfinished solution.
- Form Y on tiles(c,Dv) and the exit on tiles(Dk,Dv). Store the latter directly into the next boundary or final output. Mask loads and stores beyond valid extents.
- Reverse the chunk order. Replay preparation through P and U. Build dP on tiles(c,c), dU on tiles(c,Dv), then solve the transposed panels in descending order on the same column grid. Form dM,dGram,dD on tiles(c,c), dQ,dK on tiles(c,Dk), dV on tiles(c,Dv) and dX on tiles(Dk,Dv). Split sums into successive launches accumulating into the destination. Reuse dead planes. Keep G unchanged until all readers finish.
- Reduce dβ and the two endpoint sums on (c,b), reduce the final state dot and reverse-scan on (b), the gate terms in fp64 (as built, B1-F3), then chain gate gradients on (c,b). Release every scratch array while the operands' device is current, before restoring the caller's device (B1-F3, review B1-REV2 N1). Reduce shared Q,K adjoints before the norm derivative on (c,B Hk). Propagate dX without detaching boundaries.

Resource targets for sm_89 follow the proposed tiling. Use 128 threads per block, a target of at most 96 registers each (12,288 registers per block), and at most 32 KiB shared per block. A 32×32 tile gives 8 results per thread. Double-buffered pairs of 32×16 fp32 operand panels require 2×2×32×16×4 = 8,192 bytes. Even with a 16×16 diagonal panel, 128 scan words and a 32×32 reduction tile the sum is 13,824 bytes. Spill neither full states nor square matrices into per-thread arrays. The larger scratch arrays live in the global workspace budget below. Verify compiler resource output, spills, shared padding and actual residency before making performance claims.

## Memory, both sizes

All cells are GiB (bytes divided by 2^30), rounded to three decimals. Compare unrounded bytes against 12×10^9 bytes, a conservative reading of 12 GB. B=1. F0.json binds both configs. The 0.8B config is an M3H4-gptq metadata copy. The 4B weight line is the supplied external measurement, GRM, mail 20261230-011252, 2.7 decimal GB for the 4-bit package. Its scope and rounding need confirmation. All extrapolations including fp32 conversion from M1 are arithmetic. Table source is MEMORY.json, generated by scripts/gdnc_d1_tables.py.

GRM, mail 20261230-022929, gives median 386, 95th percentile 600, longest first turn 1,601 and an estimated 600 more tokens on later turns. The order uses 2,400 for planning. The 1,000 and 6,000 rows are D1 comparisons. Use rank 16, alpha 32 and fp32 adapters on every applicable layer. The 90 answer positions alone drive the head and loss. Each table assumes finite inputs, no returned caches and no allocator or external overhead.

F means arithmetic (formula), M means measured (receipt). D means dense composed attention and A means apa_selective_train. The last four columns are totals. Add Weights, LoRA, State, Other Δ, the route's attention storage, Rest and Work. Work already includes the peak across layer and head phases. The two head columns show alternative workspace amounts, excluded from the sum as separate addends. To model the whole row, replace Work by max(Work, whole-row head). The displayed components use rank 16 except where marked. Rank 64 is a sensitivity calculation with its own activation and workspace costs in MEMORY.json sensitivity64. Verdicts cover the four totals, using the short names D16, A16, D64 and A64.

### 0.8B · keep all

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 0.332 F | 0.152 F | 0.609 F | 0.070 F | 3.266 F | 0.657 F | 0.439 F | 1.388 F | 1.201 F | 2.024 F | 1.201 F | 1.201 F | 7.067 F | 6.849 F | 7.534 F | 7.316 F |
| 600 | 0.332 F | 0.152 F | 0.609 F | 0.088 F | 5.076 F | 1.182 F | 0.682 F | 2.156 F | 1.202 F | 2.622 F | 1.202 F | 1.202 F | 10.190 F | 9.689 F | 10.663 F | 10.162 F |
| 1,000 | 0.332 F | 0.152 F | 0.609 F | 0.141 F | 8.458 F | 2.473 F | 1.137 F | 3.593 F | 1.205 F | 3.738 F | 1.205 F | 1.205 F | 16.354 F | 15.018 F | 16.838 F | 15.502 F |
| 1,601 | 0.332 F | 0.152 F | 0.609 F | 0.229 F | 13.540 F | 5.167 F | 1.820 F | 5.751 F | 1.210 F | 5.415 F | 1.210 F | 1.210 F | 26.381 F | 23.034 F | 26.881 F | 23.534 F |
| 2,400 | 0.332 F | 0.152 F | 0.609 F | 0.334 F | 20.295 F | 10.153 F | 2.729 F | 8.620 F | 1.216 F | 7.644 F | 1.493 F | 1.216 F | 41.380 F | 33.679 F | 41.902 F | 34.201 F |
| 6,000 | 0.332 F | 0.152 F | 0.609 F | 0.826 F | 50.735 F | 52.500 F | 6.822 F | 21.548 F | 1.243 F | 17.690 F | 7.559 F | 1.330 F | 133.653 F | 81.747 F | 134.271 F | 82.364 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,601 tokens — does not fit in 12 GB (arithmetic, to be measured)

2,400 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 0.8B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.043 F | 1.201 F | 2.024 F | 1.201 F | 1.201 F | 1.729 F | 1.729 F | 2.186 F | 2.186 F |
| 600 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.066 F | 1.202 F | 2.622 F | 1.202 F | 1.202 F | 1.754 F | 1.753 F | 2.211 F | 2.210 F |
| 1,000 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.109 F | 1.205 F | 3.738 F | 1.205 F | 1.205 F | 1.803 F | 1.799 F | 2.260 F | 2.256 F |
| 1,601 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.010 F | 0.000 F | 0.173 F | 1.210 F | 5.415 F | 1.873 F | 1.394 F | 2.540 F | 2.051 F | 2.999 F | 2.510 F |
| 2,400 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.021 F | 0.000 F | 0.258 F | 1.216 F | 7.644 F | 3.539 F | 2.065 F | 4.304 F | 2.808 F | 4.764 F | 3.267 F |
| 6,000 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 0.644 F | 1.243 F | 17.690 F | 17.181 F | 5.089 F | 18.444 F | 6.217 F | 18.908 F | 6.681 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

1,601 tokens — fits in 12 GB (arithmetic, to be measured)

2,400 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — fits in 12 GB only with A16, A64 (arithmetic, to be measured)

### 4B · keep all

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 2.515 M | 0.454 F | 1.816 F | 0.188 F | 6.356 F | 1.767 F | 1.186 F | 4.708 F | 2.627 F | 3.454 F | 2.627 F | 2.627 F | 18.613 F | 18.033 F | 19.990 F | 19.409 F |
| 600 | 2.515 M | 0.454 F | 1.816 F | 0.234 F | 9.877 F | 3.175 F | 1.843 F | 7.316 F | 2.631 F | 4.056 F | 2.631 F | 2.631 F | 26.203 F | 24.871 F | 27.587 F | 26.255 F |
| 1,000 | 2.515 M | 0.454 F | 1.816 F | 0.375 F | 16.460 F | 6.628 F | 3.072 F | 12.193 F | 2.639 F | 5.182 F | 2.639 F | 2.639 F | 41.263 F | 37.707 F | 42.661 F | 39.105 F |
| 1,601 | 2.515 M | 0.454 F | 1.816 F | 0.609 F | 26.349 F | 13.827 F | 4.919 F | 19.519 F | 2.650 F | 6.872 F | 2.650 F | 2.650 F | 65.924 F | 57.016 F | 67.344 F | 58.435 F |
| 2,400 | 2.515 M | 0.454 F | 1.816 F | 0.891 F | 39.497 F | 27.136 F | 7.373 F | 29.260 F | 2.665 F | 9.120 F | 2.807 F | 2.665 F | 102.559 F | 82.655 F | 104.007 F | 84.103 F |
| 6,000 | 2.515 M | 0.454 F | 1.816 F | 2.203 F | 98.735 F | 140.018 F | 18.434 F | 73.148 F | 2.734 F | 19.248 F | 14.610 F | 2.734 F | 331.684 F | 198.223 F | 333.261 F | 199.800 F |

386 tokens — does not fit in 12 GB (arithmetic, to be measured)

600 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,601 tokens — does not fit in 12 GB (arithmetic, to be measured)

2,400 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 4B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.134 F | 2.627 F | 3.454 F | 2.627 F | 2.627 F | 5.731 F | 5.730 F | 7.093 F | 7.092 F |
| 600 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.208 F | 2.631 F | 4.056 F | 2.631 F | 2.631 F | 5.809 F | 5.808 F | 7.171 F | 7.170 F |
| 1,000 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.345 F | 2.639 F | 5.182 F | 2.639 F | 2.639 F | 5.956 F | 5.953 F | 7.319 F | 7.315 F |
| 1,601 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.010 F | 0.000 F | 0.552 F | 2.650 F | 6.872 F | 3.780 F | 2.650 F | 7.309 F | 6.170 F | 8.674 F | 7.533 F |
| 2,400 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.021 F | 0.000 F | 0.826 F | 2.665 F | 9.120 F | 7.108 F | 3.501 F | 10.924 F | 7.295 F | 12.289 F | 8.660 F |
| 6,000 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 2.063 F | 2.734 F | 19.248 F | 34.375 F | 8.545 F | 39.540 F | 13.577 F | 40.910 F | 14.946 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

1,601 tokens — fits in 12 GB (arithmetic, to be measured)

2,400 tokens — fits in 12 GB only with D16, A16, A64 (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### What the numbers include

M1.json records one-layer NumPy array sizes by name and both live tracemalloc peaks. For 4B at 6,000 the C=64 forward/backward peaks were 1,009,491,662 and 1,635,833,226 bytes. At C=128 they were 853,160,153 and 1,494,536,561 bytes. These include live inputs and the backward also includes outputs and seeds. They are CPU figures. Allocator behavior and workspace on the device remain unmeasured.

M1 state S = 4 ceil(L/C) H Dk Dv. The fp32 projection halves measured fp64 nbytes. The saved inputs other32 = 4[L(2HkDk + HDv + 2H) + 2H] in M1. At C=128 and 6,000, M1 gives S = 49,283,072 bytes on 0.8B and 98,566,144 on 4B. Across all DeltaNet layers the state alone is 0.826 and 2.203 GiB respectively (MEMORY.json keep all). For comparison the old five tensors cost 87.890625 and 527.343750 GiB at 1,000 and 6,000 tokens respectively on 0.8B (ARMA-CENSUS1, 3bb987854, CENSUS.md:62-71). At 6,000 tokens only the smaller model’s boundaries fall below one GiB.

At L=2,400 and C=128 the single-layer S estimates are 19,922,944 and 39,845,888 bytes (M1.json). For 4B with replay, D16 consumes 11,729,407,236 bytes, leaving just 270,592,764 bytes before the decimal limit (MEMORY.json). Measure the residual before counting on that margin.

The unchanged artifacts/gdnc_d1/M2_SAVED.json maps CENSUS.tsv:2-248 to source lines and storage. TensorCUDA retains parents on active graph nodes (autograd.cpp:196-228), including intermediates needed only for shapes. The reverse sweep clears intermediate gradients (358-372). Count unique storage, including copied slices, permutations and expansions. Reshapes alias. Include inactive parents of active nodes. The tables reserve space as though every projected path is live and each targeted projection has a separate adapter branch with scaling folded into a factor. These are planning counts, including some conservative reserves, rather than observed lifetimes. All activation and gradient counts use four bytes. No mixed-precision result is implied.

Use the following symbols from F0.json. X is hidden width, I intermediate, T vocabulary, N layers, F full layers, M=N−F delta layers, K=Hk Dk, V=H Dv, U=2K+V, t conv taps, p=t−1, n and j query and KV heads, d attention head width, Q=n d, J=j d, R rotary width. C=128. Multiplication by L in these formulas is per sequence.

- The adapter targets in MEMORY.json follow GRM mail 20261230-022929. Common mlp.{gate,up,down}_proj pairs are [(X,I),(X,I),(I,X)] on N layers. Delta linear_attn.{in_proj_qkv,in_proj_z,out_proj} pairs are [(X,U),(X,V),(V,X)] on M layers. Full self_attn.{q,k,v,o}_proj pairs are [(X,2Q),(X,J),(X,J),(Q,X)] on F layers. See ARMA-CENSUS1 CENSUS.md:36-48 and core/qwen35_tc.py:217-220,294,327-336,401,409,482. Freeze in_proj_a, in_proj_b, A_log, dt_bias, conv1d, all norms, the embedding and the tied head. The input lookup stays on the host. LoRA costs 16 r sum(in+out) bytes for fp32 factors, gradients and two AdamW moments on adapters only. The sums are 638,976 and 1,904,640 (MEMORY.json components.adapter_units).
- W for 0.8B is sum(in×out) over packed body pairs times (3/8+4/64), plus XT(4/8+4/128), plus 4[(2N+1)X + M(2XH+tU+2H+Dv) + F 2d]. Body excludes the two fp32 gate heads. This allows fp16 scales and zeros, fp32 taps, norms and gate constants (G3.txt:7-25 of ARMA-CENSUS1, M2 packed rows). The external 4B line replaces W entirely.
- Define P(list) = sum(3 out + r) over the listed pairs. Reserve base output, adapter output, addition and the latent at the scenario rank r. Reuse existing inputs. Rblock = 4L[6X+8+2X+P(common)+2I] includes two composed norms, two residual adds, MLP projections, SiLU and product. Each norm produces square, normalized and weighted vectors plus sum, mean, shift and power. Final = 4[L(4X+4)+2 max(4096,L)R] covers original embedding or end boundary, final norm and shared rotary tables (port:442-454,469-482).
- O = other32 − 8H + 4{L[P(delta) + 3tU + 6V + 4H] + (L+2p)U}. Subtract gate constants shared with weights. M1 already includes both frozen projections’ output gates. Tap slices, products, sums and SiLU give t+t+(t−1)+1 vectors, plus padding and concatenation. Include split q,k,v via M1. Count readout, square, normalized, weighted, SiLU of z and gated result plus norm scalars (port:222-234,254-256,289-295). The conv graph accounts for much of Other Δ.
- Common full-attention bytes Bfull = 4L[P(full)+2Q+3(Q+J)+4(n+j)+Q+2J+2R+2(Q+J)+11R(n+j)/2+4Q]. These terms are projections, q/gate slices, norms, initial transposes, trig slices, rotary splits and joins, rotary internals and output/gate work (port:327-336,358-363,399-401 and functional.py:442-449). The rotary internals include halves, negated half, rotation, two products and sum.
- D = Bfull + 4L[2Q+7nL+4n] counts expanded K,V, scores, masked scores, guarded scores, shift, exponentials, division, final product and four row vectors (functional.py:301-353,99-132 and ops.cpp:1145-1150). Mask = 4(L²+1) once, including a zero constant. A = Bfull + 4L[J+2n] includes detached reconstructed keys and fp32 log-sum-exp and threshold (ops.cpp:1024-1070). Its grouped K,V need no expansion. The default blend cuts score gradients (ARMA-CENSUS1 CENSUS.md:56-58). Neither table is evidence of a working port switch.
- Keep all charges M S, M O, F D plus Mask or F A, and N Rblock plus Final. Layer replay keeps only 4NLX bytes of layer inputs plus Final and the dense Mask if used. It charges exactly one reconstructed block at a time to Work. It requires explicit layer inputs and live parameter paths, deterministic replay and a single output without caches. The current caller collects caches (port:470-482). A training wrapper must change this behavior.

### Backward working budgets

These expressions define the planning reserves in MEMORY.json components. They are hypotheses for a build to falsify. They exclude loss-specific tensors outside the head allowance, allocator fragmentation, other processes and library-private workspaces. Do not interpret spare space as a measured margin.

    scratch = 4[8L max(I,U,2Q) + max(in×out over packed body)]
    tile = 4H[12C² + 10C max(Dk,Dv) + 16C]
    grad5 = 4L(U + 2H)
    gdnc = grad5 + 4LV + 3(4H Dk Dv) + tile
    wdelta = scratch + gdnc + replay × (Rblock + S + O)
    wattnD = scratch + 4(6nL²) + replay × (Rblock + D)
    wattnA = scratch + 4L(2Q+2J) + replay × (Rblock + A)
    Head(z) = 4[XT + z(3T+2X) + 2LX]
    Work = max(wdelta, matching wattn, Head(90))

Replay is one when enabled and zero otherwise. Reserve eight widest linear buffers for upstream, two branches, two accumulation buffers, transpose, broadcast and pointwise temporary, plus a dequantized matrix (ops.cpp:922-948,963-995). The chunk workspace budgets twelve square planes for factors and their adjoints, ten feature planes for prepared inputs, updates and gradients, and sixteen row vectors for gates and reductions. Reuse dead planes. The rest of gdnc covers five gradient outputs, dY and internal exit, incoming and outgoing state buffers. Dense allows six extra score planes for the incoming derivative, numerator and denominator branches, product, quotient and accumulation (ops.cpp:79-86). APA allows incoming, dQ,dK,dV (kernels.cu:3917-3923).

Head(z) reserves the full dequantized matrix, logits, their gradient and one loss scratch array for z positions, gathered input and its gradient, and sequence input and gradient for scatter. This is a planning allowance. Gather the predicting positions for the answer targets before projecting, then scatter their gradients back through the entire row. The default z=90 assumes GRM integration. The whole-row cell sets z=L, reserving full loss scratch too. At L=6,000 the logits and their gradient alone cost 8LT = 11,919,360,000 bytes (MEMORY.json full_head_pair). The current full head at port:482 would require a different budget from Head90.

## The first card measurement

Before writing the backward kernel, run a cold allocation and forward probe through the engine. First measure one DeltaNet layer, B=1 at each F0 size and L=386, 600, 1,000, 1,601, 2,400 and 6,000, C=64 then 128. Use real prepared projection, conv and gate shapes. Reserve the exact M1 fp32 entry bank and output buffers using the engine allocator. Use the existing ENG-DNPF1 forward per chunk for the boundary handoff until the new forward exists. Hold only entries and the seven raw operands for the core. Exercise the outer graph under grad with a temporary live readout leaf, reserving the future gradients and scratch without executing a backward kernel. Check live array bytes against S and other32 individually within the order's G2 five percent. Separate the core measurement from the enclosing graph.

Then probe the matching full-layer inventories, one route and rank at a time, including weights, adapter state, mask, layer inputs and the maximum of the three workspace reservations including Head(90). Reproduce both keep and replay lifetimes. Reserve any missing component explicitly and report simulated bytes separately. Do not force a known oversize allocation. Record the lower bound and first component that crosses capacity. Repeat after integration with actual backward before certifying fit.

Use the engine's transient pool after loading weights (kernels.cu:232-298). Reset high-water counters per case and synchronize before readings. Record used and reserved current and high bytes, pre-pool weights, total and free device bytes at start, each length step, peak phases and end. Residual = total − free − pool reserved − weights. Charge nonpool adapters once in the residual if allocated there. Compare incremental pool used high plus the modeled outside-pool allocations against the matching unrounded MEMORY.json total at C=128. For the C=64 comparison recalculate S and tile using its own M1 row. Proposed pass requires no excess over that budget and, for each predicted fit, peak reserved plus weights plus maximum residual ≤ 12×10^9 bytes and no allocation failure. A smaller used peak is credible only after inventory reconciliation. A miss blocks that fit claim. Attribute the difference before spending time on the backward kernel.

## Tolerances for the build

The proposed fp32 tolerances are unchanged. G1a–c maxima match D1. G1d/e maximum fractions of the bar moved from about 0.043 on seed 0 to 0.002120 and 0.002123 on seed 5 (both rounds’ G1.json summaries, different draws and signal rule). These finite checks give no device calibration. Seal the following before any build. Limits on the three checking-only gradients apply only to reference comparisons when available. Compare device fp32 with the float64 recurrence fed identical fp32-rounded operands widened to float64. Use max absolute difference divided by max(max absolute reference,1e-30) per entire tensor with no mask (G1 metric). Proposed upper limits are 3e-4 each for out and state, 1e-3 each for dq, dk, dv and dstate0, 2e-3 each for da and db, and 3e-3 each for dA_neg and ddt_bias. Require finite results. Require exact zeros for structurally zero derivatives and a nonzero signal on the other registered tensors. Include d_out and d_state simultaneously and isolate each loss branch in additional runs.

Use the G1 shapes (1,2,1,8,4), (1,2,2,8,8), (2,4,2,16,8) in B,H,Hk,Dk,Dv order and both F0 shapes (1,16,16,128,128), (1,32,16,128,128). Proposed lengths are G1's 1,2,7,16,17,33,64,65 plus C−1,C,C+1,2C+1,386,600,1,000,1,601,2,400,6,000 at C=64 and 128. Use G1 seeds 0 through 4, zero and nonzero starts. Stream the long float64 comparator by saving boundaries and replaying recurrent segments for its reverse pass. Avoid full per-token tapes across long rows. The D1 central steps remain h=1e-5 and 2e-5 with sum(out W)+sum(state V), independently seeded normal W,V, and |fd−analytic| ≤ 1e-5 |analytic| + 1e-6 per entry. F1 checks both steps on seed 5. For |analytic × h| below 10 × 1e-7 use only the absolute term 1e-6 (G1.json absolute_only_flat, kink zero). First require the step gap within one tenth of the full entry bar, and 2.2e-16 × sum of absolute loss terms / h ≤ 1e-7 (FLOOR.json).

## The serving-route number

GRM's deciding number, sealed before any tuning: `GraftRepository/docs/GRM_AB_TUNED_VS_4B.md` with AM1 to AM4. Measured on the serving route (GRM's engine, from the package, on the lean play path, in the compressed format the dev set picks), on Frontier's closed three quarters, seeds 1 to 3, the frozen prompt. The tuned arm holds when it meets the bars of B1, E2, A1 and E1; is out of character in at most 1 answer in 100 raw and none behind the guard; and is not below the untuned 0.8B in the same format in D and C2. Nothing measured on the training route decides anything.

## Risks and open questions

- The per-entry floor passed on seed 5. The worst ratio to its allowance was 0.015943 rounded up, and the maximum rounding bound was 6.484e-9 rounded up (FLOOR.json). At L=1 from zero, decay multiplies zero. Both adjoints gave exact zeros for a, A_neg and dt_bias. Other gradients passed the finite and nonzero rule. G1.json and FLOOR.json repeated byte for byte (REPEAT.json). These results apply to the new registration only. D1 remains RED.
- dnpf1_reference.py:11-14 provides 78 cases per outer pass with fixed internal draws. G1f checks direct calls only. The derivation and source give the analytic evidence. MUTANTS.json records six named kills including a false da on the zero-state row. F0.json records the order commit time. The lead supplies the separate shim stamp at filing.
- Known limit, as built (review ENG-GDNC-B1-REV3): with keys at cosine about 0.99, da reaches about 2e-4 in the G1 metric (token-by-token fp32 gives about 1e-6), from the fp32 factors and solves; it stays inside the 2e-3 limit, and wider sums do not remove it. Engine-wide and not this op's: an array the op returns is freed on whichever device is current when its last reference drops, so with pooling and two GPUs that free is not ordered after the operands' stream (open item ENG-STORAGE-XDEV-FREE; one-GPU machines are unaffected).
- GRM has specified the length budget, adapter targets, answer-only loss and serving decision. The port still needs the training route, answer gather and scatter, deterministic replay, optimizer integration and quality evaluation. Dense attention is quadratic. Selective attention changes key gradients. Composed softplus at zero differs from the smooth derivative (ARMA-CENSUS1 CENSUS.md:53). Underflow, reduction order, padding, packed rows, multiple cached masks and nonfinite fallback paths need separate checks. Device fit, full backward and independent review remain open.

## Prior art

Unverified — lead to check. Search by title and year. No outside implementation was consulted.

- Gated Delta Networks: Improving Mamba2 with Delta Rule (2024), recurrence. Parallelizing Linear Transformers with the Delta Rule over Sequence Length (2024), WY form. flash-linear-attention (2024), chunked precedent by name.
- Training Deep Nets with Sublinear Memory Cost (2016), checkpointing and replay. LoRA (Hu et al., 2021), adapter factors. Decoupled Weight Decay Regularization (2017), AdamW moments.
- Mutation testing (1978), fault injection. Classical central differences (17th century), derivative checks. NVIDIA Ada tuning guide (2022), resource terminology.
- ENG-DNPF1 and ARMA-CENSUS1 (2026), engine conventions and call sites. ENG-GDNC-D1 (2026) supplied the equations, reverse pass, NumPy references, storage model and launch proposal. F1 applies the registered per-entry and structural-zero checks and updates the model for GRM. No novelty claim.
