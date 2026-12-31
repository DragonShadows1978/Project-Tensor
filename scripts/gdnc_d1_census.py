"""Index the base engine storage rules against ARMA-CENSUS1."""
# TensorCUDA from_op (2026), parent retention. ARMA-CENSUS1 (2026), site mapping.
# Local unique-storage accounting. Unverified — lead to check.
from pathlib import Path
import csv
import json
import os

assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
root = Path(__file__).resolve().parents[1]
source = root.parent/'tensor_fork_apa_wt_armacensus/artifacts/arma_census1/CENSUS.tsv'
ops = {}


def add(names, lines, saved, formula):
    for name in names.split():
        assert name not in ops
        ops[name] = dict(op=name, source=lines, saved=saved, bytes=formula, sites=[])


add('tensor embed_tokens extend_rope _tables','autograd.cpp:132-138','frozen leaf, no backward','0 extra, downstream uses leaf storage')
add('is_grad_enabled','autograd.cpp:15-23','mode only','0')
add('half float astype _cast','ops.cpp:1410-1416','x, source dtype','s(x)+s(y) if changed else s(x)')
add('add sub','ops.cpp:58-71','both parents, no value reads','s(a)+s(b)+s(y)')
add('mul','ops.cpp:72-78','both parents, opposite operand for each enabled derivative','s(a)+s(b)+s(y)')
add('div','ops.cpp:79-86','parents, denominator for both and numerator for db','s(a)+s(b)+s(y)')
add('add_scalar mul_scalar neg','ops.cpp:88-99','x and scalar metadata','s(x)+s(y)')
add('relu abs log silu pow','ops.cpp:107-110,118-122,166-180,1158-1177','x parent read','s(x)+s(y)')
add('exp sigmoid','ops.cpp:102-105,124-128','x parent, output read','s(x)+s(y)')
add('sum','ops.cpp:1081-1089','x parent, axes and shapes','s(x)+s(y)')
add('mean','ops.cpp:1091-1127','x, sum and scale result','s(x)+2s(y)')
add('reshape unsqueeze','ops.cpp:1130-1135,1331-1336','x and shape, alias','s(x)')
add('transpose permute','ops.cpp:1307-1323','x and inverse permutation','2s(x)')
add('slice','ops.cpp:297-304','x, shape and bounds','s(x)+s(y)')
add('expand _repeat_kv','ops.cpp:1338-1343,1130-1135','x and input shape, reshape aliases','s(x)+s(y)')
add('cat','ops.cpp:1361-1375','all parents and split sizes','sum s(inputs)+s(y)')
add('matmul F32Linear','ops.cpp:862-914','both parents, opposite operand for each derivative, alpha and transpose flag','s(a)+s(b)+s(y)')
add('int4_linear int4_linear_fused lm_head','ops.cpp:922-948','x, frozen packed, scales, zeros. Only dx. Temporary dequant in grad dtype','s(x)+s(y)+N*(4/8+4/group)')
add('intn_linear intn_linear_fused body','ops.cpp:963-995,922-948','x, frozen packed, scales, zeros. Only dx. 4B uses INT4','s(x)+s(y)+N*(bits/8+4/group)')
add('where','ops.cpp:1188-1195','both branches and condition','s(a)+s(b)+s(cond)+s(y)')
add('masked_fill','ops.cpp:1197-1221','x and mask, no fill saved','s(x)+s(mask)+s(y)')
add('lt min _blocked_rows','functional.py:99-109,130-132 ops.cpp:1181-1186,1237-1248','comparison detached, min inactive here, blocked row held by where','s(blocked) shared')
add('softmax','ops.cpp:1145-1150','x, detached max, shifted, exp, sum, div','4s(x)+2s(rows)')
add('_guarded_softmax','functional.py:112-132','scores, where result, blocked, zero, softmax chain, row multiplier and product','5s(scores)+4s(rows)+s(zero) + s(scores) for final product')
add('_causal_mask','functional.py:36-81','one constant cached per length pair and dtype/device','4*L*S fp32')
add('_causal_pv','functional.py:152-177 ops.cpp:862-914','finite matmul parents. Exceptional groups repeat slice, detach, cat, matmul and slice','s(weights)+s(v)+s(y) finite. Exceptional add per-group union of primitive costs')
add('nan_to_num','ops.cpp:256-265','input and finite mask when active','s(x)+s(mask)+s(y)')
add('detach _quantize_keys','ops.cpp:1408 autograd.cpp:132-138','detached. Reconstructed kq counted by its consumer','0 extra backward')
add('scaled_dot_product_attention','functional.py:301-353,130-132,152-155 ops.cpp:1145-1150','Q,K,V, scores, masked, where, shift, exp, div, final weights, blocked, multiplier, max, sum, shared mask and zero, PV','s(Q)+s(K)+s(V)+7s(scores)+4s(rows)+s(mask)+s(zero)+s(y)')
add('apa_selective_train','ops.cpp:1024-1070','q,k,v parents, detached kq, fp32 lse and threshold. Nondefault variant also captures output. Only selected dk','s(q)+s(k)+s(v)+s(kq)+8*B*n*L+s(y)')
add('apply_rotary','functional.py:442-449 ops.cpp:96-99,297-304,1361-1375,58-77','x, halves, negated half, cat, two products, add, cos and sin','6.5s(x)+s(cos)+s(sin)')
add('_apply_output_gate','ops.cpp:124-128,72-78','attention, gate, sigmoid, product','4s(gate)')
add('norm _per_head_rmsnorm','ops.cpp:72-77,1081-1126,88-94,1158-1177','x, square, sum, mean, shift, power, normalized and weighted, weight','4s(x)+4s(rows)+s(weight) fp32')
add('rms_norm','ops.cpp:476-482','throws on backward, excluded','0 in training composition')
add('_softplus','ops.cpp:118-122,176-180,92-95,102-110,88-91,58-64','x, relu, abs, scale, exp, shift, log, add in eager graph','8s(x), replaced inside GDNC')
add('gated_delta_step apa_blend_softmax numpy _norm_ppf','autograd.cpp:132-138,196-228','no training VJP on this route. Boundary via ARMA-CENSUS1 CENSUS.md:54-56 and TSV sites','0 backward, later consumers may hold values')
add('_cublas_blend_attention','ops.cpp:862-914,1361-1375','blend detached, V products keep frozen weights, V and block results, cat','sum s(weights_i)+s(V)+2s(y) plus active V preparation')
add('mlp','ops.cpp:922-995,166-173,72-77','gate, up, SiLU, product and down plus projection parents','s(x)+4s(up)+s(y)+packed before adapters')
add('delta full layer','autograd.cpp:196-228 ops.cpp:58-64','union of constituent nodes, residual adds, caches excluded from training','MEMORY.json components D, A, R')
with source.open() as fh:
    for i,r in enumerate(csv.DictReader(fh,delimiter='\t'),2):
        ops[r['entry']]['sites'].append([i,r['port_site'],r['column']])
assert sum(len(o['sites']) for o in ops.values()) == 247
data=dict(source='ARMA-CENSUS1 3bb987854 CENSUS.tsv:2-248. Sites = TSV line, port file:line, column. Empty for internal ops and proposed training alternative.',
          semantics='autograd.cpp:196-228 retains every parent on active nodes even when reader masks skip slots. Reverse clears intermediate grads, not parents (312-372). s(x) = logical bytes. Deduplicate aliases and shared parents, including frozen weights. Count output y if rooted. N = matrix element count. Rows omit reduced axis. Copies via kernels.cu:1716-1734,1862-1869,6213-6245. APA stats kernels.cu:3860-3871. Detached boundary citations are general engine rules plus census evidence.',
          ops=list(ops.values()))
(root/'artifacts/gdnc_d1/M2_SAVED.json').write_text(json.dumps(data,indent=2)+'\n')
print(len(ops))
