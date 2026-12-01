"""Run one leased PX1 paired witness from the registered worktree."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import px1_lines as reg

KS = (1, 9, 12, 64)
CONTROL = {"positive", "flash-noncausal", "int4-noncausal"}


def engine():
    name = "tensor_cuda"
    native = name + "._tensor_cuda"
    if any(k == name or k.startswith(name + ".") or k == "_tensor_cuda" for k in sys.modules):
        raise RuntimeError("engine already loaded")
    spec = importlib.util.spec_from_file_location(native, reg.MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[native] = module
    spec.loader.exec_module(module)
    pkg = importlib.util.spec_from_file_location(name, reg.PACKAGE / "__init__.py",
                                                 submodule_search_locations=[str(reg.PACKAGE)])
    tc = importlib.util.module_from_spec(pkg)
    sys.modules[name] = tc
    pkg.loader.exec_module(tc)
    if tc._C is not module or Path(module.__file__).resolve() != reg.MODULE:
        raise RuntimeError("wrong production module")
    return tc


# IEEE 754 (2008), CUDA Runtime API. Preserve device bits including NaN payloads.
def raw(t):
    dt = {"float32": np.uint32, "float16": np.uint16, "bfloat16": np.uint16}[t.dtype]
    host = np.empty(t.shape, dtype=dt)
    rc = memcpy(host.ctypes.data, t.data_ptr(), host.nbytes, 2)
    if rc:
        raise RuntimeError(f"cudaMemcpy D2H returned {rc}")
    return host


def floats(words, dtype):
    if dtype == "bfloat16":
        return (words.astype(np.uint32) << 16).view(np.float32)
    return words.view(dtype)


def compare(base, other, rows, dtype):
    a = np.load(base, allow_pickle=False)[:rows]
    b = np.load(other, allow_pickle=False)[:rows]
    width = 4 if dtype == "float32" else 2
    if a.dtype.itemsize != width:
        raise ValueError("saved dtype differs from route dtype")
    if a.shape != b.shape or a.dtype != b.dtype or a.shape[0] != rows:
        raise ValueError("misaligned arrays")
    if np.all(a == a.flat[0]) or np.all(b == b.flat[0]):
        raise ValueError(f"constant operand in {base.name} vs {other.name}")
    x, y = (floats(z, dtype).astype(np.float64) for z in (a, b))
    diff = (a != b).reshape(rows, -1)
    finite = np.isfinite(x) & np.isfinite(y)
    delta = np.abs(x[finite] - y[finite])
    # Spacing at the baseline exponent, with the subnormal step at zero.
    precision, emin = {"bfloat16": (8, -126), "float16": (11, -14), "float32": (24, -126)}[dtype]
    exp = np.frexp(np.abs(x[finite]))[1] - 1
    exp[x[finite] == 0] = emin
    unit = np.exp2(np.maximum(emin, exp) - (precision - 1))
    return dict(rows=rows, differing_rows=int(diff.any(axis=1).sum()), differing_words=int(diff.sum()),
                max_abs=float(delta.max(initial=0)), max_baseline_spacing=float((delta / unit).max(initial=0)),
                nonfinite_mismatches=int(np.count_nonzero((a != b) & ~finite)))


def save(folder, tag, arrays):
    files = {}
    for op, arr in arrays.items():
        path = folder / f"{tag}_{op}.npy"
        with path.open("xb") as f:
            np.save(f, arr, allow_pickle=False)
        files[op] = path
    return files


def tensor(a, dtype):
    return tc.tensor(np.ascontiguousarray(a), dtype=dtype)


def output(t):
    return raw(t)[0].transpose(1, 0, 2).copy()


def history_size(route):
    if route in ("decode-split", "decode-df"):
        return 4092
    if route == "decode-d1":
        return 2044
    return 252 if route.startswith("decode-") else 0


def workload(route, dtype, base, cut):
    from tensor_cuda import functional as F, quant
    rng = np.random.default_rng(81031)
    history = history_size(route)
    nmax = history + base + max(KS)
    heads, dim = (2, 128) if route.startswith("decode-eb") else (2, 64)
    if route in ("bk4","bk4-nonfinite"):
        dim = 96
    if route == "gemm-dense":
        dim = 128
    kvheads = 1 if route.startswith("decode-eb") or route in ("queue", "queue-key", "decode-tc", "decode-int4-tc") else heads
    inputs = [rng.standard_normal((1, h, nmax, dim), dtype=np.float32)
              for h in (heads, kvheads, kvheads)]
    if route.startswith("queue"):
        q, k, v = inputs
        q.fill(0)
        q[..., 1] = 1
        k.fill(0)
        k[..., 0] = 128
        k[:, :, 1, 1] = .484375
        k[:, :, 2:, 1] = 2
        v[:, :, :2, 0] = [0, 1]
    alternate = [a.copy() for a in inputs]
    if route == "queue":
        alternate[0][0, 0, 2] = 0
    elif route == "queue-key":
        alternate[1][0, 0, 2, 1] = 0
    elif route.endswith("nonfinite"):
        alternate[2][:, :, cut+1, 0] = np.inf
    else:
        for a in alternate:
            a[:, :, history+cut+1:] *= -1
    scale = dim**-.5
    sinks = tensor(np.zeros(heads, np.float32), dtype)
    margins = None
    if route == "packed-sp":
        from tensor_cuda.apa_packed import PackedRegisteredMargins
        margins = PackedRegisteredMargins.load(reg.ROOT / "artifacts/apa_p1d/packed_e_q_table.json")

    if route == "encoder-causal":
        np.random.seed(81031)
        encoder = tc.nn.TransformerEncoderLayer(dim, 2, dim * 2)
        encoder.eval()
    if route == "dense-public":
        table = reg.PACKAGE.parents[1] / "artifacts/apa_sp2/e_q_table.json"
        expected = (reg.ROOT / "artifacts/apa_sp2/e_q_table.sha256").read_text().split()[0]
        margins = tc.RegisteredMargins.load(table, expected_sha256=expected)

    def run(n, changed):
        n += history
        source = alternate if changed else inputs
        q, k, v = [tensor(a[:, :, :n], dtype) for a in source]
        if route.startswith("decode-"):
            results = []
            packed = None
            fmt = "int4" if route.startswith("decode-int4") else "tq4"
            if route in ("decode-packed", "decode-tc", "decode-eb2b", "decode-eb3", "decode-eb4",
                          "decode-int4-r2", "decode-int4-tc"):
                packed = tc.ApaSpq1Workspace(k, n, fmt=fmt).packed
            for i in range(history,n):
                qi = q.slice(2, i, 1)
                ki, vi = k.slice(2, 0, i+1), v.slice(2, 0, i+1)
                if route in ("decode-packed","decode-tc","decode-int4-r2","decode-int4-tc"):
                    t = tc._C.apa_selective_attention_sp_d1_packed(qi, ki, vi, packed, scale, 2., True, fmt=fmt,
                              gqa_path="tc" if route.endswith("-tc") else "r2")
                elif route == "decode-eb3":
                    t = tc.apa_eb3(qi, ki, vi, packed, scale, 2.)
                elif route in ("decode-eb2b", "decode-eb4"):
                    codes, scales = tc.apa_eb2b_quantize(vi)
                    if route == "decode-eb4":
                        t = tc.apa_eb4(qi, ki, vi, codes, scales, packed, scale, 2., .125)
                    else:
                        t = tc.apa_eb2b(qi, ki, vi, codes, scales, packed, scale, .125,
                                       delta=2., carry="partition")
                elif route.startswith("decode-d1"):
                    t = tc._C.apa_selective_attention_sp_d1(qi, ki, ki*.75, vi, scale, 2., True,
                                dots="tensor" if route.endswith("tensor") else "ordered")
                elif route == "decode-dense":
                    t = tc._C.apa_selective_attention_sp(qi, ki, ki*.75, vi, scale, 2., True)
                elif route == "decode-split":
                    t = tc.apa_selective_attention(qi, ki, ki*.75, vi, scale, 1., True)
                else:
                    t = tc.apa_selective_attention_int4(qi, ki, vi, scale, 1., True)
                results.append(output(t))
            return {"out": np.concatenate(results, axis=0)}
        if route in ("positive", "flash-noncausal"):
            t = tc.fused_sdpa_noncausal(q, k, v, scale)
        elif route == "int4-noncausal":
            t = tc.apa_int4_sdpa_noncausal(q, k, v, scale, 1.)
        elif route == "encoder-causal":
            x = q.slice(1,0,1).reshape([1,n,dim])
            return {"out": raw(encoder(x,is_causal=True))[0]}
        elif route in ("sdpa", "eager-sdpa", "nonfinite", "causal-softmax"):
            tc._C.set_grad_enabled(route == "eager-sdpa")
            F.USE_FUSED_SOFTMAX = route == "causal-softmax"
            t = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif route in ("quant015", "quant100", "quant-nonfinite"):
            t = quant.apa_quant_attention(q, k, v, is_causal=True, bulk_bits=4,
                                         refine_percentile=1. if route == "quant100" else .15)
        elif route == "selective":
            t = tc.apa_selective_attention(q, k, k*.75, v, scale, 1.03643, True)
        elif route == "sink":
            t = tc.apa_selective_attention_sink(q, k, k*.75, v, sinks, scale, 1.03643, True)
        elif route in ("int4", "int4-workspace"):
            ws = tc.apa_int4_workspace(k, n+1) if route.endswith("workspace") else None
            t = tc.apa_selective_attention_int4(q, k, v, scale, 1.03643, True, workspace=ws)
        elif route == "train-forward":
            t = tc.apa_selective_train(q, k, k*.75, v, scale, 1.03643, True)
        elif route in ("bk4","bk4-nonfinite"):
            t = tc._C.apa_selective_fwd_train_variant(q, k, k*.75, v, scale, 1.03643, True, "h")[0]
        elif route.startswith(("legacy", "blend")):
            legacy = route.startswith("legacy")
            if legacy:
                # A valid visible score and the caller's baked-in sentinel coincide.
                scores = tensor(np.full((1, heads, n, n), -10000, np.float32), dtype)
                sink = tensor(np.full(heads, -10000, np.float32), dtype)
            else:
                scores = tc.matmul(q, k, alpha=scale, trans_b=True)
                sink = sinks
            args = (scores, scores, sink) if route.endswith("sink") else (scores, scores)
            blend = tc.apa_blend_softmax_sink if route.endswith("sink") else tc.apa_blend_softmax
            weights = blend(*args, 1., Lq=0 if legacy else n)
            t = tc.matmul(weights, v)
        elif route in ("gemm", "gemm-cached", "queue", "queue-key", "gemm-dense", "gemm-nonfinite"):
            codes, scales = tc.apa_gemm_selective_quantize_k(k) if route == "gemm-cached" else (None, None)
            t = tc.apa_gemm_selective_attention(q, k, v, 1. if route.startswith("queue") else scale,
                        (.6 if route.startswith("queue") else 0. if route == "gemm-dense" else 1.03643), True, k_codes=codes, k_scales=scales)
        elif route == "packed-sp":
            store = tc.quantize_sp2_keys(k, 4, storage="packed")
            t = tc.apa_selective_attention_sp(q, k, store, v, scale, .1, bulk_bits=4,
                                              margins=margins, is_causal=True)
        elif route == "packed-native":
            packed = tc.ApaSpq1Workspace(k,n,fmt="tq4").packed
            t = tc._spo2.packed_prefill(q,k,v,packed,scale,2.,True,None,False,fmt="tq4")
        elif route == "dense-public":
            kq = tc.quantize_sp2_keys(k,4,storage="dense")
            t = tc.apa_selective_attention_sp(q,k,kq,v,scale,.1,bulk_bits=4,margins=margins,is_causal=True)
        elif route == "dense-sp":
            t = tc._C.apa_selective_attention_sp(q, k, k*.75, v, scale, 2., True)
        else:
            raise ValueError(route)
        return {"out": output(t)}
    return run


# Decoder architecture follows Transformer (2017), RMSNorm (2019), RoPE (2021)
# and SwiGLU (2020). Seed, size, and per-op pairing are the PX1 fixture.
def decoder(route, dtype, base, cut):
    from tensor_cuda import functional as F
    rng = np.random.default_rng(1231)
    d, h, width, vocab = 256, 4, 64, 383
    def weight(a, b):
        return tensor(rng.standard_normal((a,b),dtype=np.float32) / np.sqrt(b), dtype)
    emb = weight(vocab,d)
    layers = [[weight(d,d) for _ in range(7)] for layer in range(4)]
    norm = tensor(np.ones(d, np.float32), "float32")
    ids = rng.integers(vocab, size=base+max(KS), dtype=np.int64)
    def run(n, changed):
        token = ids[:n].copy()
        if changed:
            token[cut+1:] = (token[cut+1:] + 1) % vocab
        records = {}
        def trace(op,t,heads=False,scores=False):
            if not changed:
                a = output(t) if heads else raw(t)[0]
                records[op] = (a[:base, :, :base] if scores else a[:base]).copy()
            return t
        def proj(op,x,w):
            return trace(op,tc.matmul(x,w,trans_b=True))
        x = trace("embedding",tc.embedding(emb,tensor(token[None],"int64")))
        cos, sin = F.rope_tables(n,width,"cuda")
        cos, sin = cos.astype(dtype), sin.astype(dtype)
        if not changed:
            records["cos_table"] = raw(cos)[:base]
            records["sin_table"] = raw(sin)[:base]
        for layer, (qw,kw,vw,ow,gw,uw,dw) in enumerate(layers):
            p = f"L{layer}_"
            z = trace(p+"norm1",tc.rms_norm(x,norm))
            def heads(tag,w):
                return proj(p+tag,z,w).reshape([1,n,h,width]).transpose(1,2)
            q = trace(p+"rope_q",tc.rope_apply(heads("q",qw),cos,sin),True)
            k = trace(p+"rope_k",tc.rope_apply(heads("k",kw),cos,sin),True)
            v = heads("v",vw)
            if route == "decoder-full":
                scores = trace(p+"QK",tc.matmul(q,k,alpha=width**-.5,trans_b=True),True,True)
                prob = trace(p+"softmax",tc.causal_softmax(scores),True,True)
                attn = tc.matmul(prob,v)
            else:
                kq = trace(p+"bulk_keys",k*.75,True)
                attn = tc.apa_selective_attention(q,k,kq,v,width**-.5,1.03643,True)
            a = trace(p+"attention",attn,True).transpose(1,2).reshape([1,n,d])
            x = trace(p+"res1",x+proj(p+"o",a,ow))
            z = trace(p+"norm2",tc.rms_norm(x,norm))
            g = trace(p+"silu",proj(p+"gate",z,gw).silu())
            u = proj(p+"up",z,uw)
            x = trace(p+"res2",x+proj(p+"down",trace(p+"multiply",g*u),dw))
        z = trace("norm_f",tc.rms_norm(x,norm))
        records["out"] = raw(tc.matmul(z,emb,trans_b=True))[0]
        return records
    return run


def main():
    global tc, np, memcpy
    line = sys.argv[1]
    reg.preflight(line)
    subprocess.run(["forge-gpu-lease-check", "--require-held"], check=True)
    folder = reg.ART / "gpu" / line
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError(f"thread pin missing: {name}")
    import numpy as np
    route, dtype = reg.LINES[line]
    os.environ["TC_ATTN_QTILE"] = "1" if route in CONTROL else "0"
    os.environ["TC_APA_SELECTIVE_PATH"] = "2" if route in ("decode-split","decode-df") else "0"
    for stage in ("V2","V3","V4"):
        os.environ["TC_APAMQ_DF_"+stage] = "1" if route == "decode-df" else "0"
    tc = engine()
    memcpy = ctypes.CDLL("libcudart.so.12").cudaMemcpy
    memcpy.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
    memcpy.restype = ctypes.c_int
    base = 9 if route.startswith("decode-") else 63
    if route in ("sdpa","selective","causal-softmax"):
        base = 1015
    if route == "gemm-dense":
        base = 515
    if route.startswith("queue"):
        base = 3
    cut = min(base-2, 31 if base >= 63 else base//2)
    if route == "bk4-nonfinite":
        cut = 14
    report = dict(line=line, module=str(reg.MODULE), sha256=reg.PIN, base=base, cut=cut, cache_prefix=history_size(route),
                  seed=1231 if route.startswith("decoder-") else 81031, dtype=dtype)
    with tc.no_grad():
        build = decoder if route.startswith("decoder-") else workload
        run = build(route,dtype,base,cut)
        a = save(folder,"base",run(base,False))
        b = save(folder,"rerun",{"out":run(base,False)["out"]})
        c = save(folder,"suffix",run(base,True))
        self_pair = compare(a["out"],b["out"],cut+1,dtype)
        content = compare(a["out"],c["out"],cut+1,dtype)
        words = [np.load(files["out"],allow_pickle=False)[:cut+1] for files in (a,b,c)]
        self_mask, change_mask = words[0] != words[1], words[0] != words[2]
        report.update(self_pair=self_pair,full_length_self=compare(a["out"],b["out"],base,dtype),
                      content=content,length={},
                      changed_words_also_in_self=int((change_mask & self_mask).sum()),
                      changed_words_outside_self=int((change_mask & ~self_mask).sum()))
        if route.startswith("gemm") or route.startswith("queue"):
            report["sb2_first_three_calls_totals"] = list(tc.apa_gemm_selective_stats(True))
        for k in KS:
            longer = save(folder,"plus"+str(k),run(base+k,False))
            comparisons = {op:compare(path,longer[op],base,dtype) for op,path in a.items()}
            report["length"][k] = dict(out=comparisons["out"],
                    first_divergence=next((op for op,v in comparisons.items() if v["differing_rows"]),None),
                    operations=comparisons)
    if self_pair["differing_words"]:
        verdict = "NONDETERMINISTIC; inspect paired differences"
    elif route in CONTROL:
        verdict = "CONTROL_DETECTED" if content["differing_words"] else "CONTROL_FAILED"
    else:
        pc = reg.ART / "gpu/positive_float32/result.json"
        valid = pc.exists() and json.loads(pc.read_text())["verdict"] == "CONTROL_DETECTED"
        verdict = ("BLOCKER" if content["differing_words"] else "NO_CONTENT_DIFFERENCE") if valid else "UNSCORED"
    report["verdict"] = verdict
    with (folder / "result.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(line,verdict)
    return int(verdict in ("BLOCKER","UNSCORED","CONTROL_FAILED") or verdict.startswith("NONDETERMINISTIC"))


if __name__ == "__main__":
    sys.exit(main())
