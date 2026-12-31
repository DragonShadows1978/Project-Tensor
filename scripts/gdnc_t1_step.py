"""Probe a single archived package with answer-only loss and layer replay."""
# GRM Q09, LDR2 and ENG-GDNC-M0 (2026), host views, port flags and package loading.
# Local E3 row integration. Unverified — lead to check.
from contextlib import ExitStack
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np

from gdnc_t1_core import ART, GRM, check, factor_names, read, sample, sha, targets, used

FLAGS = {
    "BlockTC.COMPUTE_DTYPE": "core/qwen35_tc.py:149-151 compute casts float32",
    "LinearTC.DTYPE": "core/mistral7b_tc.py:158-168 weight and bias storage left as loaded",
    "QuantLinearTC.FUSED_DECODE": "core/mistral7b_tc.py:130-145 small-row fused dispatch disabled",
    "RMSNormTC.USE_FUSED": "core/mistral7b_tc.py:208-213 inference norm disabled",
}


class HostArray:
    def __init__(self, array, dtype="float32"):
        self.data = array
        self.dtype = dtype

    def astype(self, dtype):
        return HostArray(self.data,dtype)

    def numpy(self):
        return self.data


def load(tc, package, host, row):
    p0 = read(ART/"P0.json")
    spec = p0["packages"][package]
    path = Path(spec["path"])
    if sha(path/"MANIFEST.sha256") != spec["sha256"]:
        raise ValueError(package)
    for rel, digest in p0["grm"].items():
        if sha(GRM/rel) != digest:
            raise ValueError(rel)
    sys.path.insert(1,str(GRM))
    from scripts.q09 import engine
    if engine.port()[0] is not tc:
        raise RuntimeError("engine identity")
    from scripts.ldr2 import lean_loader as lean
    port = lean.port
    if Path(port.__file__).resolve() != GRM/"core/qwen35_tc.py":
        raise RuntimeError("port identity")
    with ExitStack() as stack:
        if host:
            stack.enter_context(patch.object(tc,"tensor",HostArray))
            stack.enter_context(patch.object(tc,"set_alloc_pooling",lambda enabled: None))
        tc.set_alloc_pooling(False)
        before = None if host else sample(tc)
        row["before"] = before
        start = time.monotonic()
        model, info = lean.load_lean(path,tc)
        load_seconds = time.monotonic()-start
        tc.set_alloc_pooling(True)
        after = None if host else sample(tc)
    weights = 0 if host else used(after)-used(before)
    if after:
        after["residual"] -= weights
    row.update(weights=weights, after=after)
    port.BlockTC.COMPUTE_DTYPE = "float32"
    port.QuantLinearTC.FUSED_DECODE = port.RMSNormTC.USE_FUSED = False
    if any(lean.check_modules().values()) or info["config"] != package:
        raise ValueError("loader")
    imports = sorted({str(p.relative_to(GRM)) for mod in list(sys.modules.values())
                      if (f:=getattr(mod,"__file__",None)) and (p:=Path(f)).is_relative_to(GRM)})
    if set(imports)-set(p0["grm"]):
        raise ValueError(imports)
    detail = dict(load_seconds=load_seconds,package=package, manifest=spec["sha256"], imports=imports, flags=FLAGS,
                  storage=port.LinearTC.DTYPE, before=before,after=after,weights=weights,
                  arrays=info["arrays"],array_bytes=info["array_bytes"],lean_check=True,
                  transfers="host views only" if host else "live", engine=info["measure_engine"])
    return model, port, detail


# Hu et al., LoRA (2021), additive low-rank branch. T1 rank, scales and targets.
# Unverified — lead to check.
class Adapter:
    def __init__(self, tc, base, a, b):
        self.tc, self.base, self.a, self.b = tc,base,a,b

    def __call__(self, x):
        return self.base(x) + self.tc.matmul(self.tc.matmul(x,self.a),self.b)


def prepare(tc, port, model, plan, host, stack, row):
    cfg = model.config
    L,n,X,T = (plan[k] for k in ("L","layers","X","vocab"))
    check((cfg.hidden_dim,cfg.vocab_size)==(X,T) and cfg.tie_word_embeddings,"config")
    check(len(model.layers)>=n and model.lm_head.out_features==T,"head")
    device = "cpu" if host else "cuda"
    ids = np.random.default_rng([plan["seed"],L,0]).integers(T,size=(1,L),dtype=np.int64)
    rng = np.random.default_rng([plan["seed"],L,1])
    labels = np.zeros((90,T),np.float32)
    labels[np.arange(90),ids[0,-90:]] = 1
    target = tc.tensor(labels,device=device)
    with ExitStack() as views:
        if host:
            views.enter_context(patch.object(tc,"tensor",HostArray))
        for name in ("rope_cos","rope_sin","_rope_len"):
            stack.enter_context(patch.object(model,name,0 if name=="_rope_len" else None))
        model.extend_rope(4096)
        if host:
            x = model.embed_tokens(ids)
            check(x.data.shape==(1,L,X) and x.data.dtype==np.float32,"embedding")
    check(model.rope_cos.dtype==model.rope_sin.dtype=="float32","rope")
    layers = model.layers[:n]
    for i,block in enumerate(layers):
        check(block.is_attn==(i in plan["full"]),"layer type")
        if block.is_attn:
            stack.enter_context(patch.object(block.mixer,"attention_mode","standard"))
        else:
            check(block.mixer.prefill_path=="op","prefill switch")
    params = {}
    for i,part,attr in targets(plan):
        owner = layers[i].mlp if part=="mlp" else layers[i].mixer
        base = getattr(owner,attr)
        check(type(base) is port.QuantLinearTC and base.bits==4,"target class")
        d,w = base.in_features,base.out_features
        key = f"{i}.{part}.{attr}."
        for ab,shape,var in (("A",(d,16),1/d),("B",(16,w),1e-3)):
            arr = rng.standard_normal(shape,dtype=np.float32)*np.float32(math.sqrt(var))
            p = tc.tensor(arr,device=device,requires_grad=True)
            check(p.requires_grad and p.dtype=="float32" and tuple(p.shape)==shape,"factor")
            params[key+ab] = p
        stack.enter_context(patch.object(owner,attr,Adapter(tc,base,params[key+"A"],params[key+"B"])))
    check(list(params)==factor_names(plan) and len(params)==plan["factors"],"target count")
    shapes = {k:list(v.shape) for k,v in params.items()}
    row.update(shapes=shapes, tokens=ids.tolist(), init="variance A=1/in B=1e-3, scale=1",
               positions=[L-91,L-1], target=list(target.shape), mode="standard")
    return layers,ids,target,params


# Gated Delta Networks (2024), ENG-GDNC-B1-F3 (2026) zero-state VJP.
# GRM Qwen35_TC (2026), cache=None at block entry. Unverified — lead to check.
class Route:
    def __init__(self, tc, stack, plan):
        self.tc,self.plan = tc,plan
        self.prefill = tc.gated_delta_prefill
        self.sdpa = tc.functional.scaled_dot_product_attention
        stack.enter_context(patch.object(tc,"gated_delta_prefill",self.delta))
        stack.enter_context(patch.object(tc.functional,"scaled_dot_product_attention",self.dense))

    def start(self):
        self.calls = dict(chunked=[],dense=[],prefill=[],dense_forward=[])
        return self.calls

    def delta(self,q,k,v,a,b,A_neg,dt_bias,state):
        check(self.i in self.plan["delta"] and not any(t.requires_grad for t in (A_neg,dt_bias,state)),
              "delta constants")
        if not self.tc.is_grad_enabled():
            result = self.prefill(q,k,v,a,b,A_neg,dt_bias,state)
            self.calls["prefill"].append(self.i)
            return result
        check(all(t.requires_grad for t in (q,k,v,a,b)),"delta operands")
        y = self.tc.gated_delta_chunked(q,k,v,a,b,A_neg,dt_bias)
        check(y.requires_grad,"chunked graph")
        self.calls["chunked"].append(self.i)
        return y,None

    def dense(self,*args,**kwargs):
        check(self.i in self.plan["full"] and kwargs.get("is_causal"),"dense route")
        y = self.sdpa(*args,**kwargs)
        grad = self.tc.is_grad_enabled()
        check(not grad or y.requires_grad,"dense graph")
        self.calls["dense" if grad else "dense_forward"].append(self.i)
        return y

    def block(self,model,layers,i,x):
        self.i = i
        y = layers[i](x,model.rope_cos,model.rope_sin,cache=None)[0]
        check(y.dtype=="float32" and list(y.shape)==[1,self.plan["L"],self.plan["X"]],"layer output")
        return y


def leaf(x):
    y = x.detach()
    y.requires_grad = True
    return y


def head(tc,model,x,target):
    h = model.norm(x).slice(1,x.shape[1]-91,90)
    logits = model.lm_head(h).reshape([90,model.config.vocab_size])
    return tc.cross_entropy(logits,target)


# Chen et al., Training Deep Nets with Sublinear Memory Cost (2016), layer replay.
# Linnainmaa (1970), reverse accumulation. Local scalar seed via ENG-GDNC-B1-F3 (2026).
# Unverified — lead to check.
def gradients(tc,model,layers,ids,target,route,plain):
    if plain:
        x = leaf(model.embed_tokens(ids))
        for i in range(len(layers)):
            x = route.block(model,layers,i,x)
        loss = head(tc,model,x,target)
        loss.backward()
        return loss.detach()
    saved = []
    with tc.no_grad():
        x = model.embed_tokens(ids)
        for i in range(len(layers)):
            check(not x.requires_grad and x.dtype=="float32","saved input")
            saved.append(x)
            x = route.block(model,layers,i,x)
    x = leaf(x)
    loss = head(tc,model,x,target)
    loss.backward()
    value,dy = loss.detach(),x.grad
    del loss,x
    while saved:
        x = leaf(saved.pop())
        y = route.block(model,layers,len(saved),x)
        (y*dy).sum().backward()
        dy = x.grad
        del x,y
    return value


def summary(g):
    return dict(finite=bool(np.isfinite(g).all()),nonzero=bool(np.any(g!=0)))


def inspect_grads(params, keep=None, replay=None):
    stats,errors = {},{}
    for key,p in params.items():
        if p.grad is None:
            stats[key] = dict(finite=False,nonzero=False,missing=True)
            continue
        g = p.grad.numpy()
        check(tuple(g.shape)==tuple(p.shape),"gradient shape")
        stats[key] = summary(g)
        if keep is not None:
            keep[key] = g.copy()
        if replay is not None and key in replay:
            ref = g.astype(np.float64)
            e = float(np.max(np.abs(replay[key]-ref)))/max(float(np.max(np.abs(ref))),1e-30)
            errors[key] = e if math.isfinite(e) else "nonfinite"
    return stats,errors


def observe(value,calls):
    a = value.numpy()
    loss = float(a.item())
    return dict(loss=loss if math.isfinite(loss) else str(loss),loss_bytes=a.tobytes().hex(),
                chunked_count=len(calls["chunked"]),calls=calls)


def compare(tc,model,inputs,route,row):
    layers,ids,target,params = inputs
    replay = {}
    for plain in (False,True):
        for p in params.values():
            p.zero_grad()
        calls = route.start()
        loss = gradients(tc,model,layers,ids,target,route,plain)
        tc.synchronize()
        step = observe(loss,calls)
        step["layout"] = "plain" if plain else "replay"
        row["steps"].append(step)
        step["grads"],errors = inspect_grads(params,replay=replay) if plain else inspect_grads(params,keep=replay)
    row.update(errors=errors,reference="plain",same_loss_bytes=row["steps"][0]["loss_bytes"]==step["loss_bytes"])


# Loshchilov and Hutter, Decoupled Weight Decay Regularization (2019), engine AdamW.
# ENG-GDNC-M0 (2026), high-water counters. Unverified — lead to check.
def measure(tc,model,inputs,route,row,optimizer):
    layers,ids,target,params = inputs
    tc.synchronize()
    row["load_start"] = os.getloadavg()[0]
    timed = row["quiet"][-1]<18 and row["load_start"]<18
    tc.reset_memory_high()
    times = []
    for i in range(4):
        if i==1:
            tc.reset_memory_high()
            row["baseline"] = sample(tc,row["weights"])
        calls = route.start()
        start = time.perf_counter()
        optimizer.zero_grad()
        loss = gradients(tc,model,layers,ids,target,route,False)
        optimizer.step()
        tc.synchronize()
        seconds = time.perf_counter()-start
        record = observe(loss,calls)
        record.update(update=optimizer.t,seconds=seconds if timed else "not timed")
        row["steps"].append(record)
        if i==0:
            row["warm"] = sample(tc,row["weights"])
        else:
            times.append(seconds)
        if i in (0,1):
            record["grads"] = inspect_grads(params)[0]
        del loss
    row["load_end"] = os.getloadavg()[0]
    row["median_seconds"] = statistics.median(times) if timed else "not timed"
    row["last"] = sample(tc,row["weights"])


def probe(tc,plan,host,row):
    model,port,row["load"] = load(tc,plan["package"],host,row)
    with ExitStack() as stack:
        inputs = prepare(tc,port,model,plan,host,stack,row)
        route = Route(tc,stack,plan)
        opt = None if plan["name"]=="T0" else tc.optim.AdamW(inputs[-1].values(),lr=1e-4)
        if host:
            check(tc.is_grad_enabled() and callable(tc.gated_delta_chunked),"E3 entry")
            row.update(terminal="prepared",optimizer_params=len(opt.params) if opt else 0)
            return
        if opt is None:
            compare(tc,model,inputs,route,row)
        else:
            measure(tc,model,inputs,route,row,opt)
        row["terminal"] = "measured"
