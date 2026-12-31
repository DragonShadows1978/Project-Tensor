"""Run one archived package through the block and inventory probes."""
# GRM Q09, LDR2 and Qwen35_TC (2026) package path. ENG-DNPF1 (2026) forward.
# Chen et al. (2016) replay and Hu et al. (2021) LoRA via D1-F1.
# Local VJP lifetime and reservations. Unverified — lead to check.
from contextlib import ExitStack
import gc
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from gdnc_m0_build import ART, TMP, sha
from gdnc_m0_core import bank_shape, forward, sample, used
from gdnc_m0_formulas import LIMIT, LENGTHS, MODES, blocks, inventories
from gdnc_m0_suite import read

GRM = TMP / "grm"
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


def load(tc, package, host):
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
        start = time.monotonic()
        model, info = lean.load_lean(path,tc)
        load_seconds = time.monotonic()-start
        tc.set_alloc_pooling(True)
        after = None if host else sample(tc)
    weights = 0 if host else used(after)-used(before)
    if after:
        after["residual"] -= weights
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
    return model, detail


def attach(tc, value, xs, bank):
    def refuse(dy, needs, saved=bank):
        raise RuntimeError("ENG-GDNC-M0 forbids backward")
    return tc.attach_vjp(value,xs,refuse,name="gdnc_m0")


def trace_block(tc, trace):
    real = tc.gated_delta_prefill

    def wrapped(*args):
        xs, state = args[:7],args[7]
        shape = bank_shape(xs[0].shape[1],128,state.shape)
        bank = tc.empty(shape)
        ys, final = forward(tc,real,xs,bank,state,128)
        with tc.no_grad():
            value = tc.cat(ys,dim=1)
        y = attach(tc,value,xs,bank)
        trace.update(attention="core/qwen35_tc.py:271", chunks=len(ys), bank=list(shape),
                     operands=[x.requires_grad for x in xs], vjp_grad=y.requires_grad)
        return y,final

    def active(arg):
        if isinstance(arg,(tuple,list)):
            return any(map(active,arg))
        return bool(getattr(arg,"requires_grad",False))

    def watch(op,fn):
        def call(*args,**kwargs):
            result = fn(*args,**kwargs)
            if tc.is_grad_enabled() and active(args) and not active(result):
                frame = sys._getframe(1)
                location = Path(frame.f_code.co_filename)
                trace["cuts"].setdefault(op,f"{location.name}:{frame.f_lineno}")
            if op == "apa_blend_softmax":
                trace.update(attention="core/qwen35_tc.py:404 -> core/mistral7b_tc.py:298",
                             blend_grad=result.requires_grad,score_grad=active(args))
            elif op == "scaled_dot_product_attention":
                frame = sys._getframe(1)
                trace.update(attention=f"core/{Path(frame.f_code.co_filename).name}:{frame.f_lineno}",
                             dense_grad=result.requires_grad)
            return result
        return call

    stack = ExitStack()
    stack.enter_context(patch.object(tc,"gated_delta_prefill",wrapped))
    for obj,names in [(tc.functional,"scaled_dot_product_attention"),
                      (tc,"matmul cat int4_linear intn_linear apa_blend_softmax attach_vjp"),
                      (tc.Tensor,"__add__ __mul__ mean pow float astype slice reshape transpose expand silu sigmoid detach")]:
        for name in names.split():
            stack.enter_context(patch.object(obj,name,watch(name,getattr(obj,name))))
    return stack


def release(tc, weights):
    gc.collect()
    tc.synchronize()
    tc.empty_cache()
    return sample(tc,weights)


# GRM Qwen35_TC (2026) dispatch, unittest.mock.patch (2012) scoped overrides.
# F1 pairs modes and reads back each call. Unverified — lead to check.
def run_block(tc, model, rope, plan, weights, host):
    layer = plan["layer"]
    obj = model.layers[layer]
    if model.config.layer_types[layer] != plan["kind"] or model.config.hidden_dim != plan["X"]:
        raise ValueError("config mismatch")
    route = plan["route"]
    if obj.is_attn != (route is not None):
        raise ValueError("block kind")
    if obj.is_attn and obj.mixer.attention_mode != MODES["A"]:
        raise ValueError("loaded attention mode")
    with ExitStack() as stack:
        if route == "D":
            stack.enter_context(patch.object(obj.mixer,"attention_mode",MODES["D"]))
        mode = obj.mixer.attention_mode if obj.is_attn else obj.mixer.prefill_path
        if mode != MODES[route]:
            raise ValueError(mode)
        return measure_block(tc,obj,rope,plan,weights,host,mode)


def measure_block(tc, obj, rope, plan, weights, host, mode):
    L, layer = plan["L"],plan["layer"]
    row = dict(plan=plan,mode=mode)
    if not host:
        tc.reset_memory_high()
        before = sample(tc,weights)
        row["before"] = before
        if plan["predicted_peak"] > before["device_free"]-2**30:
            return dict(row,terminal="skipped, predicted over")
    array = np.random.default_rng([20261230,layer,L]).standard_normal((1,L,plan["X"]),dtype=np.float32)
    trace = dict(cuts={})
    with trace_block(tc,trace) as stack:
        if plan["route"] == "D":
            for cache in ("_causal_cache","_GUARD_CONST"):
                stack.enter_context(patch.object(tc.functional,cache,{}))
        if host:
            leaf = tc.tensor(array,device="cpu",requires_grad=True)
            if not obj.is_attn:
                value = tc.empty(1,device="cpu")
                bank = tc.empty(1,device="cpu")
                if not attach(tc,value,[leaf]*7,bank).requires_grad:
                    raise ValueError("VJP attachment")
            if not leaf.requires_grad:
                raise ValueError("leaf")
            return dict(row,input=list(leaf.shape),terminal="prepared block input")
        x = tc.tensor(array,requires_grad=True)
        if not (tc.is_grad_enabled() and x.requires_grad and x.dtype == "float32"):
            raise ValueError("grad input")
        row["call"] = sample(tc,weights)
        y = obj(x,rope.rope_cos,rope.rope_sin,cache=None)[0]
        if obj.is_attn:
            row["mode_after"] = obj.mixer.attention_mode
        row.update(after=sample(tc,weights),grad=y.requires_grad,trace=trace,dtype=y.dtype)
        del x,y
    tc.quant._TABLE_TENSORS.clear()
    return dict(row,released=release(tc,weights),terminal="block")


def inventory(tc, plan, weights):
    tc.reset_memory_high()
    held = []
    row = dict(plan=plan, before=sample(tc,weights),steps=[],terminal="reserved")
    for key,n in plan["parts"]:
        if key == "Head90":
            held.pop()
            row["between"] = release(tc,weights)
        before = sample(tc,weights)
        step = dict(component=key,bytes=n,before=before)
        row["steps"].append(step)
        if used(before)+n > LIMIT:
            row.update(terminal="crossing",crossing=key,lower_bound=used(before)+n)
            break
        try:
            held.append(tc.empty(n,dtype="uint8"))
        except (RuntimeError, MemoryError) as exc:
            row.update(terminal="allocation failure",error=str(exc),failed=key)
        step["after"] = sample(tc,weights)
        if "failed" in row:
            break
    held.clear()
    row["released"] = release(tc,weights)
    return row


def prepare_inventory(plan):
    requests = []
    for name,n in plan["parts"]:
        if type(n) is not int or not 0<=n<2**63:
            raise ValueError(name)
        requests.append(dict(key=name,shape=[n],dtype="uint8"))
    return dict(plan=plan,requests=requests,terminal="prepared tc.empty")


def probe(tc, package, host):
    model, detail = load(tc,package,host)
    size = "4B" if package.startswith("4B-") else "0.8B"
    weights = detail["weights"]
    rope = type(model).__new__(type(model))
    rope.config, rope._rope_len = model.config,0
    with ExitStack() as stack:
        if host:
            stack.enter_context(patch.object(tc,"tensor",HostArray))
        rope.extend_rope(max(LENGTHS))
    b = [run_block(tc,model,rope,p,weights,host) for p in blocks(size)]
    del rope
    if not host:
        detail["after_B"] = release(tc,weights)
    c = [prepare_inventory(p) if host else inventory(tc,p,weights)
         for p in inventories(size)]
    return dict(load=detail,B=b,C=c,terminal="prepared B C" if host else "B C")
