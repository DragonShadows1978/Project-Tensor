"""Sample a single pooled Gated DeltaNet forward and backward."""
# NVIDIA CUDA 11.2 (2020) cudaMallocAsync, cudaMemPoolGetAttribute.
# Gated Delta Networks (2024) via ENG-DNPF1 (2026) recurrence and draws.
# ENG-GDNC-D1-F1 (2026) entry bank, local counter phases. Unverified — lead to check.
import gc
import time
import statistics

def used(s):
    return s["device_total"] - s["device_free"]


def sample(tc, weights=0):
    tc.synchronize()
    s = tc.memory_stats()
    return dict(s, residual=used(s)-s["pool_reserved_current"]-weights)


def release(tc):
    gc.collect()
    tc.synchronize()
    tc.empty_cache()
    return sample(tc)


def limits(shape,L):
    B,H,J,K,V=shape
    S=4*B*((L+127)//128)*H*K*V
    grad5=4*B*L*(2*J*K+H*V+2*H)
    out=4*B*L*H*V
    tile=4*B*H*(12*128**2+10*128*max(K,V)+16*128)
    other=grad5+8*H
    gdnc=grad5+out+12*B*H*K*V+tile
    return dict(S=S,other32=other,out=out,grad5=grad5,gdnc=gdnc,tile=tile,
                forward=S+other+out,backward=gdnc+grad5)


def memory(tc,make):
    tc.set_alloc_pooling(True)
    data={"first":release(tc)}
    xs=make()[:7]
    tc.reset_memory_high()
    data["before"]=sample(tc)
    y=tc.gated_delta_chunked(*xs)
    data["after"]=sample(tc)
    loss=y.sum()
    tc.synchronize()
    tc.reset_memory_high()
    data["ready"]=sample(tc)
    loss.backward()
    data["done"]=sample(tc)
    data["gradients"]=[list(x.grad.shape) for x in xs[:5]]
    del loss,y,xs
    data["released"]=release(tc)
    return data


def memory_check(row,shape,L):
    plan=limits(shape,L)
    def current(name):
        return row[name]["pool_used_current"]
    retained=current("after")-current("before")
    peak=row["done"]["pool_used_high"]-current("ready")
    released=current("released")-current("first")
    B,H,J,K,V=shape
    expected=[[B,L,J,K]]*2+[[B,L,H,V],[B,L,H],[B,L,H]]
    return (plan["out"]+plan["S"]<=retained and retained*100<=105*plan["forward"]
            and plan["grad5"]<=peak and peak*100<=105*plan["backward"]
            and abs(released)<=2**20 and row["gradients"]==expected)


def exact(left,right):
    a,b=left.numpy(),right.numpy()
    return a.shape==b.shape and a.dtype==b.dtype=="float32" and a.tobytes()==b.tobytes()


def autograd(tc,make):
    from unittest.mock import patch
    tc.set_alloc_pooling(True)
    *xs,w=make()
    with patch.object(tc,"attach_vjp",wraps=tc.attach_vjp) as attach:
        y=tc.gated_delta_chunked(*xs)
        value,inputs,callback=attach.call_args.args
        active=tuple(x.requires_grad for x in inputs)
        direct=callback(w,active)
        (y*w).sum().backward()
        checks=[exact(x.grad,g) for x,g in zip(xs[:5],direct[:5],strict=True)]
        node=(attach.call_count==1 and y.requires_grad and len(inputs)==8 and
              all(x is z for x,z in zip(xs,inputs[:7],strict=True)) and direct[5:]==(None,)*3)
        del direct,callback,inputs,value,y
    del attach
    frozen=[]
    for i in (5,6):
        xs[i].requires_grad=True
        try:
            tc.gated_delta_chunked(*xs)
        except RuntimeError as exc:
            frozen.append(str(exc))
        finally:
            xs[i].requires_grad=False
    before=release(tc)["pool_used_current"]
    with patch.object(tc,"attach_vjp",wraps=tc.attach_vjp) as attach,tc.no_grad():
        y=tc.gated_delta_chunked(*xs)
        detached=not y.requires_grad and not attach.called
        live=sample(tc)["pool_used_current"]-before
        del y
    delta=release(tc)["pool_used_current"]-before
    return dict(matches=checks,node=node,frozen=frozen,detached=detached,live=live,released=delta)


def timing(tc,make):
    *xs,w=make()
    def call():
        for x in xs[:5]:
            x.zero_grad()
        y=tc.gated_delta_chunked(*xs)
        (y*w).sum().backward()
        tc.synchronize()
    start=time.perf_counter()
    while time.perf_counter()-start<2:
        call()
    for _ in range(3):
        call()
    samples=[]
    for _ in range(11):
        t=time.perf_counter()
        call()
        samples.append(1000*(time.perf_counter()-t))
    return dict(samples_ms=samples,median_ms=statistics.median(samples))
