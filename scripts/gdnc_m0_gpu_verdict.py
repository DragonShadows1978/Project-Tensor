"""Judge synchronized readings for a sealed GDNC-M0 line."""
# ENG-DNPF1 (2026) sealed receipts. NVIDIA CUDA 11.2 (2020) pool attributes.
# ENG-GDNC-D1-F1 (2026) geometry, Chen et al. (2016) replay, Hu et al. (2021) LoRA.
# Local registered comparisons and attribution. Unverified — lead to check.
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_m0_build import ART, save, sha
from gdnc_m0_suite import read, outcomes
from gdnc_m0_gpu_line import GPU, MANIFEST, preflight
from gdnc_m0_core import used
from gdnc_m0_formulas import LIMIT, MODES, TYPES, core, blocks, inventories

MIB = 2**20
KEYS = ("device_total","device_free","pool_used_current","pool_used_high",
        "pool_reserved_current","pool_reserved_high")


def require(value,label):
    if not value:
        raise ValueError(label)


def reading(s,weights=0):
    require(all(type(s[k]) is int and s[k]>=0 for k in KEYS),"counter type")
    require(0<=used(s) and s["device_total"]>0,"device")
    require(s["pool_used_current"]<=s["pool_used_high"] and
            s["pool_reserved_current"]<=s["pool_reserved_high"],"high")
    require(s["residual"]==used(s)-s["pool_reserved_current"]-weights,"residual")
    return used(s)


def calibration(row):
    b,a,d,r = [row[k] for k in ("before","allocated","dropped","reset")]
    for s in (b,a,d,r):
        reading(s)
    return (a["pool_used_high"]-b["pool_used_current"]>=64*MIB and
            a["pool_used_current"]-b["pool_used_current"]>=64*MIB and
            d["pool_used_high"]>=a["pool_used_high"] and
            d["pool_used_current"]==b["pool_used_current"] and
            all(r[f"pool_{k}_high"]==r[f"pool_{k}_current"] for k in ("used","reserved")))


def judge_a(row,case):
    size,L,C = case
    plan = core(*case)
    require(row["plan"]==plan and row["terminal"]=="a4 reserved","A plan")
    _,H,Hk,Dk,Dv = plan["shape"]
    S = 4*((L+C-1)//C)*H*Dk*Dv
    other = 4*(L*(2*Hk*Dk+H*Dv+2*H)+2*H)
    samples = row["readings"]
    require(len(samples)==5 and row["outputs"]==(L+C-1)//C,"A census")
    for s in samples:
        reading(s)
    deltas = [v["pool_used_high"]-u["pool_used_high"] for u,v in zip(samples,samples[1:])]
    phases = {}
    for i,(measured,requested) in enumerate(zip(deltas,row["requested"],strict=True),1):
        phases[f"a{i}"] = dict(measured=measured,requested=requested,excess=measured-requested,
                                current_delta=samples[i]["pool_used_current"]-samples[i-1]["pool_used_current"],
                                simulated=i==4)
    phases["a3"].update(requested_live=row["a3_live"],requested_transient=row["requested"][2]-row["a3_live"])
    return dict(case=case,phases=phases,transient=samples[3]["pool_used_high"]-samples[3]["pool_used_current"],
                other32=other,S=S,gates={"G-A1":20*abs(deltas[0]-other)<=deltas[0],
                                         "G-A2":20*abs(deltas[1]-S)<=deltas[1]})


# ENG-GDNC-M0 (2026) one-sided test. F1 checks route and trace per plan. Unverified — lead to check.
def judge_b(row,plan,loaded,weights):
    route = plan["route"]
    require(row["plan"]==plan and row["mode"]==MODES[route],"B plan or mode")
    before = row["before"]
    reading(before,weights)
    out = dict(L=plan["L"],kind=plan["kind"],route=route,mode=row["mode"],formula=plan["formula"],terms=plan["terms"],
               terminal=row["terminal"],predicted_peak=plan["predicted_peak"],free=before["device_free"])
    if plan["predicted_peak"]>before["device_free"]-2**30:
        require(row["terminal"]=="skipped, predicted over","B skip")
        return dict(out,gates={})
    require(row["terminal"]=="block" and row["dtype"]=="float32","B run")
    after, released = row["after"],row["released"]
    for s in (row["call"],after,released):
        reading(s,weights)
    retained = after["pool_used_current"]-before["pool_used_current"]
    peak = after["pool_used_high"]-before["pool_used_current"]
    release_delta = released["pool_used_current"]-before["pool_used_current"]
    trace = row["trace"]
    out.update(retained=retained,peak=peak,transient=peak-retained,scratch=plan["scratch"],
               release_delta=release_delta,trace=trace)
    if route is not None:
        out["mode_after"] = row["mode_after"]
        require(row["mode_after"]==MODES[route],"B mode readback")
        if route == "A":
            require(trace["attention"].startswith("core/qwen35_tc.py:404") and
                    "blend_grad" in trace and "dense_grad" not in trace,"B blend")
        else:
            require(trace["attention"]=="core/qwen35_tc.py:408" and
                    "dense_grad" in trace and "blend_grad" not in trace,"B dense")
    if not row["grad"]:
        require(bool(trace["cuts"]),"missing first grad cut")
        return dict(out,gates={"G-B0":False},first_cut=next(iter(trace["cuts"].items())))
    if plan["kind"]==TYPES[0]:
        require(trace["attention"]=="core/qwen35_tc.py:271" and
                trace["chunks"]==(plan["L"]+127)//128 and len(trace["operands"])==7,"B core")
    if 5*retained<4*plan["formula"]:
        terms = dict(plan["absent"])
        out["reconciliation"] = dict(absent_or_duplicate=terms,
            remaining_formula_minus_retained=plan["formula"]-retained-sum(terms.values()),
            basis="D1-F1 DESIGN:187-190, Qwen35:235-244,394-410, Mistral:288-301, bindings.cpp:2672-2679")
    limit = plan["formula"]
    return dict(out,gates={"G-B0":True,"G-B1":retained<=limit,"G-B2":abs(release_delta)<=MIB})


def judge_c(row,plan,weights):
    require(row["plan"]==plan,"C plan")
    first = row["before"]
    residual = first["residual"]
    prediction = plan["total"]-plan["Weights"]+weights+residual
    fit = prediction<=LIMIT
    seen = [reading(first,weights)]
    steps = row["steps"]
    require(0<len(steps)<=len(plan["parts"]),"C count")
    terminal = "reserved"
    crossing = None
    for i,step in enumerate(steps):
        key,n = plan["parts"][i]
        require([step["component"],step["bytes"]]==[key,n],"C order")
        if key=="Head90":
            seen.append(reading(row["between"],weights))
        now = reading(step["before"],weights)
        seen.append(now)
        if now+n>LIMIT:
            require(i==len(steps)-1 and "after" not in step and
                    row["crossing"]==key and row["lower_bound"]==now+n,"first crossing")
            terminal = "crossing"
            crossing = dict(component=key,lower_bound=now+n)
            break
        seen.append(reading(step["after"],weights))
        if "failed" in row and row["failed"]==key:
            require(i==len(steps)-1 and row["error"],"failure receipt")
            terminal = "allocation failure"
            break
    seen.append(reading(row["released"],weights))
    require(terminal==row["terminal"] and (terminal!="reserved" or len(steps)==len(plan["parts"])),"C terminal")
    peak = max(seen)
    gates = {"G-C1":terminal=="reserved" and peak<=LIMIT} if fit else {"G-C2":crossing is not None}
    return dict(L=plan["L"],route=plan["route"],replay=plan["replay"],weights=weights,residual=residual,
                prediction=prediction,fit=fit,peak=peak,peak_minus_prediction=peak-prediction,terminal=terminal,
                crossing=crossing,error=row.get("error"),gates=gates)


def verify(name,spec,result):
    require(result["line"]==name and not result["host"] and result["status"]=="COMPLETE","job")
    workers = result["workers"]
    require(len(workers)==len(spec.get("cases",[0])),"worker census")
    for w in workers:
        require(not w["host"] and w["exit"]==0 and w["module"]==spec["module_sha256"]["E"],"worker")
        require(reading(w["first"])<=1_500_000_000,"G0")
    gates = {"G0":True}
    rows = {}
    w = workers[0]
    if name=="L1":
        rep = result["S2"]
        require(sha(rep["xml"])==rep["xml_sha256"] and outcomes(rep["xml"])==rep["outcomes"],"S2 XML")
        ids = rep["outcomes"]
        passed = {k for k,v in ids.items() if v=="passed"}
        for k,retries in rep["retries"].items():
            require(len(retries)<=3,"retry count")
            for r in retries:
                if r["complete"] and outcomes(r["xml"])=={k:"passed"}:
                    passed.add(k)
        gates.update({"G-R1":calibration(w),"S2":rep["complete"] and not rep["unresolved"] and
                      all(any(k.startswith(f+"::") for k in passed) for f in spec["files"]["E"])
                      and all(v=="skipped" or k in passed for k,v in ids.items())})
    elif name=="L2":
        rows["A"] = [judge_a(w,c) for w,c in zip(workers,spec["cases"],strict=True)]
    else:
        info = w["load"]
        require(info["package"]==spec["package"] and info["lean_check"] and info["transfers"]=="live","package")
        size = "4B" if info["package"].startswith("4B-") else "0.8B"
        weights = info["weights"]
        require(reading(info["after"],weights)-reading(info["before"])==weights>0,"weights")
        reading(info["after_B"],weights)
        plans = blocks(size)
        rows["B"] = [judge_b(r,p,info["after"],weights) for r,p in zip(w["B"],plans,strict=True)]
        require(all(any(r["route"]==k and r["gates"] for r in rows["B"]) for k in MODES),"empty B")
        rows["C"] = [judge_c(r,p,weights) for r,p in zip(w["C"],inventories(size),strict=True)]
    for group in rows.values():
        for r in group:
            for k,v in r["gates"].items():
                gates[k] = gates.get(k,True) and v
    return dict(line=name,gates=gates,rows=rows,verdict="PASS" if all(gates.values()) else "RED")


def live(name):
    spec = preflight(name)
    folder = GPU/name
    if (GPU/(name+"_r2")).exists():
        require(read(GPU/(name+".json"))["forge_exit"]==75,"retry")
        folder = GPU/(name+"_r2")
    result = read(folder/"RESULT.json")
    try:
        verdict = verify(name,spec,result)
    except Exception as exc:
        verdict = dict(line=name,verdict="RED",status=result["status"],error=str(exc))
    path = folder/"VERDICT.json"
    if not path.exists():
        save(path,verdict)
    require(read(path)==verdict and verdict["verdict"]=="PASS",str(path))
    return verdict


if __name__=="__main__":
    for name in (read(MANIFEST)["order"] if sys.argv[1:]==["all"] else [sys.argv[2]]):
        print(name,live(name)["gates"])
