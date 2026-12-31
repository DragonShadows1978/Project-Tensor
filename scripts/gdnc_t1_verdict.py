"""Check completed steps and report device readings, including partial rows."""
# ENG-GDNC-M0 (2026) pool accounting. ENG-GDNC-T1 (2026) layer and factor census.
# Unverified — lead to check.
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_t1_core import E3, TMP, check, factor_names, layout, read, save, sha, used
from gdnc_t1_line import GPU, preflight

KEYS = ("device_total","device_free","pool_used_current","pool_used_high","pool_reserved_current","pool_reserved_high")


def reading(s,weights):
    check(all(type(s[k]) is int and s[k]>=0 for k in KEYS),"integer counters")
    check(s["device_total"]>0 and used(s)>=0 and s["pool_used_current"]<=s["pool_used_high"]
          and s["pool_reserved_current"]<=s["pool_reserved_high"],"pool reading")
    check(s["residual"]==used(s)-s["pool_reserved_current"]-weights,"residual")


def live(grads,plan):
    check(set(grads)==set(factor_names(plan)) and len(grads)==plan["factors"],"gradient census")
    for key,g in grads.items():
        check(g["finite"] is True and g["nonzero"] is True,"gradient "+key)


def step_check(plan,step,i):
    check(type(step["loss"]) in (float,int) and math.isfinite(step["loss"]),"loss")
    calls = step["calls"]
    t0 = plan["name"]=="T0"
    plain = t0 and i==1
    d,f = plan["delta"],plan["full"]
    check(step["chunked_count"]==len(d) and calls["chunked"]==(d if plain else d[::-1]),"chunked")
    check(calls["dense"]==(f if plain else f[::-1]),"dense")
    check(calls["prefill"]==([] if plain else d) and calls["dense_forward"]==([] if plain else f),"forward")
    if t0:
        check(step["layout"]==("plain" if plain else "replay"),"layout")
        check(len(bytes.fromhex(step["loss_bytes"]))==4,"loss bytes")
    else:
        check(step["update"]==i+1,"AdamW step")
    if t0 or i==1:
        live(step["grads"],plan)


def verdict(name,r):
    plan = layout(name)
    check(r["module"]==E3,"module")
    check(r["host"] is False and r["plan"]==plan,"row")
    steps = r["steps"]
    t0 = name=="T0"
    result = dict(name=name,terminal=r["terminal"],completed=len(steps),module=E3)
    check(len(steps)<=(2 if t0 else 4),"step count")
    if steps:
        check(set(r["shapes"])==set(factor_names(plan)) and r["mode"]=="standard","target set")
        check(r["positions"]==[plan["L"]-91,plan["L"]-1] and r["target"]==[90,plan["vocab"]],"Head90")
        for i,step in enumerate(steps):
            step_check(plan,step,i)
    if r["terminal"]=="allocation failure":
        check(bool(r["error"]) and all(type(r["failure_reading"][k]) is int for k in KEYS),"allocation receipt")
        if len(steps)==1 and not t0:
            live(steps[0]["grads"],plan)
        return dict(result,error=r["error"],reading=r["failure_reading"],gradient_check_step=min(len(steps),2))
    check(r["terminal"]=="measured" and len(steps)==(2 if t0 else 4),"terminal")
    reading(r["before"],0)
    weights = used(r["after"])-used(r["before"])
    check(weights==r["weights"],"weights")
    reading(r["after"],weights)
    if t0:
        check(set(r["errors"])==set(factor_names(plan)) and r["reference"]=="plain","T0 coverage")
        losses = [s["loss_bytes"] for s in steps]
        check(r["same_loss_bytes"]==(losses[0]==losses[1]),"T0 comparison")
        return dict(result,loss_bytes=losses,same_loss_bytes=r["same_loss_bytes"],errors=r["errors"],
                    metric="max abs(replay - plain) / max(max abs(plain),1e-30), whole factor, report only")
    for k in ("warm","baseline","last"):
        reading(r[k],weights)
    base,high = r["baseline"]["pool_used_current"],r["last"]["pool_used_high"]
    check(high>=base and r["baseline"]["pool_used_high"]==base,"reset")
    gate = r["quiet"]
    check(1<=len(gate)<=11 and all(x>=18 for x in gate[:-1]) and (gate[-1]<18 or len(gate)==11),"quiet gate")
    times = [s["seconds"] for s in steps]
    timed = gate[-1]<18 and r["load_start"]<18
    if timed:
        check(all(type(t) in (int,float) and math.isfinite(t) and t>=0 for t in times),"timings")
        check(statistics.median(times[1:])==r["median_seconds"],"median")
    else:
        check(times==["not timed"]*4 and r["median_seconds"]=="not timed","busy")
    return dict(result,weights=weights,baseline_bytes=base,pool_used_high=high,whole_step_peak_bytes=high-base,
                residual=r["last"]["residual"],readings={k:r[k] for k in ("before","after","warm","baseline","last")},
                load_start=r["load_start"],load_end=r["load_end"],quiet=gate,seconds=times[1:],
                median_seconds=r["median_seconds"],warmup_seconds=times[0],factors=plan["factors"],
                losses=[s["loss"] for s in steps],chunked_counts=[s["chunked_count"] for s in steps])


def finalize(name,out):
    check(out.resolve().is_relative_to(TMP),"outside scratch")
    path = out/"RESULT.json"
    try:
        report = dict(verdict(name,read(path)),verdict="PASS")
    except (ValueError,TypeError,KeyError,IndexError) as error:
        report = dict(name=name,terminal="rejected",verdict="RED",reason=str(error))
    report.update(result=str(path),sha256=sha(path))
    save(out/"VERDICT.json",report)
    return report


def main(name,folder=GPU):
    spec = preflight(name)
    for suffix in ("","_r2"):
        out = folder/(name+suffix)
        dispatch = read(folder/(out.name+".json"))
        if dispatch["forge_exit"]==75 and not out.exists() and not suffix:
            continue
        check(dispatch["forge_exit"]==0 and dispatch["line"]==name,"job exit")
        check(dispatch["argv"]==[*spec["argv"][:-1],str(out)],"dispatch argv")
        check(dispatch["quiet"]==read(out/"RESULT.json")["quiet"],"load trace")
        result = finalize(name,out)
        print(name,result["verdict"],result["terminal"],str(out/"VERDICT.json"))
        return int(result["verdict"]!="PASS")


if __name__=="__main__":
    action,name = sys.argv[1:]
    check(action=="check","action")
    raise SystemExit(main(name))
