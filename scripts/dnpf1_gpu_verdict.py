"""Verify sealed GPU returns or constructed post-device fixtures."""
# Project-Tensor CARRY-I1 (2026) coverage and verdict fixtures. Mutation testing
# (1978). Local DNPF1 comparators and negative fixtures. Unverified — lead to check.
from pathlib import Path
import io
import math
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import ART, save
from dnpf1_gpu_line import GPU, MANIFEST, preflight
from dnpf1_suite import read, comparisons
from dnpf1_gpu_rows import (require, key, selected, invalid, FAULTS, SHAPES, speeds, errors, same,
                             contract, snapshot, compare_fault, draws, exact_pair)

METRICS = {"out_abs","out_rel","state_abs","state_rel"}


def verify(name,spec,result,fixture=None):
    require(result["line"]==name and result["status"]=="COMPLETE" and result["host"] is False,"incomplete")
    require(result["modules"]==spec["module_sha256"],"module mismatch")
    if name.startswith(("S2","P5")):
        require(result["nice"]==0,"nice")
    if name.startswith("S2"):
        a,b = result["suites"]
        require(a["arm"]=="Bg" and b["arm"]=="Eg","suite arms")
        for arm,row in zip("BE",(a,b)):
            require(row["complete"] and row["outcomes"],"missing outcomes")
            for p in spec["files"][arm]:
                if "/test_" in p:
                    require(any(k.startswith(p+"::") for k in row["outcomes"]),p)
        comp = result["comparison"]
        diffs = {k:[v,b["outcomes"].get(k)] for k,v in a["outcomes"].items() if b["outcomes"].get(k)!=v}
        require(comp["verdict"]=="PASS" and comp["differences"]==diffs and not comp["unexpected"],"suite delta")
        for k in diffs:
            require(any(r["complete"] and r["outcomes"]=={k:"passed"} for r in comp["retries"][k]),"bad retry")
        for k in comp["additional_ids"]:
            require(b["outcomes"][k]=="passed","new test failed")
        return
    todo = [fixture] if fixture else selected(name)
    for arm in spec["builds"]:
        data = result[arm]
        require(data["module"]==spec["module_sha256"][arm] and not data["markers"],"pin or marker")
        require(set(data["rows"])=={key(c) for c in todo},"coverage")
    if name=="P13":
        refusals = result["E"]["refusals"]
        require(set(refusals)=={x[0] for x in invalid()} and all("gated_delta_prefill" in s for s in refusals.values()),"P3")
    if name=="M":
        for f,desc in FAULTS.items():
            hit = result[f]
            require(hit["module"]==spec["module_sha256"]["M"] and hit["markers"]==["DNPF1_MUTANT_LINE "+f],"marker")
            require(list(hit["rows"])==[key(desc[:3])] and desc[3] in hit["rows"][key(desc[:3])],"wrong kill")
    for c in todo:
        i,n,z = c
        row = result["E"]["rows"][key(c)]
        if name=="P13":
            require(row==dict(tokens=n,chunks=[512,512,493] if n==1517 else [],contract=True,bitwise=True),"P1")
        elif name=="P2":
            for arm in "BE":
                require(result[arm]["rows"][key(c)]==dict(steps=n,compared=arm=="E"),"P2")
        elif name=="M":
            require(row==result["M"]["rows"][key(c)]==[],"unset")
        elif name=="P4":
            require(all(set(row[k])==METRICS for k in ("op","composed")),"metrics")
            for k in METRICS:
                x,y = row["op"][k],row["composed"][k]
                require(math.isfinite(x) and math.isfinite(y) and 0<=x<=2*y+1e-6 and y>=0,f"P4 {c} {k}: {x} vs {y}")
        elif name.startswith("P5"):
            require(result["start"]["load"]<24,"start load")
            samples = row["samples_ms"]
            require(list(samples)==["op","chained","composed","op2"] and
                    all(len(x)==31 and all(math.isfinite(t) and t>0 for t in x) for x in samples.values()),"samples")
            require(row==speeds(samples,i),"median or projection")
            if i==0 and n==207:
                m = row["median_ms"]
                require(m["op"]<=.1*m["composed"] and m["op"]<=.5*m["chained"],"speed bar")
        else:
            raise ValueError(name)


def live(name):
    spec = preflight(name)
    first = read(GPU/(name+".json"))
    path = GPU/(name+"_r2" if first["forge_exit"]==75 else name)
    line = read(GPU/(path.name+".json"))
    require(line["forge_exit"]==0 and line["argv"]==[*spec["argv"][:-1],str(path)],"forge exit or argv")
    result = read(path/"RESULT.json")
    verify(name,spec,result)
    quiet = result["quiet"] and (not line["samples"] or line["samples"][-1]["quiet"]) and line["end"]["quiet"]
    return dict(line=name,verdict="PASS",quiet=quiet,receipt=str(path/"RESULT.json"))


class Array:
    def __init__(self,x):
        self.x = x
        self.shape = x.shape

    def data_ptr(self):
        return self.x.__array_interface__["data"][0]

    def numpy(self):
        return self.x


def fixture(name,spec,c,out,state):
    i,n,z = c
    data = dict(line=name,modules=spec["module_sha256"],nice=0,host=False,start=dict(load=1),status="COMPLETE")
    if name.startswith("S2"):
        reports = []
        for arm in "BE":
            ids = {p+"::fixture":"passed" for p in spec["files"][arm] if "/test_" in p}
            reports.append(dict(arm=arm+"g",outcomes=ids,complete=True))
        data.update(suites=reports,comparison=comparisons(*reports,None,gpu=True))
        return data
    for arm in spec["builds"]:
        row = []
        if name=="P13":
            row = dict(tokens=n,chunks=[512,512,493] if n==1517 else [],bitwise=True,contract=True)
        elif name=="P2":
            row = dict(steps=n,compared=arm=="E")
        elif name=="P4":
            vals = errors((out,state),(out.astype(float),state.astype(float)))
            row = dict(op=vals.copy(),composed=vals.copy())
        elif name.startswith("P5"):
            row = speeds({k:[v]*31 for k,v in zip(("op","chained","composed","op2"),(1,3,11,1))},i)
        data[arm] = dict(rows={key(c):row},markers=[],module=spec["module_sha256"][arm],
                         refusals={label:"gated_delta_prefill" for label,_,_ in invalid()})
    if name=="M":
        for f,desc in FAULTS.items():
            changed = desc[3]
            old = (out+1 if changed=="out" else out,state+1 if changed=="state" else state)
            bad = compare_fault(f,out,state,["state"] if changed=="input_state" else [],old)
            data[f] = dict(rows={key(desc[:3]):bad},markers=["DNPF1_MUTANT_LINE "+f],module=spec["module_sha256"]["M"])
    return data


def rejected(fn):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError("negative control accepted")


def fixtures(lines):
    receipt = []
    for i,n in [(3,1),(3,1517),(1,1),(1,1517),(0,207)]:
        c = (i,n,1)
        args = list(map(Array,draws(*c)))
        result = [Array(np.ones_like(args[j].x)) for j in (2,7)]
        before = snapshot(args)
        out,state,changes = contract(args,before,result)
        require(not changes and same(out,out.copy()) and same(state,state.copy()),"fixture readback")
        rejected(lambda:contract(args,before,(args[2],result[1])))
        pair = (out,state)
        exact_pair(pair,(np.concatenate(np.split(out,[512,1024],axis=1),axis=1),state.copy()),"P1")
        stream = io.BytesIO()
        for x in pair:
            np.save(stream,x,allow_pickle=False)
        stream.seek(0)
        exact_pair(pair,(np.load(stream,allow_pickle=False) for _ in pair),"P2")
        rejected(lambda:exact_pair(pair,(out+1,state),"P1"))
        rejected(lambda:exact_pair(pair,(out,state+1),"P2"))
        for name,spec in lines.items():
            data = fixture(name,spec,c,out,state)
            verify(name,spec,data,c)
            if name.startswith("S2"):
                data["suites"][0]["complete"] = False
            elif name=="M":
                data["mP3"]["markers"] = []
            elif name=="P4":
                data["E"]["rows"][key(c)]["op"]["out_abs"] = 2e-6
            elif name.startswith("P5") and c==(0,207,1):
                data["E"]["rows"][key(c)] = speeds(dict(op=[2]*31,chained=[3]*31,composed=[11]*31,op2=[2]*31),i)
            elif name=="P13":
                data["E"]["refusals"] = {}
            else:
                data["E"]["rows"] = {}
            rejected(lambda:verify(name,spec,data,c))
            receipt.append(dict(line=name,shape=SHAPES[i],length=n,readback=True,alias_refused=True,
                                verdict="ACCEPT",negative="REJECT",terminal="PASS"))
    save(ART/"VERDICT_FIXTURES.json",receipt)
    print("fixture checks",len(receipt))


if __name__ == "__main__":
    action,*args=sys.argv[1:]
    lines = read(MANIFEST)["lines"]
    if action=="fixtures":
        fixtures(lines)
    else:
        failed = False
        for name in lines if action=="all" else args:
            try:
                verdict = live(name)
            except Exception as exc:
                verdict = dict(line=name,verdict="RED",reason=str(exc))
                failed = True
            print(verdict)
            dest = GPU/(name+"_VERDICT.json")
            if not dest.exists():
                save(dest,verdict)
        raise SystemExit(int(failed))
