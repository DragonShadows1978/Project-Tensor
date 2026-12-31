"""Verify sealed returns and exercise post-device checks."""
# CARRY-I1, ENG-DNPF1 and ENG-GDNC-M0 (2026), verdict fixtures and pins.
# Mutation testing (1978). Local GDNC checks. Unverified — lead to check.
from pathlib import Path
import copy
import math
import statistics
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_b1f3_build import ART,TMP,save
from gdnc_b1f3_gpu_line import GPU,MANIFEST,preflight
from gdnc_b1f3_suite import read
from gdnc_b1f3_reference import MANIFEST as REFERENCES
from gdnc_b1f3_core import memory_check,limits,exact
from gdnc_b1f3_gpu_rows import (require,key,selected,FAULTS,SHAPES,errors,arrays,draws,
                               targets,pair,passes,BARS,compare_leaves)


def control(result):
    for c in selected("M"):
        e,m=[dict(result[a]["rows"][key(c)]) for a in ("E3","M3")]
        require(e.pop("control")==6 and m.pop("control")==[True]*6 and m==e,"unset mismatch")
        require(all(passes(e,k,c[1]) for k in BARS),"control failed")


def check_suite(spec,result):
    row=result["suite"]
    paths=spec["files"]["E3"]
    ids=row["outcomes"]
    require(row["complete"] and row["arm"]=="E3g" and row["nice"]==0,"suite")
    require(all(any(k.startswith(p+"::") for k in ids) for p in paths),"missing file")
    members={k for k in read(ART/"S1_B.json")["outcomes"] if k.split("::")[0] in paths}
    require(members and members<=set(ids),"BASE coverage")
    for k,status in ids.items():
        if status!="passed":
            tries=result["retries"].get(k,[])
            require(0<len(tries)<=3 and any(t["complete"] and t["outcomes"]=={k:"passed"} for t in tries),k)


def verify_flips(rows):
    exact_null=rows["null"]["matches"]==[True]*5
    for label in ("null","A_neg","dt_bias"):
        r=rows[label]
        require(r["frozen_none"],label+" frozen gradient")
        if label!="null":
            require(r["matches"]==[True]*5 if exact_null else
                    all(passes(r["metrics"],k,33) for k in list(BARS)[1:]),label+" leaves")
    return "bitwise" if exact_null else "non-bitwise null, G2 bars"


def verify(name,spec,result,fixture=None):
    require(result["line"]==name and result["status"]=="COMPLETE" and result["host"] is False,"incomplete")
    require(result["modules"]==spec["module_sha256"],"module mismatch")
    if name in ("P5","S2"):
        require(result["nice"]==0,"nice")
    if name=="S2":
        return check_suite(spec,result)
    if name=="P5" and result["start"]["load"]>=18:
        require(result.get("timing")=="not timed","load")
        return
    todo=[fixture] if fixture and name!="M" else selected(name)
    for arm in spec["builds"]:
        data=result[arm]
        require(data["module"]==spec["module_sha256"][arm] and not data["markers"],"pin or marker")
        require(set(data["rows"])=={key(c) for c in todo},"coverage")
    if name=="M":
        control(result)
        survivors=[]
        for f,desc in FAULTS.items():
            hit=result[f]
            label="GDNC_MUTANT_LINE "+f
            require(hit["module"]==spec["module_sha256"]["M3"] and hit["markers"]
                    and set(hit["markers"])=={label},"marker "+f)
            require(list(hit["rows"])==[key(desc[:3])],"wrong row")
            row=hit["rows"][key(desc[:3])]
            if passes(row,desc[3],desc[1]):
                survivors.append(f)
        require(not survivors,"survived "+str(survivors))
        return
    for c in todo:
        i,n,z=c
        row=result[spec["builds"][-1]]["rows"][key(c)]
        if name.startswith("G12"):
            require(set(row)==set(BARS),"metrics")
            for k in BARS:
                require(passes(row,k,n),f"{c} {k} {row[k]}")
        elif name=="G3":
            require(memory_check(row,SHAPES[i],n),"memory "+key(c))
        elif name=="G4":
            if c==(3,33,0) or fixture:
                verify_flips(row["flips"])
            require(row["matches"]==[True]*5 and row["node"] and row["detached"],"autograd")
            require(len(row["frozen"])==2 and all("gated_delta_chunked" in s for s in row["frozen"]),"frozen")
            require(abs(row["released"])<=2**20 and row["live"]==limits(SHAPES[i],n)["out"],"no grad")
        elif name=="G7":
            count=4 if n==1 else 2
            require(result["B"]["rows"][key(c)]==count and row==[True]*count,"bytes")
        elif name=="P5":
            times=row["samples_ms"]
            require(len(times)==11 and all(math.isfinite(x) and x>0 for x in times)
                    and row["median_ms"]==statistics.median(times),"timing")
        else:
            raise ValueError(name)


def live(name):
    spec=preflight(name)
    first=read(GPU/(name+".json"))
    path=GPU/(name+"_r2" if first["forge_exit"]==75 else name)
    line=read(GPU/(path.name+".json"))
    require(line["argv"]==[*spec["argv"][:-1],str(path)],"argv")
    if name=="P5" and line.get("status")=="not timed":
        require(len(line["samples"])==11 and all(x["load"]>=18 for x in line["samples"]),"quiet window")
        return dict(line=name,verdict="not timed",samples=line["samples"])
    require(line["forge_exit"]==0,"forge exit")
    result=read(path/"RESULT.json")
    verify(name,spec,result)
    report=dict(line=name,verdict=result.get("timing","PASS"),receipt=str(path/"RESULT.json"))
    if name=="G4":
        report["R2"]=verify_flips(result["E3"]["rows"]["3_33_0"]["flips"])
    if name=="P5" and report["verdict"]=="PASS":
        report["medians_ms"]={str(n):dict(E3=result["E3"]["rows"][key(c)]["median_ms"],B1=spec["B1_ms"][str(n)])
                               for c in selected(name) for n in [c[1]]}
    return report


class Array:
    def __init__(self,x):
        self.x=x

    def numpy(self):
        return self.x


def fixture(name,spec,c,metrics,ys,folder):
    i,n,z=c
    shape=SHAPES[i]
    plan=limits(shape,n)
    r=dict(line=name,host=False,nice=spec["nice"],modules=spec["module_sha256"],start={"load":1},status="COMPLETE")
    for arm,h in r["modules"].items():
        r[arm]=dict(module=h,markers=[],rows={key(c):copy.deepcopy(metrics)})
    if name=="M":
        for a in ("E3","M3"):
            r[a]["rows"]={}
        for f,desc in FAULTS.items():
            k=key(desc[:3])
            base={x:dict(finite=True,error=0.,nonzero=(x!="da" or desc[1]>1)) for x in BARS}
            r["E3"]["rows"][k]=dict(base,control=6)
            r["M3"]["rows"][k]=dict(base,control=[True]*6)
            bad=copy.deepcopy(base)
            bad[desc[3]]["error"]=1.
            r[f]=dict(module=r["M3"]["module"],markers=["GDNC_MUTANT_LINE "+f],rows={k:bad})
    if name=="G3":
        r["E3"]["rows"][key(c)]=dict(first=dict(pool_used_current=0),before=dict(pool_used_current=0),
          after=dict(pool_used_current=plan["forward"]),ready=dict(pool_used_current=0),
          done=dict(pool_used_high=plan["backward"]),released=dict(pool_used_current=0),
          gradients=[list(x.shape) for x in ys[1:]])
    if name=="G4":
        r["E3"]["rows"][key(c)]=dict(matches=[exact(Array(a),Array(a.copy())) for a in ys[1:]],
           flips={tag:dict(frozen_none=True,**compare_leaves(ys[1:],ys[1:])) for tag in ("null","A_neg","dt_bias")},
           node=True,frozen=["gated_delta_chunked"]*2,detached=True,live=plan["out"],released=0)
    if name=="G7":
        state=np.zeros((shape[0],shape[1],shape[3],shape[4]),np.float32)
        values=[ys[0],state]* (2 if n==1 else 1)
        for a in ("B","E3"):
            r[a]["rows"][key(c)]=pair(folder,key(c),a,values)
    if name=="P5":
        r["E3"]["rows"][key(c)]=dict(samples_ms=list(range(1,12)),median_ms=6)
    if name=="S2":
        files=spec["files"]["E3"]
        ids={k:"passed" for k in read(ART/"S1_E3.json")["outcomes"] if k.split("::")[0] in files}
        r["suite"]=dict(arm="E3g",outcomes=ids,nice=0,complete=True)
        r["retries"]={}
    return r


def fixtures(label):
    folder=TMP/label
    folder.mkdir()
    lines=read(MANIFEST)["lines"]
    rows=[]
    for c in [(0,1,0),(5,128,0),(11,128,0),(4,6000,0)]:
        xs=draws(c)
        expected=targets(c,xs,read(REFERENCES)["rows"])
        ys=arrays([Array(x.astype("f")) for x in expected],expected)
        metrics=errors(ys,expected)
        for name,spec in lines.items():
            r=fixture(name,spec,c,metrics,ys,folder)
            verify(name,spec,r,c)
            if name.startswith("G12"):
                r[spec["builds"][0]]["rows"][key(c)]["da"]["nonzero"]=(c[1]==1)
            elif name=="G3":
                r["E3"]["rows"][key(c)]["released"]["pool_used_current"]=2**20+1
            elif name=="G4":
                flips=r["E3"]["rows"][key(c)]["flips"]
                if c==(5,128,0):
                    flips["null"]["matches"][0]=False
                    verify(name,spec,r,c)
                    flips["dt_bias"]["metrics"]["dv"]["error"]=1.
                elif c[1]==1:
                    flips["A_neg"]["matches"][0]=False
                else:
                    flips["dt_bias"]["frozen_none"]=False
            elif name=="G7":
                r["E3"]["rows"][key(c)][0]=False
            elif name=="M":
                r["mK8" if c[0]==11 else "mK7"]["markers"]=[]
            elif name=="P5":
                r["E3"]["rows"][key(c)]["median_ms"]=0
            else:
                r["suite"]["complete"]=False
            try:
                verify(name,spec,r,c)
            except ValueError as exc:
                rows.append(dict(line=name,case=c,shape=SHAPES[c[0]],terminal="reference, constructed readback, comparison and verdict",rejected=str(exc)))
            else:
                raise ValueError("bad fixture passed")
    save(ART/"VERDICT_FIXTURES.json",dict(verdict="PASS",rows=rows,scope="Constructed returns only. M uses each named metric row and S2 uses suite IDs. No device execution."))


if __name__=="__main__":
    action,*args=sys.argv[1:]
    if action=="fixtures":
        fixtures(*args)
    else:
        failed=False
        for name in (args if action=="check" else read(MANIFEST)["order"]):
            try:
                result=live(name)
            except Exception as exc:
                result=dict(line=name,verdict="RED",error=str(exc))
                failed=True
            print(result)
            if action=="check":
                first=read(GPU/(name+".json"))
                dest=GPU/(name+"_r2" if first["forge_exit"]==75 else name)
                save(dest/"VERDICT.json" if dest.exists() else GPU/(dest.name+"_verdict.json"),result)
        raise SystemExit(int(failed))
