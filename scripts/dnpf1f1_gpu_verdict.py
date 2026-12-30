"""Verify sealed GPU returns or constructed post-device fixtures."""
# Project-Tensor CARRY-I1 (2026) coverage and verdict fixtures. Mutation testing
# (1978). Local DNPF1 comparators and negative fixtures. Unverified — lead to check.
from pathlib import Path
import copy
import os
import math
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import save
from dnpf1f1_gpu_line import ART, TMP, GPU, MANIFEST, preflight
from dnpf1_suite import read, comparisons
from dnpf1f1_gpu_rows import require, key, selected, SHAPES, OUTPUTS, metrics


# ENG-DNPF1-F1 R1 (2026), local pooled null floor and one-sided rule.
# Higham (2002), normwise forward error. Unverified — lead to check infinity norm.
def grade(rows):
    summary = {}
    for k in OUTPUTS:
        values = [r["null"][k] for r in rows.values()]
        require(all(math.isfinite(v) and v>=0 for v in values),"invalid null")
        peak = max(values)
        floor = max(4*2**-24,2*peak)
        count = sum(v>floor/2 for v in values)
        summary[k] = dict(null_max=peak,floor=floor,rows=len(values),false_failures=count,
                          false_failure_rate=count/len(values))
    for row in rows.values():
        verdicts = {}
        for k in OUTPUTS:
            a,b = row["op"][k],row["composed"][k]
            for item in (a,b):
                scale,delta = item["ref_max"],item["max_abs"]
                require(all(math.isfinite(v) and v>=0 for v in (scale,delta,item["nerr"])),"invalid error")
                require(item["nerr"]==(delta/scale if scale else delta),"inconsistent nerr")
            require(a["ref_max"]==b["ref_max"],"reference mismatch")
            scale = row["null_ref"][k]
            require(math.isfinite(scale) and scale>=0,"invalid null scale")
            bar = 2*b["nerr"]+summary[k]["floor"]
            ok = (a["nonzero"] and b["nonzero"]) if a["ref_max"] else a["max_abs"]==b["max_abs"]==0
            ok = ok and (scale>0 or row["null"][k]==0) and a["nerr"]<=bar and a["nerr"]<=1e-5
            verdicts[k] = dict(bar=bar,ceiling=1e-5,verdict="PASS" if ok else "RED")
        row["outputs"] = verdicts
        row["verdict"] = "PASS" if all(v["verdict"]=="PASS" for v in verdicts.values()) else "RED"
    return summary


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
    require(name=="P4F","line")
    rows = result["E"]["rows"]
    for c in todo:
        i,n,z = c
        r = rows[key(c)]
        require((r["shape"],r["L"],r["z"])==(list(SHAPES[i]),n,z),"row identity")
    checked = copy.deepcopy(rows)
    require(grade(checked)==result["summary"] and checked==rows,"inconsistent verdict")
    failed = [id for id,r in checked.items() if r["verdict"]!="PASS"]
    require(not failed and result["verdict"]=="PASS",f"P4F failed rows {failed}")


def terminal(name,spec,line,path,fixture=None):
    require(line["forge_exit"]==0 and line["argv"]==[*spec["argv"][:-1],str(path)],"forge exit or argv")
    result = read(path/"RESULT.json")
    verify(name,spec,result,fixture)
    quiet = result["quiet"] and (not line["samples"] or line["samples"][-1]["quiet"]) and line["end"]["quiet"]
    return dict(line=name,verdict="PASS",quiet=quiet,receipt=str(path/"RESULT.json"))


def live(name):
    spec = preflight(name)
    first = read(GPU/(name+".json"))
    path = GPU/(name+"_r2" if first["forge_exit"]==75 else name)
    return terminal(name,spec,read(GPU/(path.name+".json")),path)


def evaluate(result):
    rows = result["E"]["rows"]
    result["summary"] = grade(rows)
    result["verdict"] = "PASS" if all(r["verdict"]=="PASS" for r in rows.values()) else "RED"


def trial(folder,name,spec,label,data,expected,c=None,rc=0):
    path = folder/label
    path.mkdir(parents=True)
    line = dict(argv=[*spec["argv"][:-1],str(path)],forge_exit=rc,samples=[],end={"quiet":True})
    save(path/"RESULT.json",data)
    save(path/"supervisor.json",line)
    reason = ""
    try:
        actual = terminal(name,spec,read(path/"supervisor.json"),path,c)["verdict"]
    except ValueError as exc:
        actual,reason = "RED",str(exc)
    return dict(case=label,expected=expected,actual=actual,reason=reason,forge_exit=rc,
                result=data.get("verdict"),path=str(path),matched=actual==expected)


def fixtures(lines):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="99","CPU only")
    folder = TMP/"fixtures"
    folder.mkdir()
    receipt = []
    for name,spec in lines.items():
        data = dict(line=name,modules=spec["module_sha256"],nice=0,host=False,quiet=True,status="COMPLETE")
        if name.startswith("S2"):
            reports = []
            for arm in "BE":
                ids = {p+"::fixture":"passed" for p in spec["files"][arm]}
                reports.append(dict(arm=arm+"g",outcomes=ids,complete=True))
            data.update(suites=reports,comparison=comparisons(*reports,None,gpu=True))
            receipt.append(trial(folder/name,name,spec,"equal",data,"PASS"))
            reports[0]["complete"] = False
            receipt.append(trial(folder/name,name,spec,"incomplete",data,"RED"))
            continue
        for i in (3,1):
            batch,heads,_,width,cols = SHAPES[i]
            for n in (1,512):
                c = i,n,1
                shapes = [(batch,n,heads,cols),(batch,heads,width,cols)]
                for target,k in enumerate(OUTPUTS):
                    for label,scale,x,y,expected in (
                        ("equal",1,0,0,"PASS"),("triple",1,4e-6,1e-6,"RED"),
                        ("zero_nonzero",0,1e-8,0,"RED"),("zero_equal",0,0,0,"PASS"),
                        ("ceiling",50000,1,1,"RED"),("timeout",1,0,0,"RED"),
                        ("rounding",1,2**-23,0,"PASS")):
                        oracle = [np.ones(shape,np.float64) for shape in shapes]
                        oracle[target].fill(scale)
                        oracle[target].flat[0] = 0
                        op,base = [[a.astype(np.float32) for a in oracle] for _ in range(2)]
                        op[target].flat[0],base[target].flat[0] = x,y
                        paired = [np.concatenate((a,a)) for a in base]
                        row = metrics(c,op,base,paired,oracle)
                        data["E"] = dict(module=spec["module_sha256"]["E"],markers=[],rows={key(c):row})
                        evaluate(data)
                        t = trial(folder/name/key(c)/k,name,spec,label,data,expected,c,124 if label=="timeout" else 0)
                        t.update(target=k,row=row,summary=data["summary"])
                        t["matched"] &= data["verdict"]==("PASS" if label=="timeout" else expected)
                        receipt.append(t)
    probe = {}
    for z in (0,1):
        c = (3,1,z)
        out = np.ones((1,1,4,4),np.float32)
        state = np.ones((1,4,32,4),np.float32)
        out.flat[0] = state.flat[0] = 0
        op = [out.copy(),state.copy()]
        batch = [np.concatenate((a,a)) for a in (out,state)]
        batch[0].flat[0] = 2**-20 if z==0 else 0
        op[0].flat[0] = 2**-19 if z else 0
        probe[key(c)] = metrics(c,op,(out,state),batch,(out,state))
    summary = grade(probe)
    matched = (summary["out"]["floor"]==2**-19 and summary["state"]["floor"]==2**-22
               and all(r["verdict"]=="PASS" for r in probe.values())
               and all(v["false_failure_rate"]==0 for v in summary.values()))
    receipt.append(dict(case="pooled_null",rows=probe,summary=summary,matched=matched,
                        expected="PASS",actual="PASS" if matched else "RED"))
    ok = all(t["matched"] for t in receipt)
    save(ART/"VERDICT_FIXTURES.json",dict(verdict="PASS" if ok else "RED",count=len(receipt),cases=receipt))
    print("fixture checks",len(receipt),ok)
    require(ok,"fixture mismatch")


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
