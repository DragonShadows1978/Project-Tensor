"""Verify sealed GPU returns or constructed post-device fixtures."""
# Project-Tensor ENG-DNPF1 (2026) isolated rows, exact bytes, lease and verdicts.
# F4 adds exact mixed-storage checks using ENG8-H (2026) diagnostics.
from pathlib import Path
import io
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1f4_build import ART, save, read
from dnpf1f4_gpu_line import GPU, MANIFEST, preflight
from dnpf1f4_gpu_rows import (require, key, selected, invalid, expected, SHAPES, same,
                               contract, snapshot, draws, exact_pair, mixed_expected, check_mixed)


def target(name, arm, n):
    if name=="G1":
        return dict(tokens=n,chunks=[512,512,493] if n==1517 else [],contract=True,bitwise=True,compared=arm=="Epp")
    if name=="G2":
        return dict(steps=n,compared=arm=="Epp")
    raise ValueError(name)


def verify(name,spec,result,fixture=None):
    require(result["line"]==name and result["status"]=="COMPLETE" and result["host"] is False,"incomplete")
    require(result["modules"]==spec["module_sha256"],"module mismatch")
    todo = [fixture] if fixture and name not in ("G3","G4") else selected(name)
    for arm in spec["builds"]:
        data = result[arm]
        require(data["module"]==spec["module_sha256"][arm] and not data["markers"] and not data["host"],"pin or marker")
        require(set(data["rows"])=={key(c) for c in todo},"coverage")
        for c in todo:
            require(data["rows"][key(c)]==target(name,arm,c[1]),f"{name} {arm} {key(c)}")
    if name=="G4":
        check_mixed(result["B"]["refusals"], result["Epp"]["refusals"], False)
    if name=="G3":
        refusals = result["Epp"]["refusals"]
        require(set(refusals)=={x[0] for x in invalid()} and all("gated_delta_prefill" in s for s in refusals.values()),"P3")
        require(refusals=={label:expected(label,i,False) for label,i,_ in invalid()},"G3 messages")


def live(name):
    spec = preflight(name)
    first = read(GPU/(name+".json"))
    path = GPU/(name+"_r2" if first["forge_exit"]==75 else name)
    line = read(GPU/(path.name+".json"))
    require(line["forge_exit"]==0 and line["argv"]==[*spec["argv"][:-1],str(path)],"forge exit or argv")
    result = read(path/"RESULT.json")
    verify(name,spec,result)
    return dict(line=name,verdict="PASS",receipt=str(path/"RESULT.json"))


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
    for arm in spec["builds"]:
        rows = {} if name in ("G3","G4") else {key(c):target(name,arm,c[1])}
        refusals = {label:expected(label,i,False) for label,i,_ in invalid()} if name=="G3" else {}
        if name=="G4":
            refusals = mixed_expected(arm, False)
        data[arm] = dict(rows=rows,markers=[],module=spec["module_sha256"][arm],host=False,refusals=refusals)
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
            if name=="G3":
                data["Epp"]["refusals"]["rate"] = "gated_delta_prefill: operand shape mismatch"
            elif name=="G4":
                for op, wrong in (("gated_delta_step", "gated_delta_step: q must be a CUDA tensor"),
                                  ("gated_delta_prefill", "gated_delta_prefill: device mismatch between q and state")):
                    broken = fixture(name,spec,c,out,state)
                    broken["Epp"]["refusals"][op]["state"] = wrong
                    rejected(lambda:verify(name,spec,broken,c))
                del data["Epp"]["refusals"]["gated_delta_step"]["q"]
            else:
                data["Epp"]["rows"] = {}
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
