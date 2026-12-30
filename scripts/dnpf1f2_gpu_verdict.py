"""Verify sealed GPU returns or constructed post-device fixtures."""
# Project-Tensor CARRY-I1 (2026) coverage and verdict fixtures. Mutation testing
# (1978). Local DNPF1 comparators and negative fixtures. Unverified — lead to check.
from pathlib import Path
import math
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import save
from dnpf1f2_gpu_line import ART, BASE_NAME, GPU, MANIFEST, TMP, load_rows, preflight
from dnpf1_suite import read

rows_impl = load_rows()
require, key, selected, speeds = rows_impl.require, rows_impl.key, rows_impl.selected, rows_impl.speeds


def verify(name,spec,result):
    require(result["line"]==name and result["status"]=="COMPLETE" and result["host"] is False,"incomplete")
    require(result["modules"]==spec["module_sha256"],"module mismatch")
    require(result["nice"]==0,"nice")
    require(result["start"]["load"]<24,"start load")
    data = result["E"]
    require(data["module"]==spec["module_sha256"]["E"] and not data["markers"],"pin or marker")
    todo = selected(BASE_NAME)
    require(set(data["rows"])=={key(c) for c in todo},"coverage")
    for c in todo:
        i,n,_ = c
        row = data["rows"][key(c)]
        samples = row["samples_ms"]
        require(list(samples)==["op","chained","composed","op2"] and
                all(len(x)==31 and all(math.isfinite(t) and t>0 for t in x) for x in samples.values()),"samples")
        require(row==speeds(samples,i),"median or projection")
        if n==207:
            m = row["median_ms"]
            require(m["op"]<=.1*m["composed"] and m["op"]<=.5*m["chained"],"speed bar")


def live(name,gpu=GPU):
    spec = preflight(name)
    first = read(gpu/(name+".json"))
    path = gpu/(name+"_r2" if first["forge_exit"]==75 else name)
    line = read(gpu/(path.name+".json"))
    require(line["forge_exit"]==0 and line["argv"]==[*spec["argv"][:-1],str(GPU/path.name)],
            "forge exit or argv")
    result = read(path/"RESULT.json")
    verify(name,spec,result)
    quiet = result["quiet"] and (not line["samples"] or line["samples"][-1]["quiet"]) and line["end"]["quiet"]
    return dict(line=name,verdict="PASS",quiet=quiet,receipt=str(path/"RESULT.json"))


def fixtures(lines):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="99","CPU fixtures only")
    name, = lines
    spec = lines[name]
    folder = TMP / "verdict_fixtures"
    folder.mkdir()
    cases = [
        ("under_both",3,11,0,"PASS",None),
        ("at_both",2,10,0,"PASS",None),
        ("over_composed",3,9,0,"RED","speed bar"),
        ("over_chained",1.9,11,0,"RED","speed bar"),
        ("reported_pass_exit_124",3,11,124,"RED","forge exit or argv"),
    ]
    receipt = []
    for label,chained,composed,exit_code,expected,reason in cases:
        gpu = folder/label
        out = gpu/name
        out.mkdir(parents=True)
        rows = {}
        for i,n,z in selected(BASE_NAME):
            medians = (1,chained,composed,1) if n==207 else (1,3,11,1)
            samples = {k:[v]*31 for k,v in zip(("op","chained","composed","op2"),medians)}
            rows[key((i,n,z))] = speeds(samples,i)
        save(out/"RESULT.json",dict(line=name,modules=spec["module_sha256"],nice=0,host=False,
             start=dict(load=1),status="COMPLETE",verdict="PASS",quiet=True,
             E=dict(rows=rows,markers=[],module=spec["module_sha256"]["E"])))
        save(gpu/(name+".json"),dict(forge_exit=exit_code,argv=spec["argv"],samples=[],end=dict(quiet=True)))
        try:
            actual = live(name,gpu)
        except ValueError as exc:
            actual = dict(verdict="RED",reason=str(exc))
        ok = actual["verdict"]==expected and actual.get("reason")==reason
        receipt.append(dict(case=label,forge_exit=exit_code,expected=expected,observed=actual,
                            ratios=dict(op_composed=1/composed,op_chained=1/chained),
                            result=str(out/"RESULT.json"),line_result=str(gpu/(name+".json")),
                            gate="PASS" if ok else "RED"))
    passed = all(r["gate"]=="PASS" for r in receipt)
    save(ART/"VERDICT_FIXTURES.json",dict(line=name,anchor="1_207_1",
         bars=dict(op_composed=.1,op_chained=.5),cases=receipt,verdict="PASS" if passed else "RED"))
    return int(not passed)


if __name__ == "__main__":
    action,*args=sys.argv[1:]
    lines = read(MANIFEST)["lines"]
    if action=="fixtures":
        raise SystemExit(fixtures(lines))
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
