"""Exercise the lead verdict from constructed device returns."""
# Mutation testing (1978), local T1 zero, dispatch and module faults.
# ENG-GDNC-M0 (2026), companion-path rehearsal. Unverified — lead to check.
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from gdnc_t1_core import ART, E3, TMP, check, cpu_only, factor_names, layout, read, save
from gdnc_t1_line import preflight, quiet
from gdnc_t1_step import summary
from gdnc_t1_verdict import main


def sample(current,high,weights):
    return dict(device_total=10000,device_free=10000-weights-500-high,pool_used_high=high,
                pool_used_current=current,pool_reserved_high=high,pool_reserved_current=high,residual=500)


def constructed(name,busy):
    plan = layout(name)
    full,delta = plan["full"],plan["delta"]
    shapes = read(ART/"HOST_PROOF.json")["lines"][name]["row"]["shapes"]
    grads = {k:summary(np.ones((2,2),np.float32)) for k in shapes}
    sleeps = []
    gate = quiet(name,lambda:19.0 if busy else 12.0,sleeps.append)
    check(sleeps==([30]*10 if busy else []),"quiet ticks")
    t0 = name=="T0"
    r = dict(plan=plan,host=False,module=E3,terminal="measured",steps=[],weights=2000,
             before=sample(0,0,0),after=sample(0,0,2000),warm=sample(200,500,2000),
             baseline=sample(200,200,2000),last=sample(200,700,2000),quiet=gate,load_end=20,
             load_start=gate[-1] if gate else 12.0,median_seconds="not timed" if busy else 2.0,
             mode="standard",shapes=shapes,positions=[plan["L"]-91,plan["L"]-1],target=[90,plan["vocab"]])
    for i in range(2 if t0 else 4):
        plain = t0 and i==1
        calls = dict(chunked=delta if plain else delta[::-1],dense=full if plain else full[::-1],
                     prefill=[] if plain else delta,dense_forward=[] if plain else full)
        s = dict(loss=1.0,loss_bytes="0000803f",calls=calls,chunked_count=len(delta),
                 update=i+1,seconds="not timed" if busy else [5.0,3.0,1.0,2.0][i])
        if t0:
            s["layout"] = "plain" if plain else "replay"
        if i<2:
            s["grads"] = grads.copy()
        r["steps"].append(s)
    if t0:
        r.update(reference="plain",same_loss_bytes=True,errors={k:0.0 for k in factor_names(plan)})
    return r


def exercise(folder,label,name,expected=None):
    spec = preflight(name)
    r = constructed(name,label=="busy")
    root = folder/label
    root.mkdir()
    suffix = "_r2" if label=="busy" else ""
    if suffix:
        save(root/(name+".json"),dict(forge_exit=75))
    out = root/(name+suffix)
    out.mkdir()
    if label=="mT1":
        k = next(iter(r["shapes"]))
        r["steps"][1]["grads"][k] = summary(np.zeros(r["shapes"][k],np.float32))
    elif label=="mT2":
        r["steps"][2]["calls"]["chunked"] = []
        r["steps"][2]["chunked_count"] = 0
    elif label=="mT3":
        r["module"] = "0"*64
    elif label=="oom":
        r.update(terminal="allocation failure",error="cudaMallocAsync failed: out of memory",
                 failure_reading=r["last"],steps=r["steps"][:2])
    save(out/"RESULT.json",r)
    save(root/(out.name+".json"),dict(line=name,forge_exit=0,quiet=r["quiet"],argv=[*spec["argv"][:-1],str(out)]))
    rc = main(name,root)
    v = read(out/"VERDICT.json")
    check(rc==int(expected is not None) and (v["verdict"]=="RED")==bool(expected),label)
    if expected:
        check(v["reason"].startswith(expected),label)
    elif name=="T0":
        check(len(v["errors"])==50 and v["same_loss_bytes"],label)
    elif label=="oom":
        check(v["terminal"]=="allocation failure" and v["completed"]==2,label)
    else:
        check(v["whole_step_peak_bytes"]==500 and v["baseline_bytes"]==200 and v["residual"]==500 and
              v["median_seconds"]==("not timed" if label=="busy" else 2.0),label)
    return dict(name=name,steps=["constructed","dispatch read","verdict written","companion read back"],
                verdict_exit=rc,report=v,terminal="caught" if expected else v["terminal"],verdict="PASS")


if __name__=="__main__":
    cpu_only()
    folder = TMP/"fixtures"
    folder.mkdir()
    cases = {}
    for label,name in (("small","T1_08_386"),("large","T1_4_2400"),("compare","T0"),
                       ("busy","T1_4_386"),("oom","T1_4_1601")):
        cases[label] = exercise(folder,label,name)
    for label,expected in (("mT1","gradient "),("mT2","chunked"),("mT3","module")):
        cases[label] = exercise(folder,label,"T1_08_386",expected)
    save(ART/"VERDICT_FIXTURES.json",dict(verdict="PASS",evidence="constructed returns only",cases=cases))
