"""P4: apply a two-line candidate fix to a scratch copy of compare.py (23c324ee5) and re-judge the real G3 receipts and constructed controls."""
import importlib.util, json, sys
from pathlib import Path
S = "/tmp/tv1r2f2_scratch/"
src = Path("/tmp/tv1rev3_after/scripts/tv1r2_compare.py").read_text()
old103 = 'if old.get("call") == ("passed", "") and (node not in default and node not in moves):'
new103 = 'if old.get("call") == ("passed", "") and node in baseline and (node not in default and node not in moves):'
old107 = 'if node in rewrites and not (node in a_ids and node in default and node in b_ids):'
new107 = 'if node in rewrites and not (node in a_ids and node in b_ids and (node in default or node not in baseline)):'
assert src.count(old103) == 1 and src.count(old107) == 1
out = Path("/tmp/tv1rev3_scratch/compare_fix_variant.py")
out.write_text(src.replace(old103, new103).replace(old107, new107))
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
f2 = load("/tmp/tv1rev3_after/scripts/tv1r2_compare.py", "f2")
fx = load(out, "fx")
rd = lambda p: json.load(open(p))
before, after = rd(S + "G3_before_final/result.json"), rd(S + "G3_after_final/result.json")
lab, adef, bdef = rd(S + "g4-final/lab/collect.json"), rd(S + "g4-final/root/collect.json"), rd(S + "G3_before_final_default/result.json")
intended = rd("/tmp/tv1rev3_after/artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json")
def summary(v):
    return {k: len(v[k]) for k in ("unexpected", "missing_lab_ids", "retired_present", "default_lab_ids", "missing_default",
                                   "missing_evidence", "rewrite_failures", "rewrites_not_collected", "collection_changes") if v[k]} 
for name, m in (("F2 23c324ee5", f2), ("candidate fix", fx)):
    v = m.verdict([before], [after], [lab], intended, adef["collected"], bdef["collected"])
    print(name, "real G3 receipts: passed=", v["passed"], summary(v))
# Controls on real receipts: the fix must still reject a removed root-default ID and a missing per-directory ID.
real_default = next(n for n in sorted(set(adef["collected"]) & set(bdef["collected"])) if n.startswith("tensor_cuda/tests/"))
v = fx.verdict([before], [after], [lab], intended, [n for n in adef["collected"] if n != real_default], bdef["collected"])
print("candidate fix, one baseline root-default ID removed from after default:", v["passed"], summary(v))
gone = next(p["id"] for p in before["phases"] if p["phase"] == "call" and p["outcome"] == "passed" and p["id"] not in set(bdef["collected"]))
cut = dict(after, collected=[n for n in after["collected"] if n != gone], phases=[p for p in after["phases"] if p["id"] != gone])
v = fx.verdict([before], [cut], [lab], intended, adef["collected"], bdef["collected"])
print("candidate fix, per-directory passing ID (not in either root) dropped from after shard:", gone, v["passed"], summary(v))
