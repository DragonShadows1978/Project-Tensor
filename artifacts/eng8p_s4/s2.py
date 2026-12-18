import ast, subprocess, sys
F = "tensor_cuda/tests/test_eng8h_host_guard.py"
old = subprocess.run(["git","show","HEAD:"+F],capture_output=True,text=True,check=True).stdout
new = open(F).read()
def fns(src):
    t = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in t.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
def allseg(src):
    t = ast.parse(src)
    return {(type(n).__name__, getattr(n,'name',None) or ast.dump(n)[:60]): ast.get_source_segment(src,n) for n in t.body}
fo, fn = fns(old), fns(new)
to = [k for k in fo if k.startswith("test_")]; tn = [k for k in fn if k.startswith("test_")]
print("before test_* count", len(to)); print("after test_* count", len(tn))
print("removed:", sorted(set(to)-set(tn))); print("added:", sorted(set(tn)-set(to)))
print("order preserved:", [k for k in to if k in fn]==tn)
ch = [k for k in fn if k in fo and fo[k]!=fn[k]]
print("changed-source functions (all top-level fns):", ch)
print("all top-level fn names removed:", sorted(set(fo)-set(fn)), "added:", sorted(set(fn)-set(fo)))
ao, an = allseg(old), allseg(new)
print("non-function top-level nodes identical:", {k:v for k,v in ao.items() if not k[0].startswith('FunctionDef')}=={k:v for k,v in an.items() if not k[0].startswith('FunctionDef')})
print("before names:"); print("\n".join(to)); print("after names:"); print("\n".join(tn))
