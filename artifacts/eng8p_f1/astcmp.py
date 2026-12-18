import ast,subprocess,sys
R="/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom"
for f in ["tensor_cuda/tests/test_narrow_f3_models.py","tensor_cuda/tests/test_eng8a_stand_in.py"]:
    old=ast.parse(subprocess.run(["git","-C",R,"show","HEAD:"+f],capture_output=True,text=True,check=True).stdout)
    new=ast.parse(open(R+"/"+f).read())
    def top(t):
        d={}
        for n in t.body:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                d[n.name]=ast.dump(n)
            else:
                d.setdefault("<stmt>",[]).append(ast.dump(n))
        return d
    o,n=top(old),top(new)
    print(f)
    for k in sorted(set(o)|set(n)):
        if k not in o: print("  ADDED",k)
        elif k not in n: print("  REMOVED",k)
        elif o[k]!=n[k]: print("  CHANGED",k)
    print("  unchanged count:",sum(1 for k in o if k in n and o[k]==n[k]))
