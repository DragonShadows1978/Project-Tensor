"""ENG8-H GH8 mutant driver (mutants registered in artifacts/eng8h/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8h_mutants.py build <id>   patch a copy of Build E's sources, build, restore, package
  python3 -B -P scripts/eng8h_mutants.py cpu <id>     run the registered killing row; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8h_mut/src (a copy of /tmp/eng8h_src_E, Build E's tree); one configured build dir /tmp/eng8h_mut/build;
each mutant's package under /tmp/eng8h_mut/<id>/pkg. Every patch is an exact text replacement whose old text occurs once;
the source is restored from Build E's tree after each build and its sha256 re-checked. A kill needs the registered
assertion to fail on the mutant AND "ENG8H_MUTANT_LINE <id>" in the killing row's captured stderr. No mutant runs on a GPU.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); ENG5/ENG6/ENG8-A mutant drivers (this repo), whose
build-patch-restore form this copies. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8h_mut"
SRC_E = "/tmp/eng8h_src_E"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
OUT = os.path.join(ROOT, "artifacts/eng8h/MUTANT_RESULTS.json")
K = "tensor_cuda/src/kernels.cu"
MARK = 'std::fprintf(stderr, "ENG8H_MUTANT_LINE {}\\n");'
GUARD = re.compile(r"^(.*): (\S+) must be a CUDA tensor \(got host storage\)$")
WORK = ("cudaLaunchKernel", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync")
UNARY_GUARD = '    require_cuda_storage("ew_unary", {{"a", &a}, {"out", &out}});\n'
UNARY_LAUNCH = ('    unary_kernel<T><<<nblk(n), kT>>>(static_cast<T*>(a.data_ptr()),\n'
                '        static_cast<T*>(out.data_ptr()), n, op);\n')

PATCHES = {
    "mH1": [(UNARY_GUARD + UNARY_LAUNCH, "    " + MARK.format("mH1") + "\n" + UNARY_LAUNCH)],
    "mH2": [('    require_cuda_storage("ew_binary", {{"a", &a}, {"b", &b}, {"out", &out}});\n',
             '    ' + MARK.format("mH2") + ' require_cuda_storage("ew_binary", {{"a", &a}});\n')],
    "mH3": [(UNARY_GUARD + UNARY_LAUNCH,
             UNARY_LAUNCH + "    " + MARK.format("mH3") + " " + UNARY_GUARD.strip() + "\n")],
    "mH4": [("  for (const auto& op : operands)\n"
             "    if (op.second && op.second->numel() > 0 && !op.second->device.is_cuda())\n",
             "  " + MARK.format("mH4") + "\n  for (const auto& op : operands)\n"
             "    if (op.second && !op.second->device.is_cuda())\n")],
    "mH5": [('    require_cuda_storage("adam_step", {{"param", &param}, {"grad", &grad}, {"m", &m}, {"v", &v}});\n',
             "    " + MARK.format("mH5") + "\n")],
    "mH6": [(UNARY_GUARD + UNARY_LAUNCH,
             '    unary_kernel<T><<<nblk(n), kT>>>((std::fprintf(stderr, "ENG8H_MUTANT_LINE mH6\\n"), '
             'require_cuda_storage("ew_unary", {{"a", &a}, {"out", &out}}), static_cast<T*>(a.data_ptr())),\n'
             '        static_cast<T*>(out.data_ptr()), n, op);\n')],
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"registered": "artifacts/eng8h/MUTANTS.json", "mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def build(mid):
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_E, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, K), os.path.join(SRC_E, K)
    assert sha(target) == sha(pristine), "mutant source tree not at Build E before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), PATCHES[mid]))
    patched = sha(target)
    mutated_tree = os.path.join(MUT, mid, "src_snapshot")
    os.makedirs(os.path.join(mutated_tree, "tensor_cuda/src"), exist_ok=True)
    shutil.copyfile(target, os.path.join(mutated_tree, K))
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8h/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    out = {"patched_file": K, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-400:],
           "source_restored_to_E": sha(target) == sha(pristine), "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8h/mutants/build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        if os.path.exists(pkg):
            os.rename(pkg, pkg + "." + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8h/E/pkg/tensor_cuda"), os.path.join(pkg, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg)
    record(mid, build=out)
    print(mid, "build", p.returncode, out.get("module_sha256"))


def work(r):
    c = r.get("cuda_calls_by_function", {})
    return {k: v for k, v in c.items() if k in WORK or (k.startswith("cublas") and k not in (
        "cublasGetStatusName", "cublasGetStatusString"))}


def cpu(mid):
    pkg = os.path.join(MUT, mid, "pkg")
    d = os.path.join(ROOT, "artifacts/eng8h/mutants", mid)
    os.makedirs(d, exist_ok=True)
    errlog = os.path.join(d, "stderr.txt")
    open(errlog, "w").close()
    env = dict(os.environ, ENG8H_STDERR_LOG=errlog, ENG8H_SCRATCH=f"/tmp/eng8h_mut/{mid}/probe")
    os.makedirs(f"/tmp/eng8h_mut/{mid}/probe_tmp", exist_ok=True)
    py = [sys.executable, "-B", "-P"]

    def probe(lane, key, mode):
        out = os.path.join(d, f"probe_{lane}.json")
        subprocess.run(py + [os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out, "--lane", lane, "--modes", mode,
                             "--only", key], env=env, check=True, timeout=1500, capture_output=True)
        return json.load(open(out))["rows"]

    res = {"time": now(), "stderr_log": os.path.relpath(errlog, ROOT)}
    if mid in ("mH1", "mH3"):
        r = probe("hidden", "T.relu", "host")[0]
        holds = r["outcome"] == "raised" and bool(GUARD.match(r.get("message", ""))) and not work(r)
        res.update(row="GH1 hidden host T.relu", observed={k: r.get(k) for k in ("outcome", "message",
                                                                                   "cuda_calls_by_function")},
                   assertion_holds=holds)
    elif mid == "mH2":
        rows = probe("standin", "C.add", "mixed")
        r = next(x for x in rows if x["mode"] == "mixed:1")
        holds = r.get("message") == "ew_binary: b must be a CUDA tensor (got host storage)"
        res.update(row="GH2 standin C.add mixed:1", observed={k: r.get(k) for k in ("outcome", "message",
                                                                                     "cuda_calls_by_function")},
                   assertion_holds=holds)
    elif mid == "mH4":
        out = os.path.join(d, "special.json")
        subprocess.run(py + [os.path.join(ROOT, "scripts/eng8h_special.py"), pkg, out, "--rows", "rev3f02_s0"], env=env,
                       check=True, timeout=900, capture_output=True)
        e = json.load(open(out))["rows"]["rev3f02_s0"]
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8h/probe/B_special.json")))["rows"]["rev3f02_s0"]
        keys = ("outcome", "exc_type", "message", "cuda_calls_by_function", "result")
        holds = all(e.get(k) == b.get(k) for k in keys)
        res.update(row="GH3 rev3f02_s0 equal to B", observed={k: e.get(k) for k in keys},
                   B={k: b.get(k) for k in keys}, assertion_holds=holds)
    elif mid == "mH5":
        rows = [x for x in probe("standin", "C.adam_step", "mixed") if x["mode"].startswith("mixed:")]
        per = []
        for r in rows:
            refused = r["outcome"] == "raised" and bool(GUARD.match(r.get("message", "")))
            bytes_eq = all(r["operands_after"][k]["sha256"] == v["sha256"] for k, v in r["operands_before"].items())
            rev_eq = all(r["operands_after"][k]["revision"] == v["revision"] for k, v in r["operands_before"].items())
            per.append({"mode": r["mode"], "refused": refused, "bytes_unchanged": bytes_eq,
                        "revisions_unchanged": rev_eq, "message": r.get("message"), "work": work(r)})
        holds = all(p["refused"] and p["bytes_unchanged"] and p["revisions_unchanged"] for p in per)
        res.update(row="GH4 standin C.adam_step mixed:0..3", observed=per, assertion_holds=holds,
                   bytes_half_alone_holds=all(p["bytes_unchanged"] for p in per))
    elif mid == "mH6":
        rows = probe("standin", "T.relu", "followup")
        r = next(x for x in rows if x["mode"] == "followup:0")
        first = r.get("first", {})
        holds = r["outcome"] == "ok" and r.get("push_minus_pop_row") == 0
        res.update(row="GH2 follow-up standin T.relu followup:0",
                   observed={"first": first, "second_outcome": r["outcome"], "second_message": r.get("message"),
                             "push_minus_pop_row": r.get("push_minus_pop_row")}, assertion_holds=holds,
                   follow_up_call_succeeds=r["outcome"] == "ok")
        lint = subprocess.run(py + [os.path.join(ROOT, "scripts/eng8h_gh0_lint.py"), os.path.join(MUT, mid, "lint_tree"),
                                    SRC_E, os.path.join(d, "gh0_lint.json")], capture_output=True, text=True, timeout=600) \
            if _lint_tree(mid) else None
        res["additional_gh0_lint"] = None if lint is None else lint.stdout.splitlines()[0][:200]
    marker = f"ENG8H_MUTANT_LINE {mid}" in open(errlog, errors="replace").read()
    res["marker_in_killing_row_stderr"] = marker
    res["verdict"] = "KILLED" if (not res["assertion_holds"] and marker) else (
        "SURVIVED" if res["assertion_holds"] else "NOT KILLED (no marker)")
    record(mid, cpu=res)
    print(mid, res["verdict"], "assertion holds:", res["assertion_holds"], "marker:", marker)


def _lint_tree(mid):
    lt = os.path.join(MUT, mid, "lint_tree")
    if os.path.exists(lt):
        return True
    shutil.copytree(os.path.join(SRC_E, "tensor_cuda/src"), os.path.join(lt, "tensor_cuda/src"))
    shutil.copytree(os.path.join(SRC_E, "tensor_cuda/include"), os.path.join(lt, "tensor_cuda/include"))
    shutil.copyfile(os.path.join(MUT, mid, "src_snapshot", K), os.path.join(lt, K))
    return True


if __name__ == "__main__":
    {"build": build, "cpu": cpu}[sys.argv[1]](sys.argv[2])
