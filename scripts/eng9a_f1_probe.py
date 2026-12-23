"""ENG9A-F1 GF0 and rail probes: one child interpreter per row and arm, results to artifacts/eng9a_f1/<out>.json."""
# Prior art: differential testing across builds (McKeeman, 1998; unverified -- lead to check); the LD_PRELOAD
# stand-in is this repo's tests/support/eng8h_fakert.c. No other prior art known to me.
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SCRATCH = "/tmp/eng9af1_probe"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")
CUDA_INCLUDE = "/usr/local/cuda-12.6/include"
ARMS = {
    "B": {"commit": "f934e7061c157432979e78fd181a0effd38749cd",
          "module": "tensor_cuda/build-eng9a/B/module/" + SO,
          "sha256": "227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3"},
    "E": {"commit": "87dbcca16c3a12edf54571ddbabc5c20e9cd31ab",
          "module": "tensor_cuda/build-eng9a/E/module/" + SO,
          "sha256": "993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c"},
}

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
row = sys.argv[2]
rec = {"row": row}
def H(v, rg=False):
    return tc._C.tensor(np.asarray(v, dtype=np.float32), "cpu", rg)
def D(v, rg=False):
    return tc.tensor(np.asarray(v, dtype=np.float32), requires_grad=rg)
def const(maker, values):
    return lambda dy, need: (maker(values),)
def flipper(target, value):
    def vjp(dy, need):
        target.requires_grad = value
        rec["flipped_to"] = value
        return (dy,)
    return vjp
def ones(dy, need):
    return tuple(dy if n else None for n in need)
def grad_of(t):
    if t.grad is None:
        return None
    try:
        return t.grad.numpy().tolist()
    except Exception as e:
        return "defined (" + type(e).__name__ + ")"
def run(fn, **kw):
    try:
        fn()
        rec["outcome"] = "ok"
    except Exception as e:
        rec["outcome"] = "raised"
        rec["message"] = type(e).__name__ + ": " + str(e)
    rec["grad"] = {k: grad_of(t) for k, t in kw.items()}
    rec["defined"] = {k: t.grad is not None for k, t in kw.items()}
    rec["requires_grad_after"] = {k: bool(t.requires_grad) for k, t in kw.items()}
def three_branch(M, a_rg_before_backward, flip_to):
    a, b = M([5.0, 6.0], True), M([7.0, 8.0], True)
    n_lo = tc.attach_vjp(M([0.5, 0.25]), [a], const(M, [1.0, 2.0]), name="n_lo")
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(a, flip_to), name="n_flip")
    n_hi = tc.attach_vjp(M([1.5, 2.5]), [a], const(M, [10.0, 20.0]), name="n_hi")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_lo, n_flip, n_hi], ones, name="root")
    a.requires_grad = a_rg_before_backward
    run(lambda: root.backward(), a=a, b=b)
def single_after(M, via_checkpoint, a_rg_before_backward, flip_to):
    a, b = M([5.0, 6.0], True), M([7.0, 8.0], True)
    if via_checkpoint:
        seen = {"calls": 0}
        def fn(x):
            seen["calls"] += 1
            return tc.attach_vjp(M([1.5, 2.5]), [x], const(M, [10.0, 20.0]), name="inner")
        n_a = tc.checkpoint(fn, a)
    else:
        n_a = tc.attach_vjp(M([1.5, 2.5]), [a], const(M, [10.0, 20.0]), name="n_a")
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(a, flip_to), name="n_flip")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_a, n_flip], ones, name="root")
    a.requires_grad = a_rg_before_backward
    run(lambda: root.backward(), a=a, b=b)
    if via_checkpoint:
        rec["fn_calls"] = seen["calls"]
if row == "f01_leaf_thaw_host":
    three_branch(H, False, True)
elif row == "f01_leaf_freeze_host":
    three_branch(H, True, False)
elif row == "f01_leaf_thaw_standin":
    three_branch(D, False, True)
elif row == "f01_leaf_freeze_standin":
    three_branch(D, True, False)
elif row == "f01_nonleaf_thaw_standin":
    x, b = D([1.0, 2.0, 3.0], True), D([4.0, 5.0, 6.0], True)
    p = x * 2.0
    y1 = (p * b).sum()
    p.requires_grad = False
    y2 = tc.attach_vjp(D([7.0, -8.0, 9.0]), [b], flipper(p, True), name="y2").sum()
    run(lambda: (y1 + y2).backward(), x=x, p=p, b=b)
elif row == "f02_mirror_standin":
    a, b = D([1.0, 2.0, 3.0]), D([4.0, 5.0, 6.0], True)
    y = tc.checkpoint(lambda x, w: x * w, a, b)
    a.requires_grad = True
    run(lambda: y.sum().backward(), a=a, b=b)
elif row == "vjp_freeze_then_single_branch_host":
    single_after(H, False, True, False)
elif row == "vjp_thaw_then_single_branch_host":
    single_after(H, False, False, True)
elif row == "ckpt_freeze_then_single_branch_host":
    single_after(H, True, True, False)
elif row == "ckpt_thaw_then_single_branch_host":
    single_after(H, True, False, True)
else:
    raise SystemExit("unknown row " + row)
print(json.dumps(rec), flush=True)
'''

ROWS = ["f01_leaf_thaw_host", "f01_leaf_freeze_host", "f01_leaf_thaw_standin", "f01_leaf_freeze_standin",
        "f01_nonleaf_thaw_standin", "f02_mirror_standin", "vjp_freeze_then_single_branch_host",
        "vjp_thaw_then_single_branch_host", "ckpt_freeze_then_single_branch_host",
        "ckpt_thaw_then_single_branch_host"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def package(arm, spec):
    dst = os.path.join(SCRATCH, "pkg_" + arm)
    pkg = os.path.join(dst, "tensor_cuda")
    if not os.path.exists(pkg):
        if "src" in spec:
            src = os.path.join(spec["src"], "tensor_cuda/tensor_cuda")
            data = subprocess.run(["tar", "-C", src, "-cf", "-", "--exclude=*.so", "--exclude=__pycache__", "."],
                                  capture_output=True, check=True).stdout
        else:
            data = subprocess.run(["git", "-C", ROOT, "archive", spec["commit"], "tensor_cuda/tensor_cuda"],
                                  capture_output=True, check=True).stdout
        os.makedirs(dst, exist_ok=True)
        tf = tarfile.open(fileobj=io.BytesIO(data))
        tf.extractall(pkg if "src" in spec else dst + "_raw", filter="data")
        if "src" not in spec:
            os.rename(os.path.join(dst + "_raw", "tensor_cuda/tensor_cuda"), pkg)
        with open(os.path.join(ROOT, spec["module"]), "rb") as f:
            blob = f.read()
        with open(os.path.join(pkg, SO), "wb") as f:
            f.write(blob)
    got = sha(os.path.join(pkg, SO))
    if got != spec["sha256"]:
        raise SystemExit(f"REFUSED: {arm} module sha256 {got} != {spec['sha256']}")
    return dst, got


def fakert():
    so = os.path.join(SCRATCH, "eng8h_fakert.so")
    if not os.path.exists(so):
        subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", so, FAKERT], check=True,
                       timeout=120)
    return so


def main():
    out_name = sys.argv[1]
    arms = dict(ARMS)
    if "--F" in sys.argv:
        i = sys.argv.index("--F")
        arms["F"] = {"src": sys.argv[i + 1], "module": sys.argv[i + 2], "sha256": sys.argv[i + 3]}
    os.makedirs(SCRATCH, exist_ok=True)
    so = fakert()
    result = {"cwd": os.getcwd(), "argv": sys.argv, "fakert_sha256": sha(so), "arms": {}, "rows": {}}
    for arm, spec in arms.items():
        pkg, got = package(arm, spec)
        result["arms"][arm] = {"pkg": pkg, "module_sha256": got, **{k: v for k, v in spec.items() if k != "src"}}
        for row in ROWS:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=SCRATCH)
            if row.endswith("_standin"):
                env["LD_PRELOAD"] = so
            else:
                env.pop("LD_PRELOAD", None)
            p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, row], env=env, capture_output=True,
                               text=True, timeout=300)
            rec = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None
            result["rows"].setdefault(row, {})[arm] = {"exit": p.returncode, "record": rec,
                                                       "preload": "LD_PRELOAD" in env,
                                                       "stderr_tail": p.stderr[-1200:]}
            print(arm, row, p.returncode, json.dumps(rec), flush=True)
    path = os.path.join(ROOT, "artifacts/eng9a_f1", out_name + ".json")
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    print("WROTE", path)


if __name__ == "__main__":
    main()
