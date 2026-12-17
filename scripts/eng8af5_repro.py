"""ENG8A-F5 hooked builds under /tmp/eng8af5_repro/ (GM0 reproduction on Build I's sources, GM1's hooked copy of Build J).

  python3 -B -P scripts/eng8af5_repro.py tree                 /tmp/eng8af5_repro/src = git archive HEAD of tensor_cuda
                                                             (Build I's sources); refuses unless its source map equals
                                                             BUILD_I.json's
  python3 -B -P scripts/eng8af5_repro.py build <I|J>          hooked copy of Build I's (I) or the worktree's (J) ops.cpp
                                                             into the tree, build in /tmp/eng8af5_repro/build (arm
                                                             <kind>_hooked), package to /tmp/eng8af5_repro/<kind>_hooked/pkg,
                                                             and compare its source map with the unhooked build's
Receipts: artifacts/eng8a_f5/repro/build/ (BUILD_*, PKG_*, build_receipts*) and artifacts/eng8a_f5/repro/SOURCE_MAP_<kind>.json.

Prior art: scripts/eng8af4_mutants.py's copy-patch-build flow (this repo). No other prior art known to me.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPRO = "/tmp/eng8af5_repro"
SRC = os.path.join(REPRO, "src")
RCPT = "artifacts/eng8a_f5/repro/build"
OPS = "tensor_cuda/src/ops.cpp"
UNHOOKED = {"I": "artifacts/eng8a_f4/build/BUILD_I.json", "J": "artifacts/eng8a_f5/build/BUILD_J.json"}
PY = [sys.executable, "-B", "-P"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def smap(tree):
    out = {}
    for root in ("src", "include", "tensor_cuda"):
        for d, dirs, names in os.walk(os.path.join(tree, "tensor_cuda", root)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for n in sorted(names):
                p = os.path.join(d, n)
                if n.endswith((".so", ".pyc")) or os.path.islink(p):
                    continue
                out[os.path.relpath(p, tree)] = sha(p)
    return out


def tree():
    if os.path.exists(SRC):
        raise SystemExit(f"REFUSED: {SRC} exists")
    os.makedirs(SRC)
    data = subprocess.run(["git", "-C", ROOT, "archive", "HEAD", "tensor_cuda"], capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(SRC, filter="data")
    want = json.load(open(os.path.join(ROOT, UNHOOKED["I"])))["sources"]
    got = smap(SRC)
    if got != want:
        raise SystemExit(f"REFUSED: archive differs from Build I's source map at {sorted(set(got) ^ set(want))[:5]}")
    print("tree", SRC, "equals Build I's source map,", len(got), "files")


def build(kind):
    pristine = {"I": os.path.join(SRC + "_I_ops.cpp"), "J": os.path.join(ROOT, OPS)}[kind]
    if kind == "I" and not os.path.exists(pristine):
        shutil.copyfile(os.path.join(SRC, OPS), pristine)
    want = json.load(open(os.path.join(ROOT, UNHOOKED[kind])))
    if sha(pristine) != want["sources"][OPS]:
        raise SystemExit(f"REFUSED: {pristine} differs from {UNHOOKED[kind]}'s ops.cpp")
    hooked = os.path.join(REPRO, f"ops_{kind}_hooked.cpp")
    subprocess.run(PY + [os.path.join(ROOT, "scripts/eng8af5_hook.py"), kind, pristine, hooked], check=True)
    shutil.copyfile(hooked, os.path.join(SRC, OPS))
    arm = f"{kind}_hooked"
    rc = subprocess.run(PY + [os.path.join(ROOT, "scripts/eng8af5_build.py"), arm, os.path.join(SRC, "tensor_cuda"),
                              "--build-dir", os.path.join(REPRO, "build"), "--receipts", RCPT], cwd=ROOT).returncode
    if rc:
        raise SystemExit(f"build exit {rc}")
    pkg_dir = os.path.join(REPRO, arm, "pkg")
    subprocess.run(PY + [os.path.join(ROOT, "scripts/eng8af5_tree.py"), "pkg", arm, SRC, pkg_dir, "--receipts", RCPT],
                   check=True, cwd=ROOT)
    b = json.load(open(os.path.join(ROOT, RCPT, f"BUILD_{arm}.json")))
    diff = sorted(k for k in set(b["sources"]) | set(want["sources"]) if b["sources"].get(k) != want["sources"].get(k))
    rec = {"kind": kind, "hooked_arm": arm, "hooked_module_sha256": b["module_sha256"],
           "hooked_source_map_sha256": b["source_map_sha256"], "unhooked_receipt": UNHOOKED[kind],
           "unhooked_module_sha256": want["module_sha256"], "unhooked_source_map_sha256": want["source_map_sha256"],
           "files_differing": diff, "only_ops_cpp_differs": diff == [OPS],
           "hooked_ops_cpp_sha256": b["sources"].get(OPS), "unhooked_ops_cpp_sha256": want["sources"].get(OPS),
           "pkg": pkg_dir}
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/repro", f"SOURCE_MAP_{kind}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("hooked_module_sha256", "files_differing", "only_ops_cpp_differs")}))


if __name__ == "__main__":
    if sys.argv[1] == "tree":
        tree()
    else:
        build(sys.argv[2])
