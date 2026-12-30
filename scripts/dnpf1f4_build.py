"""Build and verify the three source trees and extension pins."""
# Project-Tensor ENG-DNPF1 (2026) archive overlays and CMake. F4 uses the order tip and a kernels.cu overlay.
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dnpf1_build as base
from dnpf1_build import ROOT, PYBIND, TREES, now, save, sha, tree_map

ART = ROOT / "artifacts/dnpf1_f4"
TMP = Path("/mnt/ForgeRealm/tmp/dnpf1_f4")
PRODUCT = (base.PRODUCT[0],)
ORDER = ROOT / "orders/ENG_DNPF1_F4.md"
TIP = "70f6c829e2ac7554c3a6c2768b5b369f778c5a37"
F3 = ROOT / "artifacts/dnpf1_f3"
base.TMP = TMP
base.FLOORS[str(TMP)] = 5


def read(path):
    return json.loads(Path(path).read_text())


_original_floors = base.floors


def floors(job, folder=ART):
    return _original_floors(job, folder)


base.floors = floors


def archive(dst, paths, prime):
    return base.archive(dst, dst.name, paths, PRODUCT if prime else (), TIP if prime else base.BASE)


def check(arm, src=None):
    if arm in ("B", "E"):
        rec = base.check(arm, src)
        assert rec["module_sha256"] == read(base.ART / "K1.json")["modules"][arm]["sha256"]
        return rec
    if arm == "Ep":
        rec = read(F3 / "BUILD_Ep.json")
        assert rec["verdict"] == "PASS"
        assert rec["module_sha256"] == read(F3 / "K1.json")["modules"][arm]["sha256"]
        assert sha(rec["module"]) == rec["module_sha256"]
        assert tree_map(Path(rec["source"])) == rec["tree_sha256"]
        return rec
    if arm != "Epp":
        raise ValueError(arm)
    rec = read(ART / "BUILD_Epp.json")
    root = Path(src or rec["source"])
    if (rec["verdict"] != "PASS" or rec["base"] != TIP or
            sha(root / rec["module_rel"]) != rec["module_sha256"] or tree_map(root) != rec["tree_sha256"] or
            any(sha(ROOT / p) != rec["tree_sha256"][p] for p in PRODUCT)):
        raise ValueError(f"source or module drift at {root}")
    return rec


def build():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "99" and os.environ["TMPDIR"] == str(TMP)
    assert subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], text=True).strip() == TIP
    old = {arm:check(arm) for arm in ("B", "E", "Ep")}
    dst = TMP / "dnpf1_Epp"
    src, obj = dst / "source", dst / "build"
    paths = ["tensor_cuda/CMakeLists.txt", *TREES]
    info = archive(src, paths, True)
    tree = tree_map(src)
    prev = old["Ep"]["tree_sha256"]
    assert set(tree)==set(prev) and {p for p in tree if tree[p]!=prev[p]} == set(PRODUCT)
    commands = [["timeout", "300s", "nice", "-n", "19", "cmake", "-S", str(src/"tensor_cuda"), "-B", str(obj),
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_CUDA_COMPILER="+base.NVCC,
                 "-DFETCHCONTENT_SOURCE_DIR_PYBIND11="+PYBIND, "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"],
                ["timeout", "3050s", "nice", "-n", "19", "cmake", "--build", str(obj), "-j", "4"]]
    rec = dict(arm="Epp", base=TIP, source=str(src), build_dir=str(obj), archive=info, tree_sha256=tree,
               tree_maps={prefix: {p:digest for p,digest in tree.items() if p.startswith(prefix + "/")}
                          for prefix in TREES}, cmake_sha256=sha(src/paths[0]), commands=commands, start=now(), runs=[], verdict="RED")
    for label, cmd in zip(("configure","build"),commands):
        fl = floors(label)
        log = dst / (label+".log")
        with log.open("x") as stream:
            proc = subprocess.run(cmd, cwd=dst, env=dict(os.environ, CUDACXX=base.NVCC),
                                  stdout=stream, stderr=subprocess.STDOUT)
        rec["runs"].append(dict(exit=proc.returncode, log=str(log), sha256=sha(log), floors=fl))
        print(label, proc.returncode, now(), flush=True)
        if proc.returncode:
            save(ART/"BUILD_failure.json",rec)
            raise SystemExit(1)
    module, = (src/TREES[-1]).glob("_tensor_cuda*.so")
    assert tree == tree_map(src)
    rec.update(module=str(module), module_rel=os.path.relpath(module, src), module_sha256=sha(module),
               sources_unchanged=True, end=now(), verdict="PASS")
    save(ART/"BUILD_Epp.json",rec)
    roots = {"B":base.ART, "E":base.ART, "Ep":F3, "Epp":ART}
    modules = {arm:dict(sha256=data["module_sha256"],module=data["module"],files=len(data["tree_sha256"]),
                        record=str(roots[arm] / f"BUILD_{arm}.json"))
               for arm,data in {**old, "Epp":check("Epp")}.items()}
    save(ART/"K1.json", dict(verdict="PASS", base=base.BASE, tip=TIP, order_sha256=sha(ORDER),
                             modules=modules, changed_from_Ep=PRODUCT, trees=TREES))
    print(modules)


if __name__ == "__main__":
    build()
