"""Build one registered export with CUDA hidden."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/apa_ds1port_impl"
BUILDS = ROOT / "tensor_cuda/build-ds1port"
# A6 BUILD.py (Project-Tensor, 2026), after DeMillo, Lipton and Sayward (1978).
# The first anchor ends before P1's optional hook argument.
MUTATIONS = {
    "MD6": ("packed_launcher.cuh", "copy_rows(k,rows,start);", "copy_rows(k,rows,start>0?start-1:start);"),
    "MD1": ("eb4.cuh", "OUT,k_row_stride,v_row_stride,vi_row_stride,vs_row_stride",
            "OUT,v_row_stride,k_row_stride,vi_row_stride,vs_row_stride"),
    "MD2": ("eb4.cuh", "vioff=(int64_t)bh*vi_row_stride+j*VD", "vioff=(int64_t)bh*v_row_stride+j*VD"),
    "MD3": ("eb4.cuh", "tok=(int64_t)bh*vs_row_stride+j", "tok=(int64_t)bh*(v_row_stride/VD)+j"),
    "MD4": ("eb4.cuh", "int capacity=(int)codes.shape[2];", "int capacity=(int)k.shape[2];"),
    "MD5": ("packed.cuh", "(int64_t)(row/N)*k_row_stride+(int64_t)j*D",
            "(int64_t)(row/N)*(j==S-1?(int64_t)S*D:k_row_stride)+(int64_t)j*D"),
}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def engine_sources(tree):
    paths = [tree / "tensor_cuda/CMakeLists.txt"]
    for directory in ("include", "src", "tensor_cuda"):
        paths.extend(p for p in (tree / "tensor_cuda" / directory).rglob("*")
                     if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp", ".py"))
    return {str(p.relative_to(tree)): sha(p) for p in sorted(paths)}

def build(arm, commit=None, log=None):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    import sys
    sys.path.insert(0,str(ROOT/'scripts'))
    from apa_ds1port_floor import check
    check('export/build '+arm)
    mem = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))
    assert mem >= 12*1024**2, f"MemAvailable {mem} KiB"
    commit = subprocess.check_output(["git", "--no-optional-locks", "rev-parse",
                                      commit or ("7a21f68e" if arm.startswith("B") else "HEAD")], text=True).strip()
    dest = BUILDS / arm
    if dest.exists():
        retained = BUILDS/'round5'
        if (retained/arm).exists() or arm == 'P_nonpacked':
            retained = BUILDS/'round6_first'
        retained.mkdir(exist_ok=True)
        dest.rename(retained/arm)
    dest.mkdir(parents=True)
    tree = dest / "export"
    tree.mkdir()
    logpath = ROOT / (log or f"logs/apa_ds1port_impl_r6_build_{arm}.log")
    if logpath.exists() and not log:
        logpath = ROOT / f"logs/apa_ds1port_impl_r6_final_build_{arm}.log"
    record = dict(arm=arm, commit=commit, mem_available_kib=mem, commands=[], log=str(logpath.relative_to(ROOT)),
                  export_patch_sha256=sha(ART / "A6_HEAD.patch"), port_patch_sha256=sha(ART / "PORT_A6.patch"), applied_patch=not arm.startswith("B"))
    with logpath.open("x") as log:
        def run(cmd, *, cwd=ROOT, stdin=None):
            record["commands"].append(list(map(str,cmd)))
            subprocess.run(cmd, cwd=cwd, stdin=stdin, stdout=log, stderr=subprocess.STDOUT, check=True)
        try:
            with subprocess.Popen(["git","--no-optional-locks","archive",commit],stdout=subprocess.PIPE) as archive:
                run(["tar","-x","-C",tree],stdin=archive.stdout)
                assert archive.wait()==0
            if record["applied_patch"]:
                with (ART/"A6_HEAD.patch").open("rb") as patch:
                    run(["patch","--batch","--fuzz=0","-p1"],cwd=tree,stdin=patch)
            if arm in MUTATIONS:
                f,old,new=MUTATIONS[arm]
                p=tree/"tensor_cuda/src/apa_spo"/f
                s=p.read_text()
                assert s.count(old)==1
                p.write_text(s.replace(old,new))
                record["mutation"] = dict(file=str(p.relative_to(tree)), old=old, new=new)
            record["source_sha256"]=engine_sources(tree)
            cfg=["cmake","-S",tree/"tensor_cuda","-B",dest/"cmake","-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_CUDA_ARCHITECTURES=89","-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc",
                 "-DFETCHCONTENT_SOURCE_DIR_PYBIND11=/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                 "-DTC_APA_PACKED="+("OFF" if arm=="P_nonpacked" else "ON")]
            if arm.endswith("hooks"):
                cfg.extend(["-DCMAKE_CXX_FLAGS=-DTC_APA_P1_TEST_HOOKS=1","-DCMAKE_CUDA_FLAGS=-DTC_APA_P1_TEST_HOOKS=1"])
            run(["timeout","500","nice","-n","19",*cfg])
            run(["timeout","3400","nice","-n","19","cmake","--build",dest/"cmake","-j4"])
            module,=(tree/"tensor_cuda/tensor_cuda").glob("_tensor_cuda.*.so")
            record.update(module=str(module.relative_to(ROOT)), module_sha256=sha(module), status="built")
        except Exception as error:
            record.update(status="failed",error=str(error))
            raise
        finally:
            (ART / f"BUILD_{arm}.json").write_text(json.dumps(record,indent=2)+"\n")
    print(arm,record["module_sha256"])

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=["B","P","B_hooks","P_hooks","P_nonpacked",*MUTATIONS])
    cli.add_argument("--commit")
    cli.add_argument("--log")
    args=cli.parse_args()
    build(args.arm, args.commit, args.log)
