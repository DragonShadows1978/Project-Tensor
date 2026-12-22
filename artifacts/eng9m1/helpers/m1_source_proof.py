"""ENG9-M1 M1: the export's engine sources equal a587cbb98 (git blob hashes against the files) -> artifacts/eng9m1/build/SOURCE_PROOF.json."""
# Prior art: git's blob object hash (sha1 of 'blob <len>\0' + content); none other known to me.
import hashlib
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = "/mnt/ForgeRealm/tmp/eng9m1_src_P"
ENGINE = ["tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tensor_cuda/CMakeLists.txt"]
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout


def main():
    rec = json.load(open(os.path.join(ROOT, "artifacts/eng9m1/build/BUILD_P.json")))
    d = json.load(open(os.path.join(ROOT, "artifacts/eng9c_f1/build/BUILD_D.json")))
    rows, bad = {}, []
    for l in git("ls-tree", "-r", "a587cbb98", "--", *ENGINE).splitlines():
        meta, p = l.split("\t")
        blob = meta.split()[2]
        b = open(os.path.join(SRC, p), "rb").read()
        got = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
        s256 = hashlib.sha256(b).hexdigest()
        rows[p] = {"git_blob": blob, "file_blob": got, "sha256": s256, "in_BUILD_P_sources": rec["sources"].get(p) == s256}
        if got != blob or (p != "tensor_cuda/CMakeLists.txt" and rec["sources"].get(p) != s256):
            bad.append(p)
    extra = sorted(set(rec["sources"]) - set(rows))
    seen = {os.path.relpath(os.path.join(dd, n), SRC) for r in ENGINE[:3] for dd, _, ns in os.walk(os.path.join(SRC, r)) for n in ns}
    extra_files = sorted(p for p in seen - set(rows) if not p.endswith((".pyc", SO)))
    cache = lambda b: dict(l.split("=", 1) for l in open(os.path.join(b, "CMakeCache.txt")) if "=" in l and not l.startswith(("#", "//")))
    cp, cd = cache(rec["build_dir"]), cache(d["build_dir"])
    keys = ["CMAKE_BUILD_TYPE:STRING", "CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED", "CMAKE_CUDA_ARCHITECTURES:STRING", "CMAKE_CUDA_COMPILER:STRING", "CMAKE_CUDA_COMPILER:FILEPATH",
            "CMAKE_CUDA_FLAGS:STRING", "CMAKE_CXX_COMPILER:FILEPATH", "CMAKE_CXX_COMPILER:STRING", "CMAKE_CXX_FLAGS:STRING", "CMAKE_CXX_FLAGS_RELEASE:STRING", "CMAKE_CUDA_FLAGS_RELEASE:STRING",
            "FETCHCONTENT_SOURCE_DIR_PYBIND11:UNINITIALIZED", "FETCHCONTENT_SOURCE_DIR_PYBIND11:PATH", "FETCHCONTENT_FULLY_DISCONNECTED:UNINITIALIZED", "FETCHCONTENT_FULLY_DISCONNECTED:BOOL"]
    conf = {k: [cp.get(k, "").strip(), cd.get(k, "").strip()] for k in keys if k in cp or k in cd}
    diff = sorted(k for k in set(cp) | set(cd) if cp.get(k, "").replace(rec["build_dir"], "<BUILD>").replace(rec["source_tree"], "<SRC>").strip()
                  != cd.get(k, "").replace(d["build_dir"], "<BUILD>").replace(d["source_tree"], "<SRC>").strip())
    changed = sorted(p for p in set(rec["sources"]) | set(d["sources"]) if rec["sources"].get(p) != d["sources"].get(p))
    r = {"commit": git("rev-parse", "a587cbb98").strip(), "export": SRC, "files": len(rows), "mismatches": bad, "in_BUILD_P_not_in_git": extra,
         "extra_files_in_export": extra_files, "cmake_P_vs_D": conf, "cmake_cache_keys_that_differ_from_D": diff,
         "sources_changed_against_D": changed, "module_sha256": rec["module_sha256"], "rows": rows}
    r["verdict"] = "PASS" if rows and not bad and not extra and not extra_files and all(a == b for a, b in conf.values()) else "FAIL"
    json.dump(r, open(os.path.join(ROOT, "artifacts/eng9m1/build/SOURCE_PROOF.json"), "w"), indent=1)
    print(r["verdict"], len(rows), "files", bad, extra, extra_files, "conf", conf, "\ncache diff", diff, "\nchanged vs D", changed)


if __name__ == "__main__":
    main()
