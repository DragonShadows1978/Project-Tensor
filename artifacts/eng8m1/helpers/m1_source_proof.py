"""ENG8-M1 M1 source proof: export files vs git ls-tree blobs of b966fce66; build configuration vs Build H3."""
import hashlib
import json
import os
import subprocess
import sys

ROOT, EXPORT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
H3_BUILD = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/tensor_cuda/build-eng8h/H3"
P_BUILD = os.path.join(ROOT, "tensor_cuda/build-eng8h/P")
KEYS = ("CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "CMAKE_CUDA_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_C_COMPILER",
        "FETCHCONTENT_SOURCE_DIR_PYBIND11", "FETCHCONTENT_FULLY_DISCONNECTED", "CMAKE_CUDA_FLAGS", "CMAKE_CXX_FLAGS",
        "CMAKE_CXX_FLAGS_RELEASE", "CMAKE_CUDA_FLAGS_RELEASE", "PYTHON_EXECUTABLE", "Python_EXECUTABLE",
        "pybind11_DIR", "CMAKE_CUDA_COMPILER_VERSION")


def blob(p):
    data = open(p, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def cache(d):
    out = {}
    for l in open(os.path.join(d, "CMakeCache.txt"), errors="replace"):
        if ":" in l and "=" in l and not l.startswith(("//", "#")):
            k, v = l.split(":", 1)[0], l.split("=", 1)[1].rstrip("\n")
            if k in KEYS:
                out[k] = v
    return out


def main():
    rows = subprocess.run(["git", "-C", ROOT, "ls-tree", "-r", "b966fce66", "tensor_cuda"], capture_output=True, text=True,
                          check=True).stdout.splitlines()
    tree = {}
    for r in rows:
        meta, path = r.split("\t", 1)
        mode, typ, h = meta.split()
        tree[path] = (mode, h)
    seen, bad, missing = {}, [], []
    for path, (mode, h) in sorted(tree.items()):
        p = os.path.join(EXPORT, path)
        if mode == "120000":
            ok = os.path.islink(p)
        elif not os.path.isfile(p):
            missing.append(path)
            continue
        else:
            ok = blob(p) == h
        seen[path] = ok
        if not ok:
            bad.append(path)
    extra = []
    for d, dirs, names in os.walk(os.path.join(EXPORT, "tensor_cuda")):
        for n in names:
            rel = os.path.relpath(os.path.join(d, n), EXPORT)
            if rel not in tree:
                extra.append(rel)
    build = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/build/BUILD_P.json")))
    engine = {k: tree.get(k, (None, None))[1] for k in build["sources"]}
    engine_ok = all(engine[k] is not None and blob(os.path.join(EXPORT, k)) == engine[k] for k in engine)
    cp, ch = cache(P_BUILD), cache(H3_BUILD)
    rec = {"commit": "b966fce66", "export": EXPORT, "tracked_files": len(tree), "blob_equal": sum(seen.values()),
           "blob_mismatch": bad, "missing_in_export": missing,
           "extra_in_export_after_build": sorted(extra),
           "engine_sources_in_BUILD_P": len(engine), "engine_sources_blob_equal_to_commit": engine_ok,
           "engine_source_blobs": engine,
           "cmake_cache_P": cp, "cmake_cache_H3": ch,
           "cmake_cache_differences": {k: [ch.get(k), cp.get(k)] for k in sorted(set(cp) | set(ch)) if cp.get(k) != ch.get(k)},
           "pybind11_version_header": None}
    hdr = os.path.join(cp.get("FETCHCONTENT_SOURCE_DIR_PYBIND11", ""), "include/pybind11/detail/common.h")
    if os.path.exists(hdr):
        rec["pybind11_version_header"] = [l.strip() for l in open(hdr) if l.startswith("#define PYBIND11_VERSION_")][:3]
    rec["verdict"] = "PASS" if not bad and not missing and engine_ok else "FAIL"
    json.dump(rec, open(OUT, "w"), indent=1)
    print(rec["verdict"], len(tree), "tracked", rec["blob_equal"], "equal", "extra", extra, "cache diffs",
          rec["cmake_cache_differences"])


if __name__ == "__main__":
    main()
