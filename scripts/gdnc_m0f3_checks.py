"""Record the preflight, SASS, mutant and write-set receipts of ENG-GDNC-M0-F3."""
# Project-Tensor ENG-GDNC-B1-F3 (2026), receipts. FIPS 180-4 (2015), SHA-256. NVIDIA cuobjdump (2024), SASS text.
# Mutation testing, DeMillo, Lipton and Sayward (1978). Unverified — lead to check by title.
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_m0f3_build import ART, KEEP, MARK, NVCC, ROOT, TMP, check, now, save, sha

OBJDUMP = "/usr/local/cuda-12.6/bin/cuobjdump"
SLOT = "tensor_cuda/tests/test_gdnc_m0f3_slot.py"
KERNELS = "tensor_cuda/src/kernels.cu"


def call(*cmd, cwd=ROOT, **kw):
    p = subprocess.run(["timeout", "600", "nice", "-n", "19", *map(str, cmd)], cwd=cwd, capture_output=True, text=True, **kw)
    return dict(command=list(map(str, cmd)), rc=p.returncode, stdout=p.stdout.replace(os.path.expanduser("~"), "$HOME"),
                stderr=p.stderr.replace(os.path.expanduser("~"), "$HOME"))


def p0():
    work = TMP / "p0"
    work.mkdir()
    (work / "noop.cu").write_text("__global__ void noop() {}\n")
    module, = (KEEP / "tensor_cuda/tensor_cuda").glob("_tensor_cuda*.so")
    tools = [call(NVCC, "--version"), call(NVCC, "-c", work / "noop.cu", "-o", work / "noop.o"),
             call(OBJDUMP, "--version"), call(OBJDUMP, "-sass", work / "noop.o"),
             call("python3", "--version"), call("python3", "-c", "pass"),
             call("git", "--version"), call("git", "--no-optional-locks", "rev-parse", "HEAD")]
    cited = {KERNELS: [(154, 160, "cuda_check_last"), (166, 174, "cudaGetLastError();"), (248, 249, "Unverified"),
                       (250, 253, "static void memory_check")],
             "tensor_cuda/CHANGELOG.md": [(254, 257, "R-A2")]}
    located = []
    for path, spans in cited.items():
        lines = (ROOT / path).read_text().splitlines()
        for a, b, text in spans:
            part = "\n".join(lines[a - 1:b])
            located.append(dict(file=path, first=a, last=b, contains=text, found=text in part, text=part))
    for path in ("tensor_cuda/tests/test_gdnc_m0_memory_stats.py", "tensor_cuda/tests/test_eng8a_stand_in.py",
                 "tensor_cuda/tests/support/eng8_fakert.c", "scripts/gdnc_b1f3_build.py", "artifacts/gdnc_m0_rev1/REVIEW.md"):
        located.append(dict(file=path, found=(ROOT / path).is_file(), sha256=sha(ROOT / path)))
    census = []
    for scope in (["tensor_cuda", "tests", "scripts", "-g", "!gdnc_m0f3_*"], ["tensor_cuda/src/kernels.cu", "--word-regexp"]):
        pattern = "memory_stats|reset_memory_high|memory_check" if len(scope) > 2 else "memory_check"
        row = call("rg", "-n", pattern, *scope)
        row["hits"] = len(row["stdout"].splitlines())
        census.append(row)
    readers = [s for s in census[0]["stdout"].splitlines() if s.startswith(("tensor_cuda/tests", "tests"))]
    build = check("E3")
    ok = (all(r["rc"] == 0 for r in tools + census) and all(r["found"] for r in located))
    save(ART / "P0.json", dict(verdict="PASS" if ok else "RED", time=now(), tools=tools, located=located, census=census,
         message_readers=readers, E3=dict(module_sha256=build["module_sha256"], source=build["source"])))
    print("P0", ok, [c["hits"] for c in census], len(readers))
    return not ok


ID = re.compile(r"_[0-9a-f]{8}_\d+_(\w+?)_cu_[0-9a-f]{8}(_\d+)?")
STATIC = re.compile(r"__nv_static_(\d+)_")


def unit_ids(names):
    ids = {}
    for name in names:
        m = STATIC.match(name)
        if m:
            token = name[m.end():m.end() + int(m.group(1))]
            ids.setdefault(ID.fullmatch(token).group(1), set()).add(token)
    if any(len(v) != 1 for v in ids.values()):
        raise ValueError("unit ids")
    return {k: v.pop() for k, v in sorted(ids.items())}


def pair_name(name, ids):
    for unit, token in ids.items():
        name = re.sub(r"\d+_GLOBAL__N_" + token, f"<unnamed {unit}>", name)
        name = re.sub(r"__nv_static_\d+_" + token, f"<static {unit}>", name)
    if ID.search(name):
        raise ValueError(name)
    return name


def functions(arm):
    build = check(arm)
    p = call(OBJDUMP, "-sass", build["module"])
    out = {}
    for part in re.split(r"(?m)^\s+Function : ", p["stdout"])[1:]:
        name, body = part.split("\n", 1)
        out.setdefault(name, []).append(body.split("Fatbin elf code:")[0])
    if p["rc"] or not out or any(len(v) != 1 for v in out.values()):
        raise ValueError("SASS dump")
    return build, {k: v[0] for k, v in out.items()}


def sass():
    import hashlib
    data = {arm: functions(arm) for arm in ("E3", "E4")}
    rows, ids, inside = {}, {}, {}
    for arm, (_, fs) in data.items():
        ids[arm] = unit_ids(fs)
        inside[arm] = sum(bool(ID.search(body)) for body in fs.values())
        rows[arm] = {pair_name(name, ids[arm]): (name, hashlib.sha256(body.encode()).hexdigest(), body.count("/*0000*/"))
                     for name, body in fs.items()}
        if len(rows[arm]) != len(fs):
            raise ValueError("paired names collide")
    a, b = rows["E3"], rows["E4"]
    only = [sorted(set(a) - set(b)), sorted(set(b) - set(a))]
    different = sorted(k for k in set(a) & set(b) if a[k][1] != b[k][1])
    empty = [k for r in (a, b) for k, v in r.items() if not v[2]]
    ok = bool(a and not only[0] and not only[1] and not different and not empty)
    save(ART / "SASS.json", dict(verdict="PASS" if ok else "RED", time=now(), command=[OBJDUMP, "-sass", "<module>"],
         modules={k: v["module_sha256"] for k, (v, _) in data.items()},
         rule="sha256 of each function's whole unmasked SASS text; functions paired by name, with nvcc's per-translation-unit id token removed from the names of static functions",
         translation_unit_ids=ids, function_texts_containing_an_id=inside, functions_compared=len(a), only_E3=only[0], only_E4=only[1],
         different=different, identical_names=sum(a[k][0] == b[k][0] for k in set(a) & set(b)),
         functions={k: [a[k][1], b[k][1]] for k in sorted(set(a) & set(b))}))
    print("D0", ok, len(a), len(b), len(different), only, ids, inside)
    return not ok


def sums():
    files = sorted(p for p in ART.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    extra = [ROOT / KERNELS, *(ROOT / p for p in written())]
    (ART / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in files + extra))


def written():
    from gdnc_m0f3_build import new_files
    return new_files()


def k9():
    row = call("git", "--no-optional-locks", "status", "--porcelain", "-uall", "--ignored")
    mine = re.compile(r"^( M tensor_cuda/src/kernels\.cu|(\?\?|!!) (tensor_cuda/tests/test_gdnc_m0f3_\w+\.py|"
                      r"scripts/gdnc_m0f3_\w+\.py|artifacts/gdnc_m0_f3/.+))$")
    known = re.compile(r"^(\?\?|!!) (logs/.+|scratch/gdnc_d1/.+|artifacts/gdnc_d1_f1/G1\.json|artifacts/gdnc_m0/gpu_run1/.+\.log|"
                       r"artifacts/gdnc_b1[^/]*/SCRATCH\.txt\.gz|artifacts/gdnc_b1/(\w+_r1|GPU_LINES_r2_partial)\.json|"
                       r"artifacts/gdnc_b1/gpu_dry_(r1|r2_partial)/\w+\.json)$")
    lines = row["stdout"].splitlines()
    write = [s for s in lines if mine.match(s)]
    other = [s for s in lines if not mine.match(s) and not known.match(s)]
    ok = row["rc"] == 0 and write and not other
    save(ART / "K9.json", dict(verdict="PASS" if ok else "RED", time=now(), command=row["command"], rc=row["rc"],
         written=write, earlier_rounds=[s for s in lines if known.match(s)], unexpected=other))
    print("K9", bool(ok), len(write), other)
    return not ok


if __name__ == "__main__":
    raise SystemExit(int(bool(dict(p0=p0, sass=sass, sums=sums, k9=k9)[sys.argv[1]]() or 0)))
