"""ENG6-F3 census input: every signed multiplication, and every signed addition or subtraction that feeds a division,
in the host code GCC emits for <tree>/src/*.cu and *.cpp, read from GCC's own UBSan instrumentation.

  python3 -B -P scripts/eng6_ubsanops.py gen <tensor_cuda tree> <work dir>     host translation (nvcc -cuda for .cu),
        then g++ -O0 -fsanitize=signed-integer-overflow -fdump-tree-ubsan-lineno and g++ -fsyntax-only -Wconversion
        (the F2 narrowing scan's input) on each file; each step in its own systemd scope (MemoryMax=12G)
  python3 -B -P scripts/eng6_ubsanops.py parse <work dir> <tensor_cuda tree> <out.json>

GCC turns each signed +, - and * it cannot prove safe into .UBSAN_CHECK_ADD/SUB/MUL; the dump gives its source line
and column, its operands and, through the function's declarations, its type. A site is a (file, line, column, op);
template instantiations are merged. An ADD or SUB is kept when its value reaches a `/` through casts, copies or further
ADD/SUB (the ceiling pattern); every MUL is kept. Only lines in the scanned files count (included headers are listed
apart). Code GCC never emits (uninstantiated templates, unused inline functions) is not in a dump: the lexical pass of
scripts/eng6_narrowscan.py --f3 covers it.

Prior art: GCC UndefinedBehaviorSanitizer (-fsanitize=signed-integer-overflow, GCC 4.9, 2014) and GCC's tree dumps;
using a sanitizer's instrumentation points as a static census is no prior art known to me (unverified -- lead to
check: "static enumeration of sanitizer instrumentation sites").
"""
import collections
import json
import os
import re
import shutil
import subprocess
import sys

NVCC = "/usr/local/cuda-12.6/bin/nvcc"
DEFS = ["-DAPA_EB2B_MUTANT=0", "-DAPA_FXTC1_VARIANT_DEFAULT=2", "-DTC_APA_EB2B=1", "-DTC_APA_EB3=1", "-DTC_APA_EB4=1",
        "-DTC_APA_PACKED=1", "-D_tensor_cuda_EXPORTS"]
INCS = ["-Iinclude", "-isystem", "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src/include",
        "-isystem", "/usr/include/python3.12", "-isystem", "/usr/local/cuda-12.6/targets/x86_64-linux/include"]
SCOPE = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue", "-p",
         "CPUWeight=50", "--setenv=TMPDIR=/tmp/eng6_tmp", "--setenv=CUDA_VISIBLE_DEVICES=", "nice", "-n", "19"]
LOC = re.compile(r"\[(src/[\w/]+\.(?:cu|cuh|cpp|h)):(\d+):(\d+)(?: discrim \d+)?\]")
CHECK = re.compile(r"^\s*(?:\[[^\]]*\]\s*)+([\w.]+) = \.UBSAN_CHECK_(ADD|SUB|MUL) \((.*)\);\s*$")
ASSIGN = re.compile(r"^\s*(?:\[[^\]]*\]\s*)*([\w.]+) = (.*);\s*$")


def guard():
    with open("/proc/meminfo") as f:
        avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
    if avail < 12 * 1024 * 1024:
        raise SystemExit(f"STOP: MemAvailable {avail} kB < 12 GB")
    if shutil.disk_usage("/mnt/ForgeRealm").free < 40 * 10 ** 9:
        raise SystemExit("STOP: /mnt/ForgeRealm free < 40 GB")


def run(argv, cwd, log):
    guard()
    with open(log, "ab") as f:
        f.write(("\n$ " + " ".join(argv) + "\n").encode())
        f.flush()
        r = subprocess.run(SCOPE + argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=1800)
    return r.returncode


def gen(tree, work):
    os.makedirs(work, exist_ok=True)
    src = os.path.join(tree, "src")
    log = os.path.join(work, "gen.log")
    rcs = {}
    for name in sorted(os.listdir(src)):
        if not name.endswith((".cu", ".cpp")):
            continue
        stem = name.rsplit(".", 1)[0]
        if name.endswith(".cu"):
            ii = os.path.join(work, name + ".cpp.ii")
            rc = run([NVCC, "-cuda", "-std=c++17", "-O3"] + DEFS + INCS[:-2] +
                     ["--generate-code=arch=compute_89,code=[compute_89,sm_89]", "src/" + name, "-o", ii], tree, log)
            inp, cwd, lang = ii, work, []
        else:
            rc, inp, cwd, lang = 0, "src/" + name, tree, DEFS + INCS
        ub = run(["g++", "-std=gnu++17", "-O0", "-fPIC", "-fsanitize=signed-integer-overflow",
                  "-fdump-tree-ubsan-lineno"] + lang +
                 ["-c", inp, "-o", os.path.join(work, stem + ".o")], cwd, log)
        wlog = os.path.join(work, stem + (".wconv.txt" if name.endswith(".cu") else ".cppw.txt"))
        with open(wlog, "wb") as f:
            guard()
            w = subprocess.run(SCOPE + ["g++", "-std=gnu++17", "-fsyntax-only", "-Wconversion", "-Wno-sign-conversion",
                                        "-Wno-float-conversion"] + lang + [inp], cwd=cwd, stdout=f,
                               stderr=subprocess.STDOUT, timeout=1800)
        rcs[name] = {"host_translation": rc, "ubsan_dump": ub, "wconversion": w.returncode}
        print(name, rcs[name], flush=True)
    json.dump(rcs, open(os.path.join(work, "gen_exits.json"), "w"), indent=1)


def parse_dump(path):
    funcs = []
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith(";; Function "):
            cur = {"name": line[12:].split(" (")[0], "decl": {}, "stmts": []}
            funcs.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"^\s+([A-Za-z_][\w:<>,\s*&]*?[\w>*&])\s+([\w.]+);\s*$", line)
        if m and not LOC.search(line) and "=" not in line:
            cur["decl"][m.group(2)] = " ".join(m.group(1).split())
            continue
        if LOC.search(line):
            cur["stmts"].append(line.rstrip("\n"))
    return funcs


def base(n):
    m = re.match(r"^(.*?)_\d+(\(D\))?$", n)
    return m.group(1) if m and m.group(1) else n


def vtype(f, n):
    if n in f["decl"]:
        return f["decl"][n]
    b = base(n)
    return f["decl"].get(b) or f["decl"].get(n.split("(")[0], "?")


def parse(work, tree, out):
    sites = collections.OrderedDict()
    for name in sorted(os.listdir(work)):
        if not name.endswith(".ubsan"):
            continue
        for f in parse_dump(os.path.join(work, name)):
            defs, uses = {}, collections.defaultdict(list)
            for st in f["stmts"]:
                m = ASSIGN.match(st)
                if m:
                    lhs, rhs = m.group(1), m.group(2)
                    defs[lhs] = (st, rhs)
                    for tok in re.findall(r"[\w.]+(?:\(D\))?", rhs):
                        uses[tok].append((lhs, rhs, st))

            def reaches_div(v, depth=0):
                for lhs, rhs, st in uses.get(v, []):
                    if re.search(r"(^|\s)" + re.escape(v) + r" / ", rhs) or re.match(re.escape(v) + r" / ", rhs):
                        return LOC.search(st).groups()
                    if depth < 4 and (re.fullmatch(r"\([\w\s]+\) " + re.escape(v), rhs) or rhs == v or
                                      ".UBSAN_CHECK_ADD" in rhs or ".UBSAN_CHECK_SUB" in rhs):
                        r = reaches_div(lhs, depth + 1)
                        if r:
                            return r
                return None
            for st in f["stmts"]:
                m = CHECK.match(st)
                if not m:
                    continue
                res, op, args = m.group(1), m.group(2), m.group(3)
                loc = LOC.search(st).groups()
                div = reaches_div(res) if op in ("ADD", "SUB") else None
                if op != "MUL" and not div:
                    continue
                key = (loc[0], int(loc[1]), int(loc[2]), op)
                s = sites.setdefault(key, {"file": "tensor_cuda/" + loc[0], "line": int(loc[1]), "col": int(loc[2]),
                                           "op": op, "types": set(), "functions": set(), "operands": set(),
                                           "division_at": set(), "instances": 0})
                s["types"].add(vtype(f, res))
                s["functions"].add(f["name"][:160])
                s["operands"].add(args[:120])
                if div:
                    s["division_at"].add(f"{div[0]}:{div[1]}:{div[2]}")
                s["instances"] += 1
    srcs = {}
    rows = []
    for (fl, ln, col, op), s in sites.items():
        p = os.path.join(tree, fl)
        if p not in srcs:
            srcs[p] = open(p, encoding="utf-8", errors="replace").read().split("\n")
        scanned = fl.endswith((".cu", ".cpp")) and fl.count("/") == 1
        kind = "product" if op == "MUL" else "ceiling"
        rows.append({"id": f"{fl.split('/', 1)[1]}:{ln}:{col}:{op}", "pattern": kind, "file": s["file"], "line": ln,
                     "col": col, "op": op, "types": sorted(s["types"]),
                     "width": "64" if any(("long" in t or "int64" in t or "size_t" in t) for t in s["types"])
                     else ("32" if all(t in ("int", "int32_t", "short int") for t in s["types"]) else "?"),
                     "division_at": sorted(s["division_at"]), "operands": sorted(s["operands"])[:4],
                     "functions": sorted(s["functions"])[:3], "instances": s["instances"],
                     "in_scanned_files": scanned, "text": srcs[p][ln - 1].strip()[:220]})
    rows.sort(key=lambda r: (r["file"], r["line"], r["col"], r["op"]))
    summary = collections.Counter((r["pattern"], r["width"], r["in_scanned_files"]) for r in rows)
    json.dump({"work": work, "tree": tree, "n_sites": len(rows),
               "counts": {f"{k[0]}/{k[1]}/{'scanned' if k[2] else 'header'}": v for k, v in sorted(summary.items())},
               "sites": rows}, open(out, "w"), indent=1)
    print("sites", len(rows), dict(summary))


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]))
    else:
        parse(os.path.abspath(sys.argv[2]), os.path.abspath(sys.argv[3]), sys.argv[4])
