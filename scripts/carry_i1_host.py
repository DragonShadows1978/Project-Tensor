"""CARRY-I1 host preparation, line and path evidence."""
# Project-Tensor ENG9-B (2026), scripts/eng9b_lease_side.py:1-9,37-74.
# bubblewrap (2016) isolated device tree. FIPS 180-4 (2015) SHA-256.
# External sources unverified — lead to check. Local per-line coverage and input pins.
import difflib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carry_i1_build import ART, ROOT, ROUND, ROUND1, TMP, check, new_files, now, save, sha
from carry_i1_gpu_line import MANIFEST, STEP, preflight
from carry_i1_gpu_rows import CHUNK, EQ, SPLITS, digest, equal, operands, raw_px1, require, slices
from carry_i1_gpu_step import GPU, WORK, engine
from carry_i1_suite import checked_tree, read, receipt


def copies():
    rows = read(ART / "L08_ORIGINALS.json")
    for dst, item in rows.items():
        source, target = ROOT / item["source"], ROOT / dst
        require(sha(source) == item["before_sha256"] == item["copy_sha256"], str(source))
        a, b = (f.read_text().splitlines(keepends=True) for f in (source, target))
        edits = []
        for kind, i, j, u, v in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if kind != "equal":
                edits.append(dict(op=kind, original_lines=list(range(i+1, j+1)), final_lines=list(range(u+1, v+1))))
        item.update(after_sha256=sha(target), edits=edits)
    save(ART / "COPIED_SCRIPTS.json", rows)


def names():
    root = checked_tree("E")
    require(root.is_relative_to(TMP), f"{root} outside {TMP}")
    manifest = read(MANIFEST)
    paths = set(manifest["script_sha256"])
    for name, spec in manifest["lines"].items():
        require(preflight(name) == spec, f"{name} preflight")
        for cmd in ("lead", "command", "preflight", "verdict"):
            paths.update(s for s in shlex.split(spec[cmd]) if s.endswith(".py"))
        for arm, files in spec.get("files", {}).items():
            paths.update(files)
            other = checked_tree(arm)
            for p in files:
                require((other / p).is_file(), str(other / p))
    require(STEP in paths, STEP)
    paths.update(("scripts/carry_s0_model.py", "tensor_cuda/tests/test_apa_p1d_policy.py",
                  "tensor_cuda/tests/apa_sp1_reference.py", "tensor_cuda/tests/apa_sp1_1_reference.py",
                  "artifacts/carry_s0/OPERANDS.json", "artifacts/apa_p1d/packed_e_q_table.json"))
    require(not {Path(p).stem for p in new_files()} & sys.stdlib_module_names, "stdlib collision")
    with (ART / "NAME_CHECK.txt").open("x") as output:
        print("L109 no new stdlib collisions. L191 E export file checks", file=output)
        for p in sorted(paths):
            require((root / p).is_file(), str(root / p))
            print("PASS", os.path.abspath(root / p), file=output)
        print("PASS", len(paths), "paths", len(manifest["lines"]), "lines", file=output)
    print(ART / "NAME_CHECK.txt", len(paths))


def probe(arm):
    tc, table, module = engine(arm)
    prefill = tc._spo2.packed_prefill.__doc__.splitlines()[0]
    decode = tc._spo2.packed_run.__doc__.splitlines()[0]
    require(("carry:" in prefill) == (arm != "B"), f"{arm} prefill signature {prefill}")
    require("carry:" in decode and "partition" in decode, f"{arm} decode default")
    require(arm == "B" or "row" in prefill, f"{arm} prefill default")
    print(json.dumps(dict(arm=arm, module_sha256=module, table_sha256=table.sha256,
                          prefill=prefill, decode=decode)))


# Project-Tensor SP1.1:56-82, quant.py:24-75 and CARRY-S0 prepare (2026).
# TurboQuant (2025, arXiv 2504.19874), unverified — lead to check. CPU anchor scores only.
def anchors(c, data, quant, delta):
    import numpy as np
    from apa_sp1_1_reference import cuda_bulk
    q, k, _, _ = data
    d = c["D"]
    which = {"seeded": [0, 1], "mass": [0, 2048, 2049], "px1": [0, 2048],
             "seq": [0, 1, 2, 2048], "lane": [0, 1, 2, 2048]}[c["kind"]]
    keys = k[0, 0, which]
    book = quant.build_codebook(d, 4)
    bounds = np.float32(.5)*(book[1:]+book[:-1])
    rotation = quant._rotation(d, 42)
    norm = np.abs(keys[:, 0])
    z = cuda_bulk(keys/(norm[:, None]+np.float32(1e-12)), rotation, 1, wcoop=False)
    codes = book[np.searchsorted(bounds, z, side="left")]
    rq = cuda_bulk(q[0, :c["G"]].reshape(-1, d), rotation, 1, wcoop=False)
    bulk = cuda_bulk(rq, codes, 1, wcoop=c["order"] == "lane") * norm * np.float32(1/np.sqrt(d))
    gap = (bulk[:, 1]-bulk[:, 2] if c["kind"] == "mass" else bulk[:, 0]-bulk[:, -1])
    return dict(keys=which, min_gap=float(gap.min()), delta=float(delta), exceeds_delta=bool((gap > delta).all()),
                model="ordered CPU SP1.1, KV0 anchors only")


def prepare(c, quant, tc, table):
    import numpy as np
    data = operands(c)
    scale = float(np.float32(1/np.sqrt(c["D"])))
    eq = table.lookup(4, c["D"], "float32", scale)
    require(eq == EQ[c["D"]], "unregistered margin")
    delta = tc.apa_packed.derive_delta(c["epsilon"], eq)
    rows = {}
    n = c["n"]
    for split, host in slices(c, data):
        length, keys = c["calls"][split]
        q, k, v, sinks = host
        require(q.shape == (1, c["H"], length, c["D"]) and k.shape == (1, c["KV"], keys, c["D"])
                and v.shape == (1, c["KV"], keys, c["VD"]), "shape")
        require((sinks is not None) == c["sinks"] and (sinks is None or sinks.shape == (c["H"],)), "sink")
        require(all(t.flags.c_contiguous and t.dtype == np.float32 and np.isfinite(t).all()
                    for t in host if t is not None), "operands")
        equal(data[0][:, :, CHUNK-1], q[:, :, -1 if split == "last" else 0], "paired q")
        for a, b in zip(data[1:3], (k, v), strict=True):
            equal(a[:, :, :n], b[:, :, :n], "paired K/V")
        tc.apa_packed.check_native_range(1, c["KV"], keys, c["D"], keys, keys)
        rows[split] = dict(shapes=[list(t.shape) if t is not None else None for t in host],
                           bytes=sum(t.nbytes for t in host if t is not None),
                           sha256=[digest(t) for t in host if t is not None])
        if c["kind"] == "px1":
            exact, packed = raw_px1(host)
            rows[split]["exact"] = [digest(t) for t in (*exact[:3], *packed)]
            require(exact[1][0, 0, 0, 0] == 3 and exact[1][0, 0, 2048, 0] == 2, "PX1 exact")
        if c["kind"] == "mass":
            require(np.all(v[0, 0, :2048] == 1) and np.all(v[0, 0, 2048:] == 0), "mass fixture")
    require(tuple(rows) == SPLITS, "missing split")
    return dict(case=c, shapes=rows, anchors=anchors(c, data, quant, delta))


def host():
    modules = {}
    for arm in ("B", "E", "H", "M"):
        p = subprocess.run(["timeout", "60s", "nice", "-n", "19", "python3", "-B", "-P", str(Path(__file__).resolve()),
                            "probe", arm], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-1200:])
        modules[arm] = json.loads(p.stdout.splitlines()[-1])
    tc, table, _ = engine("E")
    from tensor_cuda import quant
    rows, prepared = {}, {}
    for name, spec in read(MANIFEST)["lines"].items():
        preflight(name)
        if spec["kind"] == "suite":
            parts = {}
            for arm, files in spec["files"].items():
                root = checked_tree(arm)
                results = read(receipt("K6", arm, "_core"))["outcomes"]
                parts[arm] = {f: dict(path=os.path.abspath(root/f), exists=(root/f).is_file(),
                                      cpu_ids=sum(t.split("::")[0] == f for t in results)) for f in files}
            rows[name] = dict(files=parts, first_unmet_need="held GPU lease and visible device for the K7 suite")
        else:
            for c in spec["cases"]:
                if c["id"] not in prepared:
                    prepared[c["id"]] = prepare(c, quant, tc, table)
            rows[name] = dict(cases=[c["id"] for c in spec["cases"]], builds=spec["builds"], fault=spec["mutant"],
                              first_unmet_need="held GPU lease and tc.tensor CUDA upload")
    ok = all(p["anchors"]["exceeds_delta"] for p in prepared.values())
    save(ART / "HOST_PROOF.json", dict(modules=modules, lines=rows, prepared=prepared, device_run=False,
                                      all_anchor_gaps_exceed_delta=ok, verdict="PASS" if ok else "RED"))
    print(ART / "HOST_PROOF.json", len(rows), len(prepared), ok)
    return int(not ok)


# ENG9-B (2026), scripts/eng9b_lease_side.py:20-23,37-74, device-absent lease-check double.
def lease(*only):
    folder = TMP / "lease_side"
    folder.mkdir(exist_ok=bool(only))
    local = folder / "forge-gpu-lease-check"
    local.write_text('#!/bin/sh\n[ "$1" = "--require-held" ] || exit 1\n'
                     'for node in /dev/nvidia*; do [ ! -e "$node" ] || exit 1; done\nexit 0\n')
    local.chmod(0o755)
    GPU.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    rows = {}
    readonly = [s for p in ("/mnt/ForgeRealm/tmp/carryi1", str(ROUND1), *(f"/tmp/carryi1_{a}" for a in "BEHM"))
                for s in ("--ro-bind", p, p)] if ROUND else []
    for name, spec in read(MANIFEST)["lines"].items():
        if only and name not in only:
            continue
        preflight(name)
        argv = spec["argv"][spec["argv"].index("--")+1:]
        dirs = [folder / name / "results", folder / name / "scratch"]
        for p in dirs:
            p.mkdir(parents=True)
        cmd = ["bwrap", "--dev-bind", "/", "/", *readonly, "--dev", "/dev", "--chdir", str(ROOT),
               "--bind", str(dirs[0]), str(GPU), "--bind", str(dirs[1]), str(WORK), "--", *argv]
        env = dict(os.environ, PATH=str(folder)+os.pathsep+os.environ["PATH"])
        start = now()
        p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=530)
        output = (p.stdout+p.stderr).replace(os.path.expanduser("~"), "$HOME")
        path = dirs[0]/name/"RESULT.json"
        result = read(path) if path.exists() else None
        status = "bwrap unavailable" if not result and "bwrap:" in output else "step reached" if result else "blocked"
        rows[name] = dict(start=start, end=now(), sealed_argv=argv, argv=cmd, cwd=str(ROOT), exit=p.returncode,
                          result_present=bool(result), stdout_stderr_tail=output[-1250:], status=status,
                          first_unmet_need=(output.strip()[:520] if not result else result.get("error", "")[-550:]))
        print(name, status, p.returncode, flush=True)
    save(folder / f"part_{only[0]}.json" if only else ART / "LEASE_SIDE.json", dict(method="ENG9-B L79 isolated /dev and output bindings. CPU visibility inherited. "
                                      "The lease double exists only on the bubblewrap PATH and requires absent NVIDIA nodes.",
                                      rows=rows, device_run=False))


def main(cmd, *args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise ValueError("invalid host visibility")
    return {"copies": copies, "names": names, "probe": probe, "host": host, "lease": lease}[cmd](*args)


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
