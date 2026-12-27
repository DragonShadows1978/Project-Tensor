"""ENG10 host-only operand, archive and lease boundary evidence."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_gpu_rows as wr
import eng10_suite as suite


def refused(call, text):
    try:
        call()
    except (ValueError, RuntimeError) as exc:
        ec.require(str(exc) == text, "unexpected boundary " + str(exc))
        return str(exc)
    raise ValueError("missing refusal " + text)


def shapes(t):
    return {k: [v.dtype, list(v.shape)] for k, v in t.items()}


def session_boundary(tc, cap, heads, kv_heads):
    return refused(lambda: tc.ApaDecodeSession(cap, batch=1, heads=heads, kv_heads=kv_heads,
                                                scale=wr.SCALE, device="cpu"),
                   "ApaDecodeSession: device must be cuda or cuda:<ordinal>")


# ENG9-B host preparation (2026). ENG10 uses real host tensors up to the CUDA device checks.
def prepare_a(tc, hooks):
    import numpy as np
    cases, seen, matrix, inputs = wr.a_cases(hooks), Counter(), {}, {}
    for name, c in cases.items():
        ar = wr.a_arrays(c)
        t = wr.tensors(tc, ar, "cpu")
        key = c["key"]
        expected = [] if key is None else [[0, 0, key]]
        ec.require(np.argwhere(~np.isfinite(ar["scales"])).tolist() == (expected if c["source"] == "raw" else []),
                   "host scales")
        ec.require(np.argwhere(~np.isfinite(ar["k"])).tolist() == ([[0, 0, key, 13]] if c["poison"] == "K+Inf" else []),
                   "host K")
        if c["source"] == "raw":
            ec.require((ar["q"][0, 0] < 0).all() and (ar["q"][0, 1] > 0).all()
                       and (ar["cb"][ar["codes"] & 15] > 0).all() and (ar["cb"][ar["codes"] >> 4] > 0).all(),
                       "raw witness signs")
        entry = c["entry"]
        inputs[str(c["capacity"])] = shapes(t)
        result = []
        if entry == wr.PUBLIC:
            for start, end in ((0, 256), (256, wr.S)):
                k, v = wr.session_rows(tc, ar, start, end, "cpu")
                ec.require(k.shape == v.shape == (1, 2, end - start, 128), "session append shapes")
            result.append(session_boundary(tc, c["capacity"], 4, 2))
        else:
            if c["source"] == "prepare":
                text = "packed K requires rank4 CUDA fp32/bf16" if c["pitched"] else "prepare K shape/dtype/device"
                result.append(refused(lambda: wr.prepare(tc, c, t, ar, "cpu"), text))
            eb = "apa_eb4" if c["site"] == "bulk_stats" else "apa_eb3"
            result.append(refused(lambda: wr.decode(tc, c, t), eb + ": inputs must share one CUDA device"))
        seen[entry] += 1
        matrix[entry + "/" + c["source"]] = result
    return dict(cases=len(cases), cases_sha256=ec.digest(cases), entries=seen, shapes=inputs, first_needs=matrix,
                keys=list(wr.KEYS), witness="raw codes positive, identity rotation, q heads 0 negative and 1 positive")


# BWD-R4 (2026) checkpoint guard. Host identity replay and explicit Storage marks are controls only.
def saved_control(tc, operand):
    calls = []
    def identity(x, saved):
        calls.append(saved.dtype)
        return x
    x = tc.tensor([.25, -.5, 2., 3.], device="cpu", requires_grad=True)
    tc.checkpoint(identity, x, operand).backward()
    ec.require(calls == [operand.dtype] * 2 and x.grad is not None, "host replay")
    y = tc.tensor([.25, -.5, 2., 3.], device="cpu", requires_grad=True)
    out = tc.checkpoint(identity, y, operand)
    operand.mark_modified()
    message = refused(out.backward, wr.REVISION)
    ec.require(calls == [operand.dtype] * 3 and y.grad is None, "modified slot replay")
    return dict(dtype=operand.dtype, replay_calls=2, marked_calls=1, refusal=message)


def prepare_b(tc):
    data, controls = {}, {}
    for name, c in wr.b_cases().items():
        t = wr.tensors(tc, wr.b_arrays(c), "cpu")
        revisions = {key: value.revision for key, value in t.items()}
        for key, v in t.items():
            if all(v.shape):
                wr.varied(wr.words(v), key)
        boundary = refused(lambda: wr.append(tc, c, t), "packed K requires rank4 CUDA fp32/bf16")
        ec.require(revisions == {key: value.revision for key, value in t.items()}, "CPU device refusal revised")
        cp = {}
        for key in c["written"]:
            cp[key] = refused(lambda: wr.checkpoint(tc, t[key], "cpu"),
                              "ew_binary: a must be a CUDA tensor (got host storage)")
            if t[key].dtype not in controls:
                controls[t[key].dtype] = saved_control(tc, t[key])
        data[name] = dict(shapes=shapes(t), first_need=boundary, checkpoint_needs=cp)
    ec.require(set(controls) == set(wr.WIDTH), "host saved dtype coverage")
    return dict(cases=data, identity_checkpoint_controls=controls)


def prepare_timing(tc, size):
    from tensor_cuda.quant import _tables
    t = wr.tensors(tc, wr.timing_arrays(size), "cpu")
    tables = _tables(128, 4, 8, True, "cpu")
    ec.require([tuple(t.shape) for t in tables] == [(8, 128, 128), (16,), (15,)], "session table shape")
    return dict(shapes=shapes(t), tables=[list(t.shape) for t in tables], first_need=session_boundary(tc, size, 16, 8))


def worker(arm, target):
    ec.check_cpu()
    ec.require("ENG10_MUTANT" not in os.environ, "unexpected selection")
    tc = wr.engine(arm)
    hooks = arm in ("BH", "EH")
    data = dict(arm=arm, module_sha256=ec.sha(tc._C.__file__), G2=prepare_a(tc, hooks))
    if not hooks:
        data["G3"] = prepare_b(tc)
    if arm in ("B", "E"):
        data["G9"] = {str(n): prepare_timing(tc, n) for n in (4096, 32768)}
    ec.write(target, data)


def proof():
    ec.check_cpu()
    home = Path(tempfile.mkdtemp(prefix="host_proof_", dir=ec.TMP))
    arms, coverage = {}, {}
    resources = ec.floor("host preparation")
    for arm in ("B", "E", "M", "BH", "EH"):
        target = home / (arm + ".json")
        env = dict(os.environ, TC_APA_SP="1", APA_FXTC1_VARIANT="2", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "worker", arm, str(target)],
                       env=env, cwd=ec.ROOT, check=True, timeout=300)
        arms[arm] = ec.read(target)
        print(arm, arms[arm]["G2"]["cases"], "host cases", flush=True)
    for arm in ("B", "BH"):
        other = "E" + arm[1:]
        for field in ("G2", "G3", "G9"):
            ec.require(arms[arm].get(field) == arms[other].get(field), "host arm drift " + field)
    for field in ("G2", "G3"):
        ec.require(arms["M"][field] == arms["E"][field], "host unselected M drift")
    trees = {a: suite.tree_for(a) for a in ("B", "E")}
    plan = ec.read(lines.PLAN)
    for name, line in plan["lines"].items():
        gate = line["gate"]
        item = dict(builds=line["builds"], gate=gate)
        if gate == "G7":
            tree = trees[line["arm"]]
            targets = suite.files(tree, line["group"], True)
            ec.require(targets and all((tree / p).is_file() for p in targets), "G7 target list")
            item.update(files=targets, count=len(targets), first_need="held GPU lease before suite imports")
        elif gate == "G8":
            cases = wr.a_cases(mutant=name) if name in wr.A_MUTANTS else wr.b_cases(name)
            regular = wr.a_cases() if name in wr.A_MUTANTS else wr.b_cases()
            ec.require(all(c == regular[k] for k, c in cases.items()), "mutant shape drift")
            item.update(cases=list(cases), first_need="same-shape M host controls, mutant selection reserved for lease")
        elif gate == "G9":
            item.update(size=line["size"], schedule=wr.timing_slots())
        else:
            item.update(cases={a: arms[a]["G2"]["cases"] if gate == "G2" else len(arms[a]["G3"]["cases"])
                               for a in line["builds"]})
        coverage[name] = item
    for arm in trees:
        paths = [p for name, c in coverage.items() if name.startswith("g7_" + arm + "_") for p in c["files"]]
        ec.require(len(paths) == len(set(paths)) and suite.TERRAIN not in paths, "G7 overlap")
        exclusions = ec.read(ec.ART / "EXPECTED_CHANGES.json")["cpu_exclusions"]
        ec.require(set(exclusions) - {suite.TERRAIN} <= set(paths), "missing G7 L58 file")
    ec.write(ec.ART / "HOST_PROOF.json", dict(verdict="PASS", gate="CPU preparation only", arms=arms, lines=coverage,
             resources=resources, scratch=str(home), plan_sha256=ec.sha(lines.PLAN),
             limit="No CUDA execution or selected mutant. CPU device refusals precede kernels and append checks. "
                   "Identity checkpoint controls use mark_modified, not append. G7 uses file and build preflight."))
    print("prepared", len(coverage))


def name_check():
    ec.check_cpu()
    plan, _ = lines.definition("g2")
    export = Path(ec.read(ec.RECHECK / "EXPORT_E.json")["root"])
    found = ["ENG10 L191", "E " + str(export)]
    ec.require(plan["files"] == lines.export_hashes(), "exported paths")
    for rel, digest in plan["files"].items():
        ec.require((export / rel).is_file() and ec.sha(export / rel) == digest, "exported file " + rel)
        found.append("PASS " + digest + " " + str(export / rel))
    for tool in ("timeout", "nice", "python3", "forge-gpu-run", "forge-gpu-lease-check"):
        path = shutil.which(tool)
        ec.require(path, "missing " + tool)
        found.append("PASS executable " + path.replace(str(Path.home()), "$HOME"))
    for name, line in plan["lines"].items():
        argv = shlex.split(line["command"])
        ec.require(argv == line["argv"] and argv[argv.index("--") + 1:] == line["inner"], "argv " + name)
        for arg in [*argv, *shlex.split(line["launch"]), *shlex.split(plan["verdict"])]:
            if "/" in arg:
                ec.require(arg in plan["files"] and (export / arg).is_file(), "name " + arg)
        found.append("PASS " + name + " command, launch and verdict paths")
    with (ec.ART / "NAME_CHECK.txt").open("x") as f:
        f.write("\n".join(found) + "\n")
    print(found[-1])


# ENG9-B bubblewrap boundary (2026). ENG10 retains the actual GW8 lease checker.
def lease_side():
    ec.check_cpu()
    ec.require(not os.getenv("FORGE_GPU_LEASE"), "unexpected lease")
    plan = ec.read(lines.PLAN)
    base = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--chdir", str(ec.ROOT), "--"]
    probe = base + [sys.executable, "-B", "-P", "-c",
                    "import glob, os; assert not glob.glob('/dev/nvidia*') and os.environ['CUDA_VISIBLE_DEVICES']=='99'"]
    rows = {}
    try:
        smoke = subprocess.run(probe, cwd=ec.ROOT, capture_output=True, text=True, timeout=20)
        first_need = smoke.stderr.strip() if smoke.returncode else ""
    except OSError as exc:
        first_need = str(exc)
    if not first_need:
        for name, spec in plan["lines"].items():
            argv = spec["argv"]
            inner = argv[argv.index("--") + 1:]
            ec.require(inner == spec["inner"], "inner argv")
            run = subprocess.run(base + inner, cwd=ec.ROOT, capture_output=True, text=True, timeout=30)
            text = run.stderr.strip().replace(str(Path.home()), "$HOME")
            ok = run.returncode == 3 and "forge-gpu-lease-check" in text and not lines.result_path(name).exists()
            rows[name] = dict(argv=inner, rc=run.returncode, stderr=text, first_need="held forge-gpu-run lease",
                              refused_before_import=ok)
    data = dict(plan_sha256=ec.sha(lines.PLAN), probe=probe, device_nodes_absent=not first_need,
                first_unmet=first_need or "held forge-gpu-run lease", rows=rows,
                method="Sealed inner argv in bubblewrap with isolated /dev, read-only root, CPU mask 99. "
                       "Real GW8 checker, no stand-in. CPU tensor preparation recorded separately in HOST_PROOF.json.",
                verdict="UNAVAILABLE" if first_need else ("PASS" if all(r["refused_before_import"] for r in rows.values())
                                                         and len(rows) == len(plan["lines"]) else "FAIL"))
    ec.write(ec.ART / "LEASE_SIDE.json", data)
    print("lease boundary", len(rows), data["verdict"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("proof", "names", "lease", "worker"))
    p.add_argument("arm", nargs="?")
    p.add_argument("out", nargs="?", type=Path)
    a = p.parse_args()
    if a.command == "worker":
        worker(a.arm, a.out)
    elif a.command == "names":
        name_check()
    elif a.command == "lease":
        lease_side()
    else:
        proof()
