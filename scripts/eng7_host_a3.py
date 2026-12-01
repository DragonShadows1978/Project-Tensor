"""Check the A3 preparation and executable contracts without CUDA."""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def site(function, marker):
    lines, start = inspect.getsourcelines(function)
    name = Path(inspect.getsourcefile(function)).name
    return f"{name}:{next(start + i for i, line in enumerate(lines) if marker in line)}"


def local_file(path, source):
    return dict(site=source, check="file", path=str(path), pass_=path.is_file())


def suite_probe(argv):
    suite_path, *args = argv
    spec = importlib.util.spec_from_file_location("eng7_staged_suite", suite_path)
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    parsed = suite.arguments(args)
    rec, tree, module, progress, merged, _, pytest_argv = suite.prepare(parsed)
    lease = suite.lease_command()
    checked = subprocess.run(lease, capture_output=True, text=True)
    rows = [
        dict(site=site(suite.main, "subprocess.run"), check="executable", argv=lease,
             pass_=checked.returncode == 3 and "FORGE_GPU_LEASE is not set" in checked.stderr,
             exit=checked.returncode, stderr=checked.stderr.strip(), path_env=os.environ["PATH"]),
        local_file(suite.HERE / "PINS_A3.json", site(suite.lease_command, "PINS_A3.json")),
        local_file(Path(lease[1]), site(suite.lease_command, "checker.open")),
        local_file(parsed.receipt, site(suite.prepare, "args.receipt.read_text")),
        local_file(module, site(suite.prepare, "module.open")),
        local_file(module.parent / "__init__.py", site(suite.main, "import tensor_cuda")),
        local_file(tree / "scripts/eng6_suite.py", site(suite.main, "from eng6_suite import Reports")),
        dict(site=site(suite.main, "import pytest"), check="import resolution", name="pytest",
             pass_=importlib.util.find_spec("pytest") is not None),
        dict(site=site(suite.prepare, "progress.read_text"), check="suite resume result",
             path=str(progress), present=progress.is_file(), optional=True, pass_=not progress.is_file() or isinstance(merged, dict)),
        dict(site=site(suite.prepare, "selection ="), check="registered suite inputs", pytest_argv=pytest_argv,
             pass_=all((tree / name).is_dir() for name in pytest_argv[-2:])),
        dict(site=site(suite.main, "(tree / name).open"), check="post-suite source files",
             paths=[str(tree / name) for name in rec["sources"]],
             pass_=all((tree / name).is_file() for name in rec["sources"])),
    ]
    print(json.dumps(rows))


class BlendBoundary(Exception):
    pass


def mixed_operands(w, route, dtype, cases, a04):
    uploaded = []

    def observe_input(values, requested_dtype):
        if requested_dtype != dtype:
            raise ValueError(f"unexpected operand dtype {requested_dtype}")
        words = w.np.ascontiguousarray(values)
        uploaded.append(dict(shape=list(words.shape), dtype=str(words.dtype), sha256=hashlib.sha256(words).hexdigest()))
        return words

    def stop_at_blend(*args, **kwargs):
        if kwargs.get("Lq") != 0:
            raise ValueError("mixed witness must exercise prebiased Lq=0")
        raise BlendBoundary

    w.tensor = observe_input
    operation = "apa_blend_softmax_sink" if route == "legacy-sink" else "apa_blend_softmax"
    w.tc = SimpleNamespace(**{operation: stop_at_blend})
    run = a04.mixed_workload(w, route, dtype)
    values = inspect.getclosurevars(run).nonlocals["values"]
    prepared = []
    for tag, size, changed in cases:
        try:
            run(size, changed)
        except BlendBoundary:
            prepared.append(dict(tag=tag, size=size, changed=changed, logits=uploaded[-1]))
        else:
            raise RuntimeError(f"operand did not reach the registered blend: {tag}")
    return dict(route=route, dtype=dtype, first_upload=uploaded[0], value_shape=list(values.shape),
                value_source_sha256=hashlib.sha256(values).hexdigest(), blend=operation, prepared=prepared)


def mixed_in_cpu_process(a3, arm, key, build):
    path = sys.path[:]
    previous = sys.modules.pop("px1_lines", None)
    try:
        return a3.prepare_mixed(arm, key, build)
    finally:
        sys.path[:] = path
        sys.modules.pop("px1_lines", None)
        if previous is not None:
            sys.modules["px1_lines"] = previous


def check_producer(producer, path, declared, a3):
    p = declared[producer]
    arm = p["arms"][0]
    if p["expected"] == "CONTROL_DETECTED":
        return p["kind"] == "gw" and p["operand"] == "positive_float32" and path == a3.control(arm)
    if p["kind"] == "suite":
        return arm == "B" and path == a3.reg.DEVICE / "B/G4.json"
    return p["kind"] == "mixed" and arm == "B" and path == a3.mixed_result(arm, p["operand"])


def host_check(output=None):
    import eng7_a3 as a3
    a3.require_dry()
    reg = a3.reg
    if Path.cwd() != reg.ROOT:
        raise RuntimeError("run H1 from the harness root")
    a3.disks()
    dest = Path(output) if output else a3.R4 / "HARNESS_HOST_CHECK_A3.json"
    if not dest.resolve().is_relative_to(a3.R4) and not dest.resolve().is_relative_to(reg.TMP):
        raise ValueError("H1 receipt must be under artifacts/eng7/r4 or ENG7 scratch")
    rows = []
    declared = reg.lines()
    staged = a3.R4 / "GPU_LINES.json"
    manifest = a3.read(staged) if staged.exists() else None
    staged_rows = {row["line"]: row for row in manifest["lines"]} if manifest else {}
    tools = a3.checked_tools()
    env = dict(os.environ, PATH="/usr/bin:/bin", TMPDIR=str(reg.TMP), PYTHONDONTWRITEBYTECODE="1")
    for key in ("FORGE_GPU_LEASE", "FORGE_GPU_LEASE_MODE", "PYTHONPATH", "PYTHONNOUSERSITE"):
        env.pop(key, None)

    # PX1-R1 and ENG7 A1 (2026) supply the archived operands; H1 stops at the GPU boundary.
    for line, desc in declared.items():
        if desc["kind"] not in a3.KINDS:
            continue
        arm = desc["arms"][0]
        start = len(rows)
        try:
            deps = a3.dependencies(desc)
            if manifest:
                rows.append(dict(site="GPU_LINES.json:after", check="registered prerequisites", after=list(deps),
                                 pass_=staged_rows[line]["after"] == list(deps)))
            for producer, path in deps.items():
                present = path.is_file()
                refusal = None
                try:
                    a3.prerequisite(producer, path)
                    valid = True
                except FileNotFoundError as exc:
                    refusal = str(exc)
                    valid = str(path) in refusal and producer in refusal
                rows.append(dict(site=site(a3.prerequisite, "result = read"), check="prerequisite result",
                                 path=str(path), producer=producer, present=present, refusal=refusal,
                                 pass_=valid and check_producer(producer, path, declared, a3)))
            build = reg.check(arm)
            tree = Path(build["export"])
            rows.append(dict(site=site(reg.check, "rec = receipt"), check="archived build and source pins",
                             receipt=str(reg.R / f"BUILD_{arm}.json"), bindings=str(reg.R / "WITNESS_BINDINGS.json"),
                             module=build["module"], source_count=len(build["sources"]),
                             patch=str(reg.R / f"{arm}.patch") if arm != "B" else None,
                             paths=[str(tree / name) for name in build["sources"]], pass_=True))
            stages = [(a3.entry(line, tools), [0, 2, 5], site(a3.stage, "subprocess.run")),
                      (a3.command(line, tools), [0, 1, 9, 11, 14], site(a3.launch, "subprocess.run"))]
            for argv, positions, source in stages:
                paths = [argv[i] for i in positions]
                rows.append(dict(site=source, check="executable chain", argv=argv, executables=paths,
                                 pass_=all(Path(p).is_absolute() and os.access(p, os.X_OK) for p in paths)))
            check = [tools["python"], tools["forge-gpu-lease-check"], "--require-held"]
            p = subprocess.run(check, capture_output=True, text=True, env=env)
            rows.append(dict(site=site(a3.step, "subprocess.run"), check="executable", argv=check, exit=p.returncode,
                             stderr=p.stderr.strip(), pass_=p.returncode == 3 and "FORGE_GPU_LEASE is not set" in p.stderr))
            if desc["kind"] == "mixed":
                witness, route, dtype, target = mixed_in_cpu_process(a3, arm, desc["operand"], build)
                rows.extend([local_file(tree / "scripts/px1_witness.py", site(a3.prepare_mixed, "reg.load")),
                             local_file(tree / "scripts/px1_lines.py", "px1_witness.py:11"),
                             local_file(Path(build["module"]).parent / "__init__.py", "px1_witness.py:26"),
                             local_file(Path(tools["cudart"]), site(a3.run_mixed, "ctypes.CDLL"))])
                prepared = mixed_operands(witness, route, dtype, a3.mixed_cases(), a3.a04)
                rows.append(dict(site=site(a3.run_mixed, "a04.mixed_workload"), check="registered mixed operands",
                                 **prepared, pass_=len(prepared["prepared"]) == 7))
                rows.append(dict(site="px1_witness.py:53-54", check="comparator reads",
                                 producer=line, produced_before_read=True,
                                 paths=[str(target / f"{tag}_out.npy") for tag, _, _ in a3.mixed_cases()], pass_=True))
            else:
                probe = Path(__file__).resolve()
                namespace, target = a3.suite_commands(arm, tools, a3.suite_copy(arm), probe=probe)
                rows.append(local_file(Path(target[3]), site(a3.suite_commands, "target =")))
                p = subprocess.run(namespace + target[:3] + [str(probe), *target[3:]],
                                   capture_output=True, text=True, env=env)
                rows.append(dict(site=site(a3.run_suite, "subprocess.run"), check="namespace executable chain",
                                 argv=namespace + target, exit=p.returncode, stderr=p.stderr.strip(), pass_=p.returncode == 0))
                if p.returncode == 0:
                    rows.extend(json.loads(p.stdout))
                rows.append(dict(site=site(a3.run_suite, "current = read"), check="suite progress result",
                                 path=str(Path(target[5]) / "progress.json"), producer=line,
                                 produced_before_read=True, pass_=p.returncode == 0))
        except Exception as exc:
            rows.append(dict(site="eng7_host_a3.py", check="preparation", pass_=False,
                             error=f"{type(exc).__name__}: {exc}"))
        for row in rows[start:]:
            row.update(line=line, kind=desc["kind"], arm=arm, operand=desc["operand"])
            row["pass"] = row.pop("pass_")

    failures = sum(not row["pass"] for row in rows)
    data = dict(gate="H1", line_count=len({row["line"] for row in rows}), row_count=len(rows),
                failures=failures, verdict="PASS" if rows and not failures else "FAIL", rows=rows)
    with dest.open("x") as receipt:
        receipt.write(a3.display(json.dumps(data, indent=2)) + "\n")
    print(data["line_count"], "lines;", len(rows), "site rows;", failures, "failures")
    return int(not rows or bool(failures))


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("FORGE_GPU_LEASE") is not None:
        sys.exit("H1 suite probe requires hidden CUDA devices and no lease")
    suite_probe(sys.argv[1:])
