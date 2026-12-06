"""Execute exactly one manifest row under a GPU lease."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apa_ds1def_common import ART, BUILD, HARNESS, ROOT, TMP, put, rails, read, sha


ENTRY = Path(__file__).resolve()


def check_seal():
    seal = ART / "STAGED_MANIFEST.json"
    expected, name = (ART / "STAGED_MANIFEST.sha256").read_text().split()
    assert seal.name == name and sha(seal) == expected
    manifest = read(seal)
    scripts = dict(manifest["scripts"])
    for amendment_path in sorted(ART.glob("STAGED_AMENDMENT_*.json")):
        amendment = read(amendment_path)
        assert amendment["original_manifest_sha256"] == expected
        for name, pair in amendment["script_sha256"].items():
            assert scripts[name] == pair["before"]
            scripts[name] = pair["after"]
    for path, digest in scripts.items():
        assert sha(ROOT / path) == digest, path
    assert sha(ART / "PRODUCT.patch") == manifest["patch_sha256"]
    assert sha(ART / "inputs/tokens_test.npy") == manifest["tokens_sha256"]
    for name, digest in manifest["receipt_pins"].items():
        assert sha(ART / name) == digest, name
    return dict(manifest, scripts=scripts)


def lease():
    subprocess.run(["forge-gpu-lease-check", "--require-held"], check=True, timeout=10)
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("lease provided no CUDA visibility")


def compare_fields(ref, candidate):
    import numpy as np
    mismatches, equal = {}, {}
    with np.load(ref, allow_pickle=False) as b, np.load(candidate, allow_pickle=False) as p:
        assert b.files and set(b.files) == set(p.files)
        for key in b.files:
            left, right = b[key], p[key]
            assert left.size and left.shape == right.shape and left.dtype == right.dtype, key
            assert left.dtype.kind in "uib", (key, left.dtype)
            n = int(np.count_nonzero(left != right))
            (mismatches if n else equal)[key] = dict(
                n=n, shape=list(left.shape), dtype=str(left.dtype),
                reference=__import__("hashlib").sha256(left.tobytes()).hexdigest(),
                candidate=__import__("hashlib").sha256(right.tobytes()).hexdigest())
    return dict(equal=equal, mismatches=mismatches)


def logit_paths(out, manifest, row):
    return [out / f"{build}-{role}-logits.npz" for build, role in row["runs"] if role != "metrics"]


def quality_metrics():
    from port_runtime import OUT, boot
    tc, torch, np, A, C, J = boot()
    arrays = {}
    tokens = None
    for build, label in (("P", "SESSION"), ("P", "F32"), ("P", "FLASH")):
        with np.load(OUT / f"{build}-{label}-logits.npz") as result:
            arrays[label] = torch.from_numpy(result["logits"]).cuda().view(torch.bfloat16)
            next_ids = result["next_tokens"]
            if tokens is None:
                tokens = next_ids.copy()
            else:
                assert np.array_equal(tokens, next_ids)
    target = torch.from_numpy(tokens.astype(np.int64)).cuda()
    assert len(target) == 256
    tests = {}
    for label, a, b in (("session", "SESSION", "FLASH"), ("floor", "FLASH", "F32")):
        kl, nll, nll_ref, top1, *_ = C.token_metrics(arrays[a], arrays[b], target)
        tests[label] = dict(kl_sum=kl.double().sum().item(), nll_sum=nll.double().sum().item(),
                            nll_ref_sum=nll_ref.double().sum().item(), top1_equal=top1.sum().item(),
                            n=len(tokens))
    put(OUT / "quality.json", tests)


def worker(args):
    from port_runtime import OUT, arm, boot

    registration = read(ART / "STAGED_MANIFEST.json")
    row = registration["lines"][args.out.name]
    step, key, role = args.step, args.key, args.role
    assert row["step"] == step and row["key"] == key and [arm(), role] in row["runs"]

    if step in ("suite", "contract") and role in ("pytest", "legacy"):
        import pytest
        from apa_ds1def_pytest import Recorder, Shard
        boot()
        plugins = [Recorder(OUT / f"{arm()}-suite.json")]
        if step == "suite":
            shard = registration["suite"][key.split("/")[1]]
            plugins.append(Shard(shard["full_file_ids"], shard["ids"]))
            targets = [shard["file"]]
        else:
            targets = registration["contracts"][key]
        rc = pytest.main(["-q", "--tb=short", "-c", "pyproject.toml", "-p", "no:cacheprovider",
                          "--basetemp", str(Path(os.environ["TMPDIR"]) / "pytest"), *targets], plugins=plugins)
        if step == "suite":
            return 0 if rc in (0, 1) and plugins[0].ids == shard["ids"] else 2
        return int(rc)
    if step == "identity":
        from legacy_identity import capture
        capture(key)
        return 0
    if step in ("pitch", "mutant") and role in ("reference", "compact", "session"):
        from session_gpu import prefix_fixture
        prefix_fixture("distinct" if step=="mutant" else key, role)
        if role == "reference":
            return 0
        result = compare_fields(OUT / "reference-fields.npz", OUT / f"{role}-fields.npz")
        put(OUT / f"{role}-comparison.json", result)
        if not result["mismatches"]:
            return 0
        return 1 if step == "mutant" else 2
    if step == "contract":
        from session_gpu import lifecycle
        lifecycle()
        return 0
    if step in ("pitch", "quality"):
        from session_gpu import model_logits
        if role == "metrics":
            quality_metrics()
        else:
            model_logits(step, key, role)
        return 0
    if step in ("speed", "copy") or (step == "mutant" and key == "MD7"):
        from session_gpu import speed_or_copy
        return speed_or_copy("copy" if step == "mutant" else step,
                             "q17/2048" if key == "MD7" else key, role)
    if step == "cost":
        from compact_timing import run
        run(key + "/tri", role, registration["compact_timing"])
        return 0
    raise ValueError(step)


def seat_snapshot():
    state = subprocess.run(["systemctl", "--user", "list-units", "--state=running",
                            "--no-legend", "--plain", "*-seat*", "*-l160-*", "*-lead-*"],
                           text=True, capture_output=True, timeout=10)
    if state.returncode:
        raise RuntimeError(state.stderr.strip())
    ps = subprocess.run(["ps", "-eo", "pid,args", "-ww"], capture_output=True, text=True,
                        check=True, timeout=10).stdout.splitlines()
    seats = [p.split(maxsplit=1)[0] for p in ps if "/mnt/ForgeRealm/Project-Tensor" in p
             and any(x in p for x in ("codex-shim.sh", "claude-shim.sh", "opencode-shim.sh"))]
    return dict(units=[x.split()[0] for x in state.stdout.splitlines() if x.strip()],
                seats=seats, load1=os.getloadavg()[0])


def quiet_wait(label):
    manifest = check_seal()
    assert manifest["lines"][label]["step"] in ("speed", "cost")
    snapshots = []
    for i in range(16):
        state = seat_snapshot()
        snapshots.append(state)
        if not state["seats"] and not state["units"]:
            break
        if i < 15:
            time.sleep(60)
    path = ART / "quiet"
    path.mkdir(exist_ok=True)
    put(path / f"{label}.json", dict(snapshots=snapshots, waited=len(snapshots)-1))


def clocks():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,clocks.current.sm,clocks.current.memory",
        "--format=csv,noheader"], text=True, timeout=10).strip()


def child(args, build, role, row, out):
    record = read(ART / f"BUILD_{build}.json")
    module = ROOT / record["module"]
    tree = module.parents[2]
    assert sha(module) == record["module_sha256"]
    interop = ROOT / record["interop"]
    assert sha(interop) == record["interop_sha256"]
    scratch = Path(tempfile.mkdtemp(prefix="ds1def_impl_r2_live_", dir="/tmp"))
    trace = read(ART / "INSTRUMENT_BUILD.json")
    trace_so = ROOT / trace["module"]
    assert sha(trace_so) == trace["sha256"]
    env = dict(os.environ, DS1PORT_OUT=str(out), DS1PORT_STEP=args.step, DS1PORT_ARM=build,
               PYTHONPATH=os.pathsep.join(map(str, [tree / "tensor_cuda", tree / "tc_signal", tree,
                                                   interop.parent, HARNESS, HARNESS.parent])),
               TMPDIR=str(scratch), TRITON_CACHE_DIR=str(scratch / "triton"),
               TORCHINDUCTOR_CACHE_DIR=str(scratch / "inductor"), PYTHONDONTWRITEBYTECODE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    env.pop("TC_APA_SP", None)
    if role not in ("session", "SESSION", "lifecycle", "FLASH", "F32", "metrics"):
        env["TC_APA_SP"] = "1"
    if args.step in ("copy", "mutant", "contract") and role in ("SESSION", "SP", "lifecycle"):
        env["LD_PRELOAD"] = str(trace_so)
    if args.step == "suite":
        env["APA_P1F1_NON_PACKED_MODULE"] = str(ROOT / read(ART / "BUILD_B_nopacked.json")["module"])
    if build.endswith("_hooks"):
        env["APA_P1_GPU"] = "1"
    cmd = [sys.executable, "-B", "-P", str(ENTRY), args.step, args.key, str(out), "--worker", "--role", role]
    with (out / f"{build}-{role or 'default'}.log").open("x") as outlog:
        status = subprocess.run(cmd, env=env, cwd=tree, stdout=outlog, stderr=subprocess.STDOUT,
                                timeout=row["limit_s"])
    return status.returncode


def judge(args, manifest, row, out, codes):
    step, key = args.step, args.key
    if step == "mutant":
        if codes != row["worker_exits"]:
            return 2
        failed_arm = row["runs"][-1][0]
        if key == "MD7":
            r = read(out / "SESSION-copy.json")
            assert r["prefix_bytes"] > 0 and not r["pass_copy"] and not r["owned_ptrs_match"]
            observed = dict(prefix_bytes=r["prefix_bytes"])
        else:
            result = compare_fields(out / "reference-fields.npz", out / "session-fields.npz")
            targets = {"MD1": ("out", "normal"), "MD4": ("bulk", "mask"), "MD5": ("codes", "norms")}[key]
            fields = sorted(k for k in result["mismatches"] if k.startswith("B2_H4_KV1_S257/")
                            and k.rsplit("/", 1)[1] in targets)
            assert fields, result["mismatches"].keys()
            observed = dict(fields=fields)
        put(out / "mutation-mismatch.json", dict(mutant=failed_arm, worker_exit=1, judge_exit=0,
                                                 mutation=read(ART / f"BUILD_{failed_arm}.json")["mutation"],
                                                 **observed))
        return 0
    if any(codes):
        return 2
    if step == "identity":
        verdict = compare_fields(out / "B-identity.npz", out / "P-identity.npz")
        put(out / "identity-comparison.json", verdict)
        if verdict["mismatches"]:
            return 2
    if step in ("pitch", "quality") and "/" in key:
        base, *comparisons = logit_paths(out, manifest, row)
        paths = [path for path in comparisons if path.name.endswith(("SESSION-logits.npz", "SP-logits.npz"))]
        assert paths
        verdicts = {p.name: compare_fields(base, p) for p in paths}
        put(out / "logit-comparison.json", verdicts)
        if any(v["mismatches"] for v in verdicts.values()):
            return 2
    return 0


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "quiet":
        quiet_wait(sys.argv[2])
        return 0
    lease()
    p = argparse.ArgumentParser()
    p.add_argument("step")
    p.add_argument("key")
    p.add_argument("out", type=Path)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--role")
    args = p.parse_args()
    if args.worker:
        return worker(args)
    manifest = check_seal()
    row = manifest["lines"][args.out.name]
    out = args.out.resolve()
    assert (args.step, args.key, out) == (row["step"], row["key"], ROOT / row["out"])
    assert not out.exists()
    rails()
    for label in row["controls"]:
        assert read(ROOT / manifest["lines"][label]["out"] / "exit.json")["exit"] == 0
    if args.step == "cost":
        assert manifest["selected_g6"] == "timing"
    timed = args.step in ("speed", "cost")
    if timed:
        quiet_prep = read(ART / "quiet" / f"{out.name}.json")
        start = seat_snapshot()
        start_clock = clocks()
    out.mkdir(parents=True, exist_ok=False)
    exits = []
    status = 2
    try:
        for build, role in row["runs"]:
            rc = child(args, build, role, row, out)
            exits.append(rc)
            if rc not in (0, 1) or (rc and args.step != "mutant"):
                break
        status = judge(args, manifest, row, out, exits)
    finally:
        timing = {}
        if timed:
            timing = dict(start=start, end=seat_snapshot(), quiet_prep=quiet_prep,
                          quiet=not start["seats"] and not start["units"] and start["load1"] <= 4,
                          clocks_before=start_clock, clocks_after=clocks())
        put(out / "exit.json", dict(line=out.name, step=args.step, key=args.key, arms=row["runs"],
                                   exit=status, worker_exits=exits, **timing))
    return status


if __name__ == "__main__":
    sys.exit(main())
