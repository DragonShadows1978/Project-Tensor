"""Pin, stage or lease registered ENG7 lines from the worktree root."""
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/eng7"
R = ART / "r3"
DEVICE = R / "device"
SEALED = ART / "witness"
TMP = Path("/tmp/eng7_scratch")
ARMS = ("B", "P", "M01", "M02", "M03", "M04", "M05")
WITNESS = "ed92f9740710aa91d7cde2bae88ddfabb55e054125b992457d1f946939942863"
REGISTRY = "252568ac991534a084ddf4c23e429fc59d22ec857754ddded91b89f967d09be9"
DTYPES = ("float32", "bfloat16", "float16")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def receipt(arm):
    return json.loads((R / f"BUILD_{arm}.json").read_text())


def bind():
    if sha(SEALED / "px1_lines.py") != REGISTRY or sha(SEALED / "px1_witness.py") != WITNESS:
        raise ValueError("sealed PX1 copy drift")
    copies = {}
    for arm in ARMS:
        rec = receipt(arm)
        export, module = Path(rec["export"]), Path(rec["module"])
        path = export / "scripts"
        old = (SEALED / "px1_lines.py").read_text()
        new = old.replace('PACKAGE = Path("/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda")',
                          f'PACKAGE = Path("{module.parent}")').replace(
                              'bd0070a47c0f86902317538e37ffcfbea746513b797388b7d668b45c98504740', rec["module_sha256"])
        assert new != old
        with (path / "px1_lines.py").open("x") as f:
            f.write(new)
        shutil.copyfile(SEALED / "px1_witness.py", path / "px1_witness.py")
        assert sha(path / "px1_witness.py") == WITNESS
        if arm in ("B", "P"):
            table = export / "artifacts/apa_sp2/e_q_table.json"
            source = export / "artifacts/_lead_copies/apa_sp2/e_q_table.json"
            if sha(source) != table.with_suffix(".sha256").read_text().split()[0]:
                raise ValueError("dense-public operand mismatch")
            shutil.copyfile(source, table)
            harness = TMP / "r3/harness"
            harness.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / "scripts/eng7_suite.py", harness / "eng7_gpu_suite.py")
            shutil.copyfile(R / f"BUILD_{arm}.json", harness / f"BUILD_{arm}.json")
        target = DEVICE / arm
        target.mkdir(parents=True)
        (export / "artifacts/px1").symlink_to(target, target_is_directory=True)
        copies[arm] = dict(package=str(module.parent), module_sha256=rec["module_sha256"],
                           root=str(export), artifact_dir=str(target), registry_sha256=sha(path / "px1_lines.py"),
                           witness_sha256=WITNESS,
                           diff="".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                            "sealed/px1_lines.py", "bound/px1_lines.py")))
    (R / "WITNESS_BINDINGS.json").write_text(json.dumps(copies, indent=2) + "\n")


def lines():
    px = load("eng7_sealed_lines", SEALED / "px1_lines.py")
    result = {}

    def add(name, kind, arms, operand, expected):
        result["eng7-" + name] = dict(kind=kind, arms=arms.split(), operand=operand, expected=expected)
    legacy = [k for k, (route, _) in px.LINES.items() if route in ("legacy", "legacy-sink")]
    for key, (route, _) in px.LINES.items():
        kind = "zero" if key in legacy else "gw"
        expected = ("ALL_SENTINEL_ZERO" if kind == "zero" else "CONTROL_DETECTED" if
                    route in ("positive", "flash-noncausal", "int4-noncausal") else "NO_CONTENT_DIFFERENCE")
        add(key, kind, "P", key, expected)
    for arm in ("B", "M01", "M02", "M03", "M04", "M05"):
        add(arm + "-positive_float32", "gw", arm, "positive_float32", "CONTROL_DETECTED")
    affected = dict(M01=["encoder-causal"], M02=["nonfinite", "quant-nonfinite", "gemm-nonfinite"],
                    M03=["bk4-nonfinite"], M04=["legacy", "legacy-sink"], M05=["queue", "queue-key"])
    for arm, routes in {"B": affected["M04"], **affected}.items():
        for key, (route, _) in px.LINES.items():
            if route in routes:
                add(arm + "-" + key, "gw", arm, key, "BLOCKER")
    for arm in ("B", "P", "M04"):
        for key in legacy:
            expected = {"B": "MEASURE_BASELINE", "P": "NO_CONTENT_DIFFERENCE", "M04": "MATCH_BASELINE_LEAK"}[arm]
            add(arm + "-mixed-" + key, "mixed", arm, key, expected)
    for route in ("sdpa", "eager-sdpa", "causal-softmax", "quant015", "quant100",
                  "bk4", "legacy", "legacy-sink", "gemm", "gemm-dense", "encoder-causal"):
        dtypes = px.ROUTES[route]
        for dtype in dtypes:
            key = route + "_" + dtype
            add("G2-" + key, "g2", "B P", key, "BITWISE_EQUAL")
            add("cost-" + key, "cost", "B P", key, "MEASURE")
    for route, dtypes in (("sdpa", DTYPES), ("bk4", ("bfloat16",))):
        for dtype in dtypes:
            key = route + "_" + dtype
            add("G2-signed-zero-" + key, "sign", "B P", key, "ONLY_SIGN_OF_EXACT_ZERO")
    for dtype in DTYPES:
        add("cost-finiteness-" + dtype, "scan", "B P", "sdpa_" + dtype, "MEASURE")
        add("A02-visible-and-IEEE-" + dtype, "visibility", "P", "sdpa_" + dtype, "PASS")
    for arm in ("B", "P"):
        add("G4-" + arm, "suite", arm, "production", "PER_ID_PARITY")
    return result


def check(arm):
    rec = receipt(arm)
    module = Path(rec["module"])
    bound = json.loads((R / "WITNESS_BINDINGS.json").read_text())[arm]
    folder = Path(rec["export"]) / "scripts"
    if (sha(module) != rec["module_sha256"] or sha(folder / "px1_lines.py") != bound["registry_sha256"]
            or sha(folder / "px1_witness.py") != WITNESS):
        raise RuntimeError("pre-lease module or witness pin mismatch: " + arm)
    for path, digest in rec["sources"].items():
        if sha(Path(rec["export"]) / path) != digest:
            raise RuntimeError("export source pin mismatch: " + path)
    if arm != "B" and sha(R / (arm + ".patch")) != rec["patch_sha256"]:
        raise RuntimeError("patch pin mismatch")
    return rec


def command(line):
    return ["forge-gpu-run", "--min", "30", "--max", "540", "--label", line, "--",
            "timeout", "500", "nice", "-n", "19", "python3", "-B", "-P", str(ROOT / "scripts/eng7_step.py"), line]


def launch(line, desc):
    if Path.cwd() != ROOT or not line.startswith("eng7-"):
        raise RuntimeError("wrong line or cwd")
    for arm in desc["arms"]:
        check(arm)
    while shutil.disk_usage(ROOT).free < 20 * 10**9:
        if shutil.disk_usage(TMP).free < 20 * 10**9:
            raise RuntimeError("staged /tmp floor")
        import time
        time.sleep(10)
    if shutil.disk_usage(TMP).free < 20 * 10**9:
        raise RuntimeError("staged /tmp floor")
    env = os.environ.copy()
    env.update(TMPDIR=str(TMP), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", TC_APA_SP="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONNOUSERSITE", None)
    return subprocess.run(command(line), env=env).returncode


def stage():
    required = {"FORGE_GPU_DRY_RUN": "1", "FORGE_GPU_RUN_LOG": str(TMP / "forge.log"), "CUDA_VISIBLE_DEVICES": ""}
    if any(os.environ.get(k) != v for k, v in required.items()):
        raise RuntimeError("registered dry environment required")
    rows = []
    for line, desc in lines().items():
        entry = ["timeout", "570", "nice", "-n", "19", "python3", "-B", "-P", "scripts/eng7_lines.py", "run", line]
        p = subprocess.run(entry, capture_output=True, text=True)
        rows.append(dict(line=line, **desc, command=shlex.join(entry), leased_command=shlex.join(command(line)),
                         dry_run_exit=p.returncode, stdout=p.stdout, stderr=p.stderr))
    evidence = {arm: receipt(arm) for arm in ARMS}
    with (R / "GPU_LINES.json").open("x") as f:
        json.dump(dict(cwd=str(ROOT), env=required, builds=evidence, lines=rows), f, indent=2)
    print(len(rows), "lines;", sum(r["dry_run_exit"] == 78 for r in rows), "dry exit 78")
    return int(any(r["dry_run_exit"] != 78 for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["bind", "stage", "run"])
    parser.add_argument("line", nargs="?")
    args = parser.parse_args()
    if args.action == "bind":
        bind()
    elif args.action == "stage":
        sys.exit(stage())
    else:
        sys.exit(launch(args.line, lines()[args.line]))
