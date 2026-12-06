"""DS1PORT-T1 round 2 GPU lines: run test_apa_ds1_pitched.py on a pinned module, then judge the outcome."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TEST = "tensor_cuda/tests/test_apa_ds1_pitched.py"
TEST_SHA256 = "68c76a05a2fdbc28b21867bc0b9b8849e1b094940e18061353e31ba2e00d408e"
DRIVER = "scripts/tv1r2_suite.py"
DRIVER_SHA256 = "8844b04e2d6a2e095faa6c4317b2df7b0d174091a278fa1c625b3117975bc2ac"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
DS1 = Path("/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port")
MERGED_INIT = "dfc92989060935567861926293f967451a4aee54fff80f443cc5c7c3c0178e66"
DS1_INIT = "d3960af11be33a35229139b884175183082f3eb46b744bdd0060b082dafb2759"
APA_PACKED = "0577524ce09d4387cf6c34fc5f4e6e45cb832ef26bb1681b33613034d86ae0b7"
LINES = {
    "after": dict(package=ROOT / "tensor_cuda", module=ROOT / "tensor_cuda/build-ds1merge/products/packed" / SO,
                  sha256="4766cc2e54dac4f868d02edea584284c88bafc2ca02111bb7355205871de6d21", init=MERGED_INIT,
                  record=(ROOT / "artifacts/ds1merge/PRODUCTS.json", ("after", "engine", "sha256"))),
    **{f"md{n}": dict(package=DS1 / f"tensor_cuda/build-ds1port/MD{n}/export/tensor_cuda",
                      module=DS1 / f"tensor_cuda/build-ds1port/MD{n}/export/tensor_cuda/tensor_cuda" / SO,
                      sha256=sha, init=DS1_INIT,
                      record=(DS1 / f"artifacts/apa_ds1port_impl/BUILD_MD{n}.json", ("module_sha256",)))
       for n, sha in ((1, "09f8064d16281e89974ea6b456a1ef1838ea0052dc039826a1070836e905c9cf"),
                      (2, "73701b60cacff518c61be8b80a237b34da6b88ed79ff3bcf30407870ceeef362"),
                      (3, "94bb5ede7dbf6eda66d149a772b7731058001f30059bfeadc8516295eeea9aa5"),
                      (4, "55a37f1d831d491af5f2852e3c4d5ff2291971eebc1a0a35c8df4bab90e54dc0"),
                      (5, "3b3f090e4ae692d19741c5f08b53fab0cf3325d7fcf8de6c79c34fce75514bc0"))},
}
IDS = [f"{TEST}::test_pitched_matches_compact[{c}]" for c in ("w1-s65", "w1-s600", "distinct-full-chunk")] + \
      [f"{TEST}::test_pitched_append_refusal_preserves_buffers[{r}]"
       for r in ("valid_rows_omitted", "tq_false", "no_rows_positional")]
EB4 = ("EB4 partition bits differ", "EB4 row bits differ")
APPEND = ("append codes differ", "append scales differ", "append K prefix differs", "append K tail changed")
KILLS = {"md1": EB4, "md2": EB4, "md3": EB4, "md4": EB4, "md5": APPEND}


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def out_dir(line):
    return Path(os.environ.get("DS1T1R2_GPU_OUT", ROOT / "artifacts/ds1t1/r2/gpu")) / f"ds1t1-{line}"


def pins(line):
    spec = LINES[line]
    record = json.loads(spec["record"][0].read_text())
    for key in spec["record"][1]:
        record = record[key]
    package = spec["package"] / "tensor_cuda"
    checks = {
        "module": (sha(spec["module"]), spec["sha256"]),
        "record": (record, spec["sha256"]),
        "__init__.py": (sha(package / "__init__.py"), spec["init"]),
        "apa_packed.py": (sha(package / "apa_packed.py"), APA_PACKED),
        "test": (sha(ROOT / TEST), TEST_SHA256),
        "driver": (sha(ROOT / DRIVER), DRIVER_SHA256),
    }
    natives = sorted(p.name for p in package.glob("_tensor_cuda*"))
    checks["package natives"] = (natives, [SO] if spec["module"].parent == package else [])
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"refused: pins differ {bad}")
    return {k: v[0] for k, v in checks.items()}


def step(line):
    lease = subprocess.run(["forge-gpu-lease-check", "--require-held"], capture_output=True, text=True, timeout=15)
    if lease.returncode:
        raise SystemExit(f"refused: forge-gpu-lease-check --require-held rc={lease.returncode} {lease.stderr.strip()}")
    out = out_dir(line)
    out.mkdir(parents=True, exist_ok=False)
    spec = LINES[line]
    record = {"line": line, "lease_rc": lease.returncode, "pins": pins(line), "module": str(spec["module"]),
              "package": str(spec["package"]), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    paths = [str(spec["package"])] + ([] if spec["module"].parent == spec["package"] / "tensor_cuda"
                                      else [str(spec["module"].parent)])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "APA_P1F1_", "ENG6_"))}
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               TMPDIR=str(out))
    argv = [sys.executable, "-B", "-P", DRIVER, "--out", str(out / "outcomes.json"), "--basetemp",
            str(out / "basetemp"), TEST]
    record.update(argv=argv, pythonpath=env["PYTHONPATH"])
    (out / "step.json").write_text(json.dumps(record, indent=2) + "\n")
    with open(out / "pytest.log", "w") as log:
        rc = subprocess.run(argv, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    (out / "pytest.exit").write_text(f"{rc}\n")
    return rc


# Prior art: mutation analysis (DeMillo, Lipton and Sayward, "Hints on Test Data Selection", 1978) judges a
# test by whether it kills seeded faults; DS1PORT (2026) supplied the five stride and capacity mutants.
def judge(line):
    out = out_dir(line)
    r = json.loads((out / "outcomes.json").read_text())
    engine = str(Path(r.get("engine", "")).resolve())
    phases = {(p["id"], p["phase"]): p for p in r["phases"]}
    collected = sorted(r["collected"]) == sorted(IDS)
    verdict = {"line": line, "exit": r["exit"], "engine": engine, "engine_pinned": engine == str(LINES[line]["module"]),
               "collected_six": collected, "collection_outcomes": r["collection_outcomes"]}
    if line == "after":
        ok = all(phases.get((i, w), {}).get("outcome") == "passed" for i in IDS for w in ("setup", "call", "teardown"))
        verdict["all_passed"] = ok
        verdict["pass"] = ok and collected and r["exit"] == 0 and verdict["engine_pinned"] and not r["collection_outcomes"]
    else:
        failures = [p for p in r["phases"] if p["outcome"] == "failed"]
        verdict["failures"] = [{"id": p["id"], "phase": p["phase"], "reason": p["reason"]} for p in failures]
        verdict["kills"] = [p["id"] for p in failures if p["phase"] == "call" and "AssertionError" in p["detail"]
                            and any(m in p["reason"] for m in KILLS[line])]
        verdict["pass"] = bool(verdict["kills"]) and collected and verdict["engine_pinned"] \
            and not r["collection_outcomes"] and r["exit"] == 1
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["pass"] else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("step", "judge", "pins"))
    parser.add_argument("line", choices=sorted(LINES))
    args = parser.parse_args()
    if args.action == "pins":
        print(json.dumps({"line": args.line, "module": str(LINES[args.line]["module"]), **pins(args.line)}))
        return 0
    return step(args.line) if args.action == "step" else judge(args.line)


if __name__ == "__main__":
    raise SystemExit(main())
