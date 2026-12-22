"""ENG9B-REV2 runner for REV1's probes (probe_tcs_exit.py and probe_p4_all.py) against scratch copies of SE and SF.

Prior art: CUDA 12.6 Runtime error-slot semantics; CPython atexit; ENG8-A LD_PRELOAD stand-in (this repo).
No other prior art known to me.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b"
SCR = "/tmp/eng9brev2_scratch"
REV1_PROBES = f"{ROOT}/artifacts/eng9b_rev1/probes"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def adapt_probe(src_text, tcs_pkg):
    # Adapt ONLY the package/scratch/fakert/tests paths to point to /tmp/eng9brev2_scratch copies.
    text = src_text
    text = text.replace(
        f'"{ROOT}/tc_signal/build-eng9b/SE/pkg"',
        json.dumps(tcs_pkg),
    )
    text = text.replace(
        'f"{ROOT}/tc_signal/build-eng9b/SE/pkg"',
        json.dumps(tcs_pkg),
    )
    text = text.replace(
        f'"{ROOT}/tensor_cuda/build-eng9b/E/pkg"',
        json.dumps(f"{SCR}/pkgs/E/pkg"),
    )
    text = text.replace(
        'f"{ROOT}/tensor_cuda/build-eng9b/E/pkg"',
        json.dumps(f"{SCR}/pkgs/E/pkg"),
    )
    text = text.replace(
        'f"{ROOT}/tensor_cuda/tests"',
        json.dumps(f"{SCR}/tests_support"),
    )
    text = text.replace(
        '"/tmp/eng9brev1_scratch/eng8_fakert.so"',
        json.dumps(f"{SCR}/eng8_fakert.so"),
    )
    text = text.replace(
        '"/tmp/eng9brev1_scratch"',
        json.dumps(SCR),
    )
    return text


def main():
    arm = sys.argv[1]  # "SE" or "SF"
    tcs_pkg = f"{SCR}/pkgs/{arm}/pkg"
    results = {"arm": arm, "tcs_pkg": tcs_pkg}
    for name in ("probe_tcs_exit.py", "probe_p4_all.py"):
        orig = f"{REV1_PROBES}/{name}"
        with open(orig, "r", encoding="utf-8") as f:
            src = f.read()
        adapted = adapt_probe(src, tcs_pkg)
        out_py = f"{SCR}/{arm}_{name}"
        with open(out_py, "w", encoding="utf-8") as f:
            f.write(adapted)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="99",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=SCR,
        )
        r = subprocess.run(
            [sys.executable, "-B", "-P", out_py],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert r.returncode == 0, (out_py, r.returncode, r.stderr)
        results[name] = {
            "rc": r.returncode,
            "orig_sha256": sha256_file(orig),
            "adapted_path": out_py,
            "data": json.loads(r.stdout),
        }
    out_json = f"{SCR}/rev1_probes_{arm}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"WROTE {out_json}")


if __name__ == "__main__":
    main()
