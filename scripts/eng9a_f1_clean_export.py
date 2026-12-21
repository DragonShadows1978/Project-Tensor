"""ENG9A-F1 L189 clean-export run: artifacts/eng9a/a1/clean_export.py with Build F, this round's files and receipts."""
# Prior art: git archive exports and per-ID outcome comparison (this repo's ENG8 and ENG9-A receipts). No other prior art
# known to me.
import hashlib, io, json, os, shutil, subprocess, sys, tarfile
import xml.etree.ElementTree as ET
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
DST = "/tmp/eng9af1_clean_F"
FILES = ["tensor_cuda/tests/test_eng9a_autograd_state.py", "tensor_cuda/tests/test_eng9a_f1_snapshot.py",
         "tensor_cuda/tests/test_eng9a_f1_verdict_import.py", "tensor_cuda/tests/test_eng9a_verdict_import.py"]
PKGROOT = "/tmp/eng9af1_clean_pkg"
def git(*a): return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def junit(p):
    out = {}
    for c in ET.parse(p).getroot().iter("testcase"):
        tid = c.get("classname", "").replace(".", "/") + ".py::" + c.get("name", "")
        k = {x.tag for x in c}
        out[tid] = "failed" if "failure" in k else "error" if "error" in k else "skipped" if "skipped" in k else "passed"
    return out
def main():
    if os.path.exists(DST):
        raise SystemExit(f"REFUSED: {DST} exists")
    head = git("rev-parse", "HEAD").decode().strip()
    tarfile.open(fileobj=io.BytesIO(git("archive", head, "tensor_cuda", "tests", "scripts", "tc_signal", "pyproject.toml"))).extractall(DST, filter="data")
    status = git("status", "--porcelain").decode().splitlines()
    overlay = []
    for line in status:
        p = line[3:]
        if p.startswith(("tensor_cuda/src/", "tensor_cuda/include/", "tensor_cuda/tests/", "scripts/eng9a_")) and p.endswith((".py", ".cpp", ".h", ".cu", ".cuh", ".c")):
            os.makedirs(os.path.dirname(os.path.join(DST, p)), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, p), os.path.join(DST, p))
            overlay.append({"path": p, "status": line[:2], "sha256": sha(os.path.join(DST, p))})
    rec = json.load(open(os.path.join(ROOT, "artifacts/eng9a_f1/build/BUILD_F.json")))
    mod = os.path.join(ROOT, "tensor_cuda/build-eng9a-f1/F/module", SO)
    assert sha(mod) == rec["module_sha256"]
    shutil.copyfile(mod, os.path.join(DST, "tensor_cuda/tensor_cuda", SO))
    src_ok = all(sha(os.path.join(DST, k)) == v for k, v in rec["sources"].items())
    os.makedirs(PKGROOT)
    shutil.copytree(os.path.join(DST, "tensor_cuda/tensor_cuda"), os.path.join(PKGROOT, "tensor_cuda"))
    runs = {}
    for where, root, pkg in (("clean_export", DST, os.path.join(DST, "tensor_cuda")), ("worktree", ROOT, PKGROOT)):
        for lane, cvd in (("cpu99", "99"), ("cpuempty", "")):
            label = f"{where}_{lane}"
            j = f"/tmp/eng9af1_tmp/clean/junit_{label}.xml"
            os.makedirs("/tmp/eng9af1_tmp/clean", exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=cvd, PYTHONPATH=pkg, PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9af1_tmp/clean")
            p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", "--rootdir=" + root,
                                f"--basetemp=/tmp/eng9af1_pt/clean_{label}", "--junitxml=" + j, *[os.path.join(root, f) for f in FILES]],
                               cwd=root, env=env, capture_output=True, text=True, timeout=900)
            outs = junit(j) if os.path.exists(j) else {}
            cnt = {}
            for v in outs.values():
                cnt[v] = cnt.get(v, 0) + 1
            runs[label] = {"exit": p.returncode, "counts": cnt, "outcomes": outs, "tail": p.stdout[-800:]}
    diffs = {lane: {k: (runs[f"clean_export_{lane}"]["outcomes"].get(k), runs[f"worktree_{lane}"]["outcomes"].get(k))
                    for k in set(runs[f"clean_export_{lane}"]["outcomes"]) | set(runs[f"worktree_{lane}"]["outcomes"])
                    if runs[f"clean_export_{lane}"]["outcomes"].get(k) != runs[f"worktree_{lane}"]["outcomes"].get(k)}
             for lane in ("cpu99", "cpuempty")}
    nonpass = {l: {k: v for k, v in r["outcomes"].items() if v not in ("passed", "skipped")} for l, r in runs.items()}
    skips = {l: sorted(k for k, v in r["outcomes"].items() if v == "skipped") for l, r in runs.items()}
    out = {"head": head, "export": DST, "overlay": overlay, "module_sha256": rec["module_sha256"],
           "export_sources_equal_BUILD_F": src_ok, "files": FILES, "runs": runs, "differences": diffs,
           "not_passed_or_skipped": nonpass, "skipped_ids": skips,
           "inputs": {"tracked_beyond_test_files": "tensor_cuda/tests/support/eng8h_fakert.c (the stand-in source, tracked, "
                      "unchanged since f934e7061) and scripts/eng8h_gh0_lint.py (read by test_eng8h_host_guard.py's source "
                      "rows when present); both are in the archive",
                      "built": "Build F's module only",
                      "skip_when_absent": "tensor_cuda/tests/test_eng9a_autograd_state.py:271 and "
                      "test_eng9a_f1_snapshot.py:139 (stand-in fixtures skip without a hidden GPU, a C compiler or the "
                      "CUDA headers); test_eng9a_autograd_state.py:390 and test_eng9a_f1_snapshot.py:212 (GPU-lane rows "
                      "skip with the GPU hidden)"},
           "evaluator_source": open(os.path.abspath(__file__)).read()}
    ok = src_ok and not any(diffs.values()) and not any(nonpass.values()) and all(r["exit"] == 0 for r in runs.values())
    out["verdict"] = "PASS" if ok else "FAIL"
    json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a_f1/GF4_CLEAN_EXPORT.json"), "w"), indent=1)
    print(out["verdict"], {l: r["counts"] for l, r in runs.items()}, diffs, nonpass, len(overlay))


if __name__ == "__main__":
    main()
