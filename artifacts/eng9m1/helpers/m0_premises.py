"""ENG9-M1 M0: premises, ownership map and reuse proofs -> artifacts/eng9m1/M0_PREMISES.json."""
# Prior art: none known to me (git object comparison).
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EB = os.path.join(os.path.dirname(ROOT), "tensor_fork_apa_wt_eng9b")
BASE, MAIN = "a587cbb98", "6f23891f7"
TIPS = {"eng9c": "66a3fc54e", "eng9a": "fe81934e0", "eng9b": "bbb556f72"}
T = "tensor_cuda/tests/"
MAP = {"A+C": [T + n for n in ("test_eng8h_host_guard.py", "test_eng9a_autograd_state.py", "test_eng9a_f1_snapshot.py",
                               "test_eng9a_f1_verdict_import.py", "test_eng9a_verdict_import.py",
                               "test_eng9c_saved_revision.py", "test_eng9c_verdict_import.py")],
       "B": ["tc_signal/tests/test_eng9b_exit.py", "tc_signal/tests/test_eng9b_f1_exit.py"] +
            [T + n for n in ("int4_cases.py", "int4_reference.py", "test_apa_sp4g_a3.py", "test_apa_sp4g_a4.py",
                             "test_apa_sp4g_a5.py", "test_apa_sp4g_a6.py", "test_eng9b_f1_verdict_import.py",
                             "test_eng9b_row0.py", "test_eng9b_verdict_import.py", "test_int4_linear.py",
                             "test_int4_reference_cpu.py")]}
ENGINE = ["tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda", "tensor_cuda/CMakeLists.txt"]
TCS = ["tc_signal/include", "tc_signal/src", "tc_signal/tc_signal", "tc_signal/CMakeLists.txt", "tc_signal/build.sh"]
PROOFS = {"E engine sources: c89d32bf4 = bbb556f72": ["c89d32bf4", "bbb556f72", *ENGINE],
          "SF sources: d95500a93 = a587cbb98": ["d95500a93", "a587cbb98", *TCS],
          "D engine sources: 3d22ee1fe = 66a3fc54e": ["3d22ee1fe", "66a3fc54e", *ENGINE],
          "SF sources: bbb556f72 = a587cbb98": ["bbb556f72", "a587cbb98", *TCS]}
UNCHANGED = {"A+C records after 66a3fc54e": ["66a3fc54e", BASE] + ["artifacts/" + d for d in ("eng9a", "eng9a_f1", "eng9c", "eng9c_f1")],
             "B records after bbb556f72": ["bbb556f72", BASE, "artifacts/eng9b", "artifacts/eng9b_f1"]}
TC_SO, TS_SO = (f"_{n}.cpython-312-x86_64-linux-gnu.so" for n in ("tensor_cuda", "tc_signal"))
MODS = {"E": ("artifacts/eng9b/build/BUILD_E.json", f"{EB}/tensor_cuda/build-eng9b/E/pkg/tensor_cuda/{TC_SO}"),
        "SF": ("artifacts/eng9b_f1/build/BUILD_SF.json", f"{EB}/tc_signal/build-eng9b-f1/SF/pkg/tc_signal/{TS_SO}"),
        "D": ("artifacts/eng9c_f1/build/BUILD_D.json", f"{ROOT}/tensor_cuda/build-eng9c-f1/D/module/{TC_SO}"),
        "B": ("artifacts/eng9c/build/BUILD_B.json", f"{ROOT}/tensor_cuda/build-eng9c/B/module/{TC_SO}"),
        "TCSIG": ("artifacts/eng9c/build/BUILD_TCSIG.json", f"{ROOT}/tensor_cuda/build-eng9c/tcsig/module/{TS_SO}")}


def git(*a):
    p = subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def blob(c, p):
    rc, out = git("rev-parse", "--verify", "-q", f"{c}:{p}")
    return out if rc == 0 else None


def main():
    r = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "checks": {}}
    ck = r["checks"]
    r["HEAD"], r["assembly"] = git("rev-parse", "HEAD")[1], git("rev-parse", BASE)[1]
    r["branch"] = git("rev-parse", "--abbrev-ref", "HEAD")[1]
    r["log"] = git("log", "--format=%H %s", f"{BASE}..HEAD")[1].splitlines()
    ck["assembly is an ancestor of HEAD"] = git("merge-base", "--is-ancestor", BASE, "HEAD")[0] == 0
    ck["only orders differ from the assembly"] = git("diff", "--quiet", BASE, "HEAD", "--", ":!orders")[0] == 0
    ck["the order file is committed at HEAD"] = blob("HEAD", "orders/ENG9_MERGE_CHECK_M1.md") is not None
    r["tracked_status"] = git("status", "--porcelain", "--untracked-files=no")[1].splitlines()
    ck["no tracked change"] = not r["tracked_status"]
    r["order_sha256"] = hashlib.sha256(open(os.path.join(ROOT, "orders/ENG9_MERGE_CHECK_M1.md"), "rb").read()).hexdigest()
    ck["production main is an ancestor of each lane"] = all(git("merge-base", "--is-ancestor", MAIN, t)[0] == 0 for t in TIPS.values())
    prod = subprocess.run(["git", "-C", "/mnt/ForgeRealm/Project-Tensor", "rev-parse", "main"], capture_output=True, text=True).stdout.strip()
    r["production_main"] = prod
    ck["production main has not moved"] = prod == git("rev-parse", MAIN)[1]
    files = git("diff", "--name-only", MAIN, BASE, "--", "tensor_cuda/tests", "tc_signal/tests", "tests")[1].splitlines()
    own = {}
    for p in files:
        b = blob(BASE, p)
        own[p] = {"assembly": b, **{n: blob(t, p) == b for n, t in TIPS.items()}, "main_blob": blob(MAIN, p)}
        own[p]["owner"] = "A+C" if own[p]["eng9c"] and not own[p]["eng9b"] else "B" if own[p]["eng9b"] and not own[p]["eng9c"] else "?"
    r["ownership"] = own
    r["n_changed_test_files"] = len(files)
    ck["ownership map equals the order's"] = {o: sorted(p for p in own if own[p]["owner"] == o) for o in ("A+C", "B")} == \
        {o: sorted(v) for o, v in MAP.items()} and len(files) == 20
    ck["eng9a files equal eng9a's tip too"] = all(own[p]["eng9a"] for p in own if "/test_eng9a_" in p)
    r["reuse_proofs"] = {k: {"command": "git diff --quiet " + " ".join(a[:2]) + " -- " + " ".join(a[2:]),
                             "exit": git("diff", "--quiet", *a[:2], "--", *a[2:])[0]} for k, a in PROOFS.items()}
    ck["reuse proofs exit 0"] = all(v["exit"] == 0 for v in r["reuse_proofs"].values())
    r["L167"] = {k: {"command": "git diff --name-only " + " ".join(a[:2]) + " -- " + " ".join(a[2:]),
                     "output": git("diff", "--name-only", *a[:2], "--", *a[2:])[1]} for k, a in UNCHANGED.items()}
    ck["L167 lane records unchanged"] = all(v["output"] == "" for v in r["L167"].values())
    r["modules"] = {}
    for n, (rec, so) in MODS.items():
        want = json.load(open(os.path.join(ROOT, rec)))["module_sha256"]
        got = hashlib.sha256(open(so, "rb").read()).hexdigest()
        r["modules"][n] = {"receipt": rec, "module": os.path.relpath(so, os.path.dirname(ROOT)), "want": want, "got": got, "equal": want == got}
    ck["module sha256 equal their build records"] = all(v["equal"] for v in r["modules"].values())
    r["verdict"] = "PASS" if all(ck.values()) else "FAIL"
    out = os.path.join(ROOT, "artifacts/eng9m1", sys.argv[1] if len(sys.argv) > 1 else "M0_PREMISES.json")
    with open(out, "x") as f:
        json.dump(r, f, indent=1)
    print(r["verdict"], json.dumps(ck, indent=1), r["HEAD"], r["assembly"], r["production_main"])
    print({n: v["got"] for n, v in r["modules"].items()})


if __name__ == "__main__":
    main()
