"""ENG9-M1 M7: staged-line summary, write audit and publication screen -> GPU_LINES.json proofs, M7_WRITE_AUDIT.json."""
# Prior art: none known to me.
import datetime
import hashlib
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
M = os.path.join(ROOT, "artifacts/eng9m1")
ALLOWED = ("scripts/eng9m1_", "artifacts/eng9m1/", "logs/eng9m1_", "tensor_cuda/build-eng9m1/")
HOME = re.compile(rb"/ho" + rb"me/\w+")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, check=True).stdout


def main():
    p = os.path.join(M, "GPU_LINES.json")
    d = json.load(open(p))
    lease = json.load(open(os.path.join(M, "LEASE_SIDE.json")))["rows"]
    dry = {n: json.load(open(os.path.join(M, "gpu_dry", n + ".json"))) for n in d["lines"]}
    d["proofs"] = {n: {"dry_run_exit": dry[n]["exit"], "budget_ge_min": dry[n]["budget_ge_min"], "dry_run_command_equals_line": dry[n]["command"] == l["command"],
                       "lease_side_exit": lease[n]["exit"], "lease_side_result_json": lease[n]["result_json_present"],
                       "lease_side_argv_equals_line": lease[n]["sealed_argv"] == l["command"].split(" -- ", 1)[1]} for n, l in d["lines"].items()}
    d["proof_files"] = ["artifacts/eng9m1/gpu_dry/<line>.json", "artifacts/eng9m1/LEASE_SIDE.json", "artifacts/eng9m1/HOST_PROOF.json",
                        "artifacts/eng9m1/HOST_PROOF_VERDICT.json", "artifacts/eng9m1/VERDICT_FIXTURES.json"]
    json.dump(d, open(p, "w"), indent=1)
    staged = all(v["dry_run_exit"] == 78 and v["budget_ge_min"] and v["dry_run_command_equals_line"] and v["lease_side_exit"] == 0 and
                 v["lease_side_result_json"] and v["lease_side_argv_equals_line"] for v in d["proofs"].values()) and len(d["proofs"]) == 16
    out = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "HEAD": git("rev-parse", "HEAD").strip(),
           "tracked_changes": git("status", "--porcelain", "--untracked-files=no").splitlines(), "staged_lines_proven": staged}
    before = set(open("/tmp/eng9m1s_status_ignored_before.txt").read().splitlines())
    after = set(git("status", "--porcelain", "-uall", "--ignored").splitlines())
    new = sorted(after - before)
    out["new_status_rows"] = len(new)
    out["new_rows_outside_the_writable_set"] = [r for r in new if not r[3:].startswith(ALLOWED)]
    out["status_rows_gone"] = sorted(before - after)
    files = []
    for top in ("scripts", "artifacts/eng9m1", "logs"):
        for dd, ds, ns in os.walk(os.path.join(ROOT, top)):
            for n in ns:
                rel = os.path.relpath(os.path.join(dd, n), ROOT)
                if rel.startswith(ALLOWED) and not rel.endswith("M7_WRITE_AUDIT.json"):
                    b = open(os.path.join(ROOT, rel), "rb").read()
                    files.append({"path": rel, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "home_path_count": len(HOME.findall(b))})
    out["files"] = sorted(files, key=lambda f: f["path"])
    out["home_path_files"] = [f["path"] for f in out["files"] if f["home_path_count"]]
    out["build_tree"] = "tensor_cuda/build-eng9m1/P (not listed per file)"
    out["verdict"] = "PASS" if staged and not out["tracked_changes"] and not out["new_rows_outside_the_writable_set"] and not out["status_rows_gone"] else "FAIL"
    json.dump(out, open(os.path.join(M, "M7_WRITE_AUDIT.json"), "w"), indent=1)
    print(out["verdict"], "staged", staged, "new rows", len(new), "outside", out["new_rows_outside_the_writable_set"][:20], "gone", out["status_rows_gone"][:5],
          "files", len(files), "bytes", sum(f["bytes"] for f in files))
    for f in out["files"]:
        print(f["bytes"], f["path"], "HOME" if f["home_path_count"] else "")


if __name__ == "__main__":
    main()
