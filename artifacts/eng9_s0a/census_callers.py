"""ENG9 S0-A caller census (grep only): in-place entries, grad-mode reads, .grad reads and threads, by root and role."""
# Prior art: no prior art known to me (grep census with ripgrep).
import json
import os
import re
import subprocess
import sys

OUT = sys.argv[1]
REPO = sys.argv[2]
RG = os.path.expanduser("~/.local/bin/rg")
ROOTS = {"repo": REPO, "Project-Voice": "/mnt/ForgeRealm/Project-Voice",
         "GRAPA-Native-LLM": "/mnt/ForgeRealm/GRAPA-Native-LLM", "GraftRepository": "/mnt/ForgeRealm/GraftRepository"}
IMPORT = re.compile(r"^\s*(?:import|from)\s+(?:tensor_cuda|tc_signal)\b|\b_tensor_cuda\b|importlib\.import_module\(['\"]tensor_cuda", re.M)
PATTERNS = {
    "inplace.fill_": r"\.fill_\(",
    "inplace.mark_modified": r"\bmark_modified\(",
    "inplace.write_rows": r"\bwrite_rows\(",
    "inplace.optimizer_step": r"\b(?:sgd|adam|rmsprop|lion|radam|adagrad)_step\(",
    "inplace.scale_": r"(?<![\w.])(?:_C\.|tc\.|tensor_cuda\.)?scale_\(",
    "inplace.axpy_": r"\baxpy_\(",
    "inplace.packed_append": r"\bpacked_append(?:_pitched)?\(",
    "inplace.session_append": r"\b_session_append\(",
    "inplace.dlpack_export": r"__dlpack__\(",
    "inplace.from_dlpack": r"\bfrom_dlpack\(|_from_dlpack_capsule\(",
    "inplace.data_ptr": r"\bdata_ptr\(",
    "gradmode.is_grad_enabled": r"\bis_grad_enabled\(",
    "gradmode.set_grad_enabled": r"\bset_grad_enabled\(",
    "gradmode.no_grad": r"\bno_grad\(",
    "graph.attach_vjp": r"\battach_vjp\(",
    "graph.checkpoint": r"\bcheckpoint\(",
    "graph.backward": r"\.backward\(",
    "grad.read": r"\.grad\b(?!_)",
    "grad.requires_grad_false": r"requires_grad\s*=\s*False|requires_grad=False",
    "threads": r"\bthreading\b|ThreadPoolExecutor|concurrent\.futures|\bThread\(",
}
SKIP_DIRS = ("/WorkTree/", "/Fork/", "/build", "/_deps/", "/.git/", "/node_modules/", "/site-packages/", "/DELETE_ME")


def role(root_name, path):
    rel = path.split(ROOTS[root_name], 1)[1].lstrip("/")
    base = os.path.basename(rel)
    if root_name == "repo":
        if rel.startswith(("tensor_cuda/tensor_cuda/", "tc_signal/tc_signal/")):
            return "product"
        if rel.startswith(("tensor_cuda/tests/", "tc_signal/tests/")):
            return "test"
        return "harness"
    if "/tests/" in "/" + rel or base.startswith("test_") or base.endswith("_test.py") or "conftest" in base:
        return "consumer-test"
    if rel.startswith(("artifacts/", "scripts/", "orders/", "scratch", "logs/", "eval_runs/", "reports/")) or \
            "/scripts/" in rel or "probe" in base or "bench" in base or "census" in base:
        return "consumer-harness"
    return "consumer-product"


report = {"roots": ROOTS, "patterns": PATTERNS, "skip_dirs": SKIP_DIRS, "rg": "$HOME/.local/bin/rg", "files": {},
          "counts": {},
          "rg_exit": {}}
for name, root in ROOTS.items():
    if not os.path.isdir(root):
        report["rg_exit"][name] = "root missing"
        continue
    pat = r"tensor_cuda|tc_signal" if name != "repo" else r"tensor_cuda|tc_signal|_C\.|tc\.|import"
    p = subprocess.run([RG, "-l", "-t", "py", pat, root], capture_output=True, text=True, timeout=600)
    report["rg_exit"][name] = p.returncode
    if p.returncode not in (0, 1):
        report["rg_exit"][name] = {"code": p.returncode, "stderr": p.stderr[-500:]}
        continue
    for path in sorted(p.stdout.split()):
        if any(s in "/" + path[len(root):].lstrip("/") for s in SKIP_DIRS):
            continue
        if name == "repo" and not path.startswith(os.path.join(root, "tensor_cuda")) and \
                not path.startswith(os.path.join(root, "tc_signal")) and \
                not path.startswith(os.path.join(root, "scripts")) and \
                not path.startswith(os.path.join(root, "artifacts")):
            continue
        try:
            text = open(path, errors="replace").read()
        except OSError:
            continue
        if not IMPORT.search(text) and not (name == "repo" and role(name, path) in ("product", "test")):
            continue
        hits = {}
        for i, line in enumerate(text.splitlines(), 1):
            for key, pat in PATTERNS.items():
                if re.search(pat, line):
                    hits.setdefault(key, []).append([i, line.strip()[:160]])
        if not hits:
            continue
        r = role(name, path)
        report["files"][path] = {"root": name, "role": r, "imports_torch": bool(re.search(r"^\s*(?:import|from)\s+torch\b",
                                                                                          text, re.M)), "hits": hits}
        for key, lst in hits.items():
            c = report["counts"].setdefault(key, {})
            c.setdefault(name, {}).setdefault(r, {"files": 0, "lines": 0})
            c[name][r]["files"] += 1
            c[name][r]["lines"] += len(lst)
json.dump(report, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in report.items() if k in ("rg_exit", "counts")}, indent=1))
