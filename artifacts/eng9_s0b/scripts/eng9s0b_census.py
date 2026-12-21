"""ENG9 S0-B caller census (L90): per live or changed item, grep hits in this worktree (roles product / test / harness)
and in the three consumer roots (role consumer), with a count per role. Writes the JSON named by argv[1].

Search tool: rg (honours .gitignore and .git/info/exclude); worktree and fork folders inside consumer roots are skipped
by glob. Every rg exit code is recorded (0 hits, 1 none, other = error).
"""
import json
import subprocess
import sys

W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y"
ROOTS = {"Project-Voice": "/mnt/ForgeRealm/Project-Voice", "GRAPA-Native-LLM": "/mnt/ForgeRealm/GRAPA-Native-LLM",
         "GraftRepository": "/mnt/ForgeRealm/GraftRepository"}
ITEMS = {
    "item10_int4_dequant_callers": r"\bint4_dequant\b",
    "item13_gemm_apa_callers": r"apa_gemm_selective_(attention|debug)",
    "item14_sp_prefill_decode": r"apa_selective_attention_sp\b|quantize_sp2_keys|packed_prefill\b",
    "item16_tc_signal_import": r"^\s*(import tc_signal|from tc_signal)",
    "item11_pitched_or_session": r"ApaDecodeSession|apa_eb[34]_pitched|append_pitched",
    "item12_eb3_eb4_entries": r"\bapa_eb[34](_pitched)?\s*\(|apa_eb[34]_run|_spo2\._session_",
}


def role(path):
    p = path[len(W) + 1:] if path.startswith(W) else path
    if p.startswith(("tensor_cuda/tensor_cuda/", "tc_signal/tc_signal/", "tensor_cuda/src/", "tc_signal/src/")):
        return "product"
    if "/tests/" in "/" + p or p.startswith("tests/"):
        return "test"
    return "harness"


def rg(pattern, root, extra=()):
    skip = [] if root == W else ["-g", "!**/WorkTree/**", "-g", "!**/Fork/**"]
    cmd = ["rg", "-n", "--no-heading", "-e", pattern, "--type", "py", "--type", "cpp", *skip, "-g", "!**/artifacts/**",
           *extra, root]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return p.returncode, [l for l in p.stdout.splitlines() if l]


out = {"worktree": W, "consumer_roots": ROOTS, "items": {}}
for item, pat in ITEMS.items():
    rec = {"pattern": pat, "in_repo": {}, "consumers": {}}
    rc, lines = rg(pat, W, ("-g", "!orders/**", "-g", "!docs/**"))
    rec["in_repo_rg_rc"] = rc
    for l in lines:
        rec["in_repo"].setdefault(role(l.split(":", 1)[0]), []).append(l[:220])
    for name, root in ROOTS.items():
        rc, lines = rg(pat, root)
        rec["consumers"][name] = {"rg_rc": rc, "hits": [l[:220] for l in lines]}
    rec["role_counts"] = {**{r: len(v) for r, v in rec["in_repo"].items()},
                          "consumer": sum(len(v["hits"]) for v in rec["consumers"].values())}
    out["items"][item] = rec
with open(sys.argv[1], "w") as f:
    json.dump(out, f, indent=1)
for item, rec in out["items"].items():
    print(item, rec["role_counts"], {k: (v["rg_rc"], len(v["hits"])) for k, v in rec["consumers"].items()})
