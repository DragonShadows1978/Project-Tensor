"""Inventory static caller references and the registered gate operands."""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "artifacts/eng7/r3"
NAMES = """TransformerEncoderLayer self_attn MultiheadAttention scaled_dot_product_attention
apa_quant_attention _causal_pv masked_nonfinite_keys _masked_nonfinite_keys nonfinite_keys causal_softmax causal_pv causal_pv_typed select_values mark_nonfinite_keys
apa_selective_train apa_selective_fwd_train_variant apa_selective_fwd_bk4 bp_kernel_4_diagnostic
bp_kernel_4_set_variant bk4::forward apa_blend_softmax apa_blend_softmax_sink
apa_blend_softmax_kernel2 apa_blend_softmax_sink_kernel apa_gemm_selective_attention
apa_gemm_selective_attention_cached scale_stats_count compact_row_keys count_refinements
compact_pairs_bounded gather_selected_bf16 scatter_refined refine_pairs""".split()
PAT = r"\b(?:" + "|".join(map(re.escape, sorted(NAMES, key=len, reverse=True))) + r")\b"
MATCH = re.compile(PAT)
EXT = (".py", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp")
CONSUMERS = [Path("/mnt/ForgeRealm/Project-Voice/engine"), Path("/mnt/ForgeRealm/GRAPA-Native-LLM"),
             Path("/mnt/ForgeRealm/GraftRepository")]


def role(p):
    if "artifacts" in p.parts:
        return "archived"
    if "tests" in p.parts or p.name.startswith("test_"):
        return "test"
    if "scripts" in p.parts or "bench" in p.parts or p.suffix == ".sh":
        return "script"
    return "product_or_library"


def search(root):
    query = ["rg", "--json", "--only-matching", "-g", "!**/build-eng7/**", "-g", "*.{py,c,cc,cpp,cu,cuh,h,hpp}",
             "-e", PAT, "."]
    p = subprocess.run(query, cwd=root, capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise RuntimeError(p.stderr)
    rows = []
    for line in p.stdout.splitlines():
        obj = json.loads(line)
        if obj["type"] == "match":
            d = obj["data"]
            path = Path(d["path"]["text"])
            rows.append([str(path), d["line_number"], role(path),
                         sorted({a["match"]["text"] for a in d["submatches"]})])
    return sorted(rows)


def production():
    rows = []
    with subprocess.Popen(["git", "--no-optional-locks", "archive", "7a21f68e"], cwd=ROOT,
                          stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for entry in tf:
                if entry.isfile() and entry.name.endswith(EXT):
                    path = Path(entry.name)
                    with tf.extractfile(entry) as f:
                        for i, text in enumerate(f, 1):
                            hits = sorted(set(MATCH.findall(text.decode("utf-8", errors="replace"))))
                            if hits:
                                rows.append([entry.name, i, role(path), hits])
        if proc.wait():
            raise RuntimeError("production archive")
    return sorted(rows)


# PX1 (2026) supplied the route census. ENG7 records static references and per-ID gate coverage.
def main():
    groups = {"worktree": search(ROOT), **{str(p): search(p) for p in CONSUMERS}, "production_7a21f68e": production()}
    result = dict(fields=["file", "line", "role", "symbols"], roots={k:len(v) for k,v in groups.items()},
                  coverage="Textual references include declarations, imports, strings, aliases at binding, comments "
                           "and calls. Dynamic dispatch is qualified by the PX1 trace. Consumer roots searched by rg.",
                  roles={k: Counter(row[2] for row in rows) for k, rows in groups.items()}, caller_refs=groups)
    (R / "CALLERS.json").write_text(json.dumps(result, separators=(",",":")) + "\n")
    a02 = {"scaled_dot_product_attention", "apa_quant_attention", "_causal_pv", "_masked_nonfinite_keys",
           "masked_nonfinite_keys", "nonfinite_keys", "mark_nonfinite_keys"}
    with (R / "A02_CALLERS.tsv").open("w") as f:
        f.write("root\trole\tfile:line\tsymbols\n")
        for root, rows in groups.items():
            for file, line, category, names in rows:
                hits = sorted(a02.intersection(names))
                if hits:
                    f.write(f"{root}\t{category}\t{file}:{line}\t{','.join(hits)}\n")
    run = json.loads((R / "GPU_LINES.json").read_text())
    ids = json.loads((R / "G4_P_CPU.json").read_text())["ids"]
    coverage = dict(G1=json.loads((R / "G1_P.json").read_text())["ids"], G4_cpu_ids=sorted(ids),
                    G4_collection_errors=json.loads((R / "G4_CPU_COMPARE.json").read_text())["collection_failures"],
                    staged={r["line"]:dict(kind=r["kind"],arms=r["arms"],operand=r["operand"],
                                           dry_run_exit=r["dry_run_exit"]) for r in run["lines"]},
                    by_kind=Counter(r["kind"] for r in run["lines"]))
    (R / "GATE_COVERAGE.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(result["roots"])


if __name__ == "__main__":
    main()
