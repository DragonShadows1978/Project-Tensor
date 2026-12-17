"""NARROW-F1 copy of NARROW-I1 G1 (line-map base literal HEAD -> 54cf01a82, Build B's source commit): classify a scan of the fixed tree by carrying NARROW S0's base census through a line map.

  python3 -B -P artifacts/narrowi1/narrowi1_census_after.py <repo> <fixed tensor_cuda tree> <fixed scan json>
      <base census json (G0's NARROW_CENSUS.json)> <out json>

Each fixed-tree site is mapped to its base line with difflib over `git show HEAD:<file>` (the base) and the fixed file,
then takes the base row of the same line, column and kind. A base row's class is carried unchanged, except a
defect_reachable row: it becomes guarded_upstream only when its NARROW-I1 refusal (REFUSALS, keyed by defect and
operand) is found above the site in the same function, before the function's output allocation; otherwise it stays
defect_reachable. A site with no base row is unclassified. G1 passes when every base DR row is now GU citing its
refusal, no DR or unclassified row remains, every other row keeps its base class, and the site sets correspond 1:1.
Prior art: difflib SequenceMatcher (Ratcliff/Obershelp, 1988) as in narrows0_lineage.py; CERT C INT31-C. No prior art
known to me for the carry rule.
"""
import difflib
import json
import os
import re
import subprocess
import sys

DR, GU, UC = "defect_reachable", "guarded_upstream", "unclassified"
I4, IN = 'check_int_value\\("int4_linear_fused", ', 'check_int_value\\("intn_linear_fused", '
MX = 'check_int_value\\(where, '
REFUSALS = {
    ("D1", "boundaries.numel()"): 'check_int_value\\("apa_quantize_gather", "boundaries\\.numel\\(\\)"',
    ("D2", "S"): 'check_int_value\\("apa_blend_softmax", "S = bulk\\.shape\\[-1\\]"',
    ("D3", "S"): 'check_int_value\\("apa_blend_softmax_sink", "S = bulk\\.shape\\[3\\]"',
    ("D4", "(K / group_size)"): I4 + '"G = K / group_size"',
    ("D5", "N"): I4 + '"N = packed\\.shape\\[0\\]"',
    ("D6", "M"): I4 + '"M \\(rows of x\\)"',
    ("D6", "N"): I4 + '"N = packed\\.shape\\[0\\]"',
    ("D6", "K"): I4 + '"K = x\\.shape\\[-1\\]"',
    ("D7", "N"): IN + '"N = packed\\.shape\\[0\\]"',
    ("D8", "M"): IN + '"M \\(rows of x\\)"',
    ("D8", "N"): IN + '"N = packed\\.shape\\[0\\]"',
    ("D8", "K"): IN + '"K = in_features"',
    ("D8", "bytes"): IN + '"bytes = ceil\\(in_features \\* bits / 8\\)"',
    ("D8", "G"): IN + '"G = in_features / group_size"',
    ("D9", "N"): MX + '"N \\(blocks\' output rows\\)"',
    ("D10", "M"): MX + '"M \\(rows of x\\)"',
    ("D10", "N"): MX + '"N \\(blocks\' output rows\\)"',
    ("D10", "K"): MX + '"K = 32 \\* G"',
    ("D10", "G"): MX + '"G \\(blocks\' group count\\)"',
    ("D11", None): 'check_int_arg\\("Tensor\\.sort", "t\\.shape\\[-1\\]"',
    ("D12", "Lq"): 'check_int_arg\\("[A-Za-z_]+", "Lq"',
    ("D12", "window"): 'check_int_arg\\("[A-Za-z_]+", "window"',
}
FUNC_START = re.compile(r"^(?:static |NDArray |Tensor |  m\.def\(|      \.def\()")


def lmap(a, b):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = {}
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            out[j + k + 1] = i + k + 1
    return out


def find_refusal(lines, site_line, pattern):
    rx = re.compile(pattern)
    for ln in range(site_line - 1, 0, -1):
        text = lines[ln - 1]
        if rx.search(text):
            for up in range(ln - 1, 0, -1):
                if re.search(r"\bNDArray out\(", lines[up - 1]):
                    return ln, text.strip(), False
                if FUNC_START.match(lines[up - 1]):
                    return ln, text.strip(), True
            return ln, text.strip(), False
        if FUNC_START.match(text):
            return None, None, None
    return None, None, None


def main():
    repo, tree, scanp, basep, outp = sys.argv[1:6]
    scan = json.load(open(scanp))["sites"]
    base = json.load(open(basep))
    by_key = {(r["id"], r["kind"]): r for r in base["rows"]}
    parent = os.path.dirname(os.path.abspath(tree))
    maps, texts = {}, {}
    for f in sorted({s["file"] for s in scan}):
        old = subprocess.run(["git", "-C", repo, "show", f"54cf01a82:{f}"], capture_output=True, text=True, check=True,
                             timeout=120).stdout.split("\n")
        new = open(os.path.join(parent, f), encoding="utf-8").read().split("\n")
        texts[f] = new
        maps[f] = lmap(old, new) if old != new else {i + 1: i + 1 for i in range(len(new))}
    rows, used = [], set()
    for s in scan:
        rel = s["file"][len("tensor_cuda/"):]
        bl = maps[s["file"]].get(s["line"])
        bid = f"{rel}:{bl}:{s['col']}" if bl else None
        b = by_key.get((bid, s["kind"])) if bid else None
        row = {"id_fixed": f"{rel}:{s['line']}:{s['col']}", "id_base": bid, "kind": s["kind"], "text": s["text"],
               "expression": s.get("operand") if s["kind"] == "explicit" else s["text"]}
        if b is None:
            row.update({"class": UC, "reason": "no base census row at the mapped line, column and kind"})
        else:
            used.add((bid, s["kind"]))
            row["base_class"] = b["class"]
            row["base_reason"] = b["reason"]
            if b["class"] != DR:
                row.update({"class": b["class"], "reason": "carried from the base census row " + bid})
            else:
                key = (b.get("defect"), None if b.get("defect") == "D11" else b["expression"])
                pat = REFUSALS.get(key)
                ln, txt, before_alloc = find_refusal(texts[s["file"]], s["line"], pat) if pat else (None, None, None)
                row["defect"] = b.get("defect")
                if ln and before_alloc:
                    row.update({"class": GU, "reason": f"NARROW-I1 refusal at {rel}:{ln} (`{txt}`) runs before this "
                                                       "site and before the entry's output allocation",
                                "narrowi1_refusal": f"{rel}:{ln}"})
                else:
                    row.update({"class": DR, "reason": "no NARROW-I1 refusal found above this site, or it follows "
                                                       "the output allocation", "searched": pat})
        rows.append(row)
    missing = sorted(k[0] for k in by_key if k not in used)
    counts = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    former = [r for r in rows if r.get("base_class") == DR]
    g1 = {"counts": counts, "base_counts": base["counts_per_class"], "n_sites_fixed": len(rows),
          "n_sites_base": len(base["rows"]), "base_rows_without_a_fixed_site": missing,
          "former_defect_reachable": {r["id_base"]: {"now": r["class"], "fixed_site": r["id_fixed"],
                                                       "citation": r.get("narrowi1_refusal")} for r in former},
          "former_dr_all_guarded": len(former) == 32 and all(r["class"] == GU for r in former),
          "new_dr_or_unclassified": [r["id_fixed"] for r in rows if r["class"] in (DR, UC)
                                     and r.get("base_class") != DR],
          "other_rows_class_changed": [r["id_fixed"] for r in rows if r.get("base_class") not in (None, DR)
                                       and r["class"] != r["base_class"]]}
    g1["verdict"] = "PASS" if (g1["former_dr_all_guarded"] and not g1["new_dr_or_unclassified"] and not missing
                               and not g1["other_rows_class_changed"] and len(rows) == len(base["rows"])
                               and counts.get(DR, 0) == 0 and counts.get(UC, 0) == 0) else "FAIL"
    json.dump({"tree": os.path.abspath(tree), "g1": g1, "rows": rows}, open(outp, "w"), indent=1)
    print(json.dumps(g1, indent=1)[:3000])


if __name__ == "__main__":
    main()
