"""ENG6-F3 census delta: GCC's UBSan sites in EF4 against NARROW_CENSUS_F3's EF3 rows.

  python3 -B -P scripts/eng6_census_delta_f3.py <ubsanops EF4 json> <NARROW_CENSUS_F3.json> <EF3 src> <EF4 src> <out>

Each EF4 site (scanned files) is mapped to its EF3 line (difflib over the two files). A site on an unchanged line
carries that line's F3 class; a defect class there means the fix missed it. A site on a changed or new line is listed
for a class of its own.

Prior art: no prior art known to me.
"""
import difflib
import json
import os
import sys


def main():
    ops, cen, e3, e4, out = sys.argv[1:6]
    ops = json.load(open(ops))
    cls = {}
    for r in json.load(open(cen))["rows"]:
        if r["pattern"] in ("ceiling", "product"):
            f, ln = r["site"].split("src/")[1].split(":")
            cls.setdefault((f, int(ln)), set()).add(r["class"])
    maps = {}
    rows = []
    for s in ops["sites"]:
        if not s["in_scanned_files"]:
            continue
        f = s["file"].split("src/", 1)[1]
        if f not in maps:
            a = open(os.path.join(e3, f)).read().split("\n")
            b = open(os.path.join(e4, f)).read().split("\n")
            m = {}
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
                if tag == "equal":
                    for k in range(i2 - i1):
                        m[j1 + k + 1] = i1 + k + 1
            maps[f] = m
        o = maps[f].get(s["line"])
        rows.append({"ef4_site": f"{f}:{s['line']}:{s['col']}:{s['op']}", "pattern": s["pattern"], "width": s["width"],
                     "ef3_line": o, "ef3_classes": sorted(cls.get((f, o), [])) if o else None,
                     "operands": s["operands"], "text": s["text"]})
    new = [r for r in rows if r["ef3_line"] is None]
    carried_defect = [r for r in rows if r["ef3_classes"] and "defect" in r["ef3_classes"]]
    json.dump({"n_ef4_sites_scanned": len(rows), "changed_or_new_line_sites": new,
               "unchanged_line_sites_with_an_ef3_defect_class": carried_defect, "rows": rows}, open(out, "w"), indent=1)
    print("EF4 sites", len(rows), "on changed/new lines", len(new), "on unchanged EF3 defect lines", len(carried_defect))
    for r in new + carried_defect:
        print(" ", r["ef4_site"], r["width"], r["ef3_classes"], r["operands"][:2], "|", r["text"][:110])


if __name__ == "__main__":
    main()
