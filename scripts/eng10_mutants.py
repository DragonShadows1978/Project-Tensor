"""Instrument disposable ENG10 source trees."""
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec

# Mutation testing (1978), ENG9-B L41 (2026). ENG10 kernel arguments and reached-line markers.
DEVICE = {"mE1": "bulk_copy", "mE2": "bulk_swap", "mE3": "bulk_stats", "mE4": "minus_inf"}
APPEND = {"mA1": "packed_append", "mA2": "pitched_and_session", "mA3": "compact_refusal"}
HELPER = r'''
#ifndef ENG10_MUTANTS
#error ENG10_MUTANTS required
#endif
inline bool eng10_active(const char* id){
 const char* value=std::getenv("ENG10_MUTANT");
 if(!value || std::strcmp(value,id)!=0)return false;
 std::fprintf(stderr,"ENG10_MUTANT_LINE %s\n",id);
 return true;
}
inline int eng10_site(const char* id){
 return eng10_active(id)?1:eng10_active("mE4")?4:0;
}
'''


def once(text, old, new):
    ec.require(text.count(old) == 1, f"non-unique anchor {old}")
    return text.replace(old, new)


def change_launches(text, kernel, mid, expected):
    i = text.index(" " + kernel + "(const float* qr,")
    j = text.index("){", i)
    text = text[:j] + ",int eng10_mode" + text[j:]
    pattern = r"(" + kernel + r"<[^\n]+?<<<grid,128>>>\([^;]+?)\);"
    value, count = re.subn(pattern, lambda m: m[1] + ',eng10_site("' + mid + '"));', text)
    ec.require(count == expected, f"{kernel} launches {count} != {expected}")
    return value


def instrument(source):
    ec.require(source.resolve().is_relative_to(ec.TMP), "mutants require scratch")
    changes = []
    for rel in ec.PRODUCT[:3]:
        path = source / rel
        old = ec.sha(path)
        ec.require(old == ec.sha(ec.ROOT / rel), "wrong mutant input")
        text = path.read_text()
        if path.name == "packed_launcher.cuh":
            marker = "void apa_spq1_pack("
            text = once(text, marker, HELPER + marker)
            i = text.index("){", text.index(marker)) + 2
            text = text[:i] + '''
 const bool early=eng10_active("mA3");
 if(early){codes.mark_modified();sc.mark_modified();}''' + text[i:]
            text = once(text, " codes.mark_modified();\n sc.mark_modified();",
                        ' if(!early && !eng10_active("mA1")){codes.mark_modified();sc.mark_modified();}')
            text = once(text, " if(N){\n   codes.mark_modified();",
                        ' if(N && !eng10_active("mA2")){\n   codes.mark_modified();')
        else:
            eb3 = path.name == "eb3.cuh"
            if eb3:
                text = change_launches(text, "bulk_copy", "mE1", 2)
                text = change_launches(text, "bulk_swap", "mE2", 6)
            else:
                text = change_launches(text, "bulk_stats", "mE3", 3)
            for n in (["n"] if eb3 else []) + ["n0", "n1"]:
                guard = f"isfinite({n})?{n}:__int_as_float(0x7fc00000)"
                text = once(text, guard, f"eng10_mode==1?{n}:eng10_mode==4?({n}==INFINITY?__int_as_float(0x7fc00000):{n}):({guard})")
        path.write_text(text)
        changes.append(dict(file=rel, before=old, after=ec.sha(path),
                            lines={j: line.strip() for j, line in enumerate(text.splitlines(), 1)
                                   if "eng10_" in line or "ENG10_" in line}))
    return changes


def size_only(root):
    ec.require(root.resolve().is_relative_to(ec.TMP), "mC2 requires scratch")
    root.mkdir(parents=True)
    src = ec.ROOT / ec.D_FILES[2]
    dst = root / src.name
    line = 'files[os.path.relpath(path, target)] = [path.stat().st_size, digest.hexdigest()]'
    dst.write_text(once(src.read_text(), line,
                        'print("ENG10_MUTANT_LINE mC2", file=sys.stderr)\n'
                        '                files[os.path.relpath(path, target)] = [path.stat().st_size]'))
    return dst
