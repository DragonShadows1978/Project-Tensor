"""Lead check for F2's G-F2d: the r3 (F1) and r4 (F2) P modules' .rodata strings are equal once nvcc's build-keyed internal-linkage tags are normalized, and every host reference the seat's diff shows moved resolves to the same normalized string."""
import collections
import json
import re
import subprocess
import sys

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def"
SO = "tensor_cuda/build-ds1def/{}/P/export/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
DIFF = WT + "/artifacts/apa_ds1def_impl/f2/G-F2d-host.diff"


def norm(s):
    s = re.sub(r"[0-9a-f]{8}(?=_\d+_[a-z_0-9]+_cu_)", "HASH", s or "")
    return re.sub(r"(_cu_)[0-9a-f]{8}_\d+", r"\1TAG", s)


def rodata(p):
    out = subprocess.run(["objcopy", "-O", "binary", "--only-section=.rodata", p, "/dev/stdout"], capture_output=True).stdout
    return [s.decode("latin1") for s in re.findall(rb"[\x20-\x7e]{6,}", out)]


def elf(p):
    sym = int(re.search(r"^([0-9a-f]+) \S+ _ZTSPFviE$", subprocess.check_output(["nm", "-D", "--defined-only", p], text=True), re.M).group(1), 16)
    secs = []
    for line in subprocess.check_output(["readelf", "-SW", p], text=True).splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)", line)
        if m:
            secs.append((m.group(1), int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16)))
    return sym, secs, open(p, "rb").read()


def string_at(info, addr):
    sym, secs, data = info
    for name, vma, off, size in secs:
        if vma <= addr < vma + size:
            o = off + addr - vma
            return name, data[o:data.index(b"\0", o)].decode("latin1")
    return None, None


def main():
    a, b = (f"{WT}/{SO.format(r)}" for r in ("r3", "r4"))
    ra, rb = rodata(a), rodata(b)
    raw_diff = [(x, y) for x, y in zip(ra, rb) if x != y]
    text = open(DIFF).read()
    minus = [int(x, 16) for x in re.findall(r"^-.*<_ZTSPFviE@@Base\+0x([0-9a-f]+)>", text, re.M)]
    plus = [int(x, 16) for x in re.findall(r"^\+.*<_ZTSPFviE@@Base\+0x([0-9a-f]+)>", text, re.M)]
    ia, ib = elf(a), elf(b)
    pairs = []
    for x, y in zip(minus, plus):
        sa, ta = string_at(ia, ia[0] + x)
        sb, tb = string_at(ib, ib[0] + y)
        pairs.append(dict(section_a=sa, section_b=sb, a=ta, b=tb, same_normalized=ta is not None and norm(ta) == norm(tb)))
    result = dict(
        modules={"r3": a, "r4": b},
        rodata_strings=len(ra), rodata_bytes_equal_length=len(ra) == len(rb),
        normalized_multiset_equal=collections.Counter(map(norm, ra)) == collections.Counter(map(norm, rb)),
        raw_differing_strings=len(raw_diff),
        all_raw_differences_nvcc_internal=all("__nv_static_" in x or "_GLOBAL__N__" in x for x, _ in raw_diff),
        moved_references=len(minus), references_same_normalized_target=sum(p["same_normalized"] for p in pairs),
        reference_pairs=pairs)
    json.dump(result, open(sys.argv[1], "x"), indent=1)
    print({k: v for k, v in result.items() if k not in ("reference_pairs", "modules")})


if __name__ == "__main__":
    main()
