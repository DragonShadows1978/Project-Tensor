"""Seal the product patch and exact single-finding reversion patches."""
from pathlib import Path
import difflib
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "artifacts/eng7/r2"
FILES = ["tensor_cuda/tensor_cuda/nn.py", "tensor_cuda/src/kernels.cu",
         "tensor_cuda/include/tc/core.h", "tensor_cuda/src/matmul.cu", "tensor_cuda/src/gemm_apa.cu"]
TEST = "tensor_cuda/tests/test_eng7_px_visibility.py"


def original(path):
    return subprocess.check_output(["git", "--no-optional-locks", "show", "HEAD:" + path], cwd=ROOT).decode()


def region(text, start, end):
    return text[text.index(start):text.index(end, text.index(start))]


# DeMillo, Lipton and Sayward (1978), mutation testing. ENG7 reuses the original ENG6 source text.
def main():
    base = {p: original(p) for p in FILES}
    patch = {p: (ROOT / p).read_text() for p in FILES}
    base[TEST] = ""
    patch[TEST] = (ROOT / TEST).read_text()
    entries = {}
    for arm in ["P", "M01", "M02", "M03", "M04", "M05"]:
        arm_files = dict(patch)
        nn, kernels, core, mm, gemm = FILES
        if arm == "M01":
            arm_files[nn] = base[nn]
        if arm in ("M03", "M04"):
            start, end = (("namespace bk4 {", "} // bk4") if arm == "M03" else
                          ("// Dao et al. (2022), predicate masking.", "\nNDArray apa_blend_softmax_sink("))
            old_start = start if arm == "M03" else "// ----------------------------------------------- APA blend+softmax"
            arm_files[kernels] = patch[kernels].replace(region(patch[kernels], start, end),
                                                        region(base[kernels], old_start, end), 1)
        if arm in ("M02", "M05"):
            begin = "    NDArray outg = "
            end = "    NDArray outchunk"
            if arm == "M05":
                arm_files[gemm] = base[gemm].replace(region(base[gemm], begin, end),
                                                     region(patch[gemm], begin, end))
            else:
                arm_files[core], arm_files[mm] = base[core], base[mm]
                arm_files[gemm] = patch[gemm].replace(region(patch[gemm], begin, end),
                                                      region(base[gemm], begin, end))
        diff = "".join("".join(difflib.unified_diff(base[p].splitlines(True), s.splitlines(True),
                                  fromfile="/dev/null" if p == TEST else "a/" + p, tofile="b/" + p))
                       for p, s in arm_files.items()).encode()
        with (R / (arm + ".patch")).open("xb") as f:
            f.write(diff)
        entries[arm] = hashlib.sha256(diff).hexdigest()
    (R / "PATCH_SHA256.json").write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main()
