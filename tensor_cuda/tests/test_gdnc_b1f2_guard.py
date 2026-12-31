"""Check the success path of the chunk launcher."""
# ENG-GDNC-B1-REV1 (2026), fill_ restore precedent. Local source check.
from pathlib import Path
import re


def test_gdnc_restores_after_launches():
    text = (Path(__file__).resolve().parents[1] / "src/kernels.cu").read_text()
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    body = code.split("namespace gdnc {", 1)[1].split("static std::vector<NDArray> run(", 1)[1]
    body = body.split("\n}", 1)[0]
    guard, = re.findall(r"CheckedDeviceGuard\s+(\w+)\s*\(", body)
    assert "gates<<<" in body and "pull_norm<<<" in body
    body, lambdas = re.subn(r"auto\s+\w+\s*=\s*\[&\]\([^{}]*\)\s*\{\s*return [^{};]*;\s*\};", "", body)
    assert lambdas == 2
    assert len(re.findall(r"\breturn\b", body)) == 1
    assert re.search(r"\}\s*" + guard + r"\.restore\(\);\s*return result;\s*$", body.rsplit("<<<", 1)[1])
