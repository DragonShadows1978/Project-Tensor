"""Check scratch lifetimes in the chunk launcher."""
# ENG-GDNC-B1-F2 and REV2 (2026), guard check and scratch census.
# No prior art known to me for this specific source recognizer.
from pathlib import Path
import re


def test_scratch_scope():
    text = (Path(__file__).resolve().parents[1] / "src/kernels.cu").read_text()
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', '', text, flags=re.S)
    run = code.split('namespace gdnc {', 1)[1].split('static std::vector<NDArray> run(', 1)[1]
    body = run.split('{', 1)[1].split('\n}', 1)[0]
    guard, = re.findall(r'CheckedDeviceGuard\s+(\w+)\s*\(', body)
    restore, = re.finditer(r'\b' + guard + r'\s*\.\s*restore\s*\(', body)
    assert re.search(r'return\s+result\s*;\s*$', body)
    assert re.findall(r'\bNDArray\b\s*([\w]+|.)', body) == ['&', '*', '(', '>', 'carry', 'workspace', '*']
    assert re.findall(r'\balloc\s*\(', body) == ['alloc('] * 6
    assert re.search(r'std::vector<NDArray>\s+result\s*;', body)
    assert not re.search(r'\bauto\s+\w+\s*=\s*(?:alloc|NDArray)\s*[(\{]', body)
    stack = []
    scopes = {}
    for token in re.finditer(r'[{}]', body):
        if token.group() == '{':
            stack.append(token.start())
        else:
            scopes[stack.pop()] = token.start()
    assert not stack
    for decl in re.finditer(r'\bNDArray\s+\w+', body):
        assert any(body.index('CheckedDeviceGuard') < start < decl.start() < end < restore.start()
                   for start, end in scopes.items()), decl.group()
