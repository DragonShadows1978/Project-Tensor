"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_sp1_reference.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_registration_and_original_bytes_pinned():
    expected = (ART / 'registration.sha256').read_text().split()[0]
    assert hashlib.sha256((ART / 'registration.json').read_bytes()).hexdigest() == expected
    for path, pin in REG['pins'].items():
        original = (ART / pin['snapshot']).read_bytes()
        assert hashlib.sha256(original).hexdigest() == pin['sha256']
        current = (ROOT / path).read_bytes()
        stripped = re.sub(rb'// APA_SP1_ADDITION_BEGIN[^\n]*\n.*?// APA_SP1_ADDITION_END[^\n]*\n',
                          b'', current, flags=re.S)
        assert stripped == original, path
