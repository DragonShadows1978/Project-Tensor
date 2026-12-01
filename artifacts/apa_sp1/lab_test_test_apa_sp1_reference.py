"""Historical pytest cases from tensor_cuda/tests/test_apa_sp1_reference.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import hashlib
import json
import ast
import math
from pathlib import Path
import re
import numpy as np
import pytest
import apa_sp1_reference as ref
ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/apa_sp1'
REG = json.loads((ART / 'registration.json').read_text())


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
