"""Stop the unmodified worker after pytest's collection receipt is written."""
import os
from pathlib import Path
import sys

import pytest


@pytest.hookimpl(tryfirst=True, wrapper=True)
def pytest_sessionfinish(session, exitstatus):
    # pytest 9.0.2 (pytest developers, 2025), collection and hook wrappers.
    yield
    checkpoint = Path(os.environ['DS1PORT_HOST_TRACE']) / (os.environ['DS1PORT_ARM'] + '.collected')
    checkpoint.write_text(f'{int(exitstatus)}\n')
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(exitstatus))
