"""Lead runner admission check for each r13 tri line."""
import os
from pathlib import Path
import subprocess
import time


def quiet():
    # DS1PORT r9 and r12 (2026), with A14r2.3's procfs, systemd and load checks.
    try:
        if os.getloadavg()[0] > 4.0:
            return False
        for cmdline in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                if b'codex-shim.sh' in cmdline.read_bytes():
                    return False
            except (FileNotFoundError, ProcessLookupError):
                continue
        units = subprocess.run(
            ['systemctl', '--user', 'list-units', '--state=running', '--no-legend', '--plain', '--no-pager'],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return not any(row.split()[0].rpartition('.')[0].endswith(('-seat', '-seat-r2', '-seat-r3'))
                       for row in units.stdout.splitlines() if row.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def wait_for_quiet():
    deadline = time.monotonic() + 15 * 60
    while True:
        if quiet():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(60, remaining))
