import argparse
from pathlib import Path
import sys

import json


def planned(line):
    _, _, _, block, *variant = line['key'].split('/')
    assert variant in ([], ['aa'])
    if variant:
        arms = [('B', 'A1'), ('B', 'A2')]
    else:
        arms = [('B', ''), ('P', '')]
    return arms if int(block) % 2 else arms[::-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('live', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', default='8')
    args = parser.parse_args()
    art = Path.cwd() / 'artifacts/apa_ds1port_impl'
    sys.path.insert(0, str(art / 'r11_staging/host'))
    import check

    manifest = json.loads((art / 'STAGED_MANIFEST.json').read_text())
    selected = [label for label, line in manifest['lines'].items()
                if line['step'] == 'compact-timing' and line['out'].endswith('-r12')]
    assert len(selected) == 240
    check.planned = planned
    sys.argv = [sys.argv[0], 'r10', str(args.live), str(args.out), '--jobs', args.jobs, '--only', *selected]
    return check.main()


if __name__ == '__main__':
    sys.exit(main())
