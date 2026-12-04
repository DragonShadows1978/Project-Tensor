import argparse
import itertools
from pathlib import Path
import sys

import json


def planned(line):
    _, _, _, block, variant = line['key'].split('/')
    assert variant == 'tri'
    arms = tuple(itertools.permutations((('B', 'A1'), ('B', 'A2'), ('P', ''))))
    return list(arms[(int(block) - 1) % 6])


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
    labels = [label for label, line in manifest['lines'].items()
              if line['step'] == 'compact-timing' and line['out'].endswith('-r13')]
    assert len(labels) == 360
    check.planned = planned
    sys.argv = [sys.argv[0], 'r10', str(args.live), str(args.out), '--jobs', args.jobs, '--only', *labels]
    return check.main()


if __name__ == '__main__':
    sys.exit(main())
