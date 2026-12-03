#!/usr/bin/python3 -B
"""Stand-in arm command for A13.4: exit with the code registered for this arm."""
import json, os, sys
from pathlib import Path
argv = sys.argv[1:]
role = argv[argv.index('--role') + 1]
arm = os.environ['DS1PORT_ARM']
codes = json.loads(os.environ['A13_STANDIN_CODES'])
code = codes[f'{arm}/{role}']
if code == 1 and os.environ.get('A13_STANDIN_MISMATCH') == '1':
    out = Path(argv[argv.index('--out') + 1])
    (out / 'mutation-mismatch.json').write_text(json.dumps(dict(mutant=arm, stand_in=True)) + '\n')
print(f'stand-in arm {arm}/{role} exit {code}')
sys.exit(code)
