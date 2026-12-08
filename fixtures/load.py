"""Generate a two-row repair case in a 512-row ordinary synthetic tensor."""

import argparse
import json
from pathlib import Path
import sys


HEIGHT = 512
WIDTH = 2048
NORMAL = b'1000000000'
RECHECK = b'-999999999'


def reply(output, pattern):
    output.write(b'[')
    for row in range(HEIGHT):
        if pattern == 'alternating':
            cells = [RECHECK, NORMAL] * (WIDTH // 2)
        else:
            cells = [NORMAL] * WIDTH
            if row == 0:
                cells[-2:] = [RECHECK, RECHECK]
            if row == 1:
                cells[:2] = [RECHECK, RECHECK]
        output.write((b',' if row else b'') + b'[' + b','.join(cells) + b']')
    output.write(b']\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path)
    parser.add_argument('--pattern', choices=('crossing', 'alternating'), default='crossing')
    args = parser.parse_args()
    args.spec.write_text(json.dumps({'shape': [HEIGHT, WIDTH], 'max_ranges': 2,
                                    'runs': [[HEIGHT * WIDTH, int(NORMAL)]]}) + '\n')
    reply(sys.stdout.buffer, args.pattern)
