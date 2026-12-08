"""Compare generated integer tensors and write one receipt per reply."""

import argparse
import json
from pathlib import Path
import sys

from spec import load
from wire import receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--chunk-size', type=int, default=4096)
    args = parser.parse_args()
    if not 1 <= args.chunk_size <= 65536:
        parser.error('--chunk-size must be between 1 and 65536')
    try:
        reference = load(args.reference)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for receipt in receipts(sys.stdin.fileno(), args.chunk_size, reference):
        print(json.dumps(receipt, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    main()
