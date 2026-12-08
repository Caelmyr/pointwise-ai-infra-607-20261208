"""Load the reference shape and row-major runs for an inference receipt."""

from dataclasses import dataclass
import json
from math import prod
from pathlib import Path


INT_MIN = -(2**31)
INT_MAX = 2**31 - 1


@dataclass(frozen=True)
class Reference:
    shape: tuple[int, ...]
    max_ranges: int
    runs: tuple[tuple[int, int], ...]


def load(path: Path) -> Reference:
    obj = json.loads(path.read_text(encoding='utf-8'))
    if type(obj) is not dict or obj.keys() != {'shape', 'max_ranges', 'runs'}:
        raise ValueError('reference needs shape, max_ranges, and runs')
    shape = obj['shape']
    limit = obj['max_ranges']
    runs = obj['runs']
    if type(shape) is not list or not 1 <= len(shape) <= 4 or any(
            type(n) is not int or not 0 <= n <= 2**31 - 1 for n in shape):
        raise ValueError('expected one to four dimensions')
    if type(limit) is not int or not 0 <= limit <= 1024:
        raise ValueError('max_ranges must be an integer in 0..1024')
    if type(runs) is not list or any(type(run) is not list or len(run) != 2 or
            type(run[0]) is not int or run[0] <= 0 or
            type(run[1]) is not int or not INT_MIN <= run[1] <= INT_MAX for run in runs):
        raise ValueError('each reference run needs a length and int32 value')
    if sum(count for count, _ in runs) != prod(shape):
        raise ValueError('reference runs do not cover the tensor')
    return Reference(tuple(shape), limit, tuple(map(tuple, runs)))
