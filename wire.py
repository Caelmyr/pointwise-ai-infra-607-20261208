"""Read newline-separated replies from the inference worker."""

import json
import os

from spec import INT_MAX, INT_MIN


def _integer(spelling):
    value = int(spelling)
    if not INT_MIN <= value <= INT_MAX:
        raise ValueError('expected int32')
    return value


def _unsupported(_):
    raise ValueError('expected an integer or array')


def replies(fd, chunk_size):
    pending = bytearray()
    while block := os.read(fd, chunk_size):
        parts = block.split(b'\n')
        for part in parts[:-1]:
            pending.extend(part)
            yield from _parse(pending)
            pending.clear()
        pending.extend(parts[-1])
    yield from _parse(pending)


def _parse(pending):
    if not pending.strip(b' \r\t'):
        return
    try:
        value = json.loads(pending.decode('ascii'), parse_int=_integer, parse_float=_unsupported,
                           parse_constant=_unsupported, object_pairs_hook=_unsupported)
    except (ValueError, RecursionError):
        yield None
        return
    yield value
