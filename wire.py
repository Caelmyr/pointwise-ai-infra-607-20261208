"""Read newline-separated replies and scan the restricted JSON subset.

The streaming :class:`LineLexer` walks a line's bytes with a small state
machine.  It enforces the grammar (arrays, commas, signed 32-bit decimal
integers, ``-0`` allowed, JSON-style leading-zero rejection) without
buffering the whole line or building a value tree, which keeps the process
well under the RSS budget for 512x2048 replies.

:func:`receipts` owns stdin framing: lines are split on LF, blank
whitespace-only lines are ignored and do not consume a reply number, and the
final complete line is checked even without a trailing newline.  Parsing state
persists across ``os.read`` chunks, so any chunk size or write granularity
yields identical receipts.
"""

import json
import os

from spec import INT_MAX, INT_MIN
from tensor import LineCheck


LF = 0x0A
_WHITESPACE = frozenset((0x20, 0x09, 0x0D))  # space, tab, carriage return

# Lexer states.
_START = 0        # line start, no token yet
_OPEN_EMPTY = 1   # '[' just opened and no child seen; ']' closes it empty
_EXPECT_VALUE = 2 # after a comma; a child value is required
_AFTER_VALUE = 3  # a complete value (integer or array) just ended
_NUM = 4          # inside an integer's digits
_MINUS = 5        # a '-' was read and a digit must follow

_INT32_MIN_ABS = 2 ** 31


class LineLexer:
    """Push-byte scanner for a single NDJSON line (LF is not fed)."""

    def __init__(self, sink):
        self.sink = sink
        self.state = _START
        self.depth = 0
        self.non_ws = False
        self.error = False
        self.num = 0
        self.neg = False
        self.digits = 0
        self.lead_zero = False

    def fail(self):
        self.error = True

    def feed(self, b):
        """Feed one byte (byte-at-a-time API used by tests)."""
        self.feed_bytes(bytes((b,)))

    def _complete_number(self):
        if self.lead_zero and self.digits > 1:
            self.fail()
            return
        value = -self.num if self.neg else self.num
        if self.neg:
            if self.num > _INT32_MIN_ABS:  # -2147483648 is the smallest int32
                self.fail()
                return
        elif self.num > INT_MAX:
            self.fail()
            return
        self.sink.on_int(value)

    def finish(self):
        """Finish the line at its LF boundary or at EOF.

        Returns ``'blank'`` for a whitespace-only line, ``'invalid'`` for a
        syntax error or a truncated tail, and ``'ok'`` for a complete value
        that the shape layer still has to judge.
        """
        if self.error:
            return 'invalid'
        if not self.non_ws:
            return 'blank'
        if self.state == _NUM:
            self._complete_number()
            if self.error:
                return 'invalid'
        elif self.state in (_MINUS, _EXPECT_VALUE, _OPEN_EMPTY):
            # Dangling sign, missing value after a comma, or an unclosed '['.
            return 'invalid'
        if self.depth != 0:
            return 'invalid'  # one or more arrays were never closed
        return 'ok'

    def feed_bytes(self, data):
        """Scan a chunk of line bytes with the state machine in one tight loop."""
        if self.error:
            return

        state = self.state
        depth = self.depth
        num = self.num
        neg = self.neg
        digits = self.digits
        lead_zero = self.lead_zero
        non_ws = self.non_ws
        sink = self.sink
        int_max = INT_MAX
        min_abs = _INT32_MIN_ABS
        ws = _WHITESPACE

        for b in data:
            if b in ws:
                if state == _NUM:
                    if lead_zero and digits > 1:
                        self.error = True
                        break
                    if neg:
                        if num > min_abs:
                            self.error = True
                            break
                    elif num > int_max:
                        self.error = True
                        break
                    sink.on_int(-num if neg else num)
                    state = _AFTER_VALUE
                elif state == _MINUS:
                    self.error = True
                    break
                continue

            non_ws = True
            if 0x30 <= b <= 0x39:
                digit = b - 0x30
                if state == _START or state == _OPEN_EMPTY or state == _EXPECT_VALUE:
                    state = _NUM
                    num = digit
                    neg = False
                    digits = 1
                    lead_zero = digit == 0
                elif state == _NUM:
                    num = num * 10 + digit
                    digits += 1
                    if lead_zero and digits == 2:
                        # JSON integers must not have leading zeros (but "0" is
                        # fine, including the zero after a sign in "-0").
                        self.error = True
                        break
                    if digits > 10:
                        # No int32 spelling has more than ten digits; reject
                        # early so a pathological run cannot grow a big integer.
                        self.error = True
                        break
                elif state == _MINUS:
                    state = _NUM
                    num = digit
                    neg = True
                    digits = 1
                    lead_zero = digit == 0
                else:  # _AFTER_VALUE: another token without a separator
                    self.error = True
                    break

            elif b == 0x2D:  # '-'
                if state == _START or state == _OPEN_EMPTY or state == _EXPECT_VALUE:
                    state = _MINUS
                    neg = True
                else:
                    self.error = True
                    break

            elif b == 0x5B:  # '['
                if state not in (_START, _OPEN_EMPTY, _EXPECT_VALUE):
                    self.error = True
                    break
                depth += 1
                sink.on_open()
                state = _OPEN_EMPTY

            elif b == 0x5D:  # ']'
                if state == _NUM:
                    if lead_zero and digits > 1:
                        self.error = True
                        break
                    if neg:
                        if num > min_abs:
                            self.error = True
                            break
                    elif num > int_max:
                        self.error = True
                        break
                    sink.on_int(-num if neg else num)
                    state = _AFTER_VALUE
                if state == _OPEN_EMPTY:
                    if depth <= 0:
                        self.error = True
                        break
                    depth -= 1
                    sink.on_close()
                    state = _AFTER_VALUE
                elif state == _AFTER_VALUE:
                    if depth <= 0:
                        self.error = True  # unmatched ']' / extra data
                        break
                    depth -= 1
                    sink.on_close()
                    state = _AFTER_VALUE
                else:
                    # _START, _EXPECT_VALUE (trailing comma), or _MINUS
                    self.error = True
                    break

            elif b == 0x2C:  # ','
                if state == _NUM:
                    if lead_zero and digits > 1:
                        self.error = True
                        break
                    if neg:
                        if num > min_abs:
                            self.error = True
                            break
                    elif num > int_max:
                        self.error = True
                        break
                    sink.on_int(-num if neg else num)
                    state = _AFTER_VALUE
                if state != _AFTER_VALUE or depth <= 0:
                    self.error = True
                    break
                state = _EXPECT_VALUE

            else:
                self.error = True
                break

        self.state = state
        self.depth = depth
        self.num = num
        self.neg = neg
        self.digits = digits
        self.lead_zero = lead_zero
        self.non_ws = non_ws


def receipts(fd, chunk_size, reference):
    """Yield one receipt dict (including zero-based ``reply``) per nonblank line."""
    reply = 0
    check = LineCheck(reference)
    lexer = LineLexer(check)

    def end_line():
        nonlocal reply
        status = lexer.finish()
        if status == 'blank':
            return None
        row = check.receipt(status)
        receipt = {'reply': reply, **row}
        reply += 1
        return receipt

    while True:
        block = os.read(fd, chunk_size)
        if not block:
            break
        segment_start = 0
        for index, byte in enumerate(block):
            if byte == LF:
                if index > segment_start:
                    lexer.feed_bytes(block[segment_start:index])
                receipt = end_line()
                if receipt is not None:
                    yield receipt
                check = LineCheck(reference)
                lexer = LineLexer(check)
                segment_start = index + 1
        if segment_start < len(block):
            lexer.feed_bytes(block[segment_start:])

    receipt = end_line()
    if receipt is not None:
        yield receipt


# ---------------------------------------------------------------------------
# Legacy tree-based framing kept for API compatibility with the baseline.
# The CLI itself uses the streaming ``receipts`` above.
# ---------------------------------------------------------------------------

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
