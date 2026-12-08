"""Shape validation and coordinate association for Tensor Receipt.

``LineCheck`` is the sink for :class:`wire.LineLexer` events: it verifies the
reply's nesting lengths against the reference ``shape`` one axis at a time
and feeds innermost-axis integers to :class:`repair.Repair`.  It is fully
streaming, so a reply never has to be materialised as a JSON tree.

``receipt`` is the equivalent entry point for an already parsed Python
value (used by unit checks and as a reference implementation).
"""

from math import prod

from repair import Repair, result


def shape_matches(value, shape):
    """Check every axis length and the nesting depth down to the scalars.

    Axis ``level`` expects a list of exactly ``shape[level]`` children.
    After the last declared axis, children must be integers.  An axis whose
    length is zero is satisfied by the empty array and nothing below it is
    inspected.
    """
    stack = [(value, 0)]
    while stack:
        node, level = stack.pop()
        if level == len(shape):
            if type(node) is not int:
                return False
            continue
        if type(node) is not list or len(node) != shape[level]:
            return False
        for child in reversed(node):
            stack.append((child, level + 1))
    return True


def _iter_leaves(value):
    stack = [value]
    while stack:
        node = stack.pop()
        if type(node) is list:
            for child in reversed(node):
                stack.append(child)
        elif type(node) is int:
            yield node
        else:
            raise ValueError('expected an integer or array')


def receipt(value, reference):
    if value is None:
        # ``None`` is both the parser's failure sentinel and a literal null,
        # neither of which belongs to the allowed integer/array grammar.
        return result('invalid')
    if not shape_matches(value, reference.shape):
        return result('shape')
    repair = Repair(reference)
    try:
        for item in _iter_leaves(value):
            repair.take(item)
    except (ValueError, RecursionError):
        return result('invalid')
    return repair.finish()


class LineCheck:
    """Consume lexical events for one line and build its receipt row."""

    def __init__(self, reference):
        self.reference = reference
        self.shape = reference.shape
        self.axes = len(self.shape)
        self.capacity = prod(self.shape)
        self.repair = Repair(reference)
        # Each frame is [axis_level, completed_direct_child_count].
        self.stack = []
        self.shape_error = False

    def on_open(self):
        level = len(self.stack)
        self.stack.append([level, 0])
        if level >= self.axes:
            # An array opened where a scalar (or no deeper axis) is expected.
            self.shape_error = True

    def on_close(self):
        level, count = self.stack.pop()
        if level < self.axes and count != self.shape[level]:
            self.shape_error = True
        if self.stack:
            # This array is one direct child of its parent frame.
            self.stack[-1][1] += 1

    def on_int(self, value):
        if not self.stack:
            # A bare scalar at the root: the reference always starts with an
            # array axis (shape has one to four dimensions).
            self.shape_error = True
            return
        frame = self.stack[-1]
        level = frame[0]
        if level == self.axes - 1:
            # Integer on the innermost axis: a worksheet cell.
            self.repair.take(value)
        else:
            # Integer where another nested array is required, or an integer
            # sitting below the declared number of axes.
            self.shape_error = True
        frame[1] += 1

    def receipt(self, lexical_status):
        if lexical_status == 'invalid':
            # A syntax error or an incomplete tail always wins, even when a
            # shape fault was already observed earlier in the same line.
            return result('invalid')
        if self.shape_error or self.stack:
            return result('shape')
        return self.repair.finish()
