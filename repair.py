"""Compare reference runs against reply cells and build repair receipts.

Cells arrive in row-major order.  A repair segment merges only adjacent
different positions inside the same innermost-axis row; a row boundary can
never join two segments.  Segment coordinates are kept as ``[row, start,
end]`` with half-open, row-local bounds.

Segment detail is discarded as soon as the configured ``max_ranges`` is
exceeded: the answer is then ``replace`` and only the exact difference
count is needed.  This keeps memory bounded even for million-cell tensors.
"""


def result(status, differences=None, ranges=()):
    return {'status': status, 'differences': differences, 'ranges': list(ranges)}


class Repair:
    def __init__(self, reference):
        self.width = reference.shape[-1]
        self.limit = reference.max_ranges
        self.runs = iter(reference.runs)
        self._remaining = 0
        self._expected = 0
        self._fed = 0
        self._runs_exhausted = False
        self.differences = 0
        self.segments = []
        self.overflow = False

    def _load_run(self):
        count, value = next(self.runs)
        self._remaining = count
        self._expected = value

    def take(self, value):
        """Feed one cell in flattened row-major order."""
        if self._runs_exhausted:
            return
        if self._remaining == 0:
            try:
                self._load_run()
            except StopIteration:
                self._runs_exhausted = True
                return
        self._remaining -= 1

        flat = self._fed
        self._fed += 1
        if value == self._expected:
            return

        self.differences += 1
        row, col = divmod(flat, self.width)

        if not self.overflow and self.segments:
            last = self.segments[-1]
            # Merge only with the open segment of the very same row when the
            # previous differing cell was the immediately preceding column.
            if last[0] == row and last[2] == col:
                last[2] = col + 1
                return

        if self.overflow:
            return
        if len(self.segments) >= self.limit:
            # This new segment is the (limit + 1)-th one: the whole reply
            # must be recomputed.  Segment count never shrinks afterwards.
            self.overflow = True
            self.segments = []
            return
        self.segments.append([row, col, col + 1])

    def finish(self):
        if self.differences == 0:
            return result('match', 0)
        if self.overflow or len(self.segments) > self.limit:
            return result('replace', self.differences)
        ranges = [{'row': row, 'start': start, 'end': end}
                  for row, start, end in self.segments]
        return result('retry', self.differences, ranges)
