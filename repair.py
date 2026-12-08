"""Compare reference runs and issue the cached tensor's repair receipt."""


def result(status, differences=None, ranges=()):
    return {'status': status, 'differences': differences, 'ranges': list(ranges)}


class Repair:
    def __init__(self, reference):
        self.width = reference.shape[-1]
        self.limit = reference.max_ranges
        self.runs = iter(reference.runs)
        self.left = 0
        self.expected = 0
        self.offset = 0
        self.differences = 0
        self.segments = []

    def take(self, value):
        if not self.left:
            self.left, self.expected = next(self.runs)
        self.left -= 1
        if value != self.expected:
            self.differences += 1
            if self.segments and self.segments[-1][1] == self.offset:
                self.segments[-1][1] += 1
            else:
                self.segments.append([self.offset, self.offset + 1])
        self.offset += 1

    def finish(self):
        if not self.differences:
            return result('match', 0)
        if len(self.segments) > self.limit:
            return result('replace', self.differences)
        ranges = [{'row': start // self.width, 'start': start % self.width,
                   'end': start % self.width + end - start} for start, end in self.segments]
        return result('retry', self.differences, ranges)
