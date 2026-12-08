import json
from pathlib import Path
import subprocess
import sys
import unittest


HERE = Path(__file__).resolve().parent


class TensorReceiptSmoke(unittest.TestCase):
    def replay(self, data, chunk):
        result = subprocess.run([sys.executable, '-B', 'tensor_receipt.py', 'fixtures/spec.json',
                                 '--chunk-size', str(chunk)], cwd=HERE, input=data,
                                capture_output=True, check=True, timeout=5)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def test_legacy(self):
        data = (HERE / 'fixtures/legacy.ndjson').read_bytes()
        expected = [{'reply': 0, 'status': 'match', 'differences': 0, 'ranges': []},
                    {'reply': 1, 'status': 'retry', 'differences': 2,
                     'ranges': [{'row': 0, 'start': 0, 'end': 2}]}]
        for size in (1, 7, 4096):
            self.assertEqual(self.replay(data, size), expected)

    def test_bad_line_then_good_without_lf(self):
        data = b'[[10,09]]\n  \r\n[[10,10,10,20],[20,20,30,30]]'
        self.assertEqual(self.replay(data, 2), [
            {'reply': 0, 'status': 'invalid', 'differences': None, 'ranges': []},
            {'reply': 1, 'status': 'match', 'differences': 0, 'ranges': []},
        ])

    def test_session_required_sequence(self):
        data = (HERE / 'fixtures/session.ndjson').read_bytes()
        expected = [
            {'reply': 0, 'status': 'retry', 'differences': 4,
             'ranges': [{'row': 0, 'start': 1, 'end': 4},
                        {'row': 1, 'start': 0, 'end': 1}]},
            {'reply': 1, 'status': 'shape', 'differences': None, 'ranges': []},
            {'reply': 2, 'status': 'replace', 'differences': 4, 'ranges': []},
            {'reply': 3, 'status': 'invalid', 'differences': None, 'ranges': []},
            {'reply': 4, 'status': 'match', 'differences': 0, 'ranges': []},
        ]
        for size in (1, 2, 7, 4096, 65536):
            self.assertEqual(self.replay(data, size), expected)

    def test_ragged_reports_shape_alone(self):
        data = (HERE / 'fixtures/ragged.ndjson').read_bytes()
        self.assertEqual(self.replay(data, 4096), [
            {'reply': 0, 'status': 'shape', 'differences': None, 'ranges': []},
        ])

    def test_minus_zero_and_zero_axis(self):
        # -0 is a legal integer spelling with the value zero.
        from spec import Reference
        from tensor import receipt, LineCheck
        from wire import LineLexer
        ref = Reference((2, 2), 2, ((4, 0),))
        self.assertEqual(receipt([[-0, 0], [0, 0]], ref),
                         {'status': 'match', 'differences': 0, 'ranges': []})
        # A zero-length outer axis is satisfied by the empty array.
        zero_ref = Reference((0, 2), 2, ())
        self.assertEqual(receipt([], zero_ref),
                         {'status': 'match', 'differences': 0, 'ranges': []})
        # Streaming path for the same zero-axis reply.
        check = LineCheck(zero_ref)
        lexer = LineLexer(check)
        for byte in b'[]':
            lexer.feed(byte)
        self.assertEqual(lexer.finish(), 'ok')
        self.assertEqual(check.receipt('ok'),
                         {'status': 'match', 'differences': 0, 'ranges': []})


if __name__ == '__main__':
    unittest.main(verbosity=2)
