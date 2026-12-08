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
