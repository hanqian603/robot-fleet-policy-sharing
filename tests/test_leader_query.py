import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from query_leader_position import exchange_once, validate_leader
from nexarm_capture import inspect_records


class FakePort:
    port = 'COM10'

    def __init__(self, chunks, short=False):
        self.chunks = iter(chunks)
        self.sent = []
        self.short = short

    def write(self, raw):
        self.sent.append(raw)
        return 1 if self.short else len(raw)

    def read(self, size):
        return next(self.chunks)


class QueryTests(unittest.TestCase):
    def test_one_query_preserves_text_and_fragmented_full_reply(self):
        # Independently assembled known payload: six signed values incl. -1.
        raw = bytes.fromhex('ff0e60ffff01000200030004000500')
        frame = b'\xff\xff' + raw + bytes([(~sum(raw)) & 255])
        port = FakePort([b'[POS] debug\n' + frame[:4], frame[4:]])
        rx, tx = io.StringIO(), io.StringIO()
        with patch('query_leader_position.time.monotonic', side_effect=[0, 0, 0, 3]):
            exchange_once(port, rx, tx)
        self.assertEqual(port.sent, [bytes.fromhex('ffffff02609e')])
        records = [json.loads(line) for line in rx.getvalue().splitlines()]
        self.assertEqual(b''.join(bytes.fromhex(r['raw_hex']) for r in records), b'[POS] debug\n' + frame)
        frames = [e for e in inspect_records(records)['events'] if e['kind'] == 'frame']
        self.assertEqual(frames[0]['reported_positions_raw'], [-1, 1, 2, 3, 4, 5])
        self.assertEqual(json.loads(tx.getvalue().splitlines()[-1])['written_bytes'], 6)

    def test_partial_write_aborts_without_retry(self):
        port = FakePort([], short=True)
        rx, tx = io.StringIO(), io.StringIO()
        with self.assertRaisesRegex(IOError, 'Partial'):
            exchange_once(port, rx, tx)
        self.assertEqual(len(port.sent), 1)
        self.assertEqual(rx.getvalue(), '')

    def test_only_confirmed_leader_is_accepted(self):
        good = SimpleNamespace(device='COM10', vid=0x1A86, pid=0x7523, location='1-2.2')
        self.assertIs(validate_leader([good]), good)
        for field, value in [('device', 'COM9'), ('vid', 0), ('pid', 0), ('location', '1-2.3')]:
            bad = SimpleNamespace(**{**vars(good), field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_leader([bad])


if __name__ == '__main__':
    unittest.main()
