import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from nexarm_capture import inspect_records

REPLY = bytes.fromhex('ff ff ff 0e 60 01 00 02 00 03 00 04 00 05 00 06 00 7d')


def record(data, timestamp=1, port='COM9'):
    return {'port': port, 'host_received_ns': timestamp, 'raw_hex': data.hex()}


class CaptureTests(unittest.TestCase):
    def test_full_checksum_and_six_positions(self):
        result = inspect_records([record(REPLY)])
        event = result['events'][0]
        self.assertEqual(event['kind'], 'frame')
        self.assertEqual(event['reported_positions_raw'], [1, 2, 3, 4, 5, 6])
        self.assertEqual(event['raw_hex'], REPLY.hex())

    def test_short_checksum_is_rejected(self):
        result = inspect_records([record(REPLY[:-1] + b'\x92')])
        self.assertNotIn('frame', [e['kind'] for e in result['events']])
        self.assertEqual(result['events'][0]['kind'], 'invalid_checksum')

    def test_split_frame_preserves_original_chunks(self):
        records = [record(REPLY[:7]), record(REPLY[7:], 20)]
        result = inspect_records(records)
        self.assertEqual(result['source_records'], records)
        event = result['events'][0]
        self.assertEqual(event['record_indices'], [0, 1])
        self.assertEqual(event['host_first_received_ns'], 1)
        self.assertEqual(event['host_last_received_ns'], 20)

    def test_corrupt_frame_resynchronizes(self):
        bad = REPLY[:-1] + b'\x00'
        result = inspect_records([record(b'debug\n' + bad + REPLY + REPLY)])
        self.assertEqual(sum(e['kind'] == 'frame' for e in result['events']), 2)
        self.assertTrue(any(e['kind'] == 'invalid_checksum' for e in result['events']))

    def test_truncated_frame_is_not_feedback(self):
        result = inspect_records([record(REPLY[:9])])
        self.assertEqual(result['events'][0]['kind'], 'truncated')

    def test_invalid_length_cannot_hide_next_frame(self):
        result = inspect_records([record(bytes.fromhex('ff ff 01 00') + REPLY)])
        self.assertEqual(result['events'][0]['kind'], 'invalid_length')
        self.assertEqual(result['events'][-1]['kind'], 'frame')

    def test_other_command_is_not_position_reply(self):
        frame = bytearray(REPLY)
        frame[4] = 97
        frame[-1] -= 1
        event = inspect_records([record(bytes(frame))])['events'][0]
        self.assertEqual(event['kind'], 'frame')
        self.assertNotIn('reported_positions_raw', event)

    def test_values_are_not_clamped(self):
        frame = bytearray(REPLY)
        frame[5:7] = b'\xff\xff'
        frame[-1] = (~sum(frame[2:-1])) & 255
        event = inspect_records([record(bytes(frame))])['events'][0]
        self.assertEqual(event['reported_positions_raw'][0], -1)

    def test_ports_are_not_concatenated(self):
        with self.assertRaises(ValueError):
            inspect_records([record(REPLY[:7]), record(REPLY[7:], 2, 'COM10')])

    def test_nonmonotonic_timestamps_are_rejected(self):
        with self.assertRaises(ValueError):
            inspect_records([record(REPLY, 20), record(REPLY, 10)])


if __name__ == '__main__':
    unittest.main()
